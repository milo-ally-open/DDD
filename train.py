import argparse
import csv
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from config import load_config, resolve_path
from data.collate import collate_fn
from data.dataset import FatigueFaceDataset
from data.transforms import build_transforms
from engine.evaluator import evaluate_model
from engine.plots import load_class_names, save_batch_preview, save_label_distribution, save_results_plot
from engine.trainer import train_one_epoch
from losses import build_loss
from models import build_model


VALIDATION_RESULT_COLUMNS = {
    "metrics/precision",
    "metrics/recall",
    "metrics/mAP50",
    "metrics/mAP50-95",
    "val/box_loss",
    "val/classification_loss",
    "val/fatigue_index_loss",
    "val/fi_mae",
    "val/total_loss",
}


def _seed_everything(seed, deterministic):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic


def _build_optimizer(model, config, criterion=None):
    optimizer_config = config.copy()
    name = optimizer_config.pop("name").casefold()
    learning_rate = optimizer_config.pop("learning_rate")
    weight_decay = optimizer_config.pop("weight_decay")
    if "betas" in optimizer_config:
        optimizer_config["betas"] = tuple(optimizer_config["betas"])
    optimizer_classes = {
        "adamw": torch.optim.AdamW,
        "adam": torch.optim.Adam,
        "sgd": torch.optim.SGD,
    }
    if name not in optimizer_classes:
        raise ValueError(f"Unsupported optimizer: {name}.")
    grouped_parameters = {}
    for parameter_name, parameter in model.named_parameters():
        module_name = parameter_name.split(".", 1)[0]
        grouped_parameters.setdefault(module_name, []).append(parameter)
    parameter_groups = [
        {"params": parameters, "lr": learning_rate, "module_name": module_name}
        for module_name, parameters in grouped_parameters.items()
    ]
    if criterion is not None:
        criterion_params = [p for p in criterion.parameters() if p.requires_grad]
        if criterion_params:
            parameter_groups.append(
                {"params": criterion_params, "lr": learning_rate, "module_name": "criterion"}
            )
    return optimizer_classes[name](
        parameter_groups, lr=learning_rate, weight_decay=weight_decay, **optimizer_config
    )


def _prepare_stages(optimization, model):
    stages = optimization.get("stages") or []
    if not stages:
        return None
    available = set(dict(model.named_children()))
    supported = {"backbone", "neck", "face_detection_head", "fatigue_index_head"}
    prepared = []
    start_epoch = 1
    for index, source in enumerate(stages):
        stage = dict(source)
        stage["name"] = str(stage.get("name", f"stage_{index + 1}"))
        stage["epochs"] = int(stage["epochs"])
        if stage["epochs"] < 1:
            raise ValueError(f"Stage {stage['name']} must have at least one epoch.")
        trainable = set(stage.get("trainable_modules", []))
        if not trainable or not trainable <= supported:
            raise ValueError(
                f"Stage {stage['name']} trainable_modules must use names from {sorted(supported)}."
            )
        unknown = trainable - available
        if unknown:
            raise ValueError(f"Model does not provide modules required by {stage['name']}: {sorted(unknown)}.")
        weights = stage.get("loss_weights", {})
        if not weights or any(float(value) < 0 for value in weights.values()):
            raise ValueError(f"Stage {stage['name']} must define non-negative loss_weights.")
        if not any(float(value) > 0 for value in weights.values()):
            raise ValueError(f"Stage {stage['name']} has no active loss.")
        stage["trainable_modules"] = trainable
        stage["frozen_modules"] = tuple(name for name in supported if name in available and name not in trainable)
        stage["start_epoch"] = start_epoch
        stage["end_epoch"] = start_epoch + stage["epochs"] - 1
        prepared.append(stage)
        start_epoch += stage["epochs"]
    configured_epochs = int(optimization["epochs"])
    if start_epoch - 1 != configured_epochs:
        raise ValueError(
            f"optimization.epochs={configured_epochs} must equal the sum of stage epochs ({start_epoch - 1})."
        )
    return prepared


def _stage_for_epoch(stages, epoch):
    if stages is None:
        return None
    for stage in stages:
        if stage["start_epoch"] <= epoch <= stage["end_epoch"]:
            return stage
    return None


def _configure_stage(model, optimizer, stage, optimization, epoch):
    trainable = stage["trainable_modules"]
    for module_name, module in model.named_children():
        enabled = module_name in trainable
        for parameter in module.parameters():
            parameter.requires_grad_(enabled)
        module.train(enabled)

    base_lr = float(optimization["optimizer"]["learning_rate"])
    scheduler = optimization["scheduler"]
    scheduler_name = scheduler["name"].casefold()
    multipliers = stage.get("lr_multipliers", {})
    for group in optimizer.param_groups:
        multiplier = float(multipliers.get(group.get("module_name", ""), 1.0))
        if multiplier < 0:
            raise ValueError(f"Stage {stage['name']} learning-rate multipliers must be non-negative.")
        initial_lr = base_lr * multiplier
        if scheduler_name == "cosine":
            minimum_lr = float(scheduler["min_learning_rate"]) * multiplier
            stage_epoch = epoch - stage["start_epoch"]
            progress = stage_epoch / max(stage["epochs"] - 1, 1)
            factor = 0.5 * (1.0 + np.cos(np.pi * progress))
            group["lr"] = minimum_lr + (initial_lr - minimum_lr) * factor
        elif scheduler_name == "step":
            stage_epoch = epoch - stage["start_epoch"]
            group["lr"] = initial_lr * float(scheduler["gamma"]) ** (
                stage_epoch // int(scheduler["step_size"])
            )
        else:
            group["lr"] = initial_lr


def _stage_loss_weights(stage, stage_epoch):
    weights = {key: float(value) for key, value in stage["loss_weights"].items()}
    for key, ramp_epochs in (stage.get("loss_ramp_epochs") or {}).items():
        ramp_epochs = int(ramp_epochs)
        if key in weights and ramp_epochs > 0:
            weights[key] *= min(stage_epoch / ramp_epochs, 1.0)
    return weights


def _build_scheduler(optimizer, config, epochs):
    scheduler_config = config.copy()
    name = scheduler_config.pop("name").casefold()
    if name == "none":
        return None
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs, eta_min=scheduler_config["min_learning_rate"]
        )
    if name == "step":
        return torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=scheduler_config["step_size"], gamma=scheduler_config["gamma"]
        )
    raise ValueError(f"Unsupported learning-rate scheduler: {name}.")


def _count_parameters(model):
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return total, trainable


def _write_results_csv(path, row, overwrite=False):
    path = Path(path)
    exists = path.exists() and not overwrite
    with path.open("a" if exists else "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def _load_results_rows(path, max_epoch):
    path = Path(path)
    if not path.exists():
        return [], False, None
    rows = []
    dropped_rows = False
    with path.open("r", newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        fieldnames = reader.fieldnames
        for raw_row in reader:
            if not fieldnames or not raw_row.get("epoch") or any(raw_row.get(key) is None for key in fieldnames):
                dropped_rows = True
                continue
            try:
                epoch = int(float(raw_row["epoch"]))
            except (TypeError, ValueError):
                dropped_rows = True
                continue
            if epoch > max_epoch:
                dropped_rows = True
                continue
            row = {}
            for key, value in raw_row.items():
                if key == "epoch":
                    row[key] = epoch
                elif value == "":
                    row[key] = None
                else:
                    try:
                        row[key] = float(value)
                    except ValueError:
                        row[key] = value
            rows.append(row)
    return rows, dropped_rows, fieldnames


def _rewrite_results_csv(path, rows, fieldnames):
    if not fieldnames:
        return
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _extend_results_schema(fieldnames, required_fields):
    if not fieldnames:
        return fieldnames, False
    updated = list(fieldnames)
    for field in required_fields:
        if field not in updated:
            updated.append(field)
    return updated, updated != list(fieldnames)


def _metric_value(row, metric_name):
    value = row.get(metric_name)
    if value is None or value == "":
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if np.isfinite(value) else None


def _metric_improved(value, best_value, mode, min_delta):
    if best_value is None:
        return True
    if mode == "max":
        return value > best_value + min_delta
    return value < best_value - min_delta


def _restore_early_stopping_state(rows, config):
    best_value = None
    bad_checks = 0
    for row in rows:
        if int(row.get("epoch", 0)) < config["start_epoch"]:
            continue
        value = _metric_value(row, config["monitor"])
        if value is None:
            continue
        if _metric_improved(value, best_value, config["mode"], config["min_delta"]):
            best_value = value
            bad_checks = 0
        else:
            bad_checks += 1
    return best_value, bad_checks


def _update_early_stopping_state(row, epoch, config, best_value, bad_checks):
    if not config["enabled"] or epoch < config["start_epoch"]:
        return best_value, bad_checks, False
    value = _metric_value(row, config["monitor"])
    if value is None:
        return best_value, bad_checks, False
    if _metric_improved(value, best_value, config["mode"], config["min_delta"]):
        return value, 0, False
    bad_checks += 1
    return best_value, bad_checks, bad_checks >= config["patience"]


def _write_per_class_csv(path, metrics):
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        fields = ("class", "precision", "recall", "ap50", "map50_95", "ground_truths", "detections")
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for class_name, values in metrics.items():
            writer.writerow({"class": class_name, **values})


def _capture_rng_state(data_loader_generator):
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "data_loader_generator": data_loader_generator.get_state(),
    }


def _restore_rng_state(state, data_loader_generator):
    if not state:
        return False
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if torch.cuda.is_available() and state.get("cuda") is not None:
        torch.cuda.set_rng_state_all(state["cuda"])
    if state.get("data_loader_generator") is not None:
        data_loader_generator.set_state(state["data_loader_generator"].cpu())
    return True


def _checkpoint_payload(
    epoch,
    model_state,
    optimizer,
    scheduler,
    scaler,
    data_loader_generator,
    config,
    metrics,
    best_epoch,
    best_map,
    best_fi_mae=None,
    detection_reference_map=None,
    criterion_state=None,
):
    payload = {
        "epoch": epoch,
        "model": model_state,
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "scaler": scaler.state_dict() if scaler is not None else None,
        "rng_state": _capture_rng_state(data_loader_generator),
        "experiment": config,
        "metrics": metrics,
        "best_epoch": best_epoch,
        "best_map50_95": best_map,
        "best_fi_mae": best_fi_mae,
        "detection_reference_map50_95": detection_reference_map,
    }
    if criterion_state:
        payload["criterion"] = criterion_state
    return payload


def _atomic_torch_save(payload, path):
    path = Path(path)
    temporary_path = path.with_name(f"{path.name}.tmp")
    try:
        torch.save(payload, temporary_path)
        temporary_path.replace(path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def _save_checkpoint(
    path,
    epoch,
    model,
    optimizer,
    scheduler,
    scaler,
    data_loader_generator,
    config,
    metrics,
    best_epoch,
    best_map,
    best_fi_mae=None,
    detection_reference_map=None,
    criterion=None,
):
    criterion_state = (
        {key: value.detach().cpu() for key, value in criterion.state_dict().items()}
        if criterion is not None and any(True for _ in criterion.parameters())
        else None
    )
    _atomic_torch_save(
        _checkpoint_payload(
            epoch,
            {key: value.detach().cpu() for key, value in model.state_dict().items()},
            optimizer,
            scheduler,
            scaler,
            data_loader_generator,
            config,
            metrics,
            best_epoch,
            best_map,
            best_fi_mae,
            detection_reference_map,
            criterion_state=criterion_state,
        ),
        path,
    )


def main():
    parser = argparse.ArgumentParser(description="Train one configured fatigue-detection experiment.")
    parser.add_argument("--config", required=True, help="Path to the experiment YAML.")
    args = parser.parse_args()

    config = load_config(args.config)
    runtime = config["runtime"]
    data_config = config["data"]
    optimization = config["optimization"]
    checkpoint_config = config["checkpoint"]
    evaluation = config["evaluation"]
    logging_config = config["logging"]
    plots_config = config["plots"]
    early_stopping_config = {
        "enabled": False,
        "monitor": "metrics/mAP50-95",
        "mode": "max",
        "patience": 15,
        "min_delta": 0.001,
        "start_epoch": 1,
        **(optimization.get("early_stopping") or {}),
    }
    early_stopping_config["patience"] = int(early_stopping_config["patience"])
    early_stopping_config["start_epoch"] = int(early_stopping_config["start_epoch"])
    early_stopping_config["min_delta"] = float(early_stopping_config["min_delta"])
    if early_stopping_config["mode"] not in {"min", "max"}:
        raise ValueError("optimization.early_stopping.mode must be 'min' or 'max'.")
    if early_stopping_config["patience"] < 1 or early_stopping_config["start_epoch"] < 1:
        raise ValueError("Early-stopping patience and start_epoch must be positive integers.")
    if early_stopping_config["min_delta"] < 0:
        raise ValueError("optimization.early_stopping.min_delta must be non-negative.")
    if early_stopping_config["enabled"] and not evaluation["enabled"]:
        raise ValueError("Early stopping requires evaluation.enabled: true.")
    if early_stopping_config["enabled"] and early_stopping_config["monitor"] not in VALIDATION_RESULT_COLUMNS:
        raise ValueError(
            "optimization.early_stopping.monitor must name a validation result column: "
            + ", ".join(sorted(VALIDATION_RESULT_COLUMNS))
        )
    if early_stopping_config["monitor"] == "val/fi_mae" and not config["model"].get("with_fi", False):
        raise ValueError("val/fi_mae early stopping requires model.with_fi: true.")
    _seed_everything(runtime["seed"], runtime["deterministic"])

    device_name = runtime["device"]
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    dataset_root = resolve_path(data_config["root"])
    train_transform, validation_transform = build_transforms(
        data_config["image_size"],
        data_config["padding_value"],
        data_config.get("augmentation"),
    )
    load_landmarks = bool((data_config.get("landmarks") or {}).get("enabled", False))
    train_dataset = FatigueFaceDataset(
        dataset_root,
        data_config["train_split"],
        train_transform,
        load_landmarks=load_landmarks,
    )
    generator = torch.Generator().manual_seed(runtime["seed"])
    train_loader = DataLoader(
        train_dataset,
        batch_size=data_config["batch_size"],
        shuffle=data_config["shuffle"],
        num_workers=data_config["num_workers"],
        pin_memory=data_config["pin_memory"] and device.type == "cuda",
        drop_last=data_config["drop_last"],
        collate_fn=collate_fn,
        generator=generator,
        persistent_workers=data_config["persistent_workers"] and data_config["num_workers"] > 0,
        prefetch_factor=data_config["prefetch_factor"] if data_config["num_workers"] > 0 else None,
    )

    model_config = config["model"].copy()
    model_name = model_config.pop("name")
    resume_value = checkpoint_config.get("resume_from")
    resume_dir = resolve_path(resume_value) if resume_value else None
    configured_output_dir = resolve_path(checkpoint_config["output_dir"])
    if resume_dir is not None and resume_dir == configured_output_dir:
        if not (resume_dir / "last.pt").is_file():
            print(
                f"No resume checkpoint at {resume_dir / 'last.pt'}; starting a fresh run.",
                flush=True,
            )
            resume_dir = None
    elif resume_dir is not None and not (resume_dir / "last.pt").is_file():
        raise FileNotFoundError(f"Resume checkpoint not found: {resume_dir / 'last.pt'}")

    output_dir = resume_dir or configured_output_dir
    if resume_dir is None:
        output_dir.mkdir(parents=True, exist_ok=True)

    backbone_config = model_config.get("backbone")
    if isinstance(backbone_config, dict) and backbone_config.get("pretrained") and not backbone_config.get("checkpoint_path"):
        backbone_name = str(backbone_config.get("name", "backbone")).strip().casefold()
        backbone_name = "".join(char if char.isalnum() or char in "-_" else "_" for char in backbone_name)
        backbone_config["pretrained_cache_path"] = str(output_dir / f"{backbone_name}_backbone.pth")
        backbone_config.setdefault("pretrained_download_retries", 3)

    channels_last = optimization["channels_last"] and device.type == "cuda"
    amp_dtype_name = optimization.get("amp_dtype", "bfloat16").lower()
    amp_dtypes = {"float16": torch.float16, "fp16": torch.float16, "bfloat16": torch.bfloat16, "bf16": torch.bfloat16}
    if amp_dtype_name not in amp_dtypes:
        raise ValueError("optimization.amp_dtype must be float16/fp16 or bfloat16/bf16.")
    amp_dtype = amp_dtypes[amp_dtype_name]
    model = build_model(model_name, **model_config).to(
        device,
        memory_format=torch.channels_last if channels_last else torch.contiguous_format,
    )
    stages = _prepare_stages(optimization, model)
    loss_config = config["loss"].copy()
    loss_name = loss_config.pop("name")
    criterion = build_loss(loss_name, **loss_config).to(device)
    optimizer = _build_optimizer(model, optimization["optimizer"], criterion=criterion)
    epochs = optimization["epochs"]
    scheduler = None if stages else _build_scheduler(optimizer, optimization["scheduler"], epochs)
    if stages:
        _configure_stage(model, optimizer, stages[0], optimization, epoch=1)
    amp_enabled = optimization["amp"] and device.type == "cuda"
    if amp_enabled and amp_dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        print("CUDA does not support BF16; disabling AMP for numerical stability.", flush=True)
        amp_enabled = False
    scaler = torch.amp.GradScaler(
        "cuda", enabled=amp_enabled and amp_dtype == torch.float16
    )
    class_names = load_class_names(dataset_root, model_config["num_classes"])

    validation_dataset = None
    validation_loader = None
    if evaluation["enabled"]:
        validation_dataset = FatigueFaceDataset(
            dataset_root, evaluation["split"], validation_transform
        )
        validation_loader = DataLoader(
            validation_dataset,
            batch_size=data_config["batch_size"],
            shuffle=False,
            num_workers=data_config["num_workers"],
            pin_memory=data_config["pin_memory"] and device.type == "cuda",
            collate_fn=collate_fn,
            persistent_workers=data_config["persistent_workers"] and data_config["num_workers"] > 0,
            prefetch_factor=data_config["prefetch_factor"] if data_config["num_workers"] > 0 else None,
        )

    total_parameters, trainable_parameters = _count_parameters(model)
    neck = getattr(model, "neck", None)
    neck_summary = (
        f"upsample={getattr(neck, 'upsample_type', 'bilinear')}"
        f"({sorted(getattr(neck, 'upsample_levels', ())) or 'none'}), "
        f"fusion={getattr(neck, 'fusion_mode', 'concat')}, "
        f"bi={getattr(neck, 'bidirectional_fusion', False)}"
    ) if neck is not None else "n/a"
    weighting_mode = getattr(criterion, "weighting_mode", "fixed")
    backbone_cfg = model_config.get("backbone", "default")
    backbone_desc = backbone_cfg.get("name", "default") if isinstance(backbone_cfg, dict) else backbone_cfg
    print(
        f"\nExperiment: {config['experiment']['name']} | model={model_name} "
        f"(backbone={backbone_desc}) | loss={loss_name} ({weighting_mode})\n"
        f"Device: {device} | image_size={data_config['image_size']} | classes={class_names}\n"
        f"Train: {len(train_dataset)} images, {len(train_loader)} batches/epoch, batch={data_config['batch_size']}\n"
        f"Validation: {len(validation_dataset) if validation_dataset is not None else 'disabled'} images\n"
        f"Model parameters: {total_parameters:,} total / {trainable_parameters:,} trainable | epochs={epochs}\n"
        f"Neck architecture: {neck_summary}\n"
        f"Backbone initialization: {'pretrained checkpoint loaded' if getattr(model.backbone, 'pretrained_loaded', False) else 'Kaiming/default initialization'}\n"
        f"AMP: {amp_dtype_name if amp_enabled else 'off'} | channels_last={channels_last} | "
        f"workers={data_config['num_workers']} persistent={data_config['persistent_workers']}\n"
        f"Artifacts: {output_dir}\n",
        flush=True,
    )
    augmentation_enabled = (data_config.get("augmentation") or {}).get("enabled", False)
    print(
        f"Augmentation: {'enabled (training split only)' if augmentation_enabled else 'disabled'}",
        flush=True,
    )
    if early_stopping_config["enabled"]:
        print(
            f"Early stopping: monitor={early_stopping_config['monitor']} "
            f"mode={early_stopping_config['mode']} patience={early_stopping_config['patience']} "
            f"min_delta={early_stopping_config['min_delta']} "
            f"start_epoch={early_stopping_config['start_epoch']} (validation checks)",
            flush=True,
        )
    else:
        print("Early stopping: disabled", flush=True)
    if plots_config["enabled"]:
        save_label_distribution(dataset_root, output_dir, model_config["num_classes"], class_names)
        print("Saved labels.jpg and box_distribution.png", flush=True)

    results_rows = []
    best_map = -1.0
    best_epoch = None
    best_fi_mae = None
    detection_reference_map = None
    last_validation_metrics = None
    early_stop_best_value = None
    early_stop_bad_checks = 0
    start_epoch = 1
    resume_checkpoint = None
    if resume_dir is not None:
        last_checkpoint_path = resume_dir / "last.pt"
        if not last_checkpoint_path.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {last_checkpoint_path}")
        last_checkpoint = torch.load(last_checkpoint_path, map_location="cpu", weights_only=False)
        last_epoch = int(last_checkpoint["epoch"])
        best_path = resume_dir / "best.pt"
        best_checkpoint = None
        if best_path.is_file():
            best_checkpoint = torch.load(best_path, map_location="cpu", weights_only=False)

        # Older runs saved best.pt just before last.pt. If interrupted between those writes,
        # best.pt contains a fully completed newer epoch and can safely advance last.pt.
        if best_checkpoint is not None and int(best_checkpoint["epoch"]) > last_epoch:
            resume_checkpoint = best_checkpoint
            last_epoch = int(resume_checkpoint["epoch"])
            _atomic_torch_save(resume_checkpoint, last_checkpoint_path)
            recovered_newer_best = True
        else:
            resume_checkpoint = last_checkpoint
            recovered_newer_best = False

        model.load_state_dict(resume_checkpoint["model"])
        if resume_checkpoint.get("criterion") is not None:
            criterion.load_state_dict(resume_checkpoint["criterion"])
        if resume_checkpoint.get("optimizer") is not None:
            optimizer.load_state_dict(resume_checkpoint["optimizer"])
        if scheduler is not None and resume_checkpoint.get("scheduler") is not None:
            scheduler.load_state_dict(resume_checkpoint["scheduler"])
        if scaler.is_enabled() and resume_checkpoint.get("scaler") is not None:
            scaler.load_state_dict(resume_checkpoint["scaler"])

        start_epoch = last_epoch + 1
        results_rows, dropped_rows, results_fields = _load_results_rows(
            resume_dir / "results.csv", last_epoch
        )
        results_fields, schema_changed = _extend_results_schema(
            results_fields,
            (
                "val/fi_mae", "stage", "stage_epoch", "train/eye_region_loss",
                "train/mouth_region_loss", "train/region_attention_loss",
                "stage/loss_weight_detection", "stage/loss_weight_fatigue_index",
                "stage/loss_weight_eye_mouth", "lr/backbone", "lr/neck",
                "lr/face_detection_head", "lr/fatigue_index_head",
            ),
        )
        if dropped_rows or schema_changed:
            _rewrite_results_csv(resume_dir / "results.csv", results_rows, results_fields)

        resume_stage = _stage_for_epoch(stages, start_epoch) if stages else None
        if early_stopping_config["enabled"] and (
            not stages or (resume_stage is not None and resume_stage.get("early_stopping", False))
        ):
            stage_rows = (
                [row for row in results_rows if row.get("stage") == resume_stage["name"]]
                if resume_stage is not None else results_rows
            )
            early_stop_best_value, early_stop_bad_checks = _restore_early_stopping_state(
                stage_rows, early_stopping_config
            )

        best_epoch = resume_checkpoint.get("best_epoch")
        best_map = resume_checkpoint.get("best_map50_95", -1.0)
        best_fi_mae = resume_checkpoint.get("best_fi_mae")
        detection_reference_map = resume_checkpoint.get("detection_reference_map50_95")
        if best_epoch is None and best_checkpoint is not None:
            best_epoch = int(best_checkpoint["epoch"])
            best_metrics = best_checkpoint.get("metrics") or {}
            best_map = best_metrics.get("map50_95", best_map)
        if best_epoch is not None:
            if best_checkpoint is None or int(best_checkpoint["epoch"]) < int(best_epoch):
                # The last checkpoint was committed before best.pt; recover an interrupted best save.
                if int(best_epoch) == last_epoch:
                    _atomic_torch_save(resume_checkpoint, best_path)
            elif int(best_checkpoint["epoch"]) > last_epoch:
                # A CSV/best save may have completed just before the last checkpoint was interrupted.
                best_epoch = None
                best_map = -1.0
        if best_epoch is None and results_rows:
            valid_map_rows = [row for row in results_rows if row.get("metrics/mAP50-95") is not None]
            if valid_map_rows:
                best_row = max(valid_map_rows, key=lambda row: row["metrics/mAP50-95"])
                best_epoch = int(best_row["epoch"])
                best_map = float(best_row["metrics/mAP50-95"])

        if stages and results_rows:
            detection_stage_name = stages[0]["name"]
            detection_rows = [
                row for row in results_rows
                if row.get("stage") == detection_stage_name
                and _metric_value(row, "metrics/mAP50-95") is not None
            ]
            if detection_reference_map is None and detection_rows:
                detection_reference_map = max(
                    _metric_value(row, "metrics/mAP50-95") for row in detection_rows
                )
            eligible_rows = [
                row for row in results_rows
                if row.get("stage") != detection_stage_name
                and _metric_value(row, "val/fi_mae") is not None
                and _metric_value(row, "metrics/mAP50-95") is not None
                and (
                    detection_reference_map is None
                    or _metric_value(row, "metrics/mAP50-95")
                    >= detection_reference_map - float(optimization.get("detection_noninferiority_drop", 0.02))
                )
            ]
            if best_fi_mae is None and eligible_rows:
                best_row = min(eligible_rows, key=lambda row: row["val/fi_mae"])
                best_fi_mae = float(best_row["val/fi_mae"])
                best_epoch = int(best_row["epoch"])
                best_map = float(best_row["metrics/mAP50-95"])

        last_validation_metrics = resume_checkpoint.get("metrics")
        if results_rows and plots_config["enabled"]:
            save_results_plot(results_rows, output_dir)
        if last_validation_metrics and last_validation_metrics.get("per_class"):
            _write_per_class_csv(output_dir / "per_class_metrics.csv", last_validation_metrics["per_class"])
        rng_restored = _restore_rng_state(resume_checkpoint.get("rng_state"), generator)
        print(
            f"Resuming run: {resume_dir} | completed_epoch={last_epoch} | "
            f"next_epoch={start_epoch}/{epochs} | results_rows={len(results_rows)} | "
            f"rng_state={'restored' if rng_restored else 'not present in checkpoint'}",
            flush=True,
        )
        if recovered_newer_best:
            print(f"Recovered completed epoch {last_epoch} from a newer best.pt checkpoint.", flush=True)
        if dropped_rows:
            print(f"Trimmed results.csv rows after completed epoch {last_epoch}.", flush=True)
        if schema_changed:
            print("Updated results.csv with the current metric columns.", flush=True)
        if not rng_restored:
            print("Checkpoint predates RNG-state saving; continuing with the configured seed.", flush=True)

    active_stage_name = (
        resume_stage["name"] if resume_dir is not None and stages and resume_stage is not None
        else None
    )
    for epoch in range(start_epoch, epochs + 1):
        epoch_started = time.time()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        stage = _stage_for_epoch(stages, epoch) if stages else None
        stage_name = stage["name"] if stage else None
        stage_epoch = epoch - stage["start_epoch"] + 1 if stage else epoch
        loss_weights = _stage_loss_weights(stage, stage_epoch) if stage else None
        frozen_modules = stage["frozen_modules"] if stage else ()
        if stage is not None:
            if active_stage_name is not None and stage_name != active_stage_name:
                early_stop_best_value, early_stop_bad_checks = None, 0
            _configure_stage(model, optimizer, stage, optimization, epoch)
            active_stage_name = stage_name

        def train_plot_callback(batch_index, images, targets):
            if plots_config["enabled"] and epoch == 1 and batch_index <= plots_config["max_train_batches"]:
                save_batch_preview(
                    images,
                    targets,
                    class_names,
                    output_dir / f"batch_{batch_index - 1:03d}.png",
                )

        stage_label = f" [{stage_name} {stage_epoch}/{stage['epochs']}]" if stage else ""
        print(f"\nEpoch {epoch}/{epochs}{stage_label}", flush=True)
        train_metrics = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
            model.out_strides,
            gradient_clip_norm=optimization["gradient_clip_norm"],
            log_interval=logging_config["batch_interval"],
            progress_width=logging_config["progress_bar_width"],
            batch_callback=train_plot_callback,
            batch_callback_batches=plots_config["max_train_batches"],
            epoch=epoch,
            total_epochs=epochs,
            amp_enabled=amp_enabled,
            scaler=scaler,
            channels_last=channels_last,
            amp_dtype=amp_dtype,
            loss_weights=loss_weights,
            frozen_modules=frozen_modules,
            stage_name=stage_name,
        )

        validation_metrics = None
        if validation_loader is not None and (
            epoch % evaluation["interval"] == 0 or epoch == epochs
        ):
            validation_metrics = evaluate_model(
                model,
                validation_loader,
                criterion,
                device,
                model.out_strides,
                model_config["num_classes"],
                evaluation,
                class_names,
                output_dir=output_dir,
                plots_enabled=plots_config["enabled"],
                max_plot_batches=plots_config["max_val_batches"],
                log_interval=logging_config["batch_interval"],
                amp_enabled=amp_enabled,
                channels_last=channels_last,
                amp_dtype=amp_dtype,
                progress_width=logging_config["progress_bar_width"],
            )

        if scheduler is not None and train_metrics["optimizer_steps"] > 0:
            scheduler.step()
        current_lr = optimizer.param_groups[0]["lr"]
        learning_rates = {
            group.get("module_name", f"group_{index}"): group["lr"]
            for index, group in enumerate(optimizer.param_groups)
        }
        epoch_seconds = time.time() - epoch_started
        peak_memory = torch.cuda.max_memory_allocated(device) / 1024**3 if device.type == "cuda" else 0.0
        summary = (
            f"Epoch {epoch}/{epochs}{stage_label} done in {epoch_seconds / 60:.1f}m | "
            f"train: box={train_metrics['box_regression']:.4f} "
            f"cls={train_metrics['classification']:.4f} "
            f"fi={train_metrics['fatigue_index']:.4f} "
            f"eye={train_metrics['eye_region']:.4f} "
            f"mouth={train_metrics['mouth_region']:.4f} "
            f"loss={train_metrics['total']:.4f} | lr={current_lr:.3g} "
            f"{train_metrics['images_per_second']:.1f} img/s | "
            f"peak_gpu_mem={peak_memory:.2f}G | "
            f"optimizer_steps={train_metrics['optimizer_steps']} "
            f"skipped={train_metrics['skipped_updates']}"
        )
        if getattr(criterion, "weighting_mode", "fixed") == "uncertainty" and getattr(criterion, "log_vars", None) is not None:
            log_vars = ", ".join(f"{val:.3f}" for val in criterion.log_vars.detach().cpu().tolist())
            summary += f" | log_vars=[{log_vars}]"
        row = {
            "epoch": epoch,
            "stage": stage_name or "standard",
            "stage_epoch": stage_epoch,
            "train/box_loss": train_metrics["box_regression"],
            "train/classification_loss": train_metrics["classification"],
            "train/fatigue_index_loss": train_metrics["fatigue_index"],
            "train/eye_region_loss": train_metrics["eye_region"],
            "train/mouth_region_loss": train_metrics["mouth_region"],
            "train/region_attention_loss": train_metrics["region_attention"],
            "train/total_loss": train_metrics["total"],
            "metrics/precision": None,
            "metrics/recall": None,
            "metrics/mAP50": None,
            "metrics/mAP50-95": None,
            "val/box_loss": None,
            "val/classification_loss": None,
            "val/fatigue_index_loss": None,
            "val/fi_mae": None,
            "val/total_loss": None,
            "lr": current_lr,
            "lr/backbone": learning_rates.get("backbone"),
            "lr/neck": learning_rates.get("neck"),
            "lr/face_detection_head": learning_rates.get("face_detection_head"),
            "lr/fatigue_index_head": learning_rates.get("fatigue_index_head"),
            "stage/loss_weight_detection": loss_weights.get("detection") if loss_weights else None,
            "stage/loss_weight_fatigue_index": loss_weights.get("fatigue_index") if loss_weights else None,
            "stage/loss_weight_eye_mouth": loss_weights.get("eye_mouth") if loss_weights else None,
        }
        if validation_metrics is not None:
            last_validation_metrics = validation_metrics
            summary += (
                f" | val: P={validation_metrics['precision']:.4f} "
                f"R={validation_metrics['recall']:.4f} "
                f"mAP50={validation_metrics['map50']:.4f} "
                f"mAP50-95={validation_metrics['map50_95']:.4f} "
                f"box={validation_metrics['box_regression']:.4f} "
                f"cls={validation_metrics['classification']:.4f}"
            )
            class_ap = ", ".join(
                f"{name}:AP50={values['ap50']:.3f}"
                for name, values in validation_metrics["per_class"].items()
            )
            summary += f" | classes[{class_ap}]"
            if validation_metrics["fi_mae"] is not None:
                summary += f" FI_MAE={validation_metrics['fi_mae']:.4f}"
            row.update(
                {
                    "metrics/precision": validation_metrics["precision"],
                    "metrics/recall": validation_metrics["recall"],
                    "metrics/mAP50": validation_metrics["map50"],
                    "metrics/mAP50-95": validation_metrics["map50_95"],
                    "val/box_loss": validation_metrics["box_regression"],
                    "val/classification_loss": validation_metrics["classification"],
                    "val/fatigue_index_loss": validation_metrics["fatigue_index"],
                    "val/fi_mae": validation_metrics["fi_mae"],
                    "val/total_loss": validation_metrics["total"],
                }
            )
            _write_results_csv(output_dir / "results.csv", row, overwrite=not results_rows)
            _write_per_class_csv(output_dir / "per_class_metrics.csv", validation_metrics["per_class"])
            results_rows.append(row)
            if plots_config["enabled"]:
                save_results_plot(results_rows, output_dir)
            if stages:
                if stage_name == stages[0]["name"]:
                    if detection_reference_map is None or validation_metrics["map50_95"] > detection_reference_map:
                        detection_reference_map = validation_metrics["map50_95"]
                has_fi_objective = (
                    loss_weights is not None
                    and (loss_weights.get("fatigue_index", 0.0) > 0 or loss_weights.get("eye_mouth", 0.0) > 0)
                )
                within_detection_tolerance = (
                    detection_reference_map is None
                    or validation_metrics["map50_95"]
                    >= detection_reference_map - float(optimization.get("detection_noninferiority_drop", 0.02))
                )
                fi_value = validation_metrics["fi_mae"]
                if has_fi_objective and fi_value is not None and within_detection_tolerance and (
                    best_fi_mae is None or fi_value < best_fi_mae
                ):
                    best_fi_mae = fi_value
                    best_map = validation_metrics["map50_95"]
                    best_epoch = epoch
                    improved_best = True
                else:
                    improved_best = False
            elif validation_metrics["map50_95"] > best_map:
                best_map = validation_metrics["map50_95"]
                best_epoch = epoch
                improved_best = True
            else:
                improved_best = False
        else:
            improved_best = False

        should_stop = False
        stage_early_stopping = (
            early_stopping_config["enabled"]
            and (stage is None or stage.get("early_stopping", False))
        )
        if validation_metrics is not None and stage_early_stopping:
            early_stop_best_value, early_stop_bad_checks, should_stop = _update_early_stopping_state(
                row,
                epoch,
                early_stopping_config,
                early_stop_best_value,
                early_stop_bad_checks,
            )
            if stage_early_stopping:
                summary += f" | early_stop={early_stop_bad_checks}/{early_stopping_config['patience']}"

        _save_checkpoint(
            output_dir / "last.pt",
            epoch,
            model,
            optimizer,
            scheduler,
            scaler,
            generator,
            config,
            last_validation_metrics,
            best_epoch,
            best_map,
            best_fi_mae,
            detection_reference_map,
            criterion=criterion,
        )
        if improved_best:
            _save_checkpoint(
                output_dir / "best.pt",
                epoch,
                model,
                optimizer,
                scheduler,
                scaler,
                generator,
                config,
                last_validation_metrics,
                best_epoch,
                best_map,
                best_fi_mae,
                detection_reference_map,
                criterion=criterion,
            )
        print(summary, flush=True)
        print(
            f"Saved last.pt (epoch {epoch})"
            + (f" | best.pt (epoch {best_epoch}, mAP50-95={best_map:.4f})" if best_epoch else ""),
            flush=True,
        )
        if should_stop:
            print(
                f"Early stopping at epoch {epoch}: {early_stopping_config['monitor']} "
                f"did not improve for {early_stopping_config['patience']} validation checks. "
                f"Best monitored value={early_stop_best_value:.6f}.",
                flush=True,
            )
            break

    print(f"Training complete. Results and plots: {output_dir}", flush=True)


if __name__ == "__main__":
    main()
