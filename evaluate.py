import argparse

import torch
from torch.utils.data import DataLoader

from config import load_config, resolve_path
from data.collate import collate_fn
from data.dataset import FatigueFaceDataset
from data.transforms import ResizeNormalize
from engine.evaluator import evaluate_model
from engine.plots import load_class_names
from losses import build_loss
from models import build_model


def main():
    parser = argparse.ArgumentParser(description="Evaluate a configured detection experiment.")
    parser.add_argument("--config", required=True, help="Path to the experiment YAML.")
    args = parser.parse_args()

    config = load_config(args.config)
    runtime = config["runtime"]
    data_config = config["data"]
    optimization = config["optimization"]
    amp_dtype_name = optimization.get("amp_dtype", "bfloat16").lower()
    amp_dtypes = {"float16": torch.float16, "fp16": torch.float16, "bfloat16": torch.bfloat16, "bf16": torch.bfloat16}
    if amp_dtype_name not in amp_dtypes:
        raise ValueError("optimization.amp_dtype must be float16/fp16 or bfloat16/bf16.")
    amp_dtype = amp_dtypes[amp_dtype_name]
    evaluation = config["evaluation"]
    checkpoint_config = config["checkpoint"]
    run_dir = resolve_path(checkpoint_config.get("resume_from") or checkpoint_config["output_dir"])
    device_name = runtime["device"]
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)

    model_config = config["model"].copy()
    model_name = model_config.pop("name")
    channels_last = optimization["channels_last"] and device.type == "cuda"
    model = build_model(model_name, **model_config).to(
        device,
        memory_format=torch.channels_last if channels_last else torch.contiguous_format,
    )
    checkpoint_path = evaluation["checkpoint"]
    if checkpoint_path is None:
        checkpoint_path = run_dir / "best.pt"
        if not checkpoint_path.exists():
            checkpoint_path = run_dir / "last.pt"
    else:
        checkpoint_path = resolve_path(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])

    dataset_root = resolve_path(data_config["root"])
    dataset = FatigueFaceDataset(
        dataset_root,
        evaluation["split"],
        ResizeNormalize(data_config["image_size"], fill=data_config["padding_value"]),
    )
    loader = DataLoader(
        dataset,
        batch_size=data_config["batch_size"],
        shuffle=False,
        num_workers=data_config["num_workers"],
        pin_memory=data_config["pin_memory"] and device.type == "cuda",
        collate_fn=collate_fn,
        persistent_workers=data_config["persistent_workers"] and data_config["num_workers"] > 0,
        prefetch_factor=data_config["prefetch_factor"] if data_config["num_workers"] > 0 else None,
    )
    loss_config = config["loss"].copy()
    loss_name = loss_config.pop("name")
    criterion = build_loss(loss_name, **loss_config).to(device)
    if checkpoint.get("criterion") is not None:
        criterion.load_state_dict(checkpoint["criterion"])
    class_names = load_class_names(dataset_root, model_config["num_classes"])
    output_dir = run_dir / f"evaluation_{evaluation['split']}"
    amp_enabled = optimization["amp"] and device.type == "cuda"
    if amp_enabled and amp_dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        print("CUDA does not support BF16; disabling AMP for numerical stability.", flush=True)
        amp_enabled = False
    results = evaluate_model(
        model,
        loader,
        criterion,
        device,
        model.out_strides,
        model_config["num_classes"],
        evaluation,
        class_names,
        output_dir=output_dir,
        plots_enabled=config["plots"]["enabled"],
        max_plot_batches=config["plots"]["max_val_batches"],
        log_interval=config["logging"]["batch_interval"],
        amp_enabled=amp_enabled,
        channels_last=channels_last,
        amp_dtype=amp_dtype,
    )
    print(
        f"\nExperiment: {config['experiment']['name']} | split={evaluation['split']} "
        f"| checkpoint={checkpoint_path} | images={len(dataset)}\n"
        f"Precision={results['precision']:.4f} | Recall={results['recall']:.4f} "
        f"| mAP50={results['map50']:.4f} | mAP50-95={results['map50_95']:.4f}\n"
        f"Detection loss={results['detection']:.4f} (box={results['box_regression']:.4f}, "
        f"cls={results['classification']:.4f}) | FI loss={results['fatigue_index']:.4f} "
        f"| FI MAE={results['fi_mae']} (n={results['valid_fi_count']})\n"
        f"Per-class: {results['per_class']}\n"
        f"Artifacts: {output_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
