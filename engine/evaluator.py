import time

import torch
import torch.nn.functional as F

from .detection_metrics import calculate_detection_metrics, decode_detections, detection_confusion_matrix
from .plots import save_confusion_matrix, save_validation_previews
from .progress import make_progress, update_postfix, validation_postfix
from .trainer import _move_targets


def _filter_predictions(predictions, confidence_threshold):
    filtered = []
    for prediction in predictions:
        keep = prediction["scores"] >= confidence_threshold
        filtered.append({key: value[keep] for key, value in prediction.items()})
    return filtered


def _attach_fatigue_index(model, outputs, predictions, images, amp_enabled, amp_dtype):
    feature = outputs["fused_features"][0]
    fi_values = [
        torch.full((len(prediction["boxes"]),), torch.nan, device=feature.device)
        for prediction in predictions
    ]
    if getattr(model, "fatigue_index_head", None) is None:
        for prediction, values in zip(predictions, fi_values):
            prediction["fi_values"] = values.cpu()
        return

    boxes = [prediction["boxes"] for prediction in predictions]
    with torch.autocast(device_type=images.device.type, dtype=amp_dtype, enabled=amp_enabled):
        values, roi_indices = model.predict_fatigue_index(
            feature, boxes, images.shape[-2:]
        )
    for (image_index, detection_index), value in zip(roi_indices.cpu().tolist(), values.float()):
        fi_values[image_index][detection_index] = value
    for prediction, values in zip(predictions, fi_values):
        prediction["fi_values"] = values.detach().cpu()


def _match_boxes_by_iou(predicted_boxes, target_boxes, iou_threshold):
    """Greedily match score-ordered predictions to unique GT boxes, regardless of class."""
    if predicted_boxes.numel() == 0 or target_boxes.numel() == 0:
        return []
    matched_targets = set()
    pairs = []
    for prediction_index, box in enumerate(predicted_boxes):
        top_left = torch.maximum(box[:2], target_boxes[:, :2])
        bottom_right = torch.minimum(box[2:], target_boxes[:, 2:])
        intersection = (bottom_right - top_left).clamp_min(0).prod(dim=1)
        box_area = (box[2:] - box[:2]).clamp_min(0).prod()
        target_area = (target_boxes[:, 2:] - target_boxes[:, :2]).clamp_min(0).prod(dim=1)
        ious = intersection / (box_area + target_area - intersection).clamp_min(1e-9)
        if matched_targets:
            ious[list(matched_targets)] = -1
        best_iou, target_index = ious.max(dim=0)
        target_index = int(target_index)
        if float(best_iou) >= iou_threshold:
            matched_targets.add(target_index)
            pairs.append((prediction_index, target_index))
    return pairs


@torch.no_grad()
def evaluate_model(
    model,
    loader,
    criterion,
    device,
    strides,
    num_classes,
    evaluation_config,
    class_names,
    output_dir=None,
    plots_enabled=True,
    max_plot_batches=2,
    log_interval=1,
    amp_enabled=False,
    channels_last=False,
    amp_dtype=torch.bfloat16,
    progress_width=24,
):
    """Evaluate detection AP/P/R, loss components and optional FI MAE."""
    model.eval()
    loss_names = ("total", "detection", "classification", "box_regression", "fatigue_index")
    sums = None
    fi_absolute_error = 0.0
    fi_count = 0
    batch_count = 0
    all_predictions, all_targets = [], []
    started = time.time()
    total_batches = len(loader)

    progress = make_progress(
        loader,
        total=total_batches,
        desc="val",
        progress_width=progress_width,
    )
    for batch_index, (images, targets) in enumerate(progress):
        memory_format = torch.channels_last if channels_last else torch.contiguous_format
        images = images.to(device, non_blocking=device.type == "cuda", memory_format=memory_format)
        targets = _move_targets(targets, device, non_blocking=device.type == "cuda")
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
            outputs = model(images)

        # Keep low-confidence detections for AP, and use the configured deployment
        # threshold for FI outputs, matching, and FI validation metrics.
        decoded = decode_detections(
            outputs["detection"],
            strides,
            images.shape[-2:],
            confidence_threshold=evaluation_config["map_confidence_threshold"],
            nms_iou_threshold=evaluation_config["nms_iou_threshold"],
            max_detections=evaluation_config["max_detections"],
            pre_nms_topk=evaluation_config["pre_nms_topk"],
        )
        inference_predictions = _filter_predictions(
            decoded, evaluation_config["confidence_threshold"]
        )
        _attach_fatigue_index(
            model, outputs, inference_predictions, images, amp_enabled, amp_dtype
        )

        batch_fi_predictions, batch_fi_targets = [], []
        for prediction, target in zip(inference_predictions, targets):
            pairs = _match_boxes_by_iou(
                prediction["boxes"],
                target["boxes"].detach().cpu(),
                evaluation_config["confusion_iou_threshold"],
            )
            target_fi_valid = target["fi_valid"].detach().cpu()
            target_fi_values = target["fi_values"].detach().cpu()
            for prediction_index, target_index in pairs:
                fi_prediction = prediction["fi_values"][prediction_index]
                if target_fi_valid[target_index] and torch.isfinite(fi_prediction):
                    batch_fi_predictions.append(fi_prediction)
                    batch_fi_targets.append(target_fi_values[target_index])

        if batch_fi_predictions:
            fi_absolute_error += sum(
                abs(float(prediction) - float(target))
                for prediction, target in zip(batch_fi_predictions, batch_fi_targets)
            )
            fi_count += len(batch_fi_predictions)

        if getattr(criterion, "requires_fi", False):
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                detection_losses = criterion.detection_loss(outputs, targets, strides)
            if batch_fi_predictions:
                fi_loss = F.smooth_l1_loss(
                    torch.stack(batch_fi_predictions).to(device),
                    torch.stack(batch_fi_targets).to(device),
                )
            else:
                fi_loss = detection_losses["detection"].new_zeros(())
            losses = {
                **detection_losses,
                "total": detection_losses["detection"] + criterion.fi_weight * fi_loss,
                "fatigue_index": fi_loss,
            }
        else:
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                losses = criterion(outputs, targets, strides)
        detached_losses = {
            name: losses.get(name, losses["total"]).detach().float()
            for name in loss_names
        }
        if sums is None:
            sums = detached_losses
        else:
            for name in loss_names:
                sums[name] = sums[name] + detached_losses[name]
        cpu_targets = [
            {
                "boxes": target["boxes"].detach().cpu(),
                "labels": target["labels"].detach().cpu(),
            }
            for target in targets
        ]
        all_predictions.extend(decoded)
        all_targets.extend(cpu_targets)

        if plots_enabled and output_dir is not None and batch_index < max_plot_batches:
            save_validation_previews(
                images.detach().cpu(),
                cpu_targets,
                inference_predictions,
                class_names,
                output_dir,
                batch_index,
            )
        batch_count += 1
        if (batch_index + 1) % max(log_interval, 1) == 0 or batch_index + 1 == total_batches:
            memory = (
                f"{torch.cuda.max_memory_allocated(device) / 1024**3:.2f}G"
                if device.type == "cuda"
                else "--"
            )
            detections_per_image = sum(len(item["boxes"]) for item in decoded) / max(len(decoded), 1)
            postfix = validation_postfix(
                desc="val",
                total=total_batches,
                loss=float(losses["total"].detach().float().cpu()),
                detections_per_image=detections_per_image,
                memory=memory,
                progress_width=progress_width,
                compact=getattr(progress, "_hifunet_compact", False),
            )
            update_postfix(progress, postfix)
    progress.close()

    summary_values = torch.stack(
        [sums[name] / max(batch_count, 1) for name in loss_names]
    ).cpu().tolist()
    result = dict(zip(loss_names, summary_values))
    result["fi_mae"] = fi_absolute_error / fi_count if fi_count else None
    result["valid_fi_count"] = fi_count
    result.update(
        calculate_detection_metrics(
            all_predictions,
            all_targets,
            num_classes,
            iou_thresholds=evaluation_config["iou_thresholds"],
            confidence_threshold=evaluation_config["confidence_threshold"],
            class_names=class_names,
        )
    )
    result["confusion_matrix"] = detection_confusion_matrix(
        all_predictions,
        all_targets,
        num_classes,
        iou_threshold=evaluation_config["confusion_iou_threshold"],
        confidence_threshold=evaluation_config["confidence_threshold"],
    )
    if plots_enabled and output_dir is not None:
        save_confusion_matrix(result["confusion_matrix"], class_names, output_dir)
    return result
