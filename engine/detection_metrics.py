import math

import torch


def _box_iou(box, boxes):
    if boxes.numel() == 0:
        return boxes.new_empty((0,))
    left_top = torch.maximum(box[:2], boxes[:, :2])
    right_bottom = torch.minimum(box[2:], boxes[:, 2:])
    intersection = (right_bottom - left_top).clamp_min(0).prod(dim=1)
    box_area = (box[2:] - box[:2]).clamp_min(0).prod()
    boxes_area = (boxes[:, 2:] - boxes[:, :2]).clamp_min(0).prod(dim=1)
    return intersection / (box_area + boxes_area - intersection).clamp_min(1e-9)


def _class_aware_nms(boxes, scores, labels, iou_threshold, max_detections):
    kept = []
    for class_id in labels.unique():
        candidates = torch.where(labels == class_id)[0]
        order = candidates[scores[candidates].argsort(descending=True)]
        while order.numel():
            selected = order[0]
            kept.append(selected)
            if len(kept) >= max_detections or order.numel() == 1:
                break
            remaining = order[1:]
            overlaps = _box_iou(boxes[selected], boxes[remaining])
            order = remaining[overlaps <= iou_threshold]
        if len(kept) >= max_detections:
            break
    if not kept:
        return torch.empty((0,), dtype=torch.long, device=boxes.device)
    kept = torch.stack(kept)
    return kept[scores[kept].argsort(descending=True)[:max_detections]]


@torch.no_grad()
def decode_detections(
    predictions,
    strides,
    image_size,
    confidence_threshold=0.001,
    nms_iou_threshold=0.6,
    max_detections=300,
    pre_nms_topk=1000,
):
    """Decode anchor-free LTRB outputs and apply class-aware NMS per image."""
    batch_size = predictions[0]["class_logits"].shape[0]
    image_height, image_width = image_size
    decoded = []
    for batch_index in range(batch_size):
        score_parts, metadata = [], []
        offset = 0
        for level_index, (prediction, stride) in enumerate(zip(predictions, strides)):
            logits = prediction["class_logits"][batch_index].sigmoid()
            num_classes, height, width = logits.shape
            flattened_scores = logits.reshape(-1)
            score_parts.append(flattened_scores)
            metadata.append((level_index, offset, offset + flattened_scores.numel(), num_classes, height, width, stride))
            offset += flattened_scores.numel()

        all_scores = torch.cat(score_parts)
        candidate_count = min(pre_nms_topk, all_scores.numel())
        candidate_scores, candidate_indices = all_scores.topk(candidate_count)
        score_mask = candidate_scores >= confidence_threshold
        candidate_scores = candidate_scores[score_mask]
        candidate_indices = candidate_indices[score_mask]
        boxes_by_level, scores_by_level, labels_by_level = [], [], []

        for level_index, start, end, _, height, width, stride in metadata:
            level_mask = (candidate_indices >= start) & (candidate_indices < end)
            if not level_mask.any():
                continue
            flat_indices = candidate_indices[level_mask] - start
            labels = flat_indices // (height * width)
            locations = flat_indices % (height * width)
            rows = locations // width
            columns = locations % width
            distances = predictions[level_index]["box_distances"][batch_index]
            distances = distances.permute(1, 2, 0).reshape(-1, 4)[locations] * stride
            center_x = (columns.to(distances.dtype) + 0.5) * stride
            center_y = (rows.to(distances.dtype) + 0.5) * stride
            boxes = torch.stack(
                (
                    center_x - distances[:, 0],
                    center_y - distances[:, 1],
                    center_x + distances[:, 2],
                    center_y + distances[:, 3],
                ),
                dim=1,
            )
            boxes[:, [0, 2]] = boxes[:, [0, 2]].clamp(0, image_width)
            boxes[:, [1, 3]] = boxes[:, [1, 3]].clamp(0, image_height)
            valid = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
            boxes_by_level.append(boxes[valid])
            scores_by_level.append(candidate_scores[level_mask][valid])
            labels_by_level.append(labels[valid])

        if not boxes_by_level:
            decoded.append({
                "boxes": torch.empty((0, 4)),
                "scores": torch.empty((0,)),
                "labels": torch.empty((0,), dtype=torch.long),
            })
            continue

        boxes = torch.cat(boxes_by_level)
        scores = torch.cat(scores_by_level)
        labels = torch.cat(labels_by_level)
        keep = _class_aware_nms(boxes, scores, labels, nms_iou_threshold, max_detections)
        decoded.append({
            "boxes": boxes[keep].detach().cpu(),
            "scores": scores[keep].detach().cpu(),
            "labels": labels[keep].detach().cpu(),
        })
    return decoded


def _match_detections(detections, ground_truths, iou_threshold, confidence_threshold=None):
    matched = [torch.zeros(len(boxes), dtype=torch.bool) for boxes in ground_truths]
    true_positives, false_positives = [], []
    for score, image_index, box in detections:
        if confidence_threshold is not None and score < confidence_threshold:
            continue
        gt_boxes = ground_truths[image_index]
        if gt_boxes.numel() == 0:
            true_positives.append(0.0)
            false_positives.append(1.0)
            continue
        overlaps = _box_iou(box, gt_boxes)
        overlaps[matched[image_index]] = -1
        best_iou, best_index = overlaps.max(dim=0)
        if best_iou >= iou_threshold:
            matched[image_index][best_index] = True
            true_positives.append(1.0)
            false_positives.append(0.0)
        else:
            true_positives.append(0.0)
            false_positives.append(1.0)
    return true_positives, false_positives


def _match_detections_all_thresholds(detections, ground_truths, iou_thresholds):
    """Match score-ordered detections for all IoU thresholds in one pass.

    Matching is independent across images, so overlaps can be computed once per
    image and reused for every IoU threshold. Each threshold keeps its own set of
    matched ground-truth boxes, preserving the greedy matching semantics of
    ``_match_detections``.
    """
    threshold_tensor = torch.as_tensor(iou_thresholds, dtype=torch.float32)
    matches = torch.zeros(
        (len(iou_thresholds), len(detections)), dtype=torch.bool
    )
    if not detections:
        return matches

    detections_by_image = {}
    for detection_index, (_, image_index, box) in enumerate(detections):
        detections_by_image.setdefault(image_index, []).append((detection_index, box))

    for image_index, indexed_detections in detections_by_image.items():
        gt_boxes = ground_truths[image_index]
        if gt_boxes.numel() == 0:
            continue

        pred_boxes = torch.stack([box for _, box in indexed_detections])
        left_top = torch.maximum(pred_boxes[:, None, :2], gt_boxes[None, :, :2])
        right_bottom = torch.minimum(pred_boxes[:, None, 2:], gt_boxes[None, :, 2:])
        intersection = (right_bottom - left_top).clamp_min(0).prod(dim=2)
        pred_area = (pred_boxes[:, 2:] - pred_boxes[:, :2]).clamp_min(0).prod(dim=1)
        gt_area = (gt_boxes[:, 2:] - gt_boxes[:, :2]).clamp_min(0).prod(dim=1)
        overlaps = intersection / (
            pred_area[:, None] + gt_area[None, :] - intersection
        ).clamp_min(1e-9)

        matched_gt = torch.zeros(
            (len(iou_thresholds), len(gt_boxes)), dtype=torch.bool
        )
        threshold_rows = torch.arange(len(iou_thresholds))
        for local_index, (detection_index, _) in enumerate(indexed_detections):
            available_overlaps = overlaps[local_index].expand(len(iou_thresholds), -1)
            available_overlaps = available_overlaps.masked_fill(matched_gt, -1)
            best_iou, best_gt_index = available_overlaps.max(dim=1)
            accepted = best_iou >= threshold_tensor
            if accepted.any():
                matches[accepted, detection_index] = True
                matched_gt[threshold_rows[accepted], best_gt_index[accepted]] = True

    return matches


def _average_precision(true_positives, false_positives, ground_truth_count):
    if ground_truth_count == 0:
        return math.nan
    if not true_positives:
        return 0.0
    tp = torch.tensor(true_positives).cumsum(0)
    fp = torch.tensor(false_positives).cumsum(0)
    recall = tp / ground_truth_count
    precision = tp / (tp + fp).clamp_min(1)
    sampled_precision = [
        float(precision[recall >= level].max()) if (recall >= level).any() else 0.0
        for level in torch.linspace(0, 1, 101)
    ]
    return sum(sampled_precision) / len(sampled_precision)


def _class_ap_and_pr(predictions, targets, class_id, iou_thresholds, confidence_threshold):
    ground_truths, detections = [], []
    ground_truth_count = 0
    for image_index, (prediction, target) in enumerate(zip(predictions, targets)):
        gt_boxes = target["boxes"][target["labels"] == class_id]
        ground_truths.append(gt_boxes)
        ground_truth_count += len(gt_boxes)
        selected = prediction["labels"] == class_id
        detections.extend(
            (float(score), image_index, box)
            for box, score in zip(prediction["boxes"][selected], prediction["scores"][selected])
        )
    detections.sort(key=lambda item: item[0], reverse=True)

    matches = _match_detections_all_thresholds(detections, ground_truths, iou_thresholds)
    ap50_index = min(range(len(iou_thresholds)), key=lambda index: abs(iou_thresholds[index] - 0.5))
    # Detections are score-sorted, so lower-confidence boxes come after this prefix
    # and cannot change the greedy matches already made for reportable boxes.
    report_mask = torch.tensor(
        [score >= confidence_threshold for score, _, _ in detections], dtype=torch.bool
    )
    report_true_positives = matches[ap50_index] & report_mask
    tp_count = int(report_true_positives.sum())
    fp_count = int(report_mask.sum()) - tp_count
    precision = tp_count / max(tp_count + fp_count, 1.0)
    recall = tp_count / max(ground_truth_count, 1)

    ap_values = []
    for threshold_index in range(len(iou_thresholds)):
        true_positive_mask = matches[threshold_index]
        true_positives = [1.0 if value else 0.0 for value in true_positive_mask.tolist()]
        false_positives = [0.0 if value else 1.0 for value in true_positives]
        ap_values.append(_average_precision(true_positives, false_positives, ground_truth_count))
    valid_ap = [value for value in ap_values if math.isfinite(value)]
    return {
        "precision": precision,
        "recall": recall,
        "ap50": ap_values[ap50_index] if ap_values else math.nan,
        "map50_95": sum(valid_ap) / len(valid_ap) if valid_ap else math.nan,
        "ground_truths": ground_truth_count,
        "detections": len(detections),
    }


def calculate_detection_metrics(
    predictions,
    targets,
    num_classes,
    iou_thresholds=None,
    confidence_threshold=0.25,
    class_names=None,
):
    iou_thresholds = list(iou_thresholds or [0.5 + 0.05 * index for index in range(10)])
    if not any(abs(float(value) - 0.5) < 1e-8 for value in iou_thresholds):
        iou_thresholds.append(0.5)
    iou_thresholds = sorted(float(value) for value in iou_thresholds)
    names = class_names or {index: str(index) for index in range(num_classes)}
    per_class, included = {}, []
    for class_id in range(num_classes):
        metrics = _class_ap_and_pr(
            predictions,
            targets,
            class_id,
            iou_thresholds,
            confidence_threshold,
        )
        per_class[names.get(class_id, str(class_id))] = metrics
        if metrics["ground_truths"] > 0:
            included.append(metrics)

    if not included:
        return {"precision": 0.0, "recall": 0.0, "map50": 0.0, "map50_95": 0.0, "per_class": per_class}
    return {
        "precision": sum(item["precision"] for item in included) / len(included),
        "recall": sum(item["recall"] for item in included) / len(included),
        "map50": sum(item["ap50"] for item in included) / len(included),
        "map50_95": sum(item["map50_95"] for item in included) / len(included),
        "per_class": per_class,
    }


def detection_confusion_matrix(
    predictions,
    targets,
    num_classes,
    iou_threshold=0.5,
    confidence_threshold=0.25,
):
    """Rows are targets, columns are predictions; last index is background."""
    matrix = torch.zeros((num_classes + 1, num_classes + 1), dtype=torch.int64)
    background = num_classes
    for prediction, target in zip(predictions, targets):
        selected = prediction["scores"] >= confidence_threshold
        pred_boxes = prediction["boxes"][selected]
        pred_labels = prediction["labels"][selected]
        gt_boxes = target["boxes"]
        gt_labels = target["labels"]
        matched_gt, matched_pred = set(), set()
        if gt_boxes.numel() and pred_boxes.numel():
            pairs = []
            for pred_index, box in enumerate(pred_boxes):
                for gt_index, gt_box in enumerate(gt_boxes):
                    iou = float(_box_iou(box, gt_box[None])[0])
                    if iou >= iou_threshold:
                        pairs.append((iou, pred_index, gt_index))
            pairs.sort(reverse=True)
            for _, pred_index, gt_index in pairs:
                if pred_index in matched_pred or gt_index in matched_gt:
                    continue
                matrix[int(gt_labels[gt_index]), int(pred_labels[pred_index])] += 1
                matched_pred.add(pred_index)
                matched_gt.add(gt_index)
        for gt_index, label in enumerate(gt_labels):
            if gt_index not in matched_gt:
                matrix[int(label), background] += 1
        for pred_index, label in enumerate(pred_labels):
            if pred_index not in matched_pred:
                matrix[background, int(label)] += 1
    return matrix
