from collections import Counter
import math
from pathlib import Path
import re

import numpy as np


SPLITS = ("train", "val", "test")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
CLASS_RE = re.compile(r"^\s+(\d+)\s*:\s*([^#]+?)\s*$")


def read_class_names(data_yaml):
    """Read the integer-to-name mapping from a YOLO data.yaml file."""
    names = {}
    in_names = False
    for line in Path(data_yaml).read_text(encoding="utf-8").splitlines():
        if line.strip() == "names:":
            in_names = True
            continue
        if in_names:
            match = CLASS_RE.match(line)
            if match:
                names[int(match.group(1))] = match.group(2).strip().strip("'\" ")
            elif line and not line[0].isspace():
                break
    if not names:
        raise ValueError("Could not read a class mapping from data.yaml.")
    return names


def audit_yolo_dataset(root, class_names=None, splits=SPLITS):
    """Summarize YOLO split/class counts and common annotation-integrity issues."""
    root = Path(root)
    names = class_names or read_class_names(root / "data.yaml")
    class_ids = set(names)
    issue_counts = Counter({
        "missing_label_images": 0,
        "orphan_label_files": 0,
        "empty_label_files": 0,
        "malformed_rows": 0,
        "unknown_class_rows": 0,
        "nonfinite_rows": 0,
        "out_of_range_rows": 0,
        "nonpositive_box_sizes": 0,
        "out_of_frame_boxes": 0,
        "duplicate_rows": 0,
        "zero_byte_images": 0,
    })
    issues = {name: [] for name in issue_counts}
    images_by_split = {}
    labels_by_split = {}
    boxes_by_split = {split: Counter() for split in splits}
    images_by_class_split = {split: Counter() for split in splits}
    box_metrics = {
        class_id: {name: [] for name in ("width", "height", "area", "aspect_ratio")}
        for class_id in class_ids
    }
    centers_x, centers_y = [], []
    valid_box_rows = 0

    def add_issue(name, example):
        issue_counts[name] += 1
        if len(issues[name]) < 12:
            issues[name].append(example)

    for split in splits:
        image_dir = root / "images" / split
        label_dir = root / "labels" / split
        if not image_dir.is_dir() or not label_dir.is_dir():
            raise ValueError(f"Dataset must contain images/{split} and labels/{split}.")
        images = sorted(
            path for path in image_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
        labels = sorted(path for path in label_dir.glob("*.txt") if path.is_file())
        image_stems = {path.stem for path in images}
        label_stems = {path.stem for path in labels}
        images_by_split[split] = len(images)
        labels_by_split[split] = len(labels)

        for stem in label_stems - image_stems:
            add_issue("orphan_label_files", f"{split}/{stem}.txt")
        for image_path in images:
            relative = f"{split}/{image_path.name}"
            if image_path.stat().st_size == 0:
                add_issue("zero_byte_images", relative)
            label_path = label_dir / f"{image_path.stem}.txt"
            if not label_path.is_file():
                add_issue("missing_label_images", relative)
                continue
            lines = [line.strip() for line in label_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            if not lines:
                add_issue("empty_label_files", relative)
                continue
            seen = set()
            image_classes = set()
            for line_number, line in enumerate(lines, start=1):
                example = f"{relative}:{line_number}"
                fields = line.split()
                if tuple(fields) in seen:
                    add_issue("duplicate_rows", example)
                seen.add(tuple(fields))
                if len(fields) != 5:
                    add_issue("malformed_rows", example)
                    continue
                try:
                    class_value = float(fields[0])
                    cx, cy, width, height = map(float, fields[1:])
                except ValueError:
                    add_issue("malformed_rows", example)
                    continue
                if not math.isfinite(class_value) or not class_value.is_integer():
                    add_issue("malformed_rows", example)
                    continue
                class_id = int(class_value)
                if class_id not in class_ids:
                    add_issue("unknown_class_rows", example)
                    continue
                if not all(math.isfinite(value) for value in (cx, cy, width, height)):
                    add_issue("nonfinite_rows", example)
                    continue
                boxes_by_split[split][class_id] += 1
                image_classes.add(class_id)
                if any(value < 0 or value > 1 for value in (cx, cy, width, height)):
                    add_issue("out_of_range_rows", example)
                    continue
                if width <= 0 or height <= 0:
                    add_issue("nonpositive_box_sizes", example)
                    continue
                if (cx - width / 2 < -1e-6 or cy - height / 2 < -1e-6
                        or cx + width / 2 > 1 + 1e-6 or cy + height / 2 > 1 + 1e-6):
                    add_issue("out_of_frame_boxes", example)
                    continue
                box_metrics[class_id]["width"].append(width)
                box_metrics[class_id]["height"].append(height)
                box_metrics[class_id]["area"].append(width * height)
                box_metrics[class_id]["aspect_ratio"].append(width / height)
                centers_x.append(cx)
                centers_y.append(cy)
                valid_box_rows += 1
            for class_id in image_classes:
                images_by_class_split[split][class_id] += 1

    return {
        "images_by_split": images_by_split,
        "label_files_by_split": labels_by_split,
        "boxes_by_split_and_class": {
            split: {names[class_id]: boxes_by_split[split][class_id] for class_id in sorted(class_ids)}
            for split in splits
        },
        "images_with_class_by_split": {
            split: {names[class_id]: images_by_class_split[split][class_id] for class_id in sorted(class_ids)}
            for split in splits
        },
        "valid_box_rows": valid_box_rows,
        "bbox_quantiles_by_class": {
            names[class_id]: {
                metric: (np.percentile(values, [25, 50, 75]).tolist() if values else [None] * 3)
                for metric, values in metrics.items()
            }
            for class_id, metrics in box_metrics.items()
        },
        "bbox_center_histogram": np.histogram2d(
            centers_x, centers_y, bins=24, range=((0, 1), (0, 1))
        )[0].astype(int).tolist(),
        "annotation_quality_issues": dict(issue_counts),
        "issue_examples": issues,
    }
