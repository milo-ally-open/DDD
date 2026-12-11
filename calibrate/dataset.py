import json
from pathlib import Path
import shutil

from .audit import SPLITS, read_class_names
from .fatigue_index import FatigueIndexCalibrator
from .geometry import FEATURE_ORDER, geometry_from_landmarks


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


def parse_target_map(spec, class_names):
    """Map class IDs to ordered coarse targets, e.g. ``awake=0,drowsy=1``."""
    if isinstance(spec, str):
        by_name = {}
        for item in spec.split(","):
            name, value = item.split("=", 1)
            by_name[name.strip().casefold()] = float(value)
    else:
        by_name = {str(name).strip().casefold(): float(value) for name, value in spec.items()}
    return {
        class_id: by_name[class_name.casefold()]
        for class_id, class_name in class_names.items()
    }


def _read_yolo_rows(label_path, class_names, target_map):
    rows = []
    if not label_path.is_file():
        return rows
    for line in label_path.read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if not fields:
            continue
        class_id = int(fields[0])
        rows.append({
            "class_id": class_id,
            "class_name": class_names[class_id],
            "bbox_xywh_norm": [float(value) for value in fields[1:5]],
            "coarse_target": target_map[class_id],
        })
    return rows


def _face_crop(image, bbox, padding):
    height, width = image.shape[:2]
    cx, cy, box_width, box_height = bbox
    x0 = max(0, int((cx - box_width / 2 - box_width * padding) * width))
    y0 = max(0, int((cy - box_height / 2 - box_height * padding) * height))
    x1 = min(width, int((cx + box_width / 2 + box_width * padding) * width))
    y1 = min(height, int((cy + box_height / 2 + box_height * padding) * height))
    return image[y0:y1, x0:x1], (x0, y0)


def build_auxiliary_dataset(
    source_root,
    output_root,
    landmarker_model,
    target_map="awake=0,drowsy=1",
    crop_padding=0.12,
    progress=None,
):
    """Copy YOLO data and write reusable per-face landmarks and calibrated FI.

    The calibrator is fit only from valid ``train`` annotations. The original
    ``images`` and ``labels`` directories are copied without changing YOLO data.
    ``progress`` may be a callable accepting one status string.
    """
    import cv2
    import mediapipe as mp

    source_root = Path(source_root)
    output_root = Path(output_root)
    landmarker_model = Path(landmarker_model)
    class_names = read_class_names(source_root / "data.yaml")
    coarse_targets = parse_target_map(target_map, class_names)
    if output_root.exists():
        if not (output_root / "data.yaml").is_file():
            raise ValueError("An existing output root must already contain a YOLO data.yaml.")
        for folder in ("images", "labels"):
            if not (output_root / folder).is_dir():
                raise ValueError(f"An existing output root must contain {folder}/.")
    else:
        output_root.mkdir(parents=True)
        shutil.copy2(source_root / "data.yaml", output_root / "data.yaml")
        for folder in ("images", "labels"):
            shutil.copytree(source_root / folder, output_root / folder)

    def report(message):
        if progress is not None:
            progress(message)

    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(landmarker_model)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_faces=1,
    )
    records = []
    with mp.tasks.vision.FaceLandmarker.create_from_options(options) as landmarker:
        for split in SPLITS:
            image_dir = source_root / "images" / split
            label_dir = source_root / "labels" / split
            image_paths = sorted(
                path for path in image_dir.iterdir()
                if path.suffix.lower() in IMAGE_SUFFIXES
            )
            report(f"[{split}] {len(image_paths)} images")
            for image_index, image_path in enumerate(image_paths, start=1):
                image = cv2.imread(str(image_path))
                if image is None:
                    raise ValueError(f"Unable to read image: {split}/{image_path.name}")
                height, width = image.shape[:2]
                image_rows = _read_yolo_rows(
                    label_dir / f"{image_path.stem}.txt", class_names, coarse_targets
                )
                for object_id, row in enumerate(image_rows):
                    crop, (x0, y0) = _face_crop(image, row["bbox_xywh_norm"], crop_padding)
                    points = []
                    if crop.size:
                        result = landmarker.detect(mp.Image(
                            image_format=mp.ImageFormat.SRGB,
                            data=cv2.cvtColor(crop, cv2.COLOR_BGR2RGB),
                        ))
                        landmarks = result.face_landmarks[0] if result.face_landmarks else []
                        points = [
                            [x0 + point.x * crop.shape[1], y0 + point.y * crop.shape[0]]
                            for point in landmarks
                        ]
                    valid = len(points) >= 478
                    if valid:
                        points = points[:478]
                    row.update({
                        "sample_id": f"{split}/{image_path.stem}",
                        "annotation_id": f"{split}/{image_path.stem}#{object_id}",
                        "image_path": f"images/{split}/{image_path.name}",
                        "split": split,
                        "image_width": width,
                        "image_height": height,
                        "landmarks_xy_norm": (
                            [[x / width, y / height] for x, y in points] if valid else None
                        ),
                        "geometry": geometry_from_landmarks(points) if valid else None,
                        "landmark_valid": valid,
                        "fi_value": None,
                    })
                    records.append(row)
                report(f"[{split}] {image_index}/{len(image_paths)} {image_path.name}")

    training_records = [
        row for row in records
        if row["split"] == "train" and row["landmark_valid"]
    ]
    calibrator = FatigueIndexCalibrator().fit(
        [row["geometry"] for row in training_records],
        [row["coarse_target"] for row in training_records],
    )
    for row in records:
        if not row["landmark_valid"]:
            continue
        calibrated = calibrator.transform_one(row["geometry"])
        row["standardized_geometry"] = calibrated["standardized_geometry"].tolist()
        row["fi_raw"] = float(calibrated["fi_raw"])
        row["fi_value"] = float(calibrated["fi_value"])

    auxiliary = output_root / "auxiliary"
    auxiliary.mkdir(exist_ok=True)
    with (auxiliary / "face_annotations.jsonl").open("w", encoding="utf-8") as stream:
        for row in records:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    config = calibrator.to_dict()
    config.update({
        "target_map": coarse_targets,
        "landmark_model": "MediaPipe Face Landmarker, 478 points",
    })
    (auxiliary / "fi_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    valid_count = sum(row["landmark_valid"] for row in records)
    report(f"Built {len(records)} face annotations; {valid_count} have valid landmarks.")
    return {
        "annotations": len(records),
        "valid_landmarks": valid_count,
        "training_calibration_annotations": len(training_records),
        "feature_order": list(FEATURE_ORDER),
        "fi_config": config,
    }
