import json
from pathlib import Path, PurePosixPath

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class FatigueFaceDataset(Dataset):
    """YOLO images and boxes paired with per-face auxiliary FI annotations."""

    IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}

    def __init__(self, root, split, transform=None, load_landmarks=False):
        self.root = Path(root)
        self.split = split
        self.transform = transform
        self.load_landmarks = bool(load_landmarks)
        self.image_dir = self.root / "images" / split
        self.label_dir = self.root / "labels" / split
        self.image_paths = sorted(
            path for path in self.image_dir.iterdir()
            if path.suffix.lower() in self.IMAGE_SUFFIXES
        )

        self.auxiliary_by_image = {}
        annotation_file = self.root / "auxiliary" / "face_annotations.jsonl"
        with annotation_file.open("r", encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                if row["split"] == split:
                    key = PurePosixPath(row["image_path"]).as_posix()
                    self.auxiliary_by_image.setdefault(key, []).append(
                        {
                            "fi_value": row.get("fi_value"),
                            "landmark_valid": row.get("landmark_valid", False),
                            "landmarks_xy_norm": row.get("landmarks_xy_norm") if self.load_landmarks else None,
                        }
                    )

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        image_path = self.image_paths[index]
        image = Image.open(image_path).convert("RGB")
        width, height = image.size
        relative_image_path = f"images/{self.split}/{image_path.name}"
        auxiliary_rows = self.auxiliary_by_image.get(relative_image_path, [])

        label_path = self.label_dir / f"{image_path.stem}.txt"
        boxes = []
        labels = []
        fi_values = []
        fi_valid = []
        landmark_valid = []
        landmarks = []
        landmark_point_valid = []

        if label_path.exists():
            for line in label_path.read_text(encoding="utf-8").splitlines():
                fields = line.split()
                if not fields:
                    continue
                object_index = len(boxes)
                class_id, cx, cy, box_width, box_height = map(float, fields[:5])
                x1 = (cx - box_width / 2) * width
                y1 = (cy - box_height / 2) * height
                x2 = (cx + box_width / 2) * width
                y2 = (cy + box_height / 2) * height
                boxes.append([x1, y1, x2, y2])
                labels.append(int(class_id))

                row = auxiliary_rows[object_index] if object_index < len(auxiliary_rows) else {}
                points_valid = bool(row.get("landmark_valid", False))
                # FI validity is independent from landmark validity: a face can
                # carry a usable scalar label even when its landmarks are absent.
                valid = row.get("fi_value") is not None
                fi_values.append(float(row["fi_value"]) if valid else 0.0)
                fi_valid.append(valid)

                points = np.zeros((478, 2), dtype=np.float32)
                point_valid = np.zeros((478,), dtype=np.bool_)
                normalized_points = row.get("landmarks_xy_norm")
                if self.load_landmarks and points_valid and normalized_points is not None:
                    try:
                        normalized_points = np.asarray(normalized_points, dtype=np.float32)
                        if normalized_points.ndim == 2 and normalized_points.shape[1] >= 2:
                            count = min(len(normalized_points), len(points))
                            xy = normalized_points[:count, :2]
                            finite = np.isfinite(xy).all(axis=1)
                            in_bounds = (
                                (xy[:, 0] >= 0.0)
                                & (xy[:, 0] <= 1.0)
                                & (xy[:, 1] >= 0.0)
                                & (xy[:, 1] <= 1.0)
                            )
                            points[:count, 0] = xy[:, 0] * width
                            points[:count, 1] = xy[:, 1] * height
                            point_valid[:count] = finite & in_bounds
                    except (TypeError, ValueError):
                        pass
                if self.load_landmarks:
                    landmarks.append(points)
                    landmark_point_valid.append(point_valid)
                    landmark_valid.append(points_valid and bool(point_valid.any()))

        target = {
            "boxes": torch.as_tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "labels": torch.as_tensor(labels, dtype=torch.long),
            "fi_values": torch.as_tensor(fi_values, dtype=torch.float32),
            "fi_valid": torch.as_tensor(fi_valid, dtype=torch.bool),
            "image_size": torch.tensor([height, width], dtype=torch.long),
            "sample_id": f"{self.split}/{image_path.stem}",
        }
        if self.load_landmarks:
            target.update(
                {
                    "landmark_valid": torch.as_tensor(landmark_valid, dtype=torch.bool),
                    "landmarks": torch.as_tensor(np.asarray(landmarks), dtype=torch.float32).reshape(-1, 478, 2),
                    "landmark_point_valid": torch.as_tensor(
                        np.asarray(landmark_point_valid), dtype=torch.bool
                    ).reshape(-1, 478),
                }
            )
        if self.transform is not None:
            image, target = self.transform(image, target)
        else:
            array = np.asarray(image, dtype=np.float32) / 255.0
            image = torch.from_numpy(array.copy()).permute(2, 0, 1)
        return image, target
