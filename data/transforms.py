import random

import numpy as np
import torch
from PIL import Image, ImageEnhance


def _probability(value, name):
    value = float(value)
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be in [0, 1].")
    return value


class Compose:
    """Apply image/target transforms in sequence."""

    def __init__(self, transforms):
        self.transforms = list(transforms)

    def __call__(self, image, target):
        for transform in self.transforms:
            image, target = transform(image, target)
        return image, target


class RandomHorizontalFlip:
    """Flip an image and its xyxy boxes together."""

    def __init__(self, probability=0.5):
        self.probability = _probability(probability, "horizontal_flip")

    def __call__(self, image, target):
        if random.random() >= self.probability:
            return image, target

        width = image.width
        image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        target = dict(target)
        boxes = target["boxes"].clone()
        if boxes.numel():
            left = boxes[:, 0].clone()
            boxes[:, 0] = width - boxes[:, 2]
            boxes[:, 2] = width - left
        target["boxes"] = boxes
        landmarks = target.get("landmarks")
        if isinstance(landmarks, torch.Tensor) and landmarks.numel():
            landmarks = landmarks.clone()
            landmarks[..., 0] = width - landmarks[..., 0]
            target["landmarks"] = landmarks
        return image, target


class RandomAffine:
    """Apply a bounded affine transform and keep boxes/auxiliary labels aligned."""

    INSTANCE_FIELDS = (
        "labels", "fi_values", "fi_valid", "landmark_valid",
        "landmarks", "landmark_point_valid",
    )

    def __init__(
        self,
        probability=0.5,
        degrees=5.0,
        scale=(0.9, 1.1),
        translate=0.05,
        min_visibility=0.7,
        fill=114,
    ):
        self.probability = _probability(probability, "affine.probability")
        self.degrees = float(degrees)
        self.scale = tuple(float(value) for value in scale)
        self.translate = (
            (float(translate), float(translate))
            if isinstance(translate, (int, float))
            else tuple(float(value) for value in translate)
        )
        self.min_visibility = float(min_visibility)
        self.fill = int(fill)
        if len(self.scale) != 2 or self.scale[0] <= 0 or self.scale[0] > self.scale[1]:
            raise ValueError("affine.scale must be [minimum, maximum] with 0 < minimum <= maximum.")
        if self.degrees < 0:
            raise ValueError("affine.degrees must be non-negative.")
        if len(self.translate) != 2 or min(self.translate) < 0 or max(self.translate) > 1:
            raise ValueError("affine.translate must be a scalar or [x_fraction, y_fraction] in [0, 1].")
        if not 0.0 <= self.min_visibility <= 1.0:
            raise ValueError("affine.min_visibility must be in [0, 1].")

    def __call__(self, image, target):
        if random.random() >= self.probability:
            return image, target

        width, height = image.size
        angle = random.uniform(-self.degrees, self.degrees)
        scale = random.uniform(*self.scale)
        translate_x = random.uniform(-self.translate[0], self.translate[0]) * width
        translate_y = random.uniform(-self.translate[1], self.translate[1]) * height

        radians = np.deg2rad(angle)
        cosine = float(np.cos(radians))
        sine = float(np.sin(radians))
        center_x, center_y = width / 2.0, height / 2.0

        # PIL expects the inverse map: output pixel -> source pixel.
        inverse_a = cosine / scale
        inverse_b = sine / scale
        inverse_d = -sine / scale
        inverse_e = cosine / scale
        inverse_c = center_x - inverse_a * (center_x + translate_x) - inverse_b * (center_y + translate_y)
        inverse_f = center_y - inverse_d * (center_x + translate_x) - inverse_e * (center_y + translate_y)
        image = image.transform(
            (width, height),
            Image.Transform.AFFINE,
            (inverse_a, inverse_b, inverse_c, inverse_d, inverse_e, inverse_f),
            resample=Image.Resampling.BILINEAR,
            fillcolor=(self.fill, self.fill, self.fill),
        )

        target = dict(target)
        boxes = target["boxes"]
        if not boxes.numel():
            return image, target

        original = boxes.detach().cpu().numpy().astype(np.float32, copy=True)
        corners = np.stack(
            (
                original[:, [0, 1]],
                original[:, [2, 1]],
                original[:, [2, 3]],
                original[:, [0, 3]],
            ),
            axis=1,
        )
        x = corners[..., 0] - center_x
        y = corners[..., 1] - center_y
        transformed_x = center_x + scale * (cosine * x - sine * y) + translate_x
        transformed_y = center_y + scale * (sine * x + cosine * y) + translate_y

        uncut_x1 = transformed_x.min(axis=1)
        uncut_y1 = transformed_y.min(axis=1)
        uncut_x2 = transformed_x.max(axis=1)
        uncut_y2 = transformed_y.max(axis=1)
        uncut_area = np.maximum(uncut_x2 - uncut_x1, 0) * np.maximum(uncut_y2 - uncut_y1, 0)

        clipped = np.stack(
            (
                np.clip(uncut_x1, 0, width),
                np.clip(uncut_y1, 0, height),
                np.clip(uncut_x2, 0, width),
                np.clip(uncut_y2, 0, height),
            ),
            axis=1,
        )
        visible_area = np.maximum(clipped[:, 2] - clipped[:, 0], 0) * np.maximum(
            clipped[:, 3] - clipped[:, 1], 0
        )
        visibility = visible_area / np.maximum(uncut_area, 1e-6)
        keep = (
            (visibility >= self.min_visibility)
            & ((clipped[:, 2] - clipped[:, 0]) >= 1.0)
            & ((clipped[:, 3] - clipped[:, 1]) >= 1.0)
        )
        keep_tensor = torch.as_tensor(keep, dtype=torch.bool, device=boxes.device)

        landmarks = target.get("landmarks")
        point_valid = target.get("landmark_point_valid")
        if isinstance(landmarks, torch.Tensor) and landmarks.shape[:1] == (len(keep),):
            x = landmarks[..., 0] - center_x
            y = landmarks[..., 1] - center_y
            transformed = landmarks.clone()
            transformed[..., 0] = center_x + scale * (cosine * x - sine * y) + translate_x
            transformed[..., 1] = center_y + scale * (sine * x + cosine * y) + translate_y
            in_frame = (
                torch.isfinite(transformed).all(dim=-1)
                & (transformed[..., 0] >= 0)
                & (transformed[..., 0] <= width)
                & (transformed[..., 1] >= 0)
                & (transformed[..., 1] <= height)
            )
            if isinstance(point_valid, torch.Tensor) and point_valid.shape == in_frame.shape:
                point_valid = point_valid & in_frame
            else:
                point_valid = in_frame
            target["landmarks"] = transformed
            target["landmark_point_valid"] = point_valid
            landmark_valid = target.get("landmark_valid")
            if isinstance(landmark_valid, torch.Tensor) and landmark_valid.shape == point_valid.shape[:1]:
                target["landmark_valid"] = landmark_valid & point_valid.any(dim=1)

        target["boxes"] = torch.as_tensor(
            clipped[keep], dtype=boxes.dtype, device=boxes.device
        ).reshape(-1, 4)
        for key in self.INSTANCE_FIELDS:
            value = target.get(key)
            if isinstance(value, torch.Tensor) and value.shape[:1] == (len(keep),):
                target[key] = value[keep_tensor]
        return image, target


class RandomColorJitter:
    """Apply independently sampled brightness/contrast/saturation/hue changes."""

    def __init__(
        self,
        probability=0.8,
        brightness=0.12,
        contrast=0.12,
        saturation=0.08,
        hue=0.02,
    ):
        self.probability = _probability(probability, "color_jitter.probability")
        self.brightness = float(brightness)
        self.contrast = float(contrast)
        self.saturation = float(saturation)
        self.hue = float(hue)
        if not 0 <= self.hue <= 0.5:
            raise ValueError("color_jitter.hue must be in [0, 0.5].")
        if min(self.brightness, self.contrast, self.saturation) < 0:
            raise ValueError("Color-jitter brightness, contrast, and saturation must be non-negative.")

    def __call__(self, image, target):
        if random.random() >= self.probability:
            return image, target

        operations = []
        if self.brightness:
            operations.append((ImageEnhance.Brightness, self.brightness))
        if self.contrast:
            operations.append((ImageEnhance.Contrast, self.contrast))
        if self.saturation:
            operations.append((ImageEnhance.Color, self.saturation))
        random.shuffle(operations)
        for enhancement, amount in operations:
            image = enhancement(image).enhance(random.uniform(max(0.0, 1.0 - amount), 1.0 + amount))

        if self.hue:
            hsv = np.asarray(image.convert("HSV"), dtype=np.uint8).copy()
            shift = int(round(random.uniform(-self.hue, self.hue) * 255))
            hsv[..., 0] = (hsv[..., 0].astype(np.int16) + shift) % 256
            image = Image.fromarray(hsv, mode="HSV").convert("RGB")
        return image, target


class ResizeNormalize:
    """Aspect-preserving resize with centered padding and RGB values in [0, 1]."""

    def __init__(self, size=640, fill=114):
        self.size = (size, size) if isinstance(size, int) else tuple(size)
        self.fill = fill

    def __call__(self, image, target):
        target_height, target_width = self.size
        original_width, original_height = image.size
        scale = min(target_width / original_width, target_height / original_height)
        resized_width = round(original_width * scale)
        resized_height = round(original_height * scale)
        pad_left = (target_width - resized_width) // 2
        pad_top = (target_height - resized_height) // 2

        resized = image.resize(
            (resized_width, resized_height),
            resample=Image.Resampling.BILINEAR,
        )
        canvas = Image.new("RGB", (target_width, target_height), (self.fill,) * 3)
        canvas.paste(resized, (pad_left, pad_top))
        array = np.asarray(canvas, dtype=np.float32) / 255.0
        image_tensor = torch.from_numpy(array.copy()).permute(2, 0, 1)

        target = dict(target)
        boxes = target["boxes"].clone()
        if boxes.numel():
            boxes[:, [0, 2]] = boxes[:, [0, 2]] * scale + pad_left
            boxes[:, [1, 3]] = boxes[:, [1, 3]] * scale + pad_top
        target["boxes"] = boxes

        landmarks = target.get("landmarks")
        point_valid = target.get("landmark_point_valid")
        if isinstance(landmarks, torch.Tensor) and landmarks.numel():
            landmarks = landmarks.clone()
            landmarks[..., 0] = landmarks[..., 0] * scale + pad_left
            landmarks[..., 1] = landmarks[..., 1] * scale + pad_top
            in_frame = (
                torch.isfinite(landmarks).all(dim=-1)
                & (landmarks[..., 0] >= pad_left)
                & (landmarks[..., 0] <= pad_left + resized_width)
                & (landmarks[..., 1] >= pad_top)
                & (landmarks[..., 1] <= pad_top + resized_height)
            )
            if isinstance(point_valid, torch.Tensor) and point_valid.shape == in_frame.shape:
                point_valid = point_valid & in_frame
            else:
                point_valid = in_frame
            target["landmarks"] = landmarks
            target["landmark_point_valid"] = point_valid
            landmark_valid = target.get("landmark_valid")
            if isinstance(landmark_valid, torch.Tensor) and landmark_valid.shape == point_valid.shape[:1]:
                target["landmark_valid"] = landmark_valid & point_valid.any(dim=1)

        target["image_size"] = torch.tensor([target_height, target_width], dtype=torch.long)
        target["scale"] = torch.tensor(scale, dtype=torch.float32)
        target["padding"] = torch.tensor([pad_left, pad_top], dtype=torch.long)
        return image_tensor, target


def build_transforms(image_size, padding_value, augmentation=None):
    """Build a train-only augmentation pipeline and deterministic evaluation transform."""
    resize = ResizeNormalize(image_size, fill=padding_value)
    config = augmentation or {}
    if not config.get("enabled", False):
        return resize, resize

    train_transforms = []
    flip_probability = float(config.get("horizontal_flip", 0.0))
    if flip_probability:
        train_transforms.append(RandomHorizontalFlip(flip_probability))

    affine = config.get("affine", {})
    if float(affine.get("probability", 0.0)):
        train_transforms.append(
            RandomAffine(
                probability=affine.get("probability", 0.5),
                degrees=affine.get("degrees", 0.0),
                scale=affine.get("scale", (1.0, 1.0)),
                translate=affine.get("translate", 0.0),
                min_visibility=affine.get("min_visibility", 0.7),
                fill=padding_value,
            )
        )

    color_jitter = config.get("color_jitter", {})
    if float(color_jitter.get("probability", 0.0)):
        train_transforms.append(
            RandomColorJitter(
                probability=color_jitter.get("probability", 0.8),
                brightness=color_jitter.get("brightness", 0.0),
                contrast=color_jitter.get("contrast", 0.0),
                saturation=color_jitter.get("saturation", 0.0),
                hue=color_jitter.get("hue", 0.0),
            )
        )

    train_transforms.append(resize)
    return Compose(train_transforms), resize
