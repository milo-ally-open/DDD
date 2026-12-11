from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from PIL import Image, ImageDraw, ImageFont


COLORS = [(31, 119, 180), (230, 126, 34), (44, 160, 44), (214, 39, 40), (148, 103, 189)]


def load_class_names(dataset_root, num_classes):
    data_yaml = Path(dataset_root) / "data.yaml"
    with data_yaml.open("r", encoding="utf-8") as stream:
        metadata = yaml.safe_load(stream) or {}
    names = metadata.get("names", {})
    if isinstance(names, list):
        names = dict(enumerate(names))
    return {index: str(names.get(index, names.get(str(index), index))) for index in range(num_classes)}


def _font(size=14):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def _draw_batch(images, targets, class_names, predictions=None, show_score=False):
    images = images.detach().cpu().clamp(0, 1)
    tile_w, tile_h = images.shape[-1], images.shape[-2]
    columns = min(4, len(images))
    rows = (len(images) + columns - 1) // columns
    canvas = Image.new("RGB", (columns * tile_w, rows * tile_h), "white")
    draw = ImageDraw.Draw(canvas)
    font = _font(max(12, tile_w // 48))

    for image_index, tensor in enumerate(images):
        array = (tensor.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        image = Image.fromarray(array)
        image_draw = ImageDraw.Draw(image)
        records = targets[image_index]["boxes"].detach().cpu()
        labels = targets[image_index]["labels"].detach().cpu()
        scores = None
        if predictions is not None:
            records = predictions[image_index]["boxes"]
            labels = predictions[image_index]["labels"]
            scores = predictions[image_index]["scores"]
        for item_index, (box, label) in enumerate(zip(records, labels)):
            class_id = int(label)
            color = COLORS[class_id % len(COLORS)]
            x1, y1, x2, y2 = [float(value) for value in box]
            image_draw.rectangle((x1, y1, x2, y2), outline=color, width=max(2, tile_w // 320))
            caption = class_names.get(class_id, str(class_id))
            if show_score and scores is not None:
                caption += f" {float(scores[item_index]):.2f}"
            if predictions is None:
                fi_values = targets[image_index].get("fi_values")
                fi_valid = targets[image_index].get("fi_valid")
                if fi_values is not None and item_index < len(fi_values) and bool(fi_valid[item_index]):
                    caption += f" FI={float(fi_values[item_index]):.2f}"
            else:
                fi_values = predictions[image_index].get("fi_values")
                if (
                    fi_values is not None
                    and item_index < len(fi_values)
                    and torch.isfinite(fi_values[item_index])
                ):
                    caption += f" FI={float(fi_values[item_index]):.2f}"
            text_box = image_draw.textbbox((x1, y1), caption, font=font)
            image_draw.rectangle(text_box, fill=color)
            image_draw.text((x1, y1), caption, fill="white", font=font)
        left = (image_index % columns) * tile_w
        top = (image_index // columns) * tile_h
        canvas.paste(image, (left, top))
    return canvas


def save_batch_preview(images, targets, class_names, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _draw_batch(images, targets, class_names).save(path)


def save_validation_previews(images, targets, predictions, class_names, output_dir, batch_index):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"{batch_index:03d}.png"
    _draw_batch(images, targets, class_names).save(output_dir / f"val_batch_{suffix.replace('.png', '_labels.png')}")
    _draw_batch(images, targets, class_names, predictions, show_score=True).save(
        output_dir / f"val_batch_{suffix.replace('.png', '_pred.png')}"
    )


def save_label_distribution(dataset_root, output_dir, num_classes, class_names):
    dataset_root, output_dir = Path(dataset_root), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    class_counts = np.zeros(num_classes, dtype=np.int64)
    centers, sizes = [], []
    for split in ("train", "val", "test"):
        label_dir = dataset_root / "labels" / split
        if not label_dir.exists():
            continue
        for label_path in label_dir.glob("*.txt"):
            for line in label_path.read_text(encoding="utf-8").splitlines():
                fields = line.split()
                if len(fields) < 5:
                    continue
                class_id, cx, cy, width, height = map(float, fields[:5])
                class_id = int(class_id)
                if 0 <= class_id < num_classes:
                    class_counts[class_id] += 1
                centers.append((cx, cy))
                sizes.append((width, height))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    labels = [class_names[index] for index in range(num_classes)]
    axes[0].bar(labels, class_counts, color=[np.array(COLORS[i % len(COLORS)]) / 255 for i in range(num_classes)])
    axes[0].set_title("Instances per class")
    axes[0].set_ylabel("Bounding boxes")
    for index, value in enumerate(class_counts):
        axes[0].text(index, value, str(value), ha="center", va="bottom")

    if centers:
        center_array = np.asarray(centers)
        axes[1].hist2d(center_array[:, 0], center_array[:, 1], bins=30, range=[[0, 1], [0, 1]], cmap="Blues")
    axes[1].set_title("Normalized box centers")
    axes[1].set_xlabel("x center")
    axes[1].set_ylabel("y center")
    axes[1].set_xlim(0, 1)
    axes[1].set_ylim(0, 1)
    axes[1].invert_yaxis()

    if sizes:
        size_array = np.asarray(sizes)
        axes[2].scatter(size_array[:, 0], size_array[:, 1], s=5, alpha=0.18, color="#277da1")
    axes[2].set_title("Normalized width × height")
    axes[2].set_xlabel("box width")
    axes[2].set_ylabel("box height")
    axes[2].set_xlim(0, 1)
    axes[2].set_ylim(0, 1)
    axes[2].grid(alpha=0.2)
    fig.suptitle(f"Dataset labels overview · {len(sizes):,} boxes")
    fig.tight_layout()
    fig.savefig(output_dir / "labels.jpg", dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(6, 5))
    if sizes:
        axis.hist2d(size_array[:, 0], size_array[:, 1], bins=40, range=[[0, 1], [0, 1]], cmap="magma")
    axis.set(title="Bounding-box size distribution", xlabel="Normalized width", ylabel="Normalized height")
    fig.tight_layout()
    fig.savefig(output_dir / "box_distribution.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_confusion_matrix(matrix, class_names, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    array = matrix.detach().cpu().numpy().astype(np.float64)
    row_sums = array.sum(axis=1, keepdims=True)
    normalized = np.divide(array, row_sums, out=np.zeros_like(array), where=row_sums != 0)
    names = [class_names[index] for index in range(len(class_names))] + ["background"]
    fig, axis = plt.subplots(figsize=(7, 6))
    image = axis.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
    axis.set_xticks(range(len(names)), names, rotation=35, ha="right")
    axis.set_yticks(range(len(names)), names)
    axis.set_xlabel("Predicted class")
    axis.set_ylabel("True class")
    axis.set_title("Validation confusion matrix (row-normalized)")
    for row in range(array.shape[0]):
        for column in range(array.shape[1]):
            axis.text(column, row, f"{int(array[row, column])}\n{normalized[row, column]:.2f}",
                      ha="center", va="center", color="white" if normalized[row, column] > 0.5 else "black", fontsize=9)
    fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_results_plot(rows, output_dir):
    if not rows:
        return
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    epochs = [row["epoch"] for row in rows]
    fig, axes = plt.subplots(2, 4, figsize=(19, 8))
    series = [
        ("train/total_loss", "Total training loss"),
        ("train/box_loss", "Box regression loss"),
        ("train/classification_loss", "Classification loss"),
        ("train/fatigue_index_loss", "Fatigue-index loss"),
        ("metrics/precision", "Validation precision / recall"),
        ("metrics/mAP50", "Validation mAP"),
        ("val/fi_mae", "Validation FI MAE"),
        ("lr", "Learning rate"),
    ]
    for axis, (key, title) in zip(axes.flat, series):
        values = [row.get(key) for row in rows]
        valid = [
            (epoch, value)
            for epoch, value in zip(epochs, values)
            if value is not None and np.isfinite(float(value))
        ]
        if valid:
            axis.plot([item[0] for item in valid], [item[1] for item in valid], label=key.split("/")[-1])
        validation_key = {
            "train/box_loss": "val/box_loss",
            "train/classification_loss": "val/classification_loss",
            "train/fatigue_index_loss": "val/fatigue_index_loss",
            "train/total_loss": "val/total_loss",
        }.get(key)
        if validation_key:
            validation_values = [
                (row["epoch"], row.get(validation_key))
                for row in rows
                if row.get(validation_key) is not None
                and np.isfinite(float(row[validation_key]))
            ]
            if validation_values:
                axis.plot(
                    [item[0] for item in validation_values],
                    [item[1] for item in validation_values],
                    linestyle="--",
                    label=validation_key.split("/")[-1],
                )
        if key == "metrics/mAP50":
            other = [(row["epoch"], row.get("metrics/mAP50-95")) for row in rows if row.get("metrics/mAP50-95") is not None]
            if other:
                axis.plot([item[0] for item in other], [item[1] for item in other], label="mAP50-95")
        if key == "metrics/precision":
            for metric_key, label in (("metrics/recall", "recall"),):
                other = [(row["epoch"], row.get(metric_key)) for row in rows if row.get(metric_key) is not None]
                if other:
                    axis.plot([item[0] for item in other], [item[1] for item in other], label=label)
        if not valid and key == "val/fi_mae":
            axis.set_visible(False)
            continue
        if not valid and key == "lr":
            axis.set_visible(False)
            continue
        axis.set_title(title)
        axis.set_xlabel("Epoch")
        axis.grid(alpha=0.25)
        axis.legend(loc="best")
    fig.suptitle("Training and validation metrics")
    fig.tight_layout()
    fig.savefig(output_dir / "results.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
