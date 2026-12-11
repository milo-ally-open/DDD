import argparse

from config import load_config, resolve_path
from .dataset import build_auxiliary_dataset


def main():
    parser = argparse.ArgumentParser(
        description="Build per-face FI annotations from a YOLO dataset using a YAML config."
    )
    parser.add_argument("--config", required=True, help="Path to the calibration YAML.")
    args = parser.parse_args()

    config = load_config(args.config)
    result = build_auxiliary_dataset(
        source_root=resolve_path(config["source_root"]),
        output_root=resolve_path(config["output_root"]),
        landmarker_model=resolve_path(config["landmarker_model"]),
        target_map=config["target_map"],
        crop_padding=config["crop_padding"],
        progress=lambda message: print(message, flush=True),
    )
    print(
        "Calibration complete: "
        f"{result['annotations']} face annotations, "
        f"{result['valid_landmarks']} valid landmark sets, "
        f"{result['training_calibration_annotations']} train samples used to fit FI.",
        flush=True,
    )


if __name__ == "__main__":
    main()
