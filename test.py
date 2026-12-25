import argparse
import copy

import torch

from config import load_config
from models import MODEL_REGISTRY, build_model


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Print HiFUNet tensor shapes, default attention modules, and parameter count."
    )
    parser.add_argument("--height", type=int)
    parser.add_argument("--width", type=int)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--model", choices=tuple(MODEL_REGISTRY), default="hifunet")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--with-fi-roi", action="store_true")
    parser.add_argument("--config", help="Optional YAML whose model section should be inspected.")
    args = parser.parse_args()

    if args.config:
        config = load_config(args.config)
        model_config = dict(config["model"])
        model_name = model_config.pop("name")
        if not args.with_fi_roi:
            args.with_fi_roi = bool(model_config.get("with_fi", False))
        default_size = int(config.get("data", {}).get("image_size", 256))
        args.height = args.height or default_size
        args.width = args.width or default_size
        model = build_model(model_name, **model_config).to(args.device).eval()
    else:
        model_name = args.model
        args.height = args.height or 256
        args.width = args.width or 256
        model = build_model(model_name, with_fi=args.with_fi_roi).to(args.device).eval()
    images = torch.randn(args.batch_size, 3, args.height, args.width, device=args.device)
    face_boxes = None
    if args.with_fi_roi:
        face_boxes = [
            torch.tensor(
                [[0.25 * args.width, 0.2 * args.height, 0.75 * args.width, 0.85 * args.height]],
                device=args.device,
            )
            for _ in range(args.batch_size)
        ]
    with torch.no_grad():
        outputs = model(images, face_boxes=face_boxes)

    print(f"input: {tuple(images.shape)}")
    for group_name in ("backbone_features", "fused_features"):
        features = outputs[group_name]
        print(f"{group_name}:")
        for stride, feature in zip(model.out_strides, features):
            print(f"  stride={stride:<2} shape={tuple(feature.shape)}")
    total_parameters = sum(parameter.numel() for parameter in model.parameters())
    trainable_parameters = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    backbone_cfg = model_config.get("backbone", "default") if args.config else "default"
    backbone_desc = backbone_cfg.get("name", "default") if isinstance(backbone_cfg, dict) else backbone_cfg
    print(f"model: {model_name} (backbone={backbone_desc})")
    print(f"parameters: {total_parameters:,} total / {trainable_parameters:,} trainable")
    backbone = getattr(model, "backbone", None)
    if backbone is not None and hasattr(backbone, "reparameterize"):
        deploy_backbone = copy.deepcopy(backbone).eval()
        deploy_backbone.reparameterize()
        deploy_total = total_parameters - sum(p.numel() for p in backbone.parameters()) + sum(
            p.numel() for p in deploy_backbone.parameters()
        )
        print(f"deploy parameters (after reparameterize): {deploy_total:,}")
    neck = getattr(model, "neck", None)
    skip_gates = getattr(neck, "skip_gates", None)
    ca_blocks = getattr(neck, "coordinate_attention", None)
    eca_blocks = getattr(neck, "eca_attention", None)
    simam_blocks = getattr(neck, "simam_attention", None)
    enabled_skip_levels = sorted(skip_gates.keys()) if skip_gates else []
    print(
        "neck: "
        f"upsample={getattr(neck, 'upsample_type', 'bilinear')}"
        f"({sorted(getattr(neck, 'upsample_levels', ())) or 'none'}) "
        f"fusion={getattr(neck, 'fusion_mode', 'concat')} "
        f"bidirectional={getattr(neck, 'bidirectional_fusion', False)}"
    )
    print(
        "attention: "
        f"skip_gates={enabled_skip_levels or 'off'} "
        f"ca={sorted(ca_blocks.keys()) if ca_blocks else 'off'} "
        f"eca={sorted(eca_blocks.keys()) if eca_blocks else 'off'} "
        f"simam={sorted(simam_blocks.keys()) if simam_blocks else 'off'}"
    )
    fi_head = getattr(model, "fatigue_index_head", None)
    region_attention = getattr(fi_head, "region_attention", None)
    fi_ca = getattr(fi_head, "coord_attention", None)
    if fi_head is not None:
        print(
            "FI head: "
            f"region_attention={'on' if region_attention is not None else 'off'} "
            f"coordinate_attention={'on' if fi_ca is not None else 'off'}"
        )
    print(f"detection levels: {len(outputs['detection'])}")
    if "fi_prediction" in outputs:
        print(f"fatigue_index: {tuple(outputs['fi_prediction'].shape)}")
    if "fi_region_logits" in outputs:
        print(f"eye_mouth_region_logits: {tuple(outputs['fi_region_logits'].shape)}")


if __name__ == "__main__":
    main()
