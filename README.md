# HiFUNet

**HiFUNet** is a high-resolution, U-shaped multi-task face detector and driver-fatigue regression network. Its modular encoder registry supports multiple lightweight backbones (`MobileNetV4-Conv-S`, `EMOv2-5M`, `EfficientFormerV2-S1`, `RepViT-M1.1`, and `MobileOne-S0/S1/S2`) returning C2–C5 features at strides 4/8/16/32; its Hierarchical Multi-Scale Feature Fusion Decoder (**HMFD**) fuses those features into P2–P5 detection maps with configurable skip attention, upsampling (`bilinear` or `DySample`), and optional bidirectional BiFPN fusion. The FI branch samples each detected face from P2 and predicts a continuous face-level fatigue index.

The separate HRNet-W18 + HRFPN model remains available as a reference. See [EXPERIMENT_MATRIX.md](docs/EXPERIMENT_MATRIX.md) for the full comparative, ablation (`A0–A4`, `S1–S3`), and edge deployment benchmark suite, including the self-developed **`HiFUNet-Tiny`** and **`HiFUNet-Full`** profiles.

> This is an active research implementation. Its detector decoder, NMS, and AP evaluator are intentionally compact research code; they provide consistent comparisons across this repository's experiments, but are not a drop-in reproduction of Ultralytics or COCO evaluation.

## Research setup

```text
                                 ┌─ shared anchor-free head (P2–P5) → face class + box
image → Backbone (C2–C5) → HMFD ─┤
                                 └─ P2 + predicted face RoI → eye/mouth maps → FI score
```

| Model | Encoder | Decoder / neck | Outputs |
| --- | --- | --- | --- |
| HiFUNet (Baseline / Backbones) | `mobilenetv4`, `emov2_5m`, `efficientformerv2_s1`, `repvit_m1_1`, `mobileone_s1/s2` | HMFD: identity-initialized P2/P3 skip gates + C5→C2 DSConv fusion | Shared anchor-free P2–P5 detections and per-face FI |
| HiFUNet-Tiny / HiFUNet-Full (Ours) | Configurable `MobileOne` (`[2,8,6,1]` / `[2,8,10,1]`) | HMFD + `DySample` + `CA` / `SimAM` + weighted `BiFPN` | Parameter-efficient (`4.56M`/`4.51M` deploy) & full-capacity (`6.25M`/`6.18M` deploy) detection + FI |
| HRNet reference | HRNet-W18 | HRFPN | Reference P2–P6 detections and optional per-face FI |

The FI head samples face RoIs from the stride-4 fused feature. Its regression loss is masked by `fi_valid`; detection-only configurations do not instantiate the FI head. The staged FI profile also predicts eye and mouth region maps from each face RoI, uses those maps to pool local descriptors for FI, and supervises the maps from valid MediaPipe landmarks.

## Architecture

![HiFUNet MobileNetV4 U-shaped architecture](docs/figures/hifunet_lite_unet_paperstyle.png)

The HiFUNet implementation returns encoder features C2–C5 at strides 4, 8, 16, and 32. Its decoder refines C5 and upsamples through C4, C3, and C2 with lateral concatenation, yielding P5–P2. **The default HiFUNet always enables semantic attention gates on the P2/P3 encoder skips.** They use decoder context to spatially reweight local skip features and are identity-initialized (`2 × sigmoid(0) = 1`) so the first forward pass preserves feature scale while the gates learn. Disabling them is reserved for a named no-gate ablation; it is not the default model. Coordinate Attention remains a separate optional experiment. In FI configurations, the P2 RoI head also predicts supervised eye/mouth region maps, pools local descriptors with those maps, and uses the same prediction path at inference with detector-predicted boxes. A CPU structural smoke at 640×640 counted 1,238,984 parameters for detection-only and 1,319,307 with FI; each count includes the corresponding full detector, while the MobileNetV4 classification-only tail is omitted by design. These figures do not predict accuracy or device latency.

MobileNetV4-Conv-S is implemented directly in PyTorch in `models/hifunet/backbone/mobilenetv4.py`; the UIB block schedule follows the published Conv-S specification. It has no `timm` runtime dependency. The staged MobileNetV4 profile loads the public ImageNet-1k Conv-S checkpoint, maps its encoder weights into this native implementation, and applies ImageNet input normalization. Pretrained download or key-mapping failures stop initialization instead of silently falling back to Kaiming weights. The previous HRNet-based HiFUNet checkpoints have a different state-dict structure and must not be resumed into this architecture.

## Repository layout

```text
fatigue_detection/
├── calibrate/          # YOLO audit, FI construction, held-out validation
│   └── build_dataset.py # YAML-driven baseline-to-auxiliary dataset builder
├── configs/            # Experiment configs, calibration config, and full template
├── data/               # YOLO dataset and synchronized image/box transforms
├── engine/             # Training and evaluation loops
├── losses/             # Detection and multi-task losses
├── models/
│   ├── hifunet/        # Configurable encoder, HMFD decoder, and heads
│   └── hrnet/          # HRNet reference backbone, HRFPN, and heads
├── config.py           # YAML loading and project-relative path resolution
├── train.py            # YAML-only training entry point
├── evaluate.py         # YAML-only evaluation entry point
├── test.py             # Tensor-shape inspection entry point
├── requirements.txt
└── requirements-calibrate.txt
```

## Environment

Use Python with a PyTorch build that matches the target CPU/CUDA environment. Install the remaining training dependencies with:

```bash
python -m pip install -r requirements.txt
```

FI annotation additionally uses MediaPipe Tasks Vision:

```bash
python -m pip install -r requirements-calibrate.txt
```

The configured landmark model is `face_landmarker_float16_v1.task`. Its official model asset is hosted by Google at [Face Landmarker float16 model](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task); the MediaPipe repository uses the same asset URL in its [Face Landmarker documentation](https://github.com/google-ai-edge/mediapipe/blob/master/mediapipe/tasks/web/vision/README.md). The model file belongs in the workspace data directory and is excluded from Git.

## Dataset format

The input is a standard YOLO detection dataset:

```text
dataset/
├── data.yaml
├── images/{train,val,test}/
└── labels/{train,val,test}/
```

`data.yaml` must map integer class IDs to names. Label rows retain the standard YOLO form `class_id cx cy width height` with normalized coordinates. The configured class-to-ordinal map is `awake → 0`, `drowsy → 1`.

FI construction copies the original `images/`, `labels/`, and `data.yaml` into the output dataset and adds:

```text
auxiliary/
├── face_annotations.jsonl  # one row per YOLO face instance
└── fi_config.json         # fitted train-only normalization and fusion values
```

Each annotation row keeps the image/split and YOLO face identity, class and box, and adds MediaPipe landmarks, geometric measurements, landmark validity, and FI. The calibrator fits robust statistics, non-negative fusion weights, and output quantiles from valid **training** annotations; validation and test data use those fixed values.

### Build FI annotations from a YOLO baseline

The sample builder configuration points to the workspace baseline dataset, the MediaPipe model asset, and the generated auxiliary dataset. Paths in YAML are resolved relative to this project directory. Edit `configs/build_fatigue_dataset.yaml` when your dataset or model asset uses a different location.

```bash
python -m calibrate.build_dataset --config configs/build_fatigue_dataset.yaml
```

The script prints per-image progress. When the output root already contains a YOLO dataset, it preserves `images/`, `labels/`, and `data.yaml` and regenerates the auxiliary annotation files.

The same calibration package also exposes reusable functions for source-dataset auditing, geometry extraction, FI fitting, and held-out rank-correlation validation. See `calibrate/__init__.py` for the public API.

Calibration settings are in `configs/build_fatigue_dataset.yaml`:

| YAML key | Meaning |
| --- | --- |
| `source_root` | Original YOLO baseline dataset |
| `output_root` | YOLO dataset with generated auxiliary labels |
| `landmarker_model` | MediaPipe `.task` model file |
| `target_map` | Ordered class values used to fit the continuous FI |
| `crop_padding` | Relative padding around each YOLO face box before landmark inference |

## Experiments

The four YAML profiles provide detection-only and detection + FI training for each architecture. HiFUNet's default includes identity-initialized P2/P3 semantic skip-attention gates in both detection profiles; its FI profile also supervises eye/mouth region maps. The four-stage HiFUNet YAML is an additional staged-training profile. A no-gate model is an ablation control, not the default HiFUNet baseline. Align epoch counts and other settings before treating architecture comparisons as strict ablations. HiFUNet uses the handwritten MobileNetV4-Conv-S-style encoder with a 64-channel depthwise-separable decoder. The HRNet files remain the independent HRNet-W18 + HRFPN reference profiles.

| Experiment | Config | FI head/loss | Checkpoint directory |
| --- | --- | --- | --- |
| HiFUNet, detection only | `configs/hifunet_detection.yaml` | disabled | `.data/runs/fatigue_hifunet_attention/hifunet_detection` |
| HiFUNet, detection + FI | `configs/hifunet_detection_fi.yaml` | eye/mouth region-supervised | `.data/runs/fatigue_hifunet_attention/hifunet_detection_fi` |
| HiFUNet staged, FI + eye/mouth supervision | `configs/hifunet_detection_fi_staged.yaml` | enabled, region-guided | `.data/runs/fatigue_hifunet_staged/hifunet_detection_fi` |
| HRNet, detection only | `configs/hrnet_detection.yaml` | disabled | `.data/runs/fatigue_4way_augmented/hrnet_detection` |
| HRNet, detection + FI | `configs/hrnet_detection_fi.yaml` | enabled | `.data/runs/fatigue_4way_augmented/hrnet_detection_fi` |

Run from the project root. The CLI takes the config path; dataset, training, runtime, and checkpoint settings come from that YAML:

```bash
python train.py --config configs/hifunet_detection.yaml
python train.py --config configs/hifunet_detection_fi.yaml
python train.py --config configs/hifunet_detection_fi_staged.yaml
python train.py --config configs/hrnet_detection.yaml
python train.py --config configs/hrnet_detection_fi.yaml
```

Training prints an Ultralytics-style live progress bar with batch throughput, ETA, box/classification/FI/eye/mouth losses, positive assignments, image size, learning rate, and GPU memory. Each epoch ends with validation and reports precision, recall, mAP50, mAP50-95, validation loss components, and FI MAE when enabled. YAML-configured augmentation is applied only to training samples; it transforms landmarks together with boxes when `data.landmarks.enabled: true`. Validation and standalone evaluation use deterministic resize-and-pad preprocessing. Landmark arrays are loaded for FI profiles that supervise eye/mouth attention maps. The staged profile uses 20 detection warm-up epochs, 5 FI/region-head warm-up epochs, 15 local-adaptation epochs, and 10 joint epochs; its early stopping begins in the final stage. New HiFUNet runs use separate baseline and staged checkpoint directories; the existing HRNet run directories are unchanged.

Validation during training and standalone `evaluate.py` use the same prediction path for both `val` and `test`: decode and suppress detector outputs, apply `evaluation.confidence_threshold`, then estimate FI from each predicted face box. Ground-truth boxes are used for detection loss/metrics and for IoU matching when calculating FI metrics; they are not passed into the FI head. Consequently, FI MAE includes face-localization errors and reflects the model's inference behavior. Validation previews display predicted FI beside each retained detection.

`last.pt` is overwritten after each completed epoch, and `best.pt` is updated under the configured selection rule. Baseline runs select by validation mAP50-95. The staged FI profile selects the lowest FI MAE among checkpoints whose detection mAP50-95 remains within the configured non-inferiority margin of the detection warm-up reference. Early stopping starts only in the final stage and monitors `val/fi_mae`. The run keeps these two fixed checkpoint files and does not create historical `epoch_*.pt` snapshots. `last.pt` contains the model, optimizer, scheduler, AMP scaler, random-number states, current epoch, and best-checkpoint metadata. On resume, stage and early-stopping state are reconstructed from the epoch and retained `results.csv` rows.

The staged training YAMLs set `checkpoint.resume_from` to the same directory as `checkpoint.output_dir`. Running the same command therefore resumes from `last.pt` when one exists; if this is a new output directory with no `last.pt`, the trainer reports that fact and starts a fresh run. On resume it restores training state and retained `results.csv` rows in that directory. To continue a different run directory, set both fields to that directory. For example:

```yaml
checkpoint:
  output_dir: ../../.data/runs/fatigue_4way_augmented/hrnet_detection_fi
  resume_from: ../../.data/runs/fatigue_4way_augmented/hrnet_detection_fi
```

Then run the same command:

```bash
python train.py --config configs/hrnet_detection_fi.yaml
```

Resume starts at the epoch after the one recorded in `last.pt`; if interruption happened during an epoch, that incomplete epoch is run again. Existing result rows are retained, and any rows beyond the latest completed checkpoint are trimmed before training continues. New checkpoints also restore the data-loader and framework random states. Older checkpoints without those states still resume model/optimizer/scheduler state, but their sample order is not exactly reproducible.

Each run writes its artifacts under `checkpoint.output_dir`:

| Artifact | Contents |
| --- | --- |
| `results.csv` | Per-epoch train/validation losses, FI MAE, precision, recall, mAP50, mAP50-95, and learning rate |
| `per_class_metrics.csv` | Latest per-class P/R, AP50, mAP50-95, GT count, and detection count |
| `results.png` | Loss, precision/recall, mAP, FI MAE, and learning-rate curves |
| `labels.jpg` | Class counts, normalized box-center heatmap, and width/height scatter |
| `box_distribution.png` | Normalized box-width × box-height density |
| `batch_000.png`, `batch_001.png`, … | Annotated training batches from epoch 1, including class and valid FI values |
| `confusion_matrix.png` | Latest validation confusion matrix with background false-positive/false-negative row/column |
| `val_batch_000_labels.png`, `val_batch_000_pred.png`, … | Latest validation ground-truth and predicted boxes |
| `best.pt`, `last.pt` | Best validation checkpoint and final-epoch checkpoint |

Precision and recall are macro-averaged over classes present in the evaluated split at IoU 0.50 and `evaluation.confidence_threshold`. AP uses score-ranked detections after NMS and 101-point interpolated precision; mAP50 averages class AP at IoU 0.50, while mAP50-95 averages AP over `evaluation.iou_thresholds` (the default is 0.50–0.95 in 0.05 steps). The confusion matrix uses one-to-one IoU matching at its configured IoU threshold and the same fixed confidence threshold. These definitions and thresholds are stored in the experiment YAML. Standalone evaluation writes plots and previews into `evaluation_<split>/` under the run directory.

To evaluate the configured checkpoint, keep `evaluation.checkpoint: null` to load `best.pt` (falling back to `last.pt`); set `evaluation.split` to `val` or `test` in the YAML:

```bash
python evaluate.py --config configs/hifunet_detection_fi.yaml
```

Use validation results for experiment selection. Run the test split after choosing the final checkpoint by changing the YAML `evaluation.split` to `test`.

## Configuration reference

`configs/.config.example` is a complete, commented YAML template. It lists all configuration sections and the supported alternatives, including optional landmark supervision and staged training. Copy it to a new `.yaml` file and edit the values; the five experiment YAMLs are runnable profiles.

| YAML key | Meaning | Supported values / notes |
| --- | --- | --- |
| `experiment.name` | Run identifier in logs/checkpoint metadata | Free-form string |
| `runtime.device` | Compute device | `auto`, `cpu`, `cuda` |
| `runtime.seed` | Python, NumPy, PyTorch, and loader seed | Integer |
| `runtime.deterministic` | cuDNN deterministic mode | `true` or `false` |
| `model.name` | Registered model | `hifunet`, `hrnet` |
| `model.backbone` | HiFUNet encoder registry key | `mobilenetv4`, `mobileone`, `mobileone_s0/s1/s2`, `efficientformerv2_s1`, `emov2_5m`, `repvit_m1_1` |
| `model.num_classes` | Detection classes | Must match `data.yaml` |
| `model.backbone_width_mult` | MobileNetV4-Conv-S encoder width multiplier | HiFUNet + MobileNetV4 only; e.g. `1.0`, `0.75`, `0.5` |
| `model.stage_depths`, `model.widths` | MobileOne stage block counts and channel multipliers | Used for pruned variants such as `HiFUNet-Tiny` (`[2, 8, 6, 1]`) while keeping exact prefix pretrained weights |
| `model.fusion_channels` | HiFUNet decoder, detection head, and FI feature width | HiFUNet only; profile default is `64` |
| `model.head_channels` | Optional detection/FI head feature width override | Defaults to `fusion_channels` |
| `model.neck_channels` | HRFPN feature width | HRNet only |
| `model.num_levels` | HRFPN output levels | HRNet only |
| `model.roi_size` | FI RoI sampling resolution | Used when `with_fi: true` |
| `model.norm_eval` | Keep backbone BatchNorm layers in eval mode | `true` or `false`; HiFUNet profiles use `false` when fine-tuning |
| `model.with_fi` | Instantiate the FI head | `false` for detection; `true` for detection + FI |
| `model.skip_attention` | Enable identity-initialized semantic skip gates | HiFUNet default: `true`; `false` only for ablation |
| `model.skip_attention_levels` | Encoder skip levels to gate | Default `[P2, P3]`; gates require `skip_attention: true` |
| `model.coordinate_attention_levels` | Add Coordinate Attention after selected decoder outputs | Empty or e.g. `[P2, P3]`; HiFUNet only |
| `model.eca_levels`, `model.simam_levels` | Optional ECA / parameter-free SimAM refinement on decoder levels | Empty or e.g. `[P2]`; HiFUNet only |
| `model.upsample_type`, `model.upsample_levels` | HMFD upsampling operator and active transitions | `bilinear` or `dysample`; `upsample_levels` defaults to `[P2, P3, P4]` |
| `model.dysample_groups`, `model.dysample_style`, `model.dysample_dyscope` | DySample point-sampling options | `groups=4`, `style=lp\|pl`, `dyscope=true\|false` |
| `model.fusion_mode`, `model.bidirectional_fusion` | HMFD cross-scale fusion strategy | `concat` or `weighted` (`FastNormalizedFusion`); `bidirectional_fusion` adds P2→P5 path |
| `model.use_region_attention` | Predict eye/mouth RoI maps and use them in FI pooling | HiFUNet FI default: `true`; requires `data.landmarks.enabled` for supervised maps |
| `model.fi_coordinate_attention` | Apply Coordinate Attention inside the 14×14 FI RoI encoder | `true` or `false`; HiFUNet FI only |
| `data.landmarks.enabled` | Load 478-point MediaPipe annotations | `true` only for region-supervised runs |
| `data.landmarks.format` | Landmark coordinate format | `mediapipe_478_xy_norm` |
| `data.root` | YOLO plus auxiliary-label dataset root | Absolute path or project-relative path |
| `data.image_size` | Square letterbox target size | Integer pixels |
| `data.padding_value` | Letterbox fill value | Integer in the image range |
| `data.train_split` | Training split directory | Usually `train` |
| `data.batch_size` | Images per batch | Positive integer |
| `data.num_workers` | DataLoader worker processes | Non-negative integer |
| `data.persistent_workers` | Keep worker processes alive between epochs | Effective when `num_workers > 0` |
| `data.prefetch_factor` | Batches prefetched per worker | Positive integer; used with workers |
| `data.shuffle` | Shuffle training samples | `true` or `false` |
| `data.pin_memory` | Pin batches for CUDA transfer | `true` or `false`; effective on CUDA |
| `data.drop_last` | Drop incomplete final batch | `true` or `false` |
| `data.augmentation.enabled` | Enable training-only image augmentation | `true` or `false`; evaluation remains deterministic |
| `data.augmentation.horizontal_flip` | Probability of horizontal reflection | `[0, 1]`; boxes and loaded landmarks are reflected with the image |
| `data.augmentation.affine.probability` | Probability of applying geometric augmentation | `[0, 1]` |
| `data.augmentation.affine.degrees` | Maximum absolute rotation angle | Degrees |
| `data.augmentation.affine.scale` | Uniform image scale range | `[minimum, maximum]`, both positive |
| `data.augmentation.affine.translate` | Maximum horizontal/vertical shift | Fraction of image size; scalar or `[x, y]` |
| `data.augmentation.affine.min_visibility` | Minimum retained box visibility after transform | `[0, 1]`; filtered boxes also remove their FI targets |
| `data.augmentation.color_jitter.probability` | Probability of photometric augmentation | `[0, 1]` |
| `data.augmentation.color_jitter.brightness`, `contrast`, `saturation` | Maximum relative color-factor change | Non-negative scalar; `0.1` means approximately ±10% |
| `data.augmentation.color_jitter.hue` | Maximum hue shift | `[0, 0.5]` as a fraction of HSV hue range |
| `loss.name` | Training objective | `detection`, `multitask` |
| `loss.weighting_mode`, `loss.uncertainty_clamp` | Task balancing mode for multi-task loss | `fixed` or `uncertainty` (learned log-variance clamped to `[-c, c]`) |
| `loss.classification_loss` | Classification term | `focal`, `bce` |
| `loss.focal_alpha`, `loss.focal_gamma` | Focal-loss parameters | Used by `focal` |
| `loss.box_loss` | Box regression term | `smooth_l1`, `iou`, `giou`, `diou`, `ciou`, `eiou` |
| `loss.box_loss_beta` | Smooth L1 transition parameter | Used by `smooth_l1` |
| `loss.fi_weight` | FI regression weight | Used by `multitask` |
| `loss.region_attention_weight` | Eye/mouth map supervision weight | Used by `multitask`; stage weights can override it |
| `loss.eye_landmark_indices`, `loss.mouth_landmark_indices` | FaceMesh points used for region targets | Canonical eye contours and lip contour; verify overlays before training |
| `loss.heatmap_sigma`, `loss.min_valid_points` | Landmark-to-heatmap construction | Positive sigma and point-count threshold |
| `optimization.epochs` | Training epochs | Integer; staged schedule must sum to this value |
| `optimization.detection_noninferiority_drop` | Allowed mAP50-95 drop from detection warm-up | Non-negative margin, e.g. `0.02` |
| `optimization.stages` | Ordered freeze/unfreeze schedule | Each stage defines `name`, `epochs`, `trainable_modules`, `loss_weights`; optional `loss_ramp_epochs`, `lr_multipliers`, `early_stopping` |
| `optimization.early_stopping.enabled` | Enable patience-based stopping | Requires validation to be enabled |
| `optimization.early_stopping.monitor` | Validation CSV metric used for stopping | A result column such as `metrics/mAP50-95`, `val/total_loss`, or `val/fi_mae` |
| `optimization.early_stopping.mode` | Improvement direction | `max` or `min` |
| `optimization.early_stopping.patience` | Consecutive validation checks allowed without improvement | Positive integer |
| `optimization.early_stopping.min_delta` | Minimum change considered an improvement | Non-negative scalar |
| `optimization.early_stopping.start_epoch` | First epoch counted by early stopping | Positive integer |
| `optimization.gradient_clip_norm` | Gradient clipping threshold | `null` disables clipping; otherwise positive value |
| `optimization.amp` | Mixed-precision autocast | Automatically disabled on CPU; BF16 falls back to FP32 on unsupported CUDA |
| `optimization.amp_dtype` | Mixed-precision dtype | `bfloat16` (current profiles) or `float16` |
| `optimization.channels_last` | Use channels-last memory format for convolutions | Applied on CUDA |
| `optimization.optimizer.name` | Optimizer | `adamw`, `adam`, `sgd` |
| `optimization.optimizer.learning_rate` | Initial learning rate | Positive scalar |
| `optimization.optimizer.weight_decay` | Weight decay | Non-negative scalar |
| `optimization.optimizer.betas` | Adam/AdamW momentum coefficients | Two values, e.g. `[0.9, 0.999]` |
| `optimization.optimizer.momentum` | SGD momentum | Used by `sgd` |
| `optimization.optimizer.nesterov` | Enable Nesterov momentum | Used by `sgd` |
| `optimization.scheduler.name` | Learning-rate schedule | `none`, `cosine`, `step` |
| `optimization.scheduler.min_learning_rate` | Cosine schedule floor | Used by `cosine` |
| `optimization.scheduler.step_size`, `gamma` | Step schedule interval and decay | Used by `step` |
| `checkpoint.output_dir` | Checkpoint directory | Absolute path or project-relative path |
| `checkpoint.resume_from` | Run directory to resume | Same as `output_dir`: auto-resume when `last.pt` exists, otherwise start fresh; a different path must contain `last.pt` |
| `evaluation.split` | Evaluation split | `val`, `test` |
| `evaluation.checkpoint` | Checkpoint to load in standalone evaluation | `null` loads `best.pt`, falling back to `last.pt` |
| `evaluation.enabled`, `evaluation.interval` | Run validation during training and its frequency | `true`/`false`; epoch interval |
| `evaluation.confidence_threshold` | Confidence cutoff for P/R and confusion matrix | Default `0.25` |
| `evaluation.map_confidence_threshold` | Candidate floor before NMS/AP ranking | Default `0.001` |
| `evaluation.nms_iou_threshold` | Class-aware NMS IoU | Default `0.6` |
| `evaluation.confusion_iou_threshold` | IoU used to match confusion-matrix pairs | Default `0.5` |
| `evaluation.max_detections`, `evaluation.pre_nms_topk` | Per-image detection caps | Positive integers |
| `evaluation.iou_thresholds` | IoUs averaged for mAP50-95 | Default `[0.50, ..., 0.95]` in steps of `0.05` |
| `logging.batch_interval` | Loss and memory detail refresh interval; progress bar still advances every batch | Default every 10 batches |
| `logging.progress_bar_width` | Fallback progress width when output is not attached to a terminal | Positive integer; interactive terminals resize the bar dynamically |
| `plots.enabled` | Save batch, label, metric, and confusion-matrix plots | `true` or `false` |
| `plots.max_train_batches`, `plots.max_val_batches` | Number of batch preview images saved | Non-negative integers |

Classification and box-loss choices are deliberately kept in the same config so loss ablations can reuse the exact model/data profile. Change one factor at a time when comparing runs.

Optimizer-specific keyword arguments are passed through to the selected PyTorch optimizer. For example, Adam/AdamW accepts `betas`, while SGD accepts `momentum` and `nesterov`; use the keys that match the selected optimizer.

## Losses

`DetectionLoss` uses center-point assignment for the current anchor-free head. Classification supports BCE and Focal. Box regression supports:

| Box loss | Additional signal |
| --- | --- |
| Smooth L1 | Robust LTRB coordinate error; current four-run baseline |
| IoU | Direct box overlap |
| GIoU | Enclosing-box penalty for non-overlapping boxes |
| DIoU | Center-distance penalty |
| CIoU | Center distance and aspect-ratio penalty |
| EIoU | Center distance and separate width/height penalties |

The multi-task loss adds masked Smooth L1 regression on FI-valid face instances. The four initial experiments keep Focal + Smooth L1 fixed; compare GIoU/DIoU/CIoU/EIoU in a later loss ablation.

## Shape inspection

```bash
python test.py --model hifunet --height 256 --width 256
python test.py --model hifunet --height 256 --width 256 --with-fi-roi
python test.py --config configs/hifunet_tiny_staged.yaml
python test.py --config configs/hifunet_full_staged.yaml
```

This utility prints backbone, neck, attention, optional FI tensor shapes, and train/deploy parameter counts without reading the dataset.

## Attribution

The MobileNetV4 encoder block schedule follows the [MobileNetV4 paper](https://www.ecva.net/papers/ECCV2024/papers_ECCV/papers/05647.pdf) and the public [TensorFlow Models Conv-S specification](https://github.com/tensorflow/models/blob/master/official/vision/modeling/backbones/mobilenet.py); the PyTorch implementation here is handwritten and standalone. The HRNet-W18 backbone and HRFPN reference design follow [HRNet-Object-Detection](https://github.com/HRNet/HRNet-Object-Detection). The upstream repository is retained under `.repos/HRNet-Object-Detection`; its MIT license notice is included in `LICENSE`. HMFD and the fatigue/detection heads are implemented in this project.

