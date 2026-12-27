# AGENTS.md — HiFUNet 疲劳驾驶检测实验中枢指南

本文件是进入本仓库的 AI Agent（含 Codex / GPT 等保守型工程代理）的**工作总纲、进度看板与架构契约**。**动手前必须先反复通读几遍实验总表 [`docs/EXPERIMENT_MATRIX.md`](docs/EXPERIMENT_MATRIX.md)（相对路径：`docs/EXPERIMENT_MATRIX.md`）！** 任何接手实验、模型改造、训练重启或端侧编译的代理，都必须对照 `docs/EXPERIMENT_MATRIX.md` 零差错推进，并在每轮实验完成后**同步更新第 3 节与 `docs/EXPERIMENT_MATRIX.md`！**

---

## 0. 研发最高优先级与科学立场（CRITICAL!! 所有 Agent 必须无条件对齐!!）

> [!CAUTION]
> **先读 `docs/EXPERIMENT_MATRIX.md`，再读两遍 `docs/EXPERIMENT_MATRIX.md`!!**  
> **我们的根本研发目标是让自研模型 `HiFUNet-Full` 与 `HiFUNet-Tiny` 在精度与帕累托前沿上真正胜出!! 既对基线保持绝对公平，也对一切优势保持硬核实证要求!!**

**严格按以下 4 级研发优先级推进，禁止跳过、禁止本末倒置!!**

1. **矩阵一收口（建立可信强基线与精度边界!!）**
   - 完成 `HiFUNet-Tiny`、`MobileOne-S1` 和四组经典骨干（`MobileNetV3-Large`、`PVTv2-B0`、`ShuffleNetV2-x2.0`、`MNASNet-1.3`），具体表格与命令以 **`docs/EXPERIMENT_MATRIX.md`** 为准！
   - **必须维持完全统一的训练协议**（`640×640`、4-Stage、同划分、同评估），建立可信的强基线与精度边界！
2. **矩阵二定位收益来源（单变量拆解，严禁混杂归因!!）**
   - **以 `MobileOne-S2`（`0.8657 / 0.0607`）为起点，依次分析 `A0`、`A2`、`A3`、`A4`**（详见 `docs/EXPERIMENT_MATRIX.md` 第 2 节）！
   - 重点验证 `DySample`、`CA`、`SimAM`、`BiFPN` 和 `uncertainty` 的**实际净贡献**！
   - **必要时必须增加 `fixed` 与 `uncertainty` 的独立对照，严禁把多个变量混在一起做“黑盒打包”!!**
3. **迭代自研模型（以超越基线冠军为硬指标!!）**
   - **果断保留实测正收益模块，坚决淘汰无收益或负收益模块!!**
   - **`HiFUNet-Full` 的硬研发目标：突破 `mAP50-95 > 0.8657`、`FI_MAE < 0.0607`!!**
   - **`HiFUNet-Tiny` 的硬研发目标：优先争取精度与计算/参数成本的综合帕累托优势!!**
4. **矩阵三、四验证端侧优势（用真机实测说话!!）**
   - 对照 **`docs/EXPERIMENT_MATRIX.md` 第 3–4 节**，依次完成重参数化（`reparameterize()`）、量化（`PTQ/QAT`）、静态 `ONNX` 导出与端侧引擎编译！
   - **在同一验证集测精度，再测真实延迟**——用实测结果确定参数量与延迟的帕累托前沿，**绝不用参数量臆测端侧速度!!**

**科学态度准则（MUST FOLLOW!!）**：
- **主动寻找能提升自研模型的结构与训练方案!!** 不要被动接受当前版本落后基线的结果！
- **对基线保持公平，对优势保持证据要求!!** 不篡改基线、不编造结论！
- **浅层通道带宽、特征分辨率与损失权重配比，一律视为“待验证的机制假设”!!** 必须通过 `docs/EXPERIMENT_MATRIX.md` 中的消融与实测数据来证实或证伪！
- **每次决策前、分析数据时、写完结果后，都要再读一遍相对路径 `docs/EXPERIMENT_MATRIX.md` 核对位置与指标!!**

---

## 1. 核心心智模型（Mental Model）

```mermaid
flowchart TB
    IMG["640×640 输入图像"] --> BB["Backbone (C2–C5, stride 4/8/16/32)<br/>单模型单文件 · 注册于 models/hifunet/backbone/"]
    BB --> HMFD["HMFD 解码器 (P2–P5)<br/>SkipAttentionGate + 可选 DySample / CA / ECA / SimAM / BiFPN"]
    HMFD --> DET["Anchor-Free Shared Detection Head (P2–P5)<br/>face box + awake / drowsy cls"]
    HMFD -->|"P2 + Predicted / GT Face RoI (14×14)"| FI["FatigueIndexHead<br/>Eye / Mouth Region Attention + 可选 CA → 连续 FI 分数"]
```

1. **为什么采用 U 形多尺度架构**：小人脸定位与眼口闭合状态高度依赖高分辨率浅层特征（`stride=4` 的 `P2`）。网络通过 **HMFD** 将深层语义逐级回传至 `P2`，并默认在 `P2/P3` 启用身份初始化（`2*sigmoid(0)=1`）的 `SkipAttentionGate` 抑制背景杂波。
2. **双核心实验路线**：
   - **矩阵 1（主对比基准）**：固定 **640×640 输入 + 4-Stage 课程学习**，横向对比轻量 CNN、NAS CNN、混合注意力与纯 ViT 骨干。当前基线冠军为 **`MobileOne-S2`**（`6.192M / 6.116M`，`mAP50-95 = 0.8657`，`FI_MAE = 0.0607`）。
   - **矩阵 2（自研双档与消融）**：围绕 `MobileOne-S2` 深层 `stage3` 参数冗余裁剪出 **`HiFUNet-Tiny`**（`4.564M / 4.511M`）与保留满深度的 **`HiFUNet-Full`**（`6.254M / 6.177M`）。实测 **`HiFUNet-Full`（`mAP50-95 = 0.8325`, `FI_MAE = 0.0629`）** `FI` 表现优秀但检测精度低于原版 `S2`——已定位主要原因为 Neck 一次叠加过多随机初始化层及 `uncertainty` 权重在单任务 Stage 1/2 的尺度漂移，后续需由消融 `A2/A3` 逐项拆解净收益。
3. **三条不可违背的工程铁律**：
   - **配置驱动一切**：一切实验切换仅通过 `configs/*.yaml` 完成；**严禁改动核心训练主线数值逻辑、破坏既有 YAML 默认行为或更改 `results.csv` 列结构**。
   - **先精度、再压缩、后编译与测速**：严禁以参数量等价端侧真机延迟；必须按 [docs/EXPERIMENT_MATRIX.md](docs/EXPERIMENT_MATRIX.md) 矩阵 3–4 走通 `reparameterize()` → `PTQ/QAT` → 静态 `1×3×640×640` ONNX → 算子审计 → 引擎编译 → 同验证集实测。
   - **事实与数据严守溯源**：一切指标与参数量必须直接读自实跑 `results.csv`、`per_class_metrics.csv`、`test.py` 或 `evaluate.py` 输出，严禁估算或臆测。

---

## 2. 仓库代码与 Backbone 严格契约

### 2.1 单模型单文件与接口规范（新增骨干必须逐条遵守）
> **可读性铁律**：`models/hifunet/backbone/` 下**严格保持单模型单文件**，禁止把多个无关模型塞进同一个聚合文件。

每个新增 Backbone 类必须满足：
1. **输出格式**：`forward(images)` 返回 4 元组 `(C2, C3, C4, C5)`，对应 `out_strides = expected_strides = (4, 8, 16, 32)`，并设置 `self.out_channels = (c2, c3, c4, c5)`。
2. **标准参数与属性**：支持 `pretrained`、`checkpoint_path`、`norm_eval`、`normalize_input`、`input_mean`、`input_std`、`strict_checkpoint`、`min_loaded_fraction`、`pretrained_download_retries`，维护 `self.pretrained_loaded: bool`。
3. **归一化与 BN 冻结**：使用 `register_buffer("input_mean", ..., persistent=False)` 与 `input_std`；重写 `train(mode)`，在 `norm_eval=True` 时冻结内部 `BatchNorm`。
4. **内存格式兼容**：训练默认开启 `amp: true (bfloat16)` + `channels_last: true`，**空间张量变换严禁直接调用 `.view()`，统一使用 `.reshape()`**。
5. **注册与冒烟门禁**：在 [models/hifunet/backbone/\_\_init\_\_.py](models/hifunet/backbone/__init__.py) 注册至 `BACKBONE_REGISTRY`，新增 YAML 后必须跑通 `python test.py --config <yaml>` 且通过 CUDA `bfloat16` 前/反向冒烟。

### 2.2 仓库文件地图
| 模块 | 路径 | 职责说明 |
| :--- | :--- | :--- |
| **实验执行矩阵** | [docs/EXPERIMENT_MATRIX.md](docs/EXPERIMENT_MATRIX.md) | 矩阵 1（主对比）、矩阵 2（消融 `A0–A4`, `S1–S3`）、矩阵 3（压缩/ONNX/编译）、矩阵 4（端侧/多种子） |
| **项目说明与模板** | [README.md](README.md) · [configs/.config.example](configs/.config.example) | 架构概览、产物清单与全量 YAML 参数字典 |
| **运行入口** | [train.py](train.py) · [evaluate.py](evaluate.py) · [test.py](test.py) | 4-Stage 课程训练与 `last.pt` 断点续训、独立评测、结构与部署参数自检 |
| **独立骨干模块** | [models/hifunet/backbone/](models/hifunet/backbone/__init__.py) | `mobilenetv4.py`, `mobileone.py`, `repvit.py`, `emov2.py`, `efficientformerv2.py`, `shufflenetv2.py`, `mobilenetv3.py`, `mnasnet.py`, `pvtv2.py`, `yolo26n.py` |
| **解码器 / 双头 / 损失** | [models/hifunet/necks/hmfd.py](models/hifunet/necks/hmfd.py) · [models/hifunet/heads/](models/hifunet/heads/) · [losses/multitask.py](losses/multitask.py) | `HMFD`（含 `DySample` / `CA` / `ECA` / `SimAM` / `BiFPN`）、检测头、RoI `FI` 头与 `fixed` / `uncertainty` 损失 |
| **训练/评测/绘图引擎** | [engine/trainer.py](engine/trainer.py) · [engine/evaluator.py](engine/evaluator.py) · [engine/plots.py](engine/plots.py) | 分阶段优化、COCO 风格 `mAP50-95`、阶段着色 `results.png` |

---

## 3. 实验实时进度与命令队列（动态维护区）

> **环境激活**：在仓库根目录启用 `DDD` Python 环境（`torch 2.5.1 + CUDA`, `torchvision 0.20.1`, `timm 0.4.12`）。单卡 8 GB 显存每次仅运行一个训练任务。  
> **每次跑完新实验后，请同步更新下方状态标记、实测指标与 [docs/EXPERIMENT_MATRIX.md](docs/EXPERIMENT_MATRIX.md)。**

### 3.1 矩阵一：主对比实验命令与实时状态
```bash
conda activate DDD

# ✅ 已完成（6 组）
python train.py --config configs/hifunet_detection_fi_mobilenetv4_staged.yaml          # ✅ mAP50-95=0.7919 | FI_MAE=0.0788 (1.319M)
python train.py --config configs/hifunet_detection_fi_emov2_5m_staged.yaml             # ✅ mAP50-95=0.7643 | FI_MAE=0.0689 (5.035M)
python train.py --config configs/hifunet_detection_fi_efficientformerv2_s1_staged.yaml # ✅ mAP50-95=0.8373 | FI_MAE=0.0681 (5.947M, 91 ep)
python train.py --config configs/hifunet_detection_fi_repvit_m1_1_staged.yaml          # ✅ mAP50-95=0.8619 | FI_MAE=0.0619 (7.998M)
python train.py --config configs/hifunet_detection_fi_mobileone_s2_staged.yaml         # ✅ mAP50-95=0.8657 | FI_MAE=0.0607 (6.192M / 6.116M)
python train.py --config configs/hifunet_full_staged.yaml                            # ✅ mAP50-95=0.8325 | FI_MAE=0.0629 (6.254M / 6.177M)

# 🔄 当前运行中 / 待运行（已核对 WSL 进程）
python train.py --config configs/hifunet_tiny_staged.yaml                            # 🔄 results.csv 已记录 ep 43，阶段性结果
python train.py --config configs/hifunet_detection_fi_mobileone_s1_staged.yaml         # ⏳ 待 Tiny 收口后运行；3.839M / 3.779M

# ⬜ 待运行（矩阵一新增 4 组经典对照骨干，均已通过 test.py 与 CUDA 冒烟）
python train.py --config configs/hifunet_detection_fi_mobilenetv3_large_staged.yaml    # ⬜ 3.207M | mobilenet_v3_large (经典轻量 CNN)
python train.py --config configs/hifunet_detection_fi_pvtv2_b0_staged.yaml             # ⬜ 3.604M | pvtv2_b0 (纯 ViT 金字塔)
python train.py --config configs/hifunet_detection_fi_shufflenetv2_x2_0_staged.yaml    # ⬜ 3.615M | shufflenet_v2_x2_0 (Channel Split CNN)
python train.py --config configs/hifunet_detection_fi_mnasnet1_3_staged.yaml           # ⬜ 5.259M | mnasnet1_3 (平台感知 NAS CNN)
python train.py --config configs/hifunet_detection_fi_yolo26n_staged.yaml              # ⬜ 1.564M | yolo26n (YOLO26n 骨干对照)
```

### 3.2 矩阵二：内部消融实验命令（待矩阵一收口后执行）
```bash
python train.py --config configs/ablation_a2_mobileone_s2_dysample.yaml              # ⬜ 单变量验证 DySample+ (fixed 权重)
python train.py --config configs/ablation_a3_mobileone_s2_dysample_ca.yaml           # ⬜ + CA (P2, P3) + SimAM (P2)
python train.py --config configs/ablation_a4_mobileone_s2_bifpn_uncertainty.yaml     # ⬜ + 双向 BiFPN + FI_CA + Uncertainty
python train.py --config configs/ablation_u0_mobileone_s2_noskip.yaml           # ⬜ use_skip_connections: false 证明 U-Net 跳接本身有效
python train.py --config configs/ablation_a0_mobileone_s2_nogate.yaml           # ⬜ skip_attention: false 证明语义门控有效
python train.py --config configs/ablation_s1_mobileone_s2_single_stage.yaml          # ⬜ 100 ep 单阶段对照 4-Stage
python train.py --config configs/ablation_s2_mobileone_s2_no_region_att.yaml         # ⬜ 关闭眼/口热图监督
python train.py --config configs/ablation_s3_mobileone_s2_det_only.yaml              # ⬜ 纯检测任务对照
```

---

## 4. 避坑指南与标准作业闭环（Critical Gotchas & SOP）

1. **首次启动跨盘 I/O 现象（非卡死）**：全新启动时，Epoch 1 前会执行 `save_label_distribution()` 扫描全量标签生成 `labels.jpg` 与 `box_distribution.png`（约 1–2 分钟表现为低 GPU 占用 + 磁盘读写），**切勿误杀进程**。
2. **断点续训与阶段保护**：`checkpoint.resume_from` 与 `output_dir` 一致即可自动从 `last.pt` 接续训练；4-Stage 早停仅从 `start_epoch: 81` 启用并受 `detection_noninferiority_drop: 0.02` 约束。
3. **重参数化与损失边界**：`uncertainty` 模式新增的 3 个 `log_vars` 仅存在于训练期损失，推理零开销；对 `MobileOne` 导出 ONNX 前必须先在 `eval()` 下调用 `model.backbone.reparameterize()`。
4. **标准接力循环**：
   `查看第 3 节状态` → `python test.py --config <yaml> 自检` → `单卡运行 train.py` → `读取 results.csv / per_class_metrics.csv` → `更新本文件与 EXPERIMENT_MATRIX.md` → `进入矩阵 3–4 端侧压缩与真机验证`。
