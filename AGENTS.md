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
   - 重点验证 `DySample`、`CA`、`SimAM`、双向/加权特征融合和 `uncertainty` 的**实际净贡献**！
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

1. **为什么采用 U 形多尺度架构**：小人脸定位与眼口闭合状态高度依赖高分辨率浅层特征（`stride=4` 的 `P2`）。网络通过 **HMFD** 将深层语义逐级回传至 `P2`，并默认在 `P2/P3` 启用 identity-initialized `SkipAttentionGate`。项目门控缩放为 `2*sigmoid(score)`，范围 `[0,2]`，可抑制或放大 skip 特征，不能只描述为背景抑制。
2. **双核心实验路线**：
   - **矩阵 1（主对比基准）**：固定 **640×640 输入 + 4-Stage 课程学习**，横向对比轻量 CNN、NAS CNN、混合注意力与纯 ViT 骨干。当前基线冠军为 **`MobileOne-S2`**（`6.192M / 6.116M`，`mAP50-95 = 0.8657`，`FI_MAE = 0.0607`）。
   - **矩阵 2（自研双档与消融）**：围绕 `MobileOne-S2` 深层 `stage3` 参数冗余裁剪出 **`HiFUNet-Tiny`**（`4.564M / 4.511M`）与保留满深度的 **`HiFUNet-Full`**（`6.254M / 6.177M`）。实测 **`HiFUNet-Full`（`mAP50-95 = 0.8325`, `FI_MAE = 0.0629`）** `FI` 表现优秀但检测精度低于原版 `S2`——已定位主要原因为 Neck 一次叠加过多随机初始化层及 `uncertainty` 权重在单任务 Stage 1/2 的尺度漂移，后续需由消融 `A2/A3` 逐项拆解净收益。
3. **三条不可违背的工程铁律**：
   - **配置驱动一切**：一切实验切换仅通过 `configs/*.yaml` 完成，**严禁改动核心训练主线数值逻辑、破坏既有 YAML 默认行为或更改 `results.csv` 列结构**。
   - **先精度、再压缩、后编译与测速**：严禁以参数量等价端侧真机延迟，必须按 [docs/EXPERIMENT_MATRIX.md](docs/EXPERIMENT_MATRIX.md) 矩阵 3–4 走通 `reparameterize()` → `PTQ/QAT` → 静态 `1×3×640×640` ONNX → 算子审计 → 引擎编译 → 同验证集实测。
   - **事实与数据严守溯源**：一切指标与参数量必须直接读自实跑 `results.csv`、`per_class_metrics.csv`、`test.py` 或 `evaluate.py` 输出，严禁估算或臆测。

---

## 2. 仓库代码与 Backbone 严格契约

### 2.1 单模型单文件与接口规范（新增骨干必须逐条遵守）
> **可读性铁律**：`models/hifunet/backbone/` 下**严格保持单模型单文件**，禁止把多个无关模型塞进同一个聚合文件。

每个新增 Backbone 类必须满足：
1. **输出格式**：`forward(images)` 返回 4 元组 `(C2, C3, C4, C5)`，对应 `out_strides = expected_strides = (4, 8, 16, 32)`，并设置 `self.out_channels = (c2, c3, c4, c5)`。
2. **标准参数与属性**：支持 `pretrained`、`checkpoint_path`、`norm_eval`、`normalize_input`、`input_mean`、`input_std`、`strict_checkpoint`、`min_loaded_fraction`、`pretrained_download_retries`，维护 `self.pretrained_loaded: bool`。
3. **归一化与 BN 冻结**：使用 `register_buffer("input_mean", ..., persistent=False)` 与 `input_std`，重写 `train(mode)`，在 `norm_eval=True` 时冻结内部 `BatchNorm`。
4. **内存格式兼容**：训练默认开启 `amp: true (bfloat16)` + `channels_last: true`，**空间张量变换严禁直接调用 `.view()`，统一使用 `.reshape()`**。
5. **注册与冒烟门禁**：在 [models/hifunet/backbone/\_\_init\_\_.py](models/hifunet/backbone/__init__.py) 注册至 `BACKBONE_REGISTRY`，新增 YAML 后必须跑通 `python test.py --config <yaml>` 且通过 CUDA `bfloat16` 前/反向冒烟。

### 2.2 仓库文件地图
| 模块 | 路径 | 职责说明 |
| :--- | :--- | :--- |
| **实验执行矩阵** | [docs/EXPERIMENT_MATRIX.md](docs/EXPERIMENT_MATRIX.md) | 矩阵 1（主对比）、矩阵 2（消融 `A0–A4`, `S1–S3`）、矩阵 3（压缩/ONNX/编译）、矩阵 4（端侧/多种子） |
| **项目说明与模板** | [README.md](README.md) · [configs/.config.example](configs/.config.example) | 架构概览、产物清单与全量 YAML 参数字典 |
| **运行入口** | [train.py](train.py) · [evaluate.py](evaluate.py) · [test.py](test.py) | 4-Stage 课程训练与 `last.pt` 断点续训、独立评测、结构与部署参数自检 |
| **独立骨干模块** | [models/hifunet/backbone/](models/hifunet/backbone/__init__.py) | `mobilenetv4.py`, `mobileone.py`, `repvit.py`, `emov2.py`, `efficientformerv2.py`, `shufflenetv2.py`, `mobilenetv3.py`, `mnasnet.py`, `pvtv2.py` |
| **解码器 / 双头 / 损失** | [models/hifunet/necks/hmfd.py](models/hifunet/necks/hmfd.py) · [models/hifunet/heads/](models/hifunet/heads/) · [losses/multitask.py](losses/multitask.py) | `HMFD`（含 `DySample` / `CA` / `ECA` / `SimAM` / `BiFPN`）、检测头、RoI `FI` 头与 `fixed` / `uncertainty` 损失 |
| **训练/评测/绘图引擎** | [engine/trainer.py](engine/trainer.py) · [engine/evaluator.py](engine/evaluator.py) · [engine/plots.py](engine/plots.py) | 分阶段优化、COCO 风格 `mAP50-95`、阶段着色 `results.png` |

---

## 3. 实验实时进度与命令队列（动态维护区）

> **环境激活**：在仓库根目录启用 `DDD` Python 环境（`torch 2.5.1 + CUDA`, `torchvision 0.20.1`, `timm 0.4.12`）。单卡 8 GB 显存每次仅运行一个训练任务。  
> **每次跑完新实验后，请同步更新下方状态标记、实测指标与 [docs/EXPERIMENT_MATRIX.md](docs/EXPERIMENT_MATRIX.md)。**

### 3.1 矩阵一：主对比实验命令与实时状态
```bash
conda activate DDD

# ✅ 已完成（12 组，矩阵一全部收口；已按决议移除可选 YOLO26n）
python train.py --config configs/hifunet_detection_fi_mobilenetv4_staged.yaml          # ✅† mAP50-95=0.7919 | FI_MAE=0.0788 (1.319M)
python train.py --config configs/hifunet_detection_fi_emov2_5m_staged.yaml             # ✅ mAP50-95=0.7643 | FI_MAE=0.0689 (5.035M)
python train.py --config configs/hifunet_detection_fi_efficientformerv2_s1_staged.yaml # ✅ mAP50-95=0.8373 | FI_MAE=0.0681 (5.947M, 91 ep)
python train.py --config configs/hifunet_detection_fi_repvit_m1_1_staged.yaml          # ✅ mAP50-95=0.8619 | FI_MAE=0.0619 (7.998M)
python train.py --config configs/hifunet_detection_fi_mobileone_s2_staged.yaml         # ✅ mAP50-95=0.8657 | FI_MAE=0.0607 (6.192M / 6.116M)
python train.py --config configs/hifunet_full_staged.yaml                            # ✅ mAP50-95=0.8325 | FI_MAE=0.0629 (6.254M / 6.177M)

python train.py --config configs/hifunet_tiny_staged.yaml                            # ✅ mAP50-95=0.8415 | FI_MAE=0.0609 (4.564M / 4.511M)
python train.py --config configs/hifunet_detection_fi_mobileone_s1_staged.yaml         # ✅ max mAP50-95=0.8636 (ep 99) | min FI_MAE=0.0640 (ep 96)

# ✅ 已完赛（MobileNetV3-Large，计入上方 10 组）
python train.py --config configs/hifunet_detection_fi_mobilenetv3_large_staged.yaml # ✅ 100/100。mAP50-95=0.8572@ep100，FI_MAE=0.0644@ep98。best.pt@98，last.pt@100。

# ✅ PVTv2-B0 完赛（2026-12-30 15:00，北京时间，按早停在 ep91/100 结束，last.pt=ep91，best.pt=ep74）
python train.py --config configs/hifunet_detection_fi_pvtv2_b0_staged.yaml             # ✅ 早停完赛 91/100，mAP50-95=0.8454@ep91，FI_MAE=0.0654@ep74

# ✅ ShuffleNetV2-x2.0 已完赛（2026-12-31 02:33 CST，原断点训练完成 100/100）
python train.py --config configs/hifunet_detection_fi_shufflenetv2_x2_0_staged.yaml    # ✅ mAP50-95 峰值=0.859338@ep100，Stage 4 FI_MAE 最低=0.065304@ep96，last.pt=ep100、best.pt=ep96（FI 目标）。ep100 P/R/mAP50/mAP50-95=0.948498/0.963886/0.983567/0.859338，FI_MAE=0.066021，awake P/R/AP50/mAP50-95=0.933174/0.966625/0.976294/0.858697，drowsy=0.963822/0.961147/0.990841/0.859980。早停 bad checks=4/10，按 100 轮计划正常完赛。
# ✅ MNASNet-1.3 已完赛（2026-12-31 12:26 CST，完成 100/100）
# 🔄 MNASNet-1.3 可见前台断点续训（2026-12-31 08:24:53 CST，从 ep40 恢复）
python train.py --config configs/hifunet_detection_fi_mnasnet1_3_staged.yaml           # ✅ 100/100，mAP50-95=0.8597@ep100，FI_MAE=0.0650@ep98，last.pt=ep100，best.pt=ep98（FI 目标）。ep100 P/R/mAP50/mAP50-95=0.9533/0.9701/0.9840/0.8597，FI_MAE=0.0659，awake P/R/AP50/mAP50-95=0.9382/0.9753/0.9816/0.8627，drowsy=0.9684/0.9648/0.9864/0.8566。


> † MobileNetV4 历史指标暂作已有报告值保留。旧 `last.pt` 顶层没有 `config` 字段，但 `experiment` 内含配置摘要。摘要的 `norm_eval=false`、`num_workers=4` 与当前 YAML 的 `true`、`2` 不同。摘要的 output_dir/resume_from 指向 `fatigue_hifunet_staged_100ep`，物理结果目录为 `fatigue_hifunet_mobilenetv4_staged_100ep`，当前 YAML 指向 `fatigue_hifunet_mobilenetv4_pretrained_staged_100ep`。三条路径未能关联到同一实际运行，配置溯源仍未完成。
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
2. **断点续训与阶段保护**：`checkpoint.resume_from` 与 `output_dir` 一致即可自动从 `last.pt` 接续训练，4-Stage 早停仅从 `start_epoch: 81` 启用并受 `detection_noninferiority_drop: 0.02` 约束。
3. **重参数化与损失边界**：`uncertainty` 模式新增的 3 个 `log_vars` 仅存在于训练期损失，推理零开销，对 `MobileOne` 导出 ONNX 前必须先在 `eval()` 下调用 `model.backbone.reparameterize()`。
4. **标准接力循环**：
   `查看第 3 节状态` → `python test.py --config <yaml> 自检` → `单卡运行 train.py` → `读取 results.csv / per_class_metrics.csv` → `更新本文件与 EXPERIMENT_MATRIX.md` → `进入矩阵 3–4 端侧压缩与真机验证`。

---

## 5. 训练与文献附记（2026-12-29）

### 5.1 MobileNetV3-Large 阶段性复核

- **运行状态**：查询时 MobileNetV3-Large 训练进程仍存在，截至本次磁盘快照，`results.csv` 与 `last.pt` 已持久化到 ep58/100，最近完成阶段为 `local_adaptation` 第 8/30 轮。本次只读取文件与进程状态，没有触碰训练任务。
- **磁盘实测**：ep58 为 `P=0.9300`、`R=0.9733`、`mAP50=0.9766`、`mAP50-95=0.8374`、`FI_MAE=0.0829`，awake `P/R/AP50/mAP50-95=0.9215/0.9864/0.9740/0.8381`，drowsy 为 `0.9385/0.9602/0.9793/0.8367`。历史最高 `mAP50-95=0.8413@ep39`，当前最低 FI_MAE 为 `0.0829@ep58`。Stage 3 还剩 22 轮，Stage 4 有 20 轮。
- **对比判断**：已完成 HiFUNet-Tiny 为 `0.8415 / 0.0609`，相对 MobileNetV3-Large 当前历史最高 mAP 领先 `0.0002`，FI_MAE 也优于其 ep58 当前值。该 mAP 差距很小且对方仍在训练，不能宣布最终胜负。MobileOne-S2 `0.8657 / 0.0607` 仍是当前主基线冠军。
- **训练解释**：ep41–50 只热身 FI/眼口支路，检测 mAP 约 `0.8403` 持平，FI_MAE 从 ep40 的 `0.2954` 降至 ep50 的 `0.1223`。ep51 起检测损失重新参与，ep54–58 的 mAP 为 `0.8289→0.8306→0.8364→0.8385→0.8374`，FI_MAE 为 `0.0960→0.1018→0.0901→0.1039→0.0829`，呈现波动而非单调收敛。相对 ep39 检测参考值的回落 `0.0039`，仍小于配置的 `0.02` 非劣界限。
- **文献连接**：`Searching_for_MobileNetV3_Literature_Analysis.md` 已补充本次训练分析。论文面向平台时延优化，HiFUNet 当前采用 640 输入、C2–C5 `(24,40,112,960)` 和统一 HMFD 多任务头，浅层通道是否限制定位表现仍属假设，不能仅凭本次曲线归因。
- **后续动作**：不改变当前运行。训练完成后复核 CSV、best/last checkpoint 与分类别指标，再决定 MobileNetV3-Large 是否被 Tiny 或其它模型超越，如需改进，应另设只改变 C2/C3 带宽或融合设计的对照实验。

---

### 5.2 DySample 与矩阵 A2 对照核验

- **文献事实**：`DySample_Learning_to_Upsample_by_Learning_to_Sample.pdf` 第 5 页将 DySample+ 定义为 LP 偏移生成加动态范围，第 4 页 Table 3 中，group=4 时动态范围带来约 `+0.1` COCO AP / `+0.1` mIoU，第 8 页 Table 6 中，Faster R-CNN R50 的 AP/AP75 从 nearest 的 `37.5/40.8` 到 DySample+ 的 `38.7/42.2`，参数增加 `65.5K`。这些是论文任务结果，不能当作 HiFUNet 的预期增益保证。
- **实现对应**：仓库 `models/hifunet/necks/hmfd.py` 的 DySample 具有规则初始网格、动态范围因子与 `grid_sample`。矩阵 A2 配置为 LP、4 groups、dynamic scope，并覆盖 P2/P3/P4，匹配论文 DySample+ 定义，A1 对应相同三个层位的 bilinear 基线。已核对的协议字段包括 seed 42、640 输入、batch 6、100 轮与四阶段损失权重。
- **研发判断**：A2 预估模型规模相对 A1 增加约 `0.013M` 训练参数和 `0.012M` 部署参数。论文报告的 AP75 增益说明严格定位指标值得列入验证，但当前 MobileNetV3-Large ep58 的高 `mAP50` 与较低 `mAP50-95` 只能提示检查严格 IoU 指标，不能证明 DySample 能解决该差距。
- **下一步门槛**：矩阵一收口后按既定 A2 原配置对比 A1，检查 `mAP50-95`、`AP75`、小目标 AP、awake/drowsy 分类别表现、FI_MAE 和推理成本。不要中途改当前运行，也不要把单层替换另称为现有 A2。
- **文献卡**：已更新 `.paper/DySample_Learning_to_Upsample_by_Learning_to_Sample_Literature_Analysis.md`，补充论文变体定义、本地实现核验和可证伪指标。

### 5.3 CARAFE 结果口径与区域条件候选

- **原文事实**：CARAFE ICCV 2019 第 6 页 Table 2 的 COCO val Faster R-CNN R50-FPN AP 为 nearest `36.5`、bilinear `36.7`、CARAFE `37.8`。对 HiFUNet A1 的 bilinear 基线，论文参照增益是 `+1.1 AP`，不是 nearest 对照的 `+1.3`。同表 AP75 `39.7→40.8`、AP_S `21.0→23.1`，Table 1 是 test-dev，单独报告 `36.9→38.1`。
- **研发启示**：CARAFE 从输入特征预测局部重组核，DySample 学习重采样坐标。两者论文的 baseline 和数据表不同，不能把论文里的 AP 增益直接横向排序，也不能先把两种动态上采样叠在一起。
- **HiFUNet 假设**：未来可评估 RoI 内的区域条件 CARAFE，让核预测读取模型产生的眼/口 logits，服务 FI 局部特征。它属于 AI 研究假设，未实现、未训练，也未证明新颖性。候选 PyTorch 张量草图已写入 `.paper/CARAFE_Content-Aware_ReAssembly_of_Features_Literature_Analysis.md`。
- **实验门槛**：矩阵当前不加入该实验。只有矩阵主线收口后再决定是否以 A1 bilinear RoI 为单变量对照，推理端只用预测区域图，并检验 FI_MAE、drowsy recall、mAP50-95、参数、峰值显存和真实延迟。

### 5.4 Coordinate Attention 与 A3 归因核验

- **原文事实**：Coordinate Attention CVPR 2021 第 8 页 Table 6 在 COCO SSDLite320 / MobileNetV2 上报告 AP `22.3→24.5`，参数 `4.3M→4.8M`。论文实验在 MobileNetV2 bottleneck 加 CA，不是 HiFUNet neck P2/P3 的直接结果。
- **本地实现**：当前 `CoordinateAttention` 沿高度、宽度分开池化并乘回两个方向权重。现有 A3 配置同时启用 CA(P2,P3) 和 SimAM(P2)，所以 A3 只能检验组合包效果，不能声称单独验证了 CA。
- **关键纠偏**：项目要求单变量消融，A3 与此要求存在设计冲突。矩阵已标明此归因边界。矩阵一收口后若要归因单模块，应在 A2 基础上分别补 CA-only、SimAM-only 对照，再比较组合包，当前没有改动配置或启动新训练。
- **文献卡**：`.paper/Coordinate_Attention_for_Efficient_Mobile_Network_Design_Literature_Analysis.md` 已记录原论文与本地模块映射、组合混杂风险及可证伪指标。

### 5.5 SimAM 与 A3 顺序、成本核验

- **原文事实**：SimAM ICML 2021 的解析权重不增加参数，论文第 7 页 Table 3 中 ResNet-18 Top-1 从 `70.33%` 到 `71.31%`，GTX 1080 Ti 推理速度从 `215` 降到 `147 FPS`。参数为零不等于执行成本为零。
- **本地实现事实**：SimAM 按每样本/通道的空间均值与方差调制每个神经元，HMFD 的后注意力顺序是 CA → ECA（如启用）→ SimAM。A3 在 P2 同时应用 CA 与 SimAM，可能有交互。
- **归因要求**：A3 应作为组合包报告。若要声称某个模块带来增益，矩阵一收口后必须补 A2+CA-only 和 A2+SimAM-only 控制组。建议同期记录 P2 特征 RMS 调制比例、AP75、小脸 AP、drowsy recall、FI_MAE 和设备延迟。
- **状态**：这些是论文、代码和配置审查结果，未修改 SimAM/CA 代码，未启动 A3 或其控制训练。SimAM 文献卡已新增本地顺序、成本与统计草图。

### 5.6 EfficientDet / A4 融合结构与运行门禁

- **原文事实**：EfficientDet 的标准 BiFPN 在双向多输入节点使用可学习非负归一化融合，论文把 backbone、BiFPN、共享预测塔和复合缩放作为完整检测器协同设计。
- **本地实现事实**：Full/A4 配置设置 `fusion_mode: concat` 与 `bidirectional_fusion: true`，top-down 仍是 concat+卷积，bottom-up 使用 `FastNormalizedFusion`。应称为 BiFPN-inspired 混合双向 HMFD，不应把 Full 结果直接宣传为完整 EfficientDet BiFPN 的单模块收益。
- **代码修复**：当前双向路径曾引用未定义的 `lateral`，问题来自 `fe8c952` 修改后的 forward，现已缓存已投影 lateral features 并加不支持组合的明确报错。CPU 合成输入 forward/backward 已通过。当前 MobileNetV3-Large 关闭双向融合，进程未受影响。
- **历史结果边界**：已存 Full checkpoint 时间早于引入该引用问题的 commit，旧结果不代表当前代码分支经过验证。A4 还同时包含 DySample、CA、SimAM、FI_CA、uncertainty 和双向融合，只能按组合包解释。未来若要量化 BiFPN 净贡献，需分开比较 concat/weighted 融合，并控制其它模块。
- **文献卡**：`.paper/EfficientDet_Scalable_and_Efficient_Object_Detection_Literature_Analysis.md` 已补充结构映射、运行缺陷修复记录与下一步门禁。

### 5.7 Attention U-Net 与 SkipAttentionGate 机制核验

- **原文范围**：本地 `Attention_U-Net_Learning_Where_to_Look_for_the_Pancreas.pdf` 全文 10 页，核对公式 (1)–(3)、Figure 1–4、Table 1–4。原文采用深层 gating context 和浅层 skip 特征生成 `alpha∈[0,1]` 的空间系数，在 decoder 融合前乘回 skip，主实验来自 3D 胰腺 CT 分割。
- **本地实现差异**：`models/hifunet/necks/hmfd.py` 的 P2/P3 gate 输出 `skip * 2 * sigmoid(score)`，参数 `fusion_channels=64`，每个 gate 2,065 参数，两个合计 4,130。它受论文机制启发，但输出缩放范围 `[0,2]`，包含放大特征的可能性，属于项目自定义实现。
- **执行核验**：CPU 合成前向确认零初始化输出与 skip 完全一致，最大绝对误差为 0。首个反向步 score 梯度非零，skip/context projection 梯度为 0。该测试只确认初始化和梯度路径，不说明训练效果。
- **消融解释**：A0 关闭 gate 并保留 skip。U0 同时关闭 skip 和 gate。按 U0→A0 顺序可分别检验 skip 整体价值和 gate 的额外净效应。若报告机制，需记录 P2/P3 `2*sigmoid(score)` 的分布与特征 RMS 调制比，不能仅凭注意图认定眼口关注。
- **后续边界**：Matrix 1 仍优先收口。未修改代码或配置，未启动 A0/U0。完整 16 节文献卡为 `.paper/Attention_U-Net_Codex_Deep_Read_2026-12-30.md`，技能结果为对应 `.expert-result.yaml`。

---

## 6. SCI-Skills 科研技能使用指南（工作区 .agents/skills）

本节是技能目录的项目化索引，不是技能原文的替代品。技能原文位于工作区根目录 ../../.agents/skills/，开始对应任务时先读链接中的 SKILL.md，再按该技能说明读取 references/playbook.md、引用的 gate/schema 和必要的手动操作说明。只加载当前任务需要的技能，避免一次性把 14 项全部灌入上下文。技能规则与项目证据要求冲突时，遵守用户当前指令、项目源数据及更严格的学术诚信要求。

### 6.1 总控流程与 HiFUNet 路由

- 先读 [SCI-Skills 总控说明](../../.agents/skills/sci-skills/SKILL.md)，再按“最早尚未通过的必要阶段”定位工作，下游草稿、模型代码或单次实验结果不能自动证明上游阶段已通过。阶段索引是路由入口，正式验收要依据所选阶段模块。
- SCI-Skills 将论文工作分为 E 实证、I 阐释、M 方法/应用、T 理论、R 综述五类、共 35 阶段。按论文的主要学术贡献选路线：HiFUNet 若主张是提出并验证一种驾驶疲劳检测方法，通常以 M 为主、E 为辅，若论文主问题转为检验某个经验关系或机制，则由总控重新判断，不能只因使用了模型就固定选 M。
- 对本项目的常见 M 路线：M1 明确疲劳驾驶检测的应用问题与评价目标，M2 核查现有方法和公平基线，M3 描述 HiFUNet 与可检验的结构假设，M4 维护可复现实现，M5 运行矩阵和验证主张，M6 以证据写论文，M7 检查终稿、代码/数据说明和投稿材料。任何阶段判断仍须回到总控对应模块。
- 一次任务默认只选不超过两个主专家。先读取当前阶段，再按需要构造边界清晰的任务，专家输出先视为候选结果，由总控核验，专家不能自行推进、跳过或关闭阶段。
- 专家任务须沿用 SCI-Skills Expert Contract 1.0 的完整字段（身份、输入、输出、证据状态、假设、作者待答、人工动作、质量检查、冲突、建议等），不得只写“符合 contract”而漏字段。证据标记使用 VERIFIED_USER_MATERIAL、VERIFIED_SOURCE、EXECUTED_LOCAL、AI_INFERENCE、AUTHOR_INPUT_NEEDED、PENDING_VERIFICATION、NOT_EXECUTED。未核实的推断、计划和截图不能经由润色变成已验证事实。
- SCI-Skills 的零 API 规则适用于该科研技能链：不索取或依赖第三方 API key/token/endpoint/SDK/托管模型，在已有环境内使用本地文件、实际可用的 Python/R、正常访问的官方网页和经授权的人工导出。可选本地适配器缺失时保留可审计的手动/混合流程，不把安装适配器当成前置条件。

### 6.2 技能目录：何时启用、怎么做、交付什么

| 技能（打开原始说明） | 适用触发与 HiFUNet 用法 | 最低证据 / 交付检查 |
|---|---|---|
| [SCI-Skills 总控](../../.agents/skills/sci-skills/SKILL.md) | 所有论文规划、研究阶段诊断、需要组合专家的工作。识别论文主贡献，选择 E/I/M/T/R 路线，找到最早未过阶段，再分派有限范围的专家任务。 | 阶段和任务身份清楚，所选阶段产物及通过条件可查，专家结果经证据复核后才接收。 |
| [学术润色](../../.agents/skills/sci-skills-academic-polishing/SKILL.md) | 论文、摘要、图注或回复的语法、结构、术语和中英转换。按轻度/标准/深度/翻译要求处理，保留模型名、指标、单位、引用、限定词和因果强度。 | 交付修改稿/修改理由、术语表和锁定内容复核，科学逻辑或证据不清处标为作者待答，不擅自补结论。 |
| [作者风格改写与 AIGC 风险审查](../../.agents/skills/sci-skills-aigc-authorial-rewriting/SKILL.md) | 用户希望表达更具体、贴近作者真实研究过程，且科学含义已经稳定时。先标出文风、作者输入、证据、逻辑、术语风险，再按段落功能改写。 | 锁定事实、数据、引用和结论边界，需要作者真实经历/取舍时提出明确问题。不得以规避检测器、承诺检测分数或虚构个人经验为目标。 |
| [数据与代码可用性](../../.agents/skills/sci-skills-data-availability/SKILL.md) | 论文收尾、开源仓库规划、投稿声明或复现包核查。盘点原始/处理数据、代码、配置、权重、图源数据、环境、许可、限制和敏感信息，再设计目录、README、数据字典与来源链。 | 每项可用性声明对应真实文件、授权和版本，仓库 DOI/存档编号仅在实际存档证据存在后填写。不得默认写“合理请求可得”。 |
| [期刊推荐](../../.agents/skills/sci-skills-journal-recommendation/SKILL.md) | 论文核心问题、贡献、方法、数据、结果、局限和完整度已有材料后，才比较投稿去向。先评估稿件质量，再从期刊官方/出版方当前页面核查范围、类型和规则。 | 给出 Stretch/Target/Safe 分层与补强项，影响因子、分区、收录、费用、时限等易变事实必须有当前官方证据。核心材料不足时先列缺项，不先报期刊名单。 |
| [文献检索](../../.agents/skills/sci-skills-literature-search/SKILL.md) | M2 的相关方法、骨干网络、驾驶疲劳检测、轻量化/端侧部署等文献问题，或需要验证引用和研究空白时。拆概念、限定范围、写各来源检索式并记录检索过程。 | 留存来源、查询式、日期、过滤条件、命中/限制与去重记录，逐条核验题名、作者、年份、出处和更正/撤稿状态，形成主张—文献对应表。没有完整协议和记录时不称系统综述。 |
| [论文深读](../../.agents/skills/sci-skills-paper-deep-reading/SKILL.md) | 需要精读一篇/多篇真实论文来支持架构选择、比较基线或解释方法时。声明阅读深度（全文、出版社页、摘要或节选），抽取问题、方法、实验、限制和可证伪后续问题。 | 关键事实带页码、章节、图表或公式定位，区分原文事实、外部核验、分析和假设。只读摘要不能写成全文结论，未做更广检索不能断言“首次/没有先例”。 |
| [论文写作](../../.agents/skills/sci-skills-manuscript-writing/SKILL.md) | 已有可核验材料，需要搭大纲、重构章节或起草方法/结果/讨论时。先建立主张台账，再按章节职责组织证据、方法、结果和局限。 | 每个结果主张能指向实验/文献/文件，图位、表位和对应说明明确，缺少结果或作者决策处写 AUTHOR_INPUT_NEEDED，不编造。 |
| [论文汇报与演示](../../.agents/skills/sci-skills-paper-presentation/SKILL.md) | 组会、开题/答辩、论文导读或项目进展汇报。先定听众和目标，再按“每页一个结论标题—证据—过渡”组织故事线。 | 图表保留来源、轴、单位、图例和不确定性，演示文稿完成后检查渲染、文字裁切、引用和叙事连贯。若无法生成文件，则交付可执行的逐页蓝图与讲稿提示并标明未渲染。 |
| [投稿前审查](../../.agents/skills/sci-skills-presubmission-review/SKILL.md) | 稿件接近投稿、需要模拟审稿或找出关键短板时。分别检查贡献、方法证据和表达，按原文位置指出问题及后果。 | 每条意见有位置、证据、严重度和最小/理想修复，给 READY、CONDITIONALLY_READY 或 NOT_READY，并列待办。没有目标期刊材料时不捏造期刊特定要求。 |
| [审稿意见回复](../../.agents/skills/sci-skills-reviewer-response/SKILL.md) | 收到真实编辑决定/审稿意见后。先逐条登记 comment ID、类别、严重度、责任人、拟采取动作、证据、稿件位置和状态，再撰写回复。 | 每条回复包含感谢/回应、实际行动、证据和修改位置，只有确已完成的实验或文字改动才写成已完成。相互矛盾的意见显式记录并给编辑处理方案。 |
| [科学图表](../../.agents/skills/sci-skills-scientific-figures/SKILL.md) | 论文训练曲线、模型对比图、帕累托图、架构图、流程图、图件修订或导出 QA。先标记 RESULT（结果）、EXPLANATORY（解释）或 ENHANCEMENT（增强），混合图逐面板应用门槛。 | RESULT 必须从真实 CSV/评估输出生成，定义指标和变换，提供实际运行过的 Python/R 源码、运行证据及输入到图层追溯，不得手填结果数值或用生成图像制造结果。解释图须先明确论文位置、表达边界和拆图方案并获准渲染，渲染批准与最终插入批准分开。 |
| [统计报告](../../.agents/skills/sci-skills-statistical-reporting/SKILL.md) | 设计矩阵对比、重复种子、置信区间、显著性/不确定性或统计表述时。先界定推断单位、独立样本、配对/层级、缺失、排除、主要终点、比较和假设，再选方法。 | 只分析真实数据并保留代码、环境、日志和输出，报告独立 n、效应量、区间及适用时的 p 值/多重比较。探索性与确认性分开，非显著不能表述为等效。 |
| [网络数据获取](../../.agents/skills/sci-skills-web-data-acquisition/SKILL.md) | 仅当数据门判定 INSUFFICIENT 或 ABSENT，且网页证据适合研究设计时启用，说明具体缺口后比较官方文件、开放仓库、授权导出等路线。 | 先做小规模试采与来源、字段、偏差、权限审查，未经审计和用户审核不得扩量或清洗。网页可见不等于有批量采集或再发布权，不得绕过登录、付费墙或访问控制。 |

### 6.3 与训练矩阵和论文证据链的衔接

1. **训练现场先核实，再解释。** 进度以本文件第 3 节与 [实验矩阵](docs/EXPERIMENT_MATRIX.md) 的动态状态为准，按需读取对应 run 的 results.csv、per_class_metrics.csv、曲线/混淆矩阵和 best.pt/last.pt 时间戳。区分训练中、阶段性中断、完成和早停，未完成模型标清 epoch/总轮数，不得与完赛模型混写为最终榜单。
2. **按课程阶段解释指标。** 本项目 ep 1–40 的 detection warmup 不训练 FI/眼口支路，FI 指标暂时不改善不能单独诊断为故障，ep 41–50 是 FI region warmup，检测指标应结合阶段含义解释，联合微调阶段分别报告最优检测轮次和有效 FI 轮次。比较 FI 最低值时按矩阵定义过滤 epoch >= 41，并明确两项最佳值可能来自不同 checkpoint。
3. **区分事实、推断和待办。** 参数量和指标直接来自配置、实跑 CSV、评估输出或模型统计记录，不从截图估算。解释“为什么掉点”只能标为假设，需由源码与单变量矩阵实验验证。每次训练结论更新后，按第 4 节 SOP 同步第 3 节和实验矩阵。
4. **图件证据可复现。** 对比表或 RESULT 图保存输入文件、指标定义、筛选/聚合规则、Python/R 源码、命令和输出，先核对标签、单位、图例、边界和可读性。混合训练状态图时，未完赛点应明确标注阶段和轮次，不暗示已经完成。
5. **阶段交接而非技能堆叠。** 需要文献和实验分析时按当前阶段选择技能，需要写作、投稿、汇报时复用已核验主张台账。每项技能返回的缺证、冲突和人工动作都保留，最终由总控确定下一步，不能用更多润色掩盖证据缺口。

主要总控合同与门控原文：[专家输出合同](../../.agents/skills/sci-skills/references/expert-core/expert-contract.md)、[证据标签](../../.agents/skills/sci-skills/references/expert-core/evidence-labels.md)、[阶段诊断](../../.agents/skills/sci-skills/references/stage-diagnosis.md)、[数据充足性门](../../.agents/skills/sci-skills/references/core/data-sufficiency-gate.md)、[图件准备门](../../.agents/skills/sci-skills/references/core/figure-readiness-gate.md)、[零 API 规则](../../.agents/skills/sci-skills/references/core/zero-api-policy.md)。

---

## 7. 从科研训练到端侧交付的统一闭环

> 本节根据工作区根目录的 [MANUSCRIPT.md](../../docs/MANUSCRIPT.md) 整理，并映射到本仓库矩阵一至四。它只增加执行检查顺序，现有架构契约、实验状态和矩阵定义继续有效。

### 7.1 数据与训练阶段

1. **数据来源与原始集登记。** 记录开源来源或采集方案，整理原始图片、标注和任务所需的附加字段。明确 awake/drowsy、人脸框、FI 与眼口 landmark 的标注约定。
2. **数据质量门禁。** 检查损坏或不可读样本、重复项、漏标与错标、图像和标注格式。统一数据目录、标注格式、字段和读取约定，确认 train、val、test 间没有重复或泄漏。按真实驾驶场景设计增强，并登记难负样本和额外特征字段。将数据根目录、划分和增强参数留在配置中。
3. **固定数据用途。** 训练集用于拟合，验证集用于模型选择和调参，独立 test 集留到候选模型及转换方案定稿后做最终评估。量化校准样本只从 train 抽取，不从 val 或 test 借用。若研究设计需要 K 折验证，逐折保留划分与结果并报告聚合方式。
4. **按矩阵训练和记录。** 根据任务设计网络与损失，先完成矩阵一统一协议对比，再依据结果提出可检验假设并按矩阵二做单变量消融。每组从真实 CSV 与评测产物记录任务适用指标，包括 P、R、mAP50、mAP50-95、Accuracy、F1-score、分类别指标、drowsy Recall、FI_MAE、参数量及可获得的 FLOPs/MACs，并标明最佳指标对应轮次及训练状态。

### 7.2 压缩、转换与编译阶段

5. **选定待部署检查点。** 矩阵一、二完成后，根据验证指标和参数成本选择候选模型，固定其配置、权重、输入尺寸和基线指标。单独保存原始 FP32 检查点及来源记录。
6. **结构检查和可选剪枝。** 先做重参数化并比较转换前后输出误差。再用 Netron 检查拓扑和依赖，按 L1/L2、Taylor 或 BN Scale 做敏感度分析，登记剪枝比例和迭代参数。执行剪枝后，在相同 val 上记录 Params、FLOPs/MACs 和任务指标，并为敏感层保留白名单。
7. **精度恢复训练。** 剪枝造成精度下降时，用剪枝前权重作教师、剪枝后模型作学生进行知识蒸馏，或对剪枝模型直接微调。依据精度损失设置恢复训练轮数和学习率。恢复后重新评估，达到矩阵规定的精度门槛才进入量化。未剪枝的模型跳过这一项并记录原因。
8. **量化与最终精度门禁。** 先做 PTQ，先核对 FP16，再测 INT8。只有 PTQ 精度损失超过矩阵阈值时才进入 QAT。每次量化均用 val 检查 mAP、drowsy Recall 和 FI_MAE，保留配置和校准日志。最终候选确定后再跑独立 test，并记录量化前后的指标、Params 和计算量。
9. **ONNX 导出与一致性检查。** 固定本项目输入为 `1×3×640×640`，明确输入输出节点名和形状策略，并记录是否启用动态维度。比较 PyTorch 与 ONNX 的输出误差，检查图结构和输出字段。
10. **算子兼容性与平台编译。** 用目标平台 parser 检查算子、版本、精度类型和形状支持。遇到不兼容算子时，先判断能否使用平台插件。平台不支持扩展时，回到模型设计采用等效实现，并从受影响的训练或压缩步骤重新验证。选用 TensorRT、RKNN、ATC 或 Pulsar2 编译，检查算子映射、输入输出和日志，保存引擎及工具链版本。

### 7.3 端侧验证与交付阶段

11. **先验端侧精度。** 在相同 val 集上比较 PyTorch、ONNX 与设备引擎，至少检查 mAP50-95、Precision、Recall、drowsy Recall 和 FI_MAE。精度未过门槛时回到对应转换或量化步骤排查，通过后再记录性能。
12. **跑通端到端基线。** 先用最简单实现打通数据输入、预处理、引擎推理、检测后处理/NMS、FI 输出和结果保存，确认数值与接口正确后再测性能。
13. **定位并优化瓶颈。** 用 Profiler 分开记录预处理、模型前向、NMS、FI 后处理、数据拷贝和同步开销，同时记录 CPU/GPU/NPU 使用情况与内存访问。根据证据逐项优化缩放/归一化、后处理、算子、内存复用/零拷贝、线程、批次或并发。每次优化后复测精度与延迟。
14. **做最终现场和性能验证。** 在目标设备及实际场景样本上检查稳定性，覆盖暗光、侧脸、眼镜和小人脸。记录硬件型号、软件版本、推理精度、Forward 与端到端延迟、FPS、资源占用、内存和功耗。速度结论以设备实测为准。
15. **构建和交付运行时。** 整合模型、预处理、引擎、后处理、配置和依赖，提供可运行 Demo。归档权重、导出模型、编译引擎、校准数据索引、转换日志、环境版本、精度报告和性能报告。论文结果注明使用的 checkpoint、数据划分、随机种子、设备与测量口径。

### 7.4 与现有矩阵的落点

- 数据审核、划分与训练记录对应矩阵一、二及 `configs/*.yaml`。
- 结构融合、敏感度分析、剪枝恢复、PTQ/QAT 对应矩阵 3A 的 C1–C4。剪枝恢复在 C2 内按第 7 步单独记录。
- ONNX、一致性、parser、兼容处理和编译对应矩阵 3B。
- 同集精度、端到端基线、Profiler、运行时优化和设备实测对应矩阵 4A、4B 的 E1–E3。
- 多种子统计、困难场景定性分析、完整运行时和论文交付对应 R1、R2。

每一阶段的记录都要回链到模型权重、配置、数据划分和设备环境。遇到失败就回到最早失效的门禁，修复后重跑受影响的后续步骤，不跳过精度复核直接进入性能或交付结论。

---

## 8. 循环研发与协作代理交接

- 持续循环规范见 [LOOP.md](LOOP.md)。用户恢复目标后，每轮重读本文件、实验矩阵、最新训练记录和下一篇待读论文，再完成一次证据核验与建议整合。
- 用户明确要求使用协作代理时，主代理负责拆分任务、核验独立结果和处理冲突。双方在本文件末尾按日期追加交接记录，写明论文页码或 run/epoch、来源文件、事实、推断、下一步矩阵编号和主代理复核结论。
- 训练现场保持只读，不暂停、重启、改配置或并行占用 GPU。每轮需记录进程与数据快照，避免把旧 epoch 当作最新结果。
- 本节及后续交接记录采用追加方式，保留现有正文和历史记录。用户要求暂停时停止循环，之后按 goal 文件从最新磁盘状态续接。

---

## 9. 三回路职责与代理交接

- [LOOP.md](LOOP.md) 将工作拆为 Research loop、Experiment loop 和 Engineering loop。Research loop 负责有页码来源的文献分析，Experiment loop 负责训练现场与矩阵证据，Engineering loop 负责仓库维护与核验后结论的工程整合。
- Codex 负责 Engineering loop。协作代理按轮次承担 Research loop 或 Experiment loop 的独立子任务，双方报告、复核结论和后续动作按日期追加在本文件末尾。
- 每个交接都要注明实际 PDF 页码或 run/epoch 和输入文件。未核实分析作为假设保留，不能直接变成源码或训练协议结论。

---

## 10. 三回路的 Skills 调用要求

- 每项新任务先识别属于 Research、Experiment 或 Engineering loop，再按第 6.2 节技能目录选取直接适用的技能。先读对应完整 `SKILL.md`，再按其要求读取必要的 playbook、gate、schema 和参考材料。采用渐进加载，不一次性加载全部技能。
- Research loop 读论文时使用论文深读技能，涉及研究空白、基线引用或引文核验时再使用文献检索技能。正式判断论文路线或阶段时使用 SCI-Skills 总控，并按主贡献选择阶段。
- Experiment loop 做多种子、统计推断或显著性判断时使用统计报告技能，制作训练曲线、对比图或帕累托图时使用科学图表技能。普通进度核验按本文件和矩阵读取真实日志，不为技能调用而虚构统计任务。
- Engineering loop 维护源码和配置时以本文件的仓库契约、代码和矩阵为准。准备数据/代码开放声明时使用数据与代码可用性技能，修改论文文本时使用对应写作或润色技能，编辑结果图时使用科学图表技能。
- 技能输出是候选材料。Codex 作为 Engineering loop 负责人要回到原始 PDF、源码、配置、CSV 和运行产物独立核验，再决定写入结论。未实际读取技能或未执行操作时不得声称已经使用或完成。
- 专家选择遵守 SCI-Skills 的任务范围和数量约束，默认不超过两个主专家。协作代理报告及复核结论按本文件既定方式追加，不能用技能名称替代证据。

---

## Loop handoff 2026-12-29 / cycle resumed-1

- **回路与负责人**：Research、Experiment、Engineering 证据由 Codex 主代理读取和整合。无协作代理参与。本轮依据用户恢复指令从最新磁盘状态续接。
- **输入定位**：完整读取当前 AGENTS.md、LOOP.md 与 docs/EXPERIMENT_MATRIX.md。MnasNet 原文为本地完整 9 页 PDF，重点核对式 (2)–(4)、Figure 4、Tables 1–6、Figure 7。项目映射核对 configs/hifunet_detection_fi_mnasnet1_3_staged.yaml 和 models/hifunet/backbone/mnasnet.py。
- **实验现场**：MobileNetV3-Large 的 results.csv 有 100 行，last.pt 元数据为 epoch 100，best.pt 元数据为 epoch 98，查询时没有活动训练进程。文件快照在 2026-12-29 22:58 左右写入。没有发信号、重启或占用 GPU。
- **终轮与检查点事实**：ep100 为 P=0.9463、R=0.9739、mAP50=0.9809、mAP50-95=0.8572、val/box_loss=0.1078、val/classification_loss=0.1442、val/fatigue_index_loss=0.0051、val/total_loss=0.2536、FI_MAE=0.0651。训练 total loss=0.1614。全程 mAP50-95 峰值是 0.8572@ep100。FI_MAE 最小值为 0.0644@ep98。
- **检查点语义**：train.py 按可用 FI 目标、FI_MAE 改善并满足检测非劣界限来更新 best.pt。因此 best.pt 是 ep98，含 mAP50-95=0.8560、FI_MAE=0.0644，last.pt 是 ep100，含更高的检测峰值 0.8572 与 FI_MAE 0.0651。报告总表时必须标出两个 epoch，不能把两项最优误称为同一个 checkpoint。
- **分类别结果**：ep100 的 awake 为 P=0.9450、R=0.9765、AP50=0.9775、mAP50-95=0.8558，809 个 GT。drowsy 为 P=0.9477、R=0.9713、AP50=0.9843、mAP50-95=0.8587，1081 个 GT。
- **图表复核**：results.png 已到 100 epoch，FI 在 ep41 后按阶段预期下降，Stage 4 mAP 曲线末端升至 ep100 峰值。confusion_matrix.png 计数为 awake 行 764/36/9、drowsy 行 33/1034/14、background 行 39/38/0。其类别行使用全类贪心框匹配，而 per-class 指标先按类别筛选匹配，所以固定阈值下的矩阵对角率与 per-class recall 不完全相等。这是定义不同，不能混读成同一统计量，尚无证据需要修改评测代码。
- **排行榜更新**：按检测 mAP，MobileOne-S2 0.8657、MobileOne-S1 0.8636、RepViT-M1.1 0.8619、MobileNetV3-Large 0.8572、HiFUNet-Tiny 0.8415。按 FI_MAE，MobileOne-S2 0.0607、HiFUNet-Tiny 0.0609、RepViT-M1.1 0.0619、HiFUNet-Full 0.0629、MobileOne-S1 0.0640、MobileNetV3-Large 0.0644。MobileNetV3 参数为 3.207M，比 Tiny 少 29.7%，检测 mAP 高 0.0157，但 FI_MAE 多 0.0035，因此它与 Tiny 在精度、FI、参数三目标上不能只给单一输赢结论。目标设备延迟仍未测。
- **论文发现**：MnasNet 的强证据来自按块分解的异构搜索空间和 Pixel 1 实测延迟奖励。它不能直接证明 MnasNet-1.3 在当前 640 检测加 FI 任务的效果。CPU-only 结构计数得到骨干 5,001,256 参数，未加载预训练权重、未触碰 CUDA，矩阵中的 5.259M 是完整 HiFUNet 参数口径。
- **文档动作**：MnasNet 文献卡扩成 16 节深读卡，新增分层 depthwise 核的研究假设和未执行代码草图。更新矩阵一 MobileNetV3 状态。LOOP.md 已从暂停文本更新为恢复中的状态。没有改训练代码或实验配置。
- **归因与下一检查点**：MnasNet 启发的分尺度核配置仍是 PENDING_VERIFICATION，未加入矩阵、未训练。先按矩阵完成余下主对照，再决定是否新增单变量项。下一轮重新读取最新 run 记录，并选一篇与尚待 PVTv2 对照相关的文献继续精读。

---

## Loop handoff 2026-12-29 / cycle resumed-2

- **输入与技能**：本轮按论文深读技能完成 PVT v2 本地完整 8 页 PDF、已有文献卡、实验矩阵、PVTv2-B0 配置与实现核验。来源包含方法 Figure 1–2、配置 Table 1、结果 Tables 2–6 与 Figure 4。
- **关键纠错**：旧 PVT 卡把 B0 的标准 SRA 与 Linear SRA 混写，并将 7×7 adaptive average pooling 归到 B0。原文 Table 1 明确 B0 使用 sr_ratio=(8,4,2,1)，只有带 -Li 后缀的变体采用固定 P×P，P=7。源码 Attention 类用 stride=sr_ratio 的卷积降采样，证实本地 B0 也不是 Linear SRA。
- **按 640 输入的结构推导**：PVTv2-B0 的四级查询空间为 160²、80²、40²、20²。标准 SRA 对应 K/V 空间约 20²，即每阶段 400 个 token。Linear SRA 的 7×7 是 49 个 token，但不能把这组数当作当前 B0。该计算来自配置和源码，不是运行时 latency 测量。
- **论文边界**：PVTv2-B0 ImageNet 224 分类报告 3.4M 参数、0.6 GFLOPs、Top-1 70.5%。Table 3 的 COCO RetinaNet B0 AP=37.2，detector 总参数 13.0M。PVTv2-B2-Li 的 Table 6 对照降低 GFLOPs 约 22%，同时 COCO AP 从 44.6 到 43.6。不能把这些论文数值当作 HiFUNet 训练结果，也不能预断 B0 会输给卷积骨干。
- **本地实测**：CPU-only、CUDA disabled、未加载权重实例化 B0 得到 3,409,760 backbone params，通道 (32,64,160,256)，strides (4,8,16,32)，stage SRA ratios (8,4,2,1)。完整 HiFUNet 的矩阵口径仍为 3.604M。没有运行训练或占用 GPU。
- **文献卡与建议**：PVT 卡已扩为 16 节，纠正标准 SRA 与 Linear SRA 边界，补充 640 分辨率 token 计数代码。增加 P2 detail adapter 作为研究假设，要求先完成 PVTv2-B0 基线并验证小脸指标后才能评估，不进入当前矩阵。
- **下一矩阵动作**：PVTv2-B0 仍待跑，按矩阵一统一协议排队。当前无正在运行训练，仍未启动新任务。先从真实 PVT run 产物更新结论，再决定是否进行 adapter 控制。

## Loop handoff 2026-12-29 / cycle resumed-3

- **回路与负责人**　Codex 主代理完成 Research、Experiment 与 Engineering 的只读复核。本轮未使用协作代理。
- **输入材料**　再次核对 AGENTS.md、LOOP.md、docs/EXPERIMENT_MATRIX.md、PVTv2 与 ShuffleNet V2 完整本地 PDF、两份文献卡、对应 YAML 和 backbone 源码。
- **PVTv2 页码复核**　按完整 8 页 PDF 逐页抽取文字。3.1 节、式 (1)–(2) 和方法 3.2–3.3 在 PDF 第 2 页，3.4 与 Table 1 在第 3 页，Table 2 在第 4 页，COCO Tables 3–5 在第 5 页，消融 Table 6 在第 6 页。已修正文献卡中 OPE、公式和 Table 6 的页码。此前 cycle resumed-2 只记录文献卡更新，没有记录此次页码纠错。
- **ShuffleNet V2 原文**　完整阅读 19 页 arXiv v1 PDF。准则 G1–G4 的受控实验在 Tables 1–4，PDF 第 4–6 页。ShuffleNet V2 结构见 Figure 3 与 Table 5，第 7–8 页。COCO V2/V2* 对照见 Table 7，第 13 页。分类速度与精度见 Table 8，第 14 页。原文 2× 分类网络 7.4M 参数含分类尾部，不能和 HiFUNet backbone 参数直接比较。
- **源码与参数计数**　使用 DDD 环境，设置 `CUDA_VISIBLE_DEVICES` 为空，关闭预训练后实例化项目完整模型，仅统计参数，不做前向或训练。ShuffleNet V2-x2.0 backbone 为 3,342,052，HiFUNet 总参数为 3,614,863，输出通道为 (24,244,488,976)，stride 为 (4,8,16,32)。完整模型数值与矩阵 3.615M 相符。
- **文献卡纠错**　旧 ShuffleNet V2 卡写 backbone 约 5.345M，超过完整 HiFUNet 参数，和源码实例化结果冲突。该数字和“50% identity 因而天然表达不足”等未经项目证据支持的定性表述已移除。卡片扩为 16 节深读卡，原文事实、项目实测和研究假设分别标记。新增的 V2* 感受野方向仍是 PENDING_VERIFICATION，未改代码或配置。
- **训练现场**　首轮 PowerShell 进程查询曾把自身命令文本内的 `train.py` 字符串误匹配为启动器。随后在 WSL 使用进程表核查，没有 Python 训练进程。PVTv2 run 目录也尚未创建。当前没有进行中的训练。本轮未启动、停止或改动训练。
- **仓库动作**　LOOP.md 的暂停状态已更正为持续推进。docs/EXPERIMENT_MATRIX.md 的 MobileNetV3 完赛状态分隔符已调整。矩阵一 PVTv2-B0、ShuffleNetV2-x2.0、MNASNet-1.3 与 YOLO26n 仍按原表待运行，本轮未增加实验。
- **下一检查点**　先从完整矩阵和最新现场重新核对，再按用户已授权的矩阵一顺序决定是否启动下一项。任何训练启动都只使用单卡且保持可见终端。PVTv2 当前仍未运行。

## Loop handoff 2026-12-29 / cycle resumed-4

- **最新现场纠正**　cycle resumed-3 写入时查询到 PVTv2 尚未运行。随后在启动新任务的只读预检中发现已有前台 PVTv2-B0 任务，因此没有启动第二份。
- **进程证据**　2026-12-29 23:23，WSL 的 PID 39866 正在执行 `python train.py --config configs/hifunet_detection_fi_pvtv2_b0_staged.yaml`，PID 40212 与 40213 是其子进程。运行脚本位于 Windows Terminal 前台。没有其他训练任务。
- **当前轮次边界**　截至 23:23，run 目录已有预训练骨干缓存、标签分布图和首批可视化，但尚无 `results.csv`、`last.pt` 或 `best.pt`，所以尚未获得可报告的 epoch 指标。当前只确认训练仍活跃，不推断已经完成第 1 轮。
- **资源与数据核查**　23:21 读取到 RTX 4060 Laptop GPU 显存使用约 7.3/8.2 GiB、利用率 99%。训练数据根目录实际包含 `data.yaml`、`images`、`labels`、`auxiliary` 与 `analysis`。之前按根目录下的 `train` 子目录检查导致误报缺失，现已按配置路径纠正。
- **不干预边界**　不暂停、不重启、不修改数据或配置、不并发启动其它实验。等待首个 CSV 行落盘后，再按四阶段语义读取完整指标。

## Loop handoff 2026-12-29 / cycle resumed-5

- **Loop 与范围**：Experiment loop 复核 MobileNetV3-Large 完赛数据和 PVTv2-B0 当前训练现场。Engineering loop 更新 week2 日报、周报和矩阵一实时状态。Research loop 将近期 MnasNet、PVTv2、DySample、CA、SimAM 与 BiFPN 文献—实现核验归纳进报告。
- **完赛证据**：MobileNetV3-Large 结果来自 `.data/runs/fatigue_hifunet_mobilenetv3_large_staged_100ep/hifunet_detection_fi/results.csv` 与 `per_class_metrics.csv`。ep100 为 P=0.9463、R=0.9739、mAP50=0.9809、mAP50-95=0.8572。FI_MAE 最低值为 0.0644@ep98，last.pt 对应 ep100。分类别指标已写入 week2 报告。
- **现场快照**：2026-12-29 23:25（北京时间），WSL PID 39866 的 PVTv2-B0 训练进程仍在运行。run 目录已有训练 batch 与验证预览。尚无 `results.csv`、`per_class_metrics.csv`、`last.pt` 或 `best.pt`，未报告 epoch 指标。该快照的 GPU 使用为 3384/8188 MiB、利用率 27%。不干预训练。
- **研究边界**：PVTv2-B0 标准 SRA、MnasNet latency-aware NAS、DySample+ 与本地 A2 映射已作为文献/实现证据记录。A3 同时包含 CA 与 SimAM，A4 为多项变更的 BiFPN-inspired 融合包，均不据此做单模块因果归因。CARAFE 区域条件方向仍为待验证假设。
- **工程变更**：更新 `docs/reports/week2/日报.md` 与 `周报.md`，将 PVTv2-B0 的矩阵行和执行速查更新为训练中状态。训练代码、配置和 checkpoint 均未修改。验证范围为读取 Markdown 内容、真实 CSV/产物与 WSL 进程/GPU 快照。
- **下一检查点**：等 PVTv2-B0 首个 `results.csv` 或 checkpoint 落盘后再读取 epoch、阶段和指标，然后继续矩阵一其余主对照。

## Loop handoff 2026-12-29 / cycle resumed-6

- **现场补充**：截至 23:32（北京时间），WSL PID 39866 仍为运行态，主进程 CPU 使用约 85.3%。RTX 4060 Laptop GPU 使用约 3520/8188 MiB、利用率 31%。PVTv2-B0 run 目录已有验证预览，`results.csv`、`per_class_metrics.csv`、`last.pt` 和 `best.pt` 仍未落盘。尚无可核验 epoch 指标。
- **文档同步**：week2 日报与周报快照更新到 23:32。`docs/EXPERIMENT_MATRIX.md` 的 PVTv2-B0 状态同步为前台训练中、首个 CSV/checkpoint 未落盘。训练进程未被干预。
- **演示稿检查**：`docs/reports/week2/周报.pptx` 是 3 页占位符模板。原文件未修改。仅为查看现状在 PowerPoint 中打开了该模板。
- **下一检查点**：等 PVTv2-B0 的首个 CSV/checkpoint 出现，再把 epoch、阶段和指标写入训练记录与周报。

## Loop handoff 2026-12-29 / cycle resumed-7

- **实验现场**　截至 23:33，PVTv2-B0 首个训练轮次已写入 `results.csv`，前台进程仍在运行。`last.pt` 元数据为 epoch 1，尚未发现 `best.pt`。本轮只读取文件和进程状态。
- **协议与阶段**　ep1/100，Stage 1 `detection_warmup` ep1/40。该阶段 FI、eye 和 mouth loss weights 均为 0，当前 FI_MAE 只作阶段记录，不能作为完赛 FI 结果。
- **总指标**　train box/classification/FI/eye/mouth/total loss=2.1175/0.5966/0/0/0/2.7140。val P/R/mAP50/mAP50-95=0.5678/0.4850/0.5328/0.2845。val box/classification/FI loss=0.7254/0.4027/0.0507，FI_MAE=0.3068，val total loss=1.1433。
- **分类别指标**　awake P/R/AP50/mAP50-95=0.5236/0.5760/0.5007/0.2689，GT=809。drowsy P/R/AP50/mAP50-95=0.6121/0.3941/0.5649/0.3001，GT=1081。drowsy recall 属于随机初始化早期阶段读数。
- **解释边界**　这些数字只描述 PVTv2-B0 的首轮，不放入完赛榜。参数量沿用矩阵完整 HiFUNet 3.604M 口径。论文 ImageNet 与 COCO 数字不纳入本地排名。
- **下一检查点**　保持训练不受干预，继续按 results.csv、per_class_metrics.csv 和 last.pt 元数据只读核对，待后续阶段再解释 FI 与联合微调表现。

## Loop handoff 2026-12-29 / cycle resumed-8

- **Research loop**　按论文深读技能完整核对 ShuffleNet V2 19 页 PDF 和 EfficientDet 10 页 PDF，并复核 PVTv2 8 页 PDF 的页码。ShuffleNet 与 EfficientDet 文献卡均扩展为 16 节深读卡，区分原文事实、本地执行和待验证假设。
- **PVTv2 页码纠正**　PVTv2 OPE、式 (1)–(2) 在 PDF 第 2 页，CFFN 和 Table 1 在第 3 页，Table 6 在第 6 页。对应文献卡已纠正之前偏移的页码。
- **ShuffleNet V2 纠错**　项目无预训练权重实例化测得 backbone 3,342,052 参数、完整 HiFUNet 3,614,863 参数。旧文献卡的 5.345M 与完整模型计数冲突，已改正。50% 通道 identity 的结构被标为论文设计和待测机制，不再先验写成模型缺陷。
- **EfficientDet 与 A4**　论文 Table 5 位于 PDF 第 7 页，weighted BiFPN 为 44.39 AP、unweighted 为 43.94 AP。Table 6 位于第 8 页，fast fusion 的 GPU speedup 为 1.26x–1.31x。项目 A4 是 top-down concat 加 bottom-up 快速加权融合，并组合 DySample、CA、SimAM、FI_CA 与 uncertainty，属于混合融合包。新假设只建议未来受控切换 top-down `fusion_mode`，当前未加入矩阵。
- **Experiment loop**　PVTv2-B0 ep1 数据见 cycle resumed-7。该轮是 Stage 1 detection warmup，FI loss 权重为零。早期 FI_MAE 和检测指标均不作为完赛比较。
- **Engineering loop**　更新三份文献卡、AGENTS.md、docs/EXPERIMENT_MATRIX.md、week2 日报和周报。未改源码、YAML 或训练进程。
- **质量检查**　三个深读卡均有 16 个编号章节。PDF 页码通过本地逐页提取核对。`git diff --check` 无空白错误，只有既有 CRLF/LF 提示。
- **下一检查点**　继续只读跟踪 PVTv2-B0 的下一轮 CSV 和 checkpoint，训练完成后再进入矩阵一余下对照。

## Loop handoff 2026-12-29 / cycle resumed-9

- **现场轮询**　2026-12-29 23:45 再读 PVTv2-B0 的 `results.csv`，仍为 1 行、最新 ep1。`last.pt` 时间仍为 23:33:15。WSL 主进程 PID 39866 仍运行，DataLoader 子进程仍存在，GPU 使用约 7.4/8.2 GiB。
- **结果边界**　ep2 尚未写入 CSV 或 checkpoint。沿用 ep1 指标作为当前最新持久化数据。没有根据进程时长推算轮次。
- **操作**　未暂停、重启或并发启动任务，也未修改训练配置。

## Loop handoff 2026-12-29 / cycle resumed-10

- **研究依据**　已完成结果中 MobileOne-S2 为 0.8657 mAP50-95 / 0.0607 FI_MAE，MobileNetV3-Large 为 0.8572 / 0.0644，HiFUNet-Tiny 为 0.8415 / 0.0609。PVTv2 当前只到 Stage 1 ep1，不能用于完赛对比。相关证据来自矩阵和真实 run CSV。
- **近期优先级**　继续矩阵一既定队列并完成 PVTv2-B0，再跑 ShuffleNetV2-x2.0、MNASNet-1.3、YOLO26n。对论文中的 SRA、channel split 或 BiFPN 设计不预判本地增益。
- **矩阵二方向**　以 MobileOne-S2/A1 为锚点执行 U0、A0 和 A2 对照。A2重点记录 AP75 与小人脸指标。若继续 CA、SimAM 归因，在 A2 基础上分别添加 CA-only 和 SimAM-only，再与 A3 组合结果比较。A4按混合融合包处理，并另做相同结构下 fixed/uncertainty 对照。
- **收益与证据边界**　Tiny 的 FI_MAE 比 MobileNetV3-Large 低 0.0035，但 mAP50-95 低 0.0157，参数更多。该对照提示存在精度与 FI 的平衡目标，不证明具体结构因果。每个当前模型仅单 seed，候选确定后按 R1 补 seed 3407 和 2026。
- **端侧方向**　只在精度筛选后进入重参数化、量化和同设备延迟实测。参数量和 FLOPs 不能替代目标设备测量。
- **本轮动作**　本建议未修改实验矩阵、源码或 YAML。继续只读监测前台 PVTv2 进程，等新的 CSV 行落盘后再调整实时指标。

## Loop handoff 2026-12-29 / cycle resumed-11

- **回路与输入**　Codex 主代理继续整合 Research、Experiment、Engineering 证据。复核了当前 AGENTS.md、LOOP.md、实验矩阵、MobileNetV3-Large 完整 run 文件、PVTv2-B0 最新 CSV、分类别 CSV、checkpoint、训练进程、损失源码和 uncertainty 文献卡。未使用协作代理。
- **MobileNetV3-Large 完赛**　真实 `results.csv` 共 100 行。ep100 的 P/R/mAP50/mAP50-95 为 0.9463/0.9739/0.9809/0.8572。`best.pt` 为 ep98，FI_MAE=0.0644，`last.pt` 为 ep100，FI_MAE=0.0651。ep100 awake P/R/AP50/mAP50-95=0.9450/0.9765/0.9775/0.8558，drowsy=0.9477/0.9713/0.9843/0.8587。
- **混淆矩阵定义**　图中使用 confidence=0.25、IoU=0.50 的跨类别全局贪心匹配。per-class Precision/Recall 使用各类别独立匹配，两者的 Recall 不应按对角线直接互换。该差异由 `engine/detection_metrics.py` 的实现可复核。
- **训练曲线处理**　`engine/plots.py::save_results_plot` 原来在训练/验证图例中使用重复的 loss 字段名，且首面板标题只称 total training loss。现在区分 training 和 validation，并将总 loss 标题改为 train/validation。使用 DDD 环境从真实 100 行 `results.csv` 重生成 MobileNetV3-Large `results.png`，并检查图例、峰值与最小值标注。没有改结果 CSV schema，也未重算 confusion matrix。
- **Research loop 发现**　论文卡新增 Kendall et al. CVPR 2018 第 3–4、7–8 页定位及 HiFUNet 源码映射。`MultiTaskLoss.forward` 的 uncertainty 分支将非零阶段权重当作任务开关，数值 ramp 幅度不再缩放任务项。MobileNetV3-Large 使用 fixed 默认值，不能作为 uncertainty 实证。该实现观察尚未通过实验检验，不据此归因 A4 指标。
- **PVTv2-B0 现场**　run 为 `.data/runs/fatigue_hifunet_pvtv2_b0_staged_100ep/hifunet_detection_fi`。截至 2026-12-29 23:51，`results.csv` 与 `last.pt` 已到 ep2/100，Stage 1 `detection_warmup`，PID 39866 为唯一训练父进程，子进程为 DataLoader worker。终端为可见的前台 WSL 控制台，没有第二份训练。GPU 为 RTX 4060 Laptop，使用约 7.3/8.2 GiB，利用率约 86%，无 OOM。
- **PVTv2-B0 ep2 数据**　train box/classification/total loss=0.6043/0.3702/0.9745。val P/R/mAP50/mAP50-95=0.6668/0.5813/0.7161/0.4745，box/classification/FI loss=0.4684/0.3248/0.0525，FI_MAE=0.3096。awake P/R/AP50/mAP50-95=0.6620/0.5834/0.7139/0.4856，drowsy=0.6717/0.5791/0.7184/0.4634。Stage 1 FI 与 eye/mouth 权重为零，FI_MAE 只作过程读数，不进入完赛榜。`per_class_metrics.csv` 的预测数合计 563,904，接近配置 `max_detections=300` 在 1,890 张验证图上的总上限，解释当前验证汇总 CPU 时间较长的一个可核验条件。未改评估协议。
- **工程记录**　已更新矩阵一 MobileNetV3-Large 完赛指标与 PVTv2-B0 ep2 进度。训练配置和训练中的代码均未修改。未运行测试套件。训练现场仍只读监测。
- **下一检查点**　继续检查 PVTv2-B0 新的 `results.csv` 行、`last.pt` 元数据、分类别指标与进程状态。完成 PVTv2-B0 后按矩阵一顺序进入 ShuffleNetV2-x2.0。

## Loop handoff 2026-12-29 / cycle resumed-12

- **职责与输入**　Codex 主代理继续承担 Research、Experiment、Engineering 三回路整合。复核 AGENTS.md、LOOP.md、完整实验矩阵、PCGrad 论文 PDF、既有文献卡、`losses/multitask.py`、`engine/trainer.py` 与 PVTv2-B0 实际产物。未使用协作代理。
- **Research 来源范围**　本地 PCGrad PDF 的正文第 1–9 页及图表已逐页核对，第 10–13 页为参考文献。正文引用的多个附录不在本地 PDF 中，深读卡明确记录了该来源缺口，没有声称复核附录证明或补充实验。文献卡已整理为 16 节，并区分原文事实、项目材料、AI 分析和研究假设。
- **研究建议及边界**　PCGrad 作为矩阵一之后的候选方向。先在 MobileOne-S2 固定 checkpoint 和固定批次上只读测 Stage 3/4 的 detection、FI、eye/mouth 梯度范数与共享 backbone/neck 的成对余弦相似度。只有出现稳定负向冲突及范数差异时，才按相同协议做 vanilla/PCGrad 单变量对照。现有 HiFUNet 与基线分数不证明存在梯度冲突，当前不改矩阵一、源码或配置。
- **本地映射**　`MultiTaskLoss.forward` 提供 detection、FI、eye/mouth 三类损失项，trainer 现对加权 total loss 反传一次。PVT 配置 Stage 1 只启用检测，Stage 2 冻结共享 backbone/neck，该结构意味着梯度诊断应聚焦联合训练阶段并限定共享参数。
- **Experiment 现场**　2026-12-30 00:01（北京时间）WSL 前台 PID 39866 仍执行 PVTv2-B0，启动脚本 PID 39860。`results.csv` 与 `last.pt` 最新修改时间分别为 2026-12-29 23:51:02 和 23:51:04，最新持久化 epoch 仍为 2/100，尚不能推断 epoch 3 已结束。Stage 1 指标 P/R/mAP50/mAP50-95=0.6668/0.5813/0.7161/0.4745，FI_MAE=0.3096 仅为过程记录。主进程累计 CPU 时间约 48 分钟、单次查询 CPU 约 97%，GPU 使用约 7214 MiB、瞬时利用率 26%。短时未落盘但计算进程活跃，不能据此判定卡死。未暂停、重启、并发或修改训练。
- **Engineering 更新**　将本文件动态区 PVT 状态同步到 ep2，矩阵把 12 组主对照与可选 YOLO26n 的数量标识分开，PVT 快照仍为 ep2。矩阵一剩余队列维持 PVT 完成后再跑 ShuffleNetV2-x2.0、MNASNet-1.3 和可选 YOLO26n。打开 PVT `results.png` 时发现 FI_MAE 面板标题为 validation，但图例显示 training，蓝线数值与 CSV 的 `val/fi_mae` 相符，问题限于图例。由于训练仍在更新图，本轮不改绘图源码，等任务结束后修正标签并从 CSV 重生成、检查该图。另由 evaluator 源码确认 AP 会在 CPU 上按类别、按 IoU 阈值遍历并匹配低置信度预测。该路径可能解释一部分长验证耗时，但尚未确认当前主进程正处于该阶段，训练完成后再做计时剖析，保持评估协议不变。
- **验证**　直接从 CSV、`per_class_metrics.csv`、checkpoint 修改时间、`results.png`、`confusion_matrix.png`、WSL 进程表及 GPU 查询核实状态。PCGrad 方向只做文献与源码映射，未执行 GPU 诊断或训练。`git diff --check` 无空白错误，仅有既有换行符转换提示。
- **下一检查点**　保持 PVT 前台训练不受干预，待新 `results.csv` 行或 checkpoint 落盘后再更新轮次与完整指标。
- **现场续报（2026-12-30 00:06）**　`results.csv` 与 `last.pt` 分别于 00:05:21、00:05:24 更新，最新为 ep3/100、`detection_warmup` 3/40。train box/classification/total loss=0.4262/0.3143/0.7406，val P/R/mAP50/mAP50-95=0.6319/0.8263/0.7868/0.5692，val box/classification loss=0.3499/0.2884，FI_MAE=0.3098（本阶段未训练 FI）。awake P/R/AP50/mAP50-95=0.6642/0.7701/0.7887/0.5801，GT=809，drowsy=0.5996/0.8825/0.7848/0.5583，GT=1081。混淆矩阵在 conf=0.25、IoU=0.50 的跨类别全局匹配下，awake 真值计数为 354 awake / 360 drowsy / 95 background，drowsy 为 239 / 734 / 108，不能用其对角线替代 per-class Recall。进程仍活跃，GPU 使用约 7202 MiB、利用率 83%。以上是阶段性快照，不进入完赛排名。

## Loop handoff 2026-12-30 / cycle resumed-13

- **Research loop 与来源**　完整核对 Yang et al., *Focal and Global Knowledge Distillation for Detectors*（CVPR 2022）本地 10 页 PDF。正文 pp. 1–8、全部主文表格和图注已读取，参考文献 pp. 9–10。FGD 通过 GT 前景/背景平衡、教师空间/通道注意力及 GCBlock 全局关系蒸馏检测特征，主文的 COCO 点结果不能直接外推到本数据。
- **实现映射**　HiFUNet `network.py::forward` 暴露 `fused_features`，HMFD 四尺度统一到 `fusion_channels=64`。S2 与 Tiny 配置使用相同 neck 宽度及 MobileOne-S2 family，Tiny 的 backbone stage depths 为 `[2,8,6,1]`。静态接口提示特征蒸馏可行，仍须核验教师/学生各尺度形状、预处理和 checkpoint。
- **研发建议**　S2 为当前教师候选，Tiny 与其 mAP50-95 差 0.0242、FI_MAE 差 0.0002。矩阵一和核心矩阵二完成后，可在 Tiny 上只增加训练期检测 neck FGD，保留原 FI/眼口监督，教师冻结且不进入推理图。Stage 2 检测 loss 关闭时不能由蒸馏损失重新激活检测梯度。先做 vanilla-Tiny 对 FGD-Tiny 匹配对照，再在有收益时分 focal-only 与 focal+global，正式结论补三种子。论文的新颖性和本项目净收益均未验证。
- **Experiment 现场**　2026-12-30 00:12，WSL 前台 PID 39866 仍活跃。`results.csv` / `last.pt` 时间仍为 00:05:21 / 00:05:24，latest ep3/100、Stage 1。主进程 CPU 使用约 99%，GPU 使用 7270 MiB、瞬时利用率 36%。没有据此判为卡死，也未干预训练。
- **工程记录**　更新 FGD 文献卡为 16 节，补入准确页码、表格结果、论文限制和 HiFUNet 可证伪实验计划。AGENTS 与矩阵的当前快照仍是 ep3。没有修改训练源码、YAML 或运行进程。
- **补充指标门禁**　代码搜索确认当前 evaluator 只返回 AP50 与 AP50-95，不输出 AP75 或面积分桶 AP。矩阵 A2 虽要求检查 AP75/小目标 AP，实施前需要在 PVT 训练结束后准备同版本辅助评测并复评 A1/A2。当前只把该缺口记录到矩阵，不改活动训练读入的评估模块和 CSV schema。
- **图表和评估核验**　PVT 最新曲线已检查，FI_MAE 面板曲线取自 `val/fi_mae`，图例仍误写为 training。混淆矩阵的跨类全局匹配结果与按类 Recall 口径不同。AP 路径在 CPU 上按类和 IoU 阈值遍历预测，可能贡献验证耗时，当前活跃进程所在阶段仍未确认。等训练停止后再修正绘图标签及剖析 CPU 验证时间。
- **验证**　检查 16 节卡标题、CSV、分类别 CSV、checkpoint 与图片时间、WSL 进程/GPU。`git diff --check` 无空白错误，只有行尾格式提示。
- **下一检查点**　继续只读跟踪 PVTv2-B0，发现新 epoch 后更新主表和完整分类别指标。

## Loop handoff 2026-12-30 / cycle resumed-14

- **现场续核（00:13 北京时间）**　读取 PVTv2-B0 的真实 CSV、分类别 CSV、checkpoint 时间戳、进程表和 GPU 使用。ep3/100 为最新已落盘结果，run 继续在前台运行。父进程 PID 39866，GPU 使用 7311 MiB、瞬时利用率 31%，主进程 CPU 约 99%。列表中只有这一训练父进程及其 DataLoader 子进程，未发现第二份训练任务。
- **EP3 指标**　detection_warmup 3/40。train box/classification/total loss=0.4262/0.3143/0.7406。val P/R/mAP50/mAP50-95=0.6319/0.8263/0.7868/0.5692，box/classification/FI loss=0.3499/0.2884/0.0565，FI_MAE=0.3098。awake P/R/AP50/mAP50-95=0.6642/0.7701/0.7887/0.5801，drowsy=0.5996/0.8825/0.7848/0.5583。FI 指标仍非已训练表现。
- **绘图修改时间边界**　`engine/plots.py` 的首轮标签改动时间为 2026-12-29 23:10:28，MobileNetV3-Large 的结果曲线于 23:10:41 重生。按当前 PVT 进程 elapsed 反推其启动时间约为 23:11:37，两次文件修改均早于该进程。查看 PVT ep3 `results.png` 后发现训练/验证 loss、P/R、mAP 图例可区分，但 `Validation FI MAE` 面板仍误标成 `training`。当前遵守训练中只读源码的边界，不再改图代码。该图例修正和两组图重生成待 PVT 结束后完成。
- **研究与工程边界**　MobileNetV3 结果已经完赛并在矩阵记为最终值。PVT ep3 仅记录阶段性趋势，不加入完赛排行榜。PVT 配置、训练逻辑、损失实现和 `results.csv` schema 均未改动。未运行测试套件。矩阵与本文件的动态状态已同步到 ep3。
- **下一检查点**　继续只读核对 PVT 新的 CSV/checkpoint 与活动进程。当前 ep1–3 的 mAP 上升不能当作收敛结论。完成该组后修正 `val/fi_mae` 图例、重生成并复查结果图，再进入 ShuffleNetV2-x2.0。
- **现场续核（00:17 北京时间）**　CSV/checkpoint 仍停在 ep3，时间为 00:05:21/00:05:24。前台 PID 39866 elapsed 约 66 分钟，累计 CPU 时间约 65 分钟、查询 CPU 约 99%，GPU 使用约 7664 MiB、瞬时利用率 33%。该进程仍为活动态，因此保留原训练并继续观察，没有因落盘间隔采取重启。

## Loop handoff 2026-12-30 / cycle resumed-15

- **Engineering 范围**　重读 AGENTS.md、LOOP.md、实验矩阵与 PCGrad 文献卡。用户最新明确要求任何因故中断后的训练必须在可见前台终端启动。本次停止前先确认 `last.pt` 原子保存到 ep3，checkpoint 含 optimizer 与 RNG 状态，`train.py` 恢复路径会载入 `last.pt`、恢复状态，并将结果表收敛到已完成 epoch。
- **PVT 现场**　截至 00:19，CSV/checkpoint 仍为 ep3/100，文件最后写入 00:05:21/00:05:24，前台 PID 39866 持续约 68 分钟。CPU 约 100%，GPU 瞬时利用率约 10%，ep3 后约 15 分钟没有新持久化结果。根据用户的前台命令要求，向该父进程发 SIGINT 有序收束，确认 `last.pt` 和 `results.csv` 保持 ep3。00:26 通过 Windows Terminal 可见新标签重启原配置，启动父进程 PID 44115、训练进程 PID 44121。00:27 进程仍活动，尚未出现 ep4 CSV 行，等待新 epoch 作为恢复确认。
- **评测耗时诊断**　`engine/evaluator.py::evaluate_model` 在验证 batch 遍历后进入 `calculate_detection_metrics`。旧 `engine/detection_metrics.py::_class_ap_and_pr` 对每类、10 个 IoU 阈值分别重新遍历该类全部候选，PVT ep3 的分类候选共 562,050，接近 `300×1,890` 上限。该源码与 CPU/GPU 快照支持“AP 后处理是主要耗时来源”的判断，但没有 profiling trace 证明中断瞬间恰在该函数。
- **工程修复**　在 `engine/detection_metrics.py` 增加跨 IoU 阈值共享的分图 overlap 计算和独立匹配状态。以旧 `_match_detections` 为 oracle，200 组随机多图/多框用例、0.50–0.95 十个阈值、置信度筛选的 P/R、精确阈值、重复框、多 GT 与无 GT 边界，以及完整两类 P/R/AP50/mAP50-95 输出逐项一致。CPU 合成基准 100 图×300 候选：旧匹配 19.3311 秒，新匹配 0.5295 秒，约 36.51×。这是合成 CPU 匹配时间，不代表实际 PVT epoch 加速幅度。
- **Research loop**　复核 Yu et al., *Gradient Surgery for Multi-Task Learning*（NeurIPS 2020）现存卡及本地 13 页 PDF。正文 pp. 1–9，参考文献 pp. 10–13，tragic triad 见 p.3，Algorithm 1 与完全反向梯度的收敛边界见 p.4，NYUv2/CIFAR-100/CelebA Table 1–3 见 p.7，Meta-World Figure 4/结论见 p.9。源码映射核实 `MultiTaskLoss` 有 detection、FI、eye/mouth 三项，Stage 1 仅检测、Stage 2 仅 FI head 可训练、Stage 3/4 才共同更新共享表示。PCGrad 仍是矩阵一完成后候选诊断，未加入当前矩阵或训练代码。
- **验证与边界**　`py_compile` 通过，`git diff --check` 无空白错误，仅显示既有行尾转换提示。未修改配置、CSV schema、模型结构或数据划分。PVT 图中 FI_MAE 图例误写为 training 的问题仍待该组完赛后修复。矩阵已记录 ep3 保留、前台续训和合成速度测试限制。
- **下一检查点**　只读监测 PID 44121，等 `results.csv` 与 `last.pt` 更新后确认恢复轮次并读取全量指标。若新 matcher 的实跑评测仍异常缓慢，再按实际 profiling 决定下一步，PVT 完赛后先修图例并复查，再运行 ShuffleNetV2-x2.0。

## Loop handoff 2026-12-30 / cycle resumed-16

- **回路范围**　针对用户询问的科研方向复核 AGENTS.md、LOOP.md、docs/EXPERIMENT_MATRIX.md、PVTv2-B0 CSV/checkpoint、S2/Tiny/MobileNetV3-Large 的真实结果与 per-class CSV，并核对本地 FGD/PCGrad 文献卡。外部检索为方向勘察，不是系统综述。
- **Experiment 现场**　00:31 北京时间，PVTv2-B0 前台 launcher PID 44115、训练父进程 PID 44121，自 00:25:56 活跃，DataLoader 子进程 PID 44290/44314。当前 results.csv/last.pt 仍停在 ep3/100（文件写入 00:05:21/00:05:24），不推断 ep4 已完成。GPU 使用 7557 MiB、利用率 83%。已有 cycle resumed-15 记载由可见 Windows Terminal 恢复，本轮 Codex 未启动或干预。
- **已完赛数据**　直接从 CSV 读取 S2 mAP50-95=0.8657@ep100、FI_MAE=0.0607@ep96，Tiny=0.8415@ep100、0.0609@ep99，MobileNetV3-Large=0.8572@ep100、0.0644@ep98。per-class drowsy Recall 为 S2 0.9732、Tiny 0.9630、MobileNetV3-Large 0.9713。Tiny 相比 S2 少 26.3% 参数，但 mAP50-95 低 0.0242、FI_MAE 高 0.0002，是精度/参数/FI 权衡候选，不能称已胜出。
- **Research 建议**　先完成统一协议矩阵一，再按矩阵二拆解 U0/A0/A2，A2 前准备 AP75/小脸辅助评测而不改 CSV schema，CA/SimAM 用单变量对照防混杂。随后可测试冻结 S2→Tiny 的 FGD 检测蒸馏，保留 FI/眼口监督且做匹配对照。PCGrad 先以共享参数任务梯度夹角/范数诊断为门槛。CVPR 2022 FGD、NeurIPS 2020 PCGrad 和 DMD 来源均已外部核对，DMD 只作未来外部验证候选，需先核对标签、授权、driver-disjoint 划分。
- **溯源风险**　MobileNetV4 YAML 当前 output_dir 指向 fatigue_hifunet_mobilenetv4_pretrained_staged_100ep，该目录未找到 CSV，100 行结果实际位于 fatigue_hifunet_mobilenetv4_staged_100ep。本轮不改 YAML 或历史记录，待工程核对。
- **Engineering**　AGENTS 动态区及矩阵 PVT 状态已更新为活跃进程、最新落盘 ep3。训练代码和 YAML 未改。git diff --check 无空白错误，只有既有 LF/CRLF 提示。
- **下一动作**　训练期间只读跟踪 PVT 新 CSV/checkpoint，拿到下一次落盘后报告完整 epoch 与类别指标，随后遵照矩阵一继续 ShuffleNetV2-x2.0、MNASNet-1.3。

## Loop handoff 2026-12-30 / cycle resumed-17

- **Research loop 与来源**　对本地完整 25 页 Chen et al., *Lightweight and Real-Time Driver Fatigue Detection Based on MG-YOLOv8 with Facial Multi-Feature Fusion* 做标准 16 节深读，PDF 正文 pp. 1–23，References pp. 23–25。以 MDPI 出版页核对作者、卷期、文章号和 DOI。出版页未找到单独 correction/erratum/retraction 标记。本地文献卡已更新为 16 节，涵盖模块公式、数据、表格证据、边界与可证伪假设。
- **关键纠偏**　Table 6 的 YOLOv8s baseline mAP@0.5=0.830，完整 MG-YOLOv8=0.818，Precision 0.889→0.910，参数 11.13M→7.88M，GFLOPs 28.6→20.1。原文“整体检测准确性提升”的叙述比表格结果更强。YawDD 94.5% 是 298 段过滤墨镜后的视频级三分类准确率，不能与 HiFUNet 帧级 mAP/FI_MAE 排行混比。作者指出说话嘴部可能被误判为哈欠，并计划补更多参与者和 Recall/F1。
- **HiFUNet 映射**　本文的轻量可证伪启发是把帧级检测和视频级告警稳定性分开评估。若本地数据具有完整视频/驾驶员标识，可在完赛模型上做不训练的 EWMA/滞回后处理对照，评价 drowsy 事件 Recall、误警/小时和告警延迟，驾驶员分组，避免重叠滑窗泄漏。该方向目前仅为研究假设，未加入矩阵，数据标识可用性待查。
- **Experiment 现场**　截至 00:40，PVTv2-B0 训练父进程 PID 44121 仍为运行态，elapsed 约 14 分 48 秒，CPU 约 83%，CSV/latest checkpoint 仍是 ep3（00:05:21/00:05:24），GPU 使用约 3542 MiB、利用率约 37%。没有依据进程时长推断 ep4 或卡死。未暂停、重启或启动其它 GPU 工作。
- **工程动作与验证**　更新本地 MG-YOLOv8 文献卡和 AGENTS 动态状态，未修改训练源码、YAML 或 results.csv schema。论文表格数字对照本地 PDF 与出版社页。文档差异检查无空白错误，只有既有 LF/CRLF 提示。
- **下一动作**　只读等待 PVT 新 CSV/checkpoint 落盘，随后按矩阵一阶段语义读取全量指标，并继续剩余主对比队列。

---

## 导师阶段性方向指引（长期记忆 · 2026-12-30）

> [!IMPORTANT]
> **前提：矩阵一 12 组主对照已全部收口完赛（2026-12-31，已移除 `YOLO26n` 骨干与配置）。**
> 本节为全组后续推进的**总方向锚点**。所有 Research / Experiment / Engineering 回路在进入矩阵二及自研迭代前必须先对齐以下判断与顺序。

### 1. 基于实测数据的三条核心判断

（数据来自 `results.csv` 的分阶段核验：`ep20 / 40 / 50 / 80 / 96 / 99 / 100`，`Tiny` / `Full` 均已完成 100 轮）

1. **`HiFUNet-Tiny` 方向成立，但检测被“打包式叠加”拖慢了**：`Tiny (4.564M)` 双指标击败 `Full (6.254M)`（`mAP50-95: 0.8415 > 0.8325`，`FI_MAE: 0.0609 < 0.0629`），且 `FI_MAE` 稳坐帕累托前沿（全系第 2，仅差 `S2` `0.0002`）。短板集中在检测 `mAP50-95`（落后 `S2` `-0.0242`、落后 `S1` `-0.0221`），主差距在 `Precision (0.9246)` 而非 `Recall (0.9673)`。
2. **头号病灶在 Stage 1（`detection_warmup`），不只是 `uncertainty`**：在 **`ep40`（`FI` 与 `eye_mouth` 权重全为 `0`）**，`Tiny` 只有 **`0.8102`**，已经落后 `S2 (0.8558)` **`-0.0456`**、落后 `S1 (0.8484)` **`-0.0382`**，`Full` 只有 **`0.7911`**。而在 `ep40→100` 期间 `Tiny` 反而猛追 `+0.0313`（`S2` 仅 `+0.0099`）且末轮仍未完全饱和。一次性叠加 `DySample(P2–P4) + CA(P2,P3) + SimAM(P2) + bidirectional_fusion + FI_CA + uncertainty` 严重拖慢了前期优化。**次要隐患**：Stage 2–4 开启 `uncertainty`（`log_vars` 限幅 `[-4, 4]`）后，`Tiny` 的 `train/total_loss` 跌到 **`-3.2494`**（`Full` 为 `-3.1963`），放大了小量级辅助损失并破坏总损失可比性。
3. **宽度缩放底座优于单纯砍深**：`MobileOne-S1`（`3.839M / 3.779M`）比 `Tiny-v1`（`4.564M / 4.511M`，砍 `S2` `stage3` 深度 `10→6`）轻 **16%**，却在 `ep40` 就到 **`0.8484`**、`ep99` 达到 **`0.8636`**。

### 2. 矩阵一收口后的全组总路线（先减法、再换基座、后精准加法）

1. **先做减法止血（矩阵二单变量消融）**：以 `MobileOne-S2 / A1` 为锚点，按 `U0 / A0 / A2` 推进（`A2` 前备好独立的 `AP75` / 小目标辅助评测，不改 `results.csv` schema），将 `A3` 拆出 `CA-only` 与 `SimAM-only` 对照，单独做 `fixed` vs `uncertainty` 对照。**只保留实测正收益模块，果断砍掉拖慢 Stage 1 且无净收益的组件。**
2. **主攻 `HiFUNet-Tiny-v2`（换 `MobileOne-S1` 底座）**：**严禁覆盖 `v1.0-tiny-beats-full` 回滚点**，全部新建 `v2` YAML 与独立输出目录。以 **`MobileOne-S1`** 为新底座，仅叠加矩阵二实证正收益的轻量组件（重点保留已验证有效的眼/口热图分支与候选 `FI_CA`），研发目标锁定 **`~3.85–4.0M`、`mAP50-95 ≥ 0.865`、`FI_MAE ≤ 0.060`**，正面统治帕累托前沿。
3. **站稳后再做零推理开销的“精准加法”**：逐项验证 `losses/box.py` 现成的 **`CIoU / EIoU`**（直攻高 IoU 与 `Precision`）、Neck 优化节奏/近零初始化独立对照（与公平基线区分标记），以及 **`MobileOne-S2 → Tiny-v2` 的 `FGD` 知识蒸馏**（教师冻结、零推理开销）。`PCGrad / GradNorm` 仅在共享参数测出稳定梯度冲突后再试，`CARAFE` 区域条件仅作为 `FI` 专项候选。
4. **多种子与真机端侧定输赢（矩阵三–四）**：入围候选补 `seed = 3407, 2026`（凑齐 `n = 3` 报 `Mean ± SD`），走通 `reparameterize()` → `PTQ/QAT` → 静态 `1×3×640×640` ONNX → 算子审计 → 同 `val` 精度核对 → 目标设备真实延迟与功耗实测，**绝不用参数量臆测端侧速度**。

### 3. 纪律红线

- 矩阵一结束前不抢占 GPU、不干扰 `PVTv2-B0`、不提前改主线训练协议。
- 一切模块取舍必须由单变量对照数据说话，禁止再搞多变量“黑盒打包”。
- `HiFUNet-Full` 目标维持 `mAP50-95 > 0.8657`、`FI_MAE < 0.0607`，`HiFUNet-Tiny-v2` 主打综合帕累托支配。

## Loop handoff 2026-12-30 / cycle resumed-18

- **回路与输入**　按当前 active goal 重新读取 `AGENTS.md`、`LOOP.md`、`docs/EXPERIMENT_MATRIX.md`，并遵照用户新增要求先读 `docs/reports/week2/日报.md` 与 `周报.md`。本轮只在日报中既有的 Codex-authored Day9 章节追加 ep22 更新，没有改动其他 agent 的日报段落。周报已阅读，没有在其中改写历史快照。
- **Experiment 现场**　2026-12-30 04:07（北京时间）WSL 可见前台 launcher PID 44115、训练进程 PID 44121 仍在运行，训练自约 00:25 活跃。PVTv2-B0 run 的 `results.csv`、`per_class_metrics.csv` 和 `last.pt` 已更新到 ep22/100。`last.pt` 时间 04:01:22，元数据 epoch=22，`best_epoch=3`，run 目录没有 `best.pt`。检测到的 checkpoint 与 CSV 证明已从 ep3 恢复并连续提交到 ep22。
- **EP22 指标**　Stage 1 `detection_warmup` 22/40。train box/classification/total loss=`0.1224/0.1612/0.2836`。val P/R/mAP50/mAP50-95=`0.8813/0.9571/0.9657/0.8101`，box/classification/FI loss=`0.1331/0.1679/0.0566`，FI_MAE=`0.3021`。awake P/R/AP50/mAP50-95=`0.8562/0.9642/0.9560/0.8090`，drowsy=`0.9064/0.9500/0.9754/0.8112`，GT=`809/1081`。Stage 1 FI 与 eye/mouth loss weights 为 0，FI_MAE 仍是阶段读数，不放入完赛排名。
- **图像核验**　ep1–22 `results.png` 显示 mAP50-95 上升到 0.8101、train/val loss 总体下降。FI_MAE 曲线取自验证值，但图例仍标 `training`，源代码不在活跃训练期间修改，待 PVT 完赛后修复和重生图。conf=0.25、IoU=0.50 confusion matrix 的行计数为 awake `710/85/14`、drowsy `83/972/26`、background `118/76/0`，采用跨类全局匹配，不替代 per-class Recall。
- **工程审计事项**　`best_epoch=3` metadata 和缺失 `best.pt` 与 Stage 1 不启用 FI objective 的保存规则相关。当前先保留运行，只标记为完赛后核对项，不在训练过程中改 checkpoint 逻辑。评测 matcher 的合成 CPU parity/speed 证据仍有效，没有真实单轮 profiling，不能把合成 36.51× 当成 epoch 加速。
- **矩阵与记录**　矩阵一 PVTv2 行、状态快照已同步到 ep22。日报只更新本人署名段落，AGENTS 动态命令状态已更新并在本节追加本轮交接。没有更改 YAML、训练协议、模型结构、数据划分或 CSV schema。
- **下一检查点**　保持唯一 PVT 训练进程不受干扰，按新 CSV/checkpoint 与进程/GPU 状态继续监测。完赛后检查分类别最终指标、`best.pt` 生成逻辑和 FI_MAE 图例，再进入 ShuffleNetV2-x2.0。

## Loop handoff 2026-12-30 / cycle resumed-19

- **实时状态**　2026-12-30 04:12（北京时间），WSL 可见前台 launcher PID 44115、训练父进程 PID 44121 仍活动。唯一训练任务。PVTv2-B0 最新 `results.csv`/`last.pt` 于 04:12:17/04:12:19 更新到 ep23/100、Stage 1 `detection_warmup` 23/40。GPU 使用约 7255 MiB、利用率 97%。
- **EP23 证据**　train box/classification/total loss=`0.1235/0.1612/0.2846`，val P/R/mAP50/mAP50-95=`0.8834/0.9580/0.9692/0.8057`，val box/classification/FI loss=`0.1318/0.1663/0.0566`，FI_MAE=`0.3021`。awake P/R/AP50/mAP50-95=`0.8657/0.9642/0.9621/0.8056`，drowsy=`0.9011/0.9519/0.9762/0.8057`，GT=`809/1081`。ep22 的 `mAP50-95=0.8101` 仍为当前峰值。Stage 1 未训练 FI 与眼口分支，FI_MAE 仍不作最终比较。
- **Checkpoint 边界**　`last.pt` epoch=23，元数据仍记 `best_epoch=3`，run 目录没有 `best.pt`。Stage 1 不满足保存 FI 最优模型的条件，不能将 checkpoint metadata 当作现成 best 文件，将于该组完成后复核逻辑与 FI 阶段保存结果。
- **文档工作**　已将矩阵一 PVT 行和动态状态同步到 ep23，日报只在 Codex-authored Day9 区域补充 ep23 和图/混淆矩阵核验。此前按用户要求已重新阅读日报与周报，周报只读，未覆盖其他 agent 的 Day9 内容。`git diff --check` 待本轮最后检查。
- **下一检查点**　保持训练不受干预，等待 ep24 或后续 CSV/checkpoint，持续区分 Stage 1 FI 过程读数与完赛 FI 结果。PVT 完赛后按待办检查 `best.pt`、修复 FI MAE 图例并复查结果图，再进入 ShuffleNetV2-x2.0。

## Loop handoff 2026-12-30 / cycle resumed-20

- **回路与负责人**　本轮 Codex 主代理独立完成 GKD 论文深读与 HiFUNet 接口映射。开始前已重新读取 AGENTS、LOOP、实验矩阵、week2 日报与周报，并使用 sci-skills-paper-deep-reading 技能及其完整专家合同。
- **来源范围**　通过 CVF Open Access 阅读 Lan 与 Tian 的 WACV 2024 完整论文正文和图表，印刷页 pp. 424–431，参考文献 pp. 432–433。已读作者 GitHub README。网页全文可访问，本机直接下载被 CVF 返回 403，未保存本地 PDF，作者代码源文件没有逐项审查。
- **文献证据**　GKD 以检测损失相对于中间特征的梯度构造通道重要性，再用 L1 匹配教师和学生响应图。BMFI 增加 FlatGauss box-neighborhood mask 与位置、通道注意力。Tables 1–2 使用 KITTI 与 COCO-Traffic 的 mAP@IoU0.5，Table 4 的 GKD-only 点估计较大。以上不能外推到 HiFUNet mAP50-95、FI_MAE、眼口监督或端侧速度。对公式中 abs 与 Norm 顺序的排版歧义，以及 gradient map 实现细节，卡片保留为待源码核对项。
- **项目映射与边界**　HiFUNet forward 返回四级 fused_features，Tiny 与 S2 配置的融合通道一致，适合后续检查检测 neck 特征蒸馏接口。尚未执行真实 shape/gradient/memory 检查。未来 candidate 只在矩阵一和核心矩阵二完成后，以 GKD-only 独立对照起步，保留 FI/眼口目标，并令蒸馏严格跟随 detection loss 阶段开关。没有加入当前矩阵或正在运行的训练。
- **训练只读现场**　04:14:25 北京时间只读复核 WSL PID 44121 仍运行。最新 CSV 为 ep23/100、Stage 1 detection_warmup 23/40，last.pt 时间 04:12:19。没有启动、暂停或修改训练进程。报告中的 PVT ep23 明细已由 cycle resumed-19 同步，本轮不再重复改写。
- **工程变更与检查**　新增独立 16 节文献卡 `.paper/Gradient_Guided_Knowledge_Distillation_for_Object_Detectors_Literature_Analysis.md`，并只向 AGENTS 追加本 handoff。另向 week2 日报追加本人署名条目。未改既有 FGD 文献卡、其他 agent 的记录、训练源码、YAML、实验矩阵或周报。文献卡明确分开原文事实、分析推断、迁移假设和指标边界。
- **下一检查点**　矩阵一按既定次序收口后，再决定是否开启 GKD-only Tiny 蒸馏对照。

## Loop handoff 2026-12-30 / cycle resumed-21

- **技能与输入**　本轮按 sci-skills-data-availability 的专家合同做只读数据可用性初审。开始前读取 week2 日报和周报，并核对 configs/hifunet_tiny_staged.yaml、configs/build_fatigue_dataset.yaml、dataset.py、数据根目录 data.yaml、auxiliary/face_annotations.jsonl 和 fi_config.json。已有 docs/training_status/availability.md 属于既有记录，本轮未改写。
- **序列切分证据**　对完整 9,467 条 JSONL 逐行扫描。train/val/test 记录数为 6,629/1,890/948。9,467 个 image_path 与 9,467 个 sample_id 均只映射到一个 split，精确跨 split 重复为 0。JSONL 属性名没有 driver/video/sequence/session/recording/clip 字段。此结果只证明当前明示路径和 ID 不重复，不证明视频或驾驶员分组无泄漏。
- **数据边界**　dataset.py 按图像路径读取 jpg/jpeg/png/bmp 静态样本。data.yaml 只有图像 split 路径与 awake/drowsy 类别。数据根目录没有 README、LICENSE、COPYING 或 CITATION 文件。sample_id 是否编码源视频、相邻帧是否分散到不同 split、原始视频是否另处存在、数据许可和面部图像授权均未确认。
- **实际交付**　新增 docs/training_status/video_sequence_split_audit.md，记录字段覆盖、精确重复检查、FAIR/授权缺口和后续分组切分门槛。未修改既有 availability.md、其他 agent 文件、数据本体、训练代码、配置或实验矩阵，未上传或复制任何面部数据。
- **Experiment 现场**　04:18 北京时间，PVTv2-B0 CSV 仍最新为 ep23/100、Stage 1 detection_warmup 23/40，WSL PID 44121 仍活跃。没有暂停、重启或增加训练任务。
- **后续门槛**　时序告警的事件级指标与 driver-disjoint 声明先保持未评估。若计划开展或公开，需要数据负责人确认 image-to-video/driver 映射、来源和授权。训练中继续只读跟踪 PVT。

## Loop handoff 2026-12-30 / cycle resumed-22

- **负责人和输入**：Codex 主代理，Engineering loop，本轮先复核 week2 日报、周报、`LOOP.md`、`AGENTS.md` 技能索引和实验矩阵动态状态。
- **训练现场**：04:22:13（北京时间）WSL PID 44121 仍活动，运行时长约 3:57，CPU 使用约 121%，GPU 约 31%，显存约 7180/8188 MiB。PVTv2-B0 的 `results.csv` 仍为 ep23/100，最新 CSV/per-class CSV/`last.pt` 时间分别为 04:12:17/04:12:17/04:12:19。目录无 `best.pt`。没有 ep24 持久化证据，也没有据此推断卡死。
- **阶段指标**：ep23 Stage 1 `detection_warmup` 23/40，val P/R/mAP50/mAP50-95=`0.8834/0.9580/0.9692/0.8057`，FI_MAE=`0.3021`。awake P/R/AP50/mAP50-95=`0.8657/0.9642/0.9621/0.8056`、GT=809，drowsy=`0.9011/0.9519/0.9762/0.8057`、GT=1081。FI 与 eye/mouth loss 尚未启用，当前 FI_MAE 为阶段性读数，mAP50-95 峰值仍是 ep22 的 0.8101。
- **文件与责任边界**：仅在 week2 日报和本交接区追加 Codex 主代理署名内容。矩阵已记录 ep23，无新数据故未改矩阵，未改源码、YAML、训练状态或其他 agent 记录。
- **训练安全与下一步**：未暂停、重启或另启训练。本轮工作结束并按用户要求暂停。恢复工作时重新读取日报/周报并核实最新现场。

## Loop handoff 2026-12-30 / cycle resumed-23

- **负责人和输入**：Codex 主代理，Engineering loop。本轮目标恢复后重新读取 week2 日报、周报、`AGENTS.md`、`LOOP.md` 与实验矩阵，并从当前 WSL 进程和 run 文件恢复现场。
- **Research loop**：按论文深读技能完整阅读 GradNorm 本地 10 页主文及图表，另用 PMLR 出版页核实 ICML 2018 与 PMLR 80:794–803。既有 5 节 GradNorm 卡未改，新增 Codex 单独署名的 16 节补充卡 `.paper/GradNorm_Gradient_Normalization_for_Adaptive_Loss_Balancing_Codex_Deep_Read_2026-12-30.md`。论文只支持在其 synthetic/NYUv2 设置下的梯度幅值和相对训练速率平衡，不证明 HiFUNet 有梯度冲突或会获得提升。
- **项目映射**：源码的三个顶层目标为 detection、FI、eye/mouth，Stage 1/2 有目标关闭，只有 Stage 3/4 是联合任务阶段。GradNorm 不显式处理方向冲突，未来先做固定 checkpoint、固定 batch 的共享层任务梯度 norm/cosine 诊断，确认幅值与训练速率失衡后才考虑独立对照。未实现 GradNorm、未做梯度测量、未修改当前训练。
- **训练现场**：2026-12-30 08:25:38（北京时间）可见前台 launcher PID 44115、PVTv2-B0 训练父进程 PID 44121 仍运行，只有这一训练任务。最新完整 CSV 行为 ep53/100，Stage 3 `local_adaptation` 3/30。`results.csv` 与 `per_class_metrics.csv` 于 08:21:14 更新，`last.pt` 于 08:21:16、`best.pt` 于 08:21:17 更新。GPU 利用率约 81%，显存使用约 3784 MiB。没有暂停、重启、改配置或发起第二个 GPU 任务。
- **ep53 指标**：train box/classification/FI/eye/mouth/total loss=`0.0987/0.1422/0.0086/0.0249/0.0234/0.2454`。val P/R/mAP50/mAP50-95=`0.9109/0.9596/0.9710/0.8198`，val box/classification/FI loss=`0.1296/0.1612/0.0092`，FI_MAE=`0.0928`。awake P/R/AP50/mAP50-95=`0.9026/0.9617/0.9656/0.8237`、GT=809，drowsy=`0.9192/0.9574/0.9764/0.8159`、GT=1081。
- **阶段和 checkpoint 边界**：ep40 检测峰值为 `mAP50-95=0.8304`。ep41–50 的 FI-only warmup 中检测指标保持该值，FI_MAE 从 `0.3013@ep40` 降到 `0.1085@ep50`。ep53 的检测 mAP50-95 为 `0.8198`，相对 ep40 回落约 `0.0106`，仍在配置的 `0.02` 非劣界内，FI_MAE 当前最低值为 `0.0928@ep53`。`best.pt` 元数据为 ep53，属于满足检测非劣约束的 FI 最优 checkpoint，不是检测 mAP 最优 checkpoint。Stage 4 early stopping 尚未开始，配置从 ep81 启用。
- **图像核验**：`results.png` 标题正确显示 ep1–53 和 3 个课程阶段。检测 mAP 曲线在 ep40 达峰，Stage 2 持平，进入 Stage 3 后先下降再有小幅恢复。FI MAE 面板显示验证值，但图例仍误标为 `training`，训练活跃期间不改图代码。当前 confusion matrix 的全局匹配计数为 awake 行 `721/73/15`、drowsy 行 `59/998/24`、background 行 `82/55/0`，其跨类匹配口径不同于 `per_class_metrics.csv` 的类别 Recall。
- **文档与责任边界**：已更新本文件第 3 节 PVT 状态和矩阵 PVT 行，并只在本人署名的 Day9 工程记录追加 ep53 与 GradNorm 复核摘要。日报其他 agent 段落与周报均未改写。未改训练源码、YAML、数据、训练协议或 CSV schema。
- **下一检查点**：PVT 运行期间继续只读核验。完赛后复核完整分类别指标、FI checkpoint 与绘图图例，再依矩阵顺序进入 ShuffleNetV2-x2.0，随后 MNASNet-1.3，YOLO26n 仍为后置可选组。

## Loop handoff 2026-12-30 / cycle resumed-24

- **现场续核**：08:32（北京时间）PVTv2-B0 前台 launcher PID 44115 与训练父进程 PID 44121 仍活动。CSV/checkpoint 最新为 ep54/100、Stage 3 `local_adaptation` 4/30。`results.csv`、`per_class_metrics.csv`、`last.pt` 时间为 08:28:54/08:28:54/08:28:56，`best.pt` 暂为 ep53（08:21:17）。该次 GPU 利用率约 95%、显存约 3694 MiB，后续同轮查询 GPU 约 69%、显存 3648 MiB。08:33:37 再核对仍为 ep54，进程活跃、GPU 约 84%、显存约 3743 MiB。没有暂停、重启或启动竞争任务。
- **ep54 指标**：train box/classification/FI/eye/mouth/total loss=`0.1007/0.1397/0.0079/0.0222/0.0207/0.2458`。val P/R/mAP50/mAP50-95=`0.9165/0.9560/0.9749/0.8280`，val box/classification/FI loss=`0.1271/0.1601/0.0095`，FI_MAE=`0.0962`。awake P/R/AP50/mAP50-95=`0.8844/0.9740/0.9644/0.8276`、GT=809，drowsy=`0.9486/0.9380/0.9854/0.8285`、GT=1081。ep54 的 drowsy Recall 比 ep53 的 0.9574 低，保留该波动，不用 mAP 单项概括。
- **目标选择与图像**：本组检测峰值仍是 ep40 `mAP50-95=0.8304`，ep54 为 0.8280，差约 0.0024。FI 最低仍为 `0.0928@ep53`。`best.pt` 仍为 ep53 的 FI 最优 checkpoint，在 0.02 检测非劣界以内。新 `results.png` 已核对至 ep54，阶段标识正确，FI MAE 面板仍把验证序列图例写成 `training`。ep54 confusion matrix 行计数为 awake `749/49/11`、drowsy `68/978/35`、background `74/42/0`，confusion matrix 的全局匹配和按类 Recall 采用不同口径。
- **交接**：已将动态状态、矩阵 PVT 行和本人署名日报同步至 ep54。Research loop 的 GradNorm 深读补充卡独立署名，不改既有卡。源码、配置、数据、训练协议与 CSV schema 均未改。
- **下一检查点**：保持 PVT 前台任务只读，观察 ep55 及后续 stage 3 变化，完赛后再按矩阵顺序安排 ShuffleNetV2-x2.0。

## Loop handoff 2026-12-30 / cycle resumed-25

- **现场与阶段**：08:39:34（北京时间）PVTv2-B0 可见前台 launcher PID 44115、训练父进程 PID 44121 仍活动。`results.csv`、`per_class_metrics.csv` 于 08:37:19 更新到 ep55/100、Stage 3 `local_adaptation` 5/30，`last.pt` 于 08:37:21 保存，`best.pt` 仍是 ep53。GPU 约 88%，显存约 3773 MiB。仅有该训练任务，没有暂停或重启。
- **ep55 指标**：train box/classification/FI/eye/mouth/total loss=`0.0970/0.1412/0.0072/0.0202/0.0186/0.2443`。val P/R/mAP50/mAP50-95=`0.9204/0.9559/0.9741/0.8243`，val box/classification/FI loss=`0.1266/0.1580/0.0098`，FI_MAE=`0.0952`。awake P/R/AP50/mAP50-95=`0.9008/0.9543/0.9631/0.8150`、GT=809，drowsy=`0.9401/0.9574/0.9852/0.8335`、GT=1081。
- **趋势边界**：ep55 detection mAP50-95 比 ep54 的 0.8280 低，仍低于 ep40 峰值 0.8304，FI_MAE 比 ep53 最低值 0.0928 回升至 0.0952，best checkpoint 仍为 ep53。drowsy Recall 从 ep54 的 0.9380 回到 0.9574，不能用单轮波动写趋势结论。Stage 3 现已使用完整 FI/eye-mouth loss weights `0.3/0.2`。
- **图像核验**：ep1–55 `results.png` 的阶段边界与标注正确，FI MAE 面板验证曲线图例仍写为 `training`。confusion matrix 全局匹配行为 awake `731/53/25`、drowsy `63/997/21`、background `63/51/0`，保持其与类别 Recall 的口径区分。
- **责任边界与记录**：已更新第 3 节动态状态、矩阵 PVT 行与本人署名日报段落。没有改动他人日报、训练源码、YAML、训练协议或 CSV schema。新建的 GradNorm 深读补充卡仍为本轮唯一研究产物。
- **下一检查点**：训练期间只读核验 ep56 及之后的 PVT 指标，继续分别跟踪 mAP、drowsy Recall 和有效 FI_MAE，PVT 完赛后再进入 ShuffleNetV2-x2.0。

## Loop handoff 2026-12-30 / cycle resumed-25

- **负责人**：Codex 主代理，Research + Engineering loop。按要求先复核 week2 日报/周报、`LOOP.md`、`AGENTS.md` 与矩阵，本节只记本人新增工作，不改写 cycle resumed-24 或其他作者记录。
- **不确定性加权深读**：完整阅读 Kendall et al., CVPR 2018 本地 10 页论文及主要表格，核对 CVF Open Access PDF。新增独立 16 节补充卡 `.paper/Multi_Task_Learning_Uncertainty_Codex_Supplement_2026-12-30.md`。论文公式允许含 `0.5*s` 正则项的总目标为负，此符号不能单独证明训练失败。Cityscapes 结果不能外推为 HiFUNet 已受益。
- **实现审计**：核对 `losses/multitask.py` 与 `train.py`。uncertainty 模式的任务权重参数用于启用门控，启用后的乘数来自 `log_vars`，`loss_ramp_epochs` 不形成 fixed 模式那样的连续权重缩放。Tiny/Full ep100 checkpoint 的检测有效系数约 2.14/1.96、FI 与眼口回归系数约 15.9，仅是末轮 checkpoint 快照，不是整个训练轨迹或梯度贡献测量。建议矩阵一收口后做匹配 fixed/uncertainty 单变量对照，并把系数轨迹存为 sidecar，不改 CSV schema。尚未执行实验、梯度测试或源码修改。
- **只读现场**：08:35（北京时间）PVTv2-B0 `results.csv` 共 54 行，最新 ep54/100、Stage 3 `local_adaptation` 4/30。`last.pt` 为 ep54，`best.pt` 为 ep53。PID 44121 仍活跃，GPU 使用约 3748/8188 MiB、利用率 35%。未暂停、重启或另启 GPU 任务。已存在的矩阵和 ep54 训练记录未在本轮重写。
- **日报与边界**：只在 week2 日报追加本人署名的 uncertainty 论文/实现核对及 08:35 只读现场状态，周报保持只读。未改训练源码、配置、数据、模型、训练协议、CSV schema 或他人文献卡。
- **后续**：先保持 PVT 训练独占 GPU 并等下一次落盘。矩阵一收口后再启动上述匹配消融，解释负总损失时以公式和实际对照为依据。

## Loop handoff 2026-12-30 / cycle resumed-26

- **负责人和输入**：Codex 主代理，Research + Engineering loop。本轮按要求先阅读 week2 日报/周报，再核对 AGENTS.md、LOOP.md、矩阵与当前训练现场。周报保留原历史快照。本节只记本人本轮新增工作。
- **论文深读**：依照论文深读技能完整核验 Kumar et al., LUVLi Face Alignment: Estimating Landmarks’ Location, Uncertainty, and Visibility Likelihood（CVPR 2020）主论文 11 页与官方补充材料。正文 pp. 1–8、Figure 1–5、Tables 1–10 和 supplement 公式 (16)、训练细节、Tables 11–13 已检查。论文卡独立保存为 E:\workspace\MicroZoo\.paper\LUVLi_Codex_Deep_Read_2026-12-30.md，保留来源、证据分层和结果边界。
- **方法和证据边界**：LUVLi 联合预测关键点位置均值、每点完整二维协方差和 visibility likelihood，以坐标分布 NLL、可见性 BCE 等项监督。外部遮挡但可标注与自遮挡缺失使用不同 visibility 标签。论文在若干基准上有收益，但并非所有数据集都领先，且无多种子统计，其报告的 Titan-X 速度不能代表本项目端侧延迟。
- **项目映射**：只读检查 face_annotations.jsonl 及 landmark loader。9,467 条记录中 8,028 条有完整 478 点 MediaPipe 生成关键点，1,439 条无有效点，记录没有逐点 visibility/occlusion 标签。当前 eye/mouth supervision 是区域热图，不能充当 LUVLi 的 landmark visibility 监督。FI_MAE 标签由 MediaPipe 几何和训练集校准器派生，属于 proxy agreement 指标，不等价于独立人工或生理真值。结论是现有数据条件下不应直接添加 LUVLi 分支或启动新训练。后续若获准研究，先做小规模双标注可行性 pilot，再验证误差、遮挡分类校准与疲劳检测任务影响。
- **训练现场**：08:45:40（北京时间）WSL launcher PID 44115 与训练父进程 PID 44121 仍活动，未见第二组训练。最新落盘仍为 ep55/100、Stage 3 local_adaptation 5/30，results.csv 和 per_class_metrics.csv 为 08:37:19，last.pt 为 08:37:21，best.pt 仍 ep53。当前检查读到 GPU 13%、显存约 3662 MiB。CSV 尚无 ep56，不能推断其完成或据此判定卡死。
- **ep55 只读复核**：train box/classification/FI/eye/mouth/total loss=0.0970/0.1412/0.0072/0.0202/0.0186/0.2443，val P/R/mAP50/mAP50-95=0.9204/0.9559/0.9741/0.8243，FI_MAE=0.0952。awake P/R/AP50/mAP50-95=0.9008/0.9543/0.9631/0.8150，drowsy=0.9401/0.9574/0.9852/0.8335。mAP 峰值 0.8304@ep40，FI_MAE 最低 0.0928@ep53，两者仍是不同轮次。已视觉检查 results.png 与 confusion_matrix.png。曲线图的 FI_MAE 验证图例仍误标为 training，混淆矩阵全局匹配计数为 awake 731/53/25、drowsy 63/997/21、background 63/51/0，不能与类别 Recall 直接混用。
- **责任边界与交接**：本轮只新增本人 LUVLi 深读卡、本文和日报署名记录，先记录 ep55 现场，随后在 08:48 发现 ep56 落盘时补记最新指标，动态行以文件顶部现状为准。未修改训练源码、YAML、数据、训练协议、CSV schema、模型或其他作者的记录，未暂停、重启或增加训练任务。后续恢复时先重读日报/周报并核实 PVT 新落盘状态，Matrix 1 仍按 PVT 完成后再跑 ShuffleNetV2-x2.0 与 MNASNet-1.3。

### 08:48 训练快照补记（Codex 主代理，2026-12-30）

ep56 已落盘，Stage 3 local_adaptation 6/30。results.csv/per_class_metrics.csv、last.pt 与 best.pt 于 08:45:34–08:45:37 更新，best.pt 元数据已直接读取确认 epoch=56、best_fi_mae=0.0886288、detection_reference_map50_95=0.8304085。ep56 val P/R/mAP50/mAP50-95=0.9159/0.9583/0.9742/0.8245，FI_MAE=0.0886。awake P/R/AP50/mAP50-95=0.9116/0.9555/0.9659/0.8252，drowsy=0.9203/0.9611/0.9825/0.8237。当前检测仍低于 ep40 峰值 0.8304，约差 0.0059，FI_MAE 则刷新至本组最低。08:48:36 训练父进程 PID 44121 仍活动，GPU 95%、显存 3655 MiB。results.png 已更新至 ep56，FI_MAE 验证图例仍误标为 training，混淆矩阵全局匹配计数为 awake 711/76/22、drowsy 51/1006/24、background 86/47/0。该混淆矩阵计数口径不同于 per-class Recall。本补记只更新现场，不改变训练。

## Loop handoff 2026-12-30 / cycle resumed-27

- **负责人和输入**：Codex 主代理，Engineering loop。先重新阅读 AGENTS、LOOP、实验矩阵、week2 日报与周报，只整理自己的训练现场记录，不覆盖任何其他 agent 的日报或交接。
- **只读训练现场**：08:48（北京时间）WSL 可见前台 launcher PID 44115 和 PVTv2-B0 训练 PID 44121 仍活跃，只有一个训练任务。GPU 利用率 96%，显存 3779/8188 MiB。CSV 与 checkpoint 最新完整落盘为 ep56/100、Stage 3 `local_adaptation` 6/30，`results.csv`、`per_class_metrics.csv`、`results.png`、`confusion_matrix.png` 时间为 08:45:34/08:45:34/08:45:35/08:45:34，`last.pt`/`best.pt` 为 08:45:36/08:45:37。保持训练原样，没有中断、重启或另启任务。
- **ep56 指标**：train box/classification/FI/eye/mouth/total loss=`0.0979/0.1413/0.0065/0.0182/0.0170/0.2447`。val P/R/mAP50/mAP50-95=`0.9159/0.9583/0.9742/0.8245`，val box/classification/FI loss=`0.1230/0.1605/0.0083`，FI_MAE=`0.0886`。awake P/R/AP50/mAP50-95=`0.9116/0.9555/0.9659/0.8252`、GT=809，drowsy=`0.9203/0.9611/0.9825/0.8237`、GT=1081。Stage 3 loss weights 为 detection/FI/eye-mouth=`1.0/0.3/0.2`。
- **最优点与排名边界**：PVT 检测最高仍为 `mAP50-95=0.8304@ep40`，ep56 当前值低约 0.0059。当前 FI_MAE 最低为 `0.0886@ep56`，`best.pt` 更新到 ep56，仍处配置的检测非劣界内。该模型只有 56/100 轮，必须继续标作阶段性结果，不能混入完赛榜单。
- **图件核验**：`results.png` 标题与 ep56 轮次吻合，并标出 `mAP50-95` 峰值 ep40 和 FI_MAE 最低 ep56，FI MAE 验证曲线图例仍误标为 `training`。confusion matrix 跨类全局匹配计数为 awake 行 `711/76/22`、drowsy 行 `51/1006/24`、background 行 `86/47/0`，不能拿它替代 `per_class_metrics.csv` 的按类 Recall。
- **文档与责任边界**：本轮更新 AGENTS 第 3 节、矩阵 PVT 状态与 ep56 历史快照，并在 week2 日报追加 Codex 主代理本人条目。周报只读。没有改动源码、配置、数据、训练协议或 CSV schema，没有修改其他 agent 的记录。
- **收尾**：按用户要求停止本轮人工工作与监测。活动中的前台训练进程继续运行，未向其发送中断信号。下次恢复时重新读取日报、周报和现场文件。
## Loop handoff 2026-12-30 / cycle resumed-28

- **负责人和输入**：Codex 主代理，Engineering loop。本轮先重读 week2 日报和周报，再核对 `LOOP.md`、`AGENTS.md`、矩阵、进程、CSV、分类别结果、checkpoint 与图件。没有沿用 ep56 作为最新状态。
- **训练现场**：08:53:47（北京时间）前台 launcher PID 44115 与 PVTv2-B0 训练 PID 44121 仍活动。`results.csv`、`per_class_metrics.csv`、`confusion_matrix.png` 于 08:52:33 更新，`results.png` 于 08:52:36，`last.pt` 于 08:52:37，`best.pt` 仍保存 ep56。GPU 使用约 3595/8188 MiB、利用率 90%。
- **ep57 实测**：Stage 3 `local_adaptation` 7/30。train box/classification/FI/eye/mouth/total loss=`0.0959/0.1402/0.0062/0.0170/0.0160/0.2412`。val P/R/mAP50/mAP50-95=`0.9211/0.9583/0.9773/0.8316`，val box/classification/FI loss=`0.1211/0.1596/0.0091`，FI_MAE=`0.0921`。awake P/R/AP50/mAP50-95=`0.9170/0.9555/0.9697/0.8300`、GT=809，drowsy=`0.9252/0.9611/0.9848/0.8331`、GT=1081。loss weights 仍为 detection/FI/eye-mouth=`1.0/0.3/0.2`。
- **best 与峰值分离**：CPU 加载 checkpoint metadata 确认 `best.pt` 为 epoch 56、FI_MAE `0.0886288`、检测参考 mAP50-95 `0.8304085`。`last.pt` 为 epoch 57。最新 mAP50-95 `0.8315625@ep57` 创本组新峰，超过 ep40 的 0.8304085 约 0.0012，最新 FI_MAE `0.0921` 高于 ep56 最低值。检测峰值在 last.pt ep57，FI 最优仍由 best.pt ep56 表示。与 MobileOne-S2 完赛 0.8657 的差距仍约 0.0341，PVT 尚未完赛，不能按终值排名。
- **图件核验**：`results.png` 标题到 ep57，检测峰值注释更新为 `0.8316@57`，FI_MAE 最低注释仍为 ep56，FI MAE 验证序列图例误标 `training` 仍存在。confusion matrix 全局匹配计数为 awake 行 `719/72/18`、drowsy 行 `54/1006/21`、background 行 `70/45/0`，不替代按类 Recall。
- **工程与责任边界**：本轮更新本文件动态状态，矩阵当前行、快照与速查命令，并追加本人署名日报记录。没有改动活动训练、源码、配置、数据、训练协议或 CSV schema，也未编辑其他 agent 的日报段落或文献工作。
- **下一检查点**：PVT 活跃期间继续只读核验。等其完赛后再按矩阵顺序进入 ShuffleNetV2-x2.0，然后 MNASNet-1.3，YOLO26n 仍为后置可选组。

## Loop handoff 2026-12-30 / cycle resumed-29

- **负责人和输入**：Codex 主代理，Research + Experiment + Engineering loop。先重读 week2 日报、周报、AGENTS.md、LOOP.md 和矩阵。周报保持原历史快照。本节只记本人本轮 ODN 深读与 PVT ep58 复核。
- **Research loop**：依照 sci-skills-paper-deep-reading 完整阅读本地 ODN CVF PDF 11 页。正文 pp. 1–8、Figure 1–6、Tables 1–4 已逐页抽取与视觉检查。新增 16 节独立补充卡 E:\workspace\MicroZoo\.paper\ODN_Robust_Facial_Landmark_Occlusion_Adaptive_Codex_Deep_Read_2026-12-30.md。卡片保留了原五节 ODN 文献卡，没有覆盖它。
- **论文证据边界**：ODN 的 DM 从 landmark regression 隐式学空间权重，不用逐点 occlusion label，但输出不等同经校准的真实遮挡概率。Table 2 中 challenging-set SAN NRMSE 6.60、ODN 6.67，低值更好，与摘要/结论的广义 “outperforms existing methods” 表述不完全一致。主文没有多种子统计、参数量、FLOPs 或推理延迟。完整卡已记录该来源内部范围冲突并保留数值。
- **HiFUNet 映射**：确认 PVT 当前已有 identity-initialized P2/P3 SkipAttentionGate。MediaPipe 478 点 JSONL 有 9,467 行，其中 8,028 行含 478 点坐标，1,439 行为空。landmark_point_valid 只按有限数值和图像范围判定，不是逐点 visibility 标签。眼口 loss 从坐标生成区域热图。ODN 低秩矩阵与大尺寸几何外积不适合未经成本验证直接移植。后续研究首先建议矩阵一完赛后做确定性合成遮挡 paired stress test，只有出现稳定退化再设计门控对照。
- **Experiment loop**：09:00:41（北京时间）最新 CSV 为 ep58/100，Stage 3 local_adaptation 8/30。train box/classification/region_attention/total loss=0.0934/0.1390/0.0157/0.2373。val P/R/mAP50/mAP50-95=0.9195/0.9586/0.9756/0.8272，val box/classification loss=0.1248/0.1564，FI_MAE=0.0819。awake P/R/AP50/mAP50-95=0.9011/0.9691/0.9686/0.8275，drowsy=0.9378/0.9482/0.9827/0.8269，GT=809/1081。
- **最优点与可视化**：results.csv 和 per_class_metrics.csv 于 08:59:21 更新，last.pt 于 08:59:23 保存，best.pt 于 08:59:24 更新。best.pt 元数据确认 epoch=58、best_fi_mae=0.081900、detection_reference_map50_95=0.830408。检测峰值由图中 ep57 的 0.8316 标记，FI 最低值为 ep58 的 0.0819。ep58 drowsy Recall 从 ep57 的 0.9611 回落至 0.9482，按单轮值报告。results.png 和 confusion_matrix.png 已视觉检查。FI MAE 面板验证图例仍误写为 training。混淆矩阵跨类匹配计数为 awake 739/55/15、drowsy 60/988/33、background 71/50/0，与按类 Recall 口径不同。
- **现场安全与交接**：09:01:49 检查时 PID 44121 仍活动，GPU 利用率约 82%、显存约 3565 MiB。未暂停、重启、占用 GPU 跑评测或改动训练源码、YAML、数据和训练协议。矩阵一主体仍待 PVT 完赛后跑 ShuffleNetV2-x2.0、MNASNet-1.3。周报未改，本人只追加独立文献卡和署名记录。
- **下一步**：保持训练期间只读。PVT 新 epoch 落盘后再复核。矩阵一收口后先执行 ODN-inspired synthetic-occlusion stress test，不在没有退化证据时追加门控模块。
## Loop handoff 2026-12-30 / Codex 主代理 ep59 首轮核验（09:06–09:07）

- **负责人和输入**：Codex 主代理，Experiment + Engineering loop。先复读本人日报、周报、AGENTS、LOOP 与矩阵，只读核验前台 PVT 训练，不与之争用 GPU。
- **训练现场**：09:06–09:07（北京时间）PVTv2-B0 前台 launcher PID 44115、训练 PID 44121 仍活动。CSV/per-class CSV 于 09:05:57 更新，results.png/last.pt 于 09:05:59 更新，best.pt 仍为 ep58。Stage 3 `local_adaptation` 9/30。GPU 约 90%，显存约 3836/8188 MiB。
- **ep59 实测**：train box/classification/FI/eye/mouth/region-attention/total loss=`0.0947/0.1337/0.0054/0.0152/0.0143/0.0147/0.2329`。val P/R/mAP50/mAP50-95=`0.9192/0.9630/0.9751/0.8333`，val box/classification/FI loss=`0.1213/0.1568/0.0073`，FI_MAE=`0.0827`。awake P/R/AP50/mAP50-95=`0.8890/0.9703/0.9632/0.8304`、GT=809，drowsy=`0.9494/0.9556/0.9869/0.8361`、GT=1081。
- **最优点与解释边界**：ep59 将组内检测峰值更新至 `mAP50-95=0.8333`，较 ep57 `0.8316` 高约 0.0017。FI_MAE `0.0827` 略高于 ep58 的最低 `0.0819`。读取 checkpoint metadata 确认 `last.pt=ep59`、`best.pt=ep58`，检测峰值和 FI 最低值分属不同 epoch。PVT 仅完成 59/100，仍按阶段结果报告，不纳入完赛最终排名。
- **图件核验**：results.png 已更新到 ep59，曲线标注 mAP50-95 峰值 `0.8333@59`、FI_MAE 最低 `0.0819@58`。FI MAE 面板绘出两条曲线但图例只显示 `training`，未正确区分验证曲线。confusion matrix 跨类全局匹配计数为 awake `753/44/12`、drowsy `73/987/21`、background `57/57/0`，不替代按类 CSV Recall。
- **责任边界和下一步**：只更新 AGENTS、矩阵和本人署名日报，不干预运行、不修改训练源码/YAML/数据/协议，不修改其他 agent 内容。PVT 完赛后仍按矩阵进入 ShuffleNetV2-x2.0，再到 MNASNet-1.3，已完成的 ODN 深读建议只作为后续遮挡压力测试假设，不插队改变当前队列。
## Loop handoff 2026-12-30 / cycle resumed-30

- **负责人和输入**：Codex 主代理，Experiment + Engineering loop。已重新核验 PVT ep59 的 CSV、per-class CSV、图、checkpoint 元数据、进程和 GPU，周报只读，日报只追加本人内容。
- **现场状态**：09:07:43（北京时间）可见 launcher PID 44115 与训练 PID 44121 活跃。CSV/per-class/confusion matrix 于 09:05:57 更新，`last.pt`/`results.png` 于 09:05:59 更新，`best.pt` 仍为 ep58。GPU 使用 3896/8188 MiB、利用率 79%。
- **ep59 指标**：Stage 3 `local_adaptation` 9/30。train box/classification/FI/eye/mouth/total loss=`0.0947/0.1337/0.0054/0.0152/0.0143/0.2329`，val P/R/mAP50/mAP50-95=`0.9192/0.9630/0.9751/0.8333`，val box/classification/FI loss=`0.1213/0.1568/0.0073`，FI_MAE=`0.0827`。awake P/R/AP50/mAP50-95=`0.8890/0.9703/0.9632/0.8304`、GT=809，drowsy=`0.9494/0.9556/0.9869/0.8361`、GT=1081。Stage 3 权重=`1.0/0.3/0.2`。
- **checkpoint 和趋势**：直接 CPU 读取确认 `best.pt=ep58`，FI_MAE=`0.0818999`，检测参考=`0.8304085`，`last.pt=ep59`。本组最高 mAP50-95 新至 `0.8332607@ep59`，比 ep57 的 0.8315625 高约 0.0017，当前 FI_MAE 为 0.0827，仍略高于 ep58 最低值。drowsy Recall 回升到 0.9556。相对已完赛 MobileOne-S2 的 0.8657，PVT 当前峰值仍低约 0.0324，本组未完赛，不能作为最终排名结论。
- **图件核验**：`results.png` 标题至 ep59，检测峰值注释 `0.8333@59`，FI 最低注释仍是 `0.0819@58`，FI_MAE 面板把验证曲线图例标为 `training` 的问题仍在。confusion matrix 全局匹配计数为 awake 行 `753/44/12`、drowsy 行 `73/987/21`、background 行 `57/57/0`，不能替代 per-class Recall。
- **文档边界**：同步 AGENTS 动态状态、矩阵当前值/历史记录/速查命令，日报追加 Codex 主代理个人条目。未改训练或源代码、配置、数据、协议及其他 agent 的记录。
- **后续动作**：PVT 运行期间持续只读跟踪，完赛后再运行 ShuffleNetV2-x2.0。

## Loop handoff 2026-12-30 / cycle resumed-31

- **负责人和输入**：Codex 主代理，Experiment + Engineering loop。开始时重读 week2 日报、周报、AGENTS、LOOP 与矩阵，再从 PVT run 目录独立读取 ep60 CSV/per-class 指标、checkpoint、图件和活动进程。
- **现场状态**：09:15:30（北京时间）前台 launcher PID 44115、训练 PID 44121 均活动。CSV/per-class/confusion matrix 于 09:13:11 更新，results.png 于 09:13:12、last.pt 于 09:13:13 更新，best.pt 修改时间仍为 08:59:24。GPU 使用率 80%，显存 3645/8188 MiB。未停训、重启、启动竞争 GPU 任务或改配置。
- **ep60 实测**：Stage 3 `local_adaptation` 10/30。train box/classification/FI/eye/mouth/region-attention/total loss=`0.0936/0.1356/0.0051/0.0145/0.0137/0.0141/0.2336`，val P/R/mAP50/mAP50-95=`0.9186/0.9594/0.9745/0.8330`，val box/classification/FI/total loss=`0.1214/0.1557/0.0076/0.2793`，FI_MAE=`0.0854`。awake P/R/AP50/mAP50-95=`0.9052/0.9679/0.9712/0.8361`，GT/detections=`809/29954`，drowsy=`0.9320/0.9510/0.9777/0.8299`，GT/detections=`1081/87971`。Stage 3 loss weights=`1.0/0.3/0.2`。
- **最优点与趋势**：CPU checkpoint 读取确认 `last.pt=ep60`、`best.pt=ep58`，best FI_MAE=`0.0818999`、detection reference=`0.8304085`。CSV 全程最高 mAP50-95 为 `0.8332607@ep59`，当前 ep60 为 `0.8329891`，Stage 2+ 以来最低 FI_MAE 为 `0.0818999@ep58`，ep60 当前值回升至 `0.0853532`。drowsy Recall 从 ep59 的 0.9556 回落至 0.9510。PVT 仅完成 60/100 轮，仍属阶段性结果，不计入完赛榜单。
- **图件核验**：results.png 标题到 epoch 60，mAP 峰值标注 `0.8333@59`、FI_MAE 最低标注 `0.0819@58`。FI MAE 面板的验证曲线图例仍误写为 `training`。只读检查 `engine/plots.py` 确认 `val/fi_mae` 未进入显式 legend label 映射，因而落入通用 `training` 默认值，活动训练期间不改源码。混淆矩阵显示 awake `742/58/9`、drowsy `60/995/26`、background `63/50/0`，按类 Recall 仍以 per_class_metrics.csv 为准。
- **工程边界与下一步**：只同步 AGENTS 动态状态/命令、矩阵当前行/历史快照和本人署名日报。未编辑其他作者记录、训练源码、YAML、数据、协议或 CSV schema。PVT 运行期间继续只读，完赛后按矩阵顺序运行 ShuffleNetV2-x2.0，再运行 MNASNet-1.3。
## Loop handoff 2026-12-30 / Codex 主代理 YOLO-FDCL 深读与 PVT ep61 核验（09:20–09:22）

- **身份和输入**：本记录由 Codex 主代理撰写。我先读 week2 日报与周报，再核对 `AGENTS.md`、`LOOP.md`、实验矩阵和实时 run 文件。没有修改周报或其他 agent 的署名区块。
- **论文工作**：按 `sci-skills-paper-deep-reading` 完成 Sensors 2025 YOLO-FDCL 本地 Version of Record 23 页深读，抽取完整文本并逐项检查 Tables 1–7、Figures 1–9。独立 16 节补充卡位于 `../../.paper/YOLO_FDCL_Codex_Deep_Read_2026-12-30.md`，已保留原有五节卡。
- **核心发现**：YOLO-FDCL 是 MobileNetV4+RepFPN 的单帧疲劳分类检测方案，输出人脸框与 drowsy/undrowsy，不做连续 FI 回归或时序建模。YAWDD Table 3 中 mAP50:95 为 0.942，YOLOv8-S 为 0.924，参数从 11.14M 到 10.96M，但 GFLOPs 从 28.6 增到 32.3，YOLOv8-X 的 Recall 0.979 高于 FDCL 的 0.975。2×2 模块对照的 rounded mAP50:95 主效应相加为 1.9 个百分点，组合提升为 1.8 个百分点，不能支持正向协同结论。论文 CLDFD 先扩增再 8:1:1 划分的顺序未说明，跨集合源图独立性未知。MobileMQA 的文字和表格定位不充分，其背景速度数字不是 FDCL 端到端设备实测。RepConv 折叠公式正文的 BN 均值项符号互相冲突。完整冲突与页码见补充卡。
- **项目边界**：本地 MobileNetV4 backbone 有 UIB、C2–C5 输出，未找到 MobileMQA，HiFUNet 还有 HMFD、P2 检测与 FI 头，协议和任务并非论文模型。现用 MobileNetV4 YAML 的 output_dir 与既存结果目录不同，所以不把论文指标或现存目录指标绑定到该 YAML 上，也不将论文分数并入矩阵榜。暂不改结构或插队训练。候选研究只在矩阵一与既定消融门槛完成后评估确定性配对光照扰动，分别报告检测和 FI 变化，它不替代当前矩阵顺序。
- **PVT现场**：09:21:20 核对到训练进程仍活动，CSV/类别表/图件在 09:21:05–09:21:08 落盘 ep61。Stage 3 `local_adaptation` 11/30。Train box/class/FI/eye/mouth/region-attention/total=`0.0916/0.1335/0.0049/0.0140/0.0134/0.0137/0.2293`。Val P/R/mAP50/mAP50-95=`0.9183/0.9620/0.9763/0.8344`，val box/class/FI/total=`0.1184/0.1584/0.0065/0.2788`，FI_MAE=`0.0778`。Awake P/R/AP50/mAP50-95=`0.8928/0.9778/0.9677/0.8341`、GT=809，drowsy=`0.9437/0.9463/0.9849/0.8347`、GT=1081。用 DDD PyTorch 2.5.1 直接检查 checkpoint，`last.pt=best.pt=ep61`，`best_fi_mae=0.0777702`，detection reference=`0.8304085`。ep61 为当前检测峰和 ep41 之后 FI 最低点。mAP50-95 仍比 MobileOne-S2 低约 0.0313，FI_MAE 高约 0.0171。PVT 61/100 尚未完赛。
- **图件审查**：`results.png` 标题和曲线到 ep61，极值标注与 CSV 一致，FI_MAE 面板将验证曲线图例误标为 `training`。confusion matrix 全局行计数 awake `750/51/8`、drowsy `73/977/31`、background `63/56/0`，不拿该口径代替 per-class CSV Recall。
- **改动范围**：将 AGENTS 第 3.1 节和矩阵一 PVT 行同步到 ep61，矩阵追加 ep61 实测快照，本日报追加本人的文献与运行记录。没有改训练、YAML、源码、数据、协议或结果 CSV，也没有暂停/重启任务。下一步保持 PVT 原样运行，完赛后按矩阵进入 ShuffleNetV2-x2.0。

## Loop handoff 2026-12-30 / cycle resumed-32

- **负责人和输入**：Codex 主代理，Experiment + Engineering loop。开始时核对本人日报、周报、AGENTS、LOOP、矩阵与当前 PVT run，从 ep61 的 results.csv、per_class_metrics.csv、checkpoint 和图件核验结果。
- **现场状态**：09:23:23（北京时间）前台 launcher PID 44115、训练 PID 44121 活跃。CSV/per-class/confusion matrix 于 09:21:05 更新，results.png 与 last.pt 于 09:21:07 更新，best.pt 于 09:21:08 更新。GPU 使用率 95%，显存 3625/8188 MiB。没有停止/重启训练，也没有启动竞争 GPU 任务或改配置。
- **ep61 实测**：Stage 3 `local_adaptation` 11/30。train box/classification/FI/eye/mouth/region-attention/total loss=`0.0916/0.1335/0.0049/0.0140/0.0134/0.0137/0.2293`，val P/R/mAP50/mAP50-95=`0.9183/0.9620/0.9763/0.8344`，val box/classification/FI/total loss=`0.1184/0.1584/0.0065/0.2788`，FI_MAE=`0.0778`。awake P/R/AP50/mAP50-95=`0.8928/0.9778/0.9677/0.8341`、GT/detections=`809/36193`，drowsy=`0.9437/0.9463/0.9849/0.8347`、GT/detections=`1081/99551`。Stage 3 weights=`1.0/0.3/0.2`。
- **best 与趋势**：CPU checkpoint 读取确认 `last.pt=best.pt=ep61`，best FI_MAE=`0.0777702`、detection reference=`0.8304085`。ep61 同时刷新检测 mAP50-95=`0.8344144` 与 Stage 2+ FI_MAE 最低值=`0.0777702`。相对 ep60，mAP50-95 上升约 0.00143，FI_MAE 下降约 0.00758，drowsy Recall 则从 0.9510 降至 0.9463。PVT 仅完成 61/100 轮，不作为完赛结果排名。相对已完赛 MobileOne-S2 的 0.8657，当前检测差距约 0.0313。
- **图件核验**：results.png 更新至 ep61，并标注 mAP50-95 及 FI_MAE 最优点均在 ep61。FI MAE 面板图例仍把验证曲线标成 `training`，只读检查 `engine/plots.py` 确认 `val/fi_mae` 未映射到 `validation` 标签而使用默认 `training`。训练运行中不改源码。confusion matrix 计数为 awake `750/51/8`、drowsy `73/977/31`、background `63/56/0`，按类 Recall 仍引用 per_class_metrics.csv。
- **工程边界与下一步**：只更新动态状态、矩阵快照和本人日报。未改训练源码、YAML、数据、协议或他人记录。训练活跃期间继续只读，PVT 完赛后按矩阵顺序运行 ShuffleNetV2-x2.0、再运行 MNASNet-1.3。

## Loop handoff 2026-12-30 / cycle resumed-33

- **负责人和输入**：Codex 主代理，Experiment + Engineering loop。开始时先读日报、周报、AGENTS、LOOP 与矩阵，从当前 PVT run 目录核对 ep62 CSV、分类别结果、checkpoint、图件与进程。
- **现场状态**：09:29:43–09:29:57（北京时间）前台 launcher PID 44115、训练 PID 44121 仍活跃。results.csv、per_class_metrics.csv 和 confusion_matrix.png 于 09:28:25 更新，results.png 于 09:28:26，last.pt 与 best.pt 于 09:28:27 更新。GPU 利用率 96%，显存 3780/8188 MiB。没有中断、重启或另启任务。
- **ep62 实测**：Stage 3 `local_adaptation` 12/30。train box/classification/FI/eye/mouth/region-attention/total loss=`0.0923/0.1350/0.0048/0.0136/0.0130/0.0133/0.2314`，val P/R/mAP50/mAP50-95=`0.9282/0.9552/0.9768/0.8301`，val box/classification/FI/total loss=`0.1215/0.1556/0.0061/0.2790`，FI_MAE=`0.0742`。awake P/R/AP50/mAP50-95=`0.9256/0.9530/0.9707/0.8295`、GT/detections=`809/33046`，drowsy=`0.9308/0.9574/0.9829/0.8307`、GT/detections=`1081/85512`。Stage 3 loss weights=`1.0/0.3/0.2`。
- **best 与趋势**：CPU checkpoint 读取确认 `last.pt=best.pt=ep62`，best FI_MAE=`0.0742352`、detection reference=`0.8304085`。检测历史最高仍为 `0.8344144@ep61`，ep62 为 `0.8300521`，较 ep61 下降约 0.00436。FI_MAE 从 ep61 的 0.0777702 降至新最低 0.0742352。drowsy Recall 从 0.9463 回升至 0.9574。当前模型 62/100 轮未完赛，不能按终值排名，检测峰值仍比 MobileOne-S2 的 0.8657 低约 0.0313。
- **图件核验**：results.png 到 ep62，检测峰值标注 ep61、FI_MAE 最低标注 ep62。FI MAE 验证曲线图例仍误写 `training`，源码根因为 `val/fi_mae` 走默认标签映射，运行期间不修改源码。confusion matrix 行计数为 awake `726/60/23`、drowsy `51/1007/23`、background `56/45/0`。按类 Recall 引用 per_class_metrics.csv，不用混淆矩阵代替。
- **工程边界与下一步**：只同步本人署名的动态状态、矩阵与日报。未改训练源码、YAML、数据、协议或其他作者记录。PVT 活跃期间继续只读，完赛后按矩阵顺序继续 ShuffleNetV2-x2.0、MNASNet-1.3。

## Loop handoff 2026-12-30 / cycle resumed-34

- **负责人和输入**：Codex 主代理，Experiment + Engineering loop。核对了日报、周报、AGENTS、LOOP、矩阵与 PVT ep63 的 CSV、分类别 CSV、checkpoint、图件和当前进程。
- **现场状态**：09:38:01（北京时间）前台 launcher PID 44115、训练 PID 44121 仍活动。results.csv/per-class/confusion matrix 于 09:35:21 更新，results.png 于 09:35:22，last.pt/best.pt 于 09:35:23 更新。GPU 使用率 93%，显存 3682/8188 MiB。未中断/重启训练或启动竞争任务。
- **ep63 实测**：Stage 3 `local_adaptation` 13/30。train box/classification/FI/eye/mouth/region-attention/total loss=`0.0914/0.1319/0.0045/0.0130/0.0125/0.0128/0.2272`，val P/R/mAP50/mAP50-95=`0.9146/0.9620/0.9761/0.8351`，val box/classification/FI/total loss=`0.1179/0.1561/0.0059/0.2758`，FI_MAE=`0.0730`。awake P/R/AP50/mAP50-95=`0.9009/0.9666/0.9703/0.8332`、GT/detections=`809/35509`，drowsy=`0.9283/0.9574/0.9818/0.8371`、GT/detections=`1081/90014`。Stage 3 weights=`1.0/0.3/0.2`。
- **最佳点与趋势**：CPU checkpoint metadata 确认 `last.pt=best.pt=ep63`，FI_MAE=`0.0729904`、detection reference=`0.8304085`。ep63 同时刷新本组检测 mAP50-95=`0.8351499`、Stage 2+ FI_MAE 最低值=`0.0729904`。相对 ep62，mAP50-95 增加约 0.00510，FI_MAE 再降约 0.00124，Precision 降至 0.9146，drowsy Recall 保持 0.9574。PVT 只完成 63/100 轮，阶段结果不计完赛榜单，检测峰值比 MobileOne-S2 的 0.8657 低约 0.0306。
- **图件核验**：results.png 更新至 ep63，mAP 与 FI_MAE 最优标注都在 ep63。FI MAE 图例仍把验证线标成 `training`，已确认 `engine/plots.py` 对 `val/fi_mae` 使用通用默认标签。本轮未改源码。confusion matrix 计数为 awake `730/65/14`、drowsy `64/997/20`、background `74/53/0`，Recall 以按类 CSV 为准。
- **工程边界与下一步**：只同步本人署名的 AGENTS 进度/交接、矩阵和日报。未改训练源码、配置、数据、协议或他人内容。训练活跃期间继续只读，PVT 完赛后再按矩阵进入 ShuffleNetV2-x2.0、MNASNet-1.3。

## Loop handoff 2026-12-30 / cycle resumed-35

- **负责人和输入**：Codex 主代理，Experiment + Engineering loop。核对本人日报、周报、AGENTS、LOOP、矩阵，以及 ep64 的真实 CSV、per-class metrics、checkpoint、图件和活动进程。
- **现场状态**：09:43:35（北京时间）前台 launcher PID 44115 和训练 PID 44121 仍活动。results.csv/per_class_metrics.csv/confusion_matrix.png 于 09:42:10 更新，results.png 于 09:42:11、last.pt 于 09:42:12 更新，best.pt 仍为 09:35:23。GPU 使用率 78%，显存 3739/8188 MiB。训练未中断或重启。
- **ep64 实测**：Stage 3 `local_adaptation` 14/30。train box/classification/FI/eye/mouth/region-attention/total loss=`0.0904/0.1320/0.0043/0.0127/0.0123/0.0125/0.2262`，val P/R/mAP50/mAP50-95=`0.9310/0.9537/0.9773/0.8367`，val box/classification/FI/total loss=`0.1171/0.1549/0.0058/0.2737`，FI_MAE=`0.0738`。awake P/R/AP50/mAP50-95=`0.9288/0.9518/0.9717/0.8359`、GT/detections=`809/30911`，drowsy=`0.9332/0.9556/0.9829/0.8375`、GT/detections=`1081/83347`。Stage 3 weights=`1.0/0.3/0.2`。
- **最佳点与趋势**：CPU checkpoint metadata 确认 `last.pt=ep64`、`best.pt=ep63`，best FI_MAE=`0.0729904`、detection reference=`0.8304085`。ep64 检测 mAP50-95=`0.8366970` 刷新本组峰值，FI_MAE=`0.0737557` 略高于 ep63 最低 `0.0729904`。相较 ep63 检测增加约 0.00155，FI_MAE 增加约 0.00077，drowsy Recall 从 0.9574 微降至 0.9556。PVT 仅完成 64/100 轮，暂不纳入完赛榜，检测峰值比 MobileOne-S2 的 0.8657 低约 0.0290。
- **图件核验**：results.png 到 ep64，mAP 峰值标注 ep64、FI_MAE 最低标注 ep63。FI MAE 面板图例仍误标验证曲线为 `training`，已记录具体源码原因，当前训练期间未改源码。confusion matrix 计数为 awake `724/61/24`、drowsy `48/1008/25`、background `57/38/0`，按类 Recall 使用 per_class_metrics.csv。
- **工程边界与下一步**：只同步本人 AGENTS 状态/交接、矩阵和日报。周报与其他作者记录不动，训练代码、配置、数据和协议未改。继续只读跟踪 PVT，完赛后按序进入 ShuffleNetV2-x2.0 与 MNASNet-1.3。


## Loop handoff 2026-12-30 / cycle resumed-29

- **负责人和范围**：Codex 主代理，Engineering loop。复核本人上一轮 MobileNetV4 来源说明，发现“checkpoint 未保存 config”的说法不准确，已按磁盘证据订正。
- **直接证据**：历史 `last.pt` 顶层无 `config` 字段，但存在 `experiment`。配置摘要记录 `norm_eval=false`、`data.num_workers=4`、`checkpoint.output_dir/resume_from=../../.data/runs/fatigue_hifunet_staged_100ep/hifunet_detection_fi`。当前 YAML 为 `norm_eval=true`、`num_workers=2`，路径为 `fatigue_hifunet_mobilenetv4_pretrained_staged_100ep`。磁盘产物实际位于 `fatigue_hifunet_mobilenetv4_staged_100ep`。三者路径不一致。
- **追溯范围**：历史 run 目录没有 YAML、日志或 JSON sidecar。已检查 PowerShell 与 WSL bash shell history，未找到匹配启动命令。checkpoint 的 experiment 摘要不是完整原始启动文件，无法凭此确认 artifact path 如何形成。
- **修正动作**：更正文献补充卡、AGENTS 当前提示、矩阵 MobileNetV4 注释和本人日报。表中既存成绩保留 † 标记并等待原始配置追溯。未改数据、模型、训练代码、训练协议或其他作者记录。
- **训练现场**：本轮 PVT ep64 已由独立 ep64 记录覆盖。查询时训练 PID 44121 仍活跃，未干预运行。

## Loop handoff 2026-12-30 / cycle resumed-36

- **负责人和输入**：Codex 主代理，Experiment + Engineering loop。先核对日报、周报、AGENTS、LOOP、矩阵，再从 PVT run 目录读取 ep65 CSV、per-class metrics、checkpoint、图件与活动进程。
- **现场状态**：09:51:04（北京时间）launcher PID 44115、训练 PID 44121 活跃。results.csv/per-class/confusion matrix 于 09:49:14 更新，results.png 于 09:49:15、last.pt 于 09:49:16、best.pt 于 09:49:17 更新。GPU 利用率 91%，显存 3680/8188 MiB。未中断或重启训练，没有启动争用 GPU 的任务。
- **ep65 实测**：Stage 3 `local_adaptation` 15/30。train box/classification/FI/eye/mouth/region-attention/total loss=`0.0895/0.1320/0.0042/0.0123/0.0118/0.0120/0.2251`，val P/R/mAP50/mAP50-95=`0.9210/0.9656/0.9782/0.8381`，val box/classification/FI/total loss=`0.1173/0.1524/0.0055/0.2713`，FI_MAE=`0.0707`。awake P/R/AP50/mAP50-95=`0.9127/0.9691/0.9706/0.8387`、GT/detections=`809/32236`，drowsy=`0.9294/0.9621/0.9858/0.8376`、GT/detections=`1081/81403`。Stage 3 weights=`1.0/0.3/0.2`。
- **最佳点与趋势**：CPU checkpoint metadata 确认 `last.pt=best.pt=ep65`，FI_MAE=`0.0706888`、detection reference=`0.8304085`。ep65 同时刷新本组 mAP50-95 峰值=`0.8381489` 和 Stage 2+ FI_MAE 最低值=`0.0706888`。较 ep64，mAP 增约 0.00145、FI_MAE 降约 0.00307，drowsy Recall 从 0.9556 升至 0.9621。PVT 仅完成 65/100 轮，不能按完赛结果排名，当前检测峰值距 MobileOne-S2 `0.8657` 约 0.0276。
- **图件核验**：results.png 标注 mAP 峰值与 FI_MAE 最低点均为 ep65，FI MAE 面板的验证曲线 legend 仍写 `training`，根因已在前轮记录并未于活动训练中修源。confusion matrix 计数为 awake `730/65/14`、drowsy `54/1007/20`、background `75/47/0`，按类 Recall 以 CSV 为准。
- **工程边界与下一步**：只更新本人署名 AGENTS 状态与交接、矩阵和日报，没有改动训练源码、YAML、数据、协议或其他作者内容。PVT 活跃期间继续只读，完赛后转入 ShuffleNetV2-x2.0，再到 MNASNet-1.3。

## Loop handoff 2026-12-30 / cycle resumed-37

- **负责人和输入**：Codex 主代理。重新读取当前 `AGENTS.md`、`LOOP.md`、实验矩阵、week2 日报与周报，再核对 PVT run、FGD 文献卡和训练接口源码。周报保留历史快照，其他作者日报和文献卡未改。
- **Experiment loop**：09:56:55（北京时间）`results.csv`/`per_class_metrics.csv`/`confusion_matrix.png` 为 ep66，`results.png` 于 09:56:32、`last.pt` 于 09:56:33 更新，CPU checkpoint 元数据确认 `last.pt=ep66`、`best.pt=ep65`。Stage 3 `local_adaptation` 16/30。ep66 P/R/mAP50/mAP50-95=`0.9150/0.9671/0.9781/0.8355`，FI_MAE=`0.0718`。awake P/R/AP50/mAP50-95=`0.8971/0.9703/0.9704/0.8328`，drowsy=`0.9329/0.9639/0.9858/0.8383`。检测与 Stage 2+ FI 最低值都仍是 ep65，分别为 `0.8381489` 和 `0.0706888`。10:02:45 再查时 PID 44121 仍活动，CSV 仍为 ep66，GPU 34%、显存 3667/8188 MiB。没有干预训练。
- **Research loop**：新建本人署名补充 `.paper/FGD_HiFUNet_Implementation_Mapping_Codex_2026-12-30.md`，以现有 FGD 深读卡为论文材料，本轮明确没有重新打开 PDF。源码确认 S2/Tiny 均暴露 64 通道四级 `fused_features`，配置为 640 输入，预期 P2–P5 空间尺寸 160/80/40/20 是由 stride 推导，仍需运行时断言。数据代码把 YOLO 标签变换为增强后 640 画布上的绝对 `xyxy`，FGD mask 应按这个坐标生成。Stage 2 detection 权重为 0 且 neck 冻结，FGD 必须按 detection 阶段门控。S2 last.pt 是 ep100 检测峰值候选，best.pt 是 ep96 FI 最优 checkpoint。上述研究方向等矩阵一和核心矩阵二收口后再审，不加入当前队列。
- **Engineering 更新和验证**：已将 AGENTS 当前状态、矩阵一 PVT 行/快查命令和实时快照更新到 ep66，日报追加本人署名 ep66 指标与 FGD 接口核验。创建独立补充卡，没有修改原 FGD 文献卡、训练源码、配置、CSV schema 或周报。检查了 ep66 `results.png` 和 confusion matrix。`git diff --check` 无空白错误，工作区仍有 LF/CRLF 提示。
- **下一检查点**：PVT 训练活动期间只读跟踪下一条持久化结果，完赛后继续矩阵一 ShuffleNetV2-x2.0，再 MNASNet-1.3。FGD 实现前先静态/单 batch 核对 S2 teacher 与 Tiny student 的 feature 和 mask 对齐。

## Loop handoff 2026-12-30 / cycle resumed-38

- **负责人和边界**：Codex 主代理，Experiment + Research loop。按职责核对当前项目文档和训练现场，训练保持只读，仅更新本人署名看板与日报记录。
- **PVT 进度**：ep67/100，Stage 3 `local_adaptation` 17/30。10:05:59（北京时间）训练 PID 44121 活跃，GPU 79%、显存 3773/8188 MiB。CPU checkpoint 元数据确认 `last.pt=ep67`、`best.pt=ep65`。ep67 P/R/mAP50/mAP50-95=`0.9161/0.9676/0.9774/0.8350`，FI_MAE=`0.0713`，awake P/R/AP50/mAP50-95=`0.8995/0.9740/0.9701/0.8354`，drowsy=`0.9327/0.9611/0.9847/0.8346`。本组检测峰值和 FI_MAE 最低仍分别为 ep65 的 `0.8381489`、`0.0706888`。10:08 有新验证 batch 图件写入，但 CSV 与 `last.pt` 未变，未据此宣称 ep68 完成。
- **研究衔接**：FGD HiFUNet 接口映射补充已独立写入本人文件，使用既有 FGD 文献卡，本轮没有重新打开论文 PDF。没有改训练源码、配置、数据、协议、CSV schema 或其他作者的日报内容。
- **下一动作**：继续只读跟踪 PVT 的下一条完整持久化 epoch。矩阵一队列保持 PVT 完赛后 ShuffleNetV2-x2.0、MNASNet-1.3。FGD 实现和 GPU 实验暂不启动。

## Loop handoff 2026-12-30 / cycle resumed-39

- **负责人和范围**：Codex 主代理，本轮最后一次状态核对。训练只读，更新本人署名状态与记录，没有改动他人内容。
- **最新 PVT 落盘**：10:11:51（北京时间）CSV 为 ep68/100、Stage 3 `local_adaptation` 18/30，训练 PID 44121 仍活动，GPU 82%、显存 3667/8188 MiB。`last.pt=best.pt=ep68`。mAP50-95=`0.8375978`，仍低于本组检测峰值 `0.8381489@ep65`，FI_MAE=`0.0679534`，更新本组最低值。awake P/R/AP50/mAP50-95=`0.9098/0.9728/0.9723/0.8398`，drowsy=`0.9364/0.9537/0.9823/0.8354`。相较 ep67，mAP 增加约 0.00262，FI_MAE 降低约 0.00336，drowsy Recall 下降约 0.00740。
- **图件核验**：results.png 已更新到 ep68，标注 mAP 峰值 ep65 与 FI_MAE 最低点 ep68，轴标签没有裁切，FI_MAE 面板图例仍误写 `training`。confusion matrix 计数 awake `740/59/10`、drowsy `60/998/23`、background `65/44/0`。这些全局匹配计数不替代分类别 CSV Recall。
- **研究状态**：FGD HiFUNet 映射仅为接口核验，未开启实现或训练。完成状态同步后，本轮停止，下次接续时先重新核验 PVT 最新完整落盘，再按矩阵一顺序等待其完赛。

## Loop handoff 2026-12-30 / cycle resumed-40

- **负责人和范围**：Codex 主代理，Research + Engineering loop。按 `AGENTS.md` 与 `LOOP.md` 职责，使用论文深读技能对照 PCGrad 原文第 3–4 页、现有深读卡与本地多任务训练代码。
- **证据与产物**：新建本人署名的 `.paper/PCGrad_HiFUNet_Application_Audit_Codex_2026-12-30.md`，作为代码映射备忘录。原文负余弦冲突判定与投影算法有页码证据，当前代码没有逐任务梯度测量，故尚不能断言适用条件在 HiFUNet 中成立。
- **工程/实验衔接**：已核对 `MultiTaskLoss` 的三项目标、共享/任务头结构、阶段冻结与 `train_one_epoch` 的单次加权总损失反传。诊断方案要求按 active stage、共享参数、标签有效覆盖和梯度量级拆分记录。PCGrad 仍是矩阵一之后的候选，不加入或替换当前必做队列。
- **活动训练现场**：10:15:07 复核时 launcher PID 44115 与训练 PID 44121 仍活动，GPU 39%、显存 3779/8188 MiB，最新完整结果 ep68/100。PVT ep68 数值已经由此前署名日报和矩阵记录覆盖，本 cycle 不复制指标。未停止、重启或争用 GPU。
- **变更范围与后续**：只新增独立应用备忘录以及本人的 handoff 和日报记录。没有改动其他作者的 PCGrad/FGD 文献卡、ep67/ep68 数据、训练代码、配置、CSV schema、实验矩阵或周报。下一项 PCGrad 动作须等矩阵一及规定的矩阵二实验完成后，再做固定权重 baseline 梯度冲突诊断。

## Loop handoff 2026-12-30 / cycle resumed-41

- **负责人和输入**：Codex 主代理，Experiment + Engineering loop。只读核对 PVT ep69 的 results.csv、per_class_metrics.csv、last.pt/best.pt、results.png、confusion_matrix.png 与活动进程。
- **现场状态**：10:17:15（北京时间）前台 launcher PID 44115、训练 PID 44121 活跃，GPU 87%、显存 3680/8188 MiB。CSV/分类别 CSV/混淆矩阵于 10:16:54 更新，results.png 于 10:16:55，last.pt 于 10:16:56，best.pt 时间 10:10:21。
- **ep69 指标**：Stage 3 `local_adaptation` 19/30。train box/classification/FI/eye/mouth/region-attention/total loss=`0.0862/0.1266/0.0036/0.0114/0.0113/0.0114/0.2161`，val P/R/mAP50/mAP50-95=`0.9127/0.9708/0.9765/0.8370`，val box/classification/FI/total loss=`0.1155/0.1539/0.0054/0.2710`，FI_MAE=`0.0698`。awake P/R/AP50/mAP50-95=`0.8958/0.9778/0.9698/0.8356`、GT/detections=`809/27046`，drowsy=`0.9295/0.9639/0.9832/0.8384`、GT/detections=`1081/71066`。
- **最优点与趋势**：CPU checkpoint 确认 `last.pt=ep69`、`best.pt=ep68`、`best_fi_mae=0.0679534`、检测参考 `0.8304085`。ep69 mAP50-95=`0.8370161`，低于本组最高 `0.8381489@ep65`，FI_MAE=`0.0697501`，高于 ep68 最低 `0.0679534`。较 ep68，mAP50-95 减少约 0.00058，FI_MAE 增加约 0.00180，drowsy Recall 上升约 0.01023。PVT 仍为未完赛阶段结果。
- **图件与边界**：results.png 已到 ep69，极值仍标为 mAP ep65 和 FI ep68，FI_MAE 验证线图例继续误标 `training`。混淆矩阵行为 awake `733/67/9`、drowsy `60/1003/18`、background `90/51/0`，分类别 Recall 仍以 CSV 为准。没有暂停/重启训练或启动 GPU 任务。

## Loop handoff 2026-12-30 / cycle resumed-42

- **负责人和输入**：Codex 主代理。核对 PVT ep70 的 `results.csv`、`per_class_metrics.csv`、CPU checkpoint 元数据、两张图和活动进程，只补自己的现场与日报记录。
- **现场状态**：10:24:50（北京时间）训练 PID 44121 仍活跃，GPU 80%、显存 3691/8188 MiB。`results.csv`、`per_class_metrics.csv`、`confusion_matrix.png` 于 10:23:30 更新，`results.png` 于 10:23:31，`last.pt` 于 10:23:32，`best.pt` 保持 10:10:21。最新完整落盘 ep70/100，Stage 3 `local_adaptation` 20/30。
- **ep70 指标**：train box/classification/FI/eye/mouth/region-attention/total loss=`0.0859/0.1272/0.0036/0.0113/0.0111/0.0112/0.2164`，val P/R/mAP50/mAP50-95=`0.9137/0.9670/0.9768/0.8392`，val box/classification/FI/total loss=`0.1147/0.1508/0.0053/0.2671`，FI_MAE=`0.0694`。awake P/R/AP50/mAP50-95=`0.8964/0.9728/0.9686/0.8383`、GT/detections=`809/27206`，drowsy=`0.9310/0.9611/0.9850/0.8401`、GT/detections=`1081/68568`。学习率 backbone/head=`2.7314e-5`、neck=`1.3657e-5`，Stage detection/FI/eye-mouth weights=`1.0/0.3/0.2`。
- **极值与 checkpoint 语义**：CSV 全列核对及 results.png 均确认本组 mAP50-95 新峰值 `0.8391664@ep70`，Stage 2 以后 FI_MAE 最低仍为 `0.0679534@ep68`。checkpoint 为 `last.pt=ep70`、`best.pt=ep68`。训练代码按 FI 目标并受检测非劣约束保存 `best.pt`，故该 checkpoint 的 `best_map50_95=0.8375978` 是 FI 最佳 ep68 的检测值，不代表 CSV 的全局 mAP 峰值。对照 MobileOne-S2，PVT 当前 mAP 低约 `0.02651`，当前 FI_MAE 高约 `0.00868`，ep68 最佳 FI_MAE 仍高约 `0.00726`。PVT 未完赛，不列入完赛排名。
- **图件与边界**：results.png 标注 mAP 峰值 ep70、FI 最低 ep68，FI_MAE 面板验证曲线图例仍显示 `training`。confusion matrix 全局匹配行计数为 awake `734/65/10`、drowsy `67/996/18`、background `77/55/0`，分类别 Recall 以 CSV 为准。只读核验，没有暂停/重启训练、启动 GPU 任务或改源码、配置、数据、协议、周报及其他作者记录。

## Loop handoff 2026-12-30 / cycle resumed-43

- **负责人和输入**：Codex 主代理，Experiment + Engineering loop。恢复后重新读取 week2 日报、周报、`AGENTS.md`、`LOOP.md` 与完整实验矩阵，再从活动 PVT run 核对 CSV、per-class CSV、checkpoint、曲线和混淆矩阵。
- **现场状态**：10:54:36（北京时间）launcher PID 44115 和训练 PID 44121 仍活动，GPU 36%，显存 3953/8188 MiB。CSV/per-class/confusion matrix 于 10:50:34 更新，results.png 与 last.pt 于 10:50:36，best.pt 于 10:50:37。最新完整结果 ep74/100，Stage 3 `local_adaptation` 24/30。
- **ep74 指标**：train box/classification/FI/eye/mouth/region-attention/total loss=`0.0826/0.1263/0.0034/0.0110/0.0107/0.0109/0.2121`，val P/R/mAP50/mAP50-95=`0.9192/0.9685/0.9783/0.8412`，val box/classification/FI/total loss=`0.1150/0.1522/0.0047/0.2687`，FI_MAE=`0.0654`。awake P/R/AP50/mAP50-95=`0.9006/0.9740/0.9708/0.8425`、GT/detections=`809/26391`，drowsy=`0.9378/0.9630/0.9858/0.8400`、GT/detections=`1081/62504`。学习率 backbone/head=`1.1093e-5`、neck=`5.5467e-6`，Stage detection/FI/eye-mouth weights=`1.0/0.3/0.2`。
- **极值与对照**：results.csv 全轮扫描确认 mAP50-95 最高 `0.8412381@ep74`，并在 epoch>=41 范围内确认 FI_MAE 最低 `0.0653846@ep74`。CPU checkpoint 确认 `last.pt=best.pt=ep74`，两个极值本轮重合。PVT 的检测分数略低于完赛 HiFUNet-Tiny `0.8415` 约 `0.00026`，FI_MAE 高约 `0.00448`，相较 MobileNetV3-Large 的 `0.8572 / 0.0644`，PVT 当前 mAP 低约 `0.01596`、FI_MAE 高约 `0.00098`。相较 MobileOne-S2 `0.8657 / 0.0607`，仍低约 `0.02444`、高约 `0.00469`。PVT 尚未完赛，不能宣布模型胜出或列入完赛排名。
- **图件与边界**：results.png 标注 mAP 峰值与 FI_MAE 最低点均为 ep74，FI_MAE 面板的验证曲线图例仍显示 `training`。混淆矩阵全局匹配计数为 awake `739/60/10`、drowsy `64/998/19`、background `72/52/0`，分类别 Recall 以 CSV 为准。训练正在运行时只读核验，没有暂停/重启任务、占用 GPU、改源码或配置，只追加本人交接并同步矩阵和日报。
- **矩阵一后续预检**：静态比较 PVT、MobileNetV3-Large、ShuffleNetV2-x2.0 与 MNASNet-1.3 YAML，ShuffleNet 与 MNASNet 保持同数据根目录、640 输入、batch 6、seed 42、增强、loss 和 40/10/30/20 四阶段。两组 output_dir/resume_from 各自唯一，run 目录当前不存在，torchvision 对应官方预训练权重已在本机 torch hub cache。未运行 `test.py` 或训练，避免使用活动 GPU。

## Loop handoff 2026-12-30 / cycle resumed-44

- **负责人和输入**：Codex 主代理。独立核对 PVT ep75 的真实 CSV、分类别 CSV、checkpoint、曲线、混淆矩阵和进程，并直接重读 MobileOne-S2、HiFUNet-Tiny 与 MobileNetV3-Large 的结果 CSV 作阶段对照。
- **现场状态**：11:00:47（北京时间）前台 launcher PID 44115、训练 PID 44121 仍活动，GPU 利用率 75%，显存 3667/8188 MiB。ep75 的 CSV/per-class/confusion matrix 于 10:57:32、results.png 于 10:57:33、last.pt 于 10:57:34 保存，best.pt 保持 10:50:37 的 ep74。最新完整落盘 ep75/100，Stage 3 `local_adaptation` 25/30。
- **ep75 指标**：train box/classification/FI/eye/mouth/region-attention/total loss=`0.0831/0.1259/0.0031/0.0108/0.0106/0.0107/0.2121`，val P/R/mAP50/mAP50-95=`0.9201/0.9651/0.9776/0.8424`，val box/classification/FI/total loss=`0.1138/0.1517/0.0050/0.2670`，FI_MAE=`0.0670`。awake P/R/AP50/mAP50-95=`0.9032/0.9691/0.9703/0.8418`、GT/detections=`809/26660`，drowsy=`0.9369/0.9611/0.9849/0.8431`、GT/detections=`1081/60713`。学习率 backbone/head=`8.0856e-6`、neck=`4.0428e-6`，Stage detection/FI/eye-mouth weights=`1.0/0.3/0.2`。
- **最优点和对照**：扫描 CSV 确认本组最高 mAP50-95=`0.8424439@ep75`，epoch>=41 的最低 FI_MAE=`0.0653846@ep74`。checkpoint 确认 `last.pt=ep75`、`best.pt=ep74`，ep75 FI_MAE 没有刷新，因此 best 仍指向 ep74，checkpoint 中 `best_map50_95=0.8412381` 是 FI 最佳轮次的检测值。直接从完赛 CSV 计算，PVT ep75 mAP 比 Tiny 的 `0.8415075` 高约 `0.00094`，但当前 FI_MAE 比 Tiny 最低值 `0.0609439` 高约 `0.00603`，比 MobileNetV3-Large `0.8572204 / 0.0644096` 的检测低约 `0.01478`、当前 FI 高约 `0.00257`，比 MobileOne-S2 `0.8656740 / 0.0606903` 的检测低约 `0.02323`、FI 高约 `0.00629`。这只是 PVT ep75 阶段快照，不改变完赛排名。
- **图件与边界**：results.png 已标注 mAP 峰值 ep75、FI_MAE 最低 ep74，FI_MAE 面板验证曲线图例仍误写为 `training`。混淆矩阵全局匹配计数 awake `737/60/12`、drowsy `62/999/20`、background `69/50/0`，不替代按类 CSV Recall。本轮只读核验并更新自己的 AGENTS handoff、矩阵和日报，没有干预活跃训练或改其他作者内容。

## Loop handoff 2026-12-30 / cycle resumed-45

- **负责人和输入**：Codex 主代理，Research + Experiment + Engineering loop。先核对 week2 日报与周报，再复读当前 `AGENTS.md`、`LOOP.md`、矩阵，ep75 的既有 handoff 保持原样。本轮另读本地 *Proper Reuse of Image Classification Features Improves Object Detection* 主文 PDF pp. 1–10，并核对 MobileOne-S2、HiFUNet-Tiny、Full 配置和 `train.py` 阶段冻结逻辑。
- **PVT 现场**：11:06:16（北京时间）launcher PID 44115、训练 PID 44121 活跃，GPU 87%、显存 3674/8188 MiB。CSV、per-class CSV、混淆矩阵于 11:04:53 更新，results.png 于 11:04:54，last.pt 于 11:04:55，best.pt 时间为 10:50:37。11:08:59、11:10:28、11:11:23 复查仍为 ep76/100，PID 44121 活跃，11:11:23 GPU 50%、显存 3677/8188 MiB。最新完整结果处于 Stage 3 `local_adaptation` 26/30。
- **ep76 指标**：train box/classification/FI/eye/mouth/region-attention/total loss=`0.0837/0.1258/0.0031/0.0108/0.0105/0.0106/0.2126`，val P/R/mAP50/mAP50-95=`0.9201/0.9665/0.9783/0.8422`，val box/classification/FI/total loss=`0.1135/0.1518/0.0048/0.2668`，FI_MAE=`0.0658`。awake P/R/AP50/mAP50-95=`0.8974/0.9728/0.9703/0.8422`、GT/detections=`809/26162`，drowsy=`0.9428/0.9602/0.9862/0.8422`、GT/detections=`1081/61247`。Stage loss weights detection/FI/eye-mouth=`1.0/0.3/0.2`。
- **极值和 checkpoint**：直接扫描 76 行 results.csv 确认 detection mAP50-95 峰值=`0.8424439@ep75`，epoch>=41 的 FI_MAE 最低=`0.0653846@ep74`。CPU metadata 确认 `last.pt=ep76`、`best.pt=ep74`，best 的 `best_map50_95=0.8412381` 对应 FI 最佳轮次，不代替 CSV 检测峰值。ep76 mAP 比自身峰值低约 0.00023，FI_MAE 比当前最低值高约 0.00042。相较 HiFUNet-Tiny 完赛值，当前 PVT mAP 高约 0.00071，但 FI_MAE 高约 0.00486，相较 MobileNetV3-Large `0.8572/0.0644`，低约 0.01501、高约 0.00139。PVT 尚未完赛，不列入完赛排名。
- **分类别和图件**：drowsy Recall=`0.9602`，awake/drowsy GT=`809/1081`。results.png 标题到 ep76，mAP 极值标为 ep75，FI 最低标为 ep74，FI_MAE 验证曲线图例仍误写成 `training`。混淆矩阵全局匹配行计数为 awake `744/54/11`、drowsy `63/999/19`、background `70/48/0`，按类 Recall 以 CSV 为准。
- **Research loop 产物**：新建本人独立深读卡 `.paper/Proper_Reuse_of_Image_Classification_Features_for_Object_Detection_Codex_Deep_Read_2026-12-30.md`，保留原五节卡不动。论文结论依赖预训练初始化与 detector capacity，Table 1 同时显示 FPN 冻结可能明显掉点、NAS-FPN/Cascade 冻结可获益。项目 MobileOne-S2 YAML 配置启用 `pretrained=true` 和严格加载，Stage 1/4 更新 backbone，Stage 2/3 冻结 backbone，因此现有 schedule 不是论文的全程冻结实验。候选仅在矩阵一收口后以独立配置检验，不改当前队列、不改代码、不启动训练。论文 supplementary appendices C–E 不在本地 PDF，已在深读卡说明来源边界。
- **边界与下一检查点**：只更新本人动态状态、矩阵和日报，并新建本人补充卡。没有干预训练、占用 GPU、修改训练源码/YAML/数据/协议或覆盖其他作者记录。PVT 活跃期间继续只读，下一次以新 CSV 与 checkpoint 一致落盘 epoch 为准，完赛后按序进入 ShuffleNetV2-x2.0、MNASNet-1.3。

## Loop handoff 2026-12-30 / cycle resumed-46

- **负责人和范围**：Codex 主代理，Experiment + Engineering loop。续核 PVTv2-B0 矩阵一训练，只读检查现场并同步本人 handoff、矩阵和日报。
- **现场状态**：11:12:28（北京时间）launcher PID 44115 与训练 PID 44121 活跃，GPU 82%，显存 3700/8188 MiB。results.csv、per_class_metrics.csv、confusion_matrix.png 于 11:11:54 保存，results.png 与 last.pt 于 11:11:56 保存，best.pt 仍为 ep74。最新完整持久化 ep77/100，Stage 3 local_adaptation 27/30。
- **ep77 实测**：train box/classification/FI/eye/mouth/region-attention/total loss=0.0833/0.1252/0.0031/0.0107/0.0105/0.0106/0.2116，val P/R/mAP50/mAP50-95=0.9199/0.9650/0.9783/0.8409，val box/classification/FI/total loss=0.1139/0.1509/0.0049/0.2662，FI_MAE=0.0664。awake P/R/AP50/mAP50-95=0.9014/0.9716/0.9709/0.8410、GT/detections=809/25890，drowsy=0.9384/0.9584/0.9857/0.8409、GT/detections=1081/60249。Stage detection/FI/eye-mouth weights=1.0/0.3/0.2。
- **极值与对照**：直接扫描 77 行 CSV，mAP50-95 峰值仍为 0.8424439@ep75，epoch>=41 的最低 FI_MAE 仍为 0.0653846@ep74。checkpoint metadata 确认 last.pt=ep77、best.pt=ep74。ep77 mAP 比自身峰值低约 0.00150，FI_MAE 比最低值高约 0.00098，drowsy Recall 从 ep76 的 0.9602 降为 0.9584。直接读取完赛 CSV，PVT 当前 mAP 比 Tiny 0.8415075 低约 0.00056，FI_MAE 高约 0.00542，比 MobileNetV3-Large 0.8572204/0.0644096 的 mAP 低约 0.01628、FI_MAE 高约 0.00195，比 MobileOne-S2 0.8656740/0.0606903 低约 0.02473、高约 0.00567。PVT 尚未完赛，不进完赛排名。
- **图件与边界**：results.png 标记检测峰值 ep75、FI 最低 ep74，坐标轴完整，FI_MAE 面板曲线图例仍误写为 training。混淆矩阵全局行计数 awake 737/61/11、drowsy 63/998/20、background 72/45/0，按类 Recall 以 CSV 为准。没有暂停或重启训练，没有占用额外 GPU，也未改代码、配置、数据、训练协议或其他作者记录。

## Loop handoff 2026-12-30 / cycle resumed-47

- **负责人和范围**：Codex 主代理，Experiment + Engineering loop。开始前重新读取 week2 日报与周报、AGENTS、LOOP 和矩阵，继续只读跟踪 PVTv2-B0 并同步本人记录。
- **现场状态**：11:19:11（北京时间）launcher PID 44115 和训练 PID 44121 活跃，GPU 72%，显存 3681/8188 MiB。CSV、per-class CSV 与混淆矩阵于 11:19:05 保存，results.png/last.pt 于 11:19:06/11:19:07 更新，best.pt 仍为 ep74。最新完整结果 ep78/100，Stage 3 local_adaptation 28/30。
- **ep78 指标**：train box/classification/FI/eye/mouth/region-attention/total loss=0.0847/0.1259/0.0031/0.0107/0.0104/0.0105/0.2136，val P/R/mAP50/mAP50-95=0.9206/0.9647/0.9783/0.8408，val box/classification/FI/total loss=0.1139/0.1511/0.0049/0.2665，FI_MAE=0.0665。awake P/R/AP50/mAP50-95=0.9053/0.9691/0.9712/0.8407、GT/detections=809/25448，drowsy=0.9360/0.9602/0.9854/0.8410、GT/detections=1081/58288。Stage weights detection/FI/eye-mouth=1.0/0.3/0.2。
- **极值与对照**：扫描 78 行 CSV 后，本组 mAP50-95 峰值仍为 0.8424439@ep75，epoch>=41 的 FI_MAE 最低为 0.0653846@ep74，CPU checkpoint metadata 为 last.pt=ep78、best.pt=ep74。ep78 较 ep77 的 mAP50-95 下降约 0.00010，FI_MAE 增加约 0.00017，drowsy Recall 回到 0.9602。直接读取完赛 CSV，PVT 当前 mAP 比 Tiny 0.8415075 低约 0.00067，FI_MAE 高约 0.00559，比 MobileNetV3-Large 0.8572204/0.0644096 的 mAP 低约 0.01638、FI_MAE 高约 0.00212，比 MobileOne-S2 0.8656740/0.0606903 低约 0.02483、高约 0.00584。仍是阶段性结果。
- **图件与安全边界**：results.png 已检查，mAP 峰值标记 ep75，FI 最低标记 ep74，图面完整，FI_MAE 面板验证图例仍误写 training。混淆矩阵全局匹配计数为 awake 734/65/10、drowsy 59/1000/22、background 73/44/0，分类别 Recall 以 CSV 为准。训练未暂停/重启，也未启动 GPU 任务或触碰其他现有源码改动。

## Loop handoff 2026-12-30 / cycle resumed-48 (Codex 当前会话，RetinaFace)

- **负责人和边界**：Codex 主代理独立完成 RetinaFace 深读与 HiFUNet 映射。开始前按 LOOP 先复读 week2 日报和周报，再核对 AGENTS、LOOP 与实验矩阵。共享记录当时已由另一条既有交接更新到 PVT ep78，本轮没有改写或重复署名那条进度。
- **训练只读状态**：11:22:48（北京时间）从 run CSV 确认仍为 ep78/100、Stage 3 local_adaptation 28/30，P=0.9206、R=0.9647、mAP50=0.9783、mAP50-95=0.8408398、FI_MAE=0.0665313。launcher PID 44115、训练 PID 44121 仍活动，GPU 74%、显存 3648/8188 MiB。results.csv 与 last.pt 仍为 11:19:05/11:19:07 的 ep78，best.pt 仍为 ep74。这个快照已在现存 ep78 交接中，未追加第二份训练成绩，也未停止、重启或争用 GPU。
- **Research 来源**：读取本地 RetinaFace CVPR 2020 完整主文 PDF 10 页。核对 pp. 1–10 的正文、公式和表格，目视复核 PDF pp. 4–8 的 Figure 2–10 与 Tables 1–5。补充卡为 E:\workspace\MicroZoo\.paper\RetinaFace_Codex_Deep_Read_2026-12-30.md，保留既有 RetinaFace 文献卡不动。
- **研究判断**：原文在 WIDER FACE 几何标注和 RetinaFace 设置中报告，五点监督将 strict average AP 从 54.20 提升至 54.73，五点加 mesh 为 55.02。该数据集指标、主干、anchor/cascade 结构和人工标签均不同于 HiFUNet，不能外推为项目 mAP50-95 增益。论文约 1,000 个稠密点加 68 点，不等同于 FI 监督。
- **本地映射与假设**：当前 HiFUNet 是 anchor-free P2–P5 检测头，已有 14×14 P2 RoI FI head 及两张由 MediaPipe 478 点生成的眼口 heatmap。已有 LUVLi 卡记录 9,467 条中 8,028 条完整点集、1,439 条不完整，且没有逐点人工 visibility 标签。五点坐标训练头最多作为矩阵一及矩阵二核心项收口后的单变量候选，必须先核查伪标签质量与数据增强变换，并以人工抽检或明确的 MediaPipe 一致性口径评估。当前不改队列、不写实现、不启动训练。
- **Engineering 变更**：只新增独立 RetinaFace 深读卡，并只在 week2 日报末尾追加本会话署名的研究段。未改动其他作者 ep78 条目、源码、配置、数据、训练协议或模型。矩阵速查命令已由既有记录推进到 ep78，本轮没有覆盖它。
- **暂停交接**：按用户本轮要求将 LOOP 状态改为当前工作完成后暂停。训练进程仍自行运行且保持原样。代理停止后不再监测。下次恢复必须重新读取报告并确认实际 epoch 和进程，不能沿用本交接快照。


## Loop handoff 2026-12-30 / cycle resumed-49

- **身份和范围**：本条由 Codex 主代理记录。保留其他 agent 的交接与日报内容，不替他人认领工作。
- **PVTv2-B0 完赛核验**：读取实际 run 的 91 行 `results.csv`、`per_class_metrics.csv`，并用 CPU 读取 checkpoint metadata。last.pt=ep91，best.pt=ep74。配置以 `val/fi_mae` 在 Stage 4 早停，start_epoch=81、patience=10、min_delta=0.001。ep81 是阶段基准，ep82–91 共 10 次未达到阈值的检查，因此 ep91 为符合配置的早停完赛。mAP50-95 最高 0.8454392@ep91，FI_MAE 最低 0.0653846@ep74。
- **PVT 最终指标**：ep91 P/R/mAP50/mAP50-95=0.9256/0.9730/0.9814/0.8454，FI_MAE=0.0710。awake P/R/AP50/mAP50-95=0.9066/0.9839/0.9737/0.8452，GT=809，drowsy=0.9446/0.9621/0.9891/0.8457，GT=1081。
- **ShuffleNet 前台启动（启动快照）**：已通过对应 `test.py` 结构自检，参数量 3,614,863。Windows Terminal 可见窗口标题为 `HiFUNet Matrix 1 - ShuffleNetV2-x2.0`，前台执行 `configs/hifunet_detection_fi_shufflenetv2_x2_0_staged.yaml`，WSL launcher PID=54640、train PID=54646。run 目录启动时没有 `last.pt`，训练从 ep1 新跑，预训练骨干已载入。15:03 的检查是初始化扫描期间快照，当时尚无 CSV 或 epoch checkpoint，后续 epoch 状态见 cycle resumed-52 及其 15:28 复核。该快照 GPU 利用率 82%，显存 4723/8188 MiB。
- **文件和协议边界**：只更新本文件、`docs/EXPERIMENT_MATRIX.md` 和本代理的 week2 日报段。未改源码、配置、数据、训练协议或他人记录。

## Loop handoff 2026-12-30 / cycle resumed-50 (Codex independent verification)

- **身份和范围**：本条只记录当前 Codex 会话在既有 cycle-49 之后的独立复核。先读 week2 日报/周报、AGENTS、LOOP 与矩阵，保留此前署名交接和日报原文，没有认领 ShuffleNet 的启动。
- **训练与指标复核**：PVTv2-B0 `results.csv` 共 91 行，last.pt=ep91、best.pt=ep74，14:58 核查时没有活跃 PVT 训练进程。ep91 的 mAP50-95=0.8454392，epoch>=41 的 FI_MAE 最低=0.0653846@ep74。早停实现将 ep81 作为首个监控基准，ep82–91 为 10 个连续未达 min_delta 的检查，本 handoff 补充了矩阵里区间计数的精确解释。结果图标出 ep91/ep74 两项极值，FI_MAE 面板图例仍缺少 validation 标记。
- **独立对照判断**：按各自 CSV 的已完赛指标，PVT 的检测 mAP 比 Tiny 高 0.0039316，但 FI_MAE 高 0.0100630，相对 MobileNetV3-Large mAP 低 0.0117812、FI_MAE 高 0.0065973，相对 MobileOne-S2 mAP 低 0.0202348、FI_MAE 高 0.0103163。两项 PVT 最优值不在同一 checkpoint。混淆矩阵计数为 awake `752/52/5`、drowsy `60/1005/16`、background `66/44/0`。
- **ShuffleNet 与文献状态**：只读复核时 bash/Python PID=54640/54646 活跃，输出已有标签分布图和 batch 预览，尚无首个完整 epoch CSV/checkpoint。本会话未启动或触碰该训练。读取既有 ShuffleNet V2 完整文献卡，内容已覆盖原文与 HiFUNet 配置映射，本轮不重复创建卡或改写他人文献记录。
- **工程变更**：将 LOOP 过期的暂停状态改为用户恢复后的持续推进，只刷新实验矩阵速查命令并追加本人的日报补记。`git diff --check` 通过，只有既有 LF/CRLF 提示，未改模型源码、训练配置、数据、协议或已有 agent 段落。
- **ShuffleNet ep1 后续进展**：15:12:06 的 CSV/per-class/confusion matrix 已落盘，`last.pt` 于 15:12:08 保存 ep1。Stage 1 `detection_warmup` 1/40，P/R/mAP50/mAP50-95=`0.6172/0.5601/0.6330/0.3890`，awake AP50/Recall=`0.6341/0.7206`，drowsy AP50/Recall=`0.6320/0.3996`。FI loss 权重为 0，FI_MAE `0.2940` 仅为未训练回归头的阶段读数。15:13:35 launcher/train PID 54640/54646 活跃，GPU 98%、5060/8188 MiB。
- **下一检查点**：ShuffleNet 保持只读观察，按落盘 CSV/checkpoint 核对后续 epoch，再按矩阵进入 MNASNet-1.3。训练活动期间不启动其他 GPU 任务。

## Loop handoff 2026-12-30 / cycle resumed-51 (Codex Research + read-only follow-up)

- **身份与工作范围**：本条由 Codex 主代理独立完成。按项目要求先读 week2 日报、周报、AGENTS、LOOP 与矩阵。保留其他作者记录，只追加本轮交接。GPU 训练保持只读。
- **ShuffleNet 当前状态**：15:18:05（北京时间）训练 PID 54646 仍活动，GPU 36%，显存 5045 MiB。实际 run 的 `results.csv` 仍只有 ep1，`last.pt` 为 ep1，尚无 `best.pt`。ep1 为 Stage 1 `detection_warmup`，P/R/mAP50/mAP50-95=`0.6172/0.5601/0.6330/0.3890`，FI_MAE=`0.2940`。此阶段 FI 与 eye-mouth loss 权重均为 0，该 FI 读数不作性能判断。没有停止、重启或触碰训练。
- **Research loop 产物**：依据 `sci-skills-paper-deep-reading` 完成 CARAFE 九页本地 PDF、完整 arXiv v3 HTML、图表、表格与参考文献核对，并检查 HMFD、FI head 和矩阵顺序。新增独立卡 `../../.paper/CARAFE_Content-Aware_ReAssembly_of_Features_Codex_Deep_Read_2026-12-30.md` 及 expert-result YAML。表 2 的 COCO Faster R-CNN bilinear 对照为 AP/AP75/AP_S=`36.7/39.7/21.0`，CARAFE 为 `37.8/40.8/23.1`。这些是论文原任务结果，不外推为 HiFUNet 增益。
- **项目映射和决策**：代码中 HMFD 顶向下 P5→P4→P3→P2 使用 bilinear，现有配置仅支持 bilinear 或 DySample。当前 FI head 直接通过 `grid_sample` 形成 14×14 RoI，并无 14→28 上采样步骤，已将既有文献卡的该映射记为待解决冲突。一个 P5→P4 单层替换仅作为矩阵一及按序矩阵二结束后的候选。本轮未改源码、配置、数据、训练队列或矩阵结论。
- **验证与边界**：SCI-Skills expert contract validator 通过，DDD 环境 PyYAML 成功解析结果记录。PDF 渲染器曾提示 Symbol 与 ArialUnicode 字体缺失，相关公式和表格已与 arXiv v3 HTML 交叉检查。浏览工具未能打开 CVF Open Access 页面，会议版本信息按 arXiv 记录与本地 CVF PDF 核对。没有做更广的文献检索，也没有作新颖性判断。

## Loop handoff 2026-12-30 / cycle resumed-52 (Codex Experiment + Engineering)

- **输入与职责**：先完整复读 week2 日报与周报，再复读 AGENTS、LOOP 和实验矩阵。负责本轮 ShuffleNet 现场复核与看板同步，保留既有研究和其他作者记录。
- **训练现场**：15:23:56（北京时间）WSL launcher/train PID=54640/54646 仍活动，GPU 利用率 91%，显存 5754 MiB。ShuffleNet run 的 `results.csv` 共两条数据行，`last.pt` 的 CPU metadata 为 epoch 2，`best.pt` 尚不存在。此轮为 Stage 1 `detection_warmup` 2/40。
- **ep2 实测**：train box/classification/total loss=`0.454619/0.313088/0.767707`。val P/R/mAP50/mAP50-95=`0.635797/0.831760/0.775026/0.550018`，val box/classification/FI/total loss=`0.383396/0.281950/0.056958/0.682433`，FI_MAE=`0.303982`。awake P/R/AP50/mAP50-95=`0.632075/0.828183/0.762135/0.555463`、GT=809，drowsy=`0.639518/0.835338/0.787916/0.544573`、GT=1081。Stage 1 FI 与 eye-mouth loss weights 为 0，FI_MAE 不作回归性能判断。
- **图件核验**：`results.png` 标题为 epochs 1–2，mAP50-95 曲线标注峰值 0.5500@ep2，坐标轴完整，FI_MAE 面板图例仍误标 validation 为 training。`confusion_matrix.png` 全局匹配行计数 awake=`396/341/72`、drowsy=`265/672/144`、background=`399/399/0`。这不是按类别独立匹配的 Recall 口径，类别召回以 `per_class_metrics.csv` 为准。
- **15:28 只读复核**：15:28:51 再查时 `results.csv` 仍为 ep2，`last.pt` 时间仍为 15:23:41，PID 54640/54646 持续活动，GPU 利用率 49%、显存 5275 MiB。未观察到新的完整 epoch 落盘，不能把正在执行的下一轮记为完成，未干预进程。
- **工程边界**：已更新 AGENTS 当前命令状态、矩阵一表格与执行命令，并追加本人日报和本 handoff。未停止或重启训练，未改训练代码、YAML、数据或训练协议，也未启动其它 GPU 任务。矩阵一下一必跑项仍是 ShuffleNet 完赛后 MNASNet-1.3。

## Loop handoff 2026-12-30 / cycle resumed-53 (Codex Experiment + Engineering)

- **身份与范围**：Codex 主代理。按持续推进要求复读 week2 日报、周报、AGENTS、LOOP 与实验矩阵，再只读复核 ShuffleNet 训练现场。只维护动态看板、矩阵速查和本人日报，不认领此前 session 的训练启动。
- **19:55:57 现场核验**：WSL 训练 PID 54646 仍处于运行态，elapsed 5:01:53。run 的 `results.csv` 与 `last.pt` 时间分别仍是 19:50:57 / 19:50:59，CSV 共 34 个完整 epoch，checkpoint 对应 ep34，尚无 `best.pt`。GPU 利用率 35%，显存 5046/8188 MiB。未观察到 ep35 完整落盘，不能将运行中的 epoch 计为完成。
- **数据结论**：当前仍为 Stage 1 `detection_warmup` ep34/40。ep34 P/R/mAP50/mAP50-95=`0.9294/0.9677/0.9784/0.8427`，CSV 当前峰值为 `0.8431@ep32`。ep34 awake/drowsy P/R/AP50/mAP50-95 沿用上一份实测记录，分别为 `0.9147/0.9679/0.9703/0.8362` 与 `0.9440/0.9676/0.9865/0.8492`。FI_MAE=`0.3033` 因 Stage 1 FI 与眼口 loss weight 为 0，不作 FI 成绩。该阶段不能进入完赛榜单。
- **工程同步与边界**：修正 AGENTS 的动态训练状态和实验矩阵执行速查中的 ep2 旧行，给矩阵现况补上 19:55 复核，并追加本人日报。历史 ep1/ep2/ep34 快照和其他作者记录不改写。没有暂停、重启或触碰活跃训练，没有改训练源码、YAML、数据、协议或 CSV schema，也没有启动 GPU 任务。下一项仍是 ShuffleNet 完赛后 MNASNet-1.3。

## Loop handoff 2026-12-30 / cycle resumed-54 (Codex Experiment + Engineering)

- **身份与范围**：Codex 主代理，Experiment + Engineering。只读核对 ep35 训练产物、checkpoint 与图件，并同步本人的记录和当前看板。没有启动或重启前台训练。
- **现场证据**：19:58:58（北京时间）WSL PID 54646 仍活动，elapsed 5:04:57，GPU 利用率 88%、显存 5163/8188 MiB。`results.csv` 与 `per_class_metrics.csv` 于 19:58:04 保存，`results.png` 同秒后、`last.pt` 于 19:58:07 保存，CSV 35 行且 checkpoint CPU metadata `epoch=35`。`best.pt` 尚不存在。
- **ep35 实测**：Stage 1 `detection_warmup` 35/40。train box/classification/total loss=`0.07255/0.10899/0.18154`，val P/R/mAP50/mAP50-95=`0.93325/0.96112/0.97940/0.84226`，val box/classification/FI/total loss=`0.11822/0.15238/0.05762/0.28789`，FI_MAE=`0.30253`。扫描全部 35 行，当前 mAP50-95 峰值仍是 `0.84311@ep32`。
- **分类别与解释**：awake P/R/AP50/mAP50-95=`0.90751/0.97033/0.97016/0.83478`（GT=809），drowsy=`0.95899/0.95190/0.98863/0.84974`（GT=1,081）。相较 ep34，drowsy Recall 从 0.96762 回落至 0.95190，先记录为阶段波动。Stage 1 FI/eye-mouth 权重均为 0，所以 FI_MAE 不是训练后的 FI 成绩，不与完赛值比较。
- **图件核验**：`results.png` 标题与曲线到 ep35，mAP 峰值标记仍准确为 ep32，坐标轴和画布完整。FI_MAE 面板标题是 validation，但图例误标为 training，训练仍活跃，未改绘图源码。混淆矩阵为行归一化计数 awake `756/40/13`、drowsy `64/987/30`、background `45/46/0`。矩阵跨类别全局匹配，不用其对角率代替 per-class CSV Recall。
- **边界与下一步**：更新 AGENTS 动态状态、矩阵一当前行/速查与 ep35 快照，并追加本人日报。当前分数为 Stage 1 过程数据，不用于完赛排名，继续等待后续完整 epoch，训练活动时不插入 GPU 工作。ShuffleNet 完赛后矩阵一下一必跑组仍为 MNASNet-1.3。

## Loop handoff 2026-12-30 / cycle resumed-55 (Codex Experiment + Engineering)

- **身份与范围**：Codex 主代理。延续 ShuffleNet 只读跟踪，读取 ep36 CSV/per-class/checkpoint/图件后更新本人交接与动态看板。
- **现场与 checkpoint**：20:06:06（北京时间）WSL PID 54646 仍活动，elapsed 5:12:12，GPU 69%、显存 5227/8188 MiB。CSV/per-class/confusion matrix 时间为 20:06:01，results.png 为 20:06:03，last.pt 为 20:06:04。CSV 共 36 行，CPU checkpoint metadata epoch=36，best.pt 不存在。
- **ep36 指标**：Stage 1 `detection_warmup` 36/40。train box/classification/total loss=`0.07172/0.10980/0.18151`，val P/R/mAP50/mAP50-95=`0.93283/0.96883/0.97925/0.84232`，val box/classification/FI/total loss=`0.11873/0.15142/0.05754/0.28741`，FI_MAE=`0.30302`。扫描 36 行 CSV，当前 mAP50-95 峰值仍为 `0.84311@ep32`。
- **分类别与图件**：awake P/R/AP50/mAP50-95=`0.90878/0.97281/0.97028/0.83581`（GT=809），drowsy=`0.95688/0.96485/0.98823/0.84883`（GT=1,081）。较 ep35，drowsy Recall 从 0.95190 回升到 0.96485。results.png 标至 ep36 且 mAP 峰值标记仍为 ep32，图面完整，FI_MAE 子图图例继续误标 `training`。混淆矩阵行为 awake `760/37/12`、drowsy `62/999/20`、background `44/54/0`，矩阵为跨类别匹配，不代替 per-class CSV Recall。
- **下一步与边界**：同步矩阵与本人日报。Stage 1 FI/eye-mouth loss weights=`0/0`，FI_MAE 不进入 FI 排名，当前仍为阶段快照。训练 PID 持续活动，没有暂停/重启、改配置或另启 GPU 任务。ShuffleNet 完赛后继续矩阵一必跑 MNASNet-1.3。

## Loop handoff 2026-12-30 / cycle resumed-56 (Codex Experiment + Engineering)

- **身份与工作范围**：Codex 主代理，Experiment + Engineering。核验 ep37 已落盘的训练指标、分类别指标、checkpoint 和图件，再同步动态看板、矩阵与本人日报。
- **现场证据**：20:14:58（北京时间）WSL PID 54646 仍活动，状态附着于终端，GPU 利用率 77%、显存 5542/8188 MiB。`results.csv`、`per_class_metrics.csv` 与 confusion matrix 于 20:14:07 更新，`results.png` 于 20:14:08、`last.pt` 于 20:14:09 更新。CSV 37 行，checkpoint CPU metadata epoch=37，尚无 `best.pt`。
- **ep37 指标**：Stage 1 `detection_warmup` 37/40。train box/classification/total loss=`0.07273/0.10761/0.18034`，val P/R/mAP50/mAP50-95=`0.92801/0.97053/0.97946/0.84330`，val box/classification/FI/total loss=`0.11803/0.15172/0.05751/0.28700`，FI_MAE=`0.30255`。扫描全部 37 行，mAP50-95 新峰值为 `0.84330@ep37`。
- **分类别表现**：awake P/R/AP50/mAP50-95=`0.90171/0.97528/0.97054/0.83854`（GT=809），drowsy=`0.95430/0.96577/0.98838/0.84807`（GT=1,081）。drowsy Recall 从 ep36 的 0.96485 小幅增至 0.96577，单轮变化不作趋势外推。Stage 1 FI 与 eye-mouth loss weights 为 0，FI_MAE 仍不是已训练 FI 结果。
- **图件与交接**：results.png 到 ep37，正确标出新峰值 `0.8433@ep37`，坐标/画布完整，FI_MAE 面板的 validation 曲线图例仍误标 `training`。混淆矩阵行计数 awake `756/43/10`、drowsy `65/995/21`、background `54/56/0`，按类 Recall 仍以 CSV 为准。训练保持只读，未停止/重启、改配置或新增 GPU 任务，ShuffleNet 完赛后按矩阵进入 MNASNet-1.3。

## Loop handoff 2026-12-30 / cycle resumed-57 (Codex Research + Engineering closeout)

- **身份与输入**：Codex 主代理本会话收尾核验。进入工作前读取 week2 日报、周报、AGENTS、LOOP 与实验矩阵。保留既有作者记录。本条确认当前 ShuffleNet 状态，并复核 Coordinate Attention 文献卡及实验归因边界。
- **Research 复核**：本地 Coordinate Attention 全文卡与完整 expert-result 均存在。论文 Table 6（印刷页 13720）在 COCO SSDLite320/MobileNetV2 上报告 AP `22.3→24.5`、AP75 上升、AP_S `2.8→2.3`，参数 `4.3M→4.8M`。这支持把 AP_S 纳入后续消融观察，不能推断 HiFUNet 的小脸检测会变差或变好。HiFUNet CA 位于 HMFD 顶向下融合后的 P2/P3，和论文 MobileNetV2 bottleneck 插入位置不同。A3 同时启用 CA 与 SimAM，组合结果不能单独归因 CA，矩阵一收口后若拆机制，应在 A2 基础上分别补 CA-only 与 SimAM-only 控制组。当前没有启动这类实验。
- **ShuffleNet 实测**：实际 run 的 48 行 `results.csv` 最新为 ep48/100，Stage 2 `fi_region_warmup` 8/10。文件于 21:32:36–39 更新。ep48 P/R/mAP50/mAP50-95=`0.932255/0.968982/0.979309/0.843356`，val FI_MAE=`0.133216`。全 CSV mAP50-95 峰值为 `0.844011@ep38`，过滤 epoch≥41 后最低 FI_MAE 为 `0.133216@ep48`。loss weights detection/FI/eye-mouth=`0/0.3/0.2`。`per_class_metrics.csv` awake P/R/AP50/mAP50-95=`0.906789/0.974042/0.970891/0.838766`，drowsy=`0.957721/0.963922/0.987726/0.847946`，GT=`809/1081`。CPU checkpoint metadata 确认 `last.pt` 与 `best.pt` 均记录 epoch 48。故 FI_MAE 是 Stage 2 阶段结果，仍不作为完赛成绩。
- **运行与图件**：21:35 左右 WSL shell/train PID `1041/1047` 仍活动，GPU 约 `28–29%`、显存约 `3.6 GiB/8 GiB`。目视检查 ep1–48 `results.png` 与 confusion matrix。图中 mAP 峰值标注 ep38，FI_MAE 最低标注 ep48，曲线区域完整，FI_MAE 面板图例仍误标为 `training`。混淆矩阵行为 awake `759/40/10`、drowsy `64/997/20`、background `46/51/0`，分类别 Recall 以 CSV 为准。
- **导师方向与证据边界**：已收到用户先前转述的导师建议，也已读 AGENTS 第 7 节的阶段路线。把争取自研模型胜出视为研发目标，把统一协议、单变量消融和多种子实测视为结论门槛，不把目标性判断写成当前实验结果。
- **工程更新与暂停**：本会话发现实验矩阵命令速查仍停在 ep37，已将其同步至 ep48。日记中的既有 ep48 现场条目保留，本条只补充文献归因和矩阵一致性核验。没有改训练源码、YAML、数据、协议或 CSV schema。按用户本轮要求暂停代理侧工作，正在运行的训练进程保持原状。恢复时重新核对进程和磁盘 epoch。
- **暂停前最后快照补记**：21:38:16–19 新落盘 ep49，进程仍活动。Stage 2 `fi_region_warmup` 9/10，P/R/mAP50/mAP50-95=`0.932255/0.968982/0.979309/0.843356`，FI_MAE=`0.132292`。mAP50-95 峰值仍为 `0.844011@ep38`，epoch≥41 的最低 FI_MAE 更新为 `0.132292@ep49`。`last.pt` 与 `best.pt` metadata 均为 ep49，GPU 44%、显存 3750/8188 MiB。原矩阵命令行和日报补记一并推进到 ep49。

## Loop handoff 2026-12-31 / cycle resumed-58 (Codex Experiment + Engineering)

- **身份和输入**：Codex 主代理。开始前按持续工作约定读取 week2 日报/周报、AGENTS、LOOP 和矩阵，本次负责 ShuffleNet 活跃训练只读核验与本人进度记录，保留既有作者条目。
- **现场证据**：2026-12-31 01:11（北京时间）WSL 前台 shell/train PID=`1041/1047` 仍运行，GPU=`83%`、显存=`5709/8188 MiB`。`results.csv`、per-class、混淆矩阵与图件在 01:10:36–37 落盘，`last.pt`/`best.pt` 在 01:10:38–39 落盘，CSV 共 89 行，两个 checkpoint metadata 都是 ep89。
- **ep89 实测**：Stage 4 `joint_finetune` 9/20。Train box/classification/FI/eye/mouth/region-attention/total loss=`0.068359/0.098323/0.004099/0.011311/0.011046/0.011178/0.170147`，val P/R/mAP50/mAP50-95=`0.942718/0.962503/0.979276/0.848814`，val box/classification/FI/total loss=`0.117428/0.157061/0.006355/0.276396`，FI_MAE=`0.071963`。Stage loss weights detection/FI/eye-mouth=`1/0.3/0.2`。
- **分类别与极值**：awake P/R/AP50/mAP50-95=`0.928994/0.970334/0.972589/0.849765`（GT/detections=`809/26,976`），drowsy=`0.956441/0.954672/0.985964/0.847864`（GT/detections=`1081/88,277`）。89 行 CSV 的检测最高值=`0.85118297@ep77`，Stage 4 FI 最低值=`0.07196258@ep89`。`last.pt` 与 `best.pt` 为 ep89，best.pt 按 FI，其 FI-best checkpoint 与检测 mAP 峰值 ep77 不同。早停配置 monitor=`val/fi_mae`、patience=10、min_delta=0.001，按训练源码复算 bad checks=`2/10`，ep89 相对 ep87 的改善约 0.000198，小于重置门槛。
- **图件检查**：`results.png` 标题和坐标完整，检测峰值标注 ep77、FI_MAE 最低点标注 ep89，FI_MAE 面板仍把 validation 图例写成 `training`。混淆矩阵计数为 awake `760/34/15`、drowsy `48/1007/26`、background `37/38/0`。这是全局匹配矩阵口径，按类 Recall 以 `per_class_metrics.csv` 为准。
- **工程结论和边界**：更新了 AGENTS 第 3 节动态状态、实验矩阵当前行和 quick command，并在 week2 日报追加本人署名记录。ShuffleNet 尚未完赛，不进入最终榜单，保持训练原样，不停启、不改配置、不占用第二个 GPU 任务。矩阵一下一必跑组仍是 MNASNet-1.3，需待当前训练结束后按顺序启动。源码、YAML、数据、训练协议和 CSV schema 未改。

## Loop handoff 2026-12-31 / cycle resumed-59 (Codex Research + Engineering closeout)

- **身份与输入**：Codex 主代理。本轮开始前读取 week2 日报与周报、`AGENTS.md`、`LOOP.md` 和矩阵，保留现有作者条目。本轮完成 ECA-Net 全文深读与项目映射，并只读复核 ShuffleNet。
- **ECA 文献证据**：本地完整 9 页 ECA-Net CVPR 2020 PDF 已提取全文，核对 Figure 2–4、Table 1–6、关键公式和参考文献，另以 CVF Open Access 核对题名、作者与出版信息。Table 3 报告 ResNet-50 ImageNet Top-1 `75.20→77.48`，参数同为 `24.37M`、FLOPs 表值均为 `3.86G`，MobileNetV2 Top-1 `71.64→72.56`、参数同为 `3.34M`，FLOPs `319.4M→319.9M`，训练/推理速度从 `711/2086` 降为 `676/2010 FPS`。Table 5 Faster R-CNN R50 COCO AP/AP75/AP_S=`36.4/39.2/21.8→38.0/40.9/23.4`。这些是原论文配方结果，不是 HiFUNet 增益或端侧延迟证据。
- **本地实现与假设边界**：`hmfd.py` 的 `ECABlock` 为 GAP→共享 Conv1D→sigmoid→通道乘法，HMFD 64 通道时核宽 `k=3`、每层 3 个参数，P2/P3 一起启用约 2.05M 次特征乘法/图像是形状推算，未由 profiler 实测。ECA 处于 CA 后、SimAM 前，当前 YAML 均未设置 `eca_levels`，因此矩阵训练没有启用 ECA。全局池化稀释局部线索、sigmoid 衰减融合特征均为待证假设。保留一个未来 ECA(P2)-only 配对候选，待矩阵一结束且 Matrix 2 control 确定后再决策，本轮未改 YAML/代码、未训练、未测延迟。
- **研究交付**：新增项目外层 `.paper/ECA-Net_Codex_Deep_Read_2026-12-31.md` 与 `.expert-result.yaml`。expert-result YAML 在 DDD 环境按 PyYAML 解析成功，包含 19 个契约字段。未执行完整 SCI-Skills 阶段验收，文献卡不改变论文阶段状态。
- **训练现场**：01:16:54（北京时间）CSV 仍有 89 行，最新 ep89/100 Stage 4 `joint_finetune` 9/20，`last.pt` 和 `best.pt` 均为 ep89，相关文件最近在 01:10:36–39 落盘。WSL launcher/train PID `1041/1047` 仍活动，GPU `40%`、显存 `5708/8188 MiB`。ep89 P/R/mAP50/mAP50-95=`0.942718/0.962503/0.979276/0.848814`，FI_MAE=`0.071963`，CSV mAP 峰值=`0.851183@ep77`，drowsy Recall=`0.954672`。因无新完整 checkpoint，保持 ep89 为最新已完成轮次，不据此判断训练停滞或完赛。
- **暂停边界**：本轮工作结束后暂停 Codex 项目操作，不停止或重启仍在运行的训练进程。后续接手先检查它是否已完成以及新 CSV/checkpoint，再按矩阵顺序决定 MNASNet-1.3。
- **暂停前训练刷新（01:19:43，北京时间）**：刚新增 ep90/100，Stage 4 `joint_finetune` 10/20。Train box/classification/FI/eye/mouth/region-attention/total loss=`0.063798/0.095241/0.003846/0.011122/0.011020/0.011071/0.162407`，val P/R/mAP50/mAP50-95=`0.947347/0.962507/0.982234/0.851106`，val box/classification/FI/total loss=`0.113731/0.157254/0.006154/0.272831`，FI_MAE=`0.071161`。awake P/R/AP50/mAP50-95=`0.924883/0.974042/0.974228/0.848959`（GT/detections=`809/27,108`），drowsy=`0.969811/0.950971/0.990240/0.853252`（GT/detections=`1081/84,789`）。全 90 行 mAP 峰值仍为 `0.851183@ep77`，Stage 4 FI 最低更新为 `0.071161@ep90`。`last.pt=best.pt=ep90`，checkpoint best FI=`0.0711607`，早停按源码和 ep81–90 的 `min_delta=0.001` 计算为 `3/10`。results.png 的 epoch 范围及坐标完整，峰值/最低值标注分别为 ep77/ep90，FI 面板图例仍误写成 `training`。confusion matrix 全局匹配计数为 awake `770/29/10`、drowsy `48/1004/29`、background `34/27/0`，逐类 Recall 以 CSV 为准。训练仍活动，本轮收尾不停止它。

## Loop handoff 2026-12-31 / cycle resumed-61 (Codex Experiment + Engineering)

- **身份与输入**：Codex 主代理。goal 恢复后重新读取 week2 日报、周报、`AGENTS.md`、`LOOP.md` 与矩阵。本轮只读跟踪 ShuffleNet 活跃训练，保留 cycle resumed-59 的 ECA 研究与 ep90 记录。
- **现场与 checkpoint**：01:29（北京时间）WSL 前台 shell/train PID=`1041/1047` 仍运行，GPU=`94%`、显存=`5777/8188 MiB`。CSV/per-class/confusion matrix 于 01:26:51 落盘，`results.png` 于 01:26:52，`last.pt` 于 01:26:54、`best.pt` 于 01:26:59，91 行 CSV 和两个 checkpoint metadata 均对应 ep91。
- **ep91 实测**：Stage 4 `joint_finetune` 11/20。Train box/classification/FI/eye/mouth/region-attention/total loss=`0.063134/0.094152/0.003836/0.010842/0.010665/0.010754/0.160588`，val P/R/mAP50/mAP50-95=`0.937269/0.967599/0.982663/0.853475`，val box/classification/FI/total loss=`0.111545/0.160325/0.005610/0.273553`，FI_MAE=`0.068272`。Stage loss weights detection/FI/eye-mouth=`1/0.3/0.2`。
- **分类别与极值**：awake P/R/AP50/mAP50-95=`0.908152/0.977750/0.973553/0.851774`（GT/detections=`809/27,466`），drowsy=`0.966387/0.957447/0.991772/0.855177`（GT/detections=`1081/83,485`）。全 CSV 的 mAP50-95 新峰值=`0.853475@ep91`，epoch≥41 的 FI_MAE 最低值=`0.068272@ep91`。`last.pt=best.pt=ep91`，FI-best checkpoint 的 mAP 同为 `0.853475`。早停从 ep81 计算为 `0/10`，ep91 FI_MAE 相比早停基准 ep87 改善约 `0.003889`，超过 min_delta 并重置计数。
- **图件核验与判断边界**：目视检查 `results.png`，图面完整，mAP 峰值与 FI 最低点均标注 ep91，FI_MAE 面板验证曲线图例仍误标为 `training`。混淆矩阵计数 awake `768/32/9`、drowsy `60/998/23`、background `43/41/0`，分类别 Recall 以 per-class CSV 为准。ep91 drowsy Recall 回升至 `0.957447`，单轮变化不作趋势外推。训练尚未完赛，不进入完赛榜单。
- **工程边界与下一步**：已将 AGENTS 动态区、实验矩阵当前行/速查命令推进至 ep91，并追加本人日报。没有停止、重启或修改训练，没有启动第二个 GPU 任务。ShuffleNet 完成后矩阵一下一必跑项仍为 MNASNet-1.3，按用户既有要求通过可见前台命令启动。
## Loop handoff 2026-12-31 / cycle resumed-60 (Codex Research + Engineering)

- **身份与输入**：Codex 主代理独立完成 Lite-HRNet 深读与 HiFUNet 映射。开始前重读 week2 日报、周报、AGENTS、LOOP 和矩阵。保留已有作者的历史内容。
- **Research 交付**：读完本地 11 页 CVF 版论文和参考文献，目视检查 Fig. 1–4、Tables 1–8。新增 `../../.paper/Lite-HRNet_Codex_Deep_Read_2026-12-31.md` 与对应 `.expert-result.yaml`。论文的 CCW 以单分辨率空间权重和跨分辨率通道权重替换部分 pointwise 混合。在其 COCO keypoint 设置中 Table 6 为 AP 61.3 到 64.8，FLOPs 188.9 到 205.2 MFLOPs。该 AP 是 OKS 姿态 AP，不是本项目 bbox mAP50-95。
- **HiFUNet 结论边界**：HMFD 默认 top-down concat+DSConv，没有 Lite-HRNet 并行分辨率 topology 或 CCW 模块。可在矩阵一收口和矩阵二控制组固定后，考虑单融合层 CCW-inspired 方案。此适配与原论文实现不完全相同。当前没有改代码、配置、评测器或训练。
- **契约验证**：DDD PyYAML 解析确认 19 个必需字段存在，八个列表字段均为 list。技能自带 validator 将多行列表误报，诊断为脚本正则跨行吞入首项。本轮没有改脚本，未宣称脚本验证通过。阶段验收保持 `NOT_ASSESSED`。
- **只读训练现场**：01:30:30（北京时间）ShuffleNet `results.csv` 有 91 行，最新 ep91/100、Stage 4 joint_finetune 11/20。P/R/mAP50/mAP50-95=`0.937269/0.967599/0.982663/0.853475`，FI_MAE=`0.068272`。awake P/R/AP50/mAP50-95=`0.908152/0.977750/0.973553/0.851774`，drowsy=`0.966387/0.957447/0.991772/0.855177`。CSV 检测峰值与 Stage 4 最低 FI_MAE 均为 ep91。前台 PID `1041/1047` 仍活动，GPU `75%`、显存 `5691/8188 MiB`。结果图与混淆矩阵已目视检查。尚未完赛，MNASNet 仍等待本组结束。
- **工程边界**：更新个人日报、周报与矩阵现场补记。没有停止、重启或修改训练，没有启动第二个 GPU 任务，没有改动其他作者记录。按本轮要求，当前工作完成后暂停 Codex 侧推进，之后恢复必须重新核查真实 run 状态。

## Loop handoff 2026-12-31 / MnasNet deep read + ShuffleNet ep92 (Codex Research + Engineering)

- **身份与输入** Codex 主代理独立推进，无协作代理参与。开始工作前已读 week2 日报和周报，再核对本文件、`LOOP.md` 与 `docs/EXPERIMENT_MATRIX.md`。
- **Research** 完整阅读本地 MnasNet arXiv v3 PDF（9 页），目视检查 Figures 1–7、Tables 1–6 与式 (1)–(5)。新增 `../../.paper/MnasNet_Codex_Deep_Read_2026-12-31.md` 和 19 字段 expert-result。论文 A1 的 ImageNet/COCO 指标与 Pixel 1 延迟不能作为本项目 `torchvision.mnasnet1_3 + HiFUNet` 的结果。
- **Engineering 核验** 检查 MNASNet YAML 与 backbone。DDD CPU 前向在预训练关闭和 `pretrained=True, strict_checkpoint=True` 下均通过，确认预训练缓存已加载，`pretrained_loaded=True`。骨干有 5,001,256 参数，输出 stride `(4,8,16,32)`、通道 `(32,56,128,1280)`。未执行 CUDA/bfloat16 反向或完整 `test.py`，没有启动 MNASNet 训练。
- **ShuffleNet 现场** 01:35 左右 CSV、per-class、混淆矩阵、results.png 和 checkpoints 更新至 ep92/100、Stage 4 `joint_finetune` 12/20。P/R/mAP50/mAP50-95=`0.946124/0.965274/0.983380/0.855362`，FI_MAE=`0.068116`。awake P/R/AP50/mAP50-95=`0.935407/0.966625/0.976828/0.858178`，drowsy=`0.956841/0.963922/0.989932/0.852545`。CSV mAP 峰值和 Stage 4 最低 FI_MAE 均为 ep92，last/best checkpoint metadata 均为 ep92，早停 bad checks=`1/10`。
- **边界** 结果图面完整，FI MAE 图例仍误标为 `training`。混淆矩阵采用全局匹配，不替代 CSV 分类别 Recall。更新本文件动态状态、矩阵、本人日报和周报。未改训练源码、YAML、数据或评估协议，没有停止、重启或并行占用 GPU。
- **唯一下一步** 等待 ShuffleNet 完赛后按现有配置启动 MNASNet-1.3，并核对其完整训练结果。

## Loop handoff 2026-12-31 / ShuffleNet ep93 follow-up (Codex Experiment + Engineering)

- **身份与现场** Codex 主代理只读复核，没有协作代理参与。01:45（北京时间）原前台 PID `1041/1047` 仍活动，GPU 52%，显存 5475/8188 MiB。CSV 共 93 行，Stage 4 joint_finetune 13/20。
- **实测结果** ep93 P/R/mAP50/mAP50-95=`0.947431/0.959883/0.984402/0.855892`，FI_MAE=`0.068975`。Awake P/R/AP50/mAP50-95=`0.921454/0.971570/0.976810/0.855427`。Drowsy=`0.973409/0.948196/0.991994/0.856356`。mAP 峰值为 ep93，Stage 4 FI 最低为 ep92。last.pt=ep93，best.pt=ep92，early-stop bad checks=2/10。
- **判断边界** ep93 相比 ep92，mAP50-95 增加 0.000530，FI_MAE 增加 0.000859，drowsy Recall 下降 0.015726。曲线和混淆矩阵已目视核验，FI MAE 图例依旧误标。模型未完赛，不纳入完赛排名。已更新动态看板、矩阵、本人日报和周报。训练未被停止、重启或修改。
- **唯一下一步** 等待 ShuffleNet 完赛，再按矩阵顺序启动 MNASNet-1.3。

## Loop handoff 2026-12-31 / ShuffleNet ep84–93 trend (Codex Experiment)

- **身份与证据** Codex 主代理读取本组 CSV 的 ep84–93，不修改训练。样本只有一个随机种子，以下为描述性序列。
- **窗口结果** mAP50-95 从 `0.838613@ep84` 升至 `0.855892@ep93`，ep93 创当前 CSV 新高。FI_MAE 最低为 `0.068116@ep92`，ep93 为 `0.068975`。全局 Recall 在 `0.959715–0.971143` 范围波动。
- **判断边界** 当前早停按 FI_MAE 计数 `2/10`。检测 mAP 与 FI_MAE 的最佳轮次不同，训练仍在 Stage 4，尚未完赛。没有用单点结果作最终排名或显著性判断。
- **唯一下一步** 保持原运行继续到完赛，再同时复核分类别指标、两项极值轮次和 checkpoint 元数据。

## Loop handoff 2026-12-31 / FGD source cross-check (Codex Research)

- **身份与范围** Codex 主代理回看本地 FGD PDF 方法页 3–8，检查 Figures 2–6 和 Tables 2–7，并对照已存在的 FGD 文献卡与 HiFUNet 实现映射。本次不是重写原卡。
- **原文核验** FGD 总损失包含 detector、focal 和 global 三部分。Focal 使用 GT 前景/背景掩码、不同权重和教师空间/通道注意力。Global 匹配 GcBlock 关系表征。各 detector family 的 α、β、γ、λ 配方不同，原文系数不能直接复制给 HiFUNet。
- **HiFUNet 对接结论** 现有映射关于增强后 640 画布 GT 坐标、四尺度 shape 核验和 Stage 2 硬关闭蒸馏仍成立。该方向留在矩阵一与核心矩阵二之后，不改当前实验队列。
- **唯一下一步** 保持现有队列，Matrix 2 进入时先固定 Tiny/S2 对照协议和 teacher checkpoint，再决定是否添加蒸馏实现。

## Loop handoff 2026-12-31 / ShuffleNet ep94 (Codex Experiment)

- **身份与现场** Codex 主代理只读复核。01:50（北京时间）WSL 原前台 train PID 1047 仍活动，Stage 4 joint_finetune 14/20，GPU 45%，显存 5457/8188 MiB。CSV、图和 checkpoint 均更新至 ep94。
- **实测指标** P/R/mAP50/mAP50-95=`0.943089/0.967439/0.982693/0.856407`，FI_MAE=`0.068841`。Awake P/R/AP50/mAP50-95=`0.925882/0.972806/0.975016/0.854056`。Drowsy=`0.960295/0.962072/0.990370/0.858757`。CSV mAP 峰值为 ep94，Stage 4 FI 最低仍为 ep92。last.pt=ep94、best.pt=ep92，bad checks=3/10。
- **窗口判断** 相较 ep93，mAP50-95 增 0.000515，FI_MAE 改善 0.000133，drowsy Recall 回升 0.013876。该单轮变化不代表稳定趋势。曲线极值标记正确，FI MAE 图例仍有既有误标。模型尚未完赛。
- **唯一下一步** 保持原训练运行，等完赛后按矩阵顺序复核并启动 MNASNet-1.3。

## Loop handoff 2026-12-31 / cycle resumed-62 (Codex Experiment + Engineering)

- **身份与输入** Codex 主代理。续接时复读 week2 日报、周报、`AGENTS.md`、`LOOP.md` 与实验矩阵。本条只追加本人现场和门禁核验，不覆盖已有作者记录。
- **ShuffleNet 现场复核** 01:54:57（北京时间）WSL 原前台训练 PID `1047` 仍活动，父 shell PID `1041` 仍在。GPU 利用率 `51%`、显存 `5612/8188 MiB`。CSV 仍为 ep94/100、Stage 4 `joint_finetune` 14/20，`last.pt=ep94`、`best.pt=ep92`（FI）。ep94 P/R/mAP50/mAP50-95=`0.943089/0.967439/0.982693/0.856407`，FI_MAE=`0.068841`，awake Recall=`0.972806`，drowsy Recall=`0.962072`。CSV 检测峰值为 ep94，Stage 4 FI 最低值为 ep92 的 `0.068116`。早停 bad checks 仍为 `3/10`。训练没有停止、重启或被修改，ep94 仍是阶段性结果。
- **MNASNet 启动门禁** 按现有 YAML 在 CPU 上执行 `python test.py --config configs/hifunet_detection_fi_mnasnet1_3_staged.yaml --device cpu`，完整 HiFUNet 640×640 前向通过。C2–C5 形状为 `(1,32,160,160) / (1,56,80,80) / (1,128,40,40) / (1,1280,20,20)`，总参数 `5,258,963`，与矩阵登记的 `5.259M` 相符。预训练权重缓存存在，配置的严格加载路径构建成功。该次 CPU 检查不覆盖 CUDA bfloat16 反向门禁。
- **工程判断** 矩阵一下一项必跑仍是 MNASNet-1.3。当前单卡仍由 ShuffleNet 占用，因此先保持队列不变。它完赛后先按 AGENTS 的骨干门禁做 CUDA bfloat16 前向/反向冒烟，再在原 MNASNet YAML 与 output_dir 下启动训练。源码、配置、训练结果 schema 均未修改。

## Loop handoff 2026-12-31 / cycle resumed-63 (Codex Experiment + Engineering)

- **身份与现场** Codex 主代理。先复读日报、周报、AGENTS、LOOP 与矩阵。01:58:44（北京时间）原前台 WSL shell/train PID `1041/1047` 仍活动，GPU `76%`、显存 `5637/8188 MiB`。CSV 和关联产物于 01:56–01:57 更新到 ep95/100、Stage 4 `joint_finetune` 15/20。
- **ep95 实测** train box/classification/FI/eye/mouth/region-attention/total loss=`0.057763/0.085687/0.003275/0.010336/0.010301/0.010318/0.146496`。Val P/R/mAP50/mAP50-95=`0.944345/0.965896/0.983627/0.858540`，val box/classification/FI/total loss=`0.109753/0.154860/0.005434/0.266244`，FI_MAE=`0.067959`。Awake P/R/AP50/mAP50-95=`0.925795/0.971570/0.976234/0.857833`（GT/detections=`809/24,111`），drowsy=`0.962894/0.960222/0.991020/0.859247`（GT/detections=`1081/76,706`）。
- **趋势和边界** 扫描全 CSV 后，mAP50-95 新峰值与 Stage 4 FI_MAE 当前最低值均更新为 ep95。`last.pt=best.pt=ep95`。按训练源码的 `min_delta=0.001` 复算，早停坏检查为 `4/10`。相较 ep94，mAP 提高 `0.002133`，FI_MAE 降低 `0.000883`。当前 mAP 比已完赛 MobileNetV3-Large 高约 `0.001319`，drowsy Recall 低约 `0.0111`，FI_MAE 高约 `0.00355`，比 MobileOne-S2 的 mAP 仍低约 `0.00716`。此处是 ep95 单次运行快照，不能作为完赛榜单结论。
- **图件** 目视确认 results.png 图面和阶段标记完整，mAP 峰值及 FI 最低标记为 ep95。FI_MAE 验证曲线图例仍误写成 `training`。混淆矩阵全局匹配行为 awake `760/35/14`、drowsy `43/1012/26`、background `46/31/0`，类别 Recall 以 per-class CSV 为准。未修改绘图源码。
- **训练安全** 未停止、重启或更改 ShuffleNet，未另起 GPU 任务。MNASNet CPU 门禁已通过，CUDA bfloat16 前后向仍等当前模型结束后执行。

## Loop handoff 2026-12-31 / cycle resumed-64 (Codex Experiment + Engineering)

- **训练现场** 02:05:48（北京时间）原 shell/train PID `1041/1047` 仍活动，GPU `78%`、显存 `5566/8188 MiB`。CSV 与 checkpoint 已到 ep96/100、Stage 4 `joint_finetune` 16/20。
- **ep96 指标** train box/classification/FI/eye/mouth/region-attention/total loss=`0.055836/0.090776/0.003340/0.010161/0.010000/0.010080/0.149630`。Val P/R/mAP50/mAP50-95=`0.944722/0.968057/0.983721/0.859089`，val box/classification/FI/total loss=`0.109452/0.152409/0.005216/0.263425`，FI_MAE=`0.065304`。Awake P/R/AP50/mAP50-95=`0.923798/0.974042/0.976327/0.859322`（GT/detections=`809/23,786`），drowsy=`0.965645/0.962072/0.991115/0.858857`（GT/detections=`1081/76,481`）。
- **极值与阶段解释** 全 CSV 的 mAP50-95 峰值与 epoch≥41 的 FI_MAE 最低值均更新为 ep96，last.pt 与 best.pt metadata 均为 ep96。FI_MAE 从 ep95 的 `0.067959` 降至 `0.065304`，按源码的 `min_delta=0.001` 将早停计数重置为 `0/10`。这属于联合微调中的单次轮次变化。模型未完赛。
- **图件检查** 目视检查 results.png，曲线范围和阶段背景完整，mAP 峰值及 FI_MAE 最低点正确标为 ep96，FI_MAE 图例仍把验证曲线写作 `training`。混淆矩阵全局匹配行为 awake `765/33/11`、drowsy `48/1009/24`、background `40/35/0`。按类 Recall 以 per-class CSV 为准。
- **安全边界** 没有停止、重启或修改当前训练，没有并行启动 GPU 任务。MNASNet 的 CUDA bfloat16 冒烟与训练仍等 ShuffleNet 完赛后进行。

## Loop handoff 2026-12-31 / cycle resumed-65 (Codex Experiment + Engineering)

- **现场** 02:11:30（北京时间）ShuffleNet 原前台 PID `1041/1047` 仍活动，GPU `78%`、显存 `5573/8188 MiB`。CSV、per-class、图和 checkpoint 当前为 ep97/100、Stage 4 `joint_finetune` 17/20。
- **ep97 指标** train box/classification/FI/eye/mouth/region-attention/total loss=`0.055440/0.085495/0.003126/0.010167/0.010038/0.010103/0.143893`。Val P/R/mAP50/mAP50-95=`0.945146/0.967124/0.983661/0.858676`，val box/classification/FI/total loss=`0.109465/0.152953/0.005449/0.264053`，FI_MAE=`0.066169`。Awake P/R/AP50/mAP50-95=`0.937650/0.966625/0.977197/0.859375`（GT/detections=`809/23,187`），drowsy=`0.952641/0.967623/0.990126/0.857976`（GT/detections=`1081/76,650`）。
- **轮次关系** CSV mAP 峰值与 Stage 4 最低 FI_MAE 仍是 ep96，last.pt=ep97、best.pt=ep96。ep97 相较 ep96 mAP 下降约 `0.000414`，FI_MAE 回升约 `0.000864`，drowsy Recall 上升约 `0.005550`。早停坏检查为 `1/10`。ep96 最优权重仍保留。
- **图件与安全** 目视检查 ep97 results.png 与 confusion matrix。图面完整，mAP 与 FI 极值仍正确标在 ep96，FI_MAE 验证曲线图例仍误标 `training`。混淆矩阵全局匹配行为 awake `753/41/15`、drowsy `37/1019/25`、background `44/38/0`。训练未完赛，未停止、重启或更改配置，也未启动其他 GPU 任务。

## Loop handoff 2026-12-31 / cycle resumed-66 (Codex Experiment + Engineering)

- **现场** 02:18:50（北京时间）原 WSL shell/train PID `1041/1047` 仍活动，GPU `33%`、显存 `5517/8188 MiB`。CSV 已到 ep98/100、Stage 4 `joint_finetune` 18/20。
- **ep98 实测** train box/classification/FI/eye/mouth/region-attention/total loss=`0.055185/0.085192/0.003069/0.010134/0.010063/0.010098/0.143317`。Val P/R/mAP50/mAP50-95=`0.945002/0.966665/0.983374/0.857986`，val box/classification/FI/total loss=`0.108934/0.152588/0.005393/0.263140`，FI_MAE=`0.066064`。Awake P/R/AP50/mAP50-95=`0.927896/0.970334/0.975974/0.857644`（GT/detections=`809/23,784`），drowsy=`0.962107/0.962997/0.990773/0.858327`（GT/detections=`1081/76,475`）。
- **极值与早停** mAP50-95 峰值仍为 `0.859089@ep96`，Stage 4 FI_MAE 最低仍为 `0.065304@ep96`。`last.pt=ep98`、`best.pt=ep96`。ep98 相较 ep97，mAP 降约 `0.000690`，FI_MAE 改善约 `0.000105`，改善未达到 `min_delta=0.001`，早停 bad checks 为 `2/10`。
- **图件与安全** 目视检查 results.png 和混淆矩阵，画布完整，两项极值仍标在 ep96，FI_MAE 验证图例依然误写 `training`。混淆矩阵计数 awake `759/37/13`、drowsy `46/1010/25`、background `41/35/0`。未完赛，训练保持只读，未占用第二个 GPU 任务。

## Loop handoff 2026-12-31 / cycle resumed-67 (Codex Experiment + Engineering)

- **现场** 02:26:36（北京时间）原前台 shell/train PID `1041/1047` 活动，GPU `71%`、显存 `5441/8188 MiB`。CSV/checkpoints 已到 ep99/100、Stage 4 `joint_finetune` 19/20。
- **ep99 指标** train box/classification/FI/eye/mouth/region-attention/total loss=`0.055704/0.085552/0.003041/0.009980/0.009958/0.009969/0.144162`。Val P/R/mAP50/mAP50-95=`0.949378/0.963424/0.983574/0.859126`，val box/classification/FI/total loss=`0.108518/0.152643/0.005375/0.262774`，FI_MAE=`0.066051`。Awake P/R/AP50/mAP50-95=`0.933174/0.966625/0.975916/0.857604`（GT/detections=`809/23,861`），drowsy=`0.965581/0.960222/0.991233/0.860648`（GT/detections=`1081/77,040`）。
- **best、last 与早停** 全 CSV mAP 峰值新到 ep99 的 `0.85912595`，FI_MAE 最低仍为 ep96 的 `0.06530416`。`last.pt=ep99`、`best.pt=ep96`。早停 bad checks=`3/10`。ep99 相较 ep98 mAP 上升约 `0.001140`，FI_MAE 改善约 `0.000013`，未达到 `min_delta=0.001`。
- **图件与边界** results.png 完整并标出 mAP ep99、FI ep96，FI_MAE 验证曲线图例仍误写 `training`。混淆矩阵全局匹配行为 awake `758/34/17`、drowsy `41/1015/25`、background `39/26/0`。训练未完赛，未作最终排行，也没有干预训练。

## Loop handoff 2026-12-31 / cycle resumed-68 (Codex Experiment + Engineering)

- **本轮身份与范围** Codex 主代理，Experiment + Engineering loop。按要求先复核本项目日报、周报、AGENTS、LOOP 和实验矩阵，本轮只完成 ShuffleNet 收尾核验与记录，不启动下一个训练。
- **完赛核验** 02:35:57（北京时间）`results.csv` 共 100 行，末行为 ep100、Stage 4 `joint_finetune` 20/20。训练 PID `1047` 已退出，前台 shell PID `1041` 仍留存，没有发现其他 `train.py`。结果、per-class、图、混淆矩阵与 `last.pt` 均于 02:32:59–02:33:01 更新。`last.pt=ep100`，metadata `best_epoch=96`，`best.pt=ep96`。
- **ep100 指标** train box/classification/FI/eye/mouth/region-attention/total loss=`0.055049/0.084480/0.003074/0.010041/0.010052/0.010046/0.142460`。Val P/R/mAP50/mAP50-95=`0.948498/0.963886/0.983567/0.859338`，val box/classification/FI/total loss=`0.109083/0.152686/0.005308/0.263362`，FI_MAE=`0.066021`。Awake P/R/AP50/mAP50-95=`0.933174/0.966625/0.976294/0.858697`（GT/detections=`809/23,428`），drowsy=`0.963822/0.961147/0.990841/0.859980`（GT/detections=`1081/76,524`）。
- **极值与口径** 直接扫描 100 行 CSV，mAP50-95 峰值=`0.85933827@ep100`，Stage 4（epoch≥41）最低 FI_MAE=`0.06530416@ep96`。因此 `best.pt=ep96` 是 FI 目标下 checkpoint，检测 mAP 最优轮次在 ep100。ep100 FI_MAE 比最低点回升 `0.000717`，按 `min_delta=0.001` 的早停规则 bad checks 为 `4/10`，100 轮正常完赛。
- **图件** 目视检查 `results.png` 与 `confusion_matrix.png`，轴和画布完整，前者分别标出 mAP ep100、FI ep96，FI_MAE 验证曲线图例仍存在既有 `training` 误标。混淆矩阵全局匹配行计数为 awake `756/36/17`、drowsy `43/1011/27`、background `39/31/0`，分类别 Recall 仍以 per-class CSV 为准。
- **阶段交接与边界** 矩阵一下一项必跑仍是 MNASNet-1.3。其 CPU 结构/前向门禁此前已通过，CUDA bfloat16 前后向未执行。本轮遵照“做完这一轮先暂停”，不启动 CUDA 门禁或 MNASNet 训练。没有修改源码、配置、数据、训练协议或 CSV schema。已同步 AGENTS 动态状态、矩阵结果、本人日报和周报。

## Loop handoff 2026-12-31 / cycle resumed-69 (Codex Research + Experiment + Engineering)

- **负责人/输入** Codex 主代理，按用户恢复后的持续目标推进。开始前重读 week2 日报、周报、AGENTS、LOOP 与矩阵。Research 输入为既有 MnasNet 完整 16 节深读卡与本地 9 页 PDF，Experiment 输入为矩阵一 MNASNet-1.3 配置及当前真实运行目录。
- **研究—实验映射** 论文核心是按网络 block/阶段进行异构结构搜索，并把目标设备实测 latency 纳入奖励，当前 `mnasnet1_3` 只是固定预训练分类骨干加 HiFUNet 四阶段检测/FI 任务，实验不复现原论文 NAS 搜索流程。固定骨干在 640 输入下验证通道/stride 和预训练后，再比较统一协议的完整 HiFUNet 任务指标，真实设备延迟仍属于矩阵四。
- **CUDA 门禁 EXECUTED_LOCAL** 在 `DDD` 环境以 batch=1、640×640、channels_last、CUDA bfloat16 对配置构建的完整 HiFUNet 做前向和反向。`pretrained_loaded=True`，遍历到 18 个有限浮点输出，反向得到 264 组有限梯度，其中 backbone 156 组且至少一组非零，峰值分配显存约 `551.5 MiB`。门禁通过，不等同训练收敛证据。
- **真实启动状态** 02:45:49（北京时间）可见 Windows Terminal 中 launcher/train PID=`6559/6566`，原 YAML `configs/hifunet_detection_fi_mnasnet1_3_staged.yaml`，输出目录 `.data/runs/fatigue_hifunet_mnasnet1_3_staged_100ep/hifunet_detection_fi/`。标签图和 batch 示例已生成，GPU=`77%`、显存=`6296/8188 MiB`，首个完整 epoch 的 CSV/checkpoint 仍待落盘，暂不报指标。
- **工程变更/后续** 更新 Matrix 1 当前状态、AGENTS 动态区与 handoff、本人日报/周报，并在 MnasNet 深读卡增补执行证据。无源码/YAML/数据/协议改动。训练活动期间只读观察该 PID，等第一条持久化 epoch 后再对照 4-Stage 报指标，不运行并行 GPU 工作。

## Loop handoff 2026-12-31 / cycle resumed-70 (Codex Research + Experiment + Engineering)

- **Research 输入与深度** 按 SCI-Skills paper-deep-reading skill 读取其 expert contract、evidence labels、zero-API policy、stage-authority boundary、local-adapters、playbook 与输出 schema。对本地 `CBAM_Convolutional_Block_Attention_Module.pdf` 完整 17 页逐页提取正文，核对 Equation (1)–(3)、Figures 1–5 和 Tables 1–8，其中方法/消融/检测关键页已目视检查。交付 `.paper/CBAM_Codex_Deep_Read_2026-12-31.md` 与完整 expert result YAML。
- **文献发现和证据修正** 原文的 CBAM 顺序为共享 MLP channel average/max pooling → spatial channel average/max pooling + 7×7 conv，且 sigmoid map 相乘。COCO Table 7 的 ResNet-50 AP50/AP75/AP@[.5,.95] 是 `46.2/28.1/27.0→48.2/29.2/28.1`。旧 literature card 的 ResNet-101 baseline error 与 Table 4 有数值冲突，已按原表 `23.38/6.88` 对照其 `21.51/5.69` 结果，并追加可见勘误。论文不含项目数据或眼口监督证据。
- **项目映射** 只读核验现有 HMFD 为 skip gate、Coordinate Attention、ECA、SimAM，FI head 有 eye/mouth region logits，未发现 CBAM 类或配置。候选是 Matrix 2 核心消融之后的独立单点结构实验，当前不加入正式 Matrix 1/2 命令，防止引入未验证变量。
- **Experiment 现场** MNASNet PID `6566` 在 02:53:46 仍活动，目录已有首轮 validation labels/pred 可视化，但尚未写入完整 ep1 CSV/checkpoint。按真实落盘要求仍不报告训练指标，未触碰 GPU 任务。
- **工程记录/边界** 已更新 AGENTS 与 matrix 现场快照、MnasNet card 执行补记、CBAM 深读卡和旧卡勘误，并追加本人日报/周报。未改源码、YAML、数据、训练协议或评估 schema。唯一下一步为只读跟踪当前 MNASNet PID，等首个完整 epoch 持久化后分析四阶段与分类别指标。

## Loop handoff 2026-12-31 / cycle resumed-71 (Codex Experiment + Engineering)

- **接手顺序** 用户恢复目标后先读 `docs/reports/week2/日报.md` 与 `周报.md`，然后复核 `AGENTS.md`、`LOOP.md`、`docs/EXPERIMENT_MATRIX.md`。以当前 run 目录和进程作为现场来源，不沿用 02:53 的旧快照。
- **真实运行现场** 2026-12-31 06:17 CST，MNASNet 前台 launcher/train PID `6559/6566` 仍活动，elapsed 约 3:42。四个子进程的 PPID 均为 `6566`，不是多个独立训练主进程。GPU 利用率 `29%`，显存 `6193/8188 MiB`。`results.csv`、per-class、confusion matrix、results.png 与 `last.pt` 于约 06:11 更新到 ep27，下一轮 validation batch 图在 06:16 写入，ep28 尚无完整 CSV。
- **ep27 数据** Stage 1 `detection_warmup` 27/40。Train box/classification/total loss=`0.078242/0.117158/0.195400`，FI/eye/mouth/region-attention loss=`0/0/0/0`。Val P/R/mAP50/mAP50-95=`0.927327/0.970988/0.980943/0.845549`，val box/classification/FI loss/total loss=`0.115034/0.155974/0.054610/0.287391`，FI_MAE=`0.297432`。Awake P/R/AP50/mAP50-95=`0.928235/0.975278/0.979907/0.848874`，drowsy=`0.926418/0.966698/0.981980/0.842223`。CSV 当前检测峰值 `0.845549@ep27`。`last.pt` metadata epoch=27，`best.pt` 不存在。Stage 1 FI 权重为 0，FI_MAE 不作回归结果。
- **图件复核** results.png 标出 mAP50-95 峰值 ep27，曲线和坐标完整。FI_MAE 面板将验证曲线图例误标为 `training`。confusion matrix 全局匹配计数 awake `745/57/7`、drowsy `46/1015/20`、background `59/56/0`，分类别 Recall 以 per-class CSV 为准。
- **交接变更与安全** 已把 MNASNet ep27 快照写入 AGENTS 动态状态、Matrix 1、本人日报与周报。未停止、重启、修改训练或启动第二个 GPU 任务。下一检查点是等待 ep28 或后续完整 CSV/checkpoint，再用同一口径继续核对。

## Loop handoff 2026-12-31 / cycle resumed-72 (Codex Research + Experiment + Engineering)

- **接手证据** 按目标要求先复读 week2 日报与周报，再复核 AGENTS、LOOP、Matrix 1。选择本地 *Driver Fatigue Prediction Method Based on BiLSTM and Novel Comprehensive Fatigue Index* 进行深读。完整 14 页 PDF 已提取，PDF pp. 4–12 的关键公式、图与表已目视检查。
- **Research 发现** 新增 `.paper/Driver_Fatigue_BiLSTM_Comprehensive_FI_Codex_Deep_Read_2026-12-31.md` 与 19 字段 expert-result YAML，YAML 解析成功。Eq. (15) 的正文将 MAR 描述为 M1/M2 平均，但公式印为 `(M1-M2)/2`。Eq. (16) 使用未公开的经验权重，归一化方向与分母保护细节也不全。Table 4 的 participant 1 有 `R²=-0.4612`、`RMSE/Std=1.21`，跨人泛化主张需限于已测设置。研究未宣称新颖性。
- **HiFUNet 映射** 只读检查当前 MNASNet YAML 与 `data/dataset.py`，看到项目是 640 帧级、per-face `fi_value`/478 点监督。Dataset 返回 `sample_id`，不显式暴露 video ID、driver ID 或 timestamp。论文综合几何 FI 和 HiFUNet FI 标签语义未证为相同。将序列稳定性留作 Matrix 1/2 后的候选，先审计数据来源与分组，不改当前训练。
- **Experiment ep29** 06:25:45 CST launcher/train PID `6559/6566` 仍活动。`results.csv` 有 29 行，`last.pt` epoch=29、`best.pt` 不存在。Stage 1 `detection_warmup` ep29 train box/classification/total loss=`0.073193/0.111550/0.184743`，FI/eye/mouth/region-attention loss 均为 0。Val P/R/mAP50/mAP50-95=`0.923874/0.969449/0.982022/0.844907`，FI_MAE=`0.297465`。CSV mAP 峰值仍为 `0.845549@ep27`。Awake P/R/AP50/mAP50-95=`0.913395/0.977750/0.978424/0.845617`，drowsy=`0.934353/0.961147/0.985619/0.844197`。FI_MAE 在 Stage 1 不作回归成绩。
- **可视化和安全** results.png 曲线完整并标出 mAP ep27，但 FI_MAE 验证曲线图例误写 `training`。混淆矩阵计数为 awake `747/51/11`、drowsy `61/998/22`、background `58/63/0`，分类别 Recall 以 per-class CSV 为准。GPU 80%，6117/8188 MiB。训练未停止、重启、配置修改或被第二 GPU 任务打扰。
- **Engineering 记录** 更新 AGENTS 动态状态、Matrix 1、本人日报/周报，并保留 ep27 历史快照。唯一下一动作是在原前台训练保持只读的前提下，等待下一条完整 MNASNet CSV/checkpoint 后复核。

## Loop handoff 2026-12-31 / cycle resumed-73 (Codex Experiment + Engineering)

- **接手与身份** Codex 主代理先核对当前实验记录与活动进程。保留日报、周报中既有 Codex 主代理记录，本轮只追加新的同轮对照分析。
- **Matrix 1 同轮证据** 从各实际 run 目录读取 ep29 的 `results.csv`，检查 staged YAML 的 seed、输入、batch、总轮数和阶段数。11 组记录都是 seed `42`、640、batch `6`、100 轮和四阶段，且 CSV 标记 `detection_warmup`。MobileNetV4 因 checkpoint/YAML 溯源待解决而排除。快照 mAP50-95 次序的前四是 S2 `0.848447`、MNASNet `0.844907`、S1 `0.843937`、RepViT `0.843546`。MNASNet 的同轮差值是相对 S2 `-0.003540`、相对 S1 `+0.000970`。这是过程诊断，不能代替终轮成绩。
- **阶段解释** MNASNet 最新完整 CSV 和 `last.pt` 仍为 ep29/100，Stage 1 FI 权重为 0。其 ep29 FI_MAE `0.297465` 不具备回归结论意义。mAP CSV 峰值仍为 `0.845549@ep27`。同轮按类数据为 awake Recall `0.977750`、drowsy Recall `0.961147`。
- **现场与工程边界** 06:30:54 WSL PID `6559/6566` 仍活跃，GPU `27%`、显存 `6044/8188 MiB`。复核图件后确认 FI_MAE 图例标签错误。`engine/plots.py` 当前已有未提交改动，本轮不改动该文件，也不干预当前训练。已将同轮表补入 Matrix 1、本人日报和周报。
- **下一动作** 保留当前前台训练，等待新的完整 CSV/checkpoint。重点观察 ep40 完成检测热身与 ep41 进入 FI 区域热身，不启动并行 GPU 任务。
## Loop handoff 2026-12-31 / cycle resumed-74 (Codex Experiment + Engineering)

- **身份与交接** Codex 主代理续读本人日报、周报和当前职责/矩阵状态，现场以 MNASNet run 目录、results.csv 与活动 PID 为准。已更新动态看板，并保留前序 agent 的 ep29 记录。
- **MNASNet ep30** 06:35 CST 复核到 `results.csv` 第 30 行和 `last.pt=ep30`，阶段为 `detection_warmup 30/40`，`best.pt` 尚未出现。Train box/classification/total loss=`0.071609/0.111771/0.183380`，FI/eye/mouth/region loss 均为 0。Val P/R/mAP50/mAP50-95=`0.935820/0.962204/0.979659/0.841831`，val box/classification/FI loss/total loss=`0.116923/0.157325/0.054388/0.290564`，FI_MAE=`0.296767`。
- **类别与轮次变化** Awake P/R/AP50/mAP50-95=`0.915607/0.978986/0.976253/0.843288`，drowsy=`0.956034/0.945421/0.983064/0.840373`。mAP50-95 峰值仍是 `0.845549@ep27`。ep30 比 ep29 的全局 P 增 `0.011947`，R 降 `0.007245`，mAP50-95 降 `0.003077`。drowsy Recall 相比 ep27 低 `0.021277`，列为后续观察信号，不从单轮变化推断原因。Stage 1 FI 权重为 0，FI_MAE 不用于回归判断。
- **同轮参考和图件** ep30 同轮 mAP50-95 的前五行是 MobileOne-S2 `0.849679`、MobileOne-S1 `0.845698`、RepViT-M1.1 `0.845535`、MNASNet `0.841831`、ShuffleNetV2-x2.0 `0.839532`。MNASNet 比 S2 低 `0.007848`。这些是同 epoch 过程快照，非完赛排名。目视检查 results.png 与 confusion matrix，mAP 峰值标注 ep27，FI_MAE 验证曲线图例误标为 `training`。混淆矩阵计数 awake `769/29/11`、drowsy `57/994/30`、background `39/46/0`。
- **现场与安全** launcher/train PID `6559/6566` 仍活动，GPU `86%`、显存 `6112/8188 MiB`。未停止、重启、改配置、改损失或启动第二个 GPU 任务。已更新 AGENTS、Matrix 1、本人日报与周报。下一观察点是 ep31–40 走势和 ep41 的阶段切换。
## Loop handoff 2026-12-31 / cycle resumed-75 (Codex Research + Experiment + Engineering)

- **身份与交接**：保留前序 cycle resumed-73、resumed-74 的原始记录。本节只记录 Codex 主代理本轮新增的 PVTv2 来源复核和现场二次读取，不覆盖或改写其他交接。
- **Research**：重新查看本地 PVTv2 8 页 PDF 的 pp. 2、3、6，覆盖 Figure 1–2、Eq. (1)–(2)、Table 1、Table 6，并核对已有深读卡、PVT YAML 和 `models/hifunet/backbone/pvtv2.py`。确认 B0 使用标准 SRA，`sr_ratio=(8,4,2,1)`，源码用 stride convolution 做 K/V 缩减，Linear SRA 是 `-Li` 变体。640 输入下四阶段空间分辨率为 160²/80²/40²/20²，按各自缩减比 K/V 均约 400 tokens。原文与现有 PVT 深读卡一致，因此没有重复改卡，也没有把分类/COCO 结果外推到疲劳检测。
- **Experiment 再核验**：06:37:29 复查 MNASNet CSV/checkpoint 仍停在 ep30，时间戳仍为 06:32:10/12，PID `6559/6566` 活跃，GPU `49%`、显存 `6082/8188 MiB`。ep30 指标和 11 组同轮表已记录在 cycle resumed-74、实验矩阵和本人日报/周报。没有把尚未落盘的 ep31 当成结果。
- **Engineering 边界**：当前目录存在此前未提交的 `engine/plots.py`、指标模块和 backbone/neck 源码改动，本轮未触碰。只更新了自己的运行状态与研究记录，没有改训练进程、代码、YAML、数据、协议或结果列结构。
- **下一检查点**：仅在新的完整 CSV/checkpoint 落盘后继续核对 MNASNet，重点观察 Stage 1 ep40/41 的课程切换。

## Loop handoff 2026-12-31 / cycle resumed-76 (Codex Experiment + Engineering)

- **现场快照**：06:39:50 CST，MNASNet `results.csv` 有 31 行，最新 ep31/100、Stage 1 `detection_warmup` 31/40。`last.pt` metadata=31，mtime 06:38:35，`best.pt` 尚无。launcher/train PID=`6559/6566` 仍活动，GPU=`69%`、显存=`6056/8188 MiB`。
- **ep31 实测**：train box/classification/total=`0.072185/0.111502/0.183687`，FI/eye/mouth/region loss 均 0。Val P/R/mAP50/mAP50-95=`0.936013/0.970689/0.980936/0.845340`，val box/classification/FI/total=`0.114668/0.154554/0.054484/0.285566`，FI_MAE=`0.297014`。Awake P/R/AP50/mAP50-95=`0.918108/0.983931/0.976965/0.844770`，drowsy=`0.953917/0.957447/0.984908/0.845910`。峰值仍为 `0.845549@ep27`。Stage 1 FI 权重为 0，FI_MAE 不代表训练后的回归质量。
- **同轮过程表**：对照 11 组 ep31 CSV，MNASNet mAP50-95=`0.845340`，当前同轮第 2，低于 MobileOne-S2 `0.851558`，高于 RepViT `0.844658` 与 MobileOne-S1 `0.844501`。ep30 它排第 4，故只报告单轮轨迹浮动，不作最终排序。
- **分类与图件**：相较 ep30，drowsy Recall 从 `0.945421` 回到 `0.957447`。results.png 标注峰值 ep27，FI_MAE 验证图例仍为 `training`。混淆矩阵 awake=`763/40/6`、drowsy=`57/1001/23`、background=`47/44/0`。图与 CSV/per-class 均已核对。
- **工程边界**：已更新动态状态、Matrix 1 和本人日报/周报。既存 `engine/plots.py`、指标模块和 backbone/neck 修改均未触碰，训练、配置、数据与协议未改。
- **下一检查点**：等待下一条完整 MNASNet CSV/checkpoint，不以进行中的轮次猜测指标，重点跟踪 ep40/41 阶段切换。

## Loop handoff 2026-12-31 / cycle resumed-77 (Codex Engineering)

- **当前现场**：06:44:47 CST 的 CSV/checkpoint 仍是 ep31，PID `6559/6566` 活跃，GPU `27%`、显存 `6105/8188 MiB`。没有新的完整轮次，不据此判定停止或推测 ep32 指标。
- **绘图源码核验**：只读检查工作区已有 `engine/plots.py` diff。FI MAE 面板的数据 key 是 `val/fi_mae`，当前改动中的 label 映射未显式列出该 key，因而落到默认文字 `training`。这解释了 results.png 的验证曲线标签错误。该文件已有他人未提交改动，本轮没有编辑或覆盖。
- **工程记录与下一步**：保持 ep31 为最新完整结果，继续让可见前台训练按原配置运行。发现新完整 CSV/checkpoint 后再更新，仅在矩阵计划范围内评估绘图改动。

## Loop handoff 2026-12-31 / cycle resumed-78 (Codex Experiment + Engineering)

- **ep32 现场**：06:46:51 CST，MNASNet `results.csv` 为 32 行，Stage 1 `detection_warmup` 32/40，`last.pt` metadata=32、mtime 06:45:52，CPU 只读核验，`best.pt` 尚无。launcher/train PID=`6559/6566` 活动，GPU=`49%`、显存=`6165/8188 MiB`。
- **训练和验证**：train box/classification/total=`0.067862/0.109368/0.177229`，train FI/eye/mouth/region-attention loss 均为 0。Val P/R/mAP50/mAP50-95=`0.930648/0.972850/0.981923/0.847805`，val box/classification/FI/total=`0.114469/0.156560/0.054484/0.287374`，FI_MAE=`0.297040`。Awake P/R/AP50/mAP50-95=`0.909920/0.986403/0.979995/0.850274`，drowsy=`0.951376/0.959297/0.983852/0.845336`。mAP新峰值=`0.847805@ep32`。Stage 1 FI 权重为 0，FI_MAE 仅为过程记录。
- **同轮轨迹**：从 11 组真实 CSV 读取 ep32 行，MNASNet mAP50-95=`0.847805` 当前同轮第 2，较 S2 `0.852865` 低 `0.005060`，比 RepViT `0.847590` 高 `0.000215`，比 S1 `0.845778` 高 `0.002027`。ep30、ep31、ep32 排位为第 4、第 2、第 2，仍属过程快照。
- **逐类/图件**：results.png 标出 ep32 新峰值，FI_MAE 验证曲线图例仍显示 `training`。混淆矩阵 awake=`769/34/6`、drowsy=`62/998/21`、background=`46/58/0`。图与 CSV/per-class 均核验。
- **安全与记录**：保持现有前台训练，只追加状态和矩阵记录。未修改训练代码、配置、数据、协议或他人工作区代码，已有绘图 label diff 由 cycle resumed-77 记录。
- **下一检查点**：在新的完整 CSV/checkpoint 落盘后继续核对，等待 Stage 1 ep40/41 阶段切换。

## Loop handoff 2026-12-31 / cycle resumed-79 (Codex Experiment + Engineering)

- **身份与输入**。Codex 主代理。重新读取 week2 日报、周报、AGENTS、LOOP 与实验矩阵，再以 MNASNet run 目录核对现场。Matrix 已含 ep33，本轮补齐动态状态及本人日报、周报。
- **现场**。06:56:34 CST，前台 launcher/train PID=`6559/6566` 活跃，GPU `87%`、显存 `6063/8188 MiB`。CSV 33 行，最新 ep33/100、Stage 1 `detection_warmup` 33/40。CSV/per-class/confusion 约 06:52:18、results.png 06:52:19、last.pt 06:52:20 更新，best.pt 尚无。
- **实测与解释**。Train box/classification/total=`0.069987/0.108346/0.178333`，FI/eye/mouth/region-attention loss 均 0。Val P/R/mAP50/mAP50-95=`0.934712/0.963890/0.981051/0.848691`，val box/classification/FI/total=`0.113162/0.155097/0.054460/0.284596`，FI_MAE=`0.297386`。Stage 1 FI 权重为 0，FI_MAE 只是阶段读数。Awake P/R/AP50/mAP50-95=`0.926800/0.970334/0.979824/0.849038`，drowsy=`0.942623/0.957447/0.982277/0.848345`。相较 ep32，mAP 增 `0.000886`，Recall 降 `0.008960`，主要来自 awake Recall 回落。
- **对照与图件**。按 11 组 CSV 的同轮快照，MNASNet 排第 2，低于 MobileOne-S2 `0.005892`，高于 MobileOne-S1 `0.001849`、RepViT-M1.1 `0.002723`。这仍是 Stage 1 轨迹，不能当作终榜。目视检查结果图，mAP 峰值标注 `0.8487@33`，曲线末端仍向上，FI_MAE 验证图例仍误显示为 `training`。混淆矩阵无标签或坐标裁切。
- **Research 与边界**。本地 FGD、GradNorm 等候选已有主代理深读或项目映射材料，本轮不重复制作文献卡，也不将清单盘点称作新的论文核读。未改源码、YAML、数据、训练进程、CSV schema，保留已有 `engine/plots.py` 工作区改动。
- **交接**。已把 ep33 同步到 AGENTS 动态状态及本人署名日报、周报。训练保持原样，下一步只在新完整 CSV/checkpoint 落盘后复核 ep34。

## Loop handoff 2026-12-31 / cycle resumed-80 (Codex Experiment + Engineering)

- **身份与输入**。Codex 主代理。承接本人 cycle resumed-79，并只读复查当前 MNASNet run 目录、矩阵中已完成模型 CSV、per-class 指标、图件及 checkpoint metadata。
- **现场核验**。07:01:02 CST，前台 launcher/train PID=`6559/6566` 活跃，GPU=`79%`、显存=`6135/8188 MiB`。CSV 有 34 个数据行，最新完整轮次 ep34/100、Stage 1 `detection_warmup` 34/40。CSV/per-class/confusion 约 06:58:53、results.png 06:58:54、last.pt 06:58:56 更新。CPU 只读加载 checkpoint 确认 `epoch=34`、`best_epoch=None`，`best.pt` 不存在。
- **训练指标**。Train box/classification/FI/eye/mouth/region-attention/total=`0.066716/0.105486/0/0/0/0/0.172202`。Val P/R/mAP50/mAP50-95=`0.933520/0.964975/0.981049/0.848105`，val box/classification/FI/total=`0.112897/0.155959/0.054460/0.285205`，FI_MAE=`0.297171`。Stage 1 FI 权重为 0，因此此 FI_MAE 不能解释成回归训练表现。
- **分类别**。Awake P/R/AP50/mAP50-95=`0.918510/0.975278/0.977688/0.848313`，GT/detections=`809/19,058`，drowsy=`0.948529/0.954672/0.984410/0.847898`，GT/detections=`1081/27,673`。ep34 相较 ep33 mAP50-95 下降 `0.000586`、Recall 上升 `0.001085`。
- **同轮比较**。重新从 11 组真实 CSV 读取 ep34 行。MNASNet mAP50-95=`0.848105`，同轮第 3，低于 S2 `0.006752`、RepViT `0.002170`，高于 S1 `0.001188`。运行峰值仍是 ep33 `0.848691`。这个排序仅是 Stage 1 的单轮轨迹，不进入完赛结论。
- **图件检查与范围**。结果图峰值正确标记 ep33，FI_MAE 验证面板图例仍误写为 `training`。混淆矩阵计数 awake `760/39/10`、drowsy `56/998/27`、background `43/51/0`，画布未裁切。ep35 尚未完整落盘，本轮没有使用其结果。未动训练、YAML、源码、数据或 GPU 流程。
- **同步**。已将 ep34 完整现场、11 组同轮轨迹与边界追加至 Matrix，更新 AGENTS 动态状态，并追加本人日报、周报。下一检查点为等待 ep35 完整 CSV/checkpoint。

## Loop handoff 2026-12-31 / cycle resumed-81 (Codex Experiment + Engineering)

- **身份与接续**。Codex 主代理。承接本人 cycle resumed-80，读取 MNASNet ep35 的完整 CSV、per-class、结果图、混淆矩阵和 checkpoint，并从 11 组完成或已有同轮行的真实 CSV 重算 ep35 排位。
- **现场**。07:06:43 CST，前台 launcher/train PID=`6559/6566` 活跃，GPU `82%`、显存 `6107/8188 MiB`。CSV 有 35 个数据行，ep35/100 完整落盘，Stage 1 `detection_warmup` 35/40。CSV/per-class/confusion 时间 07:05:30，results.png 07:05:31，last.pt 07:05:32。CPU 只读确认 checkpoint metadata=`epoch 35, best_epoch=None`，`best.pt` 尚无。
- **结果**。Train box/classification/FI/eye/mouth/region-attention/total=`0.068716/0.104252/0/0/0/0/0.172968`。Val P/R/mAP50/mAP50-95=`0.934204/0.966829/0.981318/0.849506`，val box/classification/FI/total=`0.113734/0.155502/0.054434/0.285565`，FI_MAE=`0.297235`。Stage 1 FI 权重为 0，FI_MAE 仅作阶段读数。
- **类别**。Awake P/R/AP50/mAP50-95=`0.909300/0.978986/0.976986/0.848639`，GT/detections=`809/19,542`，drowsy=`0.959108/0.954672/0.985651/0.850373`，GT/detections=`1081/28,796`。drowsy Recall 与 ep34 持平，awake Recall 增 `0.003708`。
- **同轮比较**。ep35 MNASNet 排第 2，mAP50-95=`0.849506`，低于 MobileOne-S2 `0.853747`，高于 RepViT `0.846973`、MobileOne-S1 `0.846738`。较 ep34 增 `0.001401`，刷新本次运行峰值。此排名只描述 Stage 1 当前轮次。
- **图件与边界**。结果图峰值正确标记 ep35，FI_MAE 验证图例仍误写 `training`。混淆矩阵 awake=`768/30/11`、drowsy=`61/994/26`、background=`42/52/0`，画布完整。未停止、重启或改动训练、源码、YAML、数据和协议。
- **同步**。已将 ep35 同轮表与现场追加到实验矩阵，更新 AGENTS 动态状态，并追加本人日报、周报。下一检查点为新完整轮次落盘后继续核对。

## Loop handoff 2026-12-31 / cycle resumed-82 (Codex Experiment + Engineering)

- **身份与接续**。Codex 主代理。承接本人 cycle resumed-81，复核 MNASNet ep36 的 CSV、per-class、图件、checkpoint，并从 11 组同轮 CSV 重算排名。
- **现场**。07:12:05 CST，前台 launcher/train PID=`6559/6566` 活跃，GPU `84%`、显存 `6132/8188 MiB`。CSV 有 36 个数据行，ep36/100 完整落盘，Stage 1 `detection_warmup` 36/40。CSV/per-class/confusion 于 07:11:52 更新，results.png 07:11:53，last.pt 07:11:54。CPU metadata 为 `epoch 36, best_epoch=None`，best.pt 尚无。
- **结果**。Train box/classification/FI/eye/mouth/region-attention/total=`0.067908/0.105290/0/0/0/0/0.173198`。Val P/R/mAP50/mAP50-95=`0.936171/0.965437/0.981308/0.847147`，val box/classification/FI/total=`0.113646/0.155524/0.054491/0.285518`，FI_MAE=`0.297578`。Stage 1 FI 权重为 0，FI_MAE 只作阶段数据。
- **分类别**。Awake P/R/AP50/mAP50-95=`0.918510/0.975278/0.978096/0.847643)，GT/detections=`809/19,175`，drowsy=`0.953832/0.955597/0.984520/0.846651)，GT/detections=`1081/28,070`。
- **同轮轨迹**。MNASNet 排第 4，低于 S2 `0.007241)、RepViT `0.001562)、S1 `0.000348)。mAP50-95 比 ep35 下降 `0.002359)，峰值仍是 `0.849506@ep35`。此排名只描述 Stage 1 单轮结果。
- **图件与安全**。结果图正确标出 ep35 峰值，FI_MAE 验证图例仍误写 `training`。混淆矩阵计数 awake=`761/35/13`、drowsy=`55/999/27`、background=`43/49/0`，画布完整。没有停止、重启或修改训练、YAML、源码、数据或协议。
- **同步与下一步**。已将 ep36 同轮轨迹追加到 Matrix，更新矩阵总表与 AGENTS 动态状态，并追加本人日报、周报。下一检查点在新完整 epoch 落盘后继续核验。

## Loop handoff 2026-12-31 / cycle resumed-83 (Codex Experiment + Engineering)
- 身份与输入。Codex 主代理。按本轮要求重读 week2 日报、周报、AGENTS、LOOP 与实验矩阵，现场以 MNASNet run 目录、CSV、checkpoint 和活跃训练 PID 为准。
- 真实训练现场。07:21:13 CST，原前台 launcher/train PID=6559/6566 仍活动，elapsed 4:47:54，GPU 78%、显存 6136/8188 MiB。CSV、per-class 与 confusion matrix 最新修改时间为 07:17:49，results.png 为 07:17:50，last.pt 为 07:17:52。CSV 有 37 个完整数据行，最新 ep37/100、Stage 1 detection_warmup 37/40。CPU 只读加载 checkpoint metadata=epoch 37, best_epoch=None，best.pt 尚无。
- ep37 指标。Train box/classification/FI/eye/mouth/region-attention/total loss=0.068057/0.101942/0/0/0/0/0.169999。Val P/R/mAP50/mAP50-95=0.939226/0.965593/0.981047/0.846271，val box/classification/FI loss/total=0.113303/0.155995/0.054510/0.285650，FI_MAE=0.297325。Stage 1 FI 与 eye/mouth 权重为 0，FI_MAE 仅为阶段读数。
- 分类别与混淆矩阵。Awake P/R/AP50/mAP50-95=0.922897/0.976514/0.978625/0.846261，GT/detections=809/19,439，drowsy=0.955556/0.954672/0.983469/0.846281，GT/detections=1081/27,579。混淆矩阵计数 awake 763/35/11、drowsy 55/999/27、background 38/46/0。图像标签和坐标完整。
- 矩阵一同轮证据。从 11 组实际 results.csv 读取 ep37 行，按 mAP50-95 排序，MNASNet=0.846271，第 4，低于 MobileOne-S2 0.853882、RepViT-M1.1 0.849559、MobileOne-S1 0.848903。当前运行内 mAP 峰值仍为 0.849506@ep35，ep37 较 ep36 回落 0.000876。这是 Stage 1 单轮检测轨迹，不是完赛排名。MobileNetV4 因 checkpoint/YAML 溯源问题未纳入，YOLO26n 尚无训练行。
- 图件核验。目视检查 results.png，画布完整，mAP50-95 峰值正确标在 ep35。FI_MAE 面板仍将验证曲线图例误标为 training。混淆矩阵无裁切。没有触碰已有绘图源码改动。
- 工程记录与边界。已更新 AGENTS 动态状态、Matrix 1 总表和 ep37 同轮轨迹，并追加本人日报、周报。没有停止、重启或修改训练，没有启动第二个 GPU 任务，没有修改源码或配置。下一检查点是在原前台训练继续运行期间，等下一条完整 CSV/checkpoint，再核对 Stage 1 ep40 到 Stage 2 ep41 的切换。
## Loop handoff 2026-12-31 / cycle resumed-84 (Codex Research + Experiment + Engineering)
- 身份与输入。Codex 主代理。继续核对原前台 MNASNet run 与项目数据划分来源，输入为 run CSV/per-class/checkpoint/图件、矩阵对照 CSV、baseline 和 auxiliary 数据目录、build_fatigue_dataset.yaml、calibrate/dataset.py、data/dataset.py 及既有 video_sequence_split_audit.md。
- ep38 训练现场。07:26:44 CST，launcher/train PID=6559/6566 活跃，GPU 72%、显存 6099/8188 MiB。results.csv/per-class/confusion 于 07:24:05 更新，results.png 07:24:06，last.pt 07:24:07。CSV 有 38 个数据行，Stage 1 detection_warmup 38/40。CPU metadata=epoch 38, best_epoch=None，best.pt 尚无。
- ep38 指标。Train box/classification/FI/eye/mouth/region-attention/total loss=0.068975/0.103608/0/0/0/0/0.172583。Val P/R/mAP50/mAP50-95=0.935362/0.967754/0.981553/0.847602，val box/classification/FI/total=0.113221/0.154964/0.054487/0.284531，FI_MAE=0.297228。Stage 1 FI 与 eye/mouth 权重为 0，FI_MAE 只是阶段读数。
- 分类别和图件。Awake P/R/AP50/mAP50-95=0.917729/0.978986/0.977596/0.846279，GT/detections=809/18,777，drowsy=0.952995/0.956522/0.985510/0.848925，GT/detections=1081/27,539。混淆矩阵计数 awake 766/33/10、drowsy 58/998/25、background 39/54/0。结果图峰值正确标 ep35，FI_MAE 验证图例仍误标 training。
- 同轮比较。ep38 从 11 组真实 CSV 重算，MNASNet mAP50-95=0.847602，排第 4，低于 S2 0.006872、S1 0.001589、RepViT 0.000501。运行内峰值仍为 0.849506@ep35，较 ep37 回升 0.001331。此为 Stage 1 过程排名，不是终榜。
- 数据划分补充审计。构建脚本从 Roboflow baseline 按既有 SPLITS 遍历，并将 images/labels 整目录复制，未按视频/驾驶员重分组。文件名中可解析的 YYMMDD-HHMMSS 前缀在 train/val/test 分别匹配 2,215/652/325 个文件，唯一前缀为 1,589/610/309，跨 split 精确前缀交集为 train-val 378、train-test 172、val-test 59。按此前缀作为时间值解释，val 唯一前缀中 608/610 与 train 相差不超过 5 秒，test 为 307/309。baseline 与 auxiliary 每个 split 的完整图像文件名集合均完全一致（train 6,629、val 1,890、test 948），唯一前缀集合也完全一致。抽查 3 组 train/val 同前缀图片不是字节级相同。annotation JSONL 无 video/driver/session/sequence/source timestamp ID，这些证据显示可能存在时间邻近跨集，但前缀语义和来源分组未核实，不能写成已确认泄漏。
- 工程记录与边界。更新动态状态到 ep38，追加本人 cycle resumed-84、Matrix 1、日报和周报，在既有 sequence-split audit 末尾追加带证据边界的补记。没有改数据、切分、配置或训练，未启动额外 GPU 任务。下一步等原训练下一条完整 epoch，且由数据负责人确认文件名前缀的时间语义及其视频/驾驶员映射后，再判断是否需要设计独立分组评估。
## Loop handoff 2026-12-31 / cycle resumed-85 (Codex Experiment + Engineering)
- 身份与接续。Codex 主代理。承接 cycle resumed-84，继续只读复核 MNASNet 原前台运行，并按实跑 CSV 更新 Matrix 1 与本人报告。
- 现场。07:32:13 CST，launcher/train PID=6559/6566 仍活动，elapsed 4:59:19，GPU 98%、显存 6073/8188 MiB。results.csv、per-class、confusion 于 07:30:04，results.png 07:30:05、last.pt 07:30:06 更新。CSV 有 39 个完整数据行，Stage 1 detection_warmup 39/40。CPU metadata=epoch 39, best_epoch=None，best.pt 尚无。
- ep39 指标。Train box/classification/FI/eye/mouth/region-attention/total=0.066229/0.105376/0/0/0/0/0.171605。Val P/R/mAP50/mAP50-95=0.937338/0.966366/0.981377/0.847442，val box/classification/FI/total=0.113421/0.155298/0.054476/0.285063，FI_MAE=0.297287。Stage 1 FI 与 eye/mouth loss 权重均为 0。
- 分类别。Awake P/R/AP50/mAP50-95=0.920930/0.978986/0.978650/0.847641，GT/detections=809/18,908，drowsy=0.953747/0.953747/0.984103/0.847242，GT/detections=1081/27,301。混淆矩阵 awake=766/33/10、drowsy=54/1000/27、background=40/48/0。
- 同轮比较。ep39 的 11 组实跑 CSV 中 MNASNet 排第 4，mAP50-95=0.847442，低于 S2 0.007013、RepViT 0.001746、S1 0.001205。较 ep38 下降 0.000160，运行峰值仍是 0.849506@ep35。仅为 Stage 1 检测轨迹，不作完赛排名。
- 图件和边界。results.png 标题和坐标完整，峰值标记 ep35，FI_MAE 面板验证图例仍误写 training。混淆矩阵无裁切。保持训练、源码、配置和数据原样，未启动并行 GPU 任务。已更新动态状态、Matrix 1、日报与周报。下一检查点为 ep40，并核对 ep41 是否按计划进入 fi_region_warmup。
## Loop handoff 2026-12-31 / cycle resumed-86 (Codex Experiment + Engineering)
- 身份与接续。Codex 主代理。承接 cycle resumed-85，读取 ep40 完整 CSV、per-class、结果图、混淆矩阵和 checkpoint，并按真实 CSV 重算 11 组同轮轨迹。
- 现场。07:38:09 CST，原 launcher/train PID=6559/6566 仍活动，elapsed 5:05:29，GPU=10%、显存=3542/8188 MiB。CSV/per-class/confusion 于 07:35:47 更新，results.png 07:35:48、last.pt 07:35:49 更新。CSV 有 40 个完整数据行，最新 ep40/100，Stage 1 detection_warmup 40/40。CPU metadata=epoch 40,best_epoch=None，best.pt 尚无。
- ep40 指标。Train box/classification/FI/eye/mouth/region-attention/total=0.066929/0.102185/0/0/0/0/0.169114。Val P/R/mAP50/mAP50-95=0.938040/0.967910/0.982007/0.848222，val box/classification/FI/total=0.113262/0.155490/0.054486/0.285098，FI_MAE=0.297119。Stage 1 FI 与 eye/mouth 权重仍为 0。
- 分类别。Awake P/R/AP50/mAP50-95=0.917824/0.980222/0.978959/0.848657，GT/detections=809/18,478，drowsy=0.958256/0.955597/0.985055/0.847787，GT/detections=1081/27,009。混淆矩阵计数 awake=771/28/10、drowsy=55/1001/25、background=38/49/0。
- 同轮比较。MNASNet ep40 mAP50-95=0.848222，在 11 组中排第 4，低于 S2 0.007599、RepViT 0.001243、S1 0.000187。较 ep39 增加 0.000781，运行峰值仍为 0.849506@ep35。阶段性比较不替代完赛排序。
- 阶段边界与图件。CSV 明确显示 ep40 仍为 detection_warmup 40/40，尚无 ep41 证据。结果图标题/坐标完整，峰值标在 ep35，FI_MAE 验证图例仍误标 training，混淆矩阵无裁切。没有停止、重启或修改训练，没有启动其他 GPU 任务。已更新 AGENTS 动态状态、Matrix 1、本人日报和周报。下一检查点是观察 ep41 CSV 是否切至 fi_region_warmup。
---

## Loop handoff 2026-12-31 / Matrix 1 Close-Out & Stage 2 Bug Fix

- **训练现场与核验**：`ShuffleNetV2-x2.0`（`12-31 02:32`，100/100，`mAP50-95=0.8593@ep100`、`FI_MAE=0.0653@ep96`）与 **`MNASNet-1.3`**（`12-31 12:26`，100/100，`mAP50-95=0.8597@ep100`、`FI_MAE=0.0650@ep98`，`last.pt=ep100`、`best.pt=ep98`）均已完整收官；当前 WSL 无活跃 `train.py` 进程。
- **Stage 2 空梯度崩溃修复**：定位此前 `MNASNet-1.3` ep41 崩溃根因为冻结骨干阶段（`fi_region_warmup`）遇到零有效 FI 标签且零有效关键点的 batch 时，`losses["total"]` 无 `grad_fn`。已在 `engine/trainer.py` 的 `.backward()` 前加入 `if not losses["total"].requires_grad: skipped_updates += 1` 防护（兼顾 AMP scaler 与普通路径）。
- **移除 `YOLO26n` 骨干对照（矩阵一 12/12 正式收口）**：按用户决议于跨年前完成矩阵一收口，已删除 `models/hifunet/backbone/yolo26n.py`、`configs/hifunet_detection_fi_yolo26n_staged.yaml` 及对应缓存字节码，移除 `models/hifunet/backbone/__init__.py` 注册项与 `scripts/run_matrix1_remaining.sh` 队列项，并同步清理 `AGENTS.md`、`LOOP.md`、`docs/EXPERIMENT_MATRIX.md`、`week2/日报.md`、`week2/周报.md` 中的待办引用。（保留 `RoboflowDDD-YOLO26n-*` 数据集目录名及 `week1` 历史 Grad-CAM 配图。）
- **复盘写入与素材打包**：详版复盘已按日报风格直接写入 `docs/reports/week2/日报.md` 的 Day10 章节，全部图表、源数据 JSON 与可复现脚本打包在 `docs/reports/week2/assets/matrix1_final/`。
- **下一检查点**：矩阵一 12 组主对照已全部完成（`MobileNetV4†` 待溯源确认），**正式转入矩阵二减法消融（`U0 / A0 / A2`、`CA-only / SimAM-only`、`fixed vs uncertainty`）与 `MobileOne-S1` 底座的 `HiFUNet-Tiny-v2` 研发**。

---

## Loop handoff 2026-12-31 / Matrix 2 U0 remote launch check

- **接续位置**：矩阵一已收口；矩阵二第一项按结构消融表选择 `U0`，配置为 `configs/ablation_u0_mobileone_s2_noskip.yaml`，输出目录为 `../../.data/runs/fatigue_ablation_u0_mobileone_s2_noskip_100ep/hifunet_detection_fi`。
- **本地门禁**：在 `DDD` 环境以 CPU 执行 `python test.py --device cpu --config configs/ablation_u0_mobileone_s2_noskip.yaml` 通过，输入 `1×3×640×640`，四级特征 stride 为 4/8/16/32，训练参数 `6,109,769`、重参数化后参数 `6,033,289`，skip gate 已关闭。随机匹配器与原实现的 100 组 × 10 个 IoU 阈值逐项一致，`compileall` 通过。
- **远程阻塞**：`i-2.gpushare.com` DNS 解析至 `140.210.209.209`。本机于 2026-12-31 17:03 CST 测试 SSH 端口 `43999` 和旧端口 `42978` 均 TCP 超时。无法读取远程 Git 状态、GPU/训练进程、数据路径或 U0 输出目录；因此没有发起远程 shell，也没有启动 U0。远程是否已有任务仍未知，不能把它记为“无任务”。
- **下一动作**：远程 SSH 恢复后，先只读核验远程工作树、活动训练进程、数据可读性与 U0 目录中的 `last.pt`/`results.csv`；确认无冲突后再按上述 YAML 以前台方式启动或由程序断点续训。不得以本地测试结果替代训练结果。
