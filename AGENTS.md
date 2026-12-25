# AGENTS.md — HiFUNet 疲劳驾驶检测实验项目中枢指南

本文件是进入本仓库的 AI Agent 的**工作总纲与认知中枢**。任何新建实验、模型改造、训练重启、端侧编译或报告整理，均以本指南串联全仓源码、实验矩阵、规范文档与文献依据，确保实验**连续、可复现、配置可逆、端侧友好**。

---

## 1. 核心心智模型（Mental Model）

```mermaid
flowchart TB
    IMG["640×640 输入图像"] --> BB["Backbone (C2–C5, stride 4/8/16/32)<br/>MobileNetV4 / EMOv2 / EffFormerV2 / RepViT / MobileOne"]
    BB --> HMFD["HMFD 解码器 (P2–P5)<br/>SkipAttentionGate + 可选 DySample / CA / ECA / SimAM / BiFPN"]
    HMFD --> DET["Anchor-Free Shared Detection Head (P2–P5)<br/>face box + awake / drowsy cls"]
    HMFD -->|"P2 + Predicted / GT Face RoI (14×14)"| FI["FatigueIndexHead<br/>Eye / Mouth Region Attention + 可选 CA → 连续 FI 分数"]
```

1. **为什么这样设计**：小人脸与眼口闭合状态高度依赖高分辨率浅层特征（`stride=4` 的 `P2`），因此采用 **U 形高分辨率解码器（HMFD）** 把深层语义逐级回传至 `P2`，同时用身份初始化（`2*sigmoid(0)=1`）的 `SkipAttentionGate` 抑制背景杂波。
2. **双核心实验路线**：
   - **路线 A（已验证基线）**：`MobileOne-S2` 作为最优骨干基准（`A1`），验证重参数化 CNN + 4-Stage 课程学习的优势。
   - **路线 B（自研双档定型）**：围绕 `MobileOne-S2` 深层 `stage3` 参数冗余（占全网 64%+），裁剪与增强出 **`HiFUNet-Tiny`**（`4.564M` 训练 / `4.511M` 部署，减重 26.3%）与 **`HiFUNet-Full`**（`6.254M` 训练 / `6.177M` 部署），通过 `DySample+`、`CoordinateAttention`、`SimAM`、轻量 `BiFPN` 与 `Uncertainty` 多任务权重实现**更轻、更准**，再经消融矩阵逐项证伪或保留。
3. **三条不可违背的工程铁律**：
   - **配置驱动一切**：任何骨干替换、模块开关、消融对照必须通过 `configs/*.yaml` 驱动，**严禁改动核心训练主线、破坏既有 YAML 默认行为或修改 `results.csv` 列结构**。
   - **先精度、再压缩、后编译与测速**：端侧性能绝不能用参数量拍脑袋估算；必须严格按 [MANUSCRIPT.md](../../docs/MANUSCRIPT.md) 走通 `reparameterize()` → `PTQ/QAT` → 静态 ONNX → 算子审计 → 目标引擎 → 同集实测。
   - **事实与数据严守溯源**：所有汇报的指标、参数量、延迟均须直接读自实跑日志、`results.csv`、`per_class_metrics.csv` 或实测脚本输出，绝不凭记忆推算或补全。

---

## 2. 项目文档与资产中枢（必读索引）

### 2.1 本仓库核心文件
| 模块 | 路径 | 职责说明 |
| :--- | :--- | :--- |
| **实验执行矩阵** | [docs/EXPERIMENT_MATRIX.md](docs/EXPERIMENT_MATRIX.md) | **第一行动清单**：矩阵 1 主对比、矩阵 2 消融（`A0–A4`, `S1–S3`）、矩阵 3 压缩编译、矩阵 4 端侧实测与多种子定稿 |
| **仓库说明与配置表** | [README.md](README.md) · [configs/.config.example](configs/.config.example) | 全量 YAML 参数字段字典、产物清单与运行说明 |
| **训练 / 评估 / 自检入口** | [train.py](train.py) · [evaluate.py](evaluate.py) · [test.py](test.py) | 4-Stage 冻结/解冻、断点续训（`last.pt`）、独立评测与前向张量/重参数化自检 |
| **Backbone 注册表** | [models/hifunet/backbone/\_\_init\_\_.py](models/hifunet/backbone/__init__.py) | `mobilenetv4`, `emov2_5m`, `efficientformerv2_s1`, `repvit_m1_1`, `mobileone` (`s0/s1/s2`) |
| **Configurable MobileOne** | [models/hifunet/backbone/mobileone.py](models/hifunet/backbone/mobileone.py) | 支持 `stage_depths` / `widths` 定制、前缀严格权重加载及推理态 `reparameterize()` |
| **HMFD 解码器** | [models/hifunet/necks/hmfd.py](models/hifunet/necks/hmfd.py) | `SkipAttentionGate`、`DySample`、`CoordinateAttention`、`ECABlock`、`SimAM`、`FastNormalizedFusion` |
| **检测与疲劳头 / 损失** | [models/hifunet/heads/](models/hifunet/heads/) · [losses/multitask.py](losses/multitask.py) | 共享检测头、RoI 眼口注意力回归头、`fixed` / `uncertainty`（Kendall clamped `log_vars`）多任务损失 |
| **训练/绘图/引擎** | [engine/trainer.py](engine/trainer.py) · [engine/evaluator.py](engine/evaluator.py) · [engine/plots.py](engine/plots.py) | 分阶段优化、COCO 风格 `mAP50-95`、带阶段底色标注的 `results.png` 与 `confusion_matrix.png` |
| **数据集标定** | [calibrate/build_dataset.py](calibrate/build_dataset.py) | 从 YOLO 标签 + MediaPipe 478 关键点构建 `RoboflowDDD-YOLO26n-fatigue-aux` 辅助标注 |

### 2.2 工作区联动文档（相对仓库根目录）
- **端侧开发与部署规范**：[../../docs/MANUSCRIPT.md](../../docs/MANUSCRIPT.md)（阶段一训练/剪枝/量化 → 阶段二导出/算子审计/编译 → 阶段三真机验证/Profiler 优化/交付）。
- **总体研究路线与基线**：[../../.paper/plan/PLAN.md](../../.paper/plan/PLAN.md) 与 [../../docs/MODEL_ZOO.md](../../docs/MODEL_ZOO.md)。
- **周报与日报演进记录**：
  - [../../.report/week1/周报.md](../../.report/week1/周报.md) · [../../.report/week1/日报.md](../../.report/week1/日报.md)（阶段一 4-Stage 课程学习建立、前 5 组 Backbone 帕累托分析）。
  - [../../.report/week2/日报.md](../../.report/week2/日报.md)（`MobileOne-S2` 参数逐层拆解、`HiFUNet-Tiny` / `HiFUNet-Full` 设计依据与改造细节）。
- **文献笔记知识库（[../../.paper/](../../.paper/)）**：所有结构改进均有对应精读笔记支撑：
  - 骨干裁剪与重参数化：`Proper_Reuse_of_Image_Classification_Features_for_Object_Detection_Literature_Analysis.md`
  - 动态点采样上采样：`DySample_Learning_to_Upsample_by_Learning_to_Sample_Literature_Analysis.md`
  - 轴向空间注意力 & 零参注意力：`Coordinate_Attention_for_Efficient_Mobile_Network_Design_Literature_Analysis.md`、`SimAM_Parameter-Free_Attention_Module_Literature_Analysis.md`、`ECA-Net_..._Literature_Analysis.md`
  - 跨尺度门控与双向融合：`Attention_U-Net_..._Literature_Analysis.md`、`EfficientDet_..._Literature_Analysis.md`
  - 多任务自适应加权：`Multi-Task_Learning_Using_Uncertainty_to_Weigh_Losses_Literature_Analysis.md`
- **数据与运行目录**：
  - 辅助数据集：`../../.data/RoboflowDDD-YOLO26n-fatigue-aux`（`train: 6629`, `val: 1890`）
  - 历史与当前训练输出：`../../.data/runs/fatigue_hifunet_*_staged_100ep/hifunet_detection_fi/`

---

## 3. 运行环境与避坑指南（Critical Gotchas）

1. **真实 Python 环境（Windows 下勿用默认 python）**：
   - Windows 宿主的 `python` 是无效应用别名；真实 PyTorch 2.5.1 + CUDA（RTX 4060 Laptop 8 GB）位于 **WSL2 `DDD` 环境**：
     ```bash
     cd /mnt/e/workspace/MicroZoo/.myrepo/fatigue_detection
     /home/milo-ally/anaconda3/envs/DDD/bin/python test.py --config configs/hifunet_tiny_staged.yaml
     ```
2. **显存与 `channels_last` 内存格式约束**：
   - 训练默认启用 `amp: true (bfloat16)` + `channels_last: true` + `batch_size: 6`。
   - 编写或修改空间模块时**禁止对特征直接调用 `.view()`**，统一使用 **`.reshape()`**（必要时配合 `.contiguous()`），避免 `channels_last` 非连续步幅报错。
3. **WSL 9P 首次启动 I/O 现象（切勿误杀）**：
   - 每次从零启动（非断点恢复）时，Epoch 1 之前会执行 `save_label_distribution()` 跨 WSL `/mnt/e/` 扫描 `train/val/test` 共约 1 万个 `.txt` 标签并绘制 `labels.jpg` / `box_distribution.png`。该阶段在 `ps aux` 中可能持续 **1–2 分钟 `Dl+`（`p9_client_rpc`）且显存暂未拉满**，属于正常 I/O，**不要中断进程**。
4. **4-Stage 课程学习与断点续训**：
   - `stages` 典型划分：`detection_warmup (1–40)` → `fi_region_warmup (41–50)` → `local_adaptation (51–80)` → `joint_finetune (81–100)`；早停仅从 `start_epoch: 81` 启用，且保留 `detection_noninferiority_drop: 0.02`。
   - `checkpoint.resume_from` 与 `output_dir` 一致即可实现原生断点续训；若中途中断，**无需从零重启**，直接重新运行同一 `train.py --config ...` 命令即可续接 `last.pt`（含 `optimizer`、`scheduler`、`criterion` 与 `results.csv`）。
5. **重参数化与多任务参数注意事项**：
   - 当 `loss.weighting_mode: uncertainty` 时，损失函数持有 3 个可学习参数 `log_vars`（限幅 `[-4, 4]`），训练期已接入优化器与 checkpoint 保存；**推理导出阶段零额外开销**。
   - 对 `MobileOne` 家族导出 ONNX 或统计部署参数量前，务必先在 `eval()` 模式下调用 `model.backbone.reparameterize()`，并校验融合前后 `P2–P5` 最大绝对误差。

---

## 4. AI 代理持续推进实验的标准作业闭环（SOP）

每次接手项目推进实验时，按以下 5 步闭环执行：

1. **对齐状态**：先读取 [docs/EXPERIMENT_MATRIX.md](docs/EXPERIMENT_MATRIX.md) 与 `../../.data/runs/` 核对已完成项（`✅`）、运行中项（`🔄`）与下一步最高优先级待跑项（`⬜`）。
2. **改前自检**：修改或新建 `configs/*.yaml` 后，必先运行 `/home/milo-ally/anaconda3/envs/DDD/bin/python test.py --config configs/<cfg>.yaml`，确认 `backbone`、输入输出张量、`deploy parameters`、注意力开关及 `pretrained` 加载率（`min_loaded_fraction: 1.0`）全部符合预期。
3. **启动与确认**：单卡 8 GB 显存每次只允许运行一个训练进程；多任务排期使用串行脚本（如 `cmd1 && cmd2`）。启动后等待 `labels.jpg` 生成完毕，通过 `nvidia-smi` 与终端输出确认进入 `Epoch */100` 且无 `NaN` / `OOM`。
4. **实验归档与更新矩阵**：训练或 `evaluate.py` 完成后，从 `results.csv` 提取最佳轮次的 `metrics/mAP50-95`、`val/fi_mae`、`per_class_metrics.csv` 以及 `best.pt` 信息，及时更新 [docs/EXPERIMENT_MATRIX.md](docs/EXPERIMENT_MATRIX.md)（标记 `✅`）并补充到对应周/日报 `../../.report/`。
5. **迈向端侧与交付**：当主对比与消融收敛定稿后，严格按 [docs/EXPERIMENT_MATRIX.md](docs/EXPERIMENT_MATRIX.md) 矩阵 3（`reparameterize()` → `PTQ/QAT` → `1×3×640×640` ONNX → 算子审计）与矩阵 4（真机同集验证 → Profiler 优化 → 多种子复现 `seed=42/3407/2026`）推进并推送仓库。
