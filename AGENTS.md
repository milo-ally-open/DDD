# AGENTS.md — HiFUNet 疲劳驾驶检测实验项目中枢指南

本文件是进入本仓库的 AI Agent 的**工作总纲与认知中枢**。所有实验设计、模型改造、配置切换、训练评估、压缩编译与端侧验证均围绕仓库内部资产展开，确保任何代理进入仓库后都能**独立、连续、可复现**地推进实验。

---

## 1. 核心心智模型（Mental Model）

```mermaid
flowchart TB
    IMG["640×640 输入图像"] --> BB["Backbone (C2–C5, stride 4/8/16/32)<br/>MobileNetV4 / EMOv2 / EffFormerV2 / RepViT / MobileOne"]
    BB --> HMFD["HMFD 解码器 (P2–P5)<br/>SkipAttentionGate + 可选 DySample / CA / ECA / SimAM / BiFPN"]
    HMFD --> DET["Anchor-Free Shared Detection Head (P2–P5)<br/>face box + awake / drowsy cls"]
    HMFD -->|"P2 + Predicted / GT Face RoI (14×14)"| FI["FatigueIndexHead<br/>Eye / Mouth Region Attention + 可选 CA → 连续 FI 分数"]
```

1. **为什么采用 U 形多尺度架构**：小人脸定位与眼口开合状态高度依赖高分辨率浅层特征（`stride=4` 的 `P2`）。网络通过 **HMFD** 将深层语义特征（`C5–C3`）自顶向下融合至 `P2`，并默认在 `P2/P3` 上启用身份初始化（`2*sigmoid(0)=1`）的 `SkipAttentionGate` 抑制背景杂波。
2. **双核心实验路线**：
   - **路线 A（多 Backbone 对比基准）**：以 `MobileOne-S2` 为代表基准（消融 `A1`），在固定 **640×640 输入 + 4-Stage 课程学习** 下对比轻量级视觉主干的精度-参数前沿。
   - **路线 B（自研双档定型与结构消融）**：针对 `MobileOne-S2` 深层 `stage3` 参数冗余（占全网 64%+），裁剪与增强出 **`HiFUNet-Tiny`**（`4.564M` 训练 / `4.511M` 部署，裁剪 `stage_depths: [2, 8, 6, 1]` 并保持前缀权重 100% 匹配）与 **`HiFUNet-Full`**（`6.254M` 训练 / `6.177M` 部署，保留完整 `[2, 8, 10, 1]`），可选集成 `DySample+`、`CoordinateAttention`、`SimAM`、轻量 `BiFPN` 与 `Uncertainty` 多任务权重，并通过消融矩阵 `A0–A4` / `S1–S3` 逐项验证净收益。
3. **三条不可违背的工程铁律**：
   - **配置驱动一切**：所有模型、模块开关与消融变体均通过 `configs/*.yaml` 驱动；**严禁改动训练主线数值逻辑、破坏既有 YAML 默认行为或改变 `results.csv` 列格式**。
   - **先精度、再压缩、后编译与测速**：禁止拿参数量替代真机耗时；必须严格按 [docs/EXPERIMENT_MATRIX.md](docs/EXPERIMENT_MATRIX.md) 矩阵 3–4 走通重参数化融合、`PTQ/QAT` 量化、静态 ONNX 算子审计、目标平台引擎编译与同验证集实测。
   - **事实与数据严守溯源**：一切结论、指标与参数量只允许引用实际执行产物（`results.csv`、`per_class_metrics.csv`、`test.py`、`evaluate.py` 及真机测速日志），绝不估算或编造未实测数值。

---

## 2. 仓库内文档与代码地图（Self-Contained Hub）

### 2.1 文档与实验指南
| 资产 | 路径 | 角色与使用方式 |
| :--- | :--- | :--- |
| **实验执行总表** | [docs/EXPERIMENT_MATRIX.md](docs/EXPERIMENT_MATRIX.md) | **首要行动中枢**：涵盖矩阵 1（主对比）、矩阵 2（结构与策略消融）、矩阵 3（重参数化/剪枝/量化/ONNX/编译）、矩阵 4（端侧实测/优化/多种子）与速查指令 |
| **项目说明书** | [README.md](README.md) | 架构概览、数据集格式、`results.csv`/图表产物说明与完整配置字段字典 |
| **全量 YAML 模板** | [configs/.config.example](configs/.config.example) | 新建实验配置时的唯一权威模板，包含全部开关注释 |
| **架构示意图资产** | [docs/figures/](docs/figures/) | 各 Backbone 变体与 U 形架构 `drawio` / `svg` / `png` 图示 |

### 2.2 核心源码模块
| 模块 | 路径 | 职责说明 |
| :--- | :--- | :--- |
| **入口脚本** | [train.py](train.py) · [evaluate.py](evaluate.py) · [test.py](test.py) | 4-Stage 课程训练与断点续训、独立 split 评测、前向张量/重参数化/注意力配置自检 |
| **配置加载** | [config.py](config.py) | YAML 解析与基于项目根目录的路径解析 |
| **Backbone 注册表** | [models/hifunet/backbone/\_\_init\_\_.py](models/hifunet/backbone/__init__.py) | `mobilenetv4`, `emov2_5m`, `efficientformerv2_s1`, `repvit_m1_1`, `mobileone` (`s0/s1/s2`) |
| **可定制 MobileOne** | [models/hifunet/backbone/mobileone.py](models/hifunet/backbone/mobileone.py) | 支持 `stage_depths` / `widths` 裁剪、严格前缀权重加载及 `reparameterize()` 部署融合 |
| **HMFD 解码器** | [models/hifunet/necks/hmfd.py](models/hifunet/necks/hmfd.py) | `SkipAttentionGate`、`DySample`、`CoordinateAttention`、`ECABlock`、`SimAM`、`FastNormalizedFusion` |
| **模型组装与双头** | [models/hifunet/network.py](models/hifunet/network.py) · [models/hifunet/heads/](models/hifunet/heads/) | `HiFUNet` 总装、共享 anchor-free 检测头与 RoI 眼/口注意力 `FatigueIndexHead` |
| **损失函数** | [losses/detection.py](losses/detection.py) · [losses/multitask.py](losses/multitask.py) | 中心点分配检测损失、掩码连续 `FI` 回归、眼口热图监督及 `fixed` / `uncertainty` 加权 |
| **训练/评测/绘图引擎** | [engine/trainer.py](engine/trainer.py) · [engine/evaluator.py](engine/evaluator.py) · [engine/plots.py](engine/plots.py) | 分阶段冻结优化、COCO 风格 `mAP50-95`、阶段着色 `results.png` 与 `confusion_matrix.png` |
| **辅助数据集标定** | [calibrate/build_dataset.py](calibrate/build_dataset.py) | 基于 YOLO 标注与 MediaPipe 478 关键点生成几何辅助标注与 `FI` 配置 |

### 2.3 模型改造的理论依据（对应方法文献）
- **骨干尾部裁剪**：仅裁剪面向千类分类的深层 `stage3` 冗余块，完整保留 `stage0–stage2` 浅层边缘/眼口特征与官方预训练前缀映射（*MobileOne* + *Proper Reuse of Classification Features*）。
- **动态点采样上采样**：使用无自定义 CUDA kernel 的 `DySample+`（`1×1 conv + pixel_shuffle + grid_sample`）替代静态双线性插值，缓解小人脸与眼口特征对齐模糊（*DySample*）。
- **轻量注意力分工**：编码跳接沿用 `SkipAttentionGate`；解码端 `P2/P3` 可配轴向敏感的 `CoordinateAttention`，`P2` 可配零参数 `SimAM`；`FatigueIndexHead` 内可选 `CoordinateAttention` 适配眼（上）/嘴（下）空间布局（*Attention U-Net* / *Coordinate Attention* / *SimAM*）。
- **双向融合与多任务平衡**：通过 `bidirectional_fusion`（轻量 `BiFPN` 回传路径）与 `FastNormalizedFusion` 增强浅深层交互；通过限幅 `log_vars` 的同方差不确定性加权平衡检测与 `FI` 回归梯度尺度（*EfficientDet* / *Multi-Task Learning Using Uncertainty*）。

---

## 3. 工程约束与避坑指南（Critical Gotchas）

1. **内存格式与张量形状（`channels_last`）**：
   - 训练默认开启 `amp: true (bfloat16)` + `channels_last: true`。
   - 修改空间特征维度或采样逻辑时，**禁止直接调用 `.view()`**，统一使用 **`.reshape()`**（必要时配合 `.contiguous()`），防止非连续步幅报错。
2. **首次启动跨盘 I/O 现象**：
   - 从零启动（非断点续训）时，Epoch 1 前会执行 `save_label_distribution()` 扫描全量标签并生成 `labels.jpg` 与 `box_distribution.png`；若运行在虚拟化/跨盘文件系统下，该步可能持续 1–2 分钟且 GPU 暂未满载，**属正常初始化，切勿误判卡死并中断**。
3. **4-Stage 课程学习与原生断点续训**：
   - 标准 100 轮配置分四阶段：`detection_warmup (1–40)` → `fi_region_warmup (41–50)` → `local_adaptation (51–80)` → `joint_finetune (81–100)`；早停仅从 `start_epoch: 81` 启用并受 `detection_noninferiority_drop: 0.02` 约束。
   - 保持 `checkpoint.resume_from` 与 `checkpoint.output_dir` 一致即可自动从 `last.pt`（含 `model`、`optimizer`、`scheduler`、`criterion` 与 `results.csv`）续训。
4. **部署导出与推理态一致性**：
   - `loss.weighting_mode: uncertainty` 新增的 3 个 `log_vars` 仅存在于训练期损失模块，**推理阶段零额外开销**。
   - 导出 ONNX 或统计部署参数量前，务必在 `eval()` 模式下执行 `model.backbone.reparameterize()` 并校验融合前后输出误差；如 `DySample` 的 `GridSample` 在目标 NPU/TensorRT 编译器受限，按矩阵 3B 规范切换自定义插件或回退 `upsample_type: bilinear`。

---

## 4. AI 代理持续推进实验的标准作业闭环（SOP）

1. **核对实验矩阵**：打开 [docs/EXPERIMENT_MATRIX.md](docs/EXPERIMENT_MATRIX.md)，按 `✅`（已完成）/ `🔄`（进行中）/ `⬜`（待执行）确定当前最高优先级任务。
2. **配置先行与结构自检**：修改或复制 [configs/.config.example](configs/.config.example) 生成新 YAML 后，先在仓库根目录运行结构冒烟命令，核对张量尺度、部署参数量、Neck/Attention 开关及预训练加载状态：
   ```bash
   python test.py --config configs/<target_config>.yaml
   ```
3. **单卡串行执行与监控**：单卡 GPU（8 GB 级配置 `batch_size: 6`）同一时间只运行一个训练任务，多任务使用串行队列；启动后确认通过 `labels.jpg` 阶段并正常进入 `Epoch 1/100`，无 `NaN` 或 `OOM`。
4. **结果归档与矩阵更新**：训练或 `python evaluate.py --config ...` 完成后，直接从输出目录的 `results.csv` 与 `per_class_metrics.csv` 提取最佳轮次指标，回填更新 [docs/EXPERIMENT_MATRIX.md](docs/EXPERIMENT_MATRIX.md) 状态。
5. **端侧压缩、编译与交付推进**：主对比与消融收口后，依次按 [docs/EXPERIMENT_MATRIX.md](docs/EXPERIMENT_MATRIX.md) **矩阵 3**（`C1–C4` 重参数化/剪枝/`PTQ`→`QAT` + 静态 `1×3×640×640` ONNX + 算子审计 + 引擎编译）与 **矩阵 4**（同验证集精度一致性 → 端到端基线 → Profiler 优化 → 多种子 `n=3` 统计复现）完成实验闭环。
