# HiFUNet 实验与端侧验证矩阵

> 全局基准：**640×640 输入 · 固定 `train/val(1890)/test` 划分 · `configs/*.yaml` 驱动**。  
> 项目工作总纲与环境约束见 [AGENTS.md](../AGENTS.md)；配置字段字典见 [configs/.config.example](../configs/.config.example)。

```mermaid
flowchart LR
    M1["矩阵1: 主对比实验 (7+1 模型)"] --> M3A["矩阵3A: 重参数化 / 剪枝 / PTQ-QAT"]
    M2["矩阵2: 内部消融 (A0-A4, S1-S3)"] --> M3A
    M3A --> M3B["矩阵3B: ONNX 导出 · 算子审计 · 引擎编译"]
    M3B --> M4A["矩阵4A: 端侧同集精度 & 性能实测"]
    M4A --> M4B["矩阵4B: Profiler 优化 · 多种子复现 · 交付"]
```

---

## 1. 主对比实验（固定 4-Stage 课程学习）

- **目标**：横向对比多类 Backbone 与自研双档（`HiFUNet-Tiny` 轻量化、`HiFUNet-Full` 高精度），验证左上方帕累托前沿。

| 组别 | 配置文件 (`configs/`) | Params (训练/部署) | mAP50-95 | FI_MAE | 状态 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| MobileNetV4 | `hifunet_detection_fi_mobilenetv4_staged.yaml` | 1.319M / 1.319M | 0.7919 | 0.0788 | ✅ |
| YOLO26n *(超轻量检测骨干对照)* | `hifunet_detection_fi_yolo26n_staged.yaml` | 1.564M / 1.564M | — | — | ⬜ |
| MobileNetV3-Large *(经典 CNN 对照)* | `hifunet_detection_fi_mobilenetv3_large_staged.yaml` | 3.207M / 3.207M | — | — | ⬜ |
| PVTv2-B0 *(纯 ViT 金字塔对照)* | `hifunet_detection_fi_pvtv2_b0_staged.yaml` | 3.604M / 3.604M | — | — | ⬜ |
| ShuffleNetV2-x2.0 *(经典 CNN 对照)* | `hifunet_detection_fi_shufflenetv2_x2_0_staged.yaml` | 3.615M / 3.615M | — | — | ⬜ |
| MobileOne-S1 *(断层补充)* | `hifunet_detection_fi_mobileone_s1_staged.yaml` | 3.839M / 3.779M | — | — | ⬜ |
| **HiFUNet-Tiny (Ours)** | **`hifunet_tiny_staged.yaml`** | **4.564M / 4.511M** | — | — | 🔄 WSL 训练中，已记录 ep 43 |
| EMOv2-5M | `hifunet_detection_fi_emov2_5m_staged.yaml` | 5.035M / 5.035M | 0.7643 | 0.0689 | ✅ |
| MNASNet-1.3 *(NAS CNN 对照)* | `hifunet_detection_fi_mnasnet1_3_staged.yaml` | 5.259M / 5.259M | — | — | ⬜ |
| EfficientFormerV2-S1 | `hifunet_detection_fi_efficientformerv2_s1_staged.yaml` | 5.947M / 5.947M | 0.8373 (91 ep) | 0.0681 | ✅ |
| MobileOne-S2 *(基线)* | `hifunet_detection_fi_mobileone_s2_staged.yaml` | 6.192M / 6.116M | 0.8657 | 0.0607 | ✅ |
| **HiFUNet-Full (Ours)** | **`hifunet_full_staged.yaml`** | **6.254M / 6.177M** | **0.8325** | **0.0629** | ✅ |
| RepViT-M1.1 | `hifunet_detection_fi_repvit_m1_1_staged.yaml` | 7.998M / 7.998M | 0.8619 | 0.0619 | ✅ |

---

## 2. 内部消融实验（基于 `MobileOne-S2`）

- **目标**：`A0–A4` 单变量叠加验证结构增益（`A4=Full`, `Tiny` 减重 26.3%）；`S1–S3` 单变量剥离验证 4-Stage 与多任务监督。

### 2A. 结构模块消融
| 编号 | 配置文件 (`configs/`) | Params (训练/部署) | 单变量改动 | 预期对比 | 状态 |
| :--- | :--- | :---: | :--- | :--- | :---: |
| **U0** | `ablation_u0_mobileone_s2_noskip.yaml` | 6.110M / 6.033M | `use_skip_connections: false` | 无 U-Net 跳接下界 (`A0 > U0`) | ⬜ |
| **A0** | `ablation_a0_mobileone_s2_nogate.yaml` | 6.188M / 6.112M | `skip_attention: false` | 普通 U-Net 无门控 (`A1 > A0`) | ⬜ |
| **A1** | `hifunet_detection_fi_mobileone_s2_staged.yaml` | 6.192M / 6.116M | `+ SkipAttentionGate (P2, P3)` | `A1 > A0` | ✅ |
| **A2** | `ablation_a2_mobileone_s2_dysample.yaml` | 6.205M / 6.128M | `+ DySample+ (P2–P4)` | `A2 ≥ A1` | ⬜ |
| **A3** | `ablation_a3_mobileone_s2_dysample_ca.yaml` | 6.208M / 6.131M | `+ CA (P2, P3) + SimAM (P2)` | `A3 ≥ A2` | ⬜ |
| **A4 (`Full`)** | `hifunet_full_staged.yaml` *(同 `ablation_a4`)* | 6.254M / 6.177M | `+ BiFPN + FI_CA + Uncertainty` | `A4 ≥ A3` | ✅ Full 已完成 |
| **`Tiny`** | `hifunet_tiny_staged.yaml` | 4.564M / 4.511M | `Full + stage_depths: [2, 8, 6, 1]` | 轻量化最佳性价比 | 🔄 WSL 训练中，已记录 ep 43 |

### 2B. 训练策略与监督消融
| 编号 | 配置文件 (`configs/`) | Params | 单变量改动 | 预期对比 | 状态 |
| :--- | :--- | :---: | :--- | :--- | :---: |
| **S1** | `ablation_s1_mobileone_s2_single_stage.yaml` | 6.192M | 去掉 `stages`，100 ep 联合训练 | `A1 > S1` | ⬜ |
| **S2** | `ablation_s2_mobileone_s2_no_region_att.yaml` | 6.188M | `use_region_attention: false` | `A1 FI_MAE < S2` | ⬜ |
| **S3** | `ablation_s3_mobileone_s2_det_only.yaml` | 6.112M | `with_fi: false`, `loss: detection` | `\|A1 - S3\| mAP ≤ 0.02` | ⬜ |

---

## 3. 压缩量化与编译转换矩阵

### 3A. 模型重参数化、剪枝与量化流水线
> 对入围模型先执行结构融合，再按 **先 PTQ、超阈再 QAT** 执行，量化校准集仅从 `train` 抽样。

| 阶段编号 | 操作内容 | 关键输入 / 配置 | 通过判据 (Gate) | 产物与记录 | 状态 |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **C1** | `backbone.reparameterize()` 结构融合 | `best.pt` 权重 | `PyTorch` 融合前后输出误差 `< 1e-3` | 融合后 `FP32` 权重 | ⬜ |
| **C2** | 敏感度分析 + 可选剪枝恢复 | `Netron` 拓扑 + `BN Scale`/`L1` | 若再压缩，`KD`/微调后 `ΔmAP ≤ 0.005` | 敏感层白名单 / Params / FLOPs | ⬜ |
| **C3** | 训练后量化 `PTQ` | `train` 校准集，先 `FP16` 后 `INT8` | 优先过 `FP16`；`INT8 ΔmAP ≤ 0.010` | `PTQ` 量化引擎 + 校准日志 | ⬜ |
| **C4** | 量化感知训练 `QAT` *(按需触发)* | 仅当 `INT8 PTQ ΔmAP > 0.010` 启动 | 微调后 `val` 达标，最终跑 `test` 集终测 | `QAT` 权重 + `test` 集终评 | ⬜ |

### 3B. ONNX 导出、算子审计与平台编译转换
> 固定静态输入 **`1×3×640×640`**；若 Parser 报错（重点排查 `DySample` 的 `GridSample` / `PixelShuffle`），二选一处理：**编写自定义算子插件** 或 **YAML 回退 `upsample_type: bilinear` 重训**。

| 入围模型 | 静态 ONNX 一致性 (`max diff`) | 算子审计 (`GridSample` 等) | 目标编译工具与精度 (`TRT` / `RKNN` / `ATC` / `Pulsar2`) | 产物路径 | 状态 |
| :--- | :---: | :---: | :--- | :--- | :---: |
| MobileNetV4 | `—` | ⬜ | `TensorRT (FP16)` / `RKNN (FP16/INT8)` | — | ⬜ |
| MobileOne-S1 | `—` | ⬜ | `TensorRT (FP16)` / `RKNN (FP16/INT8)` | — | ⬜ |
| EfficientFormerV2-S1 | `—` | ⬜ | `TensorRT (FP16)` / `RKNN (FP16/INT8)` | — | ⬜ |
| MobileOne-S2 | `—` | ⬜ | `TensorRT (FP16)` / `RKNN (FP16/INT8)` | — | ⬜ |
| RepViT-M1.1 | `—` | ⬜ | `TensorRT (FP16)` / `RKNN (FP16/INT8)` | — | ⬜ |
| **HiFUNet-Tiny (Ours)** | `—` | ⬜ *(重点测 DySample)* | `TensorRT (FP16)` / `RKNN (FP16/INT8)` | — | ⬜ |
| **HiFUNet-Full (Ours)** | `—` | ⬜ *(重点测 DySample)* | `TensorRT (FP16)` / `RKNN (FP16/INT8)` | — | ⬜ |

---

## 4. 端侧验证、运行时优化与交付矩阵

### 4A. 端侧同验证集精度与真机性能实测
> **严格执行先精度、后速度**：所有引擎先在 `val`（1890 张）核对与原模型精度一致，再测无优化基线速度与优化后最终延迟。

| 模型 | 硬件 / 精度 | Edge mAP50-95 (`ΔmAP`) | Edge FI_MAE | drowsy R | Forward (ms) | E2E (ms) | E2E FPS | Mem / 功耗 | 状态 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| MobileNetV4 | — | — | — | — | — | — | — | — | ⬜ |
| MobileOne-S1 | — | — | — | — | — | — | — | — | ⬜ |
| EfficientFormerV2-S1 | — | — | — | — | — | — | — | — | ⬜ |
| MobileOne-S2 | — | — | — | — | — | — | — | — | ⬜ |
| RepViT-M1.1 | — | — | — | — | — | — | — | — | ⬜ |
| **HiFUNet-Tiny (Ours)** | — | — | — | — | — | — | — | — | ⬜ |
| **HiFUNet-Full (Ours)** | — | — | — | — | — | — | — | — | ⬜ |

### 4B. 端侧优化、多种子复现与最终交付清单
| 步骤 | 执行动作 | 目标对象 | 验收输出 | 状态 |
| :--- | :--- | :--- | :--- | :---: |
| **E1** | 端到端最简基线跑通 | `HiFUNet-Tiny` / `Full` 引擎 | Pre → Engine → NMS → FI Head 全链路输出正确 | ⬜ |
| **E2** | Profiler 耗时瓶颈拆解 | `E1` 基线 | 给出 Pre / Forward / NMS / FI / 拷贝 耗时占比与硬件占用 | ⬜ |
| **E3** | 运行时优化 | 针对 `E2` 瓶颈项 | 预处理零拷贝 + 后处理/算子融合 + 并发流调优；`ΔmAP` 无恶化 | ⬜ |
| **R1** | 多种子统计复现 *(投稿要求)* | `A1 (S2)`, `Tiny`, `Full` | 补跑 `seed = 3407, 2026`（凑齐 `n = 3`），输出 `Mean ± SD` | ⬜ |
| **R2** | 定性图与最终交付包 | 暗光/侧脸/眼镜/小人脸样本 | 预测框 + 眼/口热图 + Grad-CAM；交付引擎、配置、环境与报告 | ⬜ |

---

## 5. 执行速查

```bash
# 在仓库根目录执行
conda activate DDD

# 0. 结构与参数自检
python test.py --config configs/hifunet_tiny_staged.yaml
python test.py --config configs/hifunet_full_staged.yaml

# 1. 矩阵一：主对比实验（全部 12 组，实时状态与 AGENTS.md 同步）
python train.py --config configs/hifunet_detection_fi_mobilenetv4_staged.yaml          # ✅ mAP50-95=0.7919 | FI_MAE=0.0788
python train.py --config configs/hifunet_detection_fi_emov2_5m_staged.yaml             # ✅ mAP50-95=0.7643 | FI_MAE=0.0689
python train.py --config configs/hifunet_detection_fi_efficientformerv2_s1_staged.yaml # ✅ mAP50-95=0.8373 | FI_MAE=0.0681 (91 ep)
python train.py --config configs/hifunet_detection_fi_repvit_m1_1_staged.yaml          # ✅ mAP50-95=0.8619 | FI_MAE=0.0619
python train.py --config configs/hifunet_detection_fi_mobileone_s2_staged.yaml         # ✅ mAP50-95=0.8657 | FI_MAE=0.0607
python train.py --config configs/hifunet_full_staged.yaml                            # ✅ mAP50-95=0.8325 | FI_MAE=0.0629
python train.py --config configs/hifunet_tiny_staged.yaml                            # 🔄 当前前台续训中（已过 ep 41，正跑 ep 42-100）
python train.py --config configs/hifunet_detection_fi_mobileone_s1_staged.yaml         # ⏳ 前台队列下一项（Tiny 结束后自动启动）
python train.py --config configs/hifunet_detection_fi_mobilenetv3_large_staged.yaml    # ⬜ 3.207M (经典轻量 CNN)
python train.py --config configs/hifunet_detection_fi_pvtv2_b0_staged.yaml             # ⬜ 3.604M (纯 ViT 金字塔)
python train.py --config configs/hifunet_detection_fi_shufflenetv2_x2_0_staged.yaml    # ⬜ 3.615M (Channel Split CNN)
python train.py --config configs/hifunet_detection_fi_mnasnet1_3_staged.yaml           # ⬜ 5.259M (平台感知 NAS CNN)
python train.py --config configs/hifunet_detection_fi_yolo26n_staged.yaml              # ⬜ 1.564M (YOLO26n 骨干对照)

# 2. 矩阵二：内部消融实验（2A 结构消融 + 2B 训练与监督消融）
python train.py --config configs/ablation_a2_mobileone_s2_dysample.yaml              # ⬜ 单变量验证 DySample+ (fixed 权重)
python train.py --config configs/ablation_a3_mobileone_s2_dysample_ca.yaml           # ⬜ + CA (P2, P3) + SimAM (P2)
python train.py --config configs/ablation_a4_mobileone_s2_bifpn_uncertainty.yaml     # ⬜ + 双向 BiFPN + FI_CA + Uncertainty
python train.py --config configs/ablation_u0_mobileone_s2_noskip.yaml           # ⬜ use_skip_connections: false 证明 U-Net 跳接本身有效
python train.py --config configs/ablation_a0_mobileone_s2_nogate.yaml           # ⬜ skip_attention: false 证明语义门控有效
python train.py --config configs/ablation_s1_mobileone_s2_single_stage.yaml          # ⬜ 100 ep 单阶段对照 4-Stage
python train.py --config configs/ablation_s2_mobileone_s2_no_region_att.yaml         # ⬜ 关闭眼/口热图监督
python train.py --config configs/ablation_s3_mobileone_s2_det_only.yaml              # ⬜ 纯检测任务对照

# 3. 独立评测（矩阵一/二训练收口后；矩阵三/四命令依具体目标端侧板卡 TRT/RKNN/ATC/Pulsar2 确定）
python evaluate.py --config configs/hifunet_full_staged.yaml
```

| 配置开关组 | 核心键名 |
| :--- | :--- |
| **Backbone** | `model.backbone.name` / `stage_depths` / `widths` |
| **Upsample & Fusion** | `model.upsample_type` (`bilinear`\|`dysample`) / `upsample_levels` / `fusion_mode` (`concat`\|`weighted`) / `bidirectional_fusion` |
| **Attention** | `model.skip_attention` / `skip_attention_levels` / `coordinate_attention_levels` / `eca_levels` / `simam_levels` |
| **FI & Loss** | `model.with_fi` / `use_region_attention` / `fi_coordinate_attention` / `loss.weighting_mode` (`fixed`\|`uncertainty`) |
