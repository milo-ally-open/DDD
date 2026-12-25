# HiFUNet 实验矩阵执行指南

> 配合 [MANUSCRIPT.md](../../../docs/MANUSCRIPT.md) 端侧流程，全部实验固定 **640×640 输入、相同 train/val/test 划分、相同评估脚本**，全部由 `configs/*.yaml` 驱动。  
> 详细模型改造设计与文献依据见 [第二周日报](../../../.report/week2/日报.md)。

---

## 1. 主对比实验（固定 4-Stage 课程学习）

**设计逻辑**：固定相同的四阶段训练策略，横向对比不同 Backbone 与自研双档模型（**`HiFUNet-Tiny`** 轻量化档、**`HiFUNet-Full`** 全量高精度档）；补充 `MobileOne-S1`（`3.839M`）填补 `1.32M–5.95M` 帕累托断层；可选补一组单任务 `YOLO26n` 对照检测精度。  
**预期结果**：`MobileOne-S1` 填补中低参数段前沿；`HiFUNet-Tiny`（`4.564M`）在参数比 `MobileOne-S2`（`6.192M`）少 26.3% 的前提下，达到 `mAP50-95 ≥ 0.866` 且 `val/fi_mae ≤ 0.060`；`HiFUNet-Full`（`6.254M`）进一步冲击全系列最高精度，两款共同压在帕累托最左上角。

| 组别 | 配置文件 (`configs/`) | Params (训练/部署) | mAP50-95 | FI_MAE | 状态 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| MobileNetV4 | `hifunet_detection_fi_mobilenetv4_staged.yaml` | 1.319M / 1.319M | 0.7919 | 0.0788 | ✅ |
| EMOv2-5M | `hifunet_detection_fi_emov2_5m_staged.yaml` | 5.035M / 5.035M | 0.7643 | 0.0689 | ✅ |
| EfficientFormerV2-S1 | `hifunet_detection_fi_efficientformerv2_s1_staged.yaml` | 5.947M / 5.947M | 0.8373 (91 ep) | 0.0681 | ✅ |
| RepViT-M1.1 | `hifunet_detection_fi_repvit_m1_1_staged.yaml` | 7.998M / 7.998M | 0.8619 | 0.0619 | ✅ |
| MobileOne-S2 (冠军基线) | `hifunet_detection_fi_mobileone_s2_staged.yaml` | 6.192M / 6.116M | 0.8657 | 0.0607 | ✅ |
| MobileOne-S1 *(断层补充)* | `hifunet_detection_fi_mobileone_s1_staged.yaml` | 3.839M / 3.779M | — | — | ⬜ |
| **HiFUNet-Tiny (Ours)** | **`hifunet_tiny_staged.yaml`** | **4.564M / 4.511M** | — | — | ⬜ |
| **HiFUNet-Full (Ours)** | **`hifunet_full_staged.yaml`** | **6.254M / 6.177M** | — | — | ⬜ |
| YOLO26n *(可选外部检测基线)* | — | — | — | — | ⬜ |

---

## 2. 内部消融实验（统一基于 `MobileOne-S2`）

**设计逻辑**：复用冠军 `MobileOne-S2` 作为 `A1`，通过“单变量渐进叠加”拆解结构模块贡献（`A0–A4` 即过渡到 `HiFUNet-Full`，再精简得到 `HiFUNet-Tiny`），再用“单变量剥离”验证训练策略与监督信号必要性（`S1–S3`）。  
**预期结果**：`A1 > A0`（跳接门控有效）；`A4 ≥ A3 ≥ A2 ≥ A1`（若某模块无正收益则由 YAML 关闭）；`HiFUNet-Tiny` 减重 26.3% 且精度持平/高于 `HiFUNet-Full`；`A1 > S1`（4-stage 优于单阶段）；`A1` 的 `FI_MAE` 显著低于 `S2`；`A1` 检测 `mAP` 不劣于纯检测 `S3`（差值 `≤ 0.02`）。

### 2A. 结构模块消融
| 编号 | 配置文件 (`configs/`) | Params (训练/部署) | 单变量改动 | 验证目标 | 状态 |
| :--- | :--- | :---: | :--- | :--- | :---: |
| **A0** | `ablation_a0_mobileone_s2_nogate.yaml` | 6.188M / 6.112M | `skip_attention: false` | 普通 U-Net 无门控基线 | ⬜ |
| **A1** | `hifunet_detection_fi_mobileone_s2_staged.yaml` | 6.192M / 6.116M | `SkipAttentionGate (P2, P3)` | 跳接门控净收益 | ✅ |
| **A2** | `ablation_a2_mobileone_s2_dysample.yaml` | 6.205M / 6.128M | `+ DySample+ (P2–P4)` | 动态采样对齐增益 | ⬜ |
| **A3** | `ablation_a3_mobileone_s2_dysample_ca.yaml` | 6.208M / 6.131M | `+ CA (P2, P3) + SimAM (P2)` | 坐标与神经元注意力增益 | ⬜ |
| **A4 (`HiFUNet-Full`)** | `hifunet_full_staged.yaml` *(同 `ablation_a4`)* | 6.254M / 6.177M | `+ 双向 BiFPN + FI_CA + Uncertainty` | 双向融合与自适应权重增益 | ⬜ |
| **`HiFUNet-Tiny`** | `hifunet_tiny_staged.yaml` | 4.564M / 4.511M | `Full + stage_depths: [2, 8, 6, 1]` | 轻量化剪裁性价比 | ⬜ |

### 2B. 训练策略与监督消融
| 编号 | 配置文件 (`configs/`) | Params | 单变量改动 | 验证目标 | 状态 |
| :--- | :--- | :---: | :--- | :--- | :---: |
| **S1** | `ablation_s1_mobileone_s2_single_stage.yaml` | 6.192M | 去掉 `stages`，100 ep 联合训练 | 4-Stage 课程学习必要性 | ⬜ |
| **S2** | `ablation_s2_mobileone_s2_no_region_att.yaml` | 6.188M | `use_region_attention: false` | 眼/口热图监督必要性 | ⬜ |
| **S3** | `ablation_s3_mobileone_s2_det_only.yaml` | 6.112M | `with_fi: false`, `loss: detection` | 多任务对检测的影响 | ⬜ |

---

## 3. 端侧编译与实测矩阵（对齐 `MANUSCRIPT.md` 阶段二 & 三）

**设计逻辑**：参数量不能代表真机耗时；必须经 `reparameterize()` 融合后导出静态 640×640 ONNX，排查 `GridSample` 算子兼容性，并在同一 1890 张验证集上实测真机引擎。  
**预期结果**：`HiFUNet-Tiny` 在 Jetson Orin Nano (`TensorRT FP16`) / RK3588 (`RKNN`) 上相对 `RepViT-M1.1` 与原版 `MobileOne-S2` 延迟更低、端侧 `mAP` 保持前列；`HiFUNet-Full` 冲击端侧最高精度（若端侧显示 `DySample` 耗时偏高，按 `A2` 结果缩减 `upsample_levels` 或回退 `bilinear`）。

- **入围模型**：`MobileNetV4`、`MobileOne-S1`、`EfficientFormerV2-S1`、`MobileOne-S2`、`RepViT-M1.1`、`HiFUNet-Tiny`、`HiFUNet-Full`
- **必记字段**：`Forward Latency (ms)`、`E2E Latency (ms)`（含预处理 + 前向 + NMS + FI Head）、`E2E FPS`、`Edge mAP50-95`、`Edge FI_MAE`、`drowsy Recall`、量化前后精度差 $\Delta\text{mAP}$

---

## 4. 多种子复现与定性审计（投稿收尾）

- **多种子**：定稿后对 `MobileOne-S2 (A1)` 与 `HiFUNet-Tiny` / `HiFUNet-Full` 各补跑 `seed = 3407, 2026`（凑齐 `n = 3`），报告 `Mean ± SD`。
- **定性图**：抽取暗光、侧脸、眼镜遮挡与小目标样本，对比预测框、眼/口注意力热图及 Grad-CAM。

---

## 5. 运行指令与配置开关速查

```bash
cd /mnt/e/workspace/MicroZoo/.myrepo/fatigue_detection

# 1. 结构冒烟检查
python test.py --config configs/hifunet_tiny_staged.yaml
python test.py --config configs/hifunet_full_staged.yaml

# 2. 按优先级依次启动训练
python train.py --config configs/hifunet_tiny_staged.yaml
python train.py --config configs/hifunet_full_staged.yaml
python train.py --config configs/ablation_a0_mobileone_s2_nogate.yaml
python train.py --config configs/ablation_a2_mobileone_s2_dysample.yaml
python train.py --config configs/ablation_a3_mobileone_s2_dysample_ca.yaml
python train.py --config configs/ablation_s1_mobileone_s2_single_stage.yaml
python train.py --config configs/ablation_s2_mobileone_s2_no_region_att.yaml
python train.py --config configs/ablation_s3_mobileone_s2_det_only.yaml
python train.py --config configs/hifunet_detection_fi_mobileone_s1_staged.yaml
```

**常用 YAML 开关**：
- `model.backbone.name` / `stage_depths`
- `model.upsample_type` (`bilinear` / `dysample`) / `upsample_levels` / `dysample_style` (`lp` / `pl`) / `dysample_dyscope`
- `model.skip_attention` / `skip_attention_levels` / `coordinate_attention_levels` / `eca_levels` / `simam_levels`
- `model.fusion_mode` (`concat` / `weighted`) / `bidirectional_fusion`
- `model.with_fi` / `use_region_attention` / `fi_coordinate_attention` / `loss.weighting_mode` (`fixed` / `uncertainty`)
