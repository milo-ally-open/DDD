# HiFUNet 实验与端侧验证矩阵

> 全局基准：**640×640 输入 · 固定 `train/val(1890)/test` 划分 · `configs/*.yaml` 驱动**。  
> 项目工作总纲与环境约束见 [AGENTS.md](../AGENTS.md)，配置字段字典见 [configs/.config.example](../configs/.config.example)。

```mermaid
flowchart LR
    M1["矩阵1: 12 组主对照 (已全部完赛)"] --> M3A["矩阵3A: 重参数化 / 剪枝 / PTQ-QAT"]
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
| MobileNetV4 | `hifunet_detection_fi_mobilenetv4_staged.yaml` | 1.319M / 1.319M | 0.7919† | 0.0788† | ✅† |
| MobileNetV3-Large *(经典 CNN 对照)* | `hifunet_detection_fi_mobilenetv3_large_staged.yaml` | 3.207M / 3.207M | 0.8572@ep100 | 0.0644@ep98 | ✅ 100/100，best.pt=ep98 (FI)，last.pt=ep100 |
| PVTv2-B0（纯 ViT 金字塔对照） | `hifunet_detection_fi_pvtv2_b0_staged.yaml` | 3.604M / 3.604M | 0.8454@ep91 | 0.0654@ep74 | ✅ 早停完赛 91/100，last.pt=ep91，best.pt=ep74（FI） |
| ShuffleNetV2-x2.0 *(经典 CNN 对照)* | `hifunet_detection_fi_shufflenetv2_x2_0_staged.yaml` | 3.615M / 3.615M | 0.85934@ep100（CSV 峰值） | 0.06530@ep96（Stage 4） | ✅ 100/100，last.pt=ep100，best.pt=ep96（FI），drowsy R=0.9611，early-stop=4/10 |
| MobileOne-S1 *(断层补充)* | `hifunet_detection_fi_mobileone_s1_staged.yaml` | 3.839M / 3.779M | 0.8636 | 0.0640 | ✅ 100 轮，mAP@ep99，FI@ep96 |
| **HiFUNet-Tiny (Ours)** | **`hifunet_tiny_staged.yaml`** | **4.564M / 4.511M** | **0.8415** | **0.0609** | ✅ 100 轮，FI 最低值为 ep 99 |
| EMOv2-5M | `hifunet_detection_fi_emov2_5m_staged.yaml` | 5.035M / 5.035M | 0.7643 | 0.0689 | ✅ |
| MNASNet-1.3 *(NAS CNN 对照)* | `hifunet_detection_fi_mnasnet1_3_staged.yaml` | 5.259M / 5.259M | 0.8597@ep100 | 0.0650@ep98 | ✅ 100/100，last.pt=ep100，best.pt=ep98（FI），drowsy R=0.9648 |
| EfficientFormerV2-S1 | `hifunet_detection_fi_efficientformerv2_s1_staged.yaml` | 5.947M / 5.947M | 0.8373 (91 ep) | 0.0681 | ✅ |
| MobileOne-S2 *(基线)* | `hifunet_detection_fi_mobileone_s2_staged.yaml` | 6.192M / 6.116M | 0.8657 | 0.0607 | ✅ |
| **HiFUNet-Full (Ours)** | **`hifunet_full_staged.yaml`** | **6.254M / 6.177M** | **0.8325** | **0.0629** | ✅ |
| RepViT-M1.1 | `hifunet_detection_fi_repvit_m1_1_staged.yaml` | 7.998M / 7.998M | 0.8619 | 0.0619 | ✅ |

> † MobileNetV4 历史结果 `0.7919 / 0.0788` 暂时保留。`last.pt` 顶层没有 `config` 字段，但 `experiment` 保存了配置摘要。摘要中的 `norm_eval=false`、`num_workers=4` 与当前 YAML 的 `true`、`2` 不同。摘要 output_dir/resume_from、物理结果目录和当前 YAML 分别指向三个不同路径。尚无日志或 YAML sidecar 把它们对应起来，因此该行不作为已溯源的正式比较结论。

> **ShuffleNetV2-x2.0 ep89 现场快照（2026-12-31 01:11，北京时间）**：`results.csv` 有 89 行，`last.pt` 与 `best.pt` metadata 均为 ep89，对应文件在 01:10:36–39 落盘。训练仍在前台运行，shell/train PID=`1041/1047`，GPU=`83%`、显存=`5709/8188 MiB`。当前为 Stage 4 `joint_finetune` 9/20，loss weights detection/FI/eye-mouth=`1/0.3/0.2`。ep89 train box/classification/FI/eye/mouth/region-attention/total loss=`0.06836/0.09832/0.00410/0.01131/0.01105/0.01118/0.17015`，val P/R/mAP50/mAP50-95=`0.94272/0.96250/0.97928/0.84881`，val box/classification/FI/total loss=`0.11743/0.15706/0.00636/0.27640`，FI_MAE=`0.071963`。awake P/R/AP50/mAP50-95=`0.92899/0.97033/0.97259/0.84977`（GT/detections=`809/26,976`），drowsy=`0.95644/0.95467/0.98596/0.84786`（GT/detections=`1081/88,277`）。CSV 检测峰值为 `mAP50-95=0.851183@ep77`，Stage 4 最低 FI_MAE=`0.071963@ep89`，`best.pt` 为 FI 最优 checkpoint，检测峰值和 FI 最优轮次不同。按配置 `val/fi_mae`、patience=10、min_delta=0.001 复算，Stage 4 bad checks=`2/10`，ep89 相对 ep87 的下降约 `0.000198`，未达到重置门槛。`results.png` 已目视检查，标题/坐标完整，正确标出 mAP 峰值 ep77 与 FI 最低 ep89，FI_MAE 面板仍把验证曲线图例错标为 `training`。混淆矩阵全局匹配计数为 awake `760/34/15`、drowsy `48/1007/26`、background `37/38/0`，按类 Recall 以 CSV 为准。该模型尚未完赛，不进入完赛榜单，MNASNet-1.3 仍是下一项必跑实验。

> **ShuffleNetV2-x2.0 ep90 追加快照（2026-12-31 01:19，北京时间）**：`results.csv` 共 90 行，ep90 为 Stage 4 `joint_finetune` 10/20，CSV/per-class/CM 于 01:18:46 更新，`results.png` 01:18:47，`last.pt` 与 `best.pt` 01:18:48–49。shell/train PID=`1041/1047` 仍活动，GPU=`73%`、显存=`5785/8188 MiB`。ep90 train box/classification/FI/eye/mouth/region-attention/total loss=`0.063798/0.095241/0.003846/0.011122/0.011020/0.011071/0.162407`，val P/R/mAP50/mAP50-95=`0.947347/0.962507/0.982234/0.851106`，val box/classification/FI/total loss=`0.113731/0.157254/0.006154/0.272831`，FI_MAE=`0.071161`。awake P/R/AP50/mAP50-95=`0.924883/0.974042/0.974228/0.848959`（GT/detections=`809/27,108`），drowsy=`0.969811/0.950971/0.990240/0.853252`（GT/detections=`1081/84,789`）。全 CSV 检测峰值仍为 `0.851183@ep77`，Stage 4 FI 最低更新为 `0.071161@ep90`，last/best 均为 ep90。按源码复算早停 bad checks=`3/10`，本轮 FI_MAE 相对 ep89 改善约 `0.000802`，小于 `min_delta=0.001`。图件完整，标出两项极值，FI_MAE 图例仍误写 `training`。混淆矩阵计数 awake `770/29/10`、drowsy `48/1004/29`、background `34/27/0`。当前仍为运行中阶段快照，不进入完赛榜单。

> **MobileNetV3-Large 完赛快照（2026-12-29 22:58）**：ep100 的 P/R/mAP50/mAP50-95 为 0.9463/0.9739/0.9809/0.8572。`per_class_metrics.csv` 的 awake 为 P/R/AP50/mAP50-95 = 0.9450/0.9765/0.9775/0.8558，drowsy 为 0.9477/0.9713/0.9843/0.8587，GT 分别为 809/1081，该文件的 FI 最低值为 0.0644@ep98，末轮为 0.0651。混淆矩阵按 confidence=0.25、IoU=0.50 做全类别贪心匹配，会把跨类配对计入非对角格，因此其逐格召回不可直接替代 `per_class_metrics.csv` 的按类别匹配 Recall。

> **PVTv2-B0 阶段性快照（2026-12-30 00:40 核验）**：最新持久化仍为 ep3/100，Stage 1 `detection_warmup` 3/40。train box/classification/total loss=0.4262/0.3143/0.7406。val P/R/mAP50/mAP50-95=0.6319/0.8263/0.7868/0.5692，box/classification loss=0.3499/0.2884，FI_MAE=0.3098。awake P/R/AP50/mAP50-95=0.6642/0.7701/0.7887/0.5801，drowsy=0.5996/0.8825/0.7848/0.5583，GT 分别为 809/1081。该阶段 FI 与 eye/mouth loss weights 均为 0，FI_MAE 不作为已训练 FI 结果。`last.pt` 为 ep3，修改时间 00:05:24。前台训练父进程 PID 44121 elapsed 约 14 分 48 秒，CPU 约 83%，00:40 GPU 使用 3542 MiB、利用率 37%。进程仍活跃但 CSV/checkpoint 未更新，不推断 ep4 进度或异常原因。per-class `detections` 合计 562,050，接近 `300×1,890` 的每图检测上限。这些是早期进度，不进入完赛排行榜。

> **PVTv2-B0 续训快照（2026-12-30 00:26）**：ep3 后约 15 分钟未写入新 CSV/checkpoint，进程 CPU 约 100%、GPU 约 10%，核实后有序中断，`last.pt` 与 `results.csv` 保留在 ep3。已优化 AP 贪心匹配实现，同一预测集上的 200 组随机匹配、边界情况和完整 P/R/AP50/mAP50-95 对照均与旧实现逐项一致。CPU 基准为 100 张图×300 候选，旧匹配 19.3311 秒，新匹配 0.5295 秒，约 36.51×。00:26 使用原配置和原输出目录启动新的可见 Windows Terminal 训练会话，训练进程 PID 44121，启动后 CSV 仍为 ep3，下一检查点应以新落盘 epoch 确认恢复。该性能数字来自合成 CPU 基准，不是实际训练速度。

> **PVTv2-B0 恢复后阶段快照（2026-12-30 04:07 核验）**：同一 run 的 CSV/checkpoint 已持续到 ep22/100，验证 Stage 1 `detection_warmup` 22/40，确认断点恢复成功。ep22 train box/classification/total loss=`0.1224/0.1612/0.2836`，val P/R/mAP50/mAP50-95=`0.8813/0.9571/0.9657/0.8101`，val box/classification/FI loss=`0.1331/0.1679/0.0566`，FI_MAE=`0.3021`。awake P/R/AP50/mAP50-95=`0.8562/0.9642/0.9560/0.8090`，drowsy=`0.9064/0.9500/0.9754/0.8112`，GT=`809/1081`。Stage 1 FI 与 eye/mouth loss 权重为 0，FI_MAE 不作为训练后 FI 表现，该行仍是未完赛阶段读数，不放入完赛榜。`results.csv`/`last.pt` 时间为 04:01:20/04:01:22，前台 PID 44121 仍活跃，GPU 使用约 7230 MiB、利用率 44%。曲线标题显示 ep1–22，检测 mAP50-95 仍在上升，验证 FI_MAE 子图图例误写为 training，混淆矩阵按 conf=0.25、IoU=0.50 的全局匹配计数为 awake 行 `710/85/14`、drowsy 行 `83/972/26`、background 行 `118/76/0`。新匹配器的合成 CPU 基准不能替代实际单轮耗时结论。

> **PVTv2-B0 进度更新（2026-12-30 04:12）**：最新完整结果 ep23/100、Stage 1 `detection_warmup` 23/40。train box/classification/total loss=`0.1235/0.1612/0.2846`，val P/R/mAP50/mAP50-95=`0.8834/0.9580/0.9692/0.8057`，val box/classification/FI loss=`0.1318/0.1663/0.0566`，FI_MAE=`0.3021`。ep22 的 mAP50-95=`0.8101` 仍是当前峰值。awake P/R/AP50/mAP50-95=`0.8657/0.9642/0.9621/0.8056`，drowsy=`0.9011/0.9519/0.9762/0.8057`，GT=`809/1081`。Stage 1 未启用 FI 与 eye/mouth loss。`last.pt`/`results.csv` 于 04:12:19/04:12:17 更新，ep23 持续是阶段性值。训练进程 PID 44121 仍活动，GPU 利用率约 97%、显存约 7255 MiB。

> **PVTv2-B0 进度更新（2026-12-30 08:21–08:25）**：最新完整结果 ep53/100、Stage 3 `local_adaptation` 3/30。train box/classification/FI/eye/mouth/total loss=`0.0987/0.1422/0.0086/0.0249/0.0234/0.2454`，val P/R/mAP50/mAP50-95=`0.9109/0.9596/0.9710/0.8198`，val box/classification/FI loss=`0.1296/0.1612/0.0092`，FI_MAE=`0.0928`。awake P/R/AP50/mAP50-95=`0.9026/0.9617/0.9656/0.8237`，drowsy=`0.9192/0.9574/0.9764/0.8159`，GT=`809/1081`。检测峰值为 `0.8304@ep40`，FI_MAE 当前最低为 `0.0928@ep53`。ep41–50 FI-only warmup 保持检测指标不变，FI_MAE 从 `0.3013@ep40` 降至 `0.1085@ep50`。`best.pt` 于 08:21:17 保存 ep53，元数据的 `best_fi_mae=0.092842`、`detection_reference_map50_95=0.830408`，ep53 检测回落约 `0.0106`，仍在配置的 `0.02` 非劣界内，故该 checkpoint 是 FI 目标下的 best，不代表检测峰值。可见前台 PID 44121 于 08:25:38 仍活动，GPU 使用约 3784 MiB、利用率约 81%。`results.png` 的 FI MAE 面板仍把验证曲线图例写作 `training`，本轮只记录该图件问题，未在训练期间改代码。confusion matrix 的全局匹配行计数为 awake `721/73/15`、drowsy `59/998/24`、background `82/55/0`。

> **PVTv2-B0 进度更新（2026-12-30 08:28–08:33）**：最新完整结果 ep54/100、Stage 3 `local_adaptation` 4/30。train box/classification/FI/eye/mouth/total loss=`0.1007/0.1397/0.0079/0.0222/0.0207/0.2458`，val P/R/mAP50/mAP50-95=`0.9165/0.9560/0.9749/0.8280`，val box/classification/FI loss=`0.1271/0.1601/0.0095`，FI_MAE=`0.0962`。awake P/R/AP50/mAP50-95=`0.8844/0.9740/0.9644/0.8276`，drowsy=`0.9486/0.9380/0.9854/0.8285`，GT=`809/1081`。ep54 检测 mAP50-95 距 `0.8304@ep40` 峰值约 0.0024，drowsy Recall 从 ep53 的 0.9574 回落至 0.9380，暂按阶段波动报告。FI 最低仍为 `0.0928@ep53`，`best.pt` 仍对应 ep53。08:32 首查 GPU 约 95%、显存 3694 MiB，后续约 69%/3648 MiB，08:33:37 仍活动、GPU 约 84%、显存 3743 MiB。ep54 `results.png` 已检查，FI MAE 图例仍误写为 `training`，confusion matrix 当前跨类匹配计数为 awake `749/49/11`、drowsy `68/978/35`、background `74/42/0`。

> **PVTv2-B0 进度更新（2026-12-30 08:37–08:39）**：最新完整结果 ep55/100、Stage 3 `local_adaptation` 5/30。train box/classification/FI/eye/mouth/total loss=`0.0970/0.1412/0.0072/0.0202/0.0186/0.2443`，val P/R/mAP50/mAP50-95=`0.9204/0.9559/0.9741/0.8243`，val box/classification/FI loss=`0.1266/0.1580/0.0098`，FI_MAE=`0.0952`。awake P/R/AP50/mAP50-95=`0.9008/0.9543/0.9631/0.8150`，drowsy=`0.9401/0.9574/0.9852/0.8335`，GT=`809/1081`。drowsy Recall 回到 ep53 的 0.9574，ep55 mAP50-95 低于 ep54 的 0.8280，仍低于 `0.8304@ep40` 峰值。FI_MAE 当前为 0.0952，最低为 `0.0928@ep53`。`best.pt` 仍是 ep53。08:39:34 前台 PID 44121 活动，GPU 88%、显存 3773 MiB。ep55 图像已检查，FI MAE 面板图例仍误写为 `training`，confusion matrix 跨类匹配计数为 awake `731/53/25`、drowsy `63/997/21`、background `63/51/0`。
> **PVTv2-B0 进度更新（2026-12-30 08:45–08:48）**：最新完整结果 ep56/100、Stage 3 local_adaptation 6/30。train box/classification/region_attention/total loss=0.0979/0.1413/0.0176/0.2447，val P/R/mAP50/mAP50-95=0.9159/0.9583/0.9742/0.8245，val box/classification loss=0.1230/0.1605，FI_MAE=0.0886。awake P/R/AP50/mAP50-95=0.9116/0.9555/0.9659/0.8252，drowsy=0.9203/0.9611/0.9825/0.8237，GT=809/1081。mAP50-95 低于 0.8304@ep40 峰值约 0.0059，FI_MAE 刷新本组最低值。best.pt 元数据已核实为 ep56，best_fi_mae=0.088629、detection_reference_map50_95=0.830408。08:48:36 前台 PID 44121 仍活动，GPU 95%、显存 3655 MiB。ep56 results.png 已检查，FI MAE 面板验证图例仍误写为 training，confusion matrix 跨类匹配计数为 awake 711/76/22、drowsy 51/1006/24、background 86/47/0。

> **PVTv2-B0 进度更新（2026-12-30 08:52–08:53）**：最新完整结果 ep57/100、Stage 3 `local_adaptation` 7/30。train box/classification/FI/eye/mouth/total loss=`0.0959/0.1402/0.0062/0.0170/0.0160/0.2412`，val P/R/mAP50/mAP50-95=`0.9211/0.9583/0.9773/0.8316`，val box/classification/FI loss=`0.1211/0.1596/0.0091`，FI_MAE=`0.0921`。awake P/R/AP50/mAP50-95=`0.9170/0.9555/0.9697/0.8300`，drowsy=`0.9252/0.9611/0.9848/0.8331`，GT=`809/1081`。检测峰值新至 `0.8316@ep57`，超过此前 ep40 的 `0.8304` 约 0.0012，FI_MAE 最低仍为 `0.0886@ep56`。直接读取 checkpoint 元数据确认 `best.pt=ep56`、`last.pt=ep57`，best.pt 的 detection reference 为 `0.8304085`。08:53:47 训练 PID 44121 活跃，GPU 90%、显存 3595 MiB。`results.png` 标出 mAP 峰值 ep57 和 FI_MAE 最低 ep56，FI MAE 图例仍误标为 `training`，confusion matrix 行计数为 awake `719/72/18`、drowsy `54/1006/21`、background `70/45/0`。仍为未完赛阶段结果。
---
> **PVTv2-B0 进度更新（2026-12-30 08:59–09:01）**：最新完整结果 ep58/100、Stage 3 `local_adaptation` 8/30。train box/classification/FI/eye/mouth/total loss=`0.0934/0.1390/0.0059/0.0162/0.0151/0.2373`，val P/R/mAP50/mAP50-95=`0.9195/0.9586/0.9756/0.8272`，val box/classification/FI loss=`0.1248/0.1564/0.0075`，FI_MAE=`0.0819`。awake P/R/AP50/mAP50-95=`0.9011/0.9691/0.9686/0.8275`，drowsy=`0.9378/0.9482/0.9827/0.8269`，GT=`809/1081`。`best.pt` 与 `last.pt` 都保存 ep58，best FI_MAE=`0.0818999`，mAP50-95 峰值仍为 `0.8316@ep57`，ep58 当前值低约 0.0044。ep58 的 drowsy Recall 为 0.9482，低于 ep57 的 0.9611。09:01:49 PID 44121 仍活动，GPU 82%、显存 3565 MiB。结果图峰值/最低点标为 ep57/ep58，FI MAE 图例仍误写为 `training`。混淆矩阵行计数 awake `739/55/15`、drowsy `60/988/33`、background `71/50/0`。PVT 未完赛。

> **PVTv2-B0 进度更新（2026-12-30 09:05–09:07）**：最新完整结果 ep59/100、Stage 3 `local_adaptation` 9/30。train box/classification/FI/eye/mouth/total loss=`0.0947/0.1337/0.0054/0.0152/0.0143/0.2329`，val P/R/mAP50/mAP50-95=`0.9192/0.9630/0.9751/0.8333`，val box/classification/FI loss=`0.1213/0.1568/0.0073`，FI_MAE=`0.0827`。awake P/R/AP50/mAP50-95=`0.8890/0.9703/0.9632/0.8304`，drowsy=`0.9494/0.9556/0.9869/0.8361`，GT=`809/1081`。直接检查 checkpoint 元数据确认 `best.pt=ep58`、FI_MAE=`0.0818999`、`last.pt=ep59`。mAP50-95 峰值升至 `0.8333@ep59`，FI_MAE 当前值略高于 ep58 最低值。09:07:43 PID 44121 活动，GPU 利用率 79%、显存 3896 MiB。图件 mAP 峰值标注为 ep59，FI 最低为 ep58，FI_MAE 图例仍误写为 `training`。confusion matrix 行计数为 awake `753/44/12`、drowsy `73/987/21`、background `57/57/0`。PVT 尚未完赛。
> **PVTv2-B0 进度更新（2026-12-30 10:16–10:17）**：最新完整结果 ep69/100、Stage 3 `local_adaptation` 19/30。train box/classification/FI/eye/mouth/region-attention/total loss=`0.0862/0.1266/0.0036/0.0114/0.0113/0.0114/0.2161`，val P/R/mAP50/mAP50-95=`0.9127/0.9708/0.9765/0.8370`，val box/classification/FI/total loss=`0.1155/0.1539/0.0054/0.2710`，FI_MAE=`0.0698`。awake P/R/AP50/mAP50-95=`0.8958/0.9778/0.9698/0.8356`，drowsy=`0.9295/0.9639/0.9832/0.8384`，GT=`809/1081`。CPU checkpoint 确认 `last.pt=ep69`、`best.pt=ep68`，检测峰值仍为 `0.8381489@ep65`，FI_MAE 最低为 `0.0679534@ep68`。较 ep68，mAP50-95 下降约 0.00058，FI_MAE 增加约 0.00180，drowsy Recall 回升约 0.01023。10:17:15 PID 44121 仍活动，GPU 87%、显存 3680/8188 MiB。results.png 已到 ep69，仍标记检测峰值 ep65 与 FI 最低 ep68，FI_MAE 面板图例仍误写为 `training`。混淆矩阵行计数为 awake `733/67/9`、drowsy `60/1003/18`、background `90/51/0`，不替代分类别 Recall。PVT 尚未完赛。
> **PVTv2-B0 进度更新（2026-12-30 09:13–09:15）**：最新完整结果 ep60/100、Stage 3 `local_adaptation` 10/30。train box/classification/FI/eye/mouth/region-attention/total loss=`0.0936/0.1356/0.0051/0.0145/0.0137/0.0141/0.2336`，val P/R/mAP50/mAP50-95=`0.9186/0.9594/0.9745/0.8330`，val box/classification/FI/total loss=`0.1214/0.1557/0.0076/0.2793`，FI_MAE=`0.0854`。awake P/R/AP50/mAP50-95=`0.9052/0.9679/0.9712/0.8361`，drowsy=`0.9320/0.9510/0.9777/0.8299`，GT=`809/1081`。ep59 仍是本组检测峰值 `0.8332607`，ep58 仍是 Stage 2+ FI_MAE 最低值 `0.0818999`，CPU checkpoint 检查确认 last.pt=ep60、best.pt=ep58。drowsy Recall 从 ep59 的 0.9556 降至 0.9510。09:15:30 PID 44121 活动，GPU 80%、显存 3645 MiB。results.png 已视觉检查并更新到 ep60，mAP/FI 最优点标为 ep59/ep58，FI MAE 验证图例仍误标为 `training`。confusion matrix 全局匹配计数为 awake `742/58/9`、drowsy `60/995/26`、background `63/50/0`。PVT 尚未完赛。
> **PVTv2-B0 进度更新（2026-12-30 09:21–09:23）**：最新完整结果 ep61/100、Stage 3 `local_adaptation` 11/30。train box/classification/FI/eye/mouth/region-attention/total loss=`0.0916/0.1335/0.0049/0.0140/0.0134/0.0137/0.2293`，val P/R/mAP50/mAP50-95=`0.9183/0.9620/0.9763/0.8344`，val box/classification/FI/total loss=`0.1184/0.1584/0.0065/0.2788`，FI_MAE=`0.0778`。awake P/R/AP50/mAP50-95=`0.8928/0.9778/0.9677/0.8341`，drowsy=`0.9437/0.9463/0.9849/0.8347`，GT=`809/1081`。CPU checkpoint 核验确认 `last.pt=best.pt=ep61`，mAP50-95=`0.8344144`、FI_MAE=`0.0777702`，检测与 Stage 2+ FI 均首次在本组达到当前最佳。相对 ep60，mAP50-95 上升约 0.00143、FI_MAE 下降约 0.00758，drowsy Recall 从 0.9510 降至 0.9463。09:23:23 PID 44121 仍活动，GPU 95%、显存 3625 MiB。results.png 已视觉检查，mAP/FI 最优点均标注 ep61，FI MAE 图例仍误标为 `training`，源码中的默认标签原因已确认但运行中暂不修改。confusion matrix 行计数为 awake `750/51/8`、drowsy `73/977/31`、background `63/56/0`。PVT 尚未完赛。
> **PVTv2-B0 进度更新（2026-12-30 09:28–09:30）**：最新完整结果 ep62/100、Stage 3 `local_adaptation` 12/30。train box/classification/FI/eye/mouth/region-attention/total loss=`0.0923/0.1350/0.0048/0.0136/0.0130/0.0133/0.2314`，val P/R/mAP50/mAP50-95=`0.9282/0.9552/0.9768/0.8301`，val box/classification/FI/total loss=`0.1215/0.1556/0.0061/0.2790`，FI_MAE=`0.0742`。awake P/R/AP50/mAP50-95=`0.9256/0.9530/0.9707/0.8295`，drowsy=`0.9308/0.9574/0.9829/0.8307`，GT=`809/1081`。CPU checkpoint 确认 `last.pt=best.pt=ep62`，best FI_MAE=`0.0742352`。检测峰值仍为 `0.8344144@ep61`，ep62 为 `0.8300521`，FI_MAE 则更新至 `0.0742352@ep62`。drowsy Recall 从 ep61 的 0.9463 回升至 0.9574。09:29:43 训练 PID 44121 活跃，09:29:57 GPU 96%、显存 3780 MiB。results.png 标注 mAP 峰值 ep61、FI 最低 ep62，FI MAE 验证图例仍误写 `training`。confusion matrix 行计数为 awake `726/60/23`、drowsy `51/1007/23`、background `56/45/0`。PVT 尚未完赛。
> **PVTv2-B0 进度更新（2026-12-30 09:35–09:38）**：最新完整结果 ep63/100、Stage 3 `local_adaptation` 13/30。train box/classification/FI/eye/mouth/region-attention/total loss=`0.0914/0.1319/0.0045/0.0130/0.0125/0.0128/0.2272`，val P/R/mAP50/mAP50-95=`0.9146/0.9620/0.9761/0.8351`，val box/classification/FI/total loss=`0.1179/0.1561/0.0059/0.2758`，FI_MAE=`0.0730`。awake P/R/AP50/mAP50-95=`0.9009/0.9666/0.9703/0.8332`，drowsy=`0.9283/0.9574/0.9818/0.8371`，GT=`809/1081`。CPU checkpoint 确认 `last.pt=best.pt=ep63`，FI_MAE=`0.0729904`、detection reference=`0.8304085`。ep63 同时刷新 mAP50-95 与 Stage 2+ FI_MAE 最低值，相对 ep62，mAP 上升约 0.00510、FI_MAE 下降约 0.00124。09:38:01 PID 44121 活动，GPU 93%、显存 3682 MiB。results.png 已视觉检查，mAP 与 FI 最优标注均为 ep63，FI MAE 图例仍误标 `training`。confusion matrix 行计数为 awake `730/65/14`、drowsy `64/997/20`、background `74/53/0`。PVT 尚未完赛。
> **PVTv2-B0 进度更新（2026-12-30 09:42–09:43）**：最新完整结果 ep64/100、Stage 3 `local_adaptation` 14/30。train box/classification/FI/eye/mouth/region-attention/total loss=`0.0904/0.1320/0.0043/0.0127/0.0123/0.0125/0.2262`，val P/R/mAP50/mAP50-95=`0.9310/0.9537/0.9773/0.8367`，val box/classification/FI/total loss=`0.1171/0.1549/0.0058/0.2737`，FI_MAE=`0.0738`。awake P/R/AP50/mAP50-95=`0.9288/0.9518/0.9717/0.8359`，drowsy=`0.9332/0.9556/0.9829/0.8375`，GT=`809/1081`。CPU checkpoint 确认 `last.pt=ep64`、`best.pt=ep63`，ep64 刷新 mAP50-95 峰值至 `0.8366970`，FI_MAE 最低仍为 `0.0729904@ep63`。drowsy Recall 从 ep63 的 0.9574 微降至 0.9556。09:43:35 PID 44121 活动，GPU 78%、显存 3739 MiB。results.png 已检查，标注检测峰值 ep64 与 FI 最低 ep63，FI MAE 验证图例仍误标 `training`。confusion matrix 行计数为 awake `724/61/24`、drowsy `48/1008/25`、background `57/38/0`。PVT 尚未完赛。
> **PVTv2-B0 进度更新（2026-12-30 10:11）**：最新完整结果 ep68/100、Stage 3 `local_adaptation` 18/30。train box/classification/FI/eye/mouth/region-attention/total loss=`0.0866/0.1282/0.0037/0.0117/0.0113/0.0115/0.2182`，val P/R/mAP50/mAP50-95=`0.9231/0.9633/0.9773/0.8376`，val box/classification/FI/total loss=`0.1147/0.1528/0.0051/0.2690`，FI_MAE=`0.0680`。awake P/R/AP50/mAP50-95=`0.9098/0.9728/0.9723/0.8398`、GT/detections=`809/25979`，drowsy=`0.9364/0.9537/0.9823/0.8354`、GT/detections=`1081/66783`。checkpoint 元数据确认 `last.pt=best.pt=ep68`，该点刷新 Stage 2+ FI_MAE 最低值，mAP 峰值仍为 `0.8381489@ep65`。较 ep67，mAP50-95 增加约 0.00262、FI_MAE 降低约 0.00336，drowsy Recall 下降约 0.00740。10:11:51 PID 44121 活动，GPU 82%、显存 3667/8188 MiB。results.png 标记 mAP 峰值 ep65、FI_MAE 最低 ep68，图面标签无裁切，但 FI_MAE 面板图例仍误写为 `training`。confusion matrix 全局匹配计数为 awake `740/59/10`、drowsy `60/998/23`、background `65/44/0`，分类别 Recall 以 CSV 为准。PVT 仍未完赛，不进入完赛排行榜。
> **PVTv2-B0 进度更新（2026-12-30 09:21–09:22）**：最新持久化 ep61/100、Stage 3 `local_adaptation` 11/30。Train box/classification/FI/eye/mouth/region-attention/total loss=`0.0916/0.1335/0.0049/0.0140/0.0134/0.0137/0.2293`，val P/R/mAP50/mAP50-95=`0.9183/0.9620/0.9763/0.8344`，val box/classification/FI/total loss=`0.1184/0.1584/0.0065/0.2788`，FI_MAE=`0.0778`。Awake P/R/AP50/mAP50-95=`0.8928/0.9778/0.9677/0.8341`、GT=809，drowsy=`0.9437/0.9463/0.9849/0.8347`、GT=1081。直接读取 checkpoint metadata 确认 `last.pt=best.pt=ep61`、`best_fi_mae=0.0777702`、检测参考 `mAP50-95=0.8304085`。CSV 中本组当前检测峰值和 Stage 2 之后最低 FI_MAE 均在 ep61。与完赛基线 MobileOne-S2 的 mAP50-95 仍差约 0.0313、FI_MAE 高约 0.0171，PVT 仍有 39 轮，属于阶段性数据。09:21:20 launcher PID 44115 与训练父 PID 44121 仍活动，GPU 80%、3699/8188 MiB。图件已检查，`results.png` 标至 ep61 并标注 mAP/FI 极值，FI_MAE 子图的验证曲线图例仍误写为 `training`。混淆矩阵全局匹配行计数为 awake `750/51/8`、drowsy `73/977/31`、background `63/56/0`，不替代分类别 CSV Recall。训练继续运行，未作干预。
> **PVTv2-B0 进度更新（2026-12-30 10:24）**：最新完整落盘 ep70/100、Stage 3 `local_adaptation` 20/30。Train box/classification/FI/eye/mouth/region-attention/total loss=`0.0859/0.1272/0.0036/0.0113/0.0111/0.0112/0.2164`，val P/R/mAP50/mAP50-95=`0.9137/0.9670/0.9768/0.8392`，val box/classification/FI/total loss=`0.1147/0.1508/0.0053/0.2671`，FI_MAE=`0.0694`。Awake P/R/AP50/mAP50-95=`0.8964/0.9728/0.9686/0.8383`、GT/detections=`809/27206`，drowsy=`0.9310/0.9611/0.9850/0.8401`、GT/detections=`1081/68568`。CSV 与图均确认当前及本组检测最高 `mAP50-95=0.8391664@ep70`，FI_MAE 最低仍为 `0.0679534@ep68`。CPU checkpoint 为 `last.pt=ep70`、`best.pt=ep68`，训练代码按 FI 目标与检测非劣条件保存 best，因此 checkpoint 中 `best_map50_95=0.8375978` 对应 FI 最佳 ep68，不是 CSV 的全局 mAP 峰值。10:24:50 PID 44121 活跃，GPU 80%、3691/8188 MiB。results.png 已检查并标注检测/FI 极值 ep70/ep68，FI_MAE 面板验证曲线图例仍显示 `training`。混淆矩阵行为 awake `734/65/10`、drowsy `67/996/18`、background `77/55/0`。当前 PVT mAP 仍低于完赛 MobileOne-S2 约 0.0265，当前 FI_MAE 高约 0.0087，仍属未完赛阶段结果。
> **PVTv2-B0 进度更新（2026-12-30 10:54）**：最新完整落盘 ep74/100、Stage 3 `local_adaptation` 24/30。Train box/classification/FI/eye/mouth/region-attention/total loss=`0.0826/0.1263/0.0034/0.0110/0.0107/0.0109/0.2121`，val P/R/mAP50/mAP50-95=`0.9192/0.9685/0.9783/0.8412`，val box/classification/FI/total loss=`0.1150/0.1522/0.0047/0.2687`，FI_MAE=`0.0654`。Awake P/R/AP50/mAP50-95=`0.9006/0.9740/0.9708/0.8425`、GT/detections=`809/26391`，drowsy=`0.9378/0.9630/0.9858/0.8400`、GT/detections=`1081/62504`。results.csv 全部 74 行核对确认 mAP50-95 最高 `0.8412381@ep74`，epoch>=41 的 FI_MAE 最低 `0.0653846@ep74`，checkpoint `last.pt=best.pt=ep74`。PVT ep74 mAP 比完赛 HiFUNet-Tiny `0.8415` 低约 0.00026、FI_MAE 高约 0.00448，比 MobileNetV3-Large `0.8572/0.0644` 的 mAP 低约 0.01596、FI_MAE 高约 0.00098，比 MobileOne-S2 `0.8657/0.0607` 的 mAP 低约 0.02444、FI_MAE 高约 0.00469。10:54:36 PID 44121 仍活动，GPU 36%、显存 3953/8188 MiB。results.png 已检查并标注两项极值均在 ep74，FI_MAE 面板验证图例仍写作 `training`。混淆矩阵计数为 awake `739/60/10`、drowsy `64/998/19`、background `72/52/0`。该模型未完赛，所有结果仍属阶段性快照。
> **PVTv2-B0 进度更新（2026-12-30 11:00）**：最新完整落盘 ep75/100、Stage 3 `local_adaptation` 25/30。Train box/classification/FI/eye/mouth/region-attention/total loss=`0.0831/0.1259/0.0031/0.0108/0.0106/0.0107/0.2121`，val P/R/mAP50/mAP50-95=`0.9201/0.9651/0.9776/0.8424`，val box/classification/FI/total loss=`0.1138/0.1517/0.0050/0.2670`，FI_MAE=`0.0670`。Awake P/R/AP50/mAP50-95=`0.9032/0.9691/0.9703/0.8418`、GT/detections=`809/26660`，drowsy=`0.9369/0.9611/0.9849/0.8431`、GT/detections=`1081/60713`。CSV 全行核对确认检测最高 `mAP50-95=0.8424439@ep75`，epoch>=41 的 FI_MAE 最低 `0.0653846@ep74`，checkpoint `last.pt=ep75`、`best.pt=ep74`。因为 ep75 FI_MAE 高于 ep74，best checkpoint 保持 ep74，其中 `best_map50_95=0.8412381` 是 FI 最佳轮次的检测值，不代表 CSV 检测峰值。相较 Tiny 完赛 CSV，PVT mAP 高约 0.00094、当前 FI_MAE 高约 0.00603，相较 MobileNetV3-Large，mAP 低约 0.01478、FI_MAE 高约 0.00257，相较 MobileOne-S2，mAP 低约 0.02323、FI_MAE 高约 0.00629。11:00:47 PID 44121 仍活动，GPU 75%、显存 3667/8188 MiB。results.png 标注 mAP ep75、FI 最低 ep74，FI_MAE 验证曲线图例仍误写为 `training`。混淆矩阵行为 awake `737/60/12`、drowsy `62/999/20`、background `69/50/0`。PVT 尚未完赛，不纳入完赛排名。
> **PVTv2-B0 进度更新（2026-12-30 11:06）**：最新完整落盘 ep76/100、Stage 3 `local_adaptation` 26/30。Train box/classification/FI/eye/mouth/region-attention/total loss=`0.0837/0.1258/0.0031/0.0108/0.0105/0.0106/0.2126`，val P/R/mAP50/mAP50-95=`0.9201/0.9665/0.9783/0.8422`，val box/classification/FI/total loss=`0.1135/0.1518/0.0048/0.2668`，FI_MAE=`0.0658`。Awake P/R/AP50/mAP50-95=`0.8974/0.9728/0.9703/0.8422`、GT/detections=`809/26162`，drowsy=`0.9428/0.9602/0.9862/0.8422`、GT/detections=`1081/61247`。完整 76 行 CSV 确认 mAP50-95 最高仍为 `0.8424439@ep75`，epoch>=41 的 FI_MAE 最低仍为 `0.0653846@ep74`。CPU checkpoint 确认 `last.pt=ep76`、`best.pt=ep74`，best checkpoint 的 mAP=`0.8412381` 是 FI 最低轮次对应检测值。当前 ep76 mAP 较自身峰值低约 `0.00023`、FI_MAE 较最低值高约 `0.00042`。PVT 当前 mAP 较完赛 HiFUNet-Tiny `0.8415075` 高约 `0.00071`，FI_MAE 高约 `0.00486`，相较 MobileNetV3-Large `0.8572204/0.0644096`，当前检测低约 `0.01501`、FI_MAE 高约 `0.00139`。11:06:16 PID 44121 活跃，GPU 87%、3674/8188 MiB，11:08:59 再查仍为 ep76，GPU 85%、3687/8188 MiB，11:10:28 仍为 ep76，GPU 34%、3727/8188 MiB，11:11:23 仍为 ep76，GPU 50%、3677/8188 MiB。results.png 到 ep76，标注 mAP 峰值 ep75、FI 最低 ep74，FI_MAE 验证曲线图例仍写作 `training`。混淆矩阵全局匹配行计数 awake `744/54/11`、drowsy `63/999/19`、background `70/48/0`，按类 Recall 以 CSV 为准。PVT 未完赛，不作为完赛排名结果。
> **PVTv2-B0 进度更新（2026-12-30 11:12）**：最新完整落盘 ep77/100、Stage 3 local_adaptation 27/30。train box/classification/FI/eye/mouth/region-attention/total loss=0.0833/0.1252/0.0031/0.0107/0.0105/0.0106/0.2116，val P/R/mAP50/mAP50-95=0.9199/0.9650/0.9783/0.8409，val box/classification/FI/total loss=0.1139/0.1509/0.0049/0.2662，FI_MAE=0.0664。awake P/R/AP50/mAP50-95=0.9014/0.9716/0.9709/0.8410、GT/detections=809/25890，drowsy=0.9384/0.9584/0.9857/0.8409、GT/detections=1081/60249。完整 77 行 CSV 确认本组最高 mAP50-95 仍为 0.8424439@ep75，epoch>=41 的最低 FI_MAE 仍为 0.0653846@ep74，checkpoint 为 last.pt=ep77、best.pt=ep74。当前 ep77 mAP 比峰值低 0.00150，FI_MAE 高 0.00098，drowsy Recall 较 ep76 从 0.9602 降至 0.9584。与完赛 Tiny 0.8415075/0.0609439 相比，PVT 当前 mAP 低约 0.00056、FI_MAE 高约 0.00542，与 MobileNetV3-Large 0.8572204/0.0644096 相比，低约 0.01628、高约 0.00195。11:12:28 launcher PID 44115、训练 PID 44121 活跃，GPU 82%、3700/8188 MiB。results.png 已检查并标注 ep75/ep74 两项极值，FI_MAE 面板图例仍误写 training。混淆矩阵行为 awake 737/61/11、drowsy 63/998/20、background 72/45/0。PVT 未完赛，不纳入完赛排行。

> **PVTv2-B0 进度更新（2026-12-30 11:19）**：最新完整落盘 ep78/100、Stage 3 local_adaptation 28/30。train box/classification/FI/eye/mouth/region-attention/total loss=0.0847/0.1259/0.0031/0.0107/0.0104/0.0105/0.2136，val P/R/mAP50/mAP50-95=0.9206/0.9647/0.9783/0.8408，val box/classification/FI/total loss=0.1139/0.1511/0.0049/0.2665，FI_MAE=0.0665。awake P/R/AP50/mAP50-95=0.9053/0.9691/0.9712/0.8407、GT/detections=809/25448，drowsy=0.9360/0.9602/0.9854/0.8410、GT/detections=1081/58288。扫描 78 行 CSV 确认 mAP 峰值仍为 0.8424439@ep75，epoch>=41 的 FI_MAE 最低为 0.0653846@ep74，CPU checkpoint 为 last.pt=ep78、best.pt=ep74。相较 ep77，mAP 降约 0.00010、FI_MAE 增约 0.00017，drowsy Recall 回到 0.9602。与完赛 Tiny 0.8415075/0.0609439 相比，PVT 当前 mAP 低约 0.00067、FI_MAE 高约 0.00559，与 MobileNetV3-Large 0.8572204/0.0644096 相比，mAP 低约 0.01638、FI_MAE 高约 0.00212。11:19:11 PID 44115/44121 活跃，GPU 72%、3681/8188 MiB。results.png 标注 mAP 峰值 ep75、FI 最低 ep74，FI_MAE 面板图例仍误写 training。混淆矩阵行为 awake 734/65/10、drowsy 59/1000/22、background 73/44/0。PVT 未完赛，不纳入完赛排行。

> **PVTv2-B0 完赛快照（2026-12-30 15:00 核验）**：`results.csv` 共 91 轮，Stage 4 `joint_finetune` ep11/20。配置在 ep81 开启 `val/fi_mae` 最小化早停，patience=10、min_delta=0.001。ep81 是阶段比较基准，ep82–91 共 10 次验证没有达到阈值的改善，ep88 的 FI_MAE 变化约 0.00007，因此按规则在 ep91 早停。`last.pt`=ep91，`best.pt`=ep74（FI）。检测最高 mAP50-95=0.8454392@ep91，FI_MAE 最低值=0.0653846@ep74。
>
> ep91 的 train box/classification/FI/eye/mouth/region-attention/total loss=0.0915/0.1305/0.0031/0.0099/0.0098/0.0099/0.2249，val P/R/mAP50/mAP50-95=0.9256/0.9730/0.9814/0.8454，val box/classification/FI/total loss=0.1135/0.1461/0.0053/0.2611，FI_MAE=0.0710。`per_class_metrics.csv` 的 awake P/R/AP50/mAP50-95=0.9066/0.9839/0.9737/0.8452，GT=809，drowsy=0.9446/0.9621/0.9891/0.8457，GT=1081。最终 FI_MAE 高于 ep74 最低值，表中按历史最低值注明轮次。

> **早停计数补充（Codex 主代理独立复核，2026-12-30 15:05）**：实现先将 ep81 作为 Stage 4 的首个监控基准，bad-check 计数为 0，真正连续十次未达到 `min_delta` 的检查是 ep82–91。此前快照中“ep81–91 共 10 次”的说法把基准行也包含在区间里，准确计数应按 ep82–91 的 10 次检查理解。本条只补充计数定义，不改写既有署名记录。
> **ShuffleNetV2-x2.0 ep1 阶段快照（2026-12-30 15:13，北京时间）**：最新持久化 1/100，Stage 1 `detection_warmup` 1/40。train box/classification/total loss=`1.5940/0.5032/2.0973`，val P/R/mAP50/mAP50-95=`0.6172/0.5601/0.6330/0.3890`，val box/classification/FI/total loss=`0.5728/0.3577/0.0517/0.9460`，FI_MAE=`0.2940`。awake P/R/AP50/mAP50-95=`0.5750/0.7206/0.6341/0.4022`，drowsy=`0.6595/0.3996/0.6320/0.3757`。Stage 1 FI 与 eye-mouth loss weights 均为 0，FI_MAE 仅为未训练回归头的阶段读数，不作性能判断。`results.csv`/per-class/confusion matrix 于 15:12:06 落盘，`results.png` 于 15:12:07，`last.pt` 于 15:12:08。训练进程仍活动，至 15:13:35 CSV 最新仍为 ep1，这只是首轮状态，不与完赛结果混排。
>
> per-class awake GT/detections=`809/284206`，drowsy=`1081/282794`。学习率 backbone/neck/detection-head/FI-head=`1e-5/1e-4/1e-4/1e-4`，loss weights detection/FI/eye-mouth=`1.0/0.0/0.0`。已检查首轮图件，results.png 仅一个 epoch，曲线尚不能表示趋势，FI_MAE 面板图例仍错标 `training`。confusion matrix 计数行为 awake `456/150/203`、drowsy `261/327/493`、background `297/178/0`。15:13:35 前台 WSL bash/train PID 54640/54646 仍活动，Windows GPU 利用率 98%、显存 5060/8188 MiB。
>
> **ShuffleNetV2-x2.0 ep2 阶段快照（2026-12-30 15:23，北京时间）**：最新持久化 2/100，Stage 1 `detection_warmup` 2/40。train box/classification/total loss=`0.454619/0.313088/0.767707`，val P/R/mAP50/mAP50-95=`0.635797/0.831760/0.775026/0.550018`，val box/classification/FI/total loss=`0.383396/0.281950/0.056958/0.682433`，FI_MAE=`0.303982`。awake P/R/AP50/mAP50-95=`0.632075/0.828183/0.762135/0.555463`，drowsy=`0.639518/0.835338/0.787916/0.544573`，GT=`809/1081`。Stage 1 FI 和 eye-mouth loss weights 为 0，当前 FI_MAE 不代表已训练 FI 性能。`results.csv` 与 `per_class_metrics.csv` 于 15:23:39 更新，`results.png` 于 15:23:41，`last.pt` 于 15:23:41，checkpoint epoch=2，尚无 `best.pt`。15:23:56 WSL launcher/train PID 54640/54646 仍活动，GPU 使用率 91%、显存 5754 MiB。结果图范围完整，FI_MAE 面板图例仍误标为 `training`。confusion matrix 全局匹配行计数 awake `396/341/72`、drowsy `265/672/144`、background `399/399/0`，不替代 per-class CSV 的按类 Recall。

> **ShuffleNetV2-x2.0 ep34 阶段快照（2026-12-30 19:50，北京时间）**：`results.csv` 共 34 行，`last.pt` 元数据时间 19:50:59，最新完整落盘 ep34/100、Stage 1 `detection_warmup` 34/40。train box/classification/total loss=`0.0726/0.1077/0.1802`，val P/R/mAP50/mAP50-95=`0.9294/0.9677/0.9784/0.8427`，val box/classification/FI/total loss=`0.1187/0.1523/0.3033/0.2883`。CSV 内当前最高 mAP50-95=`0.8431@ep32`，最近六轮 ep29–34 的 mAP50-95 在 `0.8381–0.8431` 间小幅波动。awake P/R/AP50/mAP50-95=`0.9147/0.9679/0.9703/0.8362`，drowsy=`0.9440/0.9676/0.9865/0.8492`，GT=`809/1081`。Stage 1 loss weights detection/FI/eye-mouth=`1/0/0`，因此 `FI_MAE=0.3033` 是未训练回归头的阶段读数，不能和完赛 FI 指标比较。19:52 复核时训练 PID 54646 仍活动，GPU 使用率 88%、显存约 5100 MiB，`last.pt` 存在，尚无 `best.pt`。当前读数为阶段快照，不能据此判断最终排名或收敛。
>
> **19:55:57 只读复核**：CSV 仍为 34 行、`last.pt` 仍为 ep34（文件时间 19:50:57 / 19:50:59），没有 ep35 完整落盘。WSL 训练 PID 54646 活跃，GPU 利用率 35%、显存 5046/8188 MiB，FI 仍未进入训练，因此 ep34 的 `FI_MAE=0.3033` 不作回归成绩。该读数保持阶段性，不进入完赛榜单。
>
> **ShuffleNetV2-x2.0 ep35 快照（2026-12-30 19:58）**：CSV、per-class 与 confusion matrix 于 19:58:04 更新，`results.png` 于 19:58:06、`last.pt` 于 19:58:07 更新。CSV 现有 35 行，checkpoint CPU metadata 确认 epoch=35，Stage 1 `detection_warmup` 35/40，尚无 `best.pt`。Train box/classification/total loss=`0.07255/0.10899/0.18154`，val P/R/mAP50/mAP50-95=`0.93325/0.96112/0.97940/0.84226`，val box/classification/FI/total loss=`0.11822/0.15238/0.05762/0.28789`，FI_MAE=`0.30253`。完整 CSV 的 mAP50-95 峰值仍为 `0.84311@ep32`。awake P/R/AP50/mAP50-95=`0.90751/0.97033/0.97016/0.83478`、GT=809，drowsy=`0.95899/0.95190/0.98863/0.84974`、GT=1,081。drowsy Recall 较 ep34 的 0.96762 回落到 0.95190，先作为阶段波动记录。Stage 1 FI 与 eye-mouth loss weights 为 0，FI_MAE 不代表已训练 FI 性能。19:58:58 WSL PID 54646 活跃，GPU 88%、5163/8188 MiB。results.png 标到 ep35、峰值标注 ep32，图面完整，FI_MAE 图例仍误标 `training`。confusion matrix 行归一化计数 awake `756/40/13`、drowsy `64/987/30`、background `45/46/0`，该跨类别匹配矩阵不替代按类 CSV Recall。当前仍属阶段快照，不进入完赛排名。
>
> **ShuffleNetV2-x2.0 ep36 快照（2026-12-30 20:06）**：CSV、per-class 与 confusion matrix 于 20:06:01 更新，`results.png` 于 20:06:03、`last.pt` 于 20:06:04。CSV 共 36 行，CPU checkpoint metadata 确认 epoch=36，Stage 1 `detection_warmup` 36/40，尚无 `best.pt`。Train box/classification/total loss=`0.07172/0.10980/0.18151`，val P/R/mAP50/mAP50-95=`0.93283/0.96883/0.97925/0.84232`，val box/classification/FI/total loss=`0.11873/0.15142/0.05754/0.28741`，FI_MAE=`0.30302`。全 36 行 CSV 的 mAP50-95 峰值仍为 `0.84311@ep32`。awake P/R/AP50/mAP50-95=`0.90878/0.97281/0.97028/0.83581`、GT=809，drowsy=`0.95688/0.96485/0.98823/0.84883`、GT=1,081。drowsy Recall 较 ep35 的 0.95190 回升到 0.96485。Stage 1 FI 与 eye-mouth loss weights 为 0，FI_MAE 不代表训练后的 FI 性能。20:06:06 WSL PID 54646 活跃，GPU 69%、5227/8188 MiB。results.png 标到 ep36、mAP 峰值标注 ep32，图面完整，FI_MAE 图例仍误标 `training`。混淆矩阵计数 awake `760/37/12`、drowsy `62/999/20`、background `44/54/0`，该跨类别匹配矩阵不代替 per-class CSV Recall。仍属阶段快照，不进入完赛榜单。
>
> **ShuffleNetV2-x2.0 ep37 快照（2026-12-30 20:14）**：CSV、per-class 与 confusion matrix 于 20:14:07 更新，`results.png` 于 20:14:08、`last.pt` 于 20:14:09。CSV 共 37 行，CPU checkpoint metadata 确认 epoch=37，Stage 1 `detection_warmup` 37/40，尚无 `best.pt`。Train box/classification/total loss=`0.07273/0.10761/0.18034`，val P/R/mAP50/mAP50-95=`0.92801/0.97053/0.97946/0.84330`，val box/classification/FI/total loss=`0.11803/0.15172/0.05751/0.28700`，FI_MAE=`0.30255`。全 37 行 CSV 确认 mAP50-95 新峰值=`0.84330@ep37`。awake P/R/AP50/mAP50-95=`0.90171/0.97528/0.97054/0.83854`、GT=809，drowsy=`0.95430/0.96577/0.98838/0.84807`、GT=1,081。Stage 1 FI 与 eye-mouth loss weights 为 0，FI_MAE 不代表已训练 FI 性能。20:14:58 WSL PID 54646 活跃，GPU 77%、5542/8188 MiB。results.png 标至 ep37 且准确标出新峰值，图面完整，FI_MAE 图例仍误标 `training`。混淆矩阵计数 awake `756/43/10`、drowsy `65/995/21`、background `54/56/0`，该跨类别匹配矩阵不代替 per-class CSV Recall。该数据为阶段快照，不进入完赛榜单。
> **ShuffleNet 15:28 复核补记**：15:28:51 时 `results.csv` 与 `last.pt` 仍是 ep2（更新时间 15:23:39/15:23:41），训练 PID 54640/54646 活跃，GPU 49%、显存 5275 MiB。ep3 尚未完整落盘，表中仍以 ep2 为最新阶段数据。

## 2. 内部消融实验（基于 `MobileOne-S2`）

- **目标**：`A0–A4` 单变量叠加验证结构增益（`A4=Full`, `Tiny` 减重 26.3%），`S1–S3` 单变量剥离验证 4-Stage 与多任务监督。

### 2A. 结构模块消融
| 编号 | 配置文件 (`configs/`) | Params (训练/部署) | 单变量改动 | 预期对比 | 状态 |
| :--- | :--- | :---: | :--- | :--- | :---: |
| **U0** | `ablation_u0_mobileone_s2_noskip.yaml` | 6.110M / 6.033M | `use_skip_connections: false` | 无 U-Net 跳接下界 (`A0 > U0`) | ⬜ |
| **A0** | `ablation_a0_mobileone_s2_nogate.yaml` | 6.188M / 6.112M | `skip_attention: false` | 普通 U-Net 无门控 (`A1 > A0`) | ⬜ |
| **A1** | `hifunet_detection_fi_mobileone_s2_staged.yaml` | 6.192M / 6.116M | `+ SkipAttentionGate (P2, P3)` | `A1 > A0` | ✅ |
| **A2** | `ablation_a2_mobileone_s2_dysample.yaml` | 6.205M / 6.128M | `+ DySample+ (LP, 4 groups, dynamic scope, P2–P4)` | `A2 ≥ A1`，同时核对 AP75 / 小目标 AP | ⬜ |
| **A3** | `ablation_a3_mobileone_s2_dysample_ca.yaml` | 6.208M / 6.131M | `+ CA (P2, P3) + SimAM (P2)` | `A3 ≥ A2` | ⬜ |
| **A4 (`Full`)** | `hifunet_full_staged.yaml` *(同 `ablation_a4`)* | 6.254M / 6.177M | `+ 双向融合（top-down concat、bottom-up FastNormalizedFusion）+ FI_CA + Uncertainty` | `A4 ≥ A3`，包效应，不单独归因 | ✅ Full 已完成 |
| **`Tiny`** | `hifunet_tiny_staged.yaml` | 4.564M / 4.511M | `Full + stage_depths: [2, 8, 6, 1]` | 轻量化最佳性价比 | ✅ 100 轮，mAP 0.8415，最低 FI MAE 0.0609 |

> **归因边界**：现有 A3 同时加入 CA 与 SimAM，因此只支持组合包对 A2 的比较，不能单独归因到 CA 或 SimAM。矩阵收口后若要报告单模块净收益，应在 A2 基础上补 CA-only 与 SimAM-only 两个控制组，再比较组合交互。

> **指标实现边界**：A2 计划检查的 `AP75` 与小目标 AP 目前没有进入项目评测输出。`engine/detection_metrics.py` 虽然按多个 IoU 阈值计算 AP，但当前只返回 AP50 与 AP50-95，代码没有按框面积划分 AP。矩阵一训练期间不改评测代码。启动矩阵二 A2 前应建立独立、可复核的辅助评测输出，并用同一实现重评 A1 和 A2，不改 `results.csv` 既有列结构。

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
| **C3** | 训练后量化 `PTQ` | `train` 校准集，先 `FP16` 后 `INT8` | 优先过 `FP16`，`INT8 ΔmAP ≤ 0.010` | `PTQ` 量化引擎 + 校准日志 | ⬜ |
| **C4** | 量化感知训练 `QAT` *(按需触发)* | 仅当 `INT8 PTQ ΔmAP > 0.010` 启动 | 微调后 `val` 达标，最终跑 `test` 集终测 | `QAT` 权重 + `test` 集终评 | ⬜ |

### 3B. ONNX 导出、算子审计与平台编译转换
> 固定静态输入 **`1×3×640×640`**，若 Parser 报错（重点排查 `DySample` 的 `GridSample` / `PixelShuffle`），二选一处理：**编写自定义算子插件** 或 **YAML 回退 `upsample_type: bilinear` 重训**。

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
| **E3** | 运行时优化 | 针对 `E2` 瓶颈项 | 预处理零拷贝 + 后处理/算子融合 + 并发流调优，`ΔmAP` 无恶化 | ⬜ |
| **R1** | 多种子统计复现 *(投稿要求)* | `A1 (S2)`, `Tiny`, `Full` | 补跑 `seed = 3407, 2026`（凑齐 `n = 3`），输出 `Mean ± SD` | ⬜ |
| **R2** | 定性图与最终交付包 | 暗光/侧脸/眼镜/小人脸样本 | 预测框 + 眼/口热图 + Grad-CAM，交付引擎、配置、环境与报告 | ⬜ |

---

## 5. 执行速查

```bash
# 在仓库根目录执行
conda activate DDD

# 0. 结构与参数自检
python test.py --config configs/hifunet_tiny_staged.yaml
python test.py --config configs/hifunet_full_staged.yaml

# 1. 矩阵一：12 组主对照（全部完赛，已移除 YOLO26n）
python train.py --config configs/hifunet_detection_fi_mobilenetv4_staged.yaml          # ✅† mAP50-95=0.7919 | FI_MAE=0.0788
python train.py --config configs/hifunet_detection_fi_emov2_5m_staged.yaml             # ✅ mAP50-95=0.7643 | FI_MAE=0.0689
python train.py --config configs/hifunet_detection_fi_efficientformerv2_s1_staged.yaml # ✅ mAP50-95=0.8373 | FI_MAE=0.0681 (91 ep)
python train.py --config configs/hifunet_detection_fi_repvit_m1_1_staged.yaml          # ✅ mAP50-95=0.8619 | FI_MAE=0.0619
python train.py --config configs/hifunet_detection_fi_mobileone_s2_staged.yaml         # ✅ mAP50-95=0.8657 | FI_MAE=0.0607
python train.py --config configs/hifunet_full_staged.yaml                            # ✅ mAP50-95=0.8325 | FI_MAE=0.0629
python train.py --config configs/hifunet_tiny_staged.yaml                            # ✅ 100 轮，mAP50-95=0.8415，FI_MAE=0.0609
python train.py --config configs/hifunet_detection_fi_mobileone_s1_staged.yaml         # ✅ 100 轮，mAP50-95=0.8636 (ep 99) | FI_MAE=0.0640 (ep 96)
python train.py --config configs/hifunet_detection_fi_mobilenetv3_large_staged.yaml # ✅ 100/100，ep100 P/R=.9463/.9739, mAP50=.9809, mAP50-95=.8572，FI_MAE=.0644@ep98，ep100=.0651
python train.py --config configs/hifunet_detection_fi_pvtv2_b0_staged.yaml             # ✅ 按配置早停 91/100，mAP50-95=0.8454@ep91，FI_MAE=0.0654@ep74，last=ep91，best=ep74
python train.py --config configs/hifunet_detection_fi_shufflenetv2_x2_0_staged.yaml    # ✅ 100/100，mAP50-95=0.8593@ep100，FI_MAE=0.0653@ep96，last=ep100，best=ep96
python train.py --config configs/hifunet_detection_fi_mnasnet1_3_staged.yaml           # ✅ 100/100，mAP50-95=0.8597@ep100，FI_MAE=0.0650@ep98，last=ep100，best=ep98

# 2. 矩阵二：内部消融实验（2A 结构消融 + 2B 训练与监督消融）
python train.py --config configs/ablation_a2_mobileone_s2_dysample.yaml              # ⬜ 单变量验证 DySample+ (fixed 权重)
python train.py --config configs/ablation_a3_mobileone_s2_dysample_ca.yaml           # ⬜ + CA (P2, P3) + SimAM (P2)
python train.py --config configs/ablation_a4_mobileone_s2_bifpn_uncertainty.yaml     # ⬜ + 双向 BiFPN + FI_CA + Uncertainty
python train.py --config configs/ablation_u0_mobileone_s2_noskip.yaml           # ⬜ use_skip_connections: false 证明 U-Net 跳接本身有效
python train.py --config configs/ablation_a0_mobileone_s2_nogate.yaml           # ⬜ skip_attention: false 证明语义门控有效
python train.py --config configs/ablation_s1_mobileone_s2_single_stage.yaml          # ⬜ 100 ep 单阶段对照 4-Stage
python train.py --config configs/ablation_s2_mobileone_s2_no_region_att.yaml         # ⬜ 关闭眼/口热图监督
python train.py --config configs/ablation_s3_mobileone_s2_det_only.yaml              # ⬜ 纯检测任务对照

# 3. 独立评测（矩阵一/二训练收口后，矩阵三/四命令依具体目标端侧板卡 TRT/RKNN/ATC/Pulsar2 确定）
python evaluate.py --config configs/hifunet_full_staged.yaml
```

| 配置开关组 | 核心键名 |
| :--- | :--- |
| **Backbone** | `model.backbone.name` / `stage_depths` / `widths` |
| **Upsample & Fusion** | `model.upsample_type` (`bilinear`\|`dysample`) / `upsample_levels` / `fusion_mode` (`concat`\|`weighted`) / `bidirectional_fusion` |
| **Attention** | `model.skip_attention` / `skip_attention_levels` / `coordinate_attention_levels` / `eca_levels` / `simam_levels` |
| **FI & Loss** | `model.with_fi` / `use_region_attention` / `fi_coordinate_attention` / `loss.weighting_mode` (`fixed`\|`uncertainty`) |

---

## 6. 导师路线指引（矩阵一收口后执行 · 长期记忆）

> **执行前提**：矩阵一 **12 组主对照已全部收口完赛**（已按决议移除 `YOLO26n` 骨干与配置）。**禁止覆盖 `v1.0-tiny-beats-full` 回滚点**，所有 `v2` 实验新建 YAML 与独立 `output_dir`。

```mermaid
flowchart LR
    M1C["矩阵一已收口<br/>12/12 完赛"] --> SUB["矩阵二做减法<br/>U0/A0/A2 + CA/SimAM拆分 + fixed vs uncertainty"]
    SUB --> V2["重建 Tiny-v2<br/>MobileOne-S1 底座 + 仅留正收益模块"]
    V2 --> ADD["零推理开销加法<br/>CIoU/EIoU · FGD蒸馏 · 按需PCGrad/GradNorm"]
    ADD --> EDGE["矩阵三–四收官<br/>多种子(n=3) · 量化 · ONNX · 真机测速"]
```

| 阶段 | 关键行动 | 判据 / 目标 | 对应证据 / 依据 |
| :--- | :--- | :--- | :--- |
| **1. 减法止血** | 跑 `U0 / A0 / A2`、拆 `CA-only / SimAM-only`、对照 `fixed` vs `uncertainty` | 定位 Stage 1（`ep40`）掉点 `-0.0456` 真凶，消除 `tr_tot=-3.25` 负漂移 | 矩阵二、`losses/multitask.py` |
| **2. 换底座重造** | 基于 **`MobileOne-S1 (3.839M, 0.8636)`** 派生 **`HiFUNet-Tiny-v2`** | 参数 `~3.85–4.0M`、`mAP50-95 ≥ 0.865`、`FI_MAE ≤ 0.060` | `S1` 比 `Tiny-v1` 轻 16% 且 `ep40` 高 `+0.0382` |
| **3. 精准加法** | 依次验证 `CIoU/EIoU`、`Neck` 初始化/学习率独立对照、`S2→Tiny-v2` `FGD` 蒸馏 | 零推理开销提升 `Precision` / 严格 IoU，`Full` 冲 `>0.8657 / <0.0607` | `losses/box.py`、`.paper/FGD` |
| **4. 统计与上板** | `seed=3407,2026`（`n=3`）+ `reparameterize()` + `PTQ/QAT` + 静态 ONNX + 同设备实测 | 同 `val` 核对 `ΔmAP` 后再测延迟与功耗 | 矩阵三、四（禁用参数量臆测速度） |

> **ShuffleNetV2-x2.0 ep91 只读复核（2026-12-31 01:30:30，北京时间）**：`results.csv` 共 91 行，ep91 为 Stage 4 `joint_finetune` 11/20。CSV、per-class 与 confusion matrix 于 01:26:51 更新，results.png 于 01:26:52，last.pt 于 01:26:54，best.pt 于 01:26:59。shell/train PID=`1041/1047` 仍活动，GPU=`75%`、显存=`5691/8188 MiB`。ep91 train box/classification/FI/eye/mouth/region-attention/total loss=`0.063134/0.094152/0.003836/0.010842/0.010665/0.010754/0.160588`，val P/R/mAP50/mAP50-95=`0.937269/0.967599/0.982663/0.853475`，val box/classification/FI/total loss=`0.111545/0.160325/0.005610/0.273553`，FI_MAE=`0.068272`。awake P/R/AP50/mAP50-95=`0.908152/0.977750/0.973553/0.851774`（GT/detections=`809/27,466`），drowsy=`0.966387/0.957447/0.991772/0.855177`（GT/detections=`1081/83,485`）。CSV 检测峰值与 Stage 4 最低 FI_MAE 均在 ep91，last/best 均为 ep91，早停计数 `0/10`。`results.png` 曲线、阶段背景和极值标记完整，FI_MAE 图例仍有误标。混淆矩阵计数 awake `768/32/9`、drowsy `60/998/23`、background `43/41/0`，分类别 Recall 以 CSV 为准。仍为未完赛阶段结果，MNASNet-1.3 需等当前训练结束。

> **ShuffleNetV2-x2.0 ep92 只读复核（2026-12-31 01:38，北京时间）**：`results.csv` 共 92 行，ep92 为 Stage 4 `joint_finetune` 12/20。CSV、per-class 与 confusion matrix 于 01:35:21 更新，results.png 于 01:35:22，last.pt 于 01:35:23，best.pt 于 01:35:24。shell/train PID=`1041/1047` 仍活动。ep92 train box/classification/FI/eye/mouth/region-attention/total loss=`0.061954/0.094342/0.003692/0.010697/0.010459/0.010578/0.159519`，val P/R/mAP50/mAP50-95=`0.946124/0.965274/0.983380/0.855362`，val box/classification/FI/total loss=`0.111387/0.154899/0.005813/0.268030`，FI_MAE=`0.068116`。awake P/R/AP50/mAP50-95=`0.935407/0.966625/0.976828/0.858178`（GT/detections=`809/27,372`），drowsy=`0.956841/0.963922/0.989932/0.852545`（GT/detections=`1081/82,592`）。当前 CSV mAP 峰值和 Stage 4 最低 FI_MAE 均为 ep92，last/best 元数据都为 ep92。`val/fi_mae` 早停 bad checks 按 `min_delta=0.001` 复算为 `1/10`，因为 ep92 相对 ep91 的改善未达到阈值。结果图已更新至 ep92，标题、阶段色块和峰值标注可见，FI MAE 图例仍误标为 `training`。混淆矩阵全局匹配计数为 awake `755/39/15`、drowsy `42/1019/20`、background `39/31/0`，按类 Recall 以 CSV 为准。模型未完赛，不进入完赛榜单，MNASNet-1.3 仍须等本组结束后再运行。

> **ShuffleNetV2-x2.0 ep93 只读复核（2026-12-31 01:45，北京时间）**：`results.csv` 共 93 行，ep93 为 Stage 4 `joint_finetune` 13/20。CSV 于 01:42:44 更新，results.png 于 01:42:45，last.pt 于 01:42:46，best.pt 仍为 ep92。shell/train PID=`1041/1047` 仍活动，GPU=`52%`、显存=`5475/8188 MiB`。ep93 train box/classification/FI/eye/mouth/region-attention/total loss=`0.060650/0.093780/0.003524/0.010442/0.010321/0.010381/0.157563`，val P/R/mAP50/mAP50-95=`0.947431/0.959883/0.984402/0.855892`，val box/classification/FI/total loss=`0.110405/0.153739/0.005606/0.265827`，FI_MAE=`0.068975`。awake P/R/AP50/mAP50-95=`0.921454/0.971570/0.976810/0.855427`（GT/detections=`809/28,258`），drowsy=`0.973409/0.948196/0.991994/0.856356`（GT/detections=`1081/82,563`）。mAP50-95 新峰值为 `0.855892@ep93`，FI_MAE 最低仍为 `0.068116@ep92`，故 last.pt=ep93、best.pt=ep92（FI）。相对 ep92，mAP50-95 增加约 `0.000530`，FI_MAE 增加约 `0.000859`，drowsy Recall 下降约 `0.015726`。早停 bad checks=`2/10`。目视检查结果曲线和混淆矩阵，图面完整并分别标出 mAP 峰值 ep93、FI 最低 ep92，FI MAE 图例仍误标为 `training`。混淆矩阵计数为 awake `773/24/12`、drowsy `53/995/33`、background `27/34/0`。它是跨类全局匹配口径，按类 Recall 仍以 CSV 为准。训练未完赛，不进入最终排名。MNASNet-1.3 仍需等本组结束后再运行。

> **ShuffleNetV2-x2.0 ep94 只读复核（2026-12-31 01:50，北京时间）**：`results.csv` 共 94 行，ep94 为 Stage 4 `joint_finetune` 14/20。CSV、confusion matrix 于 01:49:40 更新，results.png 于 01:49:41，last.pt 于 01:49:42，best.pt 仍为 ep92。PID `1041/1047` 仍活动，GPU `45%`、显存 `5457/8188 MiB`。ep94 train box/classification/FI/eye/mouth/region-attention/total loss=`0.058704/0.087619/0.003303/0.010368/0.010245/0.010306/0.149375`，val P/R/mAP50/mAP50-95=`0.943089/0.967439/0.982693/0.856407`，val box/classification/FI/total loss=`0.110071/0.153263/0.005766/0.265064`，FI_MAE=`0.068841`。awake P/R/AP50/mAP50-95=`0.925882/0.972806/0.975016/0.854056`（GT/detections=`809/25,697`），drowsy=`0.960295/0.962072/0.990370/0.858757`（GT/detections=`1081/80,020`）。mAP50-95 再创新高，FI 最低仍为 `0.068116@ep92`，所以 last.pt=ep94、best.pt=ep92（FI）。相对 ep93，mAP 增加约 `0.000515`、FI_MAE 改善约 `0.000133`，drowsy Recall 回升约 `0.013876`。早停 bad checks=`3/10`。已目视核对结果图与混淆矩阵。结果图标记 mAP 峰值 ep94、FI 最低 ep92，FI MAE 图例仍误标为 `training`。混淆矩阵计数 awake `759/40/10`、drowsy `43/1012/26`、background `48/31/0`。当前仍是阶段结果，不进完赛榜。MNASNet-1.3 等本组结束后再跑。

> **ShuffleNet 01:54:57 现场复查与 MNASNet CPU 门禁（Codex 主代理）**：前台 PID `1041/1047` 仍活动，GPU `51%`、显存 `5612/8188 MiB`。磁盘仍为 ep94/100，last.pt=ep94、best.pt=ep92，无 ep95 的完整 CSV/checkpoint 证据。MNASNet YAML 的完整模型 CPU `test.py` 640×640 前向通过，C2–C5 形状与 strides 正确，参数 `5,258,963`。预训练缓存可见。CUDA bfloat16 前向/反向仍待当前训练结束后检查，本轮没有启动 GPU 测试或第二组训练。

> **ShuffleNetV2-x2.0 ep95 只读复核（2026-12-31 01:58:44，北京时间）**：CSV 共 95 行，ep95 为 Stage 4 `joint_finetune` 15/20。CSV/per-class/混淆矩阵和 results.png 在 01:56 左右更新，last.pt 在 01:56、best.pt 在 01:57 更新。PID `1041/1047` 仍活动，GPU `76%`、显存 `5637/8188 MiB`。Train box/classification/FI/eye/mouth/region-attention/total loss=`0.057763/0.085687/0.003275/0.010336/0.010301/0.010318/0.146496`，val P/R/mAP50/mAP50-95=`0.944345/0.965896/0.983627/0.858540`，val box/classification/FI/total loss=`0.109753/0.154860/0.005434/0.266244`，FI_MAE=`0.067959`。awake P/R/AP50/mAP50-95=`0.925795/0.971570/0.976234/0.857833`（GT/detections=`809/24,111`），drowsy=`0.962894/0.960222/0.991020/0.859247`（GT/detections=`1081/76,706`）。CSV mAP 峰值与 Stage 4 FI 最低值均更新为 ep95，last.pt=best.pt=ep95。按源码和 `min_delta=0.001` 复算早停 bad checks=`4/10`。相较 ep94，mAP 上升 `0.002133`、FI_MAE 下降 `0.000883`。目视检查 results.png，图面完整且两项极值标在 ep95，FI_MAE 图例仍误写为 `training`。混淆矩阵全局匹配计数为 awake `760/35/14`、drowsy `43/1012/26`、background `46/31/0`，按类 Recall 以 CSV 为准。训练未完赛，不能进入最终排名。

> **ShuffleNetV2-x2.0 ep96 只读复核（2026-12-31 02:05:48，北京时间）**：CSV 共 96 行，ep96 为 Stage 4 `joint_finetune` 16/20。相关结果于 02:03 左右落盘。PID `1041/1047` 仍活动，GPU `78%`、显存 `5566/8188 MiB`。Train box/classification/FI/eye/mouth/region-attention/total loss=`0.055836/0.090776/0.003340/0.010161/0.010000/0.010080/0.149630`，val P/R/mAP50/mAP50-95=`0.944722/0.968057/0.983721/0.859089`，val box/classification/FI/total loss=`0.109452/0.152409/0.005216/0.263425`，FI_MAE=`0.065304`。awake P/R/AP50/mAP50-95=`0.923798/0.974042/0.976327/0.859322`（GT/detections=`809/23,786`），drowsy=`0.965645/0.962072/0.991115/0.858857`（GT/detections=`1081/76,481`）。CSV mAP 峰值与 Stage 4 FI 最低值均为 ep96，last.pt=best.pt=ep96。早停 bad checks 由 ep95 的 `4/10` 重置至 `0/10`。目视检查 results.png，曲线和阶段区间完整，两个极值都标在 ep96，FI_MAE 图例仍误写为 `training`。混淆矩阵全局匹配计数为 awake `765/33/11`、drowsy `48/1009/24`、background `40/35/0`。模型仍在训练，不能纳入完赛榜单。

> **ShuffleNetV2-x2.0 ep97 只读复核（2026-12-31 02:11:30，北京时间）**：CSV 共 97 行，ep97 为 Stage 4 `joint_finetune` 17/20。PID `1041/1047` 仍活动，GPU `78%`、显存 `5573/8188 MiB`。Train box/classification/FI/eye/mouth/region-attention/total loss=`0.055440/0.085495/0.003126/0.010167/0.010038/0.010103/0.143893`，val P/R/mAP50/mAP50-95=`0.945146/0.967124/0.983661/0.858676`，val box/classification/FI/total loss=`0.109465/0.152953/0.005449/0.264053`，FI_MAE=`0.066169`。awake P/R/AP50/mAP50-95=`0.937650/0.966625/0.977197/0.859375`（GT/detections=`809/23,187`），drowsy=`0.952641/0.967623/0.990126/0.857976`（GT/detections=`1081/76,650`）。CSV mAP 峰值和 Stage 4 FI 最低仍为 ep96，last.pt=ep97、best.pt=ep96。FI 早停 bad checks=`1/10`。ep97 相较 ep96 mAP 下降 `0.000414`、FI_MAE 上升 `0.000864`、drowsy Recall 上升 `0.005550`。目视检查曲线和混淆矩阵，两个极值仍标记在 ep96，FI_MAE 图例仍误写为 `training`。混淆矩阵计数 awake `753/41/15`、drowsy `37/1019/25`、background `44/38/0`。模型未完赛。

> **ShuffleNetV2-x2.0 ep98 只读复核（2026-12-31 02:18:50，北京时间）**：CSV 共 98 行，ep98 为 Stage 4 `joint_finetune` 18/20。PID `1041/1047` 仍活动，GPU `33%`、显存 `5517/8188 MiB`。Train box/classification/FI/eye/mouth/region-attention/total loss=`0.055185/0.085192/0.003069/0.010134/0.010063/0.010098/0.143317`，val P/R/mAP50/mAP50-95=`0.945002/0.966665/0.983374/0.857986`，val box/classification/FI/total loss=`0.108934/0.152588/0.005393/0.263140`，FI_MAE=`0.066064`。awake P/R/AP50/mAP50-95=`0.927896/0.970334/0.975974/0.857644`（GT/detections=`809/23,784`），drowsy=`0.962107/0.962997/0.990773/0.858327`（GT/detections=`1081/76,475`）。last.pt=ep98、best.pt=ep96，mAP 峰值和 Stage 4 FI 最低值均仍在 ep96。早停 bad checks=`2/10`。ep98 相对 ep97 mAP 下降约 `0.000690`、FI_MAE 改善约 `0.000105`。图件完整且极值点仍标 ep96，FI_MAE 图例误标仍存在。混淆矩阵计数 awake `759/37/13`、drowsy `46/1010/25`、background `41/35/0`。模型未完赛。

> **ShuffleNetV2-x2.0 ep99 只读复核（2026-12-31 02:26:36，北京时间）**：CSV 共 99 行，ep99 为 Stage 4 `joint_finetune` 19/20。PID `1041/1047` 仍活动，GPU `71%`、显存 `5441/8188 MiB`。Train box/classification/FI/eye/mouth/region-attention/total loss=`0.055704/0.085552/0.003041/0.009980/0.009958/0.009969/0.144162`，val P/R/mAP50/mAP50-95=`0.949378/0.963424/0.983574/0.859126`，val box/classification/FI/total loss=`0.108518/0.152643/0.005375/0.262774`，FI_MAE=`0.066051`。awake P/R/AP50/mAP50-95=`0.933174/0.966625/0.975916/0.857604`（GT/detections=`809/23,861`），drowsy=`0.965581/0.960222/0.991233/0.860648`（GT/detections=`1081/77,040`）。mAP50-95 刷新至 `0.85912595@ep99`，Stage 4 FI_MAE 最低仍为 `0.06530416@ep96`。last.pt=ep99、best.pt=ep96，早停 bad checks=`3/10`。ep99 相对 ep98 mAP 上升约 `0.001140`、FI_MAE 改善约 `0.000013`。目视检查结果图与混淆矩阵，mAP 峰值标 ep99、FI 最低 ep96，FI_MAE 图例仍误标为 `training`。混淆矩阵计数为 awake `758/34/17`、drowsy `41/1015/25`、background `39/26/0`。训练尚未完赛。

> **ShuffleNetV2-x2.0 完赛复核（2026-12-31 02:35，北京时间）**：按配置路径核验 `.data/runs/fatigue_hifunet_shufflenetv2_x2_0_staged_100ep/hifunet_detection_fi/`，`results.csv` 共 100 行，末行 ep100、Stage 4 `joint_finetune` 20/20。原训练 PID `1047` 已退出，父交互 shell `1041` 留在前台，未观察到其他 `train.py` 进程。ep100 train box/classification/FI/eye/mouth/region-attention/total loss=`0.055049/0.084480/0.003074/0.010041/0.010052/0.010046/0.142460`。Val P/R/mAP50/mAP50-95=`0.948498/0.963886/0.983567/0.859338`，val box/classification/FI/total loss=`0.109083/0.152686/0.005308/0.263362`，FI_MAE=`0.066021`。Awake P/R/AP50/mAP50-95=`0.933174/0.966625/0.976294/0.858697`（GT/detections=`809/23,428`），drowsy=`0.963822/0.961147/0.990841/0.859980`（GT/detections=`1081/76,524`）。CSV 全组 mAP50-95 峰值为 `0.85933827@ep100`，Stage 4 最低 FI_MAE 为 `0.06530416@ep96`。`last.pt=ep100`，其 metadata 的 `best_epoch=96`，`best.pt=ep96`，保留的是 FI 目标下的 best checkpoint，故与检测 mAP 峰值轮次不同。ep100 FI_MAE 相对 ep96 回升 `0.000717`，小于早停 `min_delta=0.001`，按配置计数为 `4/10`，100 轮计划正常完成。`results.png` 标出 mAP 峰值 ep100 与 FI 最低 ep96，画布完整，但 FI_MAE 面板验证曲线图例仍误写 `training`。混淆矩阵全局匹配计数为 awake `756/36/17`、drowsy `43/1011/27`、background `39/31/0`，分类别 Recall 以 `per_class_metrics.csv` 为准。02:35:57 GPU 利用率 `29%`、显存 `2990/8188 MiB`，Compute Apps 未列出训练进程。本轮按用户要求暂停，下一项必跑 MNASNet-1.3 尚未启动，CUDA bfloat16 前后向门禁待下次接续。

> **MNASNet-1.3 启动与 CUDA 门禁（2026-12-31 02:45:49，北京时间）**：在可见 Windows Terminal 窗口 `HiFUNet Matrix 1 - MNASNet-1.3` 中按既定 YAML 启动训练，WSL launcher/train PID=`6559/6566`。输出目录为 `.data/runs/fatigue_hifunet_mnasnet1_3_staged_100ep/hifunet_detection_fi/`，02:45:49 已写入 `labels.jpg`、`box_distribution.png`、`batch_000.png` 与 `batch_001.png`，尚无首个完整 epoch 的 `results.csv` 或 checkpoint。此时 train PID 活跃、GPU=`77%`、显存=`6296/8188 MiB`，属于启动/首轮阶段，不能报告训练指标。启动前在 DDD 环境完成 MNASNet 640×640 batch=1 CUDA bfloat16 全模型 forward/backward 门禁，`pretrained_loaded=True`、18 个浮点输出均有限、264 个参数张量有有限梯度（其中 backbone 156 个，非零）、峰值显存约 `551.5 MiB`。原先 CPU `test.py` 结构门禁也通过，完整模型参数为 `5,258,963`。目前不运行并行 GPU 检查，等第一条完整 CSV/checkpoint 后继续记录分阶段指标。

> **MNASNet-1.3 首轮验证中间状态（2026-12-31 02:53:46，北京时间）**：同一 train PID `6566` 仍活跃，elapsed `11:52`，运行目录新增 `val_batch_000_labels.png`、`val_batch_000_pred.png`、`val_batch_001_labels.png`、`val_batch_001_pred.png`，但 `results.csv` 和 `last.pt` 仍不存在。GPU=`28%`、显存=`3549/8188 MiB`。当前只是首轮 validation 可视化落盘证据，不能把它记作 ep1 完成或填写任何指标。CBAM 深读属于矩阵二核心消融之后的研究候选，不变更当前矩阵执行顺序。

> **MNASNet-1.3 ep27 只读复核（2026-12-31 06:17 CST）**：配置对应 run 的 `results.csv` 有 27 行，最新持久化 ep27/100、Stage 1 `detection_warmup`，`last.pt` metadata epoch=27，`best.pt` 尚不存在。ep27 train box/classification/total loss=`0.078242/0.117158/0.195400`，train FI/eye/mouth/region-attention loss 均为 0。Val P/R/mAP50/mAP50-95=`0.927327/0.970988/0.980943/0.845549`，val box/classification/FI loss/total loss=`0.115034/0.155974/0.054610/0.287391`，FI_MAE=`0.297432`。CSV 当前 mAP50-95 峰值=`0.845549@ep27`。Awake P/R/AP50/mAP50-95=`0.928235/0.975278/0.979907/0.848874`（GT/detections=`809/24,155`），drowsy=`0.926418/0.966698/0.981980/0.842223`（GT/detections=`1081/39,070`）。ep1→27 mAP50-95 增加 `0.445028`，训练 total loss 从 `2.163582` 降至 `0.195400`。Stage 1 的 FI/眼口权重为 0，FI_MAE 仍是未训练读数，不进入回归比较。results.csv/per-class/混淆矩阵/results.png/last.pt 最后于 06:11:26–28 左右更新，06:16:15–18 又生成下一轮验证 batch 图，尚无 ep28 完整 CSV。06:17:36 train PID `6566` 活跃，elapsed 约 `3:42`，GPU `29%`、显存 `6193/8188 MiB`。PID `6661`、`6685`、`6897`、`6898` 都是 PID `6566` 的子进程，没有第二个独立训练主进程。目视检查 results.png 曲线完整，mAP 峰值标注 ep27，FI_MAE 面板将验证曲线图例误标为 `training`。混淆矩阵计数为 awake `745/57/7`、drowsy `46/1015/20`、background `59/56/0`，类别指标以 per-class CSV 为准。该组仍未完赛，不进入最终榜单。

> **MNASNet-1.3 ep29 只读复核（2026-12-31 06:25 CST）**：`results.csv` 有 29 行，最新 ep29/100、Stage 1 `detection_warmup`，`last.pt` metadata epoch=29，`best.pt` 尚不存在。ep29 train box/classification/total loss=`0.073193/0.111550/0.184743`，train FI/eye/mouth/region-attention loss=`0/0/0/0`。Val P/R/mAP50/mAP50-95=`0.923874/0.969449/0.982022/0.844907`，val box/classification/FI loss/total loss=`0.114832/0.152170/0.054521/0.283358`，FI_MAE=`0.297465`。CSV mAP50-95 峰值仍为 `0.845549@ep27`。Awake P/R/AP50/mAP50-95=`0.913395/0.977750/0.978424/0.845617`（GT/detections=`809/21,220`），drowsy=`0.934353/0.961147/0.985619/0.844197`（GT/detections=`1081/32,997`）。相较 ep27，当前 mAP50-95 低 `0.000641`，P/R 仍在 `0.923874/0.969449`。Stage 1 FI 权重为 0，FI_MAE 不作回归成绩。结果图与混淆矩阵在 06:25:18–20 更新并目视检查，曲线标出 mAP 峰值 ep27，FI_MAE 面板验证图例误标为 `training`，混淆矩阵计数为 awake `747/51/11`、drowsy `61/998/22`、background `58/63/0`，分类别 Recall 以 per-class CSV 为准。06:25:45 train PID `6566` 仍活动，GPU=`80%`、显存=`6117/8188 MiB`，训练未完赛。

> **Matrix 1 ep29 同轮过程对照（2026-12-31 06:31 CST）**：数据直接从当前 run 目录各 `results.csv` 的 epoch=29 行读取。纳入 11 组已有记录且可核对配置的实验，均是 Stage 1 `detection_warmup`，YAML 共用 seed `42`、640 输入、batch `6`、100 轮及相同四阶段。MobileNetV4 因 checkpoint 与当前 YAML 的关联未解决而暂不纳入同协议排序，YOLO26n 尚无训练行。
>
> | ep29 排位快照 | P | R | mAP50-95 |
> | :--- | ---: | ---: | ---: |
> | MobileOne-S2 | 0.930994 | 0.975621 | 0.848447 |
> | MNASNet-1.3 | 0.923874 | 0.969449 | 0.844907 |
> | MobileOne-S1 | 0.931591 | 0.968831 | 0.843937 |
> | RepViT-M1.1 | 0.918921 | 0.974393 | 0.843546 |
> | ShuffleNetV2-x2.0 | 0.928984 | 0.965736 | 0.838115 |
> | MobileNetV3-Large | 0.923835 | 0.975318 | 0.836387 |
> | PVTv2-B0 | 0.884448 | 0.967898 | 0.825682 |
> | EfficientFormerV2-S1 | 0.914628 | 0.971765 | 0.823170 |
> | HiFUNet-Tiny | 0.873435 | 0.948304 | 0.801212 |
> | HiFUNet-Full | 0.859821 | 0.945369 | 0.785916 |
> | EMOv2-5M | 0.772474 | 0.841043 | 0.683909 |
>
> 该表用于同轮检测学习轨迹，MNASNet 当前快照排在第二，距 S2 `0.003540`，高于 S1 `0.000970`。Stage 1 的 FI loss weight 为 0，故省略 FI_MAE。不能把这张快照当作矩阵完赛榜单。06:30:54 MNASNet 原前台 PID `6559/6566` 仍活动，磁盘最新完整 ep29、last.pt 时间 06:25:21，GPU `27%`、显存 `6044/8188 MiB`。

> **Matrix 1 ep30 同轮过程对照（2026-12-31 06:32 CST）**：重新从 11 组 run 的 `results.csv` 逐行读取 epoch=30，核对各 YAML 的 seed `42`、640 输入、batch `6`、Stage 1 轮次和 `40/10/30/20` 四阶段配置。MobileNetV4 仍因 checkpoint/YAML 溯源问题排除，YOLO26n 尚无训练记录。以下均为 Stage 1 检测热身快照，FI_MAE 不参与横向排序。
>
> | ep30 轨迹 | P | R | mAP50 | mAP50-95 |
> | :--- | ---: | ---: | ---: | ---: |
> | MobileOne-S2 | 0.940723 | 0.972228 | 0.981863 | 0.849679 |
> | MobileOne-S1 | 0.931433 | 0.967910 | 0.980453 | 0.845698 |
> | RepViT-M1.1 | 0.917904 | 0.969600 | 0.980077 | 0.845535 |
> | MNASNet-1.3 *(ongoing)* | 0.935820 | 0.962204 | 0.979659 | 0.841831 |
> | ShuffleNetV2-x2.0 | 0.933414 | 0.962969 | 0.978994 | 0.839532 |
> | MobileNetV3-Large | 0.925117 | 0.973001 | 0.977577 | 0.836536 |
> | EfficientFormerV2-S1 | 0.910779 | 0.967439 | 0.974537 | 0.826978 |
> | PVTv2-B0 | 0.904896 | 0.962499 | 0.972974 | 0.825746 |
> | HiFUNet-Tiny | 0.879578 | 0.952777 | 0.956541 | 0.804086 |
> | HiFUNet-Full | 0.865830 | 0.943216 | 0.949667 | 0.785633 |
> | EMOv2-5M | 0.765225 | 0.842104 | 0.872618 | 0.684871 |
>
> MNASNet 在 ep30 同轮轨迹中排第 4，mAP50-95 为 `0.841831`，较 ep29 的 `0.844907` 低 `0.003077`，但全程峰值仍为 `0.845549@ep27`。该位置表示当前单次训练的学习轨迹，不能解释为收敛表现或完赛名次。
>
> **MNASNet ep30 现场（06:32:36 CST）**：`results.csv` 与 per-class、混淆矩阵于 06:32:10 更新，`last.pt` 于 06:32:12 更新到 ep30/100，仍为 Stage 1 `detection_warmup 30/40`，`best.pt` 尚未生成。ep30 train box/classification/total loss=`0.071609/0.111771/0.183380`，train FI/eye/mouth/region-attention loss 均为 0。Val P/R/mAP50/mAP50-95=`0.935820/0.962204/0.979659/0.841831`，val box/classification/FI loss/total loss=`0.116923/0.157325/0.054388/0.290564`，FI_MAE=`0.296767`（Stage 1 FI loss weight=0，不是训练后的回归成绩）。Awake P/R/AP50/mAP50-95=`0.915607/0.978986/0.976253/0.843288`，drowsy=`0.956034/0.945421/0.983064/0.840373`。混淆矩阵计数 awake `769/29/11`、drowsy `57/994/30`、background `39/46/0`。results.png 已目视检查并正确标注 mAP 峰值 ep27，FI_MAE 面板图例仍将验证曲线标为 training。训练 launcher/train PID `6559/6566` 仍活动，GPU `77%`、显存 `6086/8188 MiB`。
>
> **Matrix 1 ep31 同轮过程对照（2026-12-31 06:39 CST）**：同样直接读取 11 组 run 的 epoch=31 CSV 行，协议字段与 ep30 检查一致，全部仍是 Stage 1 `detection_warmup`。以下按 mAP50-95 排序，FI_MAE 在该阶段不用于比较。
>
> | ep31 轨迹 | P | R | mAP50 | mAP50-95 |
> | :--- | ---: | ---: | ---: | ---: |
> | MobileOne-S2 | 0.939687 | 0.974234 | 0.982799 | 0.851558 |
> | MNASNet-1.3 *(ongoing)* | 0.936013 | 0.970689 | 0.980936 | 0.845340 |
> | RepViT-M1.1 | 0.917542 | 0.970992 | 0.980544 | 0.844658 |
> | MobileOne-S1 | 0.928611 | 0.970374 | 0.978284 | 0.844501 |
> | ShuffleNetV2-x2.0 | 0.929257 | 0.969449 | 0.979077 | 0.840967 |
> | MobileNetV3-Large | 0.929612 | 0.976861 | 0.978897 | 0.837329 |
> | PVTv2-B0 | 0.904802 | 0.963583 | 0.973415 | 0.826384 |
> | EfficientFormerV2-S1 | 0.914062 | 0.969293 | 0.973732 | 0.825654 |
> | HiFUNet-Tiny | 0.873984 | 0.954476 | 0.957425 | 0.807567 |
> | HiFUNet-Full | 0.868790 | 0.942749 | 0.950658 | 0.787375 |
> | EMOv2-5M | 0.774115 | 0.842120 | 0.871636 | 0.686816 |
>
> MNASNet ep31 轨迹排第 2，较 ep30 回升 `0.003509`，距其 ep27 峰值仅 `0.000209`，在单轮轨迹中高于 S1 `0.000839`、RepViT `0.000681`，低于 S2 `0.006219`。ep30 曾排第 4，显示单轮顺位会波动，不代表最终强弱。06:39:50 检查时 launcher/train PID=`6559/6566` 活跃，GPU=`69%`、显存=`6056/8188 MiB`。
>
> **MNASNet ep31 现场**：`results.csv`/per-class/混淆矩阵于 06:38:33 更新，`last.pt` 于 06:38:35 更新，用 CPU 只读加载 checkpoint 验证 metadata epoch=31、`best_epoch=None`，未使用 CUDA。当前为 Stage 1 `detection_warmup 31/40`。Train box/classification/total loss=`0.072185/0.111502/0.183687`，train FI/eye/mouth/region-attention loss 均为 0。Val P/R/mAP50/mAP50-95=`0.936013/0.970689/0.980936/0.845340`，val box/classification/FI loss/total loss=`0.114668/0.154554/0.054484/0.285566`，FI_MAE=`0.297014`（Stage 1 FI 权重为 0）。Awake P/R/AP50/mAP50-95=`0.918108/0.983931/0.976965/0.844770`，drowsy=`0.953917/0.957447/0.984908/0.845910`。相较 ep30，drowsy Recall 回升 `0.012026`，仍只作为本次轨迹观察。混淆矩阵计数 awake `763/40/6`、drowsy `57/1001/23`、background `47/44/0`。results.png 已检查，mAP 峰值标记 ep27，FI_MAE 验证图例误标为 training。训练保持只读。

> **MNASNet ep32 同轮过程快照（2026-12-31 06:46 CST）**：按 11 组真实 `results.csv` 的 ep32 行排序，协议为 seed `42`、640 输入、batch `6`、4-Stage，MobileNetV4 因 checkpoint/YAML 溯源问题不纳入，YOLO26n 没有训练结果。以下都是 Stage 1 `detection_warmup` 轨迹值，FI_MAE 不作横比。
>
> | ep32 轨迹 | P | R | mAP50 | mAP50-95 |
> | :--- | ---: | ---: | ---: | ---: |
> | MobileOne-S2 | 0.946795 | 0.970836 | 0.982664 | 0.852865 |
> | MNASNet-1.3 *(ongoing)* | 0.930648 | 0.972850 | 0.981923 | 0.847805 |
> | RepViT-M1.1 | 0.924618 | 0.972535 | 0.982009 | 0.847590 |
> | MobileOne-S1 | 0.930717 | 0.971757 | 0.980595 | 0.845778 |
> | ShuffleNetV2-x2.0 | 0.935723 | 0.962188 | 0.979127 | 0.843111 |
> | MobileNetV3-Large | 0.929414 | 0.974234 | 0.978095 | 0.840130 |
> | PVTv2-B0 | 0.898807 | 0.962965 | 0.973613 | 0.829006 |
> | EfficientFormerV2-S1 | 0.918337 | 0.971450 | 0.975210 | 0.827131 |
> | HiFUNet-Tiny | 0.877479 | 0.954018 | 0.957407 | 0.807573 |
> | HiFUNet-Full | 0.868223 | 0.945835 | 0.950129 | 0.789615 |
> | EMOv2-5M | 0.765920 | 0.839197 | 0.870423 | 0.685921 |
>
> MNASNet 当前同轮排第 2，mAP50-95 `0.847805` 创本次运行新峰值，超过此前 ep27 峰值 `0.845549`，距 S2 `0.005060`，高于 RepViT `0.000215`、S1 `0.002027`。ep30、ep31、ep32 顺位为第 4、第 2、第 2，仍属单轮波动中的阶段性轨迹。
>
> **MNASNet ep32 现场**：`results.csv`、per-class 和混淆矩阵于 06:45:50 更新，`last.pt` 于 06:45:52 更新，CPU 只读 checkpoint metadata=epoch 32、`best_epoch=None`，未使用 CUDA。Stage 1 `detection_warmup 32/40`。Train box/classification/total loss=`0.067862/0.109368/0.177229`，train FI/eye/mouth/region-attention loss 均为 0。Val P/R/mAP50/mAP50-95=`0.930648/0.972850/0.981923/0.847805`，val box/classification/FI loss/total loss=`0.114469/0.156560/0.054484/0.287374`，FI_MAE=`0.297040`（Stage 1 FI 权重为 0）。Awake P/R/AP50/mAP50-95=`0.909920/0.986403/0.979995/0.850274`，drowsy=`0.951376/0.959297/0.983852/0.845336`。混淆矩阵计数 awake `769/34/6`、drowsy `62/998/21`、background `46/58/0`。results.png 标出新峰值 ep32，FI_MAE 图例仍将验证曲线写为 training。06:46:51 前台 PID `6559/6566` 仍活动，GPU `49%`、显存 `6165/8188 MiB`。

> **MNASNet ep33 同轮过程快照（2026-12-31 06:53 CST）**：从 11 组 run 的真实 `results.csv` 读取 ep33 行，确认同为 seed `42`、640 输入、batch `6`、4-Stage、Stage 1 `detection_warmup`。MobileNetV4 因 checkpoint/YAML 溯源未完成而不纳入，YOLO26n 尚无训练结果。
>
> | ep33 轨迹 | P | R | mAP50 | mAP50-95 |
> | :--- | ---: | ---: | ---: | ---: |
> | MobileOne-S2 | 0.940859 | 0.976702 | 0.983112 | 0.854583 |
> | MNASNet-1.3 *(ongoing)* | 0.934712 | 0.963890 | 0.981051 | 0.848691 |
> | MobileOne-S1 | 0.926533 | 0.976698 | 0.980307 | 0.846843 |
> | RepViT-M1.1 | 0.922265 | 0.972997 | 0.982337 | 0.845968 |
> | ShuffleNetV2-x2.0 | 0.934298 | 0.962184 | 0.978695 | 0.840320 |
> | MobileNetV3-Large | 0.933156 | 0.971303 | 0.977871 | 0.837499 |
> | PVTv2-B0 | 0.896860 | 0.965126 | 0.973626 | 0.829878 |
> | EfficientFormerV2-S1 | 0.909743 | 0.973923 | 0.975845 | 0.826796 |
> | HiFUNet-Tiny | 0.885145 | 0.951537 | 0.958810 | 0.807219 |
> | HiFUNet-Full | 0.862383 | 0.947227 | 0.952699 | 0.791126 |
> | EMOv2-5M | 0.774433 | 0.853703 | 0.875938 | 0.689301 |
>
> MNASNet ep33 mAP50-95=`0.848691`，较 ep32 再增 `0.000886`，连续两轮创新高，同轮高于 MobileOne-S1 `0.001849`、RepViT `0.002723` 和 ShuffleNet `0.008371`，仍低于 S2 `0.005892`。这只是各组在当前 epoch 的检测轨迹比较。
>
> **MNASNet ep33 现场**：`results.csv` 与分类别、混淆矩阵于 06:52:18 更新，`last.pt` 于 06:52:20 更新，CPU 只读 checkpoint metadata=epoch 33、`best_epoch=None`。Stage 1 `detection_warmup 33/40`。Train box/classification/total loss=`0.069987/0.108346/0.178333`，train FI/eye/mouth/region-attention loss 均为 0。Val P/R/mAP50/mAP50-95=`0.934712/0.963890/0.981051/0.848691`，val box/classification/FI loss/total loss=`0.113162/0.155097/0.054460/0.284596`，FI_MAE=`0.297386`（Stage 1 FI 权重为 0）。Awake P/R/AP50/mAP50-95=`0.926800/0.970334/0.979824/0.849038`，drowsy=`0.942623/0.957447/0.982277/0.848345`。混淆矩阵计数 awake `753/44/12`、drowsy `49/1006/26`、background `45/48/0`。results.png 标出 mAP 峰值 ep33，FI_MAE 验证图例仍显示 training。06:53:27 前台 PID `6559/6566` 活动，GPU `92%`、显存 `6147/8188 MiB`。

> **MNASNet ep34 同轮轨迹与现场（2026-12-31 07:01 CST）**。从 11 组真实 `results.csv` 提取 ep34 行，均属 Stage 1 `detection_warmup`。协议核验沿用矩阵既有 seed 42、640 输入、batch 6 与四阶段设置。MobileNetV4 因 checkpoint/YAML 溯源未完成而排除，YOLO26n 尚无训练行。
>
> | ep34 轨迹 | P | R | mAP50 | mAP50-95 |
> | :--- | ---: | ---: | ---: | ---: |
> | MobileOne-S2 | 0.939543 | 0.975310 | 0.983395 | 0.854857 |
> | RepViT-M1.1 | 0.921732 | 0.970071 | 0.982062 | 0.850275 |
> | MNASNet-1.3 | 0.933520 | 0.964975 | 0.981049 | 0.848105 |
> | MobileOne-S1 | 0.922556 | 0.971291 | 0.979853 | 0.846917 |
> | ShuffleNetV2-x2.0 | 0.929381 | 0.967742 | 0.978365 | 0.842702 |
> | MobileNetV3-Large | 0.935553 | 0.971769 | 0.977368 | 0.839531 |
> | PVTv2-B0 | 0.902422 | 0.963272 | 0.972961 | 0.829609 |
> | EfficientFormerV2-S1 | 0.908967 | 0.969600 | 0.975699 | 0.828014 |
> | HiFUNet-Tiny | 0.883724 | 0.949221 | 0.957591 | 0.805686 |
> | HiFUNet-Full | 0.865064 | 0.943973 | 0.951099 | 0.790622 |
> | EMOv2-5M | 0.772157 | 0.854477 | 0.877648 | 0.690481 |
>
> MNASNet ep34 mAP50-95=`0.848105`，低于 ep33 峰值 `0.000586`，同轮第 3，低于 S2 `0.006752`、RepViT `0.002170`，高于 S1 `0.001188`。这是阶段轨迹快照，不代表完赛排名。
>
> **MNASNet ep34 现场**。`results.csv` 共 34 个数据行（含表头共 35 行），`last.pt` CPU metadata=`epoch 34, best_epoch=None`，`best.pt` 尚无。CSV/per-class/confusion matrix 于 06:58:53 左右更新，`results.png` 于 06:58:54、`last.pt` 于 06:58:56 更新。Train box/classification/FI/eye/mouth/region-attention/total loss=`0.066716/0.105486/0/0/0/0/0.172202`。Val P/R/mAP50/mAP50-95=`0.933520/0.964975/0.981049/0.848105`，val box/classification/FI/total loss=`0.112897/0.155959/0.054460/0.285205`，FI_MAE=`0.297171`。Stage 1 FI 权重为 0，FI_MAE 仅作阶段记录。
>
> Awake P/R/AP50/mAP50-95=`0.918510/0.975278/0.977688/0.848313`（GT/detections=`809/19,058`），drowsy=`0.948529/0.954672/0.984410/0.847898`（GT/detections=`1081/27,673`）。相较 ep33，mAP50-95 降 `0.000586`，Recall 升 `0.001085`。结果图的 mAP 峰值仍标注 ep33，FI_MAE 验证图例仍误写 `training`。混淆矩阵计数 awake `760/39/10`、drowsy `56/998/27`、background `43/51/0`，标签与坐标完整。07:01:02 前台 PID `6559/6566` 活跃，GPU `79%`、显存 `6135/8188 MiB`。ep35 尚未形成完整 CSV 行，不报告其训练指标。

> **MNASNet ep35 同轮轨迹与现场（2026-12-31 07:06 CST）**。从 11 组真实 `results.csv` 读取 ep35 行，全部为 Stage 1 `detection_warmup`。协议沿用矩阵既有 seed 42、640 输入、batch 6 与四阶段配置。MobileNetV4 因 checkpoint/YAML 溯源未完成而排除，YOLO26n 尚无训练行。
>
> | ep35 轨迹 | P | R | mAP50 | mAP50-95 |
> | :--- | ---: | ---: | ---: | ---: |
> | MobileOne-S2 | 0.942483 | 0.973616 | 0.983533 | 0.853747 |
> | MNASNet-1.3 | 0.934204 | 0.966829 | 0.981318 | 0.849506 |
> | RepViT-M1.1 | 0.924910 | 0.968831 | 0.981122 | 0.846973 |
> | MobileOne-S1 | 0.927993 | 0.970992 | 0.979695 | 0.846738 |
> | ShuffleNetV2-x2.0 | 0.933254 | 0.961115 | 0.979396 | 0.842262 |
> | MobileNetV3-Large | 0.931653 | 0.971303 | 0.978910 | 0.839734 |
> | PVTv2-B0 | 0.906702 | 0.963117 | 0.974535 | 0.830003 |
> | EfficientFormerV2-S1 | 0.913291 | 0.970374 | 0.975243 | 0.826517 |
> | HiFUNet-Tiny | 0.879190 | 0.949843 | 0.958172 | 0.808368 |
> | HiFUNet-Full | 0.870052 | 0.946916 | 0.950928 | 0.792319 |
> | EMOv2-5M | 0.763547 | 0.847846 | 0.873826 | 0.689712 |
>
> MNASNet ep35 mAP50-95=`0.849506`，比 ep34 增 `0.001401`，刷新本次运行峰值，同轮排第 2。它低于 S2 `0.004241`，高于 RepViT `0.002533`、S1 `0.002768`。本表是 Stage 1 的单轮轨迹，不是完赛排名。
>
> **MNASNet ep35 现场**。`results.csv` 共 35 个数据行（含表头 36 行），CPU 只读 metadata=`epoch 35, best_epoch=None`，`best.pt` 尚无。CSV 与 per-class/confusion 于 07:05:30 更新，`results.png` 07:05:31、`last.pt` 07:05:32 更新。Train box/classification/FI/eye/mouth/region-attention/total loss=`0.068716/0.104252/0/0/0/0/0.172968`。Val P/R/mAP50/mAP50-95=`0.934204/0.966829/0.981318/0.849506`，val box/classification/FI/total loss=`0.113734/0.155502/0.054434/0.285565`，FI_MAE=`0.297235`。Stage 1 FI 权重为 0，FI_MAE 只作阶段记录。
>
> Awake P/R/AP50/mAP50-95=`0.909300/0.978986/0.976986/0.848639`（GT/detections=`809/19,542`），drowsy=`0.959108/0.954672/0.985651/0.850373`（GT/detections=`1081/28,796`）。drowsy Recall 与 ep34 持平，awake Recall 增 `0.003708`。结果图峰值标记 ep35，FI_MAE 验证面板图例仍误显示 `training`。混淆矩阵计数 awake `768/30/11`、drowsy `61/994/26`、background `42/52/0`，画布完整。07:06:43 前台 PID `6559/6566` 活跃，GPU `82%`、显存 `6107/8188 MiB`。

> **MNASNet ep36 同轮轨迹与现场（2026-12-31 07:12 CST）**。从 11 组真实 `results.csv` 读取 ep36 行，均处于 Stage 1 `detection_warmup`。沿用矩阵既有 seed 42、640 输入、batch 6 和四阶段协议。MobileNetV4 因 checkpoint/YAML 溯源问题排除，YOLO26n 尚无训练行。
>
> | ep36 轨迹 | P | R | mAP50 | mAP50-95 |
> | :--- | ---: | ---: | ---: | ---: |
> | MobileOne-S2 | 0.941517 | 0.974234 | 0.982831 | 0.854388 |
> | RepViT-M1.1 | 0.930004 | 0.968061 | 0.981615 | 0.848709 |
> | MobileOne-S1 | 0.935513 | 0.971761 | 0.980663 | 0.847495 |
> | MNASNet-1.3 | 0.936171 | 0.965437 | 0.981308 | 0.847147 |
> | ShuffleNetV2-x2.0 | 0.932828 | 0.968827 | 0.979255 | 0.842320 |
> | MobileNetV3-Large | 0.929130 | 0.970988 | 0.978059 | 0.839487 |
> | PVTv2-B0 | 0.902121 | 0.965892 | 0.972700 | 0.829490 |
> | EfficientFormerV2-S1 | 0.909691 | 0.969756 | 0.975206 | 0.828015 |
> | HiFUNet-Tiny | 0.882338 | 0.953395 | 0.958859 | 0.807296 |
> | HiFUNet-Full | 0.864259 | 0.947686 | 0.953344 | 0.792910 |
> | EMOv2-5M | 0.768777 | 0.860194 | 0.875670 | 0.693601 |
>
> MNASNet ep36 的 mAP50-95 为 `0.847147`，较 ep35 降 `0.002359`，运行峰值仍是 `0.849506@ep35`。同轮排第 4，低于 S2 `0.007241`、RepViT `0.001562)、S1 `0.000348)。该表是阶段轨迹快照，不是完赛排序。
>
> **MNASNet ep36 现场**。CSV 有 36 个数据行（含表头共 37 行），`last.pt` CPU metadata=`epoch 36, best_epoch=None`，`best.pt` 尚无。CSV 与 per-class/confusion matrix 于 07:11:52 更新，`results.png` 和 `last.pt` 分别于 07:11:53、07:11:54 更新。Train box/classification/FI/eye/mouth/region-attention/total loss=`0.067908/0.105290/0/0/0/0/0.173198`。Val P/R/mAP50/mAP50-95=`0.936171/0.965437/0.981308/0.847147`，val box/classification/FI/total loss=`0.113646/0.155524/0.054491/0.285518`，FI_MAE=`0.297578`。Stage 1 FI 权重为 0，FI_MAE 只作阶段记录。
>
> Awake P/R/AP50/mAP50-95=`0.918510/0.975278/0.978096/0.847643`（GT/detections=`809/19,175`），drowsy=`0.953832/0.955597/0.984520/0.846651`（GT/detections=`1081/28,070`）。结果图峰值标注 ep35，FI_MAE 验证面板图例仍误显示 `training`。混淆矩阵计数 awake `761/35/13`、drowsy `55/999/27`、background `43/49/0`，画布完整。07:12:05 前台 PID `6559/6566` 活跃，GPU `84%`、显存 `6132/8188 MiB`。

> MNASNet ep37 同轮轨迹与现场（2026-12-31 07:21 CST）。按 11 组真实 results.csv 的 ep37 行排序。协议字段沿用矩阵中已核验的 seed 42、640 输入、batch 6 与 4-Stage 配置，所有参照行属于 Stage 1 detection_warmup。MobileNetV4 因 checkpoint/YAML 溯源问题未纳入，YOLO26n 尚无训练行。
>
> | ep37 轨迹 | P | R | mAP50 | mAP50-95 |
> | :--- | ---: | ---: | ---: | ---: |
> | MobileOne-S2 | 0.942451 | 0.975621 | 0.982909 | 0.853882 |
> | RepViT-M1.1 | 0.923738 | 0.968986 | 0.981552 | 0.849559 |
> | MobileOne-S1 | 0.936013 | 0.971143 | 0.981004 | 0.848903 |
> | MNASNet-1.3 (ongoing) | 0.939226 | 0.965593 | 0.981047 | 0.846271 |
> | ShuffleNetV2-x2.0 | 0.928005 | 0.970525 | 0.979462 | 0.843304 |
> | MobileNetV3-Large | 0.929747 | 0.971147 | 0.978613 | 0.841188 |
> | PVTv2-B0 | 0.908654 | 0.963272 | 0.974299 | 0.830250 |
> | EfficientFormerV2-S1 | 0.912030 | 0.970677 | 0.975567 | 0.828571 |
> | HiFUNet-Tiny | 0.883873 | 0.952777 | 0.958625 | 0.807882 |
> | HiFUNet-Full | 0.871199 | 0.947068 | 0.953666 | 0.792039 |
> | EMOv2-5M | 0.774770 | 0.857559 | 0.876721 | 0.694060 |
>
> MNASNet ep37 mAP50-95=0.846271，同轮第 4，较 ep36 的 0.847147 下降 0.000876，低于 S2 0.007611、RepViT 0.003288、S1 0.002633。运行内检测峰值仍是 0.849506@ep35。表格描述同轮过程轨迹，不作为完赛排名，Stage 1 FI 与 eye/mouth loss weights 均为 0，FI_MAE 不参与比较。
>
> MNASNet ep37 现场。results.csv 有 37 个数据行（含表头共 38 行），last.pt CPU metadata=epoch 37, best_epoch=None，best.pt 尚无。CSV、per-class 与 confusion matrix 于 07:17:49 更新，results.png 于 07:17:50、last.pt 于 07:17:52 更新。Train box/classification/FI/eye/mouth/region-attention/total loss=0.068057/0.101942/0/0/0/0/0.169999。Val P/R/mAP50/mAP50-95=0.939226/0.965593/0.981047/0.846271，val box/classification/FI/total loss=0.113303/0.155995/0.054510/0.285650，FI_MAE=0.297325。Awake P/R/AP50/mAP50-95=0.922897/0.976514/0.978625/0.846261（GT/detections=809/19,439），drowsy=0.955556/0.954672/0.983469/0.846281（GT/detections=1081/27,579）。混淆矩阵计数 awake 763/35/11、drowsy 55/999/27、background 38/46/0。07:21:13 CST 前台 launcher/train PID=6559/6566 仍活动，GPU=78%、显存=6136/8188 MiB。results.png 峰值正确标注 ep35，FI_MAE 验证图例仍误标为 training。

> MNASNet ep38 同轮轨迹与现场（2026-12-31 07:26 CST）。按 11 组真实 results.csv 的 ep38 行排序。协议字段沿用矩阵已核验的 seed 42、640 输入、batch 6 与 4-Stage 配置，各参照项均在 Stage 1 detection_warmup。MobileNetV4 因 checkpoint/YAML 溯源问题排除，YOLO26n 尚无训练行。
>
> | ep38 轨迹 | P | R | mAP50 | mAP50-95 |
> | :--- | ---: | ---: | ---: | ---: |
> | MobileOne-S2 | 0.941326 | 0.972224 | 0.983644 | 0.854474 |
> | MobileOne-S1 | 0.934658 | 0.970214 | 0.981079 | 0.849191 |
> | RepViT-M1.1 | 0.922984 | 0.967288 | 0.981796 | 0.848103 |
> | MNASNet-1.3 (ongoing) | 0.935362 | 0.967754 | 0.981553 | 0.847602 |
> | ShuffleNetV2-x2.0 | 0.931625 | 0.967746 | 0.979408 | 0.844011 |
> | MobileNetV3-Large | 0.929371 | 0.971765 | 0.978413 | 0.841193 |
> | EfficientFormerV2-S1 | 0.915455 | 0.970370 | 0.975455 | 0.830034 |
> | PVTv2-B0 | 0.903332 | 0.965589 | 0.973937 | 0.829906 |
> | HiFUNet-Tiny | 0.881820 | 0.951386 | 0.958697 | 0.807058 |
> | HiFUNet-Full | 0.871312 | 0.945524 | 0.954121 | 0.793308 |
> | EMOv2-5M | 0.778951 | 0.844911 | 0.877964 | 0.691107 |
>
> MNASNet ep38 mAP50-95=0.847602，同轮第 4，较 ep37 回升 0.001331，仍低于 ep35 的运行峰值 0.849506。它低于 S2 0.006872、S1 0.001589、RepViT 0.000501。该阶段表只用于同轮训练轨迹诊断。Stage 1 的 FI 和 eye/mouth 权重为 0，FI_MAE 不参与对照。
>
> MNASNet ep38 现场。results.csv 有 38 个完整数据行（加表头 39 行），last.pt CPU metadata=epoch 38, best_epoch=None，best.pt 尚未生成。CSV/per-class/confusion matrix 于 07:24:05 更新，results.png 07:24:06、last.pt 07:24:07 更新。Train box/classification/FI/eye/mouth/region-attention/total loss=0.068975/0.103608/0/0/0/0/0.172583。Val P/R/mAP50/mAP50-95=0.935362/0.967754/0.981553/0.847602，val box/classification/FI/total loss=0.113221/0.154964/0.054487/0.284531，FI_MAE=0.297228。Awake P/R/AP50/mAP50-95=0.917729/0.978986/0.977596/0.846279（GT/detections=809/18,777），drowsy=0.952995/0.956522/0.985510/0.848925（GT/detections=1081/27,539）。混淆矩阵为 awake 766/33/10、drowsy 58/998/25、background 39/54/0。07:26:44 CST launcher/train PID=6559/6566 活跃，GPU=72%、显存=6099/8188 MiB。结果图峰值标注 ep35，FI_MAE 图例仍误标为 training。
>
> 数据划分来源补充核查见 [video_sequence_split_audit.md](training_status/video_sequence_split_audit.md)。文件名前缀在原始 baseline 和派生 auxiliary 中按 split 原样保留，当前重复时间前缀提示可能有时间邻近跨集，但不证明源视频或驾驶员级泄漏。

> MNASNet ep39 同轮轨迹与现场（2026-12-31 07:32 CST）。直接读取 11 组真实 results.csv 中的 ep39 行，按 mAP50-95 排序。各组沿用已核验 seed 42、640 输入、batch 6、100 轮和四阶段协议，本行仍是 Stage 1 detection_warmup。MobileNetV4 因 checkpoint/YAML 溯源问题排除，YOLO26n 没有训练行。
>
> | ep39 轨迹 | P | R | mAP50 | mAP50-95 |
> | :--- | ---: | ---: | ---: | ---: |
> | MobileOne-S2 | 0.939758 | 0.974692 | 0.983427 | 0.854455 |
> | RepViT-M1.1 | 0.923715 | 0.971303 | 0.982495 | 0.849187 |
> | MobileOne-S1 | 0.932310 | 0.969134 | 0.981012 | 0.848647 |
> | MNASNet-1.3 (ongoing) | 0.937338 | 0.966366 | 0.981377 | 0.847442 |
> | ShuffleNetV2-x2.0 | 0.933430 | 0.969134 | 0.979604 | 0.843166 |
> | MobileNetV3-Large | 0.930047 | 0.971299 | 0.978318 | 0.841297 |
> | PVTv2-B0 | 0.908188 | 0.964042 | 0.973944 | 0.829575 |
> | EfficientFormerV2-S1 | 0.913032 | 0.969445 | 0.974566 | 0.828536 |
> | HiFUNet-Tiny | 0.879892 | 0.951234 | 0.958541 | 0.808086 |
> | HiFUNet-Full | 0.869527 | 0.948766 | 0.953484 | 0.792174 |
> | EMOv2-5M | 0.777745 | 0.842598 | 0.875303 | 0.690265 |
>
> MNASNet ep39 mAP50-95=0.847442，同轮第 4，较 ep38 下降 0.000160，运行峰值仍为 0.849506@ep35。相对 S2、RepViT、S1 分别低 0.007013、0.001746、0.001205。本表为同轮 Stage 1 检测轨迹，不能作为完赛排名，FI_MAE 不参加本阶段横比。
>
> MNASNet ep39 现场。results.csv 共 39 个数据行（加表头共 40 行），last.pt CPU metadata=epoch 39, best_epoch=None，best.pt 尚无。CSV/per-class/confusion 于 07:30:04 更新，results.png 07:30:05、last.pt 07:30:06 更新。Train box/classification/FI/eye/mouth/region-attention/total loss=0.066229/0.105376/0/0/0/0/0.171605。Val P/R/mAP50/mAP50-95=0.937338/0.966366/0.981377/0.847442，val box/classification/FI/total loss=0.113421/0.155298/0.054476/0.285063，FI_MAE=0.297287。Awake P/R/AP50/mAP50-95=0.920930/0.978986/0.978650/0.847641（GT/detections=809/18,908），drowsy=0.953747/0.953747/0.984103/0.847242（GT/detections=1081/27,301）。混淆矩阵 awake 766/33/10、drowsy 54/1000/27、background 40/48/0。07:32:13 CST launcher/train PID=6559/6566 活跃，GPU=98%、显存=6073/8188 MiB。曲线峰值标在 ep35，FI_MAE 图例仍误标为 training。

> MNASNet ep40 同轮轨迹与现场（2026-12-31 07:38 CST）。从 11 组真实 results.csv 中读取 epoch=40 行，按 mAP50-95 排序。所有参照实验使用矩阵中核验的 seed 42、640 输入、batch 6 和四阶段配置，ep40 仍标记为 Stage 1 detection_warmup。MobileNetV4 因 checkpoint/YAML 溯源问题排除，YOLO26n 尚无训练行。
>
> | ep40 轨迹 | P | R | mAP50 | mAP50-95 |
> | :--- | ---: | ---: | ---: | ---: |
> | MobileOne-S2 | 0.938113 | 0.972686 | 0.983229 | 0.855821 |
> | RepViT-M1.1 | 0.924790 | 0.971765 | 0.982034 | 0.849465 |
> | MobileOne-S1 | 0.931151 | 0.968982 | 0.980423 | 0.848409 |
> | MNASNet-1.3 (ongoing) | 0.938040 | 0.967910 | 0.982007 | 0.848222 |
> | ShuffleNetV2-x2.0 | 0.932255 | 0.968982 | 0.979309 | 0.843356 |
> | MobileNetV3-Large | 0.932736 | 0.971610 | 0.978831 | 0.840266 |
> | PVTv2-B0 | 0.907397 | 0.963272 | 0.974489 | 0.830408 |
> | EfficientFormerV2-S1 | 0.913200 | 0.969907 | 0.975237 | 0.830269 |
> | HiFUNet-Tiny | 0.879978 | 0.950772 | 0.958932 | 0.810174 |
> | HiFUNet-Full | 0.869623 | 0.947375 | 0.953651 | 0.791109 |
> | EMOv2-5M | 0.778850 | 0.846302 | 0.877064 | 0.692438 |
>
> MNASNet ep40 mAP50-95=0.848222，较 ep39 增加 0.000781，同轮排第 4，低于 S2 0.007599、RepViT 0.001243、S1 0.000187。运行内 mAP 峰值仍为 0.849506@ep35。该表是单轮 Stage 1 轨迹，不代表完赛名次。FI_MAE 不参与阶段横比。
>
> MNASNet ep40 现场。results.csv 有 40 个数据行（含表头共 41 行），last.pt CPU metadata=epoch 40,best_epoch=None，best.pt 尚无。CSV/per-class/confusion 于 07:35:47 更新，results.png 07:35:48、last.pt 07:35:49 更新。Train box/classification/FI/eye/mouth/region-attention/total loss=0.066929/0.102185/0/0/0/0/0.169114。Val P/R/mAP50/mAP50-95=0.938040/0.967910/0.982007/0.848222，val box/classification/FI/total loss=0.113262/0.155490/0.054486/0.285098，FI_MAE=0.297119。Awake P/R/AP50/mAP50-95=0.917824/0.980222/0.978959/0.848657（GT/detections=809/18,478），drowsy=0.958256/0.955597/0.985055/0.847787（GT/detections=1081/27,009）。混淆矩阵 awake 771/28/10、drowsy 55/1001/25、background 38/49/0。07:38:09 CST 前台 launcher/train PID=6559/6566 仍活动，GPU=10%、显存=3542/8188 MiB。图面完整，峰值标 ep35，FI_MAE 图例仍误标 training。ep40 是 Stage 1 终点，ep41 尚未落盘。

## MNASNet 断点恢复与 Stage 2 逐轮记录（Codex 主代理，2026-12-31 08:03 CST）

ep40 之后旧训练子进程已退出。启动前确认 results.csv 与 last.pt 均停在 ep40，配置中的 resume_from 与 output_dir 指向同一运行目录。新开的可见 Windows Terminal 前台标签页使用原训练命令。启动日志确认 completed_epoch=40、next_epoch=41/100、RNG restored，因此恢复了模型、优化器、调度器和随机状态，没有从头训练。MobileNetV4 因 checkpoint/YAML 溯源未闭合而不进入同轮表，YOLO26n 尚未训练。

### ep41 首轮 FI 区域热身

ep41/100 是 Stage 2 `fi_region_warmup` 1/10。Train box/class/FI/eye/mouth/region-attention/total loss=`0.064755/0.102892/0.036420/0.080783/0.086521/0.083652/0.027657`。Val P/R/mAP50/mAP50-95=`0.938061/0.966829/0.981862/0.847601`，val box/class/FI/total loss=`0.112996/0.155788/0.022795/0.275622`，FI_MAE=`0.167276`。Stage weights 为 detection=0、fatigue_index=0.3、eye_mouth=0.2。Awake P/R/AP50/mAP50-95=`0.918794/0.978986/0.978789/0.847669`，drowsy=`0.957328/0.954672/0.984934/0.847533`。

| 模型（ep41，同为 Stage 2） | P | R | mAP50 | mAP50-95 | FI_MAE |
| :--- | ---: | ---: | ---: | ---: | ---: |
| MobileOne-S2 | 0.938113 | 0.972686 | 0.983229 | 0.855821 | 0.180187 |
| RepViT-M1.1 | 0.924790 | 0.971765 | 0.982034 | 0.849465 | 0.165030 |
| MobileOne-S1 | 0.930054 | 0.968827 | 0.980514 | 0.848865 | 0.159552 |
| MNASNet-1.3 (ongoing) | 0.938061 | 0.966829 | 0.981862 | 0.847601 | 0.167276 |
| ShuffleNetV2-x2.0 | 0.932255 | 0.968982 | 0.979309 | 0.843356 | 0.173839 |
| MobileNetV3-Large | 0.932736 | 0.971610 | 0.978831 | 0.840266 | 0.180672 |
| PVTv2-B0 | 0.907397 | 0.963272 | 0.974489 | 0.830408 | 0.179915 |
| EfficientFormerV2-S1 | 0.913200 | 0.969907 | 0.975237 | 0.830269 | 0.168817 |
| HiFUNet-Tiny | 0.879978 | 0.950772 | 0.958932 | 0.810174 | 0.246730 |
| HiFUNet-Full | 0.869623 | 0.947375 | 0.953651 | 0.791109 | 0.221390 |
| EMOv2-5M | 0.779322 | 0.843061 | 0.876880 | 0.692263 | 0.268278 |

MNASNet mAP 同轮第 4，低于 S2、RepViT、S1。ep41 是 FI 监督启用的首轮，FI_MAE 仅作阶段值。

### ep42 FI_MAE 明显下降

ep42/100 是 Stage 2 2/10。Train box/class/FI/eye/mouth/region-attention/total=`0.063249/0.102216/0.019196/0.058641/0.061263/0.059952/0.017749`。Val P/R/mAP50/mAP50-95=`0.938061/0.966829/0.981862/0.847601`，val box/class/FI/total=`0.112996/0.155788/0.017978/0.274177`，FI_MAE=`0.138637`，较 ep41 下降 `0.028639`。检测模块冻结后，检测读数与 ep41 一致。分类别 awake P/R/AP50/mAP50-95=`0.918794/0.978986/0.978789/0.847669`，drowsy=`0.957328/0.954672/0.984934/0.847533`。

| 模型（ep42，同为 Stage 2） | P | R | mAP50 | mAP50-95 | FI_MAE |
| :--- | ---: | ---: | ---: | ---: | ---: |
| MobileOne-S2 | 0.938113 | 0.972686 | 0.983229 | 0.855821 | 0.145278 |
| RepViT-M1.1 | 0.924790 | 0.971765 | 0.982034 | 0.849465 | 0.133082 |
| MobileOne-S1 | 0.930054 | 0.968827 | 0.980514 | 0.848865 | 0.138669 |
| MNASNet-1.3 (ongoing) | 0.938061 | 0.966829 | 0.981862 | 0.847601 | 0.138637 |
| ShuffleNetV2-x2.0 | 0.932255 | 0.968982 | 0.979309 | 0.843356 | 0.156880 |
| MobileNetV3-Large | 0.932736 | 0.971610 | 0.978831 | 0.840266 | 0.152232 |
| PVTv2-B0 | 0.907397 | 0.963272 | 0.974489 | 0.830408 | 0.135025 |
| EfficientFormerV2-S1 | 0.913200 | 0.969907 | 0.975237 | 0.830269 | 0.134807 |
| HiFUNet-Tiny | 0.879978 | 0.950772 | 0.958932 | 0.810174 | 0.173845 |
| HiFUNet-Full | 0.869623 | 0.947375 | 0.953651 | 0.791109 | 0.149706 |
| EMOv2-5M | 0.779322 | 0.843061 | 0.876880 | 0.692263 | 0.222461 |

ep42 同轮检测 mAP 排第 4。FI_MAE 同轮第 4，与 MobileOne-S1 的 `0.138669` 接近，低于 MobileNetV3-Large 的 `0.152232`。这些仍是早期阶段数据。

### ep43 FI 轨迹出现轻微回摆

ep43/100 是 Stage 2 3/10。Train box/class/FI/eye/mouth/region-attention/total=`0.065879/0.099980/0.016277/0.053058/0.053405/0.053232/0.015529`。Val P/R/mAP50/mAP50-95=`0.938061/0.966829/0.981862/0.847601`，val box/class/FI/total=`0.112996/0.155788/0.017361/0.273992`，FI_MAE=`0.140053`，较 ep42 回升 `0.001416`。mAP 运行峰值仍是 `0.849506@ep35`。

| 模型（ep43，同为 Stage 2） | mAP50-95 | FI_MAE |
| :--- | ---: | ---: |
| MobileOne-S2 | 0.855821 | 0.137408 |
| RepViT-M1.1 | 0.849465 | 0.129290 |
| MobileOne-S1 | 0.848865 | 0.129855 |
| MNASNet-1.3 (ongoing) | 0.847601 | 0.140053 |
| ShuffleNetV2-x2.0 | 0.843356 | 0.156352 |
| MobileNetV3-Large | 0.840266 | 0.153769 |
| PVTv2-B0 | 0.830408 | 0.131366 |
| EfficientFormerV2-S1 | 0.830269 | 0.131270 |
| HiFUNet-Tiny | 0.810174 | 0.153065 |
| HiFUNet-Full | 0.791109 | 0.134184 |
| EMOv2-5M | 0.692263 | 0.187765 |

ep43 同轮检测 mAP 排第 4，FI_MAE 排第 7。对 MobileNetV3-Large 当前 mAP 高 `0.007335`，FI_MAE 低 `0.013716`。Stage 2 仍在早期，记录完整逐轮轨迹，不把单轮差距作为完赛胜负。ep44/100 已进入 Stage 2 4/10，仍在同一可见前台终端训练。

## MNASNet Stage 2 ep44 更新

ep44/100 已完整保存，为 Stage 2 `fi_region_warmup` 4/10。Train box/class/FI/eye/mouth/region-attention/total=`0.063364/0.104547/0.014971/0.049649/0.049049/0.049349/0.014361`。Val P/R/mAP50/mAP50-95=`0.938061/0.966829/0.981862/0.847601`，val box/class/FI/total=`0.112996/0.155788/0.019205/0.274545`，FI_MAE=`0.148573`。FI_MAE 较 ep43 上升 `0.008521`，Stage 2 已见到明显非单调波动。检测模块冻结，检测指标保持不变。运行 mAP 峰值仍为 `0.849506@ep35`。

| 模型（ep44，同为 Stage 2） | mAP50-95 | FI_MAE |
| :--- | ---: | ---: |
| MobileOne-S2 | 0.855821 | 0.131519 |
| RepViT-M1.1 | 0.849465 | 0.122928 |
| MobileOne-S1 | 0.848865 | 0.129110 |
| MNASNet-1.3 (ongoing) | 0.847601 | 0.148573 |
| ShuffleNetV2-x2.0 | 0.843356 | 0.150157 |
| MobileNetV3-Large | 0.840266 | 0.143357 |
| PVTv2-B0 | 0.830408 | 0.126775 |
| EfficientFormerV2-S1 | 0.830269 | 0.127554 |
| HiFUNet-Tiny | 0.810174 | 0.155116 |
| HiFUNet-Full | 0.791109 | 0.128715 |
| EMOv2-5M | 0.692263 | 0.185768 |

MNASNet ep44 同轮检测 mAP 排第 4，FI_MAE 排第 8。相较 MobileNetV3-Large，mAP50-95 高 `0.007335`，FI_MAE 高 `0.005217`。ep42 的 FI_MAE=`0.138637` 仍为阶段最低，不能代表当前稳定性能。ep45/100 Stage 2 5/10 正在可见前台训练，采样时约 `695/1105 batches (~63%)`。
## MNASNet Stage 2 ep45 更新

ep45/100 已完整保存，为 Stage 2 `fi_region_warmup` 5/10。Train box/class/FI/eye/mouth/region-attention/total=`0.063624/0.103559/0.013784/0.046906/0.045687/0.046296/0.013394`。Val P/R/mAP50/mAP50-95=`0.938061/0.966829/0.981862/0.847601`，val box/class/FI/total=`0.112996/0.155788/0.016088/0.273610`，FI_MAE=`0.129457`，较 ep44 下降 `0.019116`。该值刷新 Stage 2 当前最低，检测模块冻结后检测结果仍不变。

| 模型（ep45，同为 Stage 2） | mAP50-95 | FI_MAE |
| :--- | ---: | ---: |
| MobileOne-S2 | 0.855821 | 0.124144 |
| RepViT-M1.1 | 0.849465 | 0.119522 |
| MobileOne-S1 | 0.848865 | 0.119820 |
| MNASNet-1.3 (ongoing) | 0.847601 | 0.129457 |
| ShuffleNetV2-x2.0 | 0.843356 | 0.136952 |
| MobileNetV3-Large | 0.840266 | 0.128296 |
| PVTv2-B0 | 0.830408 | 0.117573 |
| EfficientFormerV2-S1 | 0.830269 | 0.118687 |
| HiFUNet-Tiny | 0.810174 | 0.137665 |
| HiFUNet-Full | 0.791109 | 0.129657 |
| EMOv2-5M | 0.692263 | 0.167757 |

ep45 同轮检测 mAP 排第 4，FI_MAE 排第 7。MobileNetV3-Large 同轮 mAP50-95=`0.840266`、FI_MAE=`0.128296`。MNASNet 检测高 `0.007335`，FI_MAE 高 `0.001161`。ep46/100 Stage 2 6/10 正在可见前台训练，快照约 `406/1105 batches (~37%)`。
### ep47 图表与混淆矩阵核验

目视检查最新 `results.png`，epoch 1–47 与两个 curriculum stages 显示完整，阶段边界和标签未裁切。mAP 峰值标为 ep35，FI_MAE 最低点已更新至 ep46。`Validation FI MAE` 面板图例仍误写 `training`，其数据对应 `val/fi_mae`。运行期间只记录图例缺陷，未改绘图代码。

混淆矩阵类别计数仍为 awake `768/30/11`、drowsy `56/1000/25`、background `38/48/0`。confidence 阈值为 0.25、IoU 阈值为 0.5，mAP confidence threshold 为 0.001，因此矩阵计数与 `per_class_metrics.csv` 的 Recall 口径不同。Stage 2 冻结检测模块后分类输出没有变化。## MNASNet Stage 2 ep46 更新

ep46/100 已完整保存，为 Stage 2 `fi_region_warmup` 6/10。Train box/class/FI/eye/mouth/region-attention/total=`0.064739/0.104888/0.013278/0.045523/0.043619/0.044571/0.012897`。Val P/R/mAP50/mAP50-95=`0.938061/0.966829/0.981862/0.847601`，val box/class/FI/total=`0.112996/0.155788/0.015101/0.273314`，FI_MAE=`0.125450`，较 ep45 下降 `0.004007`，刷新 Stage 2 当前最低值。检测模块冻结，mAP 仍为 `0.847601`，观测峰值为 `0.849506@ep35`。

| 模型（ep46，同为 Stage 2） | mAP50-95 | FI_MAE |
| :--- | ---: | ---: |
| MobileOne-S2 | 0.855821 | 0.123983 |
| RepViT-M1.1 | 0.849465 | 0.115321 |
| MobileOne-S1 | 0.848865 | 0.117269 |
| MNASNet-1.3 (ongoing) | 0.847601 | 0.125450 |
| ShuffleNetV2-x2.0 | 0.843356 | 0.139025 |
| MobileNetV3-Large | 0.840266 | 0.127483 |
| EfficientFormerV2-S1 | 0.831346 | 0.113192 |
| PVTv2-B0 | 0.830408 | 0.113159 |
| HiFUNet-Tiny | 0.810174 | 0.133268 |
| HiFUNet-Full | 0.791109 | 0.119905 |
| EMOv2-5M | 0.692263 | 0.163877 |

同轮 mAP 排第 4，FI_MAE 排第 7。对 MobileNetV3-Large，MNASNet mAP50-95 高 `0.007335`，FI_MAE 低 `0.002033`。这表示截至 ep46 两项同轮指标均暂时占优，尚不能替代完赛结果。ep47/100 Stage 2 7/10 正在前台训练，快照约 `163/1105 batches (~15%)`。
## MNASNet Stage 2 ep47 更新

ep47/100 已完整保存，为 Stage 2 `fi_region_warmup` 7/10。Train box/class/FI/eye/mouth/region-attention/total=`0.065101/0.103506/0.012623/0.044083/0.042136/0.043110/0.012409`。Val P/R/mAP50/mAP50-95=`0.938061/0.966829/0.981862/0.847601`，val box/class/FI/total=`0.112996/0.155788/0.016572/0.273755`，FI_MAE=`0.131243`，较 ep46 回升 `0.005793`。Stage 2 最低值仍为 `0.125450@ep46`。

| 模型（ep47，同为 Stage 2） | mAP50-95 | FI_MAE |
| :--- | ---: | ---: |
| MobileOne-S2 | 0.855821 | 0.128361 |
| RepViT-M1.1 | 0.849465 | 0.123021 |
| MobileOne-S1 | 0.848865 | 0.120931 |
| MNASNet-1.3 (ongoing) | 0.847601 | 0.131243 |
| ShuffleNetV2-x2.0 | 0.843356 | 0.138016 |
| MobileNetV3-Large | 0.840266 | 0.127436 |
| EfficientFormerV2-S1 | 0.831346 | 0.111428 |
| PVTv2-B0 | 0.830408 | 0.115061 |
| HiFUNet-Tiny | 0.810174 | 0.132529 |
| HiFUNet-Full | 0.791109 | 0.120229 |
| EMOv2-5M | 0.692263 | 0.160407 |

MNASNet 同轮 mAP 排第 4，FI_MAE 排第 8。相较 MobileNetV3-Large，mAP50-95 高 `0.007335`，FI_MAE 高 `0.003807`。ep46 FI 一度低于 MobileNetV3，ep47 又回到更高值，说明暂时差距随轮次波动。ep48/100 Stage 2 8/10 正在可见前台训练，采样约 `247/1105 batches (~22%)`。
## MNASNet Stage 2 ep48 更新

ep48/100 已完整保存，为 Stage 2 `fi_region_warmup` 8/10。Train box/class/FI/eye/mouth/region-attention/total=`0.063597/0.099964/0.011962/0.043400/0.041226/0.042313/0.012051`。Val P/R/mAP50/mAP50-95=`0.938061/0.966829/0.981862/0.847601`，val box/class/FI/total=`0.112996/0.155788/0.014883/0.273248`，FI_MAE=`0.122915`，较 ep47 下降 `0.008328`，刷新 Stage 2 当前最低值。检测模块冻结，mAP 保持不变。

| 模型（ep48，同为 Stage 2） | mAP50-95 | FI_MAE |
| :--- | ---: | ---: |
| MobileOne-S2 | 0.855821 | 0.120200 |
| RepViT-M1.1 | 0.849465 | 0.113524 |
| MobileOne-S1 | 0.848865 | 0.114900 |
| MNASNet-1.3 (ongoing) | 0.847601 | 0.122915 |
| ShuffleNetV2-x2.0 | 0.843356 | 0.133216 |
| MobileNetV3-Large | 0.840266 | 0.123012 |
| EfficientFormerV2-S1 | 0.831346 | 0.110752 |
| PVTv2-B0 | 0.830408 | 0.108673 |
| HiFUNet-Tiny | 0.810174 | 0.129578 |
| HiFUNet-Full | 0.791109 | 0.114337 |
| EMOv2-5M | 0.692263 | 0.157102 |

MNASNet 同轮 mAP 排第 4、FI_MAE 排第 7。相较 MobileNetV3-Large，mAP50-95 高 `0.007335`，FI_MAE 低 `0.000097`。当前双指标同轮略占优，但 FI 差距很小且仍处 Stage 2。ep49/100 Stage 2 9/10 正在可见前台训练，采样约 `168/1105 batches (~15%)`。
---

---

## 矩阵二 U0 远程启动检查（2026-12-31 17:03 CST）

下一项为结构消融 `U0`，配置 `configs/ablation_u0_mobileone_s2_noskip.yaml`。本地 CPU 配置自检通过，参数量为训练态 `6,109,769`、重参数化态 `6,033,289`。远程主机 `i-2.gpushare.com` 的 `43999` 与 `42978` 端口连接均超时，故本次没有读取远程运行状态，也没有启动训练。远程活动任务与断点状态仍待连接恢复后核实。连接恢复后的顺序是先查远程进程与目标输出目录，再决定是否启动/断点续训 U0。
