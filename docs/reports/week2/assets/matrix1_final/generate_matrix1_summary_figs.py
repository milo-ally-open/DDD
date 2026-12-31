"""Generate publication-grade Matrix 1 summary figures directly from real CSVs."""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[7]  # workspace root containing .data/runs (for results.csv curves)
RUNS_DIR = ROOT / ".data/runs"
SUMMARY_JSON = HERE / "matrix1_summary.json"
OUT_DIR = HERE
OUT_DIR.mkdir(parents=True, exist_ok=True)

with open(SUMMARY_JSON, encoding="utf-8") as f:
    DATA = json.load(f)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "legend.frameon": True,
    "legend.framealpha": 0.92,
    "legend.edgecolor": "#D0D7DE",
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})

FAMILY_COLORS = {
    "Reparam CNN":       "#0072B2",  # deep blue
    "Classic CNN":       "#009E73",  # teal green
    "Channel-Split CNN": "#56B4E9",  # sky blue
    "NAS CNN":           "#E69F00",  # amber
    "Pyramid ViT":       "#CC79A7",  # magenta
    "Hybrid ViT-CNN":    "#7B61FF",  # indigo-violet
    "Hybrid Attention":  "#8C96A5",  # slate gray
    "Self-Developed":    "#D55E00",  # vermilion-orange (Ours)
}

FAMILY_MARKERS = {
    "Reparam CNN":       "o",
    "Classic CNN":       "s",
    "Channel-Split CNN": "^",
    "NAS CNN":           "D",
    "Pyramid ViT":       "P",
    "Hybrid ViT-CNN":    "v",
    "Hybrid Attention":  "X",
    "Self-Developed":    "*",
}


def compute_pareto(points, maximize_y=True):
    """Return Pareto-efficient points sorted by ascending params (x)."""
    pts = sorted(points, key=lambda p: (p["params_train_M"], -p["y"] if maximize_y else p["y"]))
    frontier = []
    best_y = -1e18 if maximize_y else 1e18
    for p in pts:
        # Exclude unverified provenance MobileNetV4† from official solid line if needed?
        # Keep visually marked with hollow/dagger and include all measured points in frontier note.
        better = (p["y"] > best_y) if maximize_y else (p["y"] < best_y)
        if better:
            frontier.append(p)
            best_y = p["y"]
    return frontier


# ------------------------------------------------------------------
# FIGURE 1: Dual Pareto Frontiers (Params vs mAP50-95 and FI_MAE)
# ------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(14.6, 6.2))

# Custom manual offsets (dx_pts, dy_pts, ha, va) so ZERO labels overlap
MAP_OFFSETS = {
    "MobileNetV4†":         (12,  -4,  "left",   "top"),
    "MobileNetV3-Large":    (-14, -4,  "right",  "center"),
    "PVTv2-B0":             (-16, -22, "right",  "top"),
    "ShuffleNetV2-x2.0":    (-12,  14, "right",  "bottom"),
    "MobileOne-S1":         (10,   12, "left",   "bottom"),
    "HiFUNet-Tiny (Ours)":  (-2,  -20, "center", "top"),
    "EMOv2-5M":             (12,   0,  "left",   "center"),
    "MNASNet-1.3":          (6,   -18, "center", "top"),
    "EfficientFormerV2-S1": (-6,  -22, "center", "top"),
    "MobileOne-S2":         (0,    15, "center", "bottom"),
    "HiFUNet-Full (Ours)":  (14,   -2, "left",   "center"),
    "RepViT-M1.1":          (-8,  -18, "right",  "top"),
}

FI_OFFSETS = {
    "MobileNetV4†":         (12,   0,  "left",   "center"),
    "MobileNetV3-Large":    (-12, -16, "right",  "top"),
    "PVTv2-B0":             (-14, -24, "right",  "top"),
    "ShuffleNetV2-x2.0":    (-12,  16, "right",  "bottom"),
    "MobileOne-S1":         (12,  -18, "left",   "top"),
    "HiFUNet-Tiny (Ours)":  (-10,  16, "right",  "bottom"),
    "EMOv2-5M":             (-6,  -16, "center", "top"),
    "MNASNet-1.3":          (12,  -12, "left",   "top"),
    "EfficientFormerV2-S1": (0,   -16, "center", "top"),
    "MobileOne-S2":         (0,    16, "center", "bottom"),
    "HiFUNet-Full (Ours)":  (12,   -2, "left",   "center"),
    "RepViT-M1.1":          (-2,   12, "center", "bottom"),
}

panel_cfg = [
    (axes[0], "best_map95", True,  "mAP50-95 (best epoch, ↑ higher is better)",
     "A. Detection Pareto Frontier (Params vs mAP50-95)", (0.8, 8.65), (0.750, 0.880), MAP_OFFSETS),
    (axes[1], "best_fi_mae", False, "FI_MAE (min at epoch ≥ 41, ↓ lower is better)",
     "B. Fatigue-Index Pareto Frontier (Params vs FI_MAE)", (0.8, 8.65), (0.0575, 0.0825), FI_OFFSETS),
]

for ax, key, max_y, ylabel, title, xlim, ylim, offsets in panel_cfg:
    # Draw verified Pareto frontier (excluding provenance-flagged MobileNetV4†)
    verified_pts = [dict(d, y=d[key]) for d in DATA if not d["has_cfg_mismatch"]]
    all_pts = [dict(d, y=d[key]) for d in DATA]
    vf = compute_pareto(verified_pts, maximize_y=max_y)
    # Step line for Pareto frontier
    fx = [p["params_train_M"] for p in vf]
    fy = [p["y"] for p in vf]
    ax.plot(fx, fy, color="#1F2937", linestyle="--", linewidth=1.6, alpha=0.75, zorder=2, label="Verified Pareto Frontier")

    for d in all_pts:
        fam = d["family"]
        color = FAMILY_COLORS[fam]
        marker = FAMILY_MARKERS[fam]
        is_ours = (fam == "Self-Developed")
        size = 240 if is_ours else (115 if d in vf else 90)
        edge = "#111827" if is_ours else ("#1F2937" if d in vf else "white")
        lw = 1.3 if is_ours else (1.0 if d in vf else 0.7)
        face = "none" if d["has_cfg_mismatch"] else color
        edge = color if d["has_cfg_mismatch"] else edge
        ax.scatter(
            d["params_train_M"], d["y"],
            s=size, c=face, marker=marker, edgecolors=edge, linewidths=lw if not d["has_cfg_mismatch"] else 1.8,
            zorder=5 if is_ours else 4,
        )
        short = d["name"].replace(" (Ours)", "")
        lbl = f"{short}\n({d['params_train_M']:.2f}M, {d['y']:.4f})"
        dx, dy, ha, va = offsets[d["name"]]
        ax.annotate(
            lbl, (d["params_train_M"], d["y"]),
            xytext=(dx, dy), textcoords="offset points",
            fontsize=7.3, fontweight="bold" if is_ours or d["name"] in ("MobileOne-S2", "MobileOne-S1") else "normal",
            color="#9A3412" if is_ours else "#1F2937",
            ha=ha, va=va,
            arrowprops=dict(arrowstyle="-", color="#CBD5E1", lw=0.6) if (abs(dx) > 8 or abs(dy) > 9) else None,
            zorder=6,
        )

    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xlabel("Training Parameters (M)  [hollow marker † = provenance caveat]")
    ax.set_ylabel(ylabel)
    ax.set_title(title, pad=10)
    if not max_y:
        ax.invert_yaxis()  # better FI_MAE is UP, matching "top-left = best" intuition!
        ax.set_ylabel("FI_MAE (min at epoch ≥ 41, ↑ up = better / lower MAE)")

# Shared family legend at bottom
handles = [
    plt.Line2D([0], [0], marker=FAMILY_MARKERS[fam], color="w", label=fam,
               markerfacecolor=FAMILY_COLORS[fam], markeredgecolor="#1F2937",
               markersize=10 if fam == "Self-Developed" else 7.5, linestyle="None")
    for fam in FAMILY_COLORS
]
handles.append(plt.Line2D([0], [0], color="#1F2937", linestyle="--", lw=1.6, label="Verified Pareto Frontier (excl. †)"))
fig.legend(handles=handles, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.01), fontsize=8.3)
fig.suptitle("HiFUNet Matrix 1 (12/12 Complete) — Parameter-Efficiency Pareto Frontiers (val, 1,890 images, 640×640)",
             fontsize=13, fontweight="bold", y=0.99)
fig.tight_layout(rect=[0, 0.08, 1, 0.94])
fig.savefig(OUT_DIR / "fig1_matrix1_pareto_dual.png", dpi=220)
fig.savefig(OUT_DIR / "fig1_matrix1_pareto_dual.svg")
plt.close(fig)


# ------------------------------------------------------------------
# FIGURE 2: 4-Stage Training Dynamics (mAP50-95, FI_MAE, total_loss)
# ------------------------------------------------------------------
fig, axes = plt.subplots(3, 1, figsize=(13.2, 10.2), sharex=True)
stages = [
    (1, 40,  "#EFF6FF", "S1: Detection Warmup\n(ep 1–40)"),
    (41, 50, "#FEFCE8", "S2: FI Warmup\n(ep 41–50)"),
    (51, 80, "#ECFDF5", "S3: Local Adaptation\n(ep 51–80)"),
    (81, 100,"#F5F3FF", "S4: Joint Finetune\n(ep 81–100)"),
]

HIGHLIGHT = {
    "MobileOne-S2":        ("#0072B2", 2.2, "-",  1.0),
    "MobileOne-S1":        ("#009E73", 1.9, "-",  0.95),
    "RepViT-M1.1":         ("#7B61FF", 1.7, "--", 0.9),
    "MNASNet-1.3":         ("#E69F00", 1.5, "-.", 0.9),
    "ShuffleNetV2-x2.0":   ("#0EA5E9", 1.5, ":",  0.95),
    "PVTv2-B0":            ("#CC79A7", 1.4, "--", 0.85),
    "HiFUNet-Tiny (Ours)": ("#DC2626", 2.4, "-",  1.0),
    "HiFUNet-Full (Ours)": ("#F97316", 2.0, "--", 0.95),
}

for ax in axes:
    for x0, x1, col, label in stages:
        ax.axvspan(x0, x1, color=col, alpha=0.85, zorder=0)
        if x0 > 1:
            ax.axvline(x0 - 0.5, color="#94A3B8", linestyle=":", linewidth=0.9, zorder=1)
    ax.set_xlim(1, 100)

# Stage labels cleanly inside top band (zero title collision)
for x0, x1, _, label in stages:
    axes[0].text((x0 + x1) / 2, 0.903, label, ha="center", va="top",
                 fontsize=7.9, fontweight="bold", color="#334155")

for d in sorted(DATA, key=lambda x: x["name"] in HIGHLIGHT):
    csv_path = RUNS_DIR / d["dir"] / "hifunet_detection_fi/results.csv"
    with open(csv_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    ep = np.array([int(r["epoch"]) for r in rows])
    map95 = np.array([float(r["metrics/mAP50-95"]) for r in rows])
    fi = np.array([float(r["val/fi_mae"]) for r in rows])
    tot = np.array([float(r["train/total_loss"]) for r in rows])

    if d["name"] in HIGHLIGHT:
        color, lw, ls, alpha = HIGHLIGHT[d["name"]]
        lbl = f"{d['name']} ({d['params_train_M']:.2f}M)"
        z = 4 if "Ours" in d["name"] or d["name"] == "MobileOne-S2" else 3
    else:
        color, lw, ls, alpha = "#94A3B8", 0.95, "-", 0.55
        lbl = None
        z = 2

    axes[0].plot(ep, map95, color=color, lw=lw, ls=ls, alpha=alpha, label=lbl, zorder=z)
    fi_mask = ep >= 41
    axes[1].plot(ep[fi_mask], fi[fi_mask], color=color, lw=lw, ls=ls, alpha=alpha, zorder=z)
    axes[2].plot(ep, tot, color=color, lw=lw, ls=ls, alpha=alpha, zorder=z)

# Add subtle label for the 4 background muted curves
axes[0].plot([], [], color="#94A3B8", lw=1.0, alpha=0.65,
             label="Other 4 baselines (MobileNetV3-L, EFV2-S1, MV4†, EMOv2-5M)")

axes[0].set_ylim(0.55, 0.912)
axes[0].set_ylabel("val mAP50-95")
axes[0].set_title("A. Validation Detection mAP50-95 across 4 Curriculum Stages", loc="left", pad=8)
axes[0].annotate("Stage 1 gap!\nTiny=0.8102 vs S2=0.8558 (-0.0456)",
                 xy=(40, 0.8102), xytext=(14, 0.635),
                 fontsize=8.0, color="#991B1B", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.3", fc="#FEF2F2", ec="#DC2626", lw=0.8),
                 arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.1))

axes[1].set_ylim(0.055, 0.21)
axes[1].set_ylabel("val FI_MAE (lower = better)")
axes[1].set_title("B. Validation Fatigue-Index MAE (post Stage 1, epoch 41–100)", loc="left")
axes[1].annotate("Tiny 0.0609@99\n(#2 overall, Δ=+0.0002 vs S2)",
                 xy=(99, 0.0609), xytext=(69, 0.145),
                 fontsize=8.0, color="#991B1B", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.3", fc="#FEF2F2", ec="#DC2626", lw=0.8),
                 arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.1))

axes[2].set_ylim(-3.55, 0.95)
axes[2].axhline(0.0, color="#475569", lw=0.9, ls="-", alpha=0.6)
axes[2].set_ylabel("train total_loss")
axes[2].set_xlabel("Epoch")
axes[2].set_title("C. Training Total Loss — Uncertainty Weighting Drift in Tiny / Full", loc="left")
axes[2].annotate("uncertainty log_vars drift → -4.0 clamp\nTiny: -3.249 | Full: -3.196",
                 xy=(99, -3.249), xytext=(55, -2.65),
                 fontsize=8.0, color="#9A3412", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.3", fc="#FFF7ED", ec="#EA580C", lw=0.8),
                 arrowprops=dict(arrowstyle="->", color="#EA580C", lw=1.1))

handles2, labels2 = axes[0].get_legend_handles_labels()
fig.legend(handles2, labels2, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.005), fontsize=8.0)
fig.suptitle("HiFUNet Matrix 1 — 4-Stage Training Dynamics Across All 12 Models", fontsize=13.5, fontweight="bold", y=0.985)
fig.tight_layout(rect=[0, 0.075, 1, 0.96])
fig.savefig(OUT_DIR / "fig2_matrix1_training_dynamics_12models.png", dpi=220)
fig.savefig(OUT_DIR / "fig2_matrix1_training_dynamics_12models.svg")
plt.close(fig)


# ------------------------------------------------------------------
# FIGURE 3: Stage 1 (ep40) -> Best mAP Dumbbell + Per-Class Metrics
# ------------------------------------------------------------------
ordered = sorted(DATA, key=lambda x: x["best_map95"])  # bottom-to-top
names = [d["name"] for d in ordered]
y_pos = np.arange(len(ordered))

fig, axes = plt.subplots(1, 2, figsize=(14.4, 6.4), sharey=True)

# Panel A: ep40 -> best mAP50-95 dumbbell
ax = axes[0]
for i, d in enumerate(ordered):
    is_ours = (d["family"] == "Self-Developed")
    col = "#DC2626" if is_ours else "#0072B2"
    ax.plot([d["ep40_map95"], d["best_map95"]], [i, i], color=col, lw=3.0 if is_ours else 2.2, alpha=0.85, zorder=2)
    ax.scatter(d["ep40_map95"], i, color="white", edgecolors=col, s=55, linewidths=1.8, zorder=3,
               label="ep40 (end of Stage 1)" if i == 0 else None)
    ax.scatter(d["best_map95"], i, color=col, edgecolors="#111827", s=70 if is_ours else 58, linewidths=0.9, zorder=4,
               label="best mAP50-95 (final)" if i == 0 else None)
    gain = d["best_map95"] - d["ep40_map95"]
    ax.text(max(d["best_map95"], d["ep40_map95"]) + 0.0035, i, f"+{gain:.4f}",
            va="center", ha="left", fontsize=7.8,
            fontweight="bold" if is_ours or gain > 0.03 else "normal",
            color="#991B1B" if is_ours else "#334155")

ax.set_yticks(y_pos)
ax.set_yticklabels([f"{d['name']} ({d['params_train_M']:.2f}M)" for d in ordered], fontsize=8.8)
for tick_lbl, d in zip(ax.get_yticklabels(), ordered):
    if d["family"] == "Self-Developed":
        tick_lbl.set_fontweight("bold")
        tick_lbl.set_color("#9A3412")
ax.set_xlim(0.68, 0.905)
ax.set_xlabel("val mAP50-95")
ax.set_title("A. Stage 1 End (ep40) → Final Best mAP50-95 Gap", loc="left")
ax.legend(loc="lower right", fontsize=8.2)

# Panel B: Awake vs Drowsy mAP50-95 + drowsy Recall annotation
ax2 = axes[1]
bh = 0.36
awake_vals = [d["awake_map95"] for d in ordered]
drowsy_vals = [d["drowsy_map95"] for d in ordered]
ax2.barh(y_pos + bh / 2, awake_vals, height=bh, color="#38BDF8", edgecolor="#0369A1", lw=0.6, label="awake mAP50-95 (GT=809)")
ax2.barh(y_pos - bh / 2, drowsy_vals, height=bh, color="#FB923C", edgecolor="#C2410C", lw=0.6, label="drowsy mAP50-95 (GT=1081)")
for i, d in enumerate(ordered):
    xmax = max(d["awake_map95"], d["drowsy_map95"])
    ax2.text(xmax + 0.0025, i, f"drowsy R={d['drowsy_R']:.4f}",
             va="center", ha="left", fontsize=7.6, color="#1F2937")
ax2.set_xlim(0.74, 0.925)
ax2.set_xlabel("Per-class mAP50-95 (final epoch CSV)")
ax2.set_title("B. Per-Class Detection & Drowsy Recall", loc="left")
ax2.legend(loc="lower right", fontsize=8.2)

fig.suptitle("HiFUNet Matrix 1 — Stage Convergence Diagnosis & Per-Class Performance (12/12 Complete)",
             fontsize=13, fontweight="bold", y=0.98)
fig.tight_layout(rect=[0, 0, 1, 0.94])
fig.savefig(OUT_DIR / "fig3_matrix1_stage_gain_and_perclass.png", dpi=220)
fig.savefig(OUT_DIR / "fig3_matrix1_stage_gain_and_perclass.svg")
plt.close(fig)

print("GENERATED_ALL_3_FIGURES_OK")
for fn in ["fig1_matrix1_pareto_dual.png", "fig2_matrix1_training_dynamics_12models.png", "fig3_matrix1_stage_gain_and_perclass.png"]:
    p = OUT_DIR / fn
    print(" ", p, p.stat().st_size, "bytes")
