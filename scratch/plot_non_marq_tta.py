#!/usr/bin/env python3
"""
Generate publication-quality plot images showing non-MARQ TTA baseline trajectories
(TTA-IQA, LLM-TTA, SSA) across all 6 datasets for steps 0, 5, 15, 25 under both
query-only and layernorm-only parameter modes.
"""
import os
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ARTIFACT_DIR = "/home/ovais/.gemini/antigravity-cli/brain/3dea6cca-cb22-492a-9f6c-5511b59e5b43"
SCRATCH_DIR = "/home/ovais/QFormer_IQA_TTA/scratch"
TRAJ_CSV = f"{SCRATCH_DIR}/benchmark_tta_v2_trajectory_1f8b7dcb.csv"

# Load trajectory data
with open(TRAJ_CSV) as f:
    rows = list(csv.DictReader(f))

datasets = [
    ("EvalMI-Val (800)", "EvalMI-Val (800) [Source Domain]", "srcc"),
    ("AGIQA-20K (1320)", "AGIQA-20K (1320)", "srcc"),
    ("AGHI-QA (800)", "AGHI-QA (800) [Human OOD]", "srcc"),
    ("Q-Eval-Full (8566)", "Q-Eval-Full (8566) [Open-Domain]", "srcc"),
    ("AGIQA-3K (800)", "AGIQA-3K (800)", "srcc"),
    ("HPDv2 (7725 pairs)", "HPDv2 (7725 pairs) [Pair Acc %]", "pair_acc"),
]

methods = [
    ("01_TTA_IQA", "TTA-IQA (ICCV '23)", "#e74c3c"),     # Red
    ("02_LLM_TTA", "LLM-TTA (MLLM)", "#2980b9"),        # Blue
    ("03_SSA", "SSA (ICLR '25)", "#27ae60"),            # Green
]

modes = [
    ("query", "Query Only (24k params)", "-", "o"),
    ("layernorm", "LayerNorm Only (67k params)", "--", "s"),
]

target_steps = [0, 1, 2, 3, 4, 5, 10, 15, 20, 25]
key_steps = [0, 5, 15, 25]

# Build lookup table: (method, mode, dataset, step) -> metric value
data = {}
for r in rows:
    m = r["method"]
    mode = r["param_mode"]
    d = r["dataset"]
    s = int(r["step"])
    val = float(r["srcc"]) if r["srcc"] else float(r["pair_acc"])
    data[(m, mode, d, s)] = val

zs_vals = {d[0]: data[("00_Zero_Shot", "none", d[0], 0)] for d in datasets}

# -----------------------------------------------------------------------------
# FIGURE 1: 6-Panel Trajectory Plot (Steps 0 to 25, Query vs LayerNorm)
# -----------------------------------------------------------------------------
fig, axes = plt.subplots(2, 3, figsize=(18, 11), dpi=200)
axes = axes.flatten()

for idx, (d_key, d_title, metric_name) in enumerate(datasets):
    ax = axes[idx]
    zs = zs_vals[d_key]
    
    # Plot Zero-Shot baseline reference line
    ax.axhline(zs, color="#2c3e50", linestyle=":", linewidth=1.8, label=f"Zero-Shot ({zs:.4f})", alpha=0.85)
    
    for m_key, m_lbl, m_color in methods:
        for mode_key, mode_lbl, l_style, marker in modes:
            pts = [data.get((m_key, mode_key, d_key, s), None) for s in target_steps]
            if None in pts:
                continue
            
            label = f"{m_lbl} [{mode_key}]"
            ax.plot(target_steps, pts, linestyle=l_style, marker=marker, markersize=5,
                    linewidth=1.8, color=m_color, alpha=0.9 if mode_key=="query" else 0.65,
                    label=label)
            
            # Annotate steps 5, 15, 25 with small markers
            for s_annot in [5, 15, 25]:
                val_s = data.get((m_key, mode_key, d_key, s_annot), None)
                if val_s is not None:
                    ax.scatter([s_annot], [val_s], s=40, color=m_color, edgecolors="black", zorder=4)

    ax.set_title(d_title, fontsize=12, fontweight="bold", pad=8)
    ax.set_xlabel("Adaptation Steps (T)", fontsize=10)
    ax.set_ylabel("SRCC" if metric_name == "srcc" else "Pair Accuracy (%)", fontsize=10)
    ax.set_xticks([0, 5, 10, 15, 20, 25])
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.tick_params(labelsize=9)

# Single common legend at top
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.99),
           ncol=7, fontsize=9.5, frameon=True, fancybox=True, shadow=True)

fig.suptitle("Non-MARQ TTA Baselines: Trajectory Evolution Across Steps (0, 5, 15, 25)\nComparing Query-Only (solid) vs. LayerNorm-Only (dashed)",
             fontsize=15, fontweight="bold", y=1.04)
plt.tight_layout()

fig1_path_art = f"{ARTIFACT_DIR}/non_marq_tta_trajectories.png"
fig1_path_scr = f"{SCRATCH_DIR}/non_marq_tta_trajectories.png"
fig.savefig(fig1_path_art, bbox_inches="tight")
fig.savefig(fig1_path_scr, bbox_inches="tight")
plt.close(fig)
print(f"[Done] Saved Fig 1 -> {fig1_path_art}")

# -----------------------------------------------------------------------------
# FIGURE 2: Grouped Bar Chart of Delta at Steps 5, 15, and 25 (All 6 Datasets)
# -----------------------------------------------------------------------------
from matplotlib.gridspec import GridSpec

fig = plt.figure(figsize=(22, 8), dpi=200)
gs = GridSpec(1, 3, width_ratios=[4.2, 4.2, 1.9], figure=fig)
ax_q = fig.add_subplot(gs[0, 0])
ax_ln = fig.add_subplot(gs[0, 1], sharey=ax_q)
ax_hpd = fig.add_subplot(gs[0, 2])

bar_steps = [5, 15, 25]
step_colors = {"01_TTA_IQA": ["#f1948a", "#e74c3c", "#b03a2e"],
               "02_LLM_TTA": ["#85c1e9", "#2980b9", "#1a5276"],
               "03_SSA":     ["#82e0aa", "#27ae60", "#196f3d"]}

step_labels = ["Step 5", "Step 15", "Step 25"]

# 5 scalar datasets (EvalMI, AGIQA-20K, AGHI-QA, Q-Eval, AGIQA-3K)
scalar_datasets = datasets[:5]
n_ds = len(scalar_datasets)
x_base = np.arange(n_ds) * 4.0  # spacing per dataset

for ax_curr, (mode_key, mode_title) in [(ax_q, ("query", "Query Only (24k params) — 5 Datasets")),
                                        (ax_ln, ("layernorm", "LayerNorm Only (67k params) — 5 Datasets"))]:
    for m_idx, (m_key, m_lbl, _) in enumerate(methods):
        for s_idx, s in enumerate(bar_steps):
            deltas = []
            for d_key, _, _ in scalar_datasets:
                zs = zs_vals[d_key]
                val = data.get((m_key, mode_key, d_key, s), zs)
                deltas.append(val - zs)
            
            offset = (m_idx * 3 + s_idx) * 0.32 - 1.2
            ax_curr.bar(x_base + offset, deltas, width=0.28,
                        color=step_colors[m_key][s_idx],
                        label=f"{m_lbl.split(' ')[0]} [S{s}]" if ax_curr == ax_q else "",
                        edgecolor="black", linewidth=0.5)

    ax_curr.axhline(0, color="black", linewidth=1.2)
    ax_curr.set_title(mode_title, fontsize=12, fontweight="bold", pad=10)
    ax_curr.set_xticks(x_base + 0.1)
    ax_curr.set_xticklabels([d[0].split(" ")[0] for d in scalar_datasets], fontsize=10.5, fontweight="bold")
    ax_curr.set_ylabel("Delta SRCC relative to Zero-Shot", fontsize=11)
    ax_curr.grid(True, axis="y", linestyle="--", alpha=0.4)

ax_q.legend(ncol=3, loc="lower left", fontsize=8.2, framealpha=0.9)

# Panel 3: HPDv2 Pairwise Accuracy Delta (%)
hpd_key = "HPDv2 (7725 pairs)"
zs_hpd = zs_vals[hpd_key]
hpd_modes = [("query", "Query"), ("layernorm", "LayerNorm")]
x_hpd_base = np.array([0.0, 3.8])

for mode_idx, (mode_key, mode_lbl) in enumerate(hpd_modes):
    for m_idx, (m_key, m_lbl, _) in enumerate(methods):
        for s_idx, s in enumerate(bar_steps):
            val = data.get((m_key, mode_key, hpd_key, s), zs_hpd)
            delta_acc = val - zs_hpd
            offset = (m_idx * 3 + s_idx) * 0.30 - 1.2
            ax_hpd.bar(x_hpd_base[mode_idx] + offset, delta_acc, width=0.26,
                       color=step_colors[m_key][s_idx],
                       edgecolor="black", linewidth=0.5)

ax_hpd.axhline(0, color="black", linewidth=1.2)
ax_hpd.set_title("HPDv2: Delta Pair Acc (%)", fontsize=12, fontweight="bold", pad=10)
ax_hpd.set_xticks(x_hpd_base + 0.1)
ax_hpd.set_xticklabels(["Query Only", "LayerNorm"], fontsize=10.5, fontweight="bold")
ax_hpd.set_ylabel("Delta Accuracy (%)", fontsize=11)
ax_hpd.grid(True, axis="y", linestyle="--", alpha=0.4)

fig.suptitle("Delta Performance from Zero-Shot at Steps 5, 15, and 25 for Non-MARQ TTA Baselines\n(Left: Query-Only | Middle: LayerNorm-Only | Right: HPDv2 Pairwise Accuracy)",
             fontsize=14, fontweight="bold", y=0.98)
plt.tight_layout()

fig2_path_art = f"{ARTIFACT_DIR}/non_marq_tta_step_comparison_bars.png"
fig2_path_scr = f"{SCRATCH_DIR}/non_marq_tta_step_comparison_bars.png"
fig.savefig(fig2_path_art, bbox_inches="tight")
fig.savefig(fig2_path_scr, bbox_inches="tight")
plt.close(fig)
print(f"[Done] Saved Fig 2 -> {fig2_path_art}")

# -----------------------------------------------------------------------------
# FIGURE 3: Publication-Quality Styled Graphical Summary Table
# -----------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(18, 9), dpi=220)
ax.axis("off")

table_data = []
# Headers
col_labels = ["Dataset", "Method", "Mode", "Step 0 (ZS)", "Step 5", "Delta (S5)", "Step 15", "Delta (S15)", "Step 25", "Delta (S25)"]

for d_key, _, metric in datasets:
    zs = zs_vals[d_key]
    fmt = ".4f" if metric == "srcc" else ".2f"
    for m_key, m_lbl, _ in methods:
        for mode_key, _, _, _ in modes:
            s5 = data.get((m_key, mode_key, d_key, 5), zs)
            s15 = data.get((m_key, mode_key, d_key, 15), zs)
            s25 = data.get((m_key, mode_key, d_key, 25), zs)
            d5 = s5 - zs
            d15 = s15 - zs
            d25 = s25 - zs
            
            table_data.append([
                d_key,
                m_lbl.split(" ")[0],
                mode_key,
                f"{zs:{fmt}}",
                f"{s5:{fmt}}",
                f"{d5:+{fmt}}",
                f"{s15:{fmt}}",
                f"{d15:+{fmt}}",
                f"{s25:{fmt}}",
                f"{d25:+{fmt}}",
            ])

table = ax.table(cellText=table_data, colLabels=col_labels, loc="center", cellLoc="center")
table.auto_set_font_size(False)
table.set_fontsize(8.5)
table.scale(1.0, 1.35)

# Styling
for (row_idx, col_idx), cell in table.get_celld().items():
    if row_idx == 0:
        cell.set_facecolor("#2c3e50")
        cell.set_text_props(color="white", fontweight="bold")
    else:
        # Alternating row colors
        cell.set_facecolor("#fdfefe" if (row_idx // 6) % 2 == 0 else "#f4f6f7")
        # Color deltas
        if col_idx in (5, 7, 9):
            text = cell.get_text().get_text()
            try:
                val = float(text)
                if val > 0.0005:
                    cell.set_facecolor("#d4efdf")  # Green
                    cell.set_text_props(color="#196f3d", fontweight="bold")
                elif val < -0.0005:
                    cell.set_facecolor("#fadbd8")  # Red
                    cell.set_text_props(color="#922b21", fontweight="bold")
            except:
                pass

plt.title("Non-MARQ TTA Baselines: Comprehensive Results at Steps 0, 5, 15, and 25\n(Query-Only vs. LayerNorm-Only Across All 6 Datasets)",
          fontsize=13, fontweight="bold", pad=20)

fig3_path_art = f"{ARTIFACT_DIR}/non_marq_tta_summary_table.png"
fig3_path_scr = f"{SCRATCH_DIR}/non_marq_tta_summary_table.png"
fig.savefig(fig3_path_art, bbox_inches="tight")
fig.savefig(fig3_path_scr, bbox_inches="tight")
plt.close(fig)
print(f"[Done] Saved Fig 3 -> {fig3_path_art}")
