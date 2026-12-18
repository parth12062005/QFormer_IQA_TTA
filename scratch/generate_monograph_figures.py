import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.patches as patches

# Set high-quality styling
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['mathtext.fontset'] = 'cm'
plt.rcParams['axes.edgecolor'] = '#333333'
plt.rcParams['axes.linewidth'] = 1.0

# -------------------------------------------------------------
# FIGURE 1: Radial-Tangential Gradient Decomposition & Null-Space Geometry
# -------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(18, 5.5), dpi=300)

# Panel A: Radial-Tangential Subspace Decomposition
ax1 = axes[0]
ax1.set_title(r"$\mathbf{(a)\; Radial\text{--}Tangential\; Dual\; Space\; Decomposition}$", fontsize=12, pad=12, fontweight='bold', color='#111827')

# Draw coordinate system
ax1.axhline(0, color='#9ca3af', linestyle='--', linewidth=0.8)
ax1.axvline(0, color='#9ca3af', linestyle='--', linewidth=0.8)

# Diagonal: Radial centroid subspace span(1)
t = np.linspace(-3.5, 3.5, 100)
ax1.plot(t, t, color='#1e3a8a', linewidth=2.5, label=r"$\mathcal{V}_{\parallel} = \mathrm{span}(\mathbf{1}) \quad (\text{Radial Centroid Subspace})$")

# Orthogonal hyperplane H_0 (x + y = 0)
ax1.plot(t, -t, color='#b91c1c', linewidth=2.5, label=r"$\mathcal{H}_0 = \mathbf{1}^{\perp} \quad (\text{Tangential Ordinal Subspace})$")

# Current prediction y_MM
y_mm = np.array([1.2, 2.6])
y_pr = np.array([0.5, 0.5])
ax1.scatter([y_mm[0]], [y_mm[1]], color='#7c3aed', s=120, zorder=5, label=r"$\hat{\mathbf{y}}_{\mathrm{MM}} \in \mathbb{R}^B$")
ax1.scatter([y_pr[0]], [y_pr[1]], color='#059669', s=120, zorder=5, label=r"$\mathbf{y}_{\mathrm{prior}} \in \mathbb{R}^B$")

# Decompose gradient of Hybrid
# g_parallel along span(1), g_perp along H_0
grad_total = np.array([-1.5, -0.5])
# Projections
v_par = np.array([1, 1]) / np.sqrt(2)
v_perp = np.array([-1, 1]) / np.sqrt(2)
g_par_proj = np.dot(grad_total, v_par) * v_par
g_perp_proj = np.dot(grad_total, v_perp) * v_perp

# Draw arrows
ax1.annotate('', xy=(y_mm[0] + grad_total[0], y_mm[1] + grad_total[1]), xytext=(y_mm[0], y_mm[1]),
             arrowprops=dict(facecolor='#111827', edgecolor='#111827', width=1.8, headwidth=8, shrink=0.05))
ax1.text(y_mm[0] + grad_total[0] - 0.2, y_mm[1] + grad_total[1] - 0.3, r"$\nabla \mathcal{L}_{\mathrm{Hybrid}}$", fontsize=11, fontweight='bold')

ax1.annotate('', xy=(y_mm[0] + g_par_proj[0], y_mm[1] + g_par_proj[1]), xytext=(y_mm[0], y_mm[1]),
             arrowprops=dict(facecolor='#1e3a8a', edgecolor='#1e3a8a', width=1.5, headwidth=7, shrink=0.05, linestyle='--'))
ax1.text(y_mm[0] + g_par_proj[0] + 0.1, y_mm[1] + g_par_proj[1] - 0.2, r"$\mathbf{g}_{\parallel} \ (\text{MSE Anchor})$", fontsize=10, color='#1e3a8a', fontweight='bold')

ax1.annotate('', xy=(y_mm[0] + g_perp_proj[0], y_mm[1] + g_perp_proj[1]), xytext=(y_mm[0], y_mm[1]),
             arrowprops=dict(facecolor='#b91c1c', edgecolor='#b91c1c', width=1.5, headwidth=7, shrink=0.05, linestyle='--'))
ax1.text(y_mm[0] + g_perp_proj[0] - 1.2, y_mm[1] + g_perp_proj[1] + 0.1, r"$\mathbf{g}_{\perp} \ (\text{Prior-GapRank})$", fontsize=10, color='#b91c1c', fontweight='bold')

ax1.set_xlim(-3.5, 3.5)
ax1.set_ylim(-3.5, 3.5)
ax1.set_xlabel(r"Sample Coordinate $y_1$", fontsize=10)
ax1.set_ylabel(r"Sample Coordinate $y_2$", fontsize=10)
ax1.legend(loc='lower right', fontsize=8.5, framealpha=0.92)
ax1.grid(True, linestyle=':', alpha=0.5)

# Panel B: Theorem 1 Null-Space Dissipation in Group Contrastive
ax2 = axes[1]
ax2.set_title(r"$\mathbf{(b)\; Theorem\; 1:\; 99.87\%\; Null\text{--}Space\; Dissipation}$", fontsize=12, pad=12, fontweight='bold', color='#111827')

labels = ['Prior-GC-768\n(768D Queries)', 'Prior-GC-128\n(128D Penult)', 'Comb_MSE+GapRank\n(Head-Aligned)']
head_aligned = [0.13, 0.78, 100.0]
null_space = [99.87, 99.22, 0.0]

x = np.arange(len(labels))
width = 0.45

rects1 = ax2.bar(x - width/2, head_aligned, width, label=r'Head-Aligned Energy ($\mathcal{V}_{\parallel} = \mathrm{span}(\mathbf{w})$)', color='#10b981', edgecolor='#065f46')
rects2 = ax2.bar(x + width/2, null_space, width, label=r'Null-Space Dissipation ($\mathcal{V}_{\perp} = \mathrm{null}(\mathbf{w}^{\top})$)', color='#ef4444', edgecolor='#991b1b')

ax2.set_ylabel(r"Percentage of Gradient Energy ($\%$)", fontsize=10)
ax2.set_xticks(x)
ax2.set_xticklabels(labels, fontsize=9.5, fontweight='medium')
ax2.set_ylim(0, 115)
ax2.legend(loc='upper right', fontsize=8.5, framealpha=0.92)
ax2.grid(axis='y', linestyle=':', alpha=0.6)

# Annotate values
for r in rects1:
    h = r.get_height()
    ax2.text(r.get_x() + r.get_width()/2., h + 2, f"{h:.2f}%", ha='center', va='bottom', fontsize=8.5, fontweight='bold', color='#065f46')
for r in rects2:
    h = r.get_height()
    ax2.text(r.get_x() + r.get_width()/2., h + 2, f"{h:.2f}%", ha='center', va='bottom', fontsize=8.5, fontweight='bold', color='#991b1b')

# Panel C: Confidence-Filtered Margin Ranking Dynamics
ax3 = axes[2]
ax3.set_title(r"$\mathbf{(c)\; Prior\text{--}GapRank:\; Noise\; Gating\; \&\; Separation}$", fontsize=12, pad=12, fontweight='bold', color='#111827')

delta_pr = np.linspace(-0.10, 0.10, 200)
# Margin hinge loss vs Delta y_pr
threshold = 0.03
gated_mask = np.abs(delta_pr) > threshold

ax3.axvspan(-threshold, threshold, color='#fee2e2', alpha=0.6, label=r'Noise Floor ($|\Delta y_{\mathrm{prior}}| \le 0.03$ Filtered Out)')
ax3.axvline(-threshold, color='#dc2626', linestyle='--', linewidth=1.2)
ax3.axvline(threshold, color='#dc2626', linestyle='--', linewidth=1.2)

# Illustrate gradient magnitude for an inverted pair
grad_mag = np.where(gated_mask, 1.0, 0.0)
ax3.plot(delta_pr, grad_mag, color='#2563eb', linewidth=2.5, label=r'Rank Margin Gradient Magnitude $\|\mathbf{g}_{\mathrm{rank}}\|$')

ax3.text(0.0, 0.45, r"$\mathbf{Zero\; Gradient}$" "\n" r"$97.7\%\; \mathrm{Noise\; Suppressed}$", ha='center', va='center', fontsize=9.5, color='#991b1b', fontweight='bold')
ax3.text(0.065, 0.85, r"$\mathbf{Active\; Separation}$" "\n" r"$|\mathbf{g}| = \frac{1}{|\mathcal{P}_{\Delta}|}$", ha='center', va='center', fontsize=9.5, color='#1e3a8a', fontweight='bold')
ax3.text(-0.065, 0.85, r"$\mathbf{Active\; Separation}$" "\n" r"$|\mathbf{g}| = \frac{1}{|\mathcal{P}_{\Delta}|}$", ha='center', va='center', fontsize=9.5, color='#1e3a8a', fontweight='bold')

ax3.set_xlabel(r"Prior Teacher Quality Difference $\Delta y_{\mathrm{prior}} = y_{\mathrm{prior}, i} - y_{\mathrm{prior}, j}$", fontsize=9.5)
ax3.set_ylabel(r"Applied Normal Gradient Scale", fontsize=10)
ax3.set_xlim(-0.10, 0.10)
ax3.set_ylim(-0.1, 1.25)
ax3.legend(loc='upper right', fontsize=8.5, framealpha=0.92)
ax3.grid(True, linestyle=':', alpha=0.5)

plt.tight_layout()
plt.savefig('/home/ovais/QFormer_IQA_TTA/figures/fig_radial_tangential_decomposition.pdf', format='pdf', bbox_inches='tight')
plt.savefig('/home/ovais/QFormer_IQA_TTA/figures/fig_radial_tangential_decomposition.png', format='png', dpi=300, bbox_inches='tight')
plt.close()
print("Saved fig_radial_tangential_decomposition.pdf and .png successfully!")

# -------------------------------------------------------------
# FIGURE 2: 6-Dataset Pareto Frontiers, Latency Scaling & Variance
# -------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(18, 5.2), dpi=300)

# Panel A: AGHI-QA Pareto Frontier (SRCC vs Final MSE)
ax1 = axes[0]
ax1.set_title(r"$\mathbf{(a)\; AGHI\text{--}QA\; (OOD):\; Pareto\; Frontier\; (SRCC\; vs.\; MSE)}$", fontsize=12, pad=12, fontweight='bold', color='#111827')

# Data points: (final_mse * 1000, srcc)
# Baseline: (5.2, 0.5772)
# Comb_MSE+GapRank: (4.9, 0.5781)
# Comb_Huber+GapRank: (5.0, 0.5777)
# Huber-0.05: (5.3, 0.5765)
# MAE: (5.8, 0.5734)
# Prior-GapRank: (6.0, 0.5728)
# Prior-GC-768: (6.8, 0.5680)
# Pearson: (43.6, 0.5330)

variants = [
    (r"Comb_MSE+GapRank (Upgrade)", 4.9, 0.5781, '#10b981', 'o', 140, True),
    (r"Comb_Huber+GapRank", 5.0, 0.5777, '#047857', 's', 110, False),
    (r"Baseline PriorMSE", 5.2, 0.5772, '#2563eb', 'D', 120, True),
    (r"Huber-0.05", 5.3, 0.5765, '#f59e0b', '^', 100, False),
    (r"MAE (L1)", 5.8, 0.5734, '#d97706', 'v', 90, False),
    (r"Prior-GapRank (Standalone)", 6.0, 0.5728, '#8b5cf6', 'P', 100, False),
    (r"Prior-GC-768 (Family A)", 6.8, 0.5680, '#ef4444', 'X', 110, True),
]

for name, mse, srcc, c, marker, s, annotate in variants:
    ax1.scatter([mse], [srcc], color=c, marker=marker, s=s, zorder=5, label=name)
    if annotate:
        if "Comb_MSE+GapRank" in name:
            ax1.annotate(name, (mse, srcc), textcoords="offset points", xytext=(-20, 10), ha='right', fontsize=8.5, fontweight='bold', color='#047857')
        elif "Baseline" in name:
            ax1.annotate(name, (mse, srcc), textcoords="offset points", xytext=(10, -14), ha='left', fontsize=8.5, fontweight='bold', color='#1e3a8a')
        elif "GC-768" in name:
            ax1.annotate(name, (mse, srcc), textcoords="offset points", xytext=(10, 5), ha='left', fontsize=8.5, fontweight='bold', color='#991b1b')

# Draw Pareto frontier boundary line
ax1.plot([4.9, 5.0, 5.2], [0.5781, 0.5777, 0.5772], color='#059669', linestyle='-', linewidth=2.0, alpha=0.7, label='Pareto Dominant Boundary')

ax1.set_xlabel(r"Mean Squared Error $(\mathrm{MSE} \times 10^{-3}) \quad [\leftarrow \text{Better}]$", fontsize=10)
ax1.set_ylabel(r"Spearman Rank Correlation (SRCC) $\quad [\text{Better} \rightarrow]$", fontsize=10)
ax1.set_xlim(4.5, 7.2)
ax1.set_ylim(0.565, 0.582)
ax1.grid(True, linestyle=':', alpha=0.5)
ax1.legend(loc='lower left', fontsize=7.5, framealpha=0.92)

# Panel B: AGIQA-20K Generator Drift Pareto Frontier
ax2 = axes[1]
ax2.set_title(r"$\mathbf{(b)\; AGIQA\text{--}20K\; (Generator\; Drift):\; SRCC\; vs.\; PLCC}$", fontsize=12, pad=12, fontweight='bold', color='#111827')

# A20K data points: (srcc, plcc)
a20k_points = [
    (r"Comb_Huber+GapRank", 0.7743, 0.7927, '#047857', 's', 130),
    (r"Comb_MSE+GapRank", 0.7740, 0.7924, '#10b981', 'o', 140),
    (r"Huber-0.05", 0.7726, 0.7918, '#f59e0b', '^', 100),
    (r"Baseline PriorMSE", 0.7715, 0.7908, '#2563eb', 'D', 120),
    (r"Prior-GapRank", 0.7718, 0.7910, '#8b5cf6', 'P', 90),
    (r"Prior-GC-768", 0.7684, 0.7883, '#ef4444', 'X', 110),
]

for name, srcc, plcc, c, marker, s in a20k_points:
    ax2.scatter([srcc], [plcc], color=c, marker=marker, s=s, zorder=5, label=name)
    if "Comb" in name or "Baseline" in name:
        offset = (8, -6) if "Baseline" in name else (8, 6)
        ax2.annotate(name, (srcc, plcc), textcoords="offset points", xytext=offset, fontsize=8.5, fontweight='bold', color=c)

# Baseline reference lines
ax2.axvline(0.7715, color='#2563eb', linestyle='--', alpha=0.5)
ax2.axhline(0.7908, color='#2563eb', linestyle='--', alpha=0.5)

ax2.set_xlabel(r"Spearman Rank Correlation (SRCC) $\quad [\text{Better} \rightarrow]$", fontsize=10)
ax2.set_ylabel(r"Pearson Linear Correlation (PLCC) $\quad [\text{Better} \rightarrow]$", fontsize=10)
ax2.set_xlim(0.767, 0.776)
ax2.set_ylim(0.787, 0.794)
ax2.grid(True, linestyle=':', alpha=0.5)
ax2.legend(loc='lower right', fontsize=7.5, framealpha=0.92)

# Panel C: Micro-Benchmark Execution Latency Scaling across Mini-Batch Sizes
ax3 = axes[2]
ax3.set_title(r"$\mathbf{(c)\; Micro\text{--}Benchmark\; Latency\; Scaling\; vs.\; Batch\; Size\; B}$", fontsize=12, pad=12, fontweight='bold', color='#111827')

batch_sizes = [4, 8, 16, 32, 64]
lat_mse = [3.47, 4.24, 3.27, 3.67, 6.70]
lat_comb = [4.33, 3.11, 3.22, 3.55, 6.88]
lat_gc768 = [6.42, 7.42, 6.64, 13.64, 76.39]
lat_mqgc = [93.71, 107.20, 112.58, 102.88, 131.06]

ax3.plot(batch_sizes, lat_comb, 'o-', color='#10b981', linewidth=2.5, label=r'Comb_MSE+GapRank ($3.11\mathrm{~ms}$ at $B=8$)')
ax3.plot(batch_sizes, lat_mse, 'D--', color='#2563eb', linewidth=2.0, label=r'Prior-MSE Baseline ($4.24\mathrm{~ms}$ at $B=8$)')
ax3.plot(batch_sizes, lat_gc768, '^-.', color='#f97316', linewidth=2.0, label=r'Prior-GC-768 ($7.42\mathrm{~ms} \to 76.4\mathrm{~ms}$)')
ax3.plot(batch_sizes, lat_mqgc, 'x-', color='#ef4444', linewidth=2.2, label=r'Prior-MQGC ($107.2\mathrm{~ms}$, $25.3\times$ Slowdown!)')

ax3.set_yscale('log')
ax3.set_xlabel(r"Mini-Batch Size $B$", fontsize=10)
ax3.set_ylabel(r"Step Execution Time (ms, log-scale)", fontsize=10)
ax3.set_xticks(batch_sizes)
ax3.set_xticklabels([r"$4$", r"$8$", r"$16$", r"$32$", r"$64$"])
ax3.grid(True, which='both', linestyle=':', alpha=0.5)
ax3.legend(loc='upper left', fontsize=7.8, framealpha=0.92)

plt.tight_layout()
plt.savefig('/home/ovais/QFormer_IQA_TTA/figures/fig_surrogate_pareto_frontiers.pdf', format='pdf', bbox_inches='tight')
plt.savefig('/home/ovais/QFormer_IQA_TTA/figures/fig_surrogate_pareto_frontiers.png', format='png', dpi=300, bbox_inches='tight')
plt.close()
print("Saved fig_surrogate_pareto_frontiers.pdf and .png successfully!")
