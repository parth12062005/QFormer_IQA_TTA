import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

# Load benchmark data
df = pd.read_csv('/home/ovais/QFormer_IQA_TTA/scratch/gated_marq_tta_results.csv')

# Focus on the winning gate: L_desc10 (Aspect Energy) and H_query (Spectral Entropy)
# Compare: Zero-Shot (100% saved), Gated (50% saved), Full TTA (0% saved)
datasets = ['EvalMI-Val (800)', 'AGHI-QA (800)', 'AGIQA-20K (1320)', 'AGIQA-3K (800)', 'Q-Eval (800)']
labels = ['EvalMI-Val', 'AGHI-QA\n(Human OOD)', 'AGIQA-20K\n(Generator)', 'AGIQA-3K\n(Multi-Aspect)', 'Q-Eval\n(Domain Shift)', 'Benchmark\nAverage']

zs_scores = []
gated_50_scores = []
full_scores = []

for ds in datasets:
    sub = df[(df['dataset'] == ds) & (df['gate'] == 'L_desc10 (Aspect Energy)')]
    zs = sub[sub['pct_skipped_target'] == 1.0]['srcc'].iloc[0]
    g50 = sub[sub['pct_skipped_target'] == 0.5]['srcc'].iloc[0]
    full = sub[sub['pct_skipped_target'] == 0.0]['srcc'].iloc[0]
    zs_scores.append(zs)
    gated_50_scores.append(g50)
    full_scores.append(full)

# Add Benchmark Average
zs_scores.append(np.mean(zs_scores))
gated_50_scores.append(np.mean(gated_50_scores))
full_scores.append(np.mean(full_scores))

x = np.arange(len(labels))
width = 0.26

fig, ax = plt.subplots(figsize=(14, 7))
rects1 = ax.bar(x - width, zs_scores, width, label='Zero-Shot Baseline (0% Compute, No TTA)', color='#9ecae1', edgecolor='#3182bd', linewidth=1.2)
rects2 = ax.bar(x, gated_50_scores, width, label='Gated MARQ-TTA (50% Compute Saved, τ=0.50)', color='#31a354', edgecolor='#006d2c', linewidth=1.5, hatch='//')
rects3 = ax.bar(x + width, full_scores, width, label='Full MARQ-TTA (100% Compute, All Adapted)', color='#fd8d3c', edgecolor='#e6550d', linewidth=1.2)

ax.set_ylabel('Spearman Rank Correlation (SRCC)', fontsize=12, fontweight='bold')
ax.set_title('Gated MARQ-TTA Efficiency Milestone: 50% Compute Saved with Near-Full Gain Retention', fontsize=14, fontweight='bold', pad=15)
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=11, fontweight='semibold')
ax.set_ylim(0.25, 0.96)
ax.legend(fontsize=11, loc='upper right', framealpha=0.95)
ax.grid(axis='y', linestyle='--', alpha=0.5)

# Value labels on bars
for rects in [rects1, rects2, rects3]:
    for rect in rects:
        h = rect.get_height()
        ax.annotate(f'{h:.4f}',
                    xy=(rect.get_x() + rect.get_width() / 2, h),
                    xytext=(0, 4),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=9, rotation=0, fontweight='bold')

plt.tight_layout()
plt.savefig('/home/ovais/QFormer_IQA_TTA/scratch/gated_marq_sweet_spot_bars.png', dpi=300)
plt.close()
print('Successfully generated /home/ovais/QFormer_IQA_TTA/scratch/gated_marq_sweet_spot_bars.png')
