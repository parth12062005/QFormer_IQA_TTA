import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

# Load benchmark sweep data
df = pd.read_csv('/home/ovais/QFormer_IQA_TTA/scratch/gated_marq_tta_results.csv')

plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
fig, axes = plt.subplots(2, 3, figsize=(18, 11))
axes = axes.flatten()

datasets = ['EvalMI-Val (800)', 'AGHI-QA (800)', 'AGIQA-20K (1320)', 'AGIQA-3K (800)', 'Q-Eval (800)']
short_names = {
    'EvalMI-Val (800)': 'EvalMI-Val (Source Prior)',
    'AGHI-QA (800)': 'AGHI-QA (Severe Human OOD)',
    'AGIQA-20K (1320)': 'AGIQA-20K (Generator Shift)',
    'AGIQA-3K (800)': 'AGIQA-3K (Multi-Aspect AIGI)',
    'Q-Eval (800)': 'Q-Eval (Severe Domain Shift)'
}

gate_colors = {
    'L_desc10 (Aspect Energy)': '#1f77b4',
    'H_query (Spectral Entropy)': '#ff7f0e',
    'D_query (Query Dispersion)': '#2ca02c',
    'd_z_cos (Z-Score Discrepancy)': '#d62728',
    'H_aspect (Aspect Weight Entropy)': '#9467bd'
}

gate_markers = {
    'L_desc10 (Aspect Energy)': 'o',
    'H_query (Spectral Entropy)': 's',
    'D_query (Query Dispersion)': '^',
    'd_z_cos (Z-Score Discrepancy)': 'x',
    'H_aspect (Aspect Weight Entropy)': 'd'
}

for idx, ds in enumerate(datasets):
    ax = axes[idx]
    sub = df[df['dataset'] == ds]
    
    zs_srcc = sub[sub['pct_skipped_target'] == 1.0]['srcc'].iloc[0]
    full_srcc = sub[sub['pct_skipped_target'] == 0.0]['srcc'].iloc[0]
    
    # Plot baseline reference lines
    ax.axhline(full_srcc, color='#e41a1c', linestyle='--', linewidth=1.8, label=f'Full MARQ-TTA ({full_srcc:.4f})', alpha=0.85)
    ax.axhline(zs_srcc, color='#4daf4a', linestyle=':', linewidth=1.8, label=f'Zero-Shot ({zs_srcc:.4f})', alpha=0.85)
    
    for gate in df['gate'].unique():
        g_sub = sub[sub['gate'] == gate].sort_values('pct_skipped_target')
        x_vals = g_sub['actual_pct_saved']
        y_vals = g_sub['srcc']
        
        ax.plot(x_vals, y_vals, 
                marker=gate_markers[gate], 
                color=gate_colors[gate], 
                label=gate.split(' (')[0], 
                linewidth=2.0, 
                markersize=5.5)
        
    ax.set_title(short_names[ds], fontsize=13, fontweight='bold', pad=8)
    ax.set_xlabel('Compute Saved / Backprop Skipped (%)', fontsize=11)
    ax.set_ylabel('Validation SRCC', fontsize=11)
    ax.set_xlim(-2, 102)
    ax.grid(True, linestyle='--', alpha=0.5)
    if idx == 0:
        ax.legend(fontsize=9, loc='lower left', framealpha=0.95)

# Panel 6: Macro Benchmark Average SRCC vs Compute Saved
ax_macro = axes[5]
pivots = df.groupby(['gate', 'actual_pct_saved'])['srcc'].mean().reset_index()

zs_macro = df[df['pct_skipped_target'] == 1.0].groupby('dataset')['srcc'].first().mean()
full_macro = df[df['pct_skipped_target'] == 0.0].groupby('dataset')['srcc'].first().mean()

ax_macro.axhline(full_macro, color='#e41a1c', linestyle='--', linewidth=2.0, label=f'Full MARQ-TTA ({full_macro:.4f})')
ax_macro.axhline(zs_macro, color='#4daf4a', linestyle=':', linewidth=2.0, label=f'Zero-Shot ({zs_macro:.4f})')

for gate in df['gate'].unique():
    g_pivot = pivots[pivots['gate'] == gate].sort_values('actual_pct_saved')
    ax_macro.plot(g_pivot['actual_pct_saved'], g_pivot['srcc'],
                  marker=gate_markers[gate],
                  color=gate_colors[gate],
                  label=gate.split(' (')[0],
                  linewidth=2.5,
                  markersize=6.5)

ax_macro.set_title('Macro Benchmark Average (All 5 Datasets)', fontsize=13, fontweight='bold', pad=8)
ax_macro.set_xlabel('Compute Saved / Backprop Skipped (%)', fontsize=11)
ax_macro.set_ylabel('Mean SRCC across 5 Datasets', fontsize=11)
ax_macro.set_xlim(-2, 102)
ax_macro.grid(True, linestyle='--', alpha=0.5)
ax_macro.legend(fontsize=9, loc='lower left', framealpha=0.95)

plt.tight_layout()
plt.savefig('/home/ovais/QFormer_IQA_TTA/scratch/gated_marq_pareto_curves.png', dpi=300)
plt.close()
print('Successfully generated /home/ovais/QFormer_IQA_TTA/scratch/gated_marq_pareto_curves.png')
