#!/usr/bin/env python3
"""
Skeptic 2 Statistical Audit Script - Part 3:
Pure Visual Readout (beta=0.0) vs Prior Fusion (beta=0.25).
Inspects pure_gain_m1 and pure_gain_m2 across seeds and datasets.
Are pure gains statistically significant, or is beta=0.25 masking zero/negative pure gain?
"""

import numpy as np
import pandas as pd
from scipy import stats

df_raw = pd.read_csv('/home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/ablation_5seed_loo_single/stage2_tta_5seeds_raw.csv')

print("=== PART 3: PURE VISUAL READOUT (beta=0.00) vs PRIOR FUSION (beta=0.25) ===")

datasets = df_raw['dataset'].unique()

for ds in datasets:
    sub = df_raw[(df_raw['dataset'] == ds) & (df_raw['variant'] == '00_Full_4Loss')].sort_values('seed')
    if len(sub) == 0:
        continue
    
    seeds = sub['seed'].tolist()
    zs_m1 = sub['zs_m1'].to_numpy()
    pure_fn_m1 = sub['pure_final_m1'].to_numpy()
    pure_gain_m1 = sub['pure_gain_m1'].to_numpy()
    
    fn_m1 = sub['final_m1'].to_numpy()
    gain_m1 = sub['gain_m1'].to_numpy()
    
    t_pure, p_pure = stats.ttest_rel(pure_fn_m1, zs_m1)
    t_tot, p_tot = stats.ttest_rel(fn_m1, zs_m1)
    
    print(f"\n--- Dataset: {ds} (Full 4-Loss, n={len(sub)}) ---")
    print(f"Seeds: {seeds}")
    for s, z, pfn, pg, fn, g in zip(seeds, zs_m1, pure_fn_m1, pure_gain_m1, fn_m1, gain_m1):
        print(f"  Seed {s}: ZS={z:.5f} | Pure_Final={pfn:.5f} (PureGain={pg:+.5f}) | Beta025_Final={fn:.5f} (TotalGain={g:+.5f})")
        
    print(f"Summary:")
    print(f"  ZS Mean:          {np.mean(zs_m1):.5f} ± {np.std(zs_m1, ddof=1):.5f}")
    print(f"  Pure Final (b=0): {np.mean(pure_fn_m1):.5f} ± {np.std(pure_fn_m1, ddof=1):.5f}")
    print(f"  Pure Gain:        {np.mean(pure_gain_m1):+.5f} ± {np.std(pure_gain_m1, ddof=1):.5f} (p={p_pure:.4e})")
    print(f"  Beta 0.25 Final:  {np.mean(fn_m1):.5f} ± {np.std(fn_m1, ddof=1):.5f}")
    print(f"  Total Gain:       {np.mean(gain_m1):+.5f} ± {np.std(gain_m1, ddof=1):.5f} (p={p_tot:.4e})")
    print(f"  Ratio Pure/Total: {(np.mean(pure_gain_m1)/np.mean(gain_m1)*100):.1f}%")
    
    if 'zs_m2' in sub.columns and not pd.isna(sub['zs_m2'].iloc[0]):
        zs_m2 = sub['zs_m2'].to_numpy()
        pfn_m2 = sub['pure_final_m2'].to_numpy()
        pg_m2 = sub['pure_gain_m2'].to_numpy()
        fn_m2 = sub['final_m2'].to_numpy()
        g_m2 = sub['gain_m2'].to_numpy()
        t_pure2, p_pure2 = stats.ttest_rel(pfn_m2, zs_m2)
        print(f"  [Metric 2 / PLCC]:")
        print(f"    ZS Mean:          {np.mean(zs_m2):.5f} ± {np.std(zs_m2, ddof=1):.5f}")
        print(f"    Pure Final (b=0): {np.mean(pfn_m2):.5f} ± {np.std(pfn_m2, ddof=1):.5f}")
        print(f"    Pure Gain:        {np.mean(pg_m2):+.5f} ± {np.std(pg_m2, ddof=1):.5f} (p={p_pure2:.4e})")
        print(f"    Beta 0.25 Final:  {np.mean(fn_m2):.5f} ± {np.std(fn_m2, ddof=1):.5f}")
        print(f"    Total Gain:       {np.mean(g_m2):+.5f} ± {np.std(g_m2, ddof=1):.5f}")
        print(f"    Ratio Pure/Total: {(np.mean(pg_m2)/np.mean(g_m2)*100):.1f}%")
