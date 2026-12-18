#!/usr/bin/env python3
"""
Skeptic 2 Statistical Audit Script:
Analyzes 5 seeds across all_5seeds_full_test_raw.csv, stage2_tta_5seeds_raw.csv,
and the summary CSVs to rigorously assess statistical significance, seed variance,
LOO delta vs sigma_seed, outlier effects, and prior fusion decomposition.
"""

import math
import numpy as np
import pandas as pd
from scipy import stats

def compute_stats(arr):
    n = len(arr)
    mean = np.mean(arr)
    std = np.std(arr, ddof=1)
    se = std / math.sqrt(n)
    ci95 = 2.776 * se  # t-critical for df=4, two-tailed 95%
    return mean, std, se, (mean - ci95, mean + ci95)

def run_tests(a, b):
    # Paired t-test
    t_stat, p_val = stats.ttest_rel(a, b)
    # Wilcoxon signed-rank test
    try:
        w_stat, w_pval = stats.wilcoxon(a, b)
    except Exception as e:
        w_stat, w_pval = np.nan, np.nan
    return t_stat, p_val, w_stat, w_pval

print("=== PART 1: 5-SEED FULL TEST ANALYSIS (all_5seeds_full_test_raw.csv) ===")
df_full = pd.read_csv('/home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/full_test_5seed/all_5seeds_full_test_raw.csv')

datasets = df_full['dataset'].unique()
for ds in datasets:
    sub = df_full[df_full['dataset'] == ds].sort_values('seed')
    print(f"\n--- Dataset: {ds} (n={len(sub)}) ---")
    seeds = sub['seed'].tolist()
    
    # Check metric mode
    metric_mode = sub['metric_mode'].iloc[0]
    final_step = sub['final_step'].iloc[0]
    
    zs_m1 = sub['zs_m1'].to_numpy()
    step0_m1 = sub['step_0_m1'].to_numpy()
    final_m1 = sub['final_m1'].to_numpy()
    gain_m1 = sub['gain_m1'].to_numpy()
    
    # Decompositions:
    blend_gain_m1 = step0_m1 - zs_m1
    tta_gain_m1 = final_m1 - step0_m1
    
    zs_mean, zs_std, zs_se, zs_ci = compute_stats(zs_m1)
    s0_mean, s0_std, s0_se, s0_ci = compute_stats(step0_m1)
    fin_mean, fin_std, fin_se, fin_ci = compute_stats(final_m1)
    tot_mean, tot_std, tot_se, tot_ci = compute_stats(gain_m1)
    blend_mean, blend_std, blend_se, blend_ci = compute_stats(blend_gain_m1)
    tta_mean, tta_std, tta_se, tta_ci = compute_stats(tta_gain_m1)
    
    # Significance tests
    # 1. Total Gain: final vs zs
    t_tot, p_tot, w_tot, pw_tot = run_tests(final_m1, zs_m1)
    # 2. Blend Gain: step0 vs zs
    t_bld, p_bld, w_bld, pw_bld = run_tests(step0_m1, zs_m1)
    # 3. TTA Adaptation Gain: final vs step0
    t_tta, p_tta, w_tta, pw_tta = run_tests(final_m1, step0_m1)
    
    print(f"Seeds: {seeds}")
    print(f"Metric 1 (e.g. SRCC or Acc):")
    for s, z, s0, fn, g in zip(seeds, zs_m1, step0_m1, final_m1, gain_m1):
        print(f"  Seed {s}: ZS={z:.5f}, Step0={s0:.5f}, Final(@{final_step})={fn:.5f}, TotalGain={g:+.5f} (Blend={s0-z:+.5f}, TTA={fn-s0:+.5f})")
    
    print(f"  Summary Statistics:")
    print(f"    ZS:          {zs_mean:.5f} ± {zs_std:.5f} (SE={zs_se:.5f}, 95% CI=[{zs_ci[0]:.5f}, {zs_ci[1]:.5f}])")
    print(f"    Step0:       {s0_mean:.5f} ± {s0_std:.5f} (SE={s0_se:.5f}, 95% CI=[{s0_ci[0]:.5f}, {s0_ci[1]:.5f}])")
    print(f"    Final:       {fin_mean:.5f} ± {fin_std:.5f} (SE={fin_se:.5f}, 95% CI=[{fin_ci[0]:.5f}, {fin_ci[1]:.5f}])")
    print(f"    Total Gain:  {tot_mean:+.5f} ± {tot_std:.5f} (p_t={p_tot:.4e}, p_wilcox={pw_tot:.4f})")
    print(f"    Blend Gain:  {blend_mean:+.5f} ± {blend_std:.5f} (p_t={p_bld:.4e}, p_wilcox={pw_bld:.4f}) [{(blend_mean/tot_mean*100) if abs(tot_mean)>1e-6 else 0:.1f}% of total]")
    print(f"    TTA Gain:    {tta_mean:+.5f} ± {tta_std:.5f} (p_t={p_tta:.4e}, p_wilcox={pw_tta:.4f}) [{(tta_mean/tot_mean*100) if abs(tot_mean)>1e-6 else 0:.1f}% of total]")
    
    # If metric 2 exists (e.g. PLCC)
    if 'zs_m2' in sub.columns and not pd.isna(sub['zs_m2'].iloc[0]):
        zs_m2 = sub['zs_m2'].to_numpy()
        s0_m2 = sub['step_0_m2'].to_numpy()
        fin_m2 = sub['final_m2'].to_numpy()
        gain_m2 = sub['gain_m2'].to_numpy()
        blend_m2 = s0_m2 - zs_m2
        tta_m2 = fin_m2 - s0_m2
        
        t_tot2, p_tot2, _, pw_tot2 = run_tests(fin_m2, zs_m2)
        t_bld2, p_bld2, _, pw_bld2 = run_tests(s0_m2, zs_m2)
        t_tta2, p_tta2, _, pw_tta2 = run_tests(fin_m2, s0_m2)
        
        print(f"Metric 2 (PLCC):")
        print(f"    ZS:          {np.mean(zs_m2):.5f} ± {np.std(zs_m2, ddof=1):.5f}")
        print(f"    Step0:       {np.mean(s0_m2):.5f} ± {np.std(s0_m2, ddof=1):.5f}")
        print(f"    Final:       {np.mean(fin_m2):.5f} ± {np.std(fin_m2, ddof=1):.5f}")
        print(f"    Total Gain:  {np.mean(gain_m2):+.5f} ± {np.std(gain_m2, ddof=1):.5f} (p_t={p_tot2:.4e})")
        print(f"    Blend Gain:  {np.mean(blend_m2):+.5f} ± {np.std(blend_m2, ddof=1):.5f} (p_t={p_bld2:.4e}) [{(np.mean(blend_m2)/np.mean(gain_m2)*100) if abs(np.mean(gain_m2))>1e-6 else 0:.1f}%]")
        print(f"    TTA Gain:    {np.mean(tta_m2):+.5f} ± {np.std(tta_m2, ddof=1):.5f} (p_t={p_tta2:.4e}) [{(np.mean(tta_m2)/np.mean(gain_m2)*100) if abs(np.mean(gain_m2))>1e-6 else 0:.1f}%]")
