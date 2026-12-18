#!/usr/bin/env python3
"""
Skeptic 2 Statistical Audit Script - Part 2:
LOO Ablations vs Seed Standard Deviation Analysis.
Compares Delta_LOO against sigma_seed across all datasets and variants at step 15 and step 20.
Computes paired t-tests between Full 4-Loss and each LOO variant.
"""

import math
import numpy as np
import pandas as pd
from scipy import stats

df_raw = pd.read_csv('/home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/ablation_5seed_loo_single/stage2_tta_5seeds_raw.csv')

print("=== PART 2: LEAVE-ONE-OUT (LOO) ABLATION vs SEED VARIANCE ===")
print("Available datasets in stage2_tta_5seeds_raw.csv:", df_raw['dataset'].unique())
print("Available variants:", df_raw['variant'].unique())

datasets = df_raw['dataset'].unique()
variants = df_raw['variant'].unique()

# Let's analyze step 15 and step 20
for eval_step in [15, 20]:
    col_m1 = f"step_{eval_step}_m1"
    col_m2 = f"step_{eval_step}_m2"
    print(f"\n=======================================================")
    print(f"               EVALUATION AT STEP {eval_step}          ")
    print(f"=======================================================")
    
    for ds in datasets:
        sub_ds = df_raw[df_raw['dataset'] == ds]
        full_runs = sub_ds[sub_ds['variant'] == '00_Full_4Loss'].sort_values('seed')
        if len(full_runs) < 5:
            continue
        
        full_m1 = full_runs[col_m1].to_numpy()
        sigma_m1 = np.std(full_m1, ddof=1)
        full_mean_m1 = np.mean(full_m1)
        
        has_m2 = col_m2 in full_runs.columns and not pd.isna(full_runs[col_m2].iloc[0])
        if has_m2:
            full_m2 = full_runs[col_m2].to_numpy()
            sigma_m2 = np.std(full_m2, ddof=1)
            full_mean_m2 = np.mean(full_m2)
        
        print(f"\n--- Dataset: {ds} | Step {eval_step} ---")
        print(f"Full 4-Loss Baseline: Metric 1 Mean = {full_mean_m1:.5f}, sigma_seed = {sigma_m1:.5f}")
        if has_m2:
            print(f"                      Metric 2 Mean = {full_mean_m2:.5f}, sigma_seed = {sigma_m2:.5f}")
            
        print(f"{'Variant':<22} | {'Delta_m1':<10} | {'sigma_seed':<10} | {'|Delta|/sigma':<12} | {'p-val (t)':<10} | {'Genuine?':<12}")
        print("-" * 85)
        
        for var in sorted(variants):
            if var == '00_Full_4Loss':
                continue
            var_runs = sub_ds[sub_ds['variant'] == var].sort_values('seed')
            if len(var_runs) < 5:
                continue
            
            var_m1 = var_runs[col_m1].to_numpy()
            delta_m1 = var_m1 - full_m1  # difference vs full
            mean_delta = np.mean(delta_m1)
            std_delta = np.std(delta_m1, ddof=1)
            
            # Paired t-test vs full
            t_stat, p_val = stats.ttest_rel(var_m1, full_m1)
            
            ratio = abs(mean_delta) / sigma_m1
            
            # Genuine criterion: statistically significant (p < 0.05) AND |delta| >= sigma_seed
            if p_val >= 0.05:
                verdict = "NO (p>=0.05)"
            elif ratio < 1.0:
                verdict = "WEAK (<sigma)"
            elif mean_delta > 0:
                verdict = "BETTER(!)"
            else:
                verdict = "GENUINE LOSS"
                
            print(f"{var:<22} | {mean_delta:+10.5f} | {sigma_m1:<10.5f} | {ratio:<12.2f} | {p_val:<10.4e} | {verdict:<12}")
            
            if has_m2:
                var_m2 = var_runs[col_m2].to_numpy()
                delta_m2 = var_m2 - full_m2
                mean_delta2 = np.mean(delta_m2)
                t_stat2, p_val2 = stats.ttest_rel(var_m2, full_m2)
                ratio2 = abs(mean_delta2) / sigma_m2
                # print secondary metric for LOO
                if var.startswith('0'):
                    print(f"  [M2/PLCC] {var:<13} | {mean_delta2:+10.5f} | {sigma_m2:<10.5f} | {ratio2:<12.2f} | {p_val2:<10.4e} |")

