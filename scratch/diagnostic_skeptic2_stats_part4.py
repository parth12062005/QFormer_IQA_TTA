#!/usr/bin/env python3
"""
Skeptic 2 Statistical Audit Script - Part 4:
Comprehensive LOO Delta vs Seed Variance Analysis from full_test_step15_uniform_summary.csv
and full_test_step20_uniform_summary.csv.
"""

import pandas as pd
import numpy as np

for step in [15, 20]:
    path = f"/home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/ablation_5seed_loo_single/full_test_step{step}_uniform_summary.csv"
    df = pd.read_csv(path)
    print(f"\n=======================================================")
    print(f"       SUMMARY AUDIT FROM STEP {step} SUMMARY CSV       ")
    print(f"=======================================================")
    
    datasets = df['dataset'].unique()
    for ds in datasets:
        sub = df[df['dataset'] == ds]
        full_row = sub[sub['variant'] == '00_Full_4Loss'].iloc[0]
        
        m1_base = full_row['m1_mean']
        s1_base = full_row['m1_std']
        m2_base = full_row['m2_mean']
        s2_base = full_row['m2_std']
        
        print(f"\n--- {ds} | Step {step} ---")
        print(f"Full 4-Loss Baseline: M1 = {m1_base:.5f} ± {s1_base:.5f} | M2 = {m2_base:.5f} ± {s2_base:.5f}")
        print(f"{'Variant':<20} | {'Delta_M1':<18} | {'sigma1':<8} | {'|D1|/s1':<8} | {'Delta_M2':<18} | {'sigma2':<8} | {'|D2|/s2':<8}")
        print("-" * 95)
        
        for idx, row in sub.iterrows():
            var = row['variant']
            if var == '00_Full_4Loss':
                continue
            d_str = row['delta_vs_full_at' + str(step)]
            m1_val = row['m1_mean']
            s1_val = row['m1_std']
            m2_val = row['m2_mean']
            s2_val = row['m2_std']
            
            d1 = m1_val - m1_base
            d2 = m2_val - m2_base
            
            r1 = abs(d1) / s1_base if s1_base > 0 else 0
            r2 = abs(d2) / s2_base if s2_base > 0 else 0
            
            print(f"{var:<20} | {d1:+10.5f} ({d1/s1_base if s1_base>0 else 0:+6.2f}s) | {s1_base:<8.5f} | {r1:<8.2f} | {d2:+10.5f} ({d2/s2_base if s2_base>0 else 0:+6.2f}s) | {s2_base:<8.5f} | {r2:<8.2f}")
