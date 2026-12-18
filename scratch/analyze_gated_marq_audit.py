#!/usr/bin/env python3
"""
Analyze Gated MARQ-TTA Sweep Data and Generate Results Table
Evaluates Pareto Trade-offs:
- Accuracy (SRCC, PLCC, MAE) vs Compute Saved (% images skipped)
across candidate gates:
1. Spectral Entropy (H_q)
2. Query Dispersion (D_q)
3. Step-0 Aspect Loss (L_desc10)
4. MetaNet Aspect Entropy (H_aspect)
5. Z-Score Discrepancy (d_z_cos)
6. Calibrated Gate (Energy + Aspect Uncertainty)
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr

SCRATCH = "/home/ovais/QFormer_IQA_TTA/scratch"
AUDIT_PT = f"{SCRATCH}/gated_marq_audit_data.pt"
OUT_CSV = f"{SCRATCH}/gated_marq_tta_results.csv"

def evaluate_gated_predictions(y_zs, y_tta, y_gt, gate_scores, percentiles, higher_means_uncertain=True):
    """
    Simulates gating at various percentile thresholds.
    higher_means_uncertain: if True, higher gate score => more uncertain => run TTA.
    Samples with score <= threshold are CONFIDENT => keep y_zs (skip TTA).
    Samples with score > threshold are UNCERTAIN => run TTA => use y_tta.
    """
    records = []
    N = len(y_gt)
    
    for pct in percentiles:
        # pct is fraction skipped (e.g. 0.4 means 40% confident skipped)
        if pct == 0.0:
            # 0% skipped => 100% adapted (standard TTA)
            y_pred = y_tta
            n_skipped = 0
            n_adapted = N
        elif pct == 1.0:
            # 100% skipped => 0% adapted (Zero-Shot)
            y_pred = y_zs
            n_skipped = N
            n_adapted = 0
        else:
            if higher_means_uncertain:
                tau = np.percentile(gate_scores, pct * 100)
                mask_adapt = gate_scores > tau
            else:
                tau = np.percentile(gate_scores, (1.0 - pct) * 100)
                mask_adapt = gate_scores < tau
                
            y_pred = np.where(mask_adapt, y_tta, y_zs)
            n_adapted = int(np.sum(mask_adapt))
            n_skipped = N - n_adapted
            
        srcc, _ = spearmanr(y_pred, y_gt)
        plcc, _ = pearsonr(y_pred, y_gt)
        mae = float(np.mean(np.abs(y_pred - y_gt)))
        pct_saved = (n_skipped / N) * 100.0
        
        records.append({
            "pct_skipped_target": pct,
            "actual_pct_saved": pct_saved,
            "n_skipped": n_skipped,
            "n_adapted": n_adapted,
            "srcc": float(srcc),
            "plcc": float(plcc),
            "mae": float(mae),
        })
    return pd.DataFrame(records)

def main():
    if not os.path.exists(AUDIT_PT):
        print(f"Error: {AUDIT_PT} not found!")
        return

    data = torch.load(AUDIT_PT, map_location="cpu", weights_only=False)
    percentiles = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

    all_results = []

    print("\n==========================================================================================")
    print("GATED MARQ-TTA COMPREHENSIVE PARETO EVALUATION")
    print("==========================================================================================")

    for ds_name, ds_info in data.items():
        y_gt = ds_info["y_gt"]
        y_zs = ds_info["pred_zs"]
        y_tta = ds_info["pred_step5"]
        gates = ds_info["gates"]

        srcc_zs, _ = spearmanr(y_zs, y_gt)
        plcc_zs, _ = pearsonr(y_zs, y_gt)
        mae_zs = np.mean(np.abs(y_zs - y_gt))

        srcc_tta, _ = spearmanr(y_tta, y_gt)
        plcc_tta, _ = pearsonr(y_tta, y_gt)
        mae_tta = np.mean(np.abs(y_tta - y_gt))

        print(f"\n>>> Dataset: {ds_name} (N={len(y_gt)})")
        print(f"    Zero-Shot (100% saved): SRCC={srcc_zs:.4f}, PLCC={plcc_zs:.4f}, MAE={mae_zs:.4f}")
        print(f"    Full MARQ (0% saved)  : SRCC={srcc_tta:.4f}, PLCC={plcc_tta:.4f}, MAE={mae_tta:.4f} (Delta SRCC: {srcc_tta - srcc_zs:+.4f})")

        # Evaluate each candidate gate
        # 1. Step-0 Aspect Loss (L_desc10)
        df_aspect = evaluate_gated_predictions(y_zs, y_tta, y_gt, gates["l_desc10"], percentiles, higher_means_uncertain=True)
        df_aspect["gate"] = "L_desc10 (Aspect Energy)"
        df_aspect["dataset"] = ds_name
        all_results.append(df_aspect)

        # 2. Spectral Entropy (H_q)
        df_entropy = evaluate_gated_predictions(y_zs, y_tta, y_gt, gates["spectral_entropy"], percentiles, higher_means_uncertain=True)
        df_entropy["gate"] = "H_query (Spectral Entropy)"
        df_entropy["dataset"] = ds_name
        all_results.append(df_entropy)

        # 3. Query Dispersion (D_q)
        df_disp = evaluate_gated_predictions(y_zs, y_tta, y_gt, gates["query_disp"], percentiles, higher_means_uncertain=True)
        df_disp["gate"] = "D_query (Query Dispersion)"
        df_disp["dataset"] = ds_name
        all_results.append(df_disp)

        # 4. Z-Score Discrepancy (d_z_cos)
        df_z = evaluate_gated_predictions(y_zs, y_tta, y_gt, gates["z_cos"], percentiles, higher_means_uncertain=True)
        df_z["gate"] = "d_z_cos (Z-Score Discrepancy)"
        df_z["dataset"] = ds_name
        all_results.append(df_z)

        # 5. Aspect Weight Entropy (H_aspect)
        df_w_ent = evaluate_gated_predictions(y_zs, y_tta, y_gt, gates["aspect_ent"], percentiles, higher_means_uncertain=True)
        df_w_ent["gate"] = "H_aspect (Aspect Weight Entropy)"
        df_w_ent["dataset"] = ds_name
        all_results.append(df_w_ent)

        # Print sweet-spot summary for each gate
        print(f"\n    {'Gate Name':<32} | {'% Saved':<8} | {'SRCC':<7} | {'PLCC':<7} | {'MAE':<7} | {'Gain vs ZS':<10}")
        print("    " + "-" * 82)
        for df_g, gname in [
            (df_aspect, "L_desc10"),
            (df_entropy, "H_query"),
            (df_disp, "D_query"),
            (df_z, "d_z_cos"),
            (df_w_ent, "H_aspect"),
        ]:
            # Inspect 40% skipped row
            row40 = df_g[df_g["pct_skipped_target"] == 0.4].iloc[0]
            gain = row40["srcc"] - srcc_zs
            print(f"    {gname:<32} | {row40['actual_pct_saved']:<8.1f}% | {row40['srcc']:<7.4f} | {row40['plcc']:<7.4f} | {row40['mae']:<7.4f} | {gain:+7.4f}")

    final_df = pd.concat(all_results, ignore_index=True)
    final_df.to_csv(OUT_CSV, index=False)
    print(f"\n[Saved] Full benchmark table saved to {OUT_CSV}")

if __name__ == "__main__":
    main()
