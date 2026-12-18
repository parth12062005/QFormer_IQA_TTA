#!/home/ovais/miniconda/envs/qwen_vl/bin/python
"""
Diagnostic Script: Compute Normalized Percentile Rank-Error Reductions
and extract Candidate Top Wins and Problems across AGHI-QA, AGIQA-20K, Q-Eval, and HPDv2.
"""

import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import rankdata

def compute_rank_errors(df, gt_col, zs_col, pure_col, final_col):
    N = len(df)
    # rankdata: 1 to N (higher score -> higher rank)
    r_gt = (rankdata(df[gt_col], method="average") - 1.0) / (N - 1.0)
    r_zs = (rankdata(df[zs_col], method="average") - 1.0) / (N - 1.0)
    r_pure = (rankdata(df[pure_col], method="average") - 1.0) / (N - 1.0)
    r_final = (rankdata(df[final_col], method="average") - 1.0) / (N - 1.0)

    e_zs = np.abs(r_zs - r_gt)
    e_pure = np.abs(r_pure - r_gt)
    e_final = np.abs(r_final - r_gt)

    delta_e_pure = e_zs - e_pure
    delta_e_final = e_zs - e_final

    df = df.copy()
    df["r_gt"] = r_gt
    df["r_zs"] = r_zs
    df["r_pure"] = r_pure
    df["r_final"] = r_final
    df["e_zs"] = e_zs
    df["e_pure"] = e_pure
    df["e_final"] = e_final
    df["delta_e_pure"] = delta_e_pure
    df["delta_e_final"] = delta_e_final
    return df

def main():
    print("=== COMPUTING RANK ERROR REDUCTIONS ===")

    # 1. AGHI-QA
    aghi_path = "/home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/aghiqa_v2_preds.csv"
    df_aghi = pd.read_csv(aghi_path)
    df_aghi = compute_rank_errors(df_aghi, "gt_score", "pred_zs", "pred_pure", "pred_best")
    print(f"AGHI-QA: {len(df_aghi)} samples")
    print(f"  Mean delta_e_pure: {df_aghi['delta_e_pure'].mean():.4f}")
    print(f"  Mean delta_e_final: {df_aghi['delta_e_final'].mean():.4f}")
    print(f"  Positive delta_e_final win rate: {(df_aghi['delta_e_final'] > 0).mean()*100:.2f}%")

    top_wins_aghi = df_aghi.sort_values(by="delta_e_final", ascending=False).head(5)
    top_probs_aghi = df_aghi.sort_values(by="delta_e_final", ascending=True).head(5)
    print("\nTop-5 AGHI-QA Wins:")
    for _, r in top_wins_aghi.iterrows():
        print(f"  Win: {r['image_name']} | GT: {r['gt_score']:.3f} (r={r['r_gt']:.2f}) | ZS: {r['pred_zs']:.3f} (r={r['r_zs']:.2f}) -> Final: {r['pred_best']:.3f} (r={r['r_final']:.2f}) | delta_e: {r['delta_e_final']:+.4f}")

    print("\nTop-5 AGHI-QA Problems:")
    for _, r in top_probs_aghi.iterrows():
        print(f"  Prob: {r['image_name']} | GT: {r['gt_score']:.3f} (r={r['r_gt']:.2f}) | ZS: {r['pred_zs']:.3f} (r={r['r_zs']:.2f}) -> Final: {r['pred_best']:.3f} (r={r['r_final']:.2f}) | delta_e: {r['delta_e_final']:+.4f}")

    # 2. AGIQA-20K
    a20k_path = "/home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/a20k_v2_preds.csv"
    df_a20k = pd.read_csv(a20k_path)
    df_a20k = compute_rank_errors(df_a20k, "gt_score", "pred_zs", "pred_pure", "pred_best")
    print(f"\nAGIQA-20K: {len(df_a20k)} samples")
    print(f"  Mean delta_e_pure: {df_a20k['delta_e_pure'].mean():.4f}")
    print(f"  Mean delta_e_final: {df_a20k['delta_e_final'].mean():.4f}")
    print(f"  Positive delta_e_final win rate: {(df_a20k['delta_e_final'] > 0).mean()*100:.2f}%")

    top_wins_a20k = df_a20k.sort_values(by="delta_e_final", ascending=False).head(5)
    top_probs_a20k = df_a20k.sort_values(by="delta_e_final", ascending=True).head(5)
    print("\nTop-5 AGIQA-20K Wins:")
    for _, r in top_wins_a20k.iterrows():
        print(f"  Win: {r['image_name']} | GT: {r['gt_score']:.3f} (r={r['r_gt']:.2f}) | ZS: {r['pred_zs']:.3f} (r={r['r_zs']:.2f}) -> Final: {r['pred_best']:.3f} (r={r['r_final']:.2f}) | delta_e: {r['delta_e_final']:+.4f}")

    print("\nTop-5 AGIQA-20K Problems:")
    for _, r in top_probs_a20k.iterrows():
        print(f"  Prob: {r['image_name']} | GT: {r['gt_score']:.3f} (r={r['r_gt']:.2f}) | ZS: {r['pred_zs']:.3f} (r={r['r_zs']:.2f}) -> Final: {r['pred_best']:.3f} (r={r['r_final']:.2f}) | delta_e: {r['delta_e_final']:+.4f}")

    # 3. Q-Eval (509 case study set)
    qeval_path = "/home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/qeval_v2_preds.csv"
    df_qeval = pd.read_csv(qeval_path)
    df_qeval = compute_rank_errors(df_qeval, "gt_score", "pred_zs", "pred_pure", "pred_best")
    print(f"\nQ-Eval (509): {len(df_qeval)} samples")
    print(f"  Mean delta_e_pure: {df_qeval['delta_e_pure'].mean():.4f}")
    print(f"  Mean delta_e_final: {df_qeval['delta_e_final'].mean():.4f}")
    print(f"  Positive delta_e_final win rate: {(df_qeval['delta_e_final'] > 0).mean()*100:.2f}%")

    top_wins_qeval = df_qeval.sort_values(by="delta_e_final", ascending=False).head(5)
    top_probs_qeval = df_qeval.sort_values(by="delta_e_final", ascending=True).head(5)
    print("\nTop-5 Q-Eval Wins:")
    for _, r in top_wins_qeval.iterrows():
        print(f"  Win: {r['image_name']} | GT: {r['gt_score']:.3f} (r={r['r_gt']:.2f}) | ZS: {r['pred_zs']:.3f} (r={r['r_zs']:.2f}) -> Final: {r['pred_best']:.3f} (r={r['r_final']:.2f}) | delta_e: {r['delta_e_final']:+.4f}")

    print("\nTop-5 Q-Eval Problems:")
    for _, r in top_probs_qeval.iterrows():
        print(f"  Prob: {r['image_name']} | GT: {r['gt_score']:.3f} (r={r['r_gt']:.2f}) | ZS: {r['pred_zs']:.3f} (r={r['r_zs']:.2f}) -> Final: {r['pred_best']:.3f} (r={r['r_final']:.2f}) | delta_e: {r['delta_e_final']:+.4f}")

if __name__ == "__main__":
    main()
