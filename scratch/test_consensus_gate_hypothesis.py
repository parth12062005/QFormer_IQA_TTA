#!/usr/bin/env python3
"""
Test the Core Gating Hypothesis:
Does y_mm and y_cos (or y_mm and y_mg) being close mean they are close to y_gt?

We evaluate across:
- EvalMI-Val (800, In-distribution)
- AGHI-QA (800, Human OOD)
- AGIQA-20K (1320, Cross-generator)
- AGIQA-3K (800, Cross-domain)
"""

import os
import sys
import json
import time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

SCRATCH = "/home/ovais/QFormer_IQA_TTA/scratch"
sys.path.insert(0, SCRATCH)
sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/scratch/ypseudo_paradox_agents/agent_4")
sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files")

from agent4_utils import (
    load_seed42_models,
    load_shared_embeddings_and_gallery,
    load_all_datasets,
    extract_stage1_all_signals,
)

def run_hypothesis_test():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[Device] Using {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    print("[Init] Loading Q-Former model and MetaNet...")
    model, meta_net = load_seed42_models(device)

    print("[Init] Loading galleries and embeddings...")
    merged_emb, galleries, a3k_emb = load_shared_embeddings_and_gallery(device)

    print("[Init] Loading datasets (include_extended=False for speed)...")
    ds_all = load_all_datasets(device, a3k_emb, include_extended=False)

    target_datasets = [
        ("EvalMI-Val (800)", ds_all["EvalMI-Val (800)"]),
        ("AGHI-QA (800)", ds_all["AGHI-QA (800)"]),
        ("AGIQA-20K (1320)", ds_all["AGIQA-20K (1320)"]),
        ("AGIQA-3K (800)", ds_all["AGIQA-3K (800)"]),
        ("Q-Eval (800)", ds_all["Q-Eval (800)"]),
    ]

    all_results = {}

    print("\n" + "=" * 90)
    print("HYPOTHESIS TEST: Does |y_mm - y_cos| or |y_mm - y_mg| being close mean closer to y_gt?")
    print("=" * 90)

    for ds_name, info in target_datasets:
        print(f"\n>>> Extracting signals for {ds_name} (N={len(info['d_dict']['df'])})...")
        d = info["d_dict"]
        t0 = time.time()
        st = extract_stage1_all_signals(
            model, meta_net, d, merged_emb, galleries, device,
            ds_idx=info["ds_idx"], mask_self=info["mask_self"]
        )
        elapsed = time.time() - t0
        print(f"    Done in {elapsed:.1f}s.")

        y_mm = st["pred_zs_np"]
        y_cos = st["y_cos_np"]
        y_mg = st["y_mg4_np"]
        y_ret_pure = st["y_ret_gated_np"]
        y_gt = st["gt_np"]
        N = len(y_gt)

        # 1. Prediction Errors against GT
        e_mm = np.abs(y_mm - y_gt)
        e_cos = np.abs(y_cos - y_gt)
        e_mg = np.abs(y_mg - y_gt)

        # 2. Pairwise Discrepancies
        d_mm_cos = np.abs(y_mm - y_cos)
        d_mm_mg = np.abs(y_mm - y_mg)
        d_cos_mg = np.abs(y_cos - y_mg)
        d_max = np.maximum(np.maximum(d_mm_cos, d_mm_mg), d_cos_mg)
        d_avg = (d_mm_cos + d_mm_mg) / 2.0

        # Baseline correlations to GT
        srcc_mm, _ = spearmanr(y_mm, y_gt)
        srcc_cos, _ = spearmanr(y_cos, y_gt)
        srcc_mg, _ = spearmanr(y_mg, y_gt)

        # Correlations between Discrepancy and Error to GT
        # Positive correlation means: Smaller Discrepancy -> Smaller Error to GT!
        r_mm_cos, p_mm_cos = pearsonr(d_mm_cos, e_mm)
        rho_mm_cos, _ = spearmanr(d_mm_cos, e_mm)

        r_mm_mg, p_mm_mg = pearsonr(d_mm_mg, e_mm)
        rho_mm_mg, _ = spearmanr(d_mm_mg, e_mm)

        r_max, p_max = pearsonr(d_max, e_mm)
        rho_max, _ = spearmanr(d_max, e_mm)

        # Also test if closeness predicts e_cos or e_mg error
        r_cos_err, _ = pearsonr(d_mm_cos, e_cos)
        r_mg_err, _ = pearsonr(d_mm_mg, e_mg)

        print(f"\n--- [{ds_name}] Discrepancy vs Error to GT Correlation ---")
        print(f"Overall MAE(y_mm, GT): {np.mean(e_mm):.4f} | Overall SRCC: {srcc_mm:.4f}")
        print(f"Overall MAE(y_cos, GT): {np.mean(e_cos):.4f} | Overall SRCC: {srcc_cos:.4f}")
        print(f"Overall MAE(y_mg, GT): {np.mean(e_mg):.4f} | Overall SRCC: {srcc_mg:.4f}")
        print("-" * 65)
        print(f"Corr(|y_mm - y_cos|, Error_mm): Pearson r = {r_mm_cos:+.4f} (p={p_mm_cos:.2e}), Spearman rho = {rho_mm_cos:+.4f}")
        print(f"Corr(|y_mm - y_mg|, Error_mm) : Pearson r = {r_mm_mg:+.4f} (p={p_mm_mg:.2e}), Spearman rho = {rho_mm_mg:+.4f}")
        print(f"Corr(Max Tri-Discrepancy, Error_mm): Pearson r = {r_max:+.4f} (p={p_max:.2e}), Spearman rho = {rho_max:+.4f}")

        # 3. Quartile Analysis: Group samples into 4 quartiles based on discrepancy
        # Q1: Closest (lowest discrepancy) -> Q4: Farthest (highest discrepancy)
        def get_quartile_stats(disc, err, y_pred, y_true):
            q_edges = np.percentile(disc, [25, 50, 75])
            q_indices = [
                disc <= q_edges[0],
                (disc > q_edges[0]) & (disc <= q_edges[1]),
                (disc > q_edges[1]) & (disc <= q_edges[2]),
                disc > q_edges[2],
            ]
            stats = []
            for qi, mask in enumerate(q_indices):
                sub_err = err[mask]
                sub_disc = disc[mask]
                sub_srcc, _ = spearmanr(y_pred[mask], y_true[mask])
                stats.append({
                    "quartile": f"Q{qi+1}",
                    "count": int(np.sum(mask)),
                    "mean_disc": float(np.mean(sub_disc)),
                    "mean_mae": float(np.mean(sub_err)),
                    "srcc": float(sub_srcc) if not np.isnan(sub_srcc) else 0.0,
                })
            return stats

        q_stats_cos = get_quartile_stats(d_mm_cos, e_mm, y_mm, y_gt)
        q_stats_mg = get_quartile_stats(d_mm_mg, e_mm, y_mm, y_gt)
        q_stats_max = get_quartile_stats(d_max, e_mm, y_mm, y_gt)

        print("\n  [Quartile Breakdown: |y_mm - y_cos|]")
        print("  Quartile | Mean Discrepancy | Mean MAE to GT | Local SRCC")
        for qs in q_stats_cos:
            print(f"    {qs['quartile']}     | {qs['mean_disc']:.4f}           | {qs['mean_mae']:.4f}         | {qs['srcc']:.4f}")

        print("\n  [Quartile Breakdown: |y_mm - y_mg|]")
        print("  Quartile | Mean Discrepancy | Mean MAE to GT | Local SRCC")
        for qs in q_stats_mg:
            print(f"    {qs['quartile']}     | {qs['mean_disc']:.4f}           | {qs['mean_mae']:.4f}         | {qs['srcc']:.4f}")

        print("\n  [Quartile Breakdown: Max Tri-View Discrepancy Δ_tri]")
        print("  Quartile | Mean Discrepancy | Mean MAE to GT | Local SRCC")
        for qs in q_stats_max:
            print(f"    {qs['quartile']}     | {qs['mean_disc']:.4f}           | {qs['mean_mae']:.4f}         | {qs['srcc']:.4f}")

        # 4. Error Ratio: How much lower is the error in Q1 (close) vs Q4 (far)?
        ratio_cos = q_stats_cos[3]["mean_mae"] / max(q_stats_cos[0]["mean_mae"], 1e-6)
        ratio_mg = q_stats_mg[3]["mean_mae"] / max(q_stats_mg[0]["mean_mae"], 1e-6)
        ratio_max = q_stats_max[3]["mean_mae"] / max(q_stats_max[0]["mean_mae"], 1e-6)
        print(f"\n  >> Error Ratio (Q4 Far / Q1 Close):")
        print(f"     |y_mm - y_cos|: {ratio_cos:.2f}x (Q4 error is {ratio_cos:.1f}x higher than Q1)")
        print(f"     |y_mm - y_mg| : {ratio_mg:.2f}x (Q4 error is {ratio_mg:.1f}x higher than Q1)")
        print(f"     Max Tri-View  : {ratio_max:.2f}x (Q4 error is {ratio_max:.1f}x higher than Q1)")

        all_results[ds_name] = {
            "N": N,
            "overall_mae_mm": float(np.mean(e_mm)),
            "overall_srcc_mm": float(srcc_mm),
            "overall_mae_cos": float(np.mean(e_cos)),
            "overall_srcc_cos": float(srcc_cos),
            "overall_mae_mg": float(np.mean(e_mg)),
            "overall_srcc_mg": float(srcc_mg),
            "corr_mm_cos_vs_err": {"pearson_r": float(r_mm_cos), "p_val": float(p_mm_cos), "spearman_rho": float(rho_mm_cos)},
            "corr_mm_mg_vs_err": {"pearson_r": float(r_mm_mg), "p_val": float(p_mm_mg), "spearman_rho": float(rho_mm_mg)},
            "corr_max_vs_err": {"pearson_r": float(r_max), "p_val": float(p_max), "spearman_rho": float(rho_max)},
            "q_stats_cos": q_stats_cos,
            "q_stats_mg": q_stats_mg,
            "q_stats_max": q_stats_max,
            "error_ratio_cos": float(ratio_cos),
            "error_ratio_mg": float(ratio_mg),
            "error_ratio_max": float(ratio_max),
        }

    out_json = os.path.join(SCRATCH, "consensus_gate_hypothesis_results.json")
    with open(out_json, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n[Saved] Detailed results saved to {out_json}")

if __name__ == "__main__":
    run_hypothesis_test()
