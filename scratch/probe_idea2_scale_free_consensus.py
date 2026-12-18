#!/usr/bin/env python3
"""
Probe Idea 2: Scale-Free Consensus & Relative Ranking Gating Mechanism
====================================================================
Idea Giver 2 Mandate:
Develop gating mechanisms strictly invariant to global affine shift and scale bias.

Evaluates:
1. Intra-Batch Z-Score Standardized Discrepancy:
   - Delta_z_cos: |z(y_mm) - z(y_cos)|
   - Delta_z_mg:  |z(y_mm) - z(y_mg)|
   - Delta_z_max: max(Delta_z_cos, Delta_z_mg)
   - Delta_z_avg: 0.5 * (Delta_z_cos + Delta_z_mg)
2. Relative Rank Inversion Discrepancy:
   - Delta_rank_cos: |Rank(y_mm) - Rank(y_cos)| / N
   - Delta_rank_mg:  |Rank(y_mm) - Rank(y_mg)| / N
   - Delta_rank_max: max(Delta_rank_cos, Delta_rank_mg)
   - Delta_rank_avg: 0.5 * (Delta_rank_cos + Delta_rank_mg)
3. 50-D AE-50 Aspect Space Mahalanobis Distance:
   - Evaluated against 3,000 EvalMI source gallery centroid and precision matrix
   - Aspect-wise: Tech, Aesth, Nat, Def
   - Mean & Max across 4 aspects
   - Joint 200-D Concatenated Mahalanobis Distance
   - Baseline Euclidean and Cosine distances to centroid
4. Composite Gating Metrics:
   - Multiplicative (Delta_z_cos * D_mahal)
   - Standardized Additive: z(Delta_z_cos) + z(D_mahal)
   - Standardized Additive: z(Delta_rank_cos) + z(D_mahal)

Benchmarked across 5 datasets:
- EvalMI-Val (800)
- AGHI-QA (800)
- AGIQA-20K (1320)
- AGIQA-3K (800)
- Q-Eval (800)
"""

import os
import sys
import json
import time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr, rankdata

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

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


def compute_mahalanobis_parameters(galleries):
    """
    Computes centroid and precision (inverse covariance) matrices for the 3000 EvalMI gallery.
    Uses shrinkage regularization to guarantee positive definiteness.
    """
    G_ae50 = galleries["G_ae50"]  # dict with keys 0, 1, 2, 3 -> [3000, 50]
    M = len(galleries["G_mos"])
    
    aspect_params = {}
    concat_list = []

    for k in range(4):
        G_k = G_ae50[k].float().cpu().numpy()  # [M, 50]
        mu_k = np.mean(G_k, axis=0)  # [50]
        diff_k = G_k - mu_k
        cov_k = np.dot(diff_k.T, diff_k) / (M - 1)  # [50, 50]
        
        # Shrinkage regularization
        trace_k = np.trace(cov_k)
        reg_lambda = 1e-4 * (trace_k / 50.0)
        cov_k_reg = cov_k + reg_lambda * np.eye(50)
        prec_k = np.linalg.inv(cov_k_reg)  # [50, 50]
        
        aspect_params[k] = {
            "mu": mu_k,
            "prec": prec_k,
            "cov_reg": cov_k_reg,
        }
        concat_list.append(G_k)

    # Joint 200-D Concatenation
    G_joint = np.concatenate(concat_list, axis=1)  # [M, 200]
    mu_joint = np.mean(G_joint, axis=0)  # [200]
    diff_joint = G_joint - mu_joint
    cov_joint = np.dot(diff_joint.T, diff_joint) / (M - 1)
    trace_joint = np.trace(cov_joint)
    reg_joint = 1e-4 * (trace_joint / 200.0)
    cov_joint_reg = cov_joint + reg_joint * np.eye(200)
    prec_joint = np.linalg.inv(cov_joint_reg)

    joint_params = {
        "mu": mu_joint,
        "prec": prec_joint,
        "cov_reg": cov_joint_reg,
    }

    return aspect_params, joint_params


def extract_test_embeddings(d_dict, merged_emb, N):
    """
    Extracts ordered [N, 4, 50] AE-50 embeddings for a test dataset.
    """
    df = d_dict["df"]
    img_names = df["image_name"].astype(str).str.strip().tolist()
    tgt_ordered = d_dict["_tgt_embs_ordered"]
    tgt_ae50 = np.zeros((N, 4, 50), dtype=np.float32)
    for row_i, nm in enumerate(img_names):
        if nm in merged_emb:
            tgt_ae50[row_i] = merged_emb[nm].float().cpu().numpy()
        else:
            tgt_ae50[row_i] = tgt_ordered[row_i].float().cpu().numpy()
    return tgt_ae50


def compute_mahalanobis_distances(tgt_ae50, aspect_params, joint_params):
    """
    Computes aspect-wise, mean, max, and joint 200D Mahalanobis distances.
    Also computes baseline Euclidean and Cosine distances.
    """
    N = tgt_ae50.shape[0]
    d_mahal_aspects = np.zeros((N, 4), dtype=np.float32)
    d_euclid_aspects = np.zeros((N, 4), dtype=np.float32)
    d_cosine_aspects = np.zeros((N, 4), dtype=np.float32)

    for k in range(4):
        mu_k = aspect_params[k]["mu"]
        prec_k = aspect_params[k]["prec"]
        norm_mu = np.linalg.norm(mu_k) + 1e-8

        for i in range(N):
            diff = tgt_ae50[i, k] - mu_k
            sq_d = np.dot(diff, np.dot(prec_k, diff))
            d_mahal_aspects[i, k] = np.sqrt(max(sq_d, 0.0))
            d_euclid_aspects[i, k] = np.linalg.norm(diff)
            
            x_norm = np.linalg.norm(tgt_ae50[i, k]) + 1e-8
            cos_sim = np.dot(tgt_ae50[i, k], mu_k) / (x_norm * norm_mu)
            d_cosine_aspects[i, k] = 1.0 - cos_sim

    # Mean and Max across aspects
    d_mahal_mean = np.mean(d_mahal_aspects, axis=1)
    d_mahal_max = np.max(d_mahal_aspects, axis=1)
    d_euclid_mean = np.mean(d_euclid_aspects, axis=1)
    d_cosine_mean = np.mean(d_cosine_aspects, axis=1)

    # Joint 200-D
    mu_joint = joint_params["mu"]
    prec_joint = joint_params["prec"]
    tgt_joint = tgt_ae50.reshape(N, 200)
    d_mahal_200 = np.zeros(N, dtype=np.float32)
    for i in range(N):
        diff_j = tgt_joint[i] - mu_joint
        sq_dj = np.dot(diff_j, np.dot(prec_joint, diff_j))
        d_mahal_200[i] = np.sqrt(max(sq_dj, 0.0))

    return {
        "mahal_mean": d_mahal_mean,
        "mahal_max": d_mahal_max,
        "mahal_tech": d_mahal_aspects[:, 0],
        "mahal_aesth": d_mahal_aspects[:, 1],
        "mahal_nat": d_mahal_aspects[:, 2],
        "mahal_def": d_mahal_aspects[:, 3],
        "mahal_200": d_mahal_200,
        "euclid_mean": d_euclid_mean,
        "cosine_mean": d_cosine_mean,
    }


def zscore(arr):
    std = np.std(arr)
    if std < 1e-8:
        std = 1.0
    return (arr - np.mean(arr)) / std


def get_quartile_metrics(metric, err, y_pred, y_true):
    q_edges = np.percentile(metric, [25, 50, 75])
    q_indices = [
        metric <= q_edges[0],
        (metric > q_edges[0]) & (metric <= q_edges[1]),
        (metric > q_edges[1]) & (metric <= q_edges[2]),
        metric > q_edges[2],
    ]
    stats = []
    for qi, mask in enumerate(q_indices):
        sub_err = err[mask]
        sub_met = metric[mask]
        sub_srcc, _ = spearmanr(y_pred[mask], y_true[mask])
        stats.append({
            "quartile": f"Q{qi+1}",
            "count": int(np.sum(mask)),
            "mean_gate_val": float(np.mean(sub_met)),
            "mean_mae_gt": float(np.mean(sub_err)),
            "srcc": float(sub_srcc) if not np.isnan(sub_srcc) else 0.0,
        })
    ratio_q4_q1 = stats[3]["mean_mae_gt"] / max(stats[0]["mean_mae_gt"], 1e-6)
    return stats, float(ratio_q4_q1)


def simulate_selective_tta(metric, err, y_pred, y_true, thresholds=[0.20, 0.30, 0.50]):
    """
    Simulates selective gating:
    Samples with metric <= cutoff are considered CONFIDENT (Skip TTA, Keep Zero-Shot).
    Samples with metric > cutoff are considered UNCERTAIN (Send to TTA).
    """
    results = {}
    for pct in thresholds:
        cutoff = np.percentile(metric, (1.0 - pct) * 100.0)
        confident_mask = metric <= cutoff
        uncertain_mask = metric > cutoff
        
        conf_mae = np.mean(err[confident_mask]) if np.sum(confident_mask) > 0 else 0.0
        conf_srcc, _ = spearmanr(y_pred[confident_mask], y_true[confident_mask]) if np.sum(confident_mask) > 1 else (0.0, 0.0)
        
        unc_mae = np.mean(err[uncertain_mask]) if np.sum(uncertain_mask) > 0 else 0.0
        unc_srcc, _ = spearmanr(y_pred[uncertain_mask], y_true[uncertain_mask]) if np.sum(uncertain_mask) > 1 else (0.0, 0.0)
        
        results[f"top_{int(pct*100)}pct_uncertain"] = {
            "compute_saved_pct": (1.0 - pct) * 100.0,
            "confident_count": int(np.sum(confident_mask)),
            "confident_mae": float(conf_mae),
            "confident_srcc": float(conf_srcc) if not np.isnan(conf_srcc) else 0.0,
            "uncertain_count": int(np.sum(uncertain_mask)),
            "uncertain_mae": float(unc_mae),
            "uncertain_srcc": float(unc_srcc) if not np.isnan(unc_srcc) else 0.0,
        }
    return results


def run_scale_free_probe():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[Device] Using {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    print("[Init] Loading Q-Former model and MetaNet...")
    model, meta_net = load_seed42_models(device)

    print("[Init] Loading galleries and embeddings...")
    merged_emb, galleries, a3k_emb = load_shared_embeddings_and_gallery(device)

    print("[Init] Computing Mahalanobis Centroids & Precision Matrices on 3,000 EvalMI Gallery...")
    aspect_params, joint_params = compute_mahalanobis_parameters(galleries)
    print("       Done: 4-aspect 50D and joint 200D precision matrices computed.")

    print("[Init] Loading datasets...")
    ds_all = load_all_datasets(device, a3k_emb, include_extended=False)

    target_datasets = [
        ("EvalMI-Val (800)", ds_all["EvalMI-Val (800)"]),
        ("AGHI-QA (800)", ds_all["AGHI-QA (800)"]),
        ("AGIQA-20K (1320)", ds_all["AGIQA-20K (1320)"]),
        ("AGIQA-3K (800)", ds_all["AGIQA-3K (800)"]),
        ("Q-Eval (800)", ds_all["Q-Eval (800)"]),
    ]

    all_benchmark_results = {}

    print("\n" + "=" * 95)
    print("PROBE IDEA 2: SCALE-FREE & RANK-BASED CONSENSUS GATING EVALUATION")
    print("=" * 95)

    for ds_name, info in target_datasets:
        print(f"\n>>> Extracting signals for {ds_name} (N={len(info['d_dict']['df'])})...")
        d = info["d_dict"]
        t0 = time.time()
        st = extract_stage1_all_signals(
            model, meta_net, d, merged_emb, galleries, device,
            ds_idx=info["ds_idx"], mask_self=info["mask_self"]
        )
        N = st["N"]
        elapsed = time.time() - t0
        print(f"    Signals extracted in {elapsed:.1f}s.")

        y_mm = st["pred_zs_np"]
        y_cos = st["y_cos_np"]
        y_mg = st["y_mg4_np"]
        y_gt = st["gt_np"]

        # Ground truth error
        e_mm = np.abs(y_mm - y_gt)
        mae_mm = float(np.mean(e_mm))
        srcc_mm, _ = spearmanr(y_mm, y_gt)
        plcc_mm, _ = pearsonr(y_mm, y_gt)

        # Baseline Raw (uncalibrated) Discrepancies
        d_raw_cos = np.abs(y_mm - y_cos)
        d_raw_mg = np.abs(y_mm - y_mg)
        d_raw_max = np.maximum(d_raw_cos, d_raw_mg)

        # -------------------------------------------------------------
        # Category 1: Intra-Batch Z-Score Standardized Discrepancies
        # -------------------------------------------------------------
        z_mm = zscore(y_mm)
        z_cos = zscore(y_cos)
        z_mg = zscore(y_mg)

        delta_z_cos = np.abs(z_mm - z_cos)
        delta_z_mg = np.abs(z_mm - z_mg)
        delta_z_max = np.maximum(delta_z_cos, delta_z_mg)
        delta_z_avg = 0.5 * (delta_z_cos + delta_z_mg)

        # -------------------------------------------------------------
        # Category 2: Relative Rank Inversion Discrepancies
        # -------------------------------------------------------------
        r_mm = rankdata(y_mm)
        r_cos = rankdata(y_cos)
        r_mg = rankdata(y_mg)

        delta_rank_cos = np.abs(r_mm - r_cos) / float(N)
        delta_rank_mg = np.abs(r_mm - r_mg) / float(N)
        delta_rank_max = np.maximum(delta_rank_cos, delta_rank_mg)
        delta_rank_avg = 0.5 * (delta_rank_cos + delta_rank_mg)

        # -------------------------------------------------------------
        # Category 3: Aspect Space Mahalanobis & Distance Metrics
        # -------------------------------------------------------------
        tgt_ae50 = extract_test_embeddings(d, merged_emb, N)
        dist_dict = compute_mahalanobis_distances(tgt_ae50, aspect_params, joint_params)

        d_mahal_mean = dist_dict["mahal_mean"]
        d_mahal_max = dist_dict["mahal_max"]
        d_mahal_tech = dist_dict["mahal_tech"]
        d_mahal_aesth = dist_dict["mahal_aesth"]
        d_mahal_nat = dist_dict["mahal_nat"]
        d_mahal_def = dist_dict["mahal_def"]
        d_mahal_200 = dist_dict["mahal_200"]
        d_euclid_mean = dist_dict["euclid_mean"]
        d_cosine_mean = dist_dict["cosine_mean"]

        # -------------------------------------------------------------
        # Category 4: Composite Multi-View Gating Metrics
        # -------------------------------------------------------------
        comp_z_mahal_mult = delta_z_cos * (1.0 + zscore(d_mahal_mean))
        comp_z_mahal_add = zscore(delta_z_cos) + zscore(d_mahal_mean)
        comp_rank_mahal_add = zscore(delta_rank_cos) + zscore(d_mahal_mean)
        comp_tri_z_mahal = zscore(delta_z_max) + zscore(d_mahal_mean)

        # Candidate Metrics Dictionary
        candidates = {
            # Raw Baselines (to demonstrate the failure mode and fix)
            "raw_abs_diff_cos": d_raw_cos,
            "raw_abs_diff_mg": d_raw_mg,
            "raw_abs_diff_max": d_raw_max,
            # Idea 2A: Z-Score Standardized Discrepancy
            "delta_z_cos": delta_z_cos,
            "delta_z_mg": delta_z_mg,
            "delta_z_max": delta_z_max,
            "delta_z_avg": delta_z_avg,
            # Idea 2B: Rank Inversion Discrepancy
            "delta_rank_cos": delta_rank_cos,
            "delta_rank_mg": delta_rank_mg,
            "delta_rank_max": delta_rank_max,
            "delta_rank_avg": delta_rank_avg,
            # Idea 2C: Mahalanobis & Aspect Manifold Distances
            "mahal_mean": d_mahal_mean,
            "mahal_max": d_mahal_max,
            "mahal_tech": d_mahal_tech,
            "mahal_aesth": d_mahal_aesth,
            "mahal_nat": d_mahal_nat,
            "mahal_def": d_mahal_def,
            "mahal_200": d_mahal_200,
            "euclid_mean": d_euclid_mean,
            "cosine_mean": d_cosine_mean,
            # Idea 2D: Composite Hybrids
            "comp_z_mahal_mult": comp_z_mahal_mult,
            "comp_z_mahal_add": comp_z_mahal_add,
            "comp_rank_mahal_add": comp_rank_mahal_add,
            "comp_tri_z_mahal": comp_tri_z_mahal,
        }

        # Analyze each candidate metric
        cand_results = {}
        print(f"\n--- Metric Correlation with Error_mm on [{ds_name}] (N={N}) ---")
        print(f"{'Metric Name':<24} | {'Pearson r':<10} | {'p-val':<9} | {'Spearman rho':<12} | {'Q4/Q1 Ratio':<11}")
        print("-" * 75)

        for c_name, c_vals in candidates.items():
            pr, p_val = pearsonr(c_vals, e_mm)
            sr, _ = spearmanr(c_vals, e_mm)
            q_stats, q_ratio = get_quartile_metrics(c_vals, e_mm, y_mm, y_gt)
            sel_sim = simulate_selective_tta(c_vals, e_mm, y_mm, y_gt)

            cand_results[c_name] = {
                "pearson_r": float(pr),
                "p_val": float(p_val),
                "spearman_rho": float(sr),
                "q4_q1_error_ratio": float(q_ratio),
                "quartiles": q_stats,
                "selective_sim": sel_sim,
            }

            print(f"{c_name:<24} | {pr:+8.4f}   | {p_val:.2e}  | {sr:+10.4f}   | {q_ratio:8.2f}x")

        all_benchmark_results[ds_name] = {
            "N": N,
            "baseline_mae": mae_mm,
            "baseline_srcc": float(srcc_mm),
            "baseline_plcc": float(plcc_mm),
            "candidates": cand_results,
        }

    # Save detailed JSON results
    out_json = os.path.join(SCRATCH, "probe_idea2_scale_free_consensus_results.json")
    with open(out_json, "w") as f:
        json.dump(all_benchmark_results, f, indent=2)
    print(f"\n[Saved] Detailed results successfully saved to {out_json}")


if __name__ == "__main__":
    run_scale_free_probe()
