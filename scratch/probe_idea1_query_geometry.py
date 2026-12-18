#!/usr/bin/env python3
"""
Probe Script: Idea Giver 1 - Internal Representation & Query Geometry Gating.
Author: Idea Giver 1 (8-Agent Gate System Council)

Analyzes Q-Former query token geometry across:
- EvalMI-Val (800, In-distribution source split)
- AGHI-QA (800, Human-centric OOD)
- AGIQA-20K (1320, Cross-generator)
- AGIQA-3K (800, Cross-domain benchmark)
- Q-Eval (800, Complex prompt benchmark)

Computes:
1. SVD Singular Value Spectral Entropy (L1, Energy L2, and Centered)
2. Inter-Query Dispersion Variance (L2 and Pairwise Cosine)
3. Condition Number, Log Condition Number, Effective Rank (Shannon), and Participation Ratio
4. Evaluates both Layer 12 (final multimodal queries) and Layer 10 (intermediate grounding queries)
5. Rigorous statistical correlation (Pearson r, Spearman rho, p-values) against ground truth error |y_mm - y_gt|
6. Quartile stratification and selective gating simulation
"""

import os
import sys
import time
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

SCRATCH = "/home/ovais/QFormer_IQA_TTA/scratch"
sys.path.insert(0, SCRATCH)
sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/scratch/ypseudo_paradox_agents/agent_4")

from agent4_utils import (
    load_seed42_models,
    load_shared_embeddings_and_gallery,
    load_all_datasets,
    build_batches_by_mode,
)

def compute_query_geometry_metrics(Q):
    """
    Q: Tensor of shape [B, 32, D] where D = 768.
    Returns a dict of numpy arrays [B] with geometric properties.
    """
    B, N_q, D = Q.shape
    assert N_q == 32 and D == 768

    # 1. Mean query vector and L2 Dispersion
    mean_q = Q.mean(dim=1, keepdim=True) # [B, 1, D]
    norm_mean = torch.norm(mean_q.squeeze(1), dim=-1) # [B]
    diff = Q - mean_q # [B, 32, D]
    disp_l2 = torch.mean(torch.sum(diff ** 2, dim=-1), dim=-1) # [B]
    std_disp = torch.sqrt(disp_l2 + 1e-12) # [B]
    cv_disp = std_disp / (norm_mean + 1e-9) # [B]

    # 2. Pairwise Cosine Dispersion
    Q_norm = F.normalize(Q, p=2, dim=-1) # [B, 32, D]
    cos_sim_matrix = torch.bmm(Q_norm, Q_norm.transpose(1, 2)) # [B, 32, 32]
    # mask out diagonal
    eye_mask = torch.eye(N_q, device=Q.device).bool().unsqueeze(0) # [1, 32, 32]
    off_diag_sim = cos_sim_matrix.masked_select(~eye_mask).view(B, N_q * (N_q - 1))
    mean_pairwise_cos = off_diag_sim.mean(dim=-1) # [B]
    disp_cos = 1.0 - mean_pairwise_cos # [B]

    # 3. SVD on uncentered queries
    # torch.linalg.svdvals returns singular values in descending order [B, 32]
    sv = torch.linalg.svdvals(Q.float()) # [B, 32]
    sv_sum = sv.sum(dim=-1, keepdim=True) + 1e-12
    p_l1 = sv / sv_sum # [B, 32]
    h_svd_l1 = -torch.sum(p_l1 * torch.log(p_l1 + 1e-12), dim=-1) # [B]
    norm_h_svd_l1 = h_svd_l1 / np.log(32.0) # [B]

    # Energy-based (squared singular values)
    sv_sq = sv ** 2
    sv_sq_sum = sv_sq.sum(dim=-1, keepdim=True) + 1e-12
    p_l2 = sv_sq / sv_sq_sum # [B, 32]
    h_svd_energy = -torch.sum(p_l2 * torch.log(p_l2 + 1e-12), dim=-1) # [B]
    norm_h_svd_energy = h_svd_energy / np.log(32.0) # [B]

    # Effective rank (Shannon)
    erank = torch.exp(h_svd_energy) # [B], in [1, 32]

    # Participation ratio PR = (sum s^2)^2 / sum(s^4)
    pr = (sv_sq.sum(dim=-1) ** 2) / (torch.sum(sv ** 4, dim=-1) + 1e-12) # [B]

    # Condition number
    s_max = sv[:, 0]
    s_min = sv[:, -1].clamp(min=1e-8)
    cond_num = s_max / s_min
    log_cond_num = torch.log10(cond_num)

    # 4. SVD on centered queries (removing global DC offset)
    sv_cent = torch.linalg.svdvals(diff.float()) # [B, 32], note: 32nd sv is numerically 0
    sv_cent_top31 = sv_cent[:, :31]
    sv_cent_sq = sv_cent_top31 ** 2
    p_cent = sv_cent_sq / (sv_cent_sq.sum(dim=-1, keepdim=True) + 1e-12)
    h_cent = -torch.sum(p_cent * torch.log(p_cent + 1e-12), dim=-1)
    norm_h_cent = h_cent / np.log(31.0)
    erank_cent = torch.exp(h_cent)

    return {
        "disp_l2": disp_l2.cpu().numpy(),
        "std_disp": std_disp.cpu().numpy(),
        "cv_disp": cv_disp.cpu().numpy(),
        "disp_cos": disp_cos.cpu().numpy(),
        "mean_pairwise_cos": mean_pairwise_cos.cpu().numpy(),
        "h_svd_l1": norm_h_svd_l1.cpu().numpy(),
        "h_svd_energy": norm_h_svd_energy.cpu().numpy(),
        "erank": erank.cpu().numpy(),
        "pr": pr.cpu().numpy(),
        "log_cond_num": log_cond_num.cpu().numpy(),
        "h_cent": norm_h_cent.cpu().numpy(),
        "erank_cent": erank_cent.cpu().numpy(),
        "norm_mean_q": norm_mean.cpu().numpy(),
    }


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[Device] Using {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    print("[Init] Loading Q-Former model...")
    model, meta_net = load_seed42_models(device)

    print("[Init] Loading galleries and embeddings...")
    merged_emb, galleries, a3k_emb = load_shared_embeddings_and_gallery(device)

    print("[Init] Loading datasets...")
    ds_all = load_all_datasets(device, a3k_emb, include_extended=False)

    target_datasets = [
        ("EvalMI-Val (800)", ds_all["EvalMI-Val (800)"]),
        ("AGHI-QA (800)", ds_all["AGHI-QA (800)"]),
        ("AGIQA-20K (1320)", ds_all["AGIQA-20K (1320)"]),
        ("AGIQA-3K (800)", ds_all["AGIQA-3K (800)"]),
        ("Q-Eval (800)", ds_all["Q-Eval (800)"]),
    ]

    all_dataset_records = {}

    for ds_name, info in target_datasets:
        print(f"\n=======================================================")
        print(f"Extracting Q-Former Query Geometry: {ds_name}")
        print(f"=======================================================")
        d = info["d_dict"]
        N = len(d["df"])
        gt_scores = d["gt"].cpu().numpy()

        tok_pc = build_batches_by_mode(
            model, d, mode="prompt_coherent", seed=42, ds_idx=info["ds_idx"], batch_size=64
        )

        pred_zs_all = np.zeros(N, dtype=np.float32)
        q12_metrics_list = []
        q10_metrics_list = []
        indices_ordered = []

        model.eval()
        with torch.no_grad():
            for b in tok_pc:
                idxs = b["idxs"]
                B_b = len(idxs)
                img_emb = b["img_emb"].to(device, dtype=torch.float32)
                input_ids = b["input_ids"].to(device)
                mm_mask = b["mm_mask"].to(device)

                img_atts = torch.ones(img_emb.size()[:-1], dtype=torch.long, device=device)
                query_tokens = model.model.query_tokens.expand(B_b, -1, -1)

                with torch.amp.autocast("cuda", dtype=torch.float16):
                    mm_out = model.model.Qformer.bert(
                        input_ids,
                        query_embeds=query_tokens,
                        attention_mask=mm_mask,
                        encoder_hidden_states=img_emb,
                        encoder_attention_mask=img_atts,
                        return_dict=True,
                    )

                # Layer 12 visual queries
                mm_q12 = mm_out.last_hidden_state[:, :32, :].float() # [B_b, 32, 768]
                mm_mean = mm_q12.mean(dim=1)
                h_mean_ln = model.mean_ln(mm_mean)
                pred_mm = model.regressor_mm(h_mean_ln).squeeze(-1).float().cpu().numpy()

                # Layer 10 intermediate visual queries
                inter_q10 = model._inter_deep[:, :32, :].float() # [B_b, 32, 768]

                # Compute geometry metrics for both layers
                m_q12 = compute_query_geometry_metrics(mm_q12)
                m_q10 = compute_query_geometry_metrics(inter_q10)

                pred_zs_all[idxs.numpy()] = pred_mm
                indices_ordered.append(idxs.numpy())
                q12_metrics_list.append(m_q12)
                q10_metrics_list.append(m_q10)

        # Concatenate metric dictionaries in canonical sample order
        concat_indices = np.concatenate(indices_ordered)
        order_inv = np.argsort(concat_indices)

        metrics_q12 = {}
        metrics_q10 = {}
        for k in q12_metrics_list[0].keys():
            arr_q12 = np.concatenate([m[k] for m in q12_metrics_list])[order_inv]
            arr_q10 = np.concatenate([m[k] for m in q10_metrics_list])[order_inv]
            metrics_q12[k] = arr_q12
            metrics_q10[k] = arr_q10

        # Compute prediction error against Ground Truth
        error_abs = np.abs(pred_zs_all - gt_scores)
        error_sq = (pred_zs_all - gt_scores) ** 2

        srcc_overall, _ = spearmanr(pred_zs_all, gt_scores)
        plcc_overall, _ = pearsonr(pred_zs_all, gt_scores)
        mae_overall = np.mean(error_abs)

        print(f"Overall Performance: SRCC = {srcc_overall:.4f} | PLCC = {plcc_overall:.4f} | MAE = {mae_overall:.4f}")

        # Compute correlations for all geometric metrics against Error
        metric_keys = [
            ("h_svd_energy", "Spectral Entropy (Energy H_svd)"),
            ("h_svd_l1", "Spectral Entropy (L1 H_svd)"),
            ("h_cent", "Centered Spectral Entropy"),
            ("erank", "Effective Rank (Shannon)"),
            ("pr", "Participation Ratio"),
            ("disp_l2", "Query L2 Dispersion D_disp"),
            ("disp_cos", "Pairwise Cosine Dispersion D_cos"),
            ("log_cond_num", "Log Condition Number log10(kappa)"),
            ("norm_mean_q", "Norm of Mean Query ||q_bar||"),
        ]

        print(f"\n--- Correlations with Absolute Prediction Error |y_mm - y_gt| ---")
        print(f"{'Metric':<38} | {'Layer':<5} | {'Pearson r':<11} {'(p-val)':<10} | {'Spearman rho':<12} {'(p-val)':<10}")
        print("-" * 85)

        corr_results = []
        for key, name in metric_keys:
            # Layer 12
            val12 = metrics_q12[key]
            r12, p_r12 = pearsonr(val12, error_abs)
            rho12, p_rho12 = spearmanr(val12, error_abs)
            print(f"{name:<38} | L12   | {r12:+0.4f}      ({p_r12:0.2e}) | {rho12:+0.4f}        ({p_rho12:0.2e})")

            # Layer 10
            val10 = metrics_q10[key]
            r10, p_r10 = pearsonr(val10, error_abs)
            rho10, p_rho10 = spearmanr(val10, error_abs)
            print(f"{name:<38} | L10   | {r10:+0.4f}      ({p_r10:0.2e}) | {rho10:+0.4f}        ({p_rho10:0.2e})")

            corr_results.append({
                "metric_key": key,
                "metric_name": name,
                "L12_pearson_r": float(r12),
                "L12_pearson_p": float(p_r12),
                "L12_spearman_rho": float(rho12),
                "L12_spearman_p": float(p_rho12),
                "L10_pearson_r": float(r10),
                "L10_pearson_p": float(p_r10),
                "L10_spearman_rho": float(rho10),
                "L10_spearman_p": float(p_rho10),
            })

        # Quartile Analysis on the primary candidate metrics
        candidates = [("disp_l2", "Layer 12 L2 Dispersion", metrics_q12["disp_l2"]),
                      ("h_svd_energy", "Layer 12 Spectral Entropy", metrics_q12["h_svd_energy"]),
                      ("log_cond_num", "Layer 12 Log Condition Num", metrics_q12["log_cond_num"]),
                      ("disp_l2_l10", "Layer 10 L2 Dispersion", metrics_q10["disp_l2"]),
                      ("h_svd_energy_l10", "Layer 10 Spectral Entropy", metrics_q10["h_svd_energy"])]

        quartile_results = {}
        for c_key, c_name, c_vals in candidates:
            q_edges = np.percentile(c_vals, [25, 50, 75])
            q_masks = [
                c_vals <= q_edges[0],
                (c_vals > q_edges[0]) & (c_vals <= q_edges[1]),
                (c_vals > q_edges[1]) & (c_vals <= q_edges[2]),
                c_vals > q_edges[2],
            ]
            q_data = []
            for qi, m in enumerate(q_masks):
                sub_err = error_abs[m]
                sub_mae = float(np.mean(sub_err))
                sub_srcc, _ = spearmanr(pred_zs_all[m], gt_scores[m])
                q_data.append({
                    "quartile": f"Q{qi+1}",
                    "count": int(np.sum(m)),
                    "metric_mean": float(np.mean(c_vals[m])),
                    "mae": sub_mae,
                    "srcc": float(sub_srcc) if not np.isnan(sub_srcc) else 0.0,
                })
            quartile_results[c_key] = q_data

        all_dataset_records[ds_name] = {
            "overall": {
                "N": int(N),
                "SRCC": float(srcc_overall),
                "PLCC": float(plcc_overall),
                "MAE": float(mae_overall),
            },
            "correlations": corr_results,
            "quartiles": quartile_results,
        }

    # Save complete JSON results
    out_json = "/home/ovais/QFormer_IQA_TTA/.agents/teamwork/gate_system_council/idea_giver_1/probe_results.json"
    with open(out_json, "w") as f:
        json.dump(all_dataset_records, f, indent=2)
    print(f"\n[Saved] Detailed results dumped to {out_json}")

if __name__ == "__main__":
    main()
