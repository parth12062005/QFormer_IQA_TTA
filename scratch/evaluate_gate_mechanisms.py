#!/usr/bin/env python3
"""
Comprehensive Gate Evaluation Script
Evaluates Candidate Gating Mechanisms across:
1. EvalMI-Val (800)
2. AGHI-QA (800)
3. AGIQA-20K (1320)
4. AGIQA-3K (800)
5. Q-Eval (800)

Candidate Gates:
- Gate 1: Query Spectral Entropy H_query = -sum(p * log(p)) where p = s / sum(s) of SVD(Q)
- Gate 2: Query Dispersion / Variance D_disp = (1/32) * sum(||q_i - mean(q)||^2)
- Gate 3: Step-0 Aspect Reconstruction Energy: L_Desc10^(0)
- Gate 4: Z-Score Standardized Consensus Discrepancy: |z(y_mm) - z(y_cos)|
- Gate 5: Hybrid Energy + Dispersion
"""

import os
import sys
import time
import json
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr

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
    forward_cached_batch_fast,
)
from train_eval_4aspect_metagate import compute_weighted_aux_cosine_loss

def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[Device] Using {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    print("[Init] Loading Q-Former model and MetaNet...")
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

    results = {}

    for ds_name, info in target_datasets:
        print(f"\n=======================================================")
        print(f"Dataset: {ds_name} (N={len(info['d_dict']['df'])})")
        print(f"=======================================================")
        d = info["d_dict"]
        st = extract_stage1_all_signals(
            model, meta_net, d, merged_emb, galleries, device,
            ds_idx=info["ds_idx"], mask_self=info["mask_self"]
        )

        y_mm = st["pred_zs_np"]
        y_cos = st["y_cos_np"]
        y_mg = st["y_mg4_np"]
        y_gt = st["gt_np"]
        N = len(y_gt)
        e_mm = np.abs(y_mm - y_gt)

        # Baseline correlations
        srcc_zs, _ = spearmanr(y_mm, y_gt)
        plcc_zs, _ = pearsonr(y_mm, y_gt)
        mae_zs = np.mean(e_mm)
        print(f"Zero-Shot Baseline: SRCC={srcc_zs:.4f}, PLCC={plcc_zs:.4f}, MAE={mae_zs:.4f}")

        # Compute Gate 4: Z-score standardized discrepancy
        z_mm = (y_mm - np.mean(y_mm)) / (np.std(y_mm) + 1e-8)
        z_cos = (y_cos - np.mean(y_cos)) / (np.std(y_cos) + 1e-8)
        z_mg = (y_mg - np.mean(y_mg)) / (np.std(y_mg) + 1e-8)
        gate_z_cos = np.abs(z_mm - z_cos)
        gate_z_mg = np.abs(z_mm - z_mg)
        gate_z_max = np.maximum(gate_z_cos, gate_z_mg)

        # Now extract representation signals batch by batch:
        # - Spectral entropy
        # - Query dispersion
        # - Step-0 Aspect Reconstruction Loss
        spectral_entropy_list = []
        query_disp_list = []
        l_desc10_list = []
        l_desc10_weighted_list = []

        batches = st["tok_pc_seed42"]
        with torch.no_grad():
            for b in batches:
                img = b["img_emb"].to(device).float()
                ids, mask = b["input_ids"].to(device), b["mm_mask"].to(device)
                tgt = b["tgt_embs"].to(device).float()
                has_emb = b["has_emb"].to(device).bool()
                B = img.size(0)

                # Forward pass through Q-Former BERT
                img_atts = torch.ones(img.size()[:-1], dtype=torch.long, device=device)
                query_tokens = model.model.query_tokens.expand(B, -1, -1)
                mm_out = model.model.Qformer.bert(
                    ids,
                    query_embeds=query_tokens,
                    attention_mask=mask,
                    encoder_hidden_states=img,
                    encoder_attention_mask=img_atts,
                    return_dict=True,
                )
                n_q = query_tokens.size(1) # 32
                mm_q = mm_out.last_hidden_state[:, :n_q, :].float() # [B, 32, 768]

                # 1. Query Spectral Entropy
                # SVD on each [32, 768] query matrix
                for i in range(B):
                    qi = mm_q[i] # [32, 768]
                    # Center qi
                    qi_centered = qi - qi.mean(dim=0, keepdim=True)
                    s = torch.linalg.svdvals(qi_centered) # 32 singular values
                    s_norm = s / (s.sum() + 1e-12)
                    ent = -torch.sum(s_norm * torch.log(s_norm + 1e-12)).item()
                    spectral_entropy_list.append(ent)

                    # 2. Query Dispersion: mean squared distance to query centroid
                    disp = torch.mean(torch.sum(qi_centered ** 2, dim=-1)).item()
                    query_disp_list.append(disp)

                # 3. Layer 10 Aspect Reconstruction Loss
                inter_q10 = model._inter_deep[:, :n_q, :].float()
                pred_embs_l10 = model.desc_heads_l10(inter_q10) # [B, 4, 50]

                # Per-sample cosine distance to target 50D aspect embeddings
                p_norm = F.normalize(pred_embs_l10, dim=-1) # [B, 4, 50]
                t_norm = F.normalize(tgt, dim=-1)           # [B, 4, 50]
                cos_dist = 1.0 - (p_norm * t_norm).sum(dim=-1) # [B, 4]
                mean_cos_dist = cos_dist.mean(dim=-1) # [B]
                l_desc10_list.extend(mean_cos_dist.cpu().tolist())

                # Weighted cosine distance if w_aspect exists
                w_asp = b.get("w_aspect", None)
                if w_asp is not None:
                    w_v = w_asp.to(device).float()
                    weighted_cos_dist = (4.0 * w_v * cos_dist).sum(dim=-1) / 4.0
                    l_desc10_weighted_list.extend(weighted_cos_dist.cpu().tolist())
                else:
                    l_desc10_weighted_list.extend(mean_cos_dist.cpu().tolist())

        # Match batch indices to dataset order
        cover_idxs = torch.cat([b["idxs"] for b in batches]).numpy()
        reorder = np.argsort(cover_idxs)

        gate_spectral_entropy = np.array(spectral_entropy_list)[reorder]
        gate_query_disp = np.array(query_disp_list)[reorder]
        gate_l_desc10 = np.array(l_desc10_list)[reorder]
        gate_l_desc10_w = np.array(l_desc10_weighted_list)[reorder]

        candidate_gates = {
            "Spectral Entropy (H_q)": gate_spectral_entropy,
            "Query Dispersion (D_q)": gate_query_disp,
            "Step-0 Aspect Loss (L_desc)": gate_l_desc10,
            "Step-0 Weighted Aspect (L_desc_w)": gate_l_desc10_w,
            "Z-Score Discrepancy (d_z_cos)": gate_z_cos,
            "Z-Score Discrepancy (d_z_mg)": gate_z_mg,
            "Z-Score Max (d_z_max)": gate_z_max,
        }

        print("\n--- Correlation with Ground Truth Error |y_mm - y_gt| ---")
        ds_corrs = {}
        for g_name, g_vals in candidate_gates.items():
            r, p_val = pearsonr(g_vals, e_mm)
            rho, sp_val = spearmanr(g_vals, e_mm)
            ds_corrs[g_name] = {"pearson_r": r, "spearman_rho": rho, "p_val": p_val}
            print(f"  {g_name:<35}: r = {r:+.4f} (p={p_val:.2e}) | rho = {rho:+.4f}")

        results[ds_name] = {
            "baseline": {"srcc": srcc_zs, "plcc": plcc_zs, "mae": mae_zs},
            "correlations": ds_corrs,
            "gate_stats": {
                g_name: {
                    "mean": float(np.mean(g_vals)),
                    "std": float(np.std(g_vals)),
                    "min": float(np.min(g_vals)),
                    "max": float(np.max(g_vals)),
                } for g_name, g_vals in candidate_gates.items()
            }
        }

    out_path = f"{SCRATCH}/candidate_gate_correlations.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[Saved] Results written to {out_path}")

if __name__ == "__main__":
    main()
