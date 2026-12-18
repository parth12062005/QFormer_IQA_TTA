#!/usr/bin/env python3
"""
Stage-0 Q-Former Loss Equilibrium and Gradient Norm Audit
Audits:
  - 5 source pretraining losses:
      L_MM: Multimodal MOS MSE
      L_txt: Unimodal Text MOS MSE
      L_Rank_MM: Multimodal Pairwise Margin Ranking (m = 0.05)
      L_Rank_txt: Unimodal Text Pairwise Margin Ranking (m = 0.05)
      L_Desc10: Layer-10 4-Aspect Cosine Distance Loss
  - Parameters inspected:
      1. Learnable Query Tokens Q ([1, 32, 768])
      2. Layer 10 Transformer Block
      3. Layer 12 Transformer Block
      4. Shared Q-Former BERT Trunk (All 12 layers)
      5. Task Heads (regressor_mm, regressor_text, desc_heads_l10)
  - Computes:
      - Raw gradient norms ||g_k||_2 per parameter group
      - Effective gradient contributions under candidate weights lambda_k
      - Gradient cosine similarities (synergy vs conflict)
      - Margin m sensitivity sweep (active pair fraction and gradient scale)
"""

import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import sys
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/scratch")
from run_pipeline_a_sequential_l10only_meanpool import (
    L10OnlyMeanPoolQFormer,
    pretokenize_split_batches,
    CKPT_PATH,
    OUT_DIR,
)
from train_qformer_best_of_all_v2 import PairwiseRankingLoss, compute_srcc_plcc
from train_eval_metanet_full3k_ae50_softmax import (
    EVALMI_METAGATE_BUNDLE_PT,
    SEED,
    set_seed,
)

def compute_param_grad_norm(params):
    total_sq = 0.0
    for p in params:
        if p.grad is not None:
            total_sq += p.grad.detach().pow(2).sum().item()
    return np.sqrt(total_sq)

def get_flat_grad(params):
    grads = []
    for p in params:
        if p.grad is not None:
            grads.append(p.grad.detach().reshape(-1))
        else:
            grads.append(torch.zeros(p.numel(), device=p.device))
    return torch.cat(grads)

def main():
    set_seed(SEED)
    device = torch.device("cpu")
    print(f"[Stage-0 Audit] Running safely on device: {device} (0 VRAM impact on background job)")

    # Load bundle
    bundle = torch.load(EVALMI_METAGATE_BUNDLE_PT, map_location="cpu", weights_only=False)
    train_800 = bundle["train_data"]
    val_800 = bundle["val_data"]

    # Load Stage-0 Model
    model = L10OnlyMeanPoolQFormer(device=device, tap_deep=10).to(device)
    seq_ckpt = os.path.join(OUT_DIR, "qformer_l10only_meanpool_seq.pth")
    if os.path.exists(seq_ckpt):
        print(f"[Stage-0 Audit] Loading trained sequential checkpoint: {seq_ckpt}")
        model.load_state_dict(torch.load(seq_ckpt, map_location=device, weights_only=False))
    else:
        print(f"[Stage-0 Audit] Loading base checkpoint: {CKPT_PATH}")
        model.init_from_base_ckpt(CKPT_PATH)

    for p in model.parameters():
        p.requires_grad_(True)

    tok_batches = pretokenize_split_batches(model, train_800)
    print(f"[Stage-0 Audit] Loaded {len(tok_batches)} tokenized training batches.")

    cos_loss_fn = nn.CosineEmbeddingLoss(reduction="mean")
    rank_loss_fn = PairwiseRankingLoss(margin=0.05)

    # Parameter groups
    q_param = [model.model.query_tokens]
    l10_params = list(model.model.Qformer.bert.encoder.layer[9].parameters())
    l12_params = list(model.model.Qformer.bert.encoder.layer[11].parameters())
    bert_trunk = list(model.model.Qformer.bert.parameters())
    reg_mm_params = list(model.regressor_mm.parameters()) + list(model.mean_ln.parameters())
    reg_txt_params = list(model.regressor_text.parameters()) + list(model.model.text_proj.parameters())
    desc_heads_params = list(model.desc_heads_l10.parameters())

    loss_names = ["L_MM", "L_txt", "L_Rank_MM", "L_Rank_txt", "L_Desc10"]

    # Accumulate metrics across multiple batches
    num_eval_batches = min(10, len(tok_batches))
    grad_norms_records = {k: {"Q": [], "L10": [], "L12": [], "BERT": [], "Head": []} for k in loss_names}
    loss_vals_records = {k: [] for k in loss_names}
    q_grad_vectors = {k: [] for k in loss_names}
    bert_grad_vectors = {k: [] for k in loss_names}

    num_eval_batches = min(6, len(tok_batches))
    B_EVAL = 8
    model.train()
    for bi in range(num_eval_batches):
        b = tok_batches[bi]
        img_emb = b["img_emb"][:B_EVAL].to(device, dtype=torch.float32)
        input_ids = b["input_ids"][:B_EVAL].to(device)
        mm_mask = b["mm_mask"][:B_EVAL].to(device)
        desc_ids = b["desc_ids"][:B_EVAL].to(device)
        desc_mask = b["desc_mask"][:B_EVAL].to(device)
        tgt_embs = b["tgt_embs"][:B_EVAL].to(device)
        has_emb = b["has_emb"][:B_EVAL].to(device)
        gt = b["gt"][:B_EVAL].to(device)

        # Forward pass
        out = model.forward_cached_batch(
            img_emb, input_ids, mm_mask, desc_ids=desc_ids, desc_mask=desc_mask, need_l10=True, need_itc=True
        )

        l_mm = F.mse_loss(out["pred_mm"], gt)
        l_txt = F.mse_loss(out["pred_text"], gt)
        l_rank_mm = rank_loss_fn(out["pred_mm"], gt)
        l_rank_txt = rank_loss_fn(out["pred_text"], gt)

        if has_emb.any():
            p_flat = out["pred_embs_l10"][has_emb].reshape(-1, 50)
            t_flat = tgt_embs[has_emb].reshape(-1, 50)
            ones = torch.ones(p_flat.size(0), device=device)
            l_desc10 = cos_loss_fn(p_flat, t_flat, ones)
        else:
            l_desc10 = torch.tensor(0.0, device=device)

        current_losses = {
            "L_MM": l_mm,
            "L_txt": l_txt,
            "L_Rank_MM": l_rank_mm,
            "L_Rank_txt": l_rank_txt,
            "L_Desc10": l_desc10,
        }

        is_last_loss = (list(current_losses.keys())[-1])
        for lname, loss_obj in current_losses.items():
            loss_vals_records[lname].append(loss_obj.item())
            model.zero_grad(set_to_none=True)
            loss_obj.backward(retain_graph=(lname != is_last_loss))

            g_q = compute_param_grad_norm(q_param)
            g_l10 = compute_param_grad_norm(l10_params)
            g_l12 = compute_param_grad_norm(l12_params)
            g_bert = compute_param_grad_norm(bert_trunk)

            if lname in ("L_MM", "L_Rank_MM"):
                g_head = compute_param_grad_norm(reg_mm_params)
            elif lname in ("L_txt", "L_Rank_txt"):
                g_head = compute_param_grad_norm(reg_txt_params)
            else:
                g_head = compute_param_grad_norm(desc_heads_params)

            grad_norms_records[lname]["Q"].append(g_q)
            grad_norms_records[lname]["L10"].append(g_l10)
            grad_norms_records[lname]["L12"].append(g_l12)
            grad_norms_records[lname]["BERT"].append(g_bert)
            grad_norms_records[lname]["Head"].append(g_head)

            # Store gradient vectors for cosine similarity (from first batch)
            if bi == 0:
                q_grad_vectors[lname] = get_flat_grad(q_param).detach().cpu()
                bert_grad_vectors[lname] = get_flat_grad(bert_trunk).detach().cpu()

    # 1. Summary of Loss Values and Gradient Norms
    print("\n" + "="*80)
    print("STAGE-0 RAW LOSS VALUES & GRADIENT NORMS (UNWEIGHTED, Mean +/- Std over 10 Batches)")
    print("="*80)
    print(f"{'Loss Term':<12} | {'Raw Loss':<12} | {'||g_Q||':<12} | {'||g_L10||':<12} | {'||g_L12||':<12} | {'||g_BERT||':<12} | {'||g_Head||':<12}")
    print("-" * 88)

    mean_loss = {k: np.mean(v) for k, v in loss_vals_records.items()}
    mean_g_q = {k: np.mean(grad_norms_records[k]["Q"]) for k in loss_names}
    mean_g_l10 = {k: np.mean(grad_norms_records[k]["L10"]) for k in loss_names}
    mean_g_l12 = {k: np.mean(grad_norms_records[k]["L12"]) for k in loss_names}
    mean_g_bert = {k: np.mean(grad_norms_records[k]["BERT"]) for k in loss_names}
    mean_g_head = {k: np.mean(grad_norms_records[k]["Head"]) for k in loss_names}

    for k in loss_names:
        print(f"{k:<12} | {mean_loss[k]:<12.5f} | {mean_g_q[k]:<12.5f} | {mean_g_l10[k]:<12.5f} | {mean_g_l12[k]:<12.5f} | {mean_g_bert[k]:<12.5f} | {mean_g_head[k]:<12.5f}")

    # 2. Gradient Cosine Similarity Matrix (Synergy vs Conflict on Q and BERT)
    print("\n" + "="*80)
    print("STAGE-0 PAIRWISE GRADIENT COSINE SIMILARITIES (SYNERGY VS CONFLICT)")
    print("="*80)
    print("Gradient Cosine Similarity on Learnable Query Tokens Q (32 x 768):")
    q_cos_matrix = {}
    for i, l1 in enumerate(loss_names):
        row = []
        q_cos_matrix[l1] = {}
        for j, l2 in enumerate(loss_names):
            v1, v2 = q_grad_vectors[l1], q_grad_vectors[l2]
            n1, n2 = v1.norm().item(), v2.norm().item()
            if n1 > 1e-9 and n2 > 1e-9:
                sim = (v1.dot(v2) / (n1 * n2)).item()
            else:
                sim = 0.0
            row.append(f"{sim:+.4f}")
            q_cos_matrix[l1][l2] = round(sim, 4)
        print(f"  {l1:<12} " + " ".join(row))

    print("\nGradient Cosine Similarity on Q-Former BERT Trunk (12 Layers):")
    bert_cos_matrix = {}
    for i, l1 in enumerate(loss_names):
        row = []
        bert_cos_matrix[l1] = {}
        for j, l2 in enumerate(loss_names):
            v1, v2 = bert_grad_vectors[l1], bert_grad_vectors[l2]
            n1, n2 = v1.norm().item(), v2.norm().item()
            if n1 > 1e-9 and n2 > 1e-9:
                sim = (v1.dot(v2) / (n1 * n2)).item()
            else:
                sim = 0.0
            row.append(f"{sim:+.4f}")
            bert_cos_matrix[l1][l2] = round(sim, 4)
        print(f"  {l1:<12} " + " ".join(row))

    # 3. Candidate Hyperparameter Weight Configs and Gradient Equilibrium
    print("\n" + "="*80)
    print("EFFECTIVE GRADIENT EQUILIBRIUM ACROSS CANDIDATE HYPERPARAMETER CONFIGS")
    print("="*80)

    configs = {
        "C0_Equal_Weights": {"L_MM": 1.0, "L_txt": 1.0, "L_Rank_MM": 1.0, "L_Rank_txt": 1.0, "L_Desc10": 1.0},
        "C1_Locked_Config": {"L_MM": 1.0, "L_txt": 0.5, "L_Rank_MM": 0.5, "L_Rank_txt": 0.125, "L_Desc10": 0.5},
        "C2_High_Desc": {"L_MM": 1.0, "L_txt": 0.5, "L_Rank_MM": 0.5, "L_Rank_txt": 0.125, "L_Desc10": 1.5},
        "C3_Low_Desc": {"L_MM": 1.0, "L_txt": 0.5, "L_Rank_MM": 0.5, "L_Rank_txt": 0.125, "L_Desc10": 0.1},
        "C4_No_Text": {"L_MM": 1.0, "L_txt": 0.0, "L_Rank_MM": 0.5, "L_Rank_txt": 0.0, "L_Desc10": 0.5},
        "C5_High_Rank": {"L_MM": 1.0, "L_txt": 0.5, "L_Rank_MM": 1.5, "L_Rank_txt": 0.5, "L_Desc10": 0.5},
    }

    equilibrium_report = {}
    for cname, weights in configs.items():
        eff_q = {k: weights[k] * mean_g_q[k] for k in loss_names}
        tot_q = sum(eff_q.values())
        share_q = {k: (eff_q[k] / tot_q) * 100 if tot_q > 0 else 0.0 for k in loss_names}

        eff_bert = {k: weights[k] * mean_g_bert[k] for k in loss_names}
        tot_bert = sum(eff_bert.values())
        share_bert = {k: (eff_bert[k] / tot_bert) * 100 if tot_bert > 0 else 0.0 for k in loss_names}

        equilibrium_report[cname] = {
            "weights": weights,
            "share_Q_percent": {k: round(v, 2) for k, v in share_q.items()},
            "share_BERT_percent": {k: round(v, 2) for k, v in share_bert.items()},
        }
        print(f"\nConfiguration: {cname}")
        print(f"  Weights: {weights}")
        print(f"  Share on Query Tokens Q: " + ", ".join([f"{k}: {share_q[k]:.1f}%" for k in loss_names]))
        print(f"  Share on BERT Trunk:     " + ", ".join([f"{k}: {share_bert[k]:.1f}%" for k in loss_names]))

    # 4. Margin Sweep Analysis
    print("\n" + "="*80)
    print("RANKING MARGIN m SENSITIVITY SWEEP (Pair Activity and Gradient Magnitude)")
    print("="*80)
    margins = [0.01, 0.02, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20]
    margin_records = []
    b = tok_batches[0]
    out = model.forward_cached_batch(
        b["img_emb"][:B_EVAL].to(device, dtype=torch.float32),
        b["input_ids"][:B_EVAL].to(device),
        b["mm_mask"][:B_EVAL].to(device),
        need_l10=False,
    )
    p_mm = out["pred_mm"].detach()
    gt_s = b["gt"][:B_EVAL].to(device)
    diff_gt = gt_s.unsqueeze(1) - gt_s.unsqueeze(0)
    diff_pred = p_mm.unsqueeze(1) - p_mm.unsqueeze(0)
    valid_pairs = diff_gt != 0
    total_valid = valid_pairs.sum().item()

    for m in margins:
        sign = torch.sign(diff_gt)
        viol = -sign * diff_pred + m
        active = (viol > 0) & valid_pairs
        active_frac = active.sum().item() / max(1, total_valid)

        rf = PairwiseRankingLoss(margin=m)
        model.zero_grad(set_to_none=True)
        l_r = rf(out["pred_mm"], gt_s)
        l_r.backward(retain_graph=(m != margins[-1]))
        g_q_m = compute_param_grad_norm(q_param)
        g_bert_m = compute_param_grad_norm(bert_trunk)

        margin_records.append({
            "margin": m,
            "loss_val": round(l_r.item(), 5),
            "active_pair_pct": round(active_frac * 100, 1),
            "grad_norm_Q": round(g_q_m, 5),
            "grad_norm_BERT": round(g_bert_m, 5),
        })
        print(f"  Margin m = {m:0.2f} | Loss: {l_r.item():.5f} | Active Pairs: {active_frac*100:5.1f}% | ||g_Q||: {g_q_m:.5f} | ||g_BERT||: {g_bert_m:.5f}")

    # Output JSON summary
    out_json_path = "/home/ovais/QFormer_IQA_TTA/.agents/teamwork/pro_1_r2/stage0_equilibrium_metrics.json"
    with open(out_json_path, "w") as f:
        json.dump({
            "raw_loss_means": mean_loss,
            "grad_norm_Q": mean_g_q,
            "grad_norm_L10": mean_g_l10,
            "grad_norm_L12": mean_g_l12,
            "grad_norm_BERT": mean_g_bert,
            "grad_norm_Head": mean_g_head,
            "q_cos_matrix": q_cos_matrix,
            "bert_cos_matrix": bert_cos_matrix,
            "equilibrium_report": equilibrium_report,
            "margin_records": margin_records,
        }, f, indent=2)
    print(f"\n✓ Saved audit metrics to {out_json_path}")

if __name__ == "__main__":
    main()
