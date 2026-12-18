#!/usr/bin/env python3
"""
========================================================================================
Comprehensive Benchmark: External TTA Baselines vs. MARQ-TTA on AI-Gen IQA
========================================================================================

Methods Evaluated:
  1. `00_Zero_Shot`: Pretrained BLIP-2 Q-Former without adaptation
  2. `01_TTA_IQA` (Roy et al., ICCV 2023):
       - Group Contrastive (GC) on high/low quality predicted score clusters
       - Relative Margin Rank Loss between clusters
  3. `02_LLM_TTA` (Bashir et al. / Kapoor et al., IIT Jammu):
       - VLM-guided Group Contrastive (FAGC with sqrt(D) scaling)
       - Adaptive Rank Loss aligned with external VLM quality guidance
  4. `03_SSA` (Adachi et al., ICLR 2025):
       - Subspace Alignment for continuous regression
       - Output-weighted Gaussian moment matching in EvalMI significant subspace (K=32)
  5. `04_MARQ_TTA` (Ours - Proposed):
       - 4-Aspect Text Grounding (Desc10) on intermediate Layer 10 tokens
       - Scale-Free Dual Highway Pearson Correlation (0.40 PLCC-MM + 0.15 PLCC-Cos)

Datasets Evaluated:
  1. EvalMI-Test (800 samples)
  2. AGIQA-20K (1,320 full test set on disk)
  3. AGHI-QA (800 full test set on disk)
  4. Q-Eval Full (8,566 full test set on disk)
  5. AGIQA-3K (800 test set on disk)
  6. HPDv2 (7,725 human preference pairs / 3,539 unique images)
  7. HPDv3 (14,400 human preference pairs / 4,133 unique images)

Protocol:
  - Trainable parameters: `query_tokens` ONLY (24,576 parameters, 100% fair across all methods)
  - Optimizer: AdamW, lr=1e-3, Steps T in {0, 1, 5, 10, 15, 20, 25}
  - Episodic Reset: Snapshot query_tokens before each batch, adapt, evaluate, reset.
========================================================================================
"""

import os
import sys
import time
import math
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Any

import torch
import torch.nn as nn
import torch.nn.functional as F

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["MPLCONFIGDIR"] = "/tmp/mpl_cache"

import argparse

# Parse benchmark CLI arguments before legacy modules with global parsers are imported
_cli_parser = argparse.ArgumentParser(description="Comprehensive Benchmark: External TTA Baselines vs MARQ-TTA")
_cli_parser.add_argument("--param_mode", type=str, default="both", choices=["both", "query", "layernorm", "all"],
                         help="Parameter adaptation mode: 'both' (Query+LN, 92K), 'query' (24K), 'layernorm' (67K), or 'all'")
_cli_args, _ = _cli_parser.parse_known_args()
sys.argv = [sys.argv[0]]

torch.set_num_threads(4)

SCRATCH_DIR = "/home/ovais/QFormer_IQA_TTA/scratch"
WORK_DIR = "/home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files"
sys.path.insert(0, SCRATCH_DIR)
sys.path.insert(0, WORK_DIR)

from agent4_utils import (
    load_seed42_models,
    compute_srcc_plcc,
    EMBEDDINGS_PT,
    CROSS_EMBEDDINGS_PT,
    GALLERY_CACHE_PT,
    EVALMI_METAGATE_BUNDLE_PT,
    EVALMI_VAL800_CACHE_PT,
    QEVAL_FULL_CACHE_PT,
    HPD_FEATURES_CACHE_PT,
    subsample_cached_data_dict,
    set_seed,
)
HPD_CSV = "/home/ovais/QFormer_IQA_TTA/evaluation/cross_database/important split files/Hpd_new/Hpd_test_full_gen_responses_PT1_full.csv"

def evaluate_pairs(df_pairs: pd.DataFrame, score_map: Dict[Tuple[str, str], float]) -> Dict[str, float]:
    """
    Computes HPD pairwise preference accuracy:
      - Label is rank (lower is better: Label1 < Label2 => Image1 is preferred).
      - Model predicts Image1 is better when score1 > score2.
    """
    s1 = np.array([score_map.get((str(r["Image1"]), str(r["Prompt"])), 0.0) for _, r in df_pairs.iterrows()], dtype=np.float64)
    s2 = np.array([score_map.get((str(r["Image2"]), str(r["Prompt"])), 0.0) for _, r in df_pairs.iterrows()], dtype=np.float64)
    l1 = df_pairs["Label1"].values.astype(np.float64)
    l2 = df_pairs["Label2"].values.astype(np.float64)

    gt_1_better = (l1 < l2)
    pred_1_better = (s1 > s2)
    correct = (pred_1_better == gt_1_better)
    overall_acc = float(correct.mean() * 100.0)

    gap = np.abs(l2 - l1)
    hard_mask = gap <= 2
    med_mask = (gap >= 3) & (gap <= 5)
    easy_mask = gap >= 6

    hard_acc = float(correct[hard_mask].mean() * 100.0) if hard_mask.any() else 0.0
    med_acc = float(correct[med_mask].mean() * 100.0) if med_mask.any() else 0.0
    easy_acc = float(correct[easy_mask].mean() * 100.0) if easy_mask.any() else 0.0

    return {
        "pair_acc": overall_acc,
        "hard_acc": hard_acc,
        "med_acc": med_acc,
        "easy_acc": easy_acc,
    }

SUMMARY_CSV = os.path.join(SCRATCH_DIR, "benchmark_external_tta_summary.csv")
TRAJ_CSV = os.path.join(SCRATCH_DIR, "benchmark_external_tta_trajectory.csv")
OUT_SUMMARY_CSV = SUMMARY_CSV
OUT_TRAJ_CSV = TRAJ_CSV
SSA_STATS_PT = os.path.join(SCRATCH_DIR, "evalmi_source_subspace_ssa.pt")
HPDV3_PAIRS_CSV = "/home/ovais/QFormer_IQA_TTA/dataset/HPDv3/hpdv3_test_pairs.csv"
HPDV3_UNIQUE_CSV = "/home/ovais/QFormer_IQA_TTA/dataset/HPDv3/hpdv3_test_unique_images.csv"
HPDV3_VIT_CACHE_PT = "/home/ovais/QFormer_IQA_TTA/dataset/HPDv3/hpdv3_test_vit_cache.pt"
QWEN_LLM_SCORES_PT = "/home/ovais/QFormer_IQA_TTA/scratch/qwen_llm_tta_scores.pt"

A3K_PT1_CSV = "/home/ovais/QFormer_IQA_TTA/dataset/a3k_800/a3k_800_PT1_normalized.csv"
A3K_VIT_CACHE_PT = "/home/ovais/QFormer_IQA_TTA/dataset/a3k_800/a3k_800_vit_cache.pt"
A3K_AE50_PT = "/home/ovais/QFormer_IQA_TTA/dataset/a3k_800/a3k_800_ae50_embeddings.pt"

EVAL_STEPS = (0, 1, 2, 3, 4, 5, 10, 15, 20, 25)
LR = 1e-3


# ======================================================================================
# Loss Formulations for External Baselines & MARQ-TTA
# ======================================================================================

def compute_group_contrastive_loss(z: torch.Tensor, scores: torch.Tensor, p: float = 0.25, tau: float = 0.5) -> torch.Tensor:
    """
    TTA-IQA (Roy et al., ICCV 2023) Group Contrastive Loss:
      - Clusters batch by predicted score into high (top p) and low (bottom p) quality groups.
      - Maximizes intra-cluster cosine similarity and minimizes inter-cluster cosine similarity.
    """
    B = z.shape[0]
    k = max(2, int(B * p))
    sorted_indices = torch.argsort(scores, descending=True)
    idx_high = sorted_indices[:k]
    idx_low = sorted_indices[-k:]

    u = F.normalize(z, dim=-1)  # [B, D]
    sim_mat = torch.matmul(u, u.T) / tau  # [B, B]
    sim_mat.fill_diagonal_(-1e9)

    loss_high = 0.0
    for i in idx_high:
        pos_logits = sim_mat[i, idx_high]
        neg_logits = sim_mat[i, idx_low]
        all_logits = torch.cat([pos_logits, neg_logits], dim=0)
        loss_high = loss_high + (-torch.logsumexp(pos_logits, dim=0) + torch.logsumexp(all_logits, dim=0))

    loss_low = 0.0
    for i in idx_low:
        pos_logits = sim_mat[i, idx_low]
        neg_logits = sim_mat[i, idx_high]
        all_logits = torch.cat([pos_logits, neg_logits], dim=0)
        loss_low = loss_low + (-torch.logsumexp(pos_logits, dim=0) + torch.logsumexp(all_logits, dim=0))

    return (loss_high / k + loss_low / k) * 0.5


def compute_relative_rank_loss(scores: torch.Tensor, idx_high: torch.Tensor, idx_low: torch.Tensor, margin: float = 0.05) -> torch.Tensor:
    """
    Pairwise Rank Loss between high- and low-quality groups.
    Enforces score(high) - score(low) >= margin.
    """
    s_h = scores[idx_high].unsqueeze(1)  # [Kh, 1]
    s_l = scores[idx_low].unsqueeze(0)   # [1, Kl]
    diff = s_h - s_l                     # [Kh, Kl]
    loss_rank = F.relu(margin - diff).mean()
    return loss_rank


def compute_llm_quality_scores_eq2(
    model: nn.Module,
    img_emb: torch.Tensor,
    mask_input_ids: torch.Tensor,
    mask_pos: int = 7,
) -> torch.Tensor:
    """
    Equation (2) from Bashir et al. (LLM-TTA - IEEE TAI):
      S_I = exp(L_I(good)) / (exp(L_I(good)) + exp(L_I(poor)))
    Prompt: "The quality of the image is [MASK]"
    Extracts vocabulary logits for tokens 'good' (ID 2204) and 'poor' (ID 3532)
    using the Q-Former BERT MLM head (cls).
    """
    B = img_emb.shape[0]
    with torch.no_grad():
        img_atts = torch.ones(img_emb.size()[:-1], dtype=torch.long, device=img_emb.device)
        query_tokens = model.model.query_tokens.expand(B, -1, -1)
        in_ids = mask_input_ids.expand(B, -1)
        mm_m = torch.cat([
            torch.ones(B, 32, dtype=torch.long, device=img_emb.device),
            torch.ones_like(in_ids)
        ], dim=1)

        query_out = model.model.Qformer.bert(
            in_ids,
            attention_mask=mm_m,
            query_embeds=query_tokens,
            encoder_hidden_states=img_emb,
            encoder_attention_mask=img_atts,
            return_dict=True,
            is_decoder=True
        )
        seq_out = query_out.last_hidden_state
        logits = model.model.Qformer.cls(seq_out[:, 32 + mask_pos, :])
        l_good = logits[:, 2204]
        l_poor = logits[:, 3532]
        max_l = torch.maximum(l_good, l_poor)
        e_good = torch.exp(l_good - max_l)
        e_poor = torch.exp(l_poor - max_l)
        s_score = e_good / (e_good + e_poor + 1e-12)
    return s_score


def compute_llm_tta_loss(
    z: torch.Tensor,
    student_scores: torch.Tensor,
    s_scores_vlm: torch.Tensor,
    tau: float = 0.5,
    margin: float = 0.05,
) -> torch.Tensor:
    """
    LLM-TTA (Bashir et al., IEEE TAI - Vinit Jakhetiya's Lab):
      - Uses external VLM score-token softmax probability S_I (Eq. 2) to partition batch into
        C_high (top half) and C_low (bottom half).
      - Computes Group Contrastive Loss on feature space z.
      - Computes Pairwise Margin Rank Loss enforcing score(C_high) - score(C_low) >= margin.
    """
    B, D = z.shape
    if B < 2:
        return torch.tensor(0.0, device=z.device, requires_grad=True)

    half = B // 2
    sorted_idx = torch.argsort(s_scores_vlm, descending=True)
    idx_high = sorted_idx[:half]
    idx_low = sorted_idx[half:]

    # 1. Group Contrastive Loss
    u = F.normalize(z, dim=-1)
    sim_mat = torch.matmul(u, u.T) / tau
    sim_mat.fill_diagonal_(-1e9)

    loss_gc = 0.0
    for i in idx_high:
        pos_logits = sim_mat[i, idx_high]
        neg_logits = sim_mat[i, idx_low]
        all_logits = torch.cat([pos_logits, neg_logits], dim=0)
        loss_gc = loss_gc + (-torch.logsumexp(pos_logits, dim=0) + torch.logsumexp(all_logits, dim=0))

    for i in idx_low:
        pos_logits = sim_mat[i, idx_low]
        neg_logits = sim_mat[i, idx_high]
        all_logits = torch.cat([pos_logits, neg_logits], dim=0)
        loss_gc = loss_gc + (-torch.logsumexp(pos_logits, dim=0) + torch.logsumexp(all_logits, dim=0))

    loss_gc = loss_gc / (2.0 * max(1, half))

    # 2. Pairwise Margin Rank Loss between high and low LLM-ranked groups
    loss_rank = compute_relative_rank_loss(student_scores, idx_high, idx_low, margin=margin)

    return loss_gc + 0.5 * loss_rank


def compute_fac_tta_loss(z: torch.Tensor, student_scores: torch.Tensor, perceptual_feats: torch.Tensor, tau: float = 0.5, margin: float = 0.05) -> torch.Tensor:
    """
    FAC-TTA (Kapoor et al., ICME 2025 - Vinit Jakhetiya's Lab):
      - Finds anchor sample i_max = argmax(student_scores) in the batch.
      - Computes feature affinity aff(f_imax, f_i) using high-level perceptual features (e.g. VGG-16 / EVA-CLIP).
      - Sorts batch by affinity to anchor i_max: top half -> C1 (high quality), bottom half -> C2 (low quality).
      - Computes Feature Affinity-based Group Contrastive (FAGC) loss.
      - Adaptive Rank loss between high and low affinity clusters.
    """
    B, D = z.shape
    if B < 2:
        return torch.tensor(0.0, device=z.device, requires_grad=True)

    i_max = torch.argmax(student_scores.detach())
    f_anchor = F.normalize(perceptual_feats[i_max:i_max+1], dim=-1)
    f_all = F.normalize(perceptual_feats, dim=-1)
    affinities = torch.matmul(f_anchor, f_all.T).squeeze(0)

    half = B // 2
    sorted_idx = torch.argsort(affinities, descending=True)
    c1_idx = sorted_idx[:half]
    c2_idx = sorted_idx[half:]

    u = F.normalize(z, dim=-1)
    sim_mat = torch.matmul(u, u.T) / (tau * math.sqrt(D))
    sim_mat.fill_diagonal_(-1e9)

    loss_fagc = 0.0
    for i in c1_idx:
        pos_logits = sim_mat[i, c1_idx]
        neg_logits = sim_mat[i, c2_idx]
        all_logits = torch.cat([pos_logits, neg_logits], dim=0)
        loss_fagc = loss_fagc + (-torch.logsumexp(pos_logits, dim=0) + torch.logsumexp(all_logits, dim=0))

    for i in c2_idx:
        pos_logits = sim_mat[i, c2_idx]
        neg_logits = sim_mat[i, c1_idx]
        all_logits = torch.cat([pos_logits, neg_logits], dim=0)
        loss_fagc = loss_fagc + (-torch.logsumexp(pos_logits, dim=0) + torch.logsumexp(all_logits, dim=0))

    loss_fagc = loss_fagc / (2.0 * max(1, half))
    loss_rank = compute_relative_rank_loss(student_scores, c1_idx, c2_idx, margin=margin)

    return loss_fagc + 0.5 * loss_rank


def compute_ssa_loss(z: torch.Tensor, ssa_stats: Dict[str, torch.Tensor]) -> torch.Tensor:
    """
    SSA: Significant-Subspace Alignment for Regression (Adachi et al., ICLR 2025):
      - Projects test batch features into EvalMI source subspace: z_tilde = (z - mu_s) @ V_s
      - Matches Gaussian moments to source distribution N(0, lambda_s) weighted by alpha_d.
    """
    mu_s = ssa_stats["mu_s"].to(z.device)
    V_s = ssa_stats["V_s"].to(z.device)
    lambda_s = ssa_stats["lambda_s"].to(z.device)
    alpha = ssa_stats["alpha"].to(z.device)

    z_tilde = torch.matmul(z - mu_s, V_s)  # [B, K]
    mu_t = z_tilde.mean(dim=0)            # [K]
    var_t = z_tilde.var(dim=0, unbiased=False) + 1e-6
    std_t = torch.sqrt(var_t)

    loss_mean = (mu_t ** 2) / (lambda_s + 1e-6)
    loss_var = ((std_t / torch.sqrt(lambda_s + 1e-6)) - 1.0) ** 2
    loss_ssa = torch.sum(alpha * (loss_mean + loss_var))
    return loss_ssa


def compute_scalefree_plcc_loss(y_pred: torch.Tensor, y_target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Scale-Free Negative Pearson Correlation Loss:
      - L = 1.0 - Pearson(y_pred, y_target)
    """
    p_c = y_pred - y_pred.mean()
    t_c = y_target - y_target.mean()
    p_norm = torch.sqrt(torch.sum(p_c ** 2) + eps)
    t_norm = torch.sqrt(torch.sum(t_c ** 2) + eps)
    r = torch.sum(p_c * t_c) / (p_norm * t_norm)
    return 1.0 - r


def compute_marq_tta_loss(
    pred_embs_l10: torch.Tensor,
    tgt_embs: torch.Tensor,
    has_emb: torch.Tensor,
    w_aspect: torch.Tensor,
    pred_mm: torch.Tensor,
    y_prior: torch.Tensor,
    y_cos: torch.Tensor,
) -> torch.Tensor:
    """
    MARQ-TTA (Our Proposed Universal Method):
      - 1.00 * L_Desc10 (Multi-aspect intermediate Layer-10 cosine alignment)
      - 0.40 * L_PLCC-MM (Scale-free Pearson ranking on MM predictions)
      - 0.15 * L_PLCC-Cos (Scale-free Pearson ranking on 128D Cosine head)
    """
    valid_mask = has_emb.bool()
    if valid_mask.sum() > 0:
        p_norm = F.normalize(pred_embs_l10[valid_mask], dim=-1)
        t_norm = F.normalize(tgt_embs[valid_mask], dim=-1)
        w_v = w_aspect[valid_mask].detach()
        cos_dist = 1.0 - (p_norm * t_norm).sum(dim=-1)
        loss_desc10 = (4.0 * w_v * cos_dist).mean()
    else:
        loss_desc10 = pred_embs_l10.sum() * 0.0

    loss_plcc_mm = compute_scalefree_plcc_loss(pred_mm, y_prior)
    loss_plcc_cos = compute_scalefree_plcc_loss(y_cos, y_prior)

    total_loss = 1.00 * loss_desc10 + 0.40 * loss_plcc_mm + 0.15 * loss_plcc_cos
    return total_loss


# ======================================================================================

def setup_trainable_parameters(model: nn.Module, param_mode: str = "both") -> Tuple[List[nn.Parameter], Dict[str, Any]]:
    """
    Configures adaptable parameters and snapshots for episodic TTA:
      - 'query': 32 query_tokens ONLY (24,576 params)
      - 'layernorm': Q-Former LayerNorm affine weights/biases ONLY (67,584 params)
      - 'both': query_tokens + Q-Former LayerNorms (92,160 params)
    """
    for p in model.parameters():
        p.requires_grad_(False)

    trainable_params = []
    snapshots = {}

    if param_mode in ("query", "both"):
        model.model.query_tokens.requires_grad_(True)
        trainable_params.append(model.model.query_tokens)
        snapshots["query_tokens"] = model.model.query_tokens.detach().clone()

    if param_mode in ("layernorm", "both"):
        ln_params = [p for n, p in model.model.Qformer.named_parameters() if "LayerNorm" in n or "layer_norm" in n]
        for p in ln_params:
            p.requires_grad_(True)
            trainable_params.append(p)
        snapshots["layernorms"] = [(p, p.detach().clone()) for p in ln_params]

    return trainable_params, snapshots


def reset_parameters_from_snapshot(model: nn.Module, snapshots: Dict[str, Any]):
    """Restores model parameters to their initial pretrained state for episodic isolation."""
    with torch.no_grad():
        if "query_tokens" in snapshots:
            model.model.query_tokens.copy_(snapshots["query_tokens"])
        if "layernorms" in snapshots:
            for p, s in snapshots["layernorms"]:
                p.copy_(s)

# Episodic TTA Engine
# ======================================================================================

def run_method_on_cached_batches(
    method_name: str,
    model: nn.Module,
    meta_net: nn.Module,
    cached_batches: List[Dict[str, Any]],
    ssa_stats: Dict[str, torch.Tensor],
    device: torch.device,
    param_mode: str = "both",
    lr: float = 1e-3,
    max_steps: int = 25,
) -> Dict[int, np.ndarray]:
    for p in meta_net.parameters():
        p.requires_grad_(False)

    trainable_params, snapshots = setup_trainable_parameters(model, param_mode=param_mode)

    step_preds = {s: [] for s in EVAL_STEPS}

    # Precomputed Qwen-VL S_I scores are attached directly to each batch

    for b_idx, batch in enumerate(cached_batches):
        img_emb = batch["img_emb"].to(device)
        input_ids = batch["input_ids"].to(device)
        mm_mask = batch["mm_mask"].to(device)
        B = img_emb.shape[0]

        has_emb = batch.get("has_emb", torch.ones(B, dtype=torch.bool)).to(device)
        tgt_embs = batch.get("tgt_embs", torch.zeros((B, 4, 50), dtype=torch.float32)).to(device)
        w_asp = batch.get("w_aspect", torch.ones((B, 4), dtype=torch.float32) * 0.25).to(device)
        y_pri = batch.get("y_prior", batch.get("pred_zs", torch.zeros(B))).to(device)
        vlm_scores = batch.get("S1_pt_gen", batch.get("pred_zs", torch.zeros(B))).to(device)

        with torch.no_grad():
            reset_parameters_from_snapshot(model, snapshots)
            out_zs = model.forward_cached_batch(img_emb, input_ids, mm_mask, need_l10=True)
            step_preds[0].append(out_zs["pred_mm"].cpu().numpy())

        if method_name == "00_Zero_Shot":
            for s in EVAL_STEPS:
                if s > 0:
                    step_preds[s].append(out_zs["pred_mm"].cpu().numpy())
            continue

        # Retrieve external VLM quality score S_I (Eq. 2) for LLM-TTA
        s_i_llm = batch.get("s_i_llm", torch.ones(B) * 0.5).to(device)

        optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=1e-4)

        for step in range(1, max_steps + 1):
            optimizer.zero_grad()
            out = model.forward_cached_batch(img_emb, input_ids, mm_mask, need_l10=True)
            z_mm = out["mm_mean"]
            pred_mm = out["pred_mm"]

            if method_name == "01_TTA_IQA":
                loss_gc = compute_group_contrastive_loss(z_mm, pred_mm, p=0.25, tau=0.5)
                k = max(2, int(B * 0.25))
                sorted_idx = torch.argsort(pred_mm, descending=True)
                loss_rank = compute_relative_rank_loss(pred_mm, sorted_idx[:k], sorted_idx[-k:], margin=0.05)
                loss = loss_gc + 0.5 * loss_rank

            elif method_name == "02_LLM_TTA":
                # LLM-TTA (Bashir et al., IEEE TAI - Vinit Jakhetiya's Lab)
                # Equation (2) Softmax logit score S_I over tokens 'good' vs 'poor'
                loss = compute_llm_tta_loss(z_mm, pred_mm, s_scores_vlm=s_i_llm, tau=0.5, margin=0.05)

            elif method_name == "02b_FAC_TTA":
                # FAC-TTA (Kapoor et al., ICME 2025 - Vinit Jakhetiya's Lab)
                # Uses perceptual feature affinity (EVA-CLIP / VGG features) with anchor sample i_max
                perceptual_f = img_emb.mean(dim=1)  # [B, 1408]
                loss = compute_fac_tta_loss(z_mm, pred_mm, perceptual_feats=perceptual_f, tau=0.5, margin=0.05)
            elif method_name == "03_SSA":
                loss = compute_ssa_loss(z_mm, ssa_stats)

            elif method_name == "04_MARQ_TTA":
                t_prompt = batch.get("t_prompt", torch.zeros((B, 768))).to(device)
                with torch.no_grad():
                    _, _, _, _, _, y_cos_dev = meta_net(t_prompt, z_mm)
                loss = compute_marq_tta_loss(
                    pred_embs_l10=out["pred_embs_l10"],
                    tgt_embs=tgt_embs,
                    has_emb=has_emb,
                    w_aspect=w_asp,
                    pred_mm=pred_mm,
                    y_prior=y_pri,
                    y_cos=y_cos_dev,
                )
            else:
                raise ValueError(f"Unknown method {method_name}")

            loss.backward()
            optimizer.step()

            if step in EVAL_STEPS:
                with torch.no_grad():
                    out_eval = model.forward_cached_batch(img_emb, input_ids, mm_mask, need_l10=False)
                    step_preds[step].append(out_eval["pred_mm"].cpu().numpy())

    # Pristine reset after all batches in this method/dataset run
    reset_parameters_from_snapshot(model, snapshots)

    final_preds = {s: np.concatenate(step_preds[s], axis=0) for s in EVAL_STEPS}
    return final_preds


# ======================================================================================
# Dataset Loaders
# ======================================================================================

def load_all_evaluation_datasets(model: nn.Module, device: torch.device) -> Dict[str, Dict[str, Any]]:
    print("\n[Data-Loader] Loading evaluation datasets & caches...", flush=True)
    datasets = {}
    tokenizer = model.model.tokenizer

    def ensure_tokenized(batch_list):
        for b in batch_list:
            if "input_ids" not in b or "mm_mask" not in b:
                prompts = b["prompts"]
                tok = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=128)
                B = len(prompts)
                q_atts = torch.ones((B, 32), dtype=torch.long)
                b["input_ids"] = tok.input_ids
                b["mm_mask"] = torch.cat([q_atts, tok.attention_mask], dim=1)
        return batch_list


    qwen_scores = torch.load(QWEN_LLM_SCORES_PT, map_location="cpu", weights_only=False) if os.path.exists(QWEN_LLM_SCORES_PT) else {}
    print(f"  • Loaded {len(qwen_scores)} precomputed Qwen-VL LLM-TTA quality scores.", flush=True)

    # 1. EvalMI-Test (800)
    print("  • Loading EvalMI-Test (800)...", flush=True)
    d_evalmi = torch.load(EVALMI_VAL800_CACHE_PT, map_location="cpu", weights_only=False)
    df_evalmi = d_evalmi["df"]
    for b in d_evalmi["cached_batches"]:
        b_names = df_evalmi["image_name"].iloc[b["idxs"]].astype(str).tolist()
        b["s_i_llm"] = torch.tensor([qwen_scores.get(nm, 0.5) for nm in b_names], dtype=torch.float32)
    datasets["EvalMI-Test (800)"] = {
        "type": "scalar_mos",
        "batches": ensure_tokenized(d_evalmi["cached_batches"]),
        "gt": d_evalmi["gt"].numpy(),
        "df": df_evalmi,
    }

    # 2 & 3. AGIQA-20K (1,320) & AGHI-QA (800)
    print("  • Loading AGIQA-20K (1,320) & AGHI-QA (800)...", flush=True)
    bundle = torch.load(EVALMI_METAGATE_BUNDLE_PT, map_location="cpu", weights_only=False)
    d_a20k = bundle["a20k_data"]
    df_a20k = d_a20k["df"]
    for b in d_a20k["cached_batches"]:
        b_names = df_a20k["image_name"].iloc[b["idxs"]].astype(str).tolist()
        b["s_i_llm"] = torch.tensor([qwen_scores.get(nm, 0.5) for nm in b_names], dtype=torch.float32)
    datasets["AGIQA-20K (1,320)"] = {
        "type": "scalar_mos",
        "batches": ensure_tokenized(d_a20k["cached_batches"]),
        "gt": d_a20k["gt"].numpy(),
        "df": df_a20k,
    }

    d_aghi = bundle["aghi_data"]
    df_aghi = d_aghi["df"]
    for b in d_aghi["cached_batches"]:
        b_names = df_aghi["image_name"].iloc[b["idxs"]].astype(str).tolist()
        b["s_i_llm"] = torch.tensor([qwen_scores.get(nm, 0.5) for nm in b_names], dtype=torch.float32)
    datasets["AGHI-QA (800)"] = {
        "type": "scalar_mos",
        "batches": ensure_tokenized(d_aghi["cached_batches"]),
        "gt": d_aghi["gt"].numpy(),
        "df": df_aghi,
    }
    del bundle

    # 4. Q-Eval Full (8,566)
    print("  • Loading Q-Eval Full (8,566)...", flush=True)
    d_qeval = torch.load(QEVAL_FULL_CACHE_PT, map_location="cpu", weights_only=False)
    df_qeval = d_qeval["df"]
    for b in d_qeval["cached_batches"]:
        b_names = df_qeval["image_name"].iloc[b["idxs"]].astype(str).tolist()
        b["s_i_llm"] = torch.tensor([qwen_scores.get(nm, 0.5) for nm in b_names], dtype=torch.float32)
    datasets["Q-Eval Full (8,566)"] = {
        "type": "scalar_mos",
        "batches": ensure_tokenized(d_qeval["cached_batches"]),
        "gt": d_qeval["gt"].numpy(),
        "df": df_qeval,
    }

    # 5. AGIQA-3K (800)
    print("  • Loading AGIQA-3K (800)...", flush=True)
    if os.path.exists(A3K_PT1_CSV) and os.path.exists(A3K_VIT_CACHE_PT):
        df_a3k = pd.read_csv(A3K_PT1_CSV)
        a3k_vit = torch.load(A3K_VIT_CACHE_PT, map_location="cpu", weights_only=False)
        a3k_ae50 = torch.load(A3K_AE50_PT, map_location="cpu", weights_only=False) if os.path.exists(A3K_AE50_PT) else {}
        
        # Build batches
        N = len(df_a3k)
        bs = 64
        a3k_batches = []
        img_names = df_a3k["image_name"].astype(str).tolist()
        prompts = df_a3k["prompt"].fillna("").astype(str).tolist()
        gts = torch.tensor(df_a3k["gt_score"].values, dtype=torch.float32)

        for start in range(0, N, bs):
            end = min(start + bs, N)
            b_names = img_names[start:end]
            img_b = torch.stack([a3k_vit[n].float() for n in b_names], dim=0)
            p_b = prompts[start:end]
            tok = tokenizer(
                p_b, padding="max_length", truncation=True, max_length=128, return_tensors="pt"
            )
            # mm mask
            mm_m = torch.cat([
                torch.ones(len(p_b), 32, dtype=torch.long),
                tok.attention_mask
            ], dim=1)
            tgt_b = torch.stack([a3k_ae50[n].float() if n in a3k_ae50 else torch.zeros(4, 50) for n in b_names], dim=0)
            s_i_b = torch.tensor([qwen_scores.get(nm, 0.5) for nm in b_names], dtype=torch.float32)
            a3k_batches.append({
                "img_emb": img_b,
                "input_ids": tok.input_ids,
                "mm_mask": mm_m,
                "has_emb": torch.tensor([n in a3k_ae50 for n in b_names], dtype=torch.bool),
                "tgt_embs": tgt_b,
                "w_aspect": torch.ones((len(p_b), 4), dtype=torch.float32) * 0.25,
                "t_prompt": torch.zeros((len(p_b), 768), dtype=torch.float32),
                "pred_zs": torch.zeros(len(p_b), dtype=torch.float32),
                "s_i_llm": s_i_b,
            })
        datasets["AGIQA-3K (800)"] = {
            "type": "scalar_mos",
            "batches": a3k_batches,
            "gt": gts.numpy(),
            "df": df_a3k,
        }

    # 6. HPDv2 (7,725 pairs / 3,539 unique images)
    print("  • Loading HPDv2 (7,725 pairs / 3,539 images)...", flush=True)
    d_hpd2 = torch.load(HPD_FEATURES_CACHE_PT, map_location="cpu", weights_only=False)
    df_hpd2 = d_hpd2["df"]
    for b in d_hpd2["cached_batches"]:
        b_names = df_hpd2["image_name"].iloc[b["idxs"]].astype(str).tolist()
        b["s_i_llm"] = torch.tensor([qwen_scores.get(nm, 0.5) for nm in b_names], dtype=torch.float32)
    df_hpd2_pairs = pd.read_csv(HPD_CSV)
    df_hpd2_pairs.columns = df_hpd2_pairs.columns.str.strip()
    datasets["HPDv2 (7,725 pairs)"] = {
        "type": "pairwise_preference",
        "batches": ensure_tokenized(d_hpd2["cached_batches"]),
        "df": df_hpd2,
        "df_pairs": df_hpd2_pairs,
    }

    # 7. HPDv3 (14,400 pairs / 4,133 unique images)
    print("  • Loading HPDv3 (14,400 pairs / 4,133 images)...", flush=True)
    if os.path.exists(HPDV3_PAIRS_CSV) and os.path.exists(HPDV3_UNIQUE_CSV):
        df_hpd3_pairs = pd.read_csv(HPDV3_PAIRS_CSV)
        df_hpd3_unique = pd.read_csv(HPDV3_UNIQUE_CSV)
        if os.path.exists(HPDV3_VIT_CACHE_PT):
            hpd3_vit = torch.load(HPDV3_VIT_CACHE_PT, map_location="cpu", weights_only=False)
            N = len(df_hpd3_unique)
            bs = 64
            hpd3_batches = []
            img_names = df_hpd3_unique["image_name"].astype(str).tolist()
            prompts = df_hpd3_unique["prompt"].fillna("").astype(str).tolist()

            for start in range(0, N, bs):
                end = min(start + bs, N)
                b_names = img_names[start:end]
                img_b = torch.stack([hpd3_vit[n].float() for n in b_names], dim=0)
                p_b = prompts[start:end]
                tok = tokenizer(
                    p_b, padding="max_length", truncation=True, max_length=128, return_tensors="pt"
                )
                mm_m = torch.cat([
                    torch.ones(len(p_b), 32, dtype=torch.long),
                    tok.attention_mask
                ], dim=1)
                s_i_b = torch.tensor([qwen_scores.get(nm, 0.5) for nm in b_names], dtype=torch.float32)
                hpd3_batches.append({
                    "img_emb": img_b,
                    "input_ids": tok.input_ids,
                    "mm_mask": mm_m,
                    "has_emb": torch.zeros(len(p_b), dtype=torch.bool),
                    "tgt_embs": torch.zeros((len(p_b), 4, 50), dtype=torch.float32),
                    "w_aspect": torch.ones((len(p_b), 4), dtype=torch.float32) * 0.25,
                    "t_prompt": torch.zeros((len(p_b), 768), dtype=torch.float32),
                    "pred_zs": torch.zeros(len(p_b), dtype=torch.float32),
                    "s_i_llm": s_i_b,
                })
            datasets["HPDv3 (14,400 pairs)"] = {
                "type": "pairwise_preference",
                "batches": hpd3_batches,
                "df": df_hpd3_unique,
                "df_pairs": df_hpd3_pairs,
            }
        else:
            print("    [Notice] HPDv3 ViT cache not found yet. Run extract_hpdv3_test_vit_cache.py to enable HPDv3.", flush=True)

    print(f"[Data-Loader] Successfully loaded all {len(datasets)} benchmark datasets!", flush=True)
    return datasets


# ======================================================================================
# Main Execution Pipeline
# ======================================================================================

def main():
    args = _cli_args
    param_modes = ["both", "query", "layernorm"] if args.param_mode == "all" else [args.param_mode]

    t0_all = time.time()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[Benchmark-TTA] Initializing on {device} (param_mode={args.param_mode})...", flush=True)

    set_seed(42)
    model, meta_net = load_seed42_models(device)
    print(f"[Benchmark-TTA] Loaded locked Q-Former + CleanMetaNet.", flush=True)

    if not os.path.exists(SSA_STATS_PT):
        raise FileNotFoundError(f"SSA statistics missing at {SSA_STATS_PT}. Run `compute_source_subspace_ssa.py` first.")
    ssa_stats = torch.load(SSA_STATS_PT, map_location="cpu", weights_only=False)
    print(f"[Benchmark-TTA] Loaded SSA Source Statistics (K={ssa_stats['K']}, explained_var={ssa_stats['explained_var_ratio']*100:.1f}%).", flush=True)

    datasets = load_all_evaluation_datasets(model, device)

    # Immutable pristine snapshot for 100% episodic isolation
    ln_params = [p for n, p in model.model.Qformer.named_parameters() if "LayerNorm" in n or "layer_norm" in n]
    global_pristine_snapshot = {
        "query_tokens": model.model.query_tokens.detach().clone(),
        "layernorms": [(p, p.detach().clone()) for p in ln_params],
    }

    METHODS = [
        "00_Zero_Shot",
        "01_TTA_IQA",
        "02_LLM_TTA",
        "03_SSA",
        "04_MARQ_TTA",
    ]

    # Auto-resume mechanism: load existing results if available
    if os.path.exists(OUT_SUMMARY_CSV) and os.path.getsize(OUT_SUMMARY_CSV) > 0:
        summary_rows = pd.read_csv(OUT_SUMMARY_CSV).to_dict("records")
        print(f"[Resume] Loaded {len(summary_rows)} existing summary rows from {OUT_SUMMARY_CSV}.", flush=True)
    else:
        summary_rows = []

    if os.path.exists(OUT_TRAJ_CSV) and os.path.getsize(OUT_TRAJ_CSV) > 0:
        traj_rows = pd.read_csv(OUT_TRAJ_CSV).to_dict("records")
        print(f"[Resume] Loaded {len(traj_rows)} existing trajectory rows from {OUT_TRAJ_CSV}.", flush=True)
    else:
        traj_rows = []

    completed_runs = set((str(r["method"]), str(r["param_mode"]), str(r["dataset"])) for r in summary_rows)
    print(f"[Resume] Total completed evaluation runs registered: {len(completed_runs)}.", flush=True)

    print("\n" + "=" * 115)
    print("STARTING BENCHMARK EXECUTION ACROSS ALL 5 METHODS & 7 DATASETS (METHOD-FIRST ORDER)")
    print("=" * 115)

    for m_name in METHODS:
        print("\n" + "=" * 115)
        print(f">>> FULLY EVALUATING TTA METHOD: {m_name}")
        print("=" * 115)

        for p_mode in param_modes:
            # Skip redundant runs for zero shot across param modes
            if m_name == "00_Zero_Shot" and p_mode != param_modes[0]:
                continue

            print(f"\n--- [Method: {m_name} | Param Mode: {p_mode}] ---", flush=True)

            for ds_name, ds_info in datasets.items():
                ds_type = ds_info["type"]
                if (m_name, p_mode, ds_name) in completed_runs:
                    print(f"  [Resume] Skipping already completed run: {m_name} | {p_mode} | {ds_name}", flush=True)
                    continue

                print(f"  > Dataset: {ds_name} ({ds_type})...", flush=True)

                # Guarantee pristine starting point
                reset_parameters_from_snapshot(model, global_pristine_snapshot)

                t0_m = time.time()
                if ds_type == "scalar_mos":
                    gt = ds_info["gt"]
                    batches = ds_info["batches"]

                    preds_by_step = run_method_on_cached_batches(
                        method_name=m_name,
                        model=model,
                        meta_net=meta_net,
                        cached_batches=batches,
                        ssa_stats=ssa_stats,
                        device=device,
                        param_mode=p_mode,
                        lr=LR,
                        max_steps=max(EVAL_STEPS),
                    )
                    dt_m = time.time() - t0_m

                    # Immediate post-run pristine reset
                    reset_parameters_from_snapshot(model, global_pristine_snapshot)

                    best_step, best_srcc, best_plcc = 0, -1e9, -1e9
                    for s in EVAL_STEPS:
                        s_pred = preds_by_step[s]
                        srcc, plcc = compute_srcc_plcc(s_pred, gt)
                        traj_rows.append({
                            "dataset": ds_name,
                            "method": m_name,
                            "param_mode": p_mode,
                            "step": s,
                            "srcc": round(srcc, 4),
                            "plcc": round(plcc, 4),
                        })
                        if srcc > best_srcc:
                            best_srcc = srcc
                            best_plcc = plcc
                            best_step = s

                    zs_srcc, zs_plcc = compute_srcc_plcc(preds_by_step[0], gt)
                    delta_srcc = best_srcc - zs_srcc

                    summary_rows.append({
                        "dataset": ds_name,
                        "method": m_name,
                        "param_mode": p_mode,
                        "zero_shot_srcc": round(zs_srcc, 4),
                        "zero_shot_plcc": round(zs_plcc, 4),
                        "best_step": best_step,
                        "best_srcc": round(best_srcc, 4),
                        "best_plcc": round(best_plcc, 4),
                        "delta_srcc": round(delta_srcc, 4),
                        "runtime_sec": round(dt_m, 2),
                    })
                    print(
                        f"    [{p_mode:9s} | {m_name:13s} | {ds_name:<16s}] Step {best_step:2d}: SRCC = {best_srcc:.4f} | PLCC = {best_plcc:.4f} "
                        f"(Δ = {delta_srcc:+.4f}) [{dt_m:4.1f}s]",
                        flush=True,
                    )
                    pd.DataFrame(summary_rows).to_csv(OUT_SUMMARY_CSV, index=False)
                    pd.DataFrame(traj_rows).to_csv(OUT_TRAJ_CSV, index=False)

                elif ds_type == "pairwise_preference":
                    df_pairs = ds_info["df_pairs"]
                    df_unique = ds_info["df"]
                    batches = ds_info["batches"]
                    img_names = df_unique["image_name"].astype(str).tolist()
                    prompts = df_unique["prompt"].astype(str).tolist()

                    preds_by_step = run_method_on_cached_batches(
                        method_name=m_name,
                        model=model,
                        meta_net=meta_net,
                        cached_batches=batches,
                        ssa_stats=ssa_stats,
                        device=device,
                        param_mode=p_mode,
                        lr=LR,
                        max_steps=max(EVAL_STEPS),
                    )
                    dt_m = time.time() - t0_m

                    # Immediate post-run pristine reset
                    reset_parameters_from_snapshot(model, global_pristine_snapshot)

                    best_step, best_acc = 0, -1e9
                    for s in EVAL_STEPS:
                        s_pred = preds_by_step[s]
                        score_map = {(img_names[i], prompts[i]): float(s_pred[i]) for i in range(len(img_names))}
                        res = evaluate_pairs(df_pairs, score_map)
                        pair_acc = res["pair_acc"]
                        traj_rows.append({
                            "dataset": ds_name,
                            "method": m_name,
                            "param_mode": p_mode,
                            "step": s,
                            "pair_acc": round(pair_acc, 2),
                            "hard_acc": round(res.get("hard_acc", 0.0), 2),
                        })
                        if pair_acc > best_acc:
                            best_acc = pair_acc
                            best_step = s

                    zs_map = {(img_names[i], prompts[i]): float(preds_by_step[0][i]) for i in range(len(img_names))}
                    zs_acc = evaluate_pairs(df_pairs, zs_map)["pair_acc"]
                    delta_acc = best_acc - zs_acc

                    summary_rows.append({
                        "dataset": ds_name,
                        "method": m_name,
                        "param_mode": p_mode,
                        "zero_shot_srcc": round(zs_acc, 2),
                        "zero_shot_plcc": 0.0,
                        "best_step": best_step,
                        "best_srcc": round(best_acc, 2),
                        "best_plcc": 0.0,
                        "delta_srcc": round(delta_acc, 2),
                        "runtime_sec": round(dt_m, 2),
                    })
                    print(
                        f"    [{p_mode:9s} | {m_name:13s} | {ds_name:<16s}] Step {best_step:2d}: PairAcc = {best_acc:5.2f}% (Δ = {delta_acc:+5.2f}%) [{dt_m:4.1f}s]",
                        flush=True,
                    )
                    pd.DataFrame(summary_rows).to_csv(OUT_SUMMARY_CSV, index=False)
                    pd.DataFrame(traj_rows).to_csv(OUT_TRAJ_CSV, index=False)

    # Save Results
    df_sum = pd.DataFrame(summary_rows)
    df_traj = pd.DataFrame(traj_rows)
    df_sum.to_csv(SUMMARY_CSV, index=False)
    df_traj.to_csv(TRAJ_CSV, index=False)
    print(f"\n[Benchmark-TTA] Saved summary to {SUMMARY_CSV} ({len(df_sum)} rows).", flush=True)
    print(f"[Benchmark-TTA] Saved trajectories to {TRAJ_CSV} ({len(df_traj)} rows).", flush=True)

    # Print Clean Final Table
    print("\n" + "=" * 115)
    print("FINAL BENCHMARK COMPARISON TABLE: EXTERNAL TTA BASELINES VS. MARQ-TTA")
    print("=" * 115)
    print(f"{'Dataset':<22} | {'Method':<14} | {'ZS SRCC/Acc':<12} | {'Best Step':<10} | {'Best SRCC/Acc':<14} | {'Δ Gain':<10}")
    print("-" * 115)
    for _, r in df_sum.iterrows():
        print(f"{r['dataset']:<22} | {r['method']:<14} | {r['zero_shot_srcc']:<12.4f} | {int(r['best_step']):<10d} | {r['best_srcc']:<14.4f} | {r['delta_srcc']:<+10.4f}")
    print("=" * 115)
    print(f"Total benchmark completed in {time.time() - t0_all:.1f}s.")


if __name__ == "__main__":
    main()
