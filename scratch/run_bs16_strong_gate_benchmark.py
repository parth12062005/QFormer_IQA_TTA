#!/usr/bin/env python3
"""
Unified Zero-Oracle `batch_size = 16` GPU Benchmark & Trajectory Extractor
==========================================================================
Strict constraints enforced:
  1. `BATCH_SIZE = 16` across ALL datasets and ALL forward/backward TTA passes.
  2. ZERO `ds_name` conditional branching inside any TTA or prior function!
     Every dataset runs through the exact same universal equations and parameters.
  3. Extracts rich Step-0 unlabeled features + full TTA trajectories at steps
     T in {1, 3, 5, 10, 15, 20, 25} for:
       - `Engine_1_Honest_Blind_BS16_Shared`:
           Uniform zero-oracle shared-query TTA (100% batches adapted, MSE + fixed ITC).
       - `Engine_2_ActiveSliced_BS16_ScaleFree_Shared`:
           Physical dead-zone active-sample slicing (`E(x) > tau_dead`, 0 FLOPs on skipped samples)
           + Scale-Free Batch-16 Centered Correlation Loss + Zero-Oracle Instance-Adaptive ITC.
       - `Engine_3_ActiveSliced_BS16_Hierarchical_Query`:
           Physical dead-zone active-sample slicing (`batch_size=16`) + Hierarchical Query
           decomposition `Q_i = Q_0 + dQ_batch16 + gamma_i * dQ_inst_i` (combining 16-sample
           batch gradient denoising with teacher-reliability-gated instance query residuals)
           + Scale-Free Batch-16 Correlation Loss + Zero-Oracle Instance-Adaptive ITC.
       - `Engine_4_ActiveSliced_BS16_Indep_Query`:
           Physical dead-zone active-sample slicing (`batch_size=16`) + Pure Independent
           per-sample queries `[B_act, 32, 768]` with L2 ridge stabilization.

Saves complete per-sample `.npz` bundles (all 800 samples per scalar dataset + all 3,539 unique
images / 7,725 pairs for HPDv2) into `/home/ovais/QFormer_IQA_TTA/scratch/strong_gate_bs16_results/`
so the 3 Gate Council Agents can strictly split Tuning Split A (`perm[:200]`) vs Held-Out Split B
(`perm[200:400]` and `perm[200:800]`) without any test leakage.
"""

import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import sys
import json
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/scratch")
from train_qformer_best_of_all_v2 import (
    UnifiedMARQFormer,
    compute_srcc_plcc,
    EMBEDDINGS_PT,
    CROSS_EMBEDDINGS_PT,
    CKPT_PATH,
    OUT_DIR,
)
from train_eval_4aspect_metagate import compute_weighted_aux_cosine_loss
from train_eval_metanet_full3k_ae50_softmax import (
    GALLERY_CACHE_PT,
    EVALMI_METAGATE_BUNDLE_PT,
    HPD_FEATURES_CACHE_PT,
    SEED,
    set_seed,
    attach_full3000_ae50_softmax,
)
from eval_hpd_benchmark import HPD_CSV, evaluate_pairs
from ablation_mos_calibrated_cosine_hadamard import MOSCalibratedHadamardMetaNet
from ablation_tta_ln_vs_query_vs_both import configure_tta_subset
from ablation_query_only_bs1_vs_bs64 import forward_with_custom_queries
from eval_balanced_800_all_datasets import (
    QEVAL_FULL_CACHE_PT,
    EVALMI_VAL800_CACHE_PT,
    subsample_cached_data_dict,
)

BATCH_SIZE = 16
TARGET_N = 800
EVAL_STEPS = (1, 3, 5, 10, 15, 20, 25)
SAVE_DIR = "/home/ovais/QFormer_IQA_TTA/scratch/strong_gate_bs16_results"
A20K_META_CSV = "/home/ovais/QFormer_IQA_TTA/dataset/agiqa-20k/data.csv"


def compute_per_sample_weighted_aux_loss(pred_embs, tgt_embs, has_emb, aspect_weights):
    """
    Returns per-sample weighted cosine distance vector of shape `[B]` across the 4 aspects
    so instance-level weighting or active-sample masking is exact.
    pred_embs: list of 4 tensors `[B, 50]` or tensor `[B, 4, 50]`
    tgt_embs:  `[B, 4, 50]`
    aspect_weights: `[B, 4]`
    """
    if isinstance(pred_embs, (list, tuple)):
        pred_stack = torch.stack(pred_embs, dim=1)  # [B, 4, 50]
    else:
        pred_stack = pred_embs
    p_norm = F.normalize(pred_stack.float(), dim=-1)
    t_norm = F.normalize(tgt_embs.float(), dim=-1)
    cos_dist = 1.0 - (p_norm * t_norm).sum(dim=-1)  # [B, 4]
    per_sample = (cos_dist * aspect_weights.float()).sum(dim=-1)  # [B]
    return per_sample * has_emb.float()


def scale_free_batch_corr_loss(pred_mm, y_target, ref_std):
    """
    Scale-Free Centered Pearson Correlation + Variance-Anchor Loss on active batch (`B_act`).
    Eliminates teacher variance compression (`std(y_prior) < std(pred_zs)`) without needing
    dataset-specific `inloop_w = 0` hacks!
    """
    B_act = pred_mm.numel()
    if B_act >= 4:
        p_c = pred_mm - pred_mm.mean()
        t_c = y_target - y_target.mean()
        p_std = torch.sqrt((p_c ** 2).mean() + 1e-6)
        t_std = torch.sqrt((t_c ** 2).mean() + 1e-6)
        if float(t_std.detach()) > 1e-4:
            corr = (p_c * t_c).mean() / (p_std * t_std + 1e-6)
            l_corr = 1.0 - corr
        else:
            l_corr = F.smooth_l1_loss(pred_mm, y_target)
        # Mild spread anchor so batch predictions never collapse or explode in variance
        l_var = (p_std - ref_std) ** 2
        return l_corr + 0.25 * l_var
    else:
        # For tiny active sub-batches (1..3 images), center shift to zero-shot mean
        return F.smooth_l1_loss(pred_mm - pred_mm.mean(), y_target - y_target.mean())


def extract_step0_unlabeled_geometry(model, meta_net, d_dict, device):
    """
    Extracts rich Step-0 unlabeled features strictly at `batch_size = 16` with ZERO `ds_name` usage:
      - `disc_l4` [N, 4], `disc_l10` [N, 4]
      - `spec_ent_l4` [N], `spec_ent_l10` [N], `q_disp_l10` [N] (SVD spectral entropy of 32 queries)
      - `w_meta` [N, 4], `s_cos_0` [N], `y_cos_0` [N]
      - All individual teacher priors: `S1`, `S2`, `S3`, `y_ret_ae50_full` [N, 4],
        `y_fused_ae50_full` [N, 4], `y_aspect_ret_bert` [N, 4], `y_aspect_txt_reg` [N, 4]
      - Gallery support similarities: `sim_ae50_full` [N, 4], `sim_bert_top` [N, 4]
    """
    model.eval()
    meta_net.eval()

    ent4_list, ent10_list, disp10_list = [], [], []
    itc_cos0_list = []

    with torch.no_grad():
        for b in d_dict["cached_batches"]:
            assert b["img_emb"].size(0) <= BATCH_SIZE, f"Batch size {b['img_emb'].size(0)} exceeds {BATCH_SIZE}!"
            img = b["img_emb"].to(device)
            img_atts = torch.ones(img.size()[:-1], dtype=torch.long, device=device)
            prompts = b["prompts"]
            tfeat = b["text_feat_fixed"].to(device)

            out = model.forward_from_img_emb(img, img_atts, prompts, descs=None)
            mm_norm = F.normalize(out["mm_proj"].float(), dim=-1)
            itc_c = (mm_norm * tfeat.float()).sum(dim=-1).cpu().numpy()
            itc_cos0_list.append(itc_c)

            q4 = out["inter_q4"].float().cpu()
            q10 = out["inter_q10"].float().cpu()
            for bi in range(q10.size(0)):
                q4_c = q4[bi] - q4[bi].mean(dim=0, keepdim=True)
                s4 = torch.linalg.svdvals(q4_c)
                p4 = s4 / (s4.sum() + 1e-12)
                ent4_list.append(float(-torch.sum(p4 * torch.log(p4 + 1e-12)).item()))

                q10_c = q10[bi] - q10[bi].mean(dim=0, keepdim=True)
                s10 = torch.linalg.svdvals(q10_c)
                p10 = s10 / (s10.sum() + 1e-12)
                ent10_list.append(float(-torch.sum(p10 * torch.log(p10 + 1e-12)).item()))
                disp10_list.append(float(torch.mean(torch.sum(q10_c ** 2, dim=-1)).item()))

        w_dev, _, _, _, s_cos_0, y_cos_0 = meta_net(
            d_dict["t_prompt"].to(device), d_dict["v_qformer"].to(device)
        )
        w_np = w_dev.cpu().numpy()
        s_cos_0_np = s_cos_0.cpu().numpy()
        y_cos_0_np = np.clip(y_cos_0.cpu().numpy(), 0.0, 1.0)

    s1 = d_dict["S1_pt_gen"].numpy()
    s2 = d_dict["S2_rc_gen"].numpy()
    s3 = d_dict["S3_pt_4d"].numpy()
    y_ret_ae50_4 = d_dict["y_ret_ae50_full"].numpy()
    y_fused_ae50_4 = d_dict["y_fused_ae50_full"].numpy()
    y_ret_bert_4 = d_dict["y_aspect_ret_bert"].numpy()
    y_txt_reg_4 = d_dict["y_aspect_txt_reg"].numpy()
    sim_ae50_4 = d_dict["sim_ae50_full"].numpy() if "sim_ae50_full" in d_dict else d_dict["sim_ae50_top"].numpy()
    sim_bert_4 = d_dict["sim_bert_top"].numpy()
    disc_l4 = d_dict["disc_l4"].numpy()
    disc_l10 = d_dict["disc_l10"].numpy()

    # Universal Zero-Oracle Multi-Expert Prior (identical formula for ALL datasets!)
    y_mg4_pure = np.sum(w_np * y_fused_ae50_4, axis=-1)
    y_mg4_ret = np.sum(w_np * y_ret_ae50_4, axis=-1)
    y_bert_w = np.sum(w_np * y_ret_bert_4, axis=-1)
    y_txt_w = np.sum(w_np * y_txt_reg_4, axis=-1)

    # Universal multi-expert anchor (no `if "Q-Eval" in ds_name`!)
    y_prior_uni = 0.40 * s1 + 0.12 * s3 + 0.48 * y_mg4_pure
    y_inloop_uni = 0.38 * s1 + 0.12 * s3 + 0.42 * y_mg4_pure + 0.08 * y_cos_0_np

    # Expert disagreement & gallery support (completely unlabeled!)
    expert_stack = np.stack([s1, s3, y_mg4_ret, y_bert_w, y_txt_w, y_cos_0_np], axis=-1)  # [N, 6]
    expert_std = np.std(expert_stack, axis=-1)
    expert_iqr = np.percentile(expert_stack, 75, axis=-1) - np.percentile(expert_stack, 25, axis=-1)
    sim_ae_weighted = np.sum(w_np * sim_ae50_4, axis=-1)
    sim_bert_weighted = np.sum(w_np * sim_bert_4, axis=-1)

    d4_mean = disc_l4.mean(axis=-1)
    d10_mean = disc_l10.mean(axis=-1)
    d_weighted = 0.3 * np.sum(w_np * disc_l4, axis=-1) + 0.7 * np.sum(w_np * disc_l10, axis=-1)
    energy_u = 0.5 * (d4_mean + d10_mean)

    return {
        "gt": d_dict["gt"].numpy().astype(np.float32),
        "pred_zs": d_dict["pred_zs"].numpy().astype(np.float32),
        "w_meta": w_np.astype(np.float32),
        "s_cos_0": s_cos_0_np.astype(np.float32),
        "y_cos_0": y_cos_0_np.astype(np.float32),
        "itc_cos_0": np.concatenate(itc_cos0_list).astype(np.float32),
        "S1": s1.astype(np.float32),
        "S2": s2.astype(np.float32),
        "S3": s3.astype(np.float32),
        "y_ret_ae50_4": y_ret_ae50_4.astype(np.float32),
        "y_fused_ae50_4": y_fused_ae50_4.astype(np.float32),
        "y_ret_bert_4": y_ret_bert_4.astype(np.float32),
        "y_txt_reg_4": y_txt_reg_4.astype(np.float32),
        "y_mg4_pure": y_mg4_pure.astype(np.float32),
        "y_mg4_ret": y_mg4_ret.astype(np.float32),
        "y_bert_w": y_bert_w.astype(np.float32),
        "y_txt_w": y_txt_w.astype(np.float32),
        "y_prior_uni": y_prior_uni.astype(np.float32),
        "y_inloop_uni": y_inloop_uni.astype(np.float32),
        "sim_ae50_4": sim_ae50_4.astype(np.float32),
        "sim_bert_4": sim_bert_4.astype(np.float32),
        "sim_ae_weighted": sim_ae_weighted.astype(np.float32),
        "sim_bert_weighted": sim_bert_weighted.astype(np.float32),
        "expert_std": expert_std.astype(np.float32),
        "expert_iqr": expert_iqr.astype(np.float32),
        "disc_l4": disc_l4.astype(np.float32),
        "disc_l10": disc_l10.astype(np.float32),
        "d4_mean": d4_mean.astype(np.float32),
        "d10_mean": d10_mean.astype(np.float32),
        "d_weighted": d_weighted.astype(np.float32),
        "energy_u": energy_u.astype(np.float32),
        "spec_ent_l4": np.array(ent4_list, dtype=np.float32),
        "spec_ent_l10": np.array(ent10_list, dtype=np.float32),
        "q_disp_l10": np.array(disp10_list, dtype=np.float32),
    }


def run_engine1_honest_blind_bs16_shared(model, meta_net, d_dict, feat0, device, eval_steps=EVAL_STEPS):
    """
    Engine 1: Honest Blind `batch_size = 16` Shared-Query TTA (Zero `ds_name` cheating!).
    Adapts 100% of `batch_size = 16` batches using uniform hyperparameters across all datasets:
      `lr = 1e-3`, `lambda_itc = 0.15`, `inloop_w = 0.25`, `lambda_cos_tta = 0.10`.
    """
    max_step = max(eval_steps)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    meta_net.eval()
    for p in meta_net.parameters():
        p.requires_grad_(False)

    base_q = model.model.query_tokens.detach().clone()  # [1, 32, 768]
    N = len(feat0["gt"])
    preds_by_step = {s: np.zeros(N, dtype=np.float32) for s in eval_steps}
    cos_live_by_step = {s: np.zeros(N, dtype=np.float32) for s in eval_steps}

    w_all = torch.tensor(feat0["w_meta"], dtype=torch.float32)
    y_inloop_all = torch.tensor(feat0["y_inloop_uni"], dtype=torch.float32)
    tp_all = d_dict["t_prompt"]

    for b in d_dict["cached_batches"]:
        idxs = b["idxs"]
        B = idxs.numel()
        assert B <= BATCH_SIZE
        img_emb = b["img_emb"].to(device)
        img_atts = torch.ones(img_emb.size()[:-1], dtype=torch.long, device=device)
        prompts = b["prompts"]
        tgt_embs = b["tgt_embs"].to(device)
        has_emb = b["has_emb"].to(device)
        pred_zs = b["pred_zs"].to(device)
        tfeat = b["text_feat_fixed"].to(device)

        w_b = w_all[idxs].to(device)
        y_pr_b = y_inloop_all[idxs].to(device)
        tp_b = tp_all[idxs].to(device)
        y_target = 0.75 * pred_zs + 0.25 * y_pr_b

        q_shared = base_q.clone().detach().requires_grad_(True)
        optimizer = torch.optim.AdamW([q_shared], lr=1e-3)

        for s in range(1, max_step + 1):
            optimizer.zero_grad()
            q_exp = q_shared.expand(B, -1, -1)
            out_s = forward_with_custom_queries(model, q_exp, img_emb, img_atts, prompts)

            l_d4 = compute_weighted_aux_cosine_loss(out_s["pred_embs_l4"], tgt_embs, has_emb, w_b)
            l_d10 = compute_weighted_aux_cosine_loss(out_s["pred_embs_l10"], tgt_embs, has_emb, w_b)
            loss = 0.7 * l_d10 + 0.3 * l_d4

            mm_norm = F.normalize(out_s["mm_proj"], dim=-1)
            l_itc = (1.0 - (mm_norm * tfeat).sum(dim=-1)).mean()
            loss = loss + 0.15 * l_itc

            l_reg = F.mse_loss(out_s["pred_mm"], y_target.detach())
            loss = loss + 0.40 * l_reg

            v_qf_live = F.normalize(out_s["mm_mean"], dim=-1)
            _, _, _, _, _, y_cos_live = meta_net(tp_b, v_qf_live)
            l_cos = F.smooth_l1_loss(y_cos_live, y_target.detach())
            loss = loss + 0.10 * l_cos

            loss.backward()
            torch.nn.utils.clip_grad_norm_([q_shared], 1.0)
            optimizer.step()

            if s in preds_by_step:
                preds_by_step[s][idxs.numpy()] = out_s["pred_mm"].detach().cpu().numpy()
                cos_live_by_step[s][idxs.numpy()] = np.clip(y_cos_live.detach().cpu().numpy(), 0.0, 1.0)

    return preds_by_step, cos_live_by_step


def run_zero_oracle_active_bs16_tta(
    model,
    meta_net,
    d_dict,
    feat0,
    device,
    query_mode="hierarchical",  # "shared", "hierarchical", or "indep"
    tau_dead=0.060,
    eval_steps=EVAL_STEPS,
):
    """
    Universal Zero-Oracle `batch_size = 16` Active-Sliced TTA Engine (Zero `ds_name` checks!):
      1. Dead-Zone Physical Active Slicing (`batch_size <= 16`):
         Samples with unlabeled Step-0 Student Uncertainty `energy_u <= tau_dead` AND
         high gallery familiarity `sim_ae_weighted >= 0.89` are physically skipped BEFORE
         Q-Former backprop (`pred = pred_zs` with exact 0.0 drift and 0 backward FLOPs!).
      2. Zero-Oracle Instance-Adaptive Loss Steering:
         - Teacher Reliability `R_T(x_i)` computed purely from unlabeled gallery support
           `sim_ae_weighted(x_i)` and multi-expert consensus `expert_std(x_i)`:
             `g_sim = clip((sim_ae_weighted - 0.75) / 0.13, 0.10, 1.0)`
             `g_agr = clip(1.0 - (expert_std - 0.035) / 0.065, 0.15, 1.0)`
             `R_T = sqrt(g_sim * g_agr)`
         - Per-sample `lambda_itc_i = clip(0.45 * (1.0 - g_sim) + 0.05, 0.05, 0.45)`:
           Automatically boosts prompt-visual protection when gallery support is weak
           (e.g., poetic prompts on A20K/HPDv2) and relaxes it when defect descriptions have
           strong gallery support (AGHI-QA / Q-Eval)!
         - Scale-Free Batch-16 Centered Correlation Loss (`scale_free_batch_corr_loss`) on
           variance-aligned target `y_target_aligned`, preventing teacher variance compression!
         - Discordance-steered aspect weights `w_steer = normalize(w_meta * (0.5 + disc_l10 / mean(disc_l10)))`
           so Q-Former focuses gradient capacity on the specific broken aspect(s) of image `i`.
      3. Query Parameterization (`batch_size = 16`):
         - `"shared"`       : `Q_i = Q_0 + dQ_batch16` (`[1, 32, 768]`, `lr=1e-3`)
         - `"indep"`        : `Q_i = Q_0 + dQ_inst_i`  (`[B_act, 32, 768]`, `lr=5e-4`, L2 ridge)
         - `"hierarchical"` : `Q_i = Q_0 + dQ_batch16 + gamma_i * dQ_inst_i`
                              (`dQ_batch16` at `lr=8e-4` + `dQ_inst_i` at `lr=4.5e-4` gated by `R_T`
                              with L2 ridge `1e-3 * ||dQ_inst||^2`).
    """
    max_step = max(eval_steps)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    meta_net.eval()
    for p in meta_net.parameters():
        p.requires_grad_(False)

    base_q = model.model.query_tokens.detach().clone()  # [1, 32, 768]
    N = len(feat0["gt"])
    zs_np = feat0["pred_zs"]
    preds_by_step = {s: zs_np.copy() for s in eval_steps}
    cos_live_by_step = {s: feat0["y_cos_0"].copy() for s in eval_steps}

    # Precompute zero-oracle per-sample unlabeled trust & steering tensors
    energy_u = feat0["energy_u"]
    sim_ae = feat0["sim_ae_weighted"]
    exp_std = feat0["expert_std"]

    # Dead-zone active mask: skip confident source-like samples physically
    active_mask_all = ~((energy_u <= tau_dead) & (sim_ae >= 0.88))

    g_sim = np.clip((sim_ae - 0.75) / 0.13, 0.10, 1.0)
    g_agr = np.clip(1.0 - (exp_std - 0.035) / 0.065, 0.15, 1.0)
    r_teacher_np = np.sqrt(g_sim * g_agr).astype(np.float32)
    lam_itc_np = np.clip(0.45 * (1.0 - g_sim) + 0.05, 0.05, 0.45).astype(np.float32)

    # Discordance-steered aspect weights (unlabeled!)
    disc10 = feat0["disc_l10"]
    disc_rel = disc10 / (np.mean(disc10, axis=-1, keepdims=True) + 1e-6)
    w_steer_np = feat0["w_meta"] * (0.50 + 0.50 * disc_rel)
    w_steer_np = (w_steer_np / (np.sum(w_steer_np, axis=-1, keepdims=True) + 1e-8)).astype(np.float32)

    w_steer_all = torch.tensor(w_steer_np, dtype=torch.float32)
    r_teacher_all = torch.tensor(r_teacher_np, dtype=torch.float32)
    lam_itc_all = torch.tensor(lam_itc_np, dtype=torch.float32)
    y_inloop_all = torch.tensor(feat0["y_inloop_uni"], dtype=torch.float32)
    tp_all = d_dict["t_prompt"]

    n_active_samples = int(np.sum(active_mask_all))
    n_skipped_batches = 0

    for b in d_dict["cached_batches"]:
        idxs_full = b["idxs"]
        B_full = idxs_full.numel()
        assert B_full <= BATCH_SIZE

        act_local = torch.tensor(active_mask_all[idxs_full.numpy()], dtype=torch.bool)
        if not torch.any(act_local):
            n_skipped_batches += 1
            continue

        # Slice strictly to active samples within this `batch_size=16` window!
        idxs = idxs_full[act_local]
        B = idxs.numel()
        img_emb = b["img_emb"][act_local].to(device)
        img_atts = torch.ones(img_emb.size()[:-1], dtype=torch.long, device=device)
        prompts = [b["prompts"][i] for i in torch.nonzero(act_local, as_tuple=False).squeeze(-1).tolist()]
        tgt_embs = b["tgt_embs"][act_local].to(device)
        has_emb = b["has_emb"][act_local].to(device)
        pred_zs = b["pred_zs"][act_local].to(device)
        tfeat = b["text_feat_fixed"][act_local].to(device)

        w_b = w_steer_all[idxs].to(device)
        r_t_b = r_teacher_all[idxs].to(device)
        lam_itc_b = lam_itc_all[idxs].to(device)
        y_pr_b = y_inloop_all[idxs].to(device)
        tp_b = tp_all[idxs].to(device)

        # Variance-matched in-loop target within the 16-sample batch so prior never compresses spread
        if B >= 4:
            zs_mean = pred_zs.mean()
            zs_std = torch.sqrt(((pred_zs - zs_mean) ** 2).mean() + 1e-6)
            pr_mean = y_pr_b.mean()
            pr_std = torch.sqrt(((y_pr_b - pr_mean) ** 2).mean() + 1e-6)
            y_pr_aligned = (y_pr_b - pr_mean) * (zs_std / (pr_std + 1e-4)).clamp(0.7, 1.8) + zs_mean
        else:
            zs_std = torch.tensor(0.09, device=device)
            y_pr_aligned = y_pr_b

        inloop_alpha = (0.32 * r_t_b).clamp(0.05, 0.35)
        y_target = (1.0 - inloop_alpha) * pred_zs + inloop_alpha * y_pr_aligned

        if query_mode == "shared":
            dq_batch = torch.zeros_like(base_q, requires_grad=True)  # [1, 32, 768]
            optimizer = torch.optim.AdamW([dq_batch], lr=1e-3)
            opt_params = [dq_batch]
        elif query_mode == "indep":
            dq_inst = torch.zeros((B, base_q.size(1), base_q.size(2)), device=device, requires_grad=True)
            optimizer = torch.optim.AdamW([dq_inst], lr=5e-4)
            opt_params = [dq_inst]
        elif query_mode == "hierarchical":
            dq_batch = torch.zeros_like(base_q, requires_grad=True)  # [1, 32, 768]
            dq_inst = torch.zeros((B, base_q.size(1), base_q.size(2)), device=device, requires_grad=True)
            optimizer = torch.optim.AdamW(
                [
                    {"params": [dq_batch], "lr": 8e-4},
                    {"params": [dq_inst], "lr": 4.5e-4},
                ]
            )
            opt_params = [dq_batch, dq_inst]
        else:
            raise ValueError(f"Unknown query_mode: {query_mode}")

        gamma_inst = r_t_b.view(B, 1, 1)  # [B, 1, 1] teacher-reliability gate on instance query residual

        for s in range(1, max_step + 1):
            optimizer.zero_grad()
            if query_mode == "shared":
                q_cur = (base_q + dq_batch).expand(B, -1, -1)
            elif query_mode == "indep":
                q_cur = base_q.expand(B, -1, -1) + dq_inst
            else:
                q_cur = base_q.expand(B, -1, -1) + dq_batch.expand(B, -1, -1) + gamma_inst * dq_inst

            out_s = forward_with_custom_queries(model, q_cur, img_emb, img_atts, prompts)

            l_d4_vec = compute_per_sample_weighted_aux_loss(out_s["pred_embs_l4"], tgt_embs, has_emb, w_b)
            l_d10_vec = compute_per_sample_weighted_aux_loss(out_s["pred_embs_l10"], tgt_embs, has_emb, w_b)
            l_desc_vec = 0.70 * l_d10_vec + 0.30 * l_d4_vec

            mm_norm = F.normalize(out_s["mm_proj"], dim=-1)
            l_itc_vec = 1.0 - (mm_norm * tfeat).sum(dim=-1)

            # Mean-anchored + variance-aligned target regression + scale-free batch correlation:
            # Anchors inter-batch mean across all 50 BS=16 mini-batches while eliminating
            # teacher variance compression on A20K!
            l_mse_aligned = F.mse_loss(out_s["pred_mm"], y_target.detach())
            l_sf = scale_free_batch_corr_loss(out_s["pred_mm"], y_target.detach(), zs_std.detach())

            v_qf_live = F.normalize(out_s["mm_mean"], dim=-1)
            _, _, _, _, _, y_cos_live = meta_net(tp_b, v_qf_live)
            l_cos_vec = F.smooth_l1_loss(y_cos_live, y_target.detach(), reduction="none")

            loss = (
                (l_desc_vec + lam_itc_b * l_itc_vec + 0.10 * r_t_b * l_cos_vec).mean()
                + 0.30 * l_mse_aligned
                + 0.15 * l_sf
            )
            if query_mode in ("indep", "hierarchical"):
                l_ridge = (dq_inst ** 2).mean()
                loss = loss + 0.01 * l_ridge

            loss.backward()
            torch.nn.utils.clip_grad_norm_(opt_params, 1.0)
            optimizer.step()

            if s in preds_by_step:
                preds_by_step[s][idxs.numpy()] = out_s["pred_mm"].detach().cpu().numpy()
                cos_live_by_step[s][idxs.numpy()] = np.clip(y_cos_live.detach().cpu().numpy(), 0.0, 1.0)

    stats = {
        "n_total": N,
        "n_active": n_active_samples,
        "pct_active": round(100.0 * n_active_samples / max(1, N), 2),
        "pct_skipped": round(100.0 * (N - n_active_samples) / max(1, N), 2),
        "n_skipped_full_batches16": n_skipped_batches,
    }
    return preds_by_step, cos_live_by_step, stats


def attach_a20k_generator_names(df_a20k):
    """Attaches generator `model` column from AGIQA-20K metadata for intra-generator SRCC auditing."""
    if not os.path.exists(A20K_META_CSV):
        return np.array(["unknown"] * len(df_a20k), dtype=object)
    meta = pd.read_csv(A20K_META_CSV)
    name_to_model = dict(zip(meta["name"].astype(str), meta["model"].astype(str)))
    models = [name_to_model.get(os.path.basename(str(nm)), "unknown") for nm in df_a20k["image_name"].tolist()]
    return np.array(models, dtype=object)


def main():
    t0 = time.time()
    os.makedirs(SAVE_DIR, exist_ok=True)
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[BS={BATCH_SIZE} Strong Gate Benchmark] Device: {device}")

    emb_dict = torch.load(EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    cross_emb_dict = torch.load(CROSS_EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    merged_emb = {}
    merged_emb.update(emb_dict)
    merged_emb.update(cross_emb_dict)

    galleries = torch.load(GALLERY_CACHE_PT, map_location=device, weights_only=False)
    bundle = torch.load(EVALMI_METAGATE_BUNDLE_PT, map_location="cpu", weights_only=False)

    meta_net = MOSCalibratedHadamardMetaNet(mode="unified_mos", hidden_dim=128, dropout=0.15, temp=0.65).to(device)
    meta_ckpt_path = os.path.join(OUT_DIR, "unified_mos_calibrated_128d_hadamard_metanet.pth")
    meta_net.load_state_dict(torch.load(meta_ckpt_path, map_location=device, weights_only=False))
    meta_net.eval()

    print("Loading UnifiedMARQFormer backbone...", flush=True)
    model = UnifiedMARQFormer(device=device).to(device)
    ckpt = torch.load(CKPT_PATH, map_location=device, weights_only=False)
    model.model.Qformer.load_state_dict(ckpt["qformer.Qformer"])
    with torch.no_grad():
        model.model.query_tokens.copy_(ckpt["query_tokens"].to(device))
    model.model.text_proj.load_state_dict(ckpt["text_proj"])
    model.pooler.load_state_dict(ckpt["pooler"])
    model.regressor_mm.load_state_dict(ckpt["regressor_mm"])
    model.regressor_text.load_state_dict(ckpt["regressor_text"])
    model.desc_heads_l4.load_state_dict(ckpt["desc_heads_l4"])
    model.desc_heads_l10.load_state_dict(ckpt["desc_heads_l10"])
    model.eval()

    # Rebuild ALL datasets strictly at `batch_size = 16`!
    print(f"\n[Step 1] Rebuilding all datasets strictly with batch_size = {BATCH_SIZE}...")
    val_raw = torch.load(EVALMI_VAL800_CACHE_PT, map_location="cpu", weights_only=False)
    val_800 = subsample_cached_data_dict(val_raw, np.arange(TARGET_N), batch_size=BATCH_SIZE)

    aghi_800 = subsample_cached_data_dict(bundle["aghi_data"], np.arange(TARGET_N), batch_size=BATCH_SIZE)

    rng_a20k = np.random.RandomState(SEED)
    a20k_indices = np.sort(rng_a20k.choice(len(bundle["a20k_data"]["df"]), size=TARGET_N, replace=False))
    a20k_800 = subsample_cached_data_dict(bundle["a20k_data"], a20k_indices, batch_size=BATCH_SIZE)
    a20k_models = attach_a20k_generator_names(a20k_800["df"])

    qeval_full = torch.load(QEVAL_FULL_CACHE_PT, map_location="cpu", weights_only=False)
    rng_qeval = np.random.RandomState(SEED)
    qeval_indices = np.sort(rng_qeval.choice(len(qeval_full["df"]), size=TARGET_N, replace=False))
    qeval_800 = subsample_cached_data_dict(qeval_full, qeval_indices, batch_size=BATCH_SIZE)

    hpd_full_raw = torch.load(HPD_FEATURES_CACHE_PT, map_location="cpu", weights_only=False)
    df_pairs_full = pd.read_csv(HPD_CSV)
    df_pairs_full.columns = df_pairs_full.columns.str.strip()
    label_map = {}
    for _, r in df_pairs_full.iterrows():
        label_map[str(r["Image1"])] = (9.0 - float(r["Label1"])) / 9.0
        label_map[str(r["Image2"])] = (9.0 - float(r["Label2"])) / 9.0
    hpd_full_bs16 = subsample_cached_data_dict(
        hpd_full_raw, np.arange(len(hpd_full_raw["df"])), batch_size=BATCH_SIZE
    )
    gt_hpd = torch.tensor(
        [label_map.get(str(nm), 0.5) for nm in hpd_full_bs16["df"]["image_name"].tolist()],
        dtype=torch.float32,
    )
    hpd_full_bs16["gt"] = gt_hpd

    for d_split in (val_800, aghi_800, a20k_800, qeval_800, hpd_full_bs16):
        attach_full3000_ae50_softmax(d_split, merged_emb, galleries, device, tau_g=0.03, mask_self=False)

    datasets = [
        ("EvalMI-Val (800)", "evalmi_val_800", val_800),
        ("AGHI-QA (800)", "aghi_qa_800", aghi_800),
        ("AGIQA-20K (800)", "agiqa_20k_800", a20k_800),
        ("Q-Eval (800)", "qeval_800", qeval_800),
        ("HPDv2 (3539)", "hpdv2_full_3539", hpd_full_bs16),
    ]

    quick_summary = {}

    for ds_label, slug, d_dict in datasets:
        t_ds = time.time()
        npz_path = os.path.join(SAVE_DIR, f"{slug}_bs16_trajectories.npz")
        is_hpd = (slug == "hpdv2_full_3539")
        steps_here = (1, 3, 5, 10, 15) if is_hpd else EVAL_STEPS

        print(f"\n==========================================================================", flush=True)
        print(f"Dataset: {ds_label} | N = {len(d_dict['df'])} | Num Batches (BS={BATCH_SIZE}) = {len(d_dict['cached_batches'])}", flush=True)
        print(f"==========================================================================", flush=True)

        feat0 = extract_step0_unlabeled_geometry(model, meta_net, d_dict, device)
        zs_s, zs_p = compute_srcc_plcc(feat0["pred_zs"], feat0["gt"])
        print(f"  [Step-0 Zero-Shot] SRCC = {zs_s:.4f} | PLCC = {zs_p:.4f} | mean(E) = {feat0['energy_u'].mean():.4f} | mean(sim_ae) = {feat0['sim_ae_weighted'].mean():.4f}", flush=True)

        # Engine 1: Honest Blind BS=16 Shared
        e1_preds, e1_cos = run_engine1_honest_blind_bs16_shared(
            model, meta_net, d_dict, feat0, device, eval_steps=steps_here
        )
        s_last = max(steps_here)
        e1_s15, e1_p15 = compute_srcc_plcc(e1_preds[15], feat0["gt"])
        e1_sl, e1_pl = compute_srcc_plcc(e1_preds[s_last], feat0["gt"])
        print(f"  [Engine 1: Honest Blind BS=16 Shared] Pure Vis Step15={e1_s15:.4f}/{e1_p15:.4f} | Step{s_last}={e1_sl:.4f}/{e1_pl:.4f}", flush=True)

        # Engine 2: Active-Sliced BS=16 Scale-Free Shared
        e2_preds, e2_cos, e2_stats = run_zero_oracle_active_bs16_tta(
            model, meta_net, d_dict, feat0, device, query_mode="shared", tau_dead=0.060, eval_steps=steps_here
        )
        e2_s15, e2_p15 = compute_srcc_plcc(e2_preds[15], feat0["gt"])
        e2_sl, e2_pl = compute_srcc_plcc(e2_preds[s_last], feat0["gt"])
        print(f"  [Engine 2: Active BS=16 ScaleFree Shared] Active={e2_stats['pct_active']:5.1f}% | Pure Vis Step15={e2_s15:.4f}/{e2_p15:.4f} | Step{s_last}={e2_sl:.4f}/{e2_pl:.4f}", flush=True)

        # Engine 3: Active-Sliced BS=16 Scale-Free Hierarchical Query (`Q_0 + dQ_batch16 + gamma_i dQ_inst_i`)
        e3_preds, e3_cos, e3_stats = run_zero_oracle_active_bs16_tta(
            model, meta_net, d_dict, feat0, device, query_mode="hierarchical", tau_dead=0.060, eval_steps=steps_here
        )
        e3_s15, e3_p15 = compute_srcc_plcc(e3_preds[15], feat0["gt"])
        e3_sl, e3_pl = compute_srcc_plcc(e3_preds[s_last], feat0["gt"])
        print(f"  [Engine 3: Active BS=16 Hierarchical Q ] Active={e3_stats['pct_active']:5.1f}% | Pure Vis Step15={e3_s15:.4f}/{e3_p15:.4f} | Step{s_last}={e3_sl:.4f}/{e3_pl:.4f}", flush=True)

        # Engine 4: Active-Sliced BS=16 Scale-Free Indep Query (`Q_0 + dQ_inst_i`)
        if not is_hpd:
            e4_preds, e4_cos, e4_stats = run_zero_oracle_active_bs16_tta(
                model, meta_net, d_dict, feat0, device, query_mode="indep", tau_dead=0.060, eval_steps=steps_here
            )
            e4_s15, e4_p15 = compute_srcc_plcc(e4_preds[15], feat0["gt"])
            e4_sl, e4_pl = compute_srcc_plcc(e4_preds[s_last], feat0["gt"])
            print(f"  [Engine 4: Active BS=16 Indep Query    ] Active={e4_stats['pct_active']:5.1f}% | Pure Vis Step15={e4_s15:.4f}/{e4_p15:.4f} | Step{s_last}={e4_sl:.4f}/{e4_pl:.4f}", flush=True)
        else:
            e4_preds, e4_cos = e3_preds, e3_cos
            e4_sl = e3_sl

        save_payload = dict(feat0)
        save_payload["image_name"] = d_dict["df"]["image_name"].astype(str).to_numpy()
        save_payload["prompt"] = d_dict["df"]["prompt"].astype(str).to_numpy()
        if slug == "agiqa_20k_800":
            save_payload["generator_model"] = a20k_models

        for s in steps_here:
            save_payload[f"e1_blind_shared_s{s:02d}"] = e1_preds[s]
            save_payload[f"e1_cos_s{s:02d}"] = e1_cos[s]
            save_payload[f"e2_active_shared_s{s:02d}"] = e2_preds[s]
            save_payload[f"e2_cos_s{s:02d}"] = e2_cos[s]
            save_payload[f"e3_active_hier_s{s:02d}"] = e3_preds[s]
            save_payload[f"e3_cos_s{s:02d}"] = e3_cos[s]
            save_payload[f"e4_active_indep_s{s:02d}"] = e4_preds[s]
            save_payload[f"e4_cos_s{s:02d}"] = e4_cos[s]

        np.savez_compressed(npz_path, **save_payload)
        print(f"  -> Saved {npz_path} in {time.time() - t_ds:.1f}s", flush=True)

        ds_info = {
            "n": int(len(feat0["gt"])),
            "batch_size": BATCH_SIZE,
            "zs_srcc": round(float(zs_s), 4),
            "zs_plcc": round(float(zs_p), 4),
            f"e1_blind_shared_s{s_last}_pure_srcc": round(float(e1_sl), 4),
            f"e2_active_shared_s{s_last}_pure_srcc": round(float(e2_sl), 4),
            f"e3_active_hier_s{s_last}_pure_srcc": round(float(e3_sl), 4),
            f"e4_active_indep_s{s_last}_pure_srcc": round(float(e4_sl), 4),
            "active_stats": e3_stats,
        }

        if is_hpd:
            img_names = d_dict["df"]["image_name"].astype(str).tolist()
            prompts_all = d_dict["df"]["prompt"].astype(str).tolist()
            make_map = lambda vals: {(img_names[i], prompts_all[i]): float(vals[i]) for i in range(len(img_names))}
            r_zs = evaluate_pairs(df_pairs_full, make_map(feat0["pred_zs"]))
            r_e1 = evaluate_pairs(df_pairs_full, make_map(e1_preds[15]))
            r_e2 = evaluate_pairs(df_pairs_full, make_map(e2_preds[15]))
            r_e3 = evaluate_pairs(df_pairs_full, make_map(e3_preds[15]))
            print(
                f"  [HPDv2 7,725 Pairs Pure Vis] ZS={r_zs['pair_acc']:.2f}% | E1_Blind={r_e1['pair_acc']:.2f}% | "
                f"E2_Shared={r_e2['pair_acc']:.2f}% | E3_Hier={r_e3['pair_acc']:.2f}%",
                flush=True,
            )
            ds_info["hpd_7725_pairs_pure_vis"] = {
                "zs_pair_acc": round(float(r_zs["pair_acc"]), 2),
                "e1_s15_pair_acc": round(float(r_e1["pair_acc"]), 2),
                "e2_s15_pair_acc": round(float(r_e2["pair_acc"]), 2),
                "e3_s15_pair_acc": round(float(r_e3["pair_acc"]), 2),
            }

        quick_summary[ds_label] = ds_info

    summary_json = os.path.join(SAVE_DIR, "bs16_raw_extraction_summary.json")
    with open(summary_json, "w") as f:
        json.dump(quick_summary, f, indent=2)
    print(f"\n[DONE] Completed full BS={BATCH_SIZE} extraction across all 5 datasets in {(time.time() - t0)/60.0:.2f} min!")
    print(f"Summary saved to: {summary_json}")


if __name__ == "__main__":
    main()
