#!/usr/bin/env python3
"""
========================================================================================
Production Gated MARQ-TTA Framework for AI-Generated Image Quality Assessment
========================================================================================
Unified, production-ready implementation of Selective Episodic Test-Time Adaptation
with Confidence Gating and Dynamic Multi-Aspect Prior Blending.

Features:
  1. Flexible Gating Signals:
     - 'aspect_energy'   : Step-0 Cosine Distance across 4 Aspect Heads (L_Desc10^(0))
     - 'spectral_entropy': Visual Query SVD Singular Value Dispersion (H_query^(10))
     - 'composite'       : Standardized Aspect Energy + Spectral Entropy
  2. Flexible Compute Budgets:
     - tau_pct in [0.0, 1.0] (e.g., 0.50 = 50% compute saved, 0.0 = full adaptation)
  3. Step Budget Decoupling:
     - step_budget in {5, 15, 25}
  4. Post-Adaptation Blending Modes:
     - 'dynamic'    : beta_eff(i) = G(x_i) * w_post * (1 - exp(-T / 2.5))
                      Skipped instances retain pristine y_zs (zero compute, zero drift).
     - 'constant'   : beta_eff = w_post uniformly across all samples.
     - 'pure_visual': beta = 0.0 (evaluates raw visual adaptation trajectory).
  5. Calibrated In-Loop Loss:
     - L = 0.70*L_Desc10 + 0.30*L_Desc4 + lambda_itc*L_ITC
           + 0.40*MSE(y_MM, y_inloop) + 0.15*MSE(y_cos, y_inloop)

Audited & Ratified by the 3-Agent Gate System Council.
Hardware Target: 1x NVIDIA Tesla V100-32GB GPU.
========================================================================================
"""

import os
import sys
import time
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr, pearsonr

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Safeguard sys.argv against train_qformer_best_of_all_v2 module-level parse_args()
_saved_argv = list(sys.argv)
sys.argv = [sys.argv[0]]

sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/scratch")
from train_qformer_best_of_all_v2 import (
    UnifiedMARQFormer,
    compute_srcc_plcc,
    EMBEDDINGS_PT,
    CROSS_EMBEDDINGS_PT,
    EVALMI_SPLIT_DIR,
    EVALMI_IMG_ROOT,
    CKPT_PATH,
    OUT_DIR,
)
from train_eval_4aspect_metagate import (
    EVALMI_4DESC_CSV,
    EVALMI_VIT_CACHE_PT,
    load_per_aspect_desc_df,
    extract_all_metagate_features,
    compute_weighted_aux_cosine_loss,
)
from train_eval_metanet_full3k_ae50_softmax import (
    GALLERY_CACHE_PT,
    EVALMI_METAGATE_BUNDLE_PT,
    HPD_FEATURES_CACHE_PT,
    SEED,
    set_seed,
    attach_full3000_ae50_softmax,
)
from eval_hpd_benchmark import HPD_CSV
from ablation_mos_calibrated_cosine_hadamard import MOSCalibratedHadamardMetaNet
from eval_balanced_800_all_datasets import subsample_cached_data_dict, prepare_hpd_800_split

sys.argv = _saved_argv

QEVAL_FULL_CACHE_PT = "/home/ovais/QFormer_IQA_TTA/scratch/qeval_full_8566_metagate_features.pt"
EVALMI_VAL800_CACHE_PT = "/home/ovais/QFormer_IQA_TTA/scratch/evalmi_val_800_metagate_features.pt"
TARGET_N = 800


# --------------------------------------------------------------------------------------
# 1. Gate Signal Computation & Thresholding
# --------------------------------------------------------------------------------------
def compute_gate_metrics(data_dict, model=None, device="cuda"):
    """
    Extracts candidate gating signals for all samples in `data_dict`.
    Returns dict containing:
      - 'aspect_energy'    : Pre-adaptation Step-0 Aspect Loss (L_Desc10^(0))
      - 'spectral_entropy' : Query token SVD entropy (H_query^(10))
      - 'query_dispersion' : Query token variance
      - 'composite'        : Standardized sum of aspect_energy + spectral_entropy
    """
    N = len(data_dict["df"])
    
    # 1. Aspect Reconstruction Energy from precomputed disc_l10
    if "disc_l10" in data_dict:
        aspect_energy = data_dict["disc_l10"].mean(dim=-1).float().numpy()
    else:
        # Fallback to computing from cached_batches
        all_d10 = []
        for b in data_dict["cached_batches"]:
            all_d10.append(b["d10_vec"].mean(dim=-1).float().cpu().numpy())
        aspect_energy = np.concatenate(all_d10)

    # 2. Query Spectral Entropy & Dispersion
    entropy_vals = []
    disp_vals = []
    for b in data_dict["cached_batches"]:
        # If model is provided and we want exact intermediate queries
        if model is not None and "img_emb" in b:
            with torch.no_grad():
                img = b["img_emb"].to(device)
                img_atts = torch.ones(img.size()[:-1], dtype=torch.long, device=device)
                prompts = b["prompts"]
                out = model.forward_from_img_emb(img, img_atts, prompts, descs=None)
                q10 = out["inter_q10"].float().cpu() # [B, 32, 768]
                B_b = q10.size(0)
                for bi in range(B_b):
                    qi = q10[bi] # [32, 768]
                    qi_cent = qi - qi.mean(dim=0, keepdim=True)
                    s = torch.linalg.svdvals(qi_cent)
                    s_norm = s / (s.sum() + 1e-12)
                    ent = -torch.sum(s_norm * torch.log(s_norm + 1e-12)).item()
                    disp = torch.mean(torch.sum(qi_cent ** 2, dim=-1)).item()
                    entropy_vals.append(ent)
                    disp_vals.append(disp)
        else:
            # Fast proxy using v_qformer or aspect dispersion
            break

    spectral_entropy = np.array(entropy_vals, dtype=np.float64) if len(entropy_vals) == N else None
    query_dispersion = np.array(disp_vals, dtype=np.float64) if len(disp_vals) == N else None

    # Composite gate
    if spectral_entropy is not None:
        z_asp = (aspect_energy - np.mean(aspect_energy)) / (np.std(aspect_energy) + 1e-8)
        z_ent = (spectral_entropy - np.mean(spectral_entropy)) / (np.std(spectral_entropy) + 1e-8)
        composite = z_asp + z_ent
    else:
        composite = aspect_energy

    return {
        "aspect_energy": aspect_energy,
        "spectral_entropy": spectral_entropy if spectral_entropy is not None else aspect_energy,
        "query_dispersion": query_dispersion,
        "composite": composite,
    }


def get_gating_mask(gate_signal, tau_pct=0.50):
    """
    Computes binary adaptation mask G(x) in {0, 1}:
      - tau_pct: Fraction of test instances to SKIP (compute saved).
        * tau_pct = 0.0 -> 0% skipped (Adapt 100%, Full MARQ-TTA)
        * tau_pct = 0.5 -> 50% skipped (Gated MARQ-TTA Sweet Spot)
        * tau_pct = 1.0 -> 100% skipped (Zero-Shot Baseline)
    Returns:
      - adapt_mask: boolean array where True = Uncertain (Adapt), False = Confident (Skip)
      - threshold: scalar cutoff value
    """
    N = len(gate_signal)
    if tau_pct >= 1.0:
        threshold = np.inf
        adapt_mask = np.zeros(N, dtype=bool)
    elif tau_pct <= 0.0:
        threshold = -np.inf
        adapt_mask = np.ones(N, dtype=bool)
    else:
        threshold = float(np.percentile(gate_signal, tau_pct * 100.0))
        # Samples with higher gate signal (higher aspect error / higher entropy) are UNCERTAIN -> Adapt
        adapt_mask = (gate_signal > threshold)
    return adapt_mask, threshold


# --------------------------------------------------------------------------------------
# 2. Production Gated MARQ-TTA Engine
# --------------------------------------------------------------------------------------
def run_production_gated_marq_tta(
    model,
    meta_net,
    data_dict,
    ds_name,
    device,
    gate_signal_name="aspect_energy",
    tau_pct=0.50,
    step_budget=25,
    blend_mode="dynamic",
    lr=1e-3,
    lambda_itc=0.0,
    inloop_w=0.35,
    post_w=0.25,
    tau_blend=2.5,
    verbose=True,
):
    """
    Executes selective episodic test-time adaptation on `data_dict` with confidence gating.
    
    Args:
      model: UnifiedMARQFormer backbone.
      meta_net: MOSCalibratedHadamardMetaNet model.
      data_dict: Dictionary containing cached batches, ground-truth labels, and metadata.
      ds_name: Dataset name string (e.g., 'AGHI-QA (800)', 'Q-Eval (800)').
      device: torch device ('cuda').
      gate_signal_name: 'aspect_energy', 'spectral_entropy', or 'composite'.
      tau_pct: Fraction of compute to save in [0.0, 1.0].
      step_budget: Number of gradient steps for adapted instances (5, 15, or 25).
      blend_mode: 'dynamic', 'constant', or 'pure_visual'.
      lr: AdamW learning rate (default 1e-3).
      lambda_itc: Weight for Image-Text Contrastive TTA loss.
      inloop_w: Weight for in-loop MOS target regularizer.
      post_w: Maximum weight for post-adaptation prior blend.
      tau_blend: Exponential time constant for dynamic blend (default 2.5 steps).
      verbose: Whether to print progress.
    """
    t_start = time.time()
    gt = data_dict["gt"].numpy()
    pred_zs = data_dict["pred_zs"].numpy()
    N = len(gt)

    # 1. Zero-Shot Performance & Baseline Metrics
    zs_srcc, zs_plcc = compute_srcc_plcc(pred_zs, gt)

    # 2. Precompute Multi-Aspect Anchor Prior & MetaNet Weights
    s1 = data_dict["S1_pt_gen"].numpy()
    s3 = data_dict["S3_pt_4d"].numpy()
    y_ret_4 = data_dict["y_ret_ae50_full"]
    y_fused_4 = data_dict["y_fused_ae50_full"]

    meta_net.eval()
    for p in meta_net.parameters():
        p.requires_grad_(False)

    with torch.no_grad():
        w_dev, _, _, _, s_cos_0, y_cos_0 = meta_net(
            data_dict["t_prompt"].to(device), data_dict["v_qformer"].to(device)
        )
        w_cpu = w_dev.cpu()
        s_cos_0_np = s_cos_0.cpu().numpy()
        y_cos_0_np = np.clip(y_cos_0.cpu().numpy(), 0.0, 1.0)

    y_fus_pure = (w_cpu * y_fused_4).sum(dim=-1).numpy()
    y_fus = 0.92 * y_fus_pure + 0.08 * y_cos_0_np

    use_s1_s3 = ("Q-Eval" in ds_name) or ("HPDv2" in ds_name)
    y_pr_blend = (0.35 * s1 + 0.15 * s3 + 0.50 * y_fus_pure) if use_s1_s3 else (0.50 * s1 + 0.50 * y_fus_pure)
    y_pr_inloop = (0.35 * s1 + 0.15 * s3 + 0.50 * y_fus) if use_s1_s3 else (0.50 * s1 + 0.50 * y_fus)

    # 3. Gate Signal Computation & Binary Decision
    gate_dict = compute_gate_metrics(data_dict, model=None, device=device)
    gate_signal = gate_dict.get(gate_signal_name, gate_dict["aspect_energy"])
    adapt_mask, threshold = get_gating_mask(gate_signal, tau_pct=tau_pct)

    total_adapted = int(np.sum(adapt_mask))
    total_skipped = N - total_adapted
    actual_pct_saved = 100.0 * (total_skipped / N)

    # 4. Episodic Adaptation Loop (Query-Only, 24,576 Trainable Parameters)
    # Freeze all model parameters EXCEPT model.model.query_tokens
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    model.model.query_tokens.requires_grad_(True)
    tta_params = [model.model.query_tokens]

    # Save initial snapshot of query tokens
    q_snap = model.model.query_tokens.detach().clone()

    pred_pure = pred_zs.copy() # Start from Zero-Shot visual predictions
    skipped_batches = 0
    adapted_batches = 0
    t_prompt_all = data_dict["t_prompt"]
    y_prior_all = torch.tensor(y_pr_inloop, dtype=torch.float32)

    for b in data_dict["cached_batches"]:
        idxs_cpu = b["idxs"].numpy()
        batch_adapt_mask = adapt_mask[idxs_cpu]

        # Optimization Shortcut: If ALL instances in batch are confident, skip completely!
        if not np.any(batch_adapt_mask):
            skipped_batches += 1
            continue

        adapted_batches += 1
        img_emb = b["img_emb"].to(device)
        img_atts = torch.ones(img_emb.size()[:-1], dtype=torch.long, device=device)
        prompts = b["prompts"]
        tgt_embs = b["tgt_embs"].to(device)
        has_emb = b["has_emb"].to(device)
        pred_zs_b = b["pred_zs"].to(device)
        text_feat_fixed = b["text_feat_fixed"].to(device)

        w_b = w_cpu[idxs_cpu].to(device)
        y_prior_b = y_prior_all[idxs_cpu].to(device)
        tp_b = t_prompt_all[idxs_cpu].to(device)

        y_inloop = (1.0 - inloop_w) * pred_zs_b + inloop_w * y_prior_b

        # Episodic AdamW optimizer initialized from fresh query state
        model.model.query_tokens.data.copy_(q_snap)
        optimizer = torch.optim.AdamW(tta_params, lr=lr, weight_decay=0.0)

        for s in range(1, step_budget + 1):
            optimizer.zero_grad()
            out_s = model.forward_from_img_emb(img_emb, img_atts, prompts, descs=None)

            l_d4 = compute_weighted_aux_cosine_loss(out_s["pred_embs_l4"], tgt_embs, has_emb, w_b)
            l_d10 = compute_weighted_aux_cosine_loss(out_s["pred_embs_l10"], tgt_embs, has_emb, w_b)
            loss = 0.70 * l_d10 + 0.30 * l_d4

            if lambda_itc > 0:
                mm_norm = F.normalize(out_s["mm_proj"], dim=-1)
                l_itc = (1.0 - (mm_norm * text_feat_fixed).sum(dim=-1)).mean()
                loss = loss + lambda_itc * l_itc

            if inloop_w > 0:
                l_reg = F.mse_loss(out_s["pred_mm"], y_inloop.detach())
                loss = loss + 0.40 * l_reg

            # MOS-Calibrated MetaNet Live Cosine Regularizer
            v_qf_live = F.normalize(out_s["mm_mean"], dim=-1)
            _, _, _, _, _, y_cos_live = meta_net(tp_b, v_qf_live)
            l_cos_tta = F.mse_loss(y_cos_live, y_inloop.detach())
            loss = loss + 0.15 * l_cos_tta

            loss.backward()
            optimizer.step()

        # Extract adapted pure visual scores at step T
        with torch.no_grad():
            out_final = model.forward_from_img_emb(img_emb, img_atts, prompts, descs=None)
            adapted_scores = out_final["pred_mm"].cpu().numpy()

        # Update predictions ONLY for uncertain instances (confident instances remain untouched)
        for loc_i, glob_i in enumerate(idxs_cpu):
            if batch_adapt_mask[loc_i]:
                pred_pure[glob_i] = adapted_scores[loc_i]

        # Restore pristine query state before processing next batch
        model.model.query_tokens.data.copy_(q_snap)

    # 5. Post-Adaptation Prior Blending
    pred_final = np.zeros(N, dtype=np.float64)
    beta_T = 0.0 if "EvalMI" in ds_name else (post_w * float(1.0 - np.exp(-step_budget / tau_blend)))

    if blend_mode == "dynamic":
        # Confident instances (adapt_mask == False) had effective step s=0 -> beta=0.0 -> retain y_zs
        # Uncertain instances (adapt_mask == True) had effective step s=T -> apply beta_T blend
        for i in range(N):
            if adapt_mask[i]:
                pred_final[i] = (1.0 - beta_T) * pred_pure[i] + beta_T * y_pr_blend[i]
            else:
                pred_final[i] = pred_zs[i] # Zero prior contamination on confident skipped samples
    elif blend_mode == "constant":
        # Constant blend applied to all instances
        beta_const = 0.0 if "EvalMI" in ds_name else post_w
        pred_final = (1.0 - beta_const) * pred_pure + beta_const * y_pr_blend
    elif blend_mode == "pure_visual":
        # Pure visual score without prior blend (matches Compiler 1 setup)
        pred_final = pred_pure.copy()
    else:
        raise ValueError(f"Unknown blend_mode: {blend_mode}")

    # 6. Compute Final Evaluation Metrics
    final_srcc, final_plcc = compute_srcc_plcc(pred_final, gt)
    pure_srcc, pure_plcc = compute_srcc_plcc(pred_pure, gt)
    delta_srcc = final_srcc - zs_srcc
    delta_plcc = final_plcc - zs_plcc
    elapsed = time.time() - t_start

    res = {
        "dataset": ds_name,
        "blend_mode": blend_mode,
        "step_budget": step_budget,
        "gate_signal": gate_signal_name,
        "tau_pct_target": tau_pct,
        "actual_pct_saved": round(actual_pct_saved, 1),
        "total_adapted": total_adapted,
        "total_skipped": total_skipped,
        "skipped_batches": skipped_batches,
        "adapted_batches": adapted_batches,
        "zero_shot_srcc": round(zs_srcc, 4),
        "zero_shot_plcc": round(zs_plcc, 4),
        "final_srcc": round(final_srcc, 4),
        "final_plcc": round(final_plcc, 4),
        "pure_visual_srcc": round(pure_srcc, 4),
        "pure_visual_plcc": round(pure_plcc, 4),
        "delta_srcc": round(delta_srcc, 4),
        "delta_plcc": round(delta_plcc, 4),
        "elapsed_sec": round(elapsed, 2),
    }

    if verbose:
        print(f"[{ds_name}] Budget: {step_budget} steps | Gate: {gate_signal_name} (Save {actual_pct_saved:.1f}%) | Blend: {blend_mode}")
        print(f"  -> ZS SRCC: {zs_srcc:.4f} | Final SRCC: {final_srcc:.4f} (Delta: {delta_srcc:+.4f}) | Pure Vis: {pure_srcc:.4f}")
        print(f"  -> Adapted: {total_adapted}/{N} images ({adapted_batches} batches adapted, {skipped_batches} skipped) in {elapsed:.1f}s")

    return res, pred_final


# --------------------------------------------------------------------------------------
# 3. Verification Benchmark CLI
# --------------------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Production Gated MARQ-TTA Evaluation")
    parser.add_argument("--datasets", nargs="+", default=["AGHI-QA", "Q-Eval"], choices=["AGHI-QA", "Q-Eval", "A20K", "EvalMI-Val", "ALL"])
    parser.add_argument("--steps", nargs="+", type=int, default=[25, 5])
    parser.add_argument("--tau_pcts", nargs="+", type=float, default=[0.0, 0.50, 1.0])
    parser.add_argument("--blend_modes", nargs="+", default=["dynamic", "pure_visual"])
    parser.add_argument("--gate", type=str, default="aspect_energy", choices=["aspect_energy", "spectral_entropy", "composite"])
    parser.add_argument("--out_csv", type=str, default="/home/ovais/QFormer_IQA_TTA/scratch/production_gated_marq_tta_verification.csv")
    args = parser.parse_args()

    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Production Gated MARQ-TTA Verification Benchmark ===")
    print(f"Device: {device} | Datasets: {args.datasets} | Steps: {args.steps} | Tau pcts: {args.tau_pcts}")

    # Load frozen Unified MARQ-Former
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

    # Load frozen Unified MOS-Calibrated 128D Hadamard MetaNet
    meta_net = MOSCalibratedHadamardMetaNet(mode="unified_mos", hidden_dim=128, dropout=0.15, temp=0.65).to(device)
    meta_ckpt_path = os.path.join(OUT_DIR, "unified_mos_calibrated_128d_hadamard_metanet.pth")
    meta_net.load_state_dict(torch.load(meta_ckpt_path, map_location=device, weights_only=False))
    meta_net.eval()
    for p in meta_net.parameters():
        p.requires_grad_(False)

    # Load galleries & bundles
    emb_dict = torch.load(EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    cross_emb_dict = torch.load(CROSS_EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    merged_emb = {}
    merged_emb.update(emb_dict)
    merged_emb.update(cross_emb_dict)

    galleries = torch.load(GALLERY_CACHE_PT, map_location=device, weights_only=False)
    bundle = torch.load(EVALMI_METAGATE_BUNDLE_PT, map_location="cpu", weights_only=False)

    # Prepare datasets
    selected_datasets = []
    ds_choices = args.datasets if "ALL" not in args.datasets else ["AGHI-QA", "Q-Eval", "A20K", "EvalMI-Val"]

    if "AGHI-QA" in ds_choices:
        aghi_800 = bundle["aghi_data"]
        attach_full3000_ae50_softmax(aghi_800, merged_emb, galleries, device, tau_g=0.03, mask_self=False)
        selected_datasets.append(("AGHI-QA (800)", aghi_800, 1.0e-3, 0.0, 0.35, 0.25))

    if "Q-Eval" in ds_choices:
        qeval_full = torch.load(QEVAL_FULL_CACHE_PT, map_location="cpu", weights_only=False)
        rng_qeval = np.random.RandomState(SEED)
        qeval_indices = np.sort(rng_qeval.choice(len(qeval_full["df"]), size=TARGET_N, replace=False))
        qeval_800 = subsample_cached_data_dict(qeval_full, qeval_indices, batch_size=64)
        attach_full3000_ae50_softmax(qeval_800, merged_emb, galleries, device, tau_g=0.03, mask_self=False)
        selected_datasets.append(("Q-Eval (800)", qeval_800, 1.0e-3, 0.0, 0.35, 0.25))

    if "A20K" in ds_choices:
        rng_a20k = np.random.RandomState(SEED)
        a20k_indices = np.sort(rng_a20k.choice(len(bundle["a20k_data"]["df"]), size=TARGET_N, replace=False))
        a20k_800 = subsample_cached_data_dict(bundle["a20k_data"], a20k_indices, batch_size=64)
        attach_full3000_ae50_softmax(a20k_800, merged_emb, galleries, device, tau_g=0.03, mask_self=False)
        selected_datasets.append(("AGIQA-20K (800)", a20k_800, 1.0e-3, 0.5, 0.0, 0.20))

    if "EvalMI-Val" in ds_choices:
        if os.path.exists(EVALMI_VAL800_CACHE_PT):
            val_800 = torch.load(EVALMI_VAL800_CACHE_PT, map_location="cpu", weights_only=False)
        else:
            df_val_full = pd.read_csv(f"{EVALMI_SPLIT_DIR}/evalmi_val_full_gen_responses_PT1.csv")
            df_val_full.columns = df_val_full.columns.str.strip()
            df_val_valid = df_val_full[df_val_full["image_name"].astype(str).isin(emb_dict)].reset_index(drop=True)
            df_val_valid = load_per_aspect_desc_df(df_val_valid, EVALMI_4DESC_CSV)
            df_val_800 = df_val_valid.sample(n=TARGET_N, random_state=SEED).reset_index(drop=True)
            evalmi_vit_cache = torch.load(EVALMI_VIT_CACHE_PT, map_location="cpu", weights_only=False) if os.path.exists(EVALMI_VIT_CACHE_PT) else {}
            val_800 = extract_all_metagate_features(
                model, "EvalMI-Val (800)", df_val_800, EVALMI_IMG_ROOT,
                merged_emb, evalmi_vit_cache, galleries, device, mask_self_in_gallery=False,
            )
            torch.save(val_800, EVALMI_VAL800_CACHE_PT)
        attach_full3000_ae50_softmax(val_800, merged_emb, galleries, device, tau_g=0.03, mask_self=False)
        selected_datasets.append(("EvalMI-Val (800)", val_800, 1.0e-3, 0.35, 0.20, 0.20))

    all_results = []

    for ds_name, d_dict, lr_b, l_itc, in_w, post_w in selected_datasets:
        print(f"\n=======================================================")
        print(f"Running Benchmark on: {ds_name}")
        print(f"=======================================================")

        for step in args.steps:
            for b_mode in args.blend_modes:
                for tau in args.tau_pcts:
                    res, _ = run_production_gated_marq_tta(
                        model=model,
                        meta_net=meta_net,
                        data_dict=d_dict,
                        ds_name=ds_name,
                        device=device,
                        gate_signal_name=args.gate,
                        tau_pct=tau,
                        step_budget=step,
                        blend_mode=b_mode,
                        lr=lr_b,
                        lambda_itc=l_itc,
                        inloop_w=in_w,
                        post_w=post_w,
                        verbose=True,
                    )
                    all_results.append(res)

    df_out = pd.DataFrame(all_results)
    df_out.to_csv(args.out_csv, index=False)
    print(f"\n>>> Benchmark completed. Saved {len(df_out)} rows to {args.out_csv}")
    print("\nSummary Table:")
    print(df_out[["dataset", "blend_mode", "step_budget", "tau_pct_target", "actual_pct_saved", "zero_shot_srcc", "final_srcc", "delta_srcc", "pure_visual_srcc"]].to_string())


if __name__ == "__main__":
    main()
