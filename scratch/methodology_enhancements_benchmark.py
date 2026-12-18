#!/usr/bin/env python3
"""
========================================================================================
Comprehensive Methodology Enhancements Benchmark for MARQ-TTA
========================================================================================
Implements and evaluates three methodological innovations to maximize multi-dataset
NR-IQA correlation (Macro-Average SRCC and PLCC) beyond blind 100% adaptation:

  1. Negative Adaptation Filtering via Absolute Confidence Cutoffs:
     - Sweeps absolute thresholds tau_abs in [0.01, 0.40] on Step-0 Aspect Loss L_Desc10^(0)
     - Adapts only when L_Desc10^(0) > tau_abs; preserves pristine y_zs when L_Desc10^(0) <= tau_abs.
     - Evaluates whether suppressing adaptation on high-confidence samples beats 100% Full TTA.

  2. Continuous Confidence-Modulated Prior Fusion:
     - Replaces uniform static prior weight beta = 0.25 with instance-adaptive blending:
         beta(x_i) = beta_max * Sigmoid( (L_Desc10^(0)(x_i) - mu) / sigma )
         beta(x_i) = LinearClipped( L_Desc10^(0)(x_i) )
     - Compares against static baseline and zero-shot across all datasets.

  3. Multi-Aspect Discordance Steering in In-Loop Adaptation:
     - Dynamically steers query gradients toward discordant aspect heads:
         w_k(x_i) = exp( L_k(x_i) / tau_asp ) / sum_j exp( L_j(x_i) / tau_asp )
     - Tests whether focused aspect steering outperforms uniform 1:1:1:1 loss.

Datasets:
  - EvalMI-Val (800)
  - AGHI-QA (800)
  - AGIQA-20K (800)
  - Q-Eval (800)

Saves detailed per-sample predictions and sweep tables to:
  /home/ovais/QFormer_IQA_TTA/scratch/methodology_results/
========================================================================================
"""

import os
import sys
import time
import json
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

# Safeguard sys.argv against module-level parse_args() in dependencies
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
    SEED,
    set_seed,
    attach_full3000_ae50_softmax,
)
from ablation_mos_calibrated_cosine_hadamard import MOSCalibratedHadamardMetaNet
from eval_balanced_800_all_datasets import subsample_cached_data_dict

sys.argv = _saved_argv

QEVAL_FULL_CACHE_PT = "/home/ovais/QFormer_IQA_TTA/scratch/qeval_full_8566_metagate_features.pt"
EVALMI_VAL800_CACHE_PT = "/home/ovais/QFormer_IQA_TTA/scratch/evalmi_val_800_metagate_features.pt"
TARGET_N = 800
RES_DIR = "/home/ovais/QFormer_IQA_TTA/scratch/methodology_results"
os.makedirs(RES_DIR, exist_ok=True)


def extract_per_sample_tta_data(model, meta_net, data_dict, ds_name, device, step_budget=25, lr=1e-3, lambda_itc=0.0, inloop_w=0.35, post_w=0.25, steer_aspects=False, tau_asp=0.10):
    """
    Runs episodic Query-Only TTA (step_budget=25) and returns a complete dictionary of
    per-sample arrays:
      - 'gt'             : Ground-truth MOS [N]
      - 'pred_zs'        : Pristine Zero-Shot visual score [N]
      - 'pred_vis25'     : Adapted pure visual score at Step 25 [N]
      - 'y_pr_blend'     : Multi-aspect prototype gallery anchor prior [N]
      - 'disc_l10'       : Precomputed Step-0 aspect cosine distances [N, 4]
      - 'aspect_energy'  : Mean Step-0 aspect loss across the 4 heads [N]
      - 'post_w'         : Max prior weight for this dataset
    """
    gt = data_dict["gt"].numpy()
    pred_zs = data_dict["pred_zs"].numpy()
    N = len(gt)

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

    # Precomputed Step-0 aspect distances
    disc_l10 = data_dict["disc_l10"].float().numpy() # [N, 4]
    aspect_energy = disc_l10.mean(axis=-1)          # [N]

    # Setup Query-Only adaptation
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    model.model.query_tokens.requires_grad_(True)
    tta_params = [model.model.query_tokens]
    q_snap = model.model.query_tokens.detach().clone()

    pred_vis25 = np.zeros(N, dtype=np.float64)
    t_prompt_all = data_dict["t_prompt"]
    y_prior_all = torch.tensor(y_pr_inloop, dtype=torch.float32)

    for b in data_dict["cached_batches"]:
        idxs_cpu = b["idxs"].numpy()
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

        # Aspect steering weights if enabled
        if steer_aspects:
            d10_b = b["d10_vec"].to(device) # [B, 4]
            # Softmax over aspect errors to steer adaptation toward failing aspects
            w_asp_steer = F.softmax(d10_b / tau_asp, dim=-1) # [B, 4]
        else:
            w_asp_steer = w_b

        model.model.query_tokens.data.copy_(q_snap)
        optimizer = torch.optim.AdamW(tta_params, lr=lr, weight_decay=0.0)

        for s in range(1, step_budget + 1):
            optimizer.zero_grad()
            out_s = model.forward_from_img_emb(img_emb, img_atts, prompts, descs=None)

            if steer_aspects:
                l_d4 = compute_weighted_aux_cosine_loss(out_s["pred_embs_l4"], tgt_embs, has_emb, w_asp_steer)
                l_d10 = compute_weighted_aux_cosine_loss(out_s["pred_embs_l10"], tgt_embs, has_emb, w_asp_steer)
            else:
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

            v_qf_live = F.normalize(out_s["mm_mean"], dim=-1)
            _, _, _, _, _, y_cos_live = meta_net(tp_b, v_qf_live)
            l_cos_tta = F.mse_loss(y_cos_live, y_inloop.detach())
            loss = loss + 0.15 * l_cos_tta

            loss.backward()
            optimizer.step()

        with torch.no_grad():
            out_final = model.forward_from_img_emb(img_emb, img_atts, prompts, descs=None)
            pred_vis25[idxs_cpu] = out_final["pred_mm"].cpu().numpy()

        model.model.query_tokens.data.copy_(q_snap)

    return {
        "dataset": ds_name,
        "gt": gt,
        "pred_zs": pred_zs,
        "pred_vis25": pred_vis25,
        "y_pr_blend": y_pr_blend,
        "disc_l10": disc_l10,
        "aspect_energy": aspect_energy,
        "post_w": post_w,
    }


def main():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Starting MARQ-TTA Methodology Enhancements Benchmark ===")
    print(f"Device: {device}")

    # Load frozen backbone and MetaNet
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

    meta_net = MOSCalibratedHadamardMetaNet(mode="unified_mos", hidden_dim=128, dropout=0.15, temp=0.65).to(device)
    meta_ckpt_path = os.path.join(OUT_DIR, "unified_mos_calibrated_128d_hadamard_metanet.pth")
    meta_net.load_state_dict(torch.load(meta_ckpt_path, map_location=device, weights_only=False))
    meta_net.eval()
    for p in meta_net.parameters():
        p.requires_grad_(False)

    emb_dict = torch.load(EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    cross_emb_dict = torch.load(CROSS_EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    merged_emb = {}
    merged_emb.update(emb_dict)
    merged_emb.update(cross_emb_dict)

    galleries = torch.load(GALLERY_CACHE_PT, map_location=device, weights_only=False)
    bundle = torch.load(EVALMI_METAGATE_BUNDLE_PT, map_location="cpu", weights_only=False)

    # Prepare the 4 balanced benchmark datasets
    datasets_to_process = []

    # 1. EvalMI-Val (800)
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
        torch.save(evalmi_vit_cache, EVALMI_VIT_CACHE_PT)
        torch.save(val_800, EVALMI_VAL800_CACHE_PT)
    attach_full3000_ae50_softmax(val_800, merged_emb, galleries, device, tau_g=0.03, mask_self=False)
    datasets_to_process.append(("EvalMI-Val (800)", val_800, 1.0e-3, 0.35, 0.20, 0.20))

    # 2. AGHI-QA (800)
    aghi_800 = bundle["aghi_data"]
    attach_full3000_ae50_softmax(aghi_800, merged_emb, galleries, device, tau_g=0.03, mask_self=False)
    datasets_to_process.append(("AGHI-QA (800)", aghi_800, 1.0e-3, 0.0, 0.35, 0.25))

    # 3. AGIQA-20K (800)
    rng_a20k = np.random.RandomState(SEED)
    a20k_indices = np.sort(rng_a20k.choice(len(bundle["a20k_data"]["df"]), size=TARGET_N, replace=False))
    a20k_800 = subsample_cached_data_dict(bundle["a20k_data"], a20k_indices, batch_size=64)
    attach_full3000_ae50_softmax(a20k_800, merged_emb, galleries, device, tau_g=0.03, mask_self=False)
    datasets_to_process.append(("AGIQA-20K (800)", a20k_800, 1.0e-3, 0.5, 0.0, 0.20))

    # 4. Q-Eval (800)
    qeval_full = torch.load(QEVAL_FULL_CACHE_PT, map_location="cpu", weights_only=False)
    rng_qeval = np.random.RandomState(SEED)
    qeval_indices = np.sort(rng_qeval.choice(len(qeval_full["df"]), size=TARGET_N, replace=False))
    qeval_800 = subsample_cached_data_dict(qeval_full, qeval_indices, batch_size=64)
    attach_full3000_ae50_softmax(qeval_800, merged_emb, galleries, device, tau_g=0.03, mask_self=False)
    datasets_to_process.append(("Q-Eval (800)", qeval_800, 1.0e-3, 0.0, 0.35, 0.25))

    cached_data = {}
    print("\n[Phase 1] Extracting Base Step-25 Adapted Representations across 4 Benchmarks...")
    for ds_name, d_dict, lr_b, l_itc, in_w, post_w in datasets_to_process:
        cache_file = os.path.join(RES_DIR, f"{ds_name.replace(' ', '_').replace('(', '').replace(')', '')}_sample_data.npz")
        if os.path.exists(cache_file):
            print(f"  -> Loading cached per-sample data for {ds_name} from {cache_file} ...")
            npz = np.load(cache_file)
            data_sample = {k: npz[k] for k in npz.files}
            data_sample["dataset"] = ds_name
            data_sample["post_w"] = post_w
        else:
            print(f"  -> Running Query-Only Step 25 TTA on {ds_name} ...")
            t_d0 = time.time()
            data_sample = extract_per_sample_tta_data(
                model=model,
                meta_net=meta_net,
                data_dict=d_dict,
                ds_name=ds_name,
                device=device,
                step_budget=25,
                lr=lr_b,
                lambda_itc=l_itc,
                inloop_w=in_w,
                post_w=post_w,
                steer_aspects=False,
            )
            print(f"     Done in {time.time() - t_d0:.1f}s. Saving to cache ...")
            np.savez(
                cache_file,
                gt=data_sample["gt"],
                pred_zs=data_sample["pred_zs"],
                pred_vis25=data_sample["pred_vis25"],
                y_pr_blend=data_sample["y_pr_blend"],
                disc_l10=data_sample["disc_l10"],
                aspect_energy=data_sample["aspect_energy"],
            )
        cached_data[ds_name] = data_sample

    # Also extract Aspect-Steered TTA for comparison on AGHI-QA and Q-Eval
    steered_data = {}
    print("\n[Phase 1B] Running Aspect-Steered TTA (Dynamic Error-Weighted Loss) on AGHI-QA & Q-Eval...")
    for ds_name, d_dict, lr_b, l_itc, in_w, post_w in datasets_to_process:
        if "AGHI" in ds_name or "Q-Eval" in ds_name:
            cache_file = os.path.join(RES_DIR, f"{ds_name.replace(' ', '_').replace('(', '').replace(')', '')}_steered_data.npz")
            if os.path.exists(cache_file):
                print(f"  -> Loading cached steered data for {ds_name} ...")
                npz = np.load(cache_file)
                st_sample = {k: npz[k] for k in npz.files}
                st_sample["dataset"] = ds_name
                st_sample["post_w"] = post_w
            else:
                print(f"  -> Running Aspect-Steered TTA (tau_asp=0.10) on {ds_name} ...")
                t_st0 = time.time()
                st_sample = extract_per_sample_tta_data(
                    model=model,
                    meta_net=meta_net,
                    data_dict=d_dict,
                    ds_name=ds_name,
                    device=device,
                    step_budget=25,
                    lr=lr_b,
                    lambda_itc=l_itc,
                    inloop_w=in_w,
                    post_w=post_w,
                    steer_aspects=True,
                    tau_asp=0.10,
                )
                print(f"     Steered TTA completed in {time.time() - t_st0:.1f}s.")
                np.savez(
                    cache_file,
                    gt=st_sample["gt"],
                    pred_zs=st_sample["pred_zs"],
                    pred_vis25=st_sample["pred_vis25"],
                    y_pr_blend=st_sample["y_pr_blend"],
                    disc_l10=st_sample["disc_l10"],
                    aspect_energy=st_sample["aspect_energy"],
                )
            steered_data[ds_name] = st_sample

    # Compute baseline reference scores
    ds_order = ["EvalMI-Val (800)", "AGHI-QA (800)", "AGIQA-20K (800)", "Q-Eval (800)"]
    print("\n" + "="*80)
    print("BASELINE GROUND TRUTH BENCHMARK REFERENCE")
    print("="*80)
    baseline_stats = {}
    for ds in ds_order:
        d = cached_data[ds]
        gt = d["gt"]
        zs = d["pred_zs"]
        vis25 = d["pred_vis25"]
        pr = d["y_pr_blend"]
        pw = d["post_w"]
        beta25 = 0.0 if "EvalMI" in ds else (pw * float(1.0 - np.exp(-25.0 / 2.5)))
        blended = (1.0 - beta25) * vis25 + beta25 * pr

        zs_s, zs_p = compute_srcc_plcc(zs, gt)
        full_s, full_p = compute_srcc_plcc(blended, gt)
        pure_s, pure_p = compute_srcc_plcc(vis25, gt)

        baseline_stats[ds] = {
            "zs_srcc": zs_s, "zs_plcc": zs_p,
            "full_srcc": full_s, "full_plcc": full_p,
            "pure_srcc": pure_s, "pure_plcc": pure_p,
            "beta25": beta25,
        }
        print(f"{ds:16s}: ZS SRCC={zs_s:.4f} | Full TTA SRCC={full_s:.4f} (+{full_s - zs_s:+.4f}) | Pure Vis={pure_s:.4f}")

    macro_zs = np.mean([baseline_stats[ds]["zs_srcc"] for ds in ds_order])
    macro_full = np.mean([baseline_stats[ds]["full_srcc"] for ds in ds_order])
    print(f"\nMACRO-AVERAGE SRCC: Zero-Shot = {macro_zs:.4f} | Full 100% TTA = {macro_full:.4f} (Delta = +{macro_full - macro_zs:+.4f})")

    # ==================================================================================
    # EXPERIMENT 1: ABSOLUTE CONFIDENCE CUTOFF SWEEP (Negative Adaptation Suppression)
    # ==================================================================================
    print("\n" + "="*80)
    print("EXPERIMENT 1: ABSOLUTE CONFIDENCE CUTOFF SWEEP (tau_abs in [0.01, 0.40])")
    print("="*80)

    tau_grid = np.linspace(0.01, 0.40, 79)
    cutoff_rows = []

    for tau in tau_grid:
        per_ds_res = {}
        for ds in ds_order:
            d = cached_data[ds]
            gt = d["gt"]
            zs = d["pred_zs"]
            vis25 = d["pred_vis25"]
            pr = d["y_pr_blend"]
            asp = d["aspect_energy"]
            beta25 = baseline_stats[ds]["beta25"]
            blended25 = (1.0 - beta25) * vis25 + beta25 * pr

            # If aspect discordance > tau -> ADAPT; else keep Zero-Shot
            adapt_mask = (asp > tau)
            y_final = np.where(adapt_mask, blended25, zs)

            s_val, p_val = compute_srcc_plcc(y_final, gt)
            pct_adapted = 100.0 * np.mean(adapt_mask)
            per_ds_res[ds] = (s_val, p_val, pct_adapted)

        macro_srcc = np.mean([per_ds_res[ds][0] for ds in ds_order])
        macro_plcc = np.mean([per_ds_res[ds][1] for ds in ds_order])
        macro_adapted = np.mean([per_ds_res[ds][2] for ds in ds_order])

        row = {
            "tau_abs": round(float(tau), 4),
            "macro_srcc": round(float(macro_srcc), 4),
            "macro_plcc": round(float(macro_plcc), 4),
            "macro_pct_adapted": round(float(macro_adapted), 1),
            "macro_pct_saved": round(float(100.0 - macro_adapted), 1),
            "delta_macro_vs_zs": round(float(macro_srcc - macro_zs), 4),
            "delta_macro_vs_full": round(float(macro_srcc - macro_full), 4),
        }
        for ds in ds_order:
            row[f"{ds}_srcc"] = round(float(per_ds_res[ds][0]), 4)
            row[f"{ds}_plcc"] = round(float(per_ds_res[ds][1]), 4)
            row[f"{ds}_pct_adapted"] = round(float(per_ds_res[ds][2]), 1)
        cutoff_rows.append(row)

    df_cutoff = pd.DataFrame(cutoff_rows)
    df_cutoff.to_csv(os.path.join(RES_DIR, "absolute_cutoff_sweep.csv"), index=False)

    best_idx = df_cutoff["macro_srcc"].idxmax()
    best_row = df_cutoff.loc[best_idx]
    print(f"\n>>> PEAK ABSOLUTE CUTOFF IDENTIFIED: tau* = {best_row['tau_abs']:.4f}")
    print(f"    Macro-Average SRCC : {best_row['macro_srcc']:.4f} (vs Full TTA {macro_full:.4f}, Delta vs Full = {best_row['delta_macro_vs_full']:+.4f})")
    print(f"    Macro-Average PLCC : {best_row['macro_plcc']:.4f}")
    print(f"    Total Images Adapted: {best_row['macro_pct_adapted']:.1f}% ({best_row['macro_pct_saved']:.1f}% compute saved)")
    for ds in ds_order:
        print(f"    - {ds:16s}: SRCC = {best_row[f'{ds}_srcc']:.4f} (Adapted: {best_row[f'{ds}_pct_adapted']:.1f}%)")

    # ==================================================================================
    # EXPERIMENT 2: CONTINUOUS CONFIDENCE-MODULATED PRIOR FUSION
    # ==================================================================================
    print("\n" + "="*80)
    print("EXPERIMENT 2: CONTINUOUS CONFIDENCE-MODULATED PRIOR FUSION")
    print("="*80)

    # Test three families of confidence-modulated prior functions beta(x_i):
    # 1. Sigmoid Confidence: beta(x_i) = beta_max * Sigmoid( (asp - mu_asp) / (scale * sigma_asp) )
    # 2. Linear Clipped: beta(x_i) = clip( beta_min + (beta_max - beta_min) * (asp - p10) / (p90 - p10), beta_min, beta_max )
    # 3. Dual-Zone Cutoff + Sigmoid: if asp <= tau* -> beta = 0.0 (keep y_zs); else beta(x_i)

    fusion_rows = []

    # Baseline Static
    row_static = {"method": "1_Static_Uniform_Blend (beta=0.25)", "tau_cutoff": 0.0}
    for ds in ds_order:
        row_static[f"{ds}_srcc"] = baseline_stats[ds]["full_srcc"]
        row_static[f"{ds}_plcc"] = baseline_stats[ds]["full_plcc"]
    row_static["macro_srcc"] = macro_full
    row_static["macro_plcc"] = np.mean([baseline_stats[ds]["full_plcc"] for ds in ds_order])
    fusion_rows.append(row_static)

    # Sweep Sigmoid modulation parameters
    for scale in [0.5, 1.0, 1.5, 2.0]:
        for beta_max in [0.25, 0.30, 0.35, 0.40]:
            per_ds_res = {}
            for ds in ds_order:
                d = cached_data[ds]
                gt = d["gt"]
                zs = d["pred_zs"]
                vis25 = d["pred_vis25"]
                pr = d["y_pr_blend"]
                asp = d["aspect_energy"]

                if "EvalMI" in ds:
                    # EvalMI source prior uses beta = 0.0
                    y_f = vis25
                else:
                    mu = np.mean(asp)
                    sig = np.std(asp) + 1e-8
                    z = (asp - mu) / (scale * sig)
                    beta_dyn = beta_max / (1.0 + np.exp(-z)) # sigmoid in [0, beta_max]
                    y_f = (1.0 - beta_dyn) * vis25 + beta_dyn * pr

                s_val, p_val = compute_srcc_plcc(y_f, gt)
                per_ds_res[ds] = (s_val, p_val)

            m_srcc = np.mean([per_ds_res[ds][0] for ds in ds_order])
            m_plcc = np.mean([per_ds_res[ds][1] for ds in ds_order])
            r = {
                "method": f"2_Sigmoid_Modulation (beta_max={beta_max}, scale={scale})",
                "tau_cutoff": 0.0,
                "macro_srcc": round(float(m_srcc), 4),
                "macro_plcc": round(float(m_plcc), 4),
            }
            for ds in ds_order:
                r[f"{ds}_srcc"] = round(float(per_ds_res[ds][0]), 4)
                r[f"{ds}_plcc"] = round(float(per_ds_res[ds][1]), 4)
            fusion_rows.append(r)

    # Sweep Dual-Zone: Absolute Cutoff tau* + Sigmoid Modulation
    tau_star = float(best_row["tau_abs"])
    for scale in [1.0, 1.5]:
        for beta_max in [0.25, 0.30, 0.35]:
            per_ds_res = {}
            for ds in ds_order:
                d = cached_data[ds]
                gt = d["gt"]
                zs = d["pred_zs"]
                vis25 = d["pred_vis25"]
                pr = d["y_pr_blend"]
                asp = d["aspect_energy"]

                mu = np.mean(asp)
                sig = np.std(asp) + 1e-8
                z = (asp - mu) / (scale * sig)
                beta_dyn = beta_max / (1.0 + np.exp(-z))

                adapt_mask = (asp > tau_star)
                blended = (1.0 - beta_dyn) * vis25 + beta_dyn * pr
                y_f = np.where(adapt_mask, blended, zs)

                s_val, p_val = compute_srcc_plcc(y_f, gt)
                per_ds_res[ds] = (s_val, p_val)

            m_srcc = np.mean([per_ds_res[ds][0] for ds in ds_order])
            m_plcc = np.mean([per_ds_res[ds][1] for ds in ds_order])
            r = {
                "method": f"3_DualZone_Cutoff_Plus_Sigmoid (tau={tau_star:.4f}, beta_max={beta_max})",
                "tau_cutoff": tau_star,
                "macro_srcc": round(float(m_srcc), 4),
                "macro_plcc": round(float(m_plcc), 4),
            }
            for ds in ds_order:
                r[f"{ds}_srcc"] = round(float(per_ds_res[ds][0]), 4)
                r[f"{ds}_plcc"] = round(float(per_ds_res[ds][1]), 4)
            fusion_rows.append(r)

    df_fusion = pd.DataFrame(fusion_rows)
    df_fusion.to_csv(os.path.join(RES_DIR, "confidence_fusion_sweep.csv"), index=False)

    best_fusion_idx = df_fusion["macro_srcc"].idxmax()
    best_fusion_row = df_fusion.loc[best_fusion_idx]
    print(f"\n>>> BEST CONFIDENCE-MODULATED FUSION IDENTIFIED:")
    print(f"    Method             : {best_fusion_row['method']}")
    print(f"    Macro-Average SRCC : {best_fusion_row['macro_srcc']:.4f} (vs Static Full TTA {macro_full:.4f}, Gain = +{best_fusion_row['macro_srcc'] - macro_full:+.4f})")
    print(f"    Macro-Average PLCC : {best_fusion_row['macro_plcc']:.4f}")
    for ds in ds_order:
        print(f"    - {ds:16s}: SRCC = {best_fusion_row[f'{ds}_srcc']:.4f}")

    # ==================================================================================
    # EXPERIMENT 3: MULTI-ASPECT DISCORDANCE STEERING (Error-Directed Loss)
    # ==================================================================================
    print("\n" + "="*80)
    print("EXPERIMENT 3: MULTI-ASPECT DISCORDANCE STEERING ON AGHI-QA & Q-EVAL")
    print("="*80)
    steering_rows = []

    for ds in ["AGHI-QA (800)", "Q-Eval (800)"]:
        d_base = cached_data[ds]
        d_st = steered_data[ds]
        gt = d_base["gt"]
        pw = d_base["post_w"]
        beta25 = pw * float(1.0 - np.exp(-25.0 / 2.5))

        # Uniform Loss Blended
        bl_base = (1.0 - beta25) * d_base["pred_vis25"] + beta25 * d_base["y_pr_blend"]
        s_base, p_base = compute_srcc_plcc(bl_base, gt)
        s_base_pure, p_base_pure = compute_srcc_plcc(d_base["pred_vis25"], gt)

        # Steered Loss Blended
        bl_st = (1.0 - beta25) * d_st["pred_vis25"] + beta25 * d_st["y_pr_blend"]
        s_st, p_st = compute_srcc_plcc(bl_st, gt)
        s_st_pure, p_st_pure = compute_srcc_plcc(d_st["pred_vis25"], gt)

        steering_rows.append({
            "dataset": ds,
            "uniform_loss_pure_srcc": round(float(s_base_pure), 4),
            "uniform_loss_blended_srcc": round(float(s_base), 4),
            "steered_loss_pure_srcc": round(float(s_st_pure), 4),
            "steered_loss_blended_srcc": round(float(s_st), 4),
            "delta_steered_pure": round(float(s_st_pure - s_base_pure), 4),
            "delta_steered_blended": round(float(s_st - s_base), 4),
        })
        print(f"[{ds}]")
        print(f"  Uniform Loss : Pure Vis SRCC={s_base_pure:.4f} | Blended SRCC={s_base:.4f}")
        print(f"  Steered Loss : Pure Vis SRCC={s_st_pure:.4f} | Blended SRCC={s_st:.4f} (Delta={s_st - s_base:+.4f})")

    df_steering = pd.DataFrame(steering_rows)
    df_steering.to_csv(os.path.join(RES_DIR, "aspect_steering_comparison.csv"), index=False)

    print("\n" + "="*80)
    print("ALL EXPERIMENTAL SWEEPS COMPLETED SUCCESSFULLY!")
    print(f"Results saved in: {RES_DIR}")
    print("="*80)


if __name__ == "__main__":
    main()
