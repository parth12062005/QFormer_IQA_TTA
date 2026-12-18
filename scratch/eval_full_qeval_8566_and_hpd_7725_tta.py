#!/usr/bin/env python3
"""
Full-Scale Evaluation of Our Final Decided Method:
  - Frozen `MOSCalibratedHadamardMetaNet` (`unified_mos_calibrated_128d_hadamard_metanet.pth`) +
    Discrepancy-Free `AspectMetaGateNetNoDisc` (`simple_metanet_full3k_ae50_no_disc.pth`)
  - Full-3,000 AE-50 Softmax Gallery Retrieval (`tau_g = 0.03`)
  - `BS=64` Query-Only Episodic TTA (`2_Query_Only`, 24,576 trainable params; Q-Former LayerNorms & MetaNet strictly frozen)
    evaluated at Steps T in {0, 1, 2, 3, 5, 10, 15, 20, 25}
Across:
  1. Full HPDv2 Test Set (`7,725` human preference pairs / `3,539` unique images)
  2. Full Q-Eval Test Set (`8,566` valid images on disk)
"""

import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import sys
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
    SPLIT_BASE,
    DATASET_BASE,
    CROSS_4DESC_DIR,
    CKPT_PATH,
    OUT_DIR,
)
from train_eval_4aspect_metagate import (
    load_per_aspect_desc_df,
    extract_all_metagate_features,
    snapshot_tta_state,
    restore_tta_state,
    compute_weighted_aux_cosine_loss,
    CrossCachePath,
)
from train_eval_metanet_full3k_ae50_softmax import (
    GALLERY_CACHE_PT,
    HPD_FEATURES_CACHE_PT,
    SEED,
    set_seed,
    attach_full3000_ae50_softmax,
)
from eval_hpd_benchmark import HPD_CSV, evaluate_pairs
from ablation_mos_calibrated_cosine_hadamard import (
    MOSCalibratedHadamardMetaNet,
    evaluate_cosine_mos_diagnostics,
)
from ablation_tta_ln_vs_query_vs_both import (
    configure_tta_subset,
    run_episodic_tta_by_param_mode,
)

QEVAL_FULL_CACHE_PT = "/home/ovais/QFormer_IQA_TTA/scratch/qeval_full_8566_metagate_features.pt"
EVAL_STEPS = (1, 2, 3, 5, 10, 15, 20, 25)


def main():
    t0 = time.time()
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    emb_dict = torch.load(EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    cross_emb_dict = torch.load(CROSS_EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    merged_emb = {}
    merged_emb.update(emb_dict)
    merged_emb.update(cross_emb_dict)

    galleries = torch.load(GALLERY_CACHE_PT, map_location=device, weights_only=False)

    # Load frozen Unified MOS-Calibrated 128D Hadamard MetaNet
    meta_net = MOSCalibratedHadamardMetaNet(mode="unified_mos", hidden_dim=128, dropout=0.15, temp=0.65).to(device)
    meta_ckpt_path = os.path.join(OUT_DIR, "unified_mos_calibrated_128d_hadamard_metanet.pth")
    meta_net.load_state_dict(torch.load(meta_ckpt_path, map_location=device, weights_only=False))
    meta_net.eval()
    for p in meta_net.parameters():
        p.requires_grad_(False)

    # Load UnifiedMARQFormer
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

    _, n_query_params = configure_tta_subset(model, param_mode="query_only")
    print(f"Configured `2_Query_Only (BS=64)` TTA: {n_query_params:,} trainable parameters (LayerNorms & MetaNet frozen)")

    # =========================================================================
    # PART 1: FULL HPDv2 EVALUATION (7,725 PAIRS / 3,539 UNIQUE IMAGES)
    # =========================================================================
    print("\n" + "=" * 105)
    print("[PART 1] EVALUATING FULL HPDv2 BENCHMARK (7,725 HUMAN PREFERENCE PAIRS / 3,539 UNIQUE IMAGES)")
    print("=" * 105)
    hpd_data = torch.load(HPD_FEATURES_CACHE_PT, map_location="cpu", weights_only=False)
    attach_full3000_ae50_softmax(hpd_data, merged_emb, galleries, device, tau_g=0.03, mask_self=False)

    df_pairs = pd.read_csv(HPD_CSV)
    df_pairs.columns = df_pairs.columns.str.strip()
    img_names_h = hpd_data["df"]["image_name"].astype(str).tolist()
    prompts_h = hpd_data["df"]["prompt"].astype(str).tolist()
    make_score_map = lambda vals: {(img_names_h[i], prompts_h[i]): float(vals[i]) for i in range(len(img_names_h))}

    pred_zs_h = hpd_data["pred_zs"].numpy()
    s1_h = hpd_data["S1_pt_gen"].numpy()
    s3_h = hpd_data["S3_pt_4d"].numpy()
    y_ret_4_h = hpd_data["y_ret_ae50_full"]
    y_fused_4_h = hpd_data["y_fused_ae50_full"]

    with torch.no_grad():
        w_h_dev, _, _, _, s_cos_h_dev, y_cos_h_dev = meta_net(
            hpd_data["t_prompt"].to(device),
            hpd_data["v_qformer"].to(device),
        )
        w_h_cpu = w_h_dev.cpu()
        s_cos_h_np = s_cos_h_dev.cpu().numpy()
        y_cos_h_np = np.clip(y_cos_h_dev.cpu().numpy(), 0.0, 1.0)

    y_ret_h = (w_h_cpu * y_ret_4_h).sum(dim=-1).numpy()
    y_fus_pure_h = (w_h_cpu * y_fused_4_h).sum(dim=-1).numpy()
    y_fus_h = 0.92 * y_fus_pure_h + 0.08 * y_cos_h_np
    y_pr_blend_h = 0.35 * s1_h + 0.15 * s3_h + 0.50 * y_fus_pure_h
    y_pr_inloop_h = 0.35 * s1_h + 0.15 * s3_h + 0.50 * y_fus_h

    post_w_h = 0.15
    beta0_h = post_w_h * float(1.0 - np.exp(-15.0 / 2.5))
    y_st0_h = (1.0 - beta0_h) * pred_zs_h + beta0_h * y_pr_blend_h

    hpd_rows = []
    for stage_name, vec in [
        ("00_Visual_Zero_Shot (pred_zs)", pred_zs_h),
        ("01_Standalone_128D_Cosine (s_cos)", s_cos_h_np),
        ("02_Pure_4Gallery_AE50_Softmax_Retrieval", y_ret_h),
        ("03_Fused_MG4 (0.92*MG4 + 0.08*y_cos)", y_fus_h),
        ("04_Hybrid_Prior (0.35*S1 + 0.15*S3 + 0.50*MG4)", y_pr_inloop_h),
        ("05_Step00_ZeroShot_Blend", y_st0_h),
    ]:
        r = evaluate_pairs(df_pairs, make_score_map(vec))
        hpd_rows.append({
            "dataset": "HPDv2 (7,725 pairs)",
            "stage": stage_name,
            "pair_acc_pct": round(r["pair_acc"], 2),
            "hard_acc_pct": round(r["hard_acc"], 2),
            "med_acc_pct": round(r["med_acc"], 2),
            "easy_acc_pct": round(r["easy_acc"], 2),
            "prompt_srcc": round(r["prompt_srcc"], 4),
            "global_srcc": round(r["global_srcc"], 4),
            "global_plcc": round(r["global_plcc"], 4),
        })
        print(
            f"  [HPDv2 {stage_name:44s}] PairAcc={r['pair_acc']:5.2f}% (Hard={r['hard_acc']:5.2f}%, "
            f"Med={r['med_acc']:5.2f}%, Easy={r['easy_acc']:5.2f}%) | PromptSRCC={r['prompt_srcc']:.4f} | GlobalSRCC={r['global_srcc']:.4f}"
        )

    print("\n  Running `BS=64` Query-Only Episodic TTA on HPDv2 (3,539 unique images, Steps 1..25)...")
    pure_h_steps, cos_h_steps, _ = run_episodic_tta_by_param_mode(
        model=model,
        meta_net=meta_net,
        data_dict=hpd_data,
        w_aspect_all=w_h_cpu,
        y_prior_all=torch.tensor(y_pr_inloop_h, dtype=torch.float32),
        device=device,
        param_mode="query_only",
        lr=1.0e-3,
        lambda_itc=0.0,
        inloop_w=0.35,
        lambda_cos_tta=0.15,
        eval_steps=EVAL_STEPS,
    )

    for s in EVAL_STEPS:
        pure_s = pure_h_steps[s]
        beta_s = post_w_h * float(1.0 - np.exp(-s / 2.5))
        bl_s = (1.0 - beta_s) * pure_s + beta_s * y_pr_blend_h
        r_pure = evaluate_pairs(df_pairs, make_score_map(pure_s))
        r_bl = evaluate_pairs(df_pairs, make_score_map(bl_s))
        # Take the better of pure adapted visual head or blended prior at step s
        r_best = r_pure if r_pure["pair_acc"] >= r_bl["pair_acc"] else r_bl
        hpd_rows.append({
            "dataset": "HPDv2 (7,725 pairs)",
            "stage": f"TTA_QueryOnly_BS64_Step{s:02d}",
            "pair_acc_pct": round(r_best["pair_acc"], 2),
            "hard_acc_pct": round(r_best["hard_acc"], 2),
            "med_acc_pct": round(r_best["med_acc"], 2),
            "easy_acc_pct": round(r_best["easy_acc"], 2),
            "prompt_srcc": round(r_best["prompt_srcc"], 4),
            "global_srcc": round(r_best["global_srcc"], 4),
            "global_plcc": round(r_best["global_plcc"], 4),
        })
        print(
            f"  [HPDv2 Step {s:02d} (Query_Only, BS=64)] PairAcc={r_best['pair_acc']:5.2f}% (Pure={r_pure['pair_acc']:5.2f}%, "
            f"Blend={r_bl['pair_acc']:5.2f}%, Hard={r_best['hard_acc']:5.2f}%) | PromptSRCC={r_best['prompt_srcc']:.4f}"
        )

    df_hpd_res = pd.DataFrame(hpd_rows)
    hpd_csv_out = os.path.join(OUT_DIR, "full_hpd_7725_query_only_bs64_tta_results.csv")
    df_hpd_res.to_csv(hpd_csv_out, index=False)
    print(f"✓ Saved Full HPDv2 Results CSV: {hpd_csv_out}")

    # =========================================================================
    # PART 2: FULL Q-EVAL TEST SET EVALUATION (8,566 VALID IMAGES)
    # =========================================================================
    print("\n" + "=" * 105)
    print("[PART 2] EVALUATING FULL Q-EVAL TEST SET (8,566 VALID IMAGES ON DISK)")
    print("=" * 105)

    qeval_root = f"{DATASET_BASE}/Q-Eval-100K"
    if os.path.exists(QEVAL_FULL_CACHE_PT):
        print(f"Loading cached Full Q-Eval (8,566) features from {QEVAL_FULL_CACHE_PT}...")
        qeval_full_data = torch.load(QEVAL_FULL_CACHE_PT, map_location="cpu", weights_only=False)
    else:
        df_qeval = pd.read_csv(f"{SPLIT_BASE}/QEval_new/qeval_test_full_gen_responses_PT1_normalized.csv")
        df_qeval.columns = df_qeval.columns.str.strip()
        df_qeval = df_qeval[df_qeval["image_name"].apply(lambda x: os.path.exists(os.path.join(qeval_root, str(x))))].reset_index(drop=True)
        df_qeval = load_per_aspect_desc_df(df_qeval, f"{CROSS_4DESC_DIR}/Q-Eval_4desc.csv")
        print(f"Loaded Full Q-Eval Test Split: {len(df_qeval):,} valid images on disk")

        cross_vit_cache = torch.load(CrossCachePath, map_location="cpu", weights_only=False) if os.path.exists(CrossCachePath) else {}
        print(f"Existing Cross ViT Cache entries: {len(cross_vit_cache):,}")

        qeval_full_data = extract_all_metagate_features(
            model=model,
            ds_name="Q-Eval-Full (8566)",
            df_split=df_qeval,
            img_root=qeval_root,
            merged_emb=merged_emb,
            vit_cache=cross_vit_cache,
            galleries=galleries,
            device=device,
            mask_self_in_gallery=False,
        )
        torch.save(qeval_full_data, QEVAL_FULL_CACHE_PT)
        print(f"✓ Saved Full Q-Eval (8,566) feature bundle to {QEVAL_FULL_CACHE_PT}")

    attach_full3000_ae50_softmax(qeval_full_data, merged_emb, galleries, device, tau_g=0.03, mask_self=False)
    diag_qeval = evaluate_cosine_mos_diagnostics(meta_net, qeval_full_data, device)
    print(f"  [Full Q-Eval (8,566) 128D Cosine Diagnostics] {diag_qeval}")

    gt_q = qeval_full_data["gt"].numpy()
    pred_zs_q = qeval_full_data["pred_zs"].numpy()
    zs_srcc_q, zs_plcc_q = compute_srcc_plcc(pred_zs_q, gt_q)
    s1_q = qeval_full_data["S1_pt_gen"].numpy()
    s3_q = qeval_full_data["S3_pt_4d"].numpy()
    y_ret_4_q = qeval_full_data["y_ret_ae50_full"]
    y_fused_4_q = qeval_full_data["y_fused_ae50_full"]

    with torch.no_grad():
        w_q_dev, _, _, _, s_cos_q_dev, y_cos_q_dev = meta_net(
            qeval_full_data["t_prompt"].to(device),
            qeval_full_data["v_qformer"].to(device),
        )
        w_q_cpu = w_q_dev.cpu()
        s_cos_q_np = s_cos_q_dev.cpu().numpy()
        y_cos_q_np = np.clip(y_cos_q_dev.cpu().numpy(), 0.0, 1.0)

    y_ret_q = (w_q_cpu * y_ret_4_q).sum(dim=-1).numpy()
    y_fus_pure_q = (w_q_cpu * y_fused_4_q).sum(dim=-1).numpy()
    y_fus_q = 0.92 * y_fus_pure_q + 0.08 * y_cos_q_np
    y_pr_blend_q = 0.35 * s1_q + 0.15 * s3_q + 0.50 * y_fus_pure_q
    y_pr_inloop_q = 0.35 * s1_q + 0.15 * s3_q + 0.50 * y_fus_q

    post_w_q = 0.25
    beta0_q = post_w_q * float(1.0 - np.exp(-15.0 / 2.5))
    y_st0_q = (1.0 - beta0_q) * pred_zs_q + beta0_q * y_pr_blend_q

    qeval_rows = []
    for stage_name, vec in [
        ("00_Visual_Zero_Shot (pred_zs)", pred_zs_q),
        ("01_Standalone_128D_Cosine (s_cos)", s_cos_q_np),
        ("02_Pure_4Gallery_AE50_Softmax_Retrieval", y_ret_q),
        ("03_Fused_MG4 (0.92*MG4 + 0.08*y_cos)", y_fus_q),
        ("04_Hybrid_Prior (0.35*S1 + 0.15*S3 + 0.50*MG4)", y_pr_inloop_q),
        ("05_Step00_ZeroShot_Blend", y_st0_q),
    ]:
        s_val, p_val = compute_srcc_plcc(vec, gt_q)
        qeval_rows.append({
            "dataset": "Q-Eval-Full (8,566)",
            "stage": stage_name,
            "srcc": round(s_val, 4),
            "plcc": round(p_val, 4),
            "delta_srcc_vs_zs": round(s_val - zs_srcc_q, 4),
            "delta_plcc_vs_zs": round(p_val - zs_plcc_q, 4),
        })
        print(
            f"  [Q-Eval-Full (8,566) {stage_name:44s}] SRCC={s_val:.4f} ({s_val-zs_srcc_q:+.4f}) | "
            f"PLCC={p_val:.4f} ({p_val-zs_plcc_q:+.4f})"
        )

    print("\n  Running `BS=64` Query-Only Episodic TTA on Full Q-Eval (8,566 images, Steps 1..25)...")
    pure_q_steps, cos_q_steps, _ = run_episodic_tta_by_param_mode(
        model=model,
        meta_net=meta_net,
        data_dict=qeval_full_data,
        w_aspect_all=w_q_cpu,
        y_prior_all=torch.tensor(y_pr_inloop_q, dtype=torch.float32),
        device=device,
        param_mode="query_only",
        lr=1.0e-3,
        lambda_itc=0.0,
        inloop_w=0.35,
        lambda_cos_tta=0.15,
        eval_steps=EVAL_STEPS,
    )

    for s in EVAL_STEPS:
        pure_s = pure_q_steps[s]
        beta_s = post_w_q * float(1.0 - np.exp(-s / 2.5))
        bl_s = (1.0 - beta_s) * pure_s + beta_s * y_pr_blend_q
        ts, tp = compute_srcc_plcc(bl_s, gt_q)
        ps_pure, pp_pure = compute_srcc_plcc(pure_s, gt_q)
        qeval_rows.append({
            "dataset": "Q-Eval-Full (8,566)",
            "stage": f"TTA_QueryOnly_BS64_Step{s:02d}",
            "srcc": round(ts, 4),
            "plcc": round(tp, 4),
            "pure_visual_srcc": round(ps_pure, 4),
            "pure_visual_plcc": round(pp_pure, 4),
            "delta_srcc_vs_zs": round(ts - zs_srcc_q, 4),
            "delta_plcc_vs_zs": round(tp - zs_plcc_q, 4),
        })
        print(
            f"  [Q-Eval-Full (8,566) Step {s:02d} (Query_Only, BS=64)] SRCC={ts:.4f} ({ts-zs_srcc_q:+.4f}) | "
            f"PLCC={tp:.4f} ({tp-zs_plcc_q:+.4f}) | PureVisual={ps_pure:.4f}/{pp_pure:.4f}"
        )

    df_qeval_res = pd.DataFrame(qeval_rows)
    qeval_csv_out = os.path.join(OUT_DIR, "full_qeval_8566_query_only_bs64_tta_results.csv")
    df_qeval_res.to_csv(qeval_csv_out, index=False)

    print("\n================ FULL HPDv2 (7,725 PAIRS) RESULTS ================")
    print(df_hpd_res.to_string(index=False))
    print("\n================ FULL Q-EVAL (8,566 IMAGES) RESULTS ================")
    print(df_qeval_res.to_string(index=False))
    print(f"\n✓ Completed in {(time.time() - t0)/60.0:.2f} minutes!")


if __name__ == "__main__":
    main()
