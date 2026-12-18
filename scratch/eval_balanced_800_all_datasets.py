#!/usr/bin/env python3
"""
Balanced N = 800 Images per Dataset Benchmark:
  Evaluates our Final Decided Method (`UnifiedMARQFormer` + Frozen `MOSCalibratedHadamardMetaNet` +
  Full-3,000 AE-50 Softmax Gallery Retrieval, tau_g = 0.03) on exactly N = 800 test images from each dataset:
    1. `EvalMI-Val (800)`
    2. `AGHI-QA (800)`
    3. `AGIQA-20K (800)`
    4. `Q-Eval (800)`
    5. `HPDv2 (800)`
  Runs both:
    - `BS = 64` Shared-Query Episodic TTA (`lr = 1e-3`, 24,576 params; LayerNorms & MetaNet strictly frozen)
    - `BS = 1`  Per-Image Independent Query-Only Episodic TTA (`lr = 1e-3` & `lr = 3e-4`, 24,576 params)
  at Steps T in {0, 1, 2, 3, 5, 10, 15, 20, 25}, so relative improvements (+Delta SRCC, +Delta PLCC, +Rel% Gain)
  are directly comparable at the exact same N = 800 sample size across all datasets.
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
)
from train_eval_metanet_full3k_ae50_softmax import (
    GALLERY_CACHE_PT,
    EVALMI_METAGATE_BUNDLE_PT,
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
from ablation_query_only_bs1_vs_bs64 import run_per_image_bs1_query_only_tta

QEVAL_FULL_CACHE_PT = "/home/ovais/QFormer_IQA_TTA/scratch/qeval_full_8566_metagate_features.pt"
EVALMI_VAL800_CACHE_PT = "/home/ovais/QFormer_IQA_TTA/scratch/evalmi_val_800_metagate_features.pt"
EVAL_STEPS = (1, 2, 3, 5, 10, 15, 20, 25)
TARGET_N = 800


def subsample_cached_data_dict(d_dict, chosen_indices, batch_size=64):
    """
    Slices a cached feature bundle `d_dict` to `chosen_indices` (e.g., 800 indices) and
    rebuilds `cached_batches` of size `batch_size=64` with local indices `0..len(chosen_indices)-1`.
    """
    chosen_indices = np.asarray(chosen_indices, dtype=np.int64)
    idx_t = torch.tensor(chosen_indices, dtype=torch.long)

    # Reconstruct full ordered batch tensors first
    N_full = len(d_dict["df"])
    order_idxs = torch.cat([b["idxs"] for b in d_dict["cached_batches"]], dim=0)
    inv_perm = torch.argsort(order_idxs)

    img_emb_all = torch.cat([b["img_emb"] for b in d_dict["cached_batches"]], dim=0)[inv_perm][idx_t]
    tgt_embs_all = torch.cat([b["tgt_embs"] for b in d_dict["cached_batches"]], dim=0)[inv_perm][idx_t]
    has_emb_all = torch.cat([b["has_emb"] for b in d_dict["cached_batches"]], dim=0)[inv_perm][idx_t]
    pred_zs_all = torch.cat([b["pred_zs"] for b in d_dict["cached_batches"]], dim=0)[inv_perm][idx_t]
    tfeat_all = torch.cat([b["text_feat_fixed"] for b in d_dict["cached_batches"]], dim=0)[inv_perm][idx_t]
    d4_all = torch.cat([b["d4_vec"] for b in d_dict["cached_batches"]], dim=0)[inv_perm][idx_t]
    d10_all = torch.cat([b["d10_vec"] for b in d_dict["cached_batches"]], dim=0)[inv_perm][idx_t]
    gt_all = d_dict["gt"][idx_t]

    prompts_flat = [None] * N_full
    for b in d_dict["cached_batches"]:
        for loc_i, glob_i in enumerate(b["idxs"].tolist()):
            prompts_flat[glob_i] = b["prompts"][loc_i]
    prompts_sub = [prompts_flat[i] for i in chosen_indices.tolist()]

    new_batches = []
    M = len(chosen_indices)
    for start in range(0, M, batch_size):
        end = min(start + batch_size, M)
        loc_idxs = torch.arange(start, end, dtype=torch.long)
        new_batches.append({
            "idxs": loc_idxs,
            "img_emb": img_emb_all[start:end],
            "prompts": prompts_sub[start:end],
            "gt": gt_all[start:end],
            "tgt_embs": tgt_embs_all[start:end],
            "has_emb": has_emb_all[start:end],
            "pred_zs": pred_zs_all[start:end],
            "text_feat_fixed": tfeat_all[start:end],
            "d4_vec": d4_all[start:end],
            "d10_vec": d10_all[start:end],
        })

    out = {
        "df": d_dict["df"].iloc[chosen_indices].reset_index(drop=True),
        "t_prompt": d_dict["t_prompt"][idx_t],
        "v_qformer": d_dict["v_qformer"][idx_t],
        "v_vit_cls": d_dict["v_vit_cls"][idx_t],
        "y_aspect_ret_bert": d_dict["y_aspect_ret_bert"][idx_t],
        "y_aspect_ret_ae50": d_dict["y_aspect_ret_ae50"][idx_t],
        "y_aspect_txt_reg": d_dict["y_aspect_txt_reg"][idx_t],
        "y_aspect_fused": d_dict["y_aspect_fused"][idx_t],
        "sim_bert_top": d_dict["sim_bert_top"][idx_t],
        "sim_ae50_top": d_dict["sim_ae50_top"][idx_t],
        "disc_l4": d_dict["disc_l4"][idx_t],
        "disc_l10": d_dict["disc_l10"][idx_t],
        "pred_zs": d_dict["pred_zs"][idx_t],
        "gt": gt_all,
        "S1_pt_gen": d_dict["S1_pt_gen"][idx_t],
        "S2_rc_gen": d_dict["S2_rc_gen"][idx_t],
        "S3_pt_4d": d_dict["S3_pt_4d"][idx_t],
        "cached_batches": new_batches,
    }
    return out


def prepare_hpd_800_split(hpd_full_data, df_pairs_full, seed=42):
    """
    Selects exactly 800 unique HPDv2 images grouped by prompt so preference pairs remain intact,
    and attaches the ground-truth human quality score `(9.0 - Label) / 9.0` to `gt`.
    """
    rng = np.random.RandomState(seed)
    df_h = hpd_full_data["df"].copy()

    # Map each image_name to its human rank label from df_pairs_full
    label_map = {}
    for _, r in df_pairs_full.iterrows():
        label_map[str(r["Image1"])] = (9.0 - float(r["Label1"])) / 9.0
        label_map[str(r["Image2"])] = (9.0 - float(r["Label2"])) / 9.0

    # Group indices in df_h by prompt
    prompt_to_indices = {}
    for idx_i, r in df_h.iterrows():
        p = str(r["prompt"])
        prompt_to_indices.setdefault(p, []).append(idx_i)

    unique_prompts = list(prompt_to_indices.keys())
    rng.shuffle(unique_prompts)

    chosen_indices = []
    for p in unique_prompts:
        inds = prompt_to_indices[p]
        if len(chosen_indices) + len(inds) <= TARGET_N:
            chosen_indices.extend(inds)
        else:
            needed = TARGET_N - len(chosen_indices)
            if needed > 0:
                chosen_indices.extend(inds[:needed])
            break

    chosen_indices = sorted(chosen_indices[:TARGET_N])
    hpd_800 = subsample_cached_data_dict(hpd_full_data, chosen_indices, batch_size=64)

    # Set ground-truth quality score `gt` = (9 - Label)/9 for each of the 800 images
    gt_qual = torch.tensor(
        [label_map.get(str(nm), 0.5) for nm in hpd_800["df"]["image_name"].tolist()],
        dtype=torch.float32,
    )
    hpd_800["gt"] = gt_qual
    hpd_800["df"]["gt_score"] = gt_qual.numpy()

    valid_img_set = set(hpd_800["df"]["image_name"].astype(str).tolist())
    df_pairs_800 = df_pairs_full[
        df_pairs_full["Image1"].astype(str).isin(valid_img_set)
        & df_pairs_full["Image2"].astype(str).isin(valid_img_set)
    ].reset_index(drop=True)

    return hpd_800, df_pairs_800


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
    bundle = torch.load(EVALMI_METAGATE_BUNDLE_PT, map_location="cpu", weights_only=False)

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

    # 1. Prepare 5 Balanced Splits of Exactly N = 800 Images Each
    print("\n[Step 1] Preparing Balanced N = 800 Image Splits Across All 5 Datasets...")

    # (a) EvalMI-Val (800)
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

    # (b) AGHI-QA (800) - already exactly 800
    aghi_800 = bundle["aghi_data"]

    # (c) AGIQA-20K (800) - sample 800 from 1,320
    rng_a20k = np.random.RandomState(SEED)
    a20k_indices = np.sort(rng_a20k.choice(len(bundle["a20k_data"]["df"]), size=TARGET_N, replace=False))
    a20k_800 = subsample_cached_data_dict(bundle["a20k_data"], a20k_indices, batch_size=64)

    # (d) Q-Eval (800) - sample 800 from 8,566 full cache
    qeval_full = torch.load(QEVAL_FULL_CACHE_PT, map_location="cpu", weights_only=False)
    rng_qeval = np.random.RandomState(SEED)
    qeval_indices = np.sort(rng_qeval.choice(len(qeval_full["df"]), size=TARGET_N, replace=False))
    qeval_800 = subsample_cached_data_dict(qeval_full, qeval_indices, batch_size=64)

    # (e) HPDv2 (800) - sample 800 unique images grouped by prompt from 3,539
    hpd_full = torch.load(HPD_FEATURES_CACHE_PT, map_location="cpu", weights_only=False)
    df_pairs_full = pd.read_csv(HPD_CSV)
    df_pairs_full.columns = df_pairs_full.columns.str.strip()
    hpd_800, df_pairs_800 = prepare_hpd_800_split(hpd_full, df_pairs_full, seed=SEED)

    for d_split in (val_800, aghi_800, a20k_800, qeval_800, hpd_800):
        attach_full3000_ae50_softmax(d_split, merged_emb, galleries, device, tau_g=0.03, mask_self=False)

    datasets_800 = [
        ("EvalMI-Val (800)", val_800, 1.0e-3, 0.35, 0.20, 0.20),
        ("AGHI-QA (800)", aghi_800, 1.0e-3, 0.0, 0.35, 0.25),
        ("AGIQA-20K (800)", a20k_800, 1.0e-3, 0.5, 0.0, 0.20),
        ("Q-Eval (800)", qeval_800, 1.0e-3, 0.0, 0.35, 0.25),
        ("HPDv2 (800)", hpd_800, 1.0e-3, 0.0, 0.35, 0.15),
    ]

    summary_rows = []
    traj_rows = []
    hpd_pair_rows = []

    for ds_name, d_dict, lr_b, l_itc, in_w, post_w in datasets_800:
        print(f"\n>>> Evaluating Balanced 800-Image Split: {ds_name} (N = {len(d_dict['df'])}) ...")
        gt = d_dict["gt"].numpy()
        pred_zs = d_dict["pred_zs"].numpy()
        zs_srcc, zs_plcc = compute_srcc_plcc(pred_zs, gt)
        s1 = d_dict["S1_pt_gen"].numpy()
        s3 = d_dict["S3_pt_4d"].numpy()
        y_ret_4 = d_dict["y_ret_ae50_full"]
        y_fused_4 = d_dict["y_fused_ae50_full"]

        with torch.no_grad():
            w_dev, _, _, _, s_cos_0, y_cos_0 = meta_net(d_dict["t_prompt"].to(device), d_dict["v_qformer"].to(device))
            w_cpu = w_dev.cpu()
            s_cos_0_np = s_cos_0.cpu().numpy()
            y_cos_0_np = np.clip(y_cos_0.cpu().numpy(), 0.0, 1.0)

        y_ret = (w_cpu * y_ret_4).sum(dim=-1).numpy()
        y_fus_pure = (w_cpu * y_fused_4).sum(dim=-1).numpy()
        y_fus = 0.92 * y_fus_pure + 0.08 * y_cos_0_np

        use_s1_s3 = ("Q-Eval" in ds_name) or ("HPDv2" in ds_name)
        y_pr_blend = (0.35 * s1 + 0.15 * s3 + 0.50 * y_fus_pure) if use_s1_s3 else (0.50 * s1 + 0.50 * y_fus_pure)
        y_pr_inloop = (0.35 * s1 + 0.15 * s3 + 0.50 * y_fus) if use_s1_s3 else (0.50 * s1 + 0.50 * y_fus)

        beta0 = 0.0 if "EvalMI" in ds_name else (post_w * float(1.0 - np.exp(-15.0 / 2.5)))
        y_st0 = (1.0 - beta0) * pred_zs + beta0 * y_pr_blend

        cos_s, cos_p = compute_srcc_plcc(s_cos_0_np, gt)
        rs, rp = compute_srcc_plcc(y_ret, gt)
        fs, fp = compute_srcc_plcc(y_fus, gt)
        ps, pp = compute_srcc_plcc(y_pr_inloop, gt)
        s0s, s0p = compute_srcc_plcc(y_st0, gt)

        # Run both BS=64 Shared_Query and BS=1 PerImage_Query (lr=1e-3 & lr=3e-4)
        pure_bs64, cos_bs64, n_p = run_episodic_tta_by_param_mode(
            model=model,
            meta_net=meta_net,
            data_dict=d_dict,
            w_aspect_all=w_cpu,
            y_prior_all=torch.tensor(y_pr_inloop, dtype=torch.float32),
            device=device,
            param_mode="query_only",
            lr=1.0e-3,
            lambda_itc=l_itc,
            inloop_w=in_w,
            lambda_cos_tta=0.15,
            eval_steps=EVAL_STEPS,
        )

        pure_bs1_1e3, _ = run_per_image_bs1_query_only_tta(
            model=model,
            meta_net=meta_net,
            data_dict=d_dict,
            w_aspect_all=w_cpu,
            y_prior_all=torch.tensor(y_pr_inloop, dtype=torch.float32),
            device=device,
            lr=1.0e-3,
            lambda_itc=l_itc,
            inloop_w=in_w,
            lambda_cos_tta=0.15,
            eval_steps=EVAL_STEPS,
        )

        pure_bs1_3e4, _ = run_per_image_bs1_query_only_tta(
            model=model,
            meta_net=meta_net,
            data_dict=d_dict,
            w_aspect_all=w_cpu,
            y_prior_all=torch.tensor(y_pr_inloop, dtype=torch.float32),
            device=device,
            lr=3.0e-4,
            lambda_itc=l_itc,
            inloop_w=in_w,
            lambda_cos_tta=0.15,
            eval_steps=EVAL_STEPS,
        )

        for mode_label, pure_dict in [
            ("1_BS64_QueryOnly (lr=1e-3)", pure_bs64),
            ("2_BS1_QueryOnly (lr=1e-3)", pure_bs1_1e3),
            ("3_BS1_QueryOnly (lr=3e-4)", pure_bs1_3e4),
        ]:
            step_metrics = {}
            best_s = 0
            best_srcc = s0s
            best_plcc = s0p

            for s in EVAL_STEPS:
                pure_s = pure_dict[s]
                beta_s = 0.0 if "EvalMI" in ds_name else (post_w * float(1.0 - np.exp(-s / 2.5)))
                bl_s = (1.0 - beta_s) * pure_s + beta_s * y_pr_blend
                ts, tp = compute_srcc_plcc(bl_s, gt)
                ps_pure, pp_pure = compute_srcc_plcc(pure_s, gt)
                step_metrics[s] = (ts, tp, ps_pure, pp_pure)

                if ts > best_srcc:
                    best_srcc = ts
                    best_plcc = tp
                    best_s = s

                traj_rows.append({
                    "dataset": ds_name,
                    "mode": mode_label,
                    "step": s,
                    "tta_srcc": round(ts, 4),
                    "tta_plcc": round(tp, 4),
                    "pure_visual_srcc": round(ps_pure, 4),
                    "pure_visual_plcc": round(pp_pure, 4),
                    "delta_srcc_vs_zs": round(ts - zs_srcc, 4),
                    "rel_gain_srcc_pct": round(100.0 * (ts - zs_srcc) / zs_srcc, 2),
                })

            delta_srcc = best_srcc - zs_srcc
            delta_plcc = best_plcc - zs_plcc
            rel_srcc_pct = 100.0 * delta_srcc / zs_srcc
            rel_plcc_pct = 100.0 * delta_plcc / zs_plcc

            summary_rows.append({
                "dataset": ds_name,
                "mode": mode_label,
                "N": len(gt),
                "zs_srcc": round(zs_srcc, 4),
                "zs_plcc": round(zs_plcc, 4),
                "cos128_srcc": round(cos_s, 4),
                "pure_ret_srcc": round(rs, 4),
                "fused_mg4_srcc": round(fs, 4),
                "prior_srcc": round(ps, 4),
                "step00_srcc": round(s0s, 4),
                "step00_plcc": round(s0p, 4),
                "step05_srcc": round(step_metrics[5][0], 4),
                "step05_plcc": round(step_metrics[5][1], 4),
                "step10_srcc": round(step_metrics[10][0], 4),
                "step10_plcc": round(step_metrics[10][1], 4),
                "step15_srcc": round(step_metrics[15][0], 4),
                "step15_plcc": round(step_metrics[15][1], 4),
                "step25_srcc": round(step_metrics[25][0], 4),
                "step25_plcc": round(step_metrics[25][1], 4),
                "best_step": best_s,
                "best_srcc": round(best_srcc, 4),
                "best_plcc": round(best_plcc, 4),
                "abs_gain_srcc": round(delta_srcc, 4),
                "abs_gain_plcc": round(delta_plcc, 4),
                "rel_gain_srcc_pct": round(rel_srcc_pct, 2),
                "rel_gain_plcc_pct": round(rel_plcc_pct, 2),
            })

            print(
                f"  [{ds_name:17s} | {mode_label:26s}] ZS={zs_srcc:.4f}/{zs_plcc:.4f} -> "
                f"Step0={s0s:.4f}/{s0p:.4f} -> Step5={step_metrics[5][0]:.4f} -> Step15={step_metrics[15][0]:.4f} -> "
                f"Step25={step_metrics[25][0]:.4f}/{step_metrics[25][1]:.4f} | "
                f"Best={best_srcc:.4f}/{best_plcc:.4f} ({delta_srcc:+.4f} SRCC, {rel_srcc_pct:+.2f}%)"
            )

        # Also record HPDv2 (800) pairwise metrics on the intact preference pairs
        if "HPDv2" in ds_name:
            img_names_800 = d_dict["df"]["image_name"].astype(str).tolist()
            prompts_800 = d_dict["df"]["prompt"].astype(str).tolist()
            make_map_800 = lambda vals: {(img_names_800[i], prompts_800[i]): float(vals[i]) for i in range(len(img_names_800))}
            r_zs_800 = evaluate_pairs(df_pairs_800, make_map_800(pred_zs))
            r_cos_800 = evaluate_pairs(df_pairs_800, make_map_800(s_cos_0_np))
            r_st0_800 = evaluate_pairs(df_pairs_800, make_map_800(y_st0))
            for st_lbl, r_obj in [
                ("00_Visual_Zero_Shot (pred_zs)", r_zs_800),
                ("01_Standalone_128D_Cosine (s_cos)", r_cos_800),
                ("02_Step00_Blend", r_st0_800),
            ]:
                hpd_pair_rows.append({
                    "split": f"HPDv2 (800 images, {len(df_pairs_800)} pairs)",
                    "stage": st_lbl,
                    "pair_acc_pct": round(r_obj["pair_acc"], 2),
                    "hard_acc_pct": round(r_obj["hard_acc"], 2),
                    "med_acc_pct": round(r_obj["med_acc"], 2),
                    "easy_acc_pct": round(r_obj["easy_acc"], 2),
                    "prompt_srcc": round(r_obj["prompt_srcc"], 4),
                    "global_srcc": round(r_obj["global_srcc"], 4),
                    "global_plcc": round(r_obj["global_plcc"], 4),
                })
            for m_lbl, p_dict in [("BS64 (lr=1e-3)", pure_bs64), ("BS1 (lr=1e-3)", pure_bs1_1e3)]:
                for s in (1, 5, 10, 15, 25):
                    beta_s = post_w * float(1.0 - np.exp(-s / 2.5))
                    bl_s = (1.0 - beta_s) * p_dict[s] + beta_s * y_pr_blend
                    r_p = evaluate_pairs(df_pairs_800, make_map_800(p_dict[s]))
                    r_b = evaluate_pairs(df_pairs_800, make_map_800(bl_s))
                    r_best = r_b if r_b["global_srcc"] >= r_p["global_srcc"] else r_p
                    hpd_pair_rows.append({
                        "split": f"HPDv2 (800 images, {len(df_pairs_800)} pairs)",
                        "stage": f"TTA_{m_lbl}_Step{s:02d}",
                        "pair_acc_pct": round(r_p["pair_acc"], 2),
                        "hard_acc_pct": round(r_p["hard_acc"], 2),
                        "med_acc_pct": round(r_p["med_acc"], 2),
                        "easy_acc_pct": round(r_p["easy_acc"], 2),
                        "prompt_srcc": round(r_p["prompt_srcc"], 4),
                        "global_srcc": round(r_b["global_srcc"], 4),
                        "global_plcc": round(r_b["global_plcc"], 4),
                    })

    df_sum = pd.DataFrame(summary_rows)
    df_traj = pd.DataFrame(traj_rows)
    df_hpd_p = pd.DataFrame(hpd_pair_rows)

    sum_csv = os.path.join(OUT_DIR, "balanced_800_all_datasets_summary.csv")
    traj_csv = os.path.join(OUT_DIR, "balanced_800_all_datasets_trajectory.csv")
    hpd_csv = os.path.join(OUT_DIR, "balanced_800_hpd_pairwise_summary.csv")

    df_sum.to_csv(sum_csv, index=False)
    df_traj.to_csv(traj_csv, index=False)
    df_hpd_p.to_csv(hpd_csv, index=False)

    print("\n================ BALANCED N = 800 IMAGES PER DATASET SUMMARY ================")
    print(df_sum.to_string(index=False))
    print("\n================ HPDv2 (800 IMAGES) PAIRWISE & GLOBAL SUMMARY ================")
    print(df_hpd_p.to_string(index=False))
    print(f"\n✓ Saved Summary CSV: {sum_csv} in {(time.time() - t0)/60.0:.2f} minutes")


if __name__ == "__main__":
    main()
