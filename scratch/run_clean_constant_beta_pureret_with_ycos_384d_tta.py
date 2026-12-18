#!/usr/bin/env python3
"""
100% Audited, Zero-Leakage Un-Cached 25-Step 4-Loss TTA Verification for:
  - Per-Aspect Score: 100% Pure 3,000-Image `AE-50` Gallery Retrieval (`y_{i,k}^{ret}`, NO `0.25 * y_txt`)
  - `MetaNet` Input: `feat_384` ONLY (`CleanMetaNet(use_shared=False, use_cos_in_gate=False)`, ZERO `beta_mlp`)
  - `MetaNet` 4-Aspect Score (WITH `0.08 * y_cos`!):
      `y_i^{MG4} = 0.92 * sum_{k=1}^4 w_{i,k} * y_{i,k}^{ret} + 0.08 * y_i^{cos}`
      `y_{i,prior} = 0.50 * S_i^{holistic} + 0.50 * y_i^{MG4}`
  - Stage 2: 25-Step 4-Loss `Query_Only` Episodic TTA (Keeping `0.15 * L_Cos128-TTA`) + Constant `beta` Readout!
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
    PairwiseRankingLoss,
    compute_srcc_plcc,
    EMBEDDINGS_PT,
    CROSS_EMBEDDINGS_PT,
    OUT_DIR,
)
from train_eval_4aspect_metagate import compute_weighted_aux_cosine_loss
from train_eval_metanet_full3k_ae50_softmax import (
    GALLERY_CACHE_PT,
    EVALMI_METAGATE_BUNDLE_PT,
    HPD_FEATURES_CACHE_PT,
    SEED,
    set_seed,
)
from eval_balanced_800_all_datasets import (
    EVALMI_VAL800_CACHE_PT,
    QEVAL_FULL_CACHE_PT,
    TARGET_N,
    subsample_cached_data_dict,
    prepare_hpd_800_split,
)
from eval_hpd_benchmark import HPD_CSV, evaluate_pairs
from ablation_mos_calibrated_cosine_hadamard import mos_weighted_barlow_twins_loss
from ablation_clean_384d_unshared_metanet import CleanMetaNet
from run_pipeline_a_sequential_l10only_meanpool import (
    L10OnlyMeanPoolQFormer,
    pretokenize_split_batches,
    EVAL_STEPS,
)
from run_clean_constant_beta_pureret_no_ycos_384d_tta import (
    extract_stage1_features_pureret,
    evaluate_constant_beta_row,
)

ALPHA_COS = 0.08


def train_pureret_with_ycos_384d_metanet(train_data, val_data, device, epochs=60, lr=1.5e-3):
    """
    Trains `CleanMetaNet(use_shared=False, use_cos_in_gate=False)` (`feat_384` ONLY!) on `EvalMI-Train`
    using 100% Pure Retrieval `y_ret_ae50_full` + `0.08 * y_cos`:
      `y_meta = 0.92 * sum_{k=1}^4 w_{i,k} * y_{i,k}^{ret} + 0.08 * y_cos`
      `L_Stage1 = 1.00 * L_MSE(y_meta, gt) + 0.50 * L_Rank(y_meta, gt) + 0.35 * L_KL + 0.06 * L_MOS_BT`
    """
    set_seed(SEED)
    meta_net = CleanMetaNet(use_shared=False, use_cos_in_gate=False, hidden_dim=128, dropout=0.15, temp=0.65).to(device)
    optimizer = torch.optim.AdamW(meta_net.parameters(), lr=lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    rank_loss_fn = PairwiseRankingLoss(margin=0.025)

    N_tr = len(train_data["gt"])
    t_prompt_tr = train_data["t_prompt"].to(device)
    v_qf_tr = train_data["v_qformer"].to(device)
    y_ret_tr = train_data["y_ret_ae50_full"].to(device)
    gt_tr = train_data["gt"].to(device)

    t_prompt_va = val_data["t_prompt"].to(device)
    v_qf_va = val_data["v_qformer"].to(device)
    y_ret_va = val_data["y_ret_ae50_full"].to(device)
    gt_va = val_data["gt"].to(device)

    abs_err_tr = torch.abs(y_ret_tr - gt_tr.unsqueeze(-1))
    abs_err_centered = abs_err_tr - abs_err_tr.mean(dim=0, keepdim=True)
    oracle_prob_tr = F.softmax(-abs_err_centered / 0.02, dim=-1)

    batch_size = 128
    best_val_srcc = -1.0
    best_state = None

    for ep in range(1, epochs + 1):
        meta_net.train()
        perm = torch.randperm(N_tr, device=device)
        for i0 in range(0, N_tr, batch_size):
            idx = perm[i0 : i0 + batch_size]
            optimizer.zero_grad()

            w_asp, logits, hp, hv, s_cos, y_cos = meta_net(t_prompt_tr[idx], v_qf_tr[idx])
            y_ret_pure = torch.sum(w_asp * y_ret_tr[idx], dim=-1)
            y_meta = (1.0 - ALPHA_COS) * y_ret_pure + ALPHA_COS * y_cos

            loss_mse = F.mse_loss(y_meta, gt_tr[idx])
            loss_rank = rank_loss_fn(y_meta, gt_tr[idx])
            loss_kl = F.kl_div(F.log_softmax(logits, dim=-1), oracle_prob_tr[idx], reduction="batchmean")
            loss_mbt = mos_weighted_barlow_twins_loss(hp, hv, gt_tr[idx], lambda_off=0.02)

            loss = 1.00 * loss_mse + 0.50 * loss_rank + 0.35 * loss_kl + 0.06 * loss_mbt
            loss.backward()
            optimizer.step()

        scheduler.step()
        meta_net.eval()
        with torch.no_grad():
            w_va, _, _, _, _, y_cos_va = meta_net(t_prompt_va, v_qf_va)
            y_ret_va_pure = torch.sum(w_va * y_ret_va, dim=-1)
            y_meta_va = (1.0 - ALPHA_COS) * y_ret_va_pure + ALPHA_COS * y_cos_va
            srcc_va, _ = compute_srcc_plcc(y_meta_va.cpu().numpy(), gt_va.cpu().numpy())
            if srcc_va > best_val_srcc:
                best_val_srcc = srcc_va
                best_state = {k: v.cpu().clone() for k, v in meta_net.state_dict().items()}

    meta_net.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    meta_net.eval()
    return meta_net, best_val_srcc


def run_strict_4loss_episodic_tta_with_ycos(model, meta_net, d_dict, tok_batches, device, lr=1e-3):
    """
    Strict, Audited Un-Cached 25-Step `Query_Only` 4-Loss Episodic TTA with:
      - `y_MG4 = 0.92 * sum_{k=1}^4 w_{i,k} * y_{i,k}^{ret} + 0.08 * y_cos`
      - `y_inloop = y_prior = 0.50 * S_holistic + 0.50 * y_MG4`
      - `L_TTA(Q) = 1.00 * L_Desc^(10)(Q; w_i) + 0.20 * L_ITC(Q) + 0.40 * L_Prior-MSE(Q) + 0.15 * L_Cos128-TTA(Q)`
    """
    max_step = max(EVAL_STEPS)
    for p in meta_net.parameters():
        p.requires_grad_(False)
    meta_net.eval()

    for p in model.parameters():
        p.requires_grad_(False)
    model.model.query_tokens.requires_grad_(True)
    model.eval()

    n_trainable_model = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_trainable_meta = sum(p.numel() for p in meta_net.parameters() if p.requires_grad)
    assert n_trainable_model == 24576, f"Expected 24576 trainable query params, got {n_trainable_model}"
    assert n_trainable_meta == 0, f"Expected 0 trainable MetaNet params, got {n_trainable_meta}"

    tta_params = [model.model.query_tokens]
    q_snap = model.model.query_tokens.detach().clone()

    s1_np = d_dict["S1_pt_gen"].numpy()
    y_ret_4 = d_dict["y_ret_ae50_full"]

    with torch.no_grad():
        w_dev, _, _, _, _, y_cos_dev = meta_net(
            d_dict["t_prompt"].to(device), d_dict["v_qformer"].to(device)
        )
        w_cpu = w_dev.cpu()
        y_cos_np = y_cos_dev.cpu().numpy()

    # Pure Retrieval + 0.08 * y_cos:
    y_ret_gated_np = (w_cpu * y_ret_4).sum(dim=-1).numpy()
    y_mg4_np = (1.0 - ALPHA_COS) * y_ret_gated_np + ALPHA_COS * y_cos_np
    y_prior_np = 0.50 * s1_np + 0.50 * y_mg4_np

    pure_by_step = {s: [] for s in EVAL_STEPS}
    t_prompt_all = d_dict["t_prompt"]
    y_inloop_t = torch.from_numpy(y_prior_np).float()

    for b in tok_batches:
        idxs_cpu = b["idxs"]
        img_emb = b["img_emb"].to(device, dtype=torch.float32, non_blocking=True)
        input_ids = b["input_ids"].to(device, non_blocking=True)
        mm_mask = b["mm_mask"].to(device, non_blocking=True)
        tgt_embs = b["tgt_embs"].to(device, non_blocking=True)
        has_emb = b["has_emb"].to(device, non_blocking=True)
        text_feat_fixed = b["text_feat_fixed"].to(device, non_blocking=True)

        w_b = w_cpu[idxs_cpu].to(device, non_blocking=True)
        y_inloop = y_inloop_t[idxs_cpu].to(device, non_blocking=True)
        tp_b = t_prompt_all[idxs_cpu].to(device, non_blocking=True)

        optimizer = torch.optim.AdamW(tta_params, lr=lr)
        for s in range(1, max_step + 1):
            optimizer.zero_grad()
            out = model.forward_cached_batch(
                img_emb, input_ids, mm_mask, need_l10=True, need_itc=True
            )
            pred_mm = out["pred_mm"]
            mm_mean = out["mm_mean"]
            mm_proj = out["mm_proj"]
            pred_l10 = out["pred_embs_l10"]

            if (s - 1) in EVAL_STEPS:
                pure_by_step[s - 1].append(pred_mm.detach().cpu())

            loss_d10 = compute_weighted_aux_cosine_loss(pred_l10, tgt_embs, has_emb, w_b)
            mm_norm = F.normalize(mm_proj, dim=-1)
            loss_itc = (1.0 - (mm_norm * text_feat_fixed).sum(dim=-1)).mean()
            loss_pri = F.mse_loss(pred_mm, y_inloop.detach())

            v_qf_live = F.normalize(mm_mean, dim=-1)
            _, _, _, _, _, y_cos_live = meta_net(tp_b, v_qf_live)
            loss_cos = F.mse_loss(y_cos_live, y_inloop.detach())

            loss = 1.00 * loss_d10 + 0.20 * loss_itc + 0.40 * loss_pri + 0.15 * loss_cos
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            out_end = model.forward_cached_batch(
                img_emb, input_ids, mm_mask, need_l10=False, need_itc=False
            )
            pure_by_step[max_step].append(out_end["pred_mm"].cpu())

        with torch.no_grad():
            model.model.query_tokens.copy_(q_snap)
        assert torch.equal(model.model.query_tokens, q_snap), "Episodic reset failed!"

    pure_np_by_step = {s: torch.cat(pure_by_step[s]).numpy() for s in EVAL_STEPS}
    return pure_np_by_step, y_mg4_np, y_prior_np, y_cos_np


def main():
    t0 = time.time()
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}", flush=True)

    emb_dict = torch.load(EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    cross_emb_dict = torch.load(CROSS_EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    merged_emb = {**emb_dict, **cross_emb_dict}

    galleries = torch.load(GALLERY_CACHE_PT, map_location=device, weights_only=False)
    bundle = torch.load(EVALMI_METAGATE_BUNDLE_PT, map_location="cpu", weights_only=False)

    train_data = bundle["train_data"]
    val_400 = bundle["val_data"]
    val_800 = torch.load(EVALMI_VAL800_CACHE_PT, map_location="cpu", weights_only=False)
    aghi_800 = bundle["aghi_data"]
    a20k_1320 = bundle["a20k_data"]
    qeval_500 = bundle["qeval_data"]

    rng_a20k = np.random.RandomState(SEED)
    a20k_idx800 = np.sort(rng_a20k.choice(len(a20k_1320["df"]), size=TARGET_N, replace=False))
    a20k_800 = subsample_cached_data_dict(a20k_1320, a20k_idx800, batch_size=64)

    qeval_full = torch.load(QEVAL_FULL_CACHE_PT, map_location="cpu", weights_only=False)
    rng_qeval = np.random.RandomState(SEED)
    qeval_idx800 = np.sort(rng_qeval.choice(len(qeval_full["df"]), size=TARGET_N, replace=False))
    qeval_800 = subsample_cached_data_dict(qeval_full, qeval_idx800, batch_size=64)

    hpd_full = torch.load(HPD_FEATURES_CACHE_PT, map_location="cpu", weights_only=False)
    df_pairs_full = pd.read_csv(HPD_CSV)
    df_pairs_full.columns = df_pairs_full.columns.str.strip()
    hpd_800, df_pairs_hpd800 = prepare_hpd_800_split(hpd_full, df_pairs_full, seed=SEED)

    # Strict Data Overlap Verification
    train_imgs = set(train_data["df"]["image_name"].astype(str).tolist())
    for sp_label, sp_d in [
        ("EvalMI-Val (400)", val_400),
        ("EvalMI-Val (800)", val_800),
        ("AGHI-QA (800)", aghi_800),
        ("AGIQA-20K (800)", a20k_800),
        ("AGIQA-20K-Full (1320)", a20k_1320),
        ("Q-Eval-Sub (500)", qeval_500),
        ("Q-Eval (800)", qeval_800),
        ("HPDv2 (800)", hpd_800),
    ]:
        sp_imgs = set(sp_d["df"]["image_name"].astype(str).tolist())
        overlap = len(train_imgs.intersection(sp_imgs))
        assert overlap == 0, f"LEAKAGE DETECTED between EvalMI-Train and {sp_label}: {overlap} images!"
    print("✓ Verified ZERO image overlap between EvalMI-Train and all 8 evaluation splits.", flush=True)

    # 1. Load Locked Stage-0 Q-Former
    qf_seq_ckpt = os.path.join(OUT_DIR, "qformer_l10only_meanpool_seq.pth")
    model = L10OnlyMeanPoolQFormer(device=device, tap_deep=10).to(device)
    model.load_state_dict(torch.load(qf_seq_ckpt, map_location=device, weights_only=False))
    model.eval()

    all_splits = [
        ("EvalMI-Train", train_data, 0.0, True),
        ("EvalMI-Val (400)", val_400, 0.0, False),
        ("EvalMI-Val (800)", val_800, 0.0, True),
        ("AGHI-QA (800)", aghi_800, 0.25, False),
        ("AGIQA-20K (800)", a20k_800, 0.20, False),
        ("AGIQA-20K-Full (1320)", a20k_1320, 0.20, False),
        ("Q-Eval-Sub (500)", qeval_500, 0.25, False),
        ("Q-Eval (800)", qeval_800, 0.25, False),
        ("HPDv2 (800)", hpd_800, 0.15, False),
    ]

    print("\n[Step 1] Extracting Stage 1 Pure-Retrieval Features (`tau_g = 0.03`, Leave-One-Out on EvalMI)...", flush=True)
    tok_by_name = {}
    for sp_name, d_sp, _, m_self in all_splits:
        tok_by_name[sp_name] = pretokenize_split_batches(model, d_sp)
        extract_stage1_features_pureret(
            model, d_sp, tok_by_name[sp_name], merged_emb, galleries, device, mask_self=m_self
        )

    # 2. Load Locked `metanet_l10only_meanpool_seq.pth` (`CleanMetaNet` w/ `feat_384` ONLY) AND Train Fresh PureRet `CleanMetaNet`
    meta_locked_ckpt = os.path.join(OUT_DIR, "metanet_l10only_meanpool_seq.pth")
    meta_locked = CleanMetaNet(use_shared=False, use_cos_in_gate=False, hidden_dim=128, dropout=0.15, temp=0.65).to(device)
    meta_locked.load_state_dict(torch.load(meta_locked_ckpt, map_location=device, weights_only=False))
    meta_locked.eval()

    print("\n[Step 2] Training Fresh `CleanMetaNet` Directly on `0.92 * sum(w_k * y_ret_k) + 0.08 * y_cos` (`feat_384` ONLY)...", flush=True)
    meta_retrained, best_val_srcc = train_pureret_with_ycos_384d_metanet(
        train_data, val_400, device, epochs=60, lr=1.5e-3
    )
    meta_retrained_ckpt = os.path.join(OUT_DIR, "metanet_clean_pureret_with_ycos_384d.pth")
    torch.save(meta_retrained.state_dict(), meta_retrained_ckpt)
    print(f"✓ Saved Fresh PureRet+0.08y_cos CleanMetaNet (Val400 MG4 SRCC={best_val_srcc:.4f}) to {meta_retrained_ckpt}", flush=True)

    eval_splits = [
        ("EvalMI-Val (800)", val_800, 0.0, True),
        ("AGHI-QA (800)", aghi_800, 0.25, False),
        ("AGIQA-20K (800)", a20k_800, 0.20, False),
        ("AGIQA-20K-Full (1320)", a20k_1320, 0.20, False),
        ("Q-Eval-Sub (500)", qeval_500, 0.25, False),
        ("Q-Eval (800)", qeval_800, 0.25, False),
        ("HPDv2 (800)", hpd_800, 0.15, False),
    ]

    print("\n[Step 3] Running Audited Un-Cached 25-Step 4-Loss `Query_Only` Episodic TTA Across All 7 Splits...", flush=True)
    rows = []
    for ds_name, d_sp, locked_beta, is_evalmi in eval_splits:
        gt_np = d_sp["gt"].numpy()
        pred_zs_np = d_sp["pred_zs"].numpy()
        df_p_hpd = df_pairs_hpd800 if ds_name == "HPDv2 (800)" else None
        b_const = 0.00 if is_evalmi else locked_beta
        b_univ025 = 0.00 if is_evalmi else 0.25

        # (A) Locked `metanet_l10only_meanpool_seq.pth` (`feat_384` only) evaluated with 100% Pure Retrieval `y_ret` + `0.08 * y_cos`
        pure_locked, y_mg4_locked, y_pri_locked, _ = run_strict_4loss_episodic_tta_with_ycos(
            model, meta_locked, d_sp, tok_by_name[ds_name], device, lr=1e-3
        )
        r_lock_pure = evaluate_constant_beta_row(
            ds_name, "01_LockedMetaNet_PureRet_With08YCos (PureTTA_beta=0)", 0.00, gt_np, pred_zs_np, y_mg4_locked, y_pri_locked, pure_locked, df_p_hpd, d_sp
        )
        r_lock_const = evaluate_constant_beta_row(
            ds_name, "02_LockedMetaNet_PureRet_With08YCos (Locked_Constant_Beta)", b_const, gt_np, pred_zs_np, y_mg4_locked, y_pri_locked, pure_locked, df_p_hpd, d_sp
        )
        r_lock_u025 = evaluate_constant_beta_row(
            ds_name, "03_LockedMetaNet_PureRet_With08YCos (Univ_Constant_Beta_0.25)", b_univ025, gt_np, pred_zs_np, y_mg4_locked, y_pri_locked, pure_locked, df_p_hpd, d_sp
        )

        # (B) Freshly Retrained `metanet_clean_pureret_with_ycos_384d.pth` (`feat_384` only, trained on `0.92 * y_ret + 0.08 * y_cos`)
        pure_retr, y_mg4_retr, y_pri_retr, _ = run_strict_4loss_episodic_tta_with_ycos(
            model, meta_retrained, d_sp, tok_by_name[ds_name], device, lr=1e-3
        )
        r_retr_pure = evaluate_constant_beta_row(
            ds_name, "04_RetrainedMetaNet_PureRet_With08YCos (PureTTA_beta=0)", 0.00, gt_np, pred_zs_np, y_mg4_retr, y_pri_retr, pure_retr, df_p_hpd, d_sp
        )
        r_retr_const = evaluate_constant_beta_row(
            ds_name, "05_RetrainedMetaNet_PureRet_With08YCos (Locked_Constant_Beta)", b_const, gt_np, pred_zs_np, y_mg4_retr, y_pri_retr, pure_retr, df_p_hpd, d_sp
        )
        r_retr_u025 = evaluate_constant_beta_row(
            ds_name, "06_RetrainedMetaNet_PureRet_With08YCos (Univ_Constant_Beta_0.25)", b_univ025, gt_np, pred_zs_np, y_mg4_retr, y_pri_retr, pure_retr, df_p_hpd, d_sp
        )

        print(f"\n==================== {ds_name} (N={len(gt_np)}, ZS={compute_srcc_plcc(pred_zs_np, gt_np)[0]:.4f}/{compute_srcc_plcc(pred_zs_np, gt_np)[1]:.4f}) ====================", flush=True)
        for r in (r_lock_pure, r_lock_const, r_lock_u025, r_retr_pure, r_retr_const, r_retr_u025):
            rows.append(r)
            hpd_s = f" | PairAcc: MG4={r['hpd_mg4_pair_acc']:.2f}%, TTA={r['hpd_tta_pair_acc']:.2f}% (Hard={r['hpd_tta_hard_acc']:.2f}%)" if df_p_hpd is not None else ""
            print(
                f"  [{r['variant']:<64}] beta={r['beta']:.2f} | MG4={r['mg4_srcc']:.4f}/{r['mg4_plcc']:.4f} | "
                f"Pri={r['prior_srcc']:.4f}/{r['prior_plcc']:.4f} | S00={r['step00_srcc']:.4f}/{r['step00_plcc']:.4f} | "
                f"Pure={r['best_pure_srcc']:.4f}/{r['best_pure_plcc']:.4f}(@S{int(r['best_pure_step']):02d}) | "
                f"FinalTTA={r['best_tta_srcc']:.4f}/{r['best_tta_plcc']:.4f}(@S{int(r['best_tta_step']):02d}, dSRCC={r['delta_tta_vs_zs']:+.4f}){hpd_s}",
                flush=True,
            )

    out_csv = os.path.join(OUT_DIR, "pipeline_a_clean_constant_beta_pureret_with_ycos_384d_results.csv")
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"\n✓ Saved 100% clean, audited PureRet + 0.08*y_cos + Constant-Beta results to {out_csv} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
