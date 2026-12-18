#!/usr/bin/env python3
"""
Full-32K & Full-3K `CleanMetaNet` Training (Pure y_MG4, No S1_txt Mixing) + 25-Step Stage-2 TTA
===============================================================================================
1. Extracts Stage-1 features (`t_prompt [32269, 768]`, `v_qformer [32269, 768]`,
   and Leave-One-Out `y_ret_ae50_full [32269, 4]`) across ALL 32,269 `EvalMI-Train` images
   for saved 32K Non-CoT Layer-10 checkpoints (`Epoch 2` and `Epoch 6`).
2. Trains `CleanMetaNet` on:
   - Full `32,269` dataset (`31,269` Train / `1,000` Val)
   - Full `3,000` prototype gallery (`2,600` Train / `400` Val)
   across 10 Stage-1 loss variants:
     `00_Stage1_Full_4Loss`, 4 LOO, 4 Single-Loss, and `09_Stage1_MSE_Plus_Rank` (`1.0 MSE + 0.5 Rank`).
3. Evaluates Stage-1 Pure `y_MG4` (`0.0 * S1_txt + 1.0 * y_MG4`) and runs 25-step Stage-2
   Query-Only TTA (`Steps 0..25`) across `AGHI-QA (800)`, `AGIQA-20K (800)`, and `Q-Eval (800)`.
"""

import os
import sys
import gc
import time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/scratch")
import run_nocot_full32k_10epochs_qeval_and_ablations as base
from run_nocot_full32k_pure_ymg4_no_s1txt import (
    BETA_SWEEP,
    run_stage2_loss_variant_tta_all_steps,
)

STAGE1_VARIANTS_10 = base.STAGE1_VARIANTS + [
    ("09_Stage1_MSE_Plus_Rank", 1.00, 0.50, 0.00, 0.00),
]

_orig_compute_srcc_plcc = base.compute_srcc_plcc


def _safe_compute_srcc_plcc(preds, gts):
    preds = np.asarray(preds, dtype=np.float64)
    gts = np.asarray(gts, dtype=np.float64)
    if not np.isfinite(preds).all() or not np.isfinite(gts).all():
        return 0.0, 0.0
    return _orig_compute_srcc_plcc(preds, gts)


base.compute_srcc_plcc = _safe_compute_srcc_plcc


@torch.no_grad()
def compute_32k_gallery_retrieval(image_names_32k, tgt_embs_32k, galleries_nocot, device, chunk_size=4096):
    """
    Computes Leave-One-Out Softmax retrieval scores `y_ret_ae50_full` (`[N, 4]`) for all 32,269
    EvalMI-Train images against the 3,000 prototype gallery (`mask_self=True` for gallery members).
    """
    N = len(image_names_32k)
    G_mos = galleries_nocot["G_mos"].to(device)
    M = len(G_mos)
    gal_name_to_idx = galleries_nocot["gal_name_to_idx"]
    G_ae50 = {k: galleries_nocot["G_ae50"][k].to(device) for k in range(4)}

    y_ret_all = torch.zeros((N, 4), dtype=torch.float32)

    for i0 in range(0, N, chunk_size):
        i1 = min(i0 + chunk_size, N)
        B = i1 - i0
        self_mask = torch.zeros((B, M), dtype=torch.bool, device=device)
        for row_i, nm in enumerate(image_names_32k[i0:i1]):
            if nm in gal_name_to_idx:
                self_mask[row_i, gal_name_to_idx[nm]] = True

        tgt_chunk = tgt_embs_32k[i0:i1].to(device, dtype=torch.float32)
        for k in range(4):
            q_k = F.normalize(tgt_chunk[:, k, :], dim=-1)
            sim_a = torch.matmul(q_k, G_ae50[k].T)
            sim_a = sim_a.masked_fill(self_mask, -1e9)
            w_full = F.softmax(sim_a / 0.03, dim=-1)
            y_ret_all[i0:i1, k] = torch.matmul(w_full, G_mos).cpu()

    return y_ret_all


@torch.no_grad()
def extract_or_load_32k_stage1_features(
    model,
    ep_num,
    image_names_32k,
    prompts_32k,
    p_ids_tr,
    p_mask_tr,
    img_embs_train32k_fp16,
    y_ret_32k,
    gt_32k,
    device,
    batch_size=128,
):
    cache_path = f"/home/ovais/QFormer_IQA_TTA/scratch/stage1_32k_features_nocot_ep{ep_num:02d}.pt"
    if os.path.exists(cache_path):
        print(f"[Stage-1 32K Cache] Checking cached 32,269 features for Epoch {ep_num} from {cache_path}...", flush=True)
        cached = torch.load(cache_path, map_location="cpu", weights_only=False)
        if torch.isfinite(cached["t_prompt"]).all() and torch.isfinite(cached["v_qformer"]).all():
            print(f"[Stage-1 32K Cache] Loaded finite 32,269 features for Epoch {ep_num}!", flush=True)
            return cached
        print(f"[Stage-1 32K Cache] Found non-finite values in {cache_path}, re-extracting in fp32...", flush=True)

    t0 = time.time()
    model.eval()
    N = len(image_names_32k)
    print(f"[Stage-1 32K Extract] Encoding {N:,} prompts & Q-Former visual features in fp32 for Epoch {ep_num}...", flush=True)

    # 1. Encode all 32,269 prompts via pre-tokenized `p_ids_tr, p_mask_tr` in fp32
    t_prompt_all = torch.zeros((N, 768), dtype=torch.float32)
    for i0 in range(0, N, 512):
        i1 = min(i0 + 512, N)
        pm = p_mask_tr[i0:i1]
        max_p = max(int(pm.sum(dim=1).max().item()), 4)
        ids_b = p_ids_tr[i0:i1, :max_p].to(device, dtype=torch.long, non_blocking=True)
        msk_b = pm[:, :max_p].to(device, dtype=torch.long, non_blocking=True)
        out = model.model.Qformer.bert(ids_b, attention_mask=msk_b, return_dict=True)
        cls_h = torch.nan_to_num(out.last_hidden_state[:, 0, :].float(), nan=0.0, posinf=0.0, neginf=0.0)
        t_prompt_all[i0:i1] = F.normalize(cls_h, dim=-1, eps=1e-6).cpu()

    # 2. Extract `v_qformer` and `pred_zs` across all 32,269 images in fp32
    v_qformer_all = torch.zeros((N, 768), dtype=torch.float32)
    pred_zs_all = torch.zeros(N, dtype=torch.float32)

    for i0 in range(0, N, batch_size):
        i1 = min(i0 + batch_size, N)
        B = i1 - i0
        img_emb = img_embs_train32k_fp16[i0:i1].to(device, dtype=torch.float32, non_blocking=True)
        pm = p_mask_tr[i0:i1]
        max_p = max(int(pm.sum(dim=1).max().item()), 4)
        p_ids_b = p_ids_tr[i0:i1, :max_p].to(device, dtype=torch.long, non_blocking=True)
        p_mask_b = pm[:, :max_p].to(device, dtype=torch.long, non_blocking=True)
        q_atts = torch.ones((B, 32), dtype=torch.long, device=device)
        mm_mask = torch.cat([q_atts, p_mask_b], dim=1)

        out = model.forward_cached_batch(
            img_emb, p_ids_b, mm_mask, need_l10=False, need_itc=False
        )
        pred_zs_all[i0:i1] = torch.nan_to_num(out["pred_mm"].float(), nan=0.5).cpu()
        mm_clean = torch.nan_to_num(out["mm_mean"].float(), nan=0.0, posinf=0.0, neginf=0.0)
        v_qformer_all[i0:i1] = F.normalize(mm_clean, dim=-1, eps=1e-6).cpu()

    feat_32k = {
        "image_names": image_names_32k,
        "t_prompt": t_prompt_all,
        "v_qformer": v_qformer_all,
        "pred_zs": pred_zs_all,
        "y_ret_ae50_full": y_ret_32k.clone(),
        "gt": gt_32k.clone(),
    }
    torch.save(feat_32k, cache_path)
    print(f"[Stage-1 32K Extract] Saved {cache_path} in {time.time()-t0:.1f}s!", flush=True)
    return feat_32k


def slice_stage1_feat_dict(feat_dict, indices):
    idx_t = torch.as_tensor(indices, dtype=torch.long)
    return {
        "t_prompt": feat_dict["t_prompt"][idx_t].clone(),
        "v_qformer": feat_dict["v_qformer"][idx_t].clone(),
        "pred_zs": feat_dict["pred_zs"][idx_t].clone(),
        "y_ret_ae50_full": feat_dict["y_ret_ae50_full"][idx_t].clone(),
        "gt": feat_dict["gt"][idx_t].clone(),
    }


def train_stage1_metanet_scalable(
    tr_feat,
    va_feat,
    w_mse,
    w_rank,
    w_kl,
    w_mbt,
    seed,
    device,
    epochs=45,
    batch_size=512,
    lr=1.5e-3,
):
    base.set_seed(seed)
    meta_net = base.CleanMetaNet(
        use_shared=False, use_cos_in_gate=False, hidden_dim=128, dropout=0.15, temp=0.65
    ).to(device)
    optimizer = torch.optim.AdamW(meta_net.parameters(), lr=lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    rank_loss_fn = base.PairwiseRankingLoss(margin=0.025)

    N_tr = len(tr_feat["gt"])
    tp_tr = tr_feat["t_prompt"].to(device)
    vq_tr = tr_feat["v_qformer"].to(device)
    yr_tr = tr_feat["y_ret_ae50_full"].to(device)
    gt_tr = tr_feat["gt"].to(device)

    tp_va = va_feat["t_prompt"].to(device)
    vq_va = va_feat["v_qformer"].to(device)
    yr_va = va_feat["y_ret_ae50_full"].to(device)
    gt_va_np = va_feat["gt"].numpy()

    abs_err_tr = torch.abs(yr_tr - gt_tr.unsqueeze(-1))
    abs_err_centered = abs_err_tr - abs_err_tr.mean(dim=0, keepdim=True)
    oracle_prob_tr = F.softmax(-abs_err_centered / 0.02, dim=-1)

    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    best_val_srcc = -2.0
    best_state = {k: v.cpu().clone() for k, v in meta_net.state_dict().items()}
    for _ in range(1, epochs + 1):
        meta_net.train()
        perm = torch.randperm(N_tr, generator=gen, device=device)
        for i0 in range(0, N_tr, batch_size):
            idx = perm[i0 : i0 + batch_size]
            optimizer.zero_grad()
            w_asp, logits, hp, hv, _, y_cos = meta_net(tp_tr[idx], vq_tr[idx])
            y_ret_pure = torch.sum(w_asp * yr_tr[idx], dim=-1)
            y_meta = (1.0 - base.ALPHA_COS) * y_ret_pure + base.ALPHA_COS * y_cos

            loss = torch.tensor(0.0, device=device)
            if w_mse > 0.0:
                loss = loss + w_mse * F.mse_loss(y_meta, gt_tr[idx])
            if w_rank > 0.0:
                loss = loss + w_rank * rank_loss_fn(y_meta, gt_tr[idx])
            if w_kl > 0.0:
                loss = loss + w_kl * F.kl_div(
                    F.log_softmax(logits, dim=-1), oracle_prob_tr[idx], reduction="batchmean"
                )
            if w_mbt > 0.0:
                loss = loss + w_mbt * base.mos_weighted_barlow_twins_loss(
                    hp, hv, gt_tr[idx], lambda_off=0.02
                )

            if not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(meta_net.parameters(), max_norm=5.0)
            optimizer.step()

        scheduler.step()
        meta_net.eval()
        with torch.no_grad():
            w_va, _, _, _, _, y_cos_va = meta_net(tp_va, vq_va)
            y_meta_va = (
                (1.0 - base.ALPHA_COS) * torch.sum(w_va * yr_va, dim=-1)
                + base.ALPHA_COS * y_cos_va
            )
            va_np = y_meta_va.cpu().numpy()
            if not np.isfinite(va_np).all():
                srcc_va = -1.0
            else:
                srcc_va, _ = base.compute_srcc_plcc(va_np, gt_va_np)
                if np.isnan(srcc_va):
                    srcc_va = -1.0
            if srcc_va > best_val_srcc:
                best_val_srcc = float(srcc_va)
                best_state = {k: v.cpu().clone() for k, v in meta_net.state_dict().items()}

    meta_net.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    meta_net.eval()
    return meta_net, best_val_srcc


def run_full32k_and_3k_metanet_for_epoch(
    model,
    ep_num,
    feat_32k,
    gal_indices_in_32k,
    eval_benchmarks,
    galleries_nocot,
    device,
):
    tag_label = f"full32k_epoch_{ep_num:02d}"
    print("\n" + "=" * 120, flush=True)
    print(f"  FULL-32K (N=31,269) & FULL-3K (N=2,600) METANET + STAGE-2 TTA EVALUATION FOR [{tag_label}]", flush=True)
    print("=" * 120, flush=True)

    N_all = len(feat_32k["gt"])
    perm_32k = np.random.RandomState(base.SEED).permutation(N_all)
    tr_32k_idx = perm_32k[: N_all - 1000]
    va_32k_idx = perm_32k[N_all - 1000 :]
    tr_feat_32k = slice_stage1_feat_dict(feat_32k, tr_32k_idx)
    va_feat_32k = slice_stage1_feat_dict(feat_32k, va_32k_idx)

    perm_3k = np.random.RandomState(base.SEED).permutation(len(gal_indices_in_32k))
    gal_idx_arr = np.asarray(gal_indices_in_32k, dtype=np.int64)
    tr_3k_idx = gal_idx_arr[perm_3k[:2600]]
    va_3k_idx = gal_idx_arr[perm_3k[2600:]]
    tr_feat_3k = slice_stage1_feat_dict(feat_32k, tr_3k_idx)
    va_feat_3k = slice_stage1_feat_dict(feat_32k, va_3k_idx)

    bench_tok_batches = {}
    bench_feats = {}
    for ds_idx, ds_label, d_sp, _, _ in eval_benchmarks:
        tb = base.build_prompt_coherent_batches(model, d_sp, seed=base.SEED, ds_idx=ds_idx, max_batch_size=64)
        bench_tok_batches[ds_label] = tb
        bench_feats[ds_label] = base.extract_stage1_features_nocot(
            model, d_sp, tb, galleries_nocot, device, mask_self=False
        )

    s1_rows = []
    metanets_32k = {}
    metanets_3k = {}

    for v_name, wm, wr, wk, wb in STAGE1_VARIANTS_10:
        mn_3k, val_3k = train_stage1_metanet_scalable(
            tr_feat_3k, va_feat_3k, wm, wr, wk, wb, seed=base.SEED, device=device, epochs=60, batch_size=128, lr=1.5e-3
        )
        mn_32k, val_32k = train_stage1_metanet_scalable(
            tr_feat_32k, va_feat_32k, wm, wr, wk, wb, seed=base.SEED, device=device, epochs=40, batch_size=512, lr=1.5e-3
        )
        metanets_3k[v_name] = mn_3k
        metanets_32k[v_name] = mn_32k

        for _, ds_label, d_sp, _, _ in eval_benchmarks:
            bf = bench_feats[ds_label]
            gt_np = d_sp["gt"].numpy()
            pred_zs_np = bf["pred_zs"].numpy()
            zs_s, zs_p = base.compute_srcc_plcc(pred_zs_np, gt_np)

            with torch.no_grad():
                w_3k, _, _, _, _, yc_3k = mn_3k(bf["t_prompt"].to(device), bf["v_qformer"].to(device))
                w_32k, _, _, _, _, yc_32k = mn_32k(bf["t_prompt"].to(device), bf["v_qformer"].to(device))

            y_mg4_3k = (
                (1.0 - base.ALPHA_COS) * (w_3k.cpu() * bf["y_ret_ae50_full"]).sum(dim=-1).numpy()
                + base.ALPHA_COS * yc_3k.cpu().numpy()
            )
            y_mg4_32k = (
                (1.0 - base.ALPHA_COS) * (w_32k.cpu() * bf["y_ret_ae50_full"]).sum(dim=-1).numpy()
                + base.ALPHA_COS * yc_32k.cpu().numpy()
            )

            s_3k, p_3k = base.compute_srcc_plcc(y_mg4_3k, gt_np)
            s_32k, p_32k = base.compute_srcc_plcc(y_mg4_32k, gt_np)

            s0_3k_b25, _ = base.compute_srcc_plcc(0.75 * pred_zs_np + 0.25 * y_mg4_3k, gt_np)
            s0_32k_b25, p0_32k_b25 = base.compute_srcc_plcc(0.75 * pred_zs_np + 0.25 * y_mg4_32k, gt_np)
            s0_32k_b15, _ = base.compute_srcc_plcc(0.85 * pred_zs_np + 0.15 * y_mg4_32k, gt_np)

            s1_rows.append(
                {
                    "ckpt_tag": tag_label,
                    "dataset": ds_label,
                    "variant": v_name,
                    "zs_srcc": round(zs_s, 4),
                    "zs_plcc": round(zs_p, 4),
                    "val_3k_srcc": round(val_3k, 4),
                    "val_32k_srcc": round(val_32k, 4),
                    "ymg4_3k_srcc": round(s_3k, 4),
                    "ymg4_3k_plcc": round(p_3k, 4),
                    "ymg4_32k_srcc": round(s_32k, 4),
                    "ymg4_32k_plcc": round(p_32k, 4),
                    "gain_32k_vs_3k_srcc": round(s_32k - s_3k, 4),
                    "step0_3k_b25_srcc": round(s0_3k_b25, 4),
                    "step0_32k_b15_srcc": round(s0_32k_b15, 4),
                    "step0_32k_b25_srcc": round(s0_32k_b25, 4),
                    "step0_32k_b25_plcc": round(p0_32k_b25, 4),
                    "step0_32k_b25_gain": round(s0_32k_b25 - zs_s, 4),
                }
            )

    df_s1 = pd.DataFrame(s1_rows)
    s1_csv = os.path.join(base.ABL_OUT_DIR, f"stage1_{tag_label}_metanet_32k_vs_3k_pure_ymg4.csv")
    df_s1.to_csv(s1_csv, index=False)
    print(f"\n--- Stage-1 Pure y_MG4: Full-32K (N=31,269) vs Full-3K (N=2,600) [{tag_label}] ---", flush=True)
    print(
        df_s1[
            [
                "dataset",
                "variant",
                "zs_srcc",
                "val_3k_srcc",
                "val_32k_srcc",
                "ymg4_3k_srcc",
                "ymg4_32k_srcc",
                "gain_32k_vs_3k_srcc",
                "step0_3k_b25_srcc",
                "step0_32k_b15_srcc",
                "step0_32k_b25_srcc",
                "step0_32k_b25_gain",
            ]
        ].to_string(index=False),
        flush=True,
    )

    # Save best 32K MetaNets
    torch.save(
        metanets_32k["00_Stage1_Full_4Loss"].state_dict(),
        os.path.join(base.ABL_OUT_DIR, f"metanet_32k_full4loss_{tag_label}.pth"),
    )
    torch.save(
        metanets_32k["09_Stage1_MSE_Plus_Rank"].state_dict(),
        os.path.join(base.ABL_OUT_DIR, f"metanet_32k_mse_plus_rank_{tag_label}.pth"),
    )

    # Stage-2 25-Step TTA using the Full-32K MetaNet (`00_Stage1_Full_4Loss` and also `09_Stage1_MSE_Plus_Rank` prior)
    full_mn_32k = metanets_32k["00_Stage1_Full_4Loss"]
    mserank_mn_32k = metanets_32k["09_Stage1_MSE_Plus_Rank"]
    rank_mn_32k = metanets_32k["06_Stage1_Only_Rank"]

    s2_rows = []
    s2_stepwise_rows = []

    for ds_idx, ds_label, d_sp, _, max_step in eval_benchmarks:
        N_ds = len(d_sp["df"])
        gt_np = d_sp["gt"].numpy()
        tb = bench_tok_batches[ds_label]
        bf = bench_feats[ds_label]

        pred_zs_np = bf["pred_zs"].numpy()
        y_ret_4 = bf["y_ret_ae50_full"]
        t_prompt_all = bf["t_prompt"]
        v_qformer_all = bf["v_qformer"]

        with torch.no_grad():
            w_dev, _, _, _, _, yc_dev = full_mn_32k(t_prompt_all.to(device), v_qformer_all.to(device))
            w_cpu = w_dev.cpu()
            y_cos_np = yc_dev.cpu().numpy()

            w_mr_dev, _, _, _, _, yc_mr_dev = mserank_mn_32k(t_prompt_all.to(device), v_qformer_all.to(device))
            w_mr_cpu = w_mr_dev.cpu()
            y_cos_mr_np = yc_mr_dev.cpu().numpy()

            w_rk_dev, _, _, _, _, yc_rk_dev = rank_mn_32k(t_prompt_all.to(device), v_qformer_all.to(device))
            w_rk_cpu = w_rk_dev.cpu()
            y_cos_rk_np = yc_rk_dev.cpu().numpy()

        # Pure y_MG4 from 32K-trained MetaNets
        y_mg4_np = (1.0 - base.ALPHA_COS) * (w_cpu * y_ret_4).sum(dim=-1).numpy() + base.ALPHA_COS * y_cos_np
        y_mg4_mr_np = (1.0 - base.ALPHA_COS) * (w_mr_cpu * y_ret_4).sum(dim=-1).numpy() + base.ALPHA_COS * y_cos_mr_np
        y_mg4_rk_raw = (1.0 - base.ALPHA_COS) * (w_rk_cpu * y_ret_4).sum(dim=-1).numpy() + base.ALPHA_COS * y_cos_rk_np
        y_mg4_rk_cal = (y_mg4_rk_raw - float(np.mean(y_mg4_rk_raw))) / (float(np.std(y_mg4_rk_raw)) + 1e-8) * (
            float(np.std(pred_zs_np)) + 1e-8
        ) + float(np.mean(pred_zs_np))

        y_prior_np = y_mg4_np.copy()

        y_s0_b25 = 0.75 * pred_zs_np + 0.25 * y_prior_np
        y_s0_b15 = 0.85 * pred_zs_np + 0.15 * y_prior_np
        y_s0_mr_b25 = 0.75 * pred_zs_np + 0.25 * y_mg4_mr_np
        y_s0_rk_b25 = 0.75 * pred_zs_np + 0.25 * y_mg4_rk_cal

        zs_s, zs_p = base.compute_srcc_plcc(pred_zs_np, gt_np)
        s0_b25_s, s0_b25_p = base.compute_srcc_plcc(y_s0_b25, gt_np)
        s0_b15_s, _ = base.compute_srcc_plcc(y_s0_b15, gt_np)
        s0_mr_s, _ = base.compute_srcc_plcc(y_s0_mr_b25, gt_np)
        s0_rk_s, _ = base.compute_srcc_plcc(y_s0_rk_b25, gt_np)
        mg4_s, mg4_p = base.compute_srcc_plcc(y_mg4_np, gt_np)
        mg4_mr_s, mg4_mr_p = base.compute_srcc_plcc(y_mg4_mr_np, gt_np)
        mg4_rk_s, _ = base.compute_srcc_plcc(y_mg4_rk_cal, gt_np)

        print(
            f"\n>>> [{tag_label} | 32K-MetaNet] {ds_label} | ZS={zs_s:.4f}/{zs_p:.4f} | "
            f"yMG4_32K(4Loss)={mg4_s:.4f}/{mg4_p:.4f} | yMG4_32K(MSE+Rank)={mg4_mr_s:.4f}/{mg4_mr_p:.4f} | yMG4_32K(Rank)={mg4_rk_s:.4f} | "
            f"Step0(4Loss b=.25)={s0_b25_s:.4f} ({s0_b25_s-zs_s:+.4f}) | Step0(MSE+Rank b=.25)={s0_mr_s:.4f} ({s0_mr_s-zs_s:+.4f})",
            flush=True,
        )

        for v_name, wd10, witc, wpri, wcos in base.STAGE2_VARIANTS:
            t_v = time.time()
            pure_by_step = run_stage2_loss_variant_tta_all_steps(
                model=model,
                meta_net=full_mn_32k,
                w_cpu=w_cpu,
                y_prior_np=y_prior_np,
                t_prompt_all=t_prompt_all,
                N=N_ds,
                tok_batches=tb,
                w_d10=wd10,
                w_itc=witc,
                w_pri=wpri,
                w_cos=wcos,
                device=device,
                max_step=max_step,
                lr=1e-3,
            )

            s2_stepwise_rows.append(
                {
                    "ckpt_tag": tag_label,
                    "dataset": ds_label,
                    "variant": v_name,
                    "step": 0,
                    "pure_srcc": round(zs_s, 4),
                    "pure_plcc": round(zs_p, 4),
                    "pure_gain_srcc": 0.0,
                    "blend_b25_srcc": round(s0_b25_s, 4),
                    "blend_b25_plcc": round(s0_b25_p, 4),
                    "blend_b25_gain_srcc": round(s0_b25_s - zs_s, 4),
                    "blend_b15_srcc": round(s0_b15_s, 4),
                    "blend_b15_gain_srcc": round(s0_b15_s - zs_s, 4),
                    "blend_mserank_b25_srcc": round(s0_mr_s, 4),
                    "blend_mserank_b25_gain_srcc": round(s0_mr_s - zs_s, 4),
                    "blend_rank_b25_srcc": round(s0_rk_s, 4),
                    "blend_rank_b25_gain_srcc": round(s0_rk_s - zs_s, 4),
                }
            )

            for st in range(1, max_step + 1):
                p_pure = pure_by_step[st]
                ps, pp = base.compute_srcc_plcc(p_pure, gt_np)
                b25_s, b25_p = base.compute_srcc_plcc(0.75 * p_pure + 0.25 * y_prior_np, gt_np)
                b15_s, _ = base.compute_srcc_plcc(0.85 * p_pure + 0.15 * y_prior_np, gt_np)
                bmr_s, _ = base.compute_srcc_plcc(0.75 * p_pure + 0.25 * y_mg4_mr_np, gt_np)
                brk_s, _ = base.compute_srcc_plcc(0.75 * p_pure + 0.25 * y_mg4_rk_cal, gt_np)

                s2_stepwise_rows.append(
                    {
                        "ckpt_tag": tag_label,
                        "dataset": ds_label,
                        "variant": v_name,
                        "step": st,
                        "pure_srcc": round(ps, 4),
                        "pure_plcc": round(pp, 4),
                        "pure_gain_srcc": round(ps - zs_s, 4),
                        "blend_b25_srcc": round(b25_s, 4),
                        "blend_b25_plcc": round(b25_p, 4),
                        "blend_b25_gain_srcc": round(b25_s - zs_s, 4),
                        "blend_b15_srcc": round(b15_s, 4),
                        "blend_b15_gain_srcc": round(b15_s - zs_s, 4),
                        "blend_mserank_b25_srcc": round(bmr_s, 4),
                        "blend_mserank_b25_gain_srcc": round(bmr_s - zs_s, 4),
                        "blend_rank_b25_srcc": round(brk_s, 4),
                        "blend_rank_b25_gain_srcc": round(brk_s - zs_s, 4),
                    }
                )

            rec = {
                "ckpt_tag": tag_label,
                "dataset": ds_label,
                "variant": v_name,
                "zs_srcc": round(zs_s, 4),
                "zs_plcc": round(zs_p, 4),
                "ymg4_32k_4loss_srcc": round(mg4_s, 4),
                "ymg4_32k_mserank_srcc": round(mg4_mr_s, 4),
                "ymg4_32k_rank_srcc": round(mg4_rk_s, 4),
                "step0_b25_srcc": round(s0_b25_s, 4),
                "step0_mserank_b25_srcc": round(s0_mr_s, 4),
                "step0_rank_b25_srcc": round(s0_rk_s, 4),
            }

            for st in (1, 5, 10, 15, 20, 25):
                p_pure = pure_by_step[st]
                ps, pp = base.compute_srcc_plcc(p_pure, gt_np)
                bs25, bp25 = base.compute_srcc_plcc(0.75 * p_pure + 0.25 * y_prior_np, gt_np)
                bsmr, bpmr = base.compute_srcc_plcc(0.75 * p_pure + 0.25 * y_mg4_mr_np, gt_np)
                bsrk, _ = base.compute_srcc_plcc(0.75 * p_pure + 0.25 * y_mg4_rk_cal, gt_np)

                rec[f"pure_s{st}_srcc"] = round(ps, 4)
                rec[f"pure_s{st}_plcc"] = round(pp, 4)
                rec[f"blend_s{st}_srcc"] = round(bs25, 4)
                rec[f"blend_s{st}_plcc"] = round(bp25, 4)
                rec[f"blend_mserank_s{st}_srcc"] = round(bsmr, 4)
                rec[f"blend_mserank_s{st}_plcc"] = round(bpmr, 4)
                rec[f"blend_rank_s{st}_srcc"] = round(bsrk, 4)

            rec["pure_s5_gain_srcc"] = round(rec["pure_s5_srcc"] - zs_s, 4)
            rec["pure_s25_gain_srcc"] = round(rec["pure_s25_srcc"] - zs_s, 4)
            rec["blend_s5_gain_srcc"] = round(rec["blend_s5_srcc"] - zs_s, 4)
            rec["blend_s25_gain_srcc"] = round(rec["blend_s25_srcc"] - zs_s, 4)
            rec["blend_mserank_s25_gain_srcc"] = round(rec["blend_mserank_s25_srcc"] - zs_s, 4)

            s2_rows.append(rec)
            print(
                f"  [{v_name:<22}] "
                f"Pure@5={rec['pure_s5_srcc']:.4f} ({rec['pure_s5_gain_srcc']:+.4f}) | "
                f"Pure@25={rec['pure_s25_srcc']:.4f} ({rec['pure_s25_gain_srcc']:+.4f}) | "
                f"Blend(4Loss)@25={rec['blend_s25_srcc']:.4f} ({rec['blend_s25_gain_srcc']:+.4f}) | "
                f"Blend(MSE+Rank)@25={rec['blend_mserank_s25_srcc']:.4f} ({rec['blend_mserank_s25_gain_srcc']:+.4f}) | "
                f"Blend(Rank)@25={rec['blend_rank_s25_srcc']:.4f} ({rec['blend_rank_s25_srcc']-zs_s:+.4f}) "
                f"[{time.time()-t_v:.1f}s]",
                flush=True,
            )

    df_s2 = pd.DataFrame(s2_rows)
    df_s2_steps = pd.DataFrame(s2_stepwise_rows)
    df_s2.to_csv(os.path.join(base.ABL_OUT_DIR, f"stage2_{tag_label}_metanet32k_pure_ymg4.csv"), index=False)
    df_s2_steps.to_csv(
        os.path.join(base.ABL_OUT_DIR, f"stage2_{tag_label}_metanet32k_pure_ymg4_all25steps.csv"), index=False
    )
    return df_s1, df_s2, df_s2_steps


def main():
    t0 = time.time()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("=" * 120, flush=True)
    print(f"FULL-32K (N=32,269) & FULL-3K (N=3,000) METANET TRAINING (PURE y_MG4) + STAGE-2 TTA | {device}", flush=True)
    print("=" * 120, flush=True)

    nocot_evalmi_emb = torch.load(base.NOCOT_EVALMI_EMB_PT, map_location="cpu", weights_only=False)
    nocot_cross_emb = torch.load(base.NOCOT_CROSS_EMB_PT, map_location="cpu", weights_only=False)
    qdesc_map, _ = base.load_evalmi_nocot_desc_map(base.NOCOT_EVALMI_CSV)

    df_train_full = pd.read_csv(f"{base.EVALMI_SPLIT_DIR}/evalmi_train_full_gen_responses_PT1.csv")
    df_train_full.columns = df_train_full.columns.str.strip()
    df_train_full = df_train_full.dropna(subset=["gt_score"]).reset_index(drop=True)
    df_train_full["image_name"] = df_train_full["image_name"].astype(str).str.strip()
    df_train_full = df_train_full[df_train_full["image_name"].isin(nocot_evalmi_emb)].reset_index(drop=True)
    df_train_full["prompt"] = df_train_full["prompt"].fillna("").astype(str)

    image_names_32k = df_train_full["image_name"].tolist()
    prompts_32k = df_train_full["prompt"].tolist()
    gt_32k = torch.tensor(df_train_full["gt_score"].astype(float).values, dtype=torch.float32)
    tgt_embs_32k = torch.stack([nocot_evalmi_emb[nm].float() for nm in image_names_32k], dim=0)

    gal_base = torch.load(base.GALLERY_CACHE_PT, map_location="cpu", weights_only=False)
    galleries_nocot = base.build_nocot_3000_gallery(gal_base, nocot_evalmi_emb, device)
    gal_name_set = set(galleries_nocot["gal_name_to_idx"].keys())
    gal_indices_in_32k = [i for i, nm in enumerate(image_names_32k) if nm in gal_name_set]
    print(f"[Data] Full EvalMI-Train N={len(image_names_32k):,} | Gallery subset matched in 32K: {len(gal_indices_in_32k):,}", flush=True)

    # Compute 32,269 Leave-One-Out Softmax gallery retrievals once
    t_ret = time.time()
    y_ret_32k = compute_32k_gallery_retrieval(image_names_32k, tgt_embs_32k, galleries_nocot, device)
    print(f"[Retrieval] Computed 32,269 x 4 Leave-One-Out Softmax gallery retrievals in {time.time()-t_ret:.2f}s!", flush=True)
    del tgt_embs_32k
    gc.collect()

    # Load cached 32K ViT features & pre-tokenize 32K prompts
    base.set_seed(base.SEED)
    model = base.Layer10TappedQFormer(device=device, tap_layer=base.TAP_LAYER, keep_vit=False).to(device)
    img_embs_train32k_fp16 = base.get_or_extract_train32k_vit_features(df_train_full, model, device)

    tok_p = model.model.tokenizer(
        prompts_32k, return_tensors="pt", padding="max_length", truncation=True, max_length=96
    )
    p_ids_tr = tok_p.input_ids.to(torch.int32)
    p_mask_tr = tok_p.attention_mask.to(torch.uint8)
    del tok_p
    gc.collect()

    cross_vit_cache = torch.load(base.CROSS_VIT_CACHE_PT, map_location="cpu", weights_only=False)
    aghi_800 = base.build_cross_800_nocot_data_dict(base.AGHI_NOCOT_CSV, cross_vit_cache, nocot_cross_emb)
    a20k_800 = base.build_cross_800_nocot_data_dict(base.A20K_NOCOT_CSV, cross_vit_cache, nocot_cross_emb)
    qeval_800 = base.build_cross_800_nocot_data_dict(base.QEVAL_NOCOT_CSV, cross_vit_cache, nocot_cross_emb)
    del cross_vit_cache
    gc.collect()

    eval_benchmarks = [
        (0, "AGHI-QA (800)", aghi_800, 5, 25),
        (1, "AGIQA-20K (800)", a20k_800, 5, 25),
        (2, "Q-Eval (800)", qeval_800, 5, 25),
    ]

    all_s1, all_s2, all_steps = [], [], []
    for ep_num in (2, 6):
        tag_label = f"full32k_epoch_{ep_num:02d}"
        s1_csv = os.path.join(base.ABL_OUT_DIR, f"stage1_{tag_label}_metanet_32k_vs_3k_pure_ymg4.csv")
        s2_csv = os.path.join(base.ABL_OUT_DIR, f"stage2_{tag_label}_metanet32k_pure_ymg4.csv")
        st_csv = os.path.join(base.ABL_OUT_DIR, f"stage2_{tag_label}_metanet32k_pure_ymg4_all25steps.csv")
        if os.path.exists(s1_csv) and os.path.exists(s2_csv) and os.path.exists(st_csv):
            print(f"\n[Resume] Found completed Stage-1 & Stage-2 CSVs for [{tag_label}], loading directly...", flush=True)
            all_s1.append(pd.read_csv(s1_csv))
            all_s2.append(pd.read_csv(s2_csv))
            all_steps.append(pd.read_csv(st_csv))
            continue

        ckpt_p = os.path.join(base.EPOCH_CKPT_DIR, f"epoch_{ep_num:02d}.pth")
        model.load_layer10_ckpt(ckpt_p)

        feat_32k = extract_or_load_32k_stage1_features(
            model,
            ep_num,
            image_names_32k,
            prompts_32k,
            p_ids_tr,
            p_mask_tr,
            img_embs_train32k_fp16,
            y_ret_32k,
            gt_32k,
            device,
            batch_size=128,
        )

        df_s1, df_s2, df_steps = run_full32k_and_3k_metanet_for_epoch(
            model,
            ep_num,
            feat_32k,
            gal_indices_in_32k,
            eval_benchmarks,
            galleries_nocot,
            device,
        )
        all_s1.append(df_s1)
        all_s2.append(df_s2)
        all_steps.append(df_steps)

    pd.concat(all_s1, ignore_index=True).to_csv(
        os.path.join(base.ABL_OUT_DIR, "stage1_metanet_32k_vs_3k_pure_ymg4_ep02_ep06.csv"), index=False
    )
    pd.concat(all_s2, ignore_index=True).to_csv(
        os.path.join(base.ABL_OUT_DIR, "stage2_metanet32k_pure_ymg4_ep02_ep06.csv"), index=False
    )
    pd.concat(all_steps, ignore_index=True).to_csv(
        os.path.join(base.ABL_OUT_DIR, "stage2_metanet32k_pure_ymg4_all25steps_ep02_ep06.csv"), index=False
    )

    print("\n" + "=" * 120, flush=True)
    print(f"✓ COMPLETED FULL-32K & FULL-3K METANET + STAGE-2 TTA EVALUATION IN {(time.time()-t0)/60.0:.2f} MIN!", flush=True)
    print("=" * 120, flush=True)


if __name__ == "__main__":
    main()
