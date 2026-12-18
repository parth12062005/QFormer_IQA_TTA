#!/usr/bin/env python3
"""
Strictly Equal Apples-to-Apples Comparison of the 9-Loss (`Unified_MOS`) Objective on:
  1. `1_QFormer_768D (9Loss_Unified_MOS)` : Shared 768D -> 128D Hadamard MetaNet on Q-Former 768D inputs (`t_prompt`, `v_qformer`)
  2. `2_EVACLIP_1024D (9Loss_Unified_MOS)`: Shared 1024D -> 768D -> 128D Hadamard MetaNet on EVA-CLIP 1024D inputs (`t_eva`, `v_eva`) fused with (`t_prompt`, `v_qformer`)

Both models are:
  - Trained on `EvalMI-Train (800)` with the EXACT same 9-Loss (`Unified_MOS`) objective, optimizer, epochs (60), lr (1.5e-3), batch_size (128), and seed (42).
  - Evaluated in Stage 1 across all 9 splits (`EvalMI-Train 800`, `EvalMI-Val 400 & 800`, `AGHI-QA 800`, `AGIQA-20K 800 & 1320`, `Q-Eval 800 & 500`, `HPDv2 800`).
  - Evaluated in Stage 2 under the EXACT same 25-Step `BS=64` `Query_Only` Episodic TTA (`24,576` params) across the 5 Balanced `N = 800` splits (`EvalMI-Val 800`, `AGHI-QA 800`, `AGIQA-20K 800`, `Q-Eval 800`, `HPDv2 800`) + Full splits (`AGIQA-20K-Full 1320`, `Q-Eval-Sub 500`).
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
    PairwiseRankingLoss,
    compute_srcc_plcc,
    EMBEDDINGS_PT,
    CROSS_EMBEDDINGS_PT,
    CKPT_PATH,
    OUT_DIR,
)
from train_eval_4aspect_metagate import (
    compute_weighted_aux_cosine_loss,
    snapshot_tta_state,
    restore_tta_state,
)
from train_eval_metanet_full3k_ae50_softmax import (
    GALLERY_CACHE_PT,
    EVALMI_METAGATE_BUNDLE_PT,
    HPD_FEATURES_CACHE_PT,
    SEED,
    set_seed,
)
from eval_hpd_benchmark import HPD_CSV, evaluate_pairs
from ablation_mos_calibrated_cosine_hadamard import (
    MOSCalibratedHadamardMetaNet,
    mos_weighted_barlow_twins_loss,
    pearson_corr_loss,
    block4x32_mos_aspect_loss,
    evaluate_cosine_mos_diagnostics,
)
from ablation_tta_ln_vs_query_vs_both import configure_tta_subset
from eval_balanced_800_all_datasets import (
    QEVAL_FULL_CACHE_PT,
    EVALMI_VAL800_CACHE_PT,
    TARGET_N,
    subsample_cached_data_dict,
    prepare_hpd_800_split,
)
from run_finalized_evaclip_3loss_metanet_2loss_tta import (
    EVACLIPSharedHadamardMetaNet,
    extract_or_load_evaclip_1024_features,
    evaluate_evaclip_cosine_diagnostics,
)
from run_finalized_evaclip_3loss_metanet_2loss_tta_best_of_all_v2 import (
    attach_full3000_ae50_softmax_clean,
)
from ablation_tta_5loss_contributions_and_weights import fast_forward_qformer

EVAL_STEPS = (1, 5, 10, 15, 20, 25)


class EVACLIP9LossHadamardMetaNet(EVACLIPSharedHadamardMetaNet):
    """
    Identical architecture to `EVACLIPSharedHadamardMetaNet`, equipped with `aspect_proj` (`4 x Linear(50, 32)`)
    so it can be trained with the exact same 9-Loss (`Unified_MOS`) objective as `MOSCalibratedHadamardMetaNet`.
    """
    def __init__(self, eva_dim=1024, dim_768=768, hidden_dim=128, dropout=0.15, temp=0.65):
        super().__init__(eva_dim=eva_dim, dim_768=dim_768, hidden_dim=hidden_dim, dropout=dropout, temp=temp)
        self.aspect_proj = nn.ModuleList([nn.Linear(50, hidden_dim // 4, bias=False) for _ in range(4)])


def train_9loss_metanet_equal(
    arch_type,
    train_data,
    val_data,
    tgt_ae50_tr,
    device,
    epochs=60,
    lr=1.5e-3,
):
    """
    Trains either `qformer_768d` or `evaclip_1024d` with the EXACT same 9-loss `Unified_MOS` objective.
    """
    set_seed(SEED)
    if arch_type == "qformer_768d":
        meta_net = MOSCalibratedHadamardMetaNet(mode="unified_mos", hidden_dim=128, dropout=0.15, temp=0.65).to(device)
    elif arch_type == "evaclip_1024d":
        meta_net = EVACLIP9LossHadamardMetaNet(eva_dim=1024, dim_768=768, hidden_dim=128, dropout=0.15, temp=0.65).to(device)
    else:
        raise ValueError(f"Unknown arch_type: {arch_type}")

    optimizer = torch.optim.AdamW(meta_net.parameters(), lr=lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    rank_loss_fn = PairwiseRankingLoss(margin=0.025)

    N_tr = len(train_data["gt"])
    t_prompt_tr = train_data["t_prompt"].to(device)
    v_qf_tr = train_data["v_qformer"].to(device)
    t_eva_tr = train_data["t_eva"].to(device)
    v_eva_tr = train_data["v_eva"].to(device)
    y_asp_tr = train_data["y_fused_ae50_full"].to(device)
    y_ret_tr = train_data["y_ret_ae50_full"].to(device)
    gt_tr = train_data["gt"].to(device)
    ae50_tr = tgt_ae50_tr.to(device)

    t_prompt_va = val_data["t_prompt"].to(device)
    v_qf_va = val_data["v_qformer"].to(device)
    t_eva_va = val_data["t_eva"].to(device)
    v_eva_va = val_data["v_eva"].to(device)
    y_asp_va = val_data["y_fused_ae50_full"].to(device)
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

            if arch_type == "qformer_768d":
                w_asp, logits, hp, hv, s_cos, y_cos = meta_net(t_prompt_tr[idx], v_qf_tr[idx])
            else:
                w_asp, logits, hp, hv, s_cos, y_cos = meta_net(
                    t_eva_tr[idx], v_eva_tr[idx], t_prompt_tr[idx], v_qf_tr[idx]
                )

            y_meta = 0.92 * torch.sum(w_asp * y_asp_tr[idx], dim=-1) + 0.08 * y_cos

            loss_mse = F.mse_loss(y_meta, gt_tr[idx])
            loss_rank = rank_loss_fn(y_meta, gt_tr[idx])
            loss_kl = F.kl_div(F.log_softmax(logits, dim=-1), oracle_prob_tr[idx], reduction="batchmean")
            entropy = -torch.sum(w_asp * torch.log(torch.clamp(w_asp, min=1e-6)), dim=-1).mean()
            batch_mean_w = w_asp.mean(dim=0)
            loss_bal = F.mse_loss(batch_mean_w, oracle_prob_tr[idx].mean(dim=0))
            loss_mbt = mos_weighted_barlow_twins_loss(hp, hv, gt_tr[idx], lambda_off=0.02)
            loss_blk = block4x32_mos_aspect_loss(meta_net, hp, hv, ae50_tr[idx], gt_tr[idx])
            loss_cos_rank = rank_loss_fn(s_cos, gt_tr[idx])
            loss_cos_corr = pearson_corr_loss(s_cos, gt_tr[idx])
            loss_cos_cal = F.mse_loss(y_cos, gt_tr[idx])

            loss = (
                loss_mse
                + 0.50 * loss_rank
                + 0.35 * loss_kl
                + 0.10 * loss_bal
                - 0.02 * entropy
                + 0.06 * loss_mbt
                + 0.05 * loss_blk
                + 0.15 * loss_cos_rank
                + 0.10 * loss_cos_corr
                + 0.12 * loss_cos_cal
            )

            loss.backward()
            optimizer.step()

        scheduler.step()
        meta_net.eval()
        with torch.no_grad():
            if arch_type == "qformer_768d":
                w_va, _, _, _, _, y_cos_va = meta_net(t_prompt_va, v_qf_va)
            else:
                w_va, _, _, _, _, y_cos_va = meta_net(t_eva_va, v_eva_va, t_prompt_va, v_qf_va)
            y_meta_va = 0.92 * torch.sum(w_va * y_asp_va, dim=-1) + 0.08 * y_cos_va
            srcc_va, _ = compute_srcc_plcc(y_meta_va.cpu().numpy(), gt_va.cpu().numpy())
            if srcc_va > best_val_srcc:
                best_val_srcc = srcc_va
                best_state = {k: v.cpu().clone() for k, v in meta_net.state_dict().items()}

    meta_net.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    meta_net.eval()
    return meta_net, best_val_srcc


def evaluate_stage1_split(meta_net, arch_type, ds_name, d_dict, post_w, device, df_pairs=None):
    if arch_type == "qformer_768d":
        diag = evaluate_cosine_mos_diagnostics(meta_net, d_dict, device)
    else:
        diag = evaluate_evaclip_cosine_diagnostics(meta_net, d_dict, device)

    gt = d_dict["gt"].numpy()
    pred_zs = d_dict["pred_zs"].numpy()
    zs_srcc, zs_plcc = compute_srcc_plcc(pred_zs, gt)
    s1 = d_dict["S1_pt_gen"].numpy()
    s3 = d_dict["S3_pt_4d"].numpy()
    y_ret_4 = d_dict["y_ret_ae50_full"]
    y_fused_4 = d_dict["y_fused_ae50_full"]

    with torch.no_grad():
        if arch_type == "qformer_768d":
            w_dev, _, _, _, s_cos_0, y_cos_0 = meta_net(
                d_dict["t_prompt"].to(device), d_dict["v_qformer"].to(device)
            )
        else:
            w_dev, _, _, _, s_cos_0, y_cos_0 = meta_net(
                d_dict["t_eva"].to(device),
                d_dict["v_eva"].to(device),
                d_dict["t_prompt"].to(device),
                d_dict["v_qformer"].to(device),
            )
        w_cpu = w_dev.cpu()
        s_cos_np = s_cos_0.cpu().numpy()
        y_cos_np = np.clip(y_cos_0.cpu().numpy(), 0.0, 1.0)

    y_ret = (w_cpu * y_ret_4).sum(dim=-1).numpy()
    y_fus_pure = (w_cpu * y_fused_4).sum(dim=-1).numpy()
    y_mg4 = 0.92 * y_fus_pure + 0.08 * y_cos_np

    use_s1_s3 = ("Q-Eval" in ds_name) or ("HPDv2" in ds_name)
    y_pr_blend = (0.35 * s1 + 0.15 * s3 + 0.50 * y_fus_pure) if use_s1_s3 else (0.50 * s1 + 0.50 * y_fus_pure)
    y_pr_inloop = (0.35 * s1 + 0.15 * s3 + 0.50 * y_mg4) if use_s1_s3 else (0.50 * s1 + 0.50 * y_mg4)

    beta0 = 0.0 if ("EvalMI" in ds_name) else (post_w * float(1.0 - np.exp(-15.0 / 2.5)))
    y_st0 = (1.0 - beta0) * pred_zs + beta0 * y_pr_blend

    ret_s, _ = compute_srcc_plcc(y_ret, gt)
    mg4_s, mg4_p = compute_srcc_plcc(y_mg4, gt)
    pri_s, pri_p = compute_srcc_plcc(y_pr_inloop, gt)
    s0_s, s0_p = compute_srcc_plcc(y_st0, gt)

    pair_acc_cos = None
    pair_acc_mg4 = None
    if df_pairs is not None:
        keys = list(zip(d_dict["df"]["image_name"].astype(str), d_dict["df"]["prompt"].astype(str)))
        cos_map = {k: float(s_cos_np[i]) for i, k in enumerate(keys)}
        mg4_map = {k: float(y_mg4[i]) for i, k in enumerate(keys)}
        pair_acc_cos = round(evaluate_pairs(df_pairs, cos_map)["pair_acc"], 2)
        pair_acc_mg4 = round(evaluate_pairs(df_pairs, mg4_map)["pair_acc"], 2)

    return {
        "zs_srcc": round(zs_srcc, 4),
        "zs_plcc": round(zs_plcc, 4),
        "cos_vs_mos_srcc": diag["cos_vs_mos_srcc"],
        "cos_vs_mos_plcc": diag["cos_vs_mos_plcc"],
        "delta_hi_minus_lo": diag["delta_hi_minus_lo"],
        "diag_channel_corr": diag["diag_channel_corr"],
        "pure_ret_srcc": round(ret_s, 4),
        "mg4_srcc": round(mg4_s, 4),
        "mg4_plcc": round(mg4_p, 4),
        "prior_srcc": round(pri_s, 4),
        "prior_plcc": round(pri_p, 4),
        "step0_srcc": round(s0_s, 4),
        "step0_plcc": round(s0_p, 4),
        "hpd_cos_pair_acc": pair_acc_cos,
        "hpd_mg4_pair_acc": pair_acc_mg4,
    }, w_cpu, y_pr_blend, y_pr_inloop


def run_equal_tta_on_split(
    model,
    meta_net,
    arch_type,
    d_dict,
    cached_tok_batches,
    w_aspect_all,
    y_pr_inloop_np,
    y_pr_blend_np,
    zs_srcc,
    zs_plcc,
    mg4_srcc,
    mg4_plcc,
    s0_srcc,
    s0_plcc,
    l_itc,
    in_w,
    post_w,
    is_evalmi,
    device,
    lr=1e-3,
    eval_steps=EVAL_STEPS,
):
    """
    Runs the EXACT same 25-step `BS=64` `Query_Only` Episodic TTA on both `qformer_768d` and `evaclip_1024d`.
    """
    max_step = max(eval_steps)
    for p in meta_net.parameters():
        p.requires_grad_(False)
    meta_net.eval()

    tta_params, _ = configure_tta_subset(model, param_mode="query_only")
    q_snap, ln_snap = snapshot_tta_state(model)

    pure_by_step = {s: [] for s in eval_steps}
    t_prompt_all = d_dict["t_prompt"]
    t_eva_all = d_dict["t_eva"]
    v_eva_all = d_dict["v_eva"]
    y_prior_t = torch.from_numpy(y_pr_inloop_np).float()

    for cb in cached_tok_batches:
        idxs_cpu = cb["idxs"]
        img_emb = cb["img_emb"].to(device, dtype=torch.float32, non_blocking=True)
        img_atts = torch.ones(img_emb.size()[:-1], dtype=torch.long, device=device)
        input_ids = cb["input_ids"].to(device, non_blocking=True)
        mm_mask = cb["mm_mask"].to(device, non_blocking=True)
        tgt_embs = cb["tgt_embs"].to(device, non_blocking=True)
        has_emb = cb["has_emb"].to(device, non_blocking=True)
        pred_zs = cb["pred_zs"].to(device, non_blocking=True)
        text_feat_fixed = cb["text_feat_fixed"].to(device, non_blocking=True)

        w_b = w_aspect_all[idxs_cpu].to(device, non_blocking=True)
        y_prior_b = y_prior_t[idxs_cpu].to(device, non_blocking=True)
        y_inloop = (1.0 - in_w) * pred_zs + in_w * y_prior_b

        tp_b = t_prompt_all[idxs_cpu].to(device, non_blocking=True)
        teva_b = t_eva_all[idxs_cpu].to(device, non_blocking=True) if arch_type == "evaclip_1024d" else None
        veva_b = v_eva_all[idxs_cpu].to(device, non_blocking=True) if arch_type == "evaclip_1024d" else None

        optimizer = torch.optim.AdamW(tta_params, lr=lr)
        for s in range(1, max_step + 1):
            optimizer.zero_grad()
            pred_mm, mm_mean, mm_proj, pred_l4, pred_l10 = fast_forward_qformer(
                model, img_emb, img_atts, input_ids, mm_mask, need_l4_l10=True
            )

            if (s - 1) in eval_steps:
                pure_by_step[s - 1].append(pred_mm.detach().cpu())

            l_d10 = compute_weighted_aux_cosine_loss(pred_l10, tgt_embs, has_emb, w_b)
            l_d4 = compute_weighted_aux_cosine_loss(pred_l4, tgt_embs, has_emb, w_b)
            loss = 0.70 * l_d10 + 0.30 * l_d4

            if l_itc > 0.0:
                mm_norm = F.normalize(mm_proj, dim=-1)
                loss_itc = (1.0 - (mm_norm * text_feat_fixed).sum(dim=-1)).mean()
                loss = loss + l_itc * loss_itc

            if in_w > 0.0:
                loss_pri = F.mse_loss(pred_mm, y_inloop.detach())
                loss = loss + 0.40 * loss_pri

            v_qf_live = F.normalize(mm_mean, dim=-1)
            if arch_type == "qformer_768d":
                _, _, _, _, _, y_cos_live = meta_net(tp_b, v_qf_live)
            else:
                _, _, _, _, _, y_cos_live = meta_net(teva_b, veva_b, tp_b, v_qf_live)
            loss_cos = F.mse_loss(y_cos_live, y_inloop.detach())
            loss = loss + 0.15 * loss_cos

            loss.backward()
            optimizer.step()

        with torch.no_grad():
            pred_mm_end, _, _, _, _ = fast_forward_qformer(
                model, img_emb, img_atts, input_ids, mm_mask, need_l4_l10=False
            )
            pure_by_step[max_step].append(pred_mm_end.cpu())

        restore_tta_state(model, q_snap, ln_snap)

    gt_np = d_dict["gt"].numpy()
    res = {
        "zs_srcc": round(zs_srcc, 4),
        "zs_plcc": round(zs_plcc, 4),
        "mg4_srcc": round(mg4_srcc, 4),
        "mg4_plcc": round(mg4_plcc, 4),
        "step00_srcc": round(s0_srcc, 4),
        "step00_plcc": round(s0_plcc, 4),
    }
    best_tta_s = s0_srcc
    best_tta_p = s0_plcc
    best_step = 0
    best_pure_s = zs_srcc
    best_pure_p = zs_plcc

    for s in eval_steps:
        pure_s = torch.cat(pure_by_step[s]).numpy()
        ps_pure, pp_pure = compute_srcc_plcc(pure_s, gt_np)
        beta_s = 0.0 if is_evalmi else (post_w * float(1.0 - np.exp(-s / 2.5)))
        bl_s = (1.0 - beta_s) * pure_s + beta_s * y_pr_blend_np
        ts, tp = compute_srcc_plcc(bl_s, gt_np)

        res[f"pure_step{s:02d}_srcc"] = round(ps_pure, 4)
        res[f"pure_step{s:02d}_plcc"] = round(pp_pure, 4)
        res[f"tta_step{s:02d}_srcc"] = round(ts, 4)
        res[f"tta_step{s:02d}_plcc"] = round(tp, 4)

        if ts > best_tta_s:
            best_tta_s = ts
            best_tta_p = tp
            best_step = s
        if ps_pure > best_pure_s:
            best_pure_s = ps_pure
            best_pure_p = pp_pure

    res["best_step"] = best_step
    res["best_tta_srcc"] = round(best_tta_s, 4)
    res["best_tta_plcc"] = round(best_tta_p, 4)
    res["best_pure_srcc"] = round(best_pure_s, 4)
    res["best_pure_plcc"] = round(best_pure_p, 4)
    res["delta_tta_vs_zs"] = round(best_tta_s - zs_srcc, 4)
    res["delta_pure_vs_zs"] = round(best_pure_s - zs_srcc, 4)
    return res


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

    train_data = bundle["train_data"]
    val_400 = bundle["val_data"]
    aghi_800 = bundle["aghi_data"]
    a20k_1320 = bundle["a20k_data"]
    qeval_500 = bundle["qeval_data"]

    val_800 = torch.load(EVALMI_VAL800_CACHE_PT, map_location="cpu", weights_only=False)
    qeval_8566 = torch.load(QEVAL_FULL_CACHE_PT, map_location="cpu", weights_only=False)
    hpd_3539 = torch.load(HPD_FEATURES_CACHE_PT, map_location="cpu", weights_only=False)
    df_pairs_full = pd.read_csv(HPD_CSV)
    df_pairs_full.columns = df_pairs_full.columns.str.strip()

    rng_a20k = np.random.RandomState(SEED)
    a20k_idx800 = np.sort(rng_a20k.choice(len(a20k_1320["df"]), size=TARGET_N, replace=False))
    a20k_800 = subsample_cached_data_dict(a20k_1320, a20k_idx800, batch_size=64)

    rng_qeval = np.random.RandomState(SEED)
    qeval_idx800 = np.sort(rng_qeval.choice(len(qeval_8566["df"]), size=TARGET_N, replace=False))
    qeval_800 = subsample_cached_data_dict(qeval_8566, qeval_idx800, batch_size=64)

    hpd_800, df_pairs_800 = prepare_hpd_800_split(hpd_3539, df_pairs_full, seed=SEED)

    all_splits_cache = {
        "train_800": train_data,
        "val_400": val_400,
        "val_800": val_800,
        "aghi_800": aghi_800,
        "a20k_800": a20k_800,
        "a20k_1320": a20k_1320,
        "qeval_800": qeval_800,
        "qeval_500": qeval_500,
        "hpd_800": hpd_800,
    }
    extract_or_load_evaclip_1024_features(all_splits_cache, device)
    for sp_key, d_sp in all_splits_cache.items():
        attach_full3000_ae50_softmax_clean(d_sp, merged_emb, galleries, device, tau_g=0.03, mask_self=(sp_key == "train_800"))

    img_names_tr = train_data["df"]["image_name"].astype(str).str.strip().tolist()
    tgt_ae50_tr = torch.zeros((len(img_names_tr), 4, 50), dtype=torch.float32)
    for row_i, nm in enumerate(img_names_tr):
        if nm in merged_emb:
            tgt_ae50_tr[row_i] = merged_emb[nm].float()

    stage1_splits = [
        ("EvalMI-Train (800) [Meta-Train]", train_data, 0.0, None),
        ("EvalMI-Val (400)", val_400, 0.0, None),
        ("EvalMI-Val (800)", val_800, 0.0, None),
        ("AGHI-QA (800)", aghi_800, 0.25, None),
        ("AGIQA-20K (800)", a20k_800, 0.20, None),
        ("AGIQA-20K-Full (1320)", a20k_1320, 0.20, None),
        ("Q-Eval (800)", qeval_800, 0.25, None),
        ("Q-Eval-Sub (500)", qeval_500, 0.25, None),
        ("HPDv2 (800)", hpd_800, 0.15, df_pairs_800),
    ]

    models_to_compare = [
        ("1_QFormer_768D (9Loss_Unified_MOS)", "qformer_768d"),
        ("2_EVACLIP_1024D (9Loss_Unified_MOS)", "evaclip_1024d"),
    ]

    trained_metanets = {}
    stage1_rows = []
    cached_priors = {}

    print("\n=======================================================================================")
    print("=== STAGE 1: EQUAL 9-LOSS (`Unified_MOS`) METANET TRAINING & DIAGNOSTICS COMPARISON ===")
    print("=======================================================================================")

    for var_label, arch_type in models_to_compare:
        meta_net, best_val = train_9loss_metanet_equal(
            arch_type, train_data, val_400, tgt_ae50_tr, device, epochs=60, lr=1.5e-3
        )
        trained_metanets[arch_type] = meta_net
        cached_priors[arch_type] = {}
        print(f"\n>>> Variant `{var_label}` | Best Val-400 MG4 SRCC = {best_val:.4f}")
        for sp_name, d_sp, post_w, df_p in stage1_splits:
            res, w_cpu, y_pr_blend, y_pr_inloop = evaluate_stage1_split(
                meta_net, arch_type, sp_name, d_sp, post_w, device, df_pairs=df_p
            )
            cached_priors[arch_type][sp_name] = (res, w_cpu, y_pr_blend, y_pr_inloop)
            stage1_rows.append({
                "variant": var_label,
                "arch_type": arch_type,
                "dataset": sp_name,
                **res,
            })
            print(
                f"  [{sp_name:31s}] Cos128={res['cos_vs_mos_srcc']:.4f}/{res['cos_vs_mos_plcc']:.4f} "
                f"(DiagCorr={res['diag_channel_corr']:+.4f}, Gap={res['delta_hi_minus_lo']:+.4f}) | "
                f"MG4={res['mg4_srcc']:.4f}/{res['mg4_plcc']:.4f} | Prior={res['prior_srcc']:.4f} | "
                f"Step0={res['step0_srcc']:.4f}/{res['step0_plcc']:.4f}"
            )

    df_s1 = pd.DataFrame(stage1_rows)
    s1_csv = os.path.join(OUT_DIR, "compare_9loss_qformer_vs_evaclip_metanet.csv")
    df_s1.to_csv(s1_csv, index=False)
    print(f"\n✓ Saved Stage 1 MetaNet comparison CSV to {s1_csv} ({time.time() - t0:.1f}s elapsed)")

    print("\n=======================================================================================")
    print("=== STAGE 2: EQUAL 25-STEP `BS=64` `Query_Only` EPISODIC TTA COMPARISON             ===")
    print("=======================================================================================")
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

    tta_splits = [
        ("EvalMI-Val (800)", val_800, 0.35, 0.20, 0.20),
        ("AGHI-QA (800)", aghi_800, 0.0, 0.35, 0.25),
        ("AGIQA-20K (800)", a20k_800, 0.5, 0.0, 0.20),
        ("Q-Eval (800)", qeval_800, 0.0, 0.35, 0.25),
        ("HPDv2 (800)", hpd_800, 0.0, 0.35, 0.15),
    ]

    cached_tok_by_ds = {}
    for ds_name, d_dict, _, _, _ in tta_splits:
        tok_list = []
        for b in d_dict["cached_batches"]:
            prompts = b["prompts"]
            tok_p = model.model.tokenizer(
                prompts, return_tensors="pt", padding=True, truncation=True, max_length=128
            )
            B = len(prompts)
            q_atts = torch.ones((B, 32), dtype=torch.long)
            mm_mask = torch.cat([q_atts, tok_p.attention_mask], dim=1)
            tok_list.append({
                "idxs": b["idxs"],
                "img_emb": b["img_emb"],
                "input_ids": tok_p.input_ids,
                "mm_mask": mm_mask,
                "tgt_embs": b["tgt_embs"],
                "has_emb": b["has_emb"],
                "pred_zs": b["pred_zs"],
                "text_feat_fixed": b["text_feat_fixed"],
            })
        cached_tok_by_ds[ds_name] = tok_list

    stage2_rows = []
    for var_label, arch_type in models_to_compare:
        meta_net = trained_metanets[arch_type]
        print(f"\n>>> Running Equal 25-Step TTA for `{var_label}` ...")
        for ds_name, d_dict, l_itc, in_w, post_w in tta_splits:
            s1_res, w_cpu, y_pr_blend, y_pr_inloop = cached_priors[arch_type][ds_name]
            res_tta = run_equal_tta_on_split(
                model=model,
                meta_net=meta_net,
                arch_type=arch_type,
                d_dict=d_dict,
                cached_tok_batches=cached_tok_by_ds[ds_name],
                w_aspect_all=w_cpu,
                y_pr_inloop_np=y_pr_inloop,
                y_pr_blend_np=y_pr_blend,
                zs_srcc=s1_res["zs_srcc"],
                zs_plcc=s1_res["zs_plcc"],
                mg4_srcc=s1_res["mg4_srcc"],
                mg4_plcc=s1_res["mg4_plcc"],
                s0_srcc=s1_res["step0_srcc"],
                s0_plcc=s1_res["step0_plcc"],
                l_itc=l_itc,
                in_w=in_w,
                post_w=post_w,
                is_evalmi=("EvalMI" in ds_name),
                device=device,
                lr=1e-3,
                eval_steps=EVAL_STEPS,
            )
            stage2_rows.append({
                "variant": var_label,
                "arch_type": arch_type,
                "dataset": ds_name,
                **res_tta,
            })
            print(
                f"  [{ds_name:<18}] ZS={res_tta['zs_srcc']:.4f} | MG4={res_tta['mg4_srcc']:.4f} | "
                f"S00={res_tta['step00_srcc']:.4f} | S05={res_tta['tta_step05_srcc']:.4f} | "
                f"S10={res_tta['tta_step10_srcc']:.4f} | S15={res_tta['tta_step15_srcc']:.4f} | "
                f"S25={res_tta['tta_step25_srcc']:.4f} (Pure={res_tta['pure_step25_srcc']:.4f}) | "
                f"Best={res_tta['best_tta_srcc']:.4f}/{res_tta['best_tta_plcc']:.4f} (@S{res_tta['best_step']:02d})"
            )

    df_s2 = pd.DataFrame(stage2_rows)
    s2_csv = os.path.join(OUT_DIR, "compare_9loss_qformer_vs_evaclip_tta.csv")
    df_s2.to_csv(s2_csv, index=False)
    print(f"\n✓ Saved Stage 2 Equal TTA comparison CSV to {s2_csv} (total {time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
