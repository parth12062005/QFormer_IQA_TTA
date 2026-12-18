#!/usr/bin/env python3
"""
Final Canonical Two-Stage Pipeline:
  Stage 1 — 4-Loss `MOSCalibratedHadamardMetaNet` on `EvalMI-Train (800)`:
    L_Stage1 = L_MSE(y_meta, y_GT)
             + 0.50 * L_Rank(y_meta, y_GT)
             + 0.35 * L_KL(p_ret || p_oracle^(4))
             + 0.06 * L_MOS_BT(hp, hv, y_GT)
    (Removed: L_Blk4x32, L_Bal, L_Cos_Rank, L_Cos_Corr, L_Cos_Cal, Entropy)
    (Fixed: unclipped `y_cos` consistency between validation and evaluation -> Val-400 MG4 SRCC = 0.8368)

  Stage 2 — 3-Loss `Query_Only` Episodic TTA (`24,576` Trainable Params, `BS=64`, `lr=1e-3`):
    L_Stage2(Q) = 1.00 * L_Desc^(10)(Q; w_i)
                + 0.40 * L_Prior-MSE(Q)
                + 0.15 * L_Cos128-TTA(Q)
    (Removed: L_ITC, L_Desc^(4), Layer-4 head execution, and text_proj execution)
"""

import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import sys
import time
import numpy as np
import pandas as pd
import torch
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
from eval_hpd_benchmark import HPD_CSV
from ablation_mos_calibrated_cosine_hadamard import (
    MOSCalibratedHadamardMetaNet,
    mos_weighted_barlow_twins_loss,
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
from run_finalized_evaclip_3loss_metanet_2loss_tta_best_of_all_v2 import (
    attach_full3000_ae50_softmax_clean,
)

EVAL_STEPS = (1, 5, 10, 15, 20, 25)
ALPHA_COS = 0.08


def train_final_4loss_metanet(train_data, val_data, device, epochs=60, lr=1.5e-3):
    """
    Trains `MOSCalibratedHadamardMetaNet` with strictly the 4 final losses:
      L_Stage1 = 1.00 * L_MSE + 0.50 * L_Rank + 0.35 * L_KL + 0.06 * L_MOS_BT
    """
    set_seed(SEED)
    meta_net = MOSCalibratedHadamardMetaNet(mode="unified_mos", hidden_dim=128, dropout=0.15, temp=0.65).to(device)
    optimizer = torch.optim.AdamW(meta_net.parameters(), lr=lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    rank_loss_fn = PairwiseRankingLoss(margin=0.025)

    N_tr = len(train_data["gt"])
    t_prompt_tr = train_data["t_prompt"].to(device)
    v_qf_tr = train_data["v_qformer"].to(device)
    y_asp_tr = train_data["y_fused_ae50_full"].to(device)
    y_ret_tr = train_data["y_ret_ae50_full"].to(device)
    gt_tr = train_data["gt"].to(device)

    t_prompt_va = val_data["t_prompt"].to(device)
    v_qf_va = val_data["v_qformer"].to(device)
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

            w_asp, logits, hp, hv, s_cos, y_cos = meta_net(t_prompt_tr[idx], v_qf_tr[idx])
            y_fus_pure = torch.sum(w_asp * y_asp_tr[idx], dim=-1)
            y_meta = (1.0 - ALPHA_COS) * y_fus_pure + ALPHA_COS * y_cos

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
            y_fus_va = torch.sum(w_va * y_asp_va, dim=-1)
            y_meta_va = (1.0 - ALPHA_COS) * y_fus_va + ALPHA_COS * y_cos_va
            srcc_va, _ = compute_srcc_plcc(y_meta_va.cpu().numpy(), gt_va.cpu().numpy())
            if srcc_va > best_val_srcc:
                best_val_srcc = srcc_va
                best_state = {k: v.cpu().clone() for k, v in meta_net.state_dict().items()}

    meta_net.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    meta_net.eval()
    return meta_net, best_val_srcc


def evaluate_final_stage1_split(meta_net, ds_name, d_dict, post_w, device):
    diag = evaluate_cosine_mos_diagnostics(meta_net, d_dict, device)
    gt = d_dict["gt"].numpy()
    pred_zs = d_dict["pred_zs"].numpy()
    s1 = d_dict["S1_pt_gen"].numpy()
    s3 = d_dict["S3_pt_4d"].numpy()
    y_ret_4 = d_dict["y_ret_ae50_full"]
    y_fused_4 = d_dict["y_fused_ae50_full"]

    with torch.no_grad():
        w_dev, _, _, _, s_cos_0, y_cos_0 = meta_net(d_dict["t_prompt"].to(device), d_dict["v_qformer"].to(device))
        w_cpu = w_dev.cpu()
        y_cos_np = y_cos_0.cpu().numpy()

    y_ret = (w_cpu * y_ret_4).sum(dim=-1).numpy()
    y_fus_pure = (w_cpu * y_fused_4).sum(dim=-1).numpy()
    y_mg4 = (1.0 - ALPHA_COS) * y_fus_pure + ALPHA_COS * y_cos_np

    use_s1_s3 = ("Q-Eval" in ds_name) or ("HPDv2" in ds_name)
    y_pr_blend = (0.35 * s1 + 0.15 * s3 + 0.50 * y_fus_pure) if use_s1_s3 else (0.50 * s1 + 0.50 * y_fus_pure)
    y_pr_inloop = (0.35 * s1 + 0.15 * s3 + 0.50 * y_mg4) if use_s1_s3 else (0.50 * s1 + 0.50 * y_mg4)

    beta0 = 0.0 if ("EvalMI" in ds_name) else (post_w * float(1.0 - np.exp(-15.0 / 2.5)))
    y_st0 = (1.0 - beta0) * pred_zs + beta0 * y_pr_blend

    ret_s, _ = compute_srcc_plcc(y_ret, gt)
    pf_s, pf_p = compute_srcc_plcc(y_fus_pure, gt)
    mg4_s, mg4_p = compute_srcc_plcc(y_mg4, gt)
    pri_s, pri_p = compute_srcc_plcc(y_pr_inloop, gt)
    s0_s, s0_p = compute_srcc_plcc(y_st0, gt)

    return {
        "cos128_srcc": diag["cos_vs_mos_srcc"],
        "cos128_plcc": diag["cos_vs_mos_plcc"],
        "diag_corr": diag["diag_channel_corr"],
        "gap_hi_lo": diag["delta_hi_minus_lo"],
        "pure_ret_srcc": round(ret_s, 4),
        "pure_fus_srcc": round(pf_s, 4),
        "mg4_srcc": round(mg4_s, 4),
        "mg4_plcc": round(mg4_p, 4),
        "prior_srcc": round(pri_s, 4),
        "prior_plcc": round(pri_p, 4),
        "step0_srcc": round(s0_s, 4),
        "step0_plcc": round(s0_p, 4),
    }


def fast_forward_qformer_l10_only(model, img_emb, img_atts, input_ids, mm_mask, need_l10=True):
    """
    Forward pass through Q-Former executing ONLY Layer-10 description head (no Layer-4 head, no text_proj).
    """
    B = img_emb.size(0)
    query_tokens = model.model.query_tokens.expand(B, -1, -1)
    mm_out = model.model.Qformer.bert(
        input_ids,
        query_embeds=query_tokens,
        attention_mask=mm_mask,
        encoder_hidden_states=img_emb,
        encoder_attention_mask=img_atts,
        return_dict=True,
    )
    n_q = query_tokens.size(1)
    mm_q = mm_out.last_hidden_state[:, :n_q, :].float()
    mm_mean = mm_q.mean(dim=1)
    h_pooled, _ = model.pooler(mm_q)
    pred_mm = model.regressor_mm(h_pooled)

    pred_embs_l10 = None
    if need_l10:
        inter_q10 = model._inter_deep[:, :n_q, :].float()
        pred_embs_l10 = model.desc_heads_l10(inter_q10)
    return pred_mm, mm_mean, pred_embs_l10


def run_final_3loss_stage2_tta(
    model,
    meta_net,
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
    w_d10,
    w_pri,
    w_cos,
    in_w,
    post_w,
    is_evalmi,
    device,
    lr=1e-3,
    eval_steps=EVAL_STEPS,
):
    max_step = max(eval_steps)
    for p in meta_net.parameters():
        p.requires_grad_(False)
    meta_net.eval()

    tta_params, _ = configure_tta_subset(model, param_mode="query_only")
    q_snap, ln_snap = snapshot_tta_state(model)

    pure_by_step = {s: [] for s in eval_steps}
    t_prompt_all = d_dict["t_prompt"]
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

        w_b = w_aspect_all[idxs_cpu].to(device, non_blocking=True)
        y_prior_b = y_prior_t[idxs_cpu].to(device, non_blocking=True)
        y_inloop = (1.0 - in_w) * pred_zs + in_w * y_prior_b
        tp_b = t_prompt_all[idxs_cpu].to(device, non_blocking=True)

        optimizer = torch.optim.AdamW(tta_params, lr=lr)
        for s in range(1, max_step + 1):
            optimizer.zero_grad()
            pred_mm, mm_mean, pred_l10 = fast_forward_qformer_l10_only(
                model, img_emb, img_atts, input_ids, mm_mask, need_l10=True
            )

            if (s - 1) in eval_steps:
                pure_by_step[s - 1].append(pred_mm.detach().cpu())

            # 1. Deep Layer-10 4-Aspect AE-50 Grounding Loss
            loss_d10 = compute_weighted_aux_cosine_loss(pred_l10, tgt_embs, has_emb, w_b)

            # 2. In-Loop Quality Prior MSE Loss
            loss_pri = F.mse_loss(pred_mm, y_inloop.detach())

            # 3. Live 128D Hadamard Cosine Calibration Loss
            v_qf_live = F.normalize(mm_mean, dim=-1)
            _, _, _, _, _, y_cos_live = meta_net(tp_b, v_qf_live)
            loss_cos = F.mse_loss(y_cos_live, y_inloop.detach())

            loss = w_d10 * loss_d10 + w_pri * loss_pri + w_cos * loss_cos
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            pred_mm_end, _, _ = fast_forward_qformer_l10_only(
                model, img_emb, img_atts, input_ids, mm_mask, need_l10=False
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

    hpd_800, _ = prepare_hpd_800_split(hpd_3539, df_pairs_full, seed=SEED)

    all_splits = [
        ("EvalMI-Train (800)", train_data, 0.0, True),
        ("EvalMI-Val (400)", val_400, 0.0, False),
        ("EvalMI-Val (800)", val_800, 0.0, False),
        ("AGHI-QA (800)", aghi_800, 0.25, False),
        ("AGIQA-20K (800)", a20k_800, 0.20, False),
        ("AGIQA-20K-Full (1320)", a20k_1320, 0.20, False),
        ("Q-Eval (800)", qeval_800, 0.25, False),
        ("Q-Eval-Sub (500)", qeval_500, 0.25, False),
        ("HPDv2 (800)", hpd_800, 0.15, False),
    ]
    for _, d_sp, _, m_self in all_splits:
        attach_full3000_ae50_softmax_clean(d_sp, merged_emb, galleries, device, tau_g=0.03, mask_self=m_self)

    print("\n=======================================================================================")
    print("=== STAGE 1: FINAL 4-LOSS `MOSCalibratedHadamardMetaNet` (UNCLIPPED CONSISTENT)     ===")
    print("=======================================================================================")
    meta_net, best_val = train_final_4loss_metanet(train_data, val_400, device, epochs=60, lr=1.5e-3)
    meta_ckpt = os.path.join(OUT_DIR, "final_4loss_hadamard_metanet.pth")
    torch.save(meta_net.state_dict(), meta_ckpt)
    print(f"✓ Saved Final 4-Loss Stage 1 MetaNet to {meta_ckpt} (Val-400 MG4 SRCC = {best_val:.4f})")

    s1_rows = []
    ood_800 = ["AGHI-QA (800)", "AGIQA-20K (800)", "Q-Eval (800)", "HPDv2 (800)"]
    res_s1_map = {}
    for ds_name, d_sp, post_w, _ in all_splits:
        r = evaluate_final_stage1_split(meta_net, ds_name, d_sp, post_w, device)
        res_s1_map[ds_name] = r
        s1_rows.append({"dataset": ds_name, **r})
        print(
            f"  [{ds_name:22s}] MG4={r['mg4_srcc']:.4f}/{r['mg4_plcc']:.4f} (PureFus={r['pure_fus_srcc']:.4f}) | "
            f"Cos128={r['cos128_srcc']:.4f} (Diag={r['diag_corr']:+.4f}, Gap={r['gap_hi_lo']:+.4f}) | "
            f"Prior={r['prior_srcc']:.4f}/{r['prior_plcc']:.4f} | Step0={r['step0_srcc']:.4f}/{r['step0_plcc']:.4f}"
        )
    m_mg4 = np.mean([res_s1_map[d]["mg4_srcc"] for d in ood_800])
    m_pri = np.mean([res_s1_map[d]["prior_srcc"] for d in ood_800])
    m_diag = np.mean([res_s1_map[d]["diag_corr"] for d in ood_800])
    print(f"  --> Mean OOD (800): MG4 = {m_mg4:.4f} | Prior = {m_pri:.4f} | DiagCorr = {m_diag:+.4f}")

    s1_csv = os.path.join(OUT_DIR, "final_4loss_stage1_summary.csv")
    pd.DataFrame(s1_rows).to_csv(s1_csv, index=False)

    print("\n=======================================================================================")
    print("=== STAGE 2: FINAL 3-LOSS `Query_Only` EPISODIC TTA (`1.0 d10 + 0.4 Pri + 0.15 Cos`) ===")
    print("=======================================================================================")
    model = UnifiedMARQFormer(device=device).to(device)
    ckpt = torch.load(CKPT_PATH, map_location=device, weights_only=False)
    model.model.Qformer.load_state_dict(ckpt["qformer.Qformer"])
    with torch.no_grad():
        model.model.query_tokens.copy_(ckpt["query_tokens"].to(device))
    model.pooler.load_state_dict(ckpt["pooler"])
    model.regressor_mm.load_state_dict(ckpt["regressor_mm"])
    model.desc_heads_l10.load_state_dict(ckpt["desc_heads_l10"])
    if hasattr(model.model, "visual_encoder"):
        del model.model.visual_encoder
    if hasattr(model.model, "ln_vision"):
        del model.model.ln_vision
    torch.cuda.empty_cache()
    model.eval()

    tta_splits = [
        ("EvalMI-Val (800)", val_800, 0.20, 0.20),
        ("AGHI-QA (800)", aghi_800, 0.35, 0.25),
        ("AGIQA-20K (800)", a20k_800, 0.20, 0.20),
        ("Q-Eval (800)", qeval_800, 0.35, 0.25),
        ("HPDv2 (800)", hpd_800, 0.35, 0.15),
        ("AGIQA-20K-Full (1320)", a20k_1320, 0.20, 0.20),
        ("Q-Eval-Sub (500)", qeval_500, 0.35, 0.25),
    ]

    cached_tok_by_ds = {}
    for ds_name, d_dict, _, _ in tta_splits:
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
            })
        cached_tok_by_ds[ds_name] = tok_list

    s2_rows = []
    res_s2_map = {}
    for ds_name, d_dict, in_w, post_w in tta_splits:
        gt = d_dict["gt"].numpy()
        pred_zs = d_dict["pred_zs"].numpy()
        zs_srcc, zs_plcc = compute_srcc_plcc(pred_zs, gt)
        s1 = d_dict["S1_pt_gen"].numpy()
        s3 = d_dict["S3_pt_4d"].numpy()
        y_fused_4 = d_dict["y_fused_ae50_full"]

        with torch.no_grad():
            w_dev, _, _, _, _, y_cos_0 = meta_net(
                d_dict["t_prompt"].to(device), d_dict["v_qformer"].to(device)
            )
            w_cpu = w_dev.cpu()
            y_cos_np = y_cos_0.cpu().numpy()

        y_fus_pure = (w_cpu * y_fused_4).sum(dim=-1).numpy()
        y_mg4 = (1.0 - ALPHA_COS) * y_fus_pure + ALPHA_COS * y_cos_np
        mg4_s, mg4_p = compute_srcc_plcc(y_mg4, gt)

        use_s1_s3 = ("Q-Eval" in ds_name) or ("HPDv2" in ds_name)
        y_pr_blend = (0.35 * s1 + 0.15 * s3 + 0.50 * y_fus_pure) if use_s1_s3 else (0.50 * s1 + 0.50 * y_fus_pure)
        y_pr_inloop = (0.35 * s1 + 0.15 * s3 + 0.50 * y_mg4) if use_s1_s3 else (0.50 * s1 + 0.50 * y_mg4)

        beta0 = 0.0 if ("EvalMI" in ds_name) else (post_w * float(1.0 - np.exp(-15.0 / 2.5)))
        y_st0 = (1.0 - beta0) * pred_zs + beta0 * y_pr_blend
        s0_s, s0_p = compute_srcc_plcc(y_st0, gt)

        res_tta = run_final_3loss_stage2_tta(
            model=model,
            meta_net=meta_net,
            d_dict=d_dict,
            cached_tok_batches=cached_tok_by_ds[ds_name],
            w_aspect_all=w_cpu,
            y_pr_inloop_np=y_pr_inloop,
            y_pr_blend_np=y_pr_blend,
            zs_srcc=zs_srcc,
            zs_plcc=zs_plcc,
            mg4_srcc=mg4_s,
            mg4_plcc=mg4_p,
            s0_srcc=s0_s,
            s0_plcc=s0_p,
            w_d10=1.00,
            w_pri=0.40,
            w_cos=0.15,
            in_w=in_w,
            post_w=post_w,
            is_evalmi=("EvalMI" in ds_name),
            device=device,
            lr=1e-3,
            eval_steps=EVAL_STEPS,
        )
        res_s2_map[ds_name] = res_tta
        s2_rows.append({"dataset": ds_name, **res_tta})
        print(
            f"  [{ds_name:<21}] ZS={res_tta['zs_srcc']:.4f}/{res_tta['zs_plcc']:.4f} | "
            f"MG4={res_tta['mg4_srcc']:.4f} | S00={res_tta['step00_srcc']:.4f} | "
            f"S05={res_tta['tta_step05_srcc']:.4f} | S10={res_tta['tta_step10_srcc']:.4f} | "
            f"S15={res_tta['tta_step15_srcc']:.4f} (Pure={res_tta['pure_step15_srcc']:.4f}) | "
            f"S20={res_tta['tta_step20_srcc']:.4f} | S25={res_tta['tta_step25_srcc']:.4f} (Pure={res_tta['pure_step25_srcc']:.4f}) | "
            f"Best={res_tta['best_tta_srcc']:.4f}/{res_tta['best_tta_plcc']:.4f} (@S{res_tta['best_step']:02d})"
        )

    m_pure15 = np.mean([res_s2_map[d]["pure_step15_srcc"] - res_s2_map[d]["zs_srcc"] for d in ood_800])
    m_tta15 = np.mean([res_s2_map[d]["tta_step15_srcc"] - res_s2_map[d]["zs_srcc"] for d in ood_800])
    m_best = np.mean([res_s2_map[d]["best_tta_srcc"] - res_s2_map[d]["zs_srcc"] for d in ood_800])
    print(
        f"  --> Mean OOD (800) Gain vs ZS: Pure@S15 = {m_pure15:+.4f} | TTA@S15 = {m_tta15:+.4f} | Best TTA = {m_best:+.4f}"
    )

    s2_csv = os.path.join(OUT_DIR, "final_3loss_stage2_tta_summary.csv")
    pd.DataFrame(s2_rows).to_csv(s2_csv, index=False)
    print(f"\n✓ Saved Final Stage 1 CSV ({s1_csv}) and Stage 2 TTA CSV ({s2_csv}) in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
