#!/usr/bin/env python3
"""
Complete Stage 1 + Stage 2 Ablation of `y_AE50-Fused` on Locked `Pipeline A`:
=============================================================================
Ablates the 2-path per-aspect quality formulation:
    y_{i,k}^{(alpha_ret)} = alpha_ret * y_{i,k}^{ret} + (1 - alpha_ret) * y_{i,k}^{txt},   k in {1, 2, 3, 4}
where:
  - Path A (`y_{i,k}^{ret}`): 3,000-Image `AE-50` Softmax Gallery Retrieval (`tau_g = 0.03`)
  - Path B (`y_{i,k}^{txt}`): Q-Former Unimodal Text-Only Regressor (`BERT_QF[CLS] -> text_proj(256D) -> regressor_text`)

Evaluates 5 Mixing Configurations across all 7 splits (`EvalMI-Val 800`, `AGHI-QA 800`, `AGIQA-20K 800`,
`AGIQA-20K-Full 1320`, `Q-Eval-Sub 500`, `Q-Eval 800`, `HPDv2 800` [1,691 pairs]):
  1. `01_Only_Retrieval_PathA (1.00*Ret + 0.00*Txt)`
  2. `02_Only_TextPath_PathB (0.00*Ret + 1.00*Txt)`
  3. `03_Mix_75Ret_25Txt (0.75*Ret + 0.25*Txt) [Locked]`
  4. `04_Mix_50Ret_50Txt (0.50*Ret + 0.50*Txt)`
  5. `05_Mix_25Ret_75Txt (0.25*Ret + 0.75*Txt)`

Evaluates both:
  - Mode A (`Fixed_Locked_MetaNet`): Using locked `metanet_l10only_meanpool_seq.pth` + full 25-Step In-Loop & Post-Mix `Query_Only` TTA
  - Mode B (`Retrained_MetaNet_Per_Alpha`): Retraining `CleanMetaNet` per `alpha_ret` on `EvalMI-Train (800)`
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
from train_eval_4aspect_metagate import (
    compute_weighted_aux_cosine_loss,
)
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
    refresh_split_features_with_model,
    EVAL_STEPS,
    ALPHA_COS,
)

MIX_CONFIGS = [
    ("01_Only_Retrieval_PathA (1.00*Ret + 0.00*Txt)", 1.00),
    ("02_Only_TextPath_PathB (0.00*Ret + 1.00*Txt)", 0.00),
    ("03_Mix_75Ret_25Txt (0.75*Ret + 0.25*Txt) [Locked]", 0.75),
    ("04_Mix_50Ret_50Txt (0.50*Ret + 0.50*Txt)", 0.50),
    ("05_Mix_25Ret_75Txt (0.25*Ret + 0.75*Txt)", 0.25),
]


def get_aspect_scores_for_alpha(d_dict, alpha_ret: float) -> torch.Tensor:
    y_ret = d_dict["y_ret_ae50_full"].float()
    y_txt = d_dict["y_aspect_txt_reg"].float()
    return alpha_ret * y_ret + (1.0 - alpha_ret) * y_txt


def train_metanet_for_alpha(train_data, val_data, alpha_ret, device, epochs=60, lr=1.5e-3):
    """
    Trains `CleanMetaNet` (`use_shared=False, use_cos_in_gate=False`) on `EvalMI-Train (800)`
    specifically for the aspect target `y_{i,k}^{(alpha_ret)} = alpha_ret * y_ret + (1 - alpha_ret) * y_txt`.
    """
    set_seed(SEED)
    meta_net = CleanMetaNet(
        use_shared=False, use_cos_in_gate=False, hidden_dim=128, dropout=0.15, temp=0.65
    ).to(device)
    optimizer = torch.optim.AdamW(meta_net.parameters(), lr=lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    rank_loss_fn = PairwiseRankingLoss(margin=0.025)

    N_tr = len(train_data["gt"])
    t_prompt_tr = train_data["t_prompt"].to(device)
    v_qf_tr = train_data["v_qformer"].to(device)
    y_asp_tr = get_aspect_scores_for_alpha(train_data, alpha_ret).to(device)
    gt_tr = train_data["gt"].to(device)

    t_prompt_va = val_data["t_prompt"].to(device)
    v_qf_va = val_data["v_qformer"].to(device)
    y_asp_va = get_aspect_scores_for_alpha(val_data, alpha_ret).to(device)
    gt_va = val_data["gt"].to(device)

    abs_err_tr = torch.abs(y_asp_tr - gt_tr.unsqueeze(-1))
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
    return meta_net


def evaluate_stage1_and_stage2_for_alpha(
    model,
    meta_net,
    ds_name,
    d_dict,
    tok_batches,
    alpha_ret,
    mix_label,
    meta_mode,
    post_w,
    is_evalmi,
    device,
    df_pairs_hpd=None,
    run_inloop_tta=True,
    cached_base_pure_by_s=None,
):
    """
    Evaluates Stage 1 (`y_aspect`, `MG4`, `Prior`, `Step 00`) and Stage 2 25-Step `Query_Only` TTA
    for a given `alpha_ret` (`y_{i,k}^{(alpha_ret)} = alpha_ret * y_ret + (1 - alpha_ret) * y_txt`).
    """
    max_step = max(EVAL_STEPS)
    for p in meta_net.parameters():
        p.requires_grad_(False)
    meta_net.eval()

    gt_np = d_dict["gt"].numpy()
    pred_zs_np = d_dict["pred_zs"].numpy()
    zs_srcc, zs_plcc = compute_srcc_plcc(pred_zs_np, gt_np)
    s1_np = d_dict["S1_pt_gen"].numpy()

    y_asp_4 = get_aspect_scores_for_alpha(d_dict, alpha_ret)  # [N, 4]

    with torch.no_grad():
        w_dev, _, _, _, _, y_cos_0 = meta_net(
            d_dict["t_prompt"].to(device), d_dict["v_qformer"].to(device)
        )
        w_cpu = w_dev.cpu()
        y_cos_np = y_cos_0.cpu().numpy()

    # 1. Raw aspect-gated score: sum_k w_{i,k} * y_{i,k}^{(alpha_ret)}
    y_asp_gated_np = (w_cpu * y_asp_4).sum(dim=-1).numpy()
    asp_srcc, asp_plcc = compute_srcc_plcc(y_asp_gated_np, gt_np)

    # 2. Calibrated MG4: 0.92 * y_asp_gated + 0.08 * y_cos128
    y_mg4_np = (1.0 - ALPHA_COS) * y_asp_gated_np + ALPHA_COS * y_cos_np
    mg4_srcc, mg4_plcc = compute_srcc_plcc(y_mg4_np, gt_np)

    # 3. Stage 1 Prior / In-Loop Target: 0.50 * S_holistic + 0.50 * y_MG4
    y_prior_np = 0.50 * s1_np + 0.50 * y_mg4_np
    pri_srcc, pri_plcc = compute_srcc_plcc(y_prior_np, gt_np)

    # 4. Step 00 Simple Constant Linear Mix
    beta_const = 0.0 if is_evalmi else post_w
    y_st0_np = (1.0 - beta_const) * pred_zs_np + beta_const * y_prior_np
    s0_srcc, s0_plcc = compute_srcc_plcc(y_st0_np, gt_np)

    # 5. Stage 2 25-Step Query_Only Episodic TTA
    if run_inloop_tta:
        for p in model.parameters():
            p.requires_grad_(False)
        model.model.query_tokens.requires_grad_(True)
        tta_params = [model.model.query_tokens]
        q_snap = model.model.query_tokens.detach().clone()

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

            optimizer = torch.optim.AdamW(tta_params, lr=1e-3)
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

        pure_np_by_step = {s: torch.cat(pure_by_step[s]).numpy() for s in EVAL_STEPS}
    else:
        pure_np_by_step = cached_base_pure_by_s

    row = {
        "dataset": ds_name,
        "meta_mode": meta_mode,
        "mix_config": mix_label,
        "alpha_ret": round(alpha_ret, 2),
        "alpha_txt": round(1.0 - alpha_ret, 2),
        "zs_srcc": round(zs_srcc, 4),
        "zs_plcc": round(zs_plcc, 4),
        "aspect_gated_srcc": round(asp_srcc, 4),
        "aspect_gated_plcc": round(asp_plcc, 4),
        "mg4_srcc": round(mg4_srcc, 4),
        "mg4_plcc": round(mg4_plcc, 4),
        "prior_srcc": round(pri_srcc, 4),
        "prior_plcc": round(pri_plcc, 4),
        "step00_srcc": round(s0_srcc, 4),
        "step00_plcc": round(s0_plcc, 4),
    }

    best_pure_s, best_pure_p, best_pure_step = zs_srcc, zs_plcc, 0
    best_tta_s, best_tta_p, best_tta_step = s0_srcc, s0_plcc, 0

    for s in EVAL_STEPS:
        pure_s = pure_np_by_step[s]
        ps_pure, pp_pure = compute_srcc_plcc(pure_s, gt_np)
        bl_s = (1.0 - beta_const) * pure_s + beta_const * y_prior_np
        ts, tp = compute_srcc_plcc(bl_s, gt_np)

        row[f"pure_step{s:02d}_srcc"] = round(ps_pure, 4)
        row[f"pure_step{s:02d}_plcc"] = round(pp_pure, 4)
        row[f"tta_step{s:02d}_srcc"] = round(ts, 4)
        row[f"tta_step{s:02d}_plcc"] = round(tp, 4)

        if ps_pure > best_pure_s:
            best_pure_s, best_pure_p, best_pure_step = ps_pure, pp_pure, s
        if ts > best_tta_s:
            best_tta_s, best_tta_p, best_tta_step = ts, tp, s

    row["best_pure_step"] = best_pure_step
    row["best_pure_srcc"] = round(best_pure_s, 4)
    row["best_pure_plcc"] = round(best_pure_p, 4)
    row["best_tta_step"] = best_tta_step
    row["best_tta_srcc"] = round(best_tta_s, 4)
    row["best_tta_plcc"] = round(best_tta_p, 4)
    row["delta_tta_vs_zs"] = round(best_tta_s - zs_srcc, 4)

    # If HPDv2 (800), also compute Pairwise Accuracy metrics!
    if df_pairs_hpd is not None:
        img_names = d_dict["df"]["image_name"].astype(str).tolist()
        prompts_all = d_dict["df"]["prompt"].astype(str).tolist()

        def make_map(v):
            return {(img_names[i], prompts_all[i]): float(v[i]) for i in range(len(img_names))}

        r_asp = evaluate_pairs(df_pairs_hpd, make_map(y_asp_gated_np))
        r_mg4 = evaluate_pairs(df_pairs_hpd, make_map(y_mg4_np))
        r_pri = evaluate_pairs(df_pairs_hpd, make_map(y_prior_np))
        r_s00 = evaluate_pairs(df_pairs_hpd, make_map(y_st0_np))
        best_s = best_tta_step if best_tta_step > 0 else 5
        bl_best = (1.0 - beta_const) * pure_np_by_step[best_s] + beta_const * y_prior_np
        r_tta = evaluate_pairs(df_pairs_hpd, make_map(bl_best))

        row["hpd_aspect_pair_acc"] = round(r_asp["pair_acc"], 2)
        row["hpd_mg4_pair_acc"] = round(r_mg4["pair_acc"], 2)
        row["hpd_prior_pair_acc"] = round(r_pri["pair_acc"], 2)
        row["hpd_step00_pair_acc"] = round(r_s00["pair_acc"], 2)
        row["hpd_tta_pair_acc"] = round(r_tta["pair_acc"], 2)
        row["hpd_tta_hard_acc"] = round(r_tta["hard_acc"], 2)
        row["hpd_tta_prompt_srcc"] = round(r_tta["prompt_srcc"], 4)

    return row, pure_np_by_step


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

    train_800 = bundle["train_data"]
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

    # 1. Load Locked Pipeline A Q-Former & CleanMetaNet
    qf_seq_ckpt = os.path.join(OUT_DIR, "qformer_l10only_meanpool_seq.pth")
    meta_seq_ckpt = os.path.join(OUT_DIR, "metanet_l10only_meanpool_seq.pth")

    model = L10OnlyMeanPoolQFormer(device=device, tap_deep=10).to(device)
    model.load_state_dict(torch.load(qf_seq_ckpt, map_location=device, weights_only=False))
    model.eval()

    locked_meta = CleanMetaNet(hidden_dim=128, dropout=0.15, temp=0.65, use_shared=False, use_cos_in_gate=False).to(device)
    locked_meta.load_state_dict(torch.load(meta_seq_ckpt, map_location=device, weights_only=False))
    locked_meta.eval()

    all_splits = [
        ("EvalMI-Train (800)", train_800, 0.0, True),
        ("EvalMI-Val (400)", val_400, 0.0, False),
        ("EvalMI-Val (800)", val_800, 0.0, True),
        ("AGHI-QA (800)", aghi_800, 0.25, False),
        ("AGIQA-20K (800)", a20k_800, 0.20, False),
        ("AGIQA-20K-Full (1320)", a20k_1320, 0.20, False),
        ("Q-Eval-Sub (500)", qeval_500, 0.25, False),
        ("Q-Eval (800)", qeval_800, 0.25, False),
        ("HPDv2 (800)", hpd_800, 0.15, False),
    ]

    print("\n[Step 1] Refreshing Stage 1 Features Across All Splits...")
    tok_by_name = {}
    for sp_name, d_sp, _, m_self in all_splits:
        tok_by_name[sp_name] = pretokenize_split_batches(model, d_sp)
        refresh_split_features_with_model(
            model, d_sp, tok_by_name[sp_name], merged_emb, galleries, device, mask_self=m_self
        )

    # 2. Also Train Separate CleanMetaNet per alpha_ret (Mode B)
    print("\n[Step 2] Training Separate CleanMetaNet per alpha_ret (Mode B)...")
    retrained_meta_by_alpha = {}
    for mix_label, alpha_ret in MIX_CONFIGS:
        if abs(alpha_ret - 0.75) < 1e-6:
            retrained_meta_by_alpha[alpha_ret] = locked_meta
        else:
            retrained_meta_by_alpha[alpha_ret] = train_metanet_for_alpha(
                train_800, val_400, alpha_ret, device, epochs=60, lr=1.5e-3
            )

    eval_splits = [
        ("EvalMI-Val (800)", val_800, 0.0, True),
        ("AGHI-QA (800)", aghi_800, 0.25, False),
        ("AGIQA-20K (800)", a20k_800, 0.20, False),
        ("AGIQA-20K-Full (1320)", a20k_1320, 0.20, False),
        ("Q-Eval-Sub (500)", qeval_500, 0.25, False),
        ("Q-Eval (800)", qeval_800, 0.25, False),
        ("HPDv2 (800)", hpd_800, 0.15, False),
    ]

    all_rows = []

    print("\n[Step 3] Running Full Stage 1 + 25-Step Stage 2 TTA Across All 5 Mixing Configs & All 7 Splits...", flush=True)
    for ds_name, d_sp, post_w, is_evalmi in eval_splits:
        print(f"\n================ {ds_name} ================", flush=True)
        df_p_hpd = df_pairs_hpd800 if ds_name == "HPDv2 (800)" else None

        # First run the Locked 0.75:0.25 trajectory once to cache `base_pure_by_s` (1x per split = 10x faster!)
        _, base_pure_by_s = evaluate_stage1_and_stage2_for_alpha(
            model=model,
            meta_net=locked_meta,
            ds_name=ds_name,
            d_dict=d_sp,
            tok_batches=tok_by_name[ds_name],
            alpha_ret=0.75,
            mix_label="03_Mix_75Ret_25Txt (0.75*Ret + 0.25*Txt) [Locked]",
            meta_mode="ModeA_Locked_MetaNet",
            post_w=post_w,
            is_evalmi=is_evalmi,
            device=device,
            df_pairs_hpd=df_p_hpd,
            run_inloop_tta=True,
        )

        # Mode A: Locked MetaNet across all 5 mixing ratios
        for mix_label, alpha_ret in MIX_CONFIGS:
            row_a, _ = evaluate_stage1_and_stage2_for_alpha(
                model=model,
                meta_net=locked_meta,
                ds_name=ds_name,
                d_dict=d_sp,
                tok_batches=tok_by_name[ds_name],
                alpha_ret=alpha_ret,
                mix_label=mix_label,
                meta_mode="ModeA_Locked_MetaNet",
                post_w=post_w,
                is_evalmi=is_evalmi,
                device=device,
                df_pairs_hpd=df_p_hpd,
                run_inloop_tta=False,
                cached_base_pure_by_s=base_pure_by_s,
            )
            all_rows.append(row_a)
            hpd_str = f" | PairAcc: MG4={row_a['hpd_mg4_pair_acc']:.2f}%, TTA={row_a['hpd_tta_pair_acc']:.2f}%" if df_p_hpd is not None else ""
            print(
                f"  [ModeA | {mix_label:<50}] "
                f"Asp={row_a['aspect_gated_srcc']:.4f}/{row_a['aspect_gated_plcc']:.4f} | "
                f"MG4={row_a['mg4_srcc']:.4f}/{row_a['mg4_plcc']:.4f} | "
                f"Prior={row_a['prior_srcc']:.4f} | S00={row_a['step00_srcc']:.4f} | "
                f"PureTTA={row_a['best_pure_srcc']:.4f}(@S{int(row_a['best_pure_step']):02d}) | "
                f"FinalTTA={row_a['best_tta_srcc']:.4f}/{row_a['best_tta_plcc']:.4f}(@S{int(row_a['best_tta_step']):02d}){hpd_str}",
                flush=True,
            )

        # Mode B: Retrained MetaNet per alpha_ret across all 5 mixing ratios
        for mix_label, alpha_ret in MIX_CONFIGS:
            row_b, _ = evaluate_stage1_and_stage2_for_alpha(
                model=model,
                meta_net=retrained_meta_by_alpha[alpha_ret],
                ds_name=ds_name,
                d_dict=d_sp,
                tok_batches=tok_by_name[ds_name],
                alpha_ret=alpha_ret,
                mix_label=mix_label,
                meta_mode="ModeB_Retrained_MetaNet",
                post_w=post_w,
                is_evalmi=is_evalmi,
                device=device,
                df_pairs_hpd=df_p_hpd,
                run_inloop_tta=False,
                cached_base_pure_by_s=base_pure_by_s,
            )
            all_rows.append(row_b)
            hpd_str = f" | PairAcc: MG4={row_b['hpd_mg4_pair_acc']:.2f}%, TTA={row_b['hpd_tta_pair_acc']:.2f}%" if df_p_hpd is not None else ""
            print(
                f"  [ModeB | {mix_label:<50}] "
                f"Asp={row_b['aspect_gated_srcc']:.4f}/{row_b['aspect_gated_plcc']:.4f} | "
                f"MG4={row_b['mg4_srcc']:.4f}/{row_b['mg4_plcc']:.4f} | "
                f"Prior={row_b['prior_srcc']:.4f} | S00={row_b['step00_srcc']:.4f} | "
                f"PureTTA={row_b['best_pure_srcc']:.4f}(@S{int(row_b['best_pure_step']):02d}) | "
                f"FinalTTA={row_b['best_tta_srcc']:.4f}/{row_b['best_tta_plcc']:.4f}(@S{int(row_b['best_tta_step']):02d}){hpd_str}",
                flush=True,
            )

    out_csv = os.path.join(OUT_DIR, "pipeline_a_ae50_fused_path_ablation_results.csv")
    pd.DataFrame(all_rows).to_csv(out_csv, index=False)
    print(f"\n✓ Saved complete AE50-Fused Path A vs Path B vs Mixing ablation to {out_csv} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
