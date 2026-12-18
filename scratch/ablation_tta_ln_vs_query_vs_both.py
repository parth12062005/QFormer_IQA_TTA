#!/usr/bin/env python3
"""
Ablation of TTA Trainable Parameter Subsets (With Frozen MetaNet & Frozen Q-Former Backbone):
  1. `1_LN_Only (66,048 params)`                     : Updates ONLY Q-Former LayerNorm weights & biases.
  2. `2_Query_Only (24,576 params)`                  : Updates ONLY the 32 Q-Former Query Tokens (`query_tokens`).
  3. `3_Both_Query_and_LN (90,624 params, MOS-Cal)`  : Updates BOTH 32 Query Tokens + Q-Former LayerNorms with Unified MOS-Calibrated TTA.
  4. `4_Earlier_Standard_TTA (90,624 params, Prev)`  : Earlier Standard TTA (Query + LN without MOS-Calibrated 128D Cosine).

Evaluates across EvalMI-Val (400), AGHI-QA (800), AGIQA-20K (1320), and Q-Eval (500)
at Steps 0, 1, 2, 3, 5, 10, 15, 20, 25.
"""

import os
import sys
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
from train_eval_4aspect_metagate import (
    snapshot_tta_state,
    restore_tta_state,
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

EVAL_STEPS = (1, 2, 3, 5, 10, 15, 20, 25)


def configure_tta_subset(model, param_mode="both"):
    """
    Configures trainable parameters for TTA while keeping Q-Former backbone attention/FFN
    and MetaNet strictly frozen:
      - `ln_only`    : Only `nn.LayerNorm` inside `model.model.Qformer` (66,048 params)
      - `query_only` : Only `model.model.query_tokens` (24,576 params)
      - `both`       : Both `query_tokens` + `Qformer` LayerNorms (90,624 params)
    """
    for p in model.parameters():
        p.requires_grad = False

    params = []
    if param_mode in ("query_only", "both"):
        model.model.query_tokens.requires_grad = True
        params.append(model.model.query_tokens)

    if param_mode in ("ln_only", "both"):
        for _, module in model.model.Qformer.named_modules():
            if isinstance(module, nn.LayerNorm):
                for p in module.parameters():
                    p.requires_grad = True
                    params.append(p)

    n_params = sum(p.numel() for p in params)
    return params, n_params


def run_episodic_tta_by_param_mode(
    model,
    meta_net,
    data_dict,
    w_aspect_all,
    y_prior_all,
    device,
    param_mode="ln_only",
    lr=1e-3,
    lambda_itc=0.0,
    inloop_w=0.35,
    lambda_cos_tta=0.15,
    eval_steps=EVAL_STEPS,
):
    max_step = max(eval_steps)
    tta_params, n_trainable = configure_tta_subset(model, param_mode=param_mode)
    q_snap, ln_snap = snapshot_tta_state(model)

    meta_net.eval()
    for p in meta_net.parameters():
        p.requires_grad_(False)

    pure_by_step = {s: [] for s in eval_steps}
    cos_by_step = {s: [] for s in eval_steps}
    t_prompt_all = data_dict["t_prompt"]

    for b in data_dict["cached_batches"]:
        idxs_cpu = b["idxs"]
        img_emb = b["img_emb"].to(device)
        img_atts = torch.ones(img_emb.size()[:-1], dtype=torch.long, device=device)
        prompts = b["prompts"]
        tgt_embs = b["tgt_embs"].to(device)
        has_emb = b["has_emb"].to(device)
        pred_zs = b["pred_zs"].to(device)
        text_feat_fixed = b["text_feat_fixed"].to(device)

        w_b = w_aspect_all[idxs_cpu].to(device)
        y_prior_b = y_prior_all[idxs_cpu].to(device)
        tp_b = t_prompt_all[idxs_cpu].to(device)

        y_inloop = (1.0 - inloop_w) * pred_zs + inloop_w * y_prior_b

        optimizer = torch.optim.AdamW(tta_params, lr=lr)
        for s in range(1, max_step + 1):
            optimizer.zero_grad()
            out_s = model.forward_from_img_emb(img_emb, img_atts, prompts, descs=None)

            l_d4 = compute_weighted_aux_cosine_loss(out_s["pred_embs_l4"], tgt_embs, has_emb, w_b)
            l_d10 = compute_weighted_aux_cosine_loss(out_s["pred_embs_l10"], tgt_embs, has_emb, w_b)
            loss = 0.7 * l_d10 + 0.3 * l_d4

            if lambda_itc > 0:
                mm_norm = F.normalize(out_s["mm_proj"], dim=-1)
                l_itc = (1.0 - (mm_norm * text_feat_fixed).sum(dim=-1)).mean()
                loss = loss + lambda_itc * l_itc

            if inloop_w > 0:
                l_reg = F.mse_loss(out_s["pred_mm"], y_inloop.detach())
                loss = loss + 0.4 * l_reg

            if lambda_cos_tta > 0:
                v_qf_live = F.normalize(out_s["mm_mean"], dim=-1)
                _, _, _, _, _, y_cos_live = meta_net(tp_b, v_qf_live)
                l_cos_tta = F.mse_loss(y_cos_live, y_inloop.detach())
                loss = loss + lambda_cos_tta * l_cos_tta

            loss.backward()
            optimizer.step()

            if s in eval_steps:
                with torch.no_grad():
                    out_eval = model.forward_from_img_emb(img_emb, img_atts, prompts, descs=None)
                    v_qf_eval = F.normalize(out_eval["mm_mean"], dim=-1)
                    _, _, _, _, s_cos_ev, _ = meta_net(tp_b, v_qf_eval)
                    pure_by_step[s].append(out_eval["pred_mm"].cpu())
                    cos_by_step[s].append(s_cos_ev.cpu())

        restore_tta_state(model, q_snap, ln_snap)

    return (
        {s: torch.cat(pure_by_step[s]).numpy() for s in eval_steps},
        {s: torch.cat(cos_by_step[s]).numpy() for s in eval_steps},
        n_trainable,
    )


def main():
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
    val_data = bundle["val_data"]
    aghi_data = bundle["aghi_data"]
    a20k_data = bundle["a20k_data"]
    qeval_data = bundle["qeval_data"]

    for d_split in (val_data, aghi_data, a20k_data, qeval_data):
        attach_full3000_ae50_softmax(d_split, merged_emb, galleries, device, tau_g=0.03, mask_self=False)

    # Load frozen Unified MOS-Calibrated MetaNet checkpoint
    meta_net = MOSCalibratedHadamardMetaNet(mode="unified_mos", hidden_dim=128, dropout=0.15, temp=0.65).to(device)
    meta_ckpt_path = os.path.join(OUT_DIR, "unified_mos_calibrated_128d_hadamard_metanet.pth")
    meta_net.load_state_dict(torch.load(meta_ckpt_path, map_location=device, weights_only=False))
    meta_net.eval()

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

    for p_mode in ("ln_only", "query_only", "both"):
        _, n_p = configure_tta_subset(model, param_mode=p_mode)
        print(f"  [Param Subset `{p_mode:10s}`] Trainable parameters: {n_p:,}")

    # Load cached `3_Both_Query_and_LN` and `4_Earlier_Standard_TTA` from previous run to avoid redundant recomputation
    prev_sum_csv = os.path.join(OUT_DIR, "tta_mos_calibrated_cosine_summary.csv")
    prev_traj_csv = os.path.join(OUT_DIR, "tta_mos_calibrated_cosine_trajectory_1to25.csv")
    df_prev_sum = pd.read_csv(prev_sum_csv)
    df_prev_traj = pd.read_csv(prev_traj_csv)

    test_configs = [
        ("EvalMI-Val (400)", val_data, 1.0e-3, 0.35, 0.20, 0.20),
        ("AGHI-QA (800)", aghi_data, 1.0e-3, 0.0, 0.35, 0.25),
        ("AGIQA-20K (1320)", a20k_data, 1.0e-3, 0.5, 0.0, 0.20),
        ("Q-Eval (500)", qeval_data, 1.0e-3, 0.0, 0.35, 0.25),
    ]

    summary_rows = []
    traj_rows = []

    for ds_name, d_dict, lr_b, l_itc, in_w, post_w in test_configs:
        print(f"\n>>> Benchmarking TTA Parameter Subsets (`LN_Only` & `Query_Only`) on {ds_name} ...")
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

        y_pr_blend = (0.35 * s1 + 0.15 * s3 + 0.50 * y_fus_pure) if "Q-Eval" in ds_name else (0.50 * s1 + 0.50 * y_fus_pure)
        y_pr_inloop = (0.35 * s1 + 0.15 * s3 + 0.50 * y_fus) if "Q-Eval" in ds_name else (0.50 * s1 + 0.50 * y_fus)

        beta0 = 0.0 if "EvalMI" in ds_name else (post_w * float(1.0 - np.exp(-15.0 / 2.5)))
        y_st0 = (1.0 - beta0) * pred_zs + beta0 * y_pr_blend

        rs, _ = compute_srcc_plcc(y_ret, gt)
        fs, _ = compute_srcc_plcc(y_fus, gt)
        ps, _ = compute_srcc_plcc(y_pr_inloop, gt)
        s0s, s0p = compute_srcc_plcc(y_st0, gt)
        c0s, c0p = compute_srcc_plcc(s_cos_0_np, gt)

        for label, p_mode in [
            ("1_LN_Only (66,048 params)", "ln_only"),
            ("2_Query_Only (24,576 params)", "query_only"),
        ]:
            pure_by_s, cos_by_s, n_tr = run_episodic_tta_by_param_mode(
                model,
                meta_net,
                d_dict,
                w_cpu,
                torch.tensor(y_pr_inloop, dtype=torch.float32),
                device,
                param_mode=p_mode,
                lr=lr_b,
                lambda_itc=l_itc,
                inloop_w=in_w,
                lambda_cos_tta=0.15,
                eval_steps=EVAL_STEPS,
            )

            row_sum = {
                "dataset": ds_name,
                "method": label,
                "trainable_params": n_tr,
                "zs_srcc": round(zs_srcc, 4),
                "cos0_srcc": round(c0s, 4),
                "pure_ret_srcc": round(rs, 4),
                "fused_mg4_srcc": round(fs, 4),
                "prior_srcc": round(ps, 4),
                "step00_srcc": round(s0s, 4),
                "step00_plcc": round(s0p, 4),
            }

            traj_rows.append({
                "dataset": ds_name,
                "method": label,
                "step": 0,
                "tta_srcc": round(s0s, 4),
                "tta_plcc": round(s0p, 4),
                "pure_qf_srcc": round(zs_srcc, 4),
                "live_cos_srcc": round(c0s, 4),
                "live_cos_plcc": round(c0p, 4),
            })

            for s in EVAL_STEPS:
                pure_s = pure_by_s[s]
                cos_s = cos_by_s[s]
                beta_s = post_w * float(1.0 - np.exp(-s / 2.5))
                bl_s = (1.0 - beta_s) * pure_s + beta_s * y_pr_blend
                ts, tp = compute_srcc_plcc(bl_s, gt)
                pqs, _ = compute_srcc_plcc(pure_s, gt)
                cs_s, cp_s = compute_srcc_plcc(cos_s, gt)

                if s in (1, 3, 5, 10, 15, 25):
                    row_sum[f"step{s:02d}_srcc"] = round(ts, 4)
                    row_sum[f"step{s:02d}_plcc"] = round(tp, 4)

                traj_rows.append({
                    "dataset": ds_name,
                    "method": label,
                    "step": s,
                    "tta_srcc": round(ts, 4),
                    "tta_plcc": round(tp, 4),
                    "pure_qf_srcc": round(pqs, 4),
                    "live_cos_srcc": round(cs_s, 4),
                    "live_cos_plcc": round(cp_s, 4),
                })

            summary_rows.append(row_sum)

        # Append `3_Both_Query_and_LN (90,624 params, MOS-Calibrated)` and `4_Earlier_Standard_TTA (90,624 params, Prev)`
        for prev_key, new_label in [
            ("3_Unified_MOS_Calibrated_Hadamard", "3_Both_Query_and_LN (90,624 params, MOS-Cal)"),
            ("0_Baseline_Unaligned_Hadamard", "4_Earlier_Standard_TTA (90,624 params, Prev)"),
        ]:
            sub_s = df_prev_sum[(df_prev_sum["dataset"] == ds_name) & (df_prev_sum["method"] == prev_key)].iloc[0].to_dict()
            sub_s["method"] = new_label
            sub_s["trainable_params"] = 90624
            summary_rows.append(sub_s)

            sub_t = df_prev_traj[(df_prev_traj["dataset"] == ds_name) & (df_prev_traj["method"] == prev_key)].copy()
            sub_t["method"] = new_label
            for _, r_t in sub_t.iterrows():
                traj_rows.append(r_t.to_dict())

    df_sum = pd.DataFrame(summary_rows)
    df_traj = pd.DataFrame(traj_rows)
    out_sum_csv = os.path.join(OUT_DIR, "ablation_tta_ln_vs_query_vs_both_summary.csv")
    out_traj_csv = os.path.join(OUT_DIR, "ablation_tta_ln_vs_query_vs_both_trajectory.csv")
    df_sum.to_csv(out_sum_csv, index=False)
    df_traj.to_csv(out_traj_csv, index=False)

    print("\n================ TTA PARAMETER SUBSET ABLATION SUMMARY (STEPS 0, 1, 3, 5, 10, 15, 25) ================")
    print(df_sum.to_string(index=False))
    print("\n================ PURE Q-FORMER & LIVE COSINE TRAJECTORY (STEPS 0..25) ================")
    print(df_traj[df_traj["step"].isin([0, 1, 3, 5, 10, 15, 20, 25])].to_string(index=False))
    print(f"\n✓ Saved Summary CSV: {out_sum_csv}")
    print(f"✓ Saved Trajectory CSV: {out_traj_csv}")


if __name__ == "__main__":
    main()
