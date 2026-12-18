#!/usr/bin/env python3
"""
Full Episodic Test-Time Adaptation (TTA) Benchmark (Steps 0, 1, 2, 3, 5, 10, 15, 20, 25)
for MOS-Calibrated 128D Cosine & Hadamard MetaNet across:
  - EvalMI-Val (400)
  - AGHI-QA (800)
  - AGIQA-20K (1320)
  - Q-Eval (500)
  - HPDv2 (7,725 human preference pairs)

Compares:
  0. `0_Baseline_Unaligned_Hadamard`         : Unaligned 768->128 Hadamard MetaNet + Standard TTA
  1. `1_Uniform_Cosine_Align (cos -> 1)`     : Uniform Cosine Alignment (BT + InfoNCE) + Standard TTA
  2. `2_MOS_Weighted_BT_Plus_MOS_Cos_TTA`    : MOS-Weighted Barlow Twins + MOS-Monotonic Cosine + Live 128D Cosine TTA Loss
  3. `3_Unified_MOS_Calibrated_Hadamard_TTA` : Full Unified MOS-Calibrated Hadamard + Live 128D Cosine TTA Loss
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
    configure_tta_params,
    snapshot_tta_state,
    restore_tta_state,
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
from ablation_mos_calibrated_cosine_hadamard import (
    MOSCalibratedHadamardMetaNet,
    train_mos_calibrated_metanet,
)
from eval_hpd_benchmark import HPD_CSV, evaluate_pairs


EVAL_STEPS = (1, 2, 3, 5, 10, 15, 20, 25)


def run_episodic_tta_mos_cosine(
    model,
    meta_net,
    data_dict,
    w_aspect_all,
    y_prior_all,
    device,
    lr=1e-3,
    lambda_itc=0.0,
    inloop_w=0.35,
    lambda_cos_tta=0.15,
    eval_steps=EVAL_STEPS,
):
    """
    Runs 25-step Episodic TTA on Q-Former (32 Query Tokens + LayerNorms) with:
      1. Aspect-weighted L4 & L10 AE-50 description cosine loss (`0.7 * L10 + 0.3 * L4`)
      2. Optional ITC loss (`lambda_itc`)
      3. In-loop score anchor (`0.4 * MSE(pred_mm, y_inloop)`)
      4. Live MOS-Calibrated 128D Cosine TTA Loss (`lambda_cos_tta * MSE(y_cos_live, y_inloop)`):
         Forces the adapting Q-Former's 128D Hadamard cosine similarity `s_cos(t) = <hp_unit, hv_unit(t)>`
         to move higher for high-quality images and lower for low-quality images during TTA!
    """
    max_step = max(eval_steps)
    tta_params = configure_tta_params(model)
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
    train_data = bundle["train_data"]
    val_data = bundle["val_data"]
    aghi_data = bundle["aghi_data"]
    a20k_data = bundle["a20k_data"]
    qeval_data = bundle["qeval_data"]

    for d_split, m_self in [(train_data, True), (val_data, False), (aghi_data, False), (a20k_data, False), (qeval_data, False)]:
        attach_full3000_ae50_softmax(d_split, merged_emb, galleries, device, tau_g=0.03, mask_self=m_self)

    tr_names = train_data["df"]["image_name"].astype(str).tolist()
    tgt_ae50_tr = torch.zeros((len(tr_names), 4, 50), dtype=torch.float32)
    for idx_r, nm in enumerate(tr_names):
        if nm in merged_emb:
            tgt_ae50_tr[idx_r] = F.normalize(merged_emb[nm].float(), dim=-1)

    # Train / Load the 4 representative MetaNet configurations
    modes = [
        ("0_Baseline_Unaligned_Hadamard", "baseline", 0.0),
        ("1_Uniform_Cosine_Align (cos -> 1)", "uniform_cos", 0.0),
        ("2_MOS_Weighted_BT_Plus_MOS_Cos", "mos_bt_cos", 0.15),
        ("3_Unified_MOS_Calibrated_Hadamard", "unified_mos", 0.15),
    ]
    trained_nets = {}
    for label, m_code, _ in modes:
        trained_nets[label] = train_mos_calibrated_metanet(train_data, val_data, tgt_ae50_tr, device, mode=m_code)

    # Load UnifiedMARQFormer for Episodic TTA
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

    test_configs = [
        ("EvalMI-Val (400)", val_data, 1.0e-3, 0.35, 0.20, 0.20),
        ("AGHI-QA (800)", aghi_data, 1.0e-3, 0.0, 0.35, 0.25),
        ("AGIQA-20K (1320)", a20k_data, 1.0e-3, 0.5, 0.0, 0.20),
        ("Q-Eval (500)", qeval_data, 1.0e-3, 0.0, 0.35, 0.25),
    ]

    summary_rows = []
    traj_rows = []

    for ds_name, d_dict, lr_b, l_itc, in_w, post_w in test_configs:
        print(f"\n>>> Running 25-Step Episodic TTA on {ds_name} ...")
        gt = d_dict["gt"].numpy()
        pred_zs = d_dict["pred_zs"].numpy()
        zs_srcc, zs_plcc = compute_srcc_plcc(pred_zs, gt)
        s1 = d_dict["S1_pt_gen"].numpy()
        s3 = d_dict["S3_pt_4d"].numpy()
        y_ret_4 = d_dict["y_ret_ae50_full"]
        y_fused_4 = d_dict["y_fused_ae50_full"]

        for label, m_code, l_cos_tta in modes:
            net = trained_nets[label]
            with torch.no_grad():
                w_dev, _, _, _, s_cos_0, y_cos_0 = net(d_dict["t_prompt"].to(device), d_dict["v_qformer"].to(device))
                w_cpu = w_dev.cpu()
                s_cos_0_np = s_cos_0.cpu().numpy()
                y_cos_0_np = np.clip(y_cos_0.cpu().numpy(), 0.0, 1.0)

            y_ret = (w_cpu * y_ret_4).sum(dim=-1).numpy()
            y_fus_pure = (w_cpu * y_fused_4).sum(dim=-1).numpy()
            y_fus = (0.92 * y_fus_pure + 0.08 * y_cos_0_np) if m_code == "unified_mos" else y_fus_pure

            # Use pure gallery fusion in `y_pr_blend` for post-TTA blending with `pure_s` so gallery complementarity is 100% preserved,
            # while `y_pr_inloop` includes the MOS-calibrated cosine prior for guiding TTA steps!
            y_pr_blend = (0.35 * s1 + 0.15 * s3 + 0.50 * y_fus_pure) if "Q-Eval" in ds_name else (0.50 * s1 + 0.50 * y_fus_pure)
            y_pr_inloop = (0.35 * s1 + 0.15 * s3 + 0.50 * y_fus) if "Q-Eval" in ds_name else (0.50 * s1 + 0.50 * y_fus)

            beta0 = 0.0 if "EvalMI" in ds_name else (post_w * float(1.0 - np.exp(-15.0 / 2.5)))
            y_st0 = (1.0 - beta0) * pred_zs + beta0 * y_pr_blend

            pure_by_s, cos_by_s = run_episodic_tta_mos_cosine(
                model,
                net,
                d_dict,
                w_cpu,
                torch.tensor(y_pr_inloop, dtype=torch.float32),
                device,
                lr=lr_b,
                lambda_itc=l_itc,
                inloop_w=in_w,
                lambda_cos_tta=l_cos_tta,
                eval_steps=EVAL_STEPS,
            )

            rs, rp = compute_srcc_plcc(y_ret, gt)
            fs, fp = compute_srcc_plcc(y_fus, gt)
            ps, pp = compute_srcc_plcc(y_pr_inloop, gt)
            s0s, s0p = compute_srcc_plcc(y_st0, gt)
            c0s, c0p = compute_srcc_plcc(s_cos_0_np, gt)

            row_sum = {
                "dataset": ds_name,
                "method": label,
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

    df_sum = pd.DataFrame(summary_rows)
    df_traj = pd.DataFrame(traj_rows)
    out_sum_csv = os.path.join(OUT_DIR, "tta_mos_calibrated_cosine_summary.csv")
    out_traj_csv = os.path.join(OUT_DIR, "tta_mos_calibrated_cosine_trajectory_1to25.csv")
    df_sum.to_csv(out_sum_csv, index=False)
    df_traj.to_csv(out_traj_csv, index=False)

    print("\n================ EPISODIC TTA SUMMARY (STEPS 0, 1, 3, 5, 10, 15, 25) ================")
    print(df_sum.to_string(index=False))
    print("\n================ FULL TTA TRAJECTORY (STEPS 0..25) ================")
    print(df_traj.to_string(index=False))
    print(f"\n✓ Saved Summary CSV: {out_sum_csv}")
    print(f"✓ Saved Trajectory CSV: {out_traj_csv}")


if __name__ == "__main__":
    main()
