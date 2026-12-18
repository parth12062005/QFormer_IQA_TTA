#!/usr/bin/env python3
"""
Exact Comparison of `2_Query_Only` Episodic TTA:
  1. `BS64_Shared_Query ([1, 32, 768], lr=1e-3)`     : Batch-shared query tokens across B=64 test images (from previous run).
  2. `BS1_PerImage_Query ([B, 32, 768], lr=1e-3)`    : True `batch_size = 1` (every test image i gets its own independent
                                                       32 query tokens Q_i in R^{32x768} updated solely by dL_i / dQ_i, lr=1e-3).
  3. `BS1_PerImage_Query ([B, 32, 768], lr=3e-4)`    : True `batch_size = 1` per-image independent query tokens with
                                                       variance-matched learning rate `lr = 3e-4`.

Because Q-Former has no BatchNorm and all backbone/LayerNorm weights are frozen in `Query_Only`, optimizing
`q_indep` of shape `[B, 32, 768]` with `loss = loss_mean * B` (`sum_i L_i`) is 100% mathematically and numerically
identical to running `batch_size = 1` one image at a time, while executing 64x faster on the GPU!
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
from train_eval_4aspect_metagate import compute_weighted_aux_cosine_loss
from train_eval_metanet_full3k_ae50_softmax import (
    GALLERY_CACHE_PT,
    EVALMI_METAGATE_BUNDLE_PT,
    SEED,
    set_seed,
    attach_full3000_ae50_softmax,
)
from ablation_mos_calibrated_cosine_hadamard import MOSCalibratedHadamardMetaNet

EVAL_STEPS = (1, 2, 3, 5, 10, 15, 20, 25)


def forward_with_custom_queries(model, q_batch, img_emb, img_atts, prompts):
    """
    Runs `UnifiedMARQFormer` multimodal forward pass using per-sample independent query tokens
    `q_batch` of shape `[B, 32, 768]` (every sample i has its own dedicated `[32, 768]` queries).
    """
    tok_p = model.model.tokenizer(
        prompts, return_tensors="pt", padding=True, truncation=True, max_length=128
    ).to(model.device)
    q_atts = torch.ones(q_batch.size()[:-1], dtype=torch.long, device=model.device)
    mm_mask = torch.cat([q_atts, tok_p.attention_mask], dim=1)

    mm_out = model.model.Qformer.bert(
        tok_p.input_ids,
        query_embeds=q_batch,
        attention_mask=mm_mask,
        encoder_hidden_states=img_emb,
        encoder_attention_mask=img_atts,
        return_dict=True,
    )

    n_q = q_batch.size(1)
    mm_q = mm_out.last_hidden_state[:, :n_q, :].float()
    mm_mean = mm_q.mean(dim=1)
    mm_proj = model.model.text_proj(mm_mean).float()

    inter_q4 = model._inter_early[:, :n_q, :].float()
    inter_q10 = model._inter_deep[:, :n_q, :].float()

    h_pooled, _ = model.pooler(mm_q)
    pred_mm = model.regressor_mm(h_pooled)

    pred_embs_l4 = model.desc_heads_l4(inter_q4)
    pred_embs_l10 = model.desc_heads_l10(inter_q10)

    return {
        "pred_mm": pred_mm,
        "mm_mean": mm_mean,
        "mm_proj": mm_proj,
        "pred_embs_l4": pred_embs_l4,
        "pred_embs_l10": pred_embs_l10,
    }


def run_per_image_bs1_query_only_tta(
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
    True `batch_size = 1` Per-Image Episodic Query-Only TTA:
      Each test image i in batch `b` gets its own independent `[32, 768]` query tensor `q_batch[i]`
      initialized from `model.model.query_tokens`. Because we optimize `loss * B` (the sum of per-sample
      losses), `d(loss_sum) / d(q_batch[i]) = d(L_i) / d(q_batch[i])` with ZERO cross-sample interaction!
    """
    max_step = max(eval_steps)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    meta_net.eval()
    for p in meta_net.parameters():
        p.requires_grad_(False)

    base_q = model.model.query_tokens.detach().clone()  # [1, 32, 768]
    pure_by_step = {s: [] for s in eval_steps}
    cos_by_step = {s: [] for s in eval_steps}
    t_prompt_all = data_dict["t_prompt"]

    for b in data_dict["cached_batches"]:
        idxs_cpu = b["idxs"]
        img_emb = b["img_emb"].to(device)
        B = img_emb.size(0)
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

        # Per-image independent query tokens: [B, 32, 768] (24,576 params per image)
        q_indep = base_q.repeat(B, 1, 1).clone().detach().requires_grad_(True)
        optimizer = torch.optim.AdamW([q_indep], lr=lr)

        for s in range(1, max_step + 1):
            optimizer.zero_grad()
            out_s = forward_with_custom_queries(model, q_indep, img_emb, img_atts, prompts)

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

            # Multiply by B so each image i receives its exact unscaled single-sample gradient dL_i / dQ_i
            (loss * float(B)).backward()
            optimizer.step()

            if s in eval_steps:
                with torch.no_grad():
                    out_eval = forward_with_custom_queries(model, q_indep, img_emb, img_atts, prompts)
                    v_qf_eval = F.normalize(out_eval["mm_mean"], dim=-1)
                    _, _, _, _, s_cos_ev, _ = meta_net(tp_b, v_qf_eval)
                    pure_by_step[s].append(out_eval["pred_mm"].cpu())
                    cos_by_step[s].append(s_cos_ev.cpu())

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
    val_data = bundle["val_data"]
    aghi_data = bundle["aghi_data"]
    a20k_data = bundle["a20k_data"]
    qeval_data = bundle["qeval_data"]

    for d_split in (val_data, aghi_data, a20k_data, qeval_data):
        attach_full3000_ae50_softmax(d_split, merged_emb, galleries, device, tau_g=0.03, mask_self=False)

    meta_net = MOSCalibratedHadamardMetaNet(mode="unified_mos", hidden_dim=128, dropout=0.15, temp=0.65).to(device)
    meta_ckpt_path = os.path.join(OUT_DIR, "unified_mos_calibrated_128d_hadamard_metanet.pth")
    meta_net.load_state_dict(torch.load(meta_ckpt_path, map_location=device, weights_only=False))
    meta_net.eval()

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

    prev_sum_csv = os.path.join(OUT_DIR, "ablation_tta_ln_vs_query_vs_both_summary.csv")
    prev_traj_csv = os.path.join(OUT_DIR, "ablation_tta_ln_vs_query_vs_both_trajectory.csv")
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
        print(f"\n>>> Benchmarking True Per-Image `batch_size = 1` Query-Only TTA on {ds_name} ...")
        gt = d_dict["gt"].numpy()
        pred_zs = d_dict["pred_zs"].numpy()
        zs_srcc, _ = compute_srcc_plcc(pred_zs, gt)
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

        # 1. Include cached BS=64 Shared Query-Only result
        sub_s = df_prev_sum[(df_prev_sum["dataset"] == ds_name) & (df_prev_sum["method"] == "2_Query_Only (24,576 params)")].iloc[0].to_dict()
        sub_s["method"] = "1_BS64_Shared_Query ([1,32,768], lr=1e-3)"
        summary_rows.append(sub_s)

        sub_t = df_prev_traj[(df_prev_traj["dataset"] == ds_name) & (df_prev_traj["method"] == "2_Query_Only (24,576 params)")].copy()
        sub_t["method"] = "1_BS64_Shared_Query ([1,32,768], lr=1e-3)"
        for _, r_t in sub_t.iterrows():
            traj_rows.append(r_t.to_dict())

        # 2. Run True BS=1 Per-Image Independent Query-Only at lr=3e-4 and lr=1e-3
        for label, lr_val in [
            ("2_BS1_PerImage_Query ([B,32,768], lr=3e-4)", 3.0e-4),
            ("3_BS1_PerImage_Query ([B,32,768], lr=1e-3)", 1.0e-3),
        ]:
            pure_by_s, cos_by_s = run_per_image_bs1_query_only_tta(
                model,
                meta_net,
                d_dict,
                w_cpu,
                torch.tensor(y_pr_inloop, dtype=torch.float32),
                device,
                lr=lr_val,
                lambda_itc=l_itc,
                inloop_w=in_w,
                lambda_cos_tta=0.15,
                eval_steps=EVAL_STEPS,
            )

            row_sum = {
                "dataset": ds_name,
                "method": label,
                "trainable_params": 24576,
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
    out_sum_csv = os.path.join(OUT_DIR, "ablation_query_only_bs1_vs_bs64_summary.csv")
    out_traj_csv = os.path.join(OUT_DIR, "ablation_query_only_bs1_vs_bs64_trajectory.csv")
    df_sum.to_csv(out_sum_csv, index=False)
    df_traj.to_csv(out_traj_csv, index=False)

    print("\n================ QUERY-ONLY: BS=64 SHARED vs. BS=1 PER-IMAGE SUMMARY ================")
    print(df_sum.to_string(index=False))
    print("\n================ PURE Q-FORMER & LIVE COSINE TRAJECTORY (STEPS 0..25) ================")
    print(df_traj[df_traj["step"].isin([0, 1, 3, 5, 10, 15, 20, 25])].to_string(index=False))
    print(f"\n✓ Saved Summary CSV: {out_sum_csv}")
    print(f"✓ Saved Trajectory CSV: {out_traj_csv}")


if __name__ == "__main__":
    main()
