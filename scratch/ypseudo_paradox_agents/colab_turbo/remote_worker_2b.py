#!/usr/bin/env python3
"""
Colab GPU Worker 2B: Completes remaining `Exp 2B` Counterfactual Priors (`C1..C6b`)
across `AGIQA-20K (1320)` and `Q-Eval (800)` with `bfloat16` Tensor Core autocast & FP32 master weights.
"""

import os
import sys
import gc
import time
import random
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/content")
from standalone_qformer import (
    StandaloneLightweightQFormer,
    CleanMetaNet,
    compute_srcc_plcc,
    compute_weighted_aux_cosine_loss,
)

BUNDLE_PT = "/content/bundle_ag2_fp16.pt"
OUT_DIR = "/content/out_2b"

STEPS = (0, 1, 5, 10, 15, 20, 25)


def set_seed(s=42):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def zscore_np(x):
    x = np.asarray(x, dtype=np.float64)
    return (x - x.mean()) / (x.std() + 1e-12)


def safe_srcc_plcc(pred, gt):
    pred = np.asarray(pred, dtype=np.float64)
    if np.std(pred) < 1e-12:
        return 0.0, 0.0
    sr, pl = compute_srcc_plcc(pred, gt)
    return (0.0 if np.isnan(sr) else float(sr)), (0.0 if np.isnan(pl) else float(pl))


def solve_gamma_for_target_srcc(gt_np, noise_vec, target_srcc, mu_out, std_out):
    zg = zscore_np(gt_np)
    ze = zscore_np(noise_vec)
    ze = ze - float(np.dot(ze, zg) / len(zg)) * zg
    ze = zscore_np(ze)

    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        u = (1.0 - mid) * zg + mid * ze
        sr = float(spearmanr(u, gt_np)[0])
        if sr > target_srcc:
            lo = mid
        else:
            hi = mid

    best_g = 0.5 * (lo + hi)
    best_err = 999.0
    for g_try in np.linspace(max(0.0, best_g - 0.005), min(1.0, best_g + 0.005), 201):
        u_try = (1.0 - g_try) * zg + g_try * ze
        sr_try = float(spearmanr(u_try, gt_np)[0])
        err = abs(sr_try - target_srcc)
        if err < best_err:
            best_err = err
            best_g = float(g_try)

    u_final = (1.0 - best_g) * zg + best_g * ze
    y_cf = mu_out + std_out * zscore_np(u_final)
    return y_cf.astype(np.float64), best_g


def construct_counterfactual_targets(pred_zs_np, y_pseudo_np, gt_np, tok_batches_meta, v_qf_np, t_pr_np):
    N = len(gt_np)
    mu_ps = float(y_pseudo_np.mean())
    std_ps = float(y_pseudo_np.std() + 1e-12)
    target_srcc = float(spearmanr(y_pseudo_np, gt_np)[0])

    y_c1 = y_pseudo_np.copy()
    y_c2 = np.full(N, mu_ps, dtype=np.float64)
    y_c3 = np.zeros(N, dtype=np.float64)
    y_c3b = np.zeros(N, dtype=np.float64)
    y_c3c = np.zeros(N, dtype=np.float64)
    y_c4 = np.zeros(N, dtype=np.float64)

    for b in tok_batches_meta:
        idx = b["idxs"].numpy()
        xb = pred_zs_np[idx]
        yb = y_pseudo_np[idx]
        mx, my = float(xb.mean()), float(yb.mean())
        sx, sy = float(xb.std()), float(yb.std())

        y_c3[idx] = my
        y_c3b[idx] = my + (xb - mx)
        if len(idx) > 1 and sx > 1e-8 and sy > 1e-8:
            y_c3c[idx] = my + sy * ((xb - mx) / sx)
            y_c4[idx] = mx + sx * ((yb - my) / sy)
        else:
            y_c3c[idx] = my
            y_c4[idx] = mx

    y_c5_list = []
    for rseed in (101, 102):
        rng5 = np.random.RandomState(rseed)
        y_shuf = np.zeros(N, dtype=np.float64)
        for b in tok_batches_meta:
            idx = b["idxs"].numpy()
            perm_idx = rng5.permutation(len(idx))
            y_shuf[idx] = y_pseudo_np[idx[perm_idx]]
        y_c5_list.append(y_shuf)

    y_c6_list, gammas_c6 = [], []
    for rseed in (201, 202):
        rng6 = np.random.RandomState(rseed)
        eps_iid = rng6.randn(N)
        y_cf6, g6 = solve_gamma_for_target_srcc(gt_np, eps_iid, target_srcc, mu_ps, std_ps)
        y_c6_list.append(y_cf6)
        gammas_c6.append(g6)

    feat_mat = np.concatenate([v_qf_np, t_pr_np], axis=1).astype(np.float64)
    feat_mat = (feat_mat - feat_mat.mean(axis=0, keepdims=True)) / (feat_mat.std(axis=0, keepdims=True) + 1e-8)
    y_c6b_list, gammas_c6b = [], []
    for rseed in (301, 302):
        rng6b = np.random.RandomState(rseed)
        w_rand = rng6b.randn(feat_mat.shape[1])
        eps_feat = feat_mat @ w_rand
        y_cf6b, g6b = solve_gamma_for_target_srcc(gt_np, eps_feat, target_srcc, mu_ps, std_ps)
        y_c6b_list.append(y_cf6b)
        gammas_c6b.append(g6b)

    return [
        ("C1_Real_y_pseudo", [y_c1], {"gamma": np.nan}),
        ("C2_Constant_Global_Mean", [y_c2], {"gamma": np.nan}),
        ("C3_Batch_Mean_Only", [y_c3], {"gamma": np.nan}),
        ("C3b_Batch_Mean_Plus_MM_Centered", [y_c3b], {"gamma": np.nan}),
        ("C3c_Batch_Affine_Plus_MM_ZScore", [y_c3c], {"gamma": np.nan}),
        ("C4_Within_Batch_ZScore_Plus_MM_Affine", [y_c4], {"gamma": np.nan}),
        ("C5_Shuffled_Within_Batch", y_c5_list, {"gamma": np.nan}),
        ("C6_Synth_Noisy_GT_IID_MatchedSRCC", y_c6_list, {"gamma": float(np.mean(gammas_c6))}),
        ("C6b_Synth_Noisy_GT_FeatCorr_MatchedSRCC", y_c6b_list, {"gamma": float(np.mean(gammas_c6b))}),
    ]


def trim_tokens(ids_b, msk_b, n_q=32):
    txt_msk = msk_b[:, n_q:]
    active_cols = torch.nonzero(txt_msk.sum(dim=0) > 0, as_tuple=False)
    l_act = int(active_cols[-1].item()) + 1 if active_cols.numel() > 0 else 1
    return ids_b[:, :l_act], msk_b[:, : n_q + l_act]


def run_stage2_tta_fast(
    model, meta_net, sp_data, y_inloop_np, tok_meta, device, amp_dtype, weights=(1.0, 0.20, 0.40, 0.15), max_step=25, lr=1e-3
):
    w_d10, w_itc, w_pri, w_cos = weights
    eval_steps_sub = (1, 5, 10, 15, 20, 25)
    N = sp_data["N"]

    for p in meta_net.parameters():
        p.requires_grad_(False)
    meta_net.eval()

    for p in model.parameters():
        p.requires_grad_(False)
    model.model.query_tokens.requires_grad_(True)
    model.eval()

    tta_params = [model.model.query_tokens]
    q_snap = model.model.query_tokens.detach().clone()

    t_prompt_all = sp_data["t_prompt"]
    w_cpu = sp_data["w_cpu"]
    img_emb_ord = sp_data["img_emb_ordered_fp16"]
    y_inloop_t = torch.from_numpy(np.asarray(y_inloop_np, dtype=np.float32)).float()

    pure_by_step = {s: torch.zeros(N, dtype=torch.float32) for s in eval_steps_sub}
    need_l10 = (w_d10 != 0.0)
    need_itc = (w_itc != 0.0)
    use_scaler = (amp_dtype == torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    for b in tok_meta:
        idxs_cpu = b["idxs"]
        img_emb = img_emb_ord[idxs_cpu].to(device, dtype=amp_dtype, non_blocking=True)
        ids_t, msk_t = trim_tokens(
            b["input_ids"].to(device, non_blocking=True),
            b["mm_mask"].to(device, non_blocking=True),
            n_q=32,
        )
        tgt_embs = b["tgt_embs"].to(device, non_blocking=True) if need_l10 else None
        has_emb = b["has_emb"].to(device, non_blocking=True) if need_l10 else None
        text_feat_fixed = b["text_feat_fixed"].to(device, non_blocking=True) if need_itc else None

        w_b = w_cpu[idxs_cpu].to(device, non_blocking=True) if need_l10 else None
        y_inloop = y_inloop_t[idxs_cpu].to(device, non_blocking=True)
        tp_b = t_prompt_all[idxs_cpu].to(device, non_blocking=True) if (w_cos != 0.0) else None

        optimizer = torch.optim.AdamW(tta_params, lr=lr)
        for s in range(1, max_step + 1):
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                B_cur = img_emb.size(0)
                img_atts = torch.ones(img_emb.size()[:-1], dtype=torch.long, device=device)
                q_tok = model.model.query_tokens.expand(B_cur, -1, -1)
                mm_out = model.model.Qformer.bert(
                    ids_t,
                    query_embeds=q_tok,
                    attention_mask=msk_t,
                    encoder_hidden_states=img_emb,
                    encoder_attention_mask=img_atts,
                    return_dict=True,
                )
            mm_q = mm_out.last_hidden_state[:, :32, :].float()
            mm_mean = mm_q.mean(dim=1)
            pred_mm = model.regressor_mm(model.mean_ln(mm_mean))

            if (s - 1) in eval_steps_sub:
                pure_by_step[s - 1][idxs_cpu] = pred_mm.detach().cpu()

            loss = 0.0
            if w_d10 != 0.0:
                inter_q10 = model._inter_deep[:, :32, :].float()
                pred_embs_l10 = model.desc_heads_l10(inter_q10)
                loss = loss + w_d10 * compute_weighted_aux_cosine_loss(pred_embs_l10, tgt_embs, has_emb, w_b)
            if w_itc != 0.0:
                mm_proj = model.model.text_proj(mm_mean).float()
                mm_norm = F.normalize(mm_proj, dim=-1)
                loss = loss + w_itc * (1.0 - (mm_norm * text_feat_fixed).sum(dim=-1)).mean()
            if w_pri != 0.0:
                loss = loss + w_pri * F.mse_loss(pred_mm, y_inloop.detach())
            if w_cos != 0.0:
                v_qf_live = F.normalize(mm_mean, dim=-1)
                _, _, _, _, _, y_cos_live = meta_net(tp_b, v_qf_live)
                loss = loss + w_cos * F.mse_loss(y_cos_live, y_inloop.detach())

            if use_scaler:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                B_cur = img_emb.size(0)
                img_atts = torch.ones(img_emb.size()[:-1], dtype=torch.long, device=device)
                mm_out = model.model.Qformer.bert(
                    ids_t,
                    query_embeds=model.model.query_tokens.expand(B_cur, -1, -1),
                    attention_mask=msk_t,
                    encoder_hidden_states=img_emb,
                    encoder_attention_mask=img_atts,
                    return_dict=True,
                )
            mm_mean = mm_out.last_hidden_state[:, :32, :].float().mean(dim=1)
            pure_by_step[max_step][idxs_cpu] = model.regressor_mm(model.mean_ln(mm_mean)).cpu()
            model.model.query_tokens.copy_(q_snap)

    pure_np_by_step = {0: sp_data["pred_zs_np"].copy()}
    for s in eval_steps_sub:
        pure_np_by_step[s] = pure_by_step[s].numpy()
    return pure_np_by_step


def flush_2b_csvs(summary_rows, traj_rows):
    df_s = pd.DataFrame(summary_rows)
    df_s.to_csv(os.path.join(OUT_DIR, "exp2b_counterfactual_summary.csv"), index=False)
    df_s.to_csv(os.path.join(OUT_DIR, "exp2b_counterfactual_ypseudo_summary.csv"), index=False)
    pd.DataFrame(traj_rows).to_csv(os.path.join(OUT_DIR, "exp2b_counterfactual_trajectories.csv"), index=False)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.time()
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8) else torch.float16
    print(f"[Worker 2B] Device: {torch.cuda.get_device_name(0)} | amp_dtype={amp_dtype}", flush=True)

    sum_csv_path = os.path.join(OUT_DIR, "exp2b_counterfactual_summary.csv")
    traj_csv_path = os.path.join(OUT_DIR, "exp2b_counterfactual_trajectories.csv")
    summary_rows, traj_rows, done_keys = [], [], set()
    if os.path.exists(sum_csv_path) and os.path.exists(traj_csv_path):
        summary_rows = pd.read_csv(sum_csv_path).to_dict("records")
        traj_rows = pd.read_csv(traj_csv_path).to_dict("records")
        done_keys = {
            (str(r["dataset"]), str(r["loss_mode"]), str(r["batch_mode"]), str(r["counterfactual"]))
            for r in summary_rows
        }
        print(f"[Exp 2B Resume] Preserved {len(done_keys)} existing rows!", flush=True)

    b = torch.load(BUNDLE_PT, map_location="cpu", weights_only=False)
    sd_fp32 = {k: (v.float() if torch.is_floating_point(v) else v) for k, v in b["qf_sd"].items()}
    model = StandaloneLightweightQFormer(cfg_dict=b["cfg_dict"], device=device, tap_deep=10).to(device)
    model.load_state_dict(sd_fp32, strict=True)
    model.eval()

    meta_net = CleanMetaNet(use_shared=False, use_cos_in_gate=False, hidden_dim=128, dropout=0.15, temp=0.65).to(device)
    meta_net.load_state_dict(b["mn_sd"])
    meta_net.eval()

    for ds_name in ["AGIQA-20K (1320)", "Q-Eval (800)"]:
        sp_data = b["splits"][ds_name]
        N = sp_data["N"]
        gt_np = sp_data["gt_np"]
        pred_zs_np = sp_data["pred_zs_np"]
        y_pseudo_np = sp_data["y_pseudo_np"]
        v_qf_np = sp_data["v_qf_np"]
        t_pr_np = sp_data["t_pr_np"]
        tok_pc_meta = sp_data["tok_pc_meta"]
        tok_rand_meta = sp_data["tok_rand_meta"]

        zs_srcc, zs_plcc = safe_srcc_plcc(pred_zs_np, gt_np)
        ps_srcc, ps_plcc = safe_srcc_plcc(y_pseudo_np, gt_np)

        full4_subset = (
            None
            if ds_name == "AGIQA-20K (1320)"
            else {
                "C1_Real_y_pseudo",
                "C6_Synth_Noisy_GT_IID_MatchedSRCC",
                "C6b_Synth_Noisy_GT_FeatCorr_MatchedSRCC",
            }
        )
        configs = [
            ("Only_L_Prior_MSE", (0.0, 0.0, 0.40, 0.0), "PromptCoherent", tok_pc_meta, None),
            (
                "Only_L_Prior_MSE",
                (0.0, 0.0, 0.40, 0.0),
                "RandomShuffled",
                tok_rand_meta,
                {
                    "C1_Real_y_pseudo",
                    "C3_Batch_Mean_Only",
                    "C3b_Batch_Mean_Plus_MM_Centered",
                    "C4_Within_Batch_ZScore_Plus_MM_Affine",
                },
            ),
            ("Full_4Loss", (1.0, 0.20, 0.40, 0.15), "PromptCoherent", tok_pc_meta, full4_subset),
        ]

        for loss_mode, lweights, bmode, tmeta, subset_filter in configs:
            cf_specs = construct_counterfactual_targets(pred_zs_np, y_pseudo_np, gt_np, tmeta, v_qf_np, t_pr_np)
            for cf_name, y_cf_list, meta_info in cf_specs:
                if subset_filter is not None and cf_name not in subset_filter:
                    continue
                key = (ds_name, loss_mode, bmode, cf_name)
                if key in done_keys:
                    continue

                t_cf = time.time()
                cf_srccs, cf_plccs = [], []
                pure_sr_by_s = {s: [] for s in STEPS}
                pure_pl_by_s = {s: [] for s in STEPS}
                bcf_sr_by_s = {s: [] for s in STEPS}
                breal_sr_by_s = {s: [] for s in STEPS}
                snr_sig_s20, snr_noi_s20 = [], []

                for y_cf_arr in y_cf_list:
                    cs, cp = safe_srcc_plcc(y_cf_arr, gt_np)
                    cf_srccs.append(cs)
                    cf_plccs.append(cp)

                    pure_dict = run_stage2_tta_fast(
                        model, meta_net, sp_data, y_cf_arr, tmeta, device, amp_dtype,
                        weights=lweights, max_step=25, lr=1e-3
                    )

                    delta_s20 = pure_dict[20] - pred_zs_np
                    if np.std(delta_s20) > 1e-10:
                        zx, zg = zscore_np(pred_zs_np), zscore_np(gt_np)
                        zcf = zscore_np(y_cf_arr) if np.std(y_cf_arr) > 1e-10 else np.zeros_like(zg)
                        snr_sig_s20.append(float(pearsonr(delta_s20, zg - zx)[0]))
                        snr_noi_s20.append(float(pearsonr(delta_s20, zcf - zg)[0]) if np.std(zcf - zg) > 1e-10 else 0.0)
                    else:
                        snr_sig_s20.append(0.0)
                        snr_noi_s20.append(0.0)

                    for s in STEPS:
                        p_pure = pure_dict[s]
                        p_bcf = 0.75 * p_pure + 0.25 * y_cf_arr
                        p_breal = 0.75 * p_pure + 0.25 * y_pseudo_np
                        sp, plp = safe_srcc_plcc(p_pure, gt_np)
                        sbc, _ = safe_srcc_plcc(p_bcf, gt_np)
                        sbr, _ = safe_srcc_plcc(p_breal, gt_np)
                        pure_sr_by_s[s].append(sp)
                        pure_pl_by_s[s].append(plp)
                        bcf_sr_by_s[s].append(sbc)
                        breal_sr_by_s[s].append(sbr)

                mean_pure_sr = {s: float(np.mean(pure_sr_by_s[s])) for s in STEPS}
                mean_pure_pl = {s: float(np.mean(pure_pl_by_s[s])) for s in STEPS}
                mean_bcf_sr = {s: float(np.mean(bcf_sr_by_s[s])) for s in STEPS}
                mean_breal_sr = {s: float(np.mean(breal_sr_by_s[s])) for s in STEPS}

                for s in STEPS:
                    traj_rows.append({
                        "dataset": ds_name,
                        "loss_mode": loss_mode,
                        "batch_mode": bmode,
                        "counterfactual": cf_name,
                        "step": s,
                        "y_cf_srcc": float(np.mean(cf_srccs)),
                        "pure_b00_srcc": mean_pure_sr[s],
                        "pure_b00_plcc": mean_pure_pl[s],
                        "blend_cf_b25_srcc": mean_bcf_sr[s],
                        "blend_real_b25_srcc": mean_breal_sr[s],
                    })

                tta_steps = (1, 5, 10, 15, 20, 25)
                best_pure_s = max(tta_steps, key=lambda s: mean_pure_sr[s])
                best_bcf_s = max(tta_steps, key=lambda s: mean_bcf_sr[s])
                best_breal_s = max(tta_steps, key=lambda s: mean_breal_sr[s])

                summary_rows.append({
                    "dataset": ds_name,
                    "N": N,
                    "loss_mode": loss_mode,
                    "batch_mode": bmode,
                    "counterfactual": cf_name,
                    "n_subseeds": len(y_cf_list),
                    "gamma_noise": meta_info["gamma"],
                    "zs_srcc": zs_srcc,
                    "zs_plcc": zs_plcc,
                    "real_ypseudo_srcc": ps_srcc,
                    "y_cf_srcc": float(np.mean(cf_srccs)),
                    "y_cf_plcc": float(np.mean(cf_plccs)),
                    "pure_s05_srcc": mean_pure_sr[5],
                    "pure_s10_srcc": mean_pure_sr[10],
                    "pure_s20_srcc": mean_pure_sr[20],
                    "pure_s25_srcc": mean_pure_sr[25],
                    "pure_best_srcc": mean_pure_sr[best_pure_s],
                    "pure_best_step": best_pure_s,
                    "delta_pure_s20_vs_zs": mean_pure_sr[20] - zs_srcc,
                    "delta_pure_best_vs_zs": mean_pure_sr[best_pure_s] - zs_srcc,
                    "blend_cf_b25_s00_srcc": mean_bcf_sr[0],
                    "blend_cf_b25_s20_srcc": mean_bcf_sr[20],
                    "blend_cf_b25_s25_srcc": mean_bcf_sr[25],
                    "blend_cf_b25_best_srcc": mean_bcf_sr[best_bcf_s],
                    "blend_cf_b25_best_step": best_bcf_s,
                    "delta_blend_cf_s20_vs_s00": mean_bcf_sr[20] - mean_bcf_sr[0],
                    "delta_blend_cf_s20_vs_zs": mean_bcf_sr[20] - zs_srcc,
                    "blend_real_b25_s00_srcc": mean_breal_sr[0],
                    "blend_real_b25_s20_srcc": mean_breal_sr[20],
                    "blend_real_b25_best_srcc": mean_breal_sr[best_breal_s],
                    "delta_s20_corr_true_signal": float(np.mean(snr_sig_s20)),
                    "delta_s20_corr_cf_noise": float(np.mean(snr_noi_s20)),
                })
                done_keys.add(key)
                print(
                    f"  [{ds_name} | {loss_mode} | {bmode} | {cf_name}] "
                    f"Pure@20={mean_pure_sr[20]:.4f}({mean_pure_sr[20]-zs_srcc:+.4f}), "
                    f"Best={mean_pure_sr[best_pure_s]:.4f}@S{best_pure_s:02d} [{time.time()-t_cf:.1f}s]",
                    flush=True,
                )
                flush_2b_csvs(summary_rows, traj_rows)

    print(f"WORKER_2B_ALL_DONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
