#!/usr/bin/env python3
"""
Stage-2 25-Step Query-Only TTA with Part 1 (Most-Sigma Aspect) & Part 2 (Top-10 Interp-B Source-Sigma Matched) y_pseudo
=======================================================================================================================
Evaluates how replacing standard Full-3000 Weighted-Average `y_pseudo` with:
  1. Part 1: Single Most-Sigma-Out-of-Mean Aspect Retrieval (`y_ret[i, k*(i)]`) & Sigma-Softmax Retrieval
  2. Part 2 (Interpretation B): Top-10 Similarity Cutoff + Source-to-Target Sigma-Deviation Matching
     (`Softmax(-|z_test - z_gal| / 0.5)` and `Sim + 4D-Sigma Cosine Match`)
  3. Layer-10 `Desc50` Aspect Forcing with Standard `w_asp` vs. Most-Sigma One-Hot `e_{k*(i)}` vs. Sigma-Softmax `Softmax(z/0.5)`
affects the 25-step Stage-2 Query-Only TTA trajectory (`Steps 0, 1, 5, 10, 15, 20, 25`) across:
  - `AGHI-QA (800)`
  - `AGIQA-20K (800)`
  - `Q-Eval (800)`
on the 32K-trained `CleanMetaNet` (`full32k_epoch_02` and `full32k_epoch_06`).
"""

import os
import sys
import time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/scratch")
import run_nocot_full32k_10epochs_qeval_and_ablations as base
from run_nocot_full32k_pure_ymg4_no_s1txt import run_stage2_loss_variant_tta_all_steps
from exp_metanet_sigma_selection_and_top10_sigma_match import compute_topk_similarity_matrices

_orig_compute_srcc_plcc = base.compute_srcc_plcc


def _safe_compute_srcc_plcc(preds, gts):
    preds = np.asarray(preds, dtype=np.float64)
    gts = np.asarray(gts, dtype=np.float64)
    if not np.isfinite(preds).all() or not np.isfinite(gts).all():
        return 0.0, 0.0
    return _orig_compute_srcc_plcc(preds, gts)


base.compute_srcc_plcc = _safe_compute_srcc_plcc


@torch.no_grad()
def build_ypseudo_dict_for_dataset(
    d_sp,
    bf,
    galleries_nocot,
    w_gal_np,
    mu_gal,
    sd_gal,
    z_gal_np,
    meta_net,
    device,
):
    N_ds = len(d_sp["df"])
    y_ret_full = bf["y_ret_ae50_full"].numpy()  # [N, 4]
    t_prompt_all = bf["t_prompt"]
    v_qformer_all = bf["v_qformer"]

    w_test_t, _, _, _, _, yc_test_t = meta_net(t_prompt_all.to(device), v_qformer_all.to(device))
    w_test_cpu = w_test_t.cpu()
    w_test_np = w_test_cpu.numpy()
    y_cos_np = yc_test_t.cpu().numpy()

    mu_ds = w_test_np.mean(axis=0, keepdims=True)
    sd_ds = w_test_np.std(axis=0, keepdims=True) + 1e-8
    z_test_galref = (w_test_np - mu_gal) / sd_gal
    z_test_dsref = (w_test_np - mu_ds) / sd_ds

    k_most_sigma_gal = np.argmax(z_test_galref, axis=1)
    k_most_sigma_ds = np.argmax(z_test_dsref, axis=1)

    w_sigma_softmax_np = torch.softmax(torch.from_numpy(z_test_dsref).float() / 0.5, dim=-1).numpy()
    w_onehot_most_sigma_np = np.zeros_like(w_test_np)
    w_onehot_most_sigma_np[np.arange(N_ds), k_most_sigma_ds] = 1.0

    # Compute Top-K (K=10) similarity & source-sigma matching matrices
    tgt_ae50_ds = d_sp["_tgt_embs_ordered"].float().clone()
    topk_sim, topk_idx, topk_mos, _, _ = compute_topk_similarity_matrices(
        tgt_ae50_ds, galleries_nocot, device, K=10
    )

    z_gal_t = torch.from_numpy(z_gal_np).float().to(device)
    z_gal_unit_t = F.normalize(z_gal_t, dim=-1)
    z_ds_t = torch.from_numpy(z_test_dsref).float().to(device)
    z_ds_unit_t = F.normalize(z_ds_t, dim=-1)

    y_top10_intB_pure_t05 = np.zeros((N_ds, 4), dtype=np.float32)
    y_top10_intB_4dvec = np.zeros((N_ds, 4), dtype=np.float32)
    y_top10_intB_4dcomb = np.zeros((N_ds, 4), dtype=np.float32)

    for k in range(4):
        sim_k = topk_sim[k]
        idx_k = topk_idx[k]
        mos_k = topk_mos[k]

        z_src_k = z_gal_t[idx_k, k]
        z_tgt_k_ds = z_ds_t[:, k].unsqueeze(-1)
        diff_ds = torch.abs(z_tgt_k_ds - z_src_k)

        z_src_4d = z_gal_unit_t[idx_k]
        cos_4d = (z_ds_unit_t.unsqueeze(1) * z_src_4d).sum(dim=-1)

        w_b_p05 = F.softmax(-diff_ds / 0.50, dim=-1)
        w_b_4d = F.softmax(cos_4d / 0.30, dim=-1)
        w_b_4dc = F.softmax(sim_k / 0.03 + 2.00 * cos_4d, dim=-1)

        y_top10_intB_pure_t05[:, k] = torch.sum(w_b_p05 * mos_k, dim=-1).cpu().numpy()
        y_top10_intB_4dvec[:, k] = torch.sum(w_b_4d * mos_k, dim=-1).cpu().numpy()
        y_top10_intB_4dcomb[:, k] = torch.sum(w_b_4dc * mos_k, dim=-1).cpu().numpy()

    idx_N = np.arange(N_ds)
    alpha_c = base.ALPHA_COS  # 0.08

    # 1. Baseline Full-3K MetaNet Weighted Avg
    y_full3k_wavg_pure = (w_test_np * y_ret_full).sum(axis=1)
    y_full3k_wavg_ycos = (1.0 - alpha_c) * y_full3k_wavg_pure + alpha_c * y_cos_np

    # 2. Part 1: Full-3K Most-Sigma Out of Mean Aspect (DSRef) & Sigma-Softmax
    y_part1_most_sigma_ds_pure = y_ret_full[idx_N, k_most_sigma_ds]
    y_part1_most_sigma_ds_ycos = (1.0 - alpha_c) * y_part1_most_sigma_ds_pure + alpha_c * y_cos_np

    y_part1_sigma_smax_pure = (w_sigma_softmax_np * y_ret_full).sum(axis=1)
    y_part1_sigma_smax_ycos = (1.0 - alpha_c) * y_part1_sigma_smax_pure + alpha_c * y_cos_np

    # 3. Part 2 (Interp B): Top-10 Pure Sigma-Match (t=0.5) on Most-Sigma Aspect
    y_part2_top10_sigmamatch_most_pure = y_top10_intB_pure_t05[idx_N, k_most_sigma_ds]
    y_part2_top10_sigmamatch_most_ycos = (
        1.0 - alpha_c
    ) * y_part2_top10_sigmamatch_most_pure + alpha_c * y_cos_np

    # 4. Part 2 (Interp B): Top-10 Pure Sigma-Match (t=0.5) Weighted Avg
    y_part2_top10_sigmamatch_wavg_pure = (w_test_np * y_top10_intB_pure_t05).sum(axis=1)
    y_part2_top10_sigmamatch_wavg_ycos = (
        1.0 - alpha_c
    ) * y_part2_top10_sigmamatch_wavg_pure + alpha_c * y_cos_np

    # 5. Part 2 (Interp B): Top-10 4D-Sigma Cosine Match on Most-Sigma Aspect & Weighted Avg
    y_part2_top10_4dcos_most_pure = y_top10_intB_4dvec[idx_N, k_most_sigma_ds]
    y_part2_top10_4dcos_most_ycos = (1.0 - alpha_c) * y_part2_top10_4dcos_most_pure + alpha_c * y_cos_np

    y_part2_top10_sim4dcos_wavg_pure = (w_test_np * y_top10_intB_4dcomb).sum(axis=1)
    y_part2_top10_sim4dcos_wavg_ycos = (
        1.0 - alpha_c
    ) * y_part2_top10_sim4dcos_wavg_pure + alpha_c * y_cos_np

    return {
        "w_test_cpu": w_test_cpu,
        "w_sigma_softmax_cpu": torch.from_numpy(w_sigma_softmax_np).float(),
        "w_onehot_most_sigma_cpu": torch.from_numpy(w_onehot_most_sigma_np).float(),
        "priors": [
            ("01_Full3K_MetaNet_WAvg (No y_cos)", y_full3k_wavg_pure, w_test_cpu),
            ("02_Full3K_MetaNet_WAvg (+0.08 y_cos)", y_full3k_wavg_ycos, w_test_cpu),
            ("03_Part1_MostSigma_Aspect (Full3K, No y_cos)", y_part1_most_sigma_ds_pure, w_test_cpu),
            ("04_Part1_MostSigma_Aspect (Full3K + 0.08 y_cos)", y_part1_most_sigma_ds_ycos, w_test_cpu),
            ("05_Part1_SigmaSoftmax_WAvg (Full3K, No y_cos)", y_part1_sigma_smax_pure, torch.from_numpy(w_sigma_softmax_np).float()),
            ("06_Part1_SigmaSoftmax_WAvg (Full3K + 0.08 y_cos)", y_part1_sigma_smax_ycos, torch.from_numpy(w_sigma_softmax_np).float()),
            ("07_Part2_Top10_InterpB_PureSigmaMatch_MostSigma (No y_cos)", y_part2_top10_sigmamatch_most_pure, w_test_cpu),
            ("08_Part2_Top10_InterpB_PureSigmaMatch_MostSigma (+0.08 y_cos)", y_part2_top10_sigmamatch_most_ycos, w_test_cpu),
            ("09_Part2_Top10_InterpB_PureSigmaMatch_MostSigma_OneHotL10 (No y_cos)", y_part2_top10_sigmamatch_most_pure, torch.from_numpy(w_onehot_most_sigma_np).float()),
            ("10_Part2_Top10_InterpB_PureSigmaMatch_WAvg (No y_cos)", y_part2_top10_sigmamatch_wavg_pure, w_test_cpu),
            ("11_Part2_Top10_InterpB_4DSigmaCos_MostSigma (No y_cos)", y_part2_top10_4dcos_most_pure, w_test_cpu),
            ("12_Part2_Top10_InterpB_SimPlus4DSigmaCos_WAvg (No y_cos)", y_part2_top10_sim4dcos_wavg_pure, w_test_cpu),
            ("13_Part2_Top10_InterpB_SimPlus4DSigmaCos_WAvg (+0.08 y_cos)", y_part2_top10_sim4dcos_wavg_ycos, w_test_cpu),
        ],
    }


def main():
    t0 = time.time()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("=" * 125, flush=True)
    print(f"STAGE-2 25-STEP QUERY-ONLY TTA WITH PART-1 MOST-SIGMA & PART-2 TOP-10 INTERP-B SIGMA-MATCHED y_pseudo | {device}", flush=True)
    print("=" * 125, flush=True)

    nocot_evalmi_emb = torch.load(base.NOCOT_EVALMI_EMB_PT, map_location="cpu", weights_only=False)
    nocot_cross_emb = torch.load(base.NOCOT_CROSS_EMB_PT, map_location="cpu", weights_only=False)
    gal_base = torch.load(base.GALLERY_CACHE_PT, map_location="cpu", weights_only=False)
    galleries_nocot = base.build_nocot_3000_gallery(gal_base, nocot_evalmi_emb, device)

    df_train_full = pd.read_csv(f"{base.EVALMI_SPLIT_DIR}/evalmi_train_full_gen_responses_PT1.csv")
    df_train_full.columns = df_train_full.columns.str.strip()
    df_train_full = df_train_full.dropna(subset=["gt_score"]).reset_index(drop=True)
    df_train_full["image_name"] = df_train_full["image_name"].astype(str).str.strip()
    df_train_full = df_train_full[df_train_full["image_name"].isin(nocot_evalmi_emb)].reset_index(drop=True)
    image_names_32k = df_train_full["image_name"].tolist()

    name_to_32k_idx = {nm: i for i, nm in enumerate(image_names_32k)}
    gal_name_to_idx = galleries_nocot["gal_name_to_idx"]
    M_gal = len(gal_name_to_idx)
    gal_ordered_32k_indices = [0] * M_gal
    for nm, g_idx in gal_name_to_idx.items():
        gal_ordered_32k_indices[g_idx] = name_to_32k_idx[nm]
    gal_ordered_32k_indices_t = torch.tensor(gal_ordered_32k_indices, dtype=torch.long)

    cross_vit_cache = torch.load(base.CROSS_VIT_CACHE_PT, map_location="cpu", weights_only=False)
    aghi_800 = base.build_cross_800_nocot_data_dict(base.AGHI_NOCOT_CSV, cross_vit_cache, nocot_cross_emb)
    a20k_800 = base.build_cross_800_nocot_data_dict(base.A20K_NOCOT_CSV, cross_vit_cache, nocot_cross_emb)
    qeval_800 = base.build_cross_800_nocot_data_dict(base.QEVAL_NOCOT_CSV, cross_vit_cache, nocot_cross_emb)
    del cross_vit_cache

    eval_benchmarks = [
        (0, "AGHI-QA (800)", aghi_800, 25),
        (1, "AGIQA-20K (800)", a20k_800, 25),
        (2, "Q-Eval (800)", qeval_800, 25),
    ]

    base.set_seed(base.SEED)
    model = base.Layer10TappedQFormer(device=device, tap_layer=base.TAP_LAYER, keep_vit=False).to(device)

    STAGE2_KEY_CONFIGS = [
        ("00_Full_4Loss", 1.00, 0.50, 0.20, 0.25),
        ("09_Desc50_Plus_Cos128", 1.00, 0.00, 0.00, 0.25),
        ("05_Only_Desc50", 1.00, 0.00, 0.00, 0.00),
    ]

    all_rows = []

    for ep_num in (2, 6):
        tag_label = f"full32k_epoch_{ep_num:02d}"
        ckpt_path = os.path.join(base.EPOCH_CKPT_DIR, f"epoch_{ep_num:02d}.pth")
        model.load_layer10_ckpt(ckpt_path)

        feat_32k_path = f"/home/ovais/QFormer_IQA_TTA/scratch/stage1_32k_features_nocot_ep{ep_num:02d}.pt"
        feat_32k = torch.load(feat_32k_path, map_location="cpu", weights_only=False)
        tp_gal = feat_32k["t_prompt"][gal_ordered_32k_indices_t].to(device)
        vq_gal = feat_32k["v_qformer"][gal_ordered_32k_indices_t].to(device)

        mn_path = os.path.join(base.ABL_OUT_DIR, f"metanet_32k_full4loss_{tag_label}.pth")
        meta_net = base.CleanMetaNet(use_shared=False, use_cos_in_gate=False, hidden_dim=128, dropout=0.15, temp=0.65).to(device)
        meta_net.load_state_dict(torch.load(mn_path, map_location=device, weights_only=False))
        meta_net.eval()

        with torch.no_grad():
            w_gal_t, _, _, _, _, _ = meta_net(tp_gal, vq_gal)
            w_gal_np = w_gal_t.cpu().numpy()

        mu_gal = w_gal_np.mean(axis=0, keepdims=True)
        sd_gal = w_gal_np.std(axis=0, keepdims=True) + 1e-8
        z_gal = (w_gal_np - mu_gal) / sd_gal

        for ds_idx, ds_label, d_sp, max_step in eval_benchmarks:
            N_ds = len(d_sp["df"])
            gt_np = d_sp["gt"].numpy()
            tb = base.build_prompt_coherent_batches(model, d_sp, seed=base.SEED, ds_idx=ds_idx, max_batch_size=64)
            bf = base.extract_stage1_features_nocot(model, d_sp, tb, galleries_nocot, device, mask_self=False)
            pred_zs_np = bf["pred_zs"].numpy()
            t_prompt_all = bf["t_prompt"]
            zs_s, zs_p = base.compute_srcc_plcc(pred_zs_np, gt_np)

            p_dict = build_ypseudo_dict_for_dataset(
                d_sp=d_sp,
                bf=bf,
                galleries_nocot=galleries_nocot,
                w_gal_np=w_gal_np,
                mu_gal=mu_gal,
                sd_gal=sd_gal,
                z_gal_np=z_gal,
                meta_net=meta_net,
                device=device,
            )

            print("\n" + "=" * 125, flush=True)
            print(f"  STAGE-2 25-STEP TTA TRAJECTORY: [{tag_label} | {ds_label}] (Zero-Shot = {zs_s:.4f} / {zs_p:.4f})", flush=True)
            print("=" * 125, flush=True)

            cached_pure_trajectories = {}

            for s2_name, wd10, witc, wpri, wcos in STAGE2_KEY_CONFIGS:
                print(f"\n  --- Stage-2 Loss Config: {s2_name} (w_d10={wd10}, w_itc={witc}, w_pri={wpri}, w_cos={wcos}) ---", flush=True)
                for p_name, y_prior_np, w_l10_cpu in p_dict["priors"]:
                    yp_s, yp_p = base.compute_srcc_plcc(y_prior_np, gt_np)
                    s0_b25_s, s0_b25_p = base.compute_srcc_plcc(0.75 * pred_zs_np + 0.25 * y_prior_np, gt_np)
                    s0_b15_s, s0_b15_p = base.compute_srcc_plcc(0.85 * pred_zs_np + 0.15 * y_prior_np, gt_np)

                    w_hash = float(w_l10_cpu[0, 0].item()) + float(w_l10_cpu[-1, -1].item()) * 100.0
                    if wpri == 0.0 and wcos == 0.0:
                        cache_key = (s2_name, round(w_hash, 6), "no_yprior_inloop")
                    else:
                        p_hash = float(y_prior_np[0]) + float(y_prior_np[-1]) * 100.0
                        cache_key = (s2_name, round(w_hash, 6), round(p_hash, 6))

                    if cache_key not in cached_pure_trajectories:
                        cached_pure_trajectories[cache_key] = run_stage2_loss_variant_tta_all_steps(
                            model=model,
                            meta_net=meta_net,
                            w_cpu=w_l10_cpu,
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
                    pure_by_step = cached_pure_trajectories[cache_key]

                    row = {
                        "ckpt_tag": tag_label,
                        "dataset": ds_label,
                        "s2_config": s2_name,
                        "prior_method": p_name,
                        "zs_srcc": round(zs_s, 4),
                        "zs_plcc": round(zs_p, 4),
                        "ypseudo_srcc": round(yp_s, 4),
                        "ypseudo_plcc": round(yp_p, 4),
                        "step0_b15_srcc": round(s0_b15_s, 4),
                        "step0_b25_srcc": round(s0_b25_s, 4),
                        "step0_b25_plcc": round(s0_b25_p, 4),
                        "step0_b25_gain": round(s0_b25_s - zs_s, 4),
                    }

                    best_pure_s, best_pure_step = zs_s, 0
                    best_b25_s, best_b25_step = s0_b25_s, 0
                    best_b15_s, best_b15_step = s0_b15_s, 0

                    for st in (1, 5, 10, 15, 20, 25):
                        p_st = pure_by_step[st]
                        ps, pp = base.compute_srcc_plcc(p_st, gt_np)
                        b25_s, b25_p = base.compute_srcc_plcc(0.75 * p_st + 0.25 * y_prior_np, gt_np)
                        b15_s, b15_p = base.compute_srcc_plcc(0.85 * p_st + 0.15 * y_prior_np, gt_np)

                        row[f"pure_s{st}_srcc"] = round(ps, 4)
                        row[f"pure_s{st}_plcc"] = round(pp, 4)
                        row[f"b25_s{st}_srcc"] = round(b25_s, 4)
                        row[f"b25_s{st}_plcc"] = round(b25_p, 4)
                        row[f"b15_s{st}_srcc"] = round(b15_s, 4)

                        if ps > best_pure_s:
                            best_pure_s, best_pure_step = ps, st
                        if b25_s > best_b25_s:
                            best_b25_s, best_b25_step = b25_s, st
                        if b15_s > best_b15_s:
                            best_b15_s, best_b15_step = b15_s, st

                    row["best_pure_srcc"] = round(best_pure_s, 4)
                    row["best_pure_step"] = best_pure_step
                    row["best_pure_gain"] = round(best_pure_s - zs_s, 4)
                    row["best_b25_srcc"] = round(best_b25_s, 4)
                    row["best_b25_step"] = best_b25_step
                    row["best_b25_gain"] = round(best_b25_s - zs_s, 4)
                    row["best_b15_srcc"] = round(best_b15_s, 4)
                    row["best_b15_step"] = best_b15_step
                    row["best_b15_gain"] = round(best_b15_s - zs_s, 4)

                    all_rows.append(row)
                    print(
                        f"    {p_name:<68} | yP={yp_s:.4f} | S0(b25)={s0_b25_s:.4f} ({s0_b25_s-zs_s:+.4f}) | "
                        f"Pure@5={row['pure_s5_srcc']:.4f} @15={row['pure_s15_srcc']:.4f} @25={row['pure_s25_srcc']:.4f} | "
                        f"B25@5={row['b25_s5_srcc']:.4f} @15={row['b25_s15_srcc']:.4f} @25={row['b25_s25_srcc']:.4f} "
                        f"[BestB25={best_b25_s:.4f}@{best_b25_step} ({best_b25_s-zs_s:+.4f})]",
                        flush=True,
                    )

    df_out = pd.DataFrame(all_rows)
    out_csv = os.path.join(base.ABL_OUT_DIR, "stage2_tta_top10_sigma_matched_25steps.csv")
    df_out.to_csv(out_csv, index=False)
    print(f"\n✓ Saved full 25-step Stage-2 TTA Top-10 Sigma-Matched CSV -> {out_csv} in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
