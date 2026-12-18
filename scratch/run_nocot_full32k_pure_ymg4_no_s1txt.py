#!/usr/bin/env python3
"""
Pure y_MG4 (No Mixing with S1_txt) Stage-1 & Stage-2 Evaluation on Full-32K Non-CoT Layer-10 Checkpoints
========================================================================================================
Replaces:
    y_prior_old = 0.50 * S1_txt + 0.50 * y_MG4
With:
    y_prior_new = 1.00 * y_MG4  (0.00 * S1_txt)

Evaluates:
1. Stage-1 (9 MetaNet variants) with Pure y_MG4 (`w_s1txt = 0.0, w_mg4 = 1.0`) vs Old 50/50 mix
   across Epoch 2 (`epoch_02.pth`), Epoch 3 (`epoch_03.pth`), and Epoch 6 (`epoch_06.pth`).
2. Stage-2 Episodic TTA (`Steps 0..25`, recording every step 1..25) using `y_inloop = y_MG4`
   and `y_blend = (1 - beta) * y_pure + beta * y_MG4` across all 10 Stage-2 loss variants
   (highlighting `00_Full_4Loss`, `09_Desc50_Plus_Cos128`, `05_Only_Desc50`, `08_Only_Cos128`).
"""

import os
import sys
import gc
import json
import time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/scratch")
import run_nocot_full32k_10epochs_qeval_and_ablations as base


ALL_STEPS = tuple(range(1, 26))
REPORT_STEPS = (1, 2, 3, 5, 8, 10, 15, 20, 25)
BETA_SWEEP = (0.05, 0.10, 0.15, 0.20, 0.25)


def run_stage2_loss_variant_tta_all_steps(
    model,
    meta_net,
    w_cpu,
    y_prior_np,
    t_prompt_all,
    N,
    tok_batches,
    w_d10,
    w_itc,
    w_pri,
    w_cos,
    device,
    max_step=25,
    lr=1e-3,
):
    """
    Runs 25-step episodic Query-Only TTA where `y_prior_np = y_mg4_np` (pure y_MG4, no S1_txt mixing)
    and records `pure_by_step[s]` for EVERY step s in 1..max_step with zero extra forward passes.
    """
    eval_steps_sub = tuple(range(1, max_step + 1))
    need_l10 = w_d10 > 0.0
    need_itc = w_itc > 0.0

    for p in meta_net.parameters():
        p.requires_grad_(False)
    meta_net.eval()

    for p in model.parameters():
        p.requires_grad_(False)
    model.model.query_tokens.requires_grad_(True)
    model.eval()

    tta_params = [model.model.query_tokens]
    q_snap = model.model.query_tokens.detach().clone()

    pure_by_step = {s: torch.zeros(N, dtype=torch.float32) for s in eval_steps_sub}
    y_inloop_t = torch.from_numpy(y_prior_np).float()

    for b in tok_batches:
        idxs_cpu = b["idxs"]
        img_emb = b["img_emb"].to(device, dtype=torch.float32, non_blocking=True)
        input_ids = b["input_ids"].to(device, non_blocking=True)
        mm_mask = b["mm_mask"].to(device, non_blocking=True)
        tgt_embs = b["tgt_embs"].to(device, non_blocking=True) if need_l10 else None
        has_emb = b["has_emb"].to(device, non_blocking=True) if need_l10 else None
        text_feat_fixed = b["text_feat_fixed"].to(device, non_blocking=True) if need_itc else None

        w_b = w_cpu[idxs_cpu].to(device, non_blocking=True) if need_l10 else None
        y_inloop = y_inloop_t[idxs_cpu].to(device, non_blocking=True) if (w_pri > 0.0 or w_cos > 0.0) else None
        tp_b = t_prompt_all[idxs_cpu].to(device, non_blocking=True) if w_cos > 0.0 else None

        optimizer = torch.optim.AdamW(tta_params, lr=lr)
        for s in range(1, max_step + 1):
            optimizer.zero_grad()
            out = model.forward_cached_batch(
                img_emb, input_ids, mm_mask, need_l10=need_l10, need_itc=need_itc
            )
            pred_mm = out["pred_mm"]

            if (s - 1) in eval_steps_sub:
                pure_by_step[s - 1][idxs_cpu] = pred_mm.detach().cpu()

            loss = 0.0
            if w_d10 > 0.0:
                loss = loss + w_d10 * base.compute_weighted_aux_cosine_loss(
                    out["pred_embs_l10"], tgt_embs, has_emb, w_b
                )
            if w_itc > 0.0:
                mm_norm = F.normalize(out["mm_proj"], dim=-1)
                loss = loss + w_itc * (1.0 - (mm_norm * text_feat_fixed).sum(dim=-1)).mean()
            if w_pri > 0.0:
                loss = loss + w_pri * F.mse_loss(pred_mm, y_inloop.detach())
            if w_cos > 0.0:
                v_qf_live = F.normalize(out["mm_mean"], dim=-1)
                _, _, _, _, _, y_cos_live = meta_net(tp_b, v_qf_live)
                loss = loss + w_cos * F.mse_loss(y_cos_live, y_inloop.detach())

            loss.backward()
            optimizer.step()

        with torch.no_grad():
            out_end = model.forward_cached_batch(
                img_emb, input_ids, mm_mask, need_l10=False, need_itc=False
            )
            pure_by_step[max_step][idxs_cpu] = out_end["pred_mm"].cpu()
            model.model.query_tokens.copy_(q_snap)

        assert torch.equal(model.model.query_tokens, q_snap), "Episodic reset failed!"

    return {s: pure_by_step[s].numpy() for s in eval_steps_sub}


def run_pure_ymg4_for_epoch(
    model,
    ep_num,
    evalmi_800_nocot,
    eval_benchmarks,
    galleries_nocot,
    device,
    run_all_10_stage2=True,
):
    tag_label = f"full32k_epoch_{ep_num:02d}"
    print("\n" + "=" * 115, flush=True)
    print(f"  PURE y_MG4 (NO S1_txt MIXING) STAGE-1 & STAGE-2 EVALUATION FOR [{tag_label}]", flush=True)
    print("=" * 115, flush=True)

    base.set_seed(base.SEED)
    perm_800 = np.random.RandomState(base.SEED).permutation(len(evalmi_800_nocot["df"])).tolist()
    train_640 = base.split_ordered_data_dict(evalmi_800_nocot, perm_800[:640])
    val_160 = base.split_ordered_data_dict(evalmi_800_nocot, perm_800[640:])

    tok_tr = base.build_prompt_coherent_batches(model, train_640, seed=base.SEED, ds_idx=99, max_batch_size=64)
    tok_va = base.build_prompt_coherent_batches(model, val_160, seed=base.SEED, ds_idx=98, max_batch_size=64)
    tr_feat = base.extract_stage1_features_nocot(model, train_640, tok_tr, galleries_nocot, device, mask_self=True)
    va_feat = base.extract_stage1_features_nocot(model, val_160, tok_va, galleries_nocot, device, mask_self=True)

    bench_tok_batches = {}
    bench_feats = {}
    for ds_idx, ds_label, d_sp, _, _ in eval_benchmarks:
        tb = base.build_prompt_coherent_batches(model, d_sp, seed=base.SEED, ds_idx=ds_idx, max_batch_size=64)
        bench_tok_batches[ds_label] = tb
        bench_feats[ds_label] = base.extract_stage1_features_nocot(
            model, d_sp, tb, galleries_nocot, device, mask_self=False
        )

    s1_rows = []
    full_metanet = None
    rank_metanet = None

    for v_name, wm, wr, wk, wb in base.STAGE1_VARIANTS:
        mn_abl = base.train_stage1_ablation_metanet(
            tr_feat, va_feat, wm, wr, wk, wb, seed=base.SEED, device=device
        )
        if v_name == "00_Stage1_Full_4Loss":
            full_metanet = mn_abl
        elif v_name == "06_Stage1_Only_Rank":
            rank_metanet = mn_abl

        for _, ds_label, d_sp, _, _ in eval_benchmarks:
            bf = bench_feats[ds_label]
            gt_np = d_sp["gt"].numpy()
            pred_zs_np = bf["pred_zs"].numpy()
            s1_np = bf["S1_pt_gen"].numpy()

            zs_s, zs_p = base.compute_srcc_plcc(pred_zs_np, gt_np)
            s1_s, s1_p = base.compute_srcc_plcc(s1_np, gt_np)
            with torch.no_grad():
                w_d, _, _, _, _, yc_d = mn_abl(bf["t_prompt"].to(device), bf["v_qformer"].to(device))
            y_mg4 = (
                (1.0 - base.ALPHA_COS) * (w_d.cpu() * bf["y_ret_ae50_full"]).sum(dim=-1).numpy()
                + base.ALPHA_COS * yc_d.cpu().numpy()
            )

            # Old 50/50 mix vs New Pure y_mg4 (no S1_txt mixing)
            y_pri_old = 0.50 * s1_np + 0.50 * y_mg4
            y_s0_old = (1.0 - base.BETA_UNIV) * pred_zs_np + base.BETA_UNIV * y_pri_old

            y_pri_pure_mg4 = y_mg4
            y_s0_pure_mg4 = (1.0 - base.BETA_UNIV) * pred_zs_np + base.BETA_UNIV * y_pri_pure_mg4

            # Also scale-matched y_mg4 (matches mean/std of pred_zs_np so scale-free Rank MetaNet blends cleanly)
            mg4_std = float(np.std(y_mg4)) + 1e-8
            zs_std = float(np.std(pred_zs_np)) + 1e-8
            y_mg4_cal = (y_mg4 - float(np.mean(y_mg4))) / mg4_std * zs_std + float(np.mean(pred_zs_np))
            y_s0_cal_mg4 = (1.0 - base.BETA_UNIV) * pred_zs_np + base.BETA_UNIV * y_mg4_cal

            mg4_s, mg4_p = base.compute_srcc_plcc(y_mg4, gt_np)
            old_pri_s, old_pri_p = base.compute_srcc_plcc(y_pri_old, gt_np)
            old_s0_s, old_s0_p = base.compute_srcc_plcc(y_s0_old, gt_np)
            new_s0_s, new_s0_p = base.compute_srcc_plcc(y_s0_pure_mg4, gt_np)
            cal_s0_s, cal_s0_p = base.compute_srcc_plcc(y_s0_cal_mg4, gt_np)

            row = {
                "ckpt_tag": tag_label,
                "dataset": ds_label,
                "variant": v_name,
                "zs_srcc": round(zs_s, 4),
                "zs_plcc": round(zs_p, 4),
                "s1_txt_srcc": round(s1_s, 4),
                "old_prior_50_50_srcc": round(old_pri_s, 4),
                "pure_ymg4_prior_srcc": round(mg4_s, 4),
                "pure_ymg4_prior_plcc": round(mg4_p, 4),
                "prior_gain_vs_old_srcc": round(mg4_s - old_pri_s, 4),
                "old_step0_b25_srcc": round(old_s0_s, 4),
                "pure_ymg4_step0_b25_srcc": round(new_s0_s, 4),
                "pure_ymg4_step0_b25_plcc": round(new_s0_p, 4),
                "pure_ymg4_step0_b25_gain": round(new_s0_s - zs_s, 4),
                "cal_ymg4_step0_b25_srcc": round(cal_s0_s, 4),
                "cal_ymg4_step0_b25_gain": round(cal_s0_s - zs_s, 4),
            }
            for b_val in BETA_SWEEP:
                ys_b = (1.0 - b_val) * pred_zs_np + b_val * y_pri_pure_mg4
                bs_b, _ = base.compute_srcc_plcc(ys_b, gt_np)
                row[f"pure_ymg4_step0_b{int(b_val*100):02d}_srcc"] = round(bs_b, 4)
            s1_rows.append(row)

    df_s1 = pd.DataFrame(s1_rows)
    s1_csv = os.path.join(base.ABL_OUT_DIR, f"stage1_{tag_label}_pure_ymg4_no_s1txt.csv")
    df_s1.to_csv(s1_csv, index=False)
    print(f"\n--- Stage-1 Pure y_MG4 (No S1_txt) vs Old 50/50 Mix [{tag_label}] ---", flush=True)
    print(
        df_s1[
            [
                "dataset",
                "variant",
                "zs_srcc",
                "s1_txt_srcc",
                "old_prior_50_50_srcc",
                "pure_ymg4_prior_srcc",
                "prior_gain_vs_old_srcc",
                "old_step0_b25_srcc",
                "pure_ymg4_step0_b10_srcc",
                "pure_ymg4_step0_b15_srcc",
                "pure_ymg4_step0_b25_srcc",
                "cal_ymg4_step0_b25_srcc",
            ]
        ].to_string(index=False),
        flush=True,
    )

    # Stage-2 TTA with y_inloop = y_mg4 (pure y_MG4, zero S1_txt mixing)
    s2_rows = []
    s2_stepwise_rows = []

    variants_to_run = (
        base.STAGE2_VARIANTS
        if run_all_10_stage2
        else [
            v
            for v in base.STAGE2_VARIANTS
            if v[0] in ("00_Full_4Loss", "09_Desc50_Plus_Cos128", "05_Only_Desc50", "08_Only_Cos128")
        ]
    )

    for ds_idx, ds_label, d_sp, _, max_step in eval_benchmarks:
        N_ds = len(d_sp["df"])
        gt_np = d_sp["gt"].numpy()
        tb = bench_tok_batches[ds_label]
        bf = bench_feats[ds_label]

        pred_zs_np = bf["pred_zs"].numpy()
        s1_np = bf["S1_pt_gen"].numpy()
        y_ret_4 = bf["y_ret_ae50_full"]
        t_prompt_all = bf["t_prompt"]
        v_qformer_all = bf["v_qformer"]

        with torch.no_grad():
            w_dev, _, _, _, _, yc_dev = full_metanet(t_prompt_all.to(device), v_qformer_all.to(device))
            w_cpu = w_dev.cpu()
            y_cos_np = yc_dev.cpu().numpy()

            w_rk_dev, _, _, _, _, yc_rk_dev = rank_metanet(t_prompt_all.to(device), v_qformer_all.to(device))
            w_rk_cpu = w_rk_dev.cpu()
            y_cos_rk_np = yc_rk_dev.cpu().numpy()

        # PURE y_MG4 (No mixing with S1_txt!)
        y_mg4_np = (1.0 - base.ALPHA_COS) * (w_cpu * y_ret_4).sum(dim=-1).numpy() + base.ALPHA_COS * y_cos_np
        y_prior_np = y_mg4_np.copy()

        # Also Rank-MetaNet y_MG4 (scale-aligned to pred_zs_np)
        y_mg4_rk_raw = (1.0 - base.ALPHA_COS) * (w_rk_cpu * y_ret_4).sum(dim=-1).numpy() + base.ALPHA_COS * y_cos_rk_np
        y_mg4_rk_cal = (y_mg4_rk_raw - float(np.mean(y_mg4_rk_raw))) / (float(np.std(y_mg4_rk_raw)) + 1e-8) * (
            float(np.std(pred_zs_np)) + 1e-8
        ) + float(np.mean(pred_zs_np))

        y_s0_b25 = (1.0 - 0.25) * pred_zs_np + 0.25 * y_prior_np
        y_s0_b15 = (1.0 - 0.15) * pred_zs_np + 0.15 * y_prior_np
        y_s0_b10 = (1.0 - 0.10) * pred_zs_np + 0.10 * y_prior_np
        y_s0_rk_b25 = (1.0 - 0.25) * pred_zs_np + 0.25 * y_mg4_rk_cal

        zs_s, zs_p = base.compute_srcc_plcc(pred_zs_np, gt_np)
        s0_b25_s, s0_b25_p = base.compute_srcc_plcc(y_s0_b25, gt_np)
        s0_b15_s, s0_b15_p = base.compute_srcc_plcc(y_s0_b15, gt_np)
        s0_b10_s, s0_b10_p = base.compute_srcc_plcc(y_s0_b10, gt_np)
        s0_rk_s, s0_rk_p = base.compute_srcc_plcc(y_s0_rk_b25, gt_np)
        mg4_s, mg4_p = base.compute_srcc_plcc(y_mg4_np, gt_np)
        mg4_rk_s, mg4_rk_p = base.compute_srcc_plcc(y_mg4_rk_cal, gt_np)
        s1_s, _ = base.compute_srcc_plcc(s1_np, gt_np)

        print(
            f"\n>>> [{tag_label}] {ds_label} | ZS={zs_s:.4f}/{zs_p:.4f} | (dropped S1_Txt={s1_s:.4f}) | "
            f"Pure_yMG4(4Loss)={mg4_s:.4f}/{mg4_p:.4f} | Pure_yMG4(Rank)={mg4_rk_s:.4f}/{mg4_rk_p:.4f} | "
            f"Step0(b=0.25)={s0_b25_s:.4f} ({s0_b25_s-zs_s:+.4f}) | Step0(b=0.15)={s0_b15_s:.4f} ({s0_b15_s-zs_s:+.4f}) | "
            f"Step0_Rank(b=0.25)={s0_rk_s:.4f} ({s0_rk_s-zs_s:+.4f})",
            flush=True,
        )

        for v_name, wd10, witc, wpri, wcos in variants_to_run:
            t_v = time.time()
            pure_by_step = run_stage2_loss_variant_tta_all_steps(
                model=model,
                meta_net=full_metanet,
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

            # Record full step-by-step trajectory (Steps 0..25)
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
                    "blend_b10_srcc": round(s0_b10_s, 4),
                    "blend_b10_gain_srcc": round(s0_b10_s - zs_s, 4),
                    "blend_rank_b25_srcc": round(s0_rk_s, 4),
                    "blend_rank_b25_gain_srcc": round(s0_rk_s - zs_s, 4),
                }
            )

            for st in range(1, max_step + 1):
                p_pure = pure_by_step[st]
                ps, pp = base.compute_srcc_plcc(p_pure, gt_np)
                b25_s, b25_p = base.compute_srcc_plcc(0.75 * p_pure + 0.25 * y_prior_np, gt_np)
                b15_s, b15_p = base.compute_srcc_plcc(0.85 * p_pure + 0.15 * y_prior_np, gt_np)
                b10_s, b10_p = base.compute_srcc_plcc(0.90 * p_pure + 0.10 * y_prior_np, gt_np)
                brk_s, brk_p = base.compute_srcc_plcc(0.75 * p_pure + 0.25 * y_mg4_rk_cal, gt_np)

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
                        "blend_b10_srcc": round(b10_s, 4),
                        "blend_b10_gain_srcc": round(b10_s - zs_s, 4),
                        "blend_rank_b25_srcc": round(brk_s, 4),
                        "blend_rank_b25_gain_srcc": round(brk_s - zs_s, 4),
                    }
                )

            rec = {
                "ckpt_tag": tag_label,
                "dataset": ds_label,
                "variant": v_name,
                "w_d10": wd10,
                "w_itc": witc,
                "w_pri": wpri,
                "w_cos": wcos,
                "zs_srcc": round(zs_s, 4),
                "zs_plcc": round(zs_p, 4),
                "pure_ymg4_srcc": round(mg4_s, 4),
                "pure_ymg4_plcc": round(mg4_p, 4),
                "rank_ymg4_srcc": round(mg4_rk_s, 4),
                "step0_b25_srcc": round(s0_b25_s, 4),
                "step0_b25_plcc": round(s0_b25_p, 4),
                "step0_b15_srcc": round(s0_b15_s, 4),
                "step0_b10_srcc": round(s0_b10_s, 4),
                "step0_rank_b25_srcc": round(s0_rk_s, 4),
            }

            best_pure_s, best_pure_p, best_pure_st = -1.0, -1.0, 0
            best_b25_s, best_b25_p, best_b25_st = -1.0, -1.0, 0
            best_b15_s, best_b15_p, best_b15_st = -1.0, -1.0, 0
            best_brk_s, best_brk_p, best_brk_st = -1.0, -1.0, 0

            for st in (1, 5, 10, 15, 20, 25):
                p_pure = pure_by_step[st]
                p_b25 = 0.75 * p_pure + 0.25 * y_prior_np
                p_b15 = 0.85 * p_pure + 0.15 * y_prior_np
                p_brk = 0.75 * p_pure + 0.25 * y_mg4_rk_cal

                ps, pp = base.compute_srcc_plcc(p_pure, gt_np)
                bs25, bp25 = base.compute_srcc_plcc(p_b25, gt_np)
                bs15, bp15 = base.compute_srcc_plcc(p_b15, gt_np)
                bsrk, bprk = base.compute_srcc_plcc(p_brk, gt_np)

                rec[f"pure_s{st}_srcc"] = round(ps, 4)
                rec[f"pure_s{st}_plcc"] = round(pp, 4)
                rec[f"blend_s{st}_srcc"] = round(bs25, 4)
                rec[f"blend_s{st}_plcc"] = round(bp25, 4)
                rec[f"blend_b15_s{st}_srcc"] = round(bs15, 4)
                rec[f"blend_rank_b25_s{st}_srcc"] = round(bsrk, 4)

                if ps > best_pure_s:
                    best_pure_s, best_pure_p, best_pure_st = ps, pp, st
                if bs25 > best_b25_s:
                    best_b25_s, best_b25_p, best_b25_st = bs25, bp25, st
                if bs15 > best_b15_s:
                    best_b15_s, best_b15_p, best_b15_st = bs15, bp15, st
                if bsrk > best_brk_s:
                    best_brk_s, best_brk_p, best_brk_st = bsrk, bprk, st

            rec["pure_s5_gain_srcc"] = round(rec["pure_s5_srcc"] - zs_s, 4)
            rec["pure_s25_gain_srcc"] = round(rec["pure_s25_srcc"] - zs_s, 4)
            rec["pure_best_step"] = best_pure_st
            rec["pure_best_srcc"] = round(best_pure_s, 4)
            rec["pure_best_plcc"] = round(best_pure_p, 4)
            rec["pure_best_gain_srcc"] = round(best_pure_s - zs_s, 4)

            rec["blend_s5_gain_srcc"] = round(rec["blend_s5_srcc"] - zs_s, 4)
            rec["blend_s25_gain_srcc"] = round(rec["blend_s25_srcc"] - zs_s, 4)
            rec["blend_best_step"] = best_b25_st
            rec["blend_best_srcc"] = round(best_b25_s, 4)
            rec["blend_best_plcc"] = round(best_b25_p, 4)
            rec["blend_best_gain_srcc"] = round(best_b25_s - zs_s, 4)

            rec["blend_b15_best_step"] = best_b15_st
            rec["blend_b15_best_srcc"] = round(best_b15_s, 4)
            rec["blend_b15_best_gain_srcc"] = round(best_b15_s - zs_s, 4)

            rec["blend_rank_b25_best_step"] = best_brk_st
            rec["blend_rank_b25_best_srcc"] = round(best_brk_s, 4)
            rec["blend_rank_b25_best_gain_srcc"] = round(best_brk_s - zs_s, 4)

            s2_rows.append(rec)
            print(
                f"  [{v_name:<22}] "
                f"Pure@5={rec['pure_s5_srcc']:.4f} ({rec['pure_s5_gain_srcc']:+.4f}) | "
                f"Pure@25={rec['pure_s25_srcc']:.4f} ({rec['pure_s25_gain_srcc']:+.4f}) | "
                f"Blend(b=.25)@5={rec['blend_s5_srcc']:.4f} ({rec['blend_s5_gain_srcc']:+.4f}) | "
                f"Blend(b=.25)@25={rec['blend_s25_srcc']:.4f} ({rec['blend_s25_gain_srcc']:+.4f}) | "
                f"Blend(b=.15)@25={rec['blend_b15_s25_srcc']:.4f} ({rec['blend_b15_s25_srcc']-zs_s:+.4f}) | "
                f"BlendRank(b=.25)@25={rec['blend_rank_b25_s25_srcc']:.4f} ({rec['blend_rank_b25_s25_srcc']-zs_s:+.4f}) "
                f"[{time.time()-t_v:.1f}s]",
                flush=True,
            )

    df_s2 = pd.DataFrame(s2_rows)
    df_s2_steps = pd.DataFrame(s2_stepwise_rows)
    df_s2.to_csv(os.path.join(base.ABL_OUT_DIR, f"stage2_{tag_label}_pure_ymg4_no_s1txt.csv"), index=False)
    df_s2_steps.to_csv(
        os.path.join(base.ABL_OUT_DIR, f"stage2_{tag_label}_pure_ymg4_all25steps.csv"), index=False
    )
    return df_s1, df_s2, df_s2_steps


def main():
    t0 = time.time()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("=" * 115, flush=True)
    print(f"PURE y_MG4 (NO S1_txt MIXING) EVALUATION ON SAVED 32K NON-COT CHECKPOINTS | {device}", flush=True)
    print("=" * 115, flush=True)

    nocot_evalmi_emb = torch.load(base.NOCOT_EVALMI_EMB_PT, map_location="cpu", weights_only=False)
    nocot_cross_emb = torch.load(base.NOCOT_CROSS_EMB_PT, map_location="cpu", weights_only=False)
    qdesc_map, _ = base.load_evalmi_nocot_desc_map(base.NOCOT_EVALMI_CSV)

    bundle = torch.load(base.EVALMI_METAGATE_BUNDLE_PT, map_location="cpu", weights_only=False)
    cross_vit_cache = torch.load(base.CROSS_VIT_CACHE_PT, map_location="cpu", weights_only=False)
    gal_base = torch.load(base.GALLERY_CACHE_PT, map_location="cpu", weights_only=False)

    aghi_800 = base.build_cross_800_nocot_data_dict(base.AGHI_NOCOT_CSV, cross_vit_cache, nocot_cross_emb)
    a20k_800 = base.build_cross_800_nocot_data_dict(base.A20K_NOCOT_CSV, cross_vit_cache, nocot_cross_emb)
    qeval_800 = base.build_cross_800_nocot_data_dict(base.QEVAL_NOCOT_CSV, cross_vit_cache, nocot_cross_emb)

    galleries_nocot = base.build_nocot_3000_gallery(gal_base, nocot_evalmi_emb, device)
    evalmi_800_nocot = base.attach_nocot_descriptions_to_evalmi_train(
        bundle["train_data"], qdesc_map, nocot_evalmi_emb
    )

    eval_benchmarks = [
        (0, "AGHI-QA (800)", aghi_800, 5, 25),
        (1, "AGIQA-20K (800)", a20k_800, 5, 25),
        (2, "Q-Eval (800)", qeval_800, 5, 25),
    ]

    base.set_seed(base.SEED)
    model = base.Layer10TappedQFormer(device=device, tap_layer=base.TAP_LAYER, keep_vit=False).to(device)

    all_s1, all_s2, all_steps = [], [], []
    # Run Epoch 2 (best cross-dataset epoch) and Epoch 6 (best ID val epoch)
    for ep_num in (2, 6):
        ckpt_p = os.path.join(base.EPOCH_CKPT_DIR, f"epoch_{ep_num:02d}.pth")
        model.load_layer10_ckpt(ckpt_p)
        df_s1, df_s2, df_steps = run_pure_ymg4_for_epoch(
            model,
            ep_num,
            evalmi_800_nocot,
            eval_benchmarks,
            galleries_nocot,
            device,
            run_all_10_stage2=True,
        )
        all_s1.append(df_s1)
        all_s2.append(df_s2)
        all_steps.append(df_steps)

    pd.concat(all_s1, ignore_index=True).to_csv(
        os.path.join(base.ABL_OUT_DIR, "stage1_pure_ymg4_no_s1txt_ep02_ep06.csv"), index=False
    )
    pd.concat(all_s2, ignore_index=True).to_csv(
        os.path.join(base.ABL_OUT_DIR, "stage2_pure_ymg4_no_s1txt_ep02_ep06.csv"), index=False
    )
    pd.concat(all_steps, ignore_index=True).to_csv(
        os.path.join(base.ABL_OUT_DIR, "stage2_pure_ymg4_no_s1txt_all25steps_ep02_ep06.csv"), index=False
    )

    print("\n" + "=" * 115, flush=True)
    print(f"✓ COMPLETED PURE y_MG4 (NO S1_txt MIXING) EVALUATION IN {(time.time()-t0)/60.0:.2f} MIN!", flush=True)
    print("=" * 115, flush=True)


if __name__ == "__main__":
    main()
