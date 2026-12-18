#!/usr/bin/env python3
"""
Scale-Free Differentiable Pearson Correlation (PLCC) Dual-Highway TTA Ablation

Evaluates scale-free TTA optimization using direct PLCC correlation loss:
  L_PLCC(u, v) = 2.0 * (1.0 - r_pearson(u, v))
eliminating mean shift and variance collapse on:
  - AGIQA-20K (1320) (Full test set)
  - AGHI-QA (800) (Full test set)
  - Q-Eval (800) (Standardized 800 prompt-coherent subset)

Conditions evaluated:
  - C1: 01_DualHighway_ScaleFree:         w_d10=1.0, w_itc=0.00, w_pri_plcc=0.40, w_cos_plcc=0.15
  - C2: 02_MM_ScaleFree_Plus_Desc10:      w_d10=1.0, w_itc=0.00, w_pri_plcc=0.40, w_cos_plcc=0.00
  - C3: 03_Cos128_ScaleFree_Plus_Desc10:  w_d10=1.0, w_itc=0.00, w_pri_plcc=0.00, w_cos_plcc=0.15
  - C4: 04_DualHighway_ScaleFree_NoDesc10:w_d10=0.0, w_itc=0.00, w_pri_plcc=0.40, w_cos_plcc=0.15
  - C5: 05_Full4_ScaleFree:               w_d10=1.0, w_itc=0.20, w_pri_plcc=0.40, w_cos_plcc=0.15

Trainable parameters: query_tokens ONLY (24,576 parameters).
Optimizer: AdamW, lr=1e-3, Steps=25, micro_bs=16, episodic reset.
"""

import os
import sys
import time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

torch.set_num_threads(4)

# Setup workspace paths
WORK_DIR = "/home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files"
sys.path.insert(0, WORK_DIR)
sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/scratch")

from agent4_utils import (
    load_seed42_models,
    extract_stage1_all_signals,
    compute_srcc_plcc,
    compute_weighted_aux_cosine_loss,
    forward_cached_batch_fast,
    AMP_GRAD_SCALE,
    EMBEDDINGS_PT,
    CROSS_EMBEDDINGS_PT,
    GALLERY_CACHE_PT,
    EVALMI_METAGATE_BUNDLE_PT,
    QEVAL_FULL_CACHE_PT,
    subsample_cached_data_dict,
    set_seed,
)

SUMMARY_CSV = os.path.join(WORK_DIR, "exp_scalefree_plcc_summary.csv")
TRAJ_CSV = os.path.join(WORK_DIR, "exp_scalefree_plcc_trajectory.csv")
BASELINE_MSE_CSV = os.path.join(WORK_DIR, "exp_final_cos128_desc10_summary.csv")

TARGET_DATASETS = [
    "AGIQA-20K (1320)",
    "AGHI-QA (800)",
    "Q-Eval (800)",
]

# (cond_name, w_d10, w_itc, w_pri_plcc, w_cos_plcc)
CONDITIONS = [
    ("01_DualHighway_ScaleFree",          1.00, 0.00, 0.40, 0.15),
    ("02_MM_ScaleFree_Plus_Desc10",       1.00, 0.00, 0.40, 0.00),
    ("03_Cos128_ScaleFree_Plus_Desc10",   1.00, 0.00, 0.00, 0.15),
    ("04_DualHighway_ScaleFree_NoDesc10", 0.00, 0.00, 0.40, 0.15),
    ("05_Full4_ScaleFree",                1.00, 0.20, 0.40, 0.15),
]

EVAL_STEPS = (0, 1, 5, 10, 15, 20, 25)
LR = 1e-3
MICRO_BS = 16


def plcc_loss(u: torch.Tensor, v: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Scale-Free Differentiable Pearson Correlation Loss:
    L_PLCC(u, v) = 2.0 * (1.0 - r_pearson(u, v))
    where r_pearson(u, v) = sum((u - u_mean)*(v - v_mean)) / (sqrt(sum((u - u_mean)^2) * sum((v - v_mean)^2)) + eps).

    Key Invariances:
      1. Zero mean shift: d L_PLCC / d u has identically zero sum across batch.
      2. Zero scale/variance bias: invariant to affine scaling v' = a * v + b (a > 0).
      3. Zero label drift: cannot collapse student variance or force distribution shift.
    """
    u_c = u - u.mean()
    v_c = v - v.mean()
    cov = torch.sum(u_c * v_c)
    norm_u = torch.sqrt(torch.sum(u_c ** 2) + eps)
    norm_v = torch.sqrt(torch.sum(v_c ** 2) + eps)
    r = cov / (norm_u * norm_v + eps)
    r = torch.clamp(r, -1.0, 1.0)
    return 2.0 * (1.0 - r)


def run_tta_scalefree_plcc(
    model,
    meta_net,
    w_cpu,
    y_inloop_np,
    t_prompt_all,
    N,
    tok_batches,
    w_d10,
    w_itc,
    w_pri_plcc,
    w_cos_plcc,
    device,
    eval_steps=(0, 1, 5, 10, 15, 20, 25),
    lr=1e-3,
    micro_bs=16,
):
    """
    Runs episodic Query_Tokens ONLY (24,576 parameters) TTA using scale-free PLCC correlation losses
    and Layer-10 multi-aspect cosine grounding.
    Evaluates pure multimodal predictions pure_pred_mm_np across eval_steps.
    Guarantees strict episodic reset back to pretrained snapshot q_snap after every test batch.
    """
    max_step = max(eval_steps)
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

    pure_by_step = {s: torch.zeros(N, dtype=torch.float32) for s in eval_steps}
    y_inloop_t = torch.from_numpy(np.asarray(y_inloop_np, dtype=np.float32))

    for b in tok_batches:
        idxs_cpu = b["idxs"]
        B = len(idxs_cpu)
        img_emb_all = b["img_emb"]
        input_ids_all = b["input_ids"]
        mm_mask_all = b["mm_mask"]
        tgt_embs_all = b["tgt_embs"] if need_l10 else None
        has_emb_all = b["has_emb"] if need_l10 else None
        v_tot = float(has_emb_all.bool().sum().item()) if need_l10 else 0.0
        text_feat_all = b["text_feat_fixed"] if need_itc else None

        w_b_all = w_cpu[idxs_cpu] if need_l10 else None
        y_inloop_all = y_inloop_t[idxs_cpu] if (w_pri_plcc > 0.0 or w_cos_plcc > 0.0) else None
        tp_b_all = t_prompt_all[idxs_cpu] if w_cos_plcc > 0.0 else None

        if max_step == 0:
            with torch.no_grad():
                for m0 in range(0, B, micro_bs):
                    m1 = min(m0 + micro_bs, B)
                    out0 = forward_cached_batch_fast(
                        model,
                        img_emb_all[m0:m1].to(device, dtype=torch.float32, non_blocking=True),
                        input_ids_all[m0:m1].to(device, non_blocking=True),
                        mm_mask_all[m0:m1].to(device, non_blocking=True),
                        need_l10=False,
                        need_itc=False,
                    )
                    pure_by_step[0][idxs_cpu[m0:m1]] = out0["pred_mm"].cpu()
            continue

        optimizer = torch.optim.AdamW(tta_params, lr=lr)
        has_any_loss = (w_d10 > 0.0) or (w_itc > 0.0) or (w_pri_plcc > 0.0) or (w_cos_plcc > 0.0)
        yi_full_dev = y_inloop_all.to(device, non_blocking=True).detach() if (w_pri_plcc > 0.0 or w_cos_plcc > 0.0) else None

        for s in range(1, max_step + 1):
            optimizer.zero_grad(set_to_none=True)
            record_prev = (s - 1) in pure_by_step

            preds_chunks = []
            y_cos_chunks = []
            loss_accum = torch.tensor(0.0, device=device)

            for m0 in range(0, B, micro_bs):
                m1 = min(m0 + micro_bs, B)
                mb_len = float(m1 - m0)
                scale_b = mb_len / float(B)

                img_m = img_emb_all[m0:m1].to(device, dtype=torch.float32, non_blocking=True)
                ids_m = input_ids_all[m0:m1].to(device, non_blocking=True)
                msk_m = mm_mask_all[m0:m1].to(device, non_blocking=True)

                out = forward_cached_batch_fast(
                    model, img_m, ids_m, msk_m, need_l10=need_l10, need_itc=need_itc
                )
                pred_mm = out["pred_mm"]
                preds_chunks.append(pred_mm)

                if record_prev:
                    pure_by_step[s - 1][idxs_cpu[m0:m1]] = pred_mm.detach().cpu()

                if w_d10 > 0.0 and v_tot > 0.0:
                    he_m = has_emb_all[m0:m1].to(device, non_blocking=True)
                    v_m = float(he_m.bool().sum().item())
                    if v_m > 0.0:
                        te_m = tgt_embs_all[m0:m1].to(device, non_blocking=True)
                        wb_m = w_b_all[m0:m1].to(device, non_blocking=True)
                        l_d10_m = compute_weighted_aux_cosine_loss(out["pred_embs_l10"], te_m, he_m, wb_m)
                        loss_accum = loss_accum + w_d10 * (v_m / v_tot) * l_d10_m

                if w_itc > 0.0:
                    tf_m = text_feat_all[m0:m1].to(device, non_blocking=True)
                    mm_norm = F.normalize(out["mm_proj"], dim=-1)
                    l_itc_m = (1.0 - (mm_norm * tf_m).sum(dim=-1)).mean()
                    loss_accum = loss_accum + w_itc * scale_b * l_itc_m

                if w_cos_plcc > 0.0:
                    tp_m = tp_b_all[m0:m1].to(device, non_blocking=True)
                    v_qf_live = F.normalize(out["mm_mean"], dim=-1)
                    _, _, _, _, _, y_cos_live = meta_net(tp_m, v_qf_live)
                    y_cos_chunks.append(y_cos_live)

            if has_any_loss:
                if w_pri_plcc > 0.0:
                    pred_mm_full = torch.cat(preds_chunks, dim=0)
                    l_pri = plcc_loss(pred_mm_full, yi_full_dev)
                    loss_accum = loss_accum + w_pri_plcc * l_pri

                if w_cos_plcc > 0.0:
                    y_cos_full = torch.cat(y_cos_chunks, dim=0)
                    l_cos = plcc_loss(y_cos_full, yi_full_dev)
                    loss_accum = loss_accum + w_cos_plcc * l_cos

                if loss_accum.requires_grad:
                    (AMP_GRAD_SCALE * loss_accum).backward()
                    if model.model.query_tokens.grad is not None:
                        model.model.query_tokens.grad.mul_(1.0 / AMP_GRAD_SCALE)
                    optimizer.step()

        # Step 25 evaluation
        with torch.no_grad():
            if max_step in pure_by_step:
                for m0 in range(0, B, micro_bs):
                    m1 = min(m0 + micro_bs, B)
                    out_end = forward_cached_batch_fast(
                        model,
                        img_emb_all[m0:m1].to(device, dtype=torch.float32, non_blocking=True),
                        input_ids_all[m0:m1].to(device, non_blocking=True),
                        mm_mask_all[m0:m1].to(device, non_blocking=True),
                        need_l10=False,
                        need_itc=False,
                    )
                    pure_by_step[max_step][idxs_cpu[m0:m1]] = out_end["pred_mm"].cpu()
            model.model.query_tokens.copy_(q_snap)

        assert torch.equal(model.model.query_tokens, q_snap), "Episodic reset failed!"

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {s: pure_by_step[s].numpy() for s in eval_steps}


def main():
    t0_all = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[ScaleFree-PLCC] Initializing on {device}...", flush=True)

    set_seed(42)
    model, meta_net = load_seed42_models(device)
    print(f"[ScaleFree-PLCC] Loaded locked Q-Former + CleanMetaNet.", flush=True)

    # Load shared embeddings and galleries
    emb_dict = torch.load(EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    cross_emb_dict = torch.load(CROSS_EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    merged_emb = {**emb_dict, **cross_emb_dict}
    galleries = torch.load(GALLERY_CACHE_PT, map_location=device, weights_only=False)

    # Load target datasets
    bundle = torch.load(EVALMI_METAGATE_BUNDLE_PT, map_location="cpu", weights_only=False)
    aghi_800 = bundle["aghi_data"]
    a20k_1320 = bundle["a20k_data"]
    del bundle

    qeval_full = torch.load(QEVAL_FULL_CACHE_PT, map_location="cpu", weights_only=False)
    rng_qeval = np.random.RandomState(42)
    qeval_idx800 = np.sort(rng_qeval.choice(len(qeval_full["df"]), size=800, replace=False))
    qeval_800 = subsample_cached_data_dict(qeval_full, qeval_idx800, batch_size=64)

    datasets_all = {
        "AGIQA-20K (1320)": {
            "d_dict": a20k_1320,
            "mask_self": False,
            "ds_idx": 1,
        },
        "AGHI-QA (800)": {
            "d_dict": aghi_800,
            "mask_self": False,
            "ds_idx": 0,
        },
        "Q-Eval (800)": {
            "d_dict": qeval_800,
            "mask_self": False,
            "ds_idx": 3,
        },
    }

    print(f"\n[ScaleFree-PLCC] Pre-extracting Stage-1 features and Zero-Shot predictions...", flush=True)
    sp_signals = {}
    for ds_name in TARGET_DATASETS:
        info = datasets_all[ds_name]
        t_ds0 = time.time()
        sig = extract_stage1_all_signals(
            model=model,
            meta_net=meta_net,
            d_dict=info["d_dict"],
            merged_emb=merged_emb,
            galleries=galleries,
            device=device,
            ds_idx=info["ds_idx"],
            mask_self=info["mask_self"],
        )
        gt_np = sig["gt_np"]
        zs_np = sig["pred_zs_np"]
        zs_srcc, zs_plcc = compute_srcc_plcc(zs_np, gt_np)
        sp_signals[ds_name] = sig
        print(f"  ✓ {ds_name} (N={sig['N']}): Zero-Shot SRCC={zs_srcc:.4f}, PLCC={zs_plcc:.4f} ({time.time()-t_ds0:.1f}s)", flush=True)

    summary_rows = []
    traj_rows = []

    print("\n" + "=" * 85)
    print("RUNNING SCALE-FREE PLCC DUAL-HIGHWAY TTA ABLATION")
    print(f"Parameters: query_tokens ONLY (24,576) | lr={LR} | Steps=25 | micro_bs={MICRO_BS} | Episodic Reset")
    print("Loss Formulation: L_PLCC(u, v) = 2.0 * (1.0 - r_pearson(u, v))")
    print("=" * 85)

    for ds_name in TARGET_DATASETS:
        sig = sp_signals[ds_name]
        N = sig["N"]
        gt_np = sig["gt_np"]
        zs_np = sig["pred_zs_np"]
        y_prior_np = sig["y_prior_np"]
        zs_srcc, zs_plcc = compute_srcc_plcc(zs_np, gt_np)
        blend0_srcc, blend0_plcc = compute_srcc_plcc(0.50 * zs_np + 0.50 * y_prior_np, gt_np)

        print(f"\n---> Dataset: {ds_name} (N={N}) [Zero-Shot: Pure SRCC={zs_srcc:.4f}, Blend SRCC={blend0_srcc:.4f}]")

        for cond_name, w_d10, w_itc, w_pri, w_cos in CONDITIONS:
            t_cond0 = time.time()
            set_seed(42)

            pure_by_step = run_tta_scalefree_plcc(
                model=model,
                meta_net=meta_net,
                w_cpu=sig["w_cpu"],
                y_inloop_np=sig["y_prior_np"],
                t_prompt_all=sig["t_prompt_cpu"],
                N=N,
                tok_batches=sig["tok_pc_seed42"],
                w_d10=w_d10,
                w_itc=w_itc,
                w_pri_plcc=w_pri,
                w_cos_plcc=w_cos,
                device=device,
                eval_steps=EVAL_STEPS,
                lr=LR,
                micro_bs=MICRO_BS,
            )

            step_pure_metrics = {}
            step_blend_metrics = {}
            for s in EVAL_STEPS:
                p_s = pure_by_step[s]
                b_s = 0.50 * p_s + 0.50 * y_prior_np
                p_sr, p_pl = compute_srcc_plcc(p_s, gt_np)
                b_sr, b_pl = compute_srcc_plcc(b_s, gt_np)
                step_pure_metrics[s] = (p_sr, p_pl)
                step_blend_metrics[s] = (b_sr, b_pl)

                traj_rows.append({
                    "dataset": ds_name,
                    "cond_name": cond_name,
                    "step": s,
                    "pure_srcc": p_sr,
                    "pure_plcc": p_pl,
                    "blend_srcc": b_sr,
                    "blend_plcc": b_pl,
                })

            final_pure_sr, final_pure_pl = step_pure_metrics[25]
            final_blend_sr, final_blend_pl = step_blend_metrics[25]
            delta_pure_sr = final_pure_sr - zs_srcc
            delta_pure_pl = final_pure_pl - zs_plcc
            delta_blend_sr = final_blend_sr - blend0_srcc
            delta_blend_pl = final_blend_pl - blend0_plcc
            dur = time.time() - t_cond0

            summary_rows.append({
                "dataset": ds_name,
                "N": N,
                "cond_name": cond_name,
                "w_d10": w_d10,
                "w_itc": w_itc,
                "w_pri_plcc": w_pri,
                "w_cos_plcc": w_cos,
                "zs_pure_srcc": zs_srcc,
                "zs_pure_plcc": zs_plcc,
                "s1_pure_srcc": step_pure_metrics[1][0],
                "s5_pure_srcc": step_pure_metrics[5][0],
                "s10_pure_srcc": step_pure_metrics[10][0],
                "s15_pure_srcc": step_pure_metrics[15][0],
                "s20_pure_srcc": step_pure_metrics[20][0],
                "final_pure_srcc": final_pure_sr,
                "final_pure_plcc": final_pure_pl,
                "delta_pure_srcc": delta_pure_sr,
                "delta_pure_plcc": delta_pure_pl,
                "zs_blend_srcc": blend0_srcc,
                "final_blend_srcc": final_blend_sr,
                "delta_blend_srcc": delta_blend_sr,
                "runtime_s": dur,
            })

            sign = "+" if delta_pure_sr >= 0 else ""
            print(
                f"  [{cond_name:<34}] Pure: {zs_srcc:.4f} -> S25={final_pure_sr:.4f} ({sign}{delta_pure_sr:.4f}) | "
                f"Blend: {blend0_srcc:.4f} -> S25={final_blend_sr:.4f} (delta={final_blend_sr-blend0_srcc:+.4f}) | {dur:.1f}s",
                flush=True
            )

    # Save summary and trajectory
    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(SUMMARY_CSV, index=False)

    df_traj = pd.DataFrame(traj_rows)
    df_traj.to_csv(TRAJ_CSV, index=False)

    total_time = time.time() - t0_all
    print("\n" + "=" * 85)
    print(f"[DONE] Scale-Free PLCC Ablation finished in {total_time:.1f}s ({total_time/60.0:.1f} min).")
    print(f"Summary CSV:    {SUMMARY_CSV}")
    print(f"Trajectory CSV: {TRAJ_CSV}")
    print("=" * 85)

    # Print Comparative Head-to-Head against Baseline MSE
    if os.path.exists(BASELINE_MSE_CSV):
        print("\n" + "#" * 85)
        print("HEAD-TO-HEAD COMPARISON: SCALE-FREE PLCC vs BASELINE MSE")
        print("#" * 85)
        df_base = pd.read_csv(BASELINE_MSE_CSV)
        for ds in TARGET_DATASETS:
            print(f"\n--- {ds} ---")
            sub_plcc = df_sum[df_sum["dataset"] == ds]
            sub_base = df_base[df_base["dataset"] == ds]
            print(f"{'Condition':<36} | {'Pure S25':<8} | {'Delta SRCC':<10} | {'Blend S25':<9} | {'Delta Blend':<10}")
            print("-" * 85)
            for _, r in sub_base.iterrows():
                print(f"  [BASE MSE]  {r['cond_name']:<22} | {r['final_pure_srcc']:.4f}   | {r['delta_pure_srcc']:+8.4f}   | {r['final_blend_srcc']:.4f}    | {r['delta_blend_srcc']:+8.4f}")
            print("  " + "." * 80)
            for _, r in sub_plcc.iterrows():
                print(f"  [PLCC-FREE] {r['cond_name']:<22} | {r['final_pure_srcc']:.4f}   | {r['delta_pure_srcc']:+8.4f}   | {r['final_blend_srcc']:.4f}    | {r['delta_blend_srcc']:+8.4f}")


if __name__ == "__main__":
    main()
