#!/usr/bin/env python3
"""
Final Loss Head Ablation: Only_Cos128 vs Only_Desc10 vs Desc10+Cos128
Evaluated on:
  - AGIQA-20K (1320) (Full test set)
  - AGHI-QA (800) (Full test set)
  - Q-Eval (800) (Standardized 800 prompt-coherent subset)
Trainable parameters: query_tokens ONLY (24,576 params)
Optimizer: AdamW, lr=1e-3, Steps=25, micro_bs=16, episodic reset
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
    run_tta_with_custom_target,
    compute_srcc_plcc,
    EMBEDDINGS_PT,
    CROSS_EMBEDDINGS_PT,
    GALLERY_CACHE_PT,
    EVALMI_METAGATE_BUNDLE_PT,
    QEVAL_FULL_CACHE_PT,
    subsample_cached_data_dict,
    set_seed,
)

SUMMARY_CSV = os.path.join(WORK_DIR, "exp_final_cos128_desc10_summary.csv")
TRAJ_CSV = os.path.join(WORK_DIR, "exp_final_cos128_desc10_trajectory.csv")

TARGET_DATASETS = [
    "AGIQA-20K (1320)",
    "AGHI-QA (800)",
    "Q-Eval (800)",
]

# (cond_name, w_d10, w_itc, w_pri, w_cos)
CONDITIONS = [
    ("05_Only_Desc10",        1.00, 0.00, 0.00, 0.00),
    ("08_Only_Cos128",        0.00, 0.00, 0.00, 0.15),
    ("09_Desc10_Plus_Cos128", 1.00, 0.00, 0.00, 0.15),
    ("07_Only_PriorMSE",      0.00, 0.00, 0.40, 0.00),
    ("00_Full_4Loss",         1.00, 0.20, 0.40, 0.15),
]

EVAL_STEPS = (0, 1, 5, 10, 15, 20, 25)
LR = 1e-3


def main():
    t0_all = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Final-Ablation] Initializing on {device}...", flush=True)

    set_seed(42)
    model, meta_net = load_seed42_models(device)
    print(f"[Final-Ablation] Loaded locked Q-Former + CleanMetaNet.", flush=True)

    # Load shared embeddings and galleries
    emb_dict = torch.load(EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    cross_emb_dict = torch.load(CROSS_EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    merged_emb = {**emb_dict, **cross_emb_dict}
    galleries = torch.load(GALLERY_CACHE_PT, map_location=device, weights_only=False)

    # Load only the 3 requested target datasets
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

    print(f"\n[Final-Ablation] Pre-extracting Stage-1 features and Zero-Shot predictions...", flush=True)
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

    print("\n" + "=" * 80)
    print(f"RUNNING FINAL LOSS HEAD ABLATION (Cos128 vs Desc10 vs Combined)")
    print(f"Parameters: query_tokens ONLY (24,576) | lr={LR} | Steps=25 | Episodic Reset")
    print("=" * 80)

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

            pure_by_step = run_tta_with_custom_target(
                model=model,
                meta_net=meta_net,
                w_cpu=sig["w_cpu"],
                y_inloop_np=sig["y_prior_np"],
                t_prompt_all=sig["t_prompt_cpu"],
                N=N,
                tok_batches=sig["tok_pc_seed42"],
                w_d10=w_d10,
                w_itc=w_itc,
                w_pri=w_pri,
                w_cos=w_cos,
                device=device,
                eval_steps=EVAL_STEPS,
                lr=LR,
                micro_bs=16,
            )

            # Evaluate trajectory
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
                "w_pri": w_pri,
                "w_cos": w_cos,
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
                f"  [{cond_name:<21}] Pure: {zs_srcc:.4f} -> S25={final_pure_sr:.4f} ({sign}{delta_pure_sr:.4f}) | "
                f"Blend: {blend0_srcc:.4f} -> S25={final_blend_sr:.4f} (delta={final_blend_sr-blend0_srcc:+.4f}) | {dur:.1f}s",
                flush=True
            )

    # Save CSVs
    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(SUMMARY_CSV, index=False)

    df_traj = pd.DataFrame(traj_rows)
    df_traj.to_csv(TRAJ_CSV, index=False)

    total_time = time.time() - t0_all
    print("\n" + "=" * 80)
    print(f"[DONE] Final Ablation finished in {total_time:.1f}s.")
    print(f"Summary CSV:    {SUMMARY_CSV}")
    print(f"Trajectory CSV: {TRAJ_CSV}")
    print("=" * 80)


if __name__ == "__main__":
    main()
