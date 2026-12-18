#!/home/ovais/miniconda/envs/qwen_vl/bin/python
"""
Step 1 (Fast-Track) — Master Synthesis of All Existing Ablation CSVs + Exact Zero-Shot Calibration / Bias / Scale / MSE-vs-SRCC Audit
across all 9 splits (`EvalMI-Val (800)`, `AGIQA-3K (800)`, `AGIQA-20K (1320)`, `HPDv2 (800)`, `AGHI-QA (800)`,
`Q-Eval (800)`, `Q-Eval-Sub (500)`, `Q-Eval-Full (8566)`, `HPDv2-Full (3539)`).

Outputs saved strictly inside `/home/ovais/QFormer_IQA_TTA/scratch/ypseudo_paradox_agents/agent_4/`:
  1. `master_existing_ablations_audit.csv`
  2. `step1_calibration_mse_vs_srcc_audit.csv`
  3. `step1_branch_error_correlations.csv`
"""

import os
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["MPLCONFIGDIR"] = "/tmp/mpl_cache"

import sys
import time
import numpy as np
import pandas as pd
import torch

torch.set_num_threads(4)

sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/scratch/ypseudo_paradox_agents/agent_4")
from agent4_utils import (
    AGENT4_DIR,
    BETA_UNIV,
    compute_srcc_plcc,
    set_seed,
    load_seed42_models,
    load_shared_embeddings_and_gallery,
    load_all_datasets,
    extract_stage1_all_signals,
)

CKPT_BASE = "/home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42"


def synthesize_existing_csvs():
    out_path = os.path.join(AGENT4_DIR, "master_existing_ablations_audit.csv")
    if os.path.exists(out_path):
        df_existing = pd.read_csv(out_path)
        if len(df_existing) >= 280:
            print(f"✓ Verified existing {out_path} ({len(df_existing)} rows).", flush=True)
            return df_existing

    rows = []
    for src_tag, rel_path in [
        ("Locked_5Seed_FullTest_PromptCoherent", "ablation_5seed_loo_single/full_test_stage2_tta_5seeds_raw.csv"),
        ("Locked_5Seed_800Split_PromptCoherent", "ablation_5seed_loo_single/stage2_tta_5seeds_raw.csv"),
    ]:
        fpath = os.path.join(CKPT_BASE, rel_path)
        df = pd.read_csv(fpath)
        for (ds, var), g in df.groupby(["dataset", "variant"], sort=False):
            fstep = int(g["final_step"].iloc[0])
            mmode = str(g["metric_mode"].iloc[0])
            rec = {
                "source_study": src_tag,
                "protocol_notes": "Query_Only(24576), CleanMetaNet_384D, Pure_y_inloop=y_pseudo(0% pred_zs), PromptCoherent_BS64",
                "dataset": ds,
                "variant": var,
                "metric_mode": mmode,
                "n_seeds": len(g),
                "final_step": fstep,
                "zs_m1_mean": float(g["zs_m1"].mean()),
                "zs_m1_std": float(g["zs_m1"].std(ddof=0)),
                "zs_m2_mean": float(g["zs_m2"].mean()) if mmode == "srcc_plcc" else np.nan,
                "step0_blend_m1_mean": float(g["step0_m1"].mean()),
                "pure_final_m1_mean": float(g["pure_final_m1"].mean()),
                "pure_final_m1_std": float(g["pure_final_m1"].std(ddof=0)),
                "pure_gain_final_m1_mean": float(g["pure_gain_m1"].mean()),
                "blend_final_m1_mean": float(g["final_m1"].mean()),
                "blend_final_m1_std": float(g["final_m1"].std(ddof=0)),
                "blend_gain_final_m1_mean": float(g["gain_m1"].mean()),
            }
            for s in (1, 5, 10, 15, 20, 25):
                cm = f"step_{s}_m1"
                cp = f"pure_s{s}_m1" if f"pure_s{s}_m1" in g.columns else f"pure_step_{s}_m1"
                rec[f"blend_s{s}_m1"] = float(g[cm].mean()) if cm in g.columns and g[cm].notna().any() else np.nan
                rec[f"pure_s{s}_m1"] = float(g[cp].mean()) if cp in g.columns and g[cp].notna().any() else np.nan
            rows.append(rec)

    df_out = pd.DataFrame(rows)
    df_out.to_csv(out_path, index=False)
    return df_out


def compute_branch_calibration_row(ds_name, branch_name, pred_np, gt_np, mm_zs_np, fast_pair_fn=None):
    pred_np = np.asarray(pred_np, dtype=np.float64)
    gt_np = np.asarray(gt_np, dtype=np.float64)
    mm_zs_np = np.asarray(mm_zs_np, dtype=np.float64)

    srcc, plcc = compute_srcc_plcc(pred_np, gt_np)
    mm_srcc, mm_plcc = compute_srcc_plcc(mm_zs_np, gt_np)

    pair_acc = fast_pair_fn(pred_np) if fast_pair_fn is not None else np.nan
    mm_pair_acc = fast_pair_fn(mm_zs_np) if fast_pair_fn is not None else np.nan

    err = pred_np - gt_np
    eps_mm = mm_zs_np - gt_np

    raw_mse = float(np.mean(err ** 2))
    mm_mse = float(np.mean(eps_mm ** 2))
    raw_mae = float(np.mean(np.abs(err)))
    mean_bias = float(np.mean(err))
    bias_sq = float(mean_bias ** 2)
    err_var = float(np.var(err))

    pred_mean, gt_mean = float(np.mean(pred_np)), float(np.mean(gt_np))
    pred_std, gt_std = float(np.std(pred_np)), float(np.std(gt_np))
    std_ratio = float(pred_std / (gt_std + 1e-12))

    r_lin = float(np.corrcoef(pred_np, gt_np)[0, 1]) if (pred_std > 1e-12 and gt_std > 1e-12) else 0.0
    affine_opt_mse = float((gt_std ** 2) * max(0.0, 1.0 - r_lin ** 2))
    miscalib_penalty_mse = float(raw_mse - affine_opt_mse)
    scale_mismatch_sq = float((pred_std - r_lin * gt_std) ** 2)

    err_norm = np.linalg.norm(err)
    eps_norm = np.linalg.norm(eps_mm)
    cos_err_eps = float(np.dot(err, eps_mm) / (err_norm * eps_norm + 1e-12))
    corr_err_eps = float(np.corrcoef(err, eps_mm)[0, 1]) if (np.std(err) > 1e-12 and np.std(eps_mm) > 1e-12) else np.nan
    scalar_descent_ip = float(np.mean((eps_mm - err) * eps_mm))

    return {
        "dataset": ds_name,
        "N": len(gt_np),
        "branch": branch_name,
        "srcc": float(srcc),
        "plcc": float(plcc),
        "pair_acc": float(pair_acc) if not np.isnan(pair_acc) else np.nan,
        "delta_srcc_vs_yMM": float(srcc - mm_srcc),
        "delta_plcc_vs_yMM": float(plcc - mm_plcc),
        "delta_pair_acc_vs_yMM": float(pair_acc - mm_pair_acc) if not np.isnan(pair_acc) else np.nan,
        "raw_mse": raw_mse,
        "delta_mse_yMM_minus_branch": float(mm_mse - raw_mse),
        "raw_mae": raw_mae,
        "mean_bias": mean_bias,
        "bias_sq": bias_sq,
        "scale_mismatch_sq": scale_mismatch_sq,
        "miscalib_penalty_mse": miscalib_penalty_mse,
        "affine_opt_mse": affine_opt_mse,
        "error_var": err_var,
        "pred_mean": pred_mean,
        "gt_mean": gt_mean,
        "pred_std": pred_std,
        "gt_std": gt_std,
        "std_ratio_pred_over_gt": std_ratio,
        "corr_residual_with_epsMM": corr_err_eps,
        "cos_residual_with_epsMM": cos_err_eps,
        "scalar_mse_descent_ip": scalar_descent_ip,
    }


def main():
    t0 = time.time()
    set_seed(42)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[Agent 4 | Step 1 Fast-Track] Zero-Shot Calibration / Bias / Scale / MSE-vs-SRCC Audit on {device}", flush=True)

    synthesize_existing_csvs()

    model, meta_net = load_seed42_models(device)
    merged_emb, galleries, a3k_emb = load_shared_embeddings_and_gallery(device)
    datasets = load_all_datasets(device, a3k_emb, include_extended=True)

    all_audit_names = [
        "EvalMI-Val (800)",
        "AGIQA-3K (800)",
        "AGIQA-20K (1320)",
        "HPDv2 (800)",
        "AGHI-QA (800)",
        "Q-Eval (800)",
        "Q-Eval-Sub (500)",
        "Q-Eval-Full (8566)",
        "HPDv2-Full (3539)",
    ]

    calib_rows = []
    corr_rows = []
    calib_csv = os.path.join(AGENT4_DIR, "step1_calibration_mse_vs_srcc_audit.csv")
    corr_csv = os.path.join(AGENT4_DIR, "step1_branch_error_correlations.csv")

    for ds_name in all_audit_names:
        info = datasets[ds_name]
        s1 = extract_stage1_all_signals(
            model,
            meta_net,
            info["d_dict"],
            merged_emb,
            galleries,
            device,
            ds_idx=info["ds_idx"],
            mask_self=info["mask_self"],
        )
        gt_np = s1["gt_np"]
        mm_zs_np = s1["pred_zs_np"]
        y_prior_np = s1["y_prior_np"]
        fast_pair_fn = info["fast_pair_fn"]

        branches = [
            ("0_y_MM_ZeroShot", mm_zs_np),
            ("1_S_holistic_PT1", s1["s1_np"]),
            ("2_y_ret_AE50_Gated", s1["y_ret_gated_np"]),
            ("3_y_cos_128D", s1["y_cos_np"]),
            ("4_y_MG4_092Ret_008Cos", s1["y_mg4_np"]),
            ("5_y_pseudo_Prior_50_50", y_prior_np),
            ("6_Step0_Blend_beta025", (1.0 - BETA_UNIV) * mm_zs_np + BETA_UNIV * y_prior_np),
        ]
        for b_name, b_arr in branches:
            calib_rows.append(
                compute_branch_calibration_row(ds_name, b_name, b_arr, gt_np, mm_zs_np, fast_pair_fn=fast_pair_fn)
            )

        err_mm = mm_zs_np - gt_np
        err_s1 = s1["s1_np"] - gt_np
        err_ret = s1["y_ret_gated_np"] - gt_np
        err_cos = s1["y_cos_np"] - gt_np
        err_mg4 = s1["y_mg4_np"] - gt_np
        err_ps = y_prior_np - gt_np

        corr_rows.append({
            "dataset": ds_name,
            "N": len(gt_np),
            "corr_err_S1_vs_MG4": float(np.corrcoef(err_s1, err_mg4)[0, 1]),
            "corr_err_S1_vs_Ret": float(np.corrcoef(err_s1, err_ret)[0, 1]),
            "corr_err_Ret_vs_Cos": float(np.corrcoef(err_ret, err_cos)[0, 1]),
            "corr_epsMM_vs_etaPseudo": float(np.corrcoef(err_mm, err_ps)[0, 1]),
            "corr_epsMM_vs_errS1": float(np.corrcoef(err_mm, err_s1)[0, 1]),
            "corr_epsMM_vs_errMG4": float(np.corrcoef(err_mm, err_mg4)[0, 1]),
            "var_err_S1": float(np.var(err_s1)),
            "var_err_MG4": float(np.var(err_mg4)),
            "var_err_Pseudo_50_50": float(np.var(err_ps)),
            "variance_reduction_vs_avg_components_pct": float(
                (1.0 - np.var(err_ps) / (0.5 * (np.var(err_s1) + np.var(err_mg4)) + 1e-12)) * 100.0
            ),
        })

        pd.DataFrame(calib_rows).to_csv(calib_csv, index=False)
        pd.DataFrame(corr_rows).to_csv(corr_csv, index=False)

        r_mm = calib_rows[-7]
        r_ps = calib_rows[-2]
        c_last = corr_rows[-1]
        print(
            f"[{ds_name}] y_MM: SRCC={r_mm['srcc']:.4f}, MSE={r_mm['raw_mse']:.5f} (bias={r_mm['mean_bias']:+.4f}, miscal={r_mm['miscalib_penalty_mse']:.5f}) "
            f"| y_pseudo: SRCC={r_ps['srcc']:.4f} (dSRCC={r_ps['delta_srcc_vs_yMM']:+.4f}), "
            f"MSE={r_ps['raw_mse']:.5f} (dMSE_MM-ps={r_ps['delta_mse_yMM_minus_branch']:+.5f}, bias={r_ps['mean_bias']:+.4f}) "
            f"| scalar_IP={r_ps['scalar_mse_descent_ip']:+.5f} | VarRed={c_last['variance_reduction_vs_avg_components_pct']:.1f}%",
            flush=True,
        )

    print(f"\n✓ Step 1 Fast-Track Complete in {time.time() - t0:.1f}s -> {calib_csv}", flush=True)


if __name__ == "__main__":
    main()
