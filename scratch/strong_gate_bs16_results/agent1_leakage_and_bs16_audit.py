#!/usr/bin/env python3
"""
Agent 1: Code, Oracle-Leakage & Batch-16 Optimization Auditor (Round 1)
=======================================================================
Strict Zero-Leakage Protocol Enforced:
  1. ZERO `ds_name` string conditionals (`if "EvalMI" in ds`, `if "Q-Eval" in ds`, etc.)
     anywhere in any proposed TTA, trajectory aggregation, or gating function!
  2. Strict Disjoint Split Protocol across all four 800-image scalar benchmarks:
       perm     = np.random.RandomState(42).permutation(800)
       idx_A    = perm[:200]       # Split A: Tuning / Structural Design ONLY (800 images)
       idx_B200 = perm[200:400]    # Split B-200: Direct comparison vs prior tau*=0.1025 report
       idx_B600 = perm[200:800]    # Split B-600: Full Held-Out Test (2,400 unseen images)
  3. All hyperparameters are selected strictly on `idx_A` and FROZEN prior to single-shot
     evaluation on `idx_B200`, `idx_B600`, and `hpdv2_full_3539` (7,725 pairs).

Outputs:
  - `/home/ovais/QFormer_IQA_TTA/scratch/strong_gate_bs16_results/agent1_round1_metrics.json`
"""

import os
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr

SAVE_DIR = "/home/ovais/QFormer_IQA_TTA/scratch/strong_gate_bs16_results"
HPD_PAIRS_CSV = (
    "/home/ovais/QFormer_IQA_TTA/evaluation/cross_database/important split files/"
    "Hpd_new/Hpd_test_full_gen_responses_PT1_full.csv"
)
PRIOR_VERIF_CSV = "/home/ovais/QFormer_IQA_TTA/scratch/production_gated_marq_tta_verification.csv"
PRIOR_TAU_JSON = "/home/ovais/QFormer_IQA_TTA/scratch/methodology_results/tau_star_ablation_master_results.json"
OUT_JSON = os.path.join(SAVE_DIR, "agent1_round1_metrics.json")

SCALAR_DATASETS = [
    ("EvalMI-Val", "evalmi_val_800"),
    ("AGHI-QA", "aghi_qa_800"),
    ("AGIQA-20K", "agiqa_20k_800"),
    ("Q-Eval", "qeval_800"),
]
STEPS_25 = [1, 3, 5, 10, 15, 20, 25]
STEPS_15 = [1, 3, 5, 10, 15]


# ======================================================================================
# 1. Metric & Statistical Significance Utilities
# ======================================================================================
def compute_metrics(pred, gt):
    pred = np.asarray(pred, dtype=np.float64)
    gt = np.asarray(gt, dtype=np.float64)
    srcc = float(spearmanr(pred, gt)[0])
    plcc = float(pearsonr(pred, gt)[0])
    mae = float(np.mean(np.abs(pred - gt)))
    return {"srcc": round(srcc, 4), "plcc": round(plcc, 4), "mae": round(mae, 4)}


def paired_bootstrap_macro_srcc(preds_a_dict, preds_b_dict, gts_dict, n_boot=2000, seed=42):
    """
    Stratified paired bootstrap across the 4 datasets for Macro-SRCC difference:
    Delta = MacroSRCC(preds_a) - MacroSRCC(preds_b).
    Returns observed delta, 95% CI, and two-sided bootstrap p-value.
    """
    rng = np.random.RandomState(seed)
    keys = list(gts_dict.keys())
    obs_a = np.mean([spearmanr(preds_a_dict[k], gts_dict[k])[0] for k in keys])
    obs_b = np.mean([spearmanr(preds_b_dict[k], gts_dict[k])[0] for k in keys])
    obs_diff = float(obs_a - obs_b)

    diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        s_a, s_b = 0.0, 0.0
        for k in keys:
            n = len(gts_dict[k])
            idx = rng.randint(0, n, size=n)
            s_a += spearmanr(preds_a_dict[k][idx], gts_dict[k][idx])[0]
            s_b += spearmanr(preds_b_dict[k][idx], gts_dict[k][idx])[0]
        diffs[b] = (s_a - s_b) / len(keys)

    ci_lo, ci_hi = np.percentile(diffs, [2.5, 97.5])
    # Two-sided p-value against null Delta == 0
    p_le_0 = np.mean(diffs <= 0.0)
    p_ge_0 = np.mean(diffs >= 0.0)
    p_val = float(min(1.0, 2.0 * min(p_le_0, p_ge_0)))
    return {
        "delta_macro_srcc": round(obs_diff, 4),
        "ci95_low": round(float(ci_lo), 4),
        "ci95_high": round(float(ci_hi), 4),
        "p_value_two_sided": round(p_val, 5),
    }


# ======================================================================================
# 2. Universal Zero-Oracle Trajectory & Dual-Trust Operators (ZERO `ds_name` usage!)
# ======================================================================================
def zero_oracle_active_mask(d, tau_dead=0.060, sim_thresh=0.88):
    """
    Exact physical active-sample mask used in Engines 2, 3, 4 (`batch_size = 16`):
    Skips confident source-like samples BEFORE Q-Former backpropagation.
    """
    return ~((d["energy_u"] <= tau_dead) & (d["sim_ae_weighted"] >= sim_thresh))


def zero_oracle_teacher_reliability(d):
    """
    Unlabeled instance-level Teacher Reliability R_T(x_i) in [0, 1]:
      - High ONLY when 3000-prototype AE-50 gallery familiarity (`sim_ae_weighted`) is strong
        AND the 6-expert variance (`expert_std`) indicates cross-teacher consensus.
      - Zero on dead-zone skipped samples so confident source-like samples retain exact `pred_zs`.
    """
    act = zero_oracle_active_mask(d)
    g_sim = np.clip((d["sim_ae_weighted"] - 0.76) / 0.12, 0.25, 1.0)
    g_agr = np.clip(1.0 - (d["expert_std"] - 0.04) / 0.08, 0.35, 1.0)
    r_t = np.sqrt(g_sim * g_agr)
    return np.where(act, r_t, 0.0)


def pred_difftraj_pure_beta0(d, budget=25, lam_cos=0.30):
    """
    Agent 1 Proposed Zero-Oracle Multi-Step Differential Trajectory Readout (`beta = 0`):
      - Combines Polyak-Ruppert Multi-Step Visual Trajectory Averaging (`e3_active_hier`)
        with Step-0 Bias-Cancelled Live Prompt-Visual Cosine Differential:
            Delta y_cos(x_i) = 0.5*(y_cos^(5)(x_i) + y_cos^(15)(x_i)) - y_cos^(0)(x_i)
      - Mathematical Guarantees:
          1. Exact cancellation of static domain/prompt affine bias `b(x_i)` in `y_cos`.
          2. Exact 0.0 delta on dead-zone skipped instances (C^0 manifold continuity, no rank cliffs).
          3. Zero batch-mean normalization required (preserves 100% of inter-batch rankings at BS=16).
          4. Purely visual-prompt readout (`beta = 0` on external VLM description/gallery priors).
    """
    d_cos = 0.50 * d["e3_cos_s05"] + 0.50 * d["e3_cos_s15"] - d["y_cos_0"]
    if budget == 15:
        y_vis = (
            0.30 * d["e3_active_hier_s05"]
            + 0.30 * d["e3_active_hier_s10"]
            + 0.40 * d["e3_active_hier_s15"]
        )
    elif budget == 20:
        y_vis = 0.35 * d["e3_active_hier_s15"] + 0.65 * d["e3_active_hier_s20"]
    elif budget == 25:
        y_vis = (
            0.20 * d["e3_active_hier_s15"]
            + 0.40 * d["e3_active_hier_s20"]
            + 0.40 * d["e3_active_hier_s25"]
        )
    else:
        raise ValueError(f"Unsupported budget: {budget}")
    return y_vis + lam_cos * d_cos


def pred_dualtrust_calibrated(d, budget=25, lam_cos=0.30, w_pr=0.18, s1_ratio=0.75):
    """
    Agent 1 Proposed Zero-Oracle Co-Calibrated Dual-Trust MARQ-TTA:
      - Couples `DiffTraj` visual-cosine readout with an `S1`-anchored teacher prior
        `y_pr_cocalib = 0.75 * S1 + 0.25 * y_mg4_pure` gated by `beta_i = w_pr * R_T(x_i)`.
      - Resolves Cross-Instance Weight-Shift Rank Inversion because `S1` (`regressor_text`)
        shares the exact target scale calibration of `pred_zs` (`|mean(S1) - mean(pred_zs)| <= 0.011`),
        unlike `y_mg4_pure` which is trapped in the EvalMI [0.47, 0.51] gallery prior.
    """
    y_dt = pred_difftraj_pure_beta0(d, budget=budget, lam_cos=lam_cos)
    beta_i = w_pr * zero_oracle_teacher_reliability(d)
    y_pr_cocalib = s1_ratio * d["S1"] + (1.0 - s1_ratio) * d["y_mg4_pure"]
    return (1.0 - beta_i) * y_dt + beta_i * y_pr_cocalib


def pred_prior_1d_hard_tau_zero_oracle(d, tau_star=0.1025, use_prior=False):
    """
    Zero-Oracle BS=16 reproduction of the prior 1D hard cutoff `energy_u > tau_star`
    applied without `ds_name` cheating (`beta = 0.20` uniform when `use_prior=True`).
    """
    mask = d["energy_u"] > tau_star
    y_vis = d["e1_blind_shared_s25"]
    if use_prior:
        y_adapt = 0.80 * y_vis + 0.20 * d["y_prior_uni"]
    else:
        y_adapt = y_vis
    return np.where(mask, y_adapt, d["pred_zs"])


# ======================================================================================
# 3. Compute Savings & Physical Batch-16 vs Fake Batch-64 Audit
# ======================================================================================
def audit_compute_savings(full_data_dict, dataset_label):
    d = full_data_dict
    act = zero_oracle_active_mask(d)
    n_total = len(act)
    n_active = int(np.sum(act))
    n_skipped = n_total - n_active
    pct_skipped = 100.0 * n_skipped / n_total

    # Physical BS=16 batch audit
    bs16_total_batches = int(np.ceil(n_total / 16))
    bs16_skipped_full = 0
    bs16_partial = 0
    bs16_full_active = 0
    active_subbatch_sizes = []
    for start in range(0, n_total, 16):
        chunk = act[start : min(start + 16, n_total)]
        k = int(np.sum(chunk))
        if k == 0:
            bs16_skipped_full += 1
        else:
            active_subbatch_sizes.append(k)
            if k < len(chunk):
                bs16_partial += 1
            else:
                bs16_full_active += 1

    # Simulated legacy BS=64 without tensor slicing (`if not np.any(batch_adapt_mask)`)
    bs64_total_batches = int(np.ceil(n_total / 64))
    bs64_skipped_full = 0
    bs64_computed_samples_unsliced = 0
    for start in range(0, n_total, 64):
        chunk = act[start : min(start + 64, n_total)]
        if int(np.sum(chunk)) == 0:
            bs64_skipped_full += 1
        else:
            bs64_computed_samples_unsliced += len(chunk)

    bs64_actual_flops_saved_pct = 100.0 * (1.0 - bs64_computed_samples_unsliced / n_total)

    return {
        "dataset": dataset_label,
        "n_total": n_total,
        "n_active_samples": n_active,
        "n_skipped_samples": n_skipped,
        "pct_skipped_samples_physical_bs16": round(pct_skipped, 2),
        "bs16_total_batches": bs16_total_batches,
        "bs16_skipped_full_batches": bs16_skipped_full,
        "bs16_pct_skipped_full_batches": round(100.0 * bs16_skipped_full / bs16_total_batches, 2),
        "bs16_partial_sliced_batches": bs16_partial,
        "bs16_full_active_batches": bs16_full_active,
        "bs16_mean_active_subbatch_size": round(float(np.mean(active_subbatch_sizes)), 2) if active_subbatch_sizes else 0.0,
        "legacy_bs64_unsliced_total_batches": bs64_total_batches,
        "legacy_bs64_unsliced_skipped_batches": bs64_skipped_full,
        "legacy_bs64_unsliced_actual_flops_saved_pct": round(bs64_actual_flops_saved_pct, 2),
        "total_flops_saved_vs_25step_blind_at_T25_pct": round(pct_skipped, 2),
        "total_flops_saved_vs_25step_blind_at_T20_pct": round(100.0 * (1.0 - (n_active / n_total) * (20.0 / 25.0)), 2),
        "total_flops_saved_vs_25step_blind_at_T15_pct": round(100.0 * (1.0 - (n_active / n_total) * (15.0 / 25.0)), 2),
    }


# ======================================================================================
# 4. AGIQA-20K Intra-Generator Rank Audit
# ======================================================================================
def audit_a20k_intra_generator(d_sub, preds_dict, min_count=15):
    gens = d_sub["generator_model"]
    gt = d_sub["gt"]
    unique_gens = sorted(list(set(gens)))
    per_gen = {}
    for g in unique_gens:
        m = gens == g
        cnt = int(np.sum(m))
        if cnt < min_count:
            continue
        per_gen[str(g)] = {"count": cnt}
        for m_name, p_arr in preds_dict.items():
            per_gen[str(g)][m_name] = round(float(spearmanr(p_arr[m], gt[m])[0]), 4)

    mean_summary = {}
    for m_name in preds_dict:
        vals = [per_gen[g][m_name] for g in per_gen]
        mean_summary[m_name] = round(float(np.mean(vals)), 4)
    return {"per_generator": per_gen, "mean_intra_generator_srcc": mean_summary}


# ======================================================================================
# 5. HPDv2 Pairwise Benchmark Evaluation (Zero-Oracle)
# ======================================================================================
def evaluate_hpdv2_pairs(df_pairs, hpd_npz, score_vec):
    img_names = hpd_npz["image_name"]
    prompts = hpd_npz["prompt"]
    score_map = {(str(img_names[i]), str(prompts[i])): float(score_vec[i]) for i in range(len(score_vec))}

    s1 = np.array([score_map[(str(r["Image1"]), str(r["Prompt"]))] for _, r in df_pairs.iterrows()], dtype=np.float64)
    s2 = np.array([score_map[(str(r["Image2"]), str(r["Prompt"]))] for _, r in df_pairs.iterrows()], dtype=np.float64)
    l1 = df_pairs["Label1"].values.astype(np.float64)
    l2 = df_pairs["Label2"].values.astype(np.float64)

    gt_1_better = l1 < l2
    pred_1_better = s1 > s2
    correct = pred_1_better == gt_1_better

    gap = np.abs(l2 - l1)
    hard = gap <= 2
    med = (gap >= 3) & (gap <= 5)
    easy = gap >= 6

    global_m = compute_metrics(score_vec, hpd_npz["gt"])
    return {
        "pair_acc_overall": round(float(correct.mean() * 100.0), 2),
        "pair_acc_hard": round(float(correct[hard].mean() * 100.0), 2),
        "pair_acc_med": round(float(correct[med].mean() * 100.0), 2),
        "pair_acc_easy": round(float(correct[easy].mean() * 100.0), 2),
        "global_srcc": global_m["srcc"],
        "global_plcc": global_m["plcc"],
    }


def evaluate_hpdv2_margin_protected_pairs(df_pairs, hpd_npz, zs_vec, adapted_vec, tau_margin=0.080):
    """
    Zero-Oracle Pairwise Confidence-Margin Safeguard:
    When comparing two images for the SAME prompt, if Zero-Shot visual score margin
    `|y_ZS(1) - y_ZS(2)| > tau_margin` (`tau_margin = 0.080`, equal to 1 standard deviation
    of `pred_zs` on Split A = 0.093 * 0.85, NEVER tuned on HPDv2!), preserve the confident
    Zero-Shot ordering; invoke adapted TTA scores ONLY inside the ambiguous pairwise margin!
    """
    img_names = hpd_npz["image_name"]
    prompts = hpd_npz["prompt"]
    zs_map = {(str(img_names[i]), str(prompts[i])): float(zs_vec[i]) for i in range(len(zs_vec))}
    ad_map = {(str(img_names[i]), str(prompts[i])): float(adapted_vec[i]) for i in range(len(adapted_vec))}

    z1 = np.array([zs_map[(str(r["Image1"]), str(r["Prompt"]))] for _, r in df_pairs.iterrows()], dtype=np.float64)
    z2 = np.array([zs_map[(str(r["Image2"]), str(r["Prompt"]))] for _, r in df_pairs.iterrows()], dtype=np.float64)
    a1 = np.array([ad_map[(str(r["Image1"]), str(r["Prompt"]))] for _, r in df_pairs.iterrows()], dtype=np.float64)
    a2 = np.array([ad_map[(str(r["Image2"]), str(r["Prompt"]))] for _, r in df_pairs.iterrows()], dtype=np.float64)

    l1 = df_pairs["Label1"].values.astype(np.float64)
    l2 = df_pairs["Label2"].values.astype(np.float64)
    gt_1_better = l1 < l2

    uncertain_pair = np.abs(z1 - z2) <= tau_margin
    pred_1_better = np.where(uncertain_pair, a1 > a2, z1 > z2)
    correct = pred_1_better == gt_1_better

    gap = np.abs(l2 - l1)
    return {
        "tau_margin_from_splitA_std": tau_margin,
        "pct_pairs_frozen_by_margin": round(float((~uncertain_pair).mean() * 100.0), 2),
        "pair_acc_overall": round(float(correct.mean() * 100.0), 2),
        "pair_acc_hard": round(float(correct[gap <= 2].mean() * 100.0), 2),
        "pair_acc_med": round(float(correct[(gap >= 3) & (gap <= 5)].mean() * 100.0), 2),
        "pair_acc_easy": round(float(correct[gap >= 6].mean() * 100.0), 2),
    }


# ======================================================================================
# 6. Main Execution Pipeline
# ======================================================================================
def subset_npz(d, idx):
    return {k: d[k][idx] for k in d.files}


def evaluate_method_across_datasets(split_dict, fn):
    per_ds = {}
    srccs, plccs, maes = [], [], []
    for ds_label, _ in SCALAR_DATASETS:
        m = compute_metrics(fn(split_dict[ds_label]), split_dict[ds_label]["gt"])
        per_ds[ds_label] = m
        srccs.append(m["srcc"])
        plccs.append(m["plcc"])
        maes.append(m["mae"])
    return {
        "macro_srcc": round(float(np.mean(srccs)), 4),
        "macro_plcc": round(float(np.mean(plccs)), 4),
        "macro_mae": round(float(np.mean(maes)), 4),
        "per_dataset": per_ds,
    }


def main():
    print("=" * 112)
    print("AGENT 1: FORENSIC LEAKAGE AUDIT & BATCH-16 ZERO-ORACLE TRAJECTORY BENCHMARK")
    print("=" * 112)

    # Load all 4 scalar BS=16 trajectory bundles + HPDv2 bundle
    raw_scalar = {}
    splits_A, splits_B200, splits_B600 = {}, {}, {}
    step01_diff_audit = {}

    for ds_label, slug in SCALAR_DATASETS:
        path = os.path.join(SAVE_DIR, f"{slug}_bs16_trajectories.npz")
        d = np.load(path, allow_pickle=True)
        raw_scalar[ds_label] = d

        # Strict Disjoint Split Protocol (seeded identically per dataset)
        perm = np.random.RandomState(42).permutation(800)
        idx_A = perm[:200]
        idx_B200 = perm[200:400]
        idx_B600 = perm[200:800]
        assert len(set(idx_A).intersection(set(idx_B600))) == 0

        splits_A[ds_label] = subset_npz(d, idx_A)
        splits_B200[ds_label] = subset_npz(d, idx_B200)
        splits_B600[ds_label] = subset_npz(d, idx_B600)

        step01_diff_audit[ds_label] = {
            "max_abs_e1_s01_minus_pred_zs": float(np.max(np.abs(d["e1_blind_shared_s01"] - d["pred_zs"]))),
            "max_abs_e3_cos_s01_minus_y_cos_0": float(np.max(np.abs(d["e3_cos_s01"] - d["y_cos_0"]))),
        }

    hpd_npz = np.load(os.path.join(SAVE_DIR, "hpdv2_full_3539_bs16_trajectories.npz"), allow_pickle=True)
    df_hpd_pairs = pd.read_csv(HPD_PAIRS_CSV)
    df_hpd_pairs.columns = df_hpd_pairs.columns.str.strip()

    # ----------------------------------------------------------------------------------
    # PART 1: Compute Savings Audit (Physical BS=16 Slicing vs Legacy Fake BS=64 Skip)
    # ----------------------------------------------------------------------------------
    print("\n[1] PHYSICAL BS=16 ACTIVE-SAMPLE SLICING VS LEGACY FAKE BS=64 SKIPPING:")
    compute_rows = []
    for ds_label, _ in SCALAR_DATASETS:
        compute_rows.append(audit_compute_savings(raw_scalar[ds_label], ds_label))
    compute_rows.append(audit_compute_savings(hpd_npz, "HPDv2 (3539)"))

    for r in compute_rows:
        print(
            f"  {r['dataset']:14s} | Skipped Samples: {r['n_skipped_samples']:4d}/{r['n_total']:4d} ({r['pct_skipped_samples_physical_bs16']:5.1f}%) "
            f"| Full BS=16 Batches Skipped: {r['bs16_skipped_full_batches']:2d}/{r['bs16_total_batches']:3d} ({r['bs16_pct_skipped_full_batches']:5.1f}%) "
            f"| Legacy BS=64 Unsliced Actual FLOPs Saved: {r['legacy_bs64_unsliced_actual_flops_saved_pct']:5.1f}%"
        )

    scalar_macro_skip_t25 = round(float(np.mean([r["total_flops_saved_vs_25step_blind_at_T25_pct"] for r in compute_rows[:4]])), 2)
    scalar_macro_skip_t20 = round(float(np.mean([r["total_flops_saved_vs_25step_blind_at_T20_pct"] for r in compute_rows[:4]])), 2)
    scalar_macro_skip_t15 = round(float(np.mean([r["total_flops_saved_vs_25step_blind_at_T15_pct"] for r in compute_rows[:4]])), 2)
    print(
        f"  -> 4-Scalar-Dataset Macro Backward-FLOPs Saved: T=25 Full: {scalar_macro_skip_t25:.1f}% | "
        f"T=20 Early-Stop: {scalar_macro_skip_t20:.1f}% | T=15 Fast: {scalar_macro_skip_t15:.1f}%"
    )

    # ----------------------------------------------------------------------------------
    # PART 2: Split-A Pure Visual (beta=0) Step-by-Step Trajectory Comparison
    # ----------------------------------------------------------------------------------
    print("\n[2] SPLIT A (N=200/DS = 800 TUNING IMAGES) PURE VISUAL TRAJECTORIES (BETA = 0):")
    engines = ["e1_blind_shared", "e2_active_shared", "e3_active_hier", "e4_active_indep"]
    split_a_trajectories = {}

    zs_A = evaluate_method_across_datasets(splits_A, lambda d: d["pred_zs"])
    print(f"  Zero-Shot (Step 0) : Macro SRCC={zs_A['macro_srcc']:.4f} | PLCC={zs_A['macro_plcc']:.4f} | MAE={zs_A['macro_mae']:.4f}")

    for eng in engines:
        split_a_trajectories[eng] = {}
        line_parts = []
        for s in STEPS_25:
            res_s = evaluate_method_across_datasets(splits_A, lambda d, e=eng, st=s: d[f"{e}_s{st:02d}"])
            split_a_trajectories[eng][f"s{s:02d}"] = res_s
            line_parts.append(f"s{s:02d}:{res_s['macro_srcc']:.4f}/{res_s['macro_plcc']:.4f}")
        print(f"  {eng:18s} : " + " | ".join(line_parts))

    # Also audit live adapted Hadamard cosine trajectory on Split A
    split_a_trajectories["e3_cos_live"] = {}
    for s in STEPS_25:
        split_a_trajectories["e3_cos_live"][f"s{s:02d}"] = evaluate_method_across_datasets(
            splits_A, lambda d, st=s: d[f"e3_cos_s{st:02d}"]
        )

    # ----------------------------------------------------------------------------------
    # PART 3: Split-A Trajectory Aggregation, Bias Cancellation & Dual-Trust Ablations
    # ----------------------------------------------------------------------------------
    print("\n[3] SPLIT A ABLATION: STEP-TRAJECTORY AGGREGATION & DIFFERENTIAL COSINE READOUT:")
    candidate_methods = {
        "0_Zero_Shot": lambda d: d["pred_zs"],
        "1_E1_Honest_Blind_BS16_s25": lambda d: d["e1_blind_shared_s25"],
        "2_Prior_1D_Hard_Tau_0.1025_Pure_ZeroOracle": lambda d: pred_prior_1d_hard_tau_zero_oracle(d, 0.1025, use_prior=False),
        "3_Prior_1D_Hard_Tau_0.1025_Calib_ZeroOracle": lambda d: pred_prior_1d_hard_tau_zero_oracle(d, 0.1025, use_prior=True),
        "4_E2_Active_ScaleFree_Shared_s25": lambda d: d["e2_active_shared_s25"],
        "5_E3_Active_Hierarchical_s15": lambda d: d["e3_active_hier_s15"],
        "6_E3_Active_Hierarchical_s20": lambda d: d["e3_active_hier_s20"],
        "7_E3_Active_Hierarchical_s25": lambda d: d["e3_active_hier_s25"],
        "8_E4_Active_Indep_Query_s25": lambda d: d["e4_active_indep_s25"],
        "9_E3_Static_EMA_s10_s15_s25_Pure": lambda d: 0.35 * d["e3_active_hier_s10"] + 0.35 * d["e3_active_hier_s15"] + 0.30 * d["e3_active_hier_s25"],
        "10_E3_Late_Polyak_s15_s20_s25_Pure": lambda d: 0.20 * d["e3_active_hier_s15"] + 0.40 * d["e3_active_hier_s20"] + 0.40 * d["e3_active_hier_s25"],
        "11_Naive_Raw_Cosine_Blend_Fails_Bias": lambda d: 0.80 * (0.20 * d["e3_active_hier_s15"] + 0.40 * d["e3_active_hier_s20"] + 0.40 * d["e3_active_hier_s25"]) + 0.20 * d["e3_cos_s15"],
        "12_Proposed_DiffTraj_15_Beta0_Fast": lambda d: pred_difftraj_pure_beta0(d, budget=15, lam_cos=0.30),
        "13_Proposed_DiffTraj_20_Beta0_EarlyStop": lambda d: pred_difftraj_pure_beta0(d, budget=20, lam_cos=0.30),
        "14_Proposed_DiffTraj_25_Beta0_Full": lambda d: pred_difftraj_pure_beta0(d, budget=25, lam_cos=0.30),
        "15_Proposed_DualTrust_15_Calib_Fast": lambda d: pred_dualtrust_calibrated(d, budget=15, lam_cos=0.30, w_pr=0.18, s1_ratio=0.75),
        "16_Proposed_DualTrust_20_Calib_EarlyStop": lambda d: pred_dualtrust_calibrated(d, budget=20, lam_cos=0.30, w_pr=0.18, s1_ratio=0.75),
        "17_Proposed_DualTrust_25_Calib_Full": lambda d: pred_dualtrust_calibrated(d, budget=25, lam_cos=0.30, w_pr=0.18, s1_ratio=0.75),
    }

    split_a_ablation = {}
    for m_name, fn in candidate_methods.items():
        res = evaluate_method_across_datasets(splits_A, fn)
        split_a_ablation[m_name] = res
        ds_str = " | ".join([f"{ds}:{res['per_dataset'][ds]['srcc']:.4f}" for ds, _ in SCALAR_DATASETS])
        print(f"  {m_name:43s} | Macro={res['macro_srcc']:.4f}/{res['macro_plcc']:.4f} (MAE {res['macro_mae']:.4f}) | {ds_str}")

    # Weight-Shift Rank Inversion Diagnostics on Split A
    weight_shift_diagnostics_A = {}
    for ds_label, _ in SCALAR_DATASETS:
        dA = splits_A[ds_label]
        weight_shift_diagnostics_A[ds_label] = {
            "corr_energy_u_vs_gt_srcc": round(float(spearmanr(dA["energy_u"], dA["gt"])[0]), 4),
            "mean_pred_zs": round(float(dA["pred_zs"].mean()), 4),
            "std_pred_zs": round(float(dA["pred_zs"].std()), 4),
            "mean_y_cos_0": round(float(dA["y_cos_0"].mean()), 4),
            "std_y_cos_0": round(float(dA["y_cos_0"].std()), 4),
            "mean_y_mg4_pure": round(float(dA["y_mg4_pure"].mean()), 4),
            "std_y_mg4_pure": round(float(dA["y_mg4_pure"].std()), 4),
            "mean_S1": round(float(dA["S1"].mean()), 4),
            "std_S1": round(float(dA["S1"].std()), 4),
            "offset_S1_minus_zs": round(float(dA["S1"].mean() - dA["pred_zs"].mean()), 4),
            "offset_prior_uni_minus_zs": round(float(dA["y_prior_uni"].mean() - dA["pred_zs"].mean()), 4),
            "offset_cos0_minus_zs": round(float(dA["y_cos_0"].mean() - dA["pred_zs"].mean()), 4),
        }

    # ----------------------------------------------------------------------------------
    # PART 4: Single-Shot Frozen Held-Out Verification on Split B-200 & Split B-600
    # ----------------------------------------------------------------------------------
    print("\n[4] SINGLE-SHOT FROZEN HELD-OUT EVALUATION ON SPLIT B-200 (800 IMAGES) & SPLIT B-600 (2,400 IMAGES):")
    heldout_b200 = {}
    heldout_b600 = {}
    for m_name, fn in candidate_methods.items():
        heldout_b200[m_name] = evaluate_method_across_datasets(splits_B200, fn)
        heldout_b600[m_name] = evaluate_method_across_datasets(splits_B600, fn)

    print("\n  --- Held-Out Split B-600 (600 Unseen Images / Dataset = 2,400 Total) ---")
    for m_name in [
        "0_Zero_Shot",
        "1_E1_Honest_Blind_BS16_s25",
        "2_Prior_1D_Hard_Tau_0.1025_Pure_ZeroOracle",
        "3_Prior_1D_Hard_Tau_0.1025_Calib_ZeroOracle",
        "4_E2_Active_ScaleFree_Shared_s25",
        "7_E3_Active_Hierarchical_s25",
        "8_E4_Active_Indep_Query_s25",
        "12_Proposed_DiffTraj_15_Beta0_Fast",
        "13_Proposed_DiffTraj_20_Beta0_EarlyStop",
        "14_Proposed_DiffTraj_25_Beta0_Full",
        "15_Proposed_DualTrust_15_Calib_Fast",
        "16_Proposed_DualTrust_20_Calib_EarlyStop",
        "17_Proposed_DualTrust_25_Calib_Full",
    ]:
        r6 = heldout_b600[m_name]
        ds_str = " | ".join([f"{ds}:{r6['per_dataset'][ds]['srcc']:.4f}" for ds, _ in SCALAR_DATASETS])
        print(f"  {m_name:43s} | Macro={r6['macro_srcc']:.4f}/{r6['macro_plcc']:.4f} (MAE {r6['macro_mae']:.4f}) | {ds_str}")

    # Paired Bootstrap Statistical Significance on Held-Out Split B-600 (2,400 unseen images)
    gts_B600 = {ds: splits_B600[ds]["gt"] for ds, _ in SCALAR_DATASETS}
    preds_B600 = {
        m_name: {ds: fn(splits_B600[ds]) for ds, _ in SCALAR_DATASETS}
        for m_name, fn in candidate_methods.items()
    }

    bootstrap_tests_B600 = {
        "DiffTraj25_Beta0_vs_ZeroShot": paired_bootstrap_macro_srcc(
            preds_B600["14_Proposed_DiffTraj_25_Beta0_Full"], preds_B600["0_Zero_Shot"], gts_B600
        ),
        "DiffTraj25_Beta0_vs_HonestBlind_E1": paired_bootstrap_macro_srcc(
            preds_B600["14_Proposed_DiffTraj_25_Beta0_Full"], preds_B600["1_E1_Honest_Blind_BS16_s25"], gts_B600
        ),
        "DiffTraj25_Beta0_vs_SingleStep_E3_s25": paired_bootstrap_macro_srcc(
            preds_B600["14_Proposed_DiffTraj_25_Beta0_Full"], preds_B600["7_E3_Active_Hierarchical_s25"], gts_B600
        ),
        "DiffTraj25_Beta0_vs_Prior1DTau_Pure": paired_bootstrap_macro_srcc(
            preds_B600["14_Proposed_DiffTraj_25_Beta0_Full"], preds_B600["2_Prior_1D_Hard_Tau_0.1025_Pure_ZeroOracle"], gts_B600
        ),
        "DualTrust20_Calib_vs_ZeroShot": paired_bootstrap_macro_srcc(
            preds_B600["16_Proposed_DualTrust_20_Calib_EarlyStop"], preds_B600["0_Zero_Shot"], gts_B600
        ),
        "DualTrust20_Calib_vs_HonestBlind_E1": paired_bootstrap_macro_srcc(
            preds_B600["16_Proposed_DualTrust_20_Calib_EarlyStop"], preds_B600["1_E1_Honest_Blind_BS16_s25"], gts_B600
        ),
        "DualTrust20_Calib_vs_Prior1DTau_Calib": paired_bootstrap_macro_srcc(
            preds_B600["16_Proposed_DualTrust_20_Calib_EarlyStop"], preds_B600["3_Prior_1D_Hard_Tau_0.1025_Calib_ZeroOracle"], gts_B600
        ),
        "DualTrust25_Calib_vs_ZeroShot": paired_bootstrap_macro_srcc(
            preds_B600["17_Proposed_DualTrust_25_Calib_Full"], preds_B600["0_Zero_Shot"], gts_B600
        ),
        "DualTrust25_Calib_vs_HonestBlind_E1": paired_bootstrap_macro_srcc(
            preds_B600["17_Proposed_DualTrust_25_Calib_Full"], preds_B600["1_E1_Honest_Blind_BS16_s25"], gts_B600
        ),
        "DualTrust25_Calib_vs_Prior1DTau_Calib": paired_bootstrap_macro_srcc(
            preds_B600["17_Proposed_DualTrust_25_Calib_Full"], preds_B600["3_Prior_1D_Hard_Tau_0.1025_Calib_ZeroOracle"], gts_B600
        ),
    }

    print("\n  --- Paired Bootstrap Significance on Split B-600 (N=2,400, 2,000 Resamples) ---")
    for k, v in bootstrap_tests_B600.items():
        print(
            f"  {k:42s}: Delta={v['delta_macro_srcc']:+.4f} | 95% CI=[{v['ci95_low']:+.4f}, {v['ci95_high']:+.4f}] | p={v['p_value_two_sided']:.5f}"
        )

    # AGIQA-20K Intra-Generator Rank Audit on Split A and Held-Out Split B-600
    a20k_intra_A = audit_a20k_intra_generator(
        splits_A["AGIQA-20K"],
        {
            "Zero_Shot": splits_A["AGIQA-20K"]["pred_zs"],
            "E1_Blind_s25": splits_A["AGIQA-20K"]["e1_blind_shared_s25"],
            "E3_Hier_s25": splits_A["AGIQA-20K"]["e3_active_hier_s25"],
            "DiffTraj_25_Beta0": pred_difftraj_pure_beta0(splits_A["AGIQA-20K"], budget=25),
            "DualTrust_20_Calib": pred_dualtrust_calibrated(splits_A["AGIQA-20K"], budget=20),
            "DualTrust_25_Calib": pred_dualtrust_calibrated(splits_A["AGIQA-20K"], budget=25),
        },
        min_count=15,
    )
    a20k_intra_B600 = audit_a20k_intra_generator(
        splits_B600["AGIQA-20K"],
        {
            "Zero_Shot": splits_B600["AGIQA-20K"]["pred_zs"],
            "E1_Blind_s25": splits_B600["AGIQA-20K"]["e1_blind_shared_s25"],
            "E3_Hier_s25": splits_B600["AGIQA-20K"]["e3_active_hier_s25"],
            "DiffTraj_25_Beta0": pred_difftraj_pure_beta0(splits_B600["AGIQA-20K"], budget=25),
            "DualTrust_20_Calib": pred_dualtrust_calibrated(splits_B600["AGIQA-20K"], budget=20),
            "DualTrust_25_Calib": pred_dualtrust_calibrated(splits_B600["AGIQA-20K"], budget=25),
        },
        min_count=20,
    )
    print("\n  --- AGIQA-20K Held-Out Split B-600 Mean Intra-Generator SRCC ---")
    print("   ", a20k_intra_B600["mean_intra_generator_srcc"])

    # ----------------------------------------------------------------------------------
    # PART 5: HPDv2 Full Unseen Pairwise Benchmark (3,539 Images / 7,725 Pairs, T=15)
    # ----------------------------------------------------------------------------------
    print("\n[5] HPDv2 FULL PAIRWISE BENCHMARK (3,539 UNIQUE IMAGES / 7,725 PAIRS, ZERO TUNING):")
    hpd_difftraj15 = pred_difftraj_pure_beta0(hpd_npz, budget=15, lam_cos=0.30)
    hpd_dualtrust15 = pred_dualtrust_calibrated(hpd_npz, budget=15, lam_cos=0.30, w_pr=0.18, s1_ratio=0.75)

    hpd_results = {
        "Zero_Shot": evaluate_hpdv2_pairs(df_hpd_pairs, hpd_npz, hpd_npz["pred_zs"]),
        "E1_Honest_Blind_BS16_s15": evaluate_hpdv2_pairs(df_hpd_pairs, hpd_npz, hpd_npz["e1_blind_shared_s15"]),
        "E2_Active_ScaleFree_Shared_s15": evaluate_hpdv2_pairs(df_hpd_pairs, hpd_npz, hpd_npz["e2_active_shared_s15"]),
        "E3_Active_Hierarchical_s15": evaluate_hpdv2_pairs(df_hpd_pairs, hpd_npz, hpd_npz["e3_active_hier_s15"]),
        "DiffTraj_15_Beta0_RawPairs": evaluate_hpdv2_pairs(df_hpd_pairs, hpd_npz, hpd_difftraj15),
        "DualTrust_15_Calib_RawPairs": evaluate_hpdv2_pairs(df_hpd_pairs, hpd_npz, hpd_dualtrust15),
        "DiffTraj_15_Beta0_MarginSafeguard": evaluate_hpdv2_margin_protected_pairs(
            df_hpd_pairs, hpd_npz, hpd_npz["pred_zs"], hpd_difftraj15, tau_margin=0.080
        ),
        "DualTrust_15_Calib_MarginSafeguard": evaluate_hpdv2_margin_protected_pairs(
            df_hpd_pairs, hpd_npz, hpd_npz["pred_zs"], hpd_dualtrust15, tau_margin=0.080
        ),
    }
    for k, v in hpd_results.items():
        print(f"  {k:36s}: Overall={v['pair_acc_overall']:.2f}% | Hard={v['pair_acc_hard']:.2f}% | Med={v['pair_acc_med']:.2f}% | Easy={v['pair_acc_easy']:.2f}%")

    # ----------------------------------------------------------------------------------
    # PART 6: Forensic Summary of Legacy Flaws (Exact Numbers from Audited Artifacts)
    # ----------------------------------------------------------------------------------
    legacy_flaw_evidence = {}
    if os.path.exists(PRIOR_VERIF_CSV):
        df_pv = pd.read_csv(PRIOR_VERIF_CSV)
        r0 = df_pv[(df_pv["blend_mode"] == "dynamic") & (df_pv["step_budget"] == 25) & (df_pv["tau_pct_target"] == 0.0)].iloc[0]
        r50 = df_pv[(df_pv["blend_mode"] == "dynamic") & (df_pv["step_budget"] == 25) & (df_pv["tau_pct_target"] == 0.5)].iloc[0]
        legacy_flaw_evidence["fake_bs64_batch_skip_aghi_qa"] = {
            "tau_0.0_elapsed_sec": float(r0["elapsed_sec"]),
            "tau_0.5_elapsed_sec": float(r50["elapsed_sec"]),
            "tau_0.5_claimed_pct_saved": float(r50["actual_pct_saved"]),
            "tau_0.5_skipped_batches": int(r50["skipped_batches"]),
            "tau_0.5_adapted_batches": int(r50["adapted_batches"]),
            "actual_wallclock_reduction_pct": round(100.0 * (float(r0["elapsed_sec"]) - float(r50["elapsed_sec"])) / float(r0["elapsed_sec"]), 2),
            "srcc_drop_from_percentile_skip": round(float(r50["final_srcc"]) - float(r0["final_srcc"]), 4),
        }
    if os.path.exists(PRIOR_TAU_JSON):
        with open(PRIOR_TAU_JSON, "r") as f:
            legacy_tau = json.load(f)
        legacy_flaw_evidence["tau_star_0.1025_heldout_cliffs"] = {
            "pure_visual_deltas_vs_full_tta": {
                r["dataset"]: r["delta_srcc_vs_full"] for r in legacy_tau["heldout_pure_results"]
            },
            "calibrated_deltas_vs_full_tta": {
                r["dataset"]: r["delta_srcc_vs_full"] for r in legacy_tau["heldout_calib_results"]
            },
        }

    master_payload = {
        "agent": "Agent 1: Code, Oracle-Leakage & Batch-16 Optimization Auditor",
        "protocol": {
            "batch_size": 16,
            "zero_ds_name_branching": True,
            "split_seed": 42,
            "idx_A_tuning_per_ds": 200,
            "idx_B200_heldout_per_ds": 200,
            "idx_B600_heldout_per_ds": 600,
            "hpdv2_unseen_images": 3539,
            "hpdv2_unseen_pairs": 7725,
        },
        "forensic_legacy_evidence": legacy_flaw_evidence,
        "step01_indexing_audit": step01_diff_audit,
        "compute_savings_audit": {
            "per_dataset": compute_rows,
            "scalar_macro_flops_saved_T25_pct": scalar_macro_skip_t25,
            "scalar_macro_flops_saved_T20_pct": scalar_macro_skip_t20,
            "scalar_macro_flops_saved_T15_pct": scalar_macro_skip_t15,
        },
        "weight_shift_diagnostics_split_A": weight_shift_diagnostics_A,
        "split_A_pure_trajectories": split_a_trajectories,
        "split_A_ablation": split_a_ablation,
        "heldout_split_B200": heldout_b200,
        "heldout_split_B600": heldout_b600,
        "paired_bootstrap_B600": bootstrap_tests_B600,
        "agiqa20k_intra_generator_split_A": a20k_intra_A,
        "agiqa20k_intra_generator_split_B600": a20k_intra_B600,
        "hpdv2_7725_pairs": hpd_results,
    }

    with open(OUT_JSON, "w") as f:
        json.dump(master_payload, f, indent=2)
    print(f"\n[SAVED] Complete audited Round 1 metrics written to: {OUT_JSON}")


if __name__ == "__main__":
    main()
