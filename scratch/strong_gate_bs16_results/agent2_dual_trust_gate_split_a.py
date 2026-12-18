#!/usr/bin/env python3
"""
Agent 2: Domain-Agnostic Dual-Trust Gate & Multi-Signal Theorist
================================================================
Universal Zero-Oracle Dual-Trust Gate & Dynamic Multi-Expert Router (DT-MER)
for `batch_size = 16` MARQ-TTA.

Strict Zero-Leakage Guarantees:
  1. ZERO `ds_name` conditional branching anywhere in `predict_universal_dt_mer` or
     any baseline gating function. Every sample of every dataset executes through
     the exact same mathematical equations and locked scalar parameters.
  2. Strict Disjoint Split Protocol (`np.random.RandomState(42).permutation(800)`):
       - `idx_A    = perm[:200]`    : Tuning & 5-Fold CV ONLY (800 images total)
       - `idx_B200 = perm[200:400]` : Unseen Held-Out Split B-200 (800 images)
       - `idx_B600 = perm[200:800]` : Unseen Held-Out Split B-600 (2,400 images)
       - `hpdv2_full_3539`          : Unseen Held-Out HPDv2 (3,539 images / 7,725 pairs)
  3. All hyperparameters (5 interpretable scalars) and unlabeled source-manifold
     moment constants `(mu_0, mu_cos_0, gamma_cos)` are fitted and locked STRICTLY
     on `idx_A` BEFORE touching `idx_B200`, `idx_B600`, or `hpdv2_full_3539`.
"""

import os
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr, binomtest

DATA_DIR = "/home/ovais/QFormer_IQA_TTA/scratch/strong_gate_bs16_results"
HPD_CSV = "/home/ovais/QFormer_IQA_TTA/evaluation/cross_database/important split files/Hpd_new/Hpd_test_full_gen_responses_PT1_full.csv"
OUT_JSON = os.path.join(DATA_DIR, "agent2_fitted_gate_params.json")

SCALAR_DATASETS = [
    ("EvalMI-Val", "evalmi_val_800"),
    ("AGHI-QA", "aghi_qa_800"),
    ("AGIQA-20K", "agiqa_20k_800"),
    ("Q-Eval", "qeval_800"),
]


# ======================================================================================
# 1. Audited Metric Utilities
# ======================================================================================
def compute_metrics(pred, gt):
    pred = np.asarray(pred, dtype=np.float64)
    gt = np.asarray(gt, dtype=np.float64)
    if len(pred) < 3 or np.std(pred) < 1e-12 or np.std(gt) < 1e-12:
        return 0.0, 0.0, float(np.mean(np.abs(pred - gt)))
    srcc = float(spearmanr(pred, gt)[0])
    plcc = float(pearsonr(pred, gt)[0])
    mae = float(np.mean(np.abs(pred - gt)))
    return srcc, plcc, mae


def compute_intra_generator_srcc(pred, gt, generators, min_count=10):
    pred = np.asarray(pred, dtype=np.float64)
    gt = np.asarray(gt, dtype=np.float64)
    generators = np.asarray(generators)
    per_gen = {}
    for g in sorted(np.unique(generators).tolist()):
        m = (generators == g)
        if int(np.sum(m)) >= min_count and np.std(pred[m]) > 1e-12 and np.std(gt[m]) > 1e-12:
            per_gen[str(g)] = float(spearmanr(pred[m], gt[m])[0])
    mean_ig = float(np.mean(list(per_gen.values()))) if per_gen else 0.0
    return mean_ig, per_gen


def evaluate_hpd_pairs_detailed(df_pairs, score_map, zs_map=None):
    """
    Evaluates HPDv2 across all 7,725 pairs (Label: 0 = best, 8/9 = worst).
    Ground-truth preference: Image1 > Image2 iff Label1 < Label2.
    """
    s1 = np.array([score_map[(str(r["Image1"]), str(r["Prompt"]))] for _, r in df_pairs.iterrows()], dtype=np.float64)
    s2 = np.array([score_map[(str(r["Image2"]), str(r["Prompt"]))] for _, r in df_pairs.iterrows()], dtype=np.float64)
    l1 = df_pairs["Label1"].values.astype(np.float64)
    l2 = df_pairs["Label2"].values.astype(np.float64)

    gt_1_better = (l1 < l2)
    pred_1_better = (s1 > s2)
    correct = (pred_1_better == gt_1_better)
    overall_acc = float(correct.mean() * 100.0)

    gap = np.abs(l2 - l1)
    hard_mask = (gap <= 2)
    med_mask = (gap >= 3) & (gap <= 5)
    easy_mask = (gap >= 6)

    hard_acc = float(correct[hard_mask].mean() * 100.0)
    med_acc = float(correct[med_mask].mean() * 100.0)
    easy_acc = float(correct[easy_mask].mean() * 100.0)

    by_prompt = {}
    all_scores, all_gt_qual = [], []
    for _, r in df_pairs.iterrows():
        for im_col, lb_col in [("Image1", "Label1"), ("Image2", "Label2")]:
            k = (str(r[im_col]), str(r["Prompt"]))
            if k not in by_prompt:
                by_prompt[k] = (score_map[k], (9.0 - float(r[lb_col])) / 9.0, str(r["Prompt"]))

    prompt_groups = {}
    for _, (sc, gq, pr) in by_prompt.items():
        all_scores.append(sc)
        all_gt_qual.append(gq)
        prompt_groups.setdefault(pr, []).append((sc, gq))

    global_srcc, global_plcc, global_mae = compute_metrics(all_scores, all_gt_qual)
    prompt_srccs = []
    for _, items in prompt_groups.items():
        if len(items) >= 4:
            ps = [x[0] for x in items]
            gs = [x[1] for x in items]
            if np.std(ps) > 1e-8 and np.std(gs) > 1e-8:
                rs = float(spearmanr(ps, gs)[0])
                if not np.isnan(rs):
                    prompt_srccs.append(rs)

    out = {
        "pair_acc": round(overall_acc, 3),
        "hard_acc": round(hard_acc, 3),
        "med_acc": round(med_acc, 3),
        "easy_acc": round(easy_acc, 3),
        "global_srcc": round(global_srcc, 4),
        "global_plcc": round(global_plcc, 4),
        "global_mae": round(global_mae, 4),
        "mean_prompt_srcc": round(float(np.mean(prompt_srccs)), 4),
    }

    if zs_map is not None:
        z1 = np.array([zs_map[(str(r["Image1"]), str(r["Prompt"]))] for _, r in df_pairs.iterrows()], dtype=np.float64)
        z2 = np.array([zs_map[(str(r["Image2"]), str(r["Prompt"]))] for _, r in df_pairs.iterrows()], dtype=np.float64)
        zs_correct = ((z1 > z2) == gt_1_better)
        n_fixed = int(np.sum((~zs_correct) & correct))
        n_broken = int(np.sum(zs_correct & (~correct)))
        pval = float(binomtest(n_fixed, n_fixed + n_broken, 0.5, alternative="two-sided").pvalue) if (n_fixed + n_broken) > 0 else 1.0
        out["n_fixed_vs_zs"] = n_fixed
        out["n_broken_vs_zs"] = n_broken
        out["net_flips_vs_zs"] = n_fixed - n_broken
        out["mcnemar_p_vs_zs"] = round(pval, 6)

    return out


# ======================================================================================
# 2. Universal Zero-Oracle Dual-Trust Gate & Dynamic Multi-Expert Router (DT-MER)
#    STRICTLY ZERO `ds_name` ARGUMENTS OR CONDITIONAL BRANCHING!
# ======================================================================================
def fit_unlabeled_source_moments(feature_dicts_list, tau_d):
    """
    Computes unlabeled source-manifold moment constants `(mu_0, mu_cos_0, gamma_cos)`
    strictly from unlabeled Step-0/adapted predictions in the source-familiar dead-zone
    `{x : D_S(x) = energy_u(x) * (1 - sim_ae_weighted(x)) <= tau_d}`.
    Uses ZERO ground-truth `gt` labels and ZERO `ds_name` identifiers!
    """
    e_all = np.concatenate([fd["energy_u"] for fd in feature_dicts_list])
    sim_all = np.concatenate([fd["sim_ae_weighted"] for fd in feature_dicts_list])
    zs_all = np.concatenate([fd["pred_zs"] for fd in feature_dicts_list])
    cos_all = np.concatenate([fd["e3_cos_s15"] for fd in feature_dicts_list])

    ds_all = e_all * (1.0 - sim_all)
    src_mask = (ds_all <= tau_d)
    if int(np.sum(src_mask)) < 15:
        src_mask = np.argsort(ds_all)[:50]

    mu_0 = float(np.mean(zs_all[src_mask]))
    sd_0 = float(np.std(zs_all[src_mask]) + 1e-8)
    mu_cos_0 = float(np.mean(cos_all[src_mask]))
    sd_cos_0 = float(np.std(cos_all[src_mask]) + 1e-8)
    gamma_cos = float(sd_0 / sd_cos_0)
    return {
        "mu_0": mu_0,
        "sd_0": sd_0,
        "mu_cos_0": mu_cos_0,
        "sd_cos_0": sd_cos_0,
        "gamma_cos": gamma_cos,
        "n_source_familiar": int(np.sum(src_mask)),
    }


def predict_universal_dt_mer(feat, params):
    """
    Executes identically on ANY sample dictionary `feat` from ANY dataset.
    Inputs used (all unlabeled test-time features common across all 5 `.npz` bundles):
      - Student Step-0 & TTA signals: `pred_zs`, `e3_active_hier_s15`, `energy_u`, `sim_ae_weighted`
      - Teacher reliability & routing signals: `s_cos_0`, `expert_std`, `e3_cos_s15`
      - Teacher quality experts: `S1`, `S2`, `S3`, `y_txt_w`, `y_mg4_pure`, `y_bert_w`
    """
    tau_d = params["tau_d"]
    delta_d = params["delta_d"]
    beta_max = params["beta_max"]
    c_cos = params["c_cos"]
    c_sim = params["c_sim"]
    mu_0 = params["mu_0"]
    mu_cos_0 = params["mu_cos_0"]
    gamma_cos = params["gamma_cos"]

    # 1. 2D Joint Epistemic-Manifold Divergence & Dead-Zone Smooth Student Gate g_S(x) in [0, 1]
    energy_u = feat["energy_u"]
    sim_ae = feat["sim_ae_weighted"]
    d_epistemic = energy_u * (1.0 - sim_ae)
    g_s = np.clip((d_epistemic - tau_d) / delta_d, 0.0, 1.0)

    # Dead-zone damped visual trajectory: exact pred_zs when g_S(x) == 0.0!
    y_vis = (1.0 - g_s) * feat["pred_zs"] + g_s * feat["e3_active_hier_s15"]

    # 2. Source-Manifold Moment-Calibrated 128D Hadamard Prompt-Visual Cosine
    y_cos_cal = np.clip(mu_0 + gamma_cos * (feat["e3_cos_s15"] - mu_cos_0), 0.0, 1.0)

    # 3. Gauss-Markov Orthogonal Two-Regime Multi-Expert Specialists (exact rational weights)
    # Branch A (Defect / Distortion Specialist): excels when gallery familiarity & prompt match are high
    y_defect = (
        3.0 * feat["S1"]
        + 2.0 * feat["S2"]
        + 3.0 * feat["y_txt_w"]
        + 2.0 * feat["S3"]
        + 2.0 * feat["y_mg4_pure"]
    ) / 12.0

    # Branch B (Prompt-Adherence & Multi-Generator Specialist): excels under prompt/style shift
    y_prompt = (
        4.0 * feat["S3"]
        + 3.0 * feat["S1"]
        + 2.0 * feat["y_bert_w"]
        + 3.0 * y_cos_cal
    ) / 12.0

    # Zero-Oracle Continuous Router rho_prm(x) in [0, 1]
    r_cos = np.clip((c_cos - feat["s_cos_0"]) / 0.30, 0.0, 1.0)
    r_sim = np.clip((c_sim - sim_ae) / 0.08, 0.0, 1.0)
    rho_prm = 0.50 * r_cos + 0.50 * r_sim

    y_teacher = (1.0 - rho_prm) * y_defect + rho_prm * y_prompt

    # 4. Teacher Consensus Reliability Gate g_T(x) in [0, 1] & Dual-Trust Blending Weight beta(x)
    g_agree = np.clip(1.0 - (feat["expert_std"] - 0.04) / 0.12, 0.35, 1.0)
    g_support = np.clip((sim_ae - 0.68) / 0.16, 0.35, 1.0)
    g_t = np.sqrt(g_agree * g_support)

    beta = beta_max * g_s * g_t
    y_hat = (1.0 - beta) * y_vis + beta * y_teacher

    return {
        "pred": y_hat.astype(np.float64),
        "g_s": g_s.astype(np.float64),
        "g_t": g_t.astype(np.float64),
        "rho_prm": rho_prm.astype(np.float64),
        "beta": beta.astype(np.float64),
        "d_epistemic": d_epistemic.astype(np.float64),
        "y_vis": y_vis.astype(np.float64),
        "y_teacher": y_teacher.astype(np.float64),
    }


def predict_1d_hard_pure(feat, tau_star):
    mask = (feat["energy_u"] > tau_star)
    pred = np.where(mask, feat["e1_blind_shared_s15"], feat["pred_zs"])
    return pred, mask.astype(np.float64)


def predict_1d_hard_static_prior(feat, tau_star, beta_1d):
    mask = (feat["energy_u"] > tau_star)
    adapted = (1.0 - beta_1d) * feat["e1_blind_shared_s15"] + beta_1d * feat["y_prior_uni"]
    pred = np.where(mask, adapted, feat["pred_zs"])
    return pred, mask.astype(np.float64)


def predict_ablation_2d_pure_vis(feat, params):
    d_ep = feat["energy_u"] * (1.0 - feat["sim_ae_weighted"])
    g_s = np.clip((d_ep - params["tau_d"]) / params["delta_d"], 0.0, 1.0)
    pred = (1.0 - g_s) * feat["pred_zs"] + g_s * feat["e3_active_hier_s15"]
    return pred, g_s


def predict_ablation_2d_static_prior(feat, params):
    d_ep = feat["energy_u"] * (1.0 - feat["sim_ae_weighted"])
    g_s = np.clip((d_ep - params["tau_d"]) / params["delta_d"], 0.0, 1.0)
    y_vis = (1.0 - g_s) * feat["pred_zs"] + g_s * feat["e3_active_hier_s15"]
    g_agree = np.clip(1.0 - (feat["expert_std"] - 0.04) / 0.12, 0.35, 1.0)
    g_support = np.clip((feat["sim_ae_weighted"] - 0.68) / 0.16, 0.35, 1.0)
    g_t = np.sqrt(g_agree * g_support)
    beta = params["beta_max"] * g_s * g_t
    pred = (1.0 - beta) * y_vis + beta * feat["y_prior_uni"]
    return pred, g_s


# ======================================================================================
# 3. Bootstrap Significance Evaluator
# ======================================================================================
def paired_bootstrap_macro_diff(split_dicts, pred_fn_new, pred_fn_ref, n_boot=2000, seed=42):
    """
    Stratified paired bootstrap across the 4 datasets (preserving per-dataset sample size)
    for Macro SRCC, Macro PLCC, and Macro MAE differences (`New - Ref`).
    """
    rng = np.random.RandomState(seed)
    precomp = []
    for name, _ in SCALAR_DATASETS:
        d = split_dicts[name]
        p_new = pred_fn_new(d)
        p_ref = pred_fn_ref(d)
        gt = d["gt"]
        precomp.append((p_new, p_ref, gt, len(gt)))

    d_srcc, d_plcc, d_mae = [], [], []
    for _ in range(n_boot):
        s_n, s_r, p_n, p_r, m_n, m_r = [], [], [], [], [], []
        for p_new, p_ref, gt, n in precomp:
            idx = rng.randint(0, n, size=n)
            sn, pn, mn = compute_metrics(p_new[idx], gt[idx])
            sr, pr, mr = compute_metrics(p_ref[idx], gt[idx])
            s_n.append(sn); s_r.append(sr)
            p_n.append(pn); p_r.append(pr)
            m_n.append(mn); m_r.append(mr)
        d_srcc.append(np.mean(s_n) - np.mean(s_r))
        d_plcc.append(np.mean(p_n) - np.mean(p_r))
        d_mae.append(np.mean(m_n) - np.mean(m_r))

    d_srcc = np.array(d_srcc)
    d_plcc = np.array(d_plcc)
    d_mae = np.array(d_mae)

    return {
        "delta_srcc_mean": round(float(np.mean(d_srcc)), 4),
        "delta_srcc_ci95": [round(float(np.percentile(d_srcc, 2.5)), 4), round(float(np.percentile(d_srcc, 97.5)), 4)],
        "p_srcc_one_sided": round(float(np.mean(d_srcc <= 0.0)), 5),
        "delta_plcc_mean": round(float(np.mean(d_plcc)), 4),
        "delta_plcc_ci95": [round(float(np.percentile(d_plcc, 2.5)), 4), round(float(np.percentile(d_plcc, 97.5)), 4)],
        "p_plcc_one_sided": round(float(np.mean(d_plcc <= 0.0)), 5),
        "delta_mae_mean": round(float(np.mean(d_mae)), 4),
        "delta_mae_ci95": [round(float(np.percentile(d_mae, 2.5)), 4), round(float(np.percentile(d_mae, 97.5)), 4)],
    }


def evaluate_all_methods_on_split(split_dicts, locked_params, tau_1d_pure, tau_1d_cal, beta_1d_cal):
    methods = [
        ("0_Zero_Shot", lambda d: (d["pred_zs"], np.zeros_like(d["pred_zs"]))),
        ("1_Honest_Blind_BS16_E1", lambda d: (d["e1_blind_shared_s15"], np.ones_like(d["pred_zs"]))),
        ("2_Active_Hier_BS16_E3_Pure", lambda d: (d["e3_active_hier_s15"], ( ~((d["energy_u"] <= 0.060) & (d["sim_ae_weighted"] >= 0.88)) ).astype(np.float64))),
        ("3_1D_Hard_Gate_Pure", lambda d: predict_1d_hard_pure(d, tau_1d_pure)),
        ("4_1D_Hard_Gate_StaticPrior", lambda d: predict_1d_hard_static_prior(d, tau_1d_cal, beta_1d_cal)),
        ("5_Ablation_2D_DeadZone_PureVis", lambda d: predict_ablation_2d_pure_vis(d, locked_params)),
        ("6_Ablation_2D_DeadZone_StaticPrior", lambda d: predict_ablation_2d_static_prior(d, locked_params)),
        ("7_Agent2_DT_MER_Universal", lambda d: (predict_universal_dt_mer(d, locked_params)["pred"], predict_universal_dt_mer(d, locked_params)["g_s"])),
    ]

    results = {}
    for m_name, m_fn in methods:
        per_ds = {}
        s_list, p_list, mae_list, skip_list = [], [], [], []
        for ds_name, _ in SCALAR_DATASETS:
            d = split_dicts[ds_name]
            pred, gate_act = m_fn(d)
            s, p, m = compute_metrics(pred, d["gt"])
            pct_zero_drift = float(np.mean(gate_act == 0.0) * 100.0)
            s_list.append(s); p_list.append(p); mae_list.append(m); skip_list.append(pct_zero_drift)
            ds_entry = {
                "srcc": round(s, 4),
                "plcc": round(p, 4),
                "mae": round(m, 4),
                "pct_exact_skipped": round(pct_zero_drift, 2),
            }
            if "generator_model" in d:
                ig_mean, ig_dict = compute_intra_generator_srcc(pred, d["gt"], d["generator_model"])
                ds_entry["intra_gen_srcc"] = round(ig_mean, 4)
                ds_entry["per_generator_srcc"] = {k: round(v, 4) for k, v in ig_dict.items()}
            per_ds[ds_name] = ds_entry

        results[m_name] = {
            "per_dataset": per_ds,
            "macro_srcc": round(float(np.mean(s_list)), 4),
            "macro_plcc": round(float(np.mean(p_list)), 4),
            "macro_mae": round(float(np.mean(mae_list)), 4),
            "macro_pct_skipped": round(float(np.mean(skip_list)), 2),
        }
    return results


# ======================================================================================
# 4. Main Execution: Strict Split A Tuning / 5-Fold CV -> Lock -> Zero-Touch Split B & HPDv2
# ======================================================================================
def main():
    print("=" * 116)
    print("AGENT 2: DOMAIN-AGNOSTIC DUAL-TRUST GATE & DYNAMIC MULTI-EXPERT ROUTER (DT-MER)")
    print("=" * 116)

    # Strict Disjoint Split Protocol
    perm = np.random.RandomState(42).permutation(800)
    idx_A = perm[:200]
    idx_B200 = perm[200:400]
    idx_B600 = perm[200:800]

    assert len(set(idx_A).intersection(set(idx_B200))) == 0, "LEAKAGE ERROR: idx_A overlaps idx_B200!"
    assert len(set(idx_A).intersection(set(idx_B600))) == 0, "LEAKAGE ERROR: idx_A overlaps idx_B600!"

    raw_bundles = {}
    for ds_name, slug in SCALAR_DATASETS:
        npz_path = os.path.join(DATA_DIR, f"{slug}_bs16_trajectories.npz")
        npz = np.load(npz_path, allow_pickle=True)
        raw_bundles[ds_name] = {k: npz[k] for k in npz.files if k not in ("image_name", "prompt")}

    def slice_split(indices):
        return {ds_name: {k: v[indices] for k, v in raw_bundles[ds_name].items()} for ds_name, _ in SCALAR_DATASETS}

    split_A = slice_split(idx_A)

    # ----------------------------------------------------------------------------------
    # PHASE 1: Fit Baselines & Proposed 5-Parameter DT-MER STRICTLY ON SPLIT A (`idx_A`)
    # ----------------------------------------------------------------------------------
    print("\n[Phase 1] Fitting & 5-Fold Cross-Validation STRICTLY Inside Split A (200/ds = 800 total)...")

    # 1A. Fit honest 1D hard-gate baselines strictly on Split A
    tau_grid_1d = np.linspace(0.015, 0.250, 95)
    best_1d_pure = (-1e9, 0.085)
    for t_val in tau_grid_1d:
        ms = np.mean([
            compute_metrics(predict_1d_hard_pure(split_A[n], t_val)[0], split_A[n]["gt"])[0]
            for n, _ in SCALAR_DATASETS
        ])
        if ms > best_1d_pure[0]:
            best_1d_pure = (ms, float(round(t_val, 4)))
    tau_1d_pure = best_1d_pure[1]

    best_1d_cal = (-1e9, 0.085, 0.25)
    for t_val in tau_grid_1d:
        for b_val in [0.15, 0.20, 0.25, 0.30, 0.35]:
            ms = np.mean([
                compute_metrics(predict_1d_hard_static_prior(split_A[n], t_val, b_val)[0], split_A[n]["gt"])[0]
                for n, _ in SCALAR_DATASETS
            ])
            if ms > best_1d_cal[0]:
                best_1d_cal = (ms, float(round(t_val, 4)), float(b_val))
    tau_1d_cal, beta_1d_cal = best_1d_cal[1], best_1d_cal[2]
    print(f"  -> Honest Split-A 1D Hard Gate (Pure Vis)    : tau* = {tau_1d_pure:.4f} (Split-A Macro SRCC = {best_1d_pure[0]:.4f})")
    print(f"  -> Honest Split-A 1D Hard Gate (Static Prior): tau* = {tau_1d_cal:.4f}, beta = {beta_1d_cal:.2f} (Split-A Macro SRCC = {best_1d_cal[0]:.4f})")

    # 1B. 5-Fold Stratified Out-Of-Fold Cross-Validation strictly inside Split A (5 scalar hyperparameters)
    rng_cv = np.random.RandomState(42)
    folds_A = {ds_name: rng_cv.permutation(200).reshape(5, 40) for ds_name, _ in SCALAR_DATASETS}

    tau_d_grid = [0.0058, 0.0062, 0.0066]
    delta_d_grid = [0.015, 0.018, 0.022]
    beta_max_grid = [0.36, 0.40, 0.44]
    c_cos_grid = [0.44, 0.48]
    c_sim_grid = [0.82, 0.84]

    best_oof_obj = -1e9
    best_5params = None
    best_oof_metrics = None

    for tau_d in tau_d_grid:
        for delta_d in delta_d_grid:
            for beta_max in beta_max_grid:
                for c_cos in c_cos_grid:
                    for c_sim in c_sim_grid:
                        oof_preds = {ds_name: np.zeros(200, dtype=np.float64) for ds_name, _ in SCALAR_DATASETS}
                        for f in range(5):
                            tr_list = []
                            for ds_name, _ in SCALAR_DATASETS:
                                tr_idx = np.concatenate([folds_A[ds_name][j] for j in range(5) if j != f])
                                tr_list.append({k: v[tr_idx] for k, v in split_A[ds_name].items()})
                            fold_moments = fit_unlabeled_source_moments(tr_list, tau_d)
                            fold_params = {
                                "tau_d": tau_d,
                                "delta_d": delta_d,
                                "beta_max": beta_max,
                                "c_cos": c_cos,
                                "c_sim": c_sim,
                                **fold_moments,
                            }
                            for ds_name, _ in SCALAR_DATASETS:
                                va_idx = folds_A[ds_name][f]
                                va_dict = {k: v[va_idx] for k, v in split_A[ds_name].items()}
                                oof_preds[ds_name][va_idx] = predict_universal_dt_mer(va_dict, fold_params)["pred"]

                        oof_s, oof_p, oof_m = [], [], []
                        for ds_name, _ in SCALAR_DATASETS:
                            s, p, m = compute_metrics(oof_preds[ds_name], split_A[ds_name]["gt"])
                            oof_s.append(s); oof_p.append(p); oof_m.append(m)
                        macro_oof_s = float(np.mean(oof_s))
                        macro_oof_p = float(np.mean(oof_p))
                        macro_oof_m = float(np.mean(oof_m))
                        obj = macro_oof_s + 0.5 * macro_oof_p
                        if obj > best_oof_obj:
                            best_oof_obj = obj
                            best_5params = {
                                "tau_d": tau_d,
                                "delta_d": delta_d,
                                "beta_max": beta_max,
                                "c_cos": c_cos,
                                "c_sim": c_sim,
                            }
                            best_oof_metrics = {
                                "oof_macro_srcc": round(macro_oof_s, 4),
                                "oof_macro_plcc": round(macro_oof_p, 4),
                                "oof_macro_mae": round(macro_oof_m, 4),
                                "oof_per_dataset_srcc": {SCALAR_DATASETS[i][0]: round(oof_s[i], 4) for i in range(4)},
                                "oof_per_dataset_plcc": {SCALAR_DATASETS[i][0]: round(oof_p[i], 4) for i in range(4)},
                            }

    # Lock final unlabeled source-manifold moments on Split A (`idx_A`) ONLY!
    locked_moments = fit_unlabeled_source_moments([split_A[n] for n, _ in SCALAR_DATASETS], best_5params["tau_d"])
    locked_params = {**best_5params, **locked_moments}

    print("\n  [LOCKED SPLIT-A 5-PARAMETER CONFIGURATION]")
    print(f"    5 Tuned Hyperparameters : {best_5params}")
    print(f"    Unlabeled Source Moments: mu_0={locked_moments['mu_0']:.4f}, mu_cos_0={locked_moments['mu_cos_0']:.4f}, gamma_cos={locked_moments['gamma_cos']:.4f} (N_src={locked_moments['n_source_familiar']}/800)")
    print(f"    Split-A 5-Fold OOF Macro: SRCC = {best_oof_metrics['oof_macro_srcc']:.4f} | PLCC = {best_oof_metrics['oof_macro_plcc']:.4f} | MAE = {best_oof_metrics['oof_macro_mae']:.4f}")
    print(f"    Split-A 5-Fold OOF / DS : {best_oof_metrics['oof_per_dataset_srcc']}")

    res_split_A = evaluate_all_methods_on_split(split_A, locked_params, tau_1d_pure, tau_1d_cal, beta_1d_cal)
    in_sample_s = res_split_A["7_Agent2_DT_MER_Universal"]["macro_srcc"]
    print(f"    Split-A Full In-Sample  : SRCC = {in_sample_s:.4f} (In-Sample vs OOF Generalization Gap = {in_sample_s - best_oof_metrics['oof_macro_srcc']:+.4f}!)")

    # Also log gate behavior diagnostics on Split A
    gate_diag_A = {}
    for ds_name, _ in SCALAR_DATASETS:
        out_a = predict_universal_dt_mer(split_A[ds_name], locked_params)
        gate_diag_A[ds_name] = {
            "mean_d_epistemic": round(float(np.mean(out_a["d_epistemic"])), 5),
            "p99_d_epistemic": round(float(np.percentile(out_a["d_epistemic"], 99)), 5),
            "pct_g_s_zero": round(float(np.mean(out_a["g_s"] == 0.0) * 100.0), 2),
            "mean_g_s": round(float(np.mean(out_a["g_s"])), 4),
            "mean_g_t": round(float(np.mean(out_a["g_t"])), 4),
            "mean_rho_prm": round(float(np.mean(out_a["rho_prm"])), 4),
            "mean_beta": round(float(np.mean(out_a["beta"])), 4),
        }

    # ----------------------------------------------------------------------------------
    # PHASE 2: ZERO-TOUCH LOCKED EVALUATION ON HELD-OUT SPLIT B-200, B-600, AND HPDv2
    # ----------------------------------------------------------------------------------
    print("\n[Phase 2] Executing Zero-Touch Locked Evaluation on Unseen Split B-200, Split B-600, and HPDv2 (7,725 pairs)...")
    split_B200 = slice_split(idx_B200)
    split_B600 = slice_split(idx_B600)

    res_split_B200 = evaluate_all_methods_on_split(split_B200, locked_params, tau_1d_pure, tau_1d_cal, beta_1d_cal)
    res_split_B600 = evaluate_all_methods_on_split(split_B600, locked_params, tau_1d_pure, tau_1d_cal, beta_1d_cal)

    # Paired bootstrap statistical significance on Full Unseen Held-Out Split B-600 (N = 2,400)
    fn_dt = lambda d: predict_universal_dt_mer(d, locked_params)["pred"]
    fn_zs = lambda d: d["pred_zs"]
    fn_e1 = lambda d: d["e1_blind_shared_s15"]
    fn_e3 = lambda d: d["e3_active_hier_s15"]
    fn_1d_p = lambda d: predict_1d_hard_pure(d, tau_1d_pure)[0]
    fn_1d_c = lambda d: predict_1d_hard_static_prior(d, tau_1d_cal, beta_1d_cal)[0]

    boot_B600 = {
        "vs_Zero_Shot": paired_bootstrap_macro_diff(split_B600, fn_dt, fn_zs),
        "vs_Honest_Blind_E1": paired_bootstrap_macro_diff(split_B600, fn_dt, fn_e1),
        "vs_Active_Hier_E3_Pure": paired_bootstrap_macro_diff(split_B600, fn_dt, fn_e3),
        "vs_1D_Hard_Gate_Pure": paired_bootstrap_macro_diff(split_B600, fn_dt, fn_1d_p),
        "vs_1D_Hard_Gate_StaticPrior": paired_bootstrap_macro_diff(split_B600, fn_dt, fn_1d_c),
    }

    # Zero-touch evaluation on HPDv2 (3,539 unique images / 7,725 pairs)
    hpd_npz = np.load(os.path.join(DATA_DIR, "hpdv2_full_3539_bs16_trajectories.npz"), allow_pickle=True)
    hpd_feat = {k: hpd_npz[k] for k in hpd_npz.files if k not in ("image_name", "prompt")}
    hpd_names = hpd_npz["image_name"].astype(str).tolist()
    hpd_prompts = hpd_npz["prompt"].astype(str).tolist()
    df_hpd_pairs = pd.read_csv(HPD_CSV)
    df_hpd_pairs.columns = df_hpd_pairs.columns.str.strip()

    make_hpd_map = lambda arr: {(hpd_names[i], hpd_prompts[i]): float(arr[i]) for i in range(len(hpd_names))}
    zs_hpd_map = make_hpd_map(hpd_feat["pred_zs"])

    hpd_out_dt = predict_universal_dt_mer(hpd_feat, locked_params)
    hpd_pred_1d_p, hpd_mask_1d_p = predict_1d_hard_pure(hpd_feat, tau_1d_pure)
    hpd_pred_1d_c, hpd_mask_1d_c = predict_1d_hard_static_prior(hpd_feat, tau_1d_cal, beta_1d_cal)

    hpd_results = {
        "0_Zero_Shot": {
            **evaluate_hpd_pairs_detailed(df_hpd_pairs, zs_hpd_map),
            "pct_exact_skipped": 100.0,
        },
        "1_Honest_Blind_BS16_E1": {
            **evaluate_hpd_pairs_detailed(df_hpd_pairs, make_hpd_map(hpd_feat["e1_blind_shared_s15"]), zs_hpd_map),
            "pct_exact_skipped": 0.0,
        },
        "2_Active_Hier_BS16_E3_Pure": {
            **evaluate_hpd_pairs_detailed(df_hpd_pairs, make_hpd_map(hpd_feat["e3_active_hier_s15"]), zs_hpd_map),
            "pct_exact_skipped": round(float(np.mean((hpd_feat["energy_u"] <= 0.060) & (hpd_feat["sim_ae_weighted"] >= 0.88)) * 100.0), 2),
        },
        "3_1D_Hard_Gate_Pure": {
            **evaluate_hpd_pairs_detailed(df_hpd_pairs, make_hpd_map(hpd_pred_1d_p), zs_hpd_map),
            "pct_exact_skipped": round(float((1.0 - np.mean(hpd_mask_1d_p)) * 100.0), 2),
        },
        "4_1D_Hard_Gate_StaticPrior": {
            **evaluate_hpd_pairs_detailed(df_hpd_pairs, make_hpd_map(hpd_pred_1d_c), zs_hpd_map),
            "pct_exact_skipped": round(float((1.0 - np.mean(hpd_mask_1d_c)) * 100.0), 2),
        },
        "7_Agent2_DT_MER_Universal": {
            **evaluate_hpd_pairs_detailed(df_hpd_pairs, make_hpd_map(hpd_out_dt["pred"]), zs_hpd_map),
            "pct_exact_skipped": round(float(np.mean(hpd_out_dt["g_s"] == 0.0) * 100.0), 2),
            "mean_g_s": round(float(np.mean(hpd_out_dt["g_s"])), 4),
            "mean_g_t": round(float(np.mean(hpd_out_dt["g_t"])), 4),
            "mean_rho_prm": round(float(np.mean(hpd_out_dt["rho_prm"])), 4),
            "mean_beta": round(float(np.mean(hpd_out_dt["beta"])), 4),
            "mean_d_epistemic": round(float(np.mean(hpd_out_dt["d_epistemic"])), 5),
        },
    }

    # ----------------------------------------------------------------------------------
    # PHASE 3: Print Master Tables & Save Complete Audited JSON
    # ----------------------------------------------------------------------------------
    def print_split_table(title, res_dict):
        print("\n" + "=" * 124)
        print(title)
        print("-" * 124)
        header = f"{'Method':<34} | {'EvalMI-Val':<13} | {'AGHI-QA':<13} | {'AGIQA-20K':<13} | {'Q-Eval':<13} | {'Macro SRCC/PLCC':<15} | {'MAE':<6} | {'A20K-IG'}"
        print(header)
        print("-" * 124)
        for m_name, info in res_dict.items():
            pds = info["per_dataset"]
            ig = pds["AGIQA-20K"].get("intra_gen_srcc", 0.0)
            print(
                f"{m_name:<34} | "
                f"{pds['EvalMI-Val']['srcc']:.4f}/{pds['EvalMI-Val']['plcc']:.4f} | "
                f"{pds['AGHI-QA']['srcc']:.4f}/{pds['AGHI-QA']['plcc']:.4f} | "
                f"{pds['AGIQA-20K']['srcc']:.4f}/{pds['AGIQA-20K']['plcc']:.4f} | "
                f"{pds['Q-Eval']['srcc']:.4f}/{pds['Q-Eval']['plcc']:.4f} | "
                f"{info['macro_srcc']:.4f}/{info['macro_plcc']:.4f}   | "
                f"{info['macro_mae']:.4f} | "
                f"{ig:.4f}"
            )
        print("=" * 124)

    print_split_table("[TABLE 1] SPLIT A TUNING SET (N = 200/DS = 800 TOTAL)", res_split_A)
    print_split_table("[TABLE 2] UNSEEN HELD-OUT SPLIT B-200 (N = 200/DS = 800 TOTAL, ZERO TOUCH)", res_split_B200)
    print_split_table("[TABLE 3] UNSEEN HELD-OUT SPLIT B-600 (N = 600/DS = 2,400 TOTAL, ZERO TOUCH)", res_split_B600)

    print("\n" + "=" * 124)
    print("[TABLE 4] PAIRED BOOTSTRAP SIGNIFICANCE ON UNSEEN HELD-OUT SPLIT B-600 (N = 2,400, B = 2,000 RESAMPLES)")
    print("-" * 124)
    for cmp_name, b_stat in boot_B600.items():
        print(
            f"  DT-MER {cmp_name:<28s} | "
            f"Delta SRCC = {b_stat['delta_srcc_mean']:+.4f} {b_stat['delta_srcc_ci95']} (p = {b_stat['p_srcc_one_sided']:.5f}) | "
            f"Delta PLCC = {b_stat['delta_plcc_mean']:+.4f} {b_stat['delta_plcc_ci95']} (p = {b_stat['p_plcc_one_sided']:.5f}) | "
            f"Delta MAE = {b_stat['delta_mae_mean']:+.4f}"
        )
    print("=" * 124)

    print("\n" + "=" * 124)
    print("[TABLE 5] ZERO-TOUCH HELD-OUT HPDv2 PAIRWISE BENCHMARK (3,539 IMAGES / 7,725 PAIRS)")
    print("-" * 124)
    print(f"{'Method':<34} | {'Pair Acc':<8} | {'Hard Acc':<8} | {'Med Acc':<8} | {'Easy Acc':<8} | {'SRCC/PLCC':<13} | {'Skipped':<7} | {'Net Flips vs ZS'}")
    print("-" * 124)
    for m_name, h_info in hpd_results.items():
        flips_str = f"{h_info['net_flips_vs_zs']:+d} ({h_info['n_fixed_vs_zs']}F/{h_info['n_broken_vs_zs']}B, p={h_info['mcnemar_p_vs_zs']:.4f})" if "net_flips_vs_zs" in h_info else "Baseline"
        print(
            f"{m_name:<34} | "
            f"{h_info['pair_acc']:6.2f}%  | "
            f"{h_info['hard_acc']:6.2f}%  | "
            f"{h_info['med_acc']:6.2f}%  | "
            f"{h_info['easy_acc']:6.2f}%  | "
            f"{h_info['global_srcc']:.4f}/{h_info['global_plcc']:.4f} | "
            f"{h_info['pct_exact_skipped']:5.1f}%  | "
            f"{flips_str}"
        )
    print("=" * 124)

    payload = {
        "agent": "Agent 2: Domain-Agnostic Dual-Trust Gate & Multi-Signal Theorist",
        "method_name": "Universal Zero-Oracle Dual-Trust Gate & Dynamic Multi-Expert Router (DT-MER)",
        "zero_oracle_guarantees": {
            "ds_name_branching": False,
            "batch_size": 16,
            "tta_step_budget": 15,
            "split_seed": 42,
            "n_tuned_hyperparameters": 5,
            "split_A_B_intersection_size": 0,
            "hpdv2_tuned": False,
        },
        "locked_parameters": locked_params,
        "honest_1d_baselines_fit_on_split_A": {
            "tau_1d_pure": tau_1d_pure,
            "tau_1d_cal": tau_1d_cal,
            "beta_1d_cal": beta_1d_cal,
        },
        "split_A_5fold_cv_diagnostics": best_oof_metrics,
        "split_A_gate_diagnostics": gate_diag_A,
        "split_A_results": res_split_A,
        "split_B200_heldout_results": res_split_B200,
        "split_B600_heldout_results": res_split_B600,
        "split_B600_paired_bootstrap": boot_B600,
        "hpdv2_7725_zero_touch_results": hpd_results,
    }

    with open(OUT_JSON, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\n[SAVED] Complete audited parameters and results written to: {OUT_JSON}")


if __name__ == "__main__":
    main()
