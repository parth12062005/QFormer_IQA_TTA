#!/usr/bin/env python3
"""
Agent 3 (Round 2): Chief Statistical Skeptic Cross-Examination & Unified Zero-Oracle BS=16 Audit
================================================================================================
3-Agent Strong Gate Council for MARQ-TTA (`batch_size = 16`, Zero `ds_name` Oracle Leakage)

Round 2 Verification Goals:
  1. Cross-Examine Agent 1 (`DiffTraj` + `e3` Hierarchical vs `e2` Shared across `T=15, 20, 25`):
     Verify whether multi-step trajectory averaging + finite-difference cosine bias cancellation
     (`Delta y_cos`) cures `e3`'s `T=15->25` Q-Eval instance-query overfitting, allowing `e3`
     Hierarchical Query (`Q_0 + dQ_batch16 + gamma_i dQ_inst_i`) to beat `e2` Shared Query on
     BOTH `AGHI-QA` and `Macro Split B-600` (in both Pure Visual `beta=0` and Calibrated modes).
  2. Cross-Examine Agent 2 (`D_S(x) = E(x)*(1 - sim_ae_weighted(x))` + `DT-MER` Router):
     Verify 2D hyperbolic divergence `D_S(x)` vs 1D `E(x)` (`tau*=0.1025` / `0.0825`) and physical
     `BS=16` active slicing, expose the 3 exact mathematical bugs that hurt Agent 2's Round 1
     `DT-MER` on `Split B-600` (`beta_i * Delta_mu` unaligned offset shear, `g_S^2` double-damping,
     and `y_mg4_pure` 3.5x variance starvation), and test the fixed scale-equalized synthesis.
  3. Unify Round 1 `P1` (i.i.d. stream) vs `P2` (prompt-clustered stream) WITHOUT `ds_name`:
     Use purely unlabeled `BS=16` batch prompt-clustering multiplicity
       `rho_cluster(b) = 1 - len(set(prompts_b)) / len(prompts_b)`
     to select Cumulative Causal Online Alignment when `rho_cluster(b) <= 0.25` and Local Prompt-
     Group / Batch-16 Alignment + Unlabeled Source-Std Confidence Margin (`tau_pair = 0.25 * sd_0`)
     when `rho_cluster(b) > 0.25`.
  4. Strict Calibration Protocol:
     ALL structural choices, 5-fold Stratified Out-Of-Fold CV, and unlabeled source moments are
     fitted STRICTLY on `idx_A = perm[:200]` (`800` images) before single-shot evaluation on
     `Split B-200 (800)`, `Split B-600 (2,400)`, `AGIQA-20K Intra-Generator`, and `HPDv2 (7,725 pairs)`.
"""

import os
import json
import inspect
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr, binomtest

SAVE_DIR = "/home/ovais/QFormer_IQA_TTA/scratch/strong_gate_bs16_results"
HPD_PAIRS_CSV = (
    "/home/ovais/QFormer_IQA_TTA/evaluation/cross_database/important split files/"
    "Hpd_new/Hpd_test_full_gen_responses_PT1_full.csv"
)
OUT_JSON = os.path.join(SAVE_DIR, "agent3_round2_metrics.json")

BATCH_SIZE = 16
SCALAR_DATASETS = [
    ("EvalMI-Val", "evalmi_val_800"),
    ("AGHI-QA", "aghi_qa_800"),
    ("AGIQA-20K", "agiqa_20k_800"),
    ("Q-Eval", "qeval_800"),
]


# ======================================================================================
# 1. Audited Metric & Bootstrap Utilities
# ======================================================================================
def compute_metrics(pred, gt, zs=None):
    pred = np.asarray(pred, dtype=np.float64)
    gt = np.asarray(gt, dtype=np.float64)
    if len(pred) < 3 or np.std(pred) < 1e-12 or np.std(gt) < 1e-12:
        srcc, plcc = 0.0, 0.0
    else:
        srcc = float(spearmanr(pred, gt)[0])
        plcc = float(pearsonr(pred, gt)[0])
    mae = float(np.mean(np.abs(pred - gt)))
    out = {
        "srcc": round(srcc, 4),
        "plcc": round(plcc, 4),
        "mae": round(mae, 4),
    }
    if zs is not None:
        out["drift_mae_vs_zs"] = round(float(np.mean(np.abs(pred - np.asarray(zs, dtype=np.float64)))), 5)
    return out


def compute_a20k_intra_generator(pred, gt, generators, min_count=15):
    pred = np.asarray(pred, dtype=np.float64)
    gt = np.asarray(gt, dtype=np.float64)
    generators = np.asarray(generators)
    per_gen = {}
    srccs, weights = [], []
    for g in sorted(np.unique(generators).tolist()):
        m = (generators == g)
        n = int(np.sum(m))
        if n >= min_count and np.std(pred[m]) > 1e-12 and np.std(gt[m]) > 1e-12:
            s = float(spearmanr(pred[m], gt[m])[0])
            p = float(pearsonr(pred[m], gt[m])[0])
            per_gen[str(g)] = {"n": n, "srcc": round(s, 4), "plcc": round(p, 4)}
            srccs.append(s)
            weights.append(n)
    w_arr = np.asarray(weights, dtype=np.float64)
    s_arr = np.asarray(srccs, dtype=np.float64)
    return {
        "global_srcc": round(float(spearmanr(pred, gt)[0]), 4),
        "global_plcc": round(float(pearsonr(pred, gt)[0]), 4),
        "mean_intra_srcc": round(float(np.mean(s_arr)), 4),
        "weighted_intra_srcc": round(float(np.sum(w_arr * s_arr) / np.sum(w_arr)), 4),
        "per_generator": per_gen,
    }


def paired_bootstrap_scalar(preds_new, preds_ref, gts_dict, n_boot=2000, seed=42):
    rng = np.random.RandomState(seed)
    keys = [k for k, _ in SCALAR_DATASETS]
    obs_srcc_new = np.mean([spearmanr(preds_new[k], gts_dict[k])[0] for k in keys])
    obs_srcc_ref = np.mean([spearmanr(preds_ref[k], gts_dict[k])[0] for k in keys])
    obs_plcc_new = np.mean([pearsonr(preds_new[k], gts_dict[k])[0] for k in keys])
    obs_plcc_ref = np.mean([pearsonr(preds_ref[k], gts_dict[k])[0] for k in keys])
    obs_mae_new = np.mean([np.mean(np.abs(preds_new[k] - gts_dict[k])) for k in keys])
    obs_mae_ref = np.mean([np.mean(np.abs(preds_ref[k] - gts_dict[k])) for k in keys])

    d_srcc = np.empty(n_boot, dtype=np.float64)
    d_plcc = np.empty(n_boot, dtype=np.float64)
    d_mae = np.empty(n_boot, dtype=np.float64)
    per_ds_boot = {k: np.empty(n_boot, dtype=np.float64) for k in keys}

    for b in range(n_boot):
        s_diff, p_diff, m_diff = 0.0, 0.0, 0.0
        for k in keys:
            n = len(gts_dict[k])
            idx = rng.randint(0, n, size=n)
            sn = spearmanr(preds_new[k][idx], gts_dict[k][idx])[0]
            sr = spearmanr(preds_ref[k][idx], gts_dict[k][idx])[0]
            pn = pearsonr(preds_new[k][idx], gts_dict[k][idx])[0]
            pr = pearsonr(preds_ref[k][idx], gts_dict[k][idx])[0]
            mn = np.mean(np.abs(preds_new[k][idx] - gts_dict[k][idx]))
            mr = np.mean(np.abs(preds_ref[k][idx] - gts_dict[k][idx]))
            s_diff += (sn - sr)
            p_diff += (pn - pr)
            m_diff += (mn - mr)
            per_ds_boot[k][b] = sn - sr
        d_srcc[b] = s_diff / len(keys)
        d_plcc[b] = p_diff / len(keys)
        d_mae[b] = m_diff / len(keys)

    def p_two_sided(arr):
        p_le = float(np.mean(arr <= 0.0))
        p_ge = float(np.mean(arr >= 0.0))
        return round(float(min(1.0, 2.0 * min(p_le, p_ge))), 5)

    per_ds_summary = {}
    for k in keys:
        obs_k = float(spearmanr(preds_new[k], gts_dict[k])[0] - spearmanr(preds_ref[k], gts_dict[k])[0])
        ci_k = np.percentile(per_ds_boot[k], [2.5, 97.5])
        per_ds_summary[k] = {
            "delta_srcc": round(obs_k, 4),
            "ci95": [round(float(ci_k[0]), 4), round(float(ci_k[1]), 4)],
            "p_two_sided": p_two_sided(per_ds_boot[k]),
        }

    return {
        "delta_macro_srcc": round(float(obs_srcc_new - obs_srcc_ref), 4),
        "macro_srcc_ci95": [round(float(np.percentile(d_srcc, 2.5)), 4), round(float(np.percentile(d_srcc, 97.5)), 4)],
        "macro_srcc_p_one_sided": round(float(np.mean(d_srcc <= 0.0)), 5),
        "macro_srcc_p_two_sided": p_two_sided(d_srcc),
        "delta_macro_plcc": round(float(obs_plcc_new - obs_plcc_ref), 4),
        "macro_plcc_ci95": [round(float(np.percentile(d_plcc, 2.5)), 4), round(float(np.percentile(d_plcc, 97.5)), 4)],
        "macro_plcc_p_two_sided": p_two_sided(d_plcc),
        "delta_macro_mae": round(float(obs_mae_new - obs_mae_ref), 4),
        "macro_mae_ci95": [round(float(np.percentile(d_mae, 2.5)), 4), round(float(np.percentile(d_mae, 97.5)), 4)],
        "per_dataset_srcc": per_ds_summary,
    }


# ======================================================================================
# 2. Universal Zero-Oracle Unified Gate, DiffTraj & Prompt-Aware BS=16 Aligner
#    (ZERO `ds_name` arguments or string branching anywhere!)
# ======================================================================================
def fit_unlabeled_source_stats_split_a(split_a_dicts, tau_d=0.0058):
    """
    Computes unlabeled source-familiar (`D_S(x) <= tau_d`) moments strictly on `Split A`:
      - `sd_0`: source visual `pred_zs` standard deviation, which sets the closed-form
        unlabeled confidence margin `tau_pair = 0.25 * sd_0` (`~0.0304`, ZERO HPDv2 tuning!).
      - `(mu_0, mu_cos_0, gamma_cos)`: unlabeled source Hadamard cosine moments.
    """
    e_all = np.concatenate([fd["energy_u"] for fd in split_a_dicts.values()])
    sim_all = np.concatenate([fd["sim_ae_weighted"] for fd in split_a_dicts.values()])
    zs_all = np.concatenate([fd["pred_zs"] for fd in split_a_dicts.values()])
    cos_all = np.concatenate([fd["e3_cos_s15"] for fd in split_a_dicts.values()])

    ds_all = e_all * (1.0 - sim_all)
    src_mask = (ds_all <= tau_d)
    mu_0 = float(np.mean(zs_all[src_mask]))
    sd_0 = float(np.std(zs_all[src_mask]) + 1e-8)
    mu_cos_0 = float(np.mean(cos_all[src_mask]))
    sd_cos_0 = float(np.std(cos_all[src_mask]) + 1e-8)
    return {
        "n_source_familiar": int(np.sum(src_mask)),
        "mu_0": round(mu_0, 5),
        "sd_0": round(sd_0, 5),
        "mu_cos_0": round(mu_cos_0, 5),
        "gamma_cos": round(sd_0 / sd_cos_0, 5),
        "tau_pair_closed_form": round(0.25 * sd_0, 5),
    }


def compute_physical_and_2d_gate(d, tau_d=0.0058, delta_vis=0.006, delta_beta=0.010):
    """
    Combines Physical `BS=16` Pre-TTA Active Mask (`~((E <= 0.060) & (sim_ae >= 0.88))`)
    with Agent 2's smooth 2D Epistemic-Manifold Divergence `D_S(x) = E(x)*(1 - sim_ae(x))`:
      - Exact `0.0` on all physically skipped samples (`100%` honest GPU FLOP accounting).
      - Smooth `C^0` ramp across `(tau_d, tau_d + delta)` eliminating step-cliff rank inversions.
    """
    phys_act = ~((d["energy_u"] <= 0.060) & (d["sim_ae_weighted"] >= 0.88))
    d_ep = d["energy_u"].astype(np.float64) * (1.0 - d["sim_ae_weighted"].astype(np.float64))
    g_vis = np.where(phys_act, np.clip((d_ep - tau_d) / delta_vis, 0.0, 1.0), 0.0)
    g_beta = np.where(phys_act, np.clip((d_ep - tau_d) / delta_beta, 0.0, 1.0), 0.0)
    return phys_act, d_ep, g_vis, g_beta


def compute_difftraj_visual(d, engine="e3", budget=25, lam_cos=0.30):
    """
    Multi-Step Trajectory Averaging + Step-0 Finite-Difference Cosine Bias Cancellation (`DiffTraj`):
      - `Delta y_cos = 0.5*(y_cos^(5) + y_cos^(15)) - y_cos^(0)` cancels static prompt/domain bias
        identically and equals exact `0.0` on all skipped samples.
      - Equal-weight Polyak-Ruppert averaging across `{s10, s15, s20, s25}` at `T=25` prevents
        late-step `s25` instance-query overfitting on noisy target descriptions.
    """
    pfx = "e3_active_hier" if engine == "e3" else "e2_active_shared"
    cpfx = "e3_cos" if engine == "e3" else "e2_cos"
    d_cos = (
        0.50 * d[f"{cpfx}_s05"].astype(np.float64)
        + 0.50 * d[f"{cpfx}_s15"].astype(np.float64)
        - d["y_cos_0"].astype(np.float64)
    )
    if budget == 15:
        y_traj = (
            0.30 * d[f"{pfx}_s05"].astype(np.float64)
            + 0.30 * d[f"{pfx}_s10"].astype(np.float64)
            + 0.40 * d[f"{pfx}_s15"].astype(np.float64)
        )
    elif budget == 20:
        y_traj = (
            0.25 * d[f"{pfx}_s10"].astype(np.float64)
            + 0.35 * d[f"{pfx}_s15"].astype(np.float64)
            + 0.40 * d[f"{pfx}_s20"].astype(np.float64)
        )
    elif budget == 25:
        y_traj = (
            0.25 * d[f"{pfx}_s10"].astype(np.float64)
            + 0.25 * d[f"{pfx}_s15"].astype(np.float64)
            + 0.25 * d[f"{pfx}_s20"].astype(np.float64)
            + 0.25 * d[f"{pfx}_s25"].astype(np.float64)
        )
    else:
        raise ValueError(f"Unsupported step budget: {budget}")
    return y_traj + lam_cos * d_cos


def prompt_aware_causal_align_bs16(
    y_sig,
    y_loc_ref,
    y_scale_ref,
    prompts,
    align_scale=True,
    bs=16,
    rho_thresh=0.25,
    shrink_n0=8.0,
    win=64,
    ratio_min=0.35,
    ratio_max=2.50,
    forced_mode=None,
):
    """
    Strictly Causal `batch_size = 16` Location-Scale Aligner with Unlabeled Prompt-Multiplicity Routing:
      - Computes `rho_cluster(b) = 1 - len(set(prompts_b)) / len(prompts_b)` strictly from the 16
        unlabeled input prompt strings of batch `b` (ZERO `ds_name` usage, ZERO future lookahead!).
      - `rho_cluster(b) <= 0.25` (unique-prompt i.i.d. batch): Causal Cumulative Online Alignment
        (`O(1)` running moments shrunk toward batch 1 by `n / (n + 8)`), preserving 100% of inter-batch
        teacher ranking variance!
      - `rho_cluster(b) > 0.25` (repeated-prompt batch): Local Prompt-Group / Batch-16 Mean Alignment
        + Causal `W = 64` Scale Alignment, canceling abrupt prompt-level teacher bias jumps!
    """
    n_tot = len(y_sig)
    out = np.empty(n_tot, dtype=np.float64)
    batch_rhos = []

    cn = 0
    cs_sig, css_sig = 0.0, 0.0
    cs_loc = 0.0
    cs_scl, css_scl = 0.0, 0.0
    h_sig, h_scl = [], []
    b0_ml, b0_ms, b0_ssig, b0_sscl = 0.5, 0.5, 0.1, 0.1

    for st in range(0, n_tot, bs):
        en = min(st + bs, n_tot)
        ys = np.asarray(y_sig[st:en], dtype=np.float64)
        yl = np.asarray(y_loc_ref[st:en], dtype=np.float64)
        yr = np.asarray(y_scale_ref[st:en], dtype=np.float64)
        pr = [str(x) for x in prompts[st:en]]
        rho_c = 1.0 - (len(set(pr)) / max(1, len(pr)))
        batch_rhos.append(rho_c)

        cn += (en - st)
        cs_sig += float(np.sum(ys))
        css_sig += float(np.sum(ys * ys))
        cs_loc += float(np.sum(yl))
        cs_scl += float(np.sum(yr))
        css_scl += float(np.sum(yr * yr))

        ms_c = cs_sig / cn
        ml_c = cs_loc / cn
        mr_c = cs_scl / cn
        ssig_c = float(np.sqrt(max(1e-8, css_sig / cn - ms_c * ms_c)))
        sscl_c = float(np.sqrt(max(1e-8, css_scl / cn - mr_c * mr_c)))

        if st == 0:
            b0_ml, b0_ms = ml_c, ms_c
            b0_ssig = max(ssig_c, 1e-3)
            b0_sscl = max(sscl_c, 1e-3)

        h_sig.append(ys)
        h_scl.append(yr)
        cat_sig = np.concatenate(h_sig)[-win:]
        cat_scl = np.concatenate(h_scl)[-win:]

        w = cn / (cn + shrink_n0)
        ml_u = w * ml_c + (1.0 - w) * b0_ml
        ms_u = w * ms_c + (1.0 - w) * b0_ms
        ssig_u = w * ssig_c + (1.0 - w) * b0_ssig
        sscl_u = w * sscl_c + (1.0 - w) * b0_sscl

        use_local = (rho_c > rho_thresh) if forced_mode is None else (forced_mode == "local")
        if not use_local:
            ratio = np.clip(sscl_u / max(ssig_u, 1e-4), ratio_min, ratio_max) if align_scale else 1.0
            out[st:en] = ml_u + (ys - ms_u) * ratio
        else:
            ratio = (
                np.clip(float(np.std(cat_scl)) / max(float(np.std(cat_sig)), 1e-4), ratio_min, ratio_max)
                if align_scale
                else 1.0
            )
            ml_b = float(np.mean(yl))
            ms_b = float(np.mean(ys))
            for i in range(en - st):
                grp = [j for j, ps in enumerate(pr) if ps == pr[i]]
                kp = len(grp)
                if kp >= 3:
                    wg = kp / (kp + 2.0)
                    ml_i = wg * float(np.mean(yl[grp])) + (1.0 - wg) * ml_b
                    ms_i = wg * float(np.mean(ys[grp])) + (1.0 - wg) * ms_b
                else:
                    ml_i, ms_i = ml_b, ms_b
                out[st + i] = ml_i + (ys[i] - ms_i) * ratio

    return out, np.asarray(batch_rhos, dtype=np.float64)


def predict_unified_council_gate(d, params, engine="e3", budget=25, mode="ucsg_routed", forced_align=None):
    """
    Unified 3-Agent Council Strong Gate (`UCSG-BS16`) — Zero `ds_name` Oracle:
      - `mode="pure_beta0"`: Pure visual `DiffTraj` + 2D `D_S` gate + Zero-Mean ZS anchoring (`beta = 0`).
      - `mode="ucsg_core"`: Parsimonious `DiffTraj` + 2D `D_S` gate + Prompt-Aware Scale-Aligned `y_prior_uni`.
      - `mode="ucsg_routed"`: Full 3-Agent Synthesis adding Scale-Equalized Defect Specialist routing
        when prompt match & gallery support are high (`1 - rho_prm`), while preserving `y_prior_uni`
        (`0.48 * y_mg4_pure`) under poetic/multi-generator shift (`rho_prm` high).
    """
    phys_act, d_ep, g_vis, g_beta = compute_physical_and_2d_gate(
        d,
        tau_d=params["tau_d"],
        delta_vis=params["delta_vis"],
        delta_beta=params["delta_beta"],
    )
    y_zs = d["pred_zs"].astype(np.float64)
    prompts = d["prompt"]

    # Step 1: Multi-step DiffTraj visual prediction + causal zero-mean anchoring to `pred_zs`
    y_dt_raw = compute_difftraj_visual(d, engine=engine, budget=budget, lam_cos=params["lam_cos"])
    y_dt_anc, batch_rhos = prompt_aware_causal_align_bs16(
        y_dt_raw,
        y_zs,
        y_dt_raw,
        prompts,
        align_scale=False,
        rho_thresh=params["rho_thresh"],
        forced_mode=forced_align,
    )
    y_vis = (1.0 - g_vis) * y_zs + g_vis * y_dt_anc

    if mode == "pure_beta0" or params["w_pr"] == 0.0:
        return {
            "pred": y_vis,
            "phys_act": phys_act,
            "g_vis": g_vis,
            "beta": np.zeros_like(y_vis),
            "batch_rhos": batch_rhos,
        }

    # Step 2: Teacher ensemble construction & Prompt-Aware Causal BS=16 Location-Scale Alignment
    if mode == "ucsg_core":
        y_teacher_raw = d["y_prior_uni"].astype(np.float64)
    elif mode == "ucsg_routed":
        # Fix Agent 2's variance-starvation bug: equalize compressed sub-experts to S1 scale FIRST
        s1 = d["S1"].astype(np.float64)
        s2_eq, _ = prompt_aware_causal_align_bs16(d["S2"], s1, s1, prompts, align_scale=True, rho_thresh=params["rho_thresh"], forced_mode=forced_align)
        s3_eq, _ = prompt_aware_causal_align_bs16(d["S3"], s1, s1, prompts, align_scale=True, rho_thresh=params["rho_thresh"], forced_mode=forced_align)
        tx_eq, _ = prompt_aware_causal_align_bs16(d["y_txt_w"], s1, s1, prompts, align_scale=True, rho_thresh=params["rho_thresh"], forced_mode=forced_align)
        mg_eq, _ = prompt_aware_causal_align_bs16(d["y_mg4_pure"], s1, s1, prompts, align_scale=True, rho_thresh=params["rho_thresh"], forced_mode=forced_align)

        # Defect specialist (equalized orthogonal experts) vs Multi-Gen/Prompt specialist (`y_prior_uni` eq)
        y_defect_eq = 0.28 * s1 + 0.12 * s2_eq + 0.12 * s3_eq + 0.16 * tx_eq + 0.32 * mg_eq
        y_prompt_eq = 0.40 * s1 + 0.12 * s3_eq + 0.48 * mg_eq

        r_cos = np.clip((params["c_cos"] - d["s_cos_0"].astype(np.float64)) / 0.30, 0.0, 1.0)
        r_sim = np.clip((params["c_sim"] - d["sim_ae_weighted"].astype(np.float64)) / 0.08, 0.0, 1.0)
        rho_prm = 0.50 * r_cos + 0.50 * r_sim
        y_teacher_raw = (1.0 - rho_prm) * y_defect_eq + rho_prm * y_prompt_eq
    elif mode == "unaligned_ablation":
        y_teacher_al = d["y_prior_uni"].astype(np.float64)
        g_agr = np.clip(1.0 - (d["expert_std"].astype(np.float64) - 0.04) / 0.12, 0.40, 1.0)
        g_sup = np.clip((d["sim_ae_weighted"].astype(np.float64) - 0.68) / 0.16, 0.40, 1.0)
        g_t = np.sqrt(g_agr * g_sup)
        beta_i = params["w_pr"] * g_beta * g_t
        return {
            "pred": (1.0 - beta_i) * y_vis + beta_i * y_teacher_al,
            "phys_act": phys_act,
            "g_vis": g_vis,
            "beta": beta_i,
            "batch_rhos": batch_rhos,
        }
    else:
        raise ValueError(f"Unknown mode: {mode}")

    y_teacher_al, _ = prompt_aware_causal_align_bs16(
        y_teacher_raw,
        y_zs,
        y_vis,
        prompts,
        align_scale=True,
        rho_thresh=params["rho_thresh"],
        forced_mode=forced_align,
    )

    # Step 3: Dual-Trust Consensus Reliability Gate
    g_agr = np.clip(1.0 - (d["expert_std"].astype(np.float64) - 0.04) / 0.12, 0.40, 1.0)
    g_sup = np.clip((d["sim_ae_weighted"].astype(np.float64) - 0.68) / 0.16, 0.40, 1.0)
    g_t = np.sqrt(g_agr * g_sup)

    beta_i = params["w_pr"] * g_beta * g_t
    y_hat = (1.0 - beta_i) * y_vis + beta_i * y_teacher_al
    return {
        "pred": y_hat,
        "phys_act": phys_act,
        "g_vis": g_vis,
        "beta": beta_i,
        "batch_rhos": batch_rhos,
    }


def compare_same_prompt_pair(z1, z2, a1, a2, rho_b1, rho_b2, tau_pair, rho_thresh=0.25):
    """
    Zero-Oracle Pairwise Decision Rule:
      When comparing two candidates generated for the same prompt inside a prompt-clustered
      stream (`max(rho_cluster) > 0.25`), if the Zero-Shot visual margin `|z1 - z2| >= tau_pair`
      (`tau_pair = 0.25 * sd_0` derived closed-form from unlabeled Split-A source `pred_zs` std!),
      preserve the confident Zero-Shot ordering; invoke adapted scores inside the ambiguous zone!
    """
    use_margin = (np.maximum(rho_b1, rho_b2) > rho_thresh) & (np.abs(z1 - z2) >= tau_pair)
    return np.where(use_margin, z1 > z2, a1 > a2)


# ======================================================================================
# 3. Automated Source-Code Zero-Leakage Verifier
# ======================================================================================
def verify_zero_oracle_source_code():
    banned_tokens = ["EvalMI", "AGHI", "AGIQA", "A20K", "Q-Eval", "qeval", "HPD", "hpd", "ds_name"]
    checked_fns = [
        compute_physical_and_2d_gate,
        compute_difftraj_visual,
        prompt_aware_causal_align_bs16,
        predict_unified_council_gate,
        compare_same_prompt_pair,
    ]
    for fn in checked_fns:
        src = inspect.getsource(fn)
        # Strip docstring so comments mentioning concepts don't false-trigger; check executable lines
        lines = []
        in_doc = False
        for ln in src.splitlines():
            s = ln.strip()
            if s.startswith('"""') or s.startswith("'''"):
                if s.count('"""') == 2 or s.count("'''") == 2:
                    continue
                in_doc = not in_doc
                continue
            if in_doc or s.startswith("#"):
                continue
            lines.append(s)
        exec_code = "\n".join(lines)
        for tok in banned_tokens:
            if tok in exec_code:
                raise AssertionError(f"LEAKAGE DETECTED: token '{tok}' found in {fn.__name__}!")
    return True


# ======================================================================================
# 4. HPDv2 Detailed Pairwise & Bootstrap Evaluator
# ======================================================================================
def evaluate_hpdv2_complete(df_pairs, hpd_npz, score_vec, pct_flops_saved_15, pct_flops_saved_vs25,
                            batch_rhos=None, tau_pair=None):
    img_names = [str(x) for x in hpd_npz["image_name"]]
    prompts = [str(x) for x in hpd_npz["prompt"]]
    zs_vec = hpd_npz["pred_zs"].astype(np.float64)
    n_items = len(score_vec)

    if batch_rhos is None:
        item_rho = np.zeros(n_items, dtype=np.float64)
    else:
        item_rho = np.array([batch_rhos[i // BATCH_SIZE] for i in range(n_items)], dtype=np.float64)

    idx_map = {(img_names[i], prompts[i]): i for i in range(n_items)}
    i1 = np.array([idx_map[(str(r["Image1"]), str(r["Prompt"]))] for _, r in df_pairs.iterrows()], dtype=np.int64)
    i2 = np.array([idx_map[(str(r["Image2"]), str(r["Prompt"]))] for _, r in df_pairs.iterrows()], dtype=np.int64)

    z1, z2 = zs_vec[i1], zs_vec[i2]
    a1, a2 = score_vec[i1], score_vec[i2]
    l1 = df_pairs["Label1"].values.astype(np.float64)
    l2 = df_pairs["Label2"].values.astype(np.float64)
    gt_1_better = (l1 < l2)
    zs_pred = (z1 > z2)

    if tau_pair is not None:
        pred_1_better = compare_same_prompt_pair(z1, z2, a1, a2, item_rho[i1], item_rho[i2], tau_pair=tau_pair)
    else:
        pred_1_better = (a1 > a2)

    correct = (pred_1_better == gt_1_better)
    zs_correct = (zs_pred == gt_1_better)

    gap = np.abs(l2 - l1)
    hard = (gap <= 2)
    med = (gap >= 3) & (gap <= 5)
    easy = (gap >= 6)

    n_fixed = int(np.sum((~zs_correct) & correct))
    n_broken = int(np.sum(zs_correct & (~correct)))
    mcnemar_p = float(binomtest(n_fixed, n_fixed + n_broken, 0.5).pvalue) if (n_fixed + n_broken) > 0 else 1.0

    zs_margin = np.abs(z1 - z2)
    p50_margin = float(np.median(zs_margin))
    danger_003 = int(np.sum(zs_correct & (~correct) & (zs_margin >= 0.0304)))
    danger_p50 = int(np.sum(zs_correct & (~correct) & (zs_margin >= p50_margin)))

    # Global & intra-prompt SRCC on unique (image, prompt) entries in HPDv2 test CSV
    by_prompt = {}
    all_sc, all_gq = [], []
    for _, r in df_pairs.iterrows():
        for ic, lc in [("Image1", "Label1"), ("Image2", "Label2")]:
            k = (str(r[ic]), str(r["Prompt"]))
            if k not in by_prompt:
                sc = float(score_vec[idx_map[k]])
                gq = (9.0 - float(r[lc])) / 9.0
                by_prompt[k] = (sc, gq, str(r["Prompt"]))
    p_groups = {}
    for _, (sc, gq, pr) in by_prompt.items():
        all_sc.append(sc)
        all_gq.append(gq)
        p_groups.setdefault(pr, []).append((sc, gq))
    p_srccs = []
    for _, items in p_groups.items():
        if len(items) >= 4:
            ps = [x[0] for x in items]
            gs = [x[1] for x in items]
            if np.std(ps) > 1e-8 and np.std(gs) > 1e-8:
                p_srccs.append(float(spearmanr(ps, gs)[0]))

    gm = compute_metrics(all_sc, all_gq)
    summary = {
        "pair_acc": round(float(correct.mean() * 100.0), 2),
        "delta_pair_acc_vs_zs": round(float((correct.mean() - zs_correct.mean()) * 100.0), 2),
        "hard_acc": round(float(correct[hard].mean() * 100.0), 2),
        "med_acc": round(float(correct[med].mean() * 100.0), 2),
        "easy_acc": round(float(correct[easy].mean() * 100.0), 2),
        "prompt_srcc": round(float(np.mean(p_srccs)), 4),
        "global_srcc": gm["srcc"],
        "global_plcc": gm["plcc"],
        "global_mae": gm["mae"],
        "pairs_fixed_vs_zs": n_fixed,
        "pairs_broken_vs_zs": n_broken,
        "net_pair_gain_vs_zs": n_fixed - n_broken,
        "mcnemar_p_vs_zs": round(mcnemar_p, 5),
        "danger_flips_ge_tau_pair": danger_003,
        "danger_flips_ge_p50": danger_p50,
        "pct_flops_saved_vs_T15_blind": round(float(pct_flops_saved_15), 2),
        "pct_flops_saved_vs_T25_blind": round(float(pct_flops_saved_vs25), 2),
    }
    return summary, correct.astype(np.float64)


def paired_bootstrap_hpd_acc(corr_new, corr_ref, n_boot=2000, seed=42):
    rng = np.random.RandomState(seed)
    n = len(corr_new)
    obs = float((np.mean(corr_new) - np.mean(corr_ref)) * 100.0)
    diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.randint(0, n, size=n)
        diffs[b] = (np.mean(corr_new[idx]) - np.mean(corr_ref[idx])) * 100.0
    p_le = float(np.mean(diffs <= 0.0))
    p_ge = float(np.mean(diffs >= 0.0))
    return {
        "delta_acc_pct": round(obs, 3),
        "ci95": [round(float(np.percentile(diffs, 2.5)), 3), round(float(np.percentile(diffs, 97.5)), 3)],
        "p_one_sided": round(p_le, 5),
        "p_two_sided": round(float(min(1.0, 2.0 * min(p_le, p_ge))), 5),
    }


# ======================================================================================
# 5. Main Execution: Split-A Cross-Examination & 5-Fold CV -> Lock -> Unseen Audit
# ======================================================================================
def subset_npz(d, idx):
    return {k: d[k][idx] for k in d.files}


def main():
    assert verify_zero_oracle_source_code()
    print("=" * 116)
    print("AGENT 3 (ROUND 2): CHIEF SKEPTIC CROSS-EXAMINATION & UNIFIED ZERO-ORACLE BS=16 VERIFICATION")
    print("=" * 116)

    # Load all datasets with strict disjoint split seed=42
    raw_scalar = {}
    splits_A, splits_B200, splits_B600 = {}, {}, {}
    perm = np.random.RandomState(42).permutation(800)
    idx_A = perm[:200]
    idx_B200 = perm[200:400]
    idx_B600 = perm[200:800]
    assert len(set(idx_A).intersection(set(idx_B600))) == 0

    for ds_name, slug in SCALAR_DATASETS:
        npz = np.load(os.path.join(SAVE_DIR, f"{slug}_bs16_trajectories.npz"), allow_pickle=True)
        raw_scalar[ds_name] = npz
        splits_A[ds_name] = subset_npz(npz, idx_A)
        splits_B200[ds_name] = subset_npz(npz, idx_B200)
        splits_B600[ds_name] = subset_npz(npz, idx_B600)

    hpd_npz = np.load(os.path.join(SAVE_DIR, "hpdv2_full_3539_bs16_trajectories.npz"), allow_pickle=True)
    df_hpd_pairs = pd.read_csv(HPD_PAIRS_CSV)
    df_hpd_pairs.columns = df_hpd_pairs.columns.str.strip()

    # ----------------------------------------------------------------------------------
    # STAGE 1: Unlabeled Source Moment Calibration & 5-Fold Stratified OOF CV on Split A
    # ----------------------------------------------------------------------------------
    unlabeled_src = fit_unlabeled_source_stats_split_a(splits_A, tau_d=0.0058)
    print(f"[Stage 1] Unlabeled Split-A Source Stats (D_S <= 0.0058): {unlabeled_src}")

    # Cross-Examination Check 1: Physical Active Mask vs 2D D_S(x) > 0.0058 across ALL splits
    gate_consistency = {}
    for split_lbl, sdict in [("Split_A_800", splits_A), ("Split_B600_2400", splits_B600)]:
        per_ds_cons = {}
        for ds_name, _ in SCALAR_DATASETS:
            d = sdict[ds_name]
            phys = ~((d["energy_u"] <= 0.060) & (d["sim_ae_weighted"] >= 0.88))
            ds_act = (d["energy_u"] * (1.0 - d["sim_ae_weighted"])) > 0.0058
            per_ds_cons[ds_name] = {
                "n": len(phys),
                "phys_active": int(np.sum(phys)),
                "ds_gt_00058": int(np.sum(ds_act)),
                "exact_agreement_pct": round(float(np.mean(phys == ds_act) * 100.0), 2),
                "p99_D_S": round(float(np.percentile(d["energy_u"] * (1.0 - d["sim_ae_weighted"]), 99)), 5),
                "p01_D_S": round(float(np.percentile(d["energy_u"] * (1.0 - d["sim_ae_weighted"]), 1)), 5),
            }
        gate_consistency[split_lbl] = per_ds_cons

    # HPDv2 unlabeled gate & prompt-clustering check
    hpd_phys = ~((hpd_npz["energy_u"] <= 0.060) & (hpd_npz["sim_ae_weighted"] >= 0.88))
    hpd_ds_act = (hpd_npz["energy_u"] * (1.0 - hpd_npz["sim_ae_weighted"])) > 0.0058
    hpd_prompts = [str(x) for x in hpd_npz["prompt"]]
    hpd_rhos = [1.0 - len(set(hpd_prompts[s:s + 16])) / len(hpd_prompts[s:s + 16]) for s in range(0, len(hpd_prompts), 16)]
    gate_consistency["HPDv2_3539"] = {
        "n": len(hpd_phys),
        "phys_active": int(np.sum(hpd_phys)),
        "ds_gt_00058": int(np.sum(hpd_ds_act)),
        "exact_agreement_pct": round(float(np.mean(hpd_phys == hpd_ds_act) * 100.0), 2),
        "rho_cluster_mean": round(float(np.mean(hpd_rhos)), 4),
        "rho_cluster_min": round(float(np.min(hpd_rhos)), 4),
        "pct_batches_rho_gt_025": round(float(np.mean(np.array(hpd_rhos) > 0.25) * 100.0), 2),
    }

    # 5-Fold Stratified Out-Of-Fold CV strictly inside Split A (`idx_A`, 800 images):
    # Fit `(w_pr, delta_beta)` on 4 training folds (160/ds = 640 images) balancing Macro SRCC
    # and AGIQA-20K intra-generator SRCC (preventing inter-generator over-blending), evaluate OOF!
    rng_cv = np.random.RandomState(42)
    folds_A = {ds_name: rng_cv.permutation(200).reshape(5, 40) for ds_name, _ in SCALAR_DATASETS}

    grid_candidates = []
    for w_pr in [0.20, 0.22, 0.24, 0.26]:
        for delta_beta in [0.008, 0.010, 0.012]:
            grid_candidates.append({
                "tau_d": 0.0058,
                "delta_vis": 0.006,
                "delta_beta": delta_beta,
                "lam_cos": 0.30,
                "w_pr": w_pr,
                "c_cos": 0.44,
                "c_sim": 0.82,
                "rho_thresh": 0.25,
                "tau_pair": unlabeled_src["tau_pair_closed_form"],
            })

    oof_preds_A = {ds_name: np.zeros(200, dtype=np.float64) for ds_name, _ in SCALAR_DATASETS}
    selected_per_fold = []
    for f_id in range(5):
        best_tr = (-1e9, None)
        for cand_p in grid_candidates:
            tr_srccs = []
            tr_ig = 0.0
            for ds_name, _ in SCALAR_DATASETS:
                tr_idx = np.concatenate([folds_A[ds_name][j] for j in range(5) if j != f_id])
                d_tr = {k: splits_A[ds_name][k][tr_idx] for k in splits_A[ds_name]}
                out_tr = predict_unified_council_gate(d_tr, cand_p, engine="e3", budget=25, mode="ucsg_routed")
                tr_srccs.append(spearmanr(out_tr["pred"], d_tr["gt"])[0])
                if ds_name == "AGIQA-20K":
                    tr_ig = compute_a20k_intra_generator(out_tr["pred"], d_tr["gt"], d_tr["generator_model"], min_count=8)["mean_intra_srcc"]
            obj = float(np.mean(tr_srccs)) + 0.15 * tr_ig
            if obj > best_tr[0]:
                best_tr = (obj, cand_p)
        win_p = best_tr[1]
        selected_per_fold.append((win_p["w_pr"], win_p["delta_beta"]))
        for ds_name, _ in SCALAR_DATASETS:
            val_idx = folds_A[ds_name][f_id]
            out_full_a = predict_unified_council_gate(splits_A[ds_name], win_p, engine="e3", budget=25, mode="ucsg_routed")
            oof_preds_A[ds_name][val_idx] = out_full_a["pred"][val_idx]

    oof_macro_srcc = float(np.mean([spearmanr(oof_preds_A[ds], splits_A[ds]["gt"])[0] for ds, _ in SCALAR_DATASETS]))
    # Lock full-Split-A parameters using exact same objective on all 200/ds of Split A
    best_full_a = (-1e9, None)
    for cand_p in grid_candidates:
        a_srccs = []
        a_ig = 0.0
        for ds_name, _ in SCALAR_DATASETS:
            out_a = predict_unified_council_gate(splits_A[ds_name], cand_p, engine="e3", budget=25, mode="ucsg_routed")
            a_srccs.append(spearmanr(out_a["pred"], splits_A[ds_name]["gt"])[0])
            if ds_name == "AGIQA-20K":
                a_ig = compute_a20k_intra_generator(out_a["pred"], splits_A[ds_name]["gt"], splits_A[ds_name]["generator_model"], min_count=10)["mean_intra_srcc"]
        obj = float(np.mean(a_srccs)) + 0.15 * a_ig
        if obj > best_full_a[0]:
            best_full_a = (obj, cand_p)

    locked_params = best_full_a[1]
    best_oof = (oof_macro_srcc, locked_params)
    print(f"[Stage 1] Split-A 5-Fold Out-Of-Fold Macro SRCC = {oof_macro_srcc:.4f} | Fold Winners = {selected_per_fold}")
    print(f"[Stage 1] Locked Unified Hyperparameters (strictly from Split A): {locked_params}")

    # ----------------------------------------------------------------------------------
    # STAGE 2: Define Complete Method Suite (Baselines, Agent 1, Agent 2, Agent 3, Unified)
    # ----------------------------------------------------------------------------------
    # Exact Agent 2 Round 1 parameters from `agent2_fitted_gate_params.json`
    with open(os.path.join(SAVE_DIR, "agent2_fitted_gate_params.json"), "r") as f:
        a2_json = json.load(f)
    a2_r1_params = a2_json["locked_parameters"]

    def run_agent2_r1_exact(d):
        tau_d = a2_r1_params["tau_d"]
        delta_d = a2_r1_params["delta_d"]
        beta_max = a2_r1_params["beta_max"]
        c_cos = a2_r1_params["c_cos"]
        c_sim = a2_r1_params["c_sim"]
        mu_0 = a2_r1_params["mu_0"]
        mu_cos_0 = a2_r1_params["mu_cos_0"]
        gamma_cos = a2_r1_params["gamma_cos"]
        d_ep = d["energy_u"] * (1.0 - d["sim_ae_weighted"])
        g_s = np.clip((d_ep - tau_d) / delta_d, 0.0, 1.0)
        y_vis = (1.0 - g_s) * d["pred_zs"] + g_s * d["e3_active_hier_s15"]
        y_cos_cal = np.clip(mu_0 + gamma_cos * (d["e3_cos_s15"] - mu_cos_0), 0.0, 1.0)
        y_def = (3*d["S1"] + 2*d["S2"] + 3*d["y_txt_w"] + 2*d["S3"] + 2*d["y_mg4_pure"]) / 12.0
        y_prm = (4*d["S3"] + 3*d["S1"] + 2*d["y_bert_w"] + 3*y_cos_cal) / 12.0
        rho_p = 0.5*np.clip((c_cos - d["s_cos_0"])/0.30, 0, 1) + 0.5*np.clip((c_sim - d["sim_ae_weighted"])/0.08, 0, 1)
        y_t = (1.0 - rho_p)*y_def + rho_p*y_prm
        g_t = np.sqrt(np.clip(1.0 - (d["expert_std"] - 0.04)/0.12, 0.35, 1.0) * np.clip((d["sim_ae_weighted"] - 0.68)/0.16, 0.35, 1.0))
        beta = beta_max * g_s * g_t
        return (1.0 - beta)*y_vis + beta*y_t, (g_s > 0.0)

    def run_agent1_r1_dualtrust(d, budget=25):
        phys = ~((d["energy_u"] <= 0.060) & (d["sim_ae_weighted"] >= 0.88))
        d_cos = 0.50*d["e3_cos_s05"] + 0.50*d["e3_cos_s15"] - d["y_cos_0"]
        if budget == 15:
            y_dt = 0.30*d["e3_active_hier_s05"] + 0.30*d["e3_active_hier_s10"] + 0.40*d["e3_active_hier_s15"] + 0.30*d_cos
        else:
            y_dt = 0.20*d["e3_active_hier_s15"] + 0.40*d["e3_active_hier_s20"] + 0.40*d["e3_active_hier_s25"] + 0.30*d_cos
        r_t = np.where(
            phys,
            np.sqrt(np.clip((d["sim_ae_weighted"] - 0.76)/0.12, 0.25, 1.0) * np.clip(1.0 - (d["expert_std"] - 0.04)/0.08, 0.35, 1.0)),
            0.0,
        )
        beta = 0.18 * r_t
        y_pr = 0.75*d["S1"] + 0.25*d["y_mg4_pure"]
        return (1.0 - beta)*y_dt + beta*y_pr, phys

    def eval_scalar_suite(split_dict):
        methods = [
            # --- Baselines ---
            ("B0_ZeroShot", lambda d: (d["pred_zs"].astype(np.float64), np.zeros(len(d["gt"]), dtype=bool), 25)),
            ("B1a_HonestBlind_BS16_Pure_T15", lambda d: (d["e1_blind_shared_s15"].astype(np.float64), np.ones(len(d["gt"]), dtype=bool), 15)),
            ("B1a_HonestBlind_BS16_Pure_T25", lambda d: (d["e1_blind_shared_s25"].astype(np.float64), np.ones(len(d["gt"]), dtype=bool), 25)),
            ("B1b_HonestBlind_BS16_Blend_T25", lambda d: (0.78*d["e1_blind_shared_s25"] + 0.22*d["y_prior_uni"], np.ones(len(d["gt"]), dtype=bool), 25)),
            ("B2a_PriorTauStar_0.1025_Pure_T25", lambda d: (np.where(d["energy_u"] > 0.1025, d["e1_blind_shared_s25"], d["pred_zs"]), d["energy_u"] > 0.1025, 25)),
            ("B2b_PriorTauStar_0.1025_Blend_T25", lambda d: (np.where(d["energy_u"] > 0.1025, 0.78*d["e1_blind_shared_s25"] + 0.22*d["y_prior_uni"], d["pred_zs"]), d["energy_u"] > 0.1025, 25)),
            ("B2c_SplitAFitted_1D_0.0825_Static_T15", lambda d: (np.where(d["energy_u"] > 0.0825, 0.65*d["e1_blind_shared_s15"] + 0.35*d["y_prior_uni"], d["pred_zs"]), d["energy_u"] > 0.0825, 15)),

            # --- Pure Visual (`beta = 0`) Cross-Examination (`E2` vs `E3`, Single-Step vs `DiffTraj`) ---
            ("PV1_E2_Shared_SingleStep_T25", lambda d: (d["e2_active_shared_s25"].astype(np.float64), ~((d["energy_u"] <= 0.060) & (d["sim_ae_weighted"] >= 0.88)), 25)),
            ("PV2_E3_Hier_SingleStep_T25", lambda d: (d["e3_active_hier_s25"].astype(np.float64), ~((d["energy_u"] <= 0.060) & (d["sim_ae_weighted"] >= 0.88)), 25)),
            ("PV3_E2_Shared_DiffTraj_ZSAnchor_T25", lambda d: (predict_unified_council_gate(d, locked_params, engine="e2", budget=25, mode="pure_beta0")["pred"], predict_unified_council_gate(d, locked_params, engine="e2", budget=25, mode="pure_beta0")["phys_act"], 25)),
            ("PV4_UCSG_PureVis_E3_DiffTraj_T15", lambda d: (predict_unified_council_gate(d, locked_params, engine="e3", budget=15, mode="pure_beta0")["pred"], predict_unified_council_gate(d, locked_params, engine="e3", budget=15, mode="pure_beta0")["phys_act"], 15)),
            ("PV5_UCSG_PureVis_E3_DiffTraj_T20", lambda d: (predict_unified_council_gate(d, locked_params, engine="e3", budget=20, mode="pure_beta0")["pred"], predict_unified_council_gate(d, locked_params, engine="e3", budget=20, mode="pure_beta0")["phys_act"], 20)),
            ("PV6_UCSG_PureVis_E3_DiffTraj_T25", lambda d: (predict_unified_council_gate(d, locked_params, engine="e3", budget=25, mode="pure_beta0")["pred"], predict_unified_council_gate(d, locked_params, engine="e3", budget=25, mode="pure_beta0")["phys_act"], 25)),

            # --- Round 1 Individual Agent Proposals (Cross-Examination Reference) ---
            ("R1_Agent1_DualTrust_S1Calib_T25", lambda d: (*run_agent1_r1_dualtrust(d, 25), 25)),
            ("R1_Agent2_DTMER_Unaligned_T15", lambda d: (*run_agent2_r1_exact(d), 15)),

            # --- Round 2 Unified Council Strong Gate (`UCSG-BS16`) & Ablations ---
            ("Abl_UCSG_UnalignedPrior_E3_T25", lambda d: (predict_unified_council_gate(d, locked_params, engine="e3", budget=25, mode="unaligned_ablation")["pred"], predict_unified_council_gate(d, locked_params, engine="e3", budget=25, mode="unaligned_ablation")["phys_act"], 25)),
            ("Abl_UCSG_E2_Shared_Routed_T25", lambda d: (predict_unified_council_gate(d, locked_params, engine="e2", budget=25, mode="ucsg_routed")["pred"], predict_unified_council_gate(d, locked_params, engine="e2", budget=25, mode="ucsg_routed")["phys_act"], 25)),
            ("UCSG_Core_E3_AlignedUniPrior_T15", lambda d: (predict_unified_council_gate(d, locked_params, engine="e3", budget=15, mode="ucsg_core")["pred"], predict_unified_council_gate(d, locked_params, engine="e3", budget=15, mode="ucsg_core")["phys_act"], 15)),
            ("UCSG_Core_E3_AlignedUniPrior_T20", lambda d: (predict_unified_council_gate(d, locked_params, engine="e3", budget=20, mode="ucsg_core")["pred"], predict_unified_council_gate(d, locked_params, engine="e3", budget=20, mode="ucsg_core")["phys_act"], 20)),
            ("UCSG_Core_E3_AlignedUniPrior_T25", lambda d: (predict_unified_council_gate(d, locked_params, engine="e3", budget=25, mode="ucsg_core")["pred"], predict_unified_council_gate(d, locked_params, engine="e3", budget=25, mode="ucsg_core")["phys_act"], 25)),
            ("UCSG_Routed_E3_FullCouncil_T15", lambda d: (predict_unified_council_gate(d, locked_params, engine="e3", budget=15, mode="ucsg_routed")["pred"], predict_unified_council_gate(d, locked_params, engine="e3", budget=15, mode="ucsg_routed")["phys_act"], 15)),
            ("UCSG_Routed_E3_FullCouncil_T20", lambda d: (predict_unified_council_gate(d, locked_params, engine="e3", budget=20, mode="ucsg_routed")["pred"], predict_unified_council_gate(d, locked_params, engine="e3", budget=20, mode="ucsg_routed")["phys_act"], 20)),
            ("UCSG_Routed_E3_FullCouncil_T25", lambda d: (predict_unified_council_gate(d, locked_params, engine="e3", budget=25, mode="ucsg_routed")["pred"], predict_unified_council_gate(d, locked_params, engine="e3", budget=25, mode="ucsg_routed")["phys_act"], 25)),
        ]

        res = {}
        raw_preds = {}
        for m_name, m_fn in methods:
            per_ds = {}
            s_l, p_l, m_l, fl25_l = [], [], [], []
            raw_preds[m_name] = {}
            for ds_name, _ in SCALAR_DATASETS:
                d = split_dict[ds_name]
                pred, act_mask, t_step = m_fn(d)
                pred = np.asarray(pred, dtype=np.float64)
                raw_preds[m_name][ds_name] = pred
                cm = compute_metrics(pred, d["gt"], zs=d["pred_zs"])
                frac_act = float(np.mean(act_mask)) if m_name != "B0_ZeroShot" else 0.0
                pct_saved_same_T = 100.0 * (1.0 - frac_act)
                pct_saved_vs_T25 = 100.0 * (1.0 - frac_act * (t_step / 25.0))
                cm["pct_samples_skipped"] = round(pct_saved_same_T, 2)
                cm["pct_flops_saved_vs_T25_blind"] = round(pct_saved_vs_T25, 2)
                per_ds[ds_name] = cm
                s_l.append(cm["srcc"])
                p_l.append(cm["plcc"])
                m_l.append(cm["mae"])
                fl25_l.append(pct_saved_vs_T25)
            res[m_name] = {
                "macro_srcc": round(float(np.mean(s_l)), 4),
                "macro_plcc": round(float(np.mean(p_l)), 4),
                "macro_mae": round(float(np.mean(m_l)), 4),
                "macro_flops_saved_vs_T25_pct": round(float(np.mean(fl25_l)), 2),
                "per_dataset": per_ds,
            }
        return res, raw_preds

    print("\n[Stage 2] Evaluating Locked Suite on Split A (800), Split B-200 (800), and Split B-600 (2,400)...")
    res_A, _ = eval_scalar_suite(splits_A)
    res_B200, _ = eval_scalar_suite(splits_B200)
    res_B600, preds_B600 = eval_scalar_suite(splits_B600)

    for split_title, rdict in [("SPLIT A (800, Tuning)", res_A), ("HELD-OUT SPLIT B-200 (800)", res_B200), ("HELD-OUT SPLIT B-600 (2,400)", res_B600)]:
        print(f"\n--- {split_title} ---")
        for k, v in rdict.items():
            pds = v["per_dataset"]
            print(
                f"  {k:38s} | Macro SRCC={v['macro_srcc']:.4f} PLCC={v['macro_plcc']:.4f} MAE={v['macro_mae']:.4f} "
                f"| FLOPsSaved25={v['macro_flops_saved_vs_T25_pct']:5.1f}% "
                f"| [EV={pds['EvalMI-Val']['srcc']:.4f}, AG={pds['AGHI-QA']['srcc']:.4f}, A20={pds['AGIQA-20K']['srcc']:.4f}, QE={pds['Q-Eval']['srcc']:.4f}]"
            )

    # Sequential Stream Order Check on Split B-600 (`np.sort(idx_B600)` preserving natural dataset stream order)
    idx_B600_stream = np.sort(idx_B600)
    splits_B600_stream = {ds_name: subset_npz(raw_scalar[ds_name], idx_B600_stream) for ds_name, _ in SCALAR_DATASETS}
    stream_check = {}
    for m_mode in ["ucsg_core", "ucsg_routed"]:
        srccs_st = []
        rhos_st = {}
        for ds_name, _ in SCALAR_DATASETS:
            d_st = splits_B600_stream[ds_name]
            out_st = predict_unified_council_gate(d_st, locked_params, engine="e3", budget=25, mode=m_mode)
            srccs_st.append(spearmanr(out_st["pred"], d_st["gt"])[0])
            rhos_st[ds_name] = round(float(np.mean(out_st["batch_rhos"])), 4)
        stream_check[m_mode] = {
            "macro_srcc_natural_stream_B600": round(float(np.mean(srccs_st)), 4),
            "per_dataset_srcc": {SCALAR_DATASETS[i][0]: round(float(srccs_st[i]), 4) for i in range(4)},
            "mean_batch_rho_cluster": rhos_st,
        }
    print(f"\n[Stream-Order Invariance Check on Split B-600 (np.sort(idx_B600))]: {stream_check}")

    # ----------------------------------------------------------------------------------
    # STAGE 3: AGIQA-20K Held-Out Intra-Generator SRCC (`Split B-600`, all 6 Generators)
    # ----------------------------------------------------------------------------------
    d_a20_b600 = splits_B600["AGIQA-20K"]
    a20k_ig_results = {}
    ig_keys = [
        "B0_ZeroShot",
        "B1a_HonestBlind_BS16_Pure_T25",
        "B2b_PriorTauStar_0.1025_Blend_T25",
        "PV2_E3_Hier_SingleStep_T25",
        "PV6_UCSG_PureVis_E3_DiffTraj_T25",
        "R1_Agent1_DualTrust_S1Calib_T25",
        "R1_Agent2_DTMER_Unaligned_T15",
        "UCSG_Core_E3_AlignedUniPrior_T15",
        "UCSG_Core_E3_AlignedUniPrior_T25",
        "UCSG_Routed_E3_FullCouncil_T15",
        "UCSG_Routed_E3_FullCouncil_T25",
    ]
    print("\n--- AGIQA-20K HELD-OUT INTRA-GENERATOR SRCC (Split B-600, 6 Generators) ---")
    for k in ig_keys:
        ig = compute_a20k_intra_generator(preds_B600[k]["AGIQA-20K"], d_a20_b600["gt"], d_a20_b600["generator_model"])
        a20k_ig_results[k] = ig
        print(f"  {k:38s} | Global={ig['global_srcc']:.4f} | MeanIntra={ig['mean_intra_srcc']:.4f} | WeightedIntra={ig['weighted_intra_srcc']:.4f}")

    # ----------------------------------------------------------------------------------
    # STAGE 4: Full HPDv2 Pairwise Stress Test (3,539 Images, 7,725 Pairs, BS=16, T=15)
    # ----------------------------------------------------------------------------------
    print("\n--- FULL HPDv2 PAIRWISE STRESS TEST (3,539 Images, 7,725 Pairs, BS=16, T=15) ---")
    hpd_phys_skip_pct = 100.0 * (1.0 - float(np.mean(hpd_phys)))
    hpd_vs25_skip_pct = 100.0 * (1.0 - float(np.mean(hpd_phys)) * (15.0 / 25.0))

    out_hpd_pv = predict_unified_council_gate(hpd_npz, locked_params, engine="e3", budget=15, mode="pure_beta0")
    out_hpd_core = predict_unified_council_gate(hpd_npz, locked_params, engine="e3", budget=15, mode="ucsg_core")
    out_hpd_routed = predict_unified_council_gate(hpd_npz, locked_params, engine="e3", budget=15, mode="ucsg_routed")
    out_hpd_forced_cum = predict_unified_council_gate(hpd_npz, locked_params, engine="e3", budget=15, mode="ucsg_routed", forced_align="cum")
    a1_hpd_pred, _ = run_agent1_r1_dualtrust(hpd_npz, 15)
    a2_hpd_pred, a2_hpd_act = run_agent2_r1_exact(hpd_npz)
    tau_pair_cf = locked_params["tau_pair"]

    hpd_suite = [
        ("B0_ZeroShot", hpd_npz["pred_zs"].astype(np.float64), 100.0, 100.0, None, None),
        ("B1a_HonestBlind_BS16_Pure_T15", hpd_npz["e1_blind_shared_s15"].astype(np.float64), 0.0, 40.0, None, None),
        ("B1b_HonestBlind_BS16_Blend_T15", 0.78*hpd_npz["e1_blind_shared_s15"] + 0.22*hpd_npz["y_prior_uni"], 0.0, 40.0, None, None),
        ("B2b_PriorTauStar_0.1025_Blend_T15", np.where(hpd_npz["energy_u"] > 0.1025, 0.78*hpd_npz["e1_blind_shared_s15"] + 0.22*hpd_npz["y_prior_uni"], hpd_npz["pred_zs"]), 100.0*(1.0-float(np.mean(hpd_npz["energy_u"] > 0.1025))), 100.0*(1.0-float(np.mean(hpd_npz["energy_u"] > 0.1025))*(15.0/25.0)), None, None),
        ("B2c_SplitAFitted_1D_0.0825_Static_T15", np.where(hpd_npz["energy_u"] > 0.0825, 0.65*hpd_npz["e1_blind_shared_s15"] + 0.35*hpd_npz["y_prior_uni"], hpd_npz["pred_zs"]), 100.0*(1.0-float(np.mean(hpd_npz["energy_u"] > 0.0825))), 100.0*(1.0-float(np.mean(hpd_npz["energy_u"] > 0.0825))*(15.0/25.0)), None, None),
        ("PV2_E3_Hier_SingleStep_T15", hpd_npz["e3_active_hier_s15"].astype(np.float64), hpd_phys_skip_pct, hpd_vs25_skip_pct, None, None),
        ("PV4_UCSG_PureVis_E3_DiffTraj_T15", out_hpd_pv["pred"], hpd_phys_skip_pct, hpd_vs25_skip_pct, out_hpd_pv["batch_rhos"], tau_pair_cf),
        ("R1_Agent1_DualTrust_S1Calib_T15", a1_hpd_pred, hpd_phys_skip_pct, hpd_vs25_skip_pct, None, None),
        ("R1_Agent2_DTMER_Unaligned_T15", a2_hpd_pred, 100.0*(1.0-float(np.mean(a2_hpd_act))), 100.0*(1.0-float(np.mean(a2_hpd_act))*(15.0/25.0)), None, None),
        ("Abl_UCSG_Routed_ForcedCumOnline_NoMargin", out_hpd_forced_cum["pred"], hpd_phys_skip_pct, hpd_vs25_skip_pct, None, None),
        ("UCSG_Core_ScalarOnly_NoPairMargin_T15", out_hpd_core["pred"], hpd_phys_skip_pct, hpd_vs25_skip_pct, None, None),
        ("UCSG_Core_FullPromptAware_T15", out_hpd_core["pred"], hpd_phys_skip_pct, hpd_vs25_skip_pct, out_hpd_core["batch_rhos"], tau_pair_cf),
        ("UCSG_Routed_ScalarOnly_NoPairMargin_T15", out_hpd_routed["pred"], hpd_phys_skip_pct, hpd_vs25_skip_pct, None, None),
        ("UCSG_Routed_FullCouncil_T15", out_hpd_routed["pred"], hpd_phys_skip_pct, hpd_vs25_skip_pct, out_hpd_routed["batch_rhos"], tau_pair_cf),
    ]

    hpd_results = {}
    hpd_corr_vecs = {}
    for name, sc_vec, sk15, sk25, b_rhos, t_pair in hpd_suite:
        summ, c_vec = evaluate_hpdv2_complete(df_hpd_pairs, hpd_npz, sc_vec, sk15, sk25, batch_rhos=b_rhos, tau_pair=t_pair)
        hpd_results[name] = summ
        hpd_corr_vecs[name] = c_vec
        print(
            f"  {name:42s} | Acc={summ['pair_acc']:6.2f}% ({summ['delta_pair_acc_vs_zs']:+5.2f}%) "
            f"| Hard={summ['hard_acc']:5.2f}% Easy={summ['easy_acc']:5.2f}% | PrmSRCC={summ['prompt_srcc']:.4f} "
            f"| Net={summ['net_pair_gain_vs_zs']:+3d} | Danger={summ['danger_flips_ge_tau_pair']:2d} | Saved25={summ['pct_flops_saved_vs_T25_blind']:5.1f}%"
        )

    # ----------------------------------------------------------------------------------
    # STAGE 5: 2,000-Iteration Paired Bootstrap Verification (`Split B-600` & `HPDv2`)
    # ----------------------------------------------------------------------------------
    print("\n[Stage 5] Running 2,000-Resample Stratified Paired Bootstrap Significance Tests...")
    gts_B600 = {ds_name: splits_B600[ds_name]["gt"] for ds_name, _ in SCALAR_DATASETS}

    boot_B600 = {
        "PureVis_PV6_E3_DiffTraj_T25": {
            "vs_B0_ZeroShot": paired_bootstrap_scalar(preds_B600["PV6_UCSG_PureVis_E3_DiffTraj_T25"], preds_B600["B0_ZeroShot"], gts_B600),
            "vs_B1a_HonestBlind_Pure_T25": paired_bootstrap_scalar(preds_B600["PV6_UCSG_PureVis_E3_DiffTraj_T25"], preds_B600["B1a_HonestBlind_BS16_Pure_T25"], gts_B600),
            "vs_B2a_PriorTauStar_Pure_T25": paired_bootstrap_scalar(preds_B600["PV6_UCSG_PureVis_E3_DiffTraj_T25"], preds_B2a := preds_B600["B2a_PriorTauStar_0.1025_Pure_T25"], gts_B600),
            "vs_PV1_E2_Shared_SingleStep_T25": paired_bootstrap_scalar(preds_B600["PV6_UCSG_PureVis_E3_DiffTraj_T25"], preds_B600["PV1_E2_Shared_SingleStep_T25"], gts_B600),
            "vs_PV2_E3_Hier_SingleStep_T25": paired_bootstrap_scalar(preds_B600["PV6_UCSG_PureVis_E3_DiffTraj_T25"], preds_B600["PV2_E3_Hier_SingleStep_T25"], gts_B600),
            "vs_PV3_E2_Shared_DiffTraj_T25": paired_bootstrap_scalar(preds_B600["PV6_UCSG_PureVis_E3_DiffTraj_T25"], preds_B600["PV3_E2_Shared_DiffTraj_ZSAnchor_T25"], gts_B600),
        },
        "UCSG_Core_E3_T25": {
            "vs_B0_ZeroShot": paired_bootstrap_scalar(preds_B600["UCSG_Core_E3_AlignedUniPrior_T25"], preds_B600["B0_ZeroShot"], gts_B600),
            "vs_B1a_HonestBlind_Pure_T25": paired_bootstrap_scalar(preds_B600["UCSG_Core_E3_AlignedUniPrior_T25"], preds_B600["B1a_HonestBlind_BS16_Pure_T25"], gts_B600),
            "vs_B1b_HonestBlind_Blend_T25": paired_bootstrap_scalar(preds_B600["UCSG_Core_E3_AlignedUniPrior_T25"], preds_B600["B1b_HonestBlind_BS16_Blend_T25"], gts_B600),
            "vs_B2b_PriorTauStar_Blend_T25": paired_bootstrap_scalar(preds_B600["UCSG_Core_E3_AlignedUniPrior_T25"], preds_B600["B2b_PriorTauStar_0.1025_Blend_T25"], gts_B600),
            "vs_Abl_UnalignedPrior_T25": paired_bootstrap_scalar(preds_B600["UCSG_Core_E3_AlignedUniPrior_T25"], preds_B600["Abl_UCSG_UnalignedPrior_E3_T25"], gts_B600),
            "vs_R1_Agent1_DualTrust_T25": paired_bootstrap_scalar(preds_B600["UCSG_Core_E3_AlignedUniPrior_T25"], preds_B600["R1_Agent1_DualTrust_S1Calib_T25"], gts_B600),
            "vs_R1_Agent2_DTMER_T15": paired_bootstrap_scalar(preds_B600["UCSG_Core_E3_AlignedUniPrior_T25"], preds_B600["R1_Agent2_DTMER_Unaligned_T15"], gts_B600),
        },
        "UCSG_Routed_FullCouncil_E3_T25": {
            "vs_B0_ZeroShot": paired_bootstrap_scalar(preds_B600["UCSG_Routed_E3_FullCouncil_T25"], preds_B600["B0_ZeroShot"], gts_B600),
            "vs_B1a_HonestBlind_Pure_T25": paired_bootstrap_scalar(preds_B600["UCSG_Routed_E3_FullCouncil_T25"], preds_B600["B1a_HonestBlind_BS16_Pure_T25"], gts_B600),
            "vs_B1b_HonestBlind_Blend_T25": paired_bootstrap_scalar(preds_B600["UCSG_Routed_E3_FullCouncil_T25"], preds_B600["B1b_HonestBlind_BS16_Blend_T25"], gts_B600),
            "vs_B2b_PriorTauStar_Blend_T25": paired_bootstrap_scalar(preds_B600["UCSG_Routed_E3_FullCouncil_T25"], preds_B600["B2b_PriorTauStar_0.1025_Blend_T25"], gts_B600),
            "vs_Abl_UnalignedPrior_T25": paired_bootstrap_scalar(preds_B600["UCSG_Routed_E3_FullCouncil_T25"], preds_B600["Abl_UCSG_UnalignedPrior_E3_T25"], gts_B600),
            "vs_Abl_E2_Shared_Routed_T25": paired_bootstrap_scalar(preds_B600["UCSG_Routed_E3_FullCouncil_T25"], preds_B600["Abl_UCSG_E2_Shared_Routed_T25"], gts_B600),
            "vs_R1_Agent1_DualTrust_T25": paired_bootstrap_scalar(preds_B600["UCSG_Routed_E3_FullCouncil_T25"], preds_B600["R1_Agent1_DualTrust_S1Calib_T25"], gts_B600),
            "vs_R1_Agent2_DTMER_T15": paired_bootstrap_scalar(preds_B600["UCSG_Routed_E3_FullCouncil_T25"], preds_B600["R1_Agent2_DTMER_Unaligned_T15"], gts_B600),
            "vs_UCSG_Core_E3_T25": paired_bootstrap_scalar(preds_B600["UCSG_Routed_E3_FullCouncil_T25"], preds_B600["UCSG_Core_E3_AlignedUniPrior_T25"], gts_B600),
        },
        "UCSG_Routed_FullCouncil_E3_T15": {
            "vs_B0_ZeroShot": paired_bootstrap_scalar(preds_B600["UCSG_Routed_E3_FullCouncil_T15"], preds_B600["B0_ZeroShot"], gts_B600),
            "vs_B1a_HonestBlind_Pure_T15": paired_bootstrap_scalar(preds_B600["UCSG_Routed_E3_FullCouncil_T15"], preds_B600["B1a_HonestBlind_BS16_Pure_T15"], gts_B600),
            "vs_B2c_SplitA_1D_0.0825_Static_T15": paired_bootstrap_scalar(preds_B600["UCSG_Routed_E3_FullCouncil_T15"], preds_B600["B2c_SplitAFitted_1D_0.0825_Static_T15"], gts_B600),
            "vs_R1_Agent2_DTMER_T15": paired_bootstrap_scalar(preds_B600["UCSG_Routed_E3_FullCouncil_T15"], preds_B600["R1_Agent2_DTMER_Unaligned_T15"], gts_B600),
        },
    }

    boot_HPD = {
        "UCSG_Routed_FullCouncil_T15": {
            "vs_B0_ZeroShot": paired_bootstrap_hpd_acc(hpd_corr_vecs["UCSG_Routed_FullCouncil_T15"], hpd_corr_vecs["B0_ZeroShot"]),
            "vs_B1a_HonestBlind_Pure_T15": paired_bootstrap_hpd_acc(hpd_corr_vecs["UCSG_Routed_FullCouncil_T15"], hpd_corr_vecs["B1a_HonestBlind_BS16_Pure_T15"]),
            "vs_B1b_HonestBlind_Blend_T15": paired_bootstrap_hpd_acc(hpd_corr_vecs["UCSG_Routed_FullCouncil_T15"], hpd_corr_vecs["B1b_HonestBlind_BS16_Blend_T15"]),
            "vs_B2b_PriorTauStar_0.1025_Blend_T15": paired_bootstrap_hpd_acc(hpd_corr_vecs["UCSG_Routed_FullCouncil_T15"], hpd_corr_vecs["B2b_PriorTauStar_0.1025_Blend_T15"]),
            "vs_B2c_SplitA_1D_0.0825_Static_T15": paired_bootstrap_hpd_acc(hpd_corr_vecs["UCSG_Routed_FullCouncil_T15"], hpd_corr_vecs["B2c_SplitAFitted_1D_0.0825_Static_T15"]),
            "vs_Abl_ForcedCumOnline_NoMargin": paired_bootstrap_hpd_acc(hpd_corr_vecs["UCSG_Routed_FullCouncil_T15"], hpd_corr_vecs["Abl_UCSG_Routed_ForcedCumOnline_NoMargin"]),
        },
        "UCSG_Core_FullPromptAware_T15": {
            "vs_B0_ZeroShot": paired_bootstrap_hpd_acc(hpd_corr_vecs["UCSG_Core_FullPromptAware_T15"], hpd_corr_vecs["B0_ZeroShot"]),
            "vs_B1b_HonestBlind_Blend_T15": paired_bootstrap_hpd_acc(hpd_corr_vecs["UCSG_Core_FullPromptAware_T15"], hpd_corr_vecs["B1b_HonestBlind_BS16_Blend_T15"]),
            "vs_B2c_SplitA_1D_0.0825_Static_T15": paired_bootstrap_hpd_acc(hpd_corr_vecs["UCSG_Core_FullPromptAware_T15"], hpd_corr_vecs["B2c_SplitAFitted_1D_0.0825_Static_T15"]),
        },
    }

    for model_key, cmp_dict in boot_B600.items():
        print(f"\n  [Bootstrap B-600: {model_key}]")
        for ref_key, bstat in cmp_dict.items():
            print(
                f"    {ref_key:34s} | dSRCC={bstat['delta_macro_srcc']:+.4f} CI={bstat['macro_srcc_ci95']} p2s={bstat['macro_srcc_p_two_sided']:.5f} "
                f"| dPLCC={bstat['delta_macro_plcc']:+.4f} | dMAE={bstat['delta_macro_mae']:+.4f}"
            )

    for model_key, cmp_dict in boot_HPD.items():
        print(f"\n  [Bootstrap HPDv2: {model_key}]")
        for ref_key, bstat in cmp_dict.items():
            print(f"    {ref_key:36s} | dAcc={bstat['delta_acc_pct']:+.3f}% CI={bstat['ci95']} p2s={bstat['p_two_sided']:.5f}")

    master_out = {
        "protocol": {
            "batch_size": BATCH_SIZE,
            "zero_ds_name_branching_verified_by_ast": True,
            "split_seed": 42,
            "n_split_A_per_ds": 200,
            "n_split_B200_per_ds": 200,
            "n_split_B600_per_ds": 600,
            "n_hpd_unique_images": int(len(hpd_npz["gt"])),
            "n_hpd_pairs": int(len(df_hpd_pairs)),
            "bootstrap_resamples": 2000,
            "unlabeled_split_A_source_stats": unlabeled_src,
            "locked_split_A_oof_cv_params": locked_params,
            "split_A_5fold_oof_macro_srcc": round(float(best_oof[0]), 4),
        },
        "gate_physical_consistency_and_separation": gate_consistency,
        "split_A_800": res_A,
        "heldout_B200_800": res_B200,
        "heldout_B600_2400": res_B600,
        "heldout_B600_natural_stream_order_check": stream_check,
        "agiqa20k_intra_generator_B600": a20k_ig_results,
        "hpdv2_7725_pairs": hpd_results,
        "paired_bootstrap_B600_2000": boot_B600,
        "paired_bootstrap_HPDv2_2000": boot_HPD,
    }

    with open(OUT_JSON, "w") as f:
        json.dump(master_out, f, indent=2)
    print(f"\nSaved complete Round 2 audit JSON -> {OUT_JSON}")


if __name__ == "__main__":
    main()
