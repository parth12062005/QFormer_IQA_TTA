#!/usr/bin/env python3
"""
Agent 3: Scale-Alignment, Statistical Skeptic & Generalization Verifier
=======================================================================
3-Agent Strong Gate Council — Round 1 Audit & Out-of-Sample Stress-Test Harness

Enforces Strict Zero-Leakage Protocol:
  1. ZERO `ds_name` conditional branching anywhere in gating, alignment, or fusion.
  2. Strict Disjoint Split Protocol (`np.random.RandomState(42).permutation(800)`):
       - Split A (`perm[:200]`, 800 images): Tuning & distribution mismatch calibration ONLY.
       - Split B-200 (`perm[200:400]`, 800 images): Held-out direct comparison vs tau* = 0.1025.
       - Split B-600 (`perm[200:800]`, 2,400 images): Full unseen held-out benchmark (A ∩ B = ∅).
       - HPDv2 (`3,539` unique images, `7,725` human preference pairs): Completely unseen benchmark.
  3. Strict `batch_size = 16` causal chunking for all location-scale alignment operators:
       - Unaligned
       - Episodic Batch-16 Mean/Std
       - Episodic Batch-16 Robust Median/IQR
       - Causal EMA (BS=16)
       - Causal Window-64 Robust (4x BS=16)
       - Local-Mean + Causal-Scale (BS=16)
       - Causal Cumulative Online Moments (BS=16, preserving inter-batch teacher variance!)
  4. 2,000-iteration Paired Bootstrap CIs & p-values on Held-Out `idx_B600` and `HPDv2`.
"""

import os
import sys
import json
import time
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr, rankdata

sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/scratch")
from eval_hpd_benchmark import HPD_CSV, evaluate_pairs

RESULTS_DIR = "/home/ovais/QFormer_IQA_TTA/scratch/strong_gate_bs16_results"
OUT_JSON = os.path.join(RESULTS_DIR, "agent3_round1_metrics.json")

BATCH_SIZE = 16
N_BOOT = 2000
BOOT_SEED = 20261107

SCALAR_DATASETS = [
    ("EvalMI-Val", "evalmi_val_800_bs16_trajectories.npz"),
    ("AGHI-QA", "aghi_qa_800_bs16_trajectories.npz"),
    ("AGIQA-20K", "agiqa_20k_800_bs16_trajectories.npz"),
    ("Q-Eval", "qeval_800_bs16_trajectories.npz"),
]
HPD_NPZ = "hpdv2_full_3539_bs16_trajectories.npz"

# Locked hyperparameters calibrated STRICTLY on Split A (idx_A, N=200/ds)
LOCKED_GATE_CFG = {
    "tau_dead": 0.060,
    "sim_dead": 0.880,
    "tau_sat": 0.095,
    "sim_floor": 0.720,
    "sim_span": 0.160,
    "std_floor": 0.035,
    "std_span": 0.085,
    # Scale-equivalent teacher weights derived from Split-A mean scale ratio kappa_A = 0.520
    "w_pr": 0.200,
    "w_cos": 0.040,
    "r_mod_base": 0.75,
    "r_mod_gain": 0.40,
    "consensus_agree": 1.06,
    "consensus_disagree": 0.94,
    "window_size": 64,       # 4 consecutive BS=16 batches
    "ema_eta": 0.30,
    "shrink_n0": 8.0,        # Bayesian batch-0 shrinkage for causal cumulative scale ratio
    "ratio_min": 0.35,
    "ratio_max": 2.50,
    "pairwise_margin_tau_med": 0.072,   # Unlabeled median |zs_1 - zs_2| for intra-prompt danger audit
    "pairwise_margin_tau_high": 0.090,  # ~1.0 * mean(std(pred_zs)) on Split A (0.0937)
}


def compute_metrics(pred, gt):
    pred = np.asarray(pred, dtype=np.float64)
    gt = np.asarray(gt, dtype=np.float64)
    if len(pred) < 3 or np.std(pred) < 1e-10 or np.std(gt) < 1e-10:
        return 0.0, 0.0, float(np.mean(np.abs(pred - gt)))
    sr, _ = spearmanr(pred, gt)
    pl, _ = pearsonr(pred, gt)
    mae = float(np.mean(np.abs(pred - gt)))
    return float(sr), float(pl), mae


def fast_srcc_plcc(pred, gt):
    """Fast Spearman & Pearson for 2,000-iteration paired bootstrap."""
    n = len(pred)
    if n < 3:
        return 0.0, 0.0
    pc = pred - pred.mean()
    gc = gt - gt.mean()
    denom = np.sqrt(np.sum(pc * pc) * np.sum(gc * gc))
    plcc = float(np.sum(pc * gc) / denom) if denom > 1e-12 else 0.0

    r_p = rankdata(pred)
    r_g = rankdata(gt)
    rpc = r_p - r_p.mean()
    rgc = r_g - r_g.mean()
    r_den = np.sqrt(np.sum(rpc * rpc) * np.sum(rgc * rgc))
    srcc = float(np.sum(rpc * rgc) / r_den) if r_den > 1e-12 else 0.0
    return srcc, plcc


def causal_scale_align_bs16(
    y_sig,
    y_ref,
    mode="causal_cum_online_bs16",
    bs=BATCH_SIZE,
    cfg=LOCKED_GATE_CFG,
):
    """
    Strictly causal `batch_size = 16` location-scale alignment of an auxiliary teacher signal
    `y_sig` onto the visual Q-Former manifold `y_ref`, with ZERO future batch lookahead and
    ZERO `ds_name` knowledge.

    Modes:
      - 'unaligned'              : Raw uncalibrated teacher signal `y_sig`
      - 'batch16_mean_std'       : Episodic per-BS=16-chunk mean & std alignment (0 cross-batch state)
      - 'batch16_robust_iqr'     : Episodic per-BS=16-chunk median & IQR/1.349 alignment
      - 'causal_ema_bs16'        : Causal EMA across BS=16 chunks (robust hybrid moments)
      - 'causal_win64_robust'    : Causal 4-batch (<=64 sample) sliding window robust alignment
      - 'local_mu_causal_scale'  : Damped local BS=16 location + Causal 4-batch robust scale ratio
      - 'causal_cum_online_bs16' : Causal cumulative online mean/std updated every BS=16 chunk
                                   (Theorem 2: preserves 100% of inter-batch teacher variance
                                   Delta z_bar_b while converging O(1/sqrt(N_t)) to exact domain scale!)
    """
    y_sig = np.asarray(y_sig, dtype=np.float64)
    y_ref = np.asarray(y_ref, dtype=np.float64)
    n = len(y_sig)
    if mode == "unaligned":
        return y_sig.copy()

    out = np.zeros(n, dtype=np.float64)
    r_min, r_max = cfg["ratio_min"], cfg["ratio_max"]
    win = cfg["window_size"]
    eta = cfg["ema_eta"]
    n0 = cfg["shrink_n0"]

    buf_r, buf_s = [], []
    ema_mu_r = ema_sc_r = ema_mu_s = ema_sc_s = None
    sum_r = sum_r2 = sum_s = sum_s2 = 0.0
    cum_cnt = 0

    def robust_loc_scale(arr):
        loc = 0.5 * np.mean(arr) + 0.5 * np.median(arr)
        iqr_std = (np.percentile(arr, 75) - np.percentile(arr, 25)) / 1.349
        sd = np.std(arr)
        sc = 0.5 * sd + 0.5 * (iqr_std if iqr_std > 1e-4 else sd) + 1e-6
        return loc, sc

    for start in range(0, n, bs):
        end = min(start + bs, n)
        r_b = y_ref[start:end]
        s_b = y_sig[start:end]
        b_len = end - start

        buf_r.extend(r_b.tolist())
        buf_s.extend(s_b.tolist())

        if mode == "batch16_mean_std":
            if b_len >= 4:
                mu_r, sc_r = np.mean(r_b), np.std(r_b) + 1e-6
                mu_s, sc_s = np.mean(s_b), np.std(s_b) + 1e-6
                ratio = np.clip(sc_r / sc_s, r_min, r_max)
                out[start:end] = mu_r + (s_b - mu_s) * ratio
            else:
                out[start:end] = r_b + (s_b - np.mean(s_b))

        elif mode == "batch16_robust_iqr":
            if b_len >= 4:
                mu_r = np.median(r_b)
                iqr_r = (np.percentile(r_b, 75) - np.percentile(r_b, 25)) / 1.349
                sc_r = (iqr_r if iqr_r > 1e-4 else np.std(r_b)) + 1e-6
                mu_s = np.median(s_b)
                iqr_s = (np.percentile(s_b, 75) - np.percentile(s_b, 25)) / 1.349
                sc_s = (iqr_s if iqr_s > 1e-4 else np.std(s_b)) + 1e-6
                ratio = np.clip(sc_r / sc_s, r_min, r_max)
                out[start:end] = mu_r + (s_b - mu_s) * ratio
            else:
                out[start:end] = r_b

        elif mode == "causal_ema_bs16":
            if b_len >= 4:
                b_mu_r, b_sc_r = robust_loc_scale(r_b)
                b_mu_s, b_sc_s = robust_loc_scale(s_b)
                if ema_mu_r is None:
                    ema_mu_r, ema_sc_r = b_mu_r, b_sc_r
                    ema_mu_s, ema_sc_s = b_mu_s, b_sc_s
                else:
                    ema_mu_r = (1.0 - eta) * ema_mu_r + eta * b_mu_r
                    ema_sc_r = (1.0 - eta) * ema_sc_r + eta * b_sc_r
                    ema_mu_s = (1.0 - eta) * ema_mu_s + eta * b_mu_s
                    ema_sc_s = (1.0 - eta) * ema_sc_s + eta * b_sc_s
            if ema_mu_r is not None:
                ratio = np.clip(ema_sc_r / (ema_sc_s + 1e-6), r_min, r_max)
                loc_r = 0.5 * ema_mu_r + 0.5 * (np.mean(r_b) if b_len >= 4 else ema_mu_r)
                loc_s = 0.5 * ema_mu_s + 0.5 * (np.mean(s_b) if b_len >= 4 else ema_mu_s)
                out[start:end] = loc_r + (s_b - loc_s) * ratio
            else:
                out[start:end] = r_b

        elif mode == "causal_win64_robust":
            w_r = np.asarray(buf_r[-win:], dtype=np.float64)
            w_s = np.asarray(buf_s[-win:], dtype=np.float64)
            if len(w_r) >= 4:
                mu_r, sc_r = robust_loc_scale(w_r)
                mu_s, sc_s = robust_loc_scale(w_s)
                ratio = np.clip(sc_r / sc_s, r_min, r_max)
                out[start:end] = mu_r + (s_b - mu_s) * ratio
            else:
                out[start:end] = r_b

        elif mode == "local_mu_causal_scale":
            w_r = np.asarray(buf_r[-win:], dtype=np.float64)
            w_s = np.asarray(buf_s[-win:], dtype=np.float64)
            if len(w_r) >= 4:
                w_mu_r, sc_r = robust_loc_scale(w_r)
                w_mu_s, sc_s = robust_loc_scale(w_s)
                ratio = np.clip(sc_r / sc_s, r_min, r_max)
                if b_len >= 8:
                    mu_r = 0.50 * np.mean(r_b) + 0.50 * w_mu_r
                    mu_s = 0.50 * np.mean(s_b) + 0.50 * w_mu_s
                else:
                    mu_r, mu_s = w_mu_r, w_mu_s
                out[start:end] = mu_r + (s_b - mu_s) * ratio
            else:
                out[start:end] = r_b

        elif mode == "causal_cum_online_bs16":
            sum_r += float(np.sum(r_b))
            sum_r2 += float(np.sum(r_b * r_b))
            sum_s += float(np.sum(s_b))
            sum_s2 += float(np.sum(s_b * s_b))
            cum_cnt += b_len
            mu_r = sum_r / cum_cnt
            mu_s = sum_s / cum_cnt
            sd_r = np.sqrt(max(sum_r2 / cum_cnt - mu_r * mu_r, 1e-8))
            sd_s = np.sqrt(max(sum_s2 / cum_cnt - mu_s * mu_s, 1e-8))
            raw_ratio = np.clip(sd_r / (sd_s + 1e-6), r_min, r_max)
            w_sh = cum_cnt / (cum_cnt + n0)
            ratio = (1.0 - w_sh) * 1.0 + w_sh * raw_ratio
            out[start:end] = mu_r + (s_b - mu_s) * ratio

        else:
            raise ValueError(f"Unknown alignment mode: {mode}")

    return out


def apply_universal_dual_trust_gate(
    d_sub,
    step=15,
    engine="e3_active_hier",
    cos_prefix="e3_cos",
    align_mode="causal_cum_online_bs16",
    cfg=LOCKED_GATE_CFG,
):
    """
    Universal Zero-Oracle Scale-Aligned Dead-Zone Dual-Trust Gated TTA.
    Takes ONLY unlabeled Step-0 and trajectory tensors (ZERO `ds_name` usage!).
    """
    zs = d_sub["pred_zs"].astype(np.float64)
    tta = d_sub[f"{engine}_s{step:02d}"].astype(np.float64)
    cos0 = d_sub["y_cos_0"].astype(np.float64)
    cos_tta = d_sub[f"{cos_prefix}_s{step:02d}"].astype(np.float64)
    pr_raw = d_sub["y_prior_uni"].astype(np.float64)

    e_u = d_sub["energy_u"].astype(np.float64)
    sim_ae = d_sub["sim_ae_weighted"].astype(np.float64)
    exp_std = d_sub["expert_std"].astype(np.float64)

    # 1. Dead-Zone Physical Skip Mask (0 backward FLOPs, exact zero-shot retention)
    dead = (e_u <= cfg["tau_dead"]) & (sim_ae >= cfg["sim_dead"])

    # 2. C^0 Continuous Student Uncertainty Ramp u_S in [0, 1]
    u_s = np.clip((e_u - cfg["tau_dead"]) / (cfg["tau_sat"] - cfg["tau_dead"]), 0.0, 1.0)
    u_s = np.where(dead, 0.0, u_s)
    u_s = np.where(
        (~dead) & (e_u <= cfg["tau_dead"]),
        np.clip((cfg["sim_dead"] - sim_ae) / 0.10, 0.0, 0.50),
        u_s,
    )

    # 3. Lipschitz-Continuous Visual & Hadamard Cosine Trajectory across Gate Boundary
    y_vis = zs + u_s * (tta - zs)
    y_cos_live = cos0 + u_s * (cos_tta - cos0)

    # 4. Centered Teacher Reliability Modulator r_mod in [0.75, 1.15] (never starves OOD shifts!)
    g_sim = np.clip((sim_ae - cfg["sim_floor"]) / cfg["sim_span"], 0.0, 1.0)
    g_agr = np.clip(1.0 - (exp_std - cfg["std_floor"]) / cfg["std_span"], 0.0, 1.0)
    r_mod = cfg["r_mod_base"] + cfg["r_mod_gain"] * np.sqrt(g_sim * g_agr)

    # 5. Strictly Causal BS=16 Scale-Alignment BEFORE Gated Residual Injection
    pr_aligned = causal_scale_align_bs16(pr_raw, y_vis, mode=align_mode, bs=BATCH_SIZE, cfg=cfg)
    cos_aligned = causal_scale_align_bs16(y_cos_live, y_vis, mode=align_mode, bs=BATCH_SIZE, cfg=cfg)

    # 6. Cross-Modal Teacher Sign Consensus Modulator
    agree = ((pr_aligned - y_vis) * (cos_aligned - y_vis)) > 0.0
    c_mod = np.where(agree, cfg["consensus_agree"], cfg["consensus_disagree"])

    beta_pr = cfg["w_pr"] * u_s * r_mod * c_mod
    beta_cos = cfg["w_cos"] * u_s * c_mod

    y_final = y_vis + beta_pr * (pr_aligned - y_vis) + beta_cos * (cos_aligned - y_vis)
    pct_saved = float(np.mean(dead) * 100.0)
    return y_final, {
        "pct_saved": round(pct_saved, 2),
        "mean_u_s": round(float(np.mean(u_s)), 4),
        "mean_r_mod": round(float(np.mean(r_mod)), 4),
        "mean_beta_pr": round(float(np.mean(beta_pr)), 4),
        "mean_beta_cos": round(float(np.mean(beta_cos)), 4),
    }


def slice_npz_dict(d_full, idxs):
    return {k: d_full[k][idxs] for k in d_full.files}


def audit_split_a_mismatch_and_cliff(raw_datasets, idx_A):
    """Task 1: Quantify Split-A distribution mismatch & Affine Ranking Cliff inversions."""
    mismatch_report = {}
    cliff_report = {}

    for ds_name, _ in SCALAR_DATASETS:
        d = slice_npz_dict(raw_datasets[ds_name], idx_A)
        gt = d["gt"].astype(np.float64)
        vis = d["e3_active_hier_s25"].astype(np.float64)
        zs = d["pred_zs"].astype(np.float64)
        mu_vis, sd_vis = float(np.mean(vis)), float(np.std(vis))

        sig_rows = {}
        for sig_key in [
            "pred_zs",
            "e2_active_shared_s25",
            "e3_active_hier_s15",
            "e3_active_hier_s25",
            "y_prior_uni",
            "S1",
            "y_mg4_pure",
            "y_cos_0",
            "e3_cos_s25",
        ]:
            arr = d[sig_key].astype(np.float64)
            mu_s, sd_s = float(np.mean(arr)), float(np.std(arr))
            iqr_s = float(np.percentile(arr, 75) - np.percentile(arr, 25))
            sr, pl, mae_gt = compute_metrics(arr, gt)
            sig_rows[sig_key] = {
                "mean": round(mu_s, 4),
                "std": round(sd_s, 4),
                "iqr": round(iqr_s, 4),
                "delta_mu_vs_vis": round(mu_s - mu_vis, 4),
                "scale_ratio_vs_vis": round(sd_s / (sd_vis + 1e-12), 4),
                "mae_vs_zs": round(float(np.mean(np.abs(arr - zs))), 4),
                "mae_vs_gt": round(mae_gt, 4),
                "srcc": round(sr, 4),
                "plcc": round(pl, 4),
            }
        mismatch_report[ds_name] = sig_rows

        # Exact Empirical Verification of the Affine Ranking Cliff Identity on Split A:
        z_vis = (vis - mu_vis) / (sd_vis + 1e-12)
        e_u = d["energy_u"].astype(np.float64)
        beta_var = 0.28 * np.clip(
            (e_u - np.percentile(e_u, 20)) / (np.percentile(e_u, 80) - np.percentile(e_u, 20) + 1e-6),
            0.0,
            1.0,
        )

        pr_mu, pr_sd = np.mean(d["y_prior_uni"]), np.std(d["y_prior_uni"])
        cos_mu, cos_sd = np.mean(d["e3_cos_s25"]), np.std(d["e3_cos_s25"])

        # Synthetic priors with IDENTICAL standardized ranks z_vis (SRCC = 1.0000 w/ y_vis!)
        syn_pr_uncal = pr_mu + pr_sd * z_vis
        syn_cos_uncal = cos_mu + cos_sd * z_vis

        y_mix_pr_uncal = (1.0 - beta_var) * vis + beta_var * syn_pr_uncal
        y_mix_cos_uncal = (1.0 - beta_var) * vis + beta_var * syn_cos_uncal

        syn_pr_al = causal_scale_align_bs16(syn_pr_uncal, vis, mode="causal_cum_online_bs16")
        syn_cos_al = causal_scale_align_bs16(syn_cos_uncal, vis, mode="causal_cum_online_bs16")
        y_mix_pr_al = (1.0 - beta_var) * vis + beta_var * syn_pr_al
        y_mix_cos_al = (1.0 - beta_var) * vis + beta_var * syn_cos_al

        iu = np.triu_indices(len(vis), k=1)
        dv = vis[iu[0]] - vis[iu[1]]
        valid_p = np.abs(dv) > 1e-7
        n_pairs = int(np.sum(valid_p))

        inv_pr_uncal = int(np.sum(((y_mix_pr_uncal[iu[0]] - y_mix_pr_uncal[iu[1]])[valid_p] * dv[valid_p]) < 0))
        inv_cos_uncal = int(np.sum(((y_mix_cos_uncal[iu[0]] - y_mix_cos_uncal[iu[1]])[valid_p] * dv[valid_p]) < 0))
        inv_pr_al = int(np.sum(((y_mix_pr_al[iu[0]] - y_mix_pr_al[iu[1]])[valid_p] * dv[valid_p]) < 0))
        inv_cos_al = int(np.sum(((y_mix_cos_al[iu[0]] - y_mix_cos_al[iu[1]])[valid_p] * dv[valid_p]) < 0))

        cliff_report[ds_name] = {
            "n_pairs": n_pairs,
            "spurious_inversions_prior_unaligned": inv_pr_uncal,
            "spurious_inversions_prior_bs16_aligned": inv_pr_al,
            "spurious_inversions_cos_unaligned": inv_cos_uncal,
            "spurious_inversions_cos_bs16_aligned": inv_cos_al,
            "srcc_self_consistency_prior_unaligned": round(float(spearmanr(y_mix_pr_uncal, vis)[0]), 5),
            "srcc_self_consistency_prior_bs16_aligned": round(float(spearmanr(y_mix_pr_al, vis)[0]), 5),
            "srcc_self_consistency_cos_unaligned": round(float(spearmanr(y_mix_cos_uncal, vis)[0]), 5),
            "srcc_self_consistency_cos_bs16_aligned": round(float(spearmanr(y_mix_cos_al, vis)[0]), 5),
        }

    return mismatch_report, cliff_report


def build_all_methods_on_split(split_dicts, step=15):
    """
    Evaluates all locked baselines and proposed scale-aligned variants on a given split
    (`idx_A`, `idx_B200`, or `idx_B600`) with ZERO `ds_name` branching.
    """
    methods = {}

    # Baseline 0: Zero-Shot
    methods["B0_ZeroShot"] = {
        ds: (d["pred_zs"].astype(np.float64), {"pct_saved": 100.0})
        for ds, d in split_dicts.items()
    }

    # Baseline 1a: Honest Blind BS=16 Shared (Pure Visual)
    methods[f"B1a_HonestBlind_BS16_Pure_s{step:02d}"] = {
        ds: (d[f"e1_blind_shared_s{step:02d}"].astype(np.float64), {"pct_saved": 0.0})
        for ds, d in split_dicts.items()
    }

    # Baseline 1b: Honest Blind BS=16 Shared + Uniform Static Blend (beta=0.22, NO ds_name cheating!)
    methods[f"B1b_HonestBlind_BS16_UniformBlend_s{step:02d}"] = {
        ds: (
            0.78 * d[f"e1_blind_shared_s{step:02d}"].astype(np.float64)
            + 0.22 * d["y_prior_uni"].astype(np.float64),
            {"pct_saved": 0.0},
        )
        for ds, d in split_dicts.items()
    }

    # Baseline 2a & 2b: Prior 1D Hard Gate tau* = 0.1025 (Pure Visual & Blended, BS=16)
    b2a = {}
    b2b = {}
    for ds, d in split_dicts.items():
        mask = d["d10_mean"] > 0.1025
        vis = d[f"e1_blind_shared_s{step:02d}"].astype(np.float64)
        bl = 0.78 * vis + 0.22 * d["y_prior_uni"].astype(np.float64)
        zs = d["pred_zs"].astype(np.float64)
        saved = round(float((1.0 - np.mean(mask)) * 100.0), 2)
        b2a[ds] = (np.where(mask, vis, zs), {"pct_saved": saved})
        b2b[ds] = (np.where(mask, bl, zs), {"pct_saved": saved})
    methods[f"B2a_PriorTauStar_0.1025_Pure_s{step:02d}"] = b2a
    methods[f"B2b_PriorTauStar_0.1025_Blend_s{step:02d}"] = b2b

    # Ablation 3a: Active-Sliced BS=16 Hierarchical Pure Visual (Engine 3, no post-fusion)
    e3_pure = {}
    for ds, d in split_dicts.items():
        dead = (d["energy_u"] <= LOCKED_GATE_CFG["tau_dead"]) & (
            d["sim_ae_weighted"] >= LOCKED_GATE_CFG["sim_dead"]
        )
        e3_pure[ds] = (
            d[f"e3_active_hier_s{step:02d}"].astype(np.float64),
            {"pct_saved": round(float(np.mean(dead) * 100.0), 2)},
        )
    methods[f"A3a_ActiveHier_BS16_PureVis_s{step:02d}"] = e3_pure

    # Scale-Alignment Ablation Variants on Engine 3 (Hierarchical Query)
    for mode_key, label_tag in [
        ("unaligned", f"A3b_DualTrust_Unaligned_s{step:02d}"),
        ("batch16_mean_std", f"A3c_DualTrust_Batch16MeanStd_s{step:02d}"),
        ("batch16_robust_iqr", f"A3d_DualTrust_Batch16RobustIQR_s{step:02d}"),
        ("causal_ema_bs16", f"A3e_DualTrust_CausalEMA_BS16_s{step:02d}"),
        ("causal_win64_robust", f"A3f_DualTrust_CausalWin64Robust_BS16_s{step:02d}"),
        ("local_mu_causal_scale", f"P2_Proposed_LocalMuCausalScale_Hier_s{step:02d}"),
        ("causal_cum_online_bs16", f"P1_Proposed_CausalCumOnline_Hier_s{step:02d}"),
    ]:
        m_dict = {}
        for ds, d in split_dicts.items():
            preds, info = apply_universal_dual_trust_gate(
                d, step=step, engine="e3_active_hier", cos_prefix="e3_cos", align_mode=mode_key
            )
            m_dict[ds] = (preds, info)
        methods[label_tag] = m_dict

    # Engine-2 Comparison: Active-Sliced Shared Query + Causal Cumulative Online BS=16 Alignment
    p3_shared = {}
    for ds, d in split_dicts.items():
        preds, info = apply_universal_dual_trust_gate(
            d,
            step=step,
            engine="e2_active_shared",
            cos_prefix="e2_cos",
            align_mode="causal_cum_online_bs16",
        )
        p3_shared[ds] = (preds, info)
    methods[f"P3_Proposed_CausalCumOnline_Shared_s{step:02d}"] = p3_shared

    return methods


def summarize_methods_table(methods_dict, split_dicts):
    summary = {}
    for m_name, ds_map in methods_dict.items():
        per_ds = {}
        srccs, plccs, maes, saveds = [], [], [], []
        for ds_name, _ in SCALAR_DATASETS:
            preds, info = ds_map[ds_name]
            gt = split_dicts[ds_name]["gt"].astype(np.float64)
            zs = split_dicts[ds_name]["pred_zs"].astype(np.float64)
            sr, pl, mae = compute_metrics(preds, gt)
            drift_mae = float(np.mean(np.abs(preds - zs)))
            srccs.append(sr)
            plccs.append(pl)
            maes.append(mae)
            saveds.append(info["pct_saved"])
            per_ds[ds_name] = {
                "srcc": round(sr, 4),
                "plcc": round(pl, 4),
                "mae": round(mae, 4),
                "drift_mae_vs_zs": round(drift_mae, 5),
                "pct_saved": info["pct_saved"],
            }
        summary[m_name] = {
            "macro_srcc": round(float(np.mean(srccs)), 4),
            "macro_plcc": round(float(np.mean(plccs)), 4),
            "macro_mae": round(float(np.mean(maes)), 4),
            "macro_pct_saved": round(float(np.mean(saveds)), 2),
            "per_dataset": per_ds,
        }
    return summary


def evaluate_a20k_intra_generator(methods_dict, a20k_split_dict, min_count=15):
    gens = a20k_split_dict["generator_model"]
    gt = a20k_split_dict["gt"].astype(np.float64)
    unique_gens = sorted([g for g in np.unique(gens) if np.sum(gens == g) >= min_count])

    out = {}
    for m_name, ds_map in methods_dict.items():
        preds, _ = ds_map["AGIQA-20K"]
        global_sr, global_pl, _ = compute_metrics(preds, gt)
        gen_scores = {}
        sr_list, weights = [], []
        for g in unique_gens:
            mask = gens == g
            n_g = int(np.sum(mask))
            sr_g, pl_g, _ = compute_metrics(preds[mask], gt[mask])
            gen_scores[str(g)] = {"n": n_g, "srcc": round(sr_g, 4), "plcc": round(pl_g, 4)}
            sr_list.append(sr_g)
            weights.append(n_g)
        mean_intra = float(np.mean(sr_list))
        w_intra = float(np.average(sr_list, weights=weights))
        out[m_name] = {
            "global_srcc": round(global_sr, 4),
            "global_plcc": round(global_pl, 4),
            "mean_intra_srcc": round(mean_intra, 4),
            "weighted_intra_srcc": round(w_intra, 4),
            "per_generator": gen_scores,
        }
    return out


def evaluate_hpdv2_stress_test(hpd_npz, df_pairs):
    """
    Full 7,725-pair HPDv2 Stress-Test & Danger-Zone Flip Audit at `batch_size = 16` (T=15).
    """
    img_names = hpd_npz["image_name"].astype(str).tolist()
    prompts = hpd_npz["prompt"].astype(str).tolist()
    n_items = len(img_names)

    def make_map(arr):
        return {(img_names[i], prompts[i]): float(arr[i]) for i in range(n_items)}

    zs = hpd_npz["pred_zs"].astype(np.float64)
    e1_pure = hpd_npz["e1_blind_shared_s15"].astype(np.float64)
    e1_blend = 0.78 * e1_pure + 0.22 * hpd_npz["y_prior_uni"].astype(np.float64)

    mask_tau = hpd_npz["d10_mean"] > 0.1025
    tau_pure = np.where(mask_tau, e1_pure, zs)
    tau_blend = np.where(mask_tau, e1_blend, zs)
    saved_tau = round(float((1.0 - np.mean(mask_tau)) * 100.0), 2)

    dead_e3 = (hpd_npz["energy_u"] <= LOCKED_GATE_CFG["tau_dead"]) & (
        hpd_npz["sim_ae_weighted"] >= LOCKED_GATE_CFG["sim_dead"]
    )
    saved_e3 = round(float(np.mean(dead_e3) * 100.0), 2)
    e3_pure = hpd_npz["e3_active_hier_s15"].astype(np.float64)

    unaligned_dt, _ = apply_universal_dual_trust_gate(hpd_npz, step=15, align_mode="unaligned")
    p2_local_mu, info_p2 = apply_universal_dual_trust_gate(
        hpd_npz, step=15, align_mode="local_mu_causal_scale"
    )
    p1_cum, info_p1 = apply_universal_dual_trust_gate(
        hpd_npz, step=15, align_mode="causal_cum_online_bs16"
    )
    p3_shared_cum, info_p3 = apply_universal_dual_trust_gate(
        hpd_npz,
        step=15,
        engine="e2_active_shared",
        cos_prefix="e2_cos",
        align_mode="causal_cum_online_bs16",
    )

    candidates = {
        "B0_ZeroShot": (zs, 100.0),
        "B1a_HonestBlind_BS16_Pure_s15": (e1_pure, 0.0),
        "B1b_HonestBlind_BS16_UniformBlend_s15": (e1_blend, 0.0),
        "B2a_PriorTauStar_0.1025_Pure_s15": (tau_pure, saved_tau),
        "B2b_PriorTauStar_0.1025_Blend_s15": (tau_blend, saved_tau),
        "A3a_ActiveHier_BS16_PureVis_s15": (e3_pure, saved_e3),
        "A3b_DualTrust_Unaligned_s15": (unaligned_dt, info_p1["pct_saved"]),
        "P2_Proposed_LocalMuCausalScale_Hier_s15": (p2_local_mu, info_p2["pct_saved"]),
        "P1_Proposed_CausalCumOnline_Hier_s15": (p1_cum, info_p1["pct_saved"]),
        "P3_Proposed_CausalCumOnline_Shared_s15": (p3_shared_cum, info_p3["pct_saved"]),
    }

    k1_list = [(str(r["Image1"]), str(r["Prompt"])) for _, r in df_pairs.iterrows()]
    k2_list = [(str(r["Image2"]), str(r["Prompt"])) for _, r in df_pairs.iterrows()]
    l1 = df_pairs["Label1"].to_numpy(dtype=np.float64)
    l2 = df_pairs["Label2"].to_numpy(dtype=np.float64)
    gt_1_better = l1 < l2
    gap = np.abs(l2 - l1)
    hard_mask = gap <= 2
    med_mask = (gap >= 3) & (gap <= 5)
    easy_mask = gap >= 6

    zs_map = make_map(zs)
    zs_s1 = np.array([zs_map[k] for k in k1_list], dtype=np.float64)
    zs_s2 = np.array([zs_map[k] for k in k2_list], dtype=np.float64)
    zs_diff = zs_s1 - zs_s2
    zs_pred = zs_diff > 0
    zs_correct = zs_pred == gt_1_better

    # Danger-zone masks at moderate (>=0.030) and median (>=0.072) unlabeled visual margins
    conf_003_mask = np.abs(zs_diff) >= 0.030
    conf_med_mask = np.abs(zs_diff) >= LOCKED_GATE_CFG["pairwise_margin_tau_med"]

    hpd_results = {}
    pair_correct_vectors = {}

    for c_name, (arr, pct_saved) in candidates.items():
        s_map = make_map(arr)
        metrics = evaluate_pairs(df_pairs, s_map)
        c_s1 = np.array([s_map[k] for k in k1_list], dtype=np.float64)
        c_s2 = np.array([s_map[k] for k in k2_list], dtype=np.float64)
        c_pred = (c_s1 - c_s2) > 0
        c_corr = c_pred == gt_1_better
        pair_correct_vectors[c_name] = c_corr

        fixed = int(np.sum((~zs_correct) & c_corr))
        broken = int(np.sum(zs_correct & (~c_corr)))
        danger_003 = int(np.sum(zs_correct & conf_003_mask & (~c_corr)))
        danger_med = int(np.sum(zs_correct & conf_med_mask & (~c_corr)))

        hpd_results[c_name] = {
            "pair_acc": round(metrics["pair_acc"], 2),
            "delta_pair_acc_vs_zs": 0.0,
            "hard_acc": round(metrics["hard_acc"], 2),
            "med_acc": round(metrics["med_acc"], 2),
            "easy_acc": round(metrics["easy_acc"], 2),
            "global_srcc": round(metrics["global_srcc"], 4),
            "global_plcc": round(metrics["global_plcc"], 4),
            "prompt_srcc": round(metrics["prompt_srcc"], 4),
            "pct_saved": pct_saved,
            "pairs_fixed_vs_zs": fixed,
            "pairs_broken_vs_zs": broken,
            "net_pair_gain": fixed - broken,
            "danger_flips_margin_ge_003": danger_003,
            "danger_flips_margin_ge_p50_0072": danger_med,
        }

    # Optional Pairwise Margin Protection at unlabeled median |zs_1 - zs_2| >= 0.072 (and >= 0.030)
    for base_tag in ["P1_Proposed_CausalCumOnline_Hier_s15", "P2_Proposed_LocalMuCausalScale_Hier_s15"]:
        arr_b, saved_b = candidates[base_tag]
        s_map_b = make_map(arr_b)
        b_s1 = np.array([s_map_b[k] for k in k1_list], dtype=np.float64)
        b_s2 = np.array([s_map_b[k] for k in k2_list], dtype=np.float64)
        b_pred = np.where(conf_003_mask, zs_pred, (b_s1 - b_s2) > 0)
        b_corr = b_pred == gt_1_better
        tag_pm = base_tag + "_PlusPairMargin003"
        pair_correct_vectors[tag_pm] = b_corr

        fixed = int(np.sum((~zs_correct) & b_corr))
        broken = int(np.sum(zs_correct & (~b_corr)))
        danger_003 = int(np.sum(zs_correct & conf_003_mask & (~b_corr)))
        danger_med = int(np.sum(zs_correct & conf_med_mask & (~b_corr)))

        hpd_results[tag_pm] = {
            "pair_acc": round(float(np.mean(b_corr) * 100.0), 2),
            "delta_pair_acc_vs_zs": 0.0,
            "hard_acc": round(float(np.mean(b_corr[hard_mask]) * 100.0), 2),
            "med_acc": round(float(np.mean(b_corr[med_mask]) * 100.0), 2),
            "easy_acc": round(float(np.mean(b_corr[easy_mask]) * 100.0), 2),
            "global_srcc": hpd_results[base_tag]["global_srcc"],
            "global_plcc": hpd_results[base_tag]["global_plcc"],
            "prompt_srcc": hpd_results[base_tag]["prompt_srcc"],
            "pct_saved": round(float(max(saved_b, np.mean(conf_003_mask) * 100.0)), 2),
            "pairs_fixed_vs_zs": fixed,
            "pairs_broken_vs_zs": broken,
            "net_pair_gain": fixed - broken,
            "danger_flips_margin_ge_003": danger_003,
            "danger_flips_margin_ge_p50_0072": danger_med,
        }

    zs_exact = hpd_results["B0_ZeroShot"]["pair_acc"]
    for k in hpd_results:
        hpd_results[k]["delta_pair_acc_vs_zs"] = round(hpd_results[k]["pair_acc"] - zs_exact, 2)

    # 2,000-iteration Paired Bootstrap on HPDv2 7,725 pairs
    rng = np.random.RandomState(BOOT_SEED)
    n_pairs = len(df_pairs)
    boot_hpd = {}
    for target_m in [
        "P1_Proposed_CausalCumOnline_Hier_s15",
        "P2_Proposed_LocalMuCausalScale_Hier_s15",
        "P1_Proposed_CausalCumOnline_Hier_s15_PlusPairMargin003",
    ]:
        t_vec = pair_correct_vectors[target_m].astype(np.float64)
        boot_hpd[target_m] = {}
        for ref_m in [
            "B0_ZeroShot",
            "B1a_HonestBlind_BS16_Pure_s15",
            "B1b_HonestBlind_BS16_UniformBlend_s15",
            "B2b_PriorTauStar_0.1025_Blend_s15",
            "A3b_DualTrust_Unaligned_s15",
        ]:
            r_vec = pair_correct_vectors[ref_m].astype(np.float64)
            diff_vec = (t_vec - r_vec) * 100.0
            obs_diff = float(np.mean(diff_vec))
            b_idx = rng.randint(0, n_pairs, size=(N_BOOT, n_pairs))
            b_means = np.mean(diff_vec[b_idx], axis=1)
            ci_lo, ci_hi = np.percentile(b_means, [2.5, 97.5])
            p_one = float(np.mean(b_means <= 0.0)) if obs_diff >= 0 else float(np.mean(b_means >= 0.0))
            p_two = min(1.0, 2.0 * p_one)
            boot_hpd[target_m][f"vs_{ref_m}"] = {
                "delta_acc_pct": round(obs_diff, 3),
                "ci95_low": round(float(ci_lo), 3),
                "ci95_high": round(float(ci_hi), 3),
                "p_value_one_sided": round(p_one, 5),
                "p_value_two_sided": round(p_two, 5),
            }

    return hpd_results, boot_hpd


def run_paired_bootstrap_b600(methods_dict, split_b600, target_key, comparator_keys, n_boot=N_BOOT):
    """
    2,000-iteration stratified paired bootstrap across all 4 datasets on Held-Out `idx_B600`
    (N=600 per dataset = 2,400 unseen test images).
    """
    rng = np.random.RandomState(BOOT_SEED)
    n_per_ds = len(split_b600[SCALAR_DATASETS[0][0]]["gt"])
    assert n_per_ds == 600

    boot_indices = rng.randint(0, n_per_ds, size=(n_boot, len(SCALAR_DATASETS), n_per_ds))
    cache_boot = {}

    def get_boot_matrix(m_key):
        if m_key in cache_boot:
            return cache_boot[m_key]
        sr_mat = np.zeros((n_boot, len(SCALAR_DATASETS)), dtype=np.float64)
        pl_mat = np.zeros((n_boot, len(SCALAR_DATASETS)), dtype=np.float64)
        obs_sr, obs_pl = [], []
        for di, (ds_name, _) in enumerate(SCALAR_DATASETS):
            p = methods_dict[m_key][ds_name][0]
            g = split_b600[ds_name]["gt"].astype(np.float64)
            osr, opl = fast_srcc_plcc(p, g)
            obs_sr.append(osr)
            obs_pl.append(opl)
            for b in range(n_boot):
                idx = boot_indices[b, di]
                sr_mat[b, di], pl_mat[b, di] = fast_srcc_plcc(p[idx], g[idx])
        res = (np.array(obs_sr), np.array(obs_pl), sr_mat, pl_mat)
        cache_boot[m_key] = res
        return res

    t_obs_sr, t_obs_pl, t_sr_mat, t_pl_mat = get_boot_matrix(target_key)
    t_macro_sr = np.mean(t_sr_mat, axis=1)
    t_macro_pl = np.mean(t_pl_mat, axis=1)

    results = {}
    for comp_key in comparator_keys:
        c_obs_sr, c_obs_pl, c_sr_mat, c_pl_mat = get_boot_matrix(comp_key)
        c_macro_sr = np.mean(c_sr_mat, axis=1)
        c_macro_pl = np.mean(c_pl_mat, axis=1)

        d_sr = t_macro_sr - c_macro_sr
        d_pl = t_macro_pl - c_macro_pl
        obs_d_sr = float(np.mean(t_obs_sr - c_obs_sr))
        obs_d_pl = float(np.mean(t_obs_pl - c_obs_pl))

        p_sr_1 = float(np.mean(d_sr <= 0.0)) if obs_d_sr >= 0 else float(np.mean(d_sr >= 0.0))
        p_pl_1 = float(np.mean(d_pl <= 0.0)) if obs_d_pl >= 0 else float(np.mean(d_pl >= 0.0))

        per_ds_boot = {}
        for di, (ds_name, _) in enumerate(SCALAR_DATASETS):
            ds_diff_sr = t_sr_mat[:, di] - c_sr_mat[:, di]
            ds_obs = float(t_obs_sr[di] - c_obs_sr[di])
            ci_l, ci_h = np.percentile(ds_diff_sr, [2.5, 97.5])
            p1 = float(np.mean(ds_diff_sr <= 0.0)) if ds_obs >= 0 else float(np.mean(ds_diff_sr >= 0.0))
            per_ds_boot[ds_name] = {
                "delta_srcc": round(ds_obs, 4),
                "ci95": [round(float(ci_l), 4), round(float(ci_h), 4)],
                "p_two_sided": round(min(1.0, 2.0 * p1), 5),
            }

        results[f"vs_{comp_key}"] = {
            "delta_macro_srcc": round(obs_d_sr, 4),
            "macro_srcc_ci95": [
                round(float(np.percentile(d_sr, 2.5)), 4),
                round(float(np.percentile(d_sr, 97.5)), 4),
            ],
            "macro_srcc_p_one_sided": round(p_sr_1, 5),
            "macro_srcc_p_two_sided": round(min(1.0, 2.0 * p_sr_1), 5),
            "delta_macro_plcc": round(obs_d_pl, 4),
            "macro_plcc_ci95": [
                round(float(np.percentile(d_pl, 2.5)), 4),
                round(float(np.percentile(d_pl, 97.5)), 4),
            ],
            "macro_plcc_p_one_sided": round(p_pl_1, 5),
            "macro_plcc_p_two_sided": round(min(1.0, 2.0 * p_pl_1), 5),
            "per_dataset_srcc": per_ds_boot,
        }

    return results


def main():
    t0 = time.time()
    print("=" * 114)
    print("AGENT 3: SCALE-ALIGNMENT, STATISTICAL SKEPTIC & GENERALIZATION VERIFIER (BS=16, ZERO LEAKAGE)")
    print("=" * 114)

    perm = np.random.RandomState(42).permutation(800)
    idx_A = perm[:200]
    idx_B200 = perm[200:400]
    idx_B600 = perm[200:800]
    assert len(set(idx_A).intersection(set(idx_B200))) == 0, "LEAKAGE DETECTED: A ∩ B200 != ∅"
    assert len(set(idx_A).intersection(set(idx_B600))) == 0, "LEAKAGE DETECTED: A ∩ B600 != ∅"
    print(f"[Verified] Strict Disjoint Splits: |A|={len(idx_A)}/ds, |B200|={len(idx_B200)}/ds, |B600|={len(idx_B600)}/ds, A ∩ B = ∅")

    raw_datasets = {
        ds_name: np.load(os.path.join(RESULTS_DIR, fn), allow_pickle=True)
        for ds_name, fn in SCALAR_DATASETS
    }
    hpd_npz = np.load(os.path.join(RESULTS_DIR, HPD_NPZ), allow_pickle=True)
    df_hpd_pairs = pd.read_csv(HPD_CSV)
    df_hpd_pairs.columns = df_hpd_pairs.columns.str.strip()

    split_A = {ds: slice_npz_dict(raw_datasets[ds], idx_A) for ds, _ in SCALAR_DATASETS}
    split_B200 = {ds: slice_npz_dict(raw_datasets[ds], idx_B200) for ds, _ in SCALAR_DATASETS}
    split_B600 = {ds: slice_npz_dict(raw_datasets[ds], idx_B600) for ds, _ in SCALAR_DATASETS}

    print("\n[Task 1] Auditing Distribution Mismatch & Affine Ranking Cliff on Split A (N=200/ds)...")
    mismatch_A, cliff_A = audit_split_a_mismatch_and_cliff(raw_datasets, idx_A)
    for ds_name, _ in SCALAR_DATASETS:
        c = cliff_A[ds_name]
        print(
            f"  {ds_name:<11s} | Synthetic Exact-Rank Prior Inversions: Unaligned={c['spurious_inversions_prior_unaligned']:4d} -> BS16-Aligned={c['spurious_inversions_prior_bs16_aligned']:4d} | "
            f"Cos Inversions: Unaligned={c['spurious_inversions_cos_unaligned']:4d} -> BS16-Aligned={c['spurious_inversions_cos_bs16_aligned']:4d}"
        )

    methods_A_s15 = build_all_methods_on_split(split_A, step=15)
    methods_A_s25 = build_all_methods_on_split(split_A, step=25)
    methods_B200_s15 = build_all_methods_on_split(split_B200, step=15)
    methods_B200_s25 = build_all_methods_on_split(split_B200, step=25)
    methods_B600_s15 = build_all_methods_on_split(split_B600, step=15)
    methods_B600_s25 = build_all_methods_on_split(split_B600, step=25)

    sum_A_s15 = summarize_methods_table(methods_A_s15, split_A)
    sum_A_s25 = summarize_methods_table(methods_A_s25, split_A)
    sum_B200_s15 = summarize_methods_table(methods_B200_s15, split_B200)
    sum_B200_s25 = summarize_methods_table(methods_B200_s25, split_B200)
    sum_B600_s15 = summarize_methods_table(methods_B600_s15, split_B600)
    sum_B600_s25 = summarize_methods_table(methods_B600_s25, split_B600)

    def print_table(title, sum_dict):
        print(f"\n{title}")
        print("-" * 126)
        print(
            f"{'Method':<46s} | {'Macro SRCC/PLCC':<15s} | {'MAE':<6s} | {'Saved':<6s} | "
            f"{'EvalMI-Val':<11s} | {'AGHI-QA':<11s} | {'AGIQA-20K':<11s} | {'Q-Eval':<11s}"
        )
        print("-" * 126)
        for m, info in sum_dict.items():
            pd_i = info["per_dataset"]
            print(
                f"{m:<46s} | {info['macro_srcc']:.4f} / {info['macro_plcc']:.4f} | {info['macro_mae']:.4f} | {info['macro_pct_saved']:5.1f}% | "
                f"{pd_i['EvalMI-Val']['srcc']:.4f}      | {pd_i['AGHI-QA']['srcc']:.4f}      | "
                f"{pd_i['AGIQA-20K']['srcc']:.4f}      | {pd_i['Q-Eval']['srcc']:.4f}"
            )
        print("-" * 126)

    print_table("[SPLIT A: TUNING SET (200/ds = 800 images, T=25)]", sum_A_s25)
    print_table("[HELD-OUT SPLIT B-200 (200/ds = 800 UNSEEN images, T=25 — Direct Comparison w/ tau*=0.1025)]", sum_B200_s25)
    print_table("[HELD-OUT SPLIT B-600 (600/ds = 2,400 UNSEEN images, T=15 Universal)]", sum_B600_s15)
    print_table("[HELD-OUT SPLIT B-600 (600/ds = 2,400 UNSEEN images, T=25 Full Horizon)]", sum_B600_s25)

    print("\n[Task 2A] Auditing AGIQA-20K Intra-Generator SRCC on Held-Out Split B-600 (N=600)...")
    intra_B600_s15 = evaluate_a20k_intra_generator(methods_B600_s15, split_B600["AGIQA-20K"], min_count=15)
    intra_B600_s25 = evaluate_a20k_intra_generator(methods_B600_s25, split_B600["AGIQA-20K"], min_count=15)
    for m in [
        "B0_ZeroShot",
        "B1a_HonestBlind_BS16_Pure_s25",
        "B1b_HonestBlind_BS16_UniformBlend_s25",
        "B2b_PriorTauStar_0.1025_Blend_s25",
        "A3b_DualTrust_Unaligned_s25",
        "P1_Proposed_CausalCumOnline_Hier_s25",
        "P3_Proposed_CausalCumOnline_Shared_s25",
    ]:
        r = intra_B600_s25[m]
        gens_str = " ".join([f"{k[:10]}:{v['srcc']:.4f}(n={v['n']})" for k, v in r["per_generator"].items()])
        print(
            f"  {m:<44s} | Global={r['global_srcc']:.4f} | MeanIntra={r['mean_intra_srcc']:.4f} | W-Intra={r['weighted_intra_srcc']:.4f} | {gens_str}"
        )

    print("\n[Task 2B] Auditing HPDv2 (3,539 Unique Images, 7,725 Pairs, BS=16, T=15)...")
    hpd_res, hpd_boot = evaluate_hpdv2_stress_test(hpd_npz, df_hpd_pairs)
    for m, r in hpd_res.items():
        print(
            f"  {m:<56s} | Acc={r['pair_acc']:6.2f}% ({r['delta_pair_acc_vs_zs']:+5.2f}%) "
            f"[H/M/E={r['hard_acc']:.2f}/{r['med_acc']:.2f}/{r['easy_acc']:.2f}] | "
            f"SRCC={r['global_srcc']:.4f} | Fix/Brk/D03/Dp50={r['pairs_fixed_vs_zs']:3d}/{r['pairs_broken_vs_zs']:3d}/{r['danger_flips_margin_ge_003']:3d}/{r['danger_flips_margin_ge_p50_0072']:2d} | Saved={r['pct_saved']:5.1f}%"
        )

    print(f"\n[Task 2C] Running {N_BOOT}-Iteration Paired Bootstrap Significance Tests on Held-Out B-600 (2,400 images)...")
    comp_list_s25 = [
        "B0_ZeroShot",
        "B1a_HonestBlind_BS16_Pure_s25",
        "B1b_HonestBlind_BS16_UniformBlend_s25",
        "B2a_PriorTauStar_0.1025_Pure_s25",
        "B2b_PriorTauStar_0.1025_Blend_s25",
        "A3a_ActiveHier_BS16_PureVis_s25",
        "A3b_DualTrust_Unaligned_s25",
        "A3c_DualTrust_Batch16MeanStd_s25",
    ]
    boot_b600_s25_p1 = run_paired_bootstrap_b600(
        methods_B600_s25,
        split_B600,
        target_key="P1_Proposed_CausalCumOnline_Hier_s25",
        comparator_keys=comp_list_s25,
    )
    boot_b600_s25_p3 = run_paired_bootstrap_b600(
        methods_B600_s25,
        split_B600,
        target_key="P3_Proposed_CausalCumOnline_Shared_s25",
        comparator_keys=comp_list_s25,
    )
    boot_b600_s15_p1 = run_paired_bootstrap_b600(
        methods_B600_s15,
        split_B600,
        target_key="P1_Proposed_CausalCumOnline_Hier_s15",
        comparator_keys=[
            "B0_ZeroShot",
            "B1a_HonestBlind_BS16_Pure_s15",
            "B1b_HonestBlind_BS16_UniformBlend_s15",
            "B2b_PriorTauStar_0.1025_Blend_s15",
            "A3b_DualTrust_Unaligned_s15",
        ],
    )

    for tag, b_dict in [("P1_Hier", boot_b600_s25_p1), ("P3_Shared", boot_b600_s25_p3)]:
        print(f"  --- Paired Bootstrap Summary ({tag}, Held-Out B-600, T=25) ---")
        for comp_name, b_info in b_dict.items():
            print(
                f"    {comp_name:<42s} | ΔMacroSRCC = {b_info['delta_macro_srcc']:+.4f} "
                f"95%CI={b_info['macro_srcc_ci95']} (p_2s={b_info['macro_srcc_p_two_sided']:.5f}) | "
                f"ΔMacroPLCC = {b_info['delta_macro_plcc']:+.4f} 95%CI={b_info['macro_plcc_ci95']} (p_2s={b_info['macro_plcc_p_two_sided']:.5f})"
            )

    master_payload = {
        "protocol": {
            "batch_size": BATCH_SIZE,
            "zero_ds_name_branching": True,
            "split_seed": 42,
            "n_split_A_per_ds": 200,
            "n_split_B200_per_ds": 200,
            "n_split_B600_per_ds": 600,
            "n_hpd_unique_items": int(len(hpd_npz["gt"])),
            "n_hpd_pairs": int(len(df_hpd_pairs)),
            "bootstrap_iterations": N_BOOT,
            "locked_gate_hyperparameters": LOCKED_GATE_CFG,
        },
        "task1_split_A_distribution_mismatch": mismatch_A,
        "task1_split_A_affine_ranking_cliff_proof": cliff_A,
        "split_A_tuning_T15": sum_A_s15,
        "split_A_tuning_T25": sum_A_s25,
        "heldout_B200_T15": sum_B200_s15,
        "heldout_B200_T25": sum_B200_s25,
        "heldout_B600_T15": sum_B600_s15,
        "heldout_B600_T25": sum_B600_s25,
        "agiqa20k_intra_generator_B600_T15": intra_B600_s15,
        "agiqa20k_intra_generator_B600_T25": intra_B600_s25,
        "hpdv2_7725_pairs_T15": hpd_res,
        "paired_bootstrap_B600_T25_P1_Hier": boot_b600_s25_p1,
        "paired_bootstrap_B600_T25_P3_Shared": boot_b600_s25_p3,
        "paired_bootstrap_B600_T15_P1_Hier": boot_b600_s15_p1,
        "paired_bootstrap_HPDv2_7725_pairs": hpd_boot,
    }

    with open(OUT_JSON, "w") as f:
        json.dump(master_payload, f, indent=2)
    print(f"\n[DONE] Saved complete audited Round 1 metrics to {OUT_JSON} in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
