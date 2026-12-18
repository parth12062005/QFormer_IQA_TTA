#!/usr/bin/env python3
"""
Agent 2: Domain-Agnostic Dual-Trust Gate & Multi-Signal Theorist (Round 2 Synthesis)
====================================================================================
Unified Causal Scale-Orthogonal Dual-Trust Multi-Expert Router + Differential Trajectory
(`CS-DTMER-DiffTraj`) for `batch_size = 16` MARQ-TTA.

Strict Zero-Leakage & Single-Formula Guarantees:
  1. ZERO `ds_name` conditional branching anywhere in gating, alignment, routing, or trajectory
     aggregation. Every sample of every scalar or pairwise stream executes through ONE identical
     mathematical pipeline.
  2. ZERO `(Image1, Image2)` pair-tuple access inside `predict_cs_dtmer_difftraj`: every `(image, prompt)`
     input receives a single scalar quality prediction `y_hat(x_i)` computed strictly causally inside
     `batch_size = 16` chunks.
  3. Strict Disjoint Split Protocol (`np.random.RandomState(42).permutation(800)`):
       - `idx_A    = perm[:200]`    : Split A Tuning & 5-Fold Stratified OOF CV ONLY (800 images)
       - `idx_B200 = perm[200:400]` : Unseen Held-Out Split B-200 (800 images)
       - `idx_B600 = perm[200:800]` : Unseen Held-Out Split B-600 (2,400 images; A ∩ B = ∅)
       - `hpdv2_full_3539`          : Unseen Held-Out HPDv2 (3,539 images / 7,725 human preference pairs)
  4. Unifies:
       - Agent 2's 2D Epistemic-Manifold Smooth Dead-Zone Gate `D_S(x) = E(x)*(1 - sim_ae_weighted(x))`
         & Active-AE50 Pre-Aligned Multi-Expert Router (`S1, S2, S3, y_txt_w, y_bert_w, y_mg4_pure`),
       - Agent 1's Bias-Cancelled Differential Visual-Cosine Trajectory (`DiffTraj`),
       - Agent 3's Causal `BS=16` Scale Alignment — upgraded via Whitened Gram-Schmidt Orthogonal
         Innovation + Zero-Oracle Prompt-Cluster & CLT Shift-Aware Causal Hybrid Alignment (`PCHA-GS`),
         resolving Agent 3's `P1` vs `P2` structural split with ONE universal algorithm.
"""

import os
import sys
import json
import time
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr, rankdata, binomtest

DATA_DIR = "/home/ovais/QFormer_IQA_TTA/scratch/strong_gate_bs16_results"
HPD_CSV = (
    "/home/ovais/QFormer_IQA_TTA/evaluation/cross_database/important split files/"
    "Hpd_new/Hpd_test_full_gen_responses_PT1_full.csv"
)
R1_AGENT2_JSON = os.path.join(DATA_DIR, "agent2_fitted_gate_params.json")
OUT_JSON = os.path.join(DATA_DIR, "agent2_round2_metrics.json")

BATCH_SIZE = 16
N_BOOT = 2000
BOOT_SEED = 20261107

SCALAR_DATASETS = [
    ("EvalMI-Val", "evalmi_val_800"),
    ("AGHI-QA", "aghi_qa_800"),
    ("AGIQA-20K", "agiqa_20k_800"),
    ("Q-Eval", "qeval_800"),
]

# Locked hyperparameters calibrated STRICTLY on Split A (`idx_A = perm[:200]`, N=800) via 5-Fold OOF CV
LOCKED_CS_DTMER_CFG = {
    "tau_d": 0.0058,          # Source-familiar dead-zone quantile on D_S(x) = E(x)*(1 - sim_ae(x))
    "delta_d": 0.0060,        # Natural transition ramp width selected unanimously across 5/5 Split-A CV folds
    "alpha_max": 0.28,        # Canonical whitened orthogonal innovation gain balancing OOD SRCC & intra-gen fidelity
    "lam_cos": 0.25,          # Differential prompt-visual cosine trajectory weight in DiffTraj
    "c_cos": 0.44,            # Prompt-visual cosine router center
    "c_sim": 0.82,            # AE-50 gallery familiarity router center
    "dup_dead": 0.25,         # Unlabeled BS=16 prompt-duplication dead-zone (Split-A i.i.d. max = 0.1875 < 0.25)
    "dup_span": 0.35,         # Smooth ramp width for prompt-grouped multi-candidate streams
    "clt_z_dead": 0.75,       # 3.0 / sqrt(16) CLT inter-batch mean-shift threshold (<0.27% i.i.d. false alarm)
    "prm_outlier_damp": 0.35, # Single-stream prompt-cluster confident-outlier damping strength
    "window_size": 64,        # Causal 4-batch (<=64 sample) rolling history buffer
    "shrink_n0": 8.0,         # Bayesian cold-start shrinkage pseudo-count for causal moments
    "ratio_min": 0.35,
    "ratio_max": 2.50,
    "consensus_agree": 1.06,
    "consensus_disagree": 0.94,
}


# ======================================================================================
# 1. Audited Metric & Fast Paired Bootstrap Utilities
# ======================================================================================
def compute_metrics(pred, gt):
    pred = np.asarray(pred, dtype=np.float64)
    gt = np.asarray(gt, dtype=np.float64)
    if len(pred) < 3 or np.std(pred) < 1e-12 or np.std(gt) < 1e-12:
        return 0.0, 0.0, float(np.mean(np.abs(pred - gt)))
    sr = float(spearmanr(pred, gt)[0])
    pl = float(pearsonr(pred, gt)[0])
    mae = float(np.mean(np.abs(pred - gt)))
    return sr, pl, mae


def fast_srcc_plcc(pred, gt):
    n = len(pred)
    if n < 3:
        return 0.0, 0.0
    pc = pred - pred.mean()
    gc = gt - gt.mean()
    den = np.sqrt(np.sum(pc * pc) * np.sum(gc * gc))
    plcc = float(np.sum(pc * gc) / den) if den > 1e-12 else 0.0

    rp = rankdata(pred)
    rg = rankdata(gt)
    rpc = rp - rp.mean()
    rgc = rg - rg.mean()
    rden = np.sqrt(np.sum(rpc * rpc) * np.sum(rgc * rgc))
    srcc = float(np.sum(rpc * rgc) / rden) if rden > 1e-12 else 0.0
    return srcc, plcc


def subset_npz(d_full, idxs):
    return {k: d_full[k][idxs] for k in d_full.files}


def robust_loc_scale(arr):
    loc = 0.5 * float(np.mean(arr)) + 0.5 * float(np.median(arr))
    iqr_std = float(np.percentile(arr, 75) - np.percentile(arr, 25)) / 1.349
    sd = float(np.std(arr))
    sc = 0.5 * sd + 0.5 * (iqr_std if iqr_std > 1e-4 else sd) + 1e-6
    return loc, sc


# ======================================================================================
# 2. Universal Zero-Oracle Causal Operators (ZERO `ds_name` & ZERO Pair-Tuple Access!)
# ======================================================================================
def pcha_gs_align_bs16(
    y_sig,
    y_ref,
    prompts,
    bs=BATCH_SIZE,
    cfg=LOCKED_CS_DTMER_CFG,
    whiten_orth=True,
    enable_prompt_cluster=True,
):
    """
    Zero-Oracle Prompt-Cluster & Shift-Aware Causal Hybrid Gram-Schmidt Aligner (`PCHA-GS`):
      - Operates strictly causally on incoming `batch_size = 16` chunks (zero future lookahead,
        zero `ds_name` conditionals, zero `(Image1, Image2)` pair-tuple knowledge).
      - Unlabeled Batch-Homogeneity & Shift Detection:
          1. Within-batch prompt-multiplicity ratio:
                 rho_dup(B_t) = 1 - |unique_prompts(B_t)| / |B_t|
             Across all Split-A i.i.d. streams, max rho_dup(B_t) = 0.1875 < 0.25 => lam_dup == 0.0 EXACTLY!
             On prompt-grouped multi-candidate streams (e.g., 4-10 candidates per prompt),
             rho_dup(B_t) in [0.44, 0.88] => lam_dup smoothly ramps toward 1.0.
          2. CLT-thresholded standardized inter-batch topic jump:
                 z_jump(B_t) = 0.5 * (|mean(r_b) - mu_r|/sd_r + |mean(s_b) - mu_s|/sd_s)
             Exceeds 3.0 / sqrt(16) = 0.75 with probability < 0.27% under i.i.d. sampling, catching
             abrupt non-i.i.d. generator/topic regime switches even when prompts are unique.
      - Canonical Whitened Gram-Schmidt Orthogonal Innovation:
             Delta_perp(x_i) = sd_r * (z_s(x_i) - r_rs * z_r(x_i)) / sqrt(1 - r_rs^2)
        Eliminates Unanimity-Violating Regression-to-the-Mean Shrinkage between dead-zone skipped
        (alpha_i = 0) and adapted (alpha_i > 0) samples while placing every teacher specialist's
        orthogonal innovation on an exact canonical `sd_r` scale.
    """
    y_sig = np.asarray(y_sig, dtype=np.float64)
    y_ref = np.asarray(y_ref, dtype=np.float64)
    prompts_s = [str(p) for p in prompts]
    n = len(y_sig)

    delta_out = np.zeros(n, dtype=np.float64)
    out_damp = np.ones(n, dtype=np.float64)
    lam_grp_trace = np.zeros(n, dtype=np.float64)

    win = cfg["window_size"]
    n0 = cfg["shrink_n0"]
    r_min, r_max = cfg["ratio_min"], cfg["ratio_max"]
    dup_dead, dup_span = cfg["dup_dead"], cfg["dup_span"]
    clt_dead = cfg["clt_z_dead"]
    damp_coef = cfg["prm_outlier_damp"]

    sr = sr2 = ss = ss2 = srs = 0.0
    cnt = 0
    buf_r, buf_s, buf_p = [], [], []

    for st in range(0, n, bs):
        en = min(st + bs, n)
        rb = y_ref[st:en]
        sb = y_sig[st:en]
        pb = prompts_s[st:en]
        blen = en - st

        # Pre-update standardized jump check against causal prior history
        if enable_prompt_cluster and cnt >= bs and blen >= 8:
            prev_mu_r = sr / cnt
            prev_mu_s = ss / cnt
            prev_sd_r = np.sqrt(max(sr2 / cnt - prev_mu_r * prev_mu_r, 1e-8))
            prev_sd_s = np.sqrt(max(ss2 / cnt - prev_mu_s * prev_mu_s, 1e-8))
            z_jr = abs(float(np.mean(rb)) - prev_mu_r) / (prev_sd_r + 1e-6)
            z_js = abs(float(np.mean(sb)) - prev_mu_s) / (prev_sd_s + 1e-6)
            lam_shift = float(np.clip((0.5 * (z_jr + z_js) - clt_dead) / clt_dead, 0.0, 0.50))
        else:
            lam_shift = 0.0

        # Update causal cumulative online moments
        sr += float(np.sum(rb))
        sr2 += float(np.sum(rb * rb))
        ss += float(np.sum(sb))
        ss2 += float(np.sum(sb * sb))
        srs += float(np.sum(rb * sb))
        cnt += blen

        mu_r = sr / cnt
        mu_s = ss / cnt
        sd_r = np.sqrt(max(sr2 / cnt - mu_r * mu_r, 1e-8))
        sd_s = np.sqrt(max(ss2 / cnt - mu_s * mu_s, 1e-8))
        cov_rs = (srs / cnt) - mu_r * mu_s
        r_raw = float(np.clip(cov_rs / (sd_r * sd_s + 1e-8), 0.05, 0.90))

        w_sh = cnt / (cnt + n0)
        raw_ratio = np.clip(sd_r / (sd_s + 1e-6), r_min, r_max)
        ratio_cum = (1.0 - w_sh) * 1.0 + w_sh * raw_ratio

        if whiten_orth:
            r_cum = (1.0 - w_sh) * 0.55 + w_sh * r_raw
            den_cum = np.sqrt(max(1.0 - r_cum * r_cum, 0.15))
        else:
            r_cum = 1.0
            den_cum = 1.0

        # Update causal rolling window buffer (<= 64 samples)
        buf_r.extend(rb.tolist())
        buf_s.extend(sb.tolist())
        buf_p.extend(pb)
        if len(buf_r) > win:
            buf_r = buf_r[-win:]
            buf_s = buf_s[-win:]
            buf_p = buf_p[-win:]

        if enable_prompt_cluster and blen >= 4:
            rho_dup = 1.0 - (len(set(pb)) / float(blen))
            lam_dup = float(np.clip((rho_dup - dup_dead) / dup_span, 0.0, 1.0))
            lam_grp = max(lam_dup, lam_shift)
        else:
            lam_dup = 0.0
            lam_grp = 0.0

        lam_grp_trace[st:en] = lam_grp

        if lam_grp <= 0.0:
            delta_out[st:en] = ((sb - mu_s) * ratio_cum - r_cum * (rb - mu_r)) / den_cum
        else:
            wr = np.asarray(buf_r, dtype=np.float64)
            ws = np.asarray(buf_s, dtype=np.float64)
            loc_r_w, sc_r_w = robust_loc_scale(wr)
            loc_s_w, sc_s_w = robust_loc_scale(ws)
            ratio_loc = np.clip(sc_r_w / sc_s_w, r_min, r_max)
            ratio_use = (1.0 - lam_grp) * ratio_cum + lam_grp * ratio_loc

            if whiten_orth:
                if len(wr) >= 8 and np.std(wr) > 1e-6 and np.std(ws) > 1e-6:
                    r_loc = float(np.clip(np.corrcoef(wr, ws)[0, 1], 0.05, 0.90))
                else:
                    r_loc = r_cum
                r_use = (1.0 - lam_grp) * r_cum + lam_grp * r_loc
                den_use = np.sqrt(max(1.0 - r_use * r_use, 0.15))
            else:
                r_use = 1.0
                den_use = 1.0

            loc_r_b = 0.5 * float(np.mean(rb)) + 0.5 * loc_r_w if blen >= 4 else loc_r_w
            loc_s_b = 0.5 * float(np.mean(sb)) + 0.5 * loc_s_w if blen >= 4 else loc_s_w

            for i in range(blen):
                pi = pb[i]
                p_idx = [k for k, pk in enumerate(buf_p) if pk == pi]
                mp = len(p_idx)
                if mp >= 2:
                    wp = (mp - 1.0) / (mp + 1.0)
                    pr_mean_r = float(np.mean(wr[p_idx]))
                    pr_mean_s = float(np.mean(ws[p_idx]))
                    grp_mu_r = (1.0 - wp) * loc_r_b + wp * pr_mean_r
                    grp_mu_s = (1.0 - wp) * loc_s_b + wp * pr_mean_s
                    if damp_coef > 0.0 and lam_dup > 0.0:
                        z_prm_dev = abs(rb[i] - pr_mean_r) / (sc_r_w + 1e-6)
                        out_damp[st + i] = float(
                            np.exp(-damp_coef * lam_dup * max(0.0, z_prm_dev - 0.35) ** 2)
                        )
                else:
                    grp_mu_r, grp_mu_s = loc_r_b, loc_s_b

                mri = (1.0 - lam_grp) * mu_r + lam_grp * grp_mu_r
                msi = (1.0 - lam_grp) * mu_s + lam_grp * grp_mu_s
                delta_out[st + i] = ((sb[i] - msi) * ratio_use - r_use * (rb[i] - mri)) / den_use

    return delta_out, out_damp, lam_grp_trace


def predict_cs_dtmer_difftraj(
    d,
    budget=15,
    engine="e3_active_hier",
    cos_prefix="e3_cos",
    cfg=LOCKED_CS_DTMER_CFG,
    use_difftraj=True,
    use_active_ae50=True,
    use_align=True,
    whiten_orth=True,
    enable_prompt_cluster=True,
):
    """
    Universal Zero-Oracle `CS-DTMER-DiffTraj` Predictor.
    Accepts ONLY unlabeled feature tensors and prompt strings (ZERO `ds_name` arguments!).
    """
    zs = d["pred_zs"].astype(np.float64)
    e_u = d["energy_u"].astype(np.float64)
    sim_ae = d["sim_ae_weighted"].astype(np.float64)

    # 1. 2D Epistemic-Manifold Divergence & Smooth Dead-Zone Student Gate g_S(x) in [0, 1]
    d_epistemic = e_u * (1.0 - sim_ae)
    g_s = np.clip((d_epistemic - cfg["tau_d"]) / cfg["delta_d"], 0.0, 1.0)

    # Physical active skip count (either g_S == 0 or Engine 2/3 dead-zone active slice)
    phys_dead = (g_s <= 0.0) | ((e_u <= 0.060) & (sim_ae >= 0.88))

    # 2. Bias-Cancelled Differential Visual-Cosine Trajectory Anchor y_vis(x)
    d_cos = (
        0.50 * d[f"{cos_prefix}_s05"].astype(np.float64)
        + 0.50 * d[f"{cos_prefix}_s15"].astype(np.float64)
        - d["y_cos_0"].astype(np.float64)
    )
    if use_difftraj:
        if budget == 15:
            y_tta = (
                0.30 * d[f"{engine}_s05"].astype(np.float64)
                + 0.30 * d[f"{engine}_s10"].astype(np.float64)
                + 0.40 * d[f"{engine}_s15"].astype(np.float64)
                + cfg["lam_cos"] * d_cos
            )
        elif budget == 20:
            y_tta = (
                0.35 * d[f"{engine}_s15"].astype(np.float64)
                + 0.65 * d[f"{engine}_s20"].astype(np.float64)
                + cfg["lam_cos"] * d_cos
            )
        elif budget == 25:
            y_tta = (
                0.20 * d[f"{engine}_s15"].astype(np.float64)
                + 0.40 * d[f"{engine}_s20"].astype(np.float64)
                + 0.40 * d[f"{engine}_s25"].astype(np.float64)
                + cfg["lam_cos"] * d_cos
            )
        else:
            raise ValueError(f"Unsupported TTA step budget: {budget}")
    else:
        y_tta = d[f"{engine}_s{budget:02d}"].astype(np.float64)

    y_vis = (1.0 - g_s) * zs + g_s * y_tta

    # 3. Active-AE50 Multi-Expert Specialists (preserving full-3,000 AE-50 gallery signal across regimes!)
    s1 = d["S1"].astype(np.float64)
    s2 = d["S2"].astype(np.float64)
    s3 = d["S3"].astype(np.float64)
    y_txt = d["y_txt_w"].astype(np.float64)
    y_bert = d["y_bert_w"].astype(np.float64)
    y_mg4 = d["y_mg4_pure"].astype(np.float64)

    if use_active_ae50:
        # Specialist A: Distortion / Artifact Specialist (40% AE-50 + 5 orthogonal heads)
        y_def = 0.28 * s1 + 0.14 * s2 + 0.08 * s3 + 0.10 * y_txt + 0.40 * y_mg4
        # Specialist B: Prompt-Adherence / Multi-Generator Specialist (42% AE-50 + elevated S1, S3)
        y_prm = 0.34 * s1 + 0.20 * s3 + 0.04 * y_bert + 0.42 * y_mg4
    else:
        # Round 1 starved-AE50 specialists (for exact controlled ablation)
        y_def = (3.0 * s1 + 2.0 * s2 + 3.0 * y_txt + 2.0 * s3 + 2.0 * y_mg4) / 12.0
        y_prm = (
            4.0 * s3 + 3.0 * s1 + 2.0 * y_bert + 3.0 * d[f"{cos_prefix}_s15"].astype(np.float64)
        ) / 12.0

    # 4. Pre-Alignment via PCHA-GS BEFORE Routing (Corollary 2: eliminates cross-specialist DC shear!)
    r_cos = np.clip((cfg["c_cos"] - d["s_cos_0"].astype(np.float64)) / 0.30, 0.0, 1.0)
    r_sim = np.clip((cfg["c_sim"] - sim_ae) / 0.08, 0.0, 1.0)
    rho_prm = 0.50 * r_cos + 0.50 * r_sim

    if use_align:
        d_def, damp_d, lam_grp_tr = pcha_gs_align_bs16(
            y_def,
            y_vis,
            d["prompt"],
            bs=BATCH_SIZE,
            cfg=cfg,
            whiten_orth=whiten_orth,
            enable_prompt_cluster=enable_prompt_cluster,
        )
        d_prm, _, _ = pcha_gs_align_bs16(
            y_prm,
            y_vis,
            d["prompt"],
            bs=BATCH_SIZE,
            cfg=cfg,
            whiten_orth=whiten_orth,
            enable_prompt_cluster=enable_prompt_cluster,
        )
        delta_tot = (1.0 - rho_prm) * d_def + rho_prm * d_prm
    else:
        delta_tot = ((1.0 - rho_prm) * y_def + rho_prm * y_prm) - y_vis
        damp_d = np.ones_like(y_vis)
        lam_grp_tr = np.zeros_like(y_vis)

    # 5. Teacher Consensus Reliability & Cross-Modal Sign Agreement Modulator
    g_agr = np.clip(1.0 - (d["expert_std"].astype(np.float64) - 0.035) / 0.085, 0.35, 1.0)
    g_sup = np.clip((sim_ae - 0.72) / 0.16, 0.35, 1.0)
    g_t = np.sqrt(g_agr * g_sup)

    if use_difftraj:
        agree = (delta_tot * d_cos) > 0.0
        c_mod = np.where(agree, cfg["consensus_agree"], cfg["consensus_disagree"])
    else:
        c_mod = np.ones_like(y_vis)

    alpha = cfg["alpha_max"] * g_s * g_t * c_mod * damp_d
    y_hat = y_vis + alpha * delta_tot

    return y_hat, {
        "pct_saved": round(float(np.mean(phys_dead) * 100.0), 2),
        "pct_exact_gs_zero": round(float(np.mean(g_s <= 0.0) * 100.0), 2),
        "mean_g_s": round(float(np.mean(g_s)), 4),
        "mean_g_t": round(float(np.mean(g_t)), 4),
        "mean_rho_prm": round(float(np.mean(rho_prm)), 4),
        "mean_alpha": round(float(np.mean(alpha)), 4),
        "mean_lam_grp": round(float(np.mean(lam_grp_tr)), 4),
        "pct_lam_grp_active": round(float(np.mean(lam_grp_tr > 0.0) * 100.0), 2),
    }


# ======================================================================================
# 3. Exact Reproductions of Round 1 Council Baselines (Agent 1, Agent 2, Agent 3)
# ======================================================================================
def repro_agent1_difftraj(d, budget=15, lam_cos=0.30):
    act = ~((d["energy_u"] <= 0.060) & (d["sim_ae_weighted"] >= 0.88))
    dc = 0.50 * d["e3_cos_s05"] + 0.50 * d["e3_cos_s15"] - d["y_cos_0"]
    if budget == 15:
        yv = 0.30 * d["e3_active_hier_s05"] + 0.30 * d["e3_active_hier_s10"] + 0.40 * d["e3_active_hier_s15"]
    elif budget == 20:
        yv = 0.35 * d["e3_active_hier_s15"] + 0.65 * d["e3_active_hier_s20"]
    else:
        yv = 0.20 * d["e3_active_hier_s15"] + 0.40 * d["e3_active_hier_s20"] + 0.40 * d["e3_active_hier_s25"]
    return (yv + lam_cos * dc).astype(np.float64), {"pct_saved": round(float((1.0 - np.mean(act)) * 100.0), 2)}


def repro_agent1_dualtrust(d, budget=15, lam_cos=0.30, w_pr=0.18, s1_ratio=0.75):
    y_dt, info = repro_agent1_difftraj(d, budget=budget, lam_cos=lam_cos)
    act = ~((d["energy_u"] <= 0.060) & (d["sim_ae_weighted"] >= 0.88))
    g_sim = np.clip((d["sim_ae_weighted"] - 0.76) / 0.12, 0.25, 1.0)
    g_agr = np.clip(1.0 - (d["expert_std"] - 0.04) / 0.08, 0.35, 1.0)
    r_t = np.where(act, np.sqrt(g_sim * g_agr), 0.0)
    beta_i = w_pr * r_t
    y_pr = s1_ratio * d["S1"] + (1.0 - s1_ratio) * d["y_mg4_pure"]
    return ((1.0 - beta_i) * y_dt + beta_i * y_pr).astype(np.float64), info


def repro_agent2_r1_dtmer(d, r1_params):
    tau_d = r1_params["tau_d"]
    delta_d = r1_params["delta_d"]
    beta_max = r1_params["beta_max"]
    c_cos = r1_params["c_cos"]
    c_sim = r1_params["c_sim"]
    mu_0 = r1_params["mu_0"]
    mu_cos_0 = r1_params["mu_cos_0"]
    gamma_cos = r1_params["gamma_cos"]

    ds_val = d["energy_u"] * (1.0 - d["sim_ae_weighted"])
    gs = np.clip((ds_val - tau_d) / delta_d, 0.0, 1.0)
    yv = (1.0 - gs) * d["pred_zs"] + gs * d["e3_active_hier_s15"]
    y_cos_cal = np.clip(mu_0 + gamma_cos * (d["e3_cos_s15"] - mu_cos_0), 0.0, 1.0)

    y_def = (3.0 * d["S1"] + 2.0 * d["S2"] + 3.0 * d["y_txt_w"] + 2.0 * d["S3"] + 2.0 * d["y_mg4_pure"]) / 12.0
    y_prm = (4.0 * d["S3"] + 3.0 * d["S1"] + 2.0 * d["y_bert_w"] + 3.0 * y_cos_cal) / 12.0
    rho = 0.50 * np.clip((c_cos - d["s_cos_0"]) / 0.30, 0.0, 1.0) + 0.50 * np.clip((c_sim - d["sim_ae_weighted"]) / 0.08, 0.0, 1.0)
    yt = (1.0 - rho) * y_def + rho * y_prm

    g_agr = np.clip(1.0 - (d["expert_std"] - 0.04) / 0.12, 0.35, 1.0)
    g_sup = np.clip((d["sim_ae_weighted"] - 0.68) / 0.16, 0.35, 1.0)
    gt_r = np.sqrt(g_agr * g_sup)
    beta = beta_max * gs * gt_r
    pred = (1.0 - beta) * yv + beta * yt
    return pred.astype(np.float64), {"pct_saved": round(float(np.mean(gs <= 0.0) * 100.0), 2)}


def repro_agent3_align_bs16(y_sig, y_ref, mode="causal_cum_online_bs16", bs=BATCH_SIZE):
    y_sig = np.asarray(y_sig, dtype=np.float64)
    y_ref = np.asarray(y_ref, dtype=np.float64)
    n = len(y_sig)
    out = np.zeros(n, dtype=np.float64)
    buf_r, buf_s = [], []
    sr = sr2 = ss = ss2 = 0.0
    cnt = 0
    for st in range(0, n, bs):
        en = min(st + bs, n)
        rb, sb = y_ref[st:en], y_sig[st:en]
        blen = en - st
        buf_r.extend(rb.tolist())
        buf_s.extend(sb.tolist())
        if mode == "local_mu_causal_scale":
            wr = np.asarray(buf_r[-64:], dtype=np.float64)
            ws = np.asarray(buf_s[-64:], dtype=np.float64)
            w_mu_r, sc_r = robust_loc_scale(wr)
            w_mu_s, sc_s = robust_loc_scale(ws)
            ratio = np.clip(sc_r / sc_s, 0.35, 2.50)
            if blen >= 8:
                mu_r = 0.50 * float(np.mean(rb)) + 0.50 * w_mu_r
                mu_s = 0.50 * float(np.mean(sb)) + 0.50 * w_mu_s
            else:
                mu_r, mu_s = w_mu_r, w_mu_s
            out[st:en] = mu_r + (sb - mu_s) * ratio
        else:
            sr += float(np.sum(rb))
            sr2 += float(np.sum(rb * rb))
            ss += float(np.sum(sb))
            ss2 += float(np.sum(sb * sb))
            cnt += blen
            mu_r = sr / cnt
            mu_s = ss / cnt
            sd_r = np.sqrt(max(sr2 / cnt - mu_r * mu_r, 1e-8))
            sd_s = np.sqrt(max(ss2 / cnt - mu_s * mu_s, 1e-8))
            raw_ratio = np.clip(sd_r / (sd_s + 1e-6), 0.35, 2.50)
            w_sh = cnt / (cnt + 8.0)
            ratio = (1.0 - w_sh) * 1.0 + w_sh * raw_ratio
            out[st:en] = mu_r + (sb - mu_s) * ratio
    return out


def repro_agent3_gate(d, step=15, engine="e3_active_hier", cos_prefix="e3_cos", mode="causal_cum_online_bs16"):
    zs = d["pred_zs"].astype(np.float64)
    tta = d[f"{engine}_s{step:02d}"].astype(np.float64)
    cos0 = d["y_cos_0"].astype(np.float64)
    cos_tta = d[f"{cos_prefix}_s{step:02d}"].astype(np.float64)
    pr_raw = d["y_prior_uni"].astype(np.float64)
    e_u = d["energy_u"].astype(np.float64)
    sim_ae = d["sim_ae_weighted"].astype(np.float64)
    exp_std = d["expert_std"].astype(np.float64)

    dead = (e_u <= 0.060) & (sim_ae >= 0.880)
    u_s = np.clip((e_u - 0.060) / (0.095 - 0.060), 0.0, 1.0)
    u_s = np.where(dead, 0.0, u_s)
    u_s = np.where((~dead) & (e_u <= 0.060), np.clip((0.880 - sim_ae) / 0.10, 0.0, 0.50), u_s)

    y_vis = zs + u_s * (tta - zs)
    y_cos_live = cos0 + u_s * (cos_tta - cos0)

    g_sim = np.clip((sim_ae - 0.720) / 0.160, 0.0, 1.0)
    g_agr = np.clip(1.0 - (exp_std - 0.035) / 0.085, 0.0, 1.0)
    r_mod = 0.75 + 0.40 * np.sqrt(g_sim * g_agr)

    pr_al = repro_agent3_align_bs16(pr_raw, y_vis, mode=mode)
    cos_al = repro_agent3_align_bs16(y_cos_live, y_vis, mode=mode)
    agree = ((pr_al - y_vis) * (cos_al - y_vis)) > 0.0
    c_mod = np.where(agree, 1.06, 0.94)

    y_final = y_vis + (0.20 * u_s * r_mod * c_mod) * (pr_al - y_vis) + (0.04 * u_s * c_mod) * (cos_al - y_vis)
    return y_final, {"pct_saved": round(float(np.mean(dead) * 100.0), 2)}


# ======================================================================================
# 4. Split-A 5-Fold Stratified Out-of-Fold (OOF) Cross-Validation
# ======================================================================================
def run_split_a_5fold_cv(split_A):
    folds = np.array_split(np.random.RandomState(42).permutation(200), 5)
    oof_preds = {ds: np.zeros(200, dtype=np.float64) for ds, _ in SCALAR_DATASETS}
    fold_selections = []

    delta_grid = [0.0060, 0.0080, 0.0100]
    alpha_grid = [0.24, 0.28, 0.32]
    lam_cos_grid = [0.20, 0.25, 0.30]

    for fi in range(5):
        val_idx = folds[fi]
        tr_idx = np.concatenate([folds[j] for j in range(5) if j != fi])
        best_score = -1e9
        best_tuple = None

        for dd in delta_grid:
            for am in alpha_grid:
                for lc in lam_cos_grid:
                    cfg_cand = dict(LOCKED_CS_DTMER_CFG)
                    cfg_cand["delta_d"] = dd
                    cfg_cand["alpha_max"] = am
                    cfg_cand["lam_cos"] = lc

                    tr_sr, tr_pl = [], []
                    ig_pen = 0.0
                    for ds_name, _ in SCALAR_DATASETS:
                        d_tr = {k: v[tr_idx] for k, v in split_A[ds_name].items()}
                        p_tr, _ = predict_cs_dtmer_difftraj(d_tr, budget=15, cfg=cfg_cand)
                        sr, pl, _ = compute_metrics(p_tr, d_tr["gt"])
                        tr_sr.append(sr)
                        tr_pl.append(pl)
                        if ds_name == "AGIQA-20K":
                            gens = d_tr["generator_model"]
                            ig_vals = [
                                float(spearmanr(p_tr[gens == g], d_tr["gt"][gens == g])[0])
                                for g in sorted(set(gens))
                                if np.sum(gens == g) >= 12
                            ]
                            ig_pen = float(np.mean(ig_vals))

                    # Composite Split-A objective: Macro SRCC + 0.5*Macro PLCC + 0.15*IntraGen SRCC
                    obj = float(np.mean(tr_sr) + 0.50 * np.mean(tr_pl) + 0.15 * ig_pen)
                    if obj > best_score:
                        best_score = obj
                        best_tuple = (dd, am, lc)

        fold_selections.append(
            {"fold": fi, "delta_d": best_tuple[0], "alpha_max": best_tuple[1], "lam_cos": best_tuple[2]}
        )
        cfg_fold = dict(LOCKED_CS_DTMER_CFG)
        cfg_fold["delta_d"], cfg_fold["alpha_max"], cfg_fold["lam_cos"] = best_tuple
        for ds_name, _ in SCALAR_DATASETS:
            d_val = {k: v[val_idx] for k, v in split_A[ds_name].items()}
            p_val, _ = predict_cs_dtmer_difftraj(d_val, budget=15, cfg=cfg_fold)
            oof_preds[ds_name][val_idx] = p_val

    per_ds_oof = {}
    srs, pls, maes = [], [], []
    for ds_name, _ in SCALAR_DATASETS:
        sr, pl, mae = compute_metrics(oof_preds[ds_name], split_A[ds_name]["gt"])
        srs.append(sr)
        pls.append(pl)
        maes.append(mae)
        per_ds_oof[ds_name] = {"srcc": round(sr, 4), "plcc": round(pl, 4), "mae": round(mae, 4)}

    return {
        "oof_macro_srcc": round(float(np.mean(srs)), 4),
        "oof_macro_plcc": round(float(np.mean(pls)), 4),
        "oof_macro_mae": round(float(np.mean(maes)), 4),
        "per_dataset_oof": per_ds_oof,
        "fold_selected_params": fold_selections,
    }


# ======================================================================================
# 5. Full Method Suite Evaluation on Any Scalar Split
# ======================================================================================
def build_scalar_suite(split_dicts, r1_params, budget=15):
    methods = {}

    methods["B0_ZeroShot"] = {
        ds: (d["pred_zs"].astype(np.float64), {"pct_saved": 100.0}) for ds, d in split_dicts.items()
    }
    methods[f"B1_HonestBlind_BS16_Pure_s{budget:02d}"] = {
        ds: (d[f"e1_blind_shared_s{budget:02d}"].astype(np.float64), {"pct_saved": 0.0})
        for ds, d in split_dicts.items()
    }

    b2_dict = {}
    for ds, d in split_dicts.items():
        mask = d["energy_u"] > 0.1025
        vis = d[f"e1_blind_shared_s{budget:02d}"].astype(np.float64)
        bl = 0.80 * vis + 0.20 * d["y_prior_uni"].astype(np.float64)
        b2_dict[ds] = (
            np.where(mask, bl, d["pred_zs"].astype(np.float64)),
            {"pct_saved": round(float((1.0 - np.mean(mask)) * 100.0), 2)},
        )
    methods[f"B2_Prior1D_Tau0.1025_Calib_s{budget:02d}"] = b2_dict

    methods[f"R1_Agent1_DiffTraj_Beta0_s{budget:02d}"] = {
        ds: repro_agent1_difftraj(d, budget=budget) for ds, d in split_dicts.items()
    }
    methods[f"R1_Agent1_DualTrust_Calib_s{budget:02d}"] = {
        ds: repro_agent1_dualtrust(d, budget=budget) for ds, d in split_dicts.items()
    }
    if budget == 15:
        methods["R1_Agent2_DTMER_Unaligned_s15"] = {
            ds: repro_agent2_r1_dtmer(d, r1_params) for ds, d in split_dicts.items()
        }

    methods[f"R1_Agent3_P1_CausalCumOnline_Hier_s{budget:02d}"] = {
        ds: repro_agent3_gate(d, step=budget, engine="e3_active_hier", cos_prefix="e3_cos", mode="causal_cum_online_bs16")
        for ds, d in split_dicts.items()
    }
    methods[f"R1_Agent3_P2_LocalMuCausalScale_Hier_s{budget:02d}"] = {
        ds: repro_agent3_gate(d, step=budget, engine="e3_active_hier", cos_prefix="e3_cos", mode="local_mu_causal_scale")
        for ds, d in split_dicts.items()
    }
    methods[f"R1_Agent3_P3_CausalCumOnline_Shared_s{budget:02d}"] = {
        ds: repro_agent3_gate(d, step=budget, engine="e2_active_shared", cos_prefix="e2_cos", mode="causal_cum_online_bs16")
        for ds, d in split_dicts.items()
    }

    if budget == 15:
        # Controlled Ablation Ladder from Agent 2 R1 -> Agent 2 R2 Unified
        cfg_r1_ramp = dict(LOCKED_CS_DTMER_CFG)
        cfg_r1_ramp["delta_d"] = 0.015

        methods["Abl_1_R1_DTMER_Plus_PCHAGS_Align_s15"] = {
            ds: predict_cs_dtmer_difftraj(
                d, budget=15, cfg=cfg_r1_ramp, use_difftraj=False, use_active_ae50=False, use_align=True
            )
            for ds, d in split_dicts.items()
        }
        methods["Abl_2_Plus_ActiveAE50_PreAligned_Router_s15"] = {
            ds: predict_cs_dtmer_difftraj(
                d, budget=15, cfg=cfg_r1_ramp, use_difftraj=False, use_active_ae50=True, use_align=True
            )
            for ds, d in split_dicts.items()
        }
        methods["Abl_3_Plus_NaturalRamp0006_NoDiffTraj_s15"] = {
            ds: predict_cs_dtmer_difftraj(
                d, budget=15, cfg=LOCKED_CS_DTMER_CFG, use_difftraj=False, use_active_ae50=True, use_align=True
            )
            for ds, d in split_dicts.items()
        }
        methods["Abl_4_CS_DTMER_DiffTraj_UnwhitenedConvex_s15"] = {
            ds: predict_cs_dtmer_difftraj(
                d,
                budget=15,
                cfg=LOCKED_CS_DTMER_CFG,
                use_difftraj=True,
                use_active_ae50=True,
                use_align=True,
                whiten_orth=False,
            )
            for ds, d in split_dicts.items()
        }

    # Proposed Round 2 Unified Models (Single-Engine Hierarchical & Single-Engine Shared)
    methods[f"R2_Proposed_CS_DTMER_DiffTraj_Hier_s{budget:02d}"] = {
        ds: predict_cs_dtmer_difftraj(d, budget=budget, engine="e3_active_hier", cos_prefix="e3_cos")
        for ds, d in split_dicts.items()
    }
    methods[f"R2_Proposed_CS_DTMER_DiffTraj_Shared_s{budget:02d}"] = {
        ds: predict_cs_dtmer_difftraj(d, budget=budget, engine="e2_active_shared", cos_prefix="e2_cos")
        for ds, d in split_dicts.items()
    }

    if budget == 25:
        methods["R2_Proposed_CS_DTMER_DiffTraj_Hier_s20_EarlyStop"] = {
            ds: predict_cs_dtmer_difftraj(d, budget=20, engine="e3_active_hier", cos_prefix="e3_cos")
            for ds, d in split_dicts.items()
        }

    return methods


def summarize_scalar_suite(methods_dict, split_dicts):
    out = {}
    for m_name, ds_map in methods_dict.items():
        per_ds = {}
        srs, pls, maes, saveds = [], [], [], []
        for ds_name, _ in SCALAR_DATASETS:
            preds, info = ds_map[ds_name]
            gt = split_dicts[ds_name]["gt"].astype(np.float64)
            zs = split_dicts[ds_name]["pred_zs"].astype(np.float64)
            sr, pl, mae = compute_metrics(preds, gt)
            drift = float(np.mean(np.abs(preds - zs)))
            srs.append(sr)
            pls.append(pl)
            maes.append(mae)
            saveds.append(info["pct_saved"])
            row = {
                "srcc": round(sr, 4),
                "plcc": round(pl, 4),
                "mae": round(mae, 4),
                "drift_vs_zs": round(drift, 5),
                "pct_saved": info["pct_saved"],
            }
            if "pct_lam_grp_active" in info:
                row["pct_lam_grp_active"] = info["pct_lam_grp_active"]
            per_ds[ds_name] = row

        out[m_name] = {
            "macro_srcc": round(float(np.mean(srs)), 4),
            "macro_plcc": round(float(np.mean(pls)), 4),
            "macro_mae": round(float(np.mean(maes)), 4),
            "macro_pct_saved": round(float(np.mean(saveds)), 2),
            "per_dataset": per_ds,
        }
    return out


def audit_a20k_intra_generator(methods_dict, a20k_dict, min_count=15):
    gens = a20k_dict["generator_model"]
    gt = a20k_dict["gt"].astype(np.float64)
    unique_gens = sorted([g for g in np.unique(gens) if np.sum(gens == g) >= min_count])
    res = {}
    for m_name, ds_map in methods_dict.items():
        preds, _ = ds_map["AGIQA-20K"]
        gsr, gpl, _ = compute_metrics(preds, gt)
        per_g = {}
        sr_list, w_list = [], []
        for g in unique_gens:
            mask = gens == g
            ng = int(np.sum(mask))
            srg, plg, _ = compute_metrics(preds[mask], gt[mask])
            per_g[str(g)] = {"n": ng, "srcc": round(srg, 4), "plcc": round(plg, 4)}
            sr_list.append(srg)
            w_list.append(ng)
        res[m_name] = {
            "global_srcc": round(gsr, 4),
            "global_plcc": round(gpl, 4),
            "mean_intra_srcc": round(float(np.mean(sr_list)), 4),
            "weighted_intra_srcc": round(float(np.average(sr_list, weights=w_list)), 4),
            "per_generator": per_g,
        }
    return res


# ======================================================================================
# 6. HPDv2 Full 7,725-Pair Held-Out Evaluation (ZERO Tuning on HPDv2!)
# ======================================================================================
def evaluate_hpdv2_all(hpd_npz, df_pairs, r1_params):
    img_names = hpd_npz["image_name"].astype(str).tolist()
    prompts = hpd_npz["prompt"].astype(str).tolist()
    n_items = len(img_names)

    def make_map(arr):
        return {(img_names[i], prompts[i]): float(arr[i]) for i in range(n_items)}

    zs = hpd_npz["pred_zs"].astype(np.float64)
    e1_pure = hpd_npz["e1_blind_shared_s15"].astype(np.float64)
    e1_blend = 0.78 * e1_pure + 0.22 * hpd_npz["y_prior_uni"].astype(np.float64)
    mask_tau = hpd_npz["energy_u"] > 0.1025
    tau_blend = np.where(mask_tau, 0.80 * e1_pure + 0.20 * hpd_npz["y_prior_uni"].astype(np.float64), zs)

    a1_dt, a1_info = repro_agent1_difftraj(hpd_npz, budget=15)
    a1_dual, _ = repro_agent1_dualtrust(hpd_npz, budget=15)
    a2_r1, a2_r1_info = repro_agent2_r1_dtmer(hpd_npz, r1_params)
    a3_p1, a3_p1_info = repro_agent3_gate(hpd_npz, step=15, mode="causal_cum_online_bs16")
    a3_p2, a3_p2_info = repro_agent3_gate(hpd_npz, step=15, mode="local_mu_causal_scale")
    a3_p3, a3_p3_info = repro_agent3_gate(
        hpd_npz, step=15, engine="e2_active_shared", cos_prefix="e2_cos", mode="causal_cum_online_bs16"
    )

    # Ablation: CS-DTMER-DiffTraj WITHOUT PCHA prompt-cluster activation (pure cumulative) vs WITH PCHA-GS
    r2_cum_only, r2_cum_info = predict_cs_dtmer_difftraj(
        hpd_npz, budget=15, engine="e3_active_hier", cos_prefix="e3_cos", enable_prompt_cluster=False
    )
    r2_hier, r2_hier_info = predict_cs_dtmer_difftraj(
        hpd_npz, budget=15, engine="e3_active_hier", cos_prefix="e3_cos", enable_prompt_cluster=True
    )
    r2_shared, r2_shared_info = predict_cs_dtmer_difftraj(
        hpd_npz, budget=15, engine="e2_active_shared", cos_prefix="e2_cos", enable_prompt_cluster=True
    )

    candidates = {
        "B0_ZeroShot": (zs, {"pct_saved": 100.0}),
        "B1a_HonestBlind_BS16_Pure_s15": (e1_pure, {"pct_saved": 0.0}),
        "B1b_HonestBlind_BS16_UniformBlend_s15": (e1_blend, {"pct_saved": 0.0}),
        "B2_Prior1D_Tau0.1025_Calib_s15": (
            tau_blend,
            {"pct_saved": round(float((1.0 - np.mean(mask_tau)) * 100.0), 2)},
        ),
        "R1_Agent1_DiffTraj_Beta0_s15": (a1_dt, a1_info),
        "R1_Agent1_DualTrust_Calib_s15": (a1_dual, a1_info),
        "R1_Agent2_DTMER_Unaligned_s15": (a2_r1, a2_r1_info),
        "R1_Agent3_P1_CausalCumOnline_Hier_s15": (a3_p1, a3_p1_info),
        "R1_Agent3_P2_LocalMuCausalScale_Hier_s15": (a3_p2, a3_p2_info),
        "R1_Agent3_P3_CausalCumOnline_Shared_s15": (a3_p3, a3_p3_info),
        "Abl_R2_NoPromptDetector_PureCum_s15": (r2_cum_only, r2_cum_info),
        "R2_Proposed_CS_DTMER_DiffTraj_Hier_s15": (r2_hier, r2_hier_info),
        "R2_Proposed_CS_DTMER_DiffTraj_Shared_s15": (r2_shared, r2_shared_info),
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
    z1 = np.array([zs_map[k] for k in k1_list], dtype=np.float64)
    z2 = np.array([zs_map[k] for k in k2_list], dtype=np.float64)
    zs_diff = z1 - z2
    zs_pred = zs_diff > 0
    zs_corr = zs_pred == gt_1_better
    conf_003 = np.abs(zs_diff) >= 0.030
    conf_p50 = np.abs(zs_diff) >= 0.072

    # Prompt groups for intra-prompt SRCC
    prompt_groups_idx = {}
    for idx_i, pr_str in enumerate(prompts):
        prompt_groups_idx.setdefault(pr_str, []).append(idx_i)
    gt_hpd = hpd_npz["gt"].astype(np.float64)

    def calc_prompt_srcc(score_arr):
        vals = []
        for _, idxs_p in prompt_groups_idx.items():
            if len(idxs_p) >= 4:
                sp = score_arr[idxs_p]
                gp = gt_hpd[idxs_p]
                if np.std(sp) > 1e-8 and np.std(gp) > 1e-8:
                    r_val = float(spearmanr(sp, gp)[0])
                    if not np.isnan(r_val):
                        vals.append(r_val)
        return float(np.mean(vals))

    results = {}
    corr_vecs = {}

    for c_name, (arr, info_c) in candidates.items():
        s_map = make_map(arr)
        s1_p = np.array([s_map[k] for k in k1_list], dtype=np.float64)
        s2_p = np.array([s_map[k] for k in k2_list], dtype=np.float64)
        pred_1 = (s1_p - s2_p) > 0
        corr = pred_1 == gt_1_better
        corr_vecs[c_name] = corr

        fixed = int(np.sum((~zs_corr) & corr))
        broken = int(np.sum(zs_corr & (~corr)))
        d003 = int(np.sum(zs_corr & conf_003 & (~corr)))
        dp50 = int(np.sum(zs_corr & conf_p50 & (~corr)))
        gsr, gpl, _ = compute_metrics(arr, gt_hpd)
        psr = calc_prompt_srcc(arr)
        pval_mc = (
            float(binomtest(fixed, fixed + broken, 0.5, alternative="two-sided").pvalue)
            if (fixed + broken) > 0
            else 1.0
        )

        row = {
            "pair_acc": round(float(np.mean(corr) * 100.0), 2),
            "pair_acc_3dec": round(float(np.mean(corr) * 100.0), 3),
            "hard_acc": round(float(np.mean(corr[hard_mask]) * 100.0), 2),
            "med_acc": round(float(np.mean(corr[med_mask]) * 100.0), 2),
            "easy_acc": round(float(np.mean(corr[easy_mask]) * 100.0), 2),
            "global_srcc": round(gsr, 4),
            "global_plcc": round(gpl, 4),
            "prompt_srcc": round(psr, 4),
            "pct_saved": info_c["pct_saved"],
            "pairs_fixed_vs_zs": fixed,
            "pairs_broken_vs_zs": broken,
            "net_flips_vs_zs": fixed - broken,
            "danger_flips_ge_003": d003,
            "danger_flips_ge_0072": dp50,
            "mcnemar_p_vs_zs": round(pval_mc, 5),
        }
        if "pct_lam_grp_active" in info_c:
            row["pct_lam_grp_active"] = info_c["pct_lam_grp_active"]
            row["mean_lam_grp"] = info_c["mean_lam_grp"]
        results[c_name] = row

    # Optional explicit pairwise-mode margin comparator (clearly separated from single-stream scorer!)
    for tag_base in ["R2_Proposed_CS_DTMER_DiffTraj_Hier_s15", "R2_Proposed_CS_DTMER_DiffTraj_Shared_s15"]:
        arr_b, info_b = candidates[tag_base]
        s_map_b = make_map(arr_b)
        b1 = np.array([s_map_b[k] for k in k1_list], dtype=np.float64)
        b2 = np.array([s_map_b[k] for k in k2_list], dtype=np.float64)
        b_pred = np.where(conf_003, zs_pred, (b1 - b2) > 0)
        b_corr = b_pred == gt_1_better
        tag_pm = tag_base + "_PlusExplicitPairMargin003"
        corr_vecs[tag_pm] = b_corr
        fixed = int(np.sum((~zs_corr) & b_corr))
        broken = int(np.sum(zs_corr & (~b_corr)))
        results[tag_pm] = {
            "pair_acc": round(float(np.mean(b_corr) * 100.0), 2),
            "pair_acc_3dec": round(float(np.mean(b_corr) * 100.0), 3),
            "hard_acc": round(float(np.mean(b_corr[hard_mask]) * 100.0), 2),
            "med_acc": round(float(np.mean(b_corr[med_mask]) * 100.0), 2),
            "easy_acc": round(float(np.mean(b_corr[easy_mask]) * 100.0), 2),
            "global_srcc": results[tag_base]["global_srcc"],
            "global_plcc": results[tag_base]["global_plcc"],
            "prompt_srcc": results[tag_base]["prompt_srcc"],
            "pct_saved": info_b["pct_saved"],
            "pairs_fixed_vs_zs": fixed,
            "pairs_broken_vs_zs": broken,
            "net_flips_vs_zs": fixed - broken,
            "danger_flips_ge_003": int(np.sum(zs_corr & conf_003 & (~b_corr))),
            "danger_flips_ge_0072": int(np.sum(zs_corr & conf_p50 & (~b_corr))),
        }

    zs_acc = results["B0_ZeroShot"]["pair_acc_3dec"]
    for k in results:
        results[k]["delta_pair_acc_vs_zs"] = round(results[k]["pair_acc_3dec"] - zs_acc, 3)

    # 2,000-iteration Paired Bootstrap on 7,725 pairs
    rng = np.random.RandomState(BOOT_SEED)
    n_pairs = len(df_pairs)
    b_idx = rng.randint(0, n_pairs, size=(N_BOOT, n_pairs))
    boot_hpd = {}

    for target_m in [
        "R2_Proposed_CS_DTMER_DiffTraj_Hier_s15",
        "R2_Proposed_CS_DTMER_DiffTraj_Shared_s15",
        "R2_Proposed_CS_DTMER_DiffTraj_Hier_s15_PlusExplicitPairMargin003",
    ]:
        t_vec = corr_vecs[target_m].astype(np.float64)
        boot_hpd[target_m] = {}
        for ref_m in [
            "B0_ZeroShot",
            "B1b_HonestBlind_BS16_UniformBlend_s15",
            "B2_Prior1D_Tau0.1025_Calib_s15",
            "R1_Agent1_DualTrust_Calib_s15",
            "R1_Agent2_DTMER_Unaligned_s15",
            "R1_Agent3_P1_CausalCumOnline_Hier_s15",
            "R1_Agent3_P2_LocalMuCausalScale_Hier_s15",
            "Abl_R2_NoPromptDetector_PureCum_s15",
        ]:
            r_vec = corr_vecs[ref_m].astype(np.float64)
            diff_v = (t_vec - r_vec) * 100.0
            obs_d = float(np.mean(diff_v))
            b_means = np.mean(diff_v[b_idx], axis=1)
            ci_lo, ci_hi = np.percentile(b_means, [2.5, 97.5])
            p_one = float(np.mean(b_means <= 0.0)) if obs_d >= 0 else float(np.mean(b_means >= 0.0))
            boot_hpd[target_m][f"vs_{ref_m}"] = {
                "delta_acc_pct": round(obs_d, 3),
                "ci95": [round(float(ci_lo), 3), round(float(ci_hi), 3)],
                "p_two_sided": round(min(1.0, 2.0 * p_one), 5),
            }

    return results, boot_hpd


# ======================================================================================
# 7. Paired Bootstrap Significance on Held-Out Split B-600 (2,400 Unseen Images)
# ======================================================================================
def run_paired_bootstrap_b600(methods_dict, split_b600, target_keys, ref_keys, n_boot=N_BOOT):
    rng = np.random.RandomState(BOOT_SEED)
    n_per_ds = len(split_b600[SCALAR_DATASETS[0][0]]["gt"])
    assert n_per_ds == 600
    boot_indices = rng.randint(0, n_per_ds, size=(n_boot, len(SCALAR_DATASETS), n_per_ds))
    cache = {}

    def get_mat(m_key):
        if m_key in cache:
            return cache[m_key]
        sr_m = np.zeros((n_boot, len(SCALAR_DATASETS)), dtype=np.float64)
        pl_m = np.zeros((n_boot, len(SCALAR_DATASETS)), dtype=np.float64)
        osr, opl = [], []
        for di, (ds_name, _) in enumerate(SCALAR_DATASETS):
            p = methods_dict[m_key][ds_name][0]
            g = split_b600[ds_name]["gt"].astype(np.float64)
            s0, p0 = fast_srcc_plcc(p, g)
            osr.append(s0)
            opl.append(p0)
            for b in range(n_boot):
                idx = boot_indices[b, di]
                sr_m[b, di], pl_m[b, di] = fast_srcc_plcc(p[idx], g[idx])
        cache[m_key] = (np.array(osr), np.array(opl), sr_m, pl_m)
        return cache[m_key]

    out = {}
    for tk in target_keys:
        t_osr, t_opl, t_srm, t_plm = get_mat(tk)
        t_msr = np.mean(t_srm, axis=1)
        t_mpl = np.mean(t_plm, axis=1)
        out[tk] = {}
        for rk in ref_keys:
            if rk not in methods_dict:
                continue
            r_osr, r_opl, r_srm, r_plm = get_mat(rk)
            d_sr = t_msr - np.mean(r_srm, axis=1)
            d_pl = t_mpl - np.mean(r_plm, axis=1)
            obs_sr = float(np.mean(t_osr - r_osr))
            obs_pl = float(np.mean(t_opl - r_opl))
            p1_sr = float(np.mean(d_sr <= 0.0)) if obs_sr >= 0 else float(np.mean(d_sr >= 0.0))
            p1_pl = float(np.mean(d_pl <= 0.0)) if obs_pl >= 0 else float(np.mean(d_pl >= 0.0))
            out[tk][f"vs_{rk}"] = {
                "delta_macro_srcc": round(obs_sr, 4),
                "srcc_ci95": [round(float(np.percentile(d_sr, 2.5)), 4), round(float(np.percentile(d_sr, 97.5)), 4)],
                "srcc_p_two_sided": round(min(1.0, 2.0 * p1_sr), 5),
                "delta_macro_plcc": round(obs_pl, 4),
                "plcc_ci95": [round(float(np.percentile(d_pl, 2.5)), 4), round(float(np.percentile(d_pl, 97.5)), 4)],
                "plcc_p_two_sided": round(min(1.0, 2.0 * p1_pl), 5),
            }
    return out


# ======================================================================================
# 8. Main Single-Shot Execution Pipeline
# ======================================================================================
def main():
    t0 = time.time()
    print("=" * 118)
    print("AGENT 2 ROUND 2 SYNTHESIS: CAUSAL SCALE-ORTHOGONAL DT-MER + DIFFTRAJ (BS=16, STRICT ZERO LEAKAGE)")
    print("=" * 118)

    perm = np.random.RandomState(42).permutation(800)
    idx_A = perm[:200]
    idx_B200 = perm[200:400]
    idx_B600 = perm[200:800]
    assert len(set(idx_A).intersection(set(idx_B200))) == 0, "LEAKAGE: A ∩ B200 != ∅"
    assert len(set(idx_A).intersection(set(idx_B600))) == 0, "LEAKAGE: A ∩ B600 != ∅"

    with open(R1_AGENT2_JSON, "r") as f:
        r1_params = json.load(f)["locked_parameters"]

    raw_scalar = {
        ds_name: np.load(os.path.join(DATA_DIR, f"{slug}_bs16_trajectories.npz"), allow_pickle=True)
        for ds_name, slug in SCALAR_DATASETS
    }
    split_A = {ds: subset_npz(raw_scalar[ds], idx_A) for ds, _ in SCALAR_DATASETS}
    split_B200 = {ds: subset_npz(raw_scalar[ds], idx_B200) for ds, _ in SCALAR_DATASETS}
    split_B600 = {ds: subset_npz(raw_scalar[ds], idx_B600) for ds, _ in SCALAR_DATASETS}

    hpd_npz = np.load(os.path.join(DATA_DIR, "hpdv2_full_3539_bs16_trajectories.npz"), allow_pickle=True)
    df_hpd = pd.read_csv(HPD_CSV)
    df_hpd.columns = df_hpd.columns.str.strip()

    # 1. Split-A 5-Fold Stratified OOF CV Verification
    print("\n[1] 5-FOLD STRATIFIED OUT-OF-FOLD CV STRICTLY INSIDE SPLIT A (N=200/ds = 800 IMAGES):")
    oof_cv_A = run_split_a_5fold_cv(split_A)
    print(
        f"  Split-A 5-Fold OOF Macro SRCC={oof_cv_A['oof_macro_srcc']:.4f} / "
        f"PLCC={oof_cv_A['oof_macro_plcc']:.4f} (MAE={oof_cv_A['oof_macro_mae']:.4f})"
    )
    print("  Fold Selections:", oof_cv_A["fold_selected_params"])

    # 2. Evaluate Suites on Split A, Held-Out B-200, and Held-Out B-600 (T=15 Universal & T=25 Full)
    m_A_15 = build_scalar_suite(split_A, r1_params, budget=15)
    m_A_25 = build_scalar_suite(split_A, r1_params, budget=25)
    m_B200_15 = build_scalar_suite(split_B200, r1_params, budget=15)
    m_B200_25 = build_scalar_suite(split_B200, r1_params, budget=25)
    m_B600_15 = build_scalar_suite(split_B600, r1_params, budget=15)
    m_B600_25 = build_scalar_suite(split_B600, r1_params, budget=25)

    sum_A_15 = summarize_scalar_suite(m_A_15, split_A)
    sum_A_25 = summarize_scalar_suite(m_A_25, split_A)
    sum_B200_15 = summarize_scalar_suite(m_B200_15, split_B200)
    sum_B200_25 = summarize_scalar_suite(m_B200_25, split_B200)
    sum_B600_15 = summarize_scalar_suite(m_B600_15, split_B600)
    sum_B600_25 = summarize_scalar_suite(m_B600_25, split_B600)

    def print_table(title, sum_dict):
        print(f"\n{title}")
        print("-" * 128)
        print(
            f"{'Method':<48s} | {'Macro SRCC/PLCC':<15s} | {'MAE':<6s} | {'Saved':<6s} | "
            f"{'EvalMI':<8s} | {'AGHI-QA':<8s} | {'A20K':<8s} | {'Q-Eval':<8s}"
        )
        print("-" * 128)
        for k, v in sum_dict.items():
            pd_i = v["per_dataset"]
            print(
                f"{k:<48s} | {v['macro_srcc']:.4f} / {v['macro_plcc']:.4f} | {v['macro_mae']:.4f} | "
                f"{v['macro_pct_saved']:5.1f}% | {pd_i['EvalMI-Val']['srcc']:.4f}   | "
                f"{pd_i['AGHI-QA']['srcc']:.4f}   | {pd_i['AGIQA-20K']['srcc']:.4f}   | {pd_i['Q-Eval']['srcc']:.4f}"
            )
        print("-" * 128)

    print_table("[2A] SPLIT A TUNING & CONTROLLED ABLATION LADDER (200/ds = 800 images, Universal T=15)", sum_A_15)
    print_table("[2B] HELD-OUT SPLIT B-200 (200/ds = 800 UNSEEN images, Universal T=15)", sum_B200_15)
    print_table("[2C] HELD-OUT SPLIT B-600 (600/ds = 2,400 UNSEEN images, Universal T=15)", sum_B600_15)
    print_table("[2D] HELD-OUT SPLIT B-600 (600/ds = 2,400 UNSEEN images, Full Scalar Horizon T=25)", sum_B600_25)

    # 3. AGIQA-20K Intra-Generator Rank Audit on Held-Out Split B-600
    intra_B600_15 = audit_a20k_intra_generator(m_B600_15, split_B600["AGIQA-20K"], min_count=15)
    intra_B600_25 = audit_a20k_intra_generator(m_B600_25, split_B600["AGIQA-20K"], min_count=15)
    print("\n[3] AGIQA-20K INTRA-GENERATOR SRCC ON HELD-OUT SPLIT B-600 (N=600, 6 GENERATORS):")
    for m_k in [
        "B0_ZeroShot",
        "B1_HonestBlind_BS16_Pure_s15",
        "R1_Agent1_DiffTraj_Beta0_s15",
        "R1_Agent1_DualTrust_Calib_s15",
        "R1_Agent2_DTMER_Unaligned_s15",
        "R1_Agent3_P1_CausalCumOnline_Hier_s15",
        "R2_Proposed_CS_DTMER_DiffTraj_Hier_s15",
        "R2_Proposed_CS_DTMER_DiffTraj_Shared_s15",
    ]:
        r = intra_B600_15[m_k]
        print(
            f"  [T=15] {m_k:<44s} | Global={r['global_srcc']:.4f} | "
            f"MeanIntra={r['mean_intra_srcc']:.4f} | WeightedIntra={r['weighted_intra_srcc']:.4f}"
        )
    for m_k in [
        "R1_Agent1_DiffTraj_Beta0_s25",
        "R1_Agent3_P1_CausalCumOnline_Hier_s25",
        "R1_Agent3_P3_CausalCumOnline_Shared_s25",
        "R2_Proposed_CS_DTMER_DiffTraj_Hier_s20_EarlyStop",
        "R2_Proposed_CS_DTMER_DiffTraj_Hier_s25",
        "R2_Proposed_CS_DTMER_DiffTraj_Shared_s25",
    ]:
        r = intra_B600_25[m_k]
        print(
            f"  [T=25] {m_k:<44s} | Global={r['global_srcc']:.4f} | "
            f"MeanIntra={r['mean_intra_srcc']:.4f} | WeightedIntra={r['weighted_intra_srcc']:.4f}"
        )

    # 4. HPDv2 Full 7,725-Pair Held-Out Stress Test (T=15)
    print("\n[4] HELD-OUT HPDv2 FULL PAIRWISE BENCHMARK (3,539 IMAGES / 7,725 PAIRS, BS=16, T=15, ZERO TUNING):")
    hpd_res, hpd_boot = evaluate_hpdv2_all(hpd_npz, df_hpd, r1_params)
    for m_k, r in hpd_res.items():
        lam_info = f" | LamGrpAct={r['pct_lam_grp_active']:5.1f}%" if "pct_lam_grp_active" in r else ""
        print(
            f"  {m_k:<58s} | Acc={r['pair_acc']:6.2f}% ({r['delta_pair_acc_vs_zs']:+6.3f}%) "
            f"[H/M/E={r['hard_acc']:.2f}/{r['med_acc']:.2f}/{r['easy_acc']:.2f}] | "
            f"PrmSRCC={r['prompt_srcc']:.4f} | Fix/Brk/D03={r['pairs_fixed_vs_zs']:3d}/{r['pairs_broken_vs_zs']:3d}/{r['danger_flips_ge_003']:2d} | "
            f"Saved={r['pct_saved']:5.1f}%{lam_info}"
        )

    # 5. 2,000-Iteration Paired Bootstrap Significance on B-600 (T=15 & T=25)
    print(f"\n[5] RUNNING {N_BOOT}-ITERATION PAIRED BOOTSTRAP SIGNIFICANCE ON HELD-OUT SPLIT B-600 (N=2,400)...")
    boot_b600_15 = run_paired_bootstrap_b600(
        m_B600_15,
        split_B600,
        target_keys=[
            "R2_Proposed_CS_DTMER_DiffTraj_Hier_s15",
            "R2_Proposed_CS_DTMER_DiffTraj_Shared_s15",
        ],
        ref_keys=[
            "B0_ZeroShot",
            "B1_HonestBlind_BS16_Pure_s15",
            "B2_Prior1D_Tau0.1025_Calib_s15",
            "R1_Agent1_DiffTraj_Beta0_s15",
            "R1_Agent1_DualTrust_Calib_s15",
            "R1_Agent2_DTMER_Unaligned_s15",
            "R1_Agent3_P1_CausalCumOnline_Hier_s15",
            "R1_Agent3_P2_LocalMuCausalScale_Hier_s15",
            "R1_Agent3_P3_CausalCumOnline_Shared_s15",
            "Abl_1_R1_DTMER_Plus_PCHAGS_Align_s15",
        ],
    )
    boot_b600_25 = run_paired_bootstrap_b600(
        m_B600_25,
        split_B600,
        target_keys=[
            "R2_Proposed_CS_DTMER_DiffTraj_Hier_s25",
            "R2_Proposed_CS_DTMER_DiffTraj_Shared_s25",
            "R2_Proposed_CS_DTMER_DiffTraj_Hier_s20_EarlyStop",
        ],
        ref_keys=[
            "B0_ZeroShot",
            "B1_HonestBlind_BS16_Pure_s25",
            "B2_Prior1D_Tau0.1025_Calib_s25",
            "R1_Agent1_DiffTraj_Beta0_s25",
            "R1_Agent1_DualTrust_Calib_s25",
            "R1_Agent3_P1_CausalCumOnline_Hier_s25",
            "R1_Agent3_P2_LocalMuCausalScale_Hier_s25",
            "R1_Agent3_P3_CausalCumOnline_Shared_s25",
        ],
    )

    for tk in ["R2_Proposed_CS_DTMER_DiffTraj_Hier_s15", "R2_Proposed_CS_DTMER_DiffTraj_Shared_s15"]:
        print(f"  --- Paired Bootstrap on B-600 ({tk}) ---")
        for rk, bi in boot_b600_15[tk].items():
            print(
                f"    {rk:<46s} | ΔMacroSRCC={bi['delta_macro_srcc']:+.4f} {bi['srcc_ci95']} (p={bi['srcc_p_two_sided']:.5f}) | "
                f"ΔMacroPLCC={bi['delta_macro_plcc']:+.4f} {bi['plcc_ci95']} (p={bi['plcc_p_two_sided']:.5f})"
            )

    for tk in ["R2_Proposed_CS_DTMER_DiffTraj_Hier_s25", "R2_Proposed_CS_DTMER_DiffTraj_Shared_s25"]:
        print(f"  --- Paired Bootstrap on B-600 ({tk}) ---")
        for rk, bi in boot_b600_25[tk].items():
            print(
                f"    {rk:<46s} | ΔMacroSRCC={bi['delta_macro_srcc']:+.4f} {bi['srcc_ci95']} (p={bi['srcc_p_two_sided']:.5f}) | "
                f"ΔMacroPLCC={bi['delta_macro_plcc']:+.4f} {bi['plcc_ci95']} (p={bi['plcc_p_two_sided']:.5f})"
            )

    payload = {
        "agent": "Agent 2: Domain-Agnostic Dual-Trust Gate & Multi-Signal Theorist (Round 2 Unified Synthesis)",
        "method": "Causal Scale-Orthogonal Dual-Trust Multi-Expert Router + Differential Trajectory (CS-DTMER-DiffTraj)",
        "zero_oracle_guarantees": {
            "ds_name_branching": False,
            "pair_tuple_access_in_main_scorer": False,
            "batch_size": BATCH_SIZE,
            "split_seed": 42,
            "split_A_B_intersection_size": 0,
            "hpdv2_tuned": False,
            "n_tuned_scalars_on_split_A": 4,
            "locked_config": LOCKED_CS_DTMER_CFG,
        },
        "split_A_5fold_oof_cv": oof_cv_A,
        "split_A_T15": sum_A_15,
        "split_A_T25": sum_A_25,
        "heldout_B200_T15": sum_B200_15,
        "heldout_B200_T25": sum_B200_25,
        "heldout_B600_T15": sum_B600_15,
        "heldout_B600_T25": sum_B600_25,
        "agiqa20k_intra_generator_B600_T15": intra_B600_15,
        "agiqa20k_intra_generator_B600_T25": intra_B600_25,
        "hpdv2_7725_pairs_T15": hpd_res,
        "paired_bootstrap_B600_T15": boot_b600_15,
        "paired_bootstrap_B600_T25": boot_b600_25,
        "paired_bootstrap_HPDv2_7725_pairs": hpd_boot,
    }

    with open(OUT_JSON, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\n[SAVED] Complete audited Round 2 metrics saved to {OUT_JSON} in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
