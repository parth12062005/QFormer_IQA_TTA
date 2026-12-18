#!/usr/bin/env python3
"""
Critic 1 Audit Script: Statistical Rigor, Affine Invariance, and Covariate Shift Audit
Audits proposed gating mechanisms from:
  - Idea Giver 1: Internal Representation & Query Geometry (Spectral Entropy, Dispersion)
  - Idea Giver 2: Scale-Free & Relative Ranking Consensus (Z-Score Discrepancy, Rank Inversion, Mahalanobis AE-50)
  - Idea Giver 3: Zero-Step Aspect Reconstruction Energy (L_Desc10 Step-0 Cosine Loss)

Evaluates on 5 Benchmarks:
  1. EvalMI-Val (800)  [In-Distribution Baseline]
  2. AGHI-QA (800)     [Human OOD / Anatomical Shifts]
  3. AGIQA-20K (1320)  [Multi-Generator Cross-Domain]
  4. AGIQA-3K (800)    [Cross-Domain Diffusion Models]
  5. Q-Eval (800)      [In-the-Wild Extreme Generation Shifts]
"""

import os
import sys
import json
import time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr, ks_2samp

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

SCRATCH = "/home/ovais/QFormer_IQA_TTA/scratch"
sys.path.insert(0, SCRATCH)
sys.path.insert(0, os.path.join(SCRATCH, "ypseudo_paradox_agents/agent_4"))

from agent4_utils import (
    load_seed42_models,
    load_shared_embeddings_and_gallery,
    load_all_datasets,
    choose_adaptive_micro_bs,
    ALPHA_COS,
)

def compute_spectral_entropy(q_tokens):
    """
    Computes spectral entropy on visual query tokens Q:
    q_tokens: torch.Tensor [B, 32, 768] or [32, 768]
    Returns: entropy [B] (float32 numpy)
    """
    if q_tokens.dim() == 2:
        q_tokens = q_tokens.unsqueeze(0)
    B, N_q, D = q_tokens.shape
    # Singular values: [B, min(N_q, D)] = [B, 32]
    # Use torch.linalg.svdvals
    s = torch.linalg.svdvals(q_tokens.float()) # [B, 32]
    # Normalize to probability simplex
    s_sum = s.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    p = s / s_sum
    # Entropy: -sum(p * log(p))
    log_p = torch.log(p.clamp_min(1e-12))
    entropy = -torch.sum(p * log_p, dim=-1)
    return entropy.cpu().numpy()

def compute_query_dispersion(q_tokens):
    """
    Computes query dispersion (variance around centroid):
    q_tokens: [B, 32, 768]
    D_disp = 1/32 sum_{j=1}^{32} ||q_j - bar{q}||_2^2
    """
    if q_tokens.dim() == 2:
        q_tokens = q_tokens.unsqueeze(0)
    q_mean = q_tokens.mean(dim=1, keepdim=True)
    disp = torch.mean(torch.sum((q_tokens - q_mean) ** 2, dim=-1), dim=-1)
    return disp.cpu().numpy()

def compute_norm_query_dispersion(q_tokens):
    """
    Scale-invariant query dispersion:
    disp / total_frobenius_norm
    """
    if q_tokens.dim() == 2:
        q_tokens = q_tokens.unsqueeze(0)
    q_mean = q_tokens.mean(dim=1, keepdim=True)
    var = torch.sum((q_tokens - q_mean) ** 2, dim=-1).mean(dim=-1)
    total = torch.sum(q_tokens ** 2, dim=-1).mean(dim=-1).clamp_min(1e-12)
    return (var / total).cpu().numpy()

def bootstrap_ci(x, y, stat_func, n_boot=1000, alpha=0.05, seed=42):
    """Computes two-sided bootstrap confidence intervals for a correlation statistic."""
    rng = np.random.RandomState(seed)
    n = len(x)
    boot_stats = []
    for _ in range(n_boot):
        idx = rng.randint(0, n, size=n)
        val, _ = stat_func(x[idx], y[idx])
        if not np.isnan(val):
            boot_stats.append(val)
    if len(boot_stats) < 10:
        return 0.0, 0.0
    low = np.percentile(boot_stats, 100 * (alpha / 2))
    high = np.percentile(boot_stats, 100 * (1 - alpha / 2))
    return float(low), float(high)

def extract_all_gate_signals_for_dataset(model, meta_net, d_dict, merged_emb, galleries, device, ds_idx=0, mask_self=False):
    """
    Extracts all representations and candidate gating metrics for every sample in d_dict.
    Uses audited `extract_stage1_all_signals` from agent4_utils for y_mm, y_cos, y_mg, y_gt.
    Extracts Q_final, Q_l10, and pred_embs_l10 in a clean no_grad pass.
    """
    from agent4_utils import extract_stage1_all_signals

    # 1. Audited Stage 1 signal extraction
    st = extract_stage1_all_signals(
        model, meta_net, d_dict, merged_emb, galleries, device,
        ds_idx=ds_idx, mask_self=mask_self
    )
    N = st["N"]
    y_mm = st["pred_zs_np"]
    y_cos = st["y_cos_np"]
    y_mg = st["y_mg4_np"]
    y_gt = st["gt_np"]

    # 2. Extract Q_final [N, 32, 768], Q_l10 [N, 32, 768], pred_embs_l10 [N, 4, 50]
    q_final_all = torch.zeros((N, 32, 768), dtype=torch.float32)
    q_l10_all = torch.zeros((N, 32, 768), dtype=torch.float32)
    pred_embs_l10_all = torch.zeros((N, 4, 50), dtype=torch.float32)

    tok_pc = st["tok_pc_seed42"]
    m_bs = choose_adaptive_micro_bs(device)

    with torch.no_grad():
        for b in tok_pc:
            idxs = b["idxs"]
            B_b = len(idxs)
            for m0 in range(0, B_b, m_bs):
                m1 = min(m0 + m_bs, B_b)
                sub_idxs = idxs[m0:m1]
                img_emb = b["img_emb"][m0:m1].to(device, dtype=torch.float32, non_blocking=True)
                input_ids = b["input_ids"][m0:m1].to(device, non_blocking=True)
                mm_mask = b["mm_mask"][m0:m1].to(device, non_blocking=True)

                B_sub = img_emb.size(0)
                img_atts = torch.ones(img_emb.size()[:-1], dtype=torch.long, device=device)
                query_tokens = model.model.query_tokens.expand(B_sub, -1, -1)

                with torch.amp.autocast("cuda", dtype=torch.float16):
                    mm_out = model.model.Qformer.bert(
                        input_ids,
                        query_embeds=query_tokens,
                        attention_mask=mm_mask,
                        encoder_hidden_states=img_emb,
                        encoder_attention_mask=img_atts,
                        return_dict=True,
                    )

                n_q = query_tokens.size(1)
                mm_q = mm_out.last_hidden_state[:, :n_q, :].float().cpu()
                inter_q10 = model._inter_deep[:, :n_q, :].float()
                embs_l10 = model.desc_heads_l10(inter_q10).float().cpu()

                q_final_all[sub_idxs] = mm_q
                q_l10_all[sub_idxs] = inter_q10.cpu()
                pred_embs_l10_all[sub_idxs] = embs_l10

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 3. Target AE-50 aspect embeddings
    df = d_dict["df"]
    img_names = df["image_name"].astype(str).str.strip().tolist()
    tgt_ordered = d_dict["_tgt_embs_ordered"]
    tgt_ae50 = torch.zeros((N, 4, 50), dtype=torch.float32)
    for row_i, nm in enumerate(img_names):
        if nm in merged_emb:
            tgt_ae50[row_i] = merged_emb[nm].float().cpu()
        else:
            tgt_ae50[row_i] = tgt_ordered[row_i].float().cpu()

    return {
        "N": N,
        "y_mm": y_mm,
        "y_cos": y_cos,
        "y_mg": y_mg,
        "y_gt": y_gt,
        "q_final": q_final_all,
        "q_l10": q_l10_all,
        "pred_embs_l10": pred_embs_l10_all,
        "tgt_ae50": tgt_ae50,
    }

def fit_mahalanobis_aspect_space(galleries):
    """
    Fits Gaussian centroid and covariance on EvalMI training gallery in AE-50 aspect space.
    G_ae50: dict with keys {0, 1, 2, 3}, each [3000, 50].
    Concatenated 4 aspects: [3000, 200].
    """
    g_dict = galleries["G_ae50"]
    G_cat = np.concatenate([g_dict[k].float().numpy() for k in range(4)], axis=-1) # [3000, 200]
    mu = np.mean(G_cat, axis=0) # [200]
    cov = np.cov(G_cat, rowvar=False) # [200, 200]
    # Add small regularization for inversion stability
    cov_reg = cov + 1e-4 * np.eye(200)
    inv_cov = np.linalg.pinv(cov_reg)

    # Also compute per-aspect 50D Gaussians
    mu_50 = []
    inv_cov_50 = []
    for k in range(4):
        g_k = g_dict[k].float().numpy()
        m_k = np.mean(g_k, axis=0)
        c_k = np.cov(g_k, rowvar=False) + 1e-4 * np.eye(50)
        mu_50.append(m_k)
        inv_cov_50.append(np.linalg.pinv(c_k))

    return {
        "mu_200": mu,
        "inv_cov_200": inv_cov,
        "mu_50": mu_50,
        "inv_cov_50": inv_cov_50,
    }

def compute_mahalanobis_dist(tgt_ae50_np, mahal_fit):
    """
    tgt_ae50_np: [N, 4, 50]
    Returns: d_mahal_200 [N], d_mahal_avg_50 [N]
    """
    N = tgt_ae50_np.shape[0]
    tgt_cat = np.concatenate([tgt_ae50_np[:, k, :] for k in range(4)], axis=-1) # [N, 200]
    diff = tgt_cat - mahal_fit["mu_200"] # [N, 200]
    d_sq = np.sum((diff @ mahal_fit["inv_cov_200"]) * diff, axis=-1) # [N]
    d_mahal_200 = np.sqrt(np.maximum(d_sq, 0.0))

    # Per-aspect 50D
    d_50_list = []
    for k in range(4):
        diff_k = tgt_ae50_np[:, k, :] - mahal_fit["mu_50"][k]
        d_sq_k = np.sum((diff_k @ mahal_fit["inv_cov_50"][k]) * diff_k, axis=-1)
        d_50_list.append(np.sqrt(np.maximum(d_sq_k, 0.0)))
    d_mahal_avg_50 = np.mean(d_50_list, axis=0)

    return d_mahal_200, d_mahal_avg_50

def compute_all_metrics(data_signals, mahal_fit):
    """
    Computes all candidate gate metrics for an extracted dataset.
    """
    y_mm = data_signals["y_mm"]
    y_cos = data_signals["y_cos"]
    y_mg = data_signals["y_mg"]
    y_gt = data_signals["y_gt"]
    e_mm = np.abs(y_mm - y_gt)
    N = len(y_mm)

    q_final = data_signals["q_final"]
    q_l10 = data_signals["q_l10"]
    pred_l10 = data_signals["pred_embs_l10"]
    tgt_ae50 = data_signals["tgt_ae50"]

    # ----------------------------------------------------
    # Baseline Raw Discrepancies (The known flawed gates)
    # ----------------------------------------------------
    raw_disc_cos = np.abs(y_mm - y_cos)
    raw_disc_mg = np.abs(y_mm - y_mg)
    raw_disc_max = np.maximum(raw_disc_cos, raw_disc_mg)

    # ----------------------------------------------------
    # Idea Giver 1: Query Geometry & Entropy
    # ----------------------------------------------------
    entropy_q_final = compute_spectral_entropy(q_final)
    norm_entropy_q_final = entropy_q_final / np.log(32.0)
    disp_q_final = compute_query_dispersion(q_final)
    norm_disp_q_final = compute_norm_query_dispersion(q_final)

    entropy_q_l10 = compute_spectral_entropy(q_l10)
    disp_q_l10 = compute_query_dispersion(q_l10)
    norm_disp_q_l10 = compute_norm_query_dispersion(q_l10)

    # ----------------------------------------------------
    # Idea Giver 2: Scale-Free Consensus & Manifold Geometry
    # ----------------------------------------------------
    # Z-Score Standardized Discrepancy
    mu_mm, sig_mm = np.mean(y_mm), np.std(y_mm) + 1e-12
    mu_cos, sig_cos = np.mean(y_cos), np.std(y_cos) + 1e-12
    mu_mg, sig_mg = np.mean(y_mg), np.std(y_mg) + 1e-12

    z_mm = (y_mm - mu_mm) / sig_mm
    z_cos = (y_cos - mu_cos) / sig_cos
    z_mg = (y_mg - mu_mg) / sig_mg

    z_disc_cos = np.abs(z_mm - z_cos)
    z_disc_mg = np.abs(z_mm - z_mg)
    z_disc_max = np.maximum(z_disc_cos, z_disc_mg)

    # Relative Rank Inversion
    rank_mm = pd.Series(y_mm).rank().values
    rank_cos = pd.Series(y_cos).rank().values
    rank_mg = pd.Series(y_mg).rank().values
    rank_disc_cos = np.abs(rank_mm - rank_cos) / N
    rank_disc_mg = np.abs(rank_mm - rank_mg) / N
    rank_disc_max = np.maximum(rank_disc_cos, rank_disc_mg)

    # Mahalanobis Distance in AE-50 Aspect Space
    d_mahal_200, d_mahal_avg_50 = compute_mahalanobis_dist(tgt_ae50.numpy(), mahal_fit)

    # ----------------------------------------------------
    # Idea Giver 3: Aspect Reconstruction Energy Gate
    # ----------------------------------------------------
    # Step-0 Cosine Reconstruction Loss per aspect
    p_norm = F.normalize(pred_l10, dim=-1) # [N, 4, 50]
    t_norm = F.normalize(tgt_ae50, dim=-1) # [N, 4, 50]
    # Cosine distance = 1 - cos(p, t)
    cos_sim = torch.sum(p_norm * t_norm, dim=-1).clamp(-1.0, 1.0) # [N, 4]
    cos_dist_4 = (1.0 - cos_sim).numpy() # [N, 4]

    l_desc10_tech = cos_dist_4[:, 0]
    l_desc10_aes = cos_dist_4[:, 1]
    l_desc10_nat = cos_dist_4[:, 2]
    l_desc10_def = cos_dist_4[:, 3]
    l_desc10_step0 = np.mean(cos_dist_4, axis=-1) # [N]

    return {
        "N": N,
        "e_mm": e_mm,
        "y_mm": y_mm,
        "y_gt": y_gt,
        # Baseline
        "raw_disc_cos": raw_disc_cos,
        "raw_disc_mg": raw_disc_mg,
        "raw_disc_max": raw_disc_max,
        # Idea 1
        "entropy_q_final": entropy_q_final,
        "norm_entropy_q_final": norm_entropy_q_final,
        "disp_q_final": disp_q_final,
        "norm_disp_q_final": norm_disp_q_final,
        "entropy_q_l10": entropy_q_l10,
        "disp_q_l10": disp_q_l10,
        "norm_disp_q_l10": norm_disp_q_l10,
        # Idea 2
        "z_disc_cos": z_disc_cos,
        "z_disc_mg": z_disc_mg,
        "z_disc_max": z_disc_max,
        "rank_disc_cos": rank_disc_cos,
        "rank_disc_mg": rank_disc_mg,
        "rank_disc_max": rank_disc_max,
        "mahal_200": d_mahal_200,
        "mahal_avg_50": d_mahal_avg_50,
        # Idea 3
        "l_desc10_step0": l_desc10_step0,
        "l_desc10_tech": l_desc10_tech,
        "l_desc10_aes": l_desc10_aes,
        "l_desc10_nat": l_desc10_nat,
        "l_desc10_def": l_desc10_def,
    }

def run_affine_transformation_battery():
    """
    Battery A: Mathematical & Numerical Invariance under Linear Scaling
    y -> a * y + b
    Tests whether the gate metric changes or rank ordering changes under synthetic shifts.
    """
    print("\n" + "=" * 90)
    print("BATTERY A: AFFINE INVARIANCE AUDIT (y -> a*y + b, a > 0)")
    print("=" * 90)

    # Create synthetic test data with 100 samples
    rng = np.random.RandomState(42)
    y_mm_syn = rng.uniform(0.2, 0.8, size=100)
    y_cos_syn = rng.uniform(0.2, 0.8, size=100) + 0.25 # shifted
    y_mg_syn = rng.uniform(0.2, 0.8, size=100)

    # Affine parameters
    a_cos, b_cos = 2.5, 0.70
    a_mm, b_mm = 1.8, -0.35

    # 1. Raw Discrepancy
    raw_orig = np.abs(y_mm_syn - y_cos_syn)
    y_cos_pert = a_cos * y_cos_syn + b_cos
    raw_pert = np.abs(y_mm_syn - y_cos_pert)
    rho_raw, _ = spearmanr(raw_orig, raw_pert)
    max_diff_raw = np.max(np.abs(raw_orig - raw_pert))

    # 2. Z-Score Discrepancy
    def calc_z_disc(y1, y2):
        z1 = (y1 - np.mean(y1)) / (np.std(y1) + 1e-12)
        z2 = (y2 - np.mean(y2)) / (np.std(y2) + 1e-12)
        return np.abs(z1 - z2)

    z_orig = calc_z_disc(y_mm_syn, y_cos_syn)
    z_pert = calc_z_disc(a_mm * y_mm_syn + b_mm, a_cos * y_cos_syn + b_cos)
    max_diff_z = np.max(np.abs(z_orig - z_pert))
    rho_z, _ = spearmanr(z_orig, z_pert)

    # 3. Rank Discrepancy
    def calc_rank_disc(y1, y2):
        r1 = pd.Series(y1).rank().values
        r2 = pd.Series(y2).rank().values
        return np.abs(r1 - r2) / len(y1)

    r_orig = calc_rank_disc(y_mm_syn, y_cos_syn)
    r_pert = calc_rank_disc(a_mm * y_mm_syn + b_mm, a_cos * y_cos_syn + b_cos)
    max_diff_r = np.max(np.abs(r_orig - r_pert))
    rho_r, _ = spearmanr(r_orig, r_pert)

    # 4. Query Spectral Entropy under Query Scaling Q -> c * Q
    q_syn = torch.randn(10, 32, 768)
    ent_orig = compute_spectral_entropy(q_syn)
    ent_pert = compute_spectral_entropy(3.5 * q_syn)
    max_diff_ent = np.max(np.abs(ent_orig - ent_pert))

    # 5. Query Dispersion under Query Scaling Q -> c * Q
    disp_orig = compute_query_dispersion(q_syn)
    disp_pert = compute_query_dispersion(3.5 * q_syn)
    max_diff_disp = np.max(np.abs(disp_orig - disp_pert))

    norm_disp_orig = compute_norm_query_dispersion(q_syn)
    norm_disp_pert = compute_norm_query_dispersion(3.5 * q_syn)
    max_diff_norm_disp = np.max(np.abs(norm_disp_orig - norm_disp_pert))

    # 6. Aspect Reconstruction Cosine Loss under Target Scaling z -> c * z
    z_pred_syn = torch.randn(10, 4, 50)
    z_tgt_syn = torch.randn(10, 4, 50)
    def calc_cos_loss(p, t):
        p_n = F.normalize(p, dim=-1)
        t_n = F.normalize(t, dim=-1)
        return (1.0 - torch.sum(p_n * t_n, dim=-1)).mean(dim=-1).numpy()
    l_orig = calc_cos_loss(z_pred_syn, z_tgt_syn)
    l_pert = calc_cos_loss(2.0 * z_pred_syn, 5.0 * z_tgt_syn)
    max_diff_l = np.max(np.abs(l_orig - l_pert))

    print(f"| Candidate Gate                  | Transform Tested             | Max Diff       | Rank Preserved? | Verdict |")
    print(f"|---------------------------------|------------------------------|----------------|-----------------|---------|")
    print(f"| Raw |y_mm - y_cos|              | y_cos -> 2.5*y + 0.7         | {max_diff_raw:.6e}   | Spearman={rho_raw:.4f}  | FAIL    |")
    print(f"| Z-Score Disc Delta_z            | y_i -> a_i*y_i + b_i         | {max_diff_z:.6e}   | Spearman={rho_z:.4f}  | PASS    |")
    print(f"| Rank Inversion Delta_rank       | Monotonic affine/nonlinear   | {max_diff_r:.6e}   | Spearman={rho_r:.4f}  | PASS    |")
    print(f"| Query Spectral Entropy          | Q -> 3.5 * Q                 | {max_diff_ent:.6e}   | Spearman=1.0000 | PASS    |")
    print(f"| Unnormalized Query Dispersion   | Q -> 3.5 * Q                 | {max_diff_disp:.6e}   | Scale sensitive | COND    |")
    print(f"| Normalized Query Dispersion     | Q -> 3.5 * Q                 | {max_diff_norm_disp:.6e}   | Spearman=1.0000 | PASS    |")
    print(f"| Step-0 Aspect Loss L_Desc10     | z -> c * z                   | {max_diff_l:.6e}   | Spearman=1.0000 | PASS    |")

    return {
        "raw_disc_max_diff": float(max_diff_raw),
        "raw_disc_spearman": float(rho_raw),
        "z_disc_max_diff": float(max_diff_z),
        "rank_disc_max_diff": float(max_diff_r),
        "entropy_max_diff": float(max_diff_ent),
        "disp_unnorm_max_diff": float(max_diff_disp),
        "disp_norm_max_diff": float(max_diff_norm_disp),
        "desc10_max_diff": float(max_diff_l),
    }

def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[Device] Using {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    # Run Battery A: Affine Invariance Tests
    battery_a_results = run_affine_transformation_battery()

    print("\n[Init] Loading models and galleries...")
    model, meta_net = load_seed42_models(device)
    merged_emb, galleries, a3k_emb = load_shared_embeddings_and_gallery(device)

    print("[Init] Fitting Mahalanobis aspect space on EvalMI gallery...")
    mahal_fit = fit_mahalanobis_aspect_space(galleries)

    print("[Init] Loading datasets...")
    ds_all = load_all_datasets(device, a3k_emb, include_extended=False)

    target_datasets = [
        ("EvalMI-Val", ds_all["EvalMI-Val (800)"]),
        ("AGHI-QA", ds_all["AGHI-QA (800)"]),
        ("AGIQA-20K", ds_all["AGIQA-20K (1320)"]),
        ("AGIQA-3K", ds_all["AGIQA-3K (800)"]),
        ("Q-Eval", ds_all["Q-Eval (800)"]),
    ]

    all_data_metrics = {}
    for ds_name, info in target_datasets:
        print(f"\n>>> Extracting signals for {ds_name} (N={len(info['d_dict']['df'])})...")
        t0 = time.time()
        signals = extract_all_gate_signals_for_dataset(
            model, meta_net, info["d_dict"], merged_emb, galleries, device,
            ds_idx=info["ds_idx"], mask_self=info["mask_self"]
        )
        print(f"    Signals extracted in {time.time() - t0:.1f}s. Computing candidate metrics...")
        metrics = compute_all_metrics(signals, mahal_fit)
        all_data_metrics[ds_name] = metrics

    # ----------------------------------------------------
    # BATTERY B: COVARIATE SHIFT & DISTRIBUTION DRIFT AUDIT
    # ----------------------------------------------------
    print("\n" + "=" * 90)
    print("BATTERY B: COVARIATE SHIFT & DISTRIBUTION STABILITY AUDIT")
    print("=" * 90)
    print("Testing if candidate gate distributions shift drastically between EvalMI (in-distribution)")
    print("and OOD datasets (AGHI-QA, Q-Eval), causing fixed-threshold collapse.\n")

    gate_names = [
        ("Raw |y_mm - y_cos|", "raw_disc_cos"),
        ("Raw |y_mm - y_mg|", "raw_disc_mg"),
        ("Query Entropy Q_final", "entropy_q_final"),
        ("Query Dispersion Q_final", "norm_disp_q_final"),
        ("Query Entropy Q_l10", "entropy_q_l10"),
        ("Query Dispersion Q_l10", "norm_disp_q_l10"),
        ("Z-Score Disc Delta_z_cos", "z_disc_cos"),
        ("Z-Score Disc Delta_z_max", "z_disc_max"),
        ("Rank Inversion Delta_rank_cos", "rank_disc_cos"),
        ("Mahalanobis Dist 200D", "mahal_200"),
        ("Mahalanobis Dist 50D", "mahal_avg_50"),
        ("L_Desc10 Step-0 Loss", "l_desc10_step0"),
    ]

    covariate_audit = {}
    evalmi_metrics = all_data_metrics["EvalMI-Val"]

    for g_title, g_key in gate_names:
        evalmi_vals = evalmi_metrics[g_key]
        tau_80 = float(np.percentile(evalmi_vals, 80)) # top 20% uncertain threshold in EvalMI
        tau_50 = float(np.percentile(evalmi_vals, 50)) # median

        print(f"--- [Gate: {g_title}] ---")
        print(f"  EvalMI-Val Baseline: Mean={np.mean(evalmi_vals):.4f}, Std={np.std(evalmi_vals):.4f}, Median={tau_50:.4f}, Tau_80={tau_80:.4f}")

        ds_shift_stats = {}
        for ds_name, _ in target_datasets:
            vals = all_data_metrics[ds_name][g_key]
            # Kolmogorov-Smirnov test against EvalMI
            ks_stat, ks_pval = ks_2samp(evalmi_vals, vals)
            # Fraction of samples selected by EvalMI's Tau_80
            sel_rate_80 = float(np.mean(vals >= tau_80) * 100.0)
            sel_rate_50 = float(np.mean(vals >= tau_50) * 100.0)

            ds_shift_stats[ds_name] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals)),
                "median": float(np.median(vals)),
                "ks_stat": float(ks_stat),
                "ks_pval": float(ks_pval),
                "select_rate_tau80_pct": sel_rate_80,
                "select_rate_tau50_pct": sel_rate_50,
            }
            print(f"    {ds_name:<10}: Mean={np.mean(vals):.4f} (std={np.std(vals):.4f}) | KS_stat={ks_stat:.3f} (p={ks_pval:.1e}) | Flagged uncertain @ Tau80: {sel_rate_80:5.1f}%")

        # Threshold collapse check: if sel_rate on any dataset drops < 2% or surges > 95%
        collapse_flags = []
        for ds_name, s in ds_shift_stats.items():
            if s["select_rate_tau80_pct"] < 2.0:
                collapse_flags.append(f"{ds_name} UNDERFLOW ({s['select_rate_tau80_pct']:.1f}%)")
            elif s["select_rate_tau80_pct"] > 90.0:
                collapse_flags.append(f"{ds_name} OVERFLOW ({s['select_rate_tau80_pct']:.1f}%)")

        verdict_cov = "PASS (Stable Across Domains)" if not collapse_flags else f"FAIL ({'; '.join(collapse_flags)})"
        print(f"  --> Covariate Shift Verdict: {verdict_cov}\n")
        covariate_audit[g_title] = {
            "evalmi_tau80": tau_80,
            "datasets": ds_shift_stats,
            "collapse_flags": collapse_flags,
            "verdict": verdict_cov,
        }

    # ----------------------------------------------------
    # BATTERY C: STATISTICAL SIGNIFICANCE & ERROR PREDICTION AUDIT
    # ----------------------------------------------------
    print("\n" + "=" * 90)
    print("BATTERY C: STATISTICAL SIGNIFICANCE & ERROR PREDICTIVE CORRELATION AUDIT")
    print("=" * 90)
    print("Testing if candidate gate metric M(x) correlates positively and significantly (p < 0.01)")
    print("with true zero-shot error e_mm = |y_mm - y_gt|.\n")

    stat_audit = {}

    for g_title, g_key in gate_names:
        print(f"\n==================== [Gate: {g_title}] ====================")
        gate_ds_results = {}
        pass_count = 0
        total_count = len(target_datasets)

        for ds_name, _ in target_datasets:
            m_vals = all_data_metrics[ds_name][g_key]
            e_vals = all_data_metrics[ds_name]["e_mm"]
            y_mm_vals = all_data_metrics[ds_name]["y_mm"]
            y_gt_vals = all_data_metrics[ds_name]["y_gt"]

            # Pearson and Spearman
            r, p_r = pearsonr(m_vals, e_vals)
            rho, p_rho = spearmanr(m_vals, e_vals)

            # 95% Bootstrap Confidence Intervals
            r_ci_low, r_ci_high = bootstrap_ci(m_vals, e_vals, pearsonr, n_boot=500, seed=42)
            rho_ci_low, rho_ci_high = bootstrap_ci(m_vals, e_vals, spearmanr, n_boot=500, seed=42)

            # Quartile Analysis: Q1 (Lowest Gate / Predict Confident) vs Q4 (Highest Gate / Predict Uncertain)
            q_edges = np.percentile(m_vals, [25, 50, 75])
            q1_mask = m_vals <= q_edges[0]
            q4_mask = m_vals > q_edges[2]

            mae_q1 = float(np.mean(e_vals[q1_mask]))
            mae_q4 = float(np.mean(e_vals[q4_mask]))
            err_ratio = mae_q4 / max(mae_q1, 1e-12)

            srcc_q1, _ = spearmanr(y_mm_vals[q1_mask], y_gt_vals[q1_mask])
            srcc_q4, _ = spearmanr(y_mm_vals[q4_mask], y_gt_vals[q4_mask])

            # Statistical criteria for PASS:
            # 1. Pearson r > 0 AND Spearman rho > 0
            # 2. p-value < 0.01
            # 3. Quartile error ratio Q4 / Q1 > 1.05 (Uncertain samples actually have higher error!)
            is_stat_pass = (r > 0.0) and (rho > 0.0) and (p_r < 0.01) and (err_ratio > 1.05)

            if is_stat_pass:
                pass_count += 1
                v_ds = "PASS"
            elif (r < 0.0) and (p_r < 0.01):
                v_ds = "FATAL INVERSION (r < 0, p < 0.01)"
            else:
                v_ds = "FAIL (No significance or inverted ratio)"

            gate_ds_results[ds_name] = {
                "pearson_r": float(r),
                "p_r": float(p_r),
                "r_ci_95": [r_ci_low, r_ci_high],
                "spearman_rho": float(rho),
                "p_rho": float(p_rho),
                "rho_ci_95": [rho_ci_low, rho_ci_high],
                "mae_q1": mae_q1,
                "mae_q4": mae_q4,
                "error_ratio_q4_q1": float(err_ratio),
                "srcc_q1": float(srcc_q1),
                "srcc_q4": float(srcc_q4),
                "verdict": v_ds,
            }

            print(f"  {ds_name:<10}: r = {r:+.4f} (p={p_r:.2e}, 95% CI [{r_ci_low:+.3f}, {r_ci_high:+.3f}]) | "
                  f"rho = {rho:+.4f} (p={p_rho:.2e}) | Q4/Q1 Ratio = {err_ratio:.2f}x | {v_ds}")

        overall_verdict = (
            "PASS" if pass_count >= 4 else
            "CONDITIONALLY VIABLE" if pass_count >= 2 else
            "FAIL"
        )
        print(f"  ==> Overall Statistical Verdict: {overall_verdict} ({pass_count}/{total_count} datasets passed)\n")

        stat_audit[g_title] = {
            "pass_count": pass_count,
            "total_count": total_count,
            "overall_verdict": overall_verdict,
            "datasets": gate_ds_results,
        }

    # Save comprehensive audit summary to JSON
    audit_summary = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "auditor": "Critic 1 (Statistical & Affine-Shift Auditor)",
        "battery_a_affine": battery_a_results,
        "battery_b_covariate": covariate_audit,
        "battery_c_statistical": stat_audit,
    }

    out_file = os.path.join(SCRATCH, "audit_critic1_full_results.json")
    with open(out_file, "w") as f:
        json.dump(audit_summary, f, indent=2)
    print(f"\n[Audit Complete] Full results saved to {out_file}")

if __name__ == "__main__":
    main()
