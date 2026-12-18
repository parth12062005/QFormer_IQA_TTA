#!/usr/bin/env python3
"""
Audit Script: Critic 3 (Failure Mode & Edge-Case Hunter)
8-Agent Gate System Council for MARQ-TTA

This script stress-tests candidate gating mechanisms across:
1. Batch Size Scaling & Small-Batch Collapse (B=1, B=2, B=4, B=8, B=16, B=32, B=64)
   - Demonstrating mathematical collapse of batch-based Z-score and Rank Inversion
   - Quantifying Batchmate Jitter (Stochastic Confounding)
2. Degenerate Inputs & Edge Cases
   - Identical prediction ties (sigma = 0, division by zero)
   - Blank / untextured images (black, white, gray, Gaussian noise)
   - Prompt corruption & missing target aspect embeddings (zero vector NaN)
3. False-Positive vs False-Negative ROC Curves & Risk Profile
   - Auditing the risk of mistakenly skipping TTA on images that needed adaptation
   - Computing ROC-AUC, PR-AUC, and FPR @ 80%/90% Recall across 5 datasets:
     EvalMI-Val, AGHI-QA, AGIQA-20K, AGIQA-3K, Q-Eval
"""

import os
import sys
import json
import time
import math
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import rankdata, pearsonr, spearmanr
from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

SCRATCH = "/home/ovais/QFormer_IQA_TTA/scratch"
sys.path.insert(0, SCRATCH)
sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/scratch/ypseudo_paradox_agents/agent_4")

from agent4_utils import (
    load_seed42_models,
    load_shared_embeddings_and_gallery,
    load_all_datasets,
    forward_cached_batch_fast,
    extract_stage1_all_signals,
)
from train_eval_4aspect_metagate import compute_weighted_aux_cosine_loss

# -----------------------------------------------------------------------------
# CANDIDATE GATE IMPLEMENTATIONS (Pure Mathematical Formulations)
# -----------------------------------------------------------------------------

def gate_zscore_discrepancy(y_mm, y_cos, y_mg, eps=1e-7, use_guardrail=True):
    """
    Candidate Gate 1 (Idea Giver 2): Intra-Batch Z-Score Standardized Discrepancy.
    Delta_z = max(|z_mm - z_cos|, |z_mm - z_mg|)
    """
    B = len(y_mm)
    if B == 1:
        if not use_guardrail:
            # Without guardrail: division by zero!
            std_mm = np.std(y_mm, ddof=0)
            return np.array([np.nan])
        else:
            # Fallback guardrail for B=1
            return np.array([0.0]) # or None/fallback indicator

    std_mm = np.std(y_mm)
    std_cos = np.std(y_cos)
    std_mg = np.std(y_mg)

    if not use_guardrail:
        z_mm = (y_mm - np.mean(y_mm)) / std_mm
        z_cos = (y_cos - np.mean(y_cos)) / std_cos
        z_mg = (y_mg - np.mean(y_mg)) / std_mg
    else:
        z_mm = (y_mm - np.mean(y_mm)) / (std_mm + eps) if std_mm > eps else np.zeros_like(y_mm)
        z_cos = (y_cos - np.mean(y_cos)) / (std_cos + eps) if std_cos > eps else np.zeros_like(y_cos)
        z_mg = (y_mg - np.mean(y_mg)) / (std_mg + eps) if std_mg > eps else np.zeros_like(y_mg)

    d_cos = np.abs(z_mm - z_cos)
    d_mg = np.abs(z_mm - z_mg)
    return np.maximum(d_cos, d_mg)


def gate_rank_inversion(y_mm, y_cos, use_guardrail=True):
    """
    Candidate Gate 2 (Idea Giver 2): Intra-Batch Relative Rank Inversion.
    Delta_R = |Rank_mm - Rank_cos| / (B - 1)
    """
    B = len(y_mm)
    if B <= 1:
        if not use_guardrail:
            # Division by zero: (B - 1) = 0
            return np.array([0.0 / 0.0])
        else:
            return np.array([0.0]) # Trivially 0 for single instance

    r_mm = rankdata(y_mm, method="average")
    r_cos = rankdata(y_cos, method="average")
    delta_r = np.abs(r_mm - r_cos) / float(B - 1)
    return delta_r


def gate_spectral_entropy(query_tokens, eps=1e-12, use_guardrail=True):
    """
    Candidate Gate 3 (Idea Giver 1): Visual Query Spectral Entropy.
    Q in R^[32, 768]. SVD: Q = U S V^T. p_k = s_k / sum(s).
    H = - sum(p_k * log(p_k)) / log(32)
    Instance-level metric: O(1) with respect to batch size.
    """
    # query_tokens: [B, 32, 768] or [32, 768]
    if query_tokens.dim() == 2:
        query_tokens = query_tokens.unsqueeze(0)
    B, N_q, D = query_tokens.shape

    entropies = []
    for b in range(B):
        Q_b = query_tokens[b].float()
        try:
            # SVD singular values
            s = torch.linalg.svdvals(Q_b)
            s_sum = s.sum()
            if s_sum < eps:
                if not use_guardrail:
                    p = s / s_sum
                    h = -(p * torch.log(p)).sum() / math.log(N_q)
                    entropies.append(h.item())
                else:
                    entropies.append(0.0) # Collapsed / zero representation
            else:
                p = s / (s_sum + eps)
                if use_guardrail:
                    p = torch.clamp(p, min=eps)
                log_p = torch.log(p)
                h = -(p * log_p).sum() / math.log(N_q)
                entropies.append(h.item())
        except Exception as e:
            if not use_guardrail:
                raise e
            entropies.append(1.0) # Max uncertainty fallback

    return np.array(entropies)


def gate_query_dispersion(query_tokens):
    """
    Candidate Gate 4 (Idea Giver 1): Inter-Query Dispersion.
    D_disp = 1/32 sum_{j=1}^{32} ||q_j - bar_q||^2
    Instance-level metric.
    """
    if query_tokens.dim() == 2:
        query_tokens = query_tokens.unsqueeze(0)
    B, N_q, D = query_tokens.shape
    mean_q = query_tokens.mean(dim=1, keepdim=True) # [B, 1, 768]
    disp = ((query_tokens - mean_q) ** 2).sum(dim=-1).mean(dim=-1) # [B]
    return disp.detach().cpu().numpy()


def gate_aspect_reconstruction_loss(pred_embs_l10, target_ae50, weights=None, eps=1e-7, use_guardrail=True):
    """
    Candidate Gate 5 (Idea Giver 3): Step-0 Pre-Adaptation Aspect Reconstruction Energy.
    L_Desc10^(0) = sum_k w_k * (1 - cos(pred_k^(10), tgt_k^AE50))
    Instance-level metric.
    """
    # pred_embs_l10: list of length B, each [4, 50]
    # target_ae50: [B, 4, 50]
    B = len(pred_embs_l10)
    losses = []
    if weights is None:
        weights = [0.25, 0.25, 0.25, 0.25]

    for b in range(B):
        pred_b = pred_embs_l10[b] # [4, 50]
        tgt_b = target_ae50[b]    # [4, 50]
        loss_val = 0.0
        for k in range(4):
            pk = pred_b[k]
            tk = tgt_b[k]
            p_norm = pk.norm()
            t_norm = tk.norm()

            if not use_guardrail:
                # Direct un-guarded cosine similarity: if t_norm == 0 -> NaN!
                cos_sim = (pk * tk).sum() / (p_norm * t_norm)
            else:
                if t_norm < eps or p_norm < eps:
                    cos_sim = torch.tensor(0.0, device=pk.device)
                else:
                    cos_sim = (pk * tk).sum() / (torch.clamp(p_norm, min=eps) * torch.clamp(t_norm, min=eps))

            loss_val += weights[k] * (1.0 - cos_sim.item())
        losses.append(loss_val)

    return np.array(losses)


# -----------------------------------------------------------------------------
# STRESS TEST SUITE
# -----------------------------------------------------------------------------

def stress_test_batch_size_scaling(signals_dict, batch_sizes=(1, 2, 4, 8, 16, 32, 64), n_permutations=25):
    """
    Audits Candidate Gates across batch sizes B in [1..64].
    Measures:
    1. Numerical failure rate (% of NaNs or crashes)
    2. Rank Inversion degeneration (B=1 trivial collapse)
    3. Z-score binary collapse at B=2
    4. Batchmate Jitter Rate (how unstable is the gating decision across random batch companions)
    """
    print("\n" + "=" * 80)
    print("STRESS TEST A: BATCH SIZE SCALING & SMALL-BATCH COLLAPSE")
    print("=" * 80)

    y_mm = signals_dict["pred_zs_np"]
    y_cos = signals_dict["y_cos_np"]
    y_mg = signals_dict["y_mg4_np"]
    N = len(y_mm)

    scaling_results = {}

    # 1. B = 1 Analysis
    print("\n>>> Testing B=1 (Episodic Single-Instance Mode)...")
    # Test Z-score without guardrail
    z_b1_unguarded_nan = False
    try:
        val = gate_zscore_discrepancy(y_mm[:1], y_cos[:1], y_mg[:1], use_guardrail=False)
        z_b1_unguarded_nan = np.isnan(val[0])
    except Exception as e:
        z_b1_unguarded_nan = True
    print(f"  [B=1] Z-Score Discrepancy (Un-guarded): NaN / Crash = {z_b1_unguarded_nan} (std=0 denominator)")

    # Test Rank Inversion without guardrail
    rank_b1_val = gate_rank_inversion(y_mm[:1], y_cos[:1], use_guardrail=True)
    print(f"  [B=1] Relative Rank Inversion: Output = {rank_b1_val[0]} (Identically 0 for ALL samples!)")
    print("        CRITICAL FINDING: B=1 causes Rank Inversion Gate to declare 100% confidence for all samples, completely disabling TTA!")

    # 2. B = 2 Analysis: Binary collapse of Z-score
    print("\n>>> Testing B=2 (Pairwise Mode)...")
    z_pairs_abs = []
    for i in range(min(50, N // 2)):
        i1, i2 = 2 * i, 2 * i + 1
        sub_mm = y_mm[i1:i2+1]
        sub_cos = y_cos[i1:i2+1]
        sub_mg = y_mg[i1:i2+1]
        z_val = gate_zscore_discrepancy(sub_mm, sub_cos, sub_mg, use_guardrail=True)
        z_pairs_abs.extend(z_val)
    z_pairs_unique = np.unique(np.round(z_pairs_abs, 4))
    print(f"  [B=2] Z-Score Discrepancy distinct values observed: {z_pairs_unique}")
    print("        CRITICAL FINDING: For B=2, intra-batch standardization degenerates to binary constants {0.0, 2.0} regardless of true score magnitudes!")

    # 3. Batchmate Jitter (Stochastic Confounding) across B = [2, 4, 8, 16, 32, 64]
    print("\n>>> Measuring Batchmate Jitter (Decision Instability from Random Batchmates)...")
    jitter_by_B = {}

    for B in batch_sizes:
        if B == 1:
            # Jitter is trivially 0 for B=1 because it's either NaN or constant 0
            jitter_by_B[B] = {"zscore_jitter": 0.0, "rank_jitter": 0.0, "note": "Trivial collapse"}
            continue

        z_decisions = np.zeros((N, n_permutations), dtype=bool)
        rank_decisions = np.zeros((N, n_permutations), dtype=bool)

        for p_idx in range(n_permutations):
            rng = np.random.RandomState(42 + p_idx)
            perm = rng.permutation(N)
            inv_perm = np.empty_like(perm)
            inv_perm[perm] = np.arange(N)

            # Process in batches of size B
            z_all = np.zeros(N)
            r_all = np.zeros(N)

            for start in range(0, N, B):
                batch_idxs = perm[start:start+B]
                if len(batch_idxs) < 2:
                    continue
                z_b = gate_zscore_discrepancy(y_mm[batch_idxs], y_cos[batch_idxs], y_mg[batch_idxs])
                r_b = gate_rank_inversion(y_mm[batch_idxs], y_cos[batch_idxs])
                z_all[batch_idxs] = z_b
                r_all[batch_idxs] = r_b

            # Binarize decisions at median threshold
            z_decisions[:, p_idx] = z_all > np.median(z_all)
            rank_decisions[:, p_idx] = r_all > np.median(r_all)

        # Jitter rate: probability that an instance's decision flips across random batch partitions
        # Var(Bernoulli(p)) = p * (1 - p), max is 0.25 (when 50% true, 50% false).
        # We normalize variance * 4 to get Jitter in [0, 1] where 1.0 means 50/50 flip-flop.
        z_var = np.var(z_decisions, axis=1) * 4.0
        r_var = np.var(rank_decisions, axis=1) * 4.0

        mean_z_jitter = float(np.mean(z_var))
        mean_r_jitter = float(np.mean(r_var))

        jitter_by_B[B] = {
            "zscore_jitter": mean_z_jitter,
            "rank_jitter": mean_r_jitter,
        }
        print(f"  [Batch Size B={B:2d}] Mean Jitter Rate: Z-Score = {mean_z_jitter:.3f} | Rank Inversion = {mean_r_jitter:.3f}")

    scaling_results["b1_unguarded_nan"] = z_b1_unguarded_nan
    scaling_results["b1_rank_val"] = float(rank_b1_val[0])
    scaling_results["jitter_by_B"] = jitter_by_B
    return scaling_results


def stress_test_degenerate_inputs(model, device):
    """
    Audits Candidate Gates on Degenerate / Adversarial Inputs:
    1. Score ties (sigma = 0)
    2. Untextured blank images (pure black, white, gray, Gaussian noise)
    3. Missing / corrupted aspect embeddings (zero vector NaN)
    """
    print("\n" + "=" * 80)
    print("STRESS TEST B: DEGENERATE INPUTS & EDGE CASES")
    print("=" * 80)

    results = {}

    # 1. Identical Prediction Ties (sigma = 0)
    print("\n>>> Testing Identical Prediction Ties (All scores = 0.500)...")
    tied_y_mm = np.array([0.5, 0.5, 0.5, 0.5])
    tied_y_cos = np.array([0.5, 0.5, 0.5, 0.5])
    tied_y_mg = np.array([0.5, 0.5, 0.5, 0.5])

    # Un-guarded Z-score
    try:
        val = gate_zscore_discrepancy(tied_y_mm, tied_y_cos, tied_y_mg, use_guardrail=False)
        nan_produced = bool(np.isnan(val).any())
    except ZeroDivisionError:
        nan_produced = True
    print(f"  [Score Ties] Un-guarded Z-Score: NaN / ZeroDivisionError = {nan_produced}")

    # Guarded Z-score
    val_guarded = gate_zscore_discrepancy(tied_y_mm, tied_y_cos, tied_y_mg, use_guardrail=True)
    print(f"  [Score Ties] Guarded Z-Score Output: {val_guarded} (Clean fallback to 0.0)")

    # Rank Ties
    val_rank = gate_rank_inversion(tied_y_mm, tied_y_cos, use_guardrail=True)
    print(f"  [Score Ties] Rank Inversion Output: {val_rank} (All ranks tied at 2.5 -> discrepancy 0.0)")
    results["ties"] = {"nan_unguarded": nan_produced, "guarded_val": val_guarded.tolist(), "rank_val": val_rank.tolist()}

    # 2. Blank / Uniform / Noise Images
    print("\n>>> Testing Untextured / Adversarial Images through Q-Former...")
    # Synthetic ViT patch embeddings for:
    # a) Black (all zeros)
    # b) White (all ones)
    # c) Uniform Gray (all 0.5)
    # d) Gaussian Noise (mean 0, std 1)
    blank_tests = {
        "Black (Zeros)": torch.zeros((1, 257, 1408), device=device),
        "White (Ones)": torch.ones((1, 257, 1408), device=device),
        "Gray (0.5s)": torch.full((1, 257, 1408), 0.5, device=device),
        "Gaussian Noise": torch.randn((1, 257, 1408), device=device),
    }

    dummy_input_ids = torch.tensor([[101, 102]], device=device) # [CLS], [SEP]
    dummy_mm_mask = torch.ones((1, 34), device=device)

    image_results = {}
    for name, img_tensor in blank_tests.items():
        with torch.no_grad():
            out = forward_cached_batch_fast(
                model, img_tensor, dummy_input_ids, dummy_mm_mask, need_l10=True, need_itc=True
            )
            # Intermediate Q-Former query tokens at Layer 10
            q10 = model._inter_deep[:, :32, :].float() # [1, 32, 768]
            entropy = gate_spectral_entropy(q10)[0]
            dispersion = gate_query_dispersion(q10)[0]
            pred_score = out["pred_mm"].item()

            # SVD condition number
            s = torch.linalg.svdvals(q10[0])
            cond_num = float(s[0] / (s[-1] + 1e-12))

            print(f"  [{name:15s}] MOS Pred: {pred_score:.4f} | Spectral Entropy: {entropy:.4f} | Dispersion: {dispersion:.4f} | CondNum: {cond_num:.1f}")
            image_results[name] = {
                "pred_score": float(pred_score),
                "spectral_entropy": float(entropy),
                "dispersion": float(dispersion),
                "condition_number": float(cond_num),
            }
    results["blank_images"] = image_results

    # 3. Missing Aspect Embeddings (Zero Vector)
    print("\n>>> Testing Missing Aspect Target Embeddings (Zero Vectors)...")
    dummy_pred = [torch.randn((4, 50), device=device)]
    zero_tgt = torch.zeros((1, 4, 50), device=device)

    # Un-guarded aspect reconstruction loss
    try:
        nan_aspect = bool(np.isnan(gate_aspect_reconstruction_loss(dummy_pred, zero_tgt, use_guardrail=False)[0]))
    except Exception:
        nan_aspect = True
    print(f"  [Zero Target AE-50] Un-guarded Aspect Loss: NaN = {nan_aspect} (Cosine norm zero division)")

    # Guarded aspect reconstruction loss
    guarded_aspect = gate_aspect_reconstruction_loss(dummy_pred, zero_tgt, use_guardrail=True)[0]
    print(f"  [Zero Target AE-50] Guarded Aspect Loss: {guarded_aspect:.4f} (Safe fallback to max distance 1.0)")
    results["missing_aspects"] = {"nan_unguarded": nan_aspect, "guarded_loss": float(guarded_aspect)}

    return results


def stress_test_false_positive_risk(dataset_name, signals, model, device):
    """
    Evaluates False-Positive vs False-Negative ROC trade-offs across candidate gates.
    Definition:
      - Positive Class (Y_need = 1): Sample badly needs adaptation (Zero-Shot Error > Median).
      - False Positive of Gate: Gate predicts 'Confident / Skip TTA' (0), but sample had high error!
      - True Positive of Gate: Gate predicts 'Uncertain / Run TTA' (1) and sample had high error.
    """
    print(f"\n>>> Auditing False-Positive vs False-Negative ROC on {dataset_name} (N={signals['N']})...")

    y_mm = signals["pred_zs_np"]
    y_cos = signals["y_cos_np"]
    y_mg = signals["y_mg4_np"]
    y_gt = signals["gt_np"]
    N = len(y_gt)

    # Ground Truth Need for TTA: High Zero-Shot Error (Upper 50% or Upper 33%)
    e_mm = np.abs(y_mm - y_gt)
    threshold_err = np.median(e_mm)
    y_need_binary = (e_mm > threshold_err).astype(int)
    n_need = int(np.sum(y_need_binary))

    # Candidate Gate Signals: Higher means "More Uncertain -> Needs TTA"
    # Gate 1: Naive Scalar Discrepancy (The baseline failure)
    g_scalar = np.abs(y_mm - y_cos)

    # Gate 2: Intra-Batch Z-Score Discrepancy
    g_zscore = gate_zscore_discrepancy(y_mm, y_cos, y_mg, use_guardrail=True)

    # Gate 3: Relative Rank Inversion
    g_rank = gate_rank_inversion(y_mm, y_cos, use_guardrail=True)

    # Candidate Gate 4 & 5: Query Spectral Entropy & Aspect Loss
    # Extract query tokens and aspect reconstruction loss on the dataset
    d_dict = signals.get("d_dict", None)
    w_cpu = signals.get("w_cpu", None)

    # If full tokens aren't cached in signals, we extract from tok_pc
    tok_pc = signals["tok_pc_seed42"]
    entropies = np.zeros(N)
    dispersions = np.zeros(N)
    aspect_losses = np.zeros(N)

    with torch.no_grad():
        for b in tok_pc:
            idxs = b["idxs"]
            B_b = len(idxs)
            img_emb = b["img_emb"].to(device, dtype=torch.float32, non_blocking=True)
            input_ids = b["input_ids"].to(device, non_blocking=True)
            mm_mask = b["mm_mask"].to(device, non_blocking=True)
            tgt_embs = b["tgt_embs"]

            out = forward_cached_batch_fast(model, img_emb, input_ids, mm_mask, need_l10=True, need_itc=False)
            q10 = model._inter_deep[:, :32, :].float()

            ent_b = gate_spectral_entropy(q10)
            disp_b = gate_query_dispersion(q10)
            loss_b = gate_aspect_reconstruction_loss(out["pred_embs_l10"], tgt_embs)

            entropies[idxs] = ent_b
            dispersions[idxs] = disp_b
            aspect_losses[idxs] = loss_b

    gate_signals = {
        "Naive |y_mm - y_cos|": g_scalar,
        "Z-Score Discrepancy": g_zscore,
        "Rank Inversion": g_rank,
        "Query Spectral Entropy": entropies,
        "Query Dispersion": dispersions,
        "Aspect Reconstruction Loss L_Desc10^(0)": aspect_losses,
    }

    eval_results = {}
    for gate_name, gate_score in gate_signals.items():
        # ROC Curve
        fpr, tpr, thresholds = roc_curve(y_need_binary, gate_score)
        roc_auc = auc(fpr, tpr)

        # Precision-Recall Curve
        precision, recall, _ = precision_recall_curve(y_need_binary, gate_score)
        pr_auc = average_precision_score(y_need_binary, gate_score)

        # Find operating point where TPR (Recall of images needing TTA) >= 80% and >= 90%
        # FPR at that point represents the fraction of images NOT needing TTA that get adapted anyway (wasted compute)
        idx_80 = np.where(tpr >= 0.80)[0][0] if np.any(tpr >= 0.80) else -1
        fpr_at_80 = float(fpr[idx_80]) if idx_80 >= 0 else 1.0

        idx_90 = np.where(tpr >= 0.90)[0][0] if np.any(tpr >= 0.90) else -1
        fpr_at_90 = float(fpr[idx_90]) if idx_90 >= 0 else 1.0

        # Critical Failure Metric: False Positive Rate of skipping TTA
        # If gate threshold is set at the 50th percentile (skipping 50% of images):
        thresh_50 = np.median(gate_score)
        predicted_skip = (gate_score <= thresh_50) # Gate says Confident / Skip
        actually_needed = (y_need_binary == 1)

        # False Skip: Images mistakenly skipped despite having high error
        false_skips = np.sum(predicted_skip & actually_needed)
        total_skips = np.sum(predicted_skip)
        false_skip_rate = float(false_skips / max(total_skips, 1))

        # True Error correlation with gate score
        r_err, _ = pearsonr(gate_score, e_mm)
        rho_err, _ = spearmanr(gate_score, e_mm)

        eval_results[gate_name] = {
            "roc_auc": float(roc_auc),
            "pr_auc": float(pr_auc),
            "fpr_at_80_recall": fpr_at_80,
            "fpr_at_90_recall": fpr_at_90,
            "false_skip_rate_at_50pct": false_skip_rate,
            "corr_with_err_pearson": float(r_err),
            "corr_with_err_spearman": float(rho_err),
        }

        print(f"  Gate: {gate_name:40s} | ROC-AUC: {roc_auc:.4f} | PR-AUC: {pr_auc:.4f} | False Skip Rate: {false_skip_rate:.1%} | Corr(e_mm): {rho_err:+.3f}")

    return eval_results


# -----------------------------------------------------------------------------
# MAIN EXECUTION ROUTINE
# -----------------------------------------------------------------------------

def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[Critic 3 Auditor] Initializing on {device} ({torch.cuda.get_device_name(0)})...")

    print("[Init] Loading Q-Former model and MetaNet...")
    model, meta_net = load_seed42_models(device)

    print("[Init] Loading galleries and embeddings...")
    merged_emb, galleries, a3k_emb = load_shared_embeddings_and_gallery(device)

    print("[Init] Loading benchmark datasets...")
    ds_all = load_all_datasets(device, a3k_emb, include_extended=False)

    all_audit_results = {}

    # PART 1: Degenerate Inputs & Edge Cases
    print("\n" + "#" * 80)
    print("STAGE 1: AUDITING DEGENERATE INPUTS & CRASH VULNERABILITIES")
    print("#" * 80)
    audit_degenerate = stress_test_degenerate_inputs(model, device)
    all_audit_results["degenerate_inputs"] = audit_degenerate

    # PART 2: Batch Size Scaling on AGHI-QA (Human OOD)
    print("\n" + "#" * 80)
    print("STAGE 2: AUDITING BATCH SIZE SCALING & STOCHASTIC JITTER")
    print("#" * 80)
    aghi_info = ds_all["AGHI-QA (800)"]
    signals_aghi = extract_stage1_all_signals(
        model, meta_net, aghi_info["d_dict"], merged_emb, galleries, device,
        ds_idx=aghi_info["ds_idx"], mask_self=aghi_info["mask_self"]
    )
    audit_scaling = stress_test_batch_size_scaling(signals_aghi)
    all_audit_results["batch_scaling"] = audit_scaling

    # PART 3: False-Positive vs False-Negative ROC Across 5 Datasets
    print("\n" + "#" * 80)
    print("STAGE 3: FALSE-POSITIVE / FALSE-NEGATIVE ROC ACROSS 5 BENCHMARK SETS")
    print("#" * 80)

    datasets_to_test = [
        ("EvalMI-Val (800)", ds_all["EvalMI-Val (800)"]),
        ("AGHI-QA (800)", ds_all["AGHI-QA (800)"]),
        ("AGIQA-20K (1320)", ds_all["AGIQA-20K (1320)"]),
        ("AGIQA-3K (800)", ds_all["AGIQA-3K (800)"]),
        ("Q-Eval (800)", ds_all["Q-Eval (800)"]),
    ]

    roc_by_dataset = {}
    for ds_name, info in datasets_to_test:
        if ds_name == "AGHI-QA (800)":
            sig = signals_aghi
        else:
            sig = extract_stage1_all_signals(
                model, meta_net, info["d_dict"], merged_emb, galleries, device,
                ds_idx=info["ds_idx"], mask_self=info["mask_self"]
            )
        roc_results = stress_test_false_positive_risk(ds_name, sig, model, device)
        roc_by_dataset[ds_name] = roc_results

    all_audit_results["roc_tradeoffs"] = roc_by_dataset

    # Save complete audit results
    out_file = os.path.join(SCRATCH, "critic3_stress_test_results.json")
    with open(out_file, "w") as f:
        json.dump(all_audit_results, f, indent=2)
    print(f"\n[Done] Stress-test suite complete. Full results saved to: {out_file}")


if __name__ == "__main__":
    main()
