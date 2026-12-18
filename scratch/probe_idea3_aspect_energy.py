#!/usr/bin/env python3
"""
Aspect Reconstruction Energy Gating Mechanism for MARQ-TTA (Idea Giver 3 Probe).

Investigates:
1. Pre-adaptation Step-0 Aspect Reconstruction Loss:
     L_Desc10^(0)(x) = sum_{k=1}^4 w_k * (1 - cos(z_hat_k^(10)(x), z_k^(AE-50)(x)))
   both uniform (w_k = 0.25) and MetaNet-weighted.
2. Correlation of L_Desc10^(0) with true Zero-Shot error |y_mm - y_gt|.
3. Correlation of L_Desc10^(0) with TTA error reduction |y_mm^(0) - y_gt| - |y_mm^(TTA) - y_gt|.
4. Quartile analysis: Does low energy identify samples where Zero-Shot is already high-quality?
   Does high energy identify samples that experience the largest TTA gains?
5. Gating simulation across percentile cutoffs [10%..90% compute saved].
   Comparison against: Full Zero-Shot, Full MARQ-TTA, Random Gating, Naive Discrepancy Gate, Oracle Gate.

Evaluated across:
- EvalMI-Val (800, In-distribution)
- AGHI-QA (800, Human OOD)
- AGIQA-20K (1320, Cross-generator)
- AGIQA-3K (800, Cross-domain)
- Q-Eval (800, In-the-wild OOD)
"""

import os
import sys
import time
import json
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

SCRATCH = "/home/ovais/QFormer_IQA_TTA/scratch"
sys.path.insert(0, SCRATCH)
sys.path.insert(0, os.path.join(SCRATCH, "ypseudo_paradox_agents", "agent_4"))

from agent4_utils import (
    load_seed42_models,
    load_shared_embeddings_and_gallery,
    load_all_datasets,
    extract_stage1_all_signals,
    forward_cached_batch_fast,
)
from train_eval_4aspect_metagate import compute_weighted_aux_cosine_loss
import tta_baseline_losses as TL

ALPHA_COS = 0.08
ASPECT_NAMES = ["Tech", "Aes", "Nat", "Def"]


def compute_metrics(y_pred, y_gt):
    ok = ~(np.isnan(y_pred) | np.isnan(y_gt))
    p, g = y_pred[ok], y_gt[ok]
    if len(p) < 3 or np.std(p) < 1e-7 or np.std(g) < 1e-7:
        return 0.0, 0.0, float(np.mean(np.abs(p - g)))
    srcc, _ = spearmanr(p, g)
    plcc, _ = pearsonr(p, g)
    mae = float(np.mean(np.abs(p - g)))
    return float(srcc), float(plcc), mae


def run_probe():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[Device] Using {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    print("[Init] Loading Q-Former model and MetaNet...")
    model, meta_net = load_seed42_models(device)

    print("[Init] Loading galleries and embeddings...")
    merged_emb, galleries, a3k_emb = load_shared_embeddings_and_gallery(device)

    print("[Init] Loading datasets...")
    ds_all = load_all_datasets(device, a3k_emb, include_extended=False)

    target_datasets = [
        ("EvalMI-Val (800)", ds_all["EvalMI-Val (800)"]),
        ("AGHI-QA (800)", ds_all["AGHI-QA (800)"]),
        ("AGIQA-20K (1320)", ds_all["AGIQA-20K (1320)"]),
        ("AGIQA-3K (800)", ds_all["AGIQA-3K (800)"]),
        ("Q-Eval (800)", ds_all["Q-Eval (800)"]),
    ]

    all_dataset_records = {}

    print("\n" + "=" * 100)
    print("ASPECT RECONSTRUCTION ENERGY GATING PROBE (IDEA GIVER 3)")
    print("=" * 100)

    for ds_name, info in target_datasets:
        print(f"\n{'='*40} {ds_name} {'='*40}")
        d = info["d_dict"]
        N = len(d["df"])
        t0 = time.time()
        st = extract_stage1_all_signals(
            model, meta_net, d, merged_emb, galleries, device,
            ds_idx=info["ds_idx"], mask_self=info["mask_self"]
        )
        print(f"  Stage-1 signals extracted in {time.time() - t0:.1f}s (N={N})")

        y_zs = st["pred_zs_np"]
        y_cos = st["y_cos_np"]
        y_mg = st["y_mg4_np"]
        y_prior = st["y_prior_np"]
        y_gt = st["gt_np"]
        w_cpu = st["w_cpu"]  # [N, 4] MetaNet aspect weights
        t_prompt_cpu = st["t_prompt_cpu"]
        batches = st["tok_pc_seed42"]

        # --------------------------------------------------------------------------------------
        # 1. Compute Step-0 Aspect Reconstruction Errors & Run Episodic MARQ-TTA
        # --------------------------------------------------------------------------------------
        aspect_dist = np.zeros((N, 4), dtype=np.float32)  # [N, 4]
        loss_desc10_unif = np.zeros(N, dtype=np.float32)
        loss_desc10_weighted = np.zeros(N, dtype=np.float32)
        y_tta = np.zeros(N, dtype=np.float32)

        # Trainable parameter for TTA
        q_snap = model.model.query_tokens.detach().clone()
        tta_params = [model.model.query_tokens]
        model.model.query_tokens.requires_grad_(True)

        for b in batches:
            ix = b["idxs"].numpy()
            B = len(ix)
            img = b["img_emb"].to(device).float()
            ids = b["input_ids"].to(device)
            mask = b["mm_mask"].to(device)
            tgt = b["tgt_embs"].to(device).float()
            has_emb = b["has_emb"].to(device).bool()
            w_b = w_cpu[ix].to(device).float()
            tp_b = t_prompt_cpu[ix].to(device).float()
            yp_b = torch.from_numpy(y_prior[ix]).to(device).float()

            # --- Step-0 Evaluation (Pristine Q-Former) ---
            with torch.no_grad():
                out_0 = forward_cached_batch_fast(model, img, ids, mask, need_l10=True, need_itc=False)
                pred_embs_0 = out_0["pred_embs_l10"]  # [B, 4, 50]
                # Cosine distance per aspect: 1 - cos(pred, tgt)
                p_norm = F.normalize(pred_embs_0, dim=-1)
                t_norm = F.normalize(tgt, dim=-1)
                # [B, 4]
                cos_sim_k = (p_norm * t_norm).sum(dim=-1)
                d_k = 1.0 - cos_sim_k
                d_k_np = d_k.cpu().numpy()
                aspect_dist[ix] = d_k_np
                # Uniform: mean across 4 aspects
                loss_desc10_unif[ix] = d_k_np.mean(axis=1)
                # Weighted: sum_k w_k * d_k
                w_np = w_b.cpu().numpy()
                loss_desc10_weighted[ix] = (w_np * d_k_np).sum(axis=1)

            # --- Episodic MARQ-TTA for T=5 steps ---
            opt = torch.optim.AdamW(tta_params, lr=1e-3, weight_decay=0.0)
            plcc_ok = B >= 3 and float(yp_b.std()) > 1e-6

            for step in range(1, 6):
                opt.zero_grad(set_to_none=True)
                out = forward_cached_batch_fast(model, img, ids, mask, need_l10=True, need_itc=False)
                loss = compute_weighted_aux_cosine_loss(out["pred_embs_l10"], tgt, has_emb, w_b)
                if plcc_ok:
                    y_cos_live = meta_net(tp_b, F.normalize(out["mm_mean"], dim=-1))[-1]
                    loss = loss + 0.40 * TL.pearson_loss(out["pred_mm"], yp_b) + 0.15 * TL.pearson_loss(y_cos_live, yp_b)
                loss.backward()
                opt.step()

            # Record Step-5 prediction
            with torch.no_grad():
                out_final = forward_cached_batch_fast(model, img, ids, mask, need_l10=False, need_itc=False)
                y_tta[ix] = out_final["pred_mm"].cpu().numpy()
                # Episodic reset
                model.model.query_tokens.copy_(q_snap)

        # Verify episodic reset integrity
        assert torch.equal(model.model.query_tokens, q_snap), "Episodic reset failed!"

        # --------------------------------------------------------------------------------------
        # 2. Baseline Performance & Error Quantities
        # --------------------------------------------------------------------------------------
        srcc_zs, plcc_zs, mae_zs = compute_metrics(y_zs, y_gt)
        srcc_tta, plcc_tta, mae_tta = compute_metrics(y_tta, y_gt)

        err_zs = np.abs(y_zs - y_gt)
        err_tta = np.abs(y_tta - y_gt)
        delta_err = err_zs - err_tta  # positive = TTA reduced error (improved)
        tta_improved = (delta_err > 0).astype(float)

        print(f"  [Baseline Zero-Shot] SRCC: {srcc_zs:.4f} | PLCC: {plcc_zs:.4f} | MAE: {mae_zs:.4f}")
        print(f"  [Full MARQ-TTA (T=5)] SRCC: {srcc_tta:.4f} | PLCC: {plcc_tta:.4f} | MAE: {mae_tta:.4f}")
        print(f"  [TTA Delta] dSRCC: {srcc_tta - srcc_zs:+.4f} | dPLCC: {plcc_tta - plcc_zs:+.4f} | dMAE: {mae_tta - mae_zs:+.4f}")
        print(f"  [Sample-Level TTA Win Rate]: {np.mean(tta_improved)*100:.1f}% samples improved by TTA")

        # --------------------------------------------------------------------------------------
        # 3. Statistical Correlation Analysis: L_Desc10^(0) vs Errors
        # --------------------------------------------------------------------------------------
        # a) Correlation with Zero-Shot Error |y_mm - y_gt|
        r_unif_zs, p_unif_zs = pearsonr(loss_desc10_unif, err_zs)
        rho_unif_zs, _ = spearmanr(loss_desc10_unif, err_zs)

        r_wt_zs, p_wt_zs = pearsonr(loss_desc10_weighted, err_zs)
        rho_wt_zs, _ = spearmanr(loss_desc10_weighted, err_zs)

        # b) Correlation with TTA Gain (delta_err = err_zs - err_tta)
        r_unif_gain, p_unif_gain = pearsonr(loss_desc10_unif, delta_err)
        rho_unif_gain, _ = spearmanr(loss_desc10_unif, delta_err)

        r_wt_gain, p_wt_gain = pearsonr(loss_desc10_weighted, delta_err)
        rho_wt_gain, _ = spearmanr(loss_desc10_weighted, delta_err)

        # c) Correlation with True TTA Win Indicator
        rho_unif_win, _ = spearmanr(loss_desc10_unif, tta_improved)
        rho_wt_win, _ = spearmanr(loss_desc10_weighted, tta_improved)

        print("\n  --- Correlation with True Zero-Shot Error |y_mm - y_gt| ---")
        print(f"  L_Desc10 (Uniform) : Pearson r = {r_unif_zs:+.4f} (p={p_unif_zs:.2e}), Spearman rho = {rho_unif_zs:+.4f}")
        print(f"  L_Desc10 (Weighted): Pearson r = {r_wt_zs:+.4f} (p={p_wt_zs:.2e}), Spearman rho = {rho_wt_zs:+.4f}")

        print("\n  --- Correlation with TTA Gain (|y_zs - y_gt| - |y_tta - y_gt|) ---")
        print(f"  L_Desc10 (Uniform) : Pearson r = {r_unif_gain:+.4f} (p={p_unif_gain:.2e}), Spearman rho = {rho_unif_gain:+.4f}")
        print(f"  L_Desc10 (Weighted): Pearson r = {r_wt_gain:+.4f} (p={p_wt_gain:.2e}), Spearman rho = {rho_wt_gain:+.4f}")

        # Per-aspect correlation
        print("\n  --- Per-Aspect Cosine Distance vs Zero-Shot Error ---")
        aspect_corrs = {}
        for k, asp in enumerate(ASPECT_NAMES):
            rk, pk = pearsonr(aspect_dist[:, k], err_zs)
            rhok, _ = spearmanr(aspect_dist[:, k], err_zs)
            aspect_corrs[asp] = {"r": float(rk), "rho": float(rhok), "p": float(pk)}
            print(f"    Aspect {asp:4s}: r = {rk:+.4f} (p={pk:.2e}), rho = {rhok:+.4f} | Mean dist = {aspect_dist[:, k].mean():.4f}")

        # --------------------------------------------------------------------------------------
        # 4. Quartile Analysis: Low-Energy (Q1) vs High-Energy (Q4)
        # --------------------------------------------------------------------------------------
        q_edges = np.percentile(loss_desc10_weighted, [25, 50, 75])
        q_masks = [
            loss_desc10_weighted <= q_edges[0],
            (loss_desc10_weighted > q_edges[0]) & (loss_desc10_weighted <= q_edges[1]),
            (loss_desc10_weighted > q_edges[1]) & (loss_desc10_weighted <= q_edges[2]),
            loss_desc10_weighted > q_edges[2],
        ]

        print("\n  --- Quartile Breakdown based on L_Desc10^(0) (Weighted) ---")
        print(f"  {'Quartile':<8} | {'N':<5} | {'Mean L_Desc':<11} | {'MAE_ZS':<8} | {'MAE_TTA':<8} | {'dMAE':<8} | {'TTA Win%':<9} | {'SRCC_ZS':<8} | {'SRCC_TTA':<8}")
        print("  " + "-" * 90)

        quartile_stats = []
        for qi, mask in enumerate(q_masks):
            q_name = f"Q{qi+1}"
            q_n = int(mask.sum())
            q_mean_loss = float(loss_desc10_weighted[mask].mean())
            q_mae_zs = float(err_zs[mask].mean())
            q_mae_tta = float(err_tta[mask].mean())
            q_dmae = q_mae_tta - q_mae_zs
            q_win = float(tta_improved[mask].mean()) * 100.0
            q_srcc_zs, _, _ = compute_metrics(y_zs[mask], y_gt[mask])
            q_srcc_tta, _, _ = compute_metrics(y_tta[mask], y_gt[mask])
            print(f"  {q_name:<8} | {q_n:<5} | {q_mean_loss:<11.4f} | {q_mae_zs:<8.4f} | {q_mae_tta:<8.4f} | {q_dmae:<+8.4f} | {q_win:<8.1f}% | {q_srcc_zs:<8.4f} | {q_srcc_tta:<8.4f}")
            quartile_stats.append({
                "quartile": q_name,
                "n": q_n,
                "mean_loss": q_mean_loss,
                "mae_zs": q_mae_zs,
                "mae_tta": q_mae_tta,
                "dmae": q_dmae,
                "win_pct": q_win,
                "srcc_zs": q_srcc_zs,
                "srcc_tta": q_srcc_tta,
            })

        # --------------------------------------------------------------------------------------
        # 5. Gating Simulation: Decide Adapt (G=1) vs Skip (G=0) by Percentile Thresholds
        # --------------------------------------------------------------------------------------
        # Rule: If L_Desc10^(0) < tau: confident, keep y_zs (skip TTA)
        #       If L_Desc10^(0) >= tau: misaligned visual query, run TTA (y_tta)
        percentiles = [10, 20, 30, 40, 50, 60, 70, 80, 90]
        gate_results = []

        # Naive discrepancy baseline: |y_mm - y_cos|
        disc_cos = np.abs(y_zs - y_cos)
        # Oracle gate: pick sample-wise whichever is closer to GT
        y_oracle = np.where(err_zs <= err_tta, y_zs, y_tta)
        srcc_oracle, plcc_oracle, mae_oracle = compute_metrics(y_oracle, y_gt)

        print("\n  --- Gating Performance vs Compute Saved (% Skipped) ---")
        print(f"  {'Percentile':<10} | {'Saved%':<7} | {'SRCC_Gate':<10} | {'PLCC_Gate':<10} | {'MAE_Gate':<9} | {'Rand_SRCC':<10} | {'Cos_Gate_SRCC':<13} | {'Oracle_SRCC':<11}")
        print("  " + "-" * 95)

        for p in percentiles:
            tau = np.percentile(loss_desc10_weighted, p)
            # Gate decision: 1 if adapted, 0 if skipped
            adapt_mask = loss_desc10_weighted >= tau
            y_gated = np.where(adapt_mask, y_tta, y_zs)
            srcc_g, plcc_g, mae_g = compute_metrics(y_gated, y_gt)

            # Random gating baseline with exact same skip fraction (averaged over 30 seeds)
            rand_srcc_list = []
            for seed_i in range(30):
                rng = np.random.RandomState(42 + seed_i)
                rand_adapt = rng.rand(N) >= (p / 100.0)
                y_rand = np.where(rand_adapt, y_tta, y_zs)
                s_r, _, _ = compute_metrics(y_rand, y_gt)
                rand_srcc_list.append(s_r)
            rand_srcc_mean = float(np.mean(rand_srcc_list))

            # Naive discrepancy gate baseline with same percentiles
            tau_cos = np.percentile(disc_cos, p)
            adapt_cos = disc_cos >= tau_cos
            y_cos_gated = np.where(adapt_cos, y_tta, y_zs)
            srcc_cos_g, _, _ = compute_metrics(y_cos_gated, y_gt)

            print(f"  P{p:<9} | {p:>5}% | {srcc_g:<10.4f} | {plcc_g:<10.4f} | {mae_g:<9.4f} | {rand_srcc_mean:<10.4f} | {srcc_cos_g:<13.4f} | {srcc_oracle:<11.4f}")

            gate_results.append({
                "percentile": p,
                "compute_saved_pct": p,
                "srcc_gate": srcc_g,
                "plcc_gate": plcc_g,
                "mae_gate": mae_g,
                "rand_srcc": rand_srcc_mean,
                "cos_gate_srcc": srcc_cos_g,
            })

        all_dataset_records[ds_name] = {
            "baseline": {
                "srcc_zs": srcc_zs, "plcc_zs": plcc_zs, "mae_zs": mae_zs,
                "srcc_tta": srcc_tta, "plcc_tta": plcc_tta, "mae_tta": mae_tta,
                "srcc_oracle": srcc_oracle, "plcc_oracle": plcc_oracle, "mae_oracle": mae_oracle,
                "tta_win_pct": float(np.mean(tta_improved) * 100.0),
            },
            "correlations": {
                "r_unif_zs": float(r_unif_zs), "p_unif_zs": float(p_unif_zs), "rho_unif_zs": float(rho_unif_zs),
                "r_wt_zs": float(r_wt_zs), "p_wt_zs": float(p_wt_zs), "rho_wt_zs": float(rho_wt_zs),
                "r_unif_gain": float(r_unif_gain), "p_unif_gain": float(p_unif_gain), "rho_unif_gain": float(rho_unif_gain),
                "r_wt_gain": float(r_wt_gain), "p_wt_gain": float(p_wt_gain), "rho_wt_gain": float(rho_wt_gain),
                "rho_unif_win": float(rho_unif_win), "rho_wt_win": float(rho_wt_win),
                "aspect_corrs": aspect_corrs,
            },
            "quartiles": quartile_stats,
            "gate_sweep": gate_results,
        }

    # Save complete numerical results to json for handoff
    out_json = os.path.join(SCRATCH, "idea3_aspect_energy_probe_results.json")
    with open(out_json, "w") as f:
        json.dump(all_dataset_records, f, indent=2)
    print(f"\n[Saved] Complete results saved to {out_json}")

    return all_dataset_records


if __name__ == "__main__":
    run_probe()
