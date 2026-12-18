#!/usr/bin/env python3
"""
eval_specomd_v2_cumulative_ablations.py
Evaluation of the Council's Consensus Design: SpecOMD-v2 across 7 Cumulative Ablation Rows (R0 -> R6):
  R0: Zero-Shot Student (Q0 base reference)
  R1: + Dev-Calibrated Semantic Innovation Gate (nu_b)
  R2: + Source-Calibrated Monotone Static Tri-Prior (y_ps*)
  R3: + Variance-Locked Huber-OMD Loss (L_OMD-v2)
  R4: + Relative-Dominance DMA Rescue (L_DMA-v2)
  R5: + Nash Gradient Coupling & SpecProx-Q (coupled task & sem + token-floor preconditioning)
  R6: + Source-Precision Empirical Bayes Adaptive Readout (beta_b*)

All hyperparameters loaded strictly from dev_calibrated_thresholds.json (zero test peeking).
Evaluated across all 6 benchmarks:
  EvalMI-Val (800), AGIQA-3K (800), AGIQA-20K (1320), HPDv2 (800), AGHI-QA (800), Q-Eval (800).
Outputs:
  exp_specomd_v2_summary.csv
  exp_specomd_v2_trajectory.csv
"""

import os, sys, json, time
os.environ["OMP_NUM_THREADS"] = "4"
sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files")
sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/scratch")

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from agent4_utils import (
    load_seed42_models,
    load_shared_embeddings_and_gallery,
    load_all_datasets,
    extract_stage1_all_signals,
    attach_hpd_continuous_gt,
    forward_cached_batch_fast,
)
from train_eval_metanet_full3k_ae50_softmax import set_seed
from train_qformer_best_of_all_v2 import compute_srcc_plcc

OUT_DIR = "/home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files"
CALIB_JSON = os.path.join(OUT_DIR, "dev_calibrated_thresholds.json")
SUMMARY_CSV = os.path.join(OUT_DIR, "exp_specomd_v2_summary.csv")
TRAJ_CSV = os.path.join(OUT_DIR, "exp_specomd_v2_trajectory.csv")

DATASETS = [
    "EvalMI-Val (800)",
    "AGIQA-3K (800)",
    "AGIQA-20K (1320)",
    "HPDv2 (800)",
    "AGHI-QA (800)",
    "Q-Eval (800)",
]

ABLATION_ROWS = [
    ("R0_Zero_Shot", "Zero-Shot Student (Q0)"),
    ("R1_Plus_DevGate", "+ Dev Gate (nu_b)"),
    ("R2_Plus_StaticTriPrior", "+ Monotone Static Tri-Prior (y_ps*)"),
    ("R3_Plus_VarLockedHuberOMD", "+ Variance-Locked Huber-OMD (L_OMD-v2)"),
    ("R4_Plus_RelDomDMA", "+ Relative-Dominance DMA (L_DMA-v2)"),
    ("R5_Plus_Nash_SpecProxQ", "+ Nash Coupling & SpecProx-Q"),
    ("R6_Full_SpecOMD_v2", "Full SpecOMD-v2 (+ Adaptive Readout beta_b*)"),
]


class CausalEMAState:
    def __init__(self, alpha=0.20):
        self.alpha = alpha
        self.d0_ema = None
        self.mu_0_ema = None
        self.sig_0_ema = None
        self.mu_ps_ema = None
        self.sig_ps_ema = None
        self.mu_mm_end_ema = None
        self.sig_mm_end_ema = None

    def update_step0(self, d0_b, y_mm0, y_ps_star):
        b_d0 = float(d0_b)
        b_mu0 = float(y_mm0.mean())
        b_sig0 = float(y_mm0.std(unbiased=False).clamp_min(1e-6))
        b_mups = float(y_ps_star.mean())
        b_sigps = float(y_ps_star.std(unbiased=False).clamp_min(1e-6))

        if self.d0_ema is None:
            self.d0_ema = b_d0
            self.mu_0_ema = b_mu0
            self.sig_0_ema = b_sig0
            self.mu_ps_ema = b_mups
            self.sig_ps_ema = b_sigps
        else:
            self.d0_ema = (1.0 - self.alpha) * self.d0_ema + self.alpha * b_d0
            self.mu_0_ema = (1.0 - self.alpha) * self.mu_0_ema + self.alpha * b_mu0
            self.sig_0_ema = (1.0 - self.alpha) * self.sig_0_ema + self.alpha * b_sig0
            self.mu_ps_ema = (1.0 - self.alpha) * self.mu_ps_ema + self.alpha * b_mups
            self.sig_ps_ema = (1.0 - self.alpha) * self.sig_ps_ema + self.alpha * b_sigps

    def update_end(self, y_mm_end):
        b_mu = float(y_mm_end.mean())
        b_sig = float(y_mm_end.std(unbiased=False).clamp_min(1e-6))
        if self.mu_mm_end_ema is None:
            self.mu_mm_end_ema = b_mu
            self.sig_mm_end_ema = b_sig
        else:
            self.mu_mm_end_ema = (1.0 - self.alpha) * self.mu_mm_end_ema + self.alpha * b_mu
            self.sig_mm_end_ema = (1.0 - self.alpha) * self.sig_mm_end_ema + self.alpha * b_sig


def run_specomd_v2_episode(
    model,
    batch,
    s1_sig,
    calib,
    row_name,
    ema_state,
    device,
    S=20,
    eval_steps=(0, 5, 10, 15, 20),
):
    """
    Executes a single test episode under the specified ablation row (R0..R6).
    Returns pure student predictions at eval_steps, plus final readout prediction.
    """
    idxs = batch["idxs"]
    B = len(idxs)
    img_emb = batch["img_emb"].to(device, dtype=torch.float32)
    input_ids = batch["input_ids"].to(device)
    mm_mask = batch["mm_mask"].to(device)
    tgt_embs = batch["tgt_embs"].to(device).float()

    # Model parameters to adapt: query_tokens ONLY (24,576 parameters)
    q_snap = model.model.query_tokens.detach().clone()
    q_orig = model.model.query_tokens

    # ---------------- Step 0 Forward Pass ----------------
    with torch.no_grad():
        out0 = forward_cached_batch_fast(model, img_emb, input_ids, mm_mask, need_l10=True, need_itc=False)
        y_mm0 = out0["pred_mm"].squeeze(-1).float()
        v_mm0_det = out0["mm_mean"].detach().clone()

        # Step 0 Layer-10 residual D0
        p0 = F.normalize(out0["pred_embs_l10"].float(), dim=-1)
        t0 = F.normalize(tgt_embs, dim=-1)
        d0_b = float((1.0 - (p0 * t0).sum(-1)).mean().cpu())

    # Precomputed teacher signals for this batch
    y_pseudo_b = s1_sig["y_prior_np"][idxs]  # CleanMetaNet output
    y_cos_b = s1_sig["y_cos_np"][idxs]

    # Module 0: Calibrated Monotone Static Tri-Prior (from dev moments)
    pm = calib["tri_prior_moments"]
    y_cos_cal = pm["mu_ps_src"] + (pm["sig_ps_src"] / pm["sig_cos_src"]) * (y_cos_b - pm["mu_cos_src"])
    y_ps_star_np = pm["w_pseudo"] * y_pseudo_b + pm["w_cos"] * y_cos_cal
    y_ps_star = torch.from_numpy(y_ps_star_np).to(device).float()

    # Uncalibrated baseline prior (used only in R1)
    y_ps_uncal = torch.from_numpy(y_pseudo_b).to(device).float()

    # Update causal EMA state
    ema_state.update_step0(d0_b, y_mm0, y_ps_star)

    # ---------------- Innovation Gate (nu_b) ----------------
    gt_cfg = calib["gate_thresholds"]
    tau_id = gt_cfg["tau_ID"]
    tau_ood = gt_cfg["tau_OOD"]

    if row_name == "R0_Zero_Shot":
        nu_b = 0.0
    elif row_name == "R1_Plus_DevGate":
        # Gate active
        val = (ema_state.d0_ema - tau_id) / max(tau_ood - tau_id, 1e-6)
        nu_b = float(np.clip(val, 0.0, 1.0))
    else:
        # R2..R6 all use the dev-calibrated gate
        val = (ema_state.d0_ema - tau_id) / max(tau_ood - tau_id, 1e-6)
        nu_b = float(np.clip(val, 0.0, 1.0))

    # Records dictionary
    preds_pure = {s: y_mm0.detach().cpu().clone() for s in eval_steps}
    final_readout = y_mm0.detach().cpu().clone()

    # If R0 or nu_b == 0 or B < 2, return Step 0 zero-shot prediction
    if row_name == "R0_Zero_Shot" or nu_b <= 1e-6 or B < 2:
        ema_state.update_end(y_mm0)
        return preds_pure, final_readout, nu_b

    # ---------------- Setup Adaptation Parameters & Optimizer ----------------
    opt_cfg = calib["optimizer_parameters"]
    lr = opt_cfg["lr"]
    lam_q0 = opt_cfg["lambda_q0"]
    rho_sem = opt_cfg["rho_sem"]
    tau_floor = opt_cfg["tau_floor"]

    rob_cfg = calib["robust_loss_parameters"]
    delta_mu = rob_cfg["delta_mu"]
    delta_z = rob_cfg["delta_z"]

    # Step-0 detached batch moments
    mu_0 = y_mm0.mean()
    sig_0 = y_mm0.std(unbiased=False).clamp_min(1e-6)

    # Target prior selection based on ablation row
    y_target_prior = y_ps_star if row_name in ["R2_Plus_StaticTriPrior", "R3_Plus_VarLockedHuberOMD",
                                               "R4_Plus_RelDomDMA", "R5_Plus_Nash_SpecProxQ",
                                               "R6_Full_SpecOMD_v2"] else y_ps_uncal

    mu_ps = y_target_prior.mean()
    sig_ps = y_target_prior.std(unbiased=False).clamp_min(1e-6)
    z_ps = (y_target_prior - mu_ps) / sig_ps

    # Prompt repetition fraction gamma_b & zero-cliff target mean
    prompt_list = [s1_sig["prompts"][i] if "prompts" in s1_sig else str(i) for i in idxs]
    n_unique_prompts = len(set(prompt_list))
    gamma_b = 1.0 - (n_unique_prompts - 1.0) / max(B - 1.0, 1.0)
    gamma_b = float(np.clip(gamma_b, 0.0, 1.0))

    mu_target_b = mu_0 + gamma_b * ((mu_ps - ema_state.mu_ps_ema) - (mu_0 - ema_state.mu_0_ema))

    # Precompute Relative-Dominance pair weights (for R4..R6)
    same_prompt_mask = torch.zeros((B, B), dtype=torch.bool, device=device)
    for i_a in range(B):
        for i_b in range(i_a + 1, B):
            if prompt_list[i_a] == prompt_list[i_b]:
                same_prompt_mask[i_a, i_b] = True
                same_prompt_mask[i_b, i_a] = True

    delta_z_ps = z_ps.unsqueeze(1) - z_ps.unsqueeze(0)  # [B, B]
    with torch.no_grad():
        z_mm0 = (y_mm0 - mu_0) / sig_0
        delta_z_mm0 = z_mm0.unsqueeze(1) - z_mm0.unsqueeze(0)

        # Domination score
        w_dom_mag = torch.sigmoid((delta_z_ps.abs() - rob_cfg["dom_margin_center"]) / rob_cfg["dom_margin_scale"])
        w_dom_rat = torch.sigmoid((delta_z_ps.abs() - rob_cfg["dom_ratio_mult"] * delta_z_mm0.abs()) / rob_cfg["dom_ratio_scale"])
        prompt_boost = 1.0 + 2.0 * same_prompt_mask.float()
        W_dom = w_dom_mag * w_dom_rat * prompt_boost  # [B, B]
        # zero out diagonal
        W_dom.fill_diagonal_(0.0)

    # First moment and second moment buffers for SpecProx-Q (R5..R6)
    m_buf = torch.zeros_like(q_orig)
    v_buf = torch.zeros_like(q_orig)
    beta1 = 0.9
    beta2 = 0.99
    eps_opt = 1e-8

    # Standard AdamW optimizer for R1..R4 (scaled by nu_b)
    if row_name in ["R1_Plus_DevGate", "R2_Plus_StaticTriPrior", "R3_Plus_VarLockedHuberOMD", "R4_Plus_RelDomDMA"]:
        optimizer = torch.optim.AdamW([model.model.query_tokens], lr=nu_b * lr, weight_decay=0.0)
    else:
        optimizer = None

    g_task_0_norm = None

    # ---------------- 20 TTA Steps ----------------
    for step in range(1, S + 1):
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)

        out_s = forward_cached_batch_fast(model, img_emb, input_ids, mm_mask, need_l10=True, need_itc=False)
        y_mm_s = out_s["pred_mm"].squeeze(-1)
        mu_s = y_mm_s.mean()
        sig_s = y_mm_s.std(unbiased=False).clamp_min(1e-6)
        z_mm_s = (y_mm_s - mu_s) / sig_s

        # -------- Task Objective Computation --------
        if row_name in ["R1_Plus_DevGate", "R2_Plus_StaticTriPrior"]:
            # Baseline MSE on prior
            l_prior = F.mse_loss(y_mm_s, y_target_prior)
            # Baseline L10 Desc
            p_s = F.normalize(out_s["pred_embs_l10"].float(), dim=-1)
            t_s = F.normalize(tgt_embs, dim=-1)
            l_desc = (1.0 - (p_s * t_s).sum(-1)).mean()
            loss = l_desc + 0.40 * l_prior

        elif row_name == "R3_Plus_VarLockedHuberOMD":
            # Variance-Locked Huber-OMD
            loss_mean = 2.0 * F.huber_loss(mu_s, mu_target_b, delta=delta_mu, reduction="mean")
            loss_var = (sig_s - sig_0) ** 2
            loss_huber_z = 2.0 * (sig_0 ** 2) * F.huber_loss(z_mm_s, z_ps, delta=delta_z, reduction="mean")
            l_omd = loss_mean + loss_var + loss_huber_z

            # Baseline L10 Desc
            p_s = F.normalize(out_s["pred_embs_l10"].float(), dim=-1)
            t_s = F.normalize(tgt_embs, dim=-1)
            l_desc = (1.0 - (p_s * t_s).sum(-1)).mean()
            loss = l_desc + 0.40 * l_omd

        elif row_name == "R4_Plus_RelDomDMA":
            # Full Huber-OMD + Relative-Dominance DMA Rescue
            loss_mean = 2.0 * F.huber_loss(mu_s, mu_target_b, delta=delta_mu, reduction="mean")
            loss_var = (sig_s - sig_0) ** 2
            loss_huber_z = 2.0 * (sig_0 ** 2) * F.huber_loss(z_mm_s, z_ps, delta=delta_z, reduction="mean")
            l_omd = loss_mean + loss_var + loss_huber_z

            # Relative-Dominance DMA (pairs)
            delta_z_mm = z_mm_s.unsqueeze(1) - z_mm_s.unsqueeze(0)
            target_margin = delta_z_ps.abs().clamp(max=rob_cfg["max_margin_clamp"])
            sign_ps = torch.sign(delta_z_ps)
            viol = F.relu(target_margin - sign_ps * delta_z_mm)
            l_dma = (sig_0 ** 2) * (W_dom * (viol ** 2)).sum() / (W_dom.sum() + 1e-6)
            l_task = l_omd + 0.35 * l_dma

            p_s = F.normalize(out_s["pred_embs_l10"].float(), dim=-1)
            t_s = F.normalize(tgt_embs, dim=-1)
            l_desc = (1.0 - (p_s * t_s).sum(-1)).mean()
            loss = l_desc + 0.40 * l_task

        else:
            # R5 & R6: Full Huber-OMD + Relative-Dominance DMA Rescue
            loss_mean = 2.0 * F.huber_loss(mu_s, mu_target_b, delta=delta_mu, reduction="mean")
            loss_var = (sig_s - sig_0) ** 2
            loss_huber_z = 2.0 * (sig_0 ** 2) * F.huber_loss(z_mm_s, z_ps, delta=delta_z, reduction="mean")
            l_omd = loss_mean + loss_var + loss_huber_z

            # Relative-Dominance DMA (pairs)
            delta_z_mm = z_mm_s.unsqueeze(1) - z_mm_s.unsqueeze(0)  # [B, B]
            target_margin = delta_z_ps.abs().clamp(max=rob_cfg["max_margin_clamp"])
            sign_ps = torch.sign(delta_z_ps)
            viol = F.relu(target_margin - sign_ps * delta_z_mm)  # [B, B]
            l_dma = (sig_0 ** 2) * (W_dom * (viol ** 2)).sum() / (W_dom.sum() + 1e-6)

            l_task = l_omd + 0.35 * l_dma

            # Tethered Semantics Objective
            p_s = F.normalize(out_s["pred_embs_l10"].float(), dim=-1)
            t_s = F.normalize(tgt_embs, dim=-1)
            l_desc = (1.0 - (p_s * t_s).sum(-1)).mean()

            v_mm_s = out_s["mm_mean"]
            l_q0_cos = (1.0 - F.cosine_similarity(v_mm_s, v_mm0_det, dim=-1)).mean()
            l_sem = l_desc + 0.15 * l_q0_cos

        # -------- Backward & Update Computation --------
        if optimizer is not None:
            loss.backward()
            optimizer.step()

        else:
            # R5 & R6: Nash Gradient Coupling + SpecProx-Q
            # Compute g_task
            g_task = torch.autograd.grad(l_task, model.model.query_tokens, retain_graph=True)[0]
            # Compute g_sem
            g_sem = torch.autograd.grad(l_sem, model.model.query_tokens)[0]

            g_task_norm = g_task.norm(p="fro")
            if g_task_0_norm is None:
                g_task_0_norm = g_task_norm.detach().clone()

            floor_task = max(float(g_task_norm), 0.25 * float(g_task_0_norm))
            g_sem_norm = g_sem.norm(p="fro") + 1e-6

            # Nash-coupled gradient
            g_coupled = g_task + rho_sem * (floor_task / g_sem_norm) * g_sem

            # Token-Floor Dampened Preconditioning (SpecProx-Q)
            m_buf.mul_(beta1).add_(g_coupled, alpha=1.0 - beta1)
            v_buf.mul_(beta2).addcmul_(g_coupled, g_coupled, value=1.0 - beta2)

            m_hat = m_buf / (1.0 - beta1 ** step)
            v_hat = v_buf / (1.0 - beta2 ** step)

            # Dampening across 768 channels per token u
            v_token_mean = v_hat.mean(dim=-1, keepdim=True)  # [1, 32, 1]
            v_damp = torch.maximum(v_hat, tau_floor * v_token_mean)

            step_dir = m_hat / (torch.sqrt(v_damp) + eps_opt)

            # Proximal Q0 contraction
            denom = 1.0 + nu_b * lr * lam_q0
            q_diff = model.model.query_tokens.data - q_snap
            model.model.query_tokens.data.copy_(
                q_snap + (q_diff - nu_b * lr * step_dir) / denom
            )

        # Record intermediate evaluation steps
        if step in eval_steps:
            with torch.no_grad():
                out_eval = forward_cached_batch_fast(model, img_emb, input_ids, mm_mask, need_l10=False, need_itc=False)
                preds_pure[step] = out_eval["pred_mm"].squeeze(-1).detach().cpu().clone()

    # ---------------- Final Step-20 State & Readout (R6) ----------------
    y_mm_end = preds_pure[S].to(device)
    ema_state.update_end(y_mm_end)

    if row_name == "R6_Full_SpecOMD_v2":
        # Variance-aligned teacher prior (Eq. 12)
        y_ps_read = ema_state.mu_mm_end_ema + (ema_state.sig_mm_end_ema / max(ema_state.sig_ps_ema, 1e-6)) * (
            y_ps_star - ema_state.mu_ps_ema
        )

        # Scale-free intra-prompt variance ratio eta_wp
        same_count = same_prompt_mask.float().sum()
        if same_count > 0:
            diff_mm_sq = (y_mm_end.unsqueeze(1) - y_mm_end.unsqueeze(0)) ** 2
            eta_wp_mm = float((same_prompt_mask * diff_mm_sq).sum() / (2.0 * same_count * (y_mm_end.var() + 1e-6)))

            diff_ps_sq = (y_ps_star.unsqueeze(1) - y_ps_star.unsqueeze(0)) ** 2
            eta_wp_ps = float((same_prompt_mask * diff_ps_sq).sum() / (2.0 * same_count * (y_ps_star.var() + 1e-6)))

            psi_diff = torch.sigmoid(torch.tensor((eta_wp_mm - eta_wp_ps) / calib["readout_parameters"]["eta_wp_margin"]))
            psi_pair = float(1.0 - calib["readout_parameters"]["gamma_pair_scale"] * gamma_b * psi_diff)
        else:
            psi_pair = 1.0

        # Correlation between Step 0 student and teacher
        r_b0 = float(compute_srcc_plcc(y_mm0.cpu().numpy(), y_ps_star.cpu().numpy())[1])  # Pearson r
        r_b0 = max(-1.0, min(1.0, r_b0))

        denom_tau = calib["readout_parameters"]["tau_src_sq_minus_1"] + (1.0 - r_b0)
        beta_raw = (1.0 - r_b0) / max(denom_tau, 1e-6)
        beta_b = float(nu_b * psi_pair * np.clip(beta_raw, 0.0, calib["readout_parameters"]["beta_max"]))

        # Empirical Bayes blended readout
        final_readout = ((1.0 - beta_b) * y_mm_end + beta_b * y_ps_read).detach().cpu()
    else:
        final_readout = y_mm_end.detach().cpu()

    # Episodic Reset back to frozen Q0
    model.model.query_tokens.data.copy_(q_snap)
    assert torch.equal(model.model.query_tokens, q_snap), "Episodic reset failed!"

    return preds_pure, final_readout, nu_b


def main():
    t0 = time.time()
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[specomd-v2] Initializing on device={device}...", flush=True)

    with open(CALIB_JSON, "r") as f:
        calib = json.load(f)
    print(f"[specomd-v2] Loaded zero-peeking dev calibration from {CALIB_JSON}", flush=True)
    print(f"  tau_ID={calib['gate_thresholds']['tau_ID']:.4f}, tau_OOD={calib['gate_thresholds']['tau_OOD']:.4f}")
    print(f"  tau_src_sq={calib['readout_parameters']['tau_src_sq']:.4f}, delta_mu={calib['robust_loss_parameters']['delta_mu']:.4f}")

    model, meta_net = load_seed42_models(device)
    merged_emb, galleries, a3k_emb = load_shared_embeddings_and_gallery(device)
    datasets = load_all_datasets(device, a3k_emb, include_extended=False)
    attach_hpd_continuous_gt(datasets["HPDv2 (800)"]["d_dict"], datasets["HPDv2 (800)"]["pairs_df"])

    sigs = {}
    for ds in DATASETS:
        info = datasets[ds]
        sigs[ds] = extract_stage1_all_signals(
            model, meta_net, info["d_dict"], merged_emb, galleries, device,
            ds_idx=info["ds_idx"], mask_self=info["mask_self"]
        )
        # Store prompts in signal dict
        if "df" in info["d_dict"] and "prompt" in info["d_dict"]["df"]:
            sigs[ds]["prompts"] = info["d_dict"]["df"]["prompt"].fillna("").astype(str).tolist()
        else:
            sigs[ds]["prompts"] = [str(i) for i in range(sigs[ds]["N"])]
        print(f"  prepared {ds} ({sigs[ds]['N']} samples)", flush=True)

    # Resume handling
    if os.path.exists(SUMMARY_CSV):
        existing_df = pd.read_csv(SUMMARY_CSV)
        summary_rows = existing_df.to_dict("records")
        done_keys = set((r["dataset"], r["row_id"]) for r in summary_rows)
        print(f"[specomd-v2] Loaded {len(summary_rows)} existing rows from {SUMMARY_CSV}", flush=True)
    else:
        summary_rows = []
        done_keys = set()

    traj_rows = []

    # ---------------- Outer Loop: Datasets x 7 Cumulative Ablations ----------------
    for ds in DATASETS:
        info = datasets[ds]
        s1 = sigs[ds]
        gt = s1["gt_np"]
        fast_pair = info["fast_pair_fn"]

        # Step 0 baseline zero-shot
        zs_pred = s1["pred_zs_np"]
        zs_srcc, zs_plcc = compute_srcc_plcc(zs_pred, gt)
        zs_pair = float(fast_pair(zs_pred)) if fast_pair is not None else None

        for row_id, row_desc in ABLATION_ROWS:
            if (ds, row_id) in done_keys:
                print(f"[specomd-v2 skip] {ds:20s} {row_id:25s} already evaluated.", flush=True)
                continue

            t1 = time.time()
            ema_state = CausalEMAState(alpha=calib["gate_thresholds"]["alpha_ema"])

            all_pure_preds = {s: np.zeros(s1["N"]) for s in (0, 5, 10, 15, 20)}
            all_final_preds = np.zeros(s1["N"])
            all_nu_b = []

            # Process batches sequentially (causal episode)
            for batch in s1["tok_pc_seed42"]:
                b_idxs = batch["idxs"]
                b_pure, b_final, nu_b = run_specomd_v2_episode(
                    model, batch, s1, calib, row_id, ema_state, device,
                    S=20, eval_steps=(0, 5, 10, 15, 20)
                )
                for s in (0, 5, 10, 15, 20):
                    all_pure_preds[s][b_idxs] = b_pure[s].numpy()
                all_final_preds[b_idxs] = b_final.numpy()
                all_nu_b.append(nu_b)

            # Compute metrics
            sr_pure20, pl_pure20 = compute_srcc_plcc(all_pure_preds[20], gt)
            sr_final, pl_final = compute_srcc_plcc(all_final_preds, gt)

            pair_pure20 = float(fast_pair(all_pure_preds[20])) if fast_pair is not None else None
            pair_final = float(fast_pair(all_final_preds)) if fast_pair is not None else None

            mean_nu = float(np.mean(all_nu_b))
            elapsed = time.time() - t1

            rec = {
                "dataset": ds,
                "row_id": row_id,
                "row_desc": row_desc,
                "zs_srcc": zs_srcc,
                "zs_plcc": zs_plcc,
                "pure_s5_srcc": float(compute_srcc_plcc(all_pure_preds[5], gt)[0]),
                "pure_s10_srcc": float(compute_srcc_plcc(all_pure_preds[10], gt)[0]),
                "pure_s15_srcc": float(compute_srcc_plcc(all_pure_preds[15], gt)[0]),
                "pure_s20_srcc": sr_pure20,
                "pure_s20_plcc": pl_pure20,
                "delta_pure20_vs_zs": sr_pure20 - zs_srcc,
                "final_srcc": sr_final,
                "final_plcc": pl_final,
                "delta_final_vs_zs": sr_final - zs_srcc,
                "mean_nu_b": mean_nu,
                "elapsed_sec": elapsed,
            }
            if fast_pair is not None:
                rec["zs_pair_acc"] = zs_pair
                rec["pure_s20_pair_acc"] = pair_pure20
                rec["final_pair_acc"] = pair_final

            summary_rows.append(rec)
            pd.DataFrame(summary_rows).to_csv(SUMMARY_CSV, index=False)

            # Record trajectory
            for s in (0, 5, 10, 15, 20):
                sr_s, pl_s = compute_srcc_plcc(all_pure_preds[s], gt)
                t_rec = {
                    "dataset": ds,
                    "row_id": row_id,
                    "step": s,
                    "srcc": sr_s,
                    "plcc": pl_s,
                }
                if fast_pair is not None:
                    t_rec["pair_acc"] = float(fast_pair(all_pure_preds[s]))
                traj_rows.append(t_rec)
            pd.DataFrame(traj_rows).to_csv(TRAJ_CSV, index=False)

            print(
                f"[specomd-v2] {ds:20s} {row_id:25s} ({elapsed:3.0f}s) "
                f"ZS={zs_srcc:.4f} Pure@20={sr_pure20:.4f} (d={rec['delta_pure20_vs_zs']:+.4f}) "
                f"Final={sr_final:.4f} (d={rec['delta_final_vs_zs']:+.4f}) nu={mean_nu:.2f}",
                flush=True,
            )

    print(f"\n[DONE] Full SpecOMD-v2 Cumulative Ablation finished in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
