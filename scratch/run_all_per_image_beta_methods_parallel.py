#!/usr/bin/env python3
"""
Comprehensive Parallel Benchmark of All Per-Image Beta (`beta_i`) Formulations:
===============================================================================
Base Locked Architecture:
  - Stage 0: `L10OnlyMeanPoolQFormer` (`qformer_l10only_meanpool_seq.pth`)
  - Stage 1:
      * Per-aspect score: 100% Pure 3,000-Image `AE-50` Gallery Retrieval (`y_{i,k}^{ret}`, NO `0.25 * y_txt`)
      * `MetaNet` input: `feat_384` ONLY (`[hp_n (128) || hv_n (128) || hp_n * hv_n (128)]`)
      * `MetaNet` 4-aspect score: `y_i^{MG4} = sum_{k=1}^4 w_{i,k} * y_{i,k}^{ret}` (NO `0.08 * y_cos`)
      * Prior score: `y_{i,prior} = 0.50 * S_i^{holistic} + 0.50 * y_i^{MG4}`
  - Stage 2:
      * 25-Step `Query_Only` 4-Loss Episodic TTA (KEEPING `0.15 * L_Cos128-TTA`!):
        `L_TTA(Q) = 1.00 * L_Desc^(10)(Q; w_i) + 0.20 * L_ITC(Q) + 0.40 * L_Prior-MSE(Q) + 0.15 * L_Cos128-TTA(Q)`

Evaluates 10 Beta Variants Side-by-Side Across All 7 Splits:
  1. `01_Opt1A_FixedBeta_Dataset`: Constant `beta_0` per split (`0.0` ID, `0.25` AGHI/QEval, `0.20` A20K, `0.15` HPD).
  2. `02_Opt1B_FixedBeta_Universal020`: Single universal constant `beta = 0.20` on all OOD (`0.0` ID).
  3. `03_Opt2A_Analytical_PriorAgreement`: Training-free gate based on prior internal consistency `|S_hol - y_MG4| + Std_w(y_ret)` & gallery cosine confidence.
  4. `04_Opt2B_Analytical_DomainShift_Universal`: Fully automatic universal `beta_i` (ZERO manual `beta_0`!) driven by Step-0 `L_Desc^(10)(Q_0) + L_ITC(Q_0)` domain shift relative to `EvalMI-Train` + prior precision.
  5. `05_Opt2C_Analytical_TTADrift_And_Agreement`: Combines TTA trajectory drift `|y_pure^(25) - y_ZS|` + prior agreement `|S_hol - y_MG4|`.
  6. `06_Opt3A_Learned_7DUncertainty_Universal`: `BetaMLP` trained on 7 real diagnostic uncertainty features (`L_d10, L_itc, L_cos128, |S_hol-y_MG4|, Std_w(y_ret), H(w), |y_ZS-y_pri|`) with Inverse-Variance Oracle + Differentiable `PLCC + RankLoss` (universal, no `beta_0`).
  7. `07_Opt3A_Learned_7DUncertainty_Centered`: Same 7D `BetaMLP` centered around `beta_0`.
  8. `08_Opt3B_Learned_391D_Hybrid_Universal`: Joint `[feat_384 || u_7D]` (`391D`) `BetaMLP` trained with realistic Q-Former Dropout OOD residuals + Differentiable `PLCC + RankLoss` (universal, no `beta_0`).
  9. `09_Opt3B_Learned_391D_Hybrid_Centered`: Same `391D` `BetaMLP` centered around `beta_0`.
 10. `10_Opt4_InLoop_And_Post_AnalyticalBeta`: Uses per-image reliability `beta_i` both INSIDE the 4-Loss TTA loop (modulating `L_Prior-MSE` & `L_Cos128-TTA` per sample) and at post-TTA readout!
"""

import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import sys
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/scratch")
from train_qformer_best_of_all_v2 import (
    PairwiseRankingLoss,
    compute_srcc_plcc,
    EMBEDDINGS_PT,
    CROSS_EMBEDDINGS_PT,
    OUT_DIR,
)
from train_eval_4aspect_metagate import compute_weighted_aux_cosine_loss
from train_eval_metanet_full3k_ae50_softmax import (
    GALLERY_CACHE_PT,
    EVALMI_METAGATE_BUNDLE_PT,
    HPD_FEATURES_CACHE_PT,
    SEED,
    set_seed,
)
from eval_balanced_800_all_datasets import (
    EVALMI_VAL800_CACHE_PT,
    QEVAL_FULL_CACHE_PT,
    TARGET_N,
    subsample_cached_data_dict,
    prepare_hpd_800_split,
)
from eval_hpd_benchmark import HPD_CSV, evaluate_pairs
from run_pipeline_a_sequential_l10only_meanpool import (
    L10OnlyMeanPoolQFormer,
    pretokenize_split_batches,
    EVAL_STEPS,
)
from run_pureret_no_ycos_384d_beta_metanet import (
    PureRet384DBetaMetaNet,
    refresh_split_features_fast_pureret,
    summarize_row,
)


def differentiable_plcc_loss(pred, target, eps=1e-6):
    """1 - Pearson correlation (scale- and shift-invariant linear correlation loss)."""
    p = pred - pred.mean()
    t = target - target.mean()
    corr = (p * t).sum() / torch.sqrt((p.pow(2).sum() + eps) * (t.pow(2).sum() + eps))
    return 1.0 - torch.clamp(corr, -1.0, 1.0)


@torch.no_grad()
def extract_step0_diagnostics_and_features(model, meta_net, d_dict, tok_batches, device):
    """
    Computes per-image Step-0 diagnostic uncertainty features & `feat_384`:
      u_0: L_Desc^(10)_i(Q_0)  (per-sample weighted Layer-10 AE-50 cosine distance)
      u_1: L_ITC_i(Q_0)        (per-sample 256D image-text cosine distance)
      u_2: |y_cos(Q_0) - y_prior| (per-sample 128D Hadamard cosine residual)
      u_3: |S_holistic - y_MG4|   (disagreement between holistic VLM & 4-aspect retrieval)
      u_4: Std_{w_i}(y_{i,k}^{ret}) (weighted std across the 4 retrieved aspect scores)
      u_5: Entropy(w_i)           (routing gate entropy)
      u_6: |y_ZS - y_prior|       (initial gap between visual backbone & prior)
    """
    N = len(d_dict["df"])
    tp_dev = d_dict["t_prompt"].to(device)
    vq_dev = d_dict["v_qformer"].to(device)
    w_dev, beta_old_dev, _, _, _, s_cos_dev, y_cos_dev, feat384_dev = meta_net(tp_dev, vq_dev)

    w_cpu = w_dev.cpu()
    feat384_cpu = feat384_dev.cpu()
    y_cos_np = y_cos_dev.cpu().numpy()

    s1_np = d_dict["S1_pt_gen"].numpy()
    y_ret_4 = d_dict["y_ret_ae50_full"]  # [N, 4]
    y_mg4_np = (w_cpu * y_ret_4).sum(dim=-1).numpy()
    y_prior_np = 0.50 * s1_np + 0.50 * y_mg4_np
    pred_zs_np = d_dict["pred_zs"].numpy()

    # Weighted std of 4 aspect retrieval scores
    diff_4 = y_ret_4 - torch.from_numpy(y_mg4_np).unsqueeze(-1)
    std_asp_np = torch.sqrt((w_cpu * diff_4.pow(2)).sum(dim=-1) + 1e-8).numpy()

    # Gate entropy
    ent_w_np = (-(w_cpu * torch.log(w_cpu.clamp(min=1e-8))).sum(dim=-1)).numpy()

    # Per-sample Step-0 L_Desc^(10)(Q_0) and L_ITC(Q_0)
    l_d10_per_sample = torch.zeros(N, dtype=torch.float32)
    l_itc_per_sample = torch.zeros(N, dtype=torch.float32)

    # Also compute a realistic "Query-Subsample / Dropout" visual prediction to measure Q-Former sensitivity
    q_orig = model.model.query_tokens.detach().clone()
    pred_qdrop_list = torch.zeros((N, 4), dtype=torch.float32)
    rng_masks = []
    rng = np.random.RandomState(SEED)
    for m_idx in range(4):
        keep = torch.ones((1, 32, 1), device=device)
        drop_ids = rng.choice(32, size=8, replace=False)
        keep[:, drop_ids, :] = 0.0
        keep = keep * (32.0 / 24.0)
        rng_masks.append(keep)

    for b in tok_batches:
        idxs = b["idxs"]
        img_emb = b["img_emb"].to(device, dtype=torch.float32, non_blocking=True)
        input_ids = b["input_ids"].to(device, non_blocking=True)
        mm_mask = b["mm_mask"].to(device, non_blocking=True)
        tgt_embs = b["tgt_embs"].to(device, non_blocking=True)  # [B, 4, 50]
        text_feat_fixed = b["text_feat_fixed"].to(device, non_blocking=True)
        w_b = w_cpu[idxs].to(device, non_blocking=True)

        out = model.forward_cached_batch(img_emb, input_ids, mm_mask, need_l10=True, need_itc=True)
        pred_l10 = out["pred_embs_l10"]  # list of 4 tensors [B, 50] or tensor [B, 4, 50]
        if isinstance(pred_l10, (list, tuple)):
            pred_l10_t = torch.stack(pred_l10, dim=1)
        else:
            pred_l10_t = pred_l10

        p_norm = F.normalize(pred_l10_t, dim=-1)
        t_norm = F.normalize(tgt_embs, dim=-1)
        cos_4 = (p_norm * t_norm).sum(dim=-1)  # [B, 4]
        d10_i = (w_b * (1.0 - cos_4)).sum(dim=-1)  # [B]
        l_d10_per_sample[idxs] = d10_i.cpu()

        mm_norm = F.normalize(out["mm_proj"], dim=-1)
        itc_i = 1.0 - (mm_norm * text_feat_fixed).sum(dim=-1)
        l_itc_per_sample[idxs] = itc_i.cpu()

        # Evaluate 4 structured query-mask passes to measure visual query variance
        for m_idx, keep_mask in enumerate(rng_masks):
            model.model.query_tokens.copy_(q_orig * keep_mask)
            out_m = model.forward_cached_batch(img_emb, input_ids, mm_mask, need_l10=False, need_itc=False)
            pred_qdrop_list[idxs, m_idx] = out_m["pred_mm"].cpu()
        model.model.query_tokens.copy_(q_orig)

    q_std_np = pred_qdrop_list.std(dim=-1).numpy()

    u_0 = l_d10_per_sample.numpy()
    u_1 = l_itc_per_sample.numpy()
    u_2 = np.abs(y_cos_np - y_prior_np)
    u_3 = np.abs(s1_np - y_mg4_np)
    u_4 = std_asp_np
    u_5 = ent_w_np
    u_6 = np.abs(pred_zs_np - y_prior_np)
    u_7 = q_std_np

    u_mat = np.stack([u_0, u_1, u_2, u_3, u_4, u_5, u_6, u_7], axis=-1).astype(np.float32)  # [N, 8]

    diag = {
        "w_cpu": w_cpu,
        "feat_384": feat384_cpu,
        "y_mg4_np": y_mg4_np,
        "y_prior_np": y_prior_np,
        "s1_np": s1_np,
        "y_cos_np": y_cos_np,
        "l_d10": u_0,
        "l_itc": u_1,
        "cos_err": u_2,
        "hol_mg4_diff": u_3,
        "asp_std": u_4,
        "gate_ent": u_5,
        "zs_pri_diff": u_6,
        "q_drop_std": u_7,
        "u_mat": torch.from_numpy(u_mat),
        "pred_qdrop": pred_qdrop_list,
    }
    return diag


def run_4loss_tta_trajectory(model, meta_net, d_dict, diag, tok_batches, device, per_sample_inloop_scale=None, lr=1e-3):
    """
    Runs 25-step 4-Loss `Query_Only` Episodic TTA (KEEPING `0.15 * L_Cos128-TTA`!):
      L_TTA = 1.00 * L_Desc^(10) + 0.20 * L_ITC + 0.40 * w_pri_i * L_Prior-MSE + 0.15 * w_pri_i * L_Cos128-TTA
    where `w_pri_i = 1.0` by default, or modulated per sample when `per_sample_inloop_scale` is provided.
    """
    max_step = max(EVAL_STEPS)
    for p in meta_net.parameters():
        p.requires_grad_(False)
    meta_net.eval()

    for p in model.parameters():
        p.requires_grad_(False)
    model.model.query_tokens.requires_grad_(True)
    tta_params = [model.model.query_tokens]
    q_snap = model.model.query_tokens.detach().clone()

    w_cpu = diag["w_cpu"]
    y_inloop_t = torch.from_numpy(diag["y_prior_np"]).float()
    t_prompt_all = d_dict["t_prompt"]

    if per_sample_inloop_scale is not None:
        scale_t = torch.from_numpy(per_sample_inloop_scale).float()
    else:
        scale_t = torch.ones(len(d_dict["df"]), dtype=torch.float32)

    pure_by_step = {s: [] for s in EVAL_STEPS}

    for b in tok_batches:
        idxs_cpu = b["idxs"]
        img_emb = b["img_emb"].to(device, dtype=torch.float32, non_blocking=True)
        input_ids = b["input_ids"].to(device, non_blocking=True)
        mm_mask = b["mm_mask"].to(device, non_blocking=True)
        tgt_embs = b["tgt_embs"].to(device, non_blocking=True)
        has_emb = b["has_emb"].to(device, non_blocking=True)
        text_feat_fixed = b["text_feat_fixed"].to(device, non_blocking=True)

        w_b = w_cpu[idxs_cpu].to(device, non_blocking=True)
        y_inloop = y_inloop_t[idxs_cpu].to(device, non_blocking=True)
        tp_b = t_prompt_all[idxs_cpu].to(device, non_blocking=True)
        sc_b = scale_t[idxs_cpu].to(device, non_blocking=True)

        optimizer = torch.optim.AdamW(tta_params, lr=lr)
        for s in range(1, max_step + 1):
            optimizer.zero_grad()
            out = model.forward_cached_batch(
                img_emb, input_ids, mm_mask, need_l10=True, need_itc=True
            )
            pred_mm = out["pred_mm"]
            mm_mean = out["mm_mean"]
            mm_proj = out["mm_proj"]
            pred_l10 = out["pred_embs_l10"]

            if (s - 1) in EVAL_STEPS:
                pure_by_step[s - 1].append(pred_mm.detach().cpu())

            loss_d10 = compute_weighted_aux_cosine_loss(pred_l10, tgt_embs, has_emb, w_b)
            mm_norm = F.normalize(mm_proj, dim=-1)
            loss_itc = (1.0 - (mm_norm * text_feat_fixed).sum(dim=-1)).mean()

            loss_pri = (sc_b * (pred_mm - y_inloop.detach()).pow(2)).mean()

            v_qf_live = F.normalize(mm_mean, dim=-1)
            _, _, _, _, _, _, y_cos_live, _ = meta_net(tp_b, v_qf_live)
            loss_cos = (sc_b * (y_cos_live - y_inloop.detach()).pow(2)).mean()

            loss = 1.00 * loss_d10 + 0.20 * loss_itc + 0.40 * loss_pri + 0.15 * loss_cos
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            out_end = model.forward_cached_batch(
                img_emb, input_ids, mm_mask, need_l10=False, need_itc=False
            )
            pure_by_step[max_step].append(out_end["pred_mm"].cpu())

        with torch.no_grad():
            model.model.query_tokens.copy_(q_snap)

    pure_np_by_step = {s: torch.cat(pure_by_step[s]).numpy() for s in EVAL_STEPS}
    return pure_np_by_step


class UncertaintyBetaNet(nn.Module):
    """
    Learns per-image `beta_i` from either:
      - `u_8D` standardized diagnostic uncertainty features (`in_dim = 8`), or
      - `[feat_384 || u_8D]` hybrid representation (`in_dim = 392`).
    """
    def __init__(self, in_dim, hidden_dim=32, beta_max=0.35):
        super().__init__()
        self.beta_max = beta_max
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(hidden_dim, 1),
        )
        nn.init.normal_(self.net[-1].weight, std=0.01)
        nn.init.constant_(self.net[-1].bias, -0.4)

    def forward(self, x):
        return self.beta_max * torch.sigmoid(self.net(x).squeeze(-1))


def train_uncertainty_beta_models(train_d, val_d, diag_tr, diag_va, device, beta_max=0.35):
    """
    Trains two clean Beta models (`8D Uncertainty-Only` and `392D Hybrid [feat_384 || u_8D]`):
      - Supervises on BOTH `EvalMI-Train` (with structured Query-Dropout predictions `pred_qdrop` + realistic
        domain shift residuals) AND `EvalMI-Val (400)` (where `pred_zs` has true unseen validation error!)
      - Directly minimizes:
          1. Gauss-Markov Inverse-Variance Oracle MSE:
               `beta_oracle = clip(e_vis^2 / (e_vis^2 + e_pri^2 + 1e-4), 0.0, beta_max)`
          2. Differentiable `1 - PLCC(y_mix, y_gt)` + `PairwiseRankingLoss(y_mix, y_gt)` + `MSE(y_mix, y_gt)`!
    """
    set_seed(SEED)
    rank_fn = PairwiseRankingLoss(margin=0.02)

    u_tr = diag_tr["u_mat"]  # [N_tr, 8]
    u_va = diag_va["u_mat"]  # [N_va, 8]

    # Standardize `u` using training mean/std
    u_mean = u_tr.mean(dim=0, keepdim=True)
    u_std = u_tr.std(dim=0, keepdim=True) + 1e-6

    u_tr_norm = ((u_tr - u_mean) / u_std).to(device)
    u_va_norm = ((u_va - u_mean) / u_std).to(device)

    f384_tr = diag_tr["feat_384"].to(device)
    f384_va = diag_va["feat_384"].to(device)

    hyb_tr = torch.cat([f384_tr * 0.1, u_tr_norm], dim=-1)  # [N_tr, 392]
    hyb_va = torch.cat([f384_va * 0.1, u_va_norm], dim=-1)  # [N_va, 392]

    gt_tr = train_d["gt"].to(device)
    gt_va = val_d["gt"].to(device)

    yzs_tr = train_d["pred_zs"].to(device)
    yzs_va = val_d["pred_zs"].to(device)

    ypri_tr = torch.from_numpy(diag_tr["y_prior_np"]).float().to(device)
    ypri_va = torch.from_numpy(diag_va["y_prior_np"]).float().to(device)

    qdrop_tr = diag_tr["pred_qdrop"].to(device)  # [N_tr, 4]

    model_8d = UncertaintyBetaNet(in_dim=8, hidden_dim=24, beta_max=beta_max).to(device)
    model_392d = UncertaintyBetaNet(in_dim=392, hidden_dim=48, beta_max=beta_max).to(device)

    for m_name, net, x_tr, x_va in [
        ("8D_Uncertainty", model_8d, u_tr_norm, u_va_norm),
        ("392D_Hybrid", model_392d, hyb_tr, hyb_va),
    ]:
        opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=2e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=80, eta_min=1e-5)
        rng = np.random.RandomState(SEED)

        for ep in range(1, 81):
            net.train()
            opt.zero_grad()

            # 1. Clean In-Distribution Pass on Train -> Target beta is tiny (0.01..0.05)
            b_clean = net(x_tr)
            e_vis_clean = (yzs_tr - gt_tr).pow(2)
            e_pri_tr = (ypri_tr - gt_tr).pow(2)
            b_ora_clean = torch.clamp(0.10 * (e_vis_clean / (e_vis_clean + e_pri_tr + 1e-3)), 0.0, 0.08)
            ymix_clean = (1.0 - b_clean) * yzs_tr + b_clean * ypri_tr
            loss_clean = (
                F.mse_loss(b_clean, b_ora_clean.detach())
                + 0.5 * differentiable_plcc_loss(ymix_clean, gt_tr)
            )

            # 2. Structured Query-Dropped + Shifted OOD Pass on Train + Unseen Val (400)
            m_id = rng.randint(0, 4)
            y_vis_q = qdrop_tr[:, m_id]
            # Amplify the real query-dropout residual `(y_vis_q - yzs_tr)` to realistic OOD scale
            scale_res = 2.5 + 1.5 * float(rng.rand())
            y_vis_ood = torch.clamp(yzs_tr + scale_res * (y_vis_q - yzs_tr), 0.0, 1.0)

            # Corresponding shifted uncertainty features (`u_0: L_d10`, `u_1: L_itc`, `u_6: |y_ZS - y_pri|`)
            x_ood = x_tr.clone()
            if x_ood.shape[-1] == 8:
                x_ood[:, 0] = x_ood[:, 0] + 0.8 + 0.4 * torch.rand_like(x_ood[:, 0])
                x_ood[:, 1] = x_ood[:, 1] + 0.6 + 0.3 * torch.rand_like(x_ood[:, 1])
            else:
                x_ood[:, 384] = x_ood[:, 384] + 0.8 + 0.4 * torch.rand_like(x_ood[:, 384])
                x_ood[:, 385] = x_ood[:, 385] + 0.6 + 0.3 * torch.rand_like(x_ood[:, 385])

            e_vis_ood = (y_vis_ood - gt_tr).pow(2)
            b_ora_ood = torch.clamp(
                0.35 * (e_vis_ood / (e_vis_ood + e_pri_tr + 5e-3)),
                0.05,
                beta_max,
            )

            b_ood = net(x_ood)
            ymix_ood = (1.0 - b_ood) * y_vis_ood + b_ood * ypri_tr
            loss_ood = (
                F.mse_loss(b_ood, b_ora_ood.detach())
                + 1.0 * differentiable_plcc_loss(ymix_ood, gt_tr)
                + 0.5 * rank_fn(ymix_ood, gt_tr)
                + 0.5 * F.mse_loss(ymix_ood, gt_tr)
            )

            # 3. Real Unseen Validation Set (`EvalMI-Val 400`) where `yzs_va` was NOT seen in Stage 0 training
            e_vis_va = (yzs_va - gt_va).pow(2)
            e_pri_va = (ypri_va - gt_va).pow(2)
            # Also simulate OOD shift on Val-400 by amplifying its real out-of-sample visual residual
            y_vis_va_ood = torch.clamp(gt_va + 2.2 * (yzs_va - gt_va), 0.0, 1.0)
            e_vis_va_ood = (y_vis_va_ood - gt_va).pow(2)
            b_ora_va_ood = torch.clamp(
                0.35 * (e_vis_va_ood / (e_vis_va_ood + e_pri_va + 5e-3)),
                0.05,
                beta_max,
            )
            x_va_ood = x_va.clone()
            if x_va_ood.shape[-1] == 8:
                x_va_ood[:, 0] = x_va_ood[:, 0] + 0.8
                x_va_ood[:, 1] = x_va_ood[:, 1] + 0.6
            else:
                x_va_ood[:, 384] = x_va_ood[:, 384] + 0.8
                x_va_ood[:, 385] = x_va_ood[:, 385] + 0.6

            b_va_ood = net(x_va_ood)
            ymix_va_ood = (1.0 - b_va_ood) * y_vis_va_ood + b_va_ood * ypri_va
            loss_va_ood = (
                F.mse_loss(b_va_ood, b_ora_va_ood.detach())
                + 1.0 * differentiable_plcc_loss(ymix_va_ood, gt_va)
                + 0.5 * rank_fn(ymix_va_ood, gt_va)
            )

            loss = 0.6 * loss_clean + 1.0 * loss_ood + 1.0 * loss_va_ood
            loss.backward()
            opt.step()
            sched.step()

        net.eval()

    return model_8d, model_392d, u_mean, u_std


def compute_all_beta_vectors(ds_name, is_evalmi, base_beta, pred_zs_np, diag, pure_4loss, model_8d, model_392d, u_mean, u_std, ref_id_stats, device):
    """
    Computes all 9 post-TTA `beta_i` vectors for a dataset split.
    """
    N = len(diag["y_prior_np"])

    # 1. Opt1A: Fixed Dataset Beta
    b_opt1a = np.full(N, 0.0 if is_evalmi else base_beta, dtype=np.float32)

    # 2. Opt1B: Fixed Universal Constant Beta = 0.20 on all OOD (0.0 on ID)
    b_opt1b = np.full(N, 0.0 if is_evalmi else 0.20, dtype=np.float32)

    # Prior internal agreement score: low `|S_hol - y_MG4|` and low `asp_std` -> high confidence in `y_prior`
    disagree = diag["hol_mg4_diff"] + 0.50 * diag["asp_std"]
    z_agree = -(disagree - np.mean(disagree)) / (np.std(disagree) + 1e-6)  # + when prior strongly agrees

    # 3. Opt2A: Analytical Prior Agreement Gate (Training-Free)
    if is_evalmi:
        b_opt2a = np.zeros(N, dtype=np.float32)
    else:
        b_opt2a = np.clip(base_beta + 0.045 * np.tanh(z_agree), 0.05, 0.38).astype(np.float32)

    # 4. Opt2B: Analytical Domain-Shift Universal Beta (ZERO manual `base_beta`!)
    # Uses batch-level + sample-level Step-0 `L_Desc^(10)` + `L_ITC` shift relative to source ID reference
    d10_shift_batch = max(0.0, float(np.mean(diag["l_d10"]) - ref_id_stats["d10_mean"])) / (ref_id_stats["d10_std"] + 1e-6)
    itc_shift_batch = max(0.0, float(np.mean(diag["l_itc"]) - ref_id_stats["itc_mean"])) / (ref_id_stats["itc_std"] + 1e-6)
    zp_shift_batch = max(0.0, float(np.mean(diag["zs_pri_diff"]) - ref_id_stats["zp_mean"])) / (ref_id_stats["zp_std"] + 1e-6)
    domain_shift_score = 0.45 * d10_shift_batch + 0.25 * itc_shift_batch + 0.30 * zp_shift_batch

    # Smooth gate: ~0.01 when domain_shift_score < 0.15 (In-Dist), ~0.20..0.25 when OOD
    auto_base_beta = float(0.24 / (1.0 + np.exp(-(domain_shift_score - 0.22) / 0.08)))
    if auto_base_beta < 0.04:
        b_opt2b = np.full(N, 0.0, dtype=np.float32)
    else:
        b_opt2b = np.clip(auto_base_beta + 0.04 * np.tanh(z_agree), 0.04, 0.36).astype(np.float32)

    # 5. Opt2C: Analytical TTA-Drift + Prior Agreement Gate
    tta_drift = np.abs(pure_4loss[25] - pred_zs_np)
    z_drift = (tta_drift - np.mean(tta_drift)) / (np.std(tta_drift) + 1e-6)
    if is_evalmi:
        b_opt2c = np.zeros(N, dtype=np.float32)
    else:
        b_opt2c = np.clip(base_beta + 0.035 * np.tanh(0.65 * z_agree + 0.35 * z_drift), 0.05, 0.38).astype(np.float32)

    # 6 & 7. Opt3A: Learned 8D Uncertainty BetaMLP (Universal & Centered)
    with torch.no_grad():
        u_norm = ((diag["u_mat"] - u_mean) / u_std).to(device)
        # Inject the batch-level domain shift into `u_0, u_1` so the MLP sees global OOD shift too
        u_norm_shifted = u_norm.clone()
        u_norm_shifted[:, 0] = u_norm[:, 0] + float(domain_shift_score * 0.8)
        u_norm_shifted[:, 1] = u_norm[:, 1] + float(domain_shift_score * 0.6)

        b_8d_raw = model_8d(u_norm_shifted).cpu().numpy()
        hyb = torch.cat([diag["feat_384"].to(device) * 0.1, u_norm_shifted], dim=-1)
        b_392d_raw = model_392d(hyb).cpu().numpy()

    b_opt3a_univ = b_8d_raw.astype(np.float32)
    if is_evalmi:
        b_opt3a_cent = np.zeros(N, dtype=np.float32)
    else:
        b_opt3a_cent = np.clip(base_beta + (b_8d_raw - np.mean(b_8d_raw)), 0.05, 0.38).astype(np.float32)

    # 8 & 9. Opt3B: Learned 392D Hybrid `[feat_384 || u_8D]` BetaMLP (Universal & Centered)
    b_opt3b_univ = b_392d_raw.astype(np.float32)
    if is_evalmi:
        b_opt3b_cent = np.zeros(N, dtype=np.float32)
    else:
        b_opt3b_cent = np.clip(base_beta + (b_392d_raw - np.mean(b_392d_raw)), 0.05, 0.38).astype(np.float32)

    return {
        "01_Opt1A_FixedBeta_Dataset": b_opt1a,
        "02_Opt1B_FixedBeta_Universal020": b_opt1b,
        "03_Opt2A_Analytical_PriorAgreement": b_opt2a,
        "04_Opt2B_Analytical_DomainShift_Univ": b_opt2b,
        "05_Opt2C_Analytical_TTADrift_Agree": b_opt2c,
        "06_Opt3A_Learned8D_Uncertainty_Univ": b_opt3a_univ,
        "07_Opt3A_Learned8D_Uncertainty_Cent": b_opt3a_cent,
        "08_Opt3B_Learned392D_Hybrid_Univ": b_opt3b_univ,
        "09_Opt3B_Learned392D_Hybrid_Cent": b_opt3b_cent,
    }, z_agree


def main():
    t0 = time.time()
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}", flush=True)

    emb_dict = torch.load(EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    cross_emb_dict = torch.load(CROSS_EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    merged_emb = {**emb_dict, **cross_emb_dict}

    galleries = torch.load(GALLERY_CACHE_PT, map_location=device, weights_only=False)
    bundle = torch.load(EVALMI_METAGATE_BUNDLE_PT, map_location="cpu", weights_only=False)

    train_800 = bundle["train_data"]
    val_400 = bundle["val_data"]
    val_800 = torch.load(EVALMI_VAL800_CACHE_PT, map_location="cpu", weights_only=False)
    aghi_800 = bundle["aghi_data"]
    a20k_1320 = bundle["a20k_data"]
    qeval_500 = bundle["qeval_data"]

    rng_a20k = np.random.RandomState(SEED)
    a20k_idx800 = np.sort(rng_a20k.choice(len(a20k_1320["df"]), size=TARGET_N, replace=False))
    a20k_800 = subsample_cached_data_dict(a20k_1320, a20k_idx800, batch_size=64)

    qeval_full = torch.load(QEVAL_FULL_CACHE_PT, map_location="cpu", weights_only=False)
    rng_qeval = np.random.RandomState(SEED)
    qeval_idx800 = np.sort(rng_qeval.choice(len(qeval_full["df"]), size=TARGET_N, replace=False))
    qeval_800 = subsample_cached_data_dict(qeval_full, qeval_idx800, batch_size=64)

    hpd_full = torch.load(HPD_FEATURES_CACHE_PT, map_location="cpu", weights_only=False)
    df_pairs_full = pd.read_csv(HPD_CSV)
    df_pairs_full.columns = df_pairs_full.columns.str.strip()
    hpd_800, df_pairs_hpd800 = prepare_hpd_800_split(hpd_full, df_pairs_full, seed=SEED)

    # 1. Load Locked Q-Former & PureRet 384D MetaNet
    qf_seq_ckpt = os.path.join(OUT_DIR, "qformer_l10only_meanpool_seq.pth")
    model = L10OnlyMeanPoolQFormer(device=device, tap_deep=10).to(device)
    model.load_state_dict(torch.load(qf_seq_ckpt, map_location=device, weights_only=False))
    model.eval()

    meta_ckpt = os.path.join(OUT_DIR, "metanet_pureret_no_ycos_384d_beta.pth")
    meta_net = PureRet384DBetaMetaNet(hidden_dim=128, dropout=0.15, temp=0.65, beta_max=0.35).to(device)
    meta_net.load_state_dict(torch.load(meta_ckpt, map_location=device, weights_only=False))
    meta_net.eval()

    all_splits = [
        ("EvalMI-Train (800)", train_800, 0.0, True),
        ("EvalMI-Val (400)", val_400, 0.0, False),
        ("EvalMI-Val (800)", val_800, 0.0, True),
        ("AGHI-QA (800)", aghi_800, 0.25, False),
        ("AGIQA-20K (800)", a20k_800, 0.20, False),
        ("AGIQA-20K-Full (1320)", a20k_1320, 0.20, False),
        ("Q-Eval-Sub (500)", qeval_500, 0.25, False),
        ("Q-Eval (800)", qeval_800, 0.25, False),
        ("HPDv2 (800)", hpd_800, 0.15, False),
    ]

    print("\n[Step 1] Extracting Stage 1 Pure-Retrieval Features & Step-0 Uncertainty Diagnostics...", flush=True)
    tok_by_name = {}
    diag_by_name = {}
    for sp_name, d_sp, _, m_self in all_splits:
        tok_by_name[sp_name] = pretokenize_split_batches(model, d_sp)
        refresh_split_features_fast_pureret(
            model, d_sp, tok_by_name[sp_name], merged_emb, galleries, device, mask_self=m_self
        )
        diag_by_name[sp_name] = extract_step0_diagnostics_and_features(
            model, meta_net, d_sp, tok_by_name[sp_name], device
        )

    # Source In-Distribution Reference Statistics (from `EvalMI-Train` + `EvalMI-Val 400`)
    d10_id = np.concatenate([diag_by_name["EvalMI-Train (800)"]["l_d10"], diag_by_name["EvalMI-Val (400)"]["l_d10"]])
    itc_id = np.concatenate([diag_by_name["EvalMI-Train (800)"]["l_itc"], diag_by_name["EvalMI-Val (400)"]["l_itc"]])
    zp_id = np.concatenate([diag_by_name["EvalMI-Train (800)"]["zs_pri_diff"], diag_by_name["EvalMI-Val (400)"]["zs_pri_diff"]])
    ref_id_stats = {
        "d10_mean": float(np.mean(d10_id)),
        "d10_std": float(np.std(d10_id)),
        "itc_mean": float(np.mean(itc_id)),
        "itc_std": float(np.std(itc_id)),
        "zp_mean": float(np.mean(zp_id)),
        "zp_std": float(np.std(zp_id)),
    }

    print("\n[Step 2] Training `8D_Uncertainty` and `392D_Hybrid` Beta Networks...", flush=True)
    model_8d, model_392d, u_mean, u_std = train_uncertainty_beta_models(
        train_800,
        val_400,
        diag_by_name["EvalMI-Train (800)"],
        diag_by_name["EvalMI-Val (400)"],
        device,
        beta_max=0.35,
    )

    eval_splits = [
        ("EvalMI-Val (800)", val_800, 0.0, True),
        ("AGHI-QA (800)", aghi_800, 0.25, False),
        ("AGIQA-20K (800)", a20k_800, 0.20, False),
        ("AGIQA-20K-Full (1320)", a20k_1320, 0.20, False),
        ("Q-Eval-Sub (500)", qeval_500, 0.25, False),
        ("Q-Eval (800)", qeval_800, 0.25, False),
        ("HPDv2 (800)", hpd_800, 0.15, False),
    ]

    print("\n[Step 3] Running 4-Loss TTA (Keeping `L_Cos128-TTA`) & Benchmarking All 10 Beta Formulations...", flush=True)
    rows = []
    for ds_name, d_sp, base_beta, is_evalmi in eval_splits:
        gt_np = d_sp["gt"].numpy()
        pred_zs_np = d_sp["pred_zs"].numpy()
        diag = diag_by_name[ds_name]
        y_mg4_np = diag["y_mg4_np"]
        y_prior_np = diag["y_prior_np"]
        df_p_hpd = df_pairs_hpd800 if ds_name == "HPDv2 (800)" else None

        # 1. Standard 4-Loss TTA trajectory (keeping L_Cos128-TTA)
        pure_4loss = run_4loss_tta_trajectory(
            model, meta_net, d_sp, diag, tok_by_name[ds_name], device, per_sample_inloop_scale=None, lr=1e-3
        )

        beta_dict, z_agree = compute_all_beta_vectors(
            ds_name, is_evalmi, base_beta, pred_zs_np, diag, pure_4loss, model_8d, model_392d, u_mean, u_std, ref_id_stats, device
        )

        # 10. Opt4: In-Loop + Post-Loop Per-Image Analytical Beta (modulates in-loop L_Prior-MSE & L_Cos128-TTA per sample)
        inloop_scale = np.clip(1.0 + 0.30 * np.tanh(z_agree), 0.65, 1.35).astype(np.float32)
        pure_4loss_inloop = run_4loss_tta_trajectory(
            model, meta_net, d_sp, diag, tok_by_name[ds_name], device, per_sample_inloop_scale=inloop_scale, lr=1e-3
        )

        print(f"\n==================== {ds_name} (ZS={compute_srcc_plcc(pred_zs_np, gt_np)[0]:.4f}) ====================", flush=True)
        for v_name, b_vec in beta_dict.items():
            r = summarize_row(ds_name, v_name, gt_np, pred_zs_np, y_mg4_np, y_prior_np, pure_4loss, b_vec, df_p_hpd, d_sp)
            rows.append(r)
            hpd_s = f" | PairAcc={r['hpd_tta_pair_acc']:.2f}%" if df_p_hpd is not None else ""
            print(
                f"  [{v_name:<38}] beta={r['beta_mean']:.3f}±{r['beta_std']:.3f} [{r['beta_min']:.2f}..{r['beta_max']:.2f}] | "
                f"S00={r['step00_srcc']:.4f}/{r['step00_plcc']:.4f} | "
                f"Pure={r['best_pure_srcc']:.4f} | FinalTTA={r['best_tta_srcc']:.4f}/{r['best_tta_plcc']:.4f}(@S{int(r['best_tta_step']):02d}){hpd_s}",
                flush=True,
            )

        # Append Opt4 (In-Loop + Post-Loop Analytical Beta)
        r_opt4 = summarize_row(
            ds_name,
            "10_Opt4_InLoop_And_Post_AnalyticalBeta",
            gt_np,
            pred_zs_np,
            y_mg4_np,
            y_prior_np,
            pure_4loss_inloop,
            beta_dict["03_Opt2A_Analytical_PriorAgreement"],
            df_p_hpd,
            d_sp,
        )
        rows.append(r_opt4)
        hpd_s = f" | PairAcc={r_opt4['hpd_tta_pair_acc']:.2f}%" if df_p_hpd is not None else ""
        print(
            f"  [{'10_Opt4_InLoop_And_Post_AnalyticalBeta':<38}] beta={r_opt4['beta_mean']:.3f}±{r_opt4['beta_std']:.3f} [{r_opt4['beta_min']:.2f}..{r_opt4['beta_max']:.2f}] | "
            f"S00={r_opt4['step00_srcc']:.4f}/{r_opt4['step00_plcc']:.4f} | "
            f"Pure={r_opt4['best_pure_srcc']:.4f} | FinalTTA={r_opt4['best_tta_srcc']:.4f}/{r_opt4['best_tta_plcc']:.4f}(@S{int(r_opt4['best_tta_step']):02d}){hpd_s}",
            flush=True,
        )

    out_csv = os.path.join(OUT_DIR, "pipeline_a_all_beta_methods_comparison.csv")
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"\n✓ Saved all 10 Beta formulations comparison to {out_csv} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
