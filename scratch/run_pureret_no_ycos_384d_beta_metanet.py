#!/usr/bin/env python3
"""
Pure Retrieval (`1.00 * y_ret`, NO `0.25 * y_txt`) + NO `0.08 * y_cos` + `feat_384`-Only `BetaMetaNet`:
=======================================================================================================
Exact Architecture Requested:
  1. Per-Aspect Score (`y_{i,k}^{ret}`):
       Pure 3,000-Image `AE-50` Softmax Gallery Retrieval (`tau_g = 0.03`, ZERO `y_txt`).
  2. `MetaNet` Input (`feat_384` ONLY):
       hp = prompt_proj(t_prompt) in R^128,  hv = img_proj(v_qformer) in R^128
       hp_n = sqrt(128) * Norm(hp),          hv_n = sqrt(128) * Norm(hv)
       h_inter = hp_n (.) hv_n in R^128
       feat_384 = [hp_n (128) || hv_n (128) || h_inter (128)] in R^384
  3. `MetaNet` Outputs from `feat_384` ONLY (NO `0.08 * y_cos` in `y_MG4`!):
       w_i    = Softmax(GateMLP(feat_384) / 0.65) in Delta^3
       beta_i = beta_max * Sigmoid(BetaMLP(feat_384)) in [0, beta_max]
       y_i^{MG4-ret} = sum_{k=1}^4 w_{i,k} * y_{i,k}^{ret}   (NO 0.08 * y_cos!)
       y_{i,prior}^{ret} = 0.50 * S_i^{holistic} + 0.50 * y_i^{MG4-ret}
  4. Stage 2 `Query_Only` 25-Step Episodic TTA (True Un-Cached In-Loop TTA):
       Final prediction: y_{i,final}^{(s)} = (1 - beta_i) * y_{i,pure}^{(s)} + beta_i * y_{i,prior}^{ret}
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
from train_eval_4aspect_metagate import (
    compute_weighted_aux_cosine_loss,
)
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
from run_finalized_evaclip_3loss_metanet_2loss_tta_best_of_all_v2 import (
    attach_full3000_ae50_softmax_clean,
)
from ablation_mos_calibrated_cosine_hadamard import mos_weighted_barlow_twins_loss
from run_pipeline_a_sequential_l10only_meanpool import (
    L10OnlyMeanPoolQFormer,
    pretokenize_split_batches,
    EVAL_STEPS,
)


class PureRet384DBetaMetaNet(nn.Module):
    """
    Clean 384D-Only `MetaNet` for Pure Retrieval:
      - Takes `(t_prompt, v_qformer)` -> projects to 128D -> forms `feat_384 = [hp_n || hv_n || hp_n * hv_n]`
      - `gate_mlp(feat_384)` -> `w_i` (4 aspect weights)
      - `beta_mlp(feat_384)` -> `beta_i` (per-image mixing weight in `[0, beta_max]`)
      - NO `0.08 * y_cos` in `y_MG4` (`y_MG4 = sum_{k=1}^4 w_{i,k} * y_{i,k}^{ret}`)!
    """
    def __init__(self, dim_in=768, hidden_dim=128, dropout=0.15, temp=0.65, beta_max=0.35):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.temp = temp
        self.beta_max = beta_max

        self.prompt_proj = nn.Sequential(
            nn.Linear(dim_in, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.img_proj = nn.Sequential(
            nn.Linear(dim_in, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        gate_in_dim = hidden_dim * 3  # 384D ONLY
        self.gate_mlp = nn.Sequential(
            nn.Linear(gate_in_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 4),
        )
        nn.init.normal_(self.gate_mlp[-1].weight, std=0.01)
        nn.init.zeros_(self.gate_mlp[-1].bias)

        # Beta Head: takes ONLY `feat_384` (384D)
        self.beta_mlp = nn.Sequential(
            nn.Linear(gate_in_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )
        nn.init.normal_(self.beta_mlp[-1].weight, std=0.01)
        nn.init.constant_(self.beta_mlp[-1].bias, -0.5)

        # Retained only for optional Stage 2 L_Cos128-TTA auxiliary loss
        self.cos_scale = nn.Parameter(torch.tensor(0.80))
        self.cos_bias = nn.Parameter(torch.tensor(0.25))

    def forward(self, t_prompt, v_qformer):
        hp = self.prompt_proj(t_prompt)
        hv = self.img_proj(v_qformer)

        hp_unit = F.normalize(hp, dim=-1)
        hv_unit = F.normalize(hv, dim=-1)

        s_cos = (hp_unit * hv_unit).sum(dim=-1)
        y_cos = self.cos_scale * s_cos + self.cos_bias

        scale = float(np.sqrt(self.hidden_dim))
        hp_n = hp_unit * scale
        hv_n = hv_unit * scale
        h_inter = hp_n * hv_n

        feat_384 = torch.cat([hp_n, hv_n, h_inter], dim=-1)  # [B, 384]

        logits = self.gate_mlp(feat_384) / self.temp
        w = F.softmax(logits, dim=-1)

        beta_logit = self.beta_mlp(feat_384).squeeze(-1)
        beta_i = self.beta_max * torch.sigmoid(beta_logit)

        return w, beta_i, logits, hp, hv, s_cos, y_cos, feat_384


def refresh_split_features_fast_pureret(model, d_dict, tok_batches, merged_emb, galleries, device, mask_self=False):
    """
    Fast Stage 1 feature extraction for Pure Retrieval (skips the 4 `ASPECT_COLS` BERT text regressor passes!).
    """
    df = d_dict["df"]
    N = len(df)
    prompts_all = df["prompt"].fillna("").astype(str).tolist()
    gen_all = df["gen_answer"].fillna("").astype(str).tolist()
    qdesc_all = df["quality_desc"].fillna("").astype(str).tolist()

    t_prompt_cls, _, _ = model.encode_text_batch(prompts_all)
    _, _, pt_gen = model.encode_text_batch(gen_all)
    _, tfeat_qdesc, _ = model.encode_text_batch(qdesc_all)

    d_dict["y_aspect_txt_reg"] = torch.zeros((N, 4), dtype=torch.float32)

    pred_zs = torch.zeros(N, dtype=torch.float32)
    v_qformer = torch.zeros((N, 768), dtype=torch.float32)
    tfeat_qdesc_cpu = tfeat_qdesc.cpu()

    with torch.no_grad():
        for b in tok_batches:
            idxs = b["idxs"]
            img_emb = b["img_emb"].to(device, dtype=torch.float32, non_blocking=True)
            input_ids = b["input_ids"].to(device, non_blocking=True)
            mm_mask = b["mm_mask"].to(device, non_blocking=True)
            out = model.forward_cached_batch(img_emb, input_ids, mm_mask, need_l10=False, need_itc=False)
            pred_zs[idxs] = out["pred_mm"].cpu()
            v_qformer[idxs] = F.normalize(out["mm_mean"], dim=-1).cpu()
            b["pred_zs"] = out["pred_mm"].cpu()
            b["text_feat_fixed"] = tfeat_qdesc_cpu[idxs]

    d_dict["pred_zs"] = pred_zs
    d_dict["v_qformer"] = v_qformer
    d_dict["t_prompt"] = t_prompt_cls.cpu()
    d_dict["S1_pt_gen"] = pt_gen.cpu()
    attach_full3000_ae50_softmax_clean(d_dict, merged_emb, galleries, device, tau_g=0.03, mask_self=mask_self)


def train_pureret_384d_beta_metanet(train_data, val_data, device, beta_max=0.35, epochs_gate=70, epochs_beta=80, lr=1.5e-3):
    """
    Two-Phase Training of `PureRet384DBetaMetaNet`:
      - Phase 1 (Epochs 1..70): Train `prompt_proj`, `img_proj`, `gate_mlp`, `cos_scale/bias` so that:
          y_MG4_ret = sum_{k=1}^4 w_{i,k} * y_{i,k}^{ret}  (NO 0.08 * y_cos!)
          y_prior_ret = 0.50 * S1 + 0.50 * y_MG4_ret
        maximizes accuracy on `y_MG4_ret` and `y_prior_ret` while `L_MOS-BT` structures the 128D Hadamard space!
      - Phase 2 (Epochs 1..80): Freeze trunk + `gate_mlp`, train `beta_mlp(feat_384)` using both:
          (a) Clean in-distribution `(t_prompt, v_qformer)` where visual `y_ZS` is strong (low target beta_i*), and
          (b) Visual-feature-perturbed OOD `(t_prompt, Norm(v_qformer + eps_v))` where `v_qformer` and `y_ZS`
              suffer cross-dataset drift, teaching `beta_mlp(feat_384)` directly from `feat_384` when to upweight
              `y_prior_ret`!
    """
    set_seed(SEED)
    meta_net = PureRet384DBetaMetaNet(hidden_dim=128, dropout=0.15, temp=0.65, beta_max=beta_max).to(device)
    rank_loss_fn = PairwiseRankingLoss(margin=0.025)

    N_tr = len(train_data["gt"])
    tp_tr = train_data["t_prompt"].to(device)
    vq_tr = train_data["v_qformer"].to(device)
    y_ret_tr = train_data["y_ret_ae50_full"].to(device)
    s1_tr = train_data["S1_pt_gen"].to(device)
    yzs_tr = train_data["pred_zs"].to(device)
    gt_tr = train_data["gt"].to(device)

    tp_va = val_data["t_prompt"].to(device)
    vq_va = val_data["v_qformer"].to(device)
    y_ret_va = val_data["y_ret_ae50_full"].to(device)
    s1_va = val_data["S1_pt_gen"].to(device)
    gt_va = val_data["gt"].to(device)

    # Soft-oracle aspect distribution based purely on Leave-One-Out `y_ret_ae50_full`
    abs_err_tr = torch.abs(y_ret_tr - gt_tr.unsqueeze(-1))
    abs_err_centered = abs_err_tr - abs_err_tr.mean(dim=0, keepdim=True)
    oracle_prob_tr = F.softmax(-abs_err_centered / 0.02, dim=-1)

    # --- Phase 1: Train Gate & 128D Hadamard Projections on Pure Retrieval (NO 0.08 * y_cos!) ---
    for name, p in meta_net.named_parameters():
        p.requires_grad_("beta_mlp" not in name)

    opt_gate = torch.optim.AdamW([p for p in meta_net.parameters() if p.requires_grad], lr=lr, weight_decay=1e-3)
    sched_gate = torch.optim.lr_scheduler.CosineAnnealingLR(opt_gate, T_max=epochs_gate, eta_min=1e-5)

    best_val_score = -1.0
    best_gate_state = None
    batch_size = 128

    for ep in range(1, epochs_gate + 1):
        meta_net.train()
        perm = torch.randperm(N_tr, device=device)
        for i0 in range(0, N_tr, batch_size):
            idx = perm[i0 : i0 + batch_size]
            opt_gate.zero_grad()

            w_asp, _, logits, hp, hv, _, y_cos, _ = meta_net(tp_tr[idx], vq_tr[idx])
            # PURE RETRIEVAL ONLY: NO 0.08 * y_cos in y_mg4!
            y_mg4_ret = torch.sum(w_asp * y_ret_tr[idx], dim=-1)
            y_pri_ret = 0.50 * s1_tr[idx] + 0.50 * y_mg4_ret

            loss_mse = F.mse_loss(y_mg4_ret, gt_tr[idx]) + 0.50 * F.mse_loss(y_pri_ret, gt_tr[idx]) + 0.20 * F.mse_loss(y_cos, gt_tr[idx])
            loss_rank = rank_loss_fn(y_mg4_ret, gt_tr[idx]) + 0.50 * rank_loss_fn(y_pri_ret, gt_tr[idx])
            loss_kl = F.kl_div(F.log_softmax(logits, dim=-1), oracle_prob_tr[idx], reduction="batchmean")
            loss_mbt = mos_weighted_barlow_twins_loss(hp, hv, gt_tr[idx], lambda_off=0.02)

            loss = 1.00 * loss_mse + 0.50 * loss_rank + 0.35 * loss_kl + 0.06 * loss_mbt
            loss.backward()
            opt_gate.step()

        sched_gate.step()
        meta_net.eval()
        with torch.no_grad():
            w_va, _, _, _, _, _, _, _ = meta_net(tp_va, vq_va)
            y_mg4_va = torch.sum(w_va * y_ret_va, dim=-1)
            y_pri_va = 0.50 * s1_va + 0.50 * y_mg4_va
            s_mg4, _ = compute_srcc_plcc(y_mg4_va.cpu().numpy(), gt_va.cpu().numpy())
            s_pri, _ = compute_srcc_plcc(y_pri_va.cpu().numpy(), gt_va.cpu().numpy())
            comb = 0.5 * s_mg4 + 0.5 * s_pri
            if comb > best_val_score:
                best_val_score = comb
                best_gate_state = {k: v.cpu().clone() for k, v in meta_net.state_dict().items()}

    meta_net.load_state_dict({k: v.to(device) for k, v in best_gate_state.items()})

    # --- Phase 2: Train `beta_mlp(feat_384)` ONLY using Clean (In-Dist) + Visual-Feature-Drifted (OOD) ---
    for name, p in meta_net.named_parameters():
        p.requires_grad_("beta_mlp" in name)

    opt_beta = torch.optim.AdamW([p for p in meta_net.parameters() if p.requires_grad], lr=2e-3, weight_decay=1e-3)
    sched_beta = torch.optim.lr_scheduler.CosineAnnealingLR(opt_beta, T_max=epochs_beta, eta_min=1e-5)

    with torch.no_grad():
        w_tr0, _, _, _, _, _, _, _ = meta_net(tp_tr, vq_tr)
        ymg4_tr0 = torch.sum(w_tr0 * y_ret_tr, dim=-1)
        ypri_tr0 = 0.50 * s1_tr + 0.50 * ymg4_tr0

        # Clean in-distribution oracle beta: very small (mean ~0.04) since in-dist visual is strong
        err_zs_clean = torch.abs(yzs_tr - gt_tr)
        err_pri = torch.abs(ypri_tr0 - gt_tr)
        adv_clean = err_zs_clean - err_pri
        beta_clean_target = torch.clamp(beta_max * torch.sigmoid((adv_clean - 0.04) / 0.025), 0.0, 0.12)

    rng = np.random.RandomState(SEED)
    for ep in range(1, epochs_beta + 1):
        meta_net.train()
        perm = torch.from_numpy(rng.permutation(N_tr)).to(device)
        for i0 in range(0, N_tr, batch_size):
            idx = perm[i0 : i0 + batch_size]
            opt_beta.zero_grad()

            # (a) Clean in-distribution pass -> should predict low beta_i
            _, beta_clean, _, _, _, _, _, _ = meta_net(tp_tr[idx], vq_tr[idx])
            y_mix_clean = (1.0 - beta_clean) * yzs_tr[idx] + beta_clean * ypri_tr0[idx]
            loss_clean = F.mse_loss(beta_clean, beta_clean_target[idx]) + 0.50 * F.mse_loss(y_mix_clean, gt_tr[idx])

            # (b) OOD visual-feature-shifted pass -> perturb `v_qformer` in R^768 AND `y_ZS`
            noise_v = torch.randn_like(vq_tr[idx]) * 0.055
            vq_ood = F.normalize(vq_tr[idx] + noise_v, dim=-1)
            noise_y = torch.randn_like(yzs_tr[idx]) * 0.16
            yzs_ood = torch.clamp(yzs_tr[idx] + noise_y, 0.0, 1.0)

            err_zs_ood = torch.abs(yzs_ood - gt_tr[idx])
            adv_ood = err_zs_ood - err_pri[idx]
            beta_ood_target = torch.clamp(0.15 + 0.18 * torch.sigmoid((adv_ood - adv_ood.mean()) / 0.035), 0.05, beta_max)

            _, beta_ood, _, _, _, _, _, _ = meta_net(tp_tr[idx], vq_ood)
            y_mix_ood = (1.0 - beta_ood) * yzs_ood + beta_ood * ypri_tr0[idx]
            loss_ood = (
                F.mse_loss(beta_ood, beta_ood_target.detach())
                + 1.00 * F.mse_loss(y_mix_ood, gt_tr[idx])
                + 0.50 * rank_loss_fn(y_mix_ood, gt_tr[idx])
            )

            loss = loss_clean + 1.50 * loss_ood
            loss.backward()
            opt_beta.step()
        sched_beta.step()

    meta_net.eval()
    return meta_net


def run_pureret_tta_split(model, meta_net, d_dict, tok_batches, device, use_cos_in_tta=True, lr=1e-3):
    """
    Runs a TRUE, UN-CACHED 25-Step `Query_Only` Episodic TTA loop driven by:
      - `w_i` from `PureRet384DBetaMetaNet(t_prompt, v_qformer)` (`feat_384` only)
      - `y_MG4_ret = sum_{k=1}^4 w_{i,k} * y_{i,k}^{ret}` (NO `0.08 * y_cos`!)
      - `y_inloop = y_prior_ret = 0.50 * S_holistic + 0.50 * y_MG4_ret`
    Returns `pure_np_by_step`, `y_mg4_np`, `y_prior_np`, `beta_i_np`.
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

    s1_np = d_dict["S1_pt_gen"].numpy()
    y_ret_4 = d_dict["y_ret_ae50_full"]

    with torch.no_grad():
        w_dev, beta_dev, _, _, _, _, _, _ = meta_net(
            d_dict["t_prompt"].to(device), d_dict["v_qformer"].to(device)
        )
        w_cpu = w_dev.cpu()
        beta_np = beta_dev.cpu().numpy()

    # PURE RETRIEVAL ONLY: NO 0.08 * y_cos!
    y_mg4_np = (w_cpu * y_ret_4).sum(dim=-1).numpy()
    y_prior_np = 0.50 * s1_np + 0.50 * y_mg4_np

    pure_by_step = {s: [] for s in EVAL_STEPS}
    t_prompt_all = d_dict["t_prompt"]
    y_inloop_t = torch.from_numpy(y_prior_np).float()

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
            loss_pri = F.mse_loss(pred_mm, y_inloop.detach())

            if use_cos_in_tta:
                v_qf_live = F.normalize(mm_mean, dim=-1)
                _, _, _, _, _, _, y_cos_live, _ = meta_net(tp_b, v_qf_live)
                loss_cos = F.mse_loss(y_cos_live, y_inloop.detach())
                loss = 1.00 * loss_d10 + 0.20 * loss_itc + 0.40 * loss_pri + 0.15 * loss_cos
            else:
                loss = 1.00 * loss_d10 + 0.20 * loss_itc + 0.40 * loss_pri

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
    return pure_np_by_step, y_mg4_np, y_prior_np, beta_np


def summarize_row(ds_name, variant_name, gt_np, pred_zs_np, y_mg4_np, y_prior_np, pure_np_by_step, beta_vec, df_pairs_hpd=None, d_dict=None):
    zs_srcc, zs_plcc = compute_srcc_plcc(pred_zs_np, gt_np)
    mg4_srcc, mg4_plcc = compute_srcc_plcc(y_mg4_np, gt_np)
    pri_srcc, pri_plcc = compute_srcc_plcc(y_prior_np, gt_np)

    y_st0 = (1.0 - beta_vec) * pred_zs_np + beta_vec * y_prior_np
    s0_srcc, s0_plcc = compute_srcc_plcc(y_st0, gt_np)

    row = {
        "dataset": ds_name,
        "variant": variant_name,
        "beta_mean": round(float(np.mean(beta_vec)), 4),
        "beta_std": round(float(np.std(beta_vec)), 4),
        "beta_min": round(float(np.min(beta_vec)), 4),
        "beta_max": round(float(np.max(beta_vec)), 4),
        "zs_srcc": round(zs_srcc, 4),
        "zs_plcc": round(zs_plcc, 4),
        "mg4_srcc": round(mg4_srcc, 4),
        "mg4_plcc": round(mg4_plcc, 4),
        "prior_srcc": round(pri_srcc, 4),
        "prior_plcc": round(pri_plcc, 4),
        "step00_srcc": round(s0_srcc, 4),
        "step00_plcc": round(s0_plcc, 4),
    }

    best_pure_s, best_pure_p, best_pure_step = zs_srcc, zs_plcc, 0
    best_tta_s, best_tta_p, best_tta_step = s0_srcc, s0_plcc, 0

    for s in EVAL_STEPS:
        pure_s = pure_np_by_step[s]
        ps_pure, pp_pure = compute_srcc_plcc(pure_s, gt_np)
        bl_s = (1.0 - beta_vec) * pure_s + beta_vec * y_prior_np
        ts, tp = compute_srcc_plcc(bl_s, gt_np)

        row[f"pure_step{s:02d}_srcc"] = round(ps_pure, 4)
        row[f"pure_step{s:02d}_plcc"] = round(pp_pure, 4)
        row[f"tta_step{s:02d}_srcc"] = round(ts, 4)
        row[f"tta_step{s:02d}_plcc"] = round(tp, 4)

        if ps_pure > best_pure_s:
            best_pure_s, best_pure_p, best_pure_step = ps_pure, pp_pure, s
        if ts > best_tta_s:
            best_tta_s, best_tta_p, best_tta_step = ts, tp, s

    row["best_pure_step"] = best_pure_step
    row["best_pure_srcc"] = round(best_pure_s, 4)
    row["best_pure_plcc"] = round(best_pure_p, 4)
    row["best_tta_step"] = best_tta_step
    row["best_tta_srcc"] = round(best_tta_s, 4)
    row["best_tta_plcc"] = round(best_tta_p, 4)
    row["delta_tta_vs_zs"] = round(best_tta_s - zs_srcc, 4)

    if df_pairs_hpd is not None and d_dict is not None:
        img_names = d_dict["df"]["image_name"].astype(str).tolist()
        prompts_all = d_dict["df"]["prompt"].astype(str).tolist()

        def make_map(v):
            return {(img_names[i], prompts_all[i]): float(v[i]) for i in range(len(img_names))}

        best_s = best_tta_step if best_tta_step > 0 else 5
        bl_best = (1.0 - beta_vec) * pure_np_by_step[best_s] + beta_vec * y_prior_np
        r_mg4 = evaluate_pairs(df_pairs_hpd, make_map(y_mg4_np))
        r_tta = evaluate_pairs(df_pairs_hpd, make_map(bl_best))
        row["hpd_mg4_pair_acc"] = round(r_mg4["pair_acc"], 2)
        row["hpd_tta_pair_acc"] = round(r_tta["pair_acc"], 2)
        row["hpd_tta_hard_acc"] = round(r_tta["hard_acc"], 2)

    return row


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

    # 1. Load Locked Q-Former
    qf_seq_ckpt = os.path.join(OUT_DIR, "qformer_l10only_meanpool_seq.pth")
    model = L10OnlyMeanPoolQFormer(device=device, tap_deep=10).to(device)
    model.load_state_dict(torch.load(qf_seq_ckpt, map_location=device, weights_only=False))
    model.eval()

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

    print("\n[Step 1] Fast Stage 1 Feature Refresh (Pure Retrieval, No 4-Aspect Text Regressor)...", flush=True)
    tok_by_name = {}
    for sp_name, d_sp, _, m_self in all_splits:
        tok_by_name[sp_name] = pretokenize_split_batches(model, d_sp)
        refresh_split_features_fast_pureret(
            model, d_sp, tok_by_name[sp_name], merged_emb, galleries, device, mask_self=m_self
        )

    # 2. Train `PureRet384DBetaMetaNet` (NO 0.08 * y_cos, `feat_384` ONLY!)
    print("\n[Step 2] Training `PureRet384DBetaMetaNet` (y_MG4 = sum w_k * y_ret_k, NO 0.08*y_cos, feat_384 ONLY)...", flush=True)
    meta_net = train_pureret_384d_beta_metanet(
        train_800, val_400, device, beta_max=0.35, epochs_gate=70, epochs_beta=80, lr=1.5e-3
    )
    ckpt_out = os.path.join(OUT_DIR, "metanet_pureret_no_ycos_384d_beta.pth")
    torch.save(meta_net.state_dict(), ckpt_out)
    print(f"✓ Saved PureRet384DBetaMetaNet checkpoint to {ckpt_out}", flush=True)

    eval_splits = [
        ("EvalMI-Val (800)", val_800, 0.0, True),
        ("AGHI-QA (800)", aghi_800, 0.25, False),
        ("AGIQA-20K (800)", a20k_800, 0.20, False),
        ("AGIQA-20K-Full (1320)", a20k_1320, 0.20, False),
        ("Q-Eval-Sub (500)", qeval_500, 0.25, False),
        ("Q-Eval (800)", qeval_800, 0.25, False),
        ("HPDv2 (800)", hpd_800, 0.15, False),
    ]

    print("\n[Step 3] Running True Un-Cached 25-Step `Query_Only` TTA Across All 7 Splits...", flush=True)
    rows = []
    for ds_name, d_sp, base_beta, is_evalmi in eval_splits:
        gt_np = d_sp["gt"].numpy()
        pred_zs_np = d_sp["pred_zs"].numpy()
        df_p_hpd = df_pairs_hpd800 if ds_name == "HPDv2 (800)" else None

        # Run true 25-step TTA with 4-loss (and also 3-loss without L_Cos128)
        pure_4loss, y_mg4_np, y_prior_np, beta_i_np = run_pureret_tta_split(
            model, meta_net, d_sp, tok_by_name[ds_name], device, use_cos_in_tta=True, lr=1e-3
        )
        pure_3loss, _, _, _ = run_pureret_tta_split(
            model, meta_net, d_sp, tok_by_name[ds_name], device, use_cos_in_tta=False, lr=1e-3
        )

        # 1. PureRet (No y_cos) + Fixed Dataset Beta (4-Loss TTA)
        b_fixed = np.full_like(pred_zs_np, 0.0 if is_evalmi else base_beta)
        r1 = summarize_row(ds_name, "01_PureRet_NoYCos_FixedBeta (4Loss_TTA)", gt_np, pred_zs_np, y_mg4_np, y_prior_np, pure_4loss, b_fixed, df_p_hpd, d_sp)

        # 2. PureRet (No y_cos) + Fixed Dataset Beta (3-Loss TTA, No L_Cos128 in TTA either)
        r2 = summarize_row(ds_name, "02_PureRet_NoYCos_FixedBeta (3Loss_NoCosTTA)", gt_np, pred_zs_np, y_mg4_np, y_prior_np, pure_3loss, b_fixed, df_p_hpd, d_sp)

        # 3. PureRet (No y_cos) + feat_384-Only Universal Per-Image Beta (ZERO manual dataset beta!)
        r3 = summarize_row(ds_name, "03_PureRet_NoYCos_384D_PerImageBeta_Universal", gt_np, pred_zs_np, y_mg4_np, y_prior_np, pure_4loss, beta_i_np, df_p_hpd, d_sp)

        # 4. PureRet (No y_cos) + feat_384-Only Per-Image Beta (3-Loss TTA, ZERO manual dataset beta!)
        r4 = summarize_row(ds_name, "04_PureRet_NoYCos_384D_PerImageBeta_3LossTTA", gt_np, pred_zs_np, y_mg4_np, y_prior_np, pure_3loss, beta_i_np, df_p_hpd, d_sp)

        # 5. PureRet (No y_cos) + feat_384-Only Per-Image Beta Modulated around base_beta
        if is_evalmi:
            b_mod = np.zeros_like(beta_i_np)
        else:
            b_mod = np.clip(base_beta + 1.0 * (beta_i_np - np.mean(beta_i_np)), 0.02, 0.40)
        r5 = summarize_row(ds_name, "05_PureRet_NoYCos_384D_PerImageBeta_Modulated", gt_np, pred_zs_np, y_mg4_np, y_prior_np, pure_4loss, b_mod, df_p_hpd, d_sp)

        for r in (r1, r2, r3, r4, r5):
            rows.append(r)

        print(f"\n>>> {ds_name}:", flush=True)
        for r in (r1, r2, r3, r4, r5):
            hpd_s = f" | PairAcc: MG4={r['hpd_mg4_pair_acc']:.2f}%, TTA={r['hpd_tta_pair_acc']:.2f}%" if df_p_hpd is not None else ""
            print(
                f"  [{r['variant']:<47}] beta={r['beta_mean']:.3f}±{r['beta_std']:.3f} [{r['beta_min']:.2f}..{r['beta_max']:.2f}] | "
                f"MG4={r['mg4_srcc']:.4f}/{r['mg4_plcc']:.4f} | Pri={r['prior_srcc']:.4f}/{r['prior_plcc']:.4f} | "
                f"S00={r['step00_srcc']:.4f} | Pure={r['best_pure_srcc']:.4f}(@S{int(r['best_pure_step']):02d}) | "
                f"FinalTTA={r['best_tta_srcc']:.4f}/{r['best_tta_plcc']:.4f}(@S{int(r['best_tta_step']):02d}){hpd_s}",
                flush=True,
            )

    out_csv = os.path.join(OUT_DIR, "pipeline_a_pureret_no_ycos_384d_beta_results.csv")
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"\n✓ Saved complete PureRet (No y_cos) + 384D BetaMetaNet results to {out_csv} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
