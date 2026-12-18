#!/usr/bin/env python3
"""
Per-Image Learned Mixing Weight `beta_i` via `BetaMetaNet` on Locked `Pipeline A`:
==================================================================================
Tests using `MetaNet` to output a per-image optimal mixing weight `beta_i` for combining
the adapted Q-Former prediction `y_pure^(s)` and the static prior `y_prior = 0.50*S_holistic + 0.50*y_MG4`:
    y_final^(s) = (1 - beta_i) * y_pure^(s) + beta_i * y_prior

Evaluates 5 clean variants across all 7 splits (`EvalMI-Val 800`, `AGHI-QA 800`, `AGIQA-20K 800`,
`AGIQA-20K-Full 1320`, `Q-Eval-Sub 500`, `Q-Eval 800`, `HPDv2 800`):
  0. `00_Fixed_Dataset_Beta (Baseline Pipeline A)` : Fixed scalar beta per dataset (0.00 / 0.15 / 0.20 / 0.25)
  1. `01_BetaMetaNet_Pure384D_Universal`           : Pure 384D Hadamard BetaHead (`beta_i in [0, 0.35]`, ZERO manual dataset beta!)
  2. `02_BetaMetaNet_Disagreement387D_Universal`   : 387D (384D Hadamard + s_cos + |y_ZS - y_prior| + (y_ZS - y_prior)) BetaHead (ZERO manual dataset beta!)
  3. `03_BetaMetaNet_PerImage_Modulated`           : Per-image learned `beta_i` modulation around base beta (`clip(beta_0 + (beta_i - mean(beta)), 0, 0.40)`)
  4. `04_Joint_BetaMetaNet_InLoop_and_PostMix`     : Jointly trained `BetaMetaNet` where `beta_i` weights both in-loop `L_Prior-MSE` and post-TTA mixing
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
from eval_hpd_benchmark import HPD_CSV
from ablation_mos_calibrated_cosine_hadamard import mos_weighted_barlow_twins_loss
from ablation_clean_384d_unshared_metanet import CleanMetaNet
from run_pipeline_a_sequential_l10only_meanpool import (
    L10OnlyMeanPoolQFormer,
    pretokenize_split_batches,
    refresh_split_features_with_model,
    EVAL_STEPS,
    ALPHA_COS,
)


class BetaMetaNet(nn.Module):
    """
    Extends the Clean `384D` Unshared `MetaNet` with a dedicated `BetaHead` that outputs
    per-image mixing weight `beta_i in [0, beta_max]` alongside the 4 aspect weights `w_i`.
    """
    def __init__(
        self,
        hidden_dim=128,
        dropout=0.15,
        temp=0.65,
        beta_max=0.35,
        use_disagreement_feats=False,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.temp = temp
        self.beta_max = beta_max
        self.use_disagreement_feats = use_disagreement_feats

        self.prompt_proj = nn.Sequential(
            nn.Linear(768, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.img_proj = nn.Sequential(
            nn.Linear(768, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        gate_in_dim = hidden_dim * 3  # 384D
        self.gate_mlp = nn.Sequential(
            nn.Linear(gate_in_dim, 48),
            nn.LayerNorm(48),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(48, 4),
        )

        # Dedicated Beta Head: takes 384D (or 387D with s_cos, |y_ZS - y_prior|, y_ZS - y_prior)
        beta_in_dim = gate_in_dim + (3 if use_disagreement_feats else 0)
        self.beta_mlp = nn.Sequential(
            nn.Linear(beta_in_dim, 32),
            nn.LayerNorm(32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

        self.cos_scale = nn.Parameter(torch.tensor(0.80))
        self.cos_bias = nn.Parameter(torch.tensor(0.25))

    def load_from_clean_metanet(self, clean_meta: CleanMetaNet):
        with torch.no_grad():
            self.prompt_proj.load_state_dict(clean_meta.prompt_proj.state_dict())
            self.img_proj.load_state_dict(clean_meta.img_proj.state_dict())
            self.gate_mlp.load_state_dict(clean_meta.gate_mlp.state_dict())
            self.cos_scale.copy_(clean_meta.cos_scale)
            self.cos_bias.copy_(clean_meta.cos_bias)

    def forward(self, t_prompt, v_qformer, y_zs=None, y_prior=None):
        hp = self.prompt_proj(t_prompt)
        hv = self.img_proj(v_qformer)

        hp_norm = F.normalize(hp, dim=-1)
        hv_norm = F.normalize(hv, dim=-1)
        scale = float(np.sqrt(self.hidden_dim))

        h_inter = (hp_norm * hv_norm) * float(self.hidden_dim)
        s_cos = (hp_norm * hv_norm).sum(dim=-1)
        y_cos = self.cos_scale * s_cos + self.cos_bias

        feat_384 = torch.cat([hp_norm * scale, hv_norm * scale, h_inter], dim=-1)
        logits = self.gate_mlp(feat_384)
        w = F.softmax(logits / self.temp, dim=-1)

        if self.use_disagreement_feats:
            if y_zs is None or y_prior is None:
                extra = torch.zeros((feat_384.size(0), 3), dtype=feat_384.dtype, device=feat_384.device)
            else:
                diff = (y_zs - y_prior).unsqueeze(-1)
                abs_diff = torch.abs(diff)
                extra = torch.cat([s_cos.unsqueeze(-1), abs_diff, diff], dim=-1)
            beta_in = torch.cat([feat_384, extra], dim=-1)
        else:
            beta_in = feat_384

        beta_logit = self.beta_mlp(beta_in).squeeze(-1)
        beta_i = self.beta_max * torch.sigmoid(beta_logit)
        return w, beta_i, hp, hv, s_cos, y_cos


def train_beta_metanet(
    base_clean_meta,
    train_data,
    val_data,
    device,
    use_disagreement_feats=False,
    freeze_base_trunk=True,
    beta_max=0.35,
    epochs=80,
    lr=2e-3,
):
    """
    Trains `BetaMetaNet` on `EvalMI-Train (800)`:
      - Computes Oracle Relative-Error Advantage Target `beta_i*`:
          delta_e_i = |y_ZS_i - y_GT_i| - |y_prior_i - y_GT_i|
          beta_i*   = beta_max * sigmoid((delta_e_i - mean(delta_e)) / 0.035)
      - Also applies Simulated OOD Visual Perturbation (`y_ZS_pert = y_ZS + eps`) and optimizes:
          L_Mix = MSE((1 - beta_i)*y_ZS_pert + beta_i*y_prior, y_GT) + 0.50 * Rank(y_mix, y_GT)
                + 2.00 * MSE(beta_i, beta_i*)
    """
    set_seed(SEED)
    model = BetaMetaNet(
        hidden_dim=128,
        dropout=0.15,
        temp=0.65,
        beta_max=beta_max,
        use_disagreement_feats=use_disagreement_feats,
    ).to(device)
    model.load_from_clean_metanet(base_clean_meta)

    if freeze_base_trunk:
        for name, p in model.named_parameters():
            if "beta_mlp" not in name:
                p.requires_grad_(False)
            else:
                p.requires_grad_(True)
        opt_params = [p for p in model.parameters() if p.requires_grad]
    else:
        for p in model.parameters():
            p.requires_grad_(True)
        opt_params = list(model.parameters())

    optimizer = torch.optim.AdamW(opt_params, lr=lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    rank_fn = PairwiseRankingLoss(margin=0.05)

    tp_tr = train_data["t_prompt"].to(device)
    vq_tr = train_data["v_qformer"].to(device)
    y_ret_tr = train_data["y_ret_ae50_full"].to(device)
    y_fus_tr = train_data["y_fused_ae50_full"].to(device)
    gt_tr = train_data["gt"].to(device)
    yzs_tr = train_data["pred_zs"].to(device)
    s1_tr = train_data["S1_pt_gen"].to(device)

    with torch.no_grad():
        err_tr = torch.abs(y_ret_tr - gt_tr.unsqueeze(-1))
        err_tr_centered = err_tr - err_tr.mean(dim=0, keepdim=True)
        p_oracle_tr = F.softmax(-err_tr_centered / 0.02, dim=-1)

        w0, _, _, _, _, ycos0 = base_clean_meta(tp_tr, vq_tr)
        ymg4_0 = (1.0 - ALPHA_COS) * (w0 * y_fus_tr).sum(dim=-1) + ALPHA_COS * ycos0
        ypri_0 = 0.50 * s1_tr + 0.50 * ymg4_0

        # Relative error advantage of prior vs visual ZS
        delta_e = torch.abs(yzs_tr - gt_tr) - torch.abs(ypri_0 - gt_tr)
        delta_e_centered = delta_e - delta_e.mean()
        beta_oracle_tr = beta_max * torch.sigmoid(delta_e_centered / 0.030)

    N = tp_tr.size(0)
    rng = np.random.RandomState(SEED)

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.from_numpy(rng.permutation(N)).to(device)
        for start in range(0, N, 128):
            idx = perm[start : start + 128]
            optimizer.zero_grad()

            # Simulate cross-dataset OOD visual drift on y_zs during training
            noise = torch.randn_like(yzs_tr[idx]) * 0.14
            yzs_noisy = torch.clamp(yzs_tr[idx] + noise, 0.0, 1.0)

            w, beta_b, hp, hv, _, y_cos = model(
                tp_tr[idx], vq_tr[idx], y_zs=yzs_noisy, y_prior=ypri_0[idx]
            )
            y_fus_b = (w * y_fus_tr[idx]).sum(dim=-1)
            y_mg4_b = (1.0 - ALPHA_COS) * y_fus_b + ALPHA_COS * y_cos
            y_pri_b = 0.50 * s1_tr[idx] + 0.50 * y_mg4_b

            # Also evaluate clean input to beta_mlp
            _, beta_clean_b, _, _, _, _ = model(
                tp_tr[idx], vq_tr[idx], y_zs=yzs_tr[idx], y_prior=y_pri_b.detach()
            )

            y_mix_noisy = (1.0 - beta_b) * yzs_noisy + beta_b * y_pri_b
            loss_mix = F.mse_loss(y_mix_noisy, gt_tr[idx]) + 0.50 * rank_fn(y_mix_noisy, gt_tr[idx])
            loss_beta_oracle = F.mse_loss(beta_clean_b, beta_oracle_tr[idx]) + 0.50 * F.mse_loss(beta_b, beta_oracle_tr[idx])

            if freeze_base_trunk:
                loss = loss_mix + 2.50 * loss_beta_oracle
            else:
                loss_mse = F.mse_loss(y_mg4_b, gt_tr[idx])
                loss_rank = rank_fn(y_mg4_b, gt_tr[idx])
                loss_kl = F.kl_div(torch.log(w + 1e-8), p_oracle_tr[idx], reduction="batchmean")
                loss_bt = mos_weighted_barlow_twins_loss(hp, hv, gt_tr[idx])
                loss_stage1 = 1.00 * loss_mse + 0.50 * loss_rank + 0.35 * loss_kl + 0.06 * loss_bt
                loss = loss_stage1 + 0.50 * loss_mix + 1.50 * loss_beta_oracle

            loss.backward()
            optimizer.step()
        scheduler.step()

    model.eval()
    return model


def precompute_pure_tta_trajectories(model, meta_net, splits_list, tok_by_name, device):
    """
    Runs the locked 25-step `Query_Only` TTA once per split and caches `pure_by_step[s]` (for s in 1..25)
    plus `pred_zs`, `y_mg4`, `y_prior`, `t_prompt`, `v_qformer`, `gt` so all post-mixing BetaMetaNet
    variants can be evaluated instantaneously!
    """
    cached_trajs = {}
    for p in meta_net.parameters():
        p.requires_grad_(False)
    meta_net.eval()

    for p in model.parameters():
        p.requires_grad_(False)
    model.model.query_tokens.requires_grad_(True)
    tta_params = [model.model.query_tokens]
    q_snap = model.model.query_tokens.detach().clone()

    for ds_name, d_dict, base_beta, is_evalmi in splits_list:
        gt_np = d_dict["gt"].numpy()
        pred_zs_np = d_dict["pred_zs"].numpy()
        s1_np = d_dict["S1_pt_gen"].numpy()
        y_fused_4 = d_dict["y_fused_ae50_full"]

        with torch.no_grad():
            w_dev, _, _, _, s_cos_0, y_cos_0 = meta_net(
                d_dict["t_prompt"].to(device), d_dict["v_qformer"].to(device)
            )
            w_cpu = w_dev.cpu()
            y_cos_np = y_cos_0.cpu().numpy()

        y_fus_pure = (w_cpu * y_fused_4).sum(dim=-1).numpy()
        y_mg4_np = (1.0 - ALPHA_COS) * y_fus_pure + ALPHA_COS * y_cos_np
        y_prior_np = 0.50 * s1_np + 0.50 * y_mg4_np

        pure_by_step = {s: [] for s in EVAL_STEPS}
        t_prompt_all = d_dict["t_prompt"]
        y_inloop_t = torch.from_numpy(y_prior_np).float()
        max_step = max(EVAL_STEPS)

        for b in tok_by_name[ds_name]:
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

            optimizer = torch.optim.AdamW(tta_params, lr=1e-3)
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
                v_qf_live = F.normalize(mm_mean, dim=-1)
                _, _, _, _, _, y_cos_live = meta_net(tp_b, v_qf_live)
                loss_cos = F.mse_loss(y_cos_live, y_inloop.detach())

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

        cached_trajs[ds_name] = {
            "gt_np": gt_np,
            "pred_zs_np": pred_zs_np,
            "y_mg4_np": y_mg4_np,
            "y_prior_np": y_prior_np,
            "base_beta": base_beta,
            "is_evalmi": is_evalmi,
            "pure_np_by_step": {s: torch.cat(pure_by_step[s]).numpy() for s in EVAL_STEPS},
        }
        print(f"  -> Cached 25-step trajectory for {ds_name}")
    return cached_trajs


def run_inloop_beta_weighted_tta(model, beta_meta, d_dict, tok_batches, is_evalmi, device):
    """
    Variant 04: Uses `BetaMetaNet`'s learned `w_i` AND `beta_i` BOTH inside the TTA loop
    (weighting each sample's prior anchor by `beta_i / mean(beta)`) AND for post-TTA mixing!
    """
    max_step = max(EVAL_STEPS)
    for p in beta_meta.parameters():
        p.requires_grad_(False)
    beta_meta.eval()

    for p in model.parameters():
        p.requires_grad_(False)
    model.model.query_tokens.requires_grad_(True)
    tta_params = [model.model.query_tokens]
    q_snap = model.model.query_tokens.detach().clone()

    gt_np = d_dict["gt"].numpy()
    pred_zs_np = d_dict["pred_zs"].numpy()
    s1_np = d_dict["S1_pt_gen"].numpy()
    y_fused_4 = d_dict["y_fused_ae50_full"]

    with torch.no_grad():
        tp_dev = d_dict["t_prompt"].to(device)
        vq_dev = d_dict["v_qformer"].to(device)
        w_0, _, _, _, _, y_cos_0 = beta_meta(tp_dev, vq_dev)
        y_fus_pure = (w_0.cpu() * y_fused_4).sum(dim=-1).numpy()
        y_mg4_np = (1.0 - ALPHA_COS) * y_fus_pure + ALPHA_COS * y_cos_0.cpu().numpy()
        y_prior_np = 0.50 * s1_np + 0.50 * y_mg4_np

        _, beta_dev, _, _, _, _ = beta_meta(
            tp_dev,
            vq_dev,
            y_zs=d_dict["pred_zs"].to(device),
            y_prior=torch.from_numpy(y_prior_np).float().to(device),
        )
        w_cpu = w_0.cpu()
        beta_np = beta_dev.cpu().numpy()

    pure_by_step = {s: [] for s in EVAL_STEPS}
    t_prompt_all = d_dict["t_prompt"]
    y_inloop_t = torch.from_numpy(y_prior_np).float()
    beta_t = torch.from_numpy(beta_np).float()
    beta_rel_t = beta_t / (beta_t.mean() + 1e-6)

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
        b_rel = beta_rel_t[idxs_cpu].to(device, non_blocking=True)

        optimizer = torch.optim.AdamW(tta_params, lr=1e-3)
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
            # Per-image beta-weighted in-loop prior MSE!
            loss_pri = (b_rel.detach() * (pred_mm - y_inloop.detach()) ** 2).mean()
            v_qf_live = F.normalize(mm_mean, dim=-1)
            _, _, _, _, _, y_cos_live = beta_meta(tp_b, v_qf_live)
            loss_cos = (b_rel.detach() * (y_cos_live - y_inloop.detach()) ** 2).mean()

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
    return pure_np_by_step, y_prior_np, beta_np


def summarize_variant_row(ds_name, variant_name, gt_np, pred_zs_np, y_prior_np, pure_np_by_step, beta_vec):
    zs_srcc, zs_plcc = compute_srcc_plcc(pred_zs_np, gt_np)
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
        "prior_srcc": round(pri_srcc, 4),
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
        row[f"tta_step{s:02d}_srcc"] = round(ts, 4)
        row[f"tta_step{s:02d}_plcc"] = round(tp, 4)

        if ps_pure > best_pure_s:
            best_pure_s, best_pure_p, best_pure_step = ps_pure, pp_pure, s
        if ts > best_tta_s:
            best_tta_s, best_tta_p, best_tta_step = ts, tp, s

    row["best_pure_step"] = best_pure_step
    row["best_pure_srcc"] = round(best_pure_s, 4)
    row["best_tta_step"] = best_tta_step
    row["best_tta_srcc"] = round(best_tta_s, 4)
    row["best_tta_plcc"] = round(best_tta_p, 4)
    row["delta_tta_vs_zs"] = round(best_tta_s - zs_srcc, 4)
    return row


def main():
    t0 = time.time()
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    emb_dict = torch.load(EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    cross_emb_dict = torch.load(CROSS_EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    merged_emb = {}
    merged_emb.update(emb_dict)
    merged_emb.update(cross_emb_dict)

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
    hpd_800, _ = prepare_hpd_800_split(hpd_full, df_pairs_full, seed=SEED)

    # 1. Load Locked Pipeline A Q-Former & CleanMetaNet
    qf_seq_ckpt = os.path.join(OUT_DIR, "qformer_l10only_meanpool_seq.pth")
    meta_seq_ckpt = os.path.join(OUT_DIR, "metanet_l10only_meanpool_seq.pth")

    model = L10OnlyMeanPoolQFormer(device=device, tap_deep=10).to(device)
    model.load_state_dict(torch.load(qf_seq_ckpt, map_location=device, weights_only=False))
    model.eval()

    base_clean_meta = CleanMetaNet(hidden_dim=128, dropout=0.15, temp=0.65, use_shared=False, use_cos_in_gate=False).to(device)
    base_clean_meta.load_state_dict(torch.load(meta_seq_ckpt, map_location=device, weights_only=False))
    base_clean_meta.eval()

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

    print("\n[Step 1] Refreshing Stage 1 Features Across All Splits...")
    tok_by_name = {}
    for sp_name, d_sp, _, m_self in all_splits:
        tok_by_name[sp_name] = pretokenize_split_batches(model, d_sp)
        refresh_split_features_with_model(
            model, d_sp, tok_by_name[sp_name], merged_emb, galleries, device, mask_self=m_self
        )

    # 2. Train the 3 BetaMetaNet Variants on EvalMI-Train (800)
    print("\n[Step 2] Training BetaMetaNet Variants on EvalMI-Train (800)...")
    beta_meta_384 = train_beta_metanet(
        base_clean_meta, train_800, val_400, device,
        use_disagreement_feats=False, freeze_base_trunk=True, beta_max=0.35, epochs=80, lr=2e-3,
    )
    beta_meta_387 = train_beta_metanet(
        base_clean_meta, train_800, val_400, device,
        use_disagreement_feats=True, freeze_base_trunk=True, beta_max=0.35, epochs=80, lr=2e-3,
    )
    beta_meta_joint = train_beta_metanet(
        base_clean_meta, train_800, val_400, device,
        use_disagreement_feats=True, freeze_base_trunk=False, beta_max=0.35, epochs=80, lr=1.5e-3,
    )

    torch.save(beta_meta_387.state_dict(), os.path.join(OUT_DIR, "beta_metanet_387d_seq.pth"))

    eval_splits = [
        ("EvalMI-Val (800)", val_800, 0.0, True),
        ("AGHI-QA (800)", aghi_800, 0.25, False),
        ("AGIQA-20K (800)", a20k_800, 0.20, False),
        ("AGIQA-20K-Full (1320)", a20k_1320, 0.20, False),
        ("Q-Eval-Sub (500)", qeval_500, 0.25, False),
        ("Q-Eval (800)", qeval_800, 0.25, False),
        ("HPDv2 (800)", hpd_800, 0.15, False),
    ]

    print("\n[Step 3] Caching Base 25-Step Pure TTA Trajectories Across All 7 Evaluation Splits...")
    cached_trajs = precompute_pure_tta_trajectories(model, base_clean_meta, eval_splits, tok_by_name, device)

    print("\n[Step 4] Evaluating All 5 Beta Variants Across All 7 Splits...")
    rows = []
    for ds_name, d_sp, base_beta, is_evalmi in eval_splits:
        ct = cached_trajs[ds_name]
        gt_np = ct["gt_np"]
        pred_zs_np = ct["pred_zs_np"]
        y_prior_np = ct["y_prior_np"]
        pure_by_s = ct["pure_np_by_step"]

        with torch.no_grad():
            tp_dev = d_sp["t_prompt"].to(device)
            vq_dev = d_sp["v_qformer"].to(device)
            yzs_dev = d_sp["pred_zs"].to(device)
            ypri_dev = torch.from_numpy(y_prior_np).float().to(device)

            _, b_384_dev, _, _, _, _ = beta_meta_384(tp_dev, vq_dev)
            _, b_387_dev, _, _, _, _ = beta_meta_387(tp_dev, vq_dev, y_zs=yzs_dev, y_prior=ypri_dev)

            b_384 = b_384_dev.cpu().numpy()
            b_387 = b_387_dev.cpu().numpy()

        # Variant 00: Fixed Dataset Beta (Baseline Pipeline A)
        b_fixed = np.full_like(pred_zs_np, 0.0 if is_evalmi else base_beta)
        rows.append(summarize_variant_row(ds_name, "00_Fixed_Dataset_Beta (Baseline)", gt_np, pred_zs_np, y_prior_np, pure_by_s, b_fixed))

        # Variant 01: Pure 384D Universal BetaMetaNet (Zero manual dataset beta!)
        rows.append(summarize_variant_row(ds_name, "01_BetaMetaNet_Pure384D_Universal", gt_np, pred_zs_np, y_prior_np, pure_by_s, b_384))

        # Variant 02: Disagreement-Aware 387D Universal BetaMetaNet (Zero manual dataset beta!)
        rows.append(summarize_variant_row(ds_name, "02_BetaMetaNet_Disagreement387D_Universal", gt_np, pred_zs_np, y_prior_np, pure_by_s, b_387))

        # Variant 03: Per-Image Beta Modulation around base_beta
        if is_evalmi:
            b_mod = np.zeros_like(b_387)
        else:
            b_mod = np.clip(base_beta + 1.50 * (b_387 - np.mean(b_387)), 0.02, 0.45)
        rows.append(summarize_variant_row(ds_name, "03_BetaMetaNet_PerImage_Modulated", gt_np, pred_zs_np, y_prior_np, pure_by_s, b_mod))

        # Variant 04: Joint BetaMetaNet (In-Loop Beta-Weighted TTA + Post-TTA Beta Mixing)
        pure_j, y_pri_j, b_joint = run_inloop_beta_weighted_tta(model, beta_meta_joint, d_sp, tok_by_name[ds_name], is_evalmi, device)
        rows.append(summarize_variant_row(ds_name, "04_Joint_BetaMetaNet_InLoop_and_PostMix", gt_np, pred_zs_np, y_pri_j, pure_j, b_joint))

        print(f"\n>>> Results on {ds_name}:")
        for r in rows[-5:]:
            print(
                f"  [{r['variant']:<41}] beta={r['beta_mean']:.3f}±{r['beta_std']:.3f} [{r['beta_min']:.2f}..{r['beta_max']:.2f}] | "
                f"ZS={r['zs_srcc']:.4f} | S00={r['step00_srcc']:.4f} | "
                f"S05={r['tta_step05_srcc']:.4f} | S15={r['tta_step15_srcc']:.4f} | S25={r['tta_step25_srcc']:.4f} | "
                f"BestTTA={r['best_tta_srcc']:.4f}/{r['best_tta_plcc']:.4f} (@S{int(r['best_tta_step']):02d}, d={r['delta_tta_vs_zs']:+.4f})"
            )

    out_csv = os.path.join(OUT_DIR, "pipeline_a_beta_metanet_results.csv")
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"\n✓ Saved BetaMetaNet results to {out_csv} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
