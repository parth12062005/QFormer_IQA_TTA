#!/usr/bin/env python3
"""
Ablation & Verification of MOS-Proportional 128D Cosine Similarity in Hadamard MetaNet:
  Core Idea:
    Since `s_i^{cos} = cos(h_i^{prompt}, h_i^{vis}) = sum_{c=1}^{128} (h_hat_i^{prompt} * h_hat_i^{vis})_c`
    is literally the sum of the 128 normalized Hadamard coordinates, forcing `s_i^{cos} -> 1` uniformly
    for ALL images (as in standard InfoNCE / Barlow Twins) erases quality magnitude from the Hadamard product!
    Instead, `s_i^{cos}` should be HIGHER when Ground-Truth MOS `y_i` is higher, and LOWER when `y_i` is lower.

We benchmark 6 variants across EvalMI-Val (400), AGHI-QA (800), AGIQA-20K (1320), Q-Eval (500), and HPDv2 (7,725 pairs):
  0. `0_Baseline_Unaligned_Hadamard`           : No alignment loss on 128D projections.
  1. `1_Uniform_Cosine_Align (Standard BT+NCE)`: Pushes `cos(hp, hv) -> 1` equally for high-MOS and low-MOS images.
  2. `2_MOS_Direct_MSE_Cosine (cos == MOS)`    : Regresses `s_i^{cos} = sum_c (hp_n * hv_n)_c` directly to `y_i` (MOS).
  3. `3_MOS_Monotonic_RankCorr_Cosine`         : Enforces `y_i > y_j => s_i^{cos} > s_j^{cos}` via Pairwise Rank + Pearson Corr loss.
  4. `4_MOS_Weighted_BarlowTwins_Plus_MOS_Cos` : High-MOS images anchor the 128D orthogonal coordinate axes (MOS-weighted Barlow Twins)
                                                 while `s_i^{cos}` is trained to scale monotonically with MOS `y_i`.
  5. `5_Unified_MOS_Calibrated_Hadamard`       : Combines Tied Base + MOS-Weighted Barlow Twins + 4x32D Aspect Subspace +
                                                 MOS-Calibrated Cosine (`s_i^{cos}`) fed into both the MetaNet gate and quality prior.
"""

import os
import sys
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
from train_eval_metanet_full3k_ae50_softmax import (
    GALLERY_CACHE_PT,
    EVALMI_METAGATE_BUNDLE_PT,
    HPD_FEATURES_CACHE_PT,
    SEED,
    set_seed,
    attach_full3000_ae50_softmax,
)
from eval_hpd_benchmark import HPD_CSV, evaluate_pairs


class MOSCalibratedHadamardMetaNet(nn.Module):
    """
    128D Hadamard MetaNet where the 128D projections `h_prompt` and `h_vis` are trained so that:
      1. Coordinate `c` of `h_prompt` aligns with coordinate `c` of `h_vis`.
      2. Overall cosine similarity `s_cos = <hp_norm, hv_norm> = sum_{c=1}^{128} (hp_norm * hv_norm)_c`
         is higher for higher-MOS images and lower for lower-MOS images!
    """
    def __init__(self, mode="baseline", dim_in=768, hidden_dim=128, dropout=0.15, temp=0.65):
        super().__init__()
        self.mode = mode
        self.hidden_dim = hidden_dim
        self.temp = temp
        self.use_shared = mode in ("mos_bt_cos", "unified_mos")

        if self.use_shared:
            self.shared_linear = nn.Linear(dim_in, hidden_dim)
            self.res_p = nn.Linear(dim_in, hidden_dim)
            self.res_v = nn.Linear(dim_in, hidden_dim)
            nn.init.zeros_(self.res_p.weight)
            nn.init.zeros_(self.res_p.bias)
            nn.init.zeros_(self.res_v.weight)
            nn.init.zeros_(self.res_v.bias)
            self.ln_p = nn.LayerNorm(hidden_dim)
            self.ln_v = nn.LayerNorm(hidden_dim)
            self.drop = nn.Dropout(dropout)
        else:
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

        # 4 x 32D Aspect Subspace teachers (maps 50D AE-50 -> 32D per aspect)
        self.aspect_proj = nn.ModuleList([nn.Linear(50, hidden_dim // 4, bias=False) for _ in range(4)])

        # Learnable affine calibration mapping `s_cos in [-1, 1]` -> predicted MOS score `y_cos in [0, 1]`
        self.cos_scale = nn.Parameter(torch.tensor(0.80))
        self.cos_bias = nn.Parameter(torch.tensor(0.25))

        # Gate MLP takes `[hp_n (128), hv_n (128), hp_n * hv_n (128), s_cos (1), block_cos (4)]` = 389D
        self.use_cos_in_gate = mode in ("mos_mse", "mos_rank_corr", "mos_bt_cos", "unified_mos")
        gate_in_dim = (hidden_dim * 3 + 5) if self.use_cos_in_gate else (hidden_dim * 3)

        self.gate_mlp = nn.Sequential(
            nn.Linear(gate_in_dim, 48),
            nn.LayerNorm(48),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(48, 4),
        )
        nn.init.normal_(self.gate_mlp[-1].weight, std=0.01)
        nn.init.zeros_(self.gate_mlp[-1].bias)

    def encode_128d(self, t_prompt, v_qformer):
        if self.use_shared:
            hp = self.drop(F.gelu(self.ln_p(self.shared_linear(t_prompt) + 0.30 * self.res_p(t_prompt))))
            hv = self.drop(F.gelu(self.ln_v(self.shared_linear(v_qformer) + 0.30 * self.res_v(v_qformer))))
        else:
            hp = self.prompt_proj(t_prompt)
            hv = self.img_proj(v_qformer)
        return hp, hv

    def forward(self, t_prompt, v_qformer):
        hp, hv = self.encode_128d(t_prompt, v_qformer)
        hp_unit = F.normalize(hp, dim=-1)
        hv_unit = F.normalize(hv, dim=-1)

        # Overall 128D cosine similarity s_cos = sum_{c=1}^{128} (hp_unit * hv_unit)_c
        s_cos = (hp_unit * hv_unit).sum(dim=-1)  # [B]
        y_cos = self.cos_scale * s_cos + self.cos_bias  # [B] calibrated MOS estimate from 128D cosine

        # Scaled normalized vectors so each coordinate has O(1) variance
        hp_n = hp_unit * np.sqrt(self.hidden_dim)
        hv_n = hv_unit * np.sqrt(self.hidden_dim)

        if self.mode == "baseline":
            h_inter = hp * hv
            feat = torch.cat([hp, hv, h_inter], dim=-1)
        elif not self.use_cos_in_gate:
            h_inter = hp_n * hv_n
            feat = torch.cat([hp_n, hv_n, h_inter], dim=-1)
        else:
            h_inter = hp_n * hv_n
            # 4 block-wise cosine similarities [B, 4]
            block_cos = (hp_unit.view(-1, 4, 32) * hv_unit.view(-1, 4, 32)).sum(dim=-1) * 4.0
            feat = torch.cat([hp_n, hv_n, h_inter, s_cos.unsqueeze(-1), block_cos], dim=-1)

        logits = self.gate_mlp(feat) / self.temp
        w_aspect = F.softmax(logits, dim=-1)
        return w_aspect, logits, hp, hv, s_cos, y_cos


def mos_weighted_barlow_twins_loss(hp, hv, gt_mos, lambda_off=0.02):
    """
    MOS-Weighted Barlow Twins Loss:
      Weights each sample i by its Ground-Truth MOS `w_i = 0.25 + 0.75 * clamp(gt_mos_i, min=0.1)` when computing
      the 128x128 cross-correlation matrix C_{c,d}, so HIGH-MOS images strongly anchor the 128 aligned coordinate axes
      while LOW-MOS images can deviate along broken quality channels!
    """
    B, D = hp.shape
    weights = 0.25 + 0.75 * torch.clamp(gt_mos, min=0.10)
    weights = weights / (weights.sum() + 1e-6)  # [B], sums to 1

    mean_p = (weights.unsqueeze(-1) * hp).sum(dim=0, keepdim=True)
    mean_v = (weights.unsqueeze(-1) * hv).sum(dim=0, keepdim=True)
    var_p = (weights.unsqueeze(-1) * (hp - mean_p).pow(2)).sum(dim=0, keepdim=True).sqrt() + 1e-5
    var_v = (weights.unsqueeze(-1) * (hv - mean_v).pow(2)).sum(dim=0, keepdim=True).sqrt() + 1e-5

    hp_std = (hp - mean_p) / var_p
    hv_std = (hv - mean_v) / var_v

    # Weighted cross-correlation matrix [128, 128]
    C = torch.matmul((hp_std * weights.unsqueeze(-1)).T, hv_std)
    on_diag = torch.diagonal(C).add_(-1.0).pow_(2).sum() / float(D)
    n = C.size(0)
    off_diag = C.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten().pow(2).sum() / float(D)
    return on_diag + lambda_off * off_diag


def uniform_barlow_infonce_loss(hp, hv):
    B, D = hp.shape
    hp_std = (hp - hp.mean(dim=0, keepdim=True)) / (hp.std(dim=0, keepdim=True) + 1e-5)
    hv_std = (hv - hv.mean(dim=0, keepdim=True)) / (hv.std(dim=0, keepdim=True) + 1e-5)
    C = torch.matmul(hp_std.T, hv_std) / float(B)
    on_diag = torch.diagonal(C).add_(-1.0).pow_(2).sum() / float(D)
    off_diag = C.flatten()[:-1].view(D - 1, D + 1)[:, 1:].flatten().pow(2).sum() / float(D)
    loss_bt = on_diag + 0.02 * off_diag

    hp_n = F.normalize(hp, dim=-1)
    hv_n = F.normalize(hv, dim=-1)
    logits = torch.matmul(hp_n, hv_n.T) / 0.10
    labels = torch.arange(B, device=hp.device)
    loss_nce = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
    return 0.03 * loss_bt + 0.02 * loss_nce


def pearson_corr_loss(pred, target):
    """
    1 - Pearson correlation between `pred` (e.g., `s_cos`) and `target` (`gt_mos`).
    Directly enforces higher `s_cos` for higher MOS and lower `s_cos` for lower MOS!
    """
    vx = pred - pred.mean()
    vy = target - target.mean()
    corr = (vx * vy).sum() / (vx.pow(2).sum().sqrt() * vy.pow(2).sum().sqrt() + 1e-6)
    return 1.0 - corr


def block4x32_mos_aspect_loss(model, hp, hv, tgt_ae50, gt_mos):
    """
    Aligns the 4 x 32D blocks of `hp` and `hv` with the 4 AE-50 aspect embeddings,
    modulated by `gt_mos` for the visual branch so high-MOS visual blocks align strongly.
    """
    B = hp.size(0)
    hp_blocks = hp.view(B, 4, 32)
    hv_blocks = hv.view(B, 4, 32)
    loss_blk = 0.0
    for k in range(4):
        z_k = F.normalize(model.aspect_proj[k](tgt_ae50[:, k, :]), dim=-1)
        hp_k = F.normalize(hp_blocks[:, k, :], dim=-1)
        hv_k = F.normalize(hv_blocks[:, k, :], dim=-1)
        cos_v = (hv_k * z_k).sum(dim=-1)
        loss_blk = loss_blk + (1.0 - (hp_k * z_k).sum(dim=-1)).mean() + (cos_v - gt_mos).pow(2).mean()
    return loss_blk / 8.0


def evaluate_cosine_mos_diagnostics(model, d_dict, device):
    """
    Measures:
      1. `mean_cos_high_mos` : Mean `cos(hp, hv)` on top-25% highest-MOS images
      2. `mean_cos_low_mos`  : Mean `cos(hp, hv)` on bottom-25% lowest-MOS images
      3. `delta_cos_hi_lo`   : `mean_cos_high_mos - mean_cos_low_mos` (should be strongly positive!)
      4. `cos_mos_srcc`      : Standalone Spearman correlation between `s_cos = cos(hp, hv)` and GT MOS!
      5. `cos_mos_plcc`      : Standalone Pearson correlation between `s_cos = cos(hp, hv)` and GT MOS!
      6. `diag_channel_corr` : Mean same-channel cross-correlation `1/128 sum_c C_{c,c}`
    """
    with torch.no_grad():
        tp = d_dict["t_prompt"].to(device)
        vq = d_dict["v_qformer"].to(device)
        gt = d_dict["gt"].numpy()
        _, _, hp, hv, s_cos_t, _ = model(tp, vq)
        s_cos = s_cos_t.cpu().numpy()

        q75 = np.percentile(gt, 75)
        q25 = np.percentile(gt, 25)
        cos_hi = float(s_cos[gt >= q75].mean())
        cos_lo = float(s_cos[gt <= q25].mean())
        delta_cos = cos_hi - cos_lo
        cos_srcc, cos_plcc = compute_srcc_plcc(s_cos, gt)

        B, D = hp.shape
        hp_std = (hp - hp.mean(dim=0, keepdim=True)) / (hp.std(dim=0, keepdim=True) + 1e-5)
        hv_std = (hv - hv.mean(dim=0, keepdim=True)) / (hv.std(dim=0, keepdim=True) + 1e-5)
        C = torch.matmul(hp_std.T, hv_std) / float(B)
        diag_corr = float(torch.diagonal(C).mean().item())

    return {
        "cos_high_mos": round(cos_hi, 4),
        "cos_low_mos": round(cos_lo, 4),
        "delta_hi_minus_lo": round(delta_cos, 4),
        "cos_vs_mos_srcc": round(cos_srcc, 4),
        "cos_vs_mos_plcc": round(cos_plcc, 4),
        "diag_channel_corr": round(diag_corr, 4),
    }


def train_mos_calibrated_metanet(train_data, val_data, tgt_ae50_tr, device, mode="baseline", epochs=60, lr=1.5e-3):
    set_seed(SEED)
    meta_net = MOSCalibratedHadamardMetaNet(mode=mode, hidden_dim=128, dropout=0.15, temp=0.65).to(device)
    optimizer = torch.optim.AdamW(meta_net.parameters(), lr=lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    rank_loss_fn = PairwiseRankingLoss(margin=0.025)

    N_tr = len(train_data["gt"])
    t_prompt_tr = train_data["t_prompt"].to(device)
    v_qf_tr = train_data["v_qformer"].to(device)
    y_asp_tr = train_data["y_fused_ae50_full"].to(device)
    y_ret_tr = train_data["y_ret_ae50_full"].to(device)
    gt_tr = train_data["gt"].to(device)
    ae50_tr = tgt_ae50_tr.to(device)

    t_prompt_va = val_data["t_prompt"].to(device)
    v_qf_va = val_data["v_qformer"].to(device)
    y_asp_va = val_data["y_fused_ae50_full"].to(device)
    gt_va = val_data["gt"].to(device)

    # Compute oracle routing targets from pure 4-aspect retrieval errors (column-centered so all 4 aspects compete fairly)
    abs_err_tr = torch.abs(y_ret_tr - gt_tr.unsqueeze(-1))
    abs_err_centered = abs_err_tr - abs_err_tr.mean(dim=0, keepdim=True)
    oracle_prob_tr = F.softmax(-abs_err_centered / 0.02, dim=-1)

    batch_size = 128
    best_val_srcc = -1.0
    best_state = None

    for ep in range(1, epochs + 1):
        meta_net.train()
        perm = torch.randperm(N_tr, device=device)
        for i0 in range(0, N_tr, batch_size):
            idx = perm[i0 : i0 + batch_size]
            optimizer.zero_grad()

            w_asp, logits, hp, hv, s_cos, y_cos = meta_net(t_prompt_tr[idx], v_qf_tr[idx])
            y_meta = torch.sum(w_asp * y_asp_tr[idx], dim=-1)
            if mode == "unified_mos":
                # Blend 92% 4-Aspect Softmax Fusion + 8% Direct Calibrated 128D Cosine Quality Signal
                y_meta = 0.92 * y_meta + 0.08 * y_cos

            loss_mse = F.mse_loss(y_meta, gt_tr[idx])
            loss_rank = rank_loss_fn(y_meta, gt_tr[idx])
            loss_kl = F.kl_div(F.log_softmax(logits, dim=-1), oracle_prob_tr[idx], reduction="batchmean")
            entropy = -torch.sum(w_asp * torch.log(torch.clamp(w_asp, min=1e-6)), dim=-1).mean()
            batch_mean_w = w_asp.mean(dim=0)
            loss_bal = F.mse_loss(batch_mean_w, oracle_prob_tr[idx].mean(dim=0))

            loss = loss_mse + 0.5 * loss_rank + 0.35 * loss_kl + 0.10 * loss_bal - 0.02 * entropy

            if mode == "uniform_cos":
                loss = loss + uniform_barlow_infonce_loss(hp, hv)
            elif mode == "mos_mse":
                # Direct MSE between s_cos = cos(hp, hv) and ground-truth MOS y_i
                loss_cos_mse = F.mse_loss(s_cos, gt_tr[idx]) + F.mse_loss(y_cos, gt_tr[idx])
                loss = loss + 0.20 * loss_cos_mse
            elif mode == "mos_rank_corr":
                # Monotonic rank + Pearson correlation between s_cos and y_i
                loss_cos_rank = rank_loss_fn(s_cos, gt_tr[idx])
                loss_cos_corr = pearson_corr_loss(s_cos, gt_tr[idx])
                loss_cos_cal = F.mse_loss(y_cos, gt_tr[idx])
                loss = loss + 0.15 * loss_cos_rank + 0.10 * loss_cos_corr + 0.10 * loss_cos_cal
            elif mode == "mos_bt_cos":
                # MOS-Weighted Barlow Twins + MOS-Monotonic Cosine
                loss_mbt = mos_weighted_barlow_twins_loss(hp, hv, gt_tr[idx], lambda_off=0.02)
                loss_cos_rank = rank_loss_fn(s_cos, gt_tr[idx])
                loss_cos_corr = pearson_corr_loss(s_cos, gt_tr[idx])
                loss_cos_cal = F.mse_loss(y_cos, gt_tr[idx])
                loss = loss + 0.06 * loss_mbt + 0.15 * loss_cos_rank + 0.10 * loss_cos_corr + 0.10 * loss_cos_cal
            elif mode == "unified_mos":
                loss_mbt = mos_weighted_barlow_twins_loss(hp, hv, gt_tr[idx], lambda_off=0.02)
                loss_blk = block4x32_mos_aspect_loss(meta_net, hp, hv, ae50_tr[idx], gt_tr[idx])
                loss_cos_rank = rank_loss_fn(s_cos, gt_tr[idx])
                loss_cos_corr = pearson_corr_loss(s_cos, gt_tr[idx])
                loss_cos_cal = F.mse_loss(y_cos, gt_tr[idx])
                loss = (
                    loss
                    + 0.06 * loss_mbt
                    + 0.05 * loss_blk
                    + 0.15 * loss_cos_rank
                    + 0.10 * loss_cos_corr
                    + 0.12 * loss_cos_cal
                )

            loss.backward()
            optimizer.step()

        scheduler.step()
        meta_net.eval()
        with torch.no_grad():
            w_va, _, _, _, _, y_cos_va = meta_net(t_prompt_va, v_qf_va)
            y_meta_va = torch.sum(w_va * y_asp_va, dim=-1)
            if mode == "unified_mos":
                y_meta_va = 0.92 * y_meta_va + 0.08 * y_cos_va
            srcc_va, _ = compute_srcc_plcc(y_meta_va.cpu().numpy(), gt_va.cpu().numpy())
            if srcc_va > best_val_srcc:
                best_val_srcc = srcc_va
                best_state = {k: v.cpu().clone() for k, v in meta_net.state_dict().items()}

    meta_net.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    meta_net.eval()
    print(f"  [Trained MOSCalibratedHadamardMetaNet ({mode:14s})] Best Val SRCC: {best_val_srcc:.4f}")
    return meta_net


def main():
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
    train_data = bundle["train_data"]
    val_data = bundle["val_data"]
    aghi_data = bundle["aghi_data"]
    a20k_data = bundle["a20k_data"]
    qeval_data = bundle["qeval_data"]

    for d_split, m_self in [(train_data, True), (val_data, False), (aghi_data, False), (a20k_data, False), (qeval_data, False)]:
        attach_full3000_ae50_softmax(d_split, merged_emb, galleries, device, tau_g=0.03, mask_self=m_self)

    tr_names = train_data["df"]["image_name"].astype(str).tolist()
    tgt_ae50_tr = torch.zeros((len(tr_names), 4, 50), dtype=torch.float32)
    for idx_r, nm in enumerate(tr_names):
        if nm in merged_emb:
            tgt_ae50_tr[idx_r] = F.normalize(merged_emb[nm].float(), dim=-1)

    modes = [
        ("0_Baseline_Unaligned_Hadamard", "baseline"),
        ("1_Uniform_Cosine_Align (cos -> 1 for all)", "uniform_cos"),
        ("2_MOS_Direct_MSE_Cosine (cos -> MOS)", "mos_mse"),
        ("3_MOS_Monotonic_RankCorr_Cosine", "mos_rank_corr"),
        ("4_MOS_Weighted_BT_Plus_MOS_Cosine", "mos_bt_cos"),
        ("5_Unified_MOS_Calibrated_Hadamard", "unified_mos"),
    ]

    trained_models = {}
    for label, m_code in modes:
        trained_models[label] = train_mos_calibrated_metanet(train_data, val_data, tgt_ae50_tr, device, mode=m_code)

    torch.save(
        trained_models["5_Unified_MOS_Calibrated_Hadamard"].state_dict(),
        os.path.join(OUT_DIR, "unified_mos_calibrated_128d_hadamard_metanet.pth"),
    )

    cos_diag_rows = []
    perf_rows = []
    weight_rows = []

    for ds_name, d_dict in [
        ("EvalMI-Val (400)", val_data),
        ("AGHI-QA (800)", aghi_data),
        ("AGIQA-20K (1320)", a20k_data),
        ("Q-Eval (500)", qeval_data),
    ]:
        gt = d_dict["gt"].numpy()
        pred_zs = d_dict["pred_zs"].numpy()
        s1 = d_dict["S1_pt_gen"].numpy()
        s3 = d_dict["S3_pt_4d"].numpy()
        y_ret_4 = d_dict["y_ret_ae50_full"]
        y_fused_4 = d_dict["y_fused_ae50_full"]
        post_w = 0.20 if ("EvalMI" in ds_name or "AGIQA" in ds_name) else 0.25

        for label, m_code in modes:
            net = trained_models[label]
            diag_info = evaluate_cosine_mos_diagnostics(net, d_dict, device)
            cos_diag_rows.append({"dataset": ds_name, "method": label, **diag_info})

            with torch.no_grad():
                w_dev, _, _, _, s_cos_dev, y_cos_dev = net(d_dict["t_prompt"].to(device), d_dict["v_qformer"].to(device))
                w_cpu = w_dev.cpu()
                y_cos_np = np.clip(y_cos_dev.cpu().numpy(), 0.0, 1.0)

            win = np.argmax(w_cpu.numpy(), axis=1)
            weight_rows.append({
                "dataset": ds_name,
                "method": label,
                "top1_Tech%": round(float((win == 0).mean() * 100), 1),
                "top1_Aes%": round(float((win == 1).mean() * 100), 1),
                "top1_Nat%": round(float((win == 2).mean() * 100), 1),
                "top1_Def%": round(float((win == 3).mean() * 100), 1),
            })

            y_ret = (w_cpu * y_ret_4).sum(dim=-1).numpy()
            y_fus = (w_cpu * y_fused_4).sum(dim=-1).numpy()
            if m_code == "unified_mos":
                y_fus = 0.92 * y_fus + 0.08 * y_cos_np
            y_pr = (0.35 * s1 + 0.15 * s3 + 0.50 * y_fus) if "Q-Eval" in ds_name else (0.50 * s1 + 0.50 * y_fus)
            beta0 = 0.0 if "EvalMI" in ds_name else (post_w * float(1.0 - np.exp(-15.0 / 2.5)))
            y_st0 = (1.0 - beta0) * pred_zs + beta0 * y_pr

            rs, rp = compute_srcc_plcc(y_ret, gt)
            fs, fp = compute_srcc_plcc(y_fus, gt)
            ps, pp = compute_srcc_plcc(y_pr, gt)
            s0s, s0p = compute_srcc_plcc(y_st0, gt)

            perf_rows.append({
                "dataset": ds_name,
                "method": label,
                "pure_ret_srcc": round(rs, 4),
                "pure_ret_plcc": round(rp, 4),
                "fused_mg4_srcc": round(fs, 4),
                "fused_mg4_plcc": round(fp, 4),
                "hybrid_prior_srcc": round(ps, 4),
                "hybrid_prior_plcc": round(pp, 4),
                "step00_srcc": round(s0s, 4),
                "step00_plcc": round(s0p, 4),
            })

    # HPDv2 check
    if os.path.exists(HPD_FEATURES_CACHE_PT):
        hpd_data = torch.load(HPD_FEATURES_CACHE_PT, map_location="cpu", weights_only=False)
        attach_full3000_ae50_softmax(hpd_data, merged_emb, galleries, device, tau_g=0.03, mask_self=False)
        df_pairs = pd.read_csv(HPD_CSV)
        df_pairs.columns = df_pairs.columns.str.strip()
        img_names = hpd_data["df"]["image_name"].astype(str).tolist()
        prompts_all = hpd_data["df"]["prompt"].astype(str).tolist()
        make_score_map = lambda vals: {(img_names[i], prompts_all[i]): float(vals[i]) for i in range(len(img_names))}
        s1_h = hpd_data["S1_pt_gen"].numpy()
        s3_h = hpd_data["S3_pt_4d"].numpy()

        print("\n================ HPDv2 MOS-CALIBRATED 128D COSINE METHODS ================")
        for label, m_code in modes:
            net = trained_models[label]
            with torch.no_grad():
                w_dev, _, _, _, s_cos_h, y_cos_h = net(hpd_data["t_prompt"].to(device), hpd_data["v_qformer"].to(device))
                w_h = w_dev.cpu()
                s_cos_np = s_cos_h.cpu().numpy()
                y_cos_np = np.clip(y_cos_h.cpu().numpy(), 0.0, 1.0)
            y_ret_h = (w_h * hpd_data["y_ret_ae50_full"]).sum(dim=-1).numpy()
            y_fus_h = (w_h * hpd_data["y_fused_ae50_full"]).sum(dim=-1).numpy()
            if m_code == "unified_mos":
                y_fus_h = 0.92 * y_fus_h + 0.08 * y_cos_np
            y_s13_h = 0.35 * s1_h + 0.15 * s3_h + 0.50 * y_fus_h
            r_cos = evaluate_pairs(df_pairs, make_score_map(s_cos_np))
            r_ret = evaluate_pairs(df_pairs, make_score_map(y_ret_h))
            r_pr = evaluate_pairs(df_pairs, make_score_map(y_s13_h))
            print(
                f"  [{label:42s}] StandaloneCos: {r_cos['pair_acc']:5.2f}% ({r_cos['prompt_srcc']:.4f}) | "
                f"PureRet: {r_ret['pair_acc']:5.2f}% ({r_ret['prompt_srcc']:.4f}) | "
                f"Prior: {r_pr['pair_acc']:5.2f}% ({r_pr['prompt_srcc']:.4f})"
            )

    df_cos = pd.DataFrame(cos_diag_rows)
    df_perf = pd.DataFrame(perf_rows)
    df_w = pd.DataFrame(weight_rows)
    out_csv = os.path.join(OUT_DIR, "ablation_mos_calibrated_cosine_hadamard.csv")
    df_perf.to_csv(out_csv, index=False)
    df_cos.to_csv(os.path.join(OUT_DIR, "ablation_mos_calibrated_cosine_diagnostics.csv"), index=False)

    print("\n================ 128D COSINE SIMILARITY vs. MOS DIAGNOSTICS ================")
    print(df_cos.to_string(index=False))
    print("\n================ QUALITY PREDICTION PERFORMANCE ================")
    print(df_perf.to_string(index=False))
    print("\n================ TOP-1 ASPECT ROUTING DISTRIBUTION ================")
    print(df_w.to_string(index=False))
    print(f"\n✓ Saved CSV: {out_csv}")


if __name__ == "__main__":
    main()
