#!/home/ovais/miniconda/envs/qwen_vl/bin/python
"""
Fast 10-Second Minimal Check: Training `CleanMetaNet` (`384D -> 48 -> 4`) Directly to Maximize SRCC / PLCC and Minimize MAE:
  - M0_Baseline_Current       : 1.00 L_MSE + 0.50 L_Rank + 0.35 L_KL + 0.06 L_MOS_BT
  - M1_MAE_Only_NoKL          : 1.00 L_MAE + 0.06 L_MOS_BT
  - M2_SRCC_PLCC_Only_NoKL    : 1.00 L_PLCC + 1.00 L_SoftSRCC + 0.50 L_Rank + 0.06 L_MOS_BT
  - M3_MAE_SRCC_PLCC_NoKL     : 1.00 L_MAE + 0.50 L_PLCC + 0.50 L_SoftSRCC + 0.50 L_Rank + 0.06 L_MOS_BT
  - M4_MAE_SRCC_PLCC_WithKL   : 1.00 L_MAE + 0.50 L_PLCC + 0.50 L_SoftSRCC + 0.50 L_Rank + 0.35 L_KL + 0.06 L_MOS_BT
"""

import os
import sys
import time
import numpy as np
import pandas as pd
import torch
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
)
from eval_hpd_benchmark import HPD_CSV
from ablation_mos_calibrated_cosine_hadamard import mos_weighted_barlow_twins_loss
from eval_balanced_800_all_datasets import (
    QEVAL_FULL_CACHE_PT,
    EVALMI_VAL800_CACHE_PT,
    TARGET_N,
    prepare_hpd_800_split,
)
from run_finalized_evaclip_3loss_metanet_2loss_tta_best_of_all_v2 import (
    attach_full3000_ae50_softmax_clean,
)
from ablation_clean_384d_unshared_metanet import CleanMetaNet, fast_subsample_1d2d_only

ALPHA_COS = 0.08
VARIANTS = [
    "M0_Baseline_Current",
    "M1_MAE_Only_NoKL",
    "M1b_MAE_Plus_KL_0.15",
    "M1c_MAE_Plus_KL_0.35",
    "M1d_MAE_Rank_Plus_KL",
    "M4_MAE_SRCC_PLCC_WithKL",
]


def differentiable_plcc_loss(pred, target, eps=1e-8):
    vx = pred - pred.mean()
    vy = target - target.mean()
    corr = (vx * vy).sum() / (torch.sqrt((vx ** 2).sum() + eps) * torch.sqrt((vy ** 2).sum() + eps))
    return 1.0 - corr


def differentiable_soft_srcc_loss(pred, target, tau=0.05, eps=1e-8):
    diff_p = (pred.unsqueeze(1) - pred.unsqueeze(0)) / tau
    diff_t = (target.unsqueeze(1) - target.unsqueeze(0)) / tau
    rank_p = torch.sigmoid(diff_p).sum(dim=1)
    rank_t = torch.sigmoid(diff_t).sum(dim=1)
    return differentiable_plcc_loss(rank_p, rank_t, eps=eps)


def train_metanet_variant(variant_name, train_data, val_data, device, epochs=60, lr=1.5e-3):
    set_seed(SEED)
    meta_net = CleanMetaNet(use_shared=False, use_cos_in_gate=False, hidden_dim=128, dropout=0.15, temp=0.65).to(device)
    optimizer = torch.optim.AdamW(meta_net.parameters(), lr=lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    rank_loss_fn = PairwiseRankingLoss(margin=0.025)

    N_tr = len(train_data["gt"])
    t_prompt_tr = train_data["t_prompt"].to(device)
    v_qf_tr = train_data["v_qformer"].to(device)
    y_ret_tr = train_data["y_ret_ae50_full"].to(device)
    gt_tr = train_data["gt"].to(device)

    t_prompt_va = val_data["t_prompt"].to(device)
    v_qf_va = val_data["v_qformer"].to(device)
    y_ret_va = val_data["y_ret_ae50_full"].to(device)
    gt_va = val_data["gt"].to(device)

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
            y_ret_pure = torch.sum(w_asp * y_ret_tr[idx], dim=-1)
            y_meta = (1.0 - ALPHA_COS) * y_ret_pure + ALPHA_COS * y_cos

            loss_mse = F.mse_loss(y_meta, gt_tr[idx])
            loss_mae = F.l1_loss(y_meta, gt_tr[idx])
            loss_plcc = differentiable_plcc_loss(y_meta, gt_tr[idx])
            loss_srcc = differentiable_soft_srcc_loss(y_meta, gt_tr[idx], tau=0.05)
            loss_rank = rank_loss_fn(y_meta, gt_tr[idx])
            loss_kl = F.kl_div(F.log_softmax(logits, dim=-1), oracle_prob_tr[idx], reduction="batchmean")
            loss_mbt = mos_weighted_barlow_twins_loss(hp, hv, gt_tr[idx], lambda_off=0.02)

            if variant_name == "M0_Baseline_Current":
                loss = 1.00 * loss_mse + 0.50 * loss_rank + 0.35 * loss_kl + 0.06 * loss_mbt
            elif variant_name == "M1_MAE_Only_NoKL":
                loss = 1.00 * loss_mae + 0.06 * loss_mbt
            elif variant_name == "M1b_MAE_Plus_KL_0.15":
                loss = 1.00 * loss_mae + 0.15 * loss_kl + 0.06 * loss_mbt
            elif variant_name == "M1c_MAE_Plus_KL_0.35":
                loss = 1.00 * loss_mae + 0.35 * loss_kl + 0.06 * loss_mbt
            elif variant_name == "M1d_MAE_Rank_Plus_KL":
                loss = 1.00 * loss_mae + 0.50 * loss_rank + 0.35 * loss_kl + 0.06 * loss_mbt
            elif variant_name == "M4_MAE_SRCC_PLCC_WithKL":
                loss = 1.00 * loss_mae + 0.50 * loss_plcc + 0.50 * loss_srcc + 0.50 * loss_rank + 0.35 * loss_kl + 0.06 * loss_mbt

            loss.backward()
            optimizer.step()

        scheduler.step()
        meta_net.eval()
        with torch.no_grad():
            w_va, _, _, _, _, y_cos_va = meta_net(t_prompt_va, v_qf_va)
            y_ret_va_pure = torch.sum(w_va * y_ret_va, dim=-1)
            y_meta_va = (1.0 - ALPHA_COS) * y_ret_va_pure + ALPHA_COS * y_cos_va
            srcc_va, _ = compute_srcc_plcc(y_meta_va.cpu().numpy(), gt_va.cpu().numpy())
            if srcc_va > best_val_srcc:
                best_val_srcc = srcc_va
                best_state = {k: v.cpu().clone() for k, v in meta_net.state_dict().items()}

    meta_net.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    meta_net.eval()
    return meta_net, best_val_srcc


def main():
    t0 = time.time()
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    emb_dict = torch.load(EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    cross_emb_dict = torch.load(CROSS_EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    merged_emb = {**emb_dict, **cross_emb_dict}

    galleries = torch.load(GALLERY_CACHE_PT, map_location=device, weights_only=False)
    bundle = torch.load(EVALMI_METAGATE_BUNDLE_PT, map_location="cpu", weights_only=False)

    train_data = bundle["train_data"]
    val_400 = bundle["val_data"]
    aghi_800 = bundle["aghi_data"]
    a20k_1320 = bundle["a20k_data"]
    qeval_500 = bundle["qeval_data"]

    val_800 = torch.load(EVALMI_VAL800_CACHE_PT, map_location="cpu", weights_only=False)
    hpd_3539 = torch.load(HPD_FEATURES_CACHE_PT, map_location="cpu", weights_only=False)
    df_pairs_full = pd.read_csv(HPD_CSV)
    df_pairs_full.columns = df_pairs_full.columns.str.strip()
    hpd_800, _ = prepare_hpd_800_split(hpd_3539, df_pairs_full, seed=SEED)

    all_splits = [
        ("EvalMI-Train (800)", train_data, 0.00, True),
        ("EvalMI-Val (400)", val_400, 0.00, False),
        ("EvalMI-Val (800)", val_800, 0.00, False),
        ("AGHI-QA (800)", aghi_800, 0.25, False),
        ("AGIQA-20K-Full (1320)", a20k_1320, 0.25, False),
        ("Q-Eval-Sub (500)", qeval_500, 0.25, False),
        ("HPDv2 (800)", hpd_800, 0.25, False),
    ]
    for _, d_sp, _, m_self in all_splits:
        attach_full3000_ae50_softmax_clean(d_sp, merged_emb, galleries, device, tau_g=0.03, mask_self=m_self)

    trained = {}
    for v_name in VARIANTS:
        trained[v_name], _ = train_metanet_variant(v_name, train_data, val_400, device, epochs=60, lr=1.5e-3)

    eval_splits = all_splits[2:]  # EvalMI-Val(800), AGHI-QA(800), AGIQA-20K(1320), Q-Eval-Sub(500), HPDv2(800)
    rows = []
    for ds_name, d_sp, b_val, _ in eval_splits:
        gt_np = d_sp["gt"].numpy()
        zs_np = d_sp["pred_zs"].numpy()
        s1_np = d_sp["S1_pt_gen"].numpy()
        y_ret_np = d_sp["y_ret_ae50_full"].numpy()
        zs_s, zs_p = compute_srcc_plcc(zs_np, gt_np)
        print(f"\n==================== {ds_name} (ZS={zs_s:.4f}/{zs_p:.4f}) ====================", flush=True)
        for v_name in VARIANTS:
            m_net = trained[v_name]
            with torch.no_grad():
                w_dev, _, _, _, _, y_cos_dev = m_net(d_sp["t_prompt"].to(device), d_sp["v_qformer"].to(device))
            w_np = w_dev.cpu().numpy()
            y_cos_np = y_cos_dev.cpu().numpy()
            y_mg4_np = (1.0 - ALPHA_COS) * (w_np * y_ret_np).sum(axis=-1) + ALPHA_COS * y_cos_np
            y_pri_np = 0.50 * s1_np + 0.50 * y_mg4_np
            y_s00_np = (1.0 - b_val) * zs_np + b_val * y_pri_np

            mg_s, mg_p = compute_srcc_plcc(y_mg4_np, gt_np)
            mg_mae = float(np.abs(y_mg4_np - gt_np).mean())
            pr_s, pr_p = compute_srcc_plcc(y_pri_np, gt_np)
            s0_s, s0_p = compute_srcc_plcc(y_s00_np, gt_np)
            w_m = np.round(w_np.mean(axis=0), 3)
            w_std = float(w_np.std(axis=0).mean())

            print(
                f"  {v_name:24s} | MG4: {mg_s:.4f}/{mg_p:.4f} (MAE={mg_mae:.4f}) | "
                f"Prior: {pr_s:.4f}/{pr_p:.4f} | Step0(b={b_val:.2f}): {s0_s:.4f}/{s0_p:.4f} | "
                f"W=[{w_m[0]:.3f},{w_m[1]:.3f},{w_m[2]:.3f},{w_m[3]:.3f}] (Std={w_std:.4f})",
                flush=True,
            )
            rows.append({
                "dataset": ds_name, "variant": v_name,
                "mg4_srcc": round(mg_s, 4), "mg4_plcc": round(mg_p, 4), "mg4_mae": round(mg_mae, 4),
                "prior_srcc": round(pr_s, 4), "prior_plcc": round(pr_p, 4),
                "step0_srcc": round(s0_s, 4), "step0_plcc": round(s0_p, 4),
                "w_T": w_m[0], "w_A": w_m[1], "w_N": w_m[2], "w_D": w_m[3], "w_std": round(w_std, 4),
            })

    print(f"\n✓ Done in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
