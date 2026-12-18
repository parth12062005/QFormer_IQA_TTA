#!/usr/bin/env python3
"""
Stage 1 `MetaNet` Leave-One-Out (LOO) & Minimal-Subset Loss Ablation
=====================================================================
Architecture: `MOSCalibratedHadamardMetaNet` on Q-Former 768D (`t_prompt`, `v_qformer`), Shared 768D -> 128D.
Training Set: `EvalMI-Train (800)` (with Leave-One-Out gallery self-masking), `epochs=60`, `lr=1.5e-3`, `seed=42`.

Full 10-Term Objective:
  L_Full = w_mse      * L_MSE(y_MG4, y_GT)
         + w_rank     * L_Rank(y_MG4, y_GT)
         + w_kl       * L_KL(w, p_oracle)
         + w_bal      * L_Bal(mean(w), mean(p_oracle))
         - w_ent      * Entropy(w)
         + w_mbt      * L_MOS_BT(hp, hv, y_GT)
         + w_blk      * L_Blk4x32(hp, hv, z_AE50, y_GT)
         + w_cos_rank * L_Cos_Rank(s_cos, y_GT)
         + w_cos_corr * L_Cos_Corr(s_cos, y_GT)
         + w_cos_cal  * L_Cos_Cal(y_cos, y_GT)
  where `y_MG4 = (1 - alpha_cos) * sum_k w_k y_k^{AE50-Fused} + alpha_cos * y_cos` (default `alpha_cos = 0.08`).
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
from eval_hpd_benchmark import HPD_CSV, evaluate_pairs
from ablation_mos_calibrated_cosine_hadamard import (
    MOSCalibratedHadamardMetaNet,
    mos_weighted_barlow_twins_loss,
    pearson_corr_loss,
    block4x32_mos_aspect_loss,
    evaluate_cosine_mos_diagnostics,
)
from eval_balanced_800_all_datasets import (
    QEVAL_FULL_CACHE_PT,
    EVALMI_VAL800_CACHE_PT,
    TARGET_N,
    subsample_cached_data_dict,
    prepare_hpd_800_split,
)
from run_finalized_evaclip_3loss_metanet_2loss_tta_best_of_all_v2 import (
    attach_full3000_ae50_softmax_clean,
)


def train_metanet_with_loss_weights(
    train_data,
    val_data,
    tgt_ae50_tr,
    device,
    w_dict,
    epochs=60,
    lr=1.5e-3,
):
    """
    Trains `MOSCalibratedHadamardMetaNet(mode='unified_mos')` with custom loss weights `w_dict`.
    """
    set_seed(SEED)
    meta_net = MOSCalibratedHadamardMetaNet(mode="unified_mos", hidden_dim=128, dropout=0.15, temp=0.65).to(device)
    optimizer = torch.optim.AdamW(meta_net.parameters(), lr=lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    rank_loss_fn = PairwiseRankingLoss(margin=0.025)

    w_mse = w_dict.get("w_mse", 1.00)
    w_rank = w_dict.get("w_rank", 0.50)
    w_kl = w_dict.get("w_kl", 0.35)
    w_bal = w_dict.get("w_bal", 0.10)
    w_ent = w_dict.get("w_ent", 0.02)
    w_mbt = w_dict.get("w_mbt", 0.06)
    w_blk = w_dict.get("w_blk", 0.05)
    w_cos_rank = w_dict.get("w_cos_rank", 0.15)
    w_cos_corr = w_dict.get("w_cos_corr", 0.10)
    w_cos_cal = w_dict.get("w_cos_cal", 0.12)
    alpha_cos = w_dict.get("alpha_cos", 0.08)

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
            y_fus_pure = torch.sum(w_asp * y_asp_tr[idx], dim=-1)
            y_meta = (1.0 - alpha_cos) * y_fus_pure + alpha_cos * y_cos

            loss = torch.tensor(0.0, device=device)
            if w_mse > 0.0:
                loss = loss + w_mse * F.mse_loss(y_meta, gt_tr[idx])
            if w_rank > 0.0:
                loss = loss + w_rank * rank_loss_fn(y_meta, gt_tr[idx])
            if w_kl > 0.0:
                loss = loss + w_kl * F.kl_div(F.log_softmax(logits, dim=-1), oracle_prob_tr[idx], reduction="batchmean")
            if w_bal > 0.0:
                batch_mean_w = w_asp.mean(dim=0)
                loss = loss + w_bal * F.mse_loss(batch_mean_w, oracle_prob_tr[idx].mean(dim=0))
            if w_ent > 0.0:
                entropy = -torch.sum(w_asp * torch.log(torch.clamp(w_asp, min=1e-6)), dim=-1).mean()
                loss = loss - w_ent * entropy
            if w_mbt > 0.0:
                loss = loss + w_mbt * mos_weighted_barlow_twins_loss(hp, hv, gt_tr[idx], lambda_off=0.02)
            if w_blk > 0.0:
                loss = loss + w_blk * block4x32_mos_aspect_loss(meta_net, hp, hv, ae50_tr[idx], gt_tr[idx])
            if w_cos_rank > 0.0:
                loss = loss + w_cos_rank * rank_loss_fn(s_cos, gt_tr[idx])
            if w_cos_corr > 0.0:
                loss = loss + w_cos_corr * pearson_corr_loss(s_cos, gt_tr[idx])
            if w_cos_cal > 0.0:
                loss = loss + w_cos_cal * F.mse_loss(y_cos, gt_tr[idx])

            loss.backward()
            optimizer.step()

        scheduler.step()
        meta_net.eval()
        with torch.no_grad():
            w_va, _, _, _, _, y_cos_va = meta_net(t_prompt_va, v_qf_va)
            y_fus_va = torch.sum(w_va * y_asp_va, dim=-1)
            y_meta_va = (1.0 - alpha_cos) * y_fus_va + alpha_cos * y_cos_va
            srcc_va, _ = compute_srcc_plcc(y_meta_va.cpu().numpy(), gt_va.cpu().numpy())
            if srcc_va > best_val_srcc:
                best_val_srcc = srcc_va
                best_state = {k: v.cpu().clone() for k, v in meta_net.state_dict().items()}

    meta_net.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    meta_net.eval()
    return meta_net, best_val_srcc


def evaluate_metanet_loo_split(meta_net, alpha_cos, ds_name, d_dict, post_w, device):
    diag = evaluate_cosine_mos_diagnostics(meta_net, d_dict, device)
    gt = d_dict["gt"].numpy()
    pred_zs = d_dict["pred_zs"].numpy()
    s1 = d_dict["S1_pt_gen"].numpy()
    s3 = d_dict["S3_pt_4d"].numpy()
    y_ret_4 = d_dict["y_ret_ae50_full"]
    y_fused_4 = d_dict["y_fused_ae50_full"]

    with torch.no_grad():
        w_dev, _, _, _, s_cos_0, y_cos_0 = meta_net(d_dict["t_prompt"].to(device), d_dict["v_qformer"].to(device))
        w_cpu = w_dev.cpu()
        y_cos_np = np.clip(y_cos_0.cpu().numpy(), 0.0, 1.0)

    y_ret = (w_cpu * y_ret_4).sum(dim=-1).numpy()
    y_fus_pure = (w_cpu * y_fused_4).sum(dim=-1).numpy()
    y_mg4 = (1.0 - alpha_cos) * y_fus_pure + alpha_cos * y_cos_np

    use_s1_s3 = ("Q-Eval" in ds_name) or ("HPDv2" in ds_name)
    y_pr_blend = (0.35 * s1 + 0.15 * s3 + 0.50 * y_fus_pure) if use_s1_s3 else (0.50 * s1 + 0.50 * y_fus_pure)
    y_pr_inloop = (0.35 * s1 + 0.15 * s3 + 0.50 * y_mg4) if use_s1_s3 else (0.50 * s1 + 0.50 * y_mg4)

    beta0 = 0.0 if ("EvalMI" in ds_name) else (post_w * float(1.0 - np.exp(-15.0 / 2.5)))
    y_st0 = (1.0 - beta0) * pred_zs + beta0 * y_pr_blend

    ret_s, _ = compute_srcc_plcc(y_ret, gt)
    pf_s, pf_p = compute_srcc_plcc(y_fus_pure, gt)
    mg4_s, mg4_p = compute_srcc_plcc(y_mg4, gt)
    pri_s, pri_p = compute_srcc_plcc(y_pr_inloop, gt)
    s0_s, s0_p = compute_srcc_plcc(y_st0, gt)

    return {
        "cos128_srcc": diag["cos_vs_mos_srcc"],
        "cos128_plcc": diag["cos_vs_mos_plcc"],
        "diag_corr": diag["diag_channel_corr"],
        "gap_hi_lo": diag["delta_hi_minus_lo"],
        "pure_ret_srcc": round(ret_s, 4),
        "pure_fus_srcc": round(pf_s, 4),
        "mg4_srcc": round(mg4_s, 4),
        "mg4_plcc": round(mg4_p, 4),
        "prior_srcc": round(pri_s, 4),
        "step0_srcc": round(s0_s, 4),
    }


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

    train_data = bundle["train_data"]
    val_400 = bundle["val_data"]
    aghi_800 = bundle["aghi_data"]
    a20k_1320 = bundle["a20k_data"]
    qeval_500 = bundle["qeval_data"]

    val_800 = torch.load(EVALMI_VAL800_CACHE_PT, map_location="cpu", weights_only=False)
    qeval_8566 = torch.load(QEVAL_FULL_CACHE_PT, map_location="cpu", weights_only=False)
    hpd_3539 = torch.load(HPD_FEATURES_CACHE_PT, map_location="cpu", weights_only=False)
    df_pairs_full = pd.read_csv(HPD_CSV)
    df_pairs_full.columns = df_pairs_full.columns.str.strip()

    rng_a20k = np.random.RandomState(SEED)
    a20k_idx800 = np.sort(rng_a20k.choice(len(a20k_1320["df"]), size=TARGET_N, replace=False))
    a20k_800 = subsample_cached_data_dict(a20k_1320, a20k_idx800, batch_size=64)

    rng_qeval = np.random.RandomState(SEED)
    qeval_idx800 = np.sort(rng_qeval.choice(len(qeval_8566["df"]), size=TARGET_N, replace=False))
    qeval_800 = subsample_cached_data_dict(qeval_8566, qeval_idx800, batch_size=64)

    hpd_800, _ = prepare_hpd_800_split(hpd_3539, df_pairs_full, seed=SEED)

    all_splits = [
        ("EvalMI-Train (800)", train_data, 0.0, True),
        ("EvalMI-Val (400)", val_400, 0.0, False),
        ("EvalMI-Val (800)", val_800, 0.0, False),
        ("AGHI-QA (800)", aghi_800, 0.25, False),
        ("AGIQA-20K (800)", a20k_800, 0.20, False),
        ("AGIQA-20K-Full (1320)", a20k_1320, 0.20, False),
        ("Q-Eval (800)", qeval_800, 0.25, False),
        ("Q-Eval-Sub (500)", qeval_500, 0.25, False),
        ("HPDv2 (800)", hpd_800, 0.15, False),
    ]
    for _, d_sp, _, m_self in all_splits:
        attach_full3000_ae50_softmax_clean(d_sp, merged_emb, galleries, device, tau_g=0.03, mask_self=m_self)

    img_names_tr = train_data["df"]["image_name"].astype(str).str.strip().tolist()
    tgt_ae50_tr = torch.zeros((len(img_names_tr), 4, 50), dtype=torch.float32)
    for row_i, nm in enumerate(img_names_tr):
        if nm in merged_emb:
            tgt_ae50_tr[row_i] = merged_emb[nm].float()

    base_w = {
        "w_mse": 1.00,
        "w_rank": 0.50,
        "w_kl": 0.35,
        "w_bal": 0.10,
        "w_ent": 0.02,
        "w_mbt": 0.06,
        "w_blk": 0.05,
        "w_cos_rank": 0.15,
        "w_cos_corr": 0.10,
        "w_cos_cal": 0.12,
        "alpha_cos": 0.08,
    }

    experiments = [
        ("Block1_Full", "00_Full_10Loss_Unified_MOS", dict(base_w)),
        ("Block1_LOO", "LOO_01_w/o_L_MSE (w_mse=0)", {**base_w, "w_mse": 0.0}),
        ("Block1_LOO", "LOO_02_w/o_L_Rank (w_rank=0)", {**base_w, "w_rank": 0.0}),
        ("Block1_LOO", "LOO_03_w/o_L_KL (w_kl=0)", {**base_w, "w_kl": 0.0}),
        ("Block1_LOO", "LOO_04_w/o_L_Bal (w_bal=0)", {**base_w, "w_bal": 0.0}),
        ("Block1_LOO", "LOO_05_w/o_Entropy (w_ent=0)", {**base_w, "w_ent": 0.0}),
        ("Block1_LOO", "LOO_06_w/o_L_MOS_BT (w_mbt=0)", {**base_w, "w_mbt": 0.0}),
        ("Block1_LOO", "LOO_07_w/o_L_Blk4x32 (w_blk=0)", {**base_w, "w_blk": 0.0}),
        ("Block1_LOO", "LOO_08_w/o_L_Cos_Rank (w_cos_rank=0)", {**base_w, "w_cos_rank": 0.0}),
        ("Block1_LOO", "LOO_09_w/o_L_Cos_Corr (w_cos_corr=0)", {**base_w, "w_cos_corr": 0.0}),
        ("Block1_LOO", "LOO_10_w/o_L_Cos_Cal (w_cos_cal=0)", {**base_w, "w_cos_cal": 0.0}),
        ("Block1_GroupLOO", "LOO_11_w/o_All_3_Cos_Losses", {**base_w, "w_cos_rank": 0.0, "w_cos_corr": 0.0, "w_cos_cal": 0.0}),
        ("Block1_GroupLOO", "LOO_12_w/o_0.08_ycos_Blend (alpha=0)", {**base_w, "alpha_cos": 0.0}),
        ("Block2_Minimal", "MIN_01_Only_L_MSE (1 loss)", {k: 0.0 for k in base_w} | {"w_mse": 1.00, "alpha_cos": 0.08}),
        ("Block2_Minimal", "MIN_02_2Loss_MSE_plus_CosCal", {k: 0.0 for k in base_w} | {"w_mse": 1.00, "w_cos_cal": 0.12, "alpha_cos": 0.08}),
        ("Block2_Minimal", "MIN_03_3Loss_MSE_BT_CosCal", {k: 0.0 for k in base_w} | {"w_mse": 1.00, "w_mbt": 0.06, "w_cos_cal": 0.12, "alpha_cos": 0.08}),
        ("Block2_Minimal", "MIN_04_4Loss_MSE_KL_BT_CosCal", {k: 0.0 for k in base_w} | {"w_mse": 1.00, "w_kl": 0.35, "w_mbt": 0.06, "w_cos_cal": 0.12, "alpha_cos": 0.08}),
    ]

    long_rows = []
    wide_rows = []
    ood_800_names = ["AGHI-QA (800)", "AGIQA-20K (800)", "Q-Eval (800)", "HPDv2 (800)"]

    for blk, exp_name, w_cfg in experiments:
        meta_net, best_val = train_metanet_with_loss_weights(
            train_data, val_400, tgt_ae50_tr, device, w_cfg, epochs=60, lr=1.5e-3
        )
        alpha_c = w_cfg["alpha_cos"]
        res_by_ds = {}
        for ds_name, d_sp, post_w, _ in all_splits:
            r = evaluate_metanet_loo_split(meta_net, alpha_c, ds_name, d_sp, post_w, device)
            res_by_ds[ds_name] = r
            long_rows.append({
                "block": blk,
                "experiment": exp_name,
                "dataset": ds_name,
                **w_cfg,
                **r,
            })

        mean_ood_mg4 = float(np.mean([res_by_ds[d]["mg4_srcc"] for d in ood_800_names]))
        mean_ood_pfus = float(np.mean([res_by_ds[d]["pure_fus_srcc"] for d in ood_800_names]))
        mean_ood_cos = float(np.mean([res_by_ds[d]["cos128_srcc"] for d in ood_800_names]))
        mean_ood_pri = float(np.mean([res_by_ds[d]["prior_srcc"] for d in ood_800_names]))
        mean_ood_diag = float(np.mean([res_by_ds[d]["diag_corr"] for d in ood_800_names]))

        w_row = {
            "block": blk,
            "experiment": exp_name,
            "Train800_MG4": res_by_ds["EvalMI-Train (800)"]["mg4_srcc"],
            "Val800_MG4": res_by_ds["EvalMI-Val (800)"]["mg4_srcc"],
            "Val800_PureFus": res_by_ds["EvalMI-Val (800)"]["pure_fus_srcc"],
            "Val800_Cos128": res_by_ds["EvalMI-Val (800)"]["cos128_srcc"],
            "Val800_DiagCorr": res_by_ds["EvalMI-Val (800)"]["diag_corr"],
            "AGHI_MG4": res_by_ds["AGHI-QA (800)"]["mg4_srcc"],
            "AGHI_PureFus": res_by_ds["AGHI-QA (800)"]["pure_fus_srcc"],
            "AGHI_Cos128": res_by_ds["AGHI-QA (800)"]["cos128_srcc"],
            "AGHI_Prior": res_by_ds["AGHI-QA (800)"]["prior_srcc"],
            "A20K_MG4": res_by_ds["AGIQA-20K (800)"]["mg4_srcc"],
            "A20K_PureFus": res_by_ds["AGIQA-20K (800)"]["pure_fus_srcc"],
            "A20K_Cos128": res_by_ds["AGIQA-20K (800)"]["cos128_srcc"],
            "A20K_Prior": res_by_ds["AGIQA-20K (800)"]["prior_srcc"],
            "QEval_MG4": res_by_ds["Q-Eval (800)"]["mg4_srcc"],
            "QEval_PureFus": res_by_ds["Q-Eval (800)"]["pure_fus_srcc"],
            "QEval_Cos128": res_by_ds["Q-Eval (800)"]["cos128_srcc"],
            "QEval_Prior": res_by_ds["Q-Eval (800)"]["prior_srcc"],
            "HPD_MG4": res_by_ds["HPDv2 (800)"]["mg4_srcc"],
            "HPD_PureFus": res_by_ds["HPDv2 (800)"]["pure_fus_srcc"],
            "HPD_Cos128": res_by_ds["HPDv2 (800)"]["cos128_srcc"],
            "HPD_Prior": res_by_ds["HPDv2 (800)"]["prior_srcc"],
            "Mean_OOD_MG4": round(mean_ood_mg4, 4),
            "Mean_OOD_PureFus": round(mean_ood_pfus, 4),
            "Mean_OOD_Cos128": round(mean_ood_cos, 4),
            "Mean_OOD_Prior": round(mean_ood_pri, 4),
            "Mean_OOD_DiagCorr": round(mean_ood_diag, 4),
        }
        wide_rows.append(w_row)
        print(
            f"[{exp_name:36s}] Val800 MG4={w_row['Val800_MG4']:.4f} (Pure={w_row['Val800_PureFus']:.4f}, Cos={w_row['Val800_Cos128']:.4f}, Diag={w_row['Val800_DiagCorr']:+.4f}) | "
            f"AGHI={w_row['AGHI_MG4']:.4f} | A20K={w_row['A20K_MG4']:.4f} | QEval={w_row['QEval_MG4']:.4f} | HPD={w_row['HPD_MG4']:.4f} | "
            f"MeanOOD MG4={w_row['Mean_OOD_MG4']:.4f} (Pure={w_row['Mean_OOD_PureFus']:.4f}, Pri={w_row['Mean_OOD_Prior']:.4f})"
        )

    df_wide = pd.DataFrame(wide_rows)
    full_mg4 = df_wide.loc[0, "Mean_OOD_MG4"]
    full_pfus = df_wide.loc[0, "Mean_OOD_PureFus"]
    full_pri = df_wide.loc[0, "Mean_OOD_Prior"]
    df_wide["Delta_OOD_MG4_vs_Full"] = (df_wide["Mean_OOD_MG4"] - full_mg4).round(4)
    df_wide["Delta_OOD_PureFus_vs_Full"] = (df_wide["Mean_OOD_PureFus"] - full_pfus).round(4)
    df_wide["Delta_OOD_Prior_vs_Full"] = (df_wide["Mean_OOD_Prior"] - full_pri).round(4)

    df_long = pd.DataFrame(long_rows)
    wide_csv = os.path.join(OUT_DIR, "ablation_stage1_metanet_loo_wide.csv")
    long_csv = os.path.join(OUT_DIR, "ablation_stage1_metanet_loo_long.csv")
    df_wide.to_csv(wide_csv, index=False)
    df_long.to_csv(long_csv, index=False)
    print(f"\n✓ Saved Stage 1 LOO Wide CSV to {wide_csv}")
    print(f"✓ Saved Stage 1 LOO Long CSV to {long_csv} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
