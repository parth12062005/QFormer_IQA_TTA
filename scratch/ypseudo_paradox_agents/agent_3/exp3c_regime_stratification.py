#!/home/ovais/miniconda/envs/qwen_vl/bin/python
"""
Experiment 3C — Coarse/Extreme-Failure Teacher vs. Fine-Grained Visual Student Stratification.

Decomposes `y_prior` (Teacher), `y_MM(Q^(0))` (Zero-Shot Student), Step-0 Static Blend,
and Adapted `Pure y_MM(Q^(20))` (`Only_L_Prior_MSE` & `Full_4Loss`, `beta = 0`) across:
  1. Ground-Truth Quality Quantiles:
     - Bottom 20% (`Q1_Catastrophic_Defects`)
     - Middle 60% (`Q2_Q4_Moderate_FineGrained`)
     - Top 20%    (`Q5_High_Quality`)
     + Binary Extreme-Failure Detection AUROC (`Bottom 20% vs Top 80%`, `Bottom 10% vs Top 90%`, `Bottom 20% vs Top 20%`).
  2. Multi-Scale Pairwise Concordance Decomposition across all `(i, j)` pairs:
     - `Fine_Local` pairs (`0 < |y_i - y_j| <= 0.5 * std(y)`)
     - `Medium_Gap` pairs (`0.5 * std(y) < |y_i - y_j| <= 1.5 * std(y)`)
     - `Coarse_Macro` pairs (`|y_i - y_j| > 1.5 * std(y)`)
  3. Zero-Shot Visual Blindspot / Defect / Prompt-Failure Subsets:
     - `ZS_Overconfident_Blindspot` (Top 20% of `z(y_MM^(0)) - z(y_prior)`, where ZS over-scores a VLM-flagged failure)
     - `Worst20_VLM_Defects` (Bottom 20% of VLM `Generated Defects` aspect score `y_ret_defects`)
     - `Worst20_Prompt_Cosine` (Bottom 20% of MetaNet 128D prompt-image cosine `s_cos`)
"""

import os
import time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from common_agent3 import (
    AGENT3_DIR,
    BETA_UNIV,
    SEED,
    set_seed,
    compute_srcc_plcc,
    compute_weighted_aux_cosine_loss,
    load_locked_models_and_splits,
)


def zscore(x):
    x = np.asarray(x, dtype=np.float64)
    return (x - np.mean(x)) / (np.std(x) + 1e-12)


def run_pure_tta_step20(model, meta_net, sp_info, loss_mode, device, target_step=20, lr=1e-3):
    for p in meta_net.parameters():
        p.requires_grad_(False)
    meta_net.eval()

    for p in model.parameters():
        p.requires_grad_(False)
    model.model.query_tokens.requires_grad_(True)
    model.eval()

    q_snap = model.model.query_tokens.detach().clone()
    tta_params = [model.model.query_tokens]

    N = sp_info["N"]
    tok_batches = sp_info["tok_batches"]
    w_cpu = sp_info["w_cpu"]
    t_prompt_all = sp_info["d_dict"]["t_prompt"]
    y_inloop_t = torch.from_numpy(sp_info["y_prior_np"]).float()

    pred20 = torch.zeros(N, dtype=torch.float32)
    pred25 = torch.zeros(N, dtype=torch.float32)
    need_extra = (loss_mode == "Full_4Loss")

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
        for s in range(1, 26):
            optimizer.zero_grad()
            out = model.forward_cached_batch(
                img_emb, input_ids, mm_mask, need_l10=need_extra, need_itc=need_extra
            )
            loss_pri = F.mse_loss(out["pred_mm"], y_inloop)
            if loss_mode == "Only_L_Prior_MSE":
                loss = 0.40 * loss_pri
            else:
                loss_d10 = compute_weighted_aux_cosine_loss(out["pred_embs_l10"], tgt_embs, has_emb, w_b)
                mm_norm = F.normalize(out["mm_proj"], dim=-1)
                loss_itc = (1.0 - (mm_norm * text_feat_fixed).sum(dim=-1)).mean()
                v_qf_live = F.normalize(out["mm_mean"], dim=-1)
                _, _, _, _, _, y_cos_live = meta_net(tp_b, v_qf_live)
                loss_cos = F.mse_loss(y_cos_live, y_inloop)
                loss = 1.00 * loss_d10 + 0.20 * loss_itc + 0.40 * loss_pri + 0.15 * loss_cos
            loss.backward()
            optimizer.step()

            if s == target_step:
                with torch.no_grad():
                    out20 = model.forward_cached_batch(img_emb, input_ids, mm_mask, need_l10=False, need_itc=False)
                    pred20[idxs_cpu] = out20["pred_mm"].cpu()

        with torch.no_grad():
            out25 = model.forward_cached_batch(img_emb, input_ids, mm_mask, need_l10=False, need_itc=False)
            pred25[idxs_cpu] = out25["pred_mm"].cpu()
            model.model.query_tokens.copy_(q_snap)
        assert torch.equal(model.model.query_tokens, q_snap)

    return pred20.numpy(), pred25.numpy()


def compute_multiscale_pairwise_concordance(pred, gt):
    """
    Exact vectorised pairwise concordance over all `(i, j)` with `gt_i != gt_j`, stratified by
    normalized ground-truth gap `|gt_i - gt_j| / std(gt)`:
      - `Fine_Local`:   `0 < gap <= 0.5 * std`
      - `Medium_Gap`:   `0.5 * std < gap <= 1.5 * std`
      - `Coarse_Macro`: `gap > 1.5 * std`
    """
    gt = np.asarray(gt, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    N = len(gt)
    iu, ju = np.triu_indices(N, k=1)
    dy = gt[iu] - gt[ju]
    valid = np.abs(dy) > 1e-9
    dy = dy[valid]
    dp = (pred[iu] - pred[ju])[valid]

    concordant = ((dy * dp) > 0).astype(np.float64) + 0.5 * (dp == 0).astype(np.float64)
    gap_norm = np.abs(dy) / (np.std(gt) + 1e-12)

    m_fine = gap_norm <= 0.5
    m_med = (gap_norm > 0.5) & (gap_norm <= 1.5)
    m_coarse = gap_norm > 1.5

    return {
        "All_PairAcc": float(np.mean(concordant)),
        "Fine_Local_PairAcc": float(np.mean(concordant[m_fine])),
        "Medium_Gap_PairAcc": float(np.mean(concordant[m_med])),
        "Coarse_Macro_PairAcc": float(np.mean(concordant[m_coarse])),
        "N_Fine_Pairs": int(np.sum(m_fine)),
        "N_Medium_Pairs": int(np.sum(m_med)),
        "N_Coarse_Pairs": int(np.sum(m_coarse)),
    }


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Exp 3C] Using device: {device}", flush=True)

    model, meta_net, splits = load_locked_models_and_splits(device, include_val800=False, include_qeval500=True)

    quantile_rows = []
    blindspot_rows = []

    for sp_name, sp_info in splits.items():
        gt = sp_info["gt_np"]
        zs = sp_info["zs_np"]
        y_prior = sp_info["y_prior_np"]
        s1 = sp_info["s1_np"]
        y_mg4 = sp_info["y_mg4_np"]
        y_ret_4 = sp_info["y_ret_4_np"]  # [N, 4]: Tech, Aesth, Nat, Defects
        s_cos = sp_info["s_cos_np"]

        p20_pri_mse, p25_pri_mse = run_pure_tta_step20(model, meta_net, sp_info, "Only_L_Prior_MSE", device)
        p20_4loss, p25_4loss = run_pure_tta_step20(model, meta_net, sp_info, "Full_4Loss", device)

        blend0 = (1.0 - BETA_UNIV) * zs + BETA_UNIV * y_prior
        blend20_4loss = (1.0 - BETA_UNIV) * p20_4loss + BETA_UNIV * y_prior
        blend25_4loss = (1.0 - BETA_UNIV) * p25_4loss + BETA_UNIV * y_prior

        # Quantile masks on Ground-Truth MOS
        q10_th = np.percentile(gt, 10)
        q20_th = np.percentile(gt, 20)
        q80_th = np.percentile(gt, 80)

        m_q1 = gt <= q20_th
        m_mid = (gt > q20_th) & (gt <= q80_th)
        m_q5 = gt > q80_th

        # Binary failure labels (1 = good / higher quality so higher predictor score -> higher AUROC!)
        lbl_not_bot20 = (gt > q20_th).astype(int)
        lbl_not_bot10 = (gt > q10_th).astype(int)
        m_ext = m_q1 | m_q5
        lbl_q5_vs_q1 = (gt[m_ext] > q80_th).astype(int)

        scorers = [
            ("01_Teacher_S1_Holistic", s1),
            ("02_Teacher_MG4_AspectRet", y_mg4),
            ("03_Teacher_Aspect_Defects", y_ret_4[:, 3]),
            ("04_Teacher_yPrior_Full", y_prior),
            ("05_Student_ZS_yMM_Step0", zs),
            ("06_Static_Blend025_Step0", blend0),
            ("07_Pure_yMM_Step20_OnlyPriorMSE", p20_pri_mse),
            ("08_Pure_yMM_Step25_OnlyPriorMSE", p25_pri_mse),
            ("09_Pure_yMM_Step20_Full4Loss", p20_4loss),
            ("10_Pure_yMM_Step25_Full4Loss", p25_4loss),
            ("11_Blend025_Step20_Full4Loss", blend20_4loss),
            ("12_Blend025_Step25_Full4Loss", blend25_4loss),
        ]

        print(f"\n=== {sp_name} Quantile & Multi-Scale Pairwise Stratification ===", flush=True)
        for s_label, pred in scorers:
            g_srcc, g_plcc = compute_srcc_plcc(pred, gt)
            q1_srcc, _ = compute_srcc_plcc(pred[m_q1], gt[m_q1])
            mid_srcc, _ = compute_srcc_plcc(pred[m_mid], gt[m_mid])
            q5_srcc, _ = compute_srcc_plcc(pred[m_q5], gt[m_q5])

            auroc_bot20 = float(roc_auc_score(lbl_not_bot20, pred))
            auroc_bot10 = float(roc_auc_score(lbl_not_bot10, pred))
            auroc_q5_q1 = float(roc_auc_score(lbl_q5_vs_q1, pred[m_ext]))

            pw = compute_multiscale_pairwise_concordance(pred, gt)

            quantile_rows.append({
                "Dataset": sp_name,
                "Predictor": s_label,
                "Global_SRCC": g_srcc,
                "Global_PLCC": g_plcc,
                "Q1_Bottom20_SRCC": q1_srcc,
                "Mid60_Q2_Q4_SRCC": mid_srcc,
                "Q5_Top20_SRCC": q5_srcc,
                "AUROC_Separate_Bottom20_Defects": auroc_bot20,
                "AUROC_Separate_Bottom10_Catastrophic": auroc_bot10,
                "AUROC_Top20_vs_Bottom20": auroc_q5_q1,
                "PairAcc_All": pw["All_PairAcc"],
                "PairAcc_Fine_Local": pw["Fine_Local_PairAcc"],
                "PairAcc_Medium_Gap": pw["Medium_Gap_PairAcc"],
                "PairAcc_Coarse_Macro": pw["Coarse_Macro_PairAcc"],
            })
            print(
                f"  {s_label:34s} | Glob={g_srcc:.4f} | Mid60={mid_srcc:.4f} | "
                f"AUROC(Bot20)={auroc_bot20:.4f} | FinePair={pw['Fine_Local_PairAcc']*100:.2f}% "
                f"CoarsePair={pw['Coarse_Macro_PairAcc']*100:.2f}%",
                flush=True,
            )

        # 3. Disagreement / Visual Blindspot & Prompt-Alignment Stratification
        z_gt = zscore(gt)
        z_zs = zscore(zs)
        z_pri = zscore(y_prior)
        z_p20_pri = zscore(p20_pri_mse)
        z_p20_4l = zscore(p20_4loss)

        # Observable test-time disagreement (NO ground truth used to define masks!)
        disagree = z_zs - z_pri
        m_blind_over = disagree >= np.percentile(disagree, 80)   # ZS scores high, VLM flags failure!
        m_blind_under = disagree <= np.percentile(disagree, 20)  # ZS scores low, VLM scores high!
        m_agree_mid = (~m_blind_over) & (~m_blind_under)
        m_worst_defects = y_ret_4[:, 3] <= np.percentile(y_ret_4[:, 3], 20)
        m_worst_pcos = s_cos <= np.percentile(s_cos, 20)

        subsets = [
            ("All_Samples (100%)", np.ones(len(gt), dtype=bool)),
            ("ZS_Overconfident_Blindspot (Top20% z_ZS - z_Prior)", m_blind_over),
            ("Agreement_Core (Mid60% z_ZS - z_Prior)", m_agree_mid),
            ("ZS_Underconfident (Bot20% z_ZS - z_Prior)", m_blind_under),
            ("Severe_VLM_Defects (Bot20% Generated_Defects)", m_worst_defects),
            ("Prompt_Mismatch_Risk (Bot20% Prompt_Visual_Cos)", m_worst_pcos),
        ]

        for sub_name, mask in subsets:
            zs_sub_srcc, _ = compute_srcc_plcc(zs[mask], gt[mask])
            pri_sub_srcc, _ = compute_srcc_plcc(y_prior[mask], gt[mask])
            p20_pmse_srcc, _ = compute_srcc_plcc(p20_pri_mse[mask], gt[mask])
            p20_4l_srcc, _ = compute_srcc_plcc(p20_4loss[mask], gt[mask])

            # Z-scored rank/scale error |z_pred - z_GT| on this subset
            mae_z_zs = float(np.mean(np.abs(z_zs[mask] - z_gt[mask])))
            mae_z_pri = float(np.mean(np.abs(z_pri[mask] - z_gt[mask])))
            mae_z_p20_pri = float(np.mean(np.abs(z_p20_pri[mask] - z_gt[mask])))
            mae_z_p20_4l = float(np.mean(np.abs(z_p20_4l[mask] - z_gt[mask])))

            # Mean signed z-bias (z_pred - z_GT)
            bias_z_zs = float(np.mean(z_zs[mask] - z_gt[mask]))
            bias_z_pri = float(np.mean(z_pri[mask] - z_gt[mask]))
            bias_z_p20_4l = float(np.mean(z_p20_4l[mask] - z_gt[mask]))

            blindspot_rows.append({
                "Dataset": sp_name,
                "Subset": sub_name,
                "N_Sub": int(np.sum(mask)),
                "Mean_GT_Z": float(np.mean(z_gt[mask])),
                "ZS_Subset_SRCC": zs_sub_srcc,
                "Teacher_Prior_Subset_SRCC": pri_sub_srcc,
                "Pure20_OnlyPriorMSE_Subset_SRCC": p20_pmse_srcc,
                "Pure20_Full4Loss_Subset_SRCC": p20_4l_srcc,
                "Z_MAE_ZS": mae_z_zs,
                "Z_MAE_Teacher_Prior": mae_z_pri,
                "Z_MAE_Pure20_OnlyPriorMSE": mae_z_p20_pri,
                "Z_MAE_Pure20_Full4Loss": mae_z_p20_4l,
                "Delta_Z_MAE_Pure4L_vs_ZS": mae_z_p20_4l - mae_z_zs,
                "Signed_Z_Bias_ZS": bias_z_zs,
                "Signed_Z_Bias_Teacher": bias_z_pri,
                "Signed_Z_Bias_Pure20_Full4Loss": bias_z_p20_4l,
            })

    p_quant = os.path.join(AGENT3_DIR, "exp3c_quantile_and_pairwise_stratification.csv")
    p_blind = os.path.join(AGENT3_DIR, "exp3c_blindspot_and_defect_subsets.csv")
    pd.DataFrame(quantile_rows).to_csv(p_quant, index=False)
    pd.DataFrame(blindspot_rows).to_csv(p_blind, index=False)

    print(f"\n[Exp 3C] Done in {time.time() - t0:.1f}s.", flush=True)
    print(f"  Saved: {p_quant}", flush=True)
    print(f"  Saved: {p_blind}", flush=True)


if __name__ == "__main__":
    main()
