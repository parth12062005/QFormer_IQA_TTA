#!/home/ovais/miniconda/envs/qwen_vl/bin/python
"""
Unified Fast Execution of Experiment 3B + Experiment 3C (`Agent 3`).
Loads checkpoints & caches ONCE, caps OpenMP threads (`4`) to prevent multi-agent CPU thrashing,
and outputs all 5 CSVs for Experiments 3B & 3C in a single pass:
  - `exp3b_per_layer_cross_attn.csv`
  - `exp3b_cross_attention_shift.csv`
  - `exp3b_linear_probe_info_gain.csv`
  - `exp3c_quantile_and_pairwise_stratification.csv`
  - `exp3c_blindspot_and_defect_subsets.csv`
"""

import os
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

torch.set_num_threads(4)

from common_agent3 import (
    AGENT3_DIR,
    BETA_UNIV,
    SEED,
    set_seed,
    compute_srcc_plcc,
    compute_weighted_aux_cosine_loss,
    load_locked_models_and_splits,
)
from exp3b_cross_attention_and_probe import (
    compute_query_diversity_metrics,
    forward_with_attention_probes,
    summarize_xattn_pair,
    evaluate_cv_ridge_probe,
)
from exp3c_regime_stratification import (
    zscore,
    compute_multiscale_pairwise_concordance,
)


def run_25step_with_step20_probe(model, meta_net, sp_info, loss_mode, device, freeze_cross_attn_map=False, lr=1e-3):
    """
    Runs 25-step episodic `Query_Only` TTA:
      - Step 0: captures full attention & representation probe (`probe0`) if `not freeze_cross_attn_map`
      - Step 20: captures full attention & representation probe (`probe20`) + `pred20`
      - Step 25: captures `pred25`
      - Strictly resets `Q <- Q_0` after every episodic batch.
    """
    for p in meta_net.parameters():
        p.requires_grad_(False)
    meta_net.eval()

    for p in model.parameters():
        p.requires_grad_(False)
    model.model.query_tokens.requires_grad_(True)
    model.eval()

    q_snap = model.model.query_tokens.detach().clone()
    tta_params = [model.model.query_tokens]

    cached_xattn_ctx = {}
    hook_mode = {"state": "off"}
    handles = []
    if freeze_cross_attn_map:
        for l_idx, layer_mod in enumerate(model.model.Qformer.bert.encoder.layer):
            if getattr(layer_mod, "has_cross_attention", False):
                def make_xattn_hook(lid):
                    def _hook(mod, inp, out):
                        if hook_mode["state"] == "record":
                            cached_xattn_ctx[lid] = out[0].detach()
                            return out
                        elif hook_mode["state"] == "replay":
                            return (cached_xattn_ctx[lid],) + out[1:]
                        return out
                    return _hook
                handles.append(layer_mod.crossattention.self.register_forward_hook(make_xattn_hook(l_idx)))

    N = sp_info["N"]
    tok_batches = sp_info["tok_batches"]
    w_cpu = sp_info["w_cpu"]
    t_prompt_all = sp_info["d_dict"]["t_prompt"]
    y_inloop_t = torch.from_numpy(sp_info["y_prior_np"]).float()

    h0_all = np.zeros((N, 768), dtype=np.float32)
    h20_all = np.zeros((N, 768), dtype=np.float32)
    hln0_all = np.zeros((N, 768), dtype=np.float32)
    hln20_all = np.zeros((N, 768), dtype=np.float32)
    pred0_all = np.zeros(N, dtype=np.float32)
    pred20_all = np.zeros(N, dtype=np.float32)
    pred25_all = np.zeros(N, dtype=np.float32)
    batch_id_all = np.zeros(N, dtype=np.int64)

    xlayers = [0, 2, 4, 6, 8, 10]
    layer_accum = {lid: {k: np.zeros(N, dtype=np.float32) for k in [
        "cls_mass_0", "cls_mass_20", "spatial_mass_0", "spatial_mass_20",
        "spatial_entropy_0", "spatial_entropy_20", "top16_conc_0", "top16_conc_20",
        "tv_all", "tv_max_hq", "tv_spatial", "jsd_all", "ctx_cos_shift", "com_shift"
    ]} for lid in xlayers}
    sattn_accum = {k: np.zeros(N, dtype=np.float32) for k in ["q2p_mass_0", "q2p_mass_20", "sattn_tv"]}
    qdiv_accum = {k: np.zeros(N, dtype=np.float32) for k in [
        "q0_in_cos_0", "q0_in_cos_20", "q0_in_erank_0", "q0_in_erank_20", "q0_in_erank_c_0", "q0_in_erank_c_20",
        "q10_cos_0", "q10_cos_20", "q10_erank_0", "q10_erank_20", "q10_erank_c_0", "q10_erank_c_20",
        "q12_cos_0", "q12_cos_20", "q12_erank_0", "q12_erank_20", "q12_erank_c_0", "q12_erank_c_20",
    ]}

    need_extra = (loss_mode == "Full_4Loss")

    try:
        for b_idx, b in enumerate(tok_batches):
            idxs_cpu = b["idxs"]
            idxs_np = idxs_cpu.numpy()
            batch_id_all[idxs_np] = b_idx

            img_emb = b["img_emb"].to(device, dtype=torch.float32, non_blocking=True)
            input_ids = b["input_ids"].to(device, non_blocking=True)
            mm_mask = b["mm_mask"].to(device, non_blocking=True)
            tgt_embs = b["tgt_embs"].to(device, non_blocking=True)
            has_emb = b["has_emb"].to(device, non_blocking=True)
            text_feat_fixed = b["text_feat_fixed"].to(device, non_blocking=True)

            w_b = w_cpu[idxs_cpu].to(device, non_blocking=True)
            y_inloop = y_inloop_t[idxs_cpu].to(device, non_blocking=True)
            tp_b = t_prompt_all[idxs_cpu].to(device, non_blocking=True)

            if freeze_cross_attn_map:
                cached_xattn_ctx.clear()
                hook_mode["state"] = "record"
                with torch.no_grad():
                    out0 = model.forward_cached_batch(img_emb, input_ids, mm_mask, need_l10=False, need_itc=False)
                    h0_all[idxs_np] = out0["mm_mean"].cpu().numpy()
                    hln0_all[idxs_np] = model.mean_ln(out0["mm_mean"]).cpu().numpy()
                    pred0_all[idxs_np] = out0["pred_mm"].cpu().numpy()
                hook_mode["state"] = "replay"
            else:
                probe0 = forward_with_attention_probes(model, img_emb, input_ids, mm_mask)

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

                if s == 20:
                    if freeze_cross_attn_map:
                        with torch.no_grad():
                            out20 = model.forward_cached_batch(img_emb, input_ids, mm_mask, need_l10=False, need_itc=False)
                            h20_all[idxs_np] = out20["mm_mean"].cpu().numpy()
                            hln20_all[idxs_np] = model.mean_ln(out20["mm_mean"]).cpu().numpy()
                            pred20_all[idxs_np] = out20["pred_mm"].cpu().numpy()
                    else:
                        probe20 = forward_with_attention_probes(model, img_emb, input_ids, mm_mask)
                        h0_all[idxs_np] = probe0["mm_mean"].cpu().numpy()
                        h20_all[idxs_np] = probe20["mm_mean"].cpu().numpy()
                        hln0_all[idxs_np] = probe0["h_ln"].cpu().numpy()
                        hln20_all[idxs_np] = probe20["h_ln"].cpu().numpy()
                        pred0_all[idxs_np] = probe0["pred_mm"].cpu().numpy()
                        pred20_all[idxs_np] = probe20["pred_mm"].cpu().numpy()

                        per_layer_stats, sattn_stats = summarize_xattn_pair(probe0, probe20, mm_mask)
                        for lid in xlayers:
                            for k, arr in per_layer_stats[lid].items():
                                layer_accum[lid][k][idxs_np] = arr
                        for k, arr in sattn_stats.items():
                            sattn_accum[k][idxs_np] = arr

                        for tag, t0_q, t20_q in [
                            ("q0_in", probe0["q0_input"], probe20["q0_input"]),
                            ("q10", probe0["q10"], probe20["q10"]),
                            ("q12", probe0["q12"], probe20["q12"]),
                        ]:
                            c0, er0, erc0 = compute_query_diversity_metrics(t0_q)
                            c20, er20, erc20 = compute_query_diversity_metrics(t20_q)
                            qdiv_accum[f"{tag}_cos_0"][idxs_np] = c0
                            qdiv_accum[f"{tag}_cos_20"][idxs_np] = c20
                            qdiv_accum[f"{tag}_erank_0"][idxs_np] = er0
                            qdiv_accum[f"{tag}_erank_20"][idxs_np] = er20
                            qdiv_accum[f"{tag}_erank_c_0"][idxs_np] = erc0
                            qdiv_accum[f"{tag}_erank_c_20"][idxs_np] = erc20

            with torch.no_grad():
                out25 = model.forward_cached_batch(img_emb, input_ids, mm_mask, need_l10=False, need_itc=False)
                pred25_all[idxs_np] = out25["pred_mm"].cpu().numpy()
                model.model.query_tokens.copy_(q_snap)
            assert torch.equal(model.model.query_tokens, q_snap), "Episodic reset failed!"
    finally:
        for h in handles:
            h.remove()

    return {
        "h0": h0_all,
        "h20": h20_all,
        "hln0": hln0_all,
        "hln20": hln20_all,
        "pred0": pred0_all,
        "pred20": pred20_all,
        "pred25": pred25_all,
        "batch_ids": batch_id_all,
        "layer_accum": layer_accum,
        "sattn_accum": sattn_accum,
        "qdiv_accum": qdiv_accum,
    }


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Exp 3B + 3C] Using device: {device}", flush=True)

    model, meta_net, splits = load_locked_models_and_splits(device, include_val800=False, include_qeval500=True)
    print(f"[Exp 3B + 3C] Loaded models & 4 splits in {time.time() - t0:.1f}s.", flush=True)

    per_layer_rows = []
    shift_summary_rows = []
    probe_rows = []
    quantile_rows = []
    blindspot_rows = []

    for sp_name, sp_info in splits.items():
        t_sp = time.time()
        gt_np = sp_info["gt_np"]
        zs_np = sp_info["zs_np"]
        y_prior = sp_info["y_prior_np"]
        s1 = sp_info["s1_np"]
        y_mg4 = sp_info["y_mg4_np"]
        y_ret_4 = sp_info["y_ret_4_np"]
        s_cos = sp_info["s_cos_np"]

        zs_srcc, zs_plcc = compute_srcc_plcc(zs_np, gt_np)
        pri_srcc, _ = compute_srcc_plcc(y_prior, gt_np)

        # Run 3 passes per dataset:
        #   1) Live `Only_L_Prior_MSE`
        #   2) Live `Full_4Loss`
        #   3) FrozenCrossAttnMap `Full_4Loss` (control representation for 5-Fold GT Linear Probe!)
        res_pmse = run_25step_with_step20_probe(model, meta_net, sp_info, "Only_L_Prior_MSE", device, freeze_cross_attn_map=False)
        res_4loss = run_25step_with_step20_probe(model, meta_net, sp_info, "Full_4Loss", device, freeze_cross_attn_map=False)
        res_froz_4l = run_25step_with_step20_probe(model, meta_net, sp_info, "Full_4Loss", device, freeze_cross_attn_map=True)

        # --- Experiment 3B: Cross-Attention & Probe Tables ---
        probe_h0_raw = evaluate_cv_ridge_probe(res_4loss["h0"], gt_np, res_4loss["batch_ids"], seed=SEED)
        probe_hln0 = evaluate_cv_ridge_probe(res_4loss["hln0"], gt_np, res_4loss["batch_ids"], seed=SEED)
        probe_froz_h20_raw = evaluate_cv_ridge_probe(res_froz_4l["h20"], gt_np, res_froz_4l["batch_ids"], seed=SEED)
        probe_froz_hln20 = evaluate_cv_ridge_probe(res_froz_4l["hln20"], gt_np, res_froz_4l["batch_ids"], seed=SEED)

        for loss_mode, res in [("Only_L_Prior_MSE", res_pmse), ("Full_4Loss", res_4loss)]:
            p20_srcc, p20_plcc = compute_srcc_plcc(res["pred20"], gt_np)
            xlayers = [0, 2, 4, 6, 8, 10]
            for lid in xlayers:
                la = res["layer_accum"][lid]
                per_layer_rows.append({
                    "Dataset": sp_name,
                    "Loss_Mode": loss_mode,
                    "BERT_Layer": lid,
                    "CLS_Mass_Step0": float(np.mean(la["cls_mass_0"])),
                    "CLS_Mass_Step20": float(np.mean(la["cls_mass_20"])),
                    "Delta_CLS_Mass": float(np.mean(la["cls_mass_20"] - la["cls_mass_0"])),
                    "Spatial_Mass_Step0": float(np.mean(la["spatial_mass_0"])),
                    "Spatial_Mass_Step20": float(np.mean(la["spatial_mass_20"])),
                    "Delta_Spatial_Mass": float(np.mean(la["spatial_mass_20"] - la["spatial_mass_0"])),
                    "Spatial_Entropy_Step0": float(np.mean(la["spatial_entropy_0"])),
                    "Spatial_Entropy_Step20": float(np.mean(la["spatial_entropy_20"])),
                    "Delta_Spatial_Entropy": float(np.mean(la["spatial_entropy_20"] - la["spatial_entropy_0"])),
                    "Top16_Patch_Conc_Step0": float(np.mean(la["top16_conc_0"])),
                    "Top16_Patch_Conc_Step20": float(np.mean(la["top16_conc_20"])),
                    "Delta_Top16_Patch_Conc": float(np.mean(la["top16_conc_20"] - la["top16_conc_0"])),
                    "XAttn_TV_Mean": float(np.mean(la["tv_all"])),
                    "XAttn_TV_MaxHeadQuery": float(np.mean(la["tv_max_hq"])),
                    "Spatial_Cond_TV_Mean": float(np.mean(la["tv_spatial"])),
                    "XAttn_JSD_Nats": float(np.mean(la["jsd_all"])),
                    "Attended_Context_CosShift": float(np.mean(la["ctx_cos_shift"])),
                    "Spatial_CoM_GridShift": float(np.mean(la["com_shift"])),
                })

            sub_l = [r for r in per_layer_rows if r["Dataset"] == sp_name and r["Loss_Mode"] == loss_mode]
            qd = res["qdiv_accum"]
            sa = res["sattn_accum"]

            shift_summary_rows.append({
                "Dataset": sp_name,
                "Loss_Mode": loss_mode,
                "ZS_yMM_SRCC": zs_srcc,
                "Teacher_yPrior_SRCC": pri_srcc,
                "Pure_yMM_Step20_SRCC": p20_srcc,
                "Delta_Pure20_vs_ZS": p20_srcc - zs_srcc,
                "Mean_CLS_Mass_Step0": float(np.mean([r["CLS_Mass_Step0"] for r in sub_l])),
                "Mean_CLS_Mass_Step20": float(np.mean([r["CLS_Mass_Step20"] for r in sub_l])),
                "Mean_Delta_CLS_Mass": float(np.mean([r["Delta_CLS_Mass"] for r in sub_l])),
                "Mean_Spatial_Mass_Step0": float(np.mean([r["Spatial_Mass_Step0"] for r in sub_l])),
                "Mean_Spatial_Mass_Step20": float(np.mean([r["Spatial_Mass_Step20"] for r in sub_l])),
                "Mean_Delta_Spatial_Mass": float(np.mean([r["Delta_Spatial_Mass"] for r in sub_l])),
                "L8_L10_Delta_Spatial_Mass": float(np.mean([r["Delta_Spatial_Mass"] for r in sub_l if r["BERT_Layer"] in (8, 10)])),
                "Mean_Spatial_Entropy_Step0": float(np.mean([r["Spatial_Entropy_Step0"] for r in sub_l])),
                "Mean_Spatial_Entropy_Step20": float(np.mean([r["Spatial_Entropy_Step20"] for r in sub_l])),
                "Mean_Delta_Spatial_Entropy": float(np.mean([r["Delta_Spatial_Entropy"] for r in sub_l])),
                "Mean_XAttn_TV_Shift": float(np.mean([r["XAttn_TV_Mean"] for r in sub_l])),
                "Max_Layer_XAttn_TV_MaxHQ": float(np.max([r["XAttn_TV_MaxHeadQuery"] for r in sub_l])),
                "Mean_Context_CosShift": float(np.mean([r["Attended_Context_CosShift"] for r in sub_l])),
                "SelfAttn_Q2Prompt_Mass_Step0": float(np.mean(sa["q2p_mass_0"])),
                "SelfAttn_Q2Prompt_Mass_Step20": float(np.mean(sa["q2p_mass_20"])),
                "Delta_SelfAttn_Q2Prompt_Mass": float(np.mean(sa["q2p_mass_20"] - sa["q2p_mass_0"])),
                "SelfAttn_TV_Shift": float(np.mean(sa["sattn_tv"])),
                "Q0_OffDiagCos_Step0": float(np.mean(qd["q0_in_cos_0"])),
                "Q0_OffDiagCos_Step20": float(np.mean(qd["q0_in_cos_20"])),
                "Q0_EffRank_Step0": float(np.mean(qd["q0_in_erank_0"])),
                "Q0_EffRank_Step20": float(np.mean(qd["q0_in_erank_20"])),
                "Q10_OffDiagCos_Step0": float(np.mean(qd["q10_cos_0"])),
                "Q10_OffDiagCos_Step20": float(np.mean(qd["q10_cos_20"])),
                "Q10_EffRankCentered_Step0": float(np.mean(qd["q10_erank_c_0"])),
                "Q10_EffRankCentered_Step20": float(np.mean(qd["q10_erank_c_20"])),
                "Q12_OffDiagCos_Step0": float(np.mean(qd["q12_cos_0"])),
                "Q12_OffDiagCos_Step20": float(np.mean(qd["q12_cos_20"])),
                "Q12_EffRankCentered_Step0": float(np.mean(qd["q12_erank_c_0"])),
                "Q12_EffRankCentered_Step20": float(np.mean(qd["q12_erank_c_20"])),
            })

            probe_h20_raw = evaluate_cv_ridge_probe(res["h20"], gt_np, res["batch_ids"], seed=SEED)
            probe_hln20 = evaluate_cv_ridge_probe(res["hln20"], gt_np, res["batch_ids"], seed=SEED)
            probe_concat = evaluate_cv_ridge_probe(
                np.concatenate([res["hln0"], res["hln20"] - res["hln0"]], axis=1),
                gt_np, res["batch_ids"], seed=SEED
            )
            zs_residual = gt_np - res["pred0"]
            probe_delta_on_resid = evaluate_cv_ridge_probe(
                res["hln20"] - res["hln0"], zs_residual, res["batch_ids"], seed=SEED
            )

            probe_rows.append({
                "Dataset": sp_name,
                "Loss_Mode": loss_mode,
                "ZS_MLP_SRCC": zs_srcc,
                "Teacher_yPrior_SRCC": pri_srcc,
                "Step20_Pure_MLP_SRCC": p20_srcc,
                "H0_Raw_KFold_R2": probe_h0_raw["kfold_r2"],
                "H20_Raw_KFold_R2": probe_h20_raw["kfold_r2"],
                "Delta_Raw_KFold_R2": probe_h20_raw["kfold_r2"] - probe_h0_raw["kfold_r2"],
                "H0_Raw_KFold_SRCC": probe_h0_raw["kfold_srcc"],
                "H20_Raw_KFold_SRCC": probe_h20_raw["kfold_srcc"],
                "Delta_Raw_KFold_SRCC": probe_h20_raw["kfold_srcc"] - probe_h0_raw["kfold_srcc"],
                "H0_Raw_BatchGroup_R2": probe_h0_raw["group_r2"],
                "H20_FrozenXAttn4L_Raw_BatchGroup_R2": probe_froz_h20_raw["group_r2"],
                "H20_LiveXAttn_Raw_BatchGroup_R2": probe_h20_raw["group_r2"],
                "Delta_Raw_BatchGroup_R2": probe_h20_raw["group_r2"] - probe_h0_raw["group_r2"],
                "H0_Raw_BatchGroup_SRCC": probe_h0_raw["group_srcc"],
                "H20_FrozenXAttn4L_Raw_BatchGroup_SRCC": probe_froz_h20_raw["group_srcc"],
                "H20_LiveXAttn_Raw_BatchGroup_SRCC": probe_h20_raw["group_srcc"],
                "Delta_Raw_BatchGroup_SRCC": probe_h20_raw["group_srcc"] - probe_h0_raw["group_srcc"],
                "HLN0_BatchGroup_R2": probe_hln0["group_r2"],
                "HLN20_FrozenXAttn4L_BatchGroup_R2": probe_froz_hln20["group_r2"],
                "HLN20_LiveXAttn_BatchGroup_R2": probe_hln20["group_r2"],
                "Delta_HLN_BatchGroup_R2": probe_hln20["group_r2"] - probe_hln0["group_r2"],
                "HLN0_BatchGroup_SRCC": probe_hln0["group_srcc"],
                "HLN20_FrozenXAttn4L_BatchGroup_SRCC": probe_froz_hln20["group_srcc"],
                "HLN20_LiveXAttn_BatchGroup_SRCC": probe_hln20["group_srcc"],
                "Delta_HLN_BatchGroup_SRCC": probe_hln20["group_srcc"] - probe_hln0["group_srcc"],
                "Concat_HLN0_plus_Delta_BatchGroup_SRCC": probe_concat["group_srcc"],
                "DeltaH_Predicting_ZS_GT_Residual_Group_SRCC": probe_delta_on_resid["group_srcc"],
                "DeltaH_Predicting_ZS_GT_Residual_Group_PLCC": probe_delta_on_resid["group_plcc"],
            })

            print(
                f"=== {sp_name} [{loss_mode}] ===\n"
                f"  Pure@20 SRCC: {zs_srcc:.4f} -> {p20_srcc:.4f} ({p20_srcc-zs_srcc:+.4f})\n"
                f"  XAttn Mean TV={shift_summary_rows[-1]['Mean_XAttn_TV_Shift']:.4f} "
                f"(MaxHQ={shift_summary_rows[-1]['Max_Layer_XAttn_TV_MaxHQ']:.4f}) | "
                f"dSpatialMass={shift_summary_rows[-1]['Mean_Delta_Spatial_Mass']:+.4f} "
                f"(L8-10: {shift_summary_rows[-1]['L8_L10_Delta_Spatial_Mass']:+.4f}) | "
                f"dQ2Prompt={shift_summary_rows[-1]['Delta_SelfAttn_Q2Prompt_Mass']:+.4f}\n"
                f"  5-Fold BatchGroup Probe on GT MOS (h_ln): "
                f"Step0={probe_hln0['group_srcc']:.4f} | FrozenXAttn={probe_froz_hln20['group_srcc']:.4f} | "
                f"LiveXAttn={probe_hln20['group_srcc']:.4f} (d={probe_hln20['group_srcc']-probe_hln0['group_srcc']:+.4f}) | "
                f"DeltaH->(yGT-yZS) SRCC={probe_delta_on_resid['group_srcc']:.4f}",
                flush=True,
            )

        # --- Experiment 3C: Quantile, Multi-Scale Pairwise, and Blindspot Stratification ---
        p20_pri_mse, p25_pri_mse = res_pmse["pred20"], res_pmse["pred25"]
        p20_4loss, p25_4loss = res_4loss["pred20"], res_4loss["pred25"]
        p20_froz_4l, p25_froz_4l = res_froz_4l["pred20"], res_froz_4l["pred25"]

        blend0 = (1.0 - BETA_UNIV) * zs_np + BETA_UNIV * y_prior
        blend20_4loss = (1.0 - BETA_UNIV) * p20_4loss + BETA_UNIV * y_prior
        blend25_4loss = (1.0 - BETA_UNIV) * p25_4loss + BETA_UNIV * y_prior

        q10_th = np.percentile(gt_np, 10)
        q20_th = np.percentile(gt_np, 20)
        q80_th = np.percentile(gt_np, 80)

        m_q1 = gt_np <= q20_th
        m_mid = (gt_np > q20_th) & (gt_np <= q80_th)
        m_q5 = gt_np > q80_th

        lbl_not_bot20 = (gt_np > q20_th).astype(int)
        lbl_not_bot10 = (gt_np > q10_th).astype(int)
        m_ext = m_q1 | m_q5
        lbl_q5_vs_q1 = (gt_np[m_ext] > q80_th).astype(int)

        scorers = [
            ("01_Teacher_S1_Holistic", s1),
            ("02_Teacher_MG4_AspectRet", y_mg4),
            ("03_Teacher_Aspect_Defects", y_ret_4[:, 3]),
            ("04_Teacher_yPrior_Full", y_prior),
            ("05_Student_ZS_yMM_Step0", zs_np),
            ("06_Static_Blend025_Step0", blend0),
            ("07_Pure_yMM_Step20_OnlyPriorMSE", p20_pri_mse),
            ("08_Pure_yMM_Step25_OnlyPriorMSE", p25_pri_mse),
            ("09_Pure_yMM_Step20_FrozenXAttn4Loss", p20_froz_4l),
            ("10_Pure_yMM_Step20_Full4Loss", p20_4loss),
            ("11_Pure_yMM_Step25_Full4Loss", p25_4loss),
            ("12_Blend025_Step20_Full4Loss", blend20_4loss),
            ("13_Blend025_Step25_Full4Loss", blend25_4loss),
        ]

        print(f"  --- {sp_name} Exp 3C Stratification ---", flush=True)
        for s_label, pred in scorers:
            g_srcc, g_plcc = compute_srcc_plcc(pred, gt_np)
            q1_srcc, _ = compute_srcc_plcc(pred[m_q1], gt_np[m_q1])
            mid_srcc, _ = compute_srcc_plcc(pred[m_mid], gt_np[m_mid])
            q5_srcc, _ = compute_srcc_plcc(pred[m_q5], gt_np[m_q5])

            auroc_bot20 = float(roc_auc_score(lbl_not_bot20, pred))
            auroc_bot10 = float(roc_auc_score(lbl_not_bot10, pred))
            auroc_q5_q1 = float(roc_auc_score(lbl_q5_vs_q1, pred[m_ext]))
            pw = compute_multiscale_pairwise_concordance(pred, gt_np)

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
                f"    {s_label:36s} | Glob={g_srcc:.4f} | Mid60={mid_srcc:.4f} | "
                f"AUROC(Bot20)={auroc_bot20:.4f} | Fine={pw['Fine_Local_PairAcc']*100:.2f}% "
                f"Coarse={pw['Coarse_Macro_PairAcc']*100:.2f}%",
                flush=True,
            )

        z_gt = zscore(gt_np)
        z_zs = zscore(zs_np)
        z_pri = zscore(y_prior)
        z_p20_pri = zscore(p20_pri_mse)
        z_p20_4l = zscore(p20_4loss)

        disagree = z_zs - z_pri
        m_blind_over = disagree >= np.percentile(disagree, 80)
        m_blind_under = disagree <= np.percentile(disagree, 20)
        m_agree_mid = (~m_blind_over) & (~m_blind_under)
        m_worst_defects = y_ret_4[:, 3] <= np.percentile(y_ret_4[:, 3], 20)
        m_worst_pcos = s_cos <= np.percentile(s_cos, 20)

        subsets = [
            ("All_Samples (100%)", np.ones(len(gt_np), dtype=bool)),
            ("ZS_Overconfident_Blindspot (Top20% z_ZS - z_Prior)", m_blind_over),
            ("Agreement_Core (Mid60% z_ZS - z_Prior)", m_agree_mid),
            ("ZS_Underconfident (Bot20% z_ZS - z_Prior)", m_blind_under),
            ("Severe_VLM_Defects (Bot20% Generated_Defects)", m_worst_defects),
            ("Prompt_Mismatch_Risk (Bot20% Prompt_Visual_Cos)", m_worst_pcos),
        ]

        for sub_name, mask in subsets:
            zs_sub_srcc, _ = compute_srcc_plcc(zs_np[mask], gt_np[mask])
            pri_sub_srcc, _ = compute_srcc_plcc(y_prior[mask], gt_np[mask])
            p20_pmse_srcc, _ = compute_srcc_plcc(p20_pri_mse[mask], gt_np[mask])
            p20_4l_srcc, _ = compute_srcc_plcc(p20_4loss[mask], gt_np[mask])

            mae_z_zs = float(np.mean(np.abs(z_zs[mask] - z_gt[mask])))
            mae_z_pri = float(np.mean(np.abs(z_pri[mask] - z_gt[mask])))
            mae_z_p20_pri = float(np.mean(np.abs(z_p20_pri[mask] - z_gt[mask])))
            mae_z_p20_4l = float(np.mean(np.abs(z_p20_4l[mask] - z_gt[mask])))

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

        # Incremental save after every dataset (crash-safe!)
        pd.DataFrame(per_layer_rows).to_csv(os.path.join(AGENT3_DIR, "exp3b_per_layer_cross_attn.csv"), index=False)
        pd.DataFrame(shift_summary_rows).to_csv(os.path.join(AGENT3_DIR, "exp3b_cross_attention_shift.csv"), index=False)
        pd.DataFrame(probe_rows).to_csv(os.path.join(AGENT3_DIR, "exp3b_linear_probe_info_gain.csv"), index=False)
        pd.DataFrame(quantile_rows).to_csv(os.path.join(AGENT3_DIR, "exp3c_quantile_and_pairwise_stratification.csv"), index=False)
        pd.DataFrame(blindspot_rows).to_csv(os.path.join(AGENT3_DIR, "exp3c_blindspot_and_defect_subsets.csv"), index=False)
        print(f"  [Saved incremental 3B/3C CSVs after {sp_name} in {time.time() - t_sp:.1f}s]", flush=True)

    print(f"\n[Exp 3B + 3C] ALL 5 CSVs saved cleanly in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
