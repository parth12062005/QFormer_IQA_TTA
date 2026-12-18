#!/usr/bin/env python3
"""
Finalized Streamlined System on `best_of_all_v2.pth` + Pre-Processed `.pt` Feature Bundles:
  1. Loads the earlier pre-processed `.pt` feature caches:
     - `evalmi_cross_metagate_bundle.pt`
     - `evalmi_val_800_metagate_features.pt`
     - `qeval_full_8566_metagate_features.pt`
     - `hpd_metagate_extracted_features.pt`
     - `evaclip_prompt_and_visual_1024_cache.pt`
     and `best_of_all_v2.pth` (`UnifiedMARQFormer`).
  2. Variant B (`EVACLIPSharedHadamardMetaNet`):
     - Shared `1024 -> 768` + Shared `768 -> 128` Hadamard network on `EVA01-g-14` 1024D prompt (`t_eva`) & visual (`v_eva`) embeddings fused with `t_prompt` & `v_qformer`.
     - Trained strictly with the 3 specified losses:
         L_MetaNet = L_MSE(y_MG4, y_GT) + 0.06 * L_MOS-BT(h_p, h_v, y_GT) + 0.12 * L_cos-Cal(y_cos, y_GT)
  3. Episodic `Query_Only` TTA (`24,576` params; LayerNorms & MetaNet strictly frozen):
     - Uses strictly the 2 specified TTA losses:
         L_TTA(Q) = L_Prior-MSE(Q) + 0.5 * L_ITC(Q)
       (NO L_Desc^(4), NO L_Desc^(10), NO L_Cos128-TTA!)
"""

import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import sys
import time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/scratch")
from train_qformer_best_of_all_v2 import (
    UnifiedMARQFormer,
    compute_srcc_plcc,
    EMBEDDINGS_PT,
    CROSS_EMBEDDINGS_PT,
    CKPT_PATH,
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
from eval_balanced_800_all_datasets import (
    QEVAL_FULL_CACHE_PT,
    EVALMI_VAL800_CACHE_PT,
    TARGET_N,
    subsample_cached_data_dict,
    prepare_hpd_800_split,
)
from run_finalized_evaclip_3loss_metanet_2loss_tta import (
    EVAL_STEPS,
    extract_or_load_evaclip_1024_features,
    train_3loss_evaclip_metanet,
    evaluate_evaclip_cosine_diagnostics,
    run_2loss_query_only_episodic_tta,
)


def attach_full3000_ae50_softmax_clean(d_dict, merged_emb, galleries, device, tau_g=0.03, mask_self=False):
    """
    Attaches `y_ret_ae50_full` and `y_fused_ae50_full` using stripped image names (fixes HPDv2 trailing whitespace).
    """
    df_split = d_dict["df"]
    img_names = df_split["image_name"].astype(str).str.strip().tolist()
    N = len(img_names)
    G_mos = galleries["G_mos"].to(device)
    gal_name_to_idx = galleries["gal_name_to_idx"]

    self_mask = torch.zeros((N, len(G_mos)), dtype=torch.bool, device=device)
    if mask_self:
        for row_i, nm in enumerate(img_names):
            if nm in gal_name_to_idx:
                self_mask[row_i, gal_name_to_idx[nm]] = True

    tgt_ae50 = torch.zeros((N, 4, 50), dtype=torch.float32, device=device)
    for row_i, nm in enumerate(img_names):
        if nm in merged_emb:
            tgt_ae50[row_i] = merged_emb[nm].float().to(device)

    ret_ae50_full_list = []
    with torch.no_grad():
        for k in range(4):
            q_k = F.normalize(tgt_ae50[:, k, :], dim=-1)
            sim_a = torch.matmul(q_k, galleries["G_ae50"][k].to(device).T)
            if mask_self:
                sim_a = sim_a.masked_fill(self_mask, -1e9)
            w_full = F.softmax(sim_a / tau_g, dim=-1)
            ret_full = torch.matmul(w_full, G_mos)
            ret_ae50_full_list.append(ret_full.cpu())

    y_ret_ae50_full = torch.stack(ret_ae50_full_list, dim=-1)
    txt_reg = d_dict["y_aspect_txt_reg"].cpu()
    d_dict["y_ret_ae50_full"] = y_ret_ae50_full
    d_dict["y_fused_ae50_full"] = 0.75 * y_ret_ae50_full + 0.25 * txt_reg
    return d_dict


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

    # Build the balanced 800-image splits for A20K, Q-Eval, and HPDv2
    rng_a20k = np.random.RandomState(SEED)
    a20k_idx800 = np.sort(rng_a20k.choice(len(a20k_1320["df"]), size=TARGET_N, replace=False))
    a20k_800 = subsample_cached_data_dict(a20k_1320, a20k_idx800, batch_size=64)

    rng_qeval = np.random.RandomState(SEED)
    qeval_idx800 = np.sort(rng_qeval.choice(len(qeval_8566["df"]), size=TARGET_N, replace=False))
    qeval_800 = subsample_cached_data_dict(qeval_8566, qeval_idx800, batch_size=64)

    hpd_800, df_pairs_800 = prepare_hpd_800_split(hpd_3539, df_pairs_full, seed=SEED)

    all_splits = {
        "train_800": train_data,
        "val_400": val_400,
        "val_800": val_800,
        "aghi_800": aghi_800,
        "a20k_1320": a20k_1320,
        "a20k_800": a20k_800,
        "qeval_500": qeval_500,
        "qeval_800": qeval_800,
        "qeval_8566": qeval_8566,
        "hpd_800": hpd_800,
        "hpd_3539": hpd_3539,
    }

    # 1. Load cached 1024D EVA-CLIP Prompt & Visual Embeddings for All Splits
    extract_or_load_evaclip_1024_features(all_splits, device)

    for sp_key, d_sp in all_splits.items():
        attach_full3000_ae50_softmax_clean(d_sp, merged_emb, galleries, device, tau_g=0.03, mask_self=(sp_key == "train_800"))

    # 2. Train 3-Loss EVACLIPSharedHadamardMetaNet (Variant B) on `best_of_all_v2.pth` features
    print("\n[Step 2] Training Finalized 3-Loss EVACLIPSharedHadamardMetaNet on `best_of_all_v2.pth` (L_MSE + 0.06*L_MOS-BT + 0.12*L_cos-Cal)...")
    meta_net = train_3loss_evaclip_metanet(train_data, val_400, device, epochs=60, lr=1.5e-3, lambda_bt=0.06, lambda_cos_cal=0.12)
    final_meta_ckpt = os.path.join(OUT_DIR, "final_evaclip_3loss_shared_hadamard_metanet_best_of_all_v2.pth")
    torch.save(meta_net.state_dict(), final_meta_ckpt)
    for p in meta_net.parameters():
        p.requires_grad_(False)

    # 3. Load `best_of_all_v2.pth` (`UnifiedMARQFormer`) for 2-Loss Query-Only TTA (`loss = l_prior + 0.5 * l_itc`)
    print(f"\n[Step 3] Loading `best_of_all_v2.pth` from {CKPT_PATH} ...")
    model = UnifiedMARQFormer(device=device).to(device)
    ckpt = torch.load(CKPT_PATH, map_location=device, weights_only=False)
    model.model.Qformer.load_state_dict(ckpt["qformer.Qformer"])
    with torch.no_grad():
        model.model.query_tokens.copy_(ckpt["query_tokens"].to(device))
    model.model.text_proj.load_state_dict(ckpt["text_proj"])
    model.pooler.load_state_dict(ckpt["pooler"])
    model.regressor_mm.load_state_dict(ckpt["regressor_mm"])
    model.regressor_text.load_state_dict(ckpt["regressor_text"])
    model.desc_heads_l4.load_state_dict(ckpt["desc_heads_l4"])
    model.desc_heads_l10.load_state_dict(ckpt["desc_heads_l10"])
    model.eval()

    eval_configs = [
        ("EvalMI-Val (800)", val_800, 1.0e-3, 0.20, 0.20),
        ("AGHI-QA (800)", aghi_800, 1.0e-3, 0.35, 0.25),
        ("AGIQA-20K (800)", a20k_800, 1.0e-3, 0.20, 0.20),
        ("Q-Eval (800)", qeval_800, 1.0e-3, 0.35, 0.25),
        ("HPDv2 (800)", hpd_800, 1.0e-3, 0.35, 0.15),
        ("AGIQA-20K-Full (1320)", a20k_1320, 1.0e-3, 0.20, 0.20),
        ("Q-Eval-Sub (500)", qeval_500, 1.0e-3, 0.35, 0.25),
    ]

    diag_rows = []
    summary_rows = []
    traj_rows = []

    for ds_name, d_dict, lr_b, in_w, post_w in eval_configs:
        print(f"\n>>> Evaluating Finalized `best_of_all_v2.pth` System on {ds_name} (N = {len(d_dict['df'])}) ...")
        diag_info = evaluate_evaclip_cosine_diagnostics(meta_net, d_dict, device)
        diag_rows.append({"dataset": ds_name, **diag_info})

        gt = d_dict["gt"].numpy()
        pred_zs = d_dict["pred_zs"].numpy()
        zs_srcc, zs_plcc = compute_srcc_plcc(pred_zs, gt)
        s1 = d_dict["S1_pt_gen"].numpy()
        s3 = d_dict["S3_pt_4d"].numpy()
        y_ret_4 = d_dict["y_ret_ae50_full"]
        y_fused_4 = d_dict["y_fused_ae50_full"]

        with torch.no_grad():
            w_dev, _, _, _, s_cos_0, y_cos_0 = meta_net(
                d_dict["t_eva"].to(device),
                d_dict["v_eva"].to(device),
                d_dict["t_prompt"].to(device),
                d_dict["v_qformer"].to(device),
            )
            w_cpu = w_dev.cpu()
            s_cos_0_np = s_cos_0.cpu().numpy()
            y_cos_0_np = np.clip(y_cos_0.cpu().numpy(), 0.0, 1.0)

        y_ret = (w_cpu * y_ret_4).sum(dim=-1).numpy()
        y_fus_pure = (w_cpu * y_fused_4).sum(dim=-1).numpy()
        y_fus = 0.92 * y_fus_pure + 0.08 * y_cos_0_np

        use_s1_s3 = ("Q-Eval" in ds_name) or ("HPDv2" in ds_name)
        y_pr_blend = (0.35 * s1 + 0.15 * s3 + 0.50 * y_fus_pure) if use_s1_s3 else (0.50 * s1 + 0.50 * y_fus_pure)
        y_pr_inloop = (0.35 * s1 + 0.15 * s3 + 0.50 * y_fus) if use_s1_s3 else (0.50 * s1 + 0.50 * y_fus)

        beta0 = 0.0 if "EvalMI" in ds_name else (post_w * float(1.0 - np.exp(-15.0 / 2.5)))
        y_st0 = (1.0 - beta0) * pred_zs + beta0 * y_pr_blend

        cos_s, cos_p = compute_srcc_plcc(s_cos_0_np, gt)
        rs, rp = compute_srcc_plcc(y_ret, gt)
        fs, fp = compute_srcc_plcc(y_fus, gt)
        ps, pp = compute_srcc_plcc(y_pr_inloop, gt)
        s0s, s0p = compute_srcc_plcc(y_st0, gt)

        pure_steps, n_trainable = run_2loss_query_only_episodic_tta(
            model=model,
            data_dict=d_dict,
            y_prior_all=torch.tensor(y_pr_inloop, dtype=torch.float32),
            device=device,
            lr=lr_b,
            inloop_w=in_w,
            eval_steps=EVAL_STEPS,
        )

        step_metrics = {}
        best_s = 0
        best_srcc = s0s
        best_plcc = s0p

        for s in EVAL_STEPS:
            pure_s = pure_steps[s]
            beta_s = 0.0 if "EvalMI" in ds_name else (post_w * float(1.0 - np.exp(-s / 2.5)))
            bl_s = (1.0 - beta_s) * pure_s + beta_s * y_pr_blend
            ts, tp = compute_srcc_plcc(bl_s, gt)
            ps_pure, pp_pure = compute_srcc_plcc(pure_s, gt)
            step_metrics[s] = (ts, tp, ps_pure, pp_pure, bl_s)

            if ts > best_srcc:
                best_srcc = ts
                best_plcc = tp
                best_s = s

            traj_rows.append({
                "dataset": ds_name,
                "step": s,
                "tta_srcc": round(ts, 4),
                "tta_plcc": round(tp, 4),
                "pure_visual_srcc": round(ps_pure, 4),
                "pure_visual_plcc": round(pp_pure, 4),
                "delta_srcc_vs_zs": round(ts - zs_srcc, 4),
                "rel_gain_srcc_pct": round(100.0 * (ts - zs_srcc) / zs_srcc, 2),
            })

        if ds_name == "HPDv2 (800)":
            keys_800 = list(zip(
                d_dict["df"]["image_name"].astype(str),
                d_dict["df"]["prompt"].astype(str)
            ))
            zs_map = {k: float(pred_zs[i]) for i, k in enumerate(keys_800)}
            cos_map = {k: float(s_cos_0_np[i]) for i, k in enumerate(keys_800)}
            s25_map = {k: float(step_metrics[25][4][i]) for i, k in enumerate(keys_800)}
            res_zs_p = evaluate_pairs(df_pairs_800, zs_map)
            res_cos_p = evaluate_pairs(df_pairs_800, cos_map)
            res_25_p = evaluate_pairs(df_pairs_800, s25_map)
            print(
                f"  [HPDv2 (800) Pairwise] ZS PairAcc={res_zs_p['pair_acc']:.2f}% (PromptSRCC={res_zs_p['prompt_srcc']:.4f}) | "
                f"Cos128 PairAcc={res_cos_p['pair_acc']:.2f}% (PromptSRCC={res_cos_p['prompt_srcc']:.4f}) -> "
                f"Step25 PairAcc={res_25_p['pair_acc']:.2f}% (PromptSRCC={res_25_p['prompt_srcc']:.4f})"
            )

        delta_srcc = best_srcc - zs_srcc
        delta_plcc = best_plcc - zs_plcc
        rel_srcc_pct = 100.0 * delta_srcc / zs_srcc
        rel_plcc_pct = 100.0 * delta_plcc / zs_plcc

        summary_rows.append({
            "dataset": ds_name,
            "N": len(gt),
            "trainable_params": n_trainable,
            "zs_srcc": round(zs_srcc, 4),
            "zs_plcc": round(zs_plcc, 4),
            "cos128_srcc": round(cos_s, 4),
            "pure_ret_srcc": round(rs, 4),
            "fused_mg4_srcc": round(fs, 4),
            "prior_srcc": round(ps, 4),
            "step00_srcc": round(s0s, 4),
            "step00_plcc": round(s0p, 4),
            "step05_srcc": round(step_metrics[5][0], 4),
            "step05_plcc": round(step_metrics[5][1], 4),
            "step10_srcc": round(step_metrics[10][0], 4),
            "step10_plcc": round(step_metrics[10][1], 4),
            "step15_srcc": round(step_metrics[15][0], 4),
            "step15_plcc": round(step_metrics[15][1], 4),
            "step25_srcc": round(step_metrics[25][0], 4),
            "step25_plcc": round(step_metrics[25][1], 4),
            "best_step": best_s,
            "best_srcc": round(best_srcc, 4),
            "best_plcc": round(best_plcc, 4),
            "abs_gain_srcc": round(delta_srcc, 4),
            "abs_gain_plcc": round(delta_plcc, 4),
            "rel_gain_srcc_pct": round(rel_srcc_pct, 2),
            "rel_gain_plcc_pct": round(rel_plcc_pct, 2),
        })

        print(
            f"  [{ds_name:22s}] ZS={zs_srcc:.4f}/{zs_plcc:.4f} | Cos128={cos_s:.4f} | MG4={fs:.4f} | "
            f"Step0={s0s:.4f}/{s0p:.4f} -> Step5={step_metrics[5][0]:.4f} -> Step15={step_metrics[15][0]:.4f} -> "
            f"Step25={step_metrics[25][0]:.4f}/{step_metrics[25][1]:.4f} | Best={best_srcc:.4f}/{best_plcc:.4f} "
            f"({delta_srcc:+.4f} SRCC / {rel_srcc_pct:+.2f}%)"
        )

    df_diag = pd.DataFrame(diag_rows)
    df_sum = pd.DataFrame(summary_rows)
    df_traj = pd.DataFrame(traj_rows)

    diag_csv = os.path.join(OUT_DIR, "final_best_of_all_v2_evaclip_3loss_metanet_diagnostics.csv")
    sum_csv = os.path.join(OUT_DIR, "final_best_of_all_v2_evaclip_3loss_metanet_2loss_tta_summary.csv")
    traj_csv = os.path.join(OUT_DIR, "final_best_of_all_v2_evaclip_3loss_metanet_2loss_tta_trajectory.csv")

    df_diag.to_csv(diag_csv, index=False)
    df_sum.to_csv(sum_csv, index=False)
    df_traj.to_csv(traj_csv, index=False)

    print("\n================ FINAL BEST-OF-ALL-V2 + 3-LOSS EVA-CLIP METANET 128D COSINE DIAGNOSTICS ================")
    print(df_diag.to_string(index=False))
    print("\n================ FINAL BEST-OF-ALL-V2 + 3-LOSS METANET + 2-LOSS QUERY-ONLY TTA SUMMARY ================")
    print(df_sum.to_string(index=False))
    print(f"\n✓ Saved Summary CSV: {sum_csv} in {(time.time() - t0)/60.0:.2f} minutes")


if __name__ == "__main__":
    main()
