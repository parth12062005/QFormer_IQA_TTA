#!/usr/bin/env python3
"""
Ablation Study: 4-Aspect 3,000-Sample Reference Gallery Space
Compares:
  1. BERT-768D Space Only (`G_bert`, 768D Q-Former BERT CLS embeddings)
  2. AE-50 (50D) Space Only (`G_ae50`, 50D Supervised Linear Autoencoder embeddings)
  3. Dual Space (`BERT-768D + AE-50 50D`, our combined gallery setup)

Evaluates across EvalMI-Val (400), AGHI-QA (800), AGIQA-20K (1,320), Q-Eval (500), and HPDv2 (7,725 pairs):
  - Per-aspect standalone retrieval (Tech, Aes, Nat, Def)
  - 4-Gallery Uniform vs Simple MetaNet (`AspectMetaGateNet`) Pure Retrieval (No Text Reg, No S1)
  - 4-Gallery Simple MetaNet Fused (75% Gallery Retrieval + 25% Aspect Text Head, No S1)
  - Simple MetaNet + S1 (0.50*S1 + 0.50*SimpleMG4) and Simple MetaNet + S1 + S3 (0.35*S1 + 0.15*S3 + 0.50*SimpleMG4)
    at 0-Step and Multi-Step TTA (Steps 5, 10, 15).
"""

import os
import sys
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/scratch")
from train_qformer_best_of_all_v2 import (
    UnifiedMARQFormer,
    compute_srcc_plcc,
    CKPT_PATH,
    OUT_DIR,
)
from train_eval_4aspect_metagate import (
    AspectMetaGateNet,
    run_metagate_tta_dataset,
)
from eval_hpd_benchmark import HPD_CSV, evaluate_pairs

GALLERY_CACHE_PT = "/home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/galleries_4aspect_3000.pt"
EVALMI_METAGATE_BUNDLE_PT = "/home/ovais/QFormer_IQA_TTA/scratch/evalmi_cross_metagate_bundle.pt"
HPD_FEATURES_CACHE_PT = "/home/ovais/QFormer_IQA_TTA/scratch/hpd_metagate_extracted_features.pt"
SIMPLE_METAGATE_CKPT = "/home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/aspect_meta_gate_net.pth"


def infer_simple_metagate_weights(meta_net, d_dict, device, mode="dual"):
    """
    If mode == 'bert_only', zeroes out sim_ae50_top (or replaces with sim_bert_top).
    If mode == 'ae50_only', replaces sim_bert_top with sim_ae50_top.
    If mode == 'dual', uses both sim_bert_top and sim_ae50_top.
    """
    sim_b = d_dict["sim_bert_top"].to(device)
    sim_a = d_dict["sim_ae50_top"].to(device)
    if mode == "bert_only":
        sim_a = sim_b
    elif mode == "ae50_only":
        sim_b = sim_a

    with torch.no_grad():
        w_aspect, _ = meta_net(
            d_dict["t_prompt"].to(device),
            d_dict["v_qformer"].to(device),
            d_dict["v_vit_cls"].to(device),
            sim_b,
            sim_a,
            d_dict["disc_l4"].to(device),
            d_dict["disc_l10"].to(device),
        )
    return w_aspect.cpu()


def build_space_priors(d_dict, w_aspect_cpu, space_mode):
    """
    Constructs:
      - `y_ret_4`: [N, 4] pure gallery retrieval per aspect
      - `y_fused_4`: [N, 4] gallery retrieval (75%) + aspect text head (25%)
      - `y_unif_ret`: [N] uniform 4-gallery pure retrieval
      - `y_meta_ret`: [N] Simple MetaNet gated 4-gallery pure retrieval
      - `y_meta_fused`: [N] Simple MetaNet gated 4-gallery fused
      - `y_s1_mg4`: [N] 0.50*S1 + 0.50*y_meta_fused
      - `y_s1_s3_mg4`: [N] 0.35*S1 + 0.15*S3 + 0.50*y_meta_fused
      - `y_s1_pure_ret`: [N] 0.50*S1 + 0.50*y_meta_ret (pure retrieval without aspect text head)
    """
    ret_bert = d_dict["y_aspect_ret_bert"]  # [N, 4]
    ret_ae50 = d_dict["y_aspect_ret_ae50"]  # [N, 4]
    txt_reg = d_dict["y_aspect_txt_reg"]    # [N, 4]

    if space_mode == "BERT_768D_Only":
        y_ret_4 = ret_bert
        y_fused_4 = 0.75 * ret_bert + 0.25 * txt_reg
    elif space_mode == "AE50_50D_Only":
        y_ret_4 = ret_ae50
        y_fused_4 = 0.75 * ret_ae50 + 0.25 * txt_reg
    elif space_mode == "Dual_BERT_plus_AE50":
        y_ret_4 = 0.55 * ret_ae50 + 0.45 * ret_bert
        y_fused_4 = 0.40 * ret_ae50 + 0.35 * ret_bert + 0.25 * txt_reg
    else:
        raise ValueError(space_mode)

    y_unif_ret = y_ret_4.mean(dim=-1).numpy()
    y_meta_ret = (w_aspect_cpu * y_ret_4).sum(dim=-1).numpy()
    y_meta_fused = (w_aspect_cpu * y_fused_4).sum(dim=-1).numpy()

    s1 = d_dict["S1_pt_gen"].numpy()
    s3 = d_dict["S3_pt_4d"].numpy()

    return {
        "y_ret_4": y_ret_4.numpy(),
        "y_unif_ret": y_unif_ret,
        "y_meta_ret": y_meta_ret,
        "y_meta_fused": y_meta_fused,
        "y_s1_pure_ret": 0.50 * s1 + 0.50 * y_meta_ret,
        "y_s1_mg4": 0.50 * s1 + 0.50 * y_meta_fused,
        "y_s1_s3_mg4": 0.35 * s1 + 0.15 * s3 + 0.50 * y_meta_fused,
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    galleries = torch.load(GALLERY_CACHE_PT, map_location=device, weights_only=False)
    bundle = torch.load(EVALMI_METAGATE_BUNDLE_PT, map_location="cpu", weights_only=False)
    val_data = bundle["val_data"]
    aghi_data = bundle["aghi_data"]
    a20k_data = bundle["a20k_data"]
    qeval_data = bundle["qeval_data"]

    meta_net = AspectMetaGateNet(anchor_tcls=galleries["anchor_tcls"]).to(device)
    meta_net.load_state_dict(torch.load(SIMPLE_METAGATE_CKPT, map_location=device, weights_only=False))
    meta_net.eval()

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

    test_configs = [
        ("EvalMI-Val (400)", val_data, 1.0e-3, 0.35, 0.20, 0.20),
        ("AGHI-QA (800)", aghi_data, 1.0e-3, 0.0, 0.35, 0.25),
        ("AGIQA-20K (1320)", a20k_data, 1.0e-3, 0.5, 0.0, 0.20),
        ("Q-Eval (500)", qeval_data, 1.0e-3, 0.0, 0.35, 0.25),
    ]

    space_modes = [
        ("BERT_768D_Only", "bert_only"),
        ("AE50_50D_Only", "ae50_only"),
        ("Dual_BERT_plus_AE50", "dual"),
    ]

    aspect_rows = []
    ablation_rows = []

    for ds_name, d_dict, lr_b, l_itc, in_w, post_w in test_configs:
        gt = d_dict["gt"].numpy()
        pred_zs = d_dict["pred_zs"].numpy()
        zs_srcc, zs_plcc = compute_srcc_plcc(pred_zs, gt)

        # First run TTA once for this dataset to get adapted visual predictions at steps 5, 10, 15
        w_dual = infer_simple_metagate_weights(meta_net, d_dict, device, mode="dual")
        priors_dual = build_space_priors(d_dict, w_dual, "Dual_BERT_plus_AE50")

        tta_res = None
        if "EvalMI" not in ds_name:
            tta_res = run_metagate_tta_dataset(
                model, ds_name, d_dict, w_dual,
                torch.tensor(priors_dual["y_s1_s3_mg4"], dtype=torch.float32),
                device, lr=lr_b, lambda_itc=l_itc, inloop_w=in_w, post_beta_max=post_w,
                eval_steps=(5, 10, 15),
            )

        for space_name, gate_mode in space_modes:
            w_cpu = infer_simple_metagate_weights(meta_net, d_dict, device, mode=gate_mode)
            priors = build_space_priors(d_dict, w_cpu, space_name)

            # 1. Per-Aspect Pure Retrieval SRCC/PLCC
            y_r4 = priors["y_ret_4"]
            s_tech, p_tech = compute_srcc_plcc(y_r4[:, 0], gt)
            s_aes, p_aes = compute_srcc_plcc(y_r4[:, 1], gt)
            s_nat, p_nat = compute_srcc_plcc(y_r4[:, 2], gt)
            s_def, p_def = compute_srcc_plcc(y_r4[:, 3], gt)
            s_unif, p_unif = compute_srcc_plcc(priors["y_unif_ret"], gt)
            s_meta_r, p_meta_r = compute_srcc_plcc(priors["y_meta_ret"], gt)

            aspect_rows.append({
                "dataset": ds_name,
                "gallery_space": space_name,
                "Tech_SRCC": round(s_tech, 4),
                "Aes_SRCC": round(s_aes, 4),
                "Nat_SRCC": round(s_nat, 4),
                "Def_SRCC": round(s_def, 4),
                "Uniform4_Ret_SRCC": round(s_unif, 4),
                "MetaGate4_Ret_SRCC": round(s_meta_r, 4),
                "MetaGate4_Ret_PLCC": round(p_meta_r, 4),
            })

            # 2. 0-Step & Multi-Step TTA Ablation Rows
            d_meta = 0.5 * ((w_cpu * d_dict["disc_l4"]).sum(dim=-1) + (w_cpu * d_dict["disc_l10"]).sum(dim=-1)).numpy()
            alpha_g = np.clip((d_meta - 0.08) / 0.15, 0.0, 1.0)
            ramp15 = float(1.0 - np.exp(-15.0 / 2.5))
            beta15 = post_w * ramp15 * alpha_g if "EvalMI" not in ds_name else np.zeros_like(pred_zs)

            for m_label, prior_vec in [
                ("01_Pure_4Gallery_Retrieval (No TextHead, No S1)", priors["y_meta_ret"]),
                ("02_Fused_4Gallery_MetaGate (No S1)", priors["y_meta_fused"]),
                ("03_S1_plus_Pure_4Gallery_Retrieval (0.50*S1+0.50*Ret4)", priors["y_s1_pure_ret"]),
                ("04_S1_plus_Simple_MetaGate (0.50*S1+0.50*SimpleMG4)", priors["y_s1_mg4"]),
                ("05_S1_S3_plus_Simple_MetaGate (0.35*S1+0.15*S3+0.50*SimpleMG4)", priors["y_s1_s3_mg4"]),
            ]:
                st_s, st_p = compute_srcc_plcc(prior_vec, gt)
                bl_0 = (1.0 - beta15) * pred_zs + beta15 * prior_vec
                b0_s, b0_p = compute_srcc_plcc(bl_0, gt)

                row_dict = {
                    "dataset": ds_name,
                    "gallery_space": space_name,
                    "method": m_label,
                    "standalone_prior_srcc": round(st_s, 4),
                    "standalone_prior_plcc": round(st_p, 4),
                    "step00_blend_srcc": round(b0_s, 4),
                    "step00_blend_plcc": round(b0_p, 4),
                }

                if tta_res is not None:
                    for s in (5, 10, 15):
                        pure_s = tta_res[s]["pure"]
                        beta_s = post_w * float(1.0 - np.exp(-s / 2.5)) * alpha_g
                        bl_s = (1.0 - beta_s) * pure_s + beta_s * prior_vec
                        ts, tp = compute_srcc_plcc(bl_s, gt)
                        row_dict[f"tta_step{s:02d}_srcc"] = round(ts, 4)
                        row_dict[f"tta_step{s:02d}_plcc"] = round(tp, 4)
                else:
                    for s in (5, 10, 15):
                        row_dict[f"tta_step{s:02d}_srcc"] = round(b0_s, 4)
                        row_dict[f"tta_step{s:02d}_plcc"] = round(b0_p, 4)

                ablation_rows.append(row_dict)

    # Also evaluate HPDv2 across BERT_768D_Only, AE50_50D_Only, and Dual_BERT_plus_AE50
    hpd_rows = []
    if os.path.exists(HPD_FEATURES_CACHE_PT):
        hpd_data = torch.load(HPD_FEATURES_CACHE_PT, map_location="cpu", weights_only=False)
        df_pairs = pd.read_csv(HPD_CSV)
        df_pairs.columns = df_pairs.columns.str.strip()
        img_names = hpd_data["df"]["image_name"].astype(str).tolist()
        prompts_all = hpd_data["df"]["prompt"].astype(str).tolist()

        def make_score_map(vals):
            return {(img_names[i], prompts_all[i]): float(vals[i]) for i in range(len(img_names))}

        pred_zs_h = hpd_data["pred_zs"].numpy()

        for space_name, gate_mode in space_modes:
            w_h = infer_simple_metagate_weights(meta_net, hpd_data, device, mode=gate_mode)
            priors_h = build_space_priors(hpd_data, w_h, space_name)
            y_r4_h = priors_h["y_ret_4"]

            r_t = evaluate_pairs(df_pairs, make_score_map(y_r4_h[:, 0]))
            r_a = evaluate_pairs(df_pairs, make_score_map(y_r4_h[:, 1]))
            r_n = evaluate_pairs(df_pairs, make_score_map(y_r4_h[:, 2]))
            r_d = evaluate_pairs(df_pairs, make_score_map(y_r4_h[:, 3]))
            r_u = evaluate_pairs(df_pairs, make_score_map(priors_h["y_unif_ret"]))
            r_m = evaluate_pairs(df_pairs, make_score_map(priors_h["y_meta_ret"]))
            r_s1 = evaluate_pairs(df_pairs, make_score_map(priors_h["y_s1_mg4"]))
            r_s13 = evaluate_pairs(df_pairs, make_score_map(priors_h["y_s1_s3_mg4"]))

            d_meta_h = 0.5 * ((w_h * hpd_data["disc_l4"]).sum(dim=-1) + (w_h * hpd_data["disc_l10"]).sum(dim=-1)).numpy()
            alpha_gh = np.clip((d_meta_h - 0.08) / 0.15, 0.0, 1.0)
            beta15_h = 0.15 * float(1.0 - np.exp(-15.0 / 2.5)) * alpha_gh
            r_bl_m = evaluate_pairs(df_pairs, make_score_map((1 - beta15_h) * pred_zs_h + beta15_h * priors_h["y_meta_fused"]))
            r_bl_s13 = evaluate_pairs(df_pairs, make_score_map((1 - beta15_h) * pred_zs_h + beta15_h * priors_h["y_s1_s3_mg4"]))

            hpd_rows.append({
                "gallery_space": space_name,
                "Tech_PairAcc": round(r_t["pair_acc"], 2),
                "Aes_PairAcc": round(r_a["pair_acc"], 2),
                "Nat_PairAcc": round(r_n["pair_acc"], 2),
                "Def_PairAcc": round(r_d["pair_acc"], 2),
                "MetaGate4_Ret_PairAcc": round(r_m["pair_acc"], 2),
                "MetaGate4_Ret_PromptSRCC": round(r_m["prompt_srcc"], 4),
                "S1_plus_MG4_Prior_PairAcc": round(r_s1["pair_acc"], 2),
                "S1_S3_plus_MG4_Prior_PairAcc": round(r_s13["pair_acc"], 2),
                "S1_S3_plus_MG4_Prior_PromptSRCC": round(r_s13["prompt_srcc"], 4),
                "Blend0_MG4_PairAcc": round(r_bl_m["pair_acc"], 2),
                "Blend0_S1_S3_MG4_PairAcc": round(r_bl_s13["pair_acc"], 2),
            })

    df_aspect = pd.DataFrame(aspect_rows)
    df_ablation = pd.DataFrame(ablation_rows)
    df_hpd = pd.DataFrame(hpd_rows)

    out_aspect_csv = os.path.join(OUT_DIR, "ablation_bert_vs_ae50_per_aspect.csv")
    out_ablation_csv = os.path.join(OUT_DIR, "ablation_bert_vs_ae50_tta_results.csv")
    out_hpd_csv = os.path.join(OUT_DIR, "ablation_bert_vs_ae50_hpd.csv")

    df_aspect.to_csv(out_aspect_csv, index=False)
    df_ablation.to_csv(out_ablation_csv, index=False)
    df_hpd.to_csv(out_hpd_csv, index=False)

    print("\n================ 1. PER-ASPECT PURE RETRIEVAL ABLATION (BERT-768D vs AE-50 vs DUAL) ================")
    print(df_aspect.to_string(index=False))

    print("\n================ 2. STANDALONE, 0-STEP & MULTI-STEP TTA ABLATION (BERT-768D vs AE-50 vs DUAL) ================")
    print(df_ablation.to_string(index=False))

    print("\n================ 3. HPDv2 GALLERY SPACE ABLATION (BERT-768D vs AE-50 vs DUAL) ================")
    print(df_hpd.to_string(index=False))

    print(f"\n✓ Saved: {out_aspect_csv}")
    print(f"✓ Saved: {out_ablation_csv}")
    print(f"✓ Saved: {out_hpd_csv}")


if __name__ == "__main__":
    main()
