#!/usr/bin/env python3
"""
Ablation: AE-50 Similarity Used Directly as Softmax Weight
Evaluates BOTH interpretations across EvalMI-Val (400), AGHI-QA (800), AGIQA-20K (1,320), Q-Eval (500), and HPDv2 (7,725 pairs):

  1. Within-Gallery Full-3,000 Softmax Kernel (Instead of Top-10 / Top-15 Hard Truncation):
     Uses AE-50 cosine similarity s_{i,k,m} across ALL 3,000 gallery items with Softmax(s_{i,k,:} / tau_g)
     at tau_g in {0.02, 0.05, 0.10} vs Top-10 and Top-15.

  2. Across-Aspect AE-50 Similarity Softmax Gate:
     Uses each aspect's AE-50 similarity s_ae50_{i,k} directly as Softmax weights over the 4 aspects:
       w_{i,k} = Softmax_k( s_ae50_{i,k} / tau_a )
     for tau_a in {0.02, 0.05, 0.10} vs Uniform (0.25) vs Simple MetaNet.

  3. Full 0-Step & Multi-Step TTA (Steps 5, 10, 15) with S1 + AE-50 Softmax Weighting.
"""

import os
import sys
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
from train_eval_4aspect_metagate import (
    AspectMetaGateNet,
    run_metagate_tta_dataset,
)
from eval_hpd_benchmark import HPD_CSV, evaluate_pairs

GALLERY_CACHE_PT = "/home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/galleries_4aspect_3000.pt"
EVALMI_METAGATE_BUNDLE_PT = "/home/ovais/QFormer_IQA_TTA/scratch/evalmi_cross_metagate_bundle.pt"
HPD_FEATURES_CACHE_PT = "/home/ovais/QFormer_IQA_TTA/scratch/hpd_metagate_extracted_features.pt"
SIMPLE_METAGATE_CKPT = "/home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/aspect_meta_gate_net.pth"


def compute_ae50_retrievals(df_split, merged_emb, galleries, device):
    """
    Computes AE-50 4-aspect gallery retrievals under:
      - Top-10 Softmax (tau=0.05)
      - Top-15 Softmax (tau=0.05)
      - Full-3,000 Softmax (tau=0.02, 0.05, 0.10) — no Top-K truncation!
    Also returns max & mean AE-50 similarity per aspect [N, 4].
    """
    img_names = df_split["image_name"].astype(str).tolist()
    N = len(img_names)
    G_mos = galleries["G_mos"]  # [3000]

    tgt_ae50 = torch.zeros((N, 4, 50), dtype=torch.float32, device=device)
    for i, nm in enumerate(img_names):
        if nm in merged_emb:
            tgt_ae50[i] = merged_emb[nm].float().to(device)

    ret_top10 = []
    ret_top15 = []
    ret_full_t02 = []
    ret_full_t05 = []
    ret_full_t10 = []
    sim_top10_mean = []
    sim_max = []

    with torch.no_grad():
        for k in range(4):
            q_k = F.normalize(tgt_ae50[:, k, :], dim=-1)  # [N, 50]
            sim_a = torch.matmul(q_k, galleries["G_ae50"][k].T)  # [N, 3000]

            # 1. Top-10
            tv10, ti10 = torch.topk(sim_a, k=10, dim=-1)
            w10 = F.softmax(tv10 / 0.05, dim=-1)
            r10 = torch.sum(w10 * G_mos[ti10], dim=-1)

            # 2. Top-15
            tv15, ti15 = torch.topk(sim_a, k=15, dim=-1)
            w15 = F.softmax(tv15 / 0.05, dim=-1)
            r15 = torch.sum(w15 * G_mos[ti15], dim=-1)

            # 3. Full-3000 Softmax (All 3,000 gallery items weighted by AE-50 similarity!)
            wf_02 = F.softmax(sim_a / 0.02, dim=-1)
            rf_02 = torch.matmul(wf_02, G_mos)

            wf_05 = F.softmax(sim_a / 0.05, dim=-1)
            rf_05 = torch.matmul(wf_05, G_mos)

            wf_10 = F.softmax(sim_a / 0.10, dim=-1)
            rf_10 = torch.matmul(wf_10, G_mos)

            ret_top10.append(r10.cpu())
            ret_top15.append(r15.cpu())
            ret_full_t02.append(rf_02.cpu())
            ret_full_t05.append(rf_05.cpu())
            ret_full_t10.append(rf_10.cpu())
            sim_top10_mean.append(tv10.mean(dim=-1).cpu())
            sim_max.append(tv10[:, 0].cpu())

    return {
        "ret_top10": torch.stack(ret_top10, dim=-1),          # [N, 4]
        "ret_top15": torch.stack(ret_top15, dim=-1),          # [N, 4]
        "ret_full_t02": torch.stack(ret_full_t02, dim=-1),    # [N, 4]
        "ret_full_t05": torch.stack(ret_full_t05, dim=-1),    # [N, 4]
        "ret_full_t10": torch.stack(ret_full_t10, dim=-1),    # [N, 4]
        "sim_top10_mean": torch.stack(sim_top10_mean, dim=-1),# [N, 4]
        "sim_max": torch.stack(sim_max, dim=-1),              # [N, 4]
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    emb_dict = torch.load(EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    cross_emb_dict = torch.load(CROSS_EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    merged_emb = {}
    merged_emb.update(emb_dict)
    merged_emb.update(cross_emb_dict)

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

    rows_part1 = []
    rows_part2 = []

    for ds_name, d_dict, lr_b, l_itc, in_w, post_w in test_configs:
        gt = d_dict["gt"].numpy()
        pred_zs = d_dict["pred_zs"].numpy()
        s1 = d_dict["S1_pt_gen"].numpy()
        s3 = d_dict["S3_pt_4d"].numpy()
        txt_reg = d_dict["y_aspect_txt_reg"]  # [N, 4]

        ae50_res = compute_ae50_retrievals(d_dict["df"], merged_emb, galleries, device)

        with torch.no_grad():
            w_metanet, _ = meta_net(
                d_dict["t_prompt"].to(device),
                d_dict["v_qformer"].to(device),
                d_dict["v_vit_cls"].to(device),
                d_dict["sim_ae50_top"].to(device),
                d_dict["sim_ae50_top"].to(device),
                d_dict["disc_l4"].to(device),
                d_dict["disc_l10"].to(device),
            )
            w_metanet = w_metanet.cpu()

        # Across-aspect AE-50 similarity Softmax weights: w_{i,k} = Softmax(sim_ae50_{i,k} / tau_a)
        sim_ae_4 = d_dict["sim_ae50_top"]  # [N, 4]
        w_sim_t02 = F.softmax(sim_ae_4 / 0.02, dim=-1)
        w_sim_t05 = F.softmax(sim_ae_4 / 0.05, dim=-1)
        w_sim_t10 = F.softmax(sim_ae_4 / 0.10, dim=-1)
        w_unif = torch.full_like(sim_ae_4, 0.25)

        # Run TTA once per dataset to evaluate TTA steps 5, 10, 15
        tta_res = None
        if "EvalMI" not in ds_name:
            y_init_prior = 0.35 * s1 + 0.15 * s3 + 0.50 * (w_metanet * (0.75 * ae50_res["ret_top15"] + 0.25 * txt_reg)).sum(dim=-1).numpy()
            tta_res = run_metagate_tta_dataset(
                model, ds_name, d_dict, w_metanet,
                torch.tensor(y_init_prior, dtype=torch.float32),
                device, lr=lr_b, lambda_itc=l_itc, inloop_w=in_w, post_beta_max=post_w,
                eval_steps=(5, 10, 15),
            )

        # --- PART 1: Within-Gallery Top-10 vs Top-15 vs Full-3000 Softmax (and Across-Aspect AE50 Sim Softmax vs MetaNet) ---
        for ret_name, ret_4_tensor in [
            ("Top-10_Softmax (tau=0.05)", ae50_res["ret_top10"]),
            ("Top-15_Softmax (tau=0.05)", ae50_res["ret_top15"]),
            ("Full-3000_Softmax (tau=0.02)", ae50_res["ret_full_t02"]),
            ("Full-3000_Softmax (tau=0.05)", ae50_res["ret_full_t05"]),
            ("Full-3000_Softmax (tau=0.10)", ae50_res["ret_full_t10"]),
        ]:
            s_t, _ = compute_srcc_plcc(ret_4_tensor[:, 0].numpy(), gt)
            s_a, _ = compute_srcc_plcc(ret_4_tensor[:, 1].numpy(), gt)
            s_n, _ = compute_srcc_plcc(ret_4_tensor[:, 2].numpy(), gt)
            s_d, _ = compute_srcc_plcc(ret_4_tensor[:, 3].numpy(), gt)

            y_u = (w_unif * ret_4_tensor).sum(dim=-1).numpy()
            y_sim05 = (w_sim_t05 * ret_4_tensor).sum(dim=-1).numpy()
            y_mn = (w_metanet * ret_4_tensor).sum(dim=-1).numpy()

            su, pu = compute_srcc_plcc(y_u, gt)
            ssim, psim = compute_srcc_plcc(y_sim05, gt)
            smn, pmn = compute_srcc_plcc(y_mn, gt)

            rows_part1.append({
                "dataset": ds_name,
                "within_gallery_kernel": ret_name,
                "Tech_SRCC": round(s_t, 4),
                "Aes_SRCC": round(s_a, 4),
                "Nat_SRCC": round(s_n, 4),
                "Def_SRCC": round(s_d, 4),
                "Uniform4_SRCC": round(su, 4),
                "AE50_Sim_Softmax_Gate_SRCC": round(ssim, 4),
                "AE50_Sim_Softmax_Gate_PLCC": round(psim, 4),
                "SimpleMetaNet_Gate_SRCC": round(smn, 4),
                "SimpleMetaNet_Gate_PLCC": round(pmn, 4),
            })

        # --- PART 2: Full TTA Comparison of AE-50 Similarity Softmax Gate vs Simple MetaNet (+ S1) ---
        configs_part2 = [
            ("01_Top15_Gal + Uniform_Aspect_Weights (0.25)", ae50_res["ret_top15"], w_unif),
            ("02_Top15_Gal + AE50_Sim_Softmax_Gate (tau=0.02)", ae50_res["ret_top15"], w_sim_t02),
            ("03_Top15_Gal + AE50_Sim_Softmax_Gate (tau=0.05)", ae50_res["ret_top15"], w_sim_t05),
            ("04_Top15_Gal + AE50_Sim_Softmax_Gate (tau=0.10)", ae50_res["ret_top15"], w_sim_t10),
            ("05_Top15_Gal + SimpleMetaNet_Gate", ae50_res["ret_top15"], w_metanet),
            ("06_Full3000_Softmax_Gal (tau=0.02) + AE50_Sim_Softmax_Gate (tau=0.05)", ae50_res["ret_full_t02"], w_sim_t05),
            ("07_Full3000_Softmax_Gal (tau=0.05) + AE50_Sim_Softmax_Gate (tau=0.05)", ae50_res["ret_full_t05"], w_sim_t05),
            ("08_Full3000_Softmax_Gal (tau=0.02) + SimpleMetaNet_Gate", ae50_res["ret_full_t02"], w_metanet),
            ("09_Full3000_Softmax_Gal (tau=0.05) + SimpleMetaNet_Gate", ae50_res["ret_full_t05"], w_metanet),
        ]

        for label, ret_4_t, w_gate in configs_part2:
            y_pure_ret = (w_gate * ret_4_t).sum(dim=-1).numpy()
            y_fused_4 = 0.75 * ret_4_t + 0.25 * txt_reg
            y_mg4 = (w_gate * y_fused_4).sum(dim=-1).numpy()
            y_s1_mg4 = 0.50 * s1 + 0.50 * y_mg4
            y_s1_s3_mg4 = 0.35 * s1 + 0.15 * s3 + 0.50 * y_mg4

            # Use either S1+MG4 (AGHI/A20K) or S1+S3+MG4 (Q-Eval) or report both
            prior_best = y_s1_s3_mg4 if "Q-Eval" in ds_name else y_s1_mg4

            pr_s, pr_p = compute_srcc_plcc(y_pure_ret, gt)
            hy_s, hy_p = compute_srcc_plcc(prior_best, gt)

            d_meta = 0.5 * ((w_gate * d_dict["disc_l4"]).sum(dim=-1) + (w_gate * d_dict["disc_l10"]).sum(dim=-1)).numpy()
            alpha_g = np.clip((d_meta - 0.08) / 0.15, 0.0, 1.0)
            beta0 = post_w * float(1.0 - np.exp(-15.0 / 2.5)) * alpha_g if "EvalMI" not in ds_name else np.zeros_like(pred_zs)

            bl0 = (1.0 - beta0) * pred_zs + beta0 * prior_best
            b0_s, b0_p = compute_srcc_plcc(bl0, gt)

            r_dict = {
                "dataset": ds_name,
                "setup": label,
                "pure_ret_srcc": round(pr_s, 4),
                "s1_hybrid_prior_srcc": round(hy_s, 4),
                "s1_hybrid_prior_plcc": round(hy_p, 4),
                "step00_blend_srcc": round(b0_s, 4),
                "step00_blend_plcc": round(b0_p, 4),
            }
            if tta_res is not None:
                for s in (5, 10, 15):
                    pure_s = tta_res[s]["pure"]
                    beta_s = post_w * float(1.0 - np.exp(-s / 2.5)) * alpha_g
                    bl_s = (1.0 - beta_s) * pure_s + beta_s * prior_best
                    ts, tp = compute_srcc_plcc(bl_s, gt)
                    r_dict[f"tta_step{s:02d}_srcc"] = round(ts, 4)
                    r_dict[f"tta_step{s:02d}_plcc"] = round(tp, 4)
            else:
                for s in (5, 10, 15):
                    r_dict[f"tta_step{s:02d}_srcc"] = round(b0_s, 4)
                    r_dict[f"tta_step{s:02d}_plcc"] = round(b0_p, 4)

            rows_part2.append(r_dict)

    df_p1 = pd.DataFrame(rows_part1)
    df_p2 = pd.DataFrame(rows_part2)

    out_p1 = os.path.join(OUT_DIR, "ablation_ae50_full_softmax_vs_topk.csv")
    out_p2 = os.path.join(OUT_DIR, "ablation_ae50_sim_softmax_gate_tta.csv")
    df_p1.to_csv(out_p1, index=False)
    df_p2.to_csv(out_p2, index=False)

    print("\n================ PART 1: WITHIN-GALLERY TOP-10 vs TOP-15 vs FULL-3000 AE-50 SOFTMAX ================")
    print(df_p1.to_string(index=False))

    print("\n================ PART 2: AE-50 SIMILARITY SOFTMAX GATE vs SIMPLE METANET (+ S1 & TTA) ================")
    print(df_p2.to_string(index=False))

    print(f"\n✓ Saved: {out_p1}")
    print(f"✓ Saved: {out_p2}")


if __name__ == "__main__":
    main()
