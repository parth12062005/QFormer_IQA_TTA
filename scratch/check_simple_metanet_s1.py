#!/usr/bin/env python3
"""
Fast & Exact Re-Check of Simple `AspectMetaGateNet` + `S1` (Without `S2`):
  - Loads already-trained `/home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/aspect_meta_gate_net.pth`
  - Loads cached feature bundles:
      * `/home/ovais/QFormer_IQA_TTA/scratch/evalmi_cross_metagate_bundle.pt`
      * `/home/ovais/QFormer_IQA_TTA/scratch/hpd_metagate_extracted_features.pt`
  - Evaluates across EvalMI-Val (400), AGHI-QA (800), AGIQA-20K (1320), Q-Eval (500), and HPDv2 (7,725 pairs):
      * 00_Visual_Zero_Shot (pred_zs)
      * 01_S1_Pretrained_Concat_TextHead
      * 06_Simple_MetaGate_4Gallery_Retrieval (No S1/S2/S3)
      * 08_Simple_MetaGate_4Gallery_Fused (No S1/S2/S3)
      * 09A_Simple_MetaGate_plus_S1 (0.50*S1 + 0.50*SimpleMG4)
      * 09B_Simple_MetaGate_plus_S1_S3 (0.35*S1 + 0.15*S3 + 0.50*SimpleMG4)
      * 10A/10C/10D Multi-Step TTA (Steps 5, 10, 15)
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


def infer_simple_metagate_weights(meta_net, d_dict, device):
    with torch.no_grad():
        w_aspect, _ = meta_net(
            d_dict["t_prompt"].to(device),
            d_dict["v_qformer"].to(device),
            d_dict["v_vit_cls"].to(device),
            d_dict["sim_bert_top"].to(device),
            d_dict["sim_ae50_top"].to(device),
            d_dict["disc_l4"].to(device),
            d_dict["disc_l10"].to(device),
        )
    return w_aspect.cpu()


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
    print(f"Loaded Simple AspectMetaGateNet from {SIMPLE_METAGATE_CKPT}")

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

    all_rows = []
    weight_rows = []

    for ds_name, d_dict, lr_b, l_itc, in_w, post_w in test_configs:
        gt = d_dict["gt"].numpy()
        pred_zs = d_dict["pred_zs"].numpy()
        zs_srcc, zs_plcc = compute_srcc_plcc(pred_zs, gt)

        w_aspect_cpu = infer_simple_metagate_weights(meta_net, d_dict, device)
        w_np = w_aspect_cpu.numpy()

        y_ret_both = 0.55 * d_dict["y_aspect_ret_ae50"] + 0.45 * d_dict["y_aspect_ret_bert"]
        y_asp_fused = d_dict["y_aspect_fused"]

        y_unif_ret = y_ret_both.mean(dim=-1).numpy()
        y_meta_ret = (w_aspect_cpu * y_ret_both).sum(dim=-1).numpy()

        y_unif_fused = y_asp_fused.mean(dim=-1).numpy()
        y_meta_fused = (w_aspect_cpu * y_asp_fused).sum(dim=-1).numpy()

        s1 = d_dict["S1_pt_gen"].numpy()
        s3 = d_dict["S3_pt_4d"].numpy()
        y_s1_plus_mg4 = 0.50 * s1 + 0.50 * y_meta_fused
        y_s1_s3_plus_mg4 = 0.35 * s1 + 0.15 * s3 + 0.50 * y_meta_fused

        # Discrepancy gate
        d_meta = 0.5 * ((w_aspect_cpu * d_dict["disc_l4"]).sum(dim=-1) + (w_aspect_cpu * d_dict["disc_l10"]).sum(dim=-1)).numpy()
        alpha_g = np.clip((d_meta - 0.08) / 0.15, 0.0, 1.0)
        ramp15 = float(1.0 - np.exp(-15.0 / 2.5))
        beta15 = post_w * ramp15 * alpha_g

        variants_0step = [
            ("00_Visual_Zero_Shot (pred_zs)", pred_zs, pred_zs),
            ("01_S1_Pretrained_Concat_TextHead", s1, (1 - beta15) * pred_zs + beta15 * s1),
            ("05_Uniform_4Gallery_Retrieval (0.25 each)", y_unif_ret, (1 - beta15) * pred_zs + beta15 * y_unif_ret),
            ("06_Simple_MetaGate_4Gallery_Retrieval", y_meta_ret, (1 - beta15) * pred_zs + beta15 * y_meta_ret),
            ("07_Uniform_4Gallery_Fused (0.25 each)", y_unif_fused, (1 - beta15) * pred_zs + beta15 * y_unif_fused),
            ("08_Simple_MetaGate_4Gallery_Fused (No S1/S2/S3)", y_meta_fused, (1 - beta15) * pred_zs + beta15 * y_meta_fused),
            ("09A_S1_plus_Simple_MetaGate (0.50*S1+0.50*SimpleMG4)", y_s1_plus_mg4, (1 - beta15) * pred_zs + beta15 * y_s1_plus_mg4),
            ("09B_S1_S3_plus_Simple_MetaGate (0.35*S1+0.15*S3+0.50*SimpleMG4)", y_s1_s3_plus_mg4, (1 - beta15) * pred_zs + beta15 * y_s1_s3_plus_mg4),
        ]

        for v_name, st_vec, bl_vec in variants_0step:
            st_s, st_p = compute_srcc_plcc(st_vec, gt)
            bl_s, bl_p = compute_srcc_plcc(bl_vec, gt)
            all_rows.append({
                "dataset": ds_name,
                "method": v_name,
                "standalone_srcc": round(st_s, 4),
                "standalone_plcc": round(st_p, 4),
                "blend_or_tta_srcc": round(bl_s, 4),
                "blend_or_tta_plcc": round(bl_p, 4),
                "delta_srcc": round(bl_s - zs_srcc, 4),
                "rel_gain_srcc_pct": round(100.0 * (bl_s - zs_srcc) / zs_srcc, 2),
            })

        if "EvalMI" not in ds_name:
            tta_res = run_metagate_tta_dataset(
                model, ds_name, d_dict, w_aspect_cpu,
                torch.tensor(y_s1_s3_plus_mg4, dtype=torch.float32),
                device, lr=lr_b, lambda_itc=l_itc, inloop_w=in_w, post_beta_max=post_w,
                eval_steps=(5, 10, 15),
            )
            for s in (5, 10, 15):
                pure_pred_s = tta_res[s]["pure"]
                ramp_s = float(1.0 - np.exp(-s / 2.5))
                beta_s = post_w * ramp_s * alpha_g

                for tta_prefix, prior_vec in [
                    ("10A_Simple_MetaGate_Pure4Gallery_TTA (SimpleMG4 Only)", y_meta_fused),
                    ("10C_S1_plus_Simple_MetaGate_TTA (0.50*S1+0.50*SimpleMG4)", y_s1_plus_mg4),
                    ("10D_S1_S3_plus_Simple_MetaGate_TTA (0.35*S1+0.15*S3+0.50*SimpleMG4)", y_s1_s3_plus_mg4),
                ]:
                    blend_s = (1.0 - beta_s) * pure_pred_s + beta_s * prior_vec
                    pu_s, pu_p = compute_srcc_plcc(pure_pred_s, gt)
                    me_s, me_p = compute_srcc_plcc(blend_s, gt)
                    all_rows.append({
                        "dataset": ds_name,
                        "method": f"{tta_prefix}_Step{s:02d}",
                        "standalone_srcc": round(pu_s, 4),
                        "standalone_plcc": round(pu_p, 4),
                        "blend_or_tta_srcc": round(me_s, 4),
                        "blend_or_tta_plcc": round(me_p, 4),
                        "delta_srcc": round(me_s - zs_srcc, 4),
                        "rel_gain_srcc_pct": round(100.0 * (me_s - zs_srcc) / zs_srcc, 2),
                    })

        win_idx = np.argmax(w_np, axis=1)
        w_mean = w_np.mean(axis=0)
        weight_rows.append({
            "dataset": ds_name,
            "w_Tech_mean": round(float(w_mean[0]), 4),
            "w_Aes_mean": round(float(w_mean[1]), 4),
            "w_Nat_mean": round(float(w_mean[2]), 4),
            "w_Def_mean": round(float(w_mean[3]), 4),
            "top1_Tech_pct": round(float((win_idx == 0).mean() * 100), 1),
            "top1_Aes_pct": round(float((win_idx == 1).mean() * 100), 1),
            "top1_Nat_pct": round(float((win_idx == 2).mean() * 100), 1),
            "top1_Def_pct": round(float((win_idx == 3).mean() * 100), 1),
        })

    if os.path.exists(HPD_FEATURES_CACHE_PT):
        hpd_data = torch.load(HPD_FEATURES_CACHE_PT, map_location="cpu", weights_only=False)
        df_pairs = pd.read_csv(HPD_CSV)
        df_pairs.columns = df_pairs.columns.str.strip()

        w_hpd = infer_simple_metagate_weights(meta_net, hpd_data, device)
        w_hpd_np = w_hpd.numpy()
        win_hpd = np.argmax(w_hpd_np, axis=1)
        wm_hpd = w_hpd_np.mean(axis=0)
        weight_rows.append({
            "dataset": "HPDv2 (3539)",
            "w_Tech_mean": round(float(wm_hpd[0]), 4),
            "w_Aes_mean": round(float(wm_hpd[1]), 4),
            "w_Nat_mean": round(float(wm_hpd[2]), 4),
            "w_Def_mean": round(float(wm_hpd[3]), 4),
            "top1_Tech_pct": round(float((win_hpd == 0).mean() * 100), 1),
            "top1_Aes_pct": round(float((win_hpd == 1).mean() * 100), 1),
            "top1_Nat_pct": round(float((win_hpd == 2).mean() * 100), 1),
            "top1_Def_pct": round(float((win_hpd == 3).mean() * 100), 1),
        })

        img_names = hpd_data["df"]["image_name"].astype(str).tolist()
        prompts_all = hpd_data["df"]["prompt"].astype(str).tolist()

        def make_score_map(vals):
            return {(img_names[i], prompts_all[i]): float(vals[i]) for i in range(len(img_names))}

        y_ret_both_h = 0.55 * hpd_data["y_aspect_ret_ae50"] + 0.45 * hpd_data["y_aspect_ret_bert"]
        y_asp_fused_h = hpd_data["y_aspect_fused"]

        y_unif_ret_h = y_ret_both_h.mean(dim=-1).numpy()
        y_meta_ret_h = (w_hpd * y_ret_both_h).sum(dim=-1).numpy()
        y_unif_fused_h = y_asp_fused_h.mean(dim=-1).numpy()
        y_meta_fused_h = (w_hpd * y_asp_fused_h).sum(dim=-1).numpy()

        s1_h = hpd_data["S1_pt_gen"].numpy()
        s3_h = hpd_data["S3_pt_4d"].numpy()
        y_s1_plus_mg4_h = 0.50 * s1_h + 0.50 * y_meta_fused_h
        y_s1_s3_plus_mg4_h = 0.35 * s1_h + 0.15 * s3_h + 0.50 * y_meta_fused_h

        d_meta_h = 0.5 * ((w_hpd * hpd_data["disc_l4"]).sum(dim=-1) + (w_hpd * hpd_data["disc_l10"]).sum(dim=-1)).numpy()
        alpha_gh = np.clip((d_meta_h - 0.08) / 0.15, 0.0, 1.0)
        beta15_h = 0.15 * float(1.0 - np.exp(-15.0 / 2.5)) * alpha_gh
        pred_zs_h = hpd_data["pred_zs"].numpy()

        print("\n================ HPDv2 SIMPLE METANET + S1 COMPARISON (STANDALONE & 0-STEP BLEND) ================")
        for name_h, vec_h, blend_h in [
            ("00_Visual_Zero_Shot (pred_zs)", pred_zs_h, pred_zs_h),
            ("01_S1_Pretrained_Concat_TextHead", s1_h, (1 - beta15_h) * pred_zs_h + beta15_h * s1_h),
            ("05_Uniform_4Gallery_Retrieval (0.25 each)", y_unif_ret_h, (1 - beta15_h) * pred_zs_h + beta15_h * y_unif_ret_h),
            ("06_Simple_MetaGate_4Gallery_Retrieval", y_meta_ret_h, (1 - beta15_h) * pred_zs_h + beta15_h * y_meta_ret_h),
            ("07_Uniform_4Gallery_Fused (0.25 each)", y_unif_fused_h, (1 - beta15_h) * pred_zs_h + beta15_h * y_unif_fused_h),
            ("08_Simple_MetaGate_4Gallery_Fused (No S1/S2/S3)", y_meta_fused_h, (1 - beta15_h) * pred_zs_h + beta15_h * y_meta_fused_h),
            ("09A_S1_plus_Simple_MetaGate (0.50*S1+0.50*SimpleMG4)", y_s1_plus_mg4_h, (1 - beta15_h) * pred_zs_h + beta15_h * y_s1_plus_mg4_h),
            ("09B_S1_S3_plus_Simple_MetaGate (0.35*S1+0.15*S3+0.50*SimpleMG4)", y_s1_s3_plus_mg4_h, (1 - beta15_h) * pred_zs_h + beta15_h * y_s1_s3_plus_mg4_h),
        ]:
            rh = evaluate_pairs(df_pairs, make_score_map(vec_h))
            rb = evaluate_pairs(df_pairs, make_score_map(blend_h))
            print(
                f"  {name_h:62s} | Standalone: [PairAcc {rh['pair_acc']:5.2f}%, PromptSRCC {rh['prompt_srcc']:.4f}] | "
                f"0-Step Blend: [PairAcc {rb['pair_acc']:5.2f}%, Hard {rb['hard_acc']:5.2f}%, PromptSRCC {rb['prompt_srcc']:.4f}]"
            )

    df_res = pd.DataFrame(all_rows)
    out_csv = os.path.join(OUT_DIR, "simple_metanet_plus_s1_results.csv")
    df_res.to_csv(out_csv, index=False)

    df_w = pd.DataFrame(weight_rows)
    print("\n================ SIMPLE METANET + S1 RESULTS ================")
    print(df_res.to_string(index=False))

    print("\n================ SIMPLE METANET WEIGHTS & TOP-1 ROUTING % ================")
    print(df_w.to_string(index=False))
    print(f"\n✓ Saved CSV: {out_csv}")


if __name__ == "__main__":
    main()
