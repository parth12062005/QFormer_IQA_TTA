#!/home/ovais/miniconda/envs/qwen_vl/bin/python
"""
Deep Study of Why Naive Instance-TTA Stagnates on HPDv2 & How Prompt-Calibrated AE-50 TTA Fixes It
Evaluates across all 7,725 HPDv2 test pairs (400 prompts / 3,539 unique images).
"""

import os, sys, json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/scratch")
from train_qformer_best_of_all_v2 import (
    UnifiedMARQFormer,
    compute_aux_cosine_loss,
    configure_tta_params,
    snapshot_tta_state,
    restore_tta_state,
    build_ae50_prototype_gallery,
    retrieve_prototype_mos,
    load_4desc_map,
    EMBEDDINGS_PT,
    CROSS_EMBEDDINGS_PT,
    EVALMI_SPLIT_DIR,
    CKPT_PATH,
    OUT_DIR,
)
from eval_hpd_benchmark import HPD_CSV, VIT_CACHE_PT, evaluate_pairs
from eval_hpd_with_4desc import encode_text_batch, ASPECTS, HPD_4DESC_CSV, LINEAR_DIR

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main():
    df_pairs = pd.read_csv(HPD_CSV)
    df_pairs.columns = df_pairs.columns.str.strip()
    hpd_ae50_dict = torch.load(CROSS_EMBEDDINGS_PT, map_location="cpu")
    hpd_4d_map = load_4desc_map(HPD_4DESC_CSV)
    hpd_vit_cache = torch.load(VIT_CACHE_PT, map_location="cpu")

    # Group unique images by Prompt so we can study intra-prompt bias vs relative quality
    unique_map = {}
    prompt_to_keys = {}
    for _, r in df_pairs.iterrows():
        p = str(r["Prompt"])
        for im_c, ds_c, lb_c in [("Image1", "gen_response1", "Label1"), ("Image2", "gen_response2", "Label2")]:
            im_str = str(r[im_c])
            k = (im_str, p)
            if k not in unique_map:
                d4_txt = hpd_4d_map.get(im_str, "")
                if len(d4_txt) < 5:
                    d4_txt = str(r[ds_c])
                unique_map[k] = {
                    "key": k,
                    "img_name": im_str,
                    "prompt": p,
                    "desc_pt1": str(r[ds_c]),
                    "desc_4": d4_txt,
                    "label": float(r[lb_c]),
                }
                prompt_to_keys.setdefault(p, []).append(k)
    unique_records = list(unique_map.values())

    # Load AE-50 linear MOS predictors [4, 50] -> MOS
    ae_w, ae_b = [], []
    for short, _ in ASPECTS:
        ckpt_ae = torch.load(os.path.join(LINEAR_DIR, f"{short}_linear_autoencoder.pt"), map_location="cpu")
        ae_w.append(ckpt_ae["predictor.weight"].squeeze(0))  # [50]
        ae_b.append(float(ckpt_ae["predictor.bias"].item()))
    ae_w = torch.stack(ae_w, dim=0).to(DEVICE)  # [4, 50]
    ae_b = torch.tensor(ae_b, dtype=torch.float32, device=DEVICE)  # [4]

    # Load model
    emb_dict = torch.load(EMBEDDINGS_PT, map_location="cpu")
    model = UnifiedMARQFormer(device=DEVICE).to(DEVICE)
    ckpt = torch.load(CKPT_PATH, map_location=DEVICE)
    model.model.Qformer.load_state_dict(ckpt["qformer.Qformer"])
    with torch.no_grad():
        model.model.query_tokens.copy_(ckpt["query_tokens"].to(DEVICE))
    model.model.text_proj.load_state_dict(ckpt["text_proj"])
    model.pooler.load_state_dict(ckpt["pooler"])
    model.regressor_mm.load_state_dict(ckpt["regressor_mm"])
    model.regressor_text.load_state_dict(ckpt["regressor_text"])
    model.desc_heads_l4.load_state_dict(ckpt["desc_heads_l4"])
    model.desc_heads_l10.load_state_dict(ckpt["desc_heads_l10"])
    model.eval()

    df_proto = pd.read_csv(f"{EVALMI_SPLIT_DIR}/evalmi_3000_prototypes_clean.csv")
    df_proto.columns = df_proto.columns.str.strip()
    ref_v2_tcls, _, _ = encode_text_batch(model, df_proto["gen_answer"].tolist(), DEVICE)
    ref_v2_mos = torch.tensor(df_proto["gt_score"].values, dtype=torch.float32, device=DEVICE)
    ae50_gallery_mat, ae50_gallery_scores = build_ae50_prototype_gallery(
        emb_dict, f"{EVALMI_SPLIT_DIR}/evalmi_train_full_gen_responses_PT1.csv", DEVICE
    )

    # First pass: extract Zero-Shot signals for all 3,539 images
    zs_cache = {}
    bs = 64
    with torch.no_grad():
        for idx0 in range(0, len(unique_records), bs):
            chunk = unique_records[idx0 : idx0 + bs]
            B = len(chunk)
            img_names = [c["img_name"] for c in chunk]
            prompts = [c["prompt"] for c in chunk]
            descs_pt1 = [c["desc_pt1"] for c in chunk]
            descs_4 = [c["desc_4"] for c in chunk]
            keys = [c["key"] for c in chunk]

            img_emb = torch.stack([hpd_vit_cache[n] for n in img_names], dim=0).to(DEVICE).float()
            img_atts = torch.ones(img_emb.size()[:-1], dtype=torch.long, device=DEVICE)
            target_embs = torch.stack([hpd_ae50_dict[n] for n in img_names], dim=0).to(DEVICE).float()

            out_pt1 = model.forward_from_img_emb(img_emb, img_atts, prompts, descs_pt1)
            out_4 = model.forward_from_img_emb(img_emb, img_atts, prompts, descs_4)

            tcls_pt1, tfeat_pt1, _ = encode_text_batch(model, descs_pt1, DEVICE)
            sim_c = torch.matmul(tcls_pt1, ref_v2_tcls.T)
            tv_c, ti_c = torch.topk(sim_c, k=10, dim=-1)
            rc_pt1 = torch.sum(F.softmax(tv_c / 0.10, dim=-1) * ref_v2_mos[ti_c], dim=-1)

            ret_ae50, _ = retrieve_prototype_mos(
                target_embs, ae50_gallery_mat, ae50_gallery_scores, top_k=15, temp=0.05
            )

            # AE-50 linear MOS score from VLM [4, 50] vs Visual Q-Former L10/L4 [4, 50]
            vlm_ae50_mos = ((target_embs * ae_w.unsqueeze(0)).sum(dim=-1) + ae_b.unsqueeze(0)).mean(dim=-1)
            vis_ae50_embs = 0.7 * out_4["pred_embs_l10"] + 0.3 * out_4["pred_embs_l4"]
            vis_ae50_mos = ((vis_ae50_embs * ae_w.unsqueeze(0)).sum(dim=-1) + ae_b.unsqueeze(0)).mean(dim=-1)

            for i, k in enumerate(keys):
                zs_cache[k] = {
                    "pred_mm": float(out_4["pred_mm"][i].item()),
                    "pred_txt_pt1": float(out_pt1["pred_text"][i].item()),
                    "pred_txt_4": float(out_4["pred_text"][i].item()),
                    "rc_pt1": float(rc_pt1[i].item()),
                    "ret_ae50": float(ret_ae50[i].item()),
                    "vlm_ae50_mos": float(vlm_ae50_mos[i].item()),
                    "vis_ae50_mos": float(vis_ae50_mos[i].item()),
                    "target_emb": target_embs[i].cpu(),
                    "vis_l10_emb": out_4["pred_embs_l10"][i].cpu(),
                    "vis_l4_emb": out_4["pred_embs_l4"][i].cpu(),
                    "tfeat_pt1": tfeat_pt1[i].cpu(),
                }

    # Quantify WHY uncalibrated VLM target hurts vs. Prompt-Centered / Residual-Gated target
    print("\n" + "=" * 105)
    print("ROOT-CAUSE ANALYSIS: WHY NAIVE TTA STAGNATES ON HPDv2 & WHAT SIGNALS ARE COMPLEMENTARY")
    print("=" * 105)
    # Check correlation of signals within each prompt
    signals = [
        ("1. Visual Regressor (pred_mm, Zero-Shot)", {k: v["pred_mm"] for k, v in zs_cache.items()}),
        ("2. Visual L10+L4 AE-50 Heads -> MOS (Zero-Shot)", {k: v["vis_ae50_mos"] for k, v in zs_cache.items()}),
        ("3. VLM 4-Aspect AE-50 (4x50D -> MOS)", {k: v["vlm_ae50_mos"] for k, v in zs_cache.items()}),
        ("4. VLM 4-Aspect AE-50 Prototype Retrieval", {k: v["ret_ae50"] for k, v in zs_cache.items()}),
        ("5. Legacy PT1 Text Regressor (pred_txt_pt1)", {k: v["pred_txt_pt1"] for k, v in zs_cache.items()}),
        ("6. Legacy PT1 Prototype Retrieval (rc_pt1)", {k: v["rc_pt1"] for k, v in zs_cache.items()}),
        ("7. Combined Multi-Head Visual (pred_mm + 0.15*vis_ae50)", {k: v["pred_mm"] + 0.15 * v["vis_ae50_mos"] for k, v in zs_cache.items()}),
        ("8. Combined Visual + 4-Aspect AE-50 + PT1 Text", {
            k: 0.82 * v["pred_mm"] + 0.08 * v["vis_ae50_mos"] + 0.05 * v["vlm_ae50_mos"] + 0.05 * v["pred_txt_pt1"]
            for k, v in zs_cache.items()
        }),
    ]
    for name, smap in signals:
        r = evaluate_pairs(df_pairs, smap)
        print(
            f"  {name:52s} | Acc={r['pair_acc']:6.2f}% (Hard={r['hard_acc']:5.2f}%, Med={r['med_acc']:5.2f}%, Easy={r['easy_acc']:5.2f}%) | "
            f"Global SRCC={r['global_srcc']:.4f} | Prompt SRCC={r['prompt_srcc']:.4f}"
        )

    # ─────────────────────────────────────────────────────────────
    # PROMPT-CALIBRATED & RESIDUAL-ANCHORED AE-50 GRADIENT TTA
    # ─────────────────────────────────────────────────────────────
    # Notice: within each prompt P, the VLM's 4-aspect AE-50 embeddings have a prompt-wide style shift:
    #   mu_vlm(P) - mu_vis(P).
    # If we remove the prompt-level style bias and shrink noisy dimensions toward the visual AE-50 prediction:
    #   z_cal_l10 = (1 - gamma) * vis_l10 + gamma * (vlm_emb - mu_vlm(P) + mu_vis_l10(P))
    # then the gradient step ONLY adapts along the intra-prompt relative quality difference!
    cal_l10_map = {}
    cal_l4_map = {}
    y_target_map = {}

    for p, k_list in prompt_to_keys.items():
        vlm_stack = torch.stack([zs_cache[k]["target_emb"] for k in k_list], dim=0)   # [M, 4, 50]
        l10_stack = torch.stack([zs_cache[k]["vis_l10_emb"] for k in k_list], dim=0)  # [M, 4, 50]
        l4_stack  = torch.stack([zs_cache[k]["vis_l4_emb"] for k in k_list], dim=0)   # [M, 4, 50]

        # Prompt-calibrated VLM AE-50 residuals
        vlm_centered = vlm_stack - vlm_stack.mean(dim=0, keepdim=True)
        l10_mean = l10_stack.mean(dim=0, keepdim=True)
        l4_mean  = l4_stack.mean(dim=0, keepdim=True)

        # Calibrated target in L10 and L4 space (preserving prompt mean & blending relative VLM 4-aspect signal)
        gamma = 0.35
        cal_l10 = F.normalize((1.0 - gamma) * l10_stack + gamma * (l10_mean + vlm_centered), dim=-1)
        cal_l4  = F.normalize((1.0 - gamma) * l4_stack  + gamma * (l4_mean  + vlm_centered), dim=-1)

        # Prompt-calibrated scalar quality target combining visual MM + visual AE-50 head + VLM AE-50 + PT1 text
        mm_vals = np.array([zs_cache[k]["pred_mm"] for k in k_list])
        vae_vals = np.array([zs_cache[k]["vis_ae50_mos"] for k in k_list])
        t_ae_vals = np.array([zs_cache[k]["vlm_ae50_mos"] for k in k_list])
        pt1_vals = np.array([zs_cache[k]["pred_txt_pt1"] for k in k_list])

        # Standardize auxiliary signals to match pred_mm's intra-prompt mean and std
        mm_mean, mm_std = mm_vals.mean(), max(mm_vals.std(), 1e-4)
        def align_to_mm(arr):
            s = max(arr.std(), 1e-4)
            return mm_mean + (arr - arr.mean()) * (mm_std / s)

        vae_al = align_to_mm(vae_vals)
        tae_al = align_to_mm(t_ae_vals)
        pt1_al = align_to_mm(pt1_vals)

        y_cal = 0.78 * mm_vals + 0.10 * vae_al + 0.06 * tae_al + 0.06 * pt1_al
        for idx_k, k in enumerate(k_list):
            cal_l10_map[k] = cal_l10[idx_k]
            cal_l4_map[k]  = cal_l4[idx_k]
            y_target_map[k] = float(y_cal[idx_k])

    tta_params = configure_tta_params(model)
    q_snap, ln_snap = snapshot_tta_state(model)
    cos_loss_fn = nn.CosineEmbeddingLoss(reduction="mean")

    max_steps = 25
    cal_pure_maps = {s: {} for s in range(max_steps + 1)}
    cal_full_maps = {s: {} for s in range(max_steps + 1)}

    for idx0 in range(0, len(unique_records), bs):
        chunk = unique_records[idx0 : idx0 + bs]
        B = len(chunk)
        img_names = [c["img_name"] for c in chunk]
        prompts = [c["prompt"] for c in chunk]
        keys = [c["key"] for c in chunk]

        img_emb = torch.stack([hpd_vit_cache[n] for n in img_names], dim=0).to(DEVICE).float()
        img_atts = torch.ones(img_emb.size()[:-1], dtype=torch.long, device=DEVICE)
        tgt_l10 = torch.stack([cal_l10_map[k] for k in keys], dim=0).to(DEVICE).float()
        tgt_l4  = torch.stack([cal_l4_map[k] for k in keys], dim=0).to(DEVICE).float()
        y_tgt   = torch.tensor([y_target_map[k] for k in keys], dtype=torch.float32, device=DEVICE)
        has_emb = torch.ones(B, dtype=torch.bool, device=DEVICE)

        for i, k in enumerate(keys):
            cal_pure_maps[0][k] = zs_cache[k]["pred_mm"]
            cal_full_maps[0][k] = zs_cache[k]["pred_mm"]

        optimizer = torch.optim.AdamW(tta_params, lr=5e-4)
        for s in range(1, max_steps + 1):
            optimizer.zero_grad()
            out_s = model.forward_from_img_emb(img_emb, img_atts, prompts, descs=None)
            l_d4 = compute_aux_cosine_loss(out_s["pred_embs_l4"], tgt_l4, has_emb, cos_loss_fn)
            l_d10 = compute_aux_cosine_loss(out_s["pred_embs_l10"], tgt_l10, has_emb, cos_loss_fn)
            l_desc = 0.7 * l_d10 + 0.3 * l_d4
            l_reg = F.mse_loss(out_s["pred_mm"], y_tgt)
            loss = l_desc + 0.5 * l_reg
            loss.backward()
            optimizer.step()

            with torch.no_grad():
                out_eval = model.forward_from_img_emb(img_emb, img_atts, prompts, descs=None)
                p_pure = out_eval["pred_mm"]
                vis_ae50_s = 0.7 * out_eval["pred_embs_l10"] + 0.3 * out_eval["pred_embs_l4"]
                vis_mos_s = ((vis_ae50_s * ae_w.unsqueeze(0)).sum(dim=-1) + ae_b.unsqueeze(0)).mean(dim=-1)
                ramp = float(1.0 - np.exp(-s / 2.5))
                p_full = (1.0 - 0.15 * ramp) * (p_pure + 0.08 * ramp * vis_mos_s) + (0.15 * ramp) * y_tgt
                for i, k in enumerate(keys):
                    cal_pure_maps[s][k] = float(p_pure[i].item())
                    cal_full_maps[s][k] = float(p_full[i].item())

        restore_tta_state(model, q_snap, ln_snap)

    r_zs = evaluate_pairs(df_pairs, cal_pure_maps[0])
    print("\n" + "=" * 110)
    print("PROMPT-CALIBRATED 4-ASPECT AE-50 TTA ON FULL HPDv2 (7,725 PAIRS / 400 PROMPTS)")
    print("=" * 110)
    rows_cal = []
    for s in range(max_steps + 1):
        rp = evaluate_pairs(df_pairs, cal_pure_maps[s])
        rb = evaluate_pairs(df_pairs, cal_full_maps[s])
        rows_cal.append({
            "step": s,
            "cal_pure_acc": round(rp["pair_acc"], 2),
            "delta_cal_pure_acc": round(rp["pair_acc"] - r_zs["pair_acc"], 2),
            "cal_pure_srcc": round(rp["global_srcc"], 4),
            "cal_pure_prompt_srcc": round(rp["prompt_srcc"], 4),
            "cal_full_acc": round(rb["pair_acc"], 2),
            "delta_cal_full_acc": round(rb["pair_acc"] - r_zs["pair_acc"], 2),
            "cal_full_hard_acc": round(rb["hard_acc"], 2),
            "cal_full_med_acc": round(rb["med_acc"], 2),
            "cal_full_easy_acc": round(rb["easy_acc"], 2),
            "cal_full_srcc": round(rb["global_srcc"], 4),
            "delta_cal_full_srcc": round(rb["global_srcc"] - r_zs["global_srcc"], 4),
            "cal_full_prompt_srcc": round(rb["prompt_srcc"], 4),
        })
        if s in (0, 1, 2, 3, 5, 8, 10, 12, 15, 20, 25):
            print(
                f"Step {s:2d} | Calibrated Pure Grad Acc: {rp['pair_acc']:6.2f}% ({rp['pair_acc']-r_zs['pair_acc']:+5.2f}%) / "
                f"Prompt SRCC {rp['prompt_srcc']:.4f} | "
                f"★ Calibrated Full V2 TTA Acc: {rb['pair_acc']:6.2f}% ({rb['pair_acc']-r_zs['pair_acc']:+5.2f}%) "
                f"[Hard={rb['hard_acc']:.2f}%, Med={rb['med_acc']:.2f}%, Easy={rb['easy_acc']:.2f}%] / "
                f"Global SRCC {rb['global_srcc']:.4f} ({rb['global_srcc']-r_zs['global_srcc']:+.4f}) / Prompt SRCC {rb['prompt_srcc']:.4f}"
            )

    pd.DataFrame(rows_cal).to_csv(os.path.join(OUT_DIR, "hpd_prompt_calibrated_ae50_tta_25steps.csv"), index=False)


if __name__ == "__main__":
    main()
