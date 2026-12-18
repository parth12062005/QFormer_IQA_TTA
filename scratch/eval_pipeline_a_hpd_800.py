#!/usr/bin/env python3
"""
Evaluates our Locked `Pipeline A` (`L10OnlyMeanPoolQFormer` + Clean `384D` Unshared `MetaNet` +
25-Step `Query_Only` Episodic TTA with `y_inloop = y_prior = 0.50 * S_holistic + 0.50 * y_MG4` and
Simple Constant Linear Mixing `beta = 0.15`) on:
  - `HPDv2 (800)` (`800` unique images grouped by prompt / `1,691` human preference pairs)
Computes both:
  1. Standard Global SRCC / PLCC across Steps 0, 1, 5, 10, 15, 20, 25 (Pure & Final TTA) -> appended to `pipeline_a_sequential_l10only_results.csv`
  2. Pairwise Preference Accuracy (`Overall`, `Hard`, `Med`, `Easy`, `Mean Prompt SRCC`) -> saved to `pipeline_a_hpd800_pairwise_results.csv`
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
    compute_srcc_plcc,
    EMBEDDINGS_PT,
    CROSS_EMBEDDINGS_PT,
    OUT_DIR,
)
from train_eval_4aspect_metagate import (
    compute_weighted_aux_cosine_loss,
)
from train_eval_metanet_full3k_ae50_softmax import (
    GALLERY_CACHE_PT,
    HPD_FEATURES_CACHE_PT,
    SEED,
    set_seed,
)
from eval_balanced_800_all_datasets import (
    prepare_hpd_800_split,
)
from eval_hpd_benchmark import (
    HPD_CSV,
    evaluate_pairs,
)
from ablation_clean_384d_unshared_metanet import CleanMetaNet
from run_pipeline_a_sequential_l10only_meanpool import (
    L10OnlyMeanPoolQFormer,
    pretokenize_split_batches,
    refresh_split_features_with_model,
    EVAL_STEPS,
    ALPHA_COS,
)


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

    # 1. Load Locked Pipeline A Checkpoints
    qf_seq_ckpt = os.path.join(OUT_DIR, "qformer_l10only_meanpool_seq.pth")
    meta_seq_ckpt = os.path.join(OUT_DIR, "metanet_l10only_meanpool_seq.pth")

    model = L10OnlyMeanPoolQFormer(device=device, tap_deep=10).to(device)
    model.load_state_dict(torch.load(qf_seq_ckpt, map_location=device, weights_only=False))
    model.eval()

    meta_net = CleanMetaNet(hidden_dim=128, dropout=0.15, temp=0.65, use_shared=False, use_cos_in_gate=False).to(device)
    meta_net.load_state_dict(torch.load(meta_seq_ckpt, map_location=device, weights_only=False))
    meta_net.eval()
    for p in meta_net.parameters():
        p.requires_grad_(False)

    # 2. Prepare HPDv2 (800) Split (800 Unique Images / 1,691 Preference Pairs)
    print(f"\n[Step 1] Preparing HPDv2 (800) Split from {HPD_FEATURES_CACHE_PT} ...")
    hpd_full = torch.load(HPD_FEATURES_CACHE_PT, map_location="cpu", weights_only=False)
    df_pairs_full = pd.read_csv(HPD_CSV)
    df_pairs_full.columns = df_pairs_full.columns.str.strip()
    hpd_800, df_pairs_800 = prepare_hpd_800_split(hpd_full, df_pairs_full, seed=SEED)
    print(f"  -> Prepared HPDv2 (800): {len(hpd_800['df'])} unique images | {len(df_pairs_800)} preference pairs")

    # 3. Pretokenize & Refresh Stage 1 Features with Locked Pipeline A Q-Former
    print("\n[Step 2] Pretokenizing & Refreshing Stage 1 Features for HPDv2 (800) ...")
    tok_batches = pretokenize_split_batches(model, hpd_800)
    refresh_split_features_with_model(
        model, hpd_800, tok_batches, merged_emb, galleries, device, mask_self=False
    )

    # 4. Run Locked 4-Loss Stage 2 `Query_Only` Episodic TTA
    print("\n=======================================================================================")
    print("=== PIPELINE A (STAGE 2): LOCKED 4-LOSS TTA ON HPDv2 (800) (1,691 PAIRS)            ===")
    print("=======================================================================================")
    max_step = max(EVAL_STEPS)
    for p in model.parameters():
        p.requires_grad_(False)
    model.model.query_tokens.requires_grad_(True)
    tta_params = [model.model.query_tokens]
    q_snap = model.model.query_tokens.detach().clone()

    gt_np = hpd_800["gt"].numpy()
    pred_zs_np = hpd_800["pred_zs"].numpy()
    zs_srcc, zs_plcc = compute_srcc_plcc(pred_zs_np, gt_np)
    s1_np = hpd_800["S1_pt_gen"].numpy()
    y_fused_4 = hpd_800["y_fused_ae50_full"]

    with torch.no_grad():
        w_dev, _, _, _, s_cos_0, y_cos_0 = meta_net(
            hpd_800["t_prompt"].to(device), hpd_800["v_qformer"].to(device)
        )
        w_cpu = w_dev.cpu()
        s_cos_np = s_cos_0.cpu().numpy()
        y_cos_np = y_cos_0.cpu().numpy()

    y_fus_pure = (w_cpu * y_fused_4).sum(dim=-1).numpy()
    y_mg4_np = (1.0 - ALPHA_COS) * y_fus_pure + ALPHA_COS * y_cos_np
    mg4_srcc, mg4_plcc = compute_srcc_plcc(y_mg4_np, gt_np)

    # Locked 01_LOO_NoZS In-Loop Prior: y_inloop = y_prior = 0.50 * S_holistic + 0.50 * y_MG4
    y_prior_np = 0.50 * s1_np + 0.50 * y_mg4_np
    pri_srcc, pri_plcc = compute_srcc_plcc(y_prior_np, gt_np)

    beta_const = 0.15
    y_st0 = (1.0 - beta_const) * pred_zs_np + beta_const * y_prior_np
    s0_srcc, s0_plcc = compute_srcc_plcc(y_st0, gt_np)

    pure_by_step = {s: [] for s in EVAL_STEPS}
    t_prompt_all = hpd_800["t_prompt"]
    y_inloop_t = torch.from_numpy(y_prior_np).float()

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

        optimizer = torch.optim.AdamW(tta_params, lr=1e-3)
        for s in range(1, max_step + 1):
            optimizer.zero_grad()
            out = model.forward_cached_batch(
                img_emb, input_ids, mm_mask, need_l10=True, need_itc=True
            )
            pred_mm = out["pred_mm"]
            mm_mean = out["mm_mean"]
            mm_proj = out["mm_proj"]
            pred_l10 = out["pred_embs_l10"]

            if (s - 1) in EVAL_STEPS:
                pure_by_step[s - 1].append(pred_mm.detach().cpu())

            loss_d10 = compute_weighted_aux_cosine_loss(pred_l10, tgt_embs, has_emb, w_b)
            mm_norm = F.normalize(mm_proj, dim=-1)
            loss_itc = (1.0 - (mm_norm * text_feat_fixed).sum(dim=-1)).mean()
            loss_pri = F.mse_loss(pred_mm, y_inloop.detach())
            v_qf_live = F.normalize(mm_mean, dim=-1)
            _, _, _, _, _, y_cos_live = meta_net(tp_b, v_qf_live)
            loss_cos = F.mse_loss(y_cos_live, y_inloop.detach())

            loss = 1.00 * loss_d10 + 0.20 * loss_itc + 0.40 * loss_pri + 0.15 * loss_cos
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            out_end = model.forward_cached_batch(
                img_emb, input_ids, mm_mask, need_l10=False, need_itc=False
            )
            pure_by_step[max_step].append(out_end["pred_mm"].cpu())

        with torch.no_grad():
            model.model.query_tokens.copy_(q_snap)

    # 5. Compute Global SRCC/PLCC and Pairwise Preference Accuracy across all 1,691 pairs
    img_names_h = hpd_800["df"]["image_name"].astype(str).tolist()
    prompts_h = hpd_800["df"]["prompt"].astype(str).tolist()
    make_score_map = lambda vals: {(img_names_h[i], prompts_h[i]): float(vals[i]) for i in range(len(img_names_h))}

    pair_rows = []
    for st_name, vec in [
        ("00_Visual_Zero_Shot (pred_zs)", pred_zs_np),
        ("01_Standalone_128D_Cosine (s_cos)", s_cos_np),
        ("02_Stage1_MG4 (y_MG4)", y_mg4_np),
        ("03_Static_Prior (0.50*S_holistic + 0.50*y_MG4)", y_prior_np),
        ("04_Step00_Blend (0.85*ZS + 0.15*Prior)", y_st0),
    ]:
        pm = evaluate_pairs(df_pairs_800, make_score_map(vec))
        pair_rows.append({
            "dataset": "HPDv2 (800 images, 1691 pairs)",
            "stage": st_name,
            "pair_acc_pct": round(pm["pair_acc"], 2),
            "hard_acc_pct": round(pm["hard_acc"], 2),
            "med_acc_pct": round(pm["med_acc"], 2),
            "easy_acc_pct": round(pm["easy_acc"], 2),
            "prompt_srcc": round(pm["prompt_srcc"], 4),
            "global_srcc": round(pm["global_srcc"], 4),
            "global_plcc": round(pm["global_plcc"], 4),
        })

    res = {
        "pipeline": "Pipeline_A_Sequential_L10Only_MeanPool",
        "dataset": "HPDv2 (800)",
        "zs_srcc": round(zs_srcc, 4),
        "zs_plcc": round(zs_plcc, 4),
        "mg4_srcc": round(mg4_srcc, 4),
        "mg4_plcc": round(mg4_plcc, 4),
        "prior_srcc": round(pri_srcc, 4),
        "prior_plcc": round(pri_plcc, 4),
        "step00_srcc": round(s0_srcc, 4),
        "step00_plcc": round(s0_plcc, 4),
    }

    best_pure_s, best_pure_p, best_pure_step = zs_srcc, zs_plcc, 0
    best_tta_s, best_tta_p, best_tta_step = s0_srcc, s0_plcc, 0

    for s in EVAL_STEPS:
        pure_s = torch.cat(pure_by_step[s]).numpy()
        ps_pure, pp_pure = compute_srcc_plcc(pure_s, gt_np)
        bl_s = (1.0 - beta_const) * pure_s + beta_const * y_prior_np
        ts, tp = compute_srcc_plcc(bl_s, gt_np)

        res[f"pure_step{s:02d}_srcc"] = round(ps_pure, 4)
        res[f"pure_step{s:02d}_plcc"] = round(pp_pure, 4)
        res[f"tta_step{s:02d}_srcc"] = round(ts, 4)
        res[f"tta_step{s:02d}_plcc"] = round(tp, 4)

        if ps_pure > best_pure_s:
            best_pure_s, best_pure_p, best_pure_step = ps_pure, pp_pure, s
        if ts > best_tta_s:
            best_tta_s, best_tta_p, best_tta_step = ts, tp, s

        pm_pure = evaluate_pairs(df_pairs_800, make_score_map(pure_s))
        pm_tta = evaluate_pairs(df_pairs_800, make_score_map(bl_s))
        pair_rows.append({
            "dataset": "HPDv2 (800 images, 1691 pairs)",
            "stage": f"Pure_QueryOnly_Step{s:02d}",
            "pair_acc_pct": round(pm_pure["pair_acc"], 2),
            "hard_acc_pct": round(pm_pure["hard_acc"], 2),
            "med_acc_pct": round(pm_pure["med_acc"], 2),
            "easy_acc_pct": round(pm_pure["easy_acc"], 2),
            "prompt_srcc": round(pm_pure["prompt_srcc"], 4),
            "global_srcc": round(pm_pure["global_srcc"], 4),
            "global_plcc": round(pm_pure["global_plcc"], 4),
        })
        pair_rows.append({
            "dataset": "HPDv2 (800 images, 1691 pairs)",
            "stage": f"Final_TTA_Step{s:02d}",
            "pair_acc_pct": round(pm_tta["pair_acc"], 2),
            "hard_acc_pct": round(pm_tta["hard_acc"], 2),
            "med_acc_pct": round(pm_tta["med_acc"], 2),
            "easy_acc_pct": round(pm_tta["easy_acc"], 2),
            "prompt_srcc": round(pm_tta["prompt_srcc"], 4),
            "global_srcc": round(pm_tta["global_srcc"], 4),
            "global_plcc": round(pm_tta["global_plcc"], 4),
        })

    res["best_pure_step"] = best_pure_step
    res["best_pure_srcc"] = round(best_pure_s, 4)
    res["best_pure_plcc"] = round(best_pure_p, 4)
    res["delta_pure_vs_zs"] = round(best_pure_s - zs_srcc, 4)

    res["best_tta_step"] = best_tta_step
    res["best_tta_srcc"] = round(best_tta_s, 4)
    res["best_tta_plcc"] = round(best_tta_p, 4)
    res["delta_tta_vs_zs"] = round(best_tta_s - zs_srcc, 4)

    print(
        f"  [HPDv2 (800)          ] ZS={res['zs_srcc']:.4f}/{res['zs_plcc']:.4f} | "
        f"MG4={res['mg4_srcc']:.4f}/{res['mg4_plcc']:.4f} | Pri={res['prior_srcc']:.4f}/{res['prior_plcc']:.4f} | "
        f"S00={res['step00_srcc']:.4f}/{res['step00_plcc']:.4f} | "
        f"Pure={res['best_pure_srcc']:.4f}/{res['best_pure_plcc']:.4f} (@S{res['best_pure_step']:02d}, d={res['delta_pure_vs_zs']:+.4f}) | "
        f"FinalTTA={res['best_tta_srcc']:.4f}/{res['best_tta_plcc']:.4f} (@S{res['best_tta_step']:02d}, d={res['delta_tta_vs_zs']:+.4f})"
    )

    df_pair = pd.DataFrame(pair_rows)
    print("\n================ PIPELINE A ON HPDv2 (800 IMAGES / 1,691 PAIRS) ================")
    print(df_pair.to_string(index=False))

    pair_csv = os.path.join(OUT_DIR, "pipeline_a_hpd800_pairwise_results.csv")
    df_pair.to_csv(pair_csv, index=False)

    out_csv = os.path.join(OUT_DIR, "pipeline_a_sequential_l10only_results.csv")
    df_new = pd.DataFrame([res])
    if os.path.exists(out_csv):
        df_old = pd.read_csv(out_csv)
        df_old = df_old[df_old["dataset"] != "HPDv2 (800)"].reset_index(drop=True)
        df_merged = pd.concat([df_old, df_new], ignore_index=True)
    else:
        df_merged = df_new
    df_merged.to_csv(out_csv, index=False)
    print(f"\n✓ Saved HPDv2 (800) results to {pair_csv} and updated {out_csv} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
