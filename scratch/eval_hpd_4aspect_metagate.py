#!/usr/bin/env python3
"""
Evaluate Prompt + Image CLS Meta-Gated 4-Aspect 3,000-Gallery Retrieval & TTA on HPDv2:
  - 3,539 unique images
  - 7,725 human preference pairs
  - 400 unique text prompts
Evaluates:
  1. Visual Zero-Shot baseline (pred_zs)
  2. Individual 3,000-Sample Aspect Galleries (Tech, Aes, Nat, Def) standalone & 0-step blend
  3. Uniform 4-Gallery Average (0.25 each) vs. AspectMetaGateNet Dynamic Gating
  4. MetaGate Fused Prior & No-S2 Hybrid Prior
  5. Multi-Step TTA (T = 1 to 20 steps) with Aspect-Weighted Cosine Loss & MetaGate Prior
  6. Margin-Gated Preference Decisions
  7. Learned Aspect Weights Breakdown by Prompt Category on HPDv2
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/scratch")
from train_qformer_best_of_all_v2 import (
    UnifiedMARQFormer,
    PairwiseRankingLoss,
    compute_srcc_plcc,
    compute_aux_cosine_loss,
    configure_tta_params,
    snapshot_tta_state,
    restore_tta_state,
    collate_fn,
    HybridDataset,
    EVA_CLIP_DIM,
    EVALMI_SPLIT_DIR,
    EVALMI_IMG_ROOT,
    SPLIT_BASE,
    DATASET_BASE,
    EMBEDDINGS_PT,
    CROSS_EMBEDDINGS_PT,
    CKPT_PATH,
    OUT_DIR,
)
from train_eval_4aspect_metagate import (
    AspectMetaGateNet,
    build_4aspect_3000_galleries,
    encode_text_batch,
    extract_all_metagate_features,
    load_per_aspect_desc_df,
    compute_weighted_aux_cosine_loss,
    run_metagate_tta_dataset,
    ASPECT_COLS,
    ASPECT_ANCHOR_TEXTS,
    GALLERY_SIZE,
    EVALMI_4DESC_CSV,
)
from eval_hpd_benchmark import HPD_CSV, VIT_CACHE_PT, evaluate_pairs

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
HPD_4DESC_CSV = "/home/ovais/QFormer_IQA_TTA/checkpoints/cross_dataset_4desc/HPDv2_4desc.csv"
METAGATE_CKPT_PATH = "/home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/aspect_meta_gate_net.pth"
GALLERY_CACHE_PT = "/home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/galleries_4aspect_3000.pt"
HPD_FEATURES_CACHE_PT = "/home/ovais/QFormer_IQA_TTA/scratch/hpd_metagate_extracted_features.pt"
SEED = 42


def set_seed(seed=SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_or_build_galleries(model, emb_dict, device):
    if os.path.exists(GALLERY_CACHE_PT):
        print(f"Loading cached 4-Aspect 3,000-Galleries from {GALLERY_CACHE_PT}...")
        gal = torch.load(GALLERY_CACHE_PT, map_location=device, weights_only=False)
        return gal

    df_proto_3k = pd.read_csv(f"{EVALMI_SPLIT_DIR}/evalmi_3000_prototypes_clean.csv")
    df_proto_3k.columns = df_proto_3k.columns.str.strip()

    df_train_full = pd.read_csv(f"{EVALMI_SPLIT_DIR}/evalmi_train_full_gen_responses_PT1.csv")
    df_train_full.columns = df_train_full.columns.str.strip()
    df_train_valid = df_train_full[df_train_full["image_name"].astype(str).isin(emb_dict)].reset_index(drop=True)
    df_train_valid = load_per_aspect_desc_df(df_train_valid, EVALMI_4DESC_CSV)

    galleries = build_4aspect_3000_galleries(model, df_train_valid, df_proto_3k, emb_dict, device)
    torch.save(galleries, GALLERY_CACHE_PT)
    print(f"Saved 4-Aspect 3,000-Galleries cache to {GALLERY_CACHE_PT}")
    return galleries


def main():
    set_seed(SEED)
    print(f"Using device: {DEVICE}")

    # 1. Load Embeddings & ViT Caches
    emb_dict = torch.load(EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    cross_emb_dict = torch.load(CROSS_EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    merged_emb = {}
    merged_emb.update(emb_dict)
    merged_emb.update(cross_emb_dict)

    hpd_vit_cache = torch.load(VIT_CACHE_PT, map_location="cpu", weights_only=False)
    print(f"Loaded HPD ViT Cache: {len(hpd_vit_cache):,} images")

    # 2. Load Model
    model = UnifiedMARQFormer(device=DEVICE).to(DEVICE)
    ckpt = torch.load(CKPT_PATH, map_location=DEVICE, weights_only=False)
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

    # 3. Load / Build 4-Aspect 3,000 Galleries
    galleries = get_or_build_galleries(model, emb_dict, DEVICE)

    # 4. Load AspectMetaGateNet
    meta_net = AspectMetaGateNet(anchor_tcls=galleries["anchor_tcls"]).to(DEVICE)
    meta_sd = torch.load(METAGATE_CKPT_PATH, map_location=DEVICE, weights_only=False)
    meta_net.load_state_dict(meta_sd)
    meta_net.eval()
    print(f"Loaded AspectMetaGateNet from {METAGATE_CKPT_PATH}")

    # 5. Load HPD Pairs & Construct 3,539 Unique Image Records
    df_pairs = pd.read_csv(HPD_CSV)
    df_pairs.columns = df_pairs.columns.str.strip()

    df_4d = pd.read_csv(HPD_4DESC_CSV)
    df_4d.columns = df_4d.columns.str.strip()

    pt1_map = {}
    prompt_map = {}
    for _, r in df_pairs.iterrows():
        p = str(r["Prompt"])
        im1, im2 = str(r["Image1"]), str(r["Image2"])
        pt1_map[im1] = str(r["gen_response1"])
        pt1_map[im2] = str(r["gen_response2"])
        prompt_map[im1] = p
        prompt_map[im2] = p

    df_unique = df_4d.copy()
    df_unique["prompt"] = df_unique["image_name"].map(prompt_map)
    df_unique["gen_answer"] = df_unique["image_name"].map(pt1_map)
    df_unique["gt_score"] = 0.5  # Dummy for feature extractor
    df_unique["quality_desc"] = (
        "Technical Quality: " + df_unique["Technical Quality"].fillna("") + " " +
        "Aesthetics: " + df_unique["Aesthetics"].fillna("") + " " +
        "Naturalness: " + df_unique["Naturalness"].fillna("") + " " +
        "Generated Defects: " + df_unique["Generated Defects"].fillna("")
    )
    print(f"Prepared HPD Unique Records: {len(df_unique):,} images")

    # 6. Extract Meta-Gate & Retrieval Features
    if os.path.exists(HPD_FEATURES_CACHE_PT):
        print(f"Loading cached HPD features from {HPD_FEATURES_CACHE_PT}...")
        hpd_data = torch.load(HPD_FEATURES_CACHE_PT, map_location="cpu", weights_only=False)
    else:
        print("\nExtracting Prompt CLS, Image CLS & 4-Aspect 3K Gallery Retrievals for HPDv2...")
        hpd_data = extract_all_metagate_features(
            model=model,
            ds_name="HPDv2 (3539)",
            df_split=df_unique,
            img_root="/home/ovais/QFormer_IQA_TTA/dataset/HPDv2/images",
            merged_emb=merged_emb,
            vit_cache=hpd_vit_cache,
            galleries=galleries,
            device=DEVICE,
            mask_self_in_gallery=False,
        )
        torch.save(hpd_data, HPD_FEATURES_CACHE_PT)
        print(f"Saved extracted HPD features to {HPD_FEATURES_CACHE_PT}")

    # 7. Predict Aspect Weights using AspectMetaGateNet
    with torch.no_grad():
        w_aspect, _ = meta_net(
            hpd_data["t_prompt"].to(DEVICE),
            hpd_data["v_qformer"].to(DEVICE),
            hpd_data["v_vit_cls"].to(DEVICE),
            hpd_data["sim_bert_top"].to(DEVICE),
            hpd_data["sim_ae50_top"].to(DEVICE),
            hpd_data["disc_l4"].to(DEVICE),
            hpd_data["disc_l10"].to(DEVICE),
        )
        w_aspect_cpu = w_aspect.cpu()

    # 8. Compute Standalone Signals & 0-Step Blended Priors (WITHOUT S1 AND WITHOUT S2)
    y_ret_both = 0.55 * hpd_data["y_aspect_ret_ae50"] + 0.45 * hpd_data["y_aspect_ret_bert"]  # [N, 4]
    y_asp_fused = hpd_data["y_aspect_fused"]  # [N, 4]

    y_unif_ret = y_ret_both.mean(dim=-1).numpy()
    y_meta_ret = (w_aspect_cpu * y_ret_both).sum(dim=-1).numpy()

    y_unif_fused = y_asp_fused.mean(dim=-1).numpy()
    y_meta_fused = (w_aspect_cpu * y_asp_fused).sum(dim=-1).numpy()

    s3 = hpd_data["S3_pt_4d"].numpy()
    y_no_s1_s2_prior = 0.20 * s3 + 0.80 * y_meta_fused

    pred_zs = hpd_data["pred_zs"].numpy()
    disc0 = 0.5 * (hpd_data["disc_l4"].mean(dim=-1) + hpd_data["disc_l10"].mean(dim=-1)).numpy()
    alpha_g = np.clip((disc0 - 0.08) / 0.15, 0.0, 1.0)
    ramp15 = float(1.0 - np.exp(-15.0 / 2.5))
    beta15 = 0.25 * ramp15 * alpha_g

    # Map each image_name to its scalar scores
    img_names = df_unique["image_name"].astype(str).tolist()
    prompts_all = df_unique["prompt"].astype(str).tolist()

    def make_score_map(vals):
        return {(img_names[i], prompts_all[i]): float(vals[i]) for i in range(len(img_names))}

    eval_rows = []

    # Standalone & 0-Step Blend Variants (WITHOUT S1 AND WITHOUT S2)
    variants = [
        ("00_Visual_Zero_Shot (pred_zs)", pred_zs, pred_zs),
        ("01_Gallery1_Technical_Quality_3K", y_asp_fused[:, 0].numpy(), (1 - beta15) * pred_zs + beta15 * y_asp_fused[:, 0].numpy()),
        ("02_Gallery2_Aesthetics_3K", y_asp_fused[:, 1].numpy(), (1 - beta15) * pred_zs + beta15 * y_asp_fused[:, 1].numpy()),
        ("03_Gallery3_Naturalness_3K", y_asp_fused[:, 2].numpy(), (1 - beta15) * pred_zs + beta15 * y_asp_fused[:, 2].numpy()),
        ("04_Gallery4_Generated_Defects_3K", y_asp_fused[:, 3].numpy(), (1 - beta15) * pred_zs + beta15 * y_asp_fused[:, 3].numpy()),
        ("05_Uniform_4Gallery_Retrieval_Only (0.25 each)", y_unif_ret, (1 - beta15) * pred_zs + beta15 * y_unif_ret),
        ("06_MetaGate_4Gallery_Retrieval_Only (Prompt+ImgCLS)", y_meta_ret, (1 - beta15) * pred_zs + beta15 * y_meta_ret),
        ("07_Uniform_4Gallery_Fused (0.25 each)", y_unif_fused, (1 - beta15) * pred_zs + beta15 * y_unif_fused),
        ("08_MetaGate_4Gallery_Fused_Only (No S1/S2/S3)", y_meta_fused, (1 - beta15) * pred_zs + beta15 * y_meta_fused),
        ("09_MetaGate_NoS1_NoS2_Prior (0.20*S3 + 0.80*MetaGate4)", y_no_s1_s2_prior, (1 - beta15) * pred_zs + beta15 * y_no_s1_s2_prior),
    ]

    r_zs = evaluate_pairs(df_pairs, make_score_map(pred_zs))
    zs_acc = r_zs["pair_acc"]

    print("\n" + "=" * 115)
    print("0-STEP RESULTS ON HPDv2 (7,725 PAIRS / 3,539 IMAGES)")
    print("=" * 115)

    for v_name, st_vec, bl_vec in variants:
        r_st = evaluate_pairs(df_pairs, make_score_map(st_vec))
        r_bl = evaluate_pairs(df_pairs, make_score_map(bl_vec))

        eval_rows.append({
            "stage": "0-Step",
            "method": v_name,
            "standalone_pair_acc": round(r_st["pair_acc"], 2),
            "standalone_hard_acc": round(r_st["hard_acc"], 2),
            "standalone_med_acc": round(r_st["med_acc"], 2),
            "standalone_easy_acc": round(r_st["easy_acc"], 2),
            "standalone_prompt_srcc": round(r_st["prompt_srcc"], 4),
            "blend_or_tta_acc": round(r_bl["pair_acc"], 2),
            "delta_acc": round(r_bl["pair_acc"] - zs_acc, 2),
            "hard_acc": round(r_bl["hard_acc"], 2),
            "med_acc": round(r_bl["med_acc"], 2),
            "easy_acc": round(r_bl["easy_acc"], 2),
            "prompt_srcc": round(r_bl["prompt_srcc"], 4),
            "global_srcc": round(r_bl["global_srcc"], 4),
        })
        print(
            f"  {v_name:52s} | Standalone: {r_st['pair_acc']:5.2f}% | "
            f"0-Step Blend: {r_bl['pair_acc']:5.2f}% ({r_bl['pair_acc']-zs_acc:+5.2f}%) | "
            f"Hard={r_bl['hard_acc']:5.2f}%, PromptSRCC={r_bl['prompt_srcc']:.4f}"
        )

    # 9. Simple Multi-Step TTA on HPDv2 (identical to other datasets, standard mini-batch TTA)
    print("\n" + "=" * 115)
    print("RUNNING SIMPLE MULTI-STEP METAGATE TTA ON HPDv2 (T = 5, 10, 15)")
    print("=" * 115)

    tta_setups = [
        ("10A_Pure4Gallery (No S1/S2/S3)", torch.tensor(y_meta_fused, dtype=torch.float32)),
        ("10B_NoS1_NoS2_Hybrid (S3+MG4)", torch.tensor(y_no_s1_s2_prior, dtype=torch.float32)),
    ]

    best_meta_map = None

    for setup_name, prior_tensor in tta_setups:
        print(f"\n--- Running Standard TTA: {setup_name} ---")
        tta_res = run_metagate_tta_dataset(
            model=model,
            ds_name=f"HPDv2_{setup_name}",
            data_dict=hpd_data,
            w_aspect_all=w_aspect_cpu,
            y_meta_prior_all=prior_tensor,
            device=DEVICE,
            lr=1e-3,
            lambda_itc=0.0,
            inloop_w=0.35,
            post_beta_max=0.25,
            eval_steps=(5, 10, 15),
        )

        for s in (5, 10, 15):
            r_pure = evaluate_pairs(df_pairs, make_score_map(tta_res[s]["pure"]))
            r_meta = evaluate_pairs(df_pairs, make_score_map(tta_res[s]["meta"]))

            if setup_name.startswith("10A") and s == 10:
                best_meta_map = make_score_map(tta_res[s]["meta"])

            eval_rows.append({
                "stage": f"TTA_Step{s:02d}",
                "method": f"{setup_name}_Step{s:02d}",
                "standalone_pair_acc": round(r_pure["pair_acc"], 2),
                "standalone_hard_acc": round(r_pure["hard_acc"], 2),
                "standalone_med_acc": round(r_pure["med_acc"], 2),
                "standalone_easy_acc": round(r_pure["easy_acc"], 2),
                "standalone_prompt_srcc": round(r_pure["prompt_srcc"], 4),
                "blend_or_tta_acc": round(r_meta["pair_acc"], 2),
                "delta_acc": round(r_meta["pair_acc"] - zs_acc, 2),
                "hard_acc": round(r_meta["hard_acc"], 2),
                "med_acc": round(r_meta["med_acc"], 2),
                "easy_acc": round(r_meta["easy_acc"], 2),
                "prompt_srcc": round(r_meta["prompt_srcc"], 4),
                "global_srcc": round(r_meta["global_srcc"], 4),
            })
            print(
                f"  Step {s:02d} | Pure Grad: {r_pure['pair_acc']:5.2f}% ({r_pure['pair_acc']-zs_acc:+5.2f}%) | "
                f"Meta TTA: {r_meta['pair_acc']:5.2f}% ({r_meta['pair_acc']-zs_acc:+5.2f}%) | "
                f"Hard={r_meta['hard_acc']:5.2f}%, Med={r_meta['med_acc']:5.2f}%, Easy={r_meta['easy_acc']:5.2f}%, PromptSRCC={r_meta['prompt_srcc']:.4f}"
            )

    if best_meta_map is None:
        best_meta_map = make_score_map(pred_zs)

    # 10. Margin-Gated Decision Evaluation (High-Margin Visual vs Tie-Breaker TTA)
    print("\n" + "=" * 115)
    print("MARGIN-GATED PREFERENCE DECISIONS (High-Confidence Visual vs Tie-Breaker Meta-TTA)")
    print("=" * 115)

    z_mm_all = (pred_zs - pred_zs.mean()) / max(pred_zs.std(), 1e-5)
    z_map = {img_names[i]: float(z_mm_all[i]) for i in range(len(img_names))}

    best_tta_step = 10
    best_meta_map = make_score_map(meta_maps[best_tta_step])
    zs_map = make_score_map(pred_zs)

    for tau in [0.20, 0.35, 0.45, 0.60, 0.80]:
        correct = 0
        hard_c = hard_t = med_c = med_t = easy_c = easy_t = 0
        for _, r in df_pairs.iterrows():
            p = str(r["Prompt"])
            im1, im2 = str(r["Image1"]), str(r["Image2"])
            l1, l2 = float(r["Label1"]), float(r["Label2"])
            margin = abs(z_map[im1] - z_map[im2])

            if margin >= tau:
                d_val = zs_map[(im1, p)] - zs_map[(im2, p)]
            else:
                d_val = best_meta_map[(im1, p)] - best_meta_map[(im2, p)]

            win = 1 if d_val > 0 else 0
            correct += win
            gap = abs(l1 - l2)
            if gap <= 2:
                hard_t += 1; hard_c += win
            elif gap <= 5:
                med_t += 1; med_c += win
            else:
                easy_t += 1; easy_c += win

        mg_acc = correct / len(df_pairs) * 100.0
        print(
            f"  Tau = {tau:.2f} | Acc: {mg_acc:5.2f}% ({mg_acc - zs_acc:+5.2f}%) | "
            f"Hard: {hard_c/hard_t*100.0:5.2f}%, Med: {med_c/med_t*100.0:5.2f}%, Easy: {easy_c/easy_t*100.0:5.2f}%"
        )

    # 11. Breakdown of Learned Aspect Weights by Prompt Category on HPDv2
    art_keywords = ("painting", "oil", "watercolor", "anime", "illustration", "sketch", "drawing", "cartoon", "cubist", "surreal", "abstract", "art", "pixel")
    human_keywords = ("portrait", "woman", "man", "girl", "boy", "person", "face", "hand", "hands", "fingers", "human", "elderly", "child", "photorealistic")

    prompts_lower = [p.lower() for p in prompts_all]
    art_mask = np.array([any(k in p for k in art_keywords) for p in prompts_lower])
    hum_mask = np.array([any(k in p for k in human_keywords) and not any(k in p for k in art_keywords) for p in prompts_lower])
    w_np = w_aspect_cpu.numpy()

    weight_rows = []
    for cat_name, m in [("All_Samples", np.ones(len(w_np), dtype=bool)), ("Artistic_Prompts", art_mask), ("Human_Photoreal_Prompts", hum_mask)]:
        if m.sum() > 0:
            wm = w_np[m].mean(axis=0)
            weight_rows.append({
                "dataset": "HPDv2 (3539)",
                "prompt_category": cat_name,
                "count": int(m.sum()),
                "w_Tech": round(float(wm[0]), 4),
                "w_Aes": round(float(wm[1]), 4),
                "w_Nat": round(float(wm[2]), 4),
                "w_Def": round(float(wm[3]), 4),
            })

    df_w = pd.DataFrame(weight_rows)
    print("\n" + "=" * 80)
    print("LEARNED META-GATE WEIGHTS ON HPDv2 BY PROMPT CATEGORY")
    print("=" * 80)
    print(df_w.to_string(index=False))

    # 12. Save CSVs
    df_eval = pd.DataFrame(eval_rows)
    out_csv = os.path.join(OUT_DIR, "hpd_metagate_4aspect_results.csv")
    df_eval.to_csv(out_csv, index=False)
    out_w_csv = os.path.join(OUT_DIR, "hpd_metagate_learned_weights_by_prompt.csv")
    df_w.to_csv(out_w_csv, index=False)

    print(f"\n✓ Saved HPD Meta-Gate Results to: {out_csv}")
    print(f"✓ Saved Learned Aspect Weights to: {out_w_csv}")


if __name__ == "__main__":
    main()
