#!/usr/bin/env python3
"""
Full Test Set Evaluation on Q-Eval (8,566 Images)
Evaluates:
  1. Unified MAR-QFormer (best_mar_unified.pth)
     - Zero-Shot
     - Pure TTA (5 steps Desc + ITC)
     - MAR-TTA (OOD Discrepancy Gate + Prototype Retrieval Prior)
  2. Sub-generator breakdown (Midjourney, DALL-E, SD, etc.)
  3. Metric calculations: SRCC, PLCC, MSE, MAE
"""

import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["WANDB_MODE"] = "offline"

import sys
import json
import time
import argparse
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from lavis.models import load_model_and_preprocess

# Import classes from train_qformer_mar_unified
from train_qformer_mar_unified import (
    UnifiedMARQFormer,
    MARQualityDataset,
    collate_fn,
    compute_srcc_plcc,
    build_ae50_prototype_gallery,
    retrieve_prototype_mos,
    configure_tta_params,
    snapshot_tta_state,
    restore_tta_state,
    compute_aux_cosine_loss,
    EVA_CLIP_DIM,
    QFORMER_DIM,
)

# Paths
CKPT_UNIFIED = "/home/ovais/QFormer_IQA_TTA/checkpoints/mar_unified_seed42/best_mar_unified.pth"
EMBEDDINGS_PT = "/home/ovais/xaigd_work/evalmi_10_samples/linear50/evalmi_20k_4desc_linear50_embeddings.pt"
CROSS_EMBEDDINGS_PT = "/home/ovais/QFormer_IQA_TTA/checkpoints/cross_dataset_4desc/cross_datasets_4desc_linear50.pt"
EVALMI_SPLIT_DIR = "/home/ovais/QFormer_IQA_TTA/Evalmi_new"

QEVAL_CSV = "/home/ovais/QFormer_IQA_TTA/evaluation/cross_database/important split files/QEval_new/qeval_test_full_gen_responses_PT1_normalized.csv"
QEVAL_ROOT = "/home/ovais/QFormer_IQA_TTA/remote_mirror/media/parth/021f75bf-bae8-49ef-86a5-28ca19171835/parth/dataset/Q-Eval-100K"

OUT_DIR = "/home/ovais/QFormer_IQA_TTA/checkpoints/mar_unified_seed42"


def evaluate_full_qeval(model, loader, gallery_mat, gallery_scores, device, steps=5, lr=1e-3, lambda_itc=0.5):
    model.eval()
    tta_params = configure_tta_params(model)
    q_snap, ln_snap = snapshot_tta_state(model)
    cos_loss_fn = nn.CosineEmbeddingLoss(reduction="mean")

    records = []
    pbar = tqdm(loader, total=len(loader), desc="Evaluating Q-Eval Full Test (8,566)", bar_format="{l_bar}{bar:25}{r_bar}")

    for batch in pbar:
        imgs = batch["images"].to(device)
        prompts = batch["prompts"]
        descs = batch["descs"]
        img_names = batch["image_names"]
        gt = batch["gt_scores"].to(device)
        tgt_embs = batch["desc_embeddings"].to(device)
        has_emb = batch["has_emb"].to(device)

        # 1. Zero-shot forward & pre-extract frozen visual embeddings
        with torch.no_grad():
            img_emb, img_atts = model.extract_visual_features(imgs)
            out_zs = model.forward_from_img_emb(img_emb, img_atts, prompts, descs)
            pred_zs = out_zs["pred_mm"]
            text_feat_fixed = F.normalize(out_zs["text_feat"].detach(), dim=-1)

            # Cosine discrepancy across Layer 4 & Layer 10
            p4_norm = F.normalize(out_zs["pred_embs_l4"], dim=-1)
            p10_norm = F.normalize(out_zs["pred_embs_l10"], dim=-1)
            t_norm = F.normalize(tgt_embs, dim=-1)
            d4 = (1.0 - (p4_norm * t_norm).sum(dim=-1)).mean(dim=-1)
            d10 = (1.0 - (p10_norm * t_norm).sum(dim=-1)).mean(dim=-1)
            disc_0 = 0.5 * (d4 + d10)
            disc_0 = torch.where(has_emb, disc_0, torch.zeros_like(disc_0))

            ret_mos, has_ret = retrieve_prototype_mos(tgt_embs, gallery_mat, gallery_scores, top_k=15, temp=0.05)

        # 2. Episodic TTA Adaptation Loop (5 steps)
        optimizer = torch.optim.AdamW(tta_params, lr=lr)
        for _ in range(steps):
            optimizer.zero_grad()
            out_s = model.forward_from_img_emb(img_emb, img_atts, prompts, descs=None)

            loss_d4 = compute_aux_cosine_loss(out_s["pred_embs_l4"], tgt_embs, has_emb, cos_loss_fn)
            loss_d10 = compute_aux_cosine_loss(out_s["pred_embs_l10"], tgt_embs, has_emb, cos_loss_fn)
            loss_desc = 0.5 * (loss_d4 + loss_d10)

            mm_norm = F.normalize(out_s["mm_proj"], dim=-1)
            loss_itc = (1.0 - (mm_norm * text_feat_fixed).sum(dim=-1)).mean()

            loss = loss_desc + lambda_itc * loss_itc
            loss.backward()
            optimizer.step()

        # 3. Predict Adapted & MAR-TTA Gated
        with torch.no_grad():
            out_tta = model.forward_from_img_emb(img_emb, img_atts, prompts, descs=None)
            pred_adapted = out_tta["pred_mm"]

            # OOD Discrepancy Gate
            alpha_gate = torch.clamp((disc_0 - 0.35) / 0.30, min=0.0, max=1.0)
            pred_gated = (1.0 - alpha_gate) * pred_zs + alpha_gate * pred_adapted

            beta_vec = torch.where(has_ret, 0.10 * alpha_gate, torch.zeros_like(alpha_gate))
            pred_mar = (1.0 - beta_vec) * pred_gated + beta_vec * ret_mos

        # Reset model back to pretrained checkpoint
        restore_tta_state(model, q_snap, ln_snap)

        # Record sample details
        for i in range(len(img_names)):
            records.append({
                "image_name": img_names[i],
                "gt": float(gt[i].item()),
                "pred_zs": float(pred_zs[i].item()),
                "pred_pure_tta": float(pred_adapted[i].item()),
                "pred_mar_tta": float(pred_mar[i].item()),
                "ret_mos": float(ret_mos[i].item()) if has_ret[i].item() else None,
                "disc_0": float(disc_0[i].item()),
            })

    return pd.DataFrame(records)


def analyze_generator_breakdown(df):
    def get_generator(name):
        s = str(name).lower()
        if "midjourney" in s:
            return "Midjourney"
        elif "dalle" in s:
            return "DALL-E"
        elif "stable" in s or "sd" in s:
            return "Stable Diffusion"
        elif "deepfloyd" in s:
            return "DeepFloyd"
        elif "glide" in s:
            return "GLIDE"
        elif "cogview" in s:
            return "CogView"
        return "Other"

    df["generator"] = df["image_name"].apply(get_generator)
    summary = []

    for gen, group in df.groupby("generator"):
        if len(group) < 10:
            continue
        gts = group["gt"].values
        zs = group["pred_zs"].values
        pure = group["pred_pure_tta"].values
        mar = group["pred_mar_tta"].values

        zs_s, zs_p = compute_srcc_plcc(zs, gts)
        pure_s, pure_p = compute_srcc_plcc(pure, gts)
        mar_s, mar_p = compute_srcc_plcc(mar, gts)

        summary.append({
            "generator": gen,
            "count": len(group),
            "zs_srcc": round(zs_s, 4),
            "zs_plcc": round(zs_p, 4),
            "pure_srcc": round(pure_s, 4),
            "pure_plcc": round(pure_p, 4),
            "mar_srcc": round(mar_s, 4),
            "mar_plcc": round(mar_p, 4),
            "delta_mar_srcc": round(mar_s - zs_s, 4),
            "delta_mar_plcc": round(mar_p - zs_p, 4),
        })

    return pd.DataFrame(summary).sort_values("count", ascending=False)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*75}")
    print(f"  FULL TEST SET EVALUATION ON Q-EVAL (8,566 IMAGES)")
    print(f"  Model: Unified MAR-QFormer (Layer 4 + Layer 10 AE-50 + ITC + Attn Pool)")
    print(f"  Device: {device}")
    print(f"{'='*75}\n")

    # 1. Load Embeddings
    print("Loading EvalMI and Cross-Dataset AE-50 embeddings...")
    emb_dict = torch.load(EMBEDDINGS_PT, map_location="cpu")
    cross_emb_dict = torch.load(CROSS_EMBEDDINGS_PT, map_location="cpu")
    merged_emb = {}
    merged_emb.update(emb_dict)
    merged_emb.update(cross_emb_dict)
    print(f"  Loaded {len(merged_emb):,} total AE-50 embeddings.")

    # 2. Build Gallery for MAR-TTA
    print("Building AE-50 Prototype Gallery...")
    gallery_mat, gallery_scores = build_ae50_prototype_gallery(
        emb_dict, f"{EVALMI_SPLIT_DIR}/evalmi_train_full_gen_responses_PT1.csv", device
    )
    print(f"  Gallery built with {gallery_mat.shape[0]:,} prototypes.")

    # 3. Load Q-Eval Full Test Dataset
    print(f"\nLoading Q-Eval test CSV: {QEVAL_CSV}...")
    df_raw = pd.read_csv(QEVAL_CSV)
    df_raw.columns = df_raw.columns.str.strip()
    valid_mask = df_raw["image_name"].apply(lambda x: os.path.exists(os.path.join(QEVAL_ROOT, str(x))))
    df_qeval = df_raw[valid_mask].reset_index(drop=True)
    print(f"  Found {len(df_qeval):,} verified images on disk.")

    qeval_ds = MARQualityDataset(img_root=QEVAL_ROOT, df=df_qeval, embeddings_dict=merged_emb)
    qeval_loader = DataLoader(qeval_ds, batch_size=32, shuffle=False, collate_fn=collate_fn, num_workers=4, pin_memory=True)

    # 4. Load Unified Model Checkpoint
    print(f"\nLoading model checkpoint from {CKPT_UNIFIED}...")
    model = UnifiedMARQFormer(device=device).to(device)
    ckpt = torch.load(CKPT_UNIFIED, map_location=device)
    model.model.Qformer.load_state_dict(ckpt["qformer.Qformer"])
    model.model.query_tokens.data.copy_(ckpt["query_tokens"].to(device))
    model.model.text_proj.load_state_dict(ckpt["text_proj"])
    model.pooler.load_state_dict(ckpt["pooler"])
    model.regressor_mm.load_state_dict(ckpt["regressor_mm"])
    model.regressor_text.load_state_dict(ckpt["regressor_text"])
    model.desc_heads_l4.load_state_dict(ckpt["desc_heads_l4"])
    model.desc_heads_l10.load_state_dict(ckpt["desc_heads_l10"])
    print(f"  Loaded Epoch {ckpt['epoch']} (Best Val SRCC: {ckpt['best_srcc']:.4f})")

    # 5. Run Full Evaluation
    t0 = time.time()
    results_df = evaluate_full_qeval(model, qeval_loader, gallery_mat, gallery_scores, device)
    elapsed = time.time() - t0

    # 6. Overall Metrics
    gts = results_df["gt"].values
    zs = results_df["pred_zs"].values
    pure = results_df["pred_pure_tta"].values
    mar = results_df["pred_mar_tta"].values

    zs_srcc, zs_plcc = compute_srcc_plcc(zs, gts)
    pure_srcc, pure_plcc = compute_srcc_plcc(pure, gts)
    mar_srcc, mar_plcc = compute_srcc_plcc(mar, gts)

    zs_mse = float(np.mean((zs - gts) ** 2))
    pure_mse = float(np.mean((pure - gts) ** 2))
    mar_mse = float(np.mean((mar - gts) ** 2))

    zs_mae = float(np.mean(np.abs(zs - gts)))
    pure_mae = float(np.mean(np.abs(pure - gts)))
    mar_mae = float(np.mean(np.abs(mar - gts)))

    print(f"\n{'='*75}")
    print(f"  Q-EVAL FULL TEST SET RESULTS (N = {len(results_df):,} images, {elapsed/60:.2f} mins)")
    print(f"{'='*75}")
    print(f"  Method            |   SRCC   |   PLCC   |   MSE    |   MAE    | Gain (SRCC / PLCC)")
    print(f"  ------------------+----------+----------+----------+----------+-------------------")
    print(f"  Zero-Shot (Base)  |  {zs_srcc:.4f}  |  {zs_plcc:.4f}  |  {zs_mse:.4f}  |  {zs_mae:.4f}  | Baseline")
    print(f"  Pure TTA (5-step) |  {pure_srcc:.4f}  |  {pure_plcc:.4f}  |  {pure_mse:.4f}  |  {pure_mae:.4f}  | {pure_srcc - zs_srcc:+.4f} / {pure_plcc - zs_plcc:+.4f}")
    print(f"  MAR-TTA (Unified) |  {mar_srcc:.4f}  |  {mar_plcc:.4f}  |  {mar_mse:.4f}  |  {mar_mae:.4f}  | {mar_srcc - zs_srcc:+.4f} / {mar_plcc - zs_plcc:+.4f}")
    print(f"{'='*75}\n")

    # 7. Sub-generator Breakdown
    gen_df = analyze_generator_breakdown(results_df)
    print("Sub-Generator Breakdown:")
    print(gen_df.to_string(index=False))

    # 8. Save CSV and JSON
    out_csv = os.path.join(OUT_DIR, "qeval_full_test_predictions.csv")
    results_df.to_csv(out_csv, index=False)

    out_summary = {
        "dataset": "Q-Eval Full Test",
        "total_images": len(results_df),
        "runtime_minutes": round(elapsed / 60.0, 2),
        "overall": {
            "zero_shot": {"srcc": round(zs_srcc, 4), "plcc": round(zs_plcc, 4), "mse": round(zs_mse, 5), "mae": round(zs_mae, 4)},
            "pure_tta": {"srcc": round(pure_srcc, 4), "plcc": round(pure_plcc, 4), "mse": round(pure_mse, 5), "mae": round(pure_mae, 4)},
            "mar_tta": {"srcc": round(mar_srcc, 4), "plcc": round(mar_plcc, 4), "mse": round(mar_mse, 5), "mae": round(mar_mae, 4)},
            "delta_mar": {"srcc": round(mar_srcc - zs_srcc, 4), "plcc": round(mar_plcc - zs_plcc, 4)},
        },
        "generator_breakdown": gen_df.to_dict(orient="records"),
    }
    out_json = os.path.join(OUT_DIR, "qeval_full_test_summary.json")
    with open(out_json, "w") as f:
        json.dump(out_summary, f, indent=2)

    print(f"\n✓ Saved per-image predictions to: {out_csv}")
    print(f"✓ Saved evaluation summary to: {out_json}")


if __name__ == "__main__":
    main()
