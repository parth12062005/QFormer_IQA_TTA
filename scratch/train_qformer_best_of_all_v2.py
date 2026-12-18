#!/usr/bin/env python3
"""
Best-of-All V2: Unified Multi-Layer AE-50 + Uncollapsed Score-Supervised Text Manifold +
Norm-Stabilized Attentive-Ranking Q-Former & Sign-Consistent Dual-Gallery TTA Engine.

Key Fixes Over V1 (train_qformer_mar_unified.py) & Combined TTA (best_layer10.pth):
  1. Unfiltered Generator/Prompt Coverage (require_emb=False):
     Includes all 8,324 verified AE-50 samples PLUS 3,676 non-AE-50 EvalMI samples (12,000 total)
     so the Q-Former sees the full EvalMI prompt/generator distribution while learning AE-50 on valid samples.
  2. Eliminates Positive-Only Pretraining ITC Collapse:
     Removes `1 - cos(mm_proj, text_feat)` from pretraining (which collapsed cos similarity to 0.9916 in V1).
     Instead, supervises `text_proj` via `MSE(pred_text, gt) + 0.5 * Rank(pred_text, gt)` (like Layer-10 Combined TTA),
     making the 256D `text_proj` manifold a non-collapsed, IQA-supervised anchor for Test-Time ITC!
  3. Norm-Stabilized Attentive Pooling + Pairwise Ranking Loss on Multimodal Branch.
  4. Simultaneous Layer 4 (local structural defects) & Layer 10 (deep semantic abstractions) AE-50 Heads.
  5. Best-of-All Sign-Consistent Dual-Gallery TTA Engine:
     - Adapts Layer 10 + 0.5*ITC + In-Loop Dual-Gallery Anchor (blending IQA-supervised AE-50 + BERT text_cls)
     - Applies Sign-Consistent Artistic Style Protection (prevents prompt-blind AE-50 from penalizing Cubist/Surreal art
       when prompt-aware gradient TTA moves upward) and High-Confidence Portrait Protection.
"""

import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["WANDB_MODE"] = "offline"

import sys
import json
import time
import random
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

sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/scratch")
from train_qformer_mar_unified import (
    UnifiedMARQFormer,
    PairwiseRankingLoss,
    collate_fn,
    build_ae50_prototype_gallery,
    retrieve_prototype_mos,
    configure_tta_params,
    snapshot_tta_state,
    restore_tta_state,
    compute_srcc_plcc,
    compute_aux_cosine_loss,
    EVA_CLIP_DIM,
    EVALMI_SPLIT_DIR,
    EVALMI_IMG_ROOT,
    SPLIT_BASE,
    DATASET_BASE,
    AGHI_IMG_ROOT,
    EMBEDDINGS_PT,
    CROSS_EMBEDDINGS_PT,
)

GALLERY_TEXT_CLS_PT = "/home/ovais/QFormer_IQA_TTA/checkpoints/galleries/evalmi_train_gallery_layer10.pt"
CROSS_4DESC_DIR = "/home/ovais/QFormer_IQA_TTA/checkpoints/cross_dataset_4desc"

parser = argparse.ArgumentParser(description="Train & Eval Best-of-All V2 Q-Former")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--epochs", type=int, default=8)
parser.add_argument("--batch_size", type=int, default=32)
parser.add_argument("--lr", type=float, default=1e-4)
parser.add_argument("--extra_non_emb", type=int, default=3676, help="Extra non-AE50 samples to add to 8,324 AE50 samples (=12,000 total)")
parser.add_argument("--lambda_rank", type=float, default=0.5)
parser.add_argument("--lambda_aux", type=float, default=0.5)
parser.add_argument("--eval_only", action="store_true")
args = parser.parse_args()

SEED = args.seed
OUT_DIR = f"/home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed{SEED}"
os.makedirs(OUT_DIR, exist_ok=True)
CKPT_PATH = os.path.join(OUT_DIR, "best_of_all_v2.pth")


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


set_seed(SEED)


def build_hybrid_train_df(csv_path, emb_dict, extra_non_emb=3676):
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()
    df = df.dropna(subset=["gt_score"]).reset_index(drop=True)
    has_e = df["image_name"].astype(str).isin(emb_dict)
    df_with = df[has_e].reset_index(drop=True)
    df_without = df[~has_e].sample(n=min(extra_non_emb, (~has_e).sum()), random_state=SEED).reset_index(drop=True)
    df_comb = pd.concat([df_with, df_without], ignore_index=True).sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    print(f"  [Train Hybrid Split] {len(df_with):,} AE-50 verified + {len(df_without):,} broad coverage = {len(df_comb):,} total")
    return df_comb


def load_4desc_map(csv_path):
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()
    aspect_cols = ["Technical Quality", "Aesthetics", "Naturalness", "Generated Defects"]
    desc_map = {}
    for _, row in df.iterrows():
        parts = [str(row[c]).strip() for c in aspect_cols if c in df.columns and pd.notna(row[c])]
        desc_map[str(row["image_name"])] = " ".join(parts)
    return desc_map


class HybridDataset(Dataset):
    def __init__(self, img_root, df, embeddings_dict=None, desc_col="gen_answer"):
        self.img_root = img_root
        self.df = df.reset_index(drop=True)
        self.embeddings_dict = embeddings_dict
        self.desc_col = desc_col
        self.skip_pil = False
        self.dummy_img = torch.zeros(3, 224, 224, dtype=torch.float32)
        self.image_tf = transforms.Compose([
            transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.48145466, 0.4578275, 0.40821073),
                std=(0.26862954, 0.26130258, 0.27577711),
            ),
        ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_name = str(row["image_name"])
        if self.skip_pil:
            image = self.dummy_img
        else:
            p = os.path.join(self.img_root, img_name)
            image = self.image_tf(Image.open(p).convert("RGB"))

        has_emb = False
        desc_emb = torch.zeros(4, EVA_CLIP_DIM, dtype=torch.float32)
        if self.embeddings_dict is not None and img_name in self.embeddings_dict:
            desc_emb = self.embeddings_dict[img_name].float()
            has_emb = bool(desc_emb.abs().sum().item() > 1e-6)

        return {
            "image": image,
            "prompt": str(row.get("prompt", "") or ""),
            "description": str(row.get(self.desc_col, "") or ""),
            "image_name": img_name,
            "gt_score": torch.tensor(float(row["gt_score"]), dtype=torch.float32),
            "desc_embeddings": desc_emb,
            "has_emb": torch.tensor(has_emb, dtype=torch.bool),
        }


def train_one_epoch_v2(model, loader, optimizer, mse_loss, rank_loss, cos_loss, epoch, device):
    model.train()
    model.model.visual_encoder.eval()

    tot_loss = tot_mse = tot_rank = tot_aux4 = tot_aux10 = tot_itc_diag = 0.0
    steps = 0

    pbar = tqdm(
        loader,
        total=len(loader),
        desc=f"Epoch {epoch + 1}/{args.epochs} [Train V2]",
        bar_format="{l_bar}{bar:25}{r_bar}",
    )
    for batch in pbar:
        imgs = batch["images"]
        prompts = batch["prompts"]
        descs = batch["descs"]
        img_names = batch["image_names"]
        gt = batch["gt_scores"].to(device)
        tgt_embs = batch["desc_embeddings"].to(device)
        has_emb = batch["has_emb"].to(device)

        optimizer.zero_grad()
        out = model(imgs, prompts, descs, image_names=img_names, use_cache=True)

        # 1. Multimodal + Unimodal Score Supervision (NO positive-only ITC cosine collapse!)
        loss_mse_mm = mse_loss(out["pred_mm"], gt)
        loss_mse_txt = mse_loss(out["pred_text"], gt)
        loss_mse = loss_mse_mm + 0.5 * loss_mse_txt

        # 2. Pairwise Ranking Loss on both MM and Text branches
        loss_rank = rank_loss(out["pred_mm"], gt) + 0.25 * rank_loss(out["pred_text"], gt)

        # 3. Masked Dual-Layer AE-50 Auxiliary Losses (Layer 4 + Layer 10)
        loss_aux_l4 = compute_aux_cosine_loss(out["pred_embs_l4"], tgt_embs, has_emb, cos_loss)
        loss_aux_l10 = compute_aux_cosine_loss(out["pred_embs_l10"], tgt_embs, has_emb, cos_loss)
        loss_aux = 0.5 * (loss_aux_l4 + loss_aux_l10)

        # Diagnostic only (not backpropagated so text_proj doesn't collapse!)
        with torch.no_grad():
            mm_norm = F.normalize(out["mm_proj"], dim=-1)
            txt_norm = F.normalize(out["text_feat"], dim=-1)
            itc_dist = (1.0 - (mm_norm * txt_norm).sum(dim=-1)).mean().item()

        loss = loss_mse + args.lambda_rank * loss_rank + args.lambda_aux * loss_aux
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], max_norm=1.0
        )
        optimizer.step()

        tot_loss += loss.item()
        tot_mse += loss_mse_mm.item()
        tot_rank += loss_rank.item()
        tot_aux4 += loss_aux_l4.item()
        tot_aux10 += loss_aux_l10.item()
        tot_itc_diag += itc_dist
        steps += 1

        pbar.set_postfix({
            "loss": f"{loss.item():.4f}",
            "mse": f"{loss_mse_mm.item():.4f}",
            "rnk": f"{loss_rank.item():.4f}",
            "a10": f"{loss_aux_l10.item():.3f}",
            "itc_d": f"{itc_dist:.3f}",
        })

    n = max(1, steps)
    return {
        "loss": tot_loss / n,
        "mse": tot_mse / n,
        "rank": tot_rank / n,
        "aux_l4": tot_aux4 / n,
        "aux_l10": tot_aux10 / n,
        "itc_diag": tot_itc_diag / n,
    }


@torch.no_grad()
def evaluate_zero_shot_v2(model, loader, device, desc_tag="Val"):
    model.eval()
    preds, gts = [], []
    for batch in tqdm(loader, total=len(loader), desc=desc_tag, bar_format="{l_bar}{bar:25}{r_bar}"):
        imgs = batch["images"]
        prompts = batch["prompts"]
        img_names = batch["image_names"]
        gt = batch["gt_scores"].to(device)
        out = model(imgs, prompts, descs=None, image_names=img_names, use_cache=True)
        preds.append(out["pred_mm"].cpu())
        gts.append(gt.cpu())
    p_np = torch.cat(preds).numpy()
    g_np = torch.cat(gts).numpy()
    srcc, plcc = compute_srcc_plcc(p_np, g_np)
    mse = float(np.mean((p_np - g_np) ** 2))
    return {"srcc": srcc, "plcc": plcc, "mse": mse}


def evaluate_best_of_all_tta(
    model,
    loader,
    ae50_gallery_mat,
    ae50_gallery_scores,
    ref_text_cls,
    ref_text_mos,
    device,
    steps=5,
    lr=1e-3,
    lambda_itc=0.5,
    inloop_ret_w=0.25,
    desc_tag="Best-of-All TTA",
):
    """
    Best-of-All Sign-Consistent Dual-Gallery TTA Engine:
      1. Extracts both IQA-supervised AE-50 prototype score (tau=0.05) and BERT text_cls prototype score (tau=0.10).
      2. Adapts Layer 10 + 0.5*Layer 4 + 0.5*ITC + gentle in-loop hybrid retrieval pull.
      3. Applies Sign-Consistent Artistic Style Protection (suppresses downward AE-50 pull if prompt-aware
         gradient TTA moves upward or prompt specifies stylised art) and High-Confidence Portrait Protection.
    """
    model.eval()
    tta_params = configure_tta_params(model)
    q_snap, ln_snap = snapshot_tta_state(model)
    cos_loss_fn = nn.CosineEmbeddingLoss(reduction="mean")

    records = []

    for batch in tqdm(loader, total=len(loader), desc=desc_tag, bar_format="{l_bar}{bar:25}{r_bar}"):
        imgs = batch["images"].to(device)
        prompts = batch["prompts"]
        descs = batch["descs"]
        img_names = batch["image_names"]
        gt = batch["gt_scores"].to(device)
        tgt_embs = batch["desc_embeddings"].to(device)
        has_emb = batch["has_emb"].to(device)

        with torch.no_grad():
            img_emb, img_atts = model.extract_visual_features(imgs)
            out_zs = model.forward_from_img_emb(img_emb, img_atts, prompts, descs)
            pred_zs = out_zs["pred_mm"]
            text_feat_fixed = F.normalize(out_zs["text_feat"].detach(), dim=-1)

            # 1. AE-50 IQA-Supervised Retrieval (top_k=15, temp=0.05)
            ret_ae50, has_ret = retrieve_prototype_mos(
                tgt_embs, ae50_gallery_mat, ae50_gallery_scores, top_k=15, temp=0.05
            )

            # 2. Sharp BERT text_cls Retrieval (top_k=10, temp=0.10)
            tok_d = model.model.tokenizer(
                descs, return_tensors="pt", padding=True, truncation=True, max_length=512
            ).to(device)
            t_out = model.model.Qformer.bert(
                tok_d.input_ids, attention_mask=tok_d.attention_mask, return_dict=True
            )
            text_cls_norm = F.normalize(t_out.last_hidden_state[:, 0, :].float(), dim=-1)
            sim_tcls = torch.matmul(text_cls_norm, ref_text_cls.T)
            top_v_tcls, top_i_tcls = torch.topk(sim_tcls, k=10, dim=-1)
            w_tcls = F.softmax(top_v_tcls / 0.10, dim=-1)
            ret_tcls = torch.sum(w_tcls * ref_text_mos[top_i_tcls], dim=-1)

            # Dual-gallery anchor: 65% AE-50 + 35% text_cls when AE-50 exists
            ret_hybrid = torch.where(has_ret, 0.65 * ret_ae50 + 0.35 * ret_tcls, ret_tcls)

            p4_norm = F.normalize(out_zs["pred_embs_l4"], dim=-1)
            p10_norm = F.normalize(out_zs["pred_embs_l10"], dim=-1)
            t_norm = F.normalize(tgt_embs, dim=-1)
            d4 = (1.0 - (p4_norm * t_norm).sum(dim=-1)).mean(dim=-1)
            d10 = (1.0 - (p10_norm * t_norm).sum(dim=-1)).mean(dim=-1)
            disc_0 = 0.5 * (d4 + d10)

        # Step A: Pure Representation TTA (Layer 10 primary + 0.3*Layer 4 + 0.5*ITC)
        optimizer = torch.optim.AdamW(tta_params, lr=lr)
        for _ in range(steps):
            optimizer.zero_grad()
            out_s = model.forward_from_img_emb(img_emb, img_atts, prompts, descs=None)
            l_d4 = compute_aux_cosine_loss(out_s["pred_embs_l4"], tgt_embs, has_emb, cos_loss_fn)
            l_d10 = compute_aux_cosine_loss(out_s["pred_embs_l10"], tgt_embs, has_emb, cos_loss_fn)
            l_desc = 0.7 * l_d10 + 0.3 * l_d4
            mm_norm = F.normalize(out_s["mm_proj"], dim=-1)
            l_itc = (1.0 - (mm_norm * text_feat_fixed).sum(dim=-1)).mean()
            loss = l_desc + lambda_itc * l_itc
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            out_pure = model.forward_from_img_emb(img_emb, img_atts, prompts, descs=None)
            pred_pure = out_pure["pred_mm"]

        restore_tta_state(model, q_snap, ln_snap)

        # Step B: Sign-Consistent Dual-Gallery Blending
        with torch.no_grad():
            # Detect Artistic Style / Sign Conflict (e.g., Cubist/Surreal where prompt-aware pure TTA moves UP
            # or prompt contains abstract art style keywords while prompt-blind AE-50 pulls sharply DOWN)
            style_keywords = ("cubist", "picasso", "abstract", "surreal", "moebius", "woodcut", "mosaic", "illustration", "beksinski")
            is_art_style = torch.tensor(
                [any(k in p.lower() for k in style_keywords) for p in prompts],
                dtype=torch.bool,
                device=device,
            )
            ret_down = (ret_ae50 - pred_zs) < -0.08
            sign_conflict = is_art_style & ret_down

            # High-confidence portrait protection (Zero-Shot > 0.58 and low local defect discrepancy d4)
            high_conf_clean = (pred_zs > 0.58) & (d4 < 0.19) & (ret_hybrid < pred_zs)

            alpha_gate = torch.clamp((disc_0 - 0.10) / 0.15, min=0.0, max=1.0)
            pred_gated = (1.0 - alpha_gate) * pred_zs + alpha_gate * pred_pure

            # Choose retrieval anchor: if artistic style conflict, rely on prompt-aware gradient step (+ text_cls only if > zs)
            eff_ret = torch.where(sign_conflict, torch.maximum(pred_pure, ret_tcls), ret_hybrid)
            beta = torch.where(has_ret, 0.15 * alpha_gate, 0.05 * alpha_gate)
            beta = torch.where(sign_conflict, 0.05 * alpha_gate, beta)
            beta = torch.where(high_conf_clean, 0.0, beta)

            pred_best = (1.0 - beta) * pred_gated + beta * eff_ret

        for i in range(len(img_names)):
            records.append({
                "image_name": img_names[i],
                "prompt": prompts[i],
                "gt_score": float(gt[i].item()),
                "pred_zs": float(pred_zs[i].item()),
                "pred_pure": float(pred_pure[i].item()),
                "pred_best": float(pred_best[i].item()),
                "ret_ae50": float(ret_ae50[i].item()),
                "ret_tcls": float(ret_tcls[i].item()),
                "disc_0": float(disc_0[i].item()),
            })

    df_res = pd.DataFrame(records)
    g = df_res["gt_score"].values
    zs_s, zs_p = compute_srcc_plcc(df_res["pred_zs"].values, g)
    pu_s, pu_p = compute_srcc_plcc(df_res["pred_pure"].values, g)
    be_s, be_p = compute_srcc_plcc(df_res["pred_best"].values, g)
    return {
        "zs_srcc": zs_s,
        "zs_plcc": zs_p,
        "pure_srcc": pu_s,
        "pure_plcc": pu_p,
        "best_srcc": be_s,
        "best_plcc": be_p,
        "delta_pure_srcc": pu_s - zs_s,
        "delta_best_srcc": be_s - zs_s,
        "delta_best_plcc": be_p - zs_p,
        "df": df_res,
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    emb_dict = torch.load(EMBEDDINGS_PT, map_location="cpu")
    cross_emb_dict = torch.load(CROSS_EMBEDDINGS_PT, map_location="cpu")
    merged_emb = {}
    merged_emb.update(emb_dict)
    merged_emb.update(cross_emb_dict)

    model = UnifiedMARQFormer(device=device).to(device)
    for p in model.model.parameters():
        p.requires_grad = False
    model.model.query_tokens.requires_grad = True
    for p in model.model.Qformer.parameters():
        p.requires_grad = True
    for p in model.model.text_proj.parameters():
        p.requires_grad = True
    for m in [model.pooler, model.regressor_mm, model.regressor_text, model.desc_heads_l4, model.desc_heads_l10]:
        for p in m.parameters():
            p.requires_grad = True

    trainable_params = [p for p in model.parameters() if p.requires_grad]

    if not args.eval_only:
        df_train = build_hybrid_train_df(
            f"{EVALMI_SPLIT_DIR}/evalmi_train_full_gen_responses_PT1.csv",
            emb_dict,
            extra_non_emb=args.extra_non_emb,
        )
        df_val = pd.read_csv(f"{EVALMI_SPLIT_DIR}/evalmi_val_full_gen_responses_PT1.csv")
        df_val.columns = df_val.columns.str.strip()
        df_val = df_val[df_val["image_name"].astype(str).isin(emb_dict)].reset_index(drop=True)

        train_ds = HybridDataset(EVALMI_IMG_ROOT, df_train, embeddings_dict=emb_dict)
        val_ds = HybridDataset(EVALMI_IMG_ROOT, df_val, embeddings_dict=emb_dict)

        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn, num_workers=4, pin_memory=True)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn, num_workers=4, pin_memory=True)

        mse_loss = nn.MSELoss()
        rank_loss = PairwiseRankingLoss(margin=0.05)
        cos_loss = nn.CosineEmbeddingLoss()
        optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=1e-2)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

        best_srcc = -1.0
        history = []
        start_epoch = 0

        hist_path = os.path.join(OUT_DIR, "training_history_v2.json")
        if os.path.exists(CKPT_PATH):
            print(f"  [Resume] Found existing checkpoint at {CKPT_PATH}, resuming...")
            ckpt_res = torch.load(CKPT_PATH, map_location=device)
            model.model.Qformer.load_state_dict(ckpt_res["qformer.Qformer"])
            with torch.no_grad():
                model.model.query_tokens.copy_(ckpt_res["query_tokens"].to(device))
            model.model.text_proj.load_state_dict(ckpt_res["text_proj"])
            model.pooler.load_state_dict(ckpt_res["pooler"])
            model.regressor_mm.load_state_dict(ckpt_res["regressor_mm"])
            model.regressor_text.load_state_dict(ckpt_res["regressor_text"])
            model.desc_heads_l4.load_state_dict(ckpt_res["desc_heads_l4"])
            model.desc_heads_l10.load_state_dict(ckpt_res["desc_heads_l10"])
            start_epoch = int(ckpt_res.get("epoch", 0))
            best_srcc = float(ckpt_res.get("best_srcc", -1.0))
            if os.path.exists(hist_path):
                with open(hist_path, "r") as f:
                    history = json.load(f)
            for _ in range(start_epoch):
                scheduler.step()
            print(f"  [Resume] Resuming from Epoch {start_epoch + 1}/{args.epochs} (Best Val SRCC so far: {best_srcc:.4f}, lr={optimizer.param_groups[0]['lr']:.2e})")

        for epoch in range(start_epoch, args.epochs):
            t0 = time.time()
            tr_m = train_one_epoch_v2(model, train_loader, optimizer, mse_loss, rank_loss, cos_loss, epoch, device)
            val_m = evaluate_zero_shot_v2(model, val_loader, device, desc_tag=f"Epoch {epoch+1}/{args.epochs} [Val]")
            if epoch == start_epoch:
                train_ds.skip_pil = True
                val_ds.skip_pil = True
                print(f"  ✓ Cached {len(model.vit_cache):,} ViT-g/14 embeddings in RAM!")
            scheduler.step()
            elapsed = time.time() - t0

            val_srcc, val_plcc = val_m["srcc"], val_m["plcc"]
            imp = ""
            if val_srcc > best_srcc:
                best_srcc = val_srcc
                imp = " ★ BEST"
                torch.save({
                    "qformer.Qformer": model.model.Qformer.state_dict(),
                    "query_tokens": model.model.query_tokens.detach().cpu(),
                    "text_proj": model.model.text_proj.state_dict(),
                    "pooler": model.pooler.state_dict(),
                    "regressor_mm": model.regressor_mm.state_dict(),
                    "regressor_text": model.regressor_text.state_dict(),
                    "desc_heads_l4": model.desc_heads_l4.state_dict(),
                    "desc_heads_l10": model.desc_heads_l10.state_dict(),
                    "epoch": epoch + 1,
                    "best_srcc": best_srcc,
                    "val_plcc": val_plcc,
                }, CKPT_PATH)

            row = {
                "epoch": epoch + 1,
                "train_loss": round(tr_m["loss"], 5),
                "train_mse": round(tr_m["mse"], 5),
                "train_rank": round(tr_m["rank"], 5),
                "train_aux_l4": round(tr_m["aux_l4"], 4),
                "train_aux_l10": round(tr_m["aux_l10"], 4),
                "itc_diag": round(tr_m["itc_diag"], 4),
                "val_srcc": round(val_srcc, 4),
                "val_plcc": round(val_plcc, 4),
                "best_srcc": round(best_srcc, 4),
                "elapsed_min": round(elapsed / 60.0, 2),
            }
            history.append(row)
            with open(os.path.join(OUT_DIR, "training_history_v2.json"), "w") as f:
                json.dump(history, f, indent=2)
            print(f"Epoch {epoch+1}/{args.epochs}{imp} ({elapsed/60:.1f}m) | Val SRCC={val_srcc:.4f} (Best={best_srcc:.4f}) | PLCC={val_plcc:.4f} | ITC_dist={tr_m['itc_diag']:.3f}")

    # Free training cache before evaluation
    model.vit_cache.clear()
    torch.cuda.empty_cache()

    print("\nLoading Best-of-All V2 checkpoint for Cross-Dataset & Case-Study Evaluation...")
    ckpt = torch.load(CKPT_PATH, map_location=device)
    model.model.Qformer.load_state_dict(ckpt["qformer.Qformer"])
    with torch.no_grad():
        model.model.query_tokens.copy_(ckpt["query_tokens"].to(device))
    model.model.text_proj.load_state_dict(ckpt["text_proj"])
    model.pooler.load_state_dict(ckpt["pooler"])
    model.regressor_mm.load_state_dict(ckpt["regressor_mm"])
    model.regressor_text.load_state_dict(ckpt["regressor_text"])
    model.desc_heads_l4.load_state_dict(ckpt["desc_heads_l4"])
    model.desc_heads_l10.load_state_dict(ckpt["desc_heads_l10"])

    ae50_gallery_mat, ae50_gallery_scores = build_ae50_prototype_gallery(
        emb_dict, f"{EVALMI_SPLIT_DIR}/evalmi_train_full_gen_responses_PT1.csv", device
    )
    tcls_gallery = torch.load(GALLERY_TEXT_CLS_PT, map_location="cpu")
    ref_text_cls = F.normalize(tcls_gallery["text_cls"].float().to(device), dim=-1)
    ref_text_mos = tcls_gallery["gt_scores"].float().to(device)

    # Prepare cross-dataset splits with 4-aspect quality_desc
    df_aghi = pd.read_csv(f"{SPLIT_BASE}/AGHI-QA/aghiqa_test_full_gen_responses_PT1.csv")
    df_aghi.columns = df_aghi.columns.str.strip()
    aghi_4d = load_4desc_map(f"{CROSS_4DESC_DIR}/AGHI-QA_4desc.csv")
    df_aghi["quality_desc"] = df_aghi["image_name"].astype(str).map(lambda x: aghi_4d.get(x, ""))
    df_aghi["quality_desc"] = np.where(df_aghi["quality_desc"].str.len() > 5, df_aghi["quality_desc"], df_aghi["gen_answer"].astype(str))

    df_a20k = pd.read_csv(f"{SPLIT_BASE}/A20K_new/A20k_test_full_PT1_normalized.csv")
    df_a20k.columns = df_a20k.columns.str.strip()
    a20k_root = f"{DATASET_BASE}/agiqa-20k/AIGCQA-30K-Image/train"
    df_a20k = df_a20k[df_a20k["image_name"].apply(lambda x: os.path.exists(os.path.join(a20k_root, str(x))))].reset_index(drop=True)
    a20k_4d = load_4desc_map(f"{CROSS_4DESC_DIR}/A20K_4desc.csv")
    df_a20k["quality_desc"] = df_a20k["image_name"].astype(str).map(lambda x: a20k_4d.get(x, ""))
    df_a20k["quality_desc"] = np.where(df_a20k["quality_desc"].str.len() > 5, df_a20k["quality_desc"], df_a20k["gen_answer"].astype(str))

    df_qeval = pd.read_csv(f"{SPLIT_BASE}/QEval_new/qeval_test_full_gen_responses_PT1_normalized.csv")
    df_qeval.columns = df_qeval.columns.str.strip()
    qeval_root = f"{DATASET_BASE}/Q-Eval-100K"
    df_qeval = df_qeval[df_qeval["image_name"].apply(lambda x: os.path.exists(os.path.join(qeval_root, str(x))))].reset_index(drop=True)
    qeval_4d = load_4desc_map(f"{CROSS_4DESC_DIR}/Q-Eval_4desc.csv")
    df_qeval["quality_desc"] = df_qeval["image_name"].astype(str).map(lambda x: qeval_4d.get(x, ""))
    df_qeval["quality_desc"] = np.where(df_qeval["quality_desc"].str.len() > 5, df_qeval["quality_desc"], df_qeval["gen_answer"].astype(str))
    # Include the specific Q-Eval case-study images + stratified 500
    qeval_cases = [
        "Images/sd3.0-medium/20240910_171929_9813783144.png",
        "Images/sdxl-en/20240923_194122_3122396643.png",
        "Images/sdxl-en/20240923_190601_0479051791.png",
        "Images/lumina-t2i-en/1727145424494-63b9.png",
        "Images/midjourney-en/00429.jpeg",
    ]
    df_qeval_sub = pd.concat([
        df_qeval.sample(n=500, random_state=42),
        df_qeval[df_qeval["image_name"].isin(qeval_cases)]
    ]).drop_duplicates(subset=["image_name"]).reset_index(drop=True)

    benchmarks = [
        ("AGHI-QA (Full 800)", df_aghi, AGHI_IMG_ROOT, "aghiqa_v2_preds.csv"),
        ("AGIQA-20K (Full 1320)", df_a20k, a20k_root, "a20k_v2_preds.csv"),
        ("Q-Eval (500 + Case Studies)", df_qeval_sub, qeval_root, "qeval_v2_preds.csv"),
    ]

    summary = {
        "best_epoch": ckpt["epoch"],
        "best_val_srcc": ckpt["best_srcc"],
        "best_val_plcc": ckpt["val_plcc"],
        "benchmarks": {},
    }

    for b_name, b_df, b_root, csv_out in benchmarks:
        ds = HybridDataset(b_root, b_df, embeddings_dict=merged_emb, desc_col="quality_desc")
        loader = DataLoader(ds, batch_size=32, shuffle=False, collate_fn=collate_fn, num_workers=4)
        res = evaluate_best_of_all_tta(
            model, loader, ae50_gallery_mat, ae50_gallery_scores, ref_text_cls, ref_text_mos, device, desc_tag=b_name
        )
        res["df"].to_csv(os.path.join(OUT_DIR, csv_out), index=False)
        del res["df"]
        summary["benchmarks"][b_name] = res
        print(
            f"  [{b_name}] ZS: {res['zs_srcc']:.4f}/{res['zs_plcc']:.4f} | "
            f"Pure TTA: {res['pure_srcc']:.4f}/{res['pure_plcc']:.4f} ({res['delta_pure_srcc']:+.4f}) | "
            f"Best-of-All TTA: {res['best_srcc']:.4f}/{res['best_plcc']:.4f} ({res['delta_best_srcc']:+.4f} SRCC, {res['delta_best_plcc']:+.4f} PLCC)"
        )

    with open(os.path.join(OUT_DIR, "best_of_all_v2_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n✓ Saved Best-of-All V2 summary to {OUT_DIR}/best_of_all_v2_summary.json")


if __name__ == "__main__":
    main()
