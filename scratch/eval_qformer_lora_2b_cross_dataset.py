#!/usr/bin/env python3
"""
Cross-Dataset Zero-Shot Evaluation for Dual-Head Q-Former + 2B LoRA Model (best_qformer_lora_2b.pt).
Evaluates Branch 1 (Q-Former + MultiHeadAttentivePooling + IQARegressor) across:
  - EvalMI-Val (8,051 images)
  - EvalMI-Test (10,080 images)
  - AGIQA-20K / A20K (1,320 test images)
  - AGHI-QA (800 OOD human AIGI test images)
  - Q-Eval (8,566 test images)
Saves per-dataset prediction CSVs and summary JSON in checkpoints/qformer_lora_2b/.
"""

import os
import sys
import json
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


# ─────────────────────────────────────────────────────────────
# 1. METRICS
# ─────────────────────────────────────────────────────────────
def rankdata_numpy(a):
    a = np.asarray(a)
    sorter = np.argsort(a)
    inv = np.empty_like(sorter)
    inv[sorter] = np.arange(len(a))
    a_sorted = a[sorter]
    obs = np.concatenate(([True], a_sorted[1:] != a_sorted[:-1]))
    dense = np.cumsum(obs)
    counts = np.bincount(dense)
    cum = np.cumsum(counts)
    return ((cum[dense] + cum[dense - 1] + 1) / 2.0)[inv]


def compute_metrics(preds, gts):
    preds = np.asarray(preds, dtype=float).flatten()
    gts = np.asarray(gts, dtype=float).flatten()

    # SRCC
    rx = rankdata_numpy(preds)
    ry = rankdata_numpy(gts)
    rx, ry = rx - rx.mean(), ry - ry.mean()
    d_s = np.sqrt(np.sum(rx**2) * np.sum(ry**2))
    srcc = float(np.sum(rx * ry) / d_s) if d_s > 0 else float("nan")

    # PLCC
    vx, vy = preds - preds.mean(), gts - gts.mean()
    d_p = np.sqrt(np.sum(vx**2) * np.sum(vy**2))
    plcc = float(np.sum(vx * vy) / d_p) if d_p > 0 else float("nan")

    # MSE / RMSE / MAE
    mse = float(np.mean((preds - gts) ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(preds - gts)))

    return {"SRCC": srcc, "PLCC": plcc, "MSE": mse, "RMSE": rmse, "MAE": mae, "N": int(len(preds))}


# ─────────────────────────────────────────────────────────────
# 2. MODEL DEFINITIONS (Matching train_qformer_lora_2b_dual_head.py)
# ─────────────────────────────────────────────────────────────
class MultiHeadAttentivePooling(nn.Module):
    def __init__(self, query_dim=768, hidden_dim=256):
        super().__init__()
        self.attn_net = nn.Sequential(
            nn.Linear(query_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1, bias=False),
        )

    def forward(self, queries):
        attn_logits = self.attn_net(queries)
        attn_weights = F.softmax(attn_logits, dim=1)
        h_att = torch.sum(attn_weights * queries, dim=1)
        h_mean = queries.mean(dim=1)
        h_std = queries.std(dim=1)
        h_pooled = torch.cat([h_att, h_mean, h_std], dim=-1)
        return h_pooled, attn_weights.squeeze(-1)


class IQARegressor(nn.Module):
    def __init__(self, input_dim=2304, hidden_dim=512, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 4),
            nn.GELU(),
            nn.Linear(hidden_dim // 4, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


class QFormerIQAEvaluator(nn.Module):
    def __init__(self, device, ckpt_path):
        super().__init__()
        self.device = device
        print(f"Loading BLIP-2 Q-Former on {device}...", flush=True)
        blip2_model, _, _ = load_model_and_preprocess(
            name="blip2_feature_extractor",
            model_type="pretrain",
            is_eval=True,
            device=device,
        )
        self.qformer = blip2_model.to(device)
        self.pooler = MultiHeadAttentivePooling(query_dim=768, hidden_dim=256).to(device)
        self.regressor = IQARegressor(input_dim=2304, hidden_dim=512).to(device)

        print(f"Loading checkpoint from {ckpt_path}...", flush=True)
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        self.qformer.Qformer.load_state_dict(ckpt["qformer"])
        if "query_tokens" in ckpt:
            self.qformer.query_tokens.data.copy_(ckpt["query_tokens"].to(device))
        self.pooler.load_state_dict(ckpt["pooler"])
        self.regressor.load_state_dict(ckpt["regressor"])
        print(
            f"✓ Loaded checkpoint (Epoch {ckpt.get('epoch', '?')}, "
            f"Val SRCC={ckpt.get('best_srcc', 0.0):.4f}, Val PLCC={ckpt.get('best_plcc', 0.0):.4f})",
            flush=True,
        )

    @torch.no_grad()
    def forward(self, images):
        B = images.size(0)
        with self.qformer.maybe_autocast():
            image_embeds = self.qformer.ln_vision(self.qformer.visual_encoder(images))
        image_embeds = image_embeds.float()
        image_atts = torch.ones(image_embeds.size()[:-1], dtype=torch.long, device=self.device)

        query_tokens = self.qformer.query_tokens.expand(B, -1, -1)
        query_output = self.qformer.Qformer.bert(
            query_embeds=query_tokens,
            encoder_hidden_states=image_embeds,
            encoder_attention_mask=image_atts,
            return_dict=True,
        )
        mm_query_embeds = query_output.last_hidden_state[:, : query_tokens.size(1), :]
        h_pooled, _ = self.pooler(mm_query_embeds)
        preds = self.regressor(h_pooled)
        return preds


# ─────────────────────────────────────────────────────────────
# 3. DATASET
# ─────────────────────────────────────────────────────────────
IMAGE_TF = transforms.Compose([
    transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.48145466, 0.4578275, 0.40821073),
        std=(0.26862954, 0.26130258, 0.27577711),
    ),
])


class CrossDatasetIQA(Dataset):
    def __init__(self, csv_path, img_roots):
        df = pd.read_csv(csv_path)
        df.columns = df.columns.str.strip()
        df = df.dropna(subset=["gt_score"]).reset_index(drop=True)

        if isinstance(img_roots, str):
            img_roots = [img_roots]
        self.img_roots = img_roots

        total_before = len(df)

        def _resolve(img_name):
            name_str = str(img_name).strip()
            base_name = os.path.basename(name_str)
            for root in self.img_roots:
                if not os.path.exists(root):
                    continue
                for candidate in [
                    os.path.join(root, name_str),
                    os.path.join(root, base_name),
                    os.path.join(root, "images", name_str),
                    os.path.join(root, "images", base_name),
                    os.path.join(root, "train", name_str),
                    os.path.join(root, "train", base_name),
                ]:
                    if os.path.exists(candidate):
                        return candidate
            return None

        df["_resolved_path"] = df["image_name"].apply(_resolve)
        df = df[df["_resolved_path"].notna()].reset_index(drop=True)
        skipped = total_before - len(df)
        if skipped > 0:
            print(f"    [INFO] Resolved {len(df)}/{total_before} images (skipped {skipped} missing)", flush=True)
        else:
            print(f"    [INFO] Resolved all {len(df)}/{total_before} images", flush=True)
        self.df = df

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        path = row["_resolved_path"]
        try:
            image = IMAGE_TF(Image.open(path).convert("RGB"))
        except Exception:
            image = torch.zeros(3, 224, 224)
        gt = torch.tensor(float(row["gt_score"]), dtype=torch.float32)
        return {
            "image": image,
            "image_name": str(row["image_name"]),
            "gt_score": gt,
        }


def collate_fn(batch):
    return {
        "images": torch.stack([b["image"] for b in batch]),
        "image_names": [b["image_name"] for b in batch],
        "gt_scores": torch.stack([b["gt_score"] for b in batch]),
    }


# ─────────────────────────────────────────────────────────────
# 4. BENCHMARK CONFIGURATION
# ─────────────────────────────────────────────────────────────
EVALMI_SPLIT_DIR = "/home/ovais/QFormer_IQA_TTA/Evalmi_new"
EVALMI_IMG_ROOT = "/home/ovais/EvalMi-50K/AIGI2025"
SPLIT_BASE = "/home/ovais/QFormer_IQA_TTA/evaluation/cross_database/important split files"
REMOTE_DATASET_BASE = "/home/ovais/QFormer_IQA_TTA/remote_mirror/media/parth/021f75bf-bae8-49ef-86a5-28ca19171835/parth/dataset"

DATASETS = {
    "AGHI-QA": {
        "csv": f"{SPLIT_BASE}/AGHI-QA/aghiqa_test_full_gen_responses_PT1.csv",
        "img_roots": [
            "/home/ovais/dataset_extract/AGHI-QA/images/images",
            f"{REMOTE_DATASET_BASE}/AGHI-QA/images/images",
        ],
    },
    "A20K": {
        "csv": f"{SPLIT_BASE}/A20K_new/A20k_test_full_PT1_normalized.csv",
        "img_roots": [
            f"{REMOTE_DATASET_BASE}/agiqa-20k/AIGCQA-30K-Image/train",
            "/home/ovais/dataset_extract/A20K",
        ],
    },
    "Q-Eval": {
        "csv": f"{SPLIT_BASE}/QEval_new/qeval_test_full_gen_responses_PT1_normalized.csv",
        "img_roots": [
            f"{REMOTE_DATASET_BASE}/Q-Eval-100K",
            "/home/ovais/dataset_extract/Q-Eval/Q-Eval-100K",
        ],
    },
    "EvalMI-Test": {
        "csv": f"{EVALMI_SPLIT_DIR}/evalmi_test_full_gen_responses_PT1.csv",
        "img_roots": [EVALMI_IMG_ROOT],
    },
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ckpt",
        type=str,
        default="/home/ovais/QFormer_IQA_TTA/checkpoints/qformer_lora_2b/best_qformer_lora_2b.pt",
    )
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument(
        "--out_dir",
        type=str,
        default="/home/ovais/QFormer_IQA_TTA/checkpoints/qformer_lora_2b/cross_eval",
    )
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    evaluator = QFormerIQAEvaluator(device=device, ckpt_path=args.ckpt)
    evaluator.eval()

    summary_results = {}

    for name, cfg in DATASETS.items():
        print(f"\n{'='*60}\nEvaluating Dataset: {name}\nCSV: {cfg['csv']}\n{'='*60}", flush=True)
        if not os.path.exists(cfg["csv"]):
            print(f"  [WARN] CSV not found: {cfg['csv']}, skipping.", flush=True)
            continue

        ds = CrossDatasetIQA(csv_path=cfg["csv"], img_roots=cfg["img_roots"])
        if len(ds) == 0:
            print(f"  [WARN] 0 valid images found for {name}, skipping.", flush=True)
            continue

        loader = DataLoader(
            ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=4,
            pin_memory=True,
            collate_fn=collate_fn,
        )

        all_preds, all_gts, all_names = [], [], []
        for batch in tqdm(loader, desc=f"Eval {name}"):
            imgs = batch["images"].to(device, non_blocking=True)
            preds = evaluator(imgs)
            all_preds.extend(preds.cpu().tolist())
            all_gts.extend(batch["gt_scores"].tolist())
            all_names.extend(batch["image_names"])

        metrics = compute_metrics(all_preds, all_gts)
        summary_results[name] = metrics

        print(
            f"★ [{name}] (N={metrics['N']}) -> "
            f"SRCC: {metrics['SRCC']:.4f} | PLCC: {metrics['PLCC']:.4f} | "
            f"MSE: {metrics['MSE']:.4f} | MAE: {metrics['MAE']:.4f}",
            flush=True,
        )

        pred_df = pd.DataFrame({
            "image_name": all_names,
            "gt_score": all_gts,
            "pred_score": all_preds,
        })
        pred_csv = os.path.join(args.out_dir, f"preds_{name}.csv")
        pred_df.to_csv(pred_csv, index=False)

    summary_json = os.path.join(args.out_dir, "cross_dataset_summary.json")
    with open(summary_json, "w") as f:
        json.dump(summary_results, f, indent=4)

    print(f"\n{'='*70}")
    print("  FINAL CROSS-DATASET ZERO-SHOT SUMMARY (QFormer + 2B LoRA Dual-Head)")
    print(f"{'='*70}")
    print(f"{'Dataset':<16} {'N':<8} {'SRCC':<10} {'PLCC':<10} {'MSE':<10} {'MAE':<10}")
    print(f"{'-'*70}")
    for name, m in summary_results.items():
        print(f"{name:<16} {m['N']:<8} {m['SRCC']:<10.4f} {m['PLCC']:<10.4f} {m['MSE']:<10.4f} {m['MAE']:<10.4f}")
    print(f"{'='*70}")
    print(f"Saved summary JSON to: {summary_json}", flush=True)


if __name__ == "__main__":
    main()
