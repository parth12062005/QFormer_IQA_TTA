#!/usr/bin/env python3
"""
Unified Multi-Layer AE-50 + ITC + Norm-Stabilized Attentive-Ranking Q-Former Trainer
(MAR-TTA Unified Architecture)

Combines all winning mechanisms discovered across our experimental audit into ONE model:
  1. Frozen EVA-CLIP ViT-g/14 + Trainable 12-Layer Q-Former + 32 Trainable Query Tokens
     (with explicit prompt cross-attention and query_tokens included in optimizer).
  2. Norm-Stabilized Multi-Head Attentive Pooling ([AttPool(LN(q)), MeanPool(LN(q))] -> 1536D)
     + 3-Layer IQA Regressor trained with MSE + Pairwise Ranking Loss (eliminating StdPool norm drift).
  3. Simultaneous Dual-Layer AE-50 Description Heads:
     - Layer 4 SharedAttentionDescriptionHeads (local structural/human defects: AGHI-QA, A20K)
     - Layer 10 SharedAttentionDescriptionHeads (deep semantic abstractions: Q-Eval)
  4. Unimodal Text Branch + Explicit Pretraining ITC Contrastive Alignment in BLIP-2 256D text_proj space.
  5. 100% Valid AE-50 Supervision (filtered to images with verified 4x50D AE-50 target embeddings).
  6. Post-Training Zero-Shot & MAR-TTA Evaluation on the 4 Diagnostic Samples + 4 Benchmarks.
"""

import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["WANDB_MODE"] = "offline"

import sys
import copy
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

import wandb
from lavis.models import load_model_and_preprocess

# ─────────────────────────────────────────────────────────────
# 1. CONFIG & CLI ARGUMENTS
# ─────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description="Train Unified MAR-QFormer")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--epochs", type=int, default=10)
parser.add_argument("--batch_size", type=int, default=16)
parser.add_argument("--lr", type=float, default=1e-4)
parser.add_argument("--sample_n", type=int, default=10000, help="Number of AE-50 verified train samples (max 12832)")
parser.add_argument("--lambda_rank", type=float, default=0.5)
parser.add_argument("--lambda_aux", type=float, default=0.5)
parser.add_argument("--lambda_itc", type=float, default=0.2)
parser.add_argument("--eval_only", action="store_true", help="Skip training and run ZS + MAR-TTA eval on saved best checkpoint")
args = parser.parse_args()

SEED = args.seed
NUM_EPOCHS = args.epochs
BATCH_SIZE = args.batch_size
LR = args.lr
EVA_CLIP_DIM = 50
QFORMER_DIM = 768
TAP_LAYER_EARLY = 4
TAP_LAYER_DEEP = 10

EMBEDDINGS_PT = "/home/ovais/xaigd_work/evalmi_10_samples/linear50/evalmi_20k_4desc_linear50_embeddings.pt"
CROSS_EMBEDDINGS_PT = "/home/ovais/QFormer_IQA_TTA/checkpoints/cross_dataset_4desc/cross_datasets_4desc_linear50.pt"

EVALMI_SPLIT_DIR = "/home/ovais/QFormer_IQA_TTA/Evalmi_new"
EVALMI_IMG_ROOT = "/home/ovais/EvalMi-50K/AIGI2025"

SPLIT_BASE = "/home/ovais/QFormer_IQA_TTA/evaluation/cross_database/important split files"
DATASET_BASE = "/home/ovais/QFormer_IQA_TTA/remote_mirror/media/parth/021f75bf-bae8-49ef-86a5-28ca19171835/parth/dataset"
AGHI_IMG_ROOT = "/home/ovais/dataset_extract/AGHI-QA/images/images"

OUT_DIR = f"/home/ovais/QFormer_IQA_TTA/checkpoints/mar_unified_seed{SEED}"
os.makedirs(OUT_DIR, exist_ok=True)
CKPT_PATH = os.path.join(OUT_DIR, "best_mar_unified.pth")


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


set_seed(SEED)


# ─────────────────────────────────────────────────────────────
# 2. METRICS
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


def compute_srcc_plcc(preds, gts):
    x, y = np.asarray(preds, dtype=np.float64).flatten(), np.asarray(gts, dtype=np.float64).flatten()
    rx, ry = rankdata_numpy(x), rankdata_numpy(y)
    rx, ry = rx - rx.mean(), ry - ry.mean()
    d_s = np.sqrt(np.sum(rx ** 2) * np.sum(ry ** 2))
    srcc = float(np.sum(rx * ry) / d_s) if d_s > 0 else 0.0

    vx, vy = x - x.mean(), y - y.mean()
    d_p = np.sqrt(np.sum(vx ** 2) * np.sum(vy ** 2))
    plcc = float(np.sum(vx * vy) / d_p) if d_p > 0 else 0.0
    return srcc, plcc


# ─────────────────────────────────────────────────────────────
# 3. DATASET
# ─────────────────────────────────────────────────────────────
class MARQualityDataset(Dataset):
    def __init__(
        self,
        img_root,
        csv_path=None,
        df=None,
        embeddings_dict=None,
        require_emb=False,
        img_col="image_name",
        prompt_col="prompt",
        desc_col="gen_answer",
        score_col="gt_score",
        sample_n=None,
        head_n=None,
    ):
        assert (csv_path is not None) ^ (df is not None)
        self.df = pd.read_csv(csv_path) if csv_path is not None else df.reset_index(drop=True)
        self.df.columns = self.df.columns.str.strip()
        self.df = self.df.dropna(subset=[score_col]).reset_index(drop=True)

        if require_emb and embeddings_dict is not None:
            before_n = len(self.df)
            self.df = self.df[self.df[img_col].astype(str).isin(embeddings_dict)].reset_index(drop=True)
            print(f"  [Dataset] Filtered to verified AE-50 embeddings: {len(self.df):,} / {before_n:,}")

        if sample_n and len(self.df) > sample_n:
            self.df = self.df.sample(n=sample_n, random_state=SEED).reset_index(drop=True)
        if head_n and len(self.df) > head_n:
            self.df = self.df.head(head_n).reset_index(drop=True)

        if prompt_col in self.df.columns:
            self.df[prompt_col] = self.df[prompt_col].fillna("")
        else:
            self.df[prompt_col] = ""

        if desc_col in self.df.columns:
            self.df[desc_col] = self.df[desc_col].fillna("")
        else:
            self.df[desc_col] = ""

        self.img_root = img_root
        self.img_col = img_col
        self.prompt_col = prompt_col
        self.desc_col = desc_col
        self.score_col = score_col
        self.embeddings_dict = embeddings_dict
        self.skip_pil = False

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

    def _resolve_path(self, img_name):
        p = os.path.join(self.img_root, img_name)
        if os.path.exists(p):
            return p
        fb = os.path.join(self.img_root, os.path.basename(img_name))
        if os.path.exists(fb):
            return fb
        for sub in ["train", "val", "test", "images"]:
            sf = os.path.join(self.img_root, sub, os.path.basename(img_name))
            if os.path.exists(sf):
                return sf
        return p

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_name = str(row[self.img_col])
        if self.skip_pil:
            image = torch.empty(1, dtype=torch.float32)
        else:
            image_path = self._resolve_path(img_name)
            image = self.image_tf(Image.open(image_path).convert("RGB"))
        gt = torch.tensor(float(row[self.score_col]), dtype=torch.float32)

        has_emb = False
        desc_emb = torch.zeros(4, EVA_CLIP_DIM, dtype=torch.float32)
        if self.embeddings_dict is not None and img_name in self.embeddings_dict:
            desc_emb = self.embeddings_dict[img_name].float()
            has_emb = bool(desc_emb.abs().sum().item() > 1e-6)

        return {
            "image": image,
            "prompt": str(row[self.prompt_col]),
            "description": str(row[self.desc_col]),
            "image_name": img_name,
            "gt_score": gt,
            "desc_embeddings": desc_emb,
            "has_emb": torch.tensor(has_emb, dtype=torch.bool),
        }


def collate_fn(batch):
    return {
        "images": torch.stack([b["image"] for b in batch]),
        "prompts": [b["prompt"] for b in batch],
        "descs": [b["description"] for b in batch],
        "image_names": [b["image_name"] for b in batch],
        "gt_scores": torch.stack([b["gt_score"] for b in batch]),
        "desc_embeddings": torch.stack([b["desc_embeddings"] for b in batch]),
        "has_emb": torch.stack([b["has_emb"] for b in batch]),
    }


# ─────────────────────────────────────────────────────────────
# 4. UNIFIED MODEL COMPONENTS
# ─────────────────────────────────────────────────────────────
class NormStabilizedAttentivePooling(nn.Module):
    """
    Applies per-token LayerNorm to the 32 Q-Former queries BEFORE attentive + mean pooling.
    Eliminates the StdPool norm-inflation drift discovered during TTA while preserving
    attentive query weighting ([AttPool(768), MeanPool(768)] -> 1536D).
    """
    def __init__(self, query_dim=QFORMER_DIM, hidden_dim=256):
        super().__init__()
        self.token_ln = nn.LayerNorm(query_dim)
        self.attn_net = nn.Sequential(
            nn.Linear(query_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1, bias=False),
        )

    def forward(self, queries):
        # queries: [B, 32, 768]
        q_norm = self.token_ln(queries)
        attn_logits = self.attn_net(q_norm)              # [B, 32, 1]
        attn_weights = F.softmax(attn_logits, dim=1)     # [B, 32, 1]
        h_att = torch.sum(attn_weights * q_norm, dim=1)  # [B, 768]
        h_mean = q_norm.mean(dim=1)                      # [B, 768]
        h_pooled = torch.cat([h_att, h_mean], dim=-1)    # [B, 1536]
        return h_pooled, attn_weights.squeeze(-1)


class IQARegressor(nn.Module):
    """3-layer MLP with LayerNorm & GELU mapping 1536D pooled queries -> scalar MOS."""
    def __init__(self, input_dim=1536, hidden_dim=512, dropout=0.1):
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


class TextRegressor(nn.Module):
    """Unimodal text branch regressor (256D -> 128D -> 1)."""
    def __init__(self, in_dim=256, hid_dim=128, out_dim=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hid_dim),
            nn.ReLU(),
            nn.Linear(hid_dim, out_dim),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


class PairwiseRankingLoss(nn.Module):
    """Directly optimizes monotonic rank ordering within each mini-batch for higher SRCC."""
    def __init__(self, margin=0.05):
        super().__init__()
        self.margin = margin

    def forward(self, preds, targets):
        diff_targets = targets.unsqueeze(1) - targets.unsqueeze(0)
        diff_preds = preds.unsqueeze(1) - preds.unsqueeze(0)
        target_sign = torch.sign(diff_targets)
        mask = (target_sign != 0).float()
        loss_matrix = F.relu(-target_sign * diff_preds + self.margin) * mask
        num_pairs = mask.sum()
        if num_pairs > 0:
            return loss_matrix.sum() / num_pairs
        return torch.tensor(0.0, device=preds.device)


class SharedAttentionDescriptionHeads(nn.Module):
    """Shared 8-head MHA + 4 aspect linear heads: [B, 32, 768] -> [B, 4, 50]."""
    def __init__(self, in_dim=QFORMER_DIM, out_dim=EVA_CLIP_DIM, num_heads=8):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(1, 4, in_dim))
        self.mha = nn.MultiheadAttention(embed_dim=in_dim, num_heads=num_heads, batch_first=True)
        self.head_technical = nn.Linear(in_dim, out_dim)
        self.head_aesthetics = nn.Linear(in_dim, out_dim)
        self.head_naturalness = nn.Linear(in_dim, out_dim)
        self.head_defects = nn.Linear(in_dim, out_dim)

    def forward(self, x):
        q = self.queries.expand(x.size(0), -1, -1)
        attn_out, _ = self.mha(query=q, key=x, value=x)
        return torch.stack([
            self.head_technical(attn_out[:, 0, :]),
            self.head_aesthetics(attn_out[:, 1, :]),
            self.head_naturalness(attn_out[:, 2, :]),
            self.head_defects(attn_out[:, 3, :]),
        ], dim=1)  # [B, 4, 50]


class UnifiedMARQFormer(nn.Module):
    """
    Unified Q-Former simultaneously tapping BERT Layer 4 and BERT Layer 10,
    with Norm-Stabilized Attentive Pooling, Unimodal Text Branch, and 256D ITC Projection.
    """
    def __init__(self, device, tap_early=TAP_LAYER_EARLY, tap_deep=TAP_LAYER_DEEP):
        super().__init__()
        model, _, _ = load_model_and_preprocess(
            name="blip2_feature_extractor",
            model_type="pretrain",
            is_eval=False,
            device=device,
        )
        self.model = model.to(device)
        self.device = device
        self.tap_early = tap_early
        self.tap_deep = tap_deep
        self.vit_cache = {}

        self._inter_early = None
        self._inter_deep = None

        self.model.Qformer.bert.encoder.layer[tap_early - 1].register_forward_hook(self._hook_early)
        self.model.Qformer.bert.encoder.layer[tap_deep - 1].register_forward_hook(self._hook_deep)

        text_dim = getattr(self.model.text_proj, "out_features", 256)
        self.pooler = NormStabilizedAttentivePooling(QFORMER_DIM, 256).to(device)
        self.regressor_mm = IQARegressor(1536, 512, dropout=0.1).to(device)
        self.regressor_text = TextRegressor(text_dim, 128).to(device)

        self.desc_heads_l4 = SharedAttentionDescriptionHeads(QFORMER_DIM, EVA_CLIP_DIM).to(device)
        self.desc_heads_l10 = SharedAttentionDescriptionHeads(QFORMER_DIM, EVA_CLIP_DIM).to(device)

    def _hook_early(self, module, inp, out):
        self._inter_early = out[0]

    def _hook_deep(self, module, inp, out):
        self._inter_deep = out[0]

    def extract_visual_features(self, images, image_names=None, use_cache=False):
        if use_cache and image_names is not None and all(nm in self.vit_cache for nm in image_names):
            img_emb = torch.stack([self.vit_cache[nm] for nm in image_names], dim=0).to(
                self.device, dtype=torch.float32, non_blocking=True
            )
            img_atts = torch.ones(img_emb.size()[:-1], dtype=torch.long, device=self.device)
            return img_emb, img_atts

        images = images.to(self.device, non_blocking=True)
        with torch.no_grad():
            with self.model.maybe_autocast():
                img_emb = self.model.ln_vision(self.model.visual_encoder(images))
            if use_cache and image_names is not None:
                img_emb_half = img_emb.half().cpu()
                for i, nm in enumerate(image_names):
                    self.vit_cache[nm] = img_emb_half[i]
            img_emb = img_emb.float()
            img_atts = torch.ones(img_emb.size()[:-1], dtype=torch.long, device=self.device)
        return img_emb, img_atts

    def forward_from_img_emb(self, img_emb, img_atts, prompts, descs=None):
        B = img_emb.size(0)
        query_tokens = self.model.query_tokens.expand(B, -1, -1)

        # Optional Unimodal Text Pass (for training & ITC TTA)
        text_feat = None
        if descs is not None:
            tok_d = self.model.tokenizer(
                descs, return_tensors="pt", padding=True, truncation=True, max_length=512
            ).to(self.device)
            t_out = self.model.Qformer.bert(
                tok_d.input_ids, attention_mask=tok_d.attention_mask, return_dict=True
            )
            text_feat = self.model.text_proj(t_out.last_hidden_state[:, 0, :]).float()

        # Multimodal Pass (32 Query Tokens + Prompt Cross-Attending to ViT Features)
        tok_p = self.model.tokenizer(
            prompts, return_tensors="pt", padding=True, truncation=True, max_length=128
        ).to(self.device)
        q_atts = torch.ones(query_tokens.size()[:-1], dtype=torch.long, device=self.device)
        mm_mask = torch.cat([q_atts, tok_p.attention_mask], dim=1)

        mm_out = self.model.Qformer.bert(
            tok_p.input_ids,
            query_embeds=query_tokens,
            attention_mask=mm_mask,
            encoder_hidden_states=img_emb,
            encoder_attention_mask=img_atts,
            return_dict=True,
        )

        n_q = query_tokens.size(1)
        mm_q = mm_out.last_hidden_state[:, :n_q, :].float()           # [B, 32, 768]
        mm_mean = mm_q.mean(dim=1)                                    # [B, 768]
        mm_proj = self.model.text_proj(mm_mean).float()               # [B, 256]

        inter_q4 = self._inter_early[:, :n_q, :].float()              # [B, 32, 768]
        inter_q10 = self._inter_deep[:, :n_q, :].float()              # [B, 32, 768]

        h_pooled, attn_weights = self.pooler(mm_q)                    # [B, 1536], [B, 32]
        pred_mm = self.regressor_mm(h_pooled)                         # [B]
        pred_text = self.regressor_text(text_feat) if text_feat is not None else None

        pred_embs_l4 = self.desc_heads_l4(inter_q4)                   # [B, 4, 50]
        pred_embs_l10 = self.desc_heads_l10(inter_q10)                # [B, 4, 50]

        return {
            "pred_mm": pred_mm,
            "pred_text": pred_text,
            "text_feat": text_feat,
            "mm_mean": mm_mean,
            "mm_proj": mm_proj,
            "mm_q": mm_q,
            "inter_q4": inter_q4,
            "inter_q10": inter_q10,
            "pred_embs_l4": pred_embs_l4,
            "pred_embs_l10": pred_embs_l10,
            "attn_weights": attn_weights,
        }

    def forward(self, images, prompts, descs=None, image_names=None, use_cache=False):
        img_emb, img_atts = self.extract_visual_features(images, image_names=image_names, use_cache=use_cache)
        return self.forward_from_img_emb(img_emb, img_atts, prompts, descs)


# ─────────────────────────────────────────────────────────────
# 5. TRAINING & VALIDATION LOOPS
# ─────────────────────────────────────────────────────────────
def compute_aux_cosine_loss(pred_embs, tgt_embs, has_emb_mask, cos_loss_fn):
    if not has_emb_mask.any():
        return torch.tensor(0.0, device=pred_embs.device)
    p_valid = pred_embs[has_emb_mask].reshape(-1, EVA_CLIP_DIM)
    t_valid = tgt_embs[has_emb_mask].reshape(-1, EVA_CLIP_DIM)
    ones = torch.ones(p_valid.size(0), device=pred_embs.device)
    return cos_loss_fn(p_valid, t_valid, ones)


def train_one_epoch(model, loader, optimizer, mse_loss, rank_loss, cos_loss, epoch, device):
    model.train()
    # Keep visual encoder in eval mode
    model.model.visual_encoder.eval()

    tot_loss = tot_mse = tot_rank = tot_aux4 = tot_aux10 = tot_itc = 0.0
    steps = 0

    pbar = tqdm(
        loader,
        total=len(loader),
        desc=f"Epoch {epoch + 1}/{NUM_EPOCHS} [Train]",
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

        # 1. Score Regression + Pairwise Ranking Loss
        loss_mse_mm = mse_loss(out["pred_mm"], gt)
        loss_mse_txt = mse_loss(out["pred_text"], gt)
        loss_mse = loss_mse_mm + 0.5 * loss_mse_txt
        loss_rank = rank_loss(out["pred_mm"], gt)

        # 2. Multi-Layer AE-50 4-Aspect Cosine Losses (Layer 4 & Layer 10)
        loss_aux_l4 = compute_aux_cosine_loss(out["pred_embs_l4"], tgt_embs, has_emb, cos_loss)
        loss_aux_l10 = compute_aux_cosine_loss(out["pred_embs_l10"], tgt_embs, has_emb, cos_loss)
        loss_aux = 0.5 * (loss_aux_l4 + loss_aux_l10)

        # 3. Explicit 256D ITC Alignment Loss (vision+prompt vs unimodal description)
        mm_norm = F.normalize(out["mm_proj"], dim=-1)
        txt_norm = F.normalize(out["text_feat"].detach(), dim=-1)
        loss_itc = (1.0 - (mm_norm * txt_norm).sum(dim=-1)).mean()

        loss = (
            loss_mse
            + args.lambda_rank * loss_rank
            + args.lambda_aux * loss_aux
            + args.lambda_itc * loss_itc
        )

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
        tot_itc += loss_itc.item()
        steps += 1

        pbar.set_postfix({
            "loss": f"{loss.item():.4f}",
            "mse": f"{loss_mse_mm.item():.4f}",
            "rnk": f"{loss_rank.item():.4f}",
            "a4": f"{loss_aux_l4.item():.3f}",
            "a10": f"{loss_aux_l10.item():.3f}",
            "itc": f"{loss_itc.item():.3f}",
        })

    n = max(1, steps)
    return {
        "loss": tot_loss / n,
        "mse": tot_mse / n,
        "rank": tot_rank / n,
        "aux_l4": tot_aux4 / n,
        "aux_l10": tot_aux10 / n,
        "itc": tot_itc / n,
    }


@torch.no_grad()
def evaluate_zero_shot(model, loader, device, desc_tag="Val"):
    model.eval()
    preds, gts = [], []
    cos_loss_fn = nn.CosineEmbeddingLoss(reduction="mean")
    tot_aux4 = tot_aux10 = 0.0
    aux_steps = 0

    for batch in tqdm(loader, total=len(loader), desc=desc_tag, bar_format="{l_bar}{bar:25}{r_bar}"):
        imgs = batch["images"]
        prompts = batch["prompts"]
        img_names = batch["image_names"]
        gt = batch["gt_scores"].to(device)
        tgt_embs = batch["desc_embeddings"].to(device)
        has_emb = batch["has_emb"].to(device)

        out = model(imgs, prompts, descs=None, image_names=img_names, use_cache=True)
        preds.append(out["pred_mm"].cpu())
        gts.append(gt.cpu())

        if has_emb.any():
            tot_aux4 += compute_aux_cosine_loss(out["pred_embs_l4"], tgt_embs, has_emb, cos_loss_fn).item()
            tot_aux10 += compute_aux_cosine_loss(out["pred_embs_l10"], tgt_embs, has_emb, cos_loss_fn).item()
            aux_steps += 1

    preds_np = torch.cat(preds).numpy()
    gts_np = torch.cat(gts).numpy()
    srcc, plcc = compute_srcc_plcc(preds_np, gts_np)
    mse = float(np.mean((preds_np - gts_np) ** 2))
    aux4 = tot_aux4 / max(1, aux_steps)
    aux10 = tot_aux10 / max(1, aux_steps)
    return {
        "srcc": srcc,
        "plcc": plcc,
        "mse": mse,
        "aux_l4": aux4,
        "aux_l10": aux10,
        "preds": preds_np,
        "gts": gts_np,
    }


# ─────────────────────────────────────────────────────────────
# 6. UNIFIED MAR-TTA ENGINE (SINGLE-CHECKPOINT)
# ─────────────────────────────────────────────────────────────
def build_ae50_prototype_gallery(emb_dict, train_csv_path, device):
    df = pd.read_csv(train_csv_path)
    df.columns = df.columns.str.strip()
    df = df.dropna(subset=["gt_score"]).reset_index(drop=True)

    vecs, scores = [], []
    for _, row in df.iterrows():
        nm = str(row["image_name"])
        if nm in emb_dict:
            emb = emb_dict[nm].float()
            if emb.abs().sum().item() > 1e-6:
                v = F.normalize(emb, dim=-1).reshape(-1)
                v = F.normalize(v, dim=-1)
                vecs.append(v)
                scores.append(float(row["gt_score"]))
    gallery_mat = torch.stack(vecs, dim=0).to(device)
    gallery_scores = torch.tensor(scores, dtype=torch.float32, device=device)
    return gallery_mat, gallery_scores


def retrieve_prototype_mos(tgt_emb_batch, gallery_mat, gallery_scores, top_k=15, temp=0.05):
    B = tgt_emb_batch.size(0)
    has_valid = tgt_emb_batch.abs().sum(dim=(1, 2)) > 1e-6
    q = F.normalize(tgt_emb_batch, dim=-1).reshape(B, -1)
    q = F.normalize(q, dim=-1)
    sims = torch.matmul(q, gallery_mat.T)
    top_vals, top_idx = torch.topk(sims, k=top_k, dim=-1)
    weights = F.softmax(top_vals / temp, dim=-1)
    ret_scores = torch.sum(weights * gallery_scores[top_idx], dim=-1)
    return ret_scores, has_valid


def configure_tta_params(model):
    for p in model.parameters():
        p.requires_grad = False
    params = [model.model.query_tokens]
    model.model.query_tokens.requires_grad = True
    for name, module in model.model.Qformer.named_modules():
        if isinstance(module, nn.LayerNorm):
            for p in module.parameters():
                p.requires_grad = True
                params.append(p)
    return params


def snapshot_tta_state(model):
    q_snap = model.model.query_tokens.detach().clone()
    ln_snap = {}
    for name, module in model.model.Qformer.named_modules():
        if isinstance(module, nn.LayerNorm):
            ln_snap[name] = {
                "w": module.weight.detach().clone(),
                "b": module.bias.detach().clone(),
            }
    return q_snap, ln_snap


def restore_tta_state(model, q_snap, ln_snap):
    with torch.no_grad():
        model.model.query_tokens.copy_(q_snap)
        for name, module in model.model.Qformer.named_modules():
            if name in ln_snap:
                module.weight.copy_(ln_snap[name]["w"])
                module.bias.copy_(ln_snap[name]["b"])


def evaluate_unified_mar_tta(
    model,
    loader,
    gallery_mat,
    gallery_scores,
    device,
    steps=5,
    lr=1e-3,
    lambda_itc=0.5,
    gate_tau=0.35,
    gate_scale=0.30,
    ret_beta=0.10,
    desc_tag="MAR-TTA",
):
    model.eval()
    tta_params = configure_tta_params(model)
    q_snap, ln_snap = snapshot_tta_state(model)
    cos_loss_fn = nn.CosineEmbeddingLoss(reduction="mean")

    zs_preds, tta_pure_preds, tta_mar_preds, gts = [], [], [], []

    for batch in tqdm(loader, total=len(loader), desc=desc_tag, bar_format="{l_bar}{bar:25}{r_bar}"):
        imgs = batch["images"].to(device)
        prompts = batch["prompts"]
        descs = batch["descs"]
        gt = batch["gt_scores"].to(device)
        tgt_embs = batch["desc_embeddings"].to(device)
        has_emb = batch["has_emb"].to(device)

        # 1. Pre-extract frozen ViT features & zero-shot prediction
        with torch.no_grad():
            img_emb, img_atts = model.extract_visual_features(imgs)
            out_zs = model.forward_from_img_emb(img_emb, img_atts, prompts, descs)
            pred_zs = out_zs["pred_mm"]
            text_feat_fixed = F.normalize(out_zs["text_feat"].detach(), dim=-1)

            # Compute per-sample initial cosine discrepancy across Layer 4 & Layer 10
            p4_norm = F.normalize(out_zs["pred_embs_l4"], dim=-1)
            p10_norm = F.normalize(out_zs["pred_embs_l10"], dim=-1)
            t_norm = F.normalize(tgt_embs, dim=-1)
            d4 = (1.0 - (p4_norm * t_norm).sum(dim=-1)).mean(dim=-1)
            d10 = (1.0 - (p10_norm * t_norm).sum(dim=-1)).mean(dim=-1)
            disc_0 = 0.5 * (d4 + d10)
            disc_0 = torch.where(has_emb, disc_0, torch.zeros_like(disc_0))

            ret_mos, has_ret = retrieve_prototype_mos(tgt_embs, gallery_mat, gallery_scores)

        # 2. Episodic TTA Adaptation Loop (5 steps on query_tokens + LayerNorms)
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

        # 3. Adapted Prediction + OOD Discrepancy Gate + Retrieval Prior
        with torch.no_grad():
            out_tta = model.forward_from_img_emb(img_emb, img_atts, prompts, descs=None)
            pred_adapted = out_tta["pred_mm"]

            alpha_gate = torch.clamp((disc_0 - gate_tau) / gate_scale, min=0.0, max=1.0)
            pred_gated = (1.0 - alpha_gate) * pred_zs + alpha_gate * pred_adapted

            beta_vec = torch.where(
                has_ret,
                ret_beta * alpha_gate,
                torch.zeros_like(alpha_gate),
            )
            pred_mar = (1.0 - beta_vec) * pred_gated + beta_vec * ret_mos

        zs_preds.append(pred_zs.cpu())
        tta_pure_preds.append(pred_adapted.cpu())
        tta_mar_preds.append(pred_mar.cpu())
        gts.append(gt.cpu())

        # Episodic reset
        restore_tta_state(model, q_snap, ln_snap)

    zs_np = torch.cat(zs_preds).numpy()
    pure_np = torch.cat(tta_pure_preds).numpy()
    mar_np = torch.cat(tta_mar_preds).numpy()
    gts_np = torch.cat(gts).numpy()

    zs_srcc, zs_plcc = compute_srcc_plcc(zs_np, gts_np)
    pure_srcc, pure_plcc = compute_srcc_plcc(pure_np, gts_np)
    mar_srcc, mar_plcc = compute_srcc_plcc(mar_np, gts_np)

    return {
        "zs_srcc": zs_srcc,
        "zs_plcc": zs_plcc,
        "pure_tta_srcc": pure_srcc,
        "pure_tta_plcc": pure_plcc,
        "mar_tta_srcc": mar_srcc,
        "mar_tta_plcc": mar_plcc,
        "delta_pure_srcc": pure_srcc - zs_srcc,
        "delta_mar_srcc": mar_srcc - zs_srcc,
        "delta_mar_plcc": mar_plcc - zs_plcc,
    }


def evaluate_4_diagnostic_samples(model, cross_emb_dict, gallery_mat, gallery_scores, device):
    samples_spec = [
        {
            "id": "Sample 1 (A20K Low)",
            "dataset": "A20K",
            "image_name": "SD1.4_0453.png",
            "csv": f"{SPLIT_BASE}/A20K_new/A20k_test_full_PT1_normalized.csv",
            "img_root": f"{DATASET_BASE}/agiqa-20k/AIGCQA-30K-Image/train",
        },
        {
            "id": "Sample 2 (A20K High)",
            "dataset": "A20K",
            "image_name": "SDXL_Turbo_0778.png",
            "csv": f"{SPLIT_BASE}/A20K_new/A20k_test_full_PT1_normalized.csv",
            "img_root": f"{DATASET_BASE}/agiqa-20k/AIGCQA-30K-Image/train",
        },
        {
            "id": "Sample 3 (Q-Eval Median)",
            "dataset": "Q-Eval",
            "image_name": "Images/midjourney-en/00429.jpeg",
            "csv": f"{SPLIT_BASE}/QEval_new/qeval_test_full_gen_responses_PT1_normalized.csv",
            "img_root": f"{DATASET_BASE}/Q-Eval-100K",
        },
        {
            "id": "Sample 4 (AGHI-QA Cutout Mustache)",
            "dataset": "AGHI-QA",
            "image_name": "deepfly_214_一个留胡子的男人在咖啡店的真实照片。.png",
            "csv": f"{SPLIT_BASE}/AGHI-QA/aghiqa_test_full_gen_responses_PT1.csv",
            "img_root": AGHI_IMG_ROOT,
        },
    ]

    model.eval()
    tta_params = configure_tta_params(model)
    q_snap, ln_snap = snapshot_tta_state(model)
    cos_loss_fn = nn.CosineEmbeddingLoss(reduction="mean")

    results = []
    for sp in samples_spec:
        df = pd.read_csv(sp["csv"])
        df.columns = df.columns.str.strip()
        row_df = df[df["image_name"].astype(str) == sp["image_name"]].reset_index(drop=True)
        ds = MARQualityDataset(
            img_root=sp["img_root"], df=row_df, embeddings_dict=cross_emb_dict
        )
        item = collate_fn([ds[0]])
        imgs = item["images"].to(device)
        prompts = item["prompts"]
        descs = item["descs"]
        gt = float(item["gt_scores"][0].item())
        tgt_embs = item["desc_embeddings"].to(device)
        has_emb = item["has_emb"].to(device)

        with torch.no_grad():
            img_emb, img_atts = model.extract_visual_features(imgs)
            out_zs = model.forward_from_img_emb(img_emb, img_atts, prompts, descs)
            pred_zs = float(out_zs["pred_mm"][0].item())
            text_feat_fixed = F.normalize(out_zs["text_feat"].detach(), dim=-1)
            ret_mos_t, _ = retrieve_prototype_mos(tgt_embs, gallery_mat, gallery_scores)
            ret_mos = float(ret_mos_t[0].item())

        optimizer = torch.optim.AdamW(tta_params, lr=1e-3)
        for _ in range(5):
            optimizer.zero_grad()
            out_s = model.forward_from_img_emb(img_emb, img_atts, prompts, descs=None)
            loss_d4 = compute_aux_cosine_loss(out_s["pred_embs_l4"], tgt_embs, has_emb, cos_loss_fn)
            loss_d10 = compute_aux_cosine_loss(out_s["pred_embs_l10"], tgt_embs, has_emb, cos_loss_fn)
            loss_desc = 0.5 * (loss_d4 + loss_d10)
            mm_norm = F.normalize(out_s["mm_proj"], dim=-1)
            loss_itc = (1.0 - (mm_norm * text_feat_fixed).sum(dim=-1)).mean()
            loss = loss_desc + 0.5 * loss_itc
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            out_tta = model.forward_from_img_emb(img_emb, img_atts, prompts, descs=None)
            pred_pure = float(out_tta["pred_mm"][0].item())
            pred_mar = 0.85 * pred_pure + 0.15 * ret_mos

        restore_tta_state(model, q_snap, ln_snap)

        results.append({
            "id": sp["id"],
            "image_name": sp["image_name"],
            "gt": round(gt, 4),
            "ret_mos": round(ret_mos, 4),
            "zs_pred": round(pred_zs, 4),
            "pure_tta_pred": round(pred_pure, 4),
            "mar_tta_pred": round(pred_mar, 4),
            "zs_err": round(abs(pred_zs - gt), 4),
            "mar_err": round(abs(pred_mar - gt), 4),
        })
    return results


# ─────────────────────────────────────────────────────────────
# 7. MAIN ENTRYPOINT
# ─────────────────────────────────────────────────────────────
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'=' * 72}")
    print(f"  UNIFIED MAR-QFORMER TRAINING & BENCHMARKING")
    print(f"  Device: {device} | Seed: {SEED} | Epochs: {NUM_EPOCHS} | Batch Size: {BATCH_SIZE}")
    print(f"  Layers Tapped: L{TAP_LAYER_EARLY} + L{TAP_LAYER_DEEP} | AE-50 Dim: {EVA_CLIP_DIM}")
    print(f"{'=' * 72}\n")

    wandb.init(
        project="qformer-mar-unified",
        name=f"mar_unified_L4_L10_seed{SEED}",
        config=vars(args),
    )

    print("Loading EvalMI AE-50 description embeddings...")
    emb_dict = torch.load(EMBEDDINGS_PT, map_location="cpu")
    print(f"  Loaded {len(emb_dict):,} EvalMI AE-50 embeddings.")

    print("Loading Cross-Dataset AE-50 description embeddings...")
    cross_emb_dict = torch.load(CROSS_EMBEDDINGS_PT, map_location="cpu")
    print(f"  Loaded {len(cross_emb_dict):,} Cross-Dataset AE-50 embeddings.")

    # Initialize Unified Model
    model = UnifiedMARQFormer(device=device).to(device)

    # Freeze visual encoder, explicitly unfreeze query_tokens + QFormer + text_proj + all heads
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
    print(f"✓ Total trainable parameters: {sum(p.numel() for p in trainable_params):,}")
    print(f"✓ query_tokens requires_grad: {model.model.query_tokens.requires_grad}")

    if not args.eval_only:
        train_ds = MARQualityDataset(
            img_root=EVALMI_IMG_ROOT,
            csv_path=f"{EVALMI_SPLIT_DIR}/evalmi_train_full_gen_responses_PT1.csv",
            embeddings_dict=emb_dict,
            require_emb=True,
            sample_n=args.sample_n,
        )
        val_ds = MARQualityDataset(
            img_root=EVALMI_IMG_ROOT,
            csv_path=f"{EVALMI_SPLIT_DIR}/evalmi_val_full_gen_responses_PT1.csv",
            embeddings_dict=emb_dict,
            require_emb=True,
        )

        train_loader = DataLoader(
            train_ds,
            batch_size=BATCH_SIZE,
            shuffle=True,
            collate_fn=collate_fn,
            num_workers=4,
            pin_memory=True,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=BATCH_SIZE * 2,
            shuffle=False,
            collate_fn=collate_fn,
            num_workers=4,
            pin_memory=True,
        )

        mse_loss = nn.MSELoss()
        rank_loss = PairwiseRankingLoss(margin=0.05)
        cos_loss = nn.CosineEmbeddingLoss()

        optimizer = torch.optim.AdamW(trainable_params, lr=LR, weight_decay=1e-2)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=NUM_EPOCHS, eta_min=1e-6
        )

        best_srcc = -1.0
        history = []

        for epoch in range(NUM_EPOCHS):
            t0 = time.time()
            tr_metrics = train_one_epoch(
                model, train_loader, optimizer, mse_loss, rank_loss, cos_loss, epoch, device
            )
            val_metrics = evaluate_zero_shot(
                model, val_loader, device, desc_tag=f"Epoch {epoch + 1}/{NUM_EPOCHS} [Val]"
            )
            if epoch == 0:
                train_ds.skip_pil = True
                val_ds.skip_pil = True
                print(f"  ✓ Cached {len(model.vit_cache):,} ViT-g/14 embeddings in RAM (Epochs 2..{NUM_EPOCHS} will skip PIL & ViT!)")
            scheduler.step()
            elapsed = time.time() - t0
            eta = elapsed * (NUM_EPOCHS - epoch - 1)

            val_srcc = val_metrics["srcc"]
            val_plcc = val_metrics["plcc"]
            improved = ""
            if val_srcc > best_srcc:
                best_srcc = val_srcc
                improved = " ★ BEST"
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

            epoch_row = {
                "epoch": epoch + 1,
                "train_loss": round(tr_metrics["loss"], 5),
                "train_mse": round(tr_metrics["mse"], 5),
                "train_rank": round(tr_metrics["rank"], 5),
                "train_aux_l4": round(tr_metrics["aux_l4"], 4),
                "train_aux_l10": round(tr_metrics["aux_l10"], 4),
                "train_itc": round(tr_metrics["itc"], 4),
                "val_srcc": round(val_srcc, 4),
                "val_plcc": round(val_plcc, 4),
                "val_mse": round(val_metrics["mse"], 5),
                "val_aux_l4": round(val_metrics["aux_l4"], 4),
                "val_aux_l10": round(val_metrics["aux_l10"], 4),
                "best_srcc": round(best_srcc, 4),
                "elapsed_min": round(elapsed / 60.0, 2),
            }
            history.append(epoch_row)
            with open(os.path.join(OUT_DIR, "training_history.json"), "w") as f:
                json.dump(history, f, indent=2)

            wandb.log(epoch_row)

            print(f"\n{'=' * 72}")
            print(f"  Epoch {epoch + 1}/{NUM_EPOCHS}{improved}  ({elapsed / 60:.1f}m | ETA: {eta / 60:.1f}m)")
            print(f"{'─' * 72}")
            print(
                f"  Train -> Loss: {tr_metrics['loss']:.4f} | MSE: {tr_metrics['mse']:.4f} | "
                f"Rank: {tr_metrics['rank']:.4f} | AuxL4: {tr_metrics['aux_l4']:.4f} | "
                f"AuxL10: {tr_metrics['aux_l10']:.4f} | ITC: {tr_metrics['itc']:.4f}"
            )
            print(
                f"  Val   -> SRCC: {val_srcc:.4f} (Best: {best_srcc:.4f}) | PLCC: {val_plcc:.4f} | "
                f"MSE: {val_metrics['mse']:.4f} | AuxL4: {val_metrics['aux_l4']:.4f} | AuxL10: {val_metrics['aux_l10']:.4f}"
            )
            print(f"{'=' * 72}\n", flush=True)

    # ── Load Best Checkpoint for Comprehensive Zero-Shot & MAR-TTA Evaluation ──
    print(f"\nLoading best checkpoint from {CKPT_PATH} ...")
    ckpt = torch.load(CKPT_PATH, map_location=device)
    model.model.Qformer.load_state_dict(ckpt["qformer.Qformer"])
    model.model.query_tokens.data.copy_(ckpt["query_tokens"].to(device))
    model.model.text_proj.load_state_dict(ckpt["text_proj"])
    model.pooler.load_state_dict(ckpt["pooler"])
    model.regressor_mm.load_state_dict(ckpt["regressor_mm"])
    model.regressor_text.load_state_dict(ckpt["regressor_text"])
    model.desc_heads_l4.load_state_dict(ckpt["desc_heads_l4"])
    model.desc_heads_l10.load_state_dict(ckpt["desc_heads_l10"])
    print(f"✓ Loaded Best Epoch {ckpt['epoch']} (Val SRCC: {ckpt['best_srcc']:.4f}, Val PLCC: {ckpt['val_plcc']:.4f})")

    # Build AE-50 Prototype Gallery for MAR-TTA
    print("Building AE-50 Prototype Gallery from EvalMI Train...")
    gallery_mat, gallery_scores = build_ae50_prototype_gallery(
        emb_dict, f"{EVALMI_SPLIT_DIR}/evalmi_train_full_gen_responses_PT1.csv", device
    )
    print(f"✓ Gallery built: {gallery_mat.shape[0]:,} prototypes.")

    # 1. Evaluate 4 Cross-Dataset Diagnostic Samples
    print("\nEvaluating 4 Cross-Dataset Diagnostic Samples...")
    diag_results = evaluate_4_diagnostic_samples(model, cross_emb_dict, gallery_mat, gallery_scores, device)
    for r in diag_results:
        print(
            f"  [{r['id']}] GT={r['gt']:.4f} | Ret={r['ret_mos']:.4f} | "
            f"ZS={r['zs_pred']:.4f} (err={r['zs_err']:.4f}) -> MAR-TTA={r['mar_tta_pred']:.4f} (err={r['mar_err']:.4f})"
        )

    # 2. Evaluate Benchmarks (Zero-Shot + MAR-TTA)
    merged_emb = {}
    merged_emb.update(emb_dict)
    merged_emb.update(cross_emb_dict)

    # Prepare stratified 500 subsets for EvalMI-Test and Q-Eval (for fast TTA evaluation) + full AGHI-QA (800) & A20K (1320)
    df_evalmi_test = pd.read_csv(f"{EVALMI_SPLIT_DIR}/evalmi_test_full_gen_responses_PT1.csv")
    df_evalmi_test.columns = df_evalmi_test.columns.str.strip()
    df_evalmi_sub = df_evalmi_test[df_evalmi_test["image_name"].astype(str).isin(emb_dict)].head(500).reset_index(drop=True)

    df_a20k = pd.read_csv(f"{SPLIT_BASE}/A20K_new/A20k_test_full_PT1_normalized.csv")
    df_a20k.columns = df_a20k.columns.str.strip()
    a20k_root = f"{DATASET_BASE}/agiqa-20k/AIGCQA-30K-Image/train"
    df_a20k_valid = df_a20k[df_a20k["image_name"].apply(lambda x: os.path.exists(os.path.join(a20k_root, str(x))))].reset_index(drop=True)

    df_qeval = pd.read_csv(f"{SPLIT_BASE}/QEval_new/qeval_test_full_gen_responses_PT1_normalized.csv")
    df_qeval.columns = df_qeval.columns.str.strip()
    qeval_root = f"{DATASET_BASE}/Q-Eval-100K"
    df_qeval_valid = df_qeval[df_qeval["image_name"].apply(lambda x: os.path.exists(os.path.join(qeval_root, str(x))))].reset_index(drop=True)
    df_qeval_sub = df_qeval_valid.sample(n=500, random_state=42).reset_index(drop=True)

    df_aghi = pd.read_csv(f"{SPLIT_BASE}/AGHI-QA/aghiqa_test_full_gen_responses_PT1.csv")
    df_aghi.columns = df_aghi.columns.str.strip()

    benchmarks = [
        ("EvalMI-Test (500)", df_evalmi_sub, EVALMI_IMG_ROOT),
        ("AGHI-QA (Full 800)", df_aghi, AGHI_IMG_ROOT),
        ("AGIQA-20K (Full 1320)", df_a20k_valid, a20k_root),
        ("Q-Eval (Stratified 500)", df_qeval_sub, qeval_root),
    ]

    bench_summary = {}
    for b_name, b_df, b_root in benchmarks:
        print(f"\nRunning Unified Zero-Shot + MAR-TTA on {b_name} ({len(b_df)} images)...")
        b_ds = MARQualityDataset(img_root=b_root, df=b_df, embeddings_dict=merged_emb)
        b_loader = DataLoader(b_ds, batch_size=16, shuffle=False, collate_fn=collate_fn, num_workers=4)
        res = evaluate_unified_mar_tta(
            model, b_loader, gallery_mat, gallery_scores, device, desc_tag=b_name
        )
        bench_summary[b_name] = res
        print(
            f"  [{b_name}] ZS: {res['zs_srcc']:.4f} / {res['zs_plcc']:.4f} | "
            f"Pure TTA: {res['pure_tta_srcc']:.4f} / {res['pure_tta_plcc']:.4f} ({res['delta_pure_srcc']:+.4f}) | "
            f"MAR-TTA: {res['mar_tta_srcc']:.4f} / {res['mar_tta_plcc']:.4f} ({res['delta_mar_srcc']:+.4f} SRCC, {res['delta_mar_plcc']:+.4f} PLCC)"
        )

    final_output = {
        "best_epoch": ckpt["epoch"],
        "best_val_srcc": ckpt["best_srcc"],
        "best_val_plcc": ckpt["val_plcc"],
        "diagnostic_samples": diag_results,
        "benchmarks": bench_summary,
    }
    out_json = os.path.join(OUT_DIR, "unified_mar_eval_results.json")
    with open(out_json, "w") as f:
        json.dump(final_output, f, indent=2)
    print(f"\n✓ Saved complete evaluation results to {out_json}")
    wandb.finish()


if __name__ == "__main__":
    main()
