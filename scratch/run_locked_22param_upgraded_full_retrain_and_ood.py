#!/home/ovais/miniconda/envs/qwen_vl/bin/python
"""
Upgraded Whole-System Retrain + Full-Test Cartesian OOD Benchmark (Seed 42)
===========================================================================

Combines:
  1. Stage 0 (Cold-Start Source Pretraining from raw BLIP-2, 6 Locked Params, Council 2):
     - Architecture: `ColdStartL10OnlyMeanPoolQFormer` (Frozen EVA-CLIP ViT-g/14 + 12-Layer Q-Former BERT +
       32 Query Tokens + Simple Mean-Pool + LayerNorm + 3-Layer IQA MLP + Layer-10 4-Aspect AE-50 Heads +
       Unimodal Text Regressor; Layer-4 head and 1536D AttentivePool pruned).
     - Training Split: Full 12,000-image `EvalMI-Train` hybrid split (8,324 AE-50 verified + 3,676 broad coverage),
       validated every epoch on `EvalMI-Val-AE50-Full (1,469)` for 8 epochs (`batch_size=32`, `lr=1e-4`), plus
       full Zero-Shot ID evaluation on `EvalMI-Val-Full (8,051)` and `EvalMI-Test-Full (10,080)`.
     - Locked 5-Loss Objective:
         L_Stage0 = 1.00 * L_MM + 0.50 * L_txt + 0.50 * L_Rank_MM(m=0.05)
                    + 0.125 * L_Rank_txt(m=0.05) + 0.50 * L_Desc10

  2. Stage 1 (Pruned 4-Loss `CleanMetaNet` Calibration & Aspect Routing, 9 Locked Params, Council 2):
     - Architecture: `CleanMetaNet(use_shared=False, use_cos_in_gate=False, hidden_dim=128, dropout=0.15, temp=0.65)`
       trained from scratch on freshly extracted Stage-0 features (`EvalMI-Train (800)` with Leave-One-Out
       gallery self-masking at `tau_g=0.03`, validated on `EvalMI-Val (400)`).
     - Locked 4-Loss Objective (`alpha_cos=0.08`, `tau_gate=0.65`, `tau_g=0.03`, `tau_ora=0.02`, `lambda_off=0.02`):
         L_Stage1 = 1.00 * L_MSE + 0.50 * L_Rank(m=0.025) + 0.35 * L_KL + 0.06 * L_MOS_BT

  3. Stage 2 (Full 4 x 9 Cartesian Evaluation Matrix, `Query_Only` = 24,576 params, `w_ITC=0.00` Pruned, Council 4):
     - Evaluates ALL 4 locked Stage-2 loss definitions on EVERY dataset split (`4 losses x 9 splits = 36` trajectories)
       with prompt-coherent batching (`max_batch_size=64`), `lr=1e-3`, strict episodic reset `Q <- Q_0`, logging
       BOTH Pure Visual (`beta=0.00`) and Prior-Blended (`beta=0.25`) metrics at steps `(0, 1, 5, 10, 15, 20, 25)`:
         (a) `00_Baseline_PriorMSE`  : 1.00 * L_Desc10 + 0.40 * L_PriorMSE + 0.15 * L_Cos128
         (b) `13_Comb_MSE+GapRank`   : 1.00 * L_Desc10 + 0.40 * L_PriorMSE + 0.20 * L_PriorGapRank(0.03, 0.05) + 0.15 * L_Cos128
         (c) `16_Comb_Huber+ListNet` : 1.00 * L_Desc10 + 0.40 * L_Huber(0.05) + 0.10 * L_PriorListNet(0.10) + 0.15 * L_Cos128
         (d) `03_Prior-MQGC`         : 1.00 * L_Desc10 + 0.40 * L_PriorMQGC(0.0) + 0.15 * L_Cos128

Outputs saved non-destructively to:
  `/home/ovais/QFormer_IQA_TTA/checkpoints/locked_22param_upgraded_retrain_seed42/`
"""

import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["WANDB_MODE"] = "offline"
os.environ["MPLCONFIGDIR"] = "/tmp/mpl_cache"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"

import gc
import json
import math
import random
import sys
import time
import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from lavis.models import load_model_and_preprocess

# Import Council 4 verified surrogate loss library (zero top-level side effects)
COUNCIL4_WORKER1_DIR = "/home/ovais/QFormer_IQA_TTA/.agents/teamwork/surrogate_loss_council_r4/worker_1"
sys.path.insert(0, COUNCIL4_WORKER1_DIR)
from surrogate_losses import HuberLoss, build_surrogate_loss

# ==============================================================================
# 1. LOCKED HYPERPARAMETERS & PATHS
# ==============================================================================
SEED = 42

# Stage 0 Locked Hyperparameters (6 params)
STAGE0_EPOCHS = 8
STAGE0_BATCH_SIZE = 32
STAGE0_LR = 1e-4
STAGE0_EXTRA_NON_EMB = 3676  # 8,324 AE-50 + 3,676 broad = 12,000 total
LAMBDA_MM = 1.00
LAMBDA_TXT = 0.50
LAMBDA_RANK_MM = 0.50
LAMBDA_RANK_TXT = 0.125
LAMBDA_DESC10 = 0.50
MARGIN_STAGE0 = 0.05

# Stage 1 Locked Hyperparameters (9 params)
STAGE1_EPOCHS = 60
STAGE1_BATCH_SIZE = 128
STAGE1_LR = 1.5e-3
W_STAGE1_MSE = 1.00
W_STAGE1_RANK = 0.50
MARGIN_STAGE1 = 0.025
W_STAGE1_KL = 0.35
W_STAGE1_BT = 0.06
ALPHA_COS = 0.08
TAU_GATE = 0.65
TAU_GALLERY = 0.03
TAU_ORACLE = 0.02
LAMBDA_OFF = 0.02

# Stage 2 Locked Base Hyperparameters + Council 4 Surrogate Variants
W_DESC10_TTA = 1.00
W_ITC_TTA = 0.00      # Pruned per Council 2
W_COS128_TTA = 0.15
ETA_TTA = 1e-3
PRIMARY_STEP_T = 15
MAX_STEP_T = 25
REPORT_STEPS = (0, 1, 5, 10, 15, 20, 25)
BETA_OOD = 0.25
BETA_PURE = 0.00

STAGE2_LOSS_VARIANTS = [
    # (name, w_d10, w_pri, w_cos, w_surr, primary_type, surr_name)
    ("00_Baseline_PriorMSE",  1.00, 0.40, 0.15, 0.00, "mse",   None),
    ("13_Comb_MSE+GapRank",   1.00, 0.40, 0.15, 0.20, "mse",   "Prior-GapRank"),
    ("16_Comb_Huber+ListNet", 1.00, 0.40, 0.15, 0.10, "huber", "Prior-ListNet"),
    ("03_Prior-MQGC",         1.00, 0.00, 0.15, 0.40, None,    "Prior-MQGC"),
]

QFORMER_DIM = 768
EVA_CLIP_DIM = 50
TAP_LAYER_DEEP = 10
ASPECT_COLS = ["Technical Quality", "Aesthetics", "Naturalness", "Generated Defects"]

# Data & Cache Paths
EMBEDDINGS_PT = "/home/ovais/xaigd_work/evalmi_10_samples/linear50/evalmi_20k_4desc_linear50_embeddings.pt"
CROSS_EMBEDDINGS_PT = "/home/ovais/QFormer_IQA_TTA/checkpoints/cross_dataset_4desc/cross_datasets_4desc_linear50.pt"
EVALMI_SPLIT_DIR = "/home/ovais/QFormer_IQA_TTA/Evalmi_new"
EVALMI_IMG_ROOT = "/home/ovais/EvalMi-50K/AIGI2025"
EVALMI_4DESC_CSV = "/home/ovais/QFormer_IQA_TTA/checkpoints/evalmi_4desc/evalmi_train_4desc_Llama-3.2-11B-Vision-Instruct.csv"
EVALMI_VIT_CACHE_PT = "/home/ovais/QFormer_IQA_TTA/scratch/evalmi_metagate_vit_cache.pt"

GALLERY_CACHE_PT = "/home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/galleries_4aspect_3000.pt"
EVALMI_METAGATE_BUNDLE_PT = "/home/ovais/QFormer_IQA_TTA/scratch/evalmi_cross_metagate_bundle.pt"
EVALMI_VAL800_CACHE_PT = "/home/ovais/QFormer_IQA_TTA/scratch/evalmi_val_800_metagate_features.pt"
QEVAL_FULL_CACHE_PT = "/home/ovais/QFormer_IQA_TTA/scratch/qeval_full_8566_metagate_features.pt"
HPD_FEATURES_CACHE_PT = "/home/ovais/QFormer_IQA_TTA/scratch/hpd_metagate_extracted_features.pt"
HPD_CSV = "/home/ovais/QFormer_IQA_TTA/evaluation/cross_database/important split files/Hpd_new/Hpd_test_full_gen_responses_PT1_full.csv"

A3K_DIR = "/home/ovais/QFormer_IQA_TTA/dataset/a3k_800"
A3K_PT1_CSV = os.path.join(A3K_DIR, "a3k_800_PT1_normalized.csv")
A3K_4DESC_CSV = "/home/ovais/QFormer_IQA_TTA/checkpoints/cross_dataset_4desc/A3K_800_4desc.csv"
A3K_OFFICIAL_TEST_CSV = "/home/ovais/QFormer_IQA_TTA/evaluation/cross_database/important split files/A3K_new/a3k_test_full_gen_responses_PT1_normalized.csv"
A3K_AE50_PT = os.path.join(A3K_DIR, "a3k_800_ae50_embeddings.pt")
A3K_VIT_CACHE_PT = os.path.join(A3K_DIR, "a3k_800_vit_cache.pt")

RUN_OUT_DIR = "/home/ovais/QFormer_IQA_TTA/checkpoints/locked_22param_upgraded_retrain_seed42"
os.makedirs(RUN_OUT_DIR, exist_ok=True)
RUN_LOG_PATH = os.path.join(RUN_OUT_DIR, "run.log")


class _TeeLogger:
    def __init__(self, stream, log_path):
        self.stream = stream
        self.log_f = open(log_path, "a", buffering=1, encoding="utf-8")

    def write(self, data):
        self.stream.write(data)
        self.log_f.write(data)

    def flush(self):
        self.stream.flush()
        self.log_f.flush()

    def isatty(self):
        return False

STAGE0_RESUME_PT = os.path.join(RUN_OUT_DIR, "stage0_resume_latest.pt")
STAGE0_BEST_CKPT = os.path.join(RUN_OUT_DIR, "qformer_stage0_locked_seed42.pth")
STAGE0_HIST_JSON = os.path.join(RUN_OUT_DIR, "stage0_training_history.json")
STAGE0_ID_ZS_JSON = os.path.join(RUN_OUT_DIR, "stage0_id_zeroshot_full_splits.json")
VAL_AE50_1469_CACHE_PT = os.path.join(RUN_OUT_DIR, "val_ae50_1469_cache.pt")

STAGE1_BEST_CKPT = os.path.join(RUN_OUT_DIR, "metanet_stage1_locked_seed42.pth")
STAGE1_DIAG_JSON = os.path.join(RUN_OUT_DIR, "stage1_diagnostics.json")

STAGE2_RAW_CSV = os.path.join(RUN_OUT_DIR, "stage2_4x9_cartesian_raw.csv")
STAGE2_STEP15_CSV = os.path.join(RUN_OUT_DIR, "stage2_step15_cartesian_summary.csv")
STAGE2_STEP20_CSV = os.path.join(RUN_OUT_DIR, "stage2_step20_cartesian_summary.csv")
STAGE2_TRAJ_CSV = os.path.join(RUN_OUT_DIR, "stage2_full_trajectory_summary.csv")


# ==============================================================================
# 2. DETERMINISM & METRICS
# ==============================================================================
def set_seed(s=SEED):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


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
    x = np.asarray(preds, dtype=np.float64).flatten()
    y = np.asarray(gts, dtype=np.float64).flatten()
    rx, ry = rankdata_numpy(x), rankdata_numpy(y)
    rx, ry = rx - rx.mean(), ry - ry.mean()
    d_s = np.sqrt(np.sum(rx ** 2) * np.sum(ry ** 2))
    srcc = float(np.sum(rx * ry) / d_s) if d_s > 0 else 0.0

    vx, vy = x - x.mean(), y - y.mean()
    d_p = np.sqrt(np.sum(vx ** 2) * np.sum(vy ** 2))
    plcc = float(np.sum(vx * vy) / d_p) if d_p > 0 else 0.0
    return srcc, plcc


def eval_hpd_metrics_safe(df_pairs, d_hpd, scores_np):
    df_h = d_hpd["df"]
    score_map = {}
    img_map = {}
    for (_, r), sc in zip(df_h.iterrows(), scores_np):
        im_raw, pr_raw = str(r["image_name"]), str(r["prompt"])
        val = float(sc)
        score_map[(im_raw, pr_raw)] = val
        score_map[(im_raw.strip(), pr_raw.strip())] = val
        img_map[im_raw.strip()] = val

    def lookup(im, pr):
        if (im, pr) in score_map:
            return score_map[(im, pr)]
        k2 = (im.strip(), pr.strip())
        if k2 in score_map:
            return score_map[k2]
        return img_map[im.strip()]

    s1 = np.array([lookup(str(r["Image1"]), str(r["Prompt"])) for _, r in df_pairs.iterrows()], dtype=np.float64)
    s2 = np.array([lookup(str(r["Image2"]), str(r["Prompt"])) for _, r in df_pairs.iterrows()], dtype=np.float64)
    l1 = df_pairs["Label1"].values.astype(np.float64)
    l2 = df_pairs["Label2"].values.astype(np.float64)

    correct = (s1 > s2) == (l1 < l2)
    gap = np.abs(l2 - l1)
    hard_mask = gap <= 2
    med_mask = (gap >= 3) & (gap <= 5)
    easy_mask = gap >= 6

    return {
        "pair_acc": float(correct.mean() * 100.0),
        "hard_acc": float(correct[hard_mask].mean() * 100.0) if hard_mask.any() else 0.0,
        "med_acc": float(correct[med_mask].mean() * 100.0) if med_mask.any() else 0.0,
        "easy_acc": float(correct[easy_mask].mean() * 100.0) if easy_mask.any() else 0.0,
    }


# ==============================================================================
# 3. CORE MODEL & LOSS MODULES (STAGE 0, STAGE 1, STAGE 2)
# ==============================================================================
class IQARegressor(nn.Module):
    """3-layer MLP with LayerNorm & GELU mapping 768D mean-pooled queries -> scalar MOS."""
    def __init__(self, input_dim=QFORMER_DIM, hidden_dim=512, dropout=0.1):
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
        ], dim=1)


class PairwiseRankingLoss(nn.Module):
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
        return 0.0 * preds.sum()


def compute_stage0_desc10_cosine_loss(pred_embs, target_embs, has_emb, cos_loss_fn):
    valid = has_emb.bool()
    if valid.sum() == 0:
        return 0.0 * pred_embs.sum()
    p_flat = pred_embs[valid].reshape(-1, EVA_CLIP_DIM)
    t_flat = target_embs[valid].reshape(-1, EVA_CLIP_DIM)
    ones = torch.ones(p_flat.size(0), device=pred_embs.device)
    return cos_loss_fn(p_flat, t_flat, ones)


def compute_weighted_aux_cosine_loss(pred_embs, target_embs, has_emb, w_aspect):
    valid_mask = has_emb.bool()
    if valid_mask.sum() == 0:
        return 0.0 * pred_embs.sum()
    p_norm = F.normalize(pred_embs[valid_mask], dim=-1)
    t_norm = F.normalize(target_embs[valid_mask], dim=-1)
    w_v = w_aspect[valid_mask].detach()
    cos_dist = 1.0 - (p_norm * t_norm).sum(dim=-1)
    return (4.0 * w_v * cos_dist).mean()


def mos_weighted_barlow_twins_loss(hp, hv, gt_mos, lambda_off=0.02):
    B, D = hp.shape
    weights = 0.25 + 0.75 * torch.clamp(gt_mos, min=0.10)
    weights = weights / (weights.sum() + 1e-6)

    mean_p = (weights.unsqueeze(-1) * hp).sum(dim=0, keepdim=True)
    mean_v = (weights.unsqueeze(-1) * hv).sum(dim=0, keepdim=True)
    var_p = (weights.unsqueeze(-1) * (hp - mean_p).pow(2)).sum(dim=0, keepdim=True).sqrt() + 1e-5
    var_v = (weights.unsqueeze(-1) * (hv - mean_v).pow(2)).sum(dim=0, keepdim=True).sqrt() + 1e-5

    hp_std = (hp - mean_p) / var_p
    hv_std = (hv - mean_v) / var_v

    C = torch.matmul((hp_std * weights.unsqueeze(-1)).T, hv_std)
    on_diag = torch.diagonal(C).add_(-1.0).pow_(2).sum() / float(D)
    n = C.size(0)
    off_diag = C.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten().pow(2).sum() / float(D)
    return on_diag + lambda_off * off_diag


class ColdStartL10OnlyMeanPoolQFormer(nn.Module):
    """
    Cold-start `L10OnlyMeanPoolQFormer` initialized directly from raw pretrained BLIP-2:
      - Keeps frozen `visual_encoder` (EVA-CLIP ViT-g/14) & `ln_vision` during Stage 0.
      - Simple Mean Pooling ONLY (`768D` -> `LayerNorm` -> `IQARegressor(768 -> 512 -> 128 -> 1)`).
      - Layer-10 Hook ONLY (`desc_heads_l10`: 8-head MHA -> `[B, 4, 50]`).
      - Unimodal Text Branch (`BERT_QF[CLS]` -> `text_proj(256)` -> `TextRegressor(256 -> 128 -> 1)`).
    """
    def __init__(self, device, tap_deep=TAP_LAYER_DEEP):
        super().__init__()
        model, _, _ = load_model_and_preprocess(
            name="blip2_feature_extractor",
            model_type="pretrain",
            is_eval=False,
            device="cpu",
        )
        self.model = model.to(device)
        self.device = device
        self.tap_deep = tap_deep
        self.vit_cache = {}
        self._inter_deep = None

        self.model.Qformer.bert.encoder.layer[tap_deep - 1].register_forward_hook(self._hook_deep)

        text_dim = getattr(self.model.text_proj, "out_features", 256)
        self.mean_ln = nn.LayerNorm(QFORMER_DIM).to(device)
        self.regressor_mm = IQARegressor(input_dim=QFORMER_DIM, hidden_dim=512, dropout=0.1).to(device)
        self.regressor_text = TextRegressor(text_dim, 128).to(device)
        self.desc_heads_l10 = SharedAttentionDescriptionHeads(QFORMER_DIM, EVA_CLIP_DIM).to(device)

        # Freeze ViT-g/14 + ln_vision; enable Q-Former + query_tokens + text_proj + task heads
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.model.query_tokens.requires_grad_(True)
        for p in self.model.Qformer.parameters():
            p.requires_grad_(True)
        for p in self.model.text_proj.parameters():
            p.requires_grad_(True)
        for mod in (self.mean_ln, self.regressor_mm, self.regressor_text, self.desc_heads_l10):
            for p in mod.parameters():
                p.requires_grad_(True)

    def _hook_deep(self, module, inp, out):
        self._inter_deep = out[0]

    def export_lightweight_state_dict(self):
        """Exports state_dict without frozen `visual_encoder` / `ln_vision` to match `CouncilLightweightQFormer`."""
        sd = {}
        for k, v in self.state_dict().items():
            if k.startswith("model.visual_encoder.") or k.startswith("model.ln_vision."):
                continue
            sd[k] = v.detach().cpu().clone()
        return sd

    def load_lightweight_state_dict(self, lw_sd):
        missing, unexpected = self.load_state_dict(lw_sd, strict=False)
        bad_missing = [k for k in missing if not (k.startswith("model.visual_encoder.") or k.startswith("model.ln_vision."))]
        assert len(bad_missing) == 0 and len(unexpected) == 0, f"Mismatch: missing={bad_missing}, unexpected={unexpected}"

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

    def forward(self, images, prompts, descs=None, image_names=None, use_cache=False, need_l10=True):
        img_emb, img_atts = self.extract_visual_features(images, image_names=image_names, use_cache=use_cache)
        B = img_emb.size(0)
        query_tokens = self.model.query_tokens.expand(B, -1, -1)

        pred_text = None
        text_feat = None
        if descs is not None:
            tok_d = self.model.tokenizer(
                descs, return_tensors="pt", padding=True, truncation=True, max_length=512
            ).to(self.device)
            t_out = self.model.Qformer.bert(
                tok_d.input_ids, attention_mask=tok_d.attention_mask, return_dict=True
            )
            text_feat = self.model.text_proj(t_out.last_hidden_state[:, 0, :]).float()
            pred_text = self.regressor_text(text_feat)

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
        mm_q = mm_out.last_hidden_state[:, :n_q, :].float()
        mm_mean = mm_q.mean(dim=1)
        pred_mm = self.regressor_mm(self.mean_ln(mm_mean))
        mm_proj = self.model.text_proj(mm_mean).float()

        pred_embs_l10 = None
        if need_l10:
            inter_q10 = self._inter_deep[:, :n_q, :].float()
            pred_embs_l10 = self.desc_heads_l10(inter_q10)

        return {
            "pred_mm": pred_mm,
            "pred_text": pred_text,
            "mm_mean": mm_mean,
            "mm_proj": mm_proj,
            "text_feat": text_feat,
            "pred_embs_l10": pred_embs_l10,
        }


class CouncilLightweightQFormer(nn.Module):
    """
    Lightweight `L10OnlyMeanPoolQFormer` without ViT-g/14 for fast Stage-1 feature extraction
    and Stage-2 episodic TTA, exposing `mm_q` ([B, 32, 768]) and `h_penult` ([B, 128]) for Council 4 losses.
    """
    def __init__(self, device, tap_deep=TAP_LAYER_DEEP):
        super().__init__()
        model, _, _ = load_model_and_preprocess(
            name="blip2_feature_extractor",
            model_type="pretrain",
            is_eval=True,
            device="cpu",
        )
        if hasattr(model, "visual_encoder"):
            del model.visual_encoder
        if hasattr(model, "ln_vision"):
            del model.ln_vision
        self.model = model.to(device)
        self.device = device
        self.tap_deep = tap_deep
        self._inter_deep = None
        self.model.Qformer.bert.encoder.layer[tap_deep - 1].register_forward_hook(self._hook_deep)

        text_dim = getattr(self.model.text_proj, "out_features", 256)
        self.mean_ln = nn.LayerNorm(QFORMER_DIM).to(device)
        self.regressor_mm = IQARegressor(input_dim=QFORMER_DIM, hidden_dim=512, dropout=0.1).to(device)
        self.regressor_text = TextRegressor(text_dim, 128).to(device)
        self.desc_heads_l10 = SharedAttentionDescriptionHeads(QFORMER_DIM, EVA_CLIP_DIM).to(device)

    def _hook_deep(self, module, inp, out):
        self._inter_deep = out[0]

    def encode_text_batch(self, texts, batch_size=256):
        tcls_list, tfeat_list, pred_list = [], [], []
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                b_txt = [str(x) if x is not None else "" for x in texts[i : i + batch_size]]
                tok = self.model.tokenizer(
                    b_txt, return_tensors="pt", padding=True, truncation=True, max_length=256
                ).to(self.device)
                out = self.model.Qformer.bert(tok.input_ids, attention_mask=tok.attention_mask, return_dict=True)
                cls_h = out.last_hidden_state[:, 0, :].float()
                tcls = F.normalize(cls_h, dim=-1)
                tproj_raw = self.model.text_proj(cls_h).float()
                tfeat = F.normalize(tproj_raw, dim=-1)
                pt = self.regressor_text(tproj_raw)
                tcls_list.append(tcls)
                tfeat_list.append(tfeat)
                pred_list.append(pt)
        return torch.cat(tcls_list, dim=0), torch.cat(tfeat_list, dim=0), torch.cat(pred_list, dim=0)

    def forward_cached_batch_extended(self, img_emb, input_ids, mm_mask, need_l10=True, need_itc=False):
        B = img_emb.size(0)
        img_atts = torch.ones(img_emb.size()[:-1], dtype=torch.long, device=self.device)
        query_tokens = self.model.query_tokens.expand(B, -1, -1)

        mm_out = self.model.Qformer.bert(
            input_ids,
            query_embeds=query_tokens,
            attention_mask=mm_mask,
            encoder_hidden_states=img_emb,
            encoder_attention_mask=img_atts,
            return_dict=True,
        )
        n_q = query_tokens.size(1)
        mm_q = mm_out.last_hidden_state[:, :n_q, :].float()
        mm_mean = mm_q.mean(dim=1)
        h_mean_ln = self.mean_ln(mm_mean)

        h_penult = self.regressor_mm.net[:6](h_mean_ln)
        pred_mm = self.regressor_mm.net[6](h_penult).squeeze(-1)

        mm_proj = self.model.text_proj(mm_mean).float() if need_itc else None
        pred_embs_l10 = None
        if need_l10:
            inter_q10 = self._inter_deep[:, :n_q, :].float()
            pred_embs_l10 = self.desc_heads_l10(inter_q10)

        return {
            "pred_mm": pred_mm,
            "mm_mean": mm_mean,
            "mm_q": mm_q,
            "h_penult": h_penult,
            "mm_proj": mm_proj,
            "pred_embs_l10": pred_embs_l10,
        }


class CleanMetaNet(nn.Module):
    """Unshared 128D Hadamard `CleanMetaNet` (`384D` gate input `[hp || hv || hp*hv]`, `temp=0.65`)."""
    def __init__(self, use_shared=False, use_cos_in_gate=False, dim_in=768, hidden_dim=128, dropout=0.15, temp=TAU_GATE):
        super().__init__()
        self.use_shared = use_shared
        self.use_cos_in_gate = use_cos_in_gate
        self.hidden_dim = hidden_dim
        self.temp = temp

        self.prompt_proj = nn.Sequential(
            nn.Linear(dim_in, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.img_proj = nn.Sequential(
            nn.Linear(dim_in, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.aspect_proj = nn.ModuleList([nn.Linear(50, hidden_dim // 4, bias=False) for _ in range(4)])
        self.cos_scale = nn.Parameter(torch.tensor(0.80))
        self.cos_bias = nn.Parameter(torch.tensor(0.25))

        gate_in_dim = hidden_dim * 3
        self.gate_mlp = nn.Sequential(
            nn.Linear(gate_in_dim, 48),
            nn.LayerNorm(48),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(48, 4),
        )
        nn.init.normal_(self.gate_mlp[-1].weight, std=0.01)
        nn.init.zeros_(self.gate_mlp[-1].bias)

    def forward(self, t_prompt, v_qformer):
        hp = self.prompt_proj(t_prompt)
        hv = self.img_proj(v_qformer)
        hp_unit = F.normalize(hp, dim=-1)
        hv_unit = F.normalize(hv, dim=-1)

        s_cos = (hp_unit * hv_unit).sum(dim=-1)
        y_cos = self.cos_scale * s_cos + self.cos_bias

        hp_n = hp_unit * math.sqrt(self.hidden_dim)
        hv_n = hv_unit * math.sqrt(self.hidden_dim)
        h_inter = hp_n * hv_n
        feat = torch.cat([hp_n, hv_n, h_inter], dim=-1)

        logits = self.gate_mlp(feat) / self.temp
        w = F.softmax(logits, dim=-1)
        return w, logits, hp, hv, s_cos, y_cos


# ==============================================================================
# 4. DATASET & BATCHING HELPERS
# ==============================================================================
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
        img_name = str(row["image_name"]).strip()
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


def collate_stage0(batch):
    return {
        "images": torch.stack([b["image"] for b in batch]),
        "prompts": [b["prompt"] for b in batch],
        "descs": [b["description"] for b in batch],
        "image_names": [b["image_name"] for b in batch],
        "gt_scores": torch.stack([b["gt_score"] for b in batch]),
        "desc_embeddings": torch.stack([b["desc_embeddings"] for b in batch]),
        "has_emb": torch.stack([b["has_emb"] for b in batch]),
    }


def filter_valid_evalmi_df(df_in, img_root, split_tag):
    df = df_in.copy()
    df.columns = df.columns.str.strip()
    df = df.dropna(subset=["gt_score"]).reset_index(drop=True)
    df["image_name"] = df["image_name"].astype(str).str.strip()
    exists_mask = df["image_name"].map(lambda x: os.path.exists(os.path.join(img_root, x)))
    n_before = len(df)
    df = df[exists_mask].reset_index(drop=True)
    if len(df) < n_before:
        print(f"  [{split_tag}] Filtered missing files: {len(df):,}/{n_before:,} valid images on disk", flush=True)
    return df


def build_hybrid_train_df(csv_path, emb_dict, extra_non_emb=STAGE0_EXTRA_NON_EMB):
    df = filter_valid_evalmi_df(pd.read_csv(csv_path), EVALMI_IMG_ROOT, "EvalMI-Train")
    has_e = df["image_name"].isin(emb_dict)
    df_with = df[has_e].reset_index(drop=True)
    df_without = df[~has_e].sample(n=min(extra_non_emb, (~has_e).sum()), random_state=SEED).reset_index(drop=True)
    df_comb = pd.concat([df_with, df_without], ignore_index=True).sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    print(
        f"  [Stage-0 Train Split] {len(df_with):,} AE-50 verified + {len(df_without):,} broad coverage = {len(df_comb):,} total",
        flush=True,
    )
    return df_comb


def load_per_aspect_desc_df(base_df, desc4_csv_path):
    df_4d = pd.read_csv(desc4_csv_path)
    df_4d.columns = df_4d.columns.str.strip()
    df_4d["image_name"] = df_4d["image_name"].astype(str).str.strip()
    df_4d = df_4d.drop_duplicates(subset=["image_name"]).reset_index(drop=True)

    maps = {}
    for col in ASPECT_COLS:
        maps[col] = dict(zip(df_4d["image_name"], df_4d[col].fillna("").astype(str))) if col in df_4d.columns else {}

    out_df = base_df.copy()
    out_df["image_name"] = out_df["image_name"].astype(str).str.strip()
    for col in ASPECT_COLS:
        mapped = out_df["image_name"].map(lambda x: maps[col].get(x, "").strip())
        fallback = out_df["gen_answer"].fillna("").astype(str)
        out_df[col] = np.where(mapped.str.len() > 3, mapped, fallback)

    out_df["quality_desc"] = (
        out_df["Technical Quality"] + " " +
        out_df["Aesthetics"] + " " +
        out_df["Naturalness"] + " " +
        out_df["Generated Defects"]
    )
    return out_df


def prepare_hpd_800_split(hpd_full_data, df_pairs_full, seed=SEED, target_n=800):
    rng = np.random.RandomState(seed)
    df_h = hpd_full_data["df"].copy()

    prompt_to_indices = {}
    for idx_i, r in df_h.iterrows():
        prompt_to_indices.setdefault(str(r["prompt"]), []).append(idx_i)

    unique_prompts = list(prompt_to_indices.keys())
    rng.shuffle(unique_prompts)

    chosen_indices = []
    for p in unique_prompts:
        inds = prompt_to_indices[p]
        if len(chosen_indices) + len(inds) <= target_n:
            chosen_indices.extend(inds)
        else:
            needed = target_n - len(chosen_indices)
            if needed >= 2 and len(inds) >= needed:
                chosen_indices.extend(inds[:needed])
            if len(chosen_indices) == target_n:
                break

    chosen_indices = np.sort(np.array(chosen_indices, dtype=np.int64))
    idx_t = torch.tensor(chosen_indices, dtype=torch.long)

    order_idxs = torch.cat([b["idxs"] for b in hpd_full_data["cached_batches"]], dim=0)
    inv_perm = torch.argsort(order_idxs)
    img_emb_all = torch.cat([b["img_emb"] for b in hpd_full_data["cached_batches"]], dim=0)[inv_perm][idx_t]
    tgt_embs_all = torch.cat([b["tgt_embs"] for b in hpd_full_data["cached_batches"]], dim=0)[inv_perm][idx_t]
    has_emb_all = torch.cat([b["has_emb"] for b in hpd_full_data["cached_batches"]], dim=0)[inv_perm][idx_t]

    prompts_flat = [None] * len(hpd_full_data["df"])
    for b in hpd_full_data["cached_batches"]:
        for loc_i, glob_i in enumerate(b["idxs"].tolist()):
            prompts_flat[glob_i] = b["prompts"][loc_i]
    prompts_sub = [prompts_flat[i] for i in chosen_indices.tolist()]

    M = len(chosen_indices)
    new_batches = []
    for start in range(0, M, 64):
        end = min(start + 64, M)
        new_batches.append({
            "idxs": torch.arange(start, end, dtype=torch.long),
            "img_emb": img_emb_all[start:end],
            "prompts": prompts_sub[start:end],
            "tgt_embs": tgt_embs_all[start:end],
            "has_emb": has_emb_all[start:end],
        })

    d_sub = {
        "df": hpd_full_data["df"].iloc[chosen_indices].reset_index(drop=True),
        "gt": torch.zeros(M, dtype=torch.float32),
        "cached_batches": new_batches,
    }

    chosen_set = set(d_sub["df"]["image_name"].astype(str).str.strip().tolist())
    mask_pairs = (
        df_pairs_full["Image1"].astype(str).str.strip().isin(chosen_set)
        & df_pairs_full["Image2"].astype(str).str.strip().isin(chosen_set)
    )
    df_pairs_sub = df_pairs_full[mask_pairs].reset_index(drop=True)
    return d_sub, df_pairs_sub


def build_a3k_data_dict(df_merged, vit_cache, ae50_emb, batch_size=64):
    N = len(df_merged)
    img_names = df_merged["image_name"].astype(str).str.strip().tolist()
    gt_all = torch.tensor(df_merged["gt_score"].values, dtype=torch.float32)
    prompts_all = df_merged["prompt"].fillna("").astype(str).tolist()
    tgt_embs_all = torch.stack([ae50_emb[str(n)].float() for n in img_names], dim=0)
    has_emb_all = torch.ones(N, dtype=torch.bool)

    cached_batches = []
    for start in range(0, N, batch_size):
        end = min(start + batch_size, N)
        b_names = img_names[start:end]
        img_emb_b = torch.stack([vit_cache[n] for n in b_names], dim=0)
        cached_batches.append({
            "idxs": torch.arange(start, end, dtype=torch.long),
            "img_emb": img_emb_b,
            "prompts": prompts_all[start:end],
            "gt": gt_all[start:end],
            "tgt_embs": tgt_embs_all[start:end],
            "has_emb": has_emb_all[start:end],
        })

    return {
        "df": df_merged.reset_index(drop=True),
        "gt": gt_all,
        "cached_batches": cached_batches,
    }


def prepare_ordered_cache_arrays(d_dict):
    if "_ordered_ready" in d_dict:
        return
    N = len(d_dict["df"])
    order_idxs = torch.cat([b["idxs"] for b in d_dict["cached_batches"]], dim=0)
    inv_perm = torch.argsort(order_idxs)
    d_dict["_img_emb_ordered"] = torch.cat([b["img_emb"] for b in d_dict["cached_batches"]], dim=0)[inv_perm]
    d_dict["_tgt_embs_ordered"] = torch.cat([b["tgt_embs"] for b in d_dict["cached_batches"]], dim=0)[inv_perm]
    d_dict["_has_emb_ordered"] = torch.cat([b["has_emb"] for b in d_dict["cached_batches"]], dim=0)[inv_perm]

    prompts_ordered = [None] * N
    for b in d_dict["cached_batches"]:
        for loc_i, glob_i in enumerate(b["idxs"].tolist()):
            prompts_ordered[glob_i] = str(b["prompts"][loc_i])
    d_dict["_prompts_ordered"] = prompts_ordered

    prompt_to_idxs = {}
    prompt_order = []
    for i, p_raw in enumerate(prompts_ordered):
        p_key = p_raw.strip()
        if p_key not in prompt_to_idxs:
            prompt_to_idxs[p_key] = []
            prompt_order.append(p_key)
        prompt_to_idxs[p_key].append(i)

    d_dict["cached_batches"] = []
    d_dict["_prompt_groups"] = [prompt_to_idxs[pk] for pk in prompt_order]
    d_dict["_ordered_ready"] = True


def build_prompt_coherent_batches(model, d_dict, seed=SEED, ds_idx=0, max_batch_size=64):
    prepare_ordered_cache_arrays(d_dict)
    groups = d_dict["_prompt_groups"]
    M = len(groups)
    group_order = list(range(M)) if seed == 42 else np.random.RandomState(seed * 100 + ds_idx).permutation(M).tolist()

    batch_index_lists = []
    cur_idxs = []
    for gi in group_order:
        g_idxs = groups[gi]
        if len(g_idxs) > max_batch_size:
            if cur_idxs:
                batch_index_lists.append(cur_idxs)
                cur_idxs = []
            for s0 in range(0, len(g_idxs), max_batch_size):
                batch_index_lists.append(g_idxs[s0 : s0 + max_batch_size])
        else:
            if cur_idxs and (len(cur_idxs) + len(g_idxs) > max_batch_size):
                batch_index_lists.append(cur_idxs)
                cur_idxs = list(g_idxs)
            else:
                cur_idxs.extend(g_idxs)
    if cur_idxs:
        batch_index_lists.append(cur_idxs)

    img_emb_ordered = d_dict["_img_emb_ordered"]
    tgt_embs_ordered = d_dict["_tgt_embs_ordered"]
    has_emb_ordered = d_dict["_has_emb_ordered"]
    prompts_ordered = d_dict["_prompts_ordered"]

    tok_batches = []
    for idxs_list in batch_index_lists:
        idxs = torch.tensor(idxs_list, dtype=torch.long)
        prompts = [prompts_ordered[i] for i in idxs_list]
        tok_p = model.model.tokenizer(
            prompts, return_tensors="pt", padding=True, truncation=True, max_length=128
        )
        B = len(prompts)
        q_atts = torch.ones((B, 32), dtype=torch.long)
        mm_mask = torch.cat([q_atts, tok_p.attention_mask], dim=1)
        tok_batches.append({
            "idxs": idxs,
            "img_emb": img_emb_ordered[idxs],
            "input_ids": tok_p.input_ids,
            "mm_mask": mm_mask,
            "tgt_embs": tgt_embs_ordered[idxs],
            "has_emb": has_emb_ordered[idxs],
        })
    return tok_batches


def count_cross_batch_hpd_pairs(df_pairs, d_hpd, tok_batches):
    df_h = d_hpd["df"]
    item_to_batch = {}
    img_to_batch = {}
    for b_id, b in enumerate(tok_batches):
        for glob_i in b["idxs"].tolist():
            im = str(df_h.iloc[glob_i]["image_name"]).strip()
            pr = str(df_h.iloc[glob_i]["prompt"]).strip()
            item_to_batch[(im, pr)] = b_id
            img_to_batch[im] = b_id

    cross = 0
    for _, r in df_pairs.iterrows():
        im1, im2 = str(r["Image1"]).strip(), str(r["Image2"]).strip()
        pr = str(r["Prompt"]).strip()
        b1 = item_to_batch.get((im1, pr), img_to_batch.get(im1, -1))
        b2 = item_to_batch.get((im2, pr), img_to_batch.get(im2, -2))
        if b1 != b2:
            cross += 1
    return cross


# ==============================================================================
# 5. STAGE 0: COLD-START FULL RETRAIN + ID FULL ZERO-SHOT + VAL-1469 CACHE
# ==============================================================================
@torch.no_grad()
def evaluate_stage0_zeroshot_loader(model, loader, device, use_cache=False):
    model.eval()
    preds, gts = [], []
    for batch in loader:
        out = model(
            batch["images"],
            batch["prompts"],
            descs=None,
            image_names=batch["image_names"],
            use_cache=use_cache,
            need_l10=False,
        )
        preds.append(out["pred_mm"].cpu())
        gts.append(batch["gt_scores"])
    p_np = torch.cat(preds).numpy()
    g_np = torch.cat(gts).numpy()
    srcc, plcc = compute_srcc_plcc(p_np, g_np)
    mse = float(np.mean((p_np - g_np) ** 2))
    return {"srcc": float(srcc), "plcc": float(plcc), "mse": mse, "n": int(len(g_np))}


def run_stage0_coldstart_retrain(emb_evalmi, device):
    stage0_done = (
        os.path.exists(STAGE0_BEST_CKPT)
        and os.path.exists(VAL_AE50_1469_CACHE_PT)
        and os.path.exists(STAGE0_ID_ZS_JSON)
    )
    if stage0_done:
        print(f"✓ Stage 0 already completed and verified on disk: {STAGE0_BEST_CKPT}", flush=True)
        with open(STAGE0_ID_ZS_JSON, "r") as f:
            id_zs = json.load(f)
        print(f"  [Cached Stage-0 ID Zero-Shot] {json.dumps(id_zs)}", flush=True)
        return

    print("\n====================================================================================================", flush=True)
    print("=== STAGE 0: COLD-START FULL RETRAIN (`L10OnlyMeanPoolQFormer`, 6 Locked Params, Seed 42)        ===", flush=True)
    print("====================================================================================================", flush=True)
    set_seed(SEED)
    model = ColdStartL10OnlyMeanPoolQFormer(device=device, tap_deep=TAP_LAYER_DEEP).to(device)

    # Preload any existing frozen ViT-g/14 features from disk to accelerate Epoch 1
    if os.path.exists(EVALMI_VIT_CACHE_PT):
        disk_vc = torch.load(EVALMI_VIT_CACHE_PT, map_location="cpu", weights_only=False)
        for k, v in disk_vc.items():
            model.vit_cache[str(k).strip()] = v.half().cpu()
        del disk_vc
        gc.collect()
        print(f"  ✓ Preloaded {len(model.vit_cache):,} frozen ViT-g/14 embeddings from {EVALMI_VIT_CACHE_PT}", flush=True)

    df_train = build_hybrid_train_df(
        f"{EVALMI_SPLIT_DIR}/evalmi_train_full_gen_responses_PT1.csv",
        emb_evalmi,
        extra_non_emb=STAGE0_EXTRA_NON_EMB,
    )
    df_val_full = filter_valid_evalmi_df(
        pd.read_csv(f"{EVALMI_SPLIT_DIR}/evalmi_val_full_gen_responses_PT1.csv"),
        EVALMI_IMG_ROOT,
        "EvalMI-Val-Full",
    )
    df_val_ae50 = df_val_full[df_val_full["image_name"].isin(emb_evalmi)].reset_index(drop=True)
    df_val_ae50 = load_per_aspect_desc_df(df_val_ae50, EVALMI_4DESC_CSV)

    train_ds = HybridDataset(EVALMI_IMG_ROOT, df_train, embeddings_dict=emb_evalmi)
    val_ds = HybridDataset(EVALMI_IMG_ROOT, df_val_ae50, embeddings_dict=emb_evalmi)

    train_loader = DataLoader(
        train_ds, batch_size=STAGE0_BATCH_SIZE, shuffle=True, collate_fn=collate_stage0, num_workers=4, pin_memory=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=64, shuffle=False, collate_fn=collate_stage0, num_workers=4, pin_memory=True
    )

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable_params)
    print(f"  [Stage-0 Model] Trainable parameters: {n_trainable:,} | Val-AE50 size: {len(val_ds):,}", flush=True)

    optimizer = torch.optim.AdamW(trainable_params, lr=STAGE0_LR, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=STAGE0_EPOCHS, eta_min=1e-6)
    rank_loss_fn = PairwiseRankingLoss(margin=MARGIN_STAGE0)
    cos_loss_fn = nn.CosineEmbeddingLoss(reduction="mean")

    start_epoch = 0
    best_srcc = -1.0
    history = []

    if os.path.exists(STAGE0_RESUME_PT):
        res_ckpt = torch.load(STAGE0_RESUME_PT, map_location="cpu", weights_only=False)
        model.load_lightweight_state_dict(res_ckpt["model_lw"])
        optimizer.load_state_dict(res_ckpt["optimizer"])
        scheduler.load_state_dict(res_ckpt["scheduler"])
        start_epoch = int(res_ckpt["epoch"])
        best_srcc = float(res_ckpt["best_srcc"])
        history = list(res_ckpt.get("history", []))
        print(f"  ✓ Resuming Stage 0 from Epoch {start_epoch + 1}/{STAGE0_EPOCHS} (Best Val SRCC={best_srcc:.4f})", flush=True)

    for epoch in range(start_epoch, STAGE0_EPOCHS):
        t_ep = time.time()
        set_seed(SEED + epoch)
        model.train()
        model.model.visual_encoder.eval()
        model.model.ln_vision.eval()

        if all(nm in model.vit_cache for nm in df_train["image_name"].tolist()):
            train_ds.skip_pil = True
        if all(nm in model.vit_cache for nm in df_val_ae50["image_name"].tolist()):
            val_ds.skip_pil = True

        tot_loss = tot_mm = tot_txt = tot_rmm = tot_rtxt = tot_d10 = 0.0
        n_steps = 0

        for step_i, batch in enumerate(train_loader, start=1):
            gt = batch["gt_scores"].to(device, non_blocking=True)
            tgt_embs = batch["desc_embeddings"].to(device, non_blocking=True)
            has_emb = batch["has_emb"].to(device, non_blocking=True)

            optimizer.zero_grad()
            out = model(
                batch["images"],
                batch["prompts"],
                descs=batch["descs"],
                image_names=batch["image_names"],
                use_cache=True,
                need_l10=True,
            )

            l_mm = F.mse_loss(out["pred_mm"], gt)
            l_txt = F.mse_loss(out["pred_text"], gt)
            l_rmm = rank_loss_fn(out["pred_mm"], gt)
            l_rtxt = rank_loss_fn(out["pred_text"], gt)
            l_d10 = compute_stage0_desc10_cosine_loss(out["pred_embs_l10"], tgt_embs, has_emb, cos_loss_fn)

            loss = (
                LAMBDA_MM * l_mm
                + LAMBDA_TXT * l_txt
                + LAMBDA_RANK_MM * l_rmm
                + LAMBDA_RANK_TXT * l_rtxt
                + LAMBDA_DESC10 * l_d10
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            optimizer.step()

            tot_loss += loss.item()
            tot_mm += l_mm.item()
            tot_txt += l_txt.item()
            tot_rmm += l_rmm.item()
            tot_rtxt += l_rtxt.item()
            tot_d10 += l_d10.item()
            n_steps += 1

            if step_i % 75 == 0 or step_i == len(train_loader):
                print(
                    f"  [Ep {epoch + 1}/{STAGE0_EPOCHS} | Step {step_i:03d}/{len(train_loader):03d}] "
                    f"Loss={tot_loss / n_steps:.4f} (MM={tot_mm / n_steps:.4f}, Txt={tot_txt / n_steps:.4f}, "
                    f"R_MM={tot_rmm / n_steps:.4f}, R_Txt={tot_rtxt / n_steps:.4f}, D10={tot_d10 / n_steps:.4f}) | "
                    f"ViTCache={len(model.vit_cache):,}",
                    flush=True,
                )

        val_m = evaluate_stage0_zeroshot_loader(model, val_loader, device, use_cache=True)
        scheduler.step()
        ep_min = (time.time() - t_ep) / 60.0

        is_best = val_m["srcc"] > best_srcc
        if is_best:
            best_srcc = val_m["srcc"]
            torch.save(model.export_lightweight_state_dict(), STAGE0_BEST_CKPT)

        row_h = {
            "epoch": epoch + 1,
            "train_loss": round(tot_loss / max(1, n_steps), 5),
            "l_mm": round(tot_mm / max(1, n_steps), 5),
            "l_txt": round(tot_txt / max(1, n_steps), 5),
            "l_rank_mm": round(tot_rmm / max(1, n_steps), 5),
            "l_rank_txt": round(tot_rtxt / max(1, n_steps), 5),
            "l_desc10": round(tot_d10 / max(1, n_steps), 5),
            "val_ae50_1469_srcc": round(val_m["srcc"], 4),
            "val_ae50_1469_plcc": round(val_m["plcc"], 4),
            "val_ae50_1469_mse": round(val_m["mse"], 5),
            "best_val_srcc": round(best_srcc, 4),
            "elapsed_min": round(ep_min, 2),
        }
        history.append(row_h)
        with open(STAGE0_HIST_JSON, "w") as f:
            json.dump(history, f, indent=2)

        torch.save({
            "epoch": epoch + 1,
            "best_srcc": best_srcc,
            "model_lw": model.export_lightweight_state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "history": history,
        }, STAGE0_RESUME_PT)

        star = " ★ BEST" if is_best else ""
        print(
            f">>> [Stage-0 Epoch {epoch + 1}/{STAGE0_EPOCHS}{star}] ({ep_min:.2f}m) | "
            f"Val-AE50 (1469) SRCC={val_m['srcc']:.4f} / PLCC={val_m['plcc']:.4f} / MSE={val_m['mse']:.5f} "
            f"(Best={best_srcc:.4f})",
            flush=True,
        )

    # Load best Stage-0 weights before building Val-1469 cache & running full ID Test/Val Zero-Shot
    best_lw = torch.load(STAGE0_BEST_CKPT, map_location="cpu", weights_only=False)
    model.load_lightweight_state_dict(best_lw)
    model.eval()

    # Build `val_ae50_1469_cache.pt` while `vit_cache` has all 1,469 Val-AE50 images in float16
    if not os.path.exists(VAL_AE50_1469_CACHE_PT):
        print("  -> Saving `EvalMI-Val-AE50-Full (1,469)` cache for Stage-2 TTA...", flush=True)
        N_v = len(df_val_ae50)
        v_names = df_val_ae50["image_name"].tolist()
        gt_v = torch.tensor(df_val_ae50["gt_score"].values, dtype=torch.float32)
        prompts_v = df_val_ae50["prompt"].fillna("").astype(str).tolist()
        tgt_v = torch.stack([emb_evalmi[nm].float() for nm in v_names], dim=0)
        has_v = torch.ones(N_v, dtype=torch.bool)
        v_batches = []
        for s0 in range(0, N_v, 64):
            e0 = min(s0 + 64, N_v)
            v_batches.append({
                "idxs": torch.arange(s0, e0, dtype=torch.long),
                "img_emb": torch.stack([model.vit_cache[nm] for nm in v_names[s0:e0]], dim=0),
                "prompts": prompts_v[s0:e0],
                "gt": gt_v[s0:e0],
                "tgt_embs": tgt_v[s0:e0],
                "has_emb": has_v[s0:e0],
            })
        torch.save({"df": df_val_ae50, "gt": gt_v, "cached_batches": v_batches}, VAL_AE50_1469_CACHE_PT)
        print(f"  ✓ Saved {VAL_AE50_1469_CACHE_PT} ({N_v:,} images)", flush=True)

    # Clear RAM ViT cache before streaming full 8,051 Val & 10,080 Test Zero-Shot evaluation
    model.vit_cache.clear()
    gc.collect()
    torch.cuda.empty_cache()

    print("  -> Running Full In-Distribution Zero-Shot on `EvalMI-Val (8,051)` & `EvalMI-Test (10,080)`...", flush=True)
    df_test_full = filter_valid_evalmi_df(
        pd.read_csv(f"{EVALMI_SPLIT_DIR}/evalmi_test_full_gen_responses_PT1.csv"),
        EVALMI_IMG_ROOT,
        "EvalMI-Test-Full",
    )

    val_full_loader = DataLoader(
        HybridDataset(EVALMI_IMG_ROOT, df_val_full), batch_size=64, shuffle=False, collate_fn=collate_stage0, num_workers=4, pin_memory=True
    )
    test_full_loader = DataLoader(
        HybridDataset(EVALMI_IMG_ROOT, df_test_full), batch_size=64, shuffle=False, collate_fn=collate_stage0, num_workers=4, pin_memory=True
    )
    zs_val_full = evaluate_stage0_zeroshot_loader(model, val_full_loader, device, use_cache=False)
    zs_test_full = evaluate_stage0_zeroshot_loader(model, test_full_loader, device, use_cache=False)

    id_zs_report = {
        "EvalMI-Val-AE50-Full (1469)": {"best_val_srcc": round(best_srcc, 4)},
        "EvalMI-Val-Full (8051)": zs_val_full,
        "EvalMI-Test-Full (10080)": zs_test_full,
    }
    with open(STAGE0_ID_ZS_JSON, "w") as f:
        json.dump(id_zs_report, f, indent=2)
    print(f"  ✓ Stage-0 Full ID Zero-Shot: {json.dumps(id_zs_report)}", flush=True)

    del model
    gc.collect()
    torch.cuda.empty_cache()


# ==============================================================================
# 6. STAGE 1: FEATURE EXTRACTION & PRUNED 4-LOSS CLEANMETANET RETRAIN
# ==============================================================================
@torch.no_grad()
def extract_stage1_features_for_split(model, d_dict, tok_batches, merged_emb, galleries, device, tau_g=TAU_GALLERY, mask_self=False):
    model.eval()
    prepare_ordered_cache_arrays(d_dict)
    df = d_dict["df"]
    N = len(df)

    prompts_all = df["prompt"].fillna("").astype(str).tolist()
    gen_all = df["gen_answer"].fillna("").astype(str).tolist()

    t_prompt_cls, _, _ = model.encode_text_batch(prompts_all)
    _, _, pt_gen = model.encode_text_batch(gen_all)

    pred_zs = torch.zeros(N, dtype=torch.float32)
    v_qformer = torch.zeros((N, 768), dtype=torch.float32)

    for b in tok_batches:
        idxs = b["idxs"]
        img_emb = b["img_emb"].to(device, dtype=torch.float32, non_blocking=True)
        input_ids = b["input_ids"].to(device, non_blocking=True)
        mm_mask = b["mm_mask"].to(device, non_blocking=True)
        out = model.forward_cached_batch_extended(img_emb, input_ids, mm_mask, need_l10=False, need_itc=False)
        pred_zs[idxs] = out["pred_mm"].cpu()
        v_qformer[idxs] = F.normalize(out["mm_mean"], dim=-1).cpu()

    img_names = df["image_name"].astype(str).str.strip().tolist()
    tgt_ordered = d_dict["_tgt_embs_ordered"]
    tgt_ae50 = torch.zeros((N, 4, 50), dtype=torch.float32, device=device)
    for row_i, nm in enumerate(img_names):
        if nm in merged_emb:
            tgt_ae50[row_i] = merged_emb[nm].float().to(device)
        else:
            tgt_ae50[row_i] = tgt_ordered[row_i].float().to(device)

    nonzero = int((tgt_ae50.abs().sum(dim=(1, 2)) > 0).sum().item())
    assert nonzero == N, f"Missing AE-50 embeddings: only {nonzero}/{N} non-zero!"

    G_mos = galleries["G_mos"].to(device)
    gal_name_to_idx = galleries["gal_name_to_idx"]
    self_mask = torch.zeros((N, len(G_mos)), dtype=torch.bool, device=device)
    if mask_self:
        for row_i, nm in enumerate(img_names):
            if nm in gal_name_to_idx:
                self_mask[row_i, gal_name_to_idx[nm]] = True

    ret_ae50_full_list = []
    for k in range(4):
        q_k = F.normalize(tgt_ae50[:, k, :], dim=-1)
        sim_a = torch.matmul(q_k, galleries["G_ae50"][k].to(device).T)
        if mask_self:
            sim_a = sim_a.masked_fill(self_mask, -1e9)
        w_full = F.softmax(sim_a / tau_g, dim=-1)
        ret_full = torch.matmul(w_full, G_mos)
        ret_ae50_full_list.append(ret_full.cpu())
    y_ret_ae50_full = torch.stack(ret_ae50_full_list, dim=-1)

    return {
        "pred_zs": pred_zs,
        "v_qformer": v_qformer,
        "t_prompt": t_prompt_cls.cpu(),
        "S1_pt_gen": pt_gen.cpu(),
        "y_ret_ae50_full": y_ret_ae50_full,
    }


def compute_metanet_diag(meta_net, s1_out, gt_t, device):
    with torch.no_grad():
        w, _, hp, hv, s_cos, y_cos = meta_net(s1_out["t_prompt"].to(device), s1_out["v_qformer"].to(device))
        hp_std = (hp - hp.mean(dim=0, keepdim=True)) / (hp.std(dim=0, keepdim=True) + 1e-5)
        hv_std = (hv - hv.mean(dim=0, keepdim=True)) / (hv.std(dim=0, keepdim=True) + 1e-5)
        diag_corr = float(torch.diagonal(torch.matmul(hp_std.T, hv_std) / float(hp.size(0))).mean().item())

        y_ret_pure = (w.cpu() * s1_out["y_ret_ae50_full"]).sum(dim=-1).numpy()
        y_mg4 = (1.0 - ALPHA_COS) * y_ret_pure + ALPHA_COS * y_cos.cpu().numpy()
        y_prior = 0.50 * s1_out["S1_pt_gen"].numpy() + 0.50 * y_mg4

        gt_np = gt_t.numpy()
        zs_s, zs_p = compute_srcc_plcc(s1_out["pred_zs"].numpy(), gt_np)
        s1_s, _ = compute_srcc_plcc(s1_out["S1_pt_gen"].numpy(), gt_np)
        cos_s, _ = compute_srcc_plcc(s_cos.cpu().numpy(), gt_np)
        mg4_s, mg4_p = compute_srcc_plcc(y_mg4, gt_np)
        pri_s, pri_p = compute_srcc_plcc(y_prior, gt_np)
        ent = float(-(w * torch.log(w + 1e-8)).sum(dim=-1).mean().item())
        return {
            "zs_srcc": round(zs_s, 4),
            "zs_plcc": round(zs_p, 4),
            "s_holistic_srcc": round(s1_s, 4),
            "cos128_srcc": round(cos_s, 4),
            "diag_corr": round(diag_corr, 4),
            "gate_entropy": round(ent, 4),
            "mg4_srcc": round(mg4_s, 4),
            "mg4_plcc": round(mg4_p, 4),
            "prior_srcc": round(pri_s, 4),
            "prior_plcc": round(pri_p, 4),
        }


def run_stage1_metanet_retrain(qf_model, merged_emb, galleries, device):
    meta_net = CleanMetaNet(use_shared=False, use_cos_in_gate=False, hidden_dim=128, dropout=0.15, temp=TAU_GATE).to(device)
    if os.path.exists(STAGE1_BEST_CKPT) and os.path.exists(STAGE1_DIAG_JSON):
        meta_net.load_state_dict(torch.load(STAGE1_BEST_CKPT, map_location=device, weights_only=False))
        meta_net.eval()
        print(f"✓ Stage 1 CleanMetaNet already trained & loaded from {STAGE1_BEST_CKPT}", flush=True)
        return meta_net

    print("\n====================================================================================================", flush=True)
    print("=== STAGE 1: PRUNED 4-LOSS `CleanMetaNet` RETRAIN (9 Locked Params, LOO Self-Masked, Seed 42)    ===", flush=True)
    print("====================================================================================================", flush=True)

    bundle = torch.load(EVALMI_METAGATE_BUNDLE_PT, map_location="cpu", weights_only=False)
    train_800 = bundle["train_data"]
    val_400 = bundle["val_data"]

    tok_tr = build_prompt_coherent_batches(qf_model, train_800, seed=SEED, ds_idx=100, max_batch_size=64)
    tok_va = build_prompt_coherent_batches(qf_model, val_400, seed=SEED, ds_idx=101, max_batch_size=64)

    s1_tr = extract_stage1_features_for_split(qf_model, train_800, tok_tr, merged_emb, galleries, device, tau_g=TAU_GALLERY, mask_self=True)
    s1_va = extract_stage1_features_for_split(qf_model, val_400, tok_va, merged_emb, galleries, device, tau_g=TAU_GALLERY, mask_self=False)

    set_seed(SEED)
    meta_net = CleanMetaNet(use_shared=False, use_cos_in_gate=False, hidden_dim=128, dropout=0.15, temp=TAU_GATE).to(device)
    optimizer = torch.optim.AdamW(meta_net.parameters(), lr=STAGE1_LR, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=STAGE1_EPOCHS, eta_min=1e-5)
    rank_loss_fn = PairwiseRankingLoss(margin=MARGIN_STAGE1)

    N_tr = len(train_800["gt"])
    t_prompt_tr = s1_tr["t_prompt"].to(device)
    v_qf_tr = s1_tr["v_qformer"].to(device)
    y_ret_tr = s1_tr["y_ret_ae50_full"].to(device)
    gt_tr = train_800["gt"].to(device)

    t_prompt_va = s1_va["t_prompt"].to(device)
    v_qf_va = s1_va["v_qformer"].to(device)
    y_ret_va = s1_va["y_ret_ae50_full"].to(device)
    gt_va = val_400["gt"].to(device)

    abs_err_tr = torch.abs(y_ret_tr - gt_tr.unsqueeze(-1))
    abs_err_centered = abs_err_tr - abs_err_tr.mean(dim=0, keepdim=True)
    oracle_prob_tr = F.softmax(-abs_err_centered / TAU_ORACLE, dim=-1)

    best_val_srcc = -1.0
    best_state = None

    for ep in range(1, STAGE1_EPOCHS + 1):
        meta_net.train()
        perm = torch.randperm(N_tr, device=device)
        for i0 in range(0, N_tr, STAGE1_BATCH_SIZE):
            idx = perm[i0 : i0 + STAGE1_BATCH_SIZE]
            optimizer.zero_grad()

            w_asp, logits, hp, hv, s_cos, y_cos = meta_net(t_prompt_tr[idx], v_qf_tr[idx])
            y_ret_pure = torch.sum(w_asp * y_ret_tr[idx], dim=-1)
            y_meta = (1.0 - ALPHA_COS) * y_ret_pure + ALPHA_COS * y_cos

            loss_mse = F.mse_loss(y_meta, gt_tr[idx])
            loss_rank = rank_loss_fn(y_meta, gt_tr[idx])
            loss_kl = F.kl_div(F.log_softmax(logits, dim=-1), oracle_prob_tr[idx], reduction="batchmean")
            loss_mbt = mos_weighted_barlow_twins_loss(hp, hv, gt_tr[idx], lambda_off=LAMBDA_OFF)

            loss = (
                W_STAGE1_MSE * loss_mse
                + W_STAGE1_RANK * loss_rank
                + W_STAGE1_KL * loss_kl
                + W_STAGE1_BT * loss_mbt
            )
            loss.backward()
            optimizer.step()

        scheduler.step()
        meta_net.eval()
        with torch.no_grad():
            w_va, _, _, _, _, y_cos_va = meta_net(t_prompt_va, v_qf_va)
            y_ret_va_pure = torch.sum(w_va * y_ret_va, dim=-1)
            y_meta_va = (1.0 - ALPHA_COS) * y_ret_va_pure + ALPHA_COS * y_cos_va
            srcc_va, _ = compute_srcc_plcc(y_meta_va.cpu().numpy(), gt_va.cpu().numpy())
            if srcc_va > best_val_srcc:
                best_val_srcc = srcc_va
                best_state = {k: v.cpu().clone() for k, v in meta_net.state_dict().items()}

    meta_net.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    meta_net.eval()
    torch.save(best_state, STAGE1_BEST_CKPT)

    diag = {
        "EvalMI-Train (800, LOO)": compute_metanet_diag(meta_net, s1_tr, train_800["gt"], device),
        "EvalMI-Val (400)": compute_metanet_diag(meta_net, s1_va, val_400["gt"], device),
    }
    with open(STAGE1_DIAG_JSON, "w") as f:
        json.dump(diag, f, indent=2)
    print(f"✓ Saved Stage-1 CleanMetaNet -> {STAGE1_BEST_CKPT} | Diagnostics: {json.dumps(diag)}", flush=True)

    del bundle, train_800, val_400, tok_tr, tok_va, s1_tr, s1_va
    gc.collect()
    torch.cuda.empty_cache()
    return meta_net


# ==============================================================================
# 7. STAGE 2: FULL 4 x 9 CARTESIAN EPISODIC TTA RUNNER
# ==============================================================================
def run_stage2_surrogate_tta(
    model,
    meta_net,
    w_cpu,
    y_prior_np,
    t_prompt_all,
    N,
    tok_batches,
    w_d10=W_DESC10_TTA,
    w_cos=W_COS128_TTA,
    w_pri=0.40,
    w_surr=0.00,
    primary_type="mse",
    surr_name=None,
    device=torch.device("cpu"),
    max_step=MAX_STEP_T,
    lr=ETA_TTA,
):
    eval_steps_sub = tuple(s for s in REPORT_STEPS if 0 < s <= max_step)
    need_l10 = w_d10 > 0.0

    surr_loss_fn = None
    surr_input_type = None
    if w_surr > 0.0 and surr_name is not None:
        surr_loss_fn, surr_input_type = build_surrogate_loss(surr_name)
        surr_loss_fn = surr_loss_fn.to(device)

    primary_loss_fn = None
    if w_pri > 0.0:
        if primary_type == "mse":
            primary_loss_fn = nn.MSELoss()
        elif primary_type == "huber":
            primary_loss_fn = HuberLoss(delta=0.05).to(device)
        else:
            raise ValueError(f"Unknown primary_type: {primary_type}")

    for p in meta_net.parameters():
        p.requires_grad_(False)
    meta_net.eval()

    for p in model.parameters():
        p.requires_grad_(False)
    model.model.query_tokens.requires_grad_(True)
    model.eval()

    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 24576
    assert sum(p.numel() for p in meta_net.parameters() if p.requires_grad) == 0

    tta_params = [model.model.query_tokens]
    q_snap = model.model.query_tokens.detach().clone()

    pure_by_step = {s: torch.zeros(N, dtype=torch.float32) for s in eval_steps_sub}
    y_inloop_t = torch.from_numpy(y_prior_np).float()

    for b in tok_batches:
        idxs_cpu = b["idxs"]
        img_emb = b["img_emb"].to(device, dtype=torch.float32, non_blocking=True)
        input_ids = b["input_ids"].to(device, non_blocking=True)
        mm_mask = b["mm_mask"].to(device, non_blocking=True)
        tgt_embs = b["tgt_embs"].to(device, non_blocking=True) if need_l10 else None
        has_emb = b["has_emb"].to(device, non_blocking=True) if need_l10 else None

        w_b = w_cpu[idxs_cpu].to(device, non_blocking=True) if need_l10 else None
        y_inloop = y_inloop_t[idxs_cpu].to(device, non_blocking=True)
        tp_b = t_prompt_all[idxs_cpu].to(device, non_blocking=True) if w_cos > 0.0 else None

        optimizer = torch.optim.AdamW(tta_params, lr=lr)
        for s in range(1, max_step + 1):
            optimizer.zero_grad()
            out = model.forward_cached_batch_extended(
                img_emb, input_ids, mm_mask, need_l10=need_l10, need_itc=False
            )
            pred_mm = out["pred_mm"]
            mm_mean = out["mm_mean"]
            mm_q = out["mm_q"]
            h_penult = out["h_penult"]

            if (s - 1) in eval_steps_sub:
                pure_by_step[s - 1][idxs_cpu] = pred_mm.detach().cpu()

            loss = 0.0
            if w_d10 > 0.0:
                loss = loss + w_d10 * compute_weighted_aux_cosine_loss(out["pred_embs_l10"], tgt_embs, has_emb, w_b)
            if w_cos > 0.0:
                v_qf_live = F.normalize(mm_mean, dim=-1)
                _, _, _, _, _, y_cos_live = meta_net(tp_b, v_qf_live)
                loss = loss + w_cos * F.mse_loss(y_cos_live, y_inloop.detach())
            if w_pri > 0.0:
                loss = loss + w_pri * primary_loss_fn(pred_mm, y_inloop.detach())
            if w_surr > 0.0 and surr_loss_fn is not None:
                if surr_input_type == "scalar":
                    surr_term = surr_loss_fn(pred_mm, y_inloop.detach())
                elif surr_input_type == "feature_768":
                    surr_term = surr_loss_fn(mm_mean, y_inloop.detach())
                elif surr_input_type == "feature_128":
                    surr_term = surr_loss_fn(h_penult, y_inloop.detach())
                elif surr_input_type == "queries_32":
                    surr_term = surr_loss_fn(mm_q, y_inloop.detach())
                else:
                    raise ValueError(f"Unknown surr_input_type: {surr_input_type}")
                loss = loss + w_surr * surr_term

            loss.backward()
            optimizer.step()

        with torch.no_grad():
            out_end = model.forward_cached_batch_extended(
                img_emb, input_ids, mm_mask, need_l10=False, need_itc=False
            )
            pure_by_step[max_step][idxs_cpu] = out_end["pred_mm"].cpu()
            model.model.query_tokens.copy_(q_snap)

        assert torch.equal(model.model.query_tokens, q_snap), "Episodic reset failed!"

    return {s: pure_by_step[s].numpy() for s in eval_steps_sub}


def write_cartesian_summaries(df_raw):
    for step_k, out_path in ((15, STAGE2_STEP15_CSV), (20, STAGE2_STEP20_CSV)):
        rows = []
        for ds in df_raw["dataset"].unique():
            sub_ds = df_raw[df_raw["dataset"] == ds]
            mmode = sub_ds["metric_mode"].iloc[0]
            base_sub = sub_ds[sub_ds["variant"] == "00_Baseline_PriorMSE"]

            for v_name, *_ in STAGE2_LOSS_VARIANTS:
                sub = sub_ds[sub_ds["variant"] == v_name]
                if len(sub) == 0:
                    continue
                r = sub.iloc[0]
                b = base_sub.iloc[0] if len(base_sub) > 0 else r

                if mmode == "srcc_plcc":
                    ps, pp, pmse = r[f"pure_step_{step_k}_m1"], r[f"pure_step_{step_k}_m2"], r[f"pure_step_{step_k}_mse"]
                    bs, bp, bmse = r[f"blend_step_{step_k}_m1"], r[f"blend_step_{step_k}_m2"], r[f"blend_step_{step_k}_mse"]
                    rows.append({
                        "dataset": ds,
                        "n_samples": int(r["n_images"]),
                        "variant": v_name,
                        "step": step_k,
                        "zero_shot": f"{r['zs_m1']:.4f} / {r['zs_m2']:.4f}",
                        "prior_only": f"{r['prior_m1']:.4f} / {r['prior_m2']:.4f}",
                        "step0_blend025": f"{r['blend_step_0_m1']:.4f} / {r['blend_step_0_m2']:.4f}",
                        f"pure_beta000_at{step_k}": f"{ps:.4f} / {pp:.4f}",
                        f"pure_gain_vs_zs_at{step_k}": f"{ps - r['zs_m1']:+.4f} / {pp - r['zs_m2']:+.4f}",
                        f"pure_delta_vs_base_at{step_k}": f"{ps - b[f'pure_step_{step_k}_m1']:+.4f} / {pp - b[f'pure_step_{step_k}_m2']:+.4f}",
                        f"blend_beta025_at{step_k}": f"{bs:.4f} / {bp:.4f}",
                        f"blend_gain_vs_zs_at{step_k}": f"{bs - r['zs_m1']:+.4f} / {bp - r['zs_m2']:+.4f}",
                        f"blend_delta_vs_base_at{step_k}": f"{bs - b[f'blend_step_{step_k}_m1']:+.4f} / {bp - b[f'blend_step_{step_k}_m2']:+.4f}",
                        "pure_mse": round(float(pmse), 5),
                        "blend_mse": round(float(bmse), 5),
                    })
                else:
                    ps = r[f"pure_step_{step_k}_m1"]
                    bs = r[f"blend_step_{step_k}_m1"]
                    rows.append({
                        "dataset": ds,
                        "n_samples": f"{int(r['n_images'])} imgs ({int(r['n_pairs'])} pairs)",
                        "variant": v_name,
                        "step": step_k,
                        "zero_shot": f"{r['zs_m1']:.2f}%",
                        "prior_only": f"{r['prior_m1']:.2f}%",
                        "step0_blend025": f"{r['blend_step_0_m1']:.2f}%",
                        f"pure_beta000_at{step_k}": (
                            f"{ps:.2f}% (H:{r[f'pure_step_{step_k}_hard']:.2f}/"
                            f"M:{r[f'pure_step_{step_k}_med']:.2f}/E:{r[f'pure_step_{step_k}_easy']:.2f})"
                        ),
                        f"pure_gain_vs_zs_at{step_k}": f"{ps - r['zs_m1']:+.2f}%",
                        f"pure_delta_vs_base_at{step_k}": f"{ps - b[f'pure_step_{step_k}_m1']:+.2f}%",
                        f"blend_beta025_at{step_k}": f"{bs:.2f}%",
                        f"blend_gain_vs_zs_at{step_k}": f"{bs - r['zs_m1']:+.2f}%",
                        f"blend_delta_vs_base_at{step_k}": f"{bs - b[f'blend_step_{step_k}_m1']:+.2f}%",
                        "pure_mse": np.nan,
                        "blend_mse": np.nan,
                    })
        pd.DataFrame(rows).to_csv(out_path, index=False)

    # Full trajectory summary across all steps
    traj_rows = []
    for _, r in df_raw.iterrows():
        mmode = r["metric_mode"]
        for regime, pref in (("Pure_Beta0.00", "pure"), ("Blend_Beta0.25", "blend")):
            t_row = {
                "dataset": r["dataset"],
                "variant": r["variant"],
                "regime": regime,
                "metric": "SRCC / PLCC" if mmode == "srcc_plcc" else "PairAcc %",
                "zero_shot": (
                    f"{r['zs_m1']:.4f}/{r['zs_m2']:.4f}" if mmode == "srcc_plcc" else f"{r['zs_m1']:.2f}%"
                ),
            }
            for st in REPORT_STEPS:
                if mmode == "srcc_plcc":
                    t_row[f"step_{st}"] = f"{r[f'{pref}_step_{st}_m1']:.4f}/{r[f'{pref}_step_{st}_m2']:.4f}"
                else:
                    t_row[f"step_{st}"] = f"{r[f'{pref}_step_{st}_m1']:.2f}%"
            traj_rows.append(t_row)
    pd.DataFrame(traj_rows).to_csv(STAGE2_TRAJ_CSV, index=False)


def evaluate_dataset_across_all_4_losses(
    ds_idx,
    ds_label,
    d_sp,
    metric_mode,
    pairs_df,
    qf_model,
    meta_net,
    merged_emb,
    galleries,
    train_img_set,
    gal_img_set,
    raw_rows,
    done_keys,
    device,
):
    sp_imgs = set(d_sp["df"]["image_name"].astype(str).str.strip().tolist())
    ov_tr = len(train_img_set.intersection(sp_imgs))
    ov_gal = len(gal_img_set.intersection(sp_imgs))
    assert ov_tr == 0 and ov_gal == 0, f"LEAKAGE DETECTED on {ds_label}: train_ov={ov_tr}, gal_ov={ov_gal}!"

    pending_variants = [v for v in STAGE2_LOSS_VARIANTS if (ds_label, v[0]) not in done_keys]
    if len(pending_variants) == 0:
        print(f"  ✓ [{ds_label}] All 4 Stage-2 loss variants already completed — skipping.", flush=True)
        return

    N_ds = len(d_sp["df"])
    print(f"\n====================================================================================================", flush=True)
    print(f">>> STAGE 2 [{ds_idx + 1}/9]: {ds_label} (N={N_ds:,}, Pending={len(pending_variants)}/4 losses)", flush=True)
    print(f"====================================================================================================", flush=True)

    set_seed(SEED)
    tok_batches = build_prompt_coherent_batches(qf_model, d_sp, seed=SEED, ds_idx=ds_idx, max_batch_size=64)
    cross_pairs = count_cross_batch_hpd_pairs(pairs_df, d_sp, tok_batches) if pairs_df is not None else 0
    if pairs_df is not None:
        assert cross_pairs == 0, f"Cross-batch HPDv2 pairs detected: {cross_pairs}!"

    s1_out = extract_stage1_features_for_split(
        qf_model, d_sp, tok_batches, merged_emb, galleries, device, tau_g=TAU_GALLERY, mask_self=False
    )

    pred_zs_np = s1_out["pred_zs"].numpy()
    s1_np = s1_out["S1_pt_gen"].numpy()
    y_ret_4 = s1_out["y_ret_ae50_full"]
    t_prompt_all = s1_out["t_prompt"]
    v_qformer_all = s1_out["v_qformer"]

    with torch.no_grad():
        w_list, ycos_list = [], []
        for i0 in range(0, N_ds, 512):
            w_b, _, _, _, _, yc_b = meta_net(
                t_prompt_all[i0 : i0 + 512].to(device),
                v_qformer_all[i0 : i0 + 512].to(device),
            )
            w_list.append(w_b.cpu())
            ycos_list.append(yc_b.cpu())
        w_cpu = torch.cat(w_list, dim=0)
        y_cos_np = torch.cat(ycos_list, dim=0).numpy()

    y_ret_gated_np = (w_cpu * y_ret_4).sum(dim=-1).numpy()
    y_mg4_np = (1.0 - ALPHA_COS) * y_ret_gated_np + ALPHA_COS * y_cos_np
    y_prior_np = 0.50 * s1_np + 0.50 * y_mg4_np
    step0_blend_np = (1.0 - BETA_OOD) * pred_zs_np + BETA_OOD * y_prior_np

    for v_name, w_d10, w_pri, w_cos, w_surr, pri_type, surr_name in STAGE2_LOSS_VARIANTS:
        if (ds_label, v_name) in done_keys:
            continue

        t_v = time.time()
        set_seed(SEED)
        pure_by_step = run_stage2_surrogate_tta(
            model=qf_model,
            meta_net=meta_net,
            w_cpu=w_cpu,
            y_prior_np=y_prior_np,
            t_prompt_all=t_prompt_all,
            N=N_ds,
            tok_batches=tok_batches,
            w_d10=w_d10,
            w_cos=w_cos,
            w_pri=w_pri,
            w_surr=w_surr,
            primary_type=pri_type,
            surr_name=surr_name,
            device=device,
            max_step=MAX_STEP_T,
            lr=ETA_TTA,
        )

        row = {
            "seed": SEED,
            "dataset": ds_label,
            "variant": v_name,
            "metric_mode": metric_mode,
            "n_images": N_ds,
            "n_batches": len(tok_batches),
            "n_pairs": len(pairs_df) if pairs_df is not None else 0,
            "cross_batch_pairs": cross_pairs,
            "elapsed_sec": round(time.time() - t_v, 2),
        }

        if metric_mode == "srcc_plcc":
            gt_np = d_sp["gt"].numpy()
            zs_s, zs_p = compute_srcc_plcc(pred_zs_np, gt_np)
            mg4_s, mg4_p = compute_srcc_plcc(y_mg4_np, gt_np)
            pr_s, pr_p = compute_srcc_plcc(y_prior_np, gt_np)
            b0_s, b0_p = compute_srcc_plcc(step0_blend_np, gt_np)

            row.update({
                "zs_m1": zs_s, "zs_m2": zs_p, "zs_mse": float(np.mean((pred_zs_np - gt_np) ** 2)),
                "mg4_m1": mg4_s, "mg4_m2": mg4_p,
                "prior_m1": pr_s, "prior_m2": pr_p,
                "pure_step_0_m1": zs_s, "pure_step_0_m2": zs_p, "pure_step_0_mse": float(np.mean((pred_zs_np - gt_np) ** 2)),
                "blend_step_0_m1": b0_s, "blend_step_0_m2": b0_p, "blend_step_0_mse": float(np.mean((step0_blend_np - gt_np) ** 2)),
            })

            for st in REPORT_STEPS:
                if st == 0:
                    continue
                p_vec = pure_by_step[st]
                b_vec = (1.0 - BETA_OOD) * p_vec + BETA_OOD * y_prior_np
                ps, pp = compute_srcc_plcc(p_vec, gt_np)
                bs, bp = compute_srcc_plcc(b_vec, gt_np)
                row[f"pure_step_{st}_m1"] = ps
                row[f"pure_step_{st}_m2"] = pp
                row[f"pure_step_{st}_mse"] = float(np.mean((p_vec - gt_np) ** 2))
                row[f"blend_step_{st}_m1"] = bs
                row[f"blend_step_{st}_m2"] = bp
                row[f"blend_step_{st}_mse"] = float(np.mean((b_vec - gt_np) ** 2))

            print(
                f"  [{v_name:<22}] ({row['elapsed_sec']:5.1f}s) | ZS={zs_s:.4f}/{zs_p:.4f} | "
                f"Pure@15={row['pure_step_15_m1']:.4f}/{row['pure_step_15_m2']:.4f} ({row['pure_step_15_m1'] - zs_s:+.4f}) | "
                f"Blend@15={row['blend_step_15_m1']:.4f}/{row['blend_step_15_m2']:.4f} ({row['blend_step_15_m1'] - zs_s:+.4f}) | "
                f"Blend@20={row['blend_step_20_m1']:.4f}/{row['blend_step_20_m2']:.4f}",
                flush=True,
            )
        else:
            m_zs = eval_hpd_metrics_safe(pairs_df, d_sp, pred_zs_np)
            m_mg4 = eval_hpd_metrics_safe(pairs_df, d_sp, y_mg4_np)
            m_pr = eval_hpd_metrics_safe(pairs_df, d_sp, y_prior_np)
            m_b0 = eval_hpd_metrics_safe(pairs_df, d_sp, step0_blend_np)

            row.update({
                "zs_m1": m_zs["pair_acc"], "zs_m2": np.nan, "zs_mse": np.nan,
                "mg4_m1": m_mg4["pair_acc"], "mg4_m2": np.nan,
                "prior_m1": m_pr["pair_acc"], "prior_m2": np.nan,
                "pure_step_0_m1": m_zs["pair_acc"], "pure_step_0_m2": np.nan, "pure_step_0_mse": np.nan,
                "blend_step_0_m1": m_b0["pair_acc"], "blend_step_0_m2": np.nan, "blend_step_0_mse": np.nan,
            })

            for st in REPORT_STEPS:
                if st == 0:
                    continue
                p_vec = pure_by_step[st]
                b_vec = (1.0 - BETA_OOD) * p_vec + BETA_OOD * y_prior_np
                mp = eval_hpd_metrics_safe(pairs_df, d_sp, p_vec)
                mb = eval_hpd_metrics_safe(pairs_df, d_sp, b_vec)
                row[f"pure_step_{st}_m1"] = mp["pair_acc"]
                row[f"pure_step_{st}_m2"] = np.nan
                row[f"pure_step_{st}_mse"] = np.nan
                row[f"pure_step_{st}_hard"] = mp["hard_acc"]
                row[f"pure_step_{st}_med"] = mp["med_acc"]
                row[f"pure_step_{st}_easy"] = mp["easy_acc"]
                row[f"blend_step_{st}_m1"] = mb["pair_acc"]
                row[f"blend_step_{st}_m2"] = np.nan
                row[f"blend_step_{st}_mse"] = np.nan
                row[f"blend_step_{st}_hard"] = mb["hard_acc"]
                row[f"blend_step_{st}_med"] = mb["med_acc"]
                row[f"blend_step_{st}_easy"] = mb["easy_acc"]

            print(
                f"  [{v_name:<22}] ({row['elapsed_sec']:5.1f}s) | ZS={m_zs['pair_acc']:.2f}% | "
                f"Pure@15={row['pure_step_15_m1']:.2f}% ({row['pure_step_15_m1'] - m_zs['pair_acc']:+.2f}%) | "
                f"Blend@15={row['blend_step_15_m1']:.2f}% ({row['blend_step_15_m1'] - m_zs['pair_acc']:+.2f}%)",
                flush=True,
            )

        raw_rows.append(row)
        done_keys.add((ds_label, v_name))
        df_raw = pd.DataFrame(raw_rows)
        df_raw.to_csv(STAGE2_RAW_CSV, index=False)
        write_cartesian_summaries(df_raw)


# ==============================================================================
# 8. MAIN END-TO-END ORCHESTRATION
# ==============================================================================
def main():
    sys.stdout = _TeeLogger(sys.stdout, RUN_LOG_PATH)
    sys.stderr = _TeeLogger(sys.stderr, RUN_LOG_PATH)
    t_start = time.time()
    set_seed(SEED)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("====================================================================================================", flush=True)
    print(f"Upgraded Whole-System Retrain + Full 4x9 Stage-2 Cartesian Benchmark | Device: {device} | Seed: {SEED}", flush=True)
    print(f"Output Directory: {RUN_OUT_DIR}", flush=True)
    print("====================================================================================================", flush=True)

    # Load AE-50 embeddings
    emb_evalmi = torch.load(EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    emb_cross = torch.load(CROSS_EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    emb_a3k = torch.load(A3K_AE50_PT, map_location="cpu", weights_only=False)
    merged_emb = {**emb_evalmi, **emb_cross, **emb_a3k}

    # Step 1: Run Stage 0 Cold-Start Full Retrain (+ ID 8,051 Val / 10,080 Test Zero-Shot + Val-1469 Cache)
    run_stage0_coldstart_retrain(emb_evalmi, device)

    # Step 2: Instantiate Lightweight Q-Former & Load Newly Retrained Stage-0 Checkpoint
    qf_model = CouncilLightweightQFormer(device=device, tap_deep=TAP_LAYER_DEEP).to(device)
    qf_sd = torch.load(STAGE0_BEST_CKPT, map_location="cpu", weights_only=False)
    qf_model.load_state_dict(qf_sd, strict=True)
    qf_model.eval()
    print(f"✓ Loaded newly retrained Stage-0 Q-Former into CouncilLightweightQFormer", flush=True)

    # Load 3,000-prototype AE-50 gallery & build strict leakage-check sets against ALL 32,269 EvalMI-Train images
    galleries = torch.load(GALLERY_CACHE_PT, map_location=device, weights_only=False)
    gal_img_set = set(str(x).strip() for x in galleries["gal_names"])
    df_train_all = pd.read_csv(f"{EVALMI_SPLIT_DIR}/evalmi_train_full_gen_responses_PT1.csv")
    df_train_all.columns = df_train_all.columns.str.strip()
    train_img_set = set(df_train_all["image_name"].astype(str).str.strip().tolist())
    del df_train_all

    # Step 3: Run Stage 1 Pruned 4-Loss `CleanMetaNet` Retrain on Newly Extracted Stage-0 Features
    meta_net = run_stage1_metanet_retrain(qf_model, merged_emb, galleries, device)

    # Step 4: Run Full 4 x 9 Cartesian Stage-2 Evaluation (Crash-Resumable, Dataset-by-Dataset Memory Clean)
    raw_rows = []
    done_keys = set()
    if os.path.exists(STAGE2_RAW_CSV):
        df_prev = pd.read_csv(STAGE2_RAW_CSV)
        raw_rows = df_prev.to_dict("records")
        done_keys = {(str(r["dataset"]), str(r["variant"])) for r in raw_rows}
        print(f"✓ Resuming Stage 2 with {len(done_keys)}/36 already-completed (dataset, variant) cells.", flush=True)

    # Group A: EvalMI-Val (800) & EvalMI-Val-AE50-Full (1469)
    val_800 = torch.load(EVALMI_VAL800_CACHE_PT, map_location="cpu", weights_only=False)
    evaluate_dataset_across_all_4_losses(
        0, "EvalMI-Val (800)", val_800, "srcc_plcc", None,
        qf_model, meta_net, merged_emb, galleries, train_img_set, gal_img_set, raw_rows, done_keys, device,
    )
    del val_800
    gc.collect()

    val_1469 = torch.load(VAL_AE50_1469_CACHE_PT, map_location="cpu", weights_only=False)
    evaluate_dataset_across_all_4_losses(
        1, "EvalMI-Val-AE50-Full (1469)", val_1469, "srcc_plcc", None,
        qf_model, meta_net, merged_emb, galleries, train_img_set, gal_img_set, raw_rows, done_keys, device,
    )
    del val_1469
    gc.collect()

    # Group B: AGHI-QA (Full = 800) & AGIQA-20K (Full = 1320)
    bundle = torch.load(EVALMI_METAGATE_BUNDLE_PT, map_location="cpu", weights_only=False)
    aghi_800 = bundle["aghi_data"]
    a20k_1320 = bundle["a20k_data"]
    del bundle
    gc.collect()

    evaluate_dataset_across_all_4_losses(
        2, "AGHI-QA (Full = 800)", aghi_800, "srcc_plcc", None,
        qf_model, meta_net, merged_emb, galleries, train_img_set, gal_img_set, raw_rows, done_keys, device,
    )
    del aghi_800
    gc.collect()

    evaluate_dataset_across_all_4_losses(
        3, "AGIQA-20K (Full = 1320)", a20k_1320, "srcc_plcc", None,
        qf_model, meta_net, merged_emb, galleries, train_img_set, gal_img_set, raw_rows, done_keys, device,
    )
    del a20k_1320
    gc.collect()

    # Group C: AGIQA-3K-Test (529) & AGIQA-3K (Full = 800)
    df_a3k_pt1 = pd.read_csv(A3K_PT1_CSV)
    df_a3k_pt1["gen_answer"] = df_a3k_pt1["pt1_gen_answer"]
    df_a3k_pt1 = load_per_aspect_desc_df(df_a3k_pt1, A3K_4DESC_CSV)
    a3k_vc = torch.load(A3K_VIT_CACHE_PT, map_location="cpu", weights_only=False)

    df_a3k_off = pd.read_csv(A3K_OFFICIAL_TEST_CSV)
    off_set = set(df_a3k_off["image_name"].astype(str).str.strip().tolist())
    df_a3k_529 = df_a3k_pt1[df_a3k_pt1["image_name"].astype(str).str.strip().isin(off_set)].reset_index(drop=True)

    a3k_529 = build_a3k_data_dict(df_a3k_529, a3k_vc, emb_a3k, batch_size=64)
    evaluate_dataset_across_all_4_losses(
        4, "AGIQA-3K-Test (529)", a3k_529, "srcc_plcc", None,
        qf_model, meta_net, merged_emb, galleries, train_img_set, gal_img_set, raw_rows, done_keys, device,
    )
    del a3k_529
    gc.collect()

    a3k_800 = build_a3k_data_dict(df_a3k_pt1, a3k_vc, emb_a3k, batch_size=64)
    del a3k_vc
    gc.collect()
    evaluate_dataset_across_all_4_losses(
        5, "AGIQA-3K (Full = 800)", a3k_800, "srcc_plcc", None,
        qf_model, meta_net, merged_emb, galleries, train_img_set, gal_img_set, raw_rows, done_keys, device,
    )
    del a3k_800
    gc.collect()

    # Group D: HPDv2 (800 / 1691 pairs) & HPDv2-Full (3539 / 7725 pairs)
    hpd_full = torch.load(HPD_FEATURES_CACHE_PT, map_location="cpu", weights_only=False)
    df_pairs_full = pd.read_csv(HPD_CSV)
    df_pairs_full.columns = df_pairs_full.columns.str.strip()
    hpd_800, df_pairs_800 = prepare_hpd_800_split(hpd_full, df_pairs_full, seed=SEED)

    evaluate_dataset_across_all_4_losses(
        6, "HPDv2 (800) [Prompt-Coherent]", hpd_800, "pair_acc", df_pairs_800,
        qf_model, meta_net, merged_emb, galleries, train_img_set, gal_img_set, raw_rows, done_keys, device,
    )
    del hpd_800, df_pairs_800
    gc.collect()

    evaluate_dataset_across_all_4_losses(
        7, "HPDv2-Full (3539 / 7725 pairs)", hpd_full, "pair_acc", df_pairs_full,
        qf_model, meta_net, merged_emb, galleries, train_img_set, gal_img_set, raw_rows, done_keys, device,
    )
    del hpd_full, df_pairs_full
    gc.collect()

    # Group E: Q-Eval-Full (8,566)
    qeval_full = torch.load(QEVAL_FULL_CACHE_PT, map_location="cpu", weights_only=False)
    evaluate_dataset_across_all_4_losses(
        8, "Q-Eval-Full (8566)", qeval_full, "srcc_plcc", None,
        qf_model, meta_net, merged_emb, galleries, train_img_set, gal_img_set, raw_rows, done_keys, device,
    )
    del qeval_full
    gc.collect()

    total_min = (time.time() - t_start) / 60.0
    print("\n====================================================================================================", flush=True)
    print(f"✓ ALL 3 STAGES + FULL 4x9 CARTESIAN BENCHMARK COMPLETED IN {total_min:.2f} MINUTES!", flush=True)
    print(f"  - Raw 36-Row CSV    : {STAGE2_RAW_CSV}", flush=True)
    print(f"  - Step 15 Summary   : {STAGE2_STEP15_CSV}", flush=True)
    print(f"  - Step 20 Summary   : {STAGE2_STEP20_CSV}", flush=True)
    print(f"  - Full Trajectories : {STAGE2_TRAJ_CSV}", flush=True)
    print("====================================================================================================", flush=True)


if __name__ == "__main__":
    main()
