#!/home/ovais/miniconda/envs/qwen_vl/bin/python
"""
Strict Controlled Ablation: Replacing CoT Qwen3-VL-8B with Non-CoT Qwen3-VL-8B
in the Supervised Autoencoder (SAE-50 / linear50) + Layer-10 Tapped Q-Former Pipeline.

Stages:
  1. Extract 1024D EVA-CLIP (EVA01-g-14) text embeddings for Non-CoT Qwen3-VL-8B
     (from evalmi_train_32k_prompted_Qwen3-VL-8B.csv) and compare directly against
     CoT Qwen3-VL-8B embeddings on the overlapping EvalMI split.
  2. Train 4 Per-Aspect SupervisedLinearAE50 (1024 -> 50 -> 1024 + 50 -> 1 MOS)
     models on Non-CoT Qwen3-VL-8B, project all EvalMI & Cross-Dataset descriptions
     into the 50D subspace, and benchmark SAE-50 standalone metrics (CoT vs Non-CoT).
  3. Train the Layer-10 Tapped Q-Former (qformer_4desc_layer10.py architecture,
     SEED=42, TAP_LAYER=10, LAMBDA_AUX=0.5, LR=1e-4, BATCH_SIZE=8, NUM_EPOCHS=10)
     using the Non-CoT SAE-50 target embeddings (testing both exact-mask parity with
     the original CoT embeddings dict and full 10K coverage).
  4. Evaluate CoT Layer-10 vs Non-CoT Layer-10 head-to-head across:
       - EvalMI Val
       - AGHI-QA Test (800) [Zero-Shot & 5-Step Desc+ITC TTA]
       - AGIQA-20K Test (1,320) [Zero-Shot & 5-Step Desc+ITC TTA]
       - Q-Eval Test (500 & Full) [Zero-Shot & 5-Step Desc+ITC TTA]
       - HPDv2 Test (7,725 pairs) [Zero-Shot]
"""

import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["WANDB_MODE"] = "offline"

import sys
import time
import json
import random
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, TensorDataset, DataLoader
from torchvision import transforms
from scipy.stats import spearmanr, pearsonr
import open_clip
from lavis.models import load_model_and_preprocess

SEED = 42
TAP_LAYER = 10
LAMBDA_AUX = 0.5
EVA_CLIP_DIM = 50
QFORMER_DIM = 768
BATCH_SIZE = 8
NUM_EPOCHS = 10
LR = 1e-4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

OUT_DIR = "/home/ovais/QFormer_IQA_TTA/checkpoints/linear50_nocot_qwen3vl_attnpool_layer10_seed42"
os.makedirs(OUT_DIR, exist_ok=True)

NOCOT_CSV = "/home/ovais/QFormer_IQA_TTA/checkpoints/evalmi_train_32k_zero_cot/evalmi_train_32k_prompted_Qwen3-VL-8B.csv"
COT_EMB_PT = "/home/ovais/xaigd_work/evalmi_10_samples/linear50/evalmi_20k_4desc_linear50_embeddings.pt"
COT_LINEAR_DIR = "/home/ovais/xaigd_work/evalmi_10_samples/linear50"
COT_L10_CKPT = "/home/ovais/QFormer_IQA_TTA/checkpoints/linear50_attnpool_layer10_seed42/best_layer10.pth"

NOCOT_EVACLIP_CACHE = os.path.join(OUT_DIR, "evalmi_32k_nocot_qwen3vl_evaclip1024.pt")
NOCOT_EMB_PT = os.path.join(OUT_DIR, "evalmi_32k_nocot_qwen3vl_linear50_embeddings.pt")
NOCOT_CROSS_EMB_PT = os.path.join(OUT_DIR, "cross_datasets_nocot_sae_linear50.pt")
NOCOT_L10_CKPT = os.path.join(OUT_DIR, "best_layer10.pth")
RESULTS_JSON = os.path.join(OUT_DIR, "cot_vs_nocot_layer10_full_comparison.json")

EVALMI_SPLIT_DIR = "/home/ovais/QFormer_IQA_TTA/Evalmi_new"
EVALMI_IMG_ROOT = "/home/ovais/EvalMi-50K/AIGI2025"
SPLIT_BASE = "/home/ovais/QFormer_IQA_TTA/evaluation/cross_database/important split files"
DATASET_BASE = "/home/ovais/QFormer_IQA_TTA/remote_mirror/media/parth/021f75bf-bae8-49ef-86a5-28ca19171835/parth/dataset"
AGHI_IMG_ROOT = "/home/ovais/dataset_extract/AGHI-QA/images/images"

ASPECTS = [
    ("technical", "Technical Quality"),
    ("aesthetics", "Aesthetics"),
    ("naturalness", "Naturalness"),
    ("defects", "Generated Defects"),
]


def set_seed(s=SEED):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def compute_srcc_plcc(pred, gt):
    pred = np.asarray(pred, dtype=np.float64).ravel()
    gt = np.asarray(gt, dtype=np.float64).ravel()
    sr, _ = spearmanr(pred, gt)
    pl, _ = pearsonr(pred, gt)
    return float(sr), float(pl)


# ─────────────────────────────────────────────────────────────
# STAGE 1 & 2: SUPERVISED LINEAR AUTOENCODER (1024 -> 50 -> 1024 + 50 -> 1 MOS)
# ─────────────────────────────────────────────────────────────
class SupervisedLinearAE50(nn.Module):
    def __init__(self, in_dim=1024, bottleneck_dim=50):
        super().__init__()
        self.encoder = nn.Linear(in_dim, bottleneck_dim)
        self.decoder = nn.Linear(bottleneck_dim, in_dim)
        self.predictor = nn.Linear(bottleneck_dim, 1)

    def forward(self, x):
        z = self.encoder(x)
        x_hat = self.decoder(z)
        mos_hat = self.predictor(z).squeeze(-1)
        return z, x_hat, mos_hat


def train_supervised_ae50(X_train, y_train, X_test, y_test, epochs=60, lr=2e-3, mos_weight=2.0):
    set_seed(SEED)
    model = SupervisedLinearAE50(in_dim=X_train.shape[1], bottleneck_dim=50).to(DEVICE)
    with torch.no_grad():
        X_mean = X_train.mean(dim=0).to(DEVICE)
        Xc = X_train.to(DEVICE) - X_mean.unsqueeze(0)
        _, _, Vh = torch.linalg.svd(Xc, full_matrices=False)
        V50 = Vh[:50, :]
        model.encoder.weight.copy_(V50)
        model.encoder.bias.copy_(-V50 @ X_mean)
        model.decoder.weight.copy_(V50.T)
        model.decoder.bias.copy_(X_mean)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    ds = TensorDataset(X_train, y_train)
    loader = DataLoader(ds, batch_size=256, shuffle=True)

    model.train()
    for _ in range(epochs):
        for bx, by in loader:
            bx, by = bx.to(DEVICE), by.to(DEVICE)
            opt.zero_grad()
            z, x_hat, mos_hat = model(bx)
            loss_rec = F.mse_loss(x_hat, bx) + 0.1 * (1.0 - F.cosine_similarity(x_hat, bx, dim=-1)).mean()
            loss_mos = F.mse_loss(mos_hat, by)
            loss = loss_rec + mos_weight * loss_mos
            loss.backward()
            opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        z_tr, xhat_tr, mhat_tr = model(X_train.to(DEVICE))
        z_te, xhat_te, mhat_te = model(X_test.to(DEVICE))
        rec_mse = float(F.mse_loss(xhat_te, X_test.to(DEVICE)).item())
        rec_cos = float(F.cosine_similarity(xhat_te, X_test.to(DEVICE), dim=-1).mean().item())

    sr, pl = compute_srcc_plcc(mhat_te.cpu().numpy(), y_test.numpy())
    return {
        "model": model,
        "z_train": z_tr.cpu(),
        "z_test": z_te.cpu(),
        "pred_test": mhat_te.cpu().numpy(),
        "rec_mse": rec_mse,
        "rec_cos": rec_cos,
        "srcc": sr,
        "plcc": pl,
    }


def ridge_mos_probe(Z_train, y_train, Z_test, y_test, alpha=10.0):
    N, D = Z_train.shape
    mean = Z_train.mean(axis=0, keepdims=True)
    std = Z_train.std(axis=0, keepdims=True) + 1e-6
    Xtr = (Z_train - mean) / std
    Xte = (Z_test - mean) / std
    Xtr_b = np.concatenate([Xtr, np.ones((Xtr.shape[0], 1))], axis=1)
    Xte_b = np.concatenate([Xte, np.ones((Xte.shape[0], 1))], axis=1)
    I = np.eye(D + 1)
    I[-1, -1] = 0.0
    w = np.linalg.solve(Xtr_b.T @ Xtr_b + alpha * I, Xtr_b.T @ y_train)
    pred_te = Xte_b @ w
    sr, pl = compute_srcc_plcc(pred_te, y_test)
    return pred_te, sr, pl


def run_stage1_and_stage2_sae():
    print("\n" + "=" * 90)
    print("  STAGE 1 & 2: NON-COT QWEN3-VL-8B 1024D EVA-CLIP EXTRACTION & SAE-50 TRAINING")
    print("=" * 90)

    df_train_pt1 = pd.read_csv(f"{EVALMI_SPLIT_DIR}/evalmi_train_full_gen_responses_PT1.csv")
    df_train_pt1.columns = df_train_pt1.columns.str.strip()
    mos_map = dict(zip(df_train_pt1["image_name"].astype(str), df_train_pt1["gt_score"].astype(float)))

    df_nocot = pd.read_csv(NOCOT_CSV)
    df_nocot.columns = df_nocot.columns.str.strip()
    df_nocot["image_name"] = df_nocot["image_name"].astype(str)
    df_nocot = df_nocot.drop_duplicates("image_name").reset_index(drop=True)
    df_nocot["gt_score"] = df_nocot["image_name"].map(mos_map)
    df_nocot = df_nocot.dropna(subset=["gt_score"]).reset_index(drop=True)
    print(f"Loaded Non-CoT Qwen3-VL-8B descriptions: {len(df_nocot):,} valid EvalMI train images.")

    if os.path.exists(NOCOT_EVACLIP_CACHE):
        print(f"Loading cached Non-CoT 1024D EVA-CLIP embeddings from {NOCOT_EVACLIP_CACHE}...")
        nocot_cache = torch.load(NOCOT_EVACLIP_CACHE, map_location="cpu")
    else:
        print("Extracting 1024D EVA01-g-14 text embeddings for 32,269 Non-CoT Qwen3-VL-8B descriptions...")
        clip_model, _, _ = open_clip.create_model_and_transforms("EVA01-g-14", pretrained="laion400m_s11b_b41k")
        clip_model = clip_model.to(DEVICE).eval()
        tokenizer = open_clip.get_tokenizer("EVA01-g-14")

        nocot_cache = {
            "image_names": df_nocot["image_name"].tolist(),
            "mos": torch.tensor(df_nocot["gt_score"].values, dtype=torch.float32),
        }
        bs = 256
        for short, col in ASPECTS:
            texts = df_nocot[col].fillna("").astype(str).tolist()
            feats_list = []
            for i in tqdm(range(0, len(texts), bs), desc=f"EVA01-g-14 [{short}]"):
                toks = tokenizer(texts[i : i + bs]).to(DEVICE)
                with torch.no_grad():
                    with torch.cuda.amp.autocast(dtype=torch.float16):
                        f = clip_model.encode_text(toks)
                    f = F.normalize(f.float(), dim=-1)
                feats_list.append(f.cpu())
            nocot_cache[short] = torch.cat(feats_list, dim=0)

        torch.save(nocot_cache, NOCOT_EVACLIP_CACHE)
        del clip_model
        torch.cuda.empty_cache()
        print(f"Saved Non-CoT 1024D cache to {NOCOT_EVACLIP_CACHE}")

    # Compare CoT vs Non-CoT SAE-50 on the exact 8,172 overlapping EvalMI images cached in llm3_evaclip1024_cache.pt
    sae_comparison = {"cot": {}, "nocot_same_8172": {}, "nocot_full_32k": {}}
    llm3_cache_path = "/home/ovais/QFormer_IQA_TTA/scratch/llm3_evaclip1024_cache.pt"
    if os.path.exists(llm3_cache_path):
        cot_cache = torch.load(llm3_cache_path, map_location="cpu")
        cot_names = cot_cache["image_names"]
        nocot_idx_map = {nm: idx for idx, nm in enumerate(nocot_cache["image_names"])}
        valid_pairs = [(i, nocot_idx_map[nm]) for i, nm in enumerate(cot_names) if nm in nocot_idx_map]
        cot_indices = [p[0] for p in valid_pairs]
        nc_indices = [p[1] for p in valid_pairs]

        M = len(valid_pairs)
        set_seed(SEED)
        perm = np.random.permutation(M)
        n_tr = int(0.8 * M)
        tr_idx, te_idx = perm[:n_tr], perm[n_tr:]

        y_cot = cot_cache["mos"][cot_indices]
        y_tr, y_te = y_cot[tr_idx], y_cot[te_idx]

        z_tr_cot_all, z_te_cot_all = [], []
        z_tr_nc_all, z_te_nc_all = [], []
        preds_cot_4, preds_nc_4 = [], []

        print(f"\n--- Head-to-Head SAE-50 Benchmark on {M:,} Identical EvalMI Images (80/20 Train/Test Split) ---")
        for short, _ in ASPECTS:
            X_cot = cot_cache[f"qwen_{short}"][cot_indices]
            X_nc = nocot_cache[short][nc_indices]

            res_cot = train_supervised_ae50(X_cot[tr_idx], y_tr, X_cot[te_idx], y_te)
            res_nc = train_supervised_ae50(X_nc[tr_idx], y_tr, X_nc[te_idx], y_te)

            sae_comparison["cot"][short] = {
                "srcc": round(res_cot["srcc"], 4),
                "plcc": round(res_cot["plcc"], 4),
                "rec_cos": round(res_cot["rec_cos"], 4),
            }
            sae_comparison["nocot_same_8172"][short] = {
                "srcc": round(res_nc["srcc"], 4),
                "plcc": round(res_nc["plcc"], 4),
                "rec_cos": round(res_nc["rec_cos"], 4),
                "delta_srcc": round(res_nc["srcc"] - res_cot["srcc"], 4),
            }
            z_tr_cot_all.append(res_cot["z_train"].numpy())
            z_te_cot_all.append(res_cot["z_test"].numpy())
            z_tr_nc_all.append(res_nc["z_train"].numpy())
            z_te_nc_all.append(res_nc["z_test"].numpy())
            preds_cot_4.append(res_cot["pred_test"])
            preds_nc_4.append(res_nc["pred_test"])
            print(
                f"  Aspect [{short:11s}] | CoT SAE-50 SRCC={res_cot['srcc']:.4f} (PLCC={res_cot['plcc']:.4f}, RecCos={res_cot['rec_cos']:.4f}) "
                f"| Non-CoT SAE-50 SRCC={res_nc['srcc']:.4f} (PLCC={res_nc['plcc']:.4f}, RecCos={res_nc['rec_cos']:.4f}) "
                f"| Delta SRCC={res_nc['srcc'] - res_cot['srcc']:+.4f}"
            )

        # 4-Aspect Mean & 200D Ridge Probe
        sr_cot_mean, pl_cot_mean = compute_srcc_plcc(np.mean(preds_cot_4, axis=0), y_te.numpy())
        sr_nc_mean, pl_nc_mean = compute_srcc_plcc(np.mean(preds_nc_4, axis=0), y_te.numpy())
        _, sr_cot_ridge, pl_cot_ridge = ridge_mos_probe(np.concatenate(z_tr_cot_all, axis=1), y_tr.numpy(), np.concatenate(z_te_cot_all, axis=1), y_te.numpy())
        _, sr_nc_ridge, pl_nc_ridge = ridge_mos_probe(np.concatenate(z_tr_nc_all, axis=1), y_tr.numpy(), np.concatenate(z_te_nc_all, axis=1), y_te.numpy())

        sae_comparison["cot"]["mean_4aspect"] = {"srcc": round(sr_cot_mean, 4), "plcc": round(pl_cot_mean, 4)}
        sae_comparison["nocot_same_8172"]["mean_4aspect"] = {"srcc": round(sr_nc_mean, 4), "plcc": round(pl_nc_mean, 4), "delta_srcc": round(sr_nc_mean - sr_cot_mean, 4)}
        sae_comparison["cot"]["ridge_200d"] = {"srcc": round(sr_cot_ridge, 4), "plcc": round(pl_cot_ridge, 4)}
        sae_comparison["nocot_same_8172"]["ridge_200d"] = {"srcc": round(sr_nc_ridge, 4), "plcc": round(pl_nc_ridge, 4), "delta_srcc": round(sr_nc_ridge - sr_cot_ridge, 4)}
        print(f"  [4-Aspect Mean]     | CoT SRCC={sr_cot_mean:.4f} | Non-CoT SRCC={sr_nc_mean:.4f} | Delta={sr_nc_mean - sr_cot_mean:+.4f}")
        print(f"  [4x50D=200D Ridge]  | CoT SRCC={sr_cot_ridge:.4f} | Non-CoT SRCC={sr_nc_ridge:.4f} | Delta={sr_nc_ridge - sr_cot_ridge:+.4f}")

    # Train final Non-CoT SAE-50 models on the 32,269 Non-CoT descriptions and project all 32,269 images into [4, 50]
    N_all = len(nocot_cache["image_names"])
    set_seed(SEED)
    perm_all = np.random.permutation(N_all)
    n_tr_all = int(0.85 * N_all)
    tr_all, te_all = perm_all[:n_tr_all], perm_all[n_tr_all:]
    y_all = nocot_cache["mos"]

    sae_models = {}
    z_all_per_aspect = []
    print(f"\n--- Training Full Non-CoT SAE-50 Models on {N_all:,} EvalMI Images ---")
    for short, _ in ASPECTS:
        X_full = nocot_cache[short]
        res_full = train_supervised_ae50(X_full[tr_all], y_all[tr_all], X_full[te_all], y_all[te_all])
        sae_models[short] = res_full["model"]
        sae_comparison["nocot_full_32k"][short] = {
            "srcc": round(res_full["srcc"], 4),
            "plcc": round(res_full["plcc"], 4),
            "rec_cos": round(res_full["rec_cos"], 4),
        }
        with torch.no_grad():
            z_full, _, _ = res_full["model"](X_full.to(DEVICE))
        z_all_per_aspect.append(z_full.cpu())
        torch.save(
            {
                "weight": res_full["model"].encoder.weight.detach().cpu(),
                "bias": res_full["model"].encoder.bias.detach().cpu(),
                "state_dict": res_full["model"].state_dict(),
            },
            os.path.join(OUT_DIR, f"{short}_encoder_transform.pt"),
        )
        print(f"  Full Non-CoT SAE-50 [{short:11s}] | Held-out SRCC={res_full['srcc']:.4f} | PLCC={res_full['plcc']:.4f} | RecCos={res_full['rec_cos']:.4f}")

    # Stack to [N_all, 4, 50]
    Z_stacked = torch.stack(z_all_per_aspect, dim=1)  # [32269, 4, 50]
    nocot_emb_dict = {nm: Z_stacked[i] for i, nm in enumerate(nocot_cache["image_names"])}
    torch.save(nocot_emb_dict, NOCOT_EMB_PT)
    print(f"Saved {len(nocot_emb_dict):,} Non-CoT [4, 50] embeddings to {NOCOT_EMB_PT}")

    # Project Cross-Dataset 1024D EVA-CLIP embeddings through the new Non-CoT SAE-50 encoders
    cross_1024_path = "/home/ovais/QFormer_IQA_TTA/checkpoints/cross_dataset_4desc/cross_datasets_4desc_evaclip1024.pt"
    if os.path.exists(cross_1024_path):
        cross_1024 = torch.load(cross_1024_path, map_location="cpu")
        cross_50_dict = {}
        with torch.no_grad():
            W_stack = torch.stack([sae_models[s].encoder.weight.detach().cpu() for s, _ in ASPECTS], dim=0)  # [4, 50, 1024]
            b_stack = torch.stack([sae_models[s].encoder.bias.detach().cpu() for s, _ in ASPECTS], dim=0)    # [4, 50]
            for img_nm, t_4_1024 in cross_1024.items():
                x_n = F.normalize(t_4_1024.float(), dim=-1)  # [4, 1024]
                z_4_50 = torch.einsum("akd,ad->ak", W_stack, x_n) + b_stack
                cross_50_dict[img_nm] = z_4_50
        torch.save(cross_50_dict, NOCOT_CROSS_EMB_PT)
        print(f"Saved {len(cross_50_dict):,} Cross-Dataset 50D embeddings projected via Non-CoT SAE-50 to {NOCOT_CROSS_EMB_PT}")

    return sae_comparison, nocot_emb_dict


# ─────────────────────────────────────────────────────────────
# STAGE 3 & 4: LAYER-10 TAPPED Q-FORMER TRAINING & EVALUATION
# Exact architecture of training/pretrain/4desc_variants/qformer_4desc_layer10.py
# ─────────────────────────────────────────────────────────────
class Regressor(nn.Module):
    def __init__(self, in_dim, hid_dim, out_dim=1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hid_dim), nn.ReLU(), nn.Linear(hid_dim, out_dim))

    def forward(self, x):
        return self.net(x)


class SharedAttentionDescriptionHeads(nn.Module):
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
        return torch.stack(
            [
                self.head_technical(attn_out[:, 0, :]),
                self.head_aesthetics(attn_out[:, 1, :]),
                self.head_naturalness(attn_out[:, 2, :]),
                self.head_defects(attn_out[:, 3, :]),
            ],
            dim=1,
        )


class QformerWrapper(nn.Module):
    def __init__(self, device, is_eval=False, tap_layer=TAP_LAYER):
        super().__init__()
        model, _, _ = load_model_and_preprocess(
            name="blip2_feature_extractor", model_type="pretrain", is_eval=is_eval, device=device
        )
        self.model = model.to(device)
        self.device = device
        self.tap_layer = tap_layer
        self._intermediate = None
        self.vit_cache = {}
        self.model.Qformer.bert.encoder.layer[tap_layer - 1].register_forward_hook(self._hook)

    def _hook(self, module, inp, out):
        self._intermediate = out[0]

    def get_img_emb(self, images, image_names=None, use_cache=True):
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

    def forward_from_img_emb(self, img_emb, prompts, descs=None):
        B = img_emb.size(0)
        img_atts = torch.ones(img_emb.size()[:-1], dtype=torch.long, device=self.device)
        query_tokens = self.model.query_tokens.expand(B, -1, -1)

        text_feats = None
        if descs is not None:
            tok_d = self.model.tokenizer(descs, return_tensors="pt", padding=True, truncation=True).to(self.device)
            t_out = self.model.Qformer.bert(tok_d.input_ids, attention_mask=tok_d.attention_mask, return_dict=True)
            text_feats = self.model.text_proj(t_out.last_hidden_state[:, 0, :]).float()

        tok_p = self.model.tokenizer(prompts, return_tensors="pt", padding=True, truncation=True).to(self.device)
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
        mm_q = mm_out.last_hidden_state[:, : query_tokens.size(1), :]
        mm_mean = mm_q.mean(dim=1).float()
        inter_q = self._intermediate[:, : query_tokens.size(1), :].float()
        return text_feats, mm_mean, inter_q

    def forward_text_unimodal(self, texts):
        tok = self.model.tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=512).to(self.device)
        text_out = self.model.Qformer.bert(tok.input_ids, attention_mask=tok.attention_mask, return_dict=True)
        return text_out.last_hidden_state[:, 0, :].float()


class FastQFormerDataset(Dataset):
    def __init__(self, img_root, csv_path=None, df=None, embeddings_dict=None, sample_n=None, seed=SEED):
        self.df = pd.read_csv(csv_path) if csv_path is not None else df.copy().reset_index(drop=True)
        self.df.columns = self.df.columns.str.strip()
        self.df = self.df.dropna(subset=["gt_score"]).reset_index(drop=True)
        if sample_n and len(self.df) > sample_n:
            self.df = self.df.sample(n=sample_n, random_state=seed).reset_index(drop=True)
        self.df["prompt"] = self.df["prompt"].fillna("") if "prompt" in self.df.columns else ""
        if "gen_answer" in self.df.columns:
            self.df["gen_answer"] = self.df["gen_answer"].fillna("")
        else:
            self.df["gen_answer"] = ""
        self.img_root = img_root
        self.embeddings_dict = embeddings_dict
        self.skip_pil = False
        self.image_tf = transforms.Compose(
            [
                transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=(0.48145466, 0.4578275, 0.40821073),
                    std=(0.26862954, 0.26130258, 0.27577711),
                ),
            ]
        )

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_name = str(row["image_name"])
        if self.skip_pil:
            image = torch.empty(0)
        else:
            image_path = os.path.join(self.img_root, img_name)
            if not os.path.exists(image_path):
                fb = os.path.join(self.img_root, os.path.basename(img_name))
                if os.path.exists(fb):
                    image_path = fb
            image = self.image_tf(Image.open(image_path).convert("RGB"))

        gt = torch.tensor(float(row["gt_score"]), dtype=torch.float32)
        desc_emb = torch.zeros(4, EVA_CLIP_DIM)
        if self.embeddings_dict is not None and img_name in self.embeddings_dict:
            desc_emb = self.embeddings_dict[img_name].float()

        return {
            "image": image,
            "prompt": str(row["prompt"]),
            "description": str(row["gen_answer"]),
            "image_name": img_name,
            "gt_score": gt,
            "desc_embeddings": desc_emb,
        }


def collate_fn(batch):
    has_pil = batch[0]["image"].numel() > 0
    return {
        "images": torch.stack([b["image"] for b in batch]) if has_pil else None,
        "prompts": [b["prompt"] for b in batch],
        "descs": [b["description"] for b in batch],
        "image_names": [b["image_name"] for b in batch],
        "gt_scores": torch.stack([b["gt_score"] for b in batch]),
        "desc_embeddings": torch.stack([b["desc_embeddings"] for b in batch]),
    }


def prewarm_vit_cache(qformer, ds, label="Dataset"):
    # Load any existingEvalMI ViT cache on disk first
    disk_cache_path = "/home/ovais/QFormer_IQA_TTA/scratch/evalmi_metagate_vit_cache.pt"
    if os.path.exists(disk_cache_path) and len(qformer.vit_cache) == 0:
        print(f"Pre-loading existing EvalMI ViT cache from {disk_cache_path}...")
        d_cache = torch.load(disk_cache_path, map_location="cpu")
        for k, v in d_cache.items():
            qformer.vit_cache[str(k)] = v.half().cpu()
        del d_cache

    missing_indices = [i for i, nm in enumerate(ds.df["image_name"].astype(str)) if nm not in qformer.vit_cache]
    if len(missing_indices) > 0:
        print(f"Pre-extracting ViT-g/14 features for {len(missing_indices):,} / {len(ds):,} images in {label} (batch_size=64)...")
        sub_df = ds.df.iloc[missing_indices].reset_index(drop=True)
        sub_ds = FastQFormerDataset(ds.img_root, df=sub_df, embeddings_dict=None)
        sub_loader = DataLoader(sub_ds, batch_size=64, shuffle=False, collate_fn=collate_fn, num_workers=8, pin_memory=True)
        for batch in tqdm(sub_loader, desc=f"ViT Cache [{label}]"):
            qformer.get_img_emb(batch["images"], image_names=batch["image_names"], use_cache=True)
    ds.skip_pil = True


@torch.no_grad()
def evaluate_split(qformer, regressor_mm, desc_heads, loader, compute_aux=False):
    qformer.eval()
    regressor_mm.eval()
    desc_heads.eval()
    preds, gts = [], []
    tot_aux = [0.0, 0.0, 0.0, 0.0]
    valid_aux_steps = 0
    cos_loss_fn = nn.CosineEmbeddingLoss(reduction="mean")

    for batch in loader:
        img_emb, _ = qformer.get_img_emb(batch["images"], image_names=batch["image_names"], use_cache=True)
        _, mm_mean, inter_tokens = qformer.forward_from_img_emb(img_emb, batch["prompts"], descs=None)
        pred_mm = regressor_mm(mm_mean).squeeze(-1)
        preds.append(pred_mm.cpu())
        gts.append(batch["gt_scores"].cpu())

        if compute_aux:
            tgt_embs = batch["desc_embeddings"].to(DEVICE)
            mask = tgt_embs.abs().sum(dim=(1, 2)) > 0
            if mask.any():
                pred_embs = desc_heads(inter_tokens)[mask]
                t_valid = tgt_embs[mask]
                ones = torch.ones(pred_embs.size(0), device=DEVICE)
                for h in range(4):
                    tot_aux[h] += cos_loss_fn(pred_embs[:, h, :], t_valid[:, h, :], ones).item()
                valid_aux_steps += 1

    p_np = torch.cat(preds).numpy()
    g_np = torch.cat(gts).numpy()
    srcc, plcc = compute_srcc_plcc(p_np, g_np)
    aux_dict = {}
    if compute_aux and valid_aux_steps > 0:
        for h, nm in enumerate(["tech", "aes", "nat", "def"]):
            aux_dict[nm] = round(tot_aux[h] / valid_aux_steps, 4)
        aux_dict["mean"] = round(sum(aux_dict.values()) / 4.0, 4)
    return srcc, plcc, aux_dict


def run_tta_eval_on_dataset(qformer, regressor_mm, desc_heads, text_proj, df_sub, cross_vit_cache, emb_dict, steps=5, lr=1e-3, itc_weight=0.5, desc_tag="TTA"):
    qformer.eval()
    regressor_mm.eval()
    desc_heads.eval()
    text_proj.eval()

    for p in qformer.model.parameters():
        p.requires_grad = False
    for p in regressor_mm.parameters():
        p.requires_grad = False
    for p in desc_heads.parameters():
        p.requires_grad = False
    for p in text_proj.parameters():
        p.requires_grad = False

    orig_query = qformer.model.query_tokens.detach().clone()
    qf_lns = [m for m in qformer.model.Qformer.modules() if isinstance(m, nn.LayerNorm)]
    orig_ln_states = [
        {"w": m.weight.detach().clone() if m.weight is not None else None,
         "b": m.bias.detach().clone() if m.bias is not None else None}
        for m in qf_lns
    ]

    opt_params = [qformer.model.query_tokens]
    qformer.model.query_tokens.requires_grad = True
    for m in qf_lns:
        if m.weight is not None:
            m.weight.requires_grad = True
            opt_params.append(m.weight)
        if m.bias is not None:
            m.bias.requires_grad = True
            opt_params.append(m.bias)

    cos_loss_fn = nn.CosineEmbeddingLoss()
    preds_zs, preds_tta, gts = [], [], []

    bs = 16
    for i in tqdm(range(0, len(df_sub), bs), desc=desc_tag, leave=False):
        b_df = df_sub.iloc[i : i + bs]
        img_names = [str(x) for x in b_df["image_name"].tolist()]
        prompts = [str(x) for x in b_df["prompt"].fillna("").tolist()]
        q_descs = [str(x) for x in b_df["quality_desc"].fillna("").tolist()]
        gt_b = b_df["gt_score"].astype(float).tolist()
        tgt_embs = torch.stack([emb_dict.get(nm, torch.zeros(4, 50)).float() for nm in img_names], dim=0).to(DEVICE)

        with torch.no_grad():
            img_emb = torch.stack([cross_vit_cache[nm] for nm in img_names], dim=0).to(DEVICE).float()
            qformer.model.query_tokens.copy_(orig_query)
            for m, st in zip(qf_lns, orig_ln_states):
                if m.weight is not None:
                    m.weight.copy_(st["w"])
                if m.bias is not None:
                    m.bias.copy_(st["b"])
            qformer.eval()
            _, mm_mean_zs, _ = qformer.forward_from_img_emb(img_emb, prompts, descs=None)
            p_zs = regressor_mm(mm_mean_zs).squeeze(-1)
            text_cls_frozen = qformer.forward_text_unimodal(q_descs)
            text_feat_proj = F.normalize(text_proj(text_cls_frozen), dim=-1)

        preds_zs.extend(p_zs.cpu().view(-1).tolist())
        gts.extend(gt_b)

        optimizer = torch.optim.AdamW(opt_params, lr=lr)
        qformer.train()
        for _ in range(steps):
            optimizer.zero_grad()
            _, mm_mean_step, inter_tokens = qformer.forward_from_img_emb(img_emb, prompts, descs=None)
            pred_embs = desc_heads(inter_tokens)
            pred_flat = pred_embs.reshape(-1, 50)
            tgt_flat = tgt_embs.reshape(-1, 50)
            ones = torch.ones(pred_flat.size(0), device=DEVICE)
            loss_desc = cos_loss_fn(pred_flat, tgt_flat, ones)

            mm_feat_proj = F.normalize(text_proj(mm_mean_step), dim=-1)
            itc_loss = (1.0 - F.cosine_similarity(mm_feat_proj, text_feat_proj, dim=-1)).mean()
            loss = loss_desc + itc_weight * itc_loss
            loss.backward()
            optimizer.step()

        qformer.eval()
        with torch.no_grad():
            _, mm_mean_after, _ = qformer.forward_from_img_emb(img_emb, prompts, descs=None)
            p_after = regressor_mm(mm_mean_after).squeeze(-1)
        preds_tta.extend(p_after.cpu().view(-1).tolist())

    # Restore snapshot
    with torch.no_grad():
        qformer.model.query_tokens.copy_(orig_query)
        for m, st in zip(qf_lns, orig_ln_states):
            if m.weight is not None:
                m.weight.copy_(st["w"])
            if m.bias is not None:
                m.bias.copy_(st["b"])

    zs_srcc, zs_plcc = compute_srcc_plcc(preds_zs, gts)
    tta_srcc, tta_plcc = compute_srcc_plcc(preds_tta, gts)
    return {
        "zs_srcc": round(zs_srcc, 4),
        "zs_plcc": round(zs_plcc, 4),
        "tta_srcc": round(tta_srcc, 4),
        "tta_plcc": round(tta_plcc, 4),
        "delta_srcc": round(tta_srcc - zs_srcc, 4),
        "delta_plcc": round(tta_plcc - zs_plcc, 4),
    }


def evaluate_checkpoint_full_suite(ckpt_path, qformer, val_loader, evalmi_emb_dict, cross_emb_dict, cross_vit_cache, cross_dfs, label="Model"):
    print(f"\n--- Full Benchmark Suite for [{label}] ({ckpt_path}) ---")
    ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    qformer.model.Qformer.load_state_dict(ckpt["qformer.Qformer"])
    with torch.no_grad():
        qformer.model.query_tokens.copy_(ckpt["query_tokens"].to(DEVICE))

    regressor_mm = Regressor(QFORMER_DIM, 256).to(DEVICE)
    regressor_mm.load_state_dict(ckpt["regressor_mm"])
    desc_heads = SharedAttentionDescriptionHeads().to(DEVICE)
    desc_heads.load_state_dict(ckpt["desc_heads"])
    text_proj = nn.Linear(768, 256).to(DEVICE)
    text_proj.load_state_dict(ckpt["text_proj"])

    # Update val_loader dataset embeddings_dict
    val_loader.dataset.embeddings_dict = evalmi_emb_dict
    val_srcc, val_plcc, val_aux = evaluate_split(qformer, regressor_mm, desc_heads, val_loader, compute_aux=True)
    print(f"  [{label}] EvalMI-Val ({len(val_loader.dataset):,}) -> SRCC: {val_srcc:.4f} | PLCC: {val_plcc:.4f} | AuxCosLoss: {val_aux}")

    suite_res = {
        "best_epoch": int(ckpt.get("epoch", -1)),
        "evalmi_val": {"srcc": round(val_srcc, 4), "plcc": round(val_plcc, 4), "aux_loss": val_aux},
    }

    for ds_name, df_sub in cross_dfs.items():
        r = run_tta_eval_on_dataset(
            qformer, regressor_mm, desc_heads, text_proj, df_sub, cross_vit_cache, cross_emb_dict,
            steps=5, lr=1e-3, itc_weight=0.5, desc_tag=f"{label} [{ds_name}]"
        )
        suite_res[ds_name] = r
        print(
            f"  [{label}] {ds_name:15s} -> ZS SRCC: {r['zs_srcc']:.4f} (PLCC: {r['zs_plcc']:.4f}) "
            f"| 5-Step TTA SRCC: {r['tta_srcc']:.4f} (PLCC: {r['tta_plcc']:.4f}) | TTA Delta: {r['delta_srcc']:+.4f}"
        )

    return suite_res


def main():
    t_start = time.time()
    sae_comparison, nocot_emb_dict = run_stage1_and_stage2_sae()

    print("\n" + "=" * 90)
    print("  STAGE 3: TRAINING LAYER-10 TAPPED Q-FORMER WITH NON-COT QWEN3-VL-8B SAE-50")
    print("=" * 90)

    set_seed(SEED)
    qformer = QformerWrapper(device=DEVICE, is_eval=False, tap_layer=TAP_LAYER).to(DEVICE)
    TEXT_DIM = getattr(qformer.model.text_proj, "out_features", 256)
    regressor_mm = Regressor(QFORMER_DIM, 256).to(DEVICE)
    regressor_text = Regressor(TEXT_DIM, 128).to(DEVICE)
    desc_heads = SharedAttentionDescriptionHeads().to(DEVICE)

    for p in qformer.model.parameters():
        p.requires_grad = False
    qformer.model.query_tokens.requires_grad = True
    for p in qformer.model.Qformer.parameters():
        p.requires_grad = True
    for p in qformer.model.text_proj.parameters():
        p.requires_grad = True

    trainable_params = (
        [p for p in qformer.model.parameters() if p.requires_grad]
        + list(regressor_mm.parameters())
        + list(regressor_text.parameters())
        + list(desc_heads.parameters())
    )
    print(f"Trainable parameters: {sum(p.numel() for p in trainable_params):,}")

    # Exact same train (sample_n=10000, seed=42) and val splits
    cot_evalmi_emb = torch.load(COT_EMB_PT, map_location="cpu")
    df_val_raw = pd.read_csv(f"{EVALMI_SPLIT_DIR}/evalmi_val_full_gen_responses_PT1.csv")
    df_val_raw.columns = df_val_raw.columns.str.strip()
    df_val_sub = df_val_raw[df_val_raw["image_name"].astype(str).isin(cot_evalmi_emb)].reset_index(drop=True)
    print(f"Using EvalMI-Val verified subset: {len(df_val_sub):,} images")

    train_ds = FastQFormerDataset(
        img_root=EVALMI_IMG_ROOT,
        csv_path=f"{EVALMI_SPLIT_DIR}/evalmi_train_full_gen_responses_PT1.csv",
        embeddings_dict=nocot_emb_dict,
        sample_n=10000,
        seed=SEED,
    )
    val_ds = FastQFormerDataset(
        img_root=EVALMI_IMG_ROOT,
        df=df_val_sub,
        embeddings_dict=nocot_emb_dict,
    )

    prewarm_vit_cache(qformer, train_ds, label="EvalMI-Train-10K")
    prewarm_vit_cache(qformer, val_ds, label=f"EvalMI-Val-{len(val_ds)}")

    # Free visual encoder from GPU during Q-Former training since all 18,051 ViT features are cached in RAM
    del qformer.model.visual_encoder
    del qformer.model.ln_vision
    torch.cuda.empty_cache()

    set_seed(SEED)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, collate_fn=collate_fn, num_workers=0)

    mse_loss = nn.MSELoss()
    cos_loss = nn.CosineEmbeddingLoss()
    optimizer = torch.optim.AdamW(trainable_params, lr=LR)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)

    best_srcc = -1.0
    train_history = []

    for epoch in range(NUM_EPOCHS):
        t0 = time.time()
        qformer.train()
        regressor_mm.train()
        regressor_text.train()
        desc_heads.train()

        tot_loss = tot_mse = tot_aux = 0.0
        steps = 0

        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS} [Train Non-CoT L10]", leave=False):
            img_emb, _ = qformer.get_img_emb(None, image_names=batch["image_names"], use_cache=True)
            prompts = batch["prompts"]
            descs = batch["descs"]
            gt = batch["gt_scores"].to(DEVICE)
            tgt_embs = batch["desc_embeddings"].to(DEVICE)

            optimizer.zero_grad()
            text_feat, mm_mean, inter_tokens = qformer.forward_from_img_emb(img_emb, prompts, descs)

            pred_mm = regressor_mm(mm_mean).squeeze(-1)
            pred_text = regressor_text(text_feat).squeeze(-1)
            loss_mse = mse_loss(pred_mm, gt) + mse_loss(pred_text, gt)

            pred_embs = desc_heads(inter_tokens)
            pred_flat = pred_embs.reshape(-1, EVA_CLIP_DIM)
            tgt_flat = tgt_embs.reshape(-1, EVA_CLIP_DIM)
            ones = torch.ones(pred_flat.size(0), device=DEVICE)
            loss_aux = cos_loss(pred_flat, tgt_flat, ones)

            loss = loss_mse + LAMBDA_AUX * loss_aux
            loss.backward()
            optimizer.step()

            tot_loss += loss.item()
            tot_mse += loss_mse.item()
            tot_aux += loss_aux.item()
            steps += 1

        val_srcc, val_plcc, val_aux = evaluate_split(qformer, regressor_mm, desc_heads, val_loader, compute_aux=True)
        scheduler.step(val_srcc)
        elapsed = time.time() - t0

        imp = ""
        if val_srcc > best_srcc:
            best_srcc = val_srcc
            imp = " ★ BEST"
            torch.save(
                {
                    "qformer.Qformer": qformer.model.Qformer.state_dict(),
                    "query_tokens": qformer.model.query_tokens.detach().cpu(),
                    "regressor_mm": regressor_mm.state_dict(),
                    "regressor_text": regressor_text.state_dict(),
                    "text_proj": qformer.model.text_proj.state_dict(),
                    "desc_heads": desc_heads.state_dict(),
                    "epoch": epoch + 1,
                    "best_srcc": best_srcc,
                    "val_plcc": val_plcc,
                },
                NOCOT_L10_CKPT,
            )

        row = {
            "epoch": epoch + 1,
            "train_loss": round(tot_loss / max(1, steps), 5),
            "train_mse": round(tot_mse / max(1, steps), 5),
            "train_aux": round(tot_aux / max(1, steps), 5),
            "val_srcc": round(val_srcc, 4),
            "val_plcc": round(val_plcc, 4),
            "best_srcc": round(best_srcc, 4),
            "val_aux": val_aux,
            "time_sec": round(elapsed, 1),
        }
        train_history.append(row)
        print(
            f"  Epoch {epoch+1:2d}/{NUM_EPOCHS}{imp:7s} ({elapsed:.1f}s) | TrainLoss={row['train_loss']:.4f} "
            f"(MSE={row['train_mse']:.4f}, Aux={row['train_aux']:.4f}) | Val SRCC={val_srcc:.4f} (Best={best_srcc:.4f}) | PLCC={val_plcc:.4f}"
        )

    # ─────────────────────────────────────────────────────────────
    # STAGE 4: HEAD-TO-HEAD EVALUATION (COT LAYER-10 vs NON-COT LAYER-10)
    # ─────────────────────────────────────────────────────────────
    print("\n" + "=" * 90)
    print("  STAGE 4: HEAD-TO-HEAD EVALUATION (COT LAYER-10 vs NON-COT LAYER-10)")
    print("=" * 90)

    cross_vit_cache = torch.load("/home/ovais/QFormer_IQA_TTA/scratch/cross3_vit_cache.pt", map_location="cpu")
    cot_evalmi_emb = torch.load(COT_EMB_PT, map_location="cpu")
    cot_cross_emb = torch.load("/home/ovais/QFormer_IQA_TTA/checkpoints/cross_dataset_4desc/cross_datasets_4desc_linear50.pt", map_location="cpu")
    nocot_cross_emb = torch.load(NOCOT_CROSS_EMB_PT, map_location="cpu")

    def prep_cross_df(desc_csv, orig_csv, sample_n=None):
        df_d = pd.read_csv(desc_csv)
        df_d.columns = df_d.columns.str.strip()
        if "gt_score" not in df_d.columns and orig_csv is not None:
            df_o = pd.read_csv(orig_csv)
            df_o.columns = df_o.columns.str.strip()
            df_d = pd.merge(df_d, df_o[["image_name", "gt_score"]], on="image_name", how="inner")
        df_d = df_d.dropna(subset=["gt_score"]).reset_index(drop=True)
        df_d = df_d[df_d["image_name"].astype(str).isin(cross_vit_cache)].reset_index(drop=True)
        if "prompt" not in df_d.columns:
            df_d["prompt"] = ""
        desc_cols = ["Technical Quality", "Aesthetics", "Naturalness", "Generated Defects"]
        avail = [c for c in desc_cols if c in df_d.columns]
        df_d["quality_desc"] = df_d[avail].fillna("").agg(" ".join, axis=1)
        if sample_n is not None and len(df_d) > sample_n:
            df_d = df_d.sample(n=sample_n, random_state=SEED).reset_index(drop=True)
        return df_d

    cross_dfs = {
        "AGHI-QA (800)": prep_cross_df(
            "/home/ovais/QFormer_IQA_TTA/checkpoints/cross_dataset_4desc/AGHI-QA_4desc.csv",
            f"{SPLIT_BASE}/AGHI-QA/aghiqa_test_full_gen_responses_PT1.csv",
        ),
        "AGIQA-20K (1320)": prep_cross_df(
            "/home/ovais/QFormer_IQA_TTA/checkpoints/cross_dataset_4desc/A20K_4desc.csv",
            f"{SPLIT_BASE}/A20K_new/A20k_test_full_PT1_normalized.csv",
        ),
        "Q-Eval (500)": prep_cross_df(
            "/home/ovais/QFormer_IQA_TTA/checkpoints/cross_dataset_4desc/Q-Eval_4desc.csv",
            f"{SPLIT_BASE}/QEval_new/qeval_test_full_gen_responses_PT1_normalized.csv",
            sample_n=500,
        ),
    }

    cot_eval = evaluate_checkpoint_full_suite(
        COT_L10_CKPT, qformer, val_loader, cot_evalmi_emb, cot_cross_emb, cross_vit_cache, cross_dfs, label="CoT Layer-10 (Baseline)"
    )
    nocot_eval = evaluate_checkpoint_full_suite(
        NOCOT_L10_CKPT, qformer, val_loader, nocot_emb_dict, nocot_cross_emb, cross_vit_cache, cross_dfs, label="Non-CoT Layer-10 (New)"
    )

    final_out = {
        "sae50_comparison": sae_comparison,
        "nocot_layer10_training_history": train_history,
        "cot_layer10_eval": cot_eval,
        "nocot_layer10_eval": nocot_eval,
        "total_minutes": round((time.time() - t_start) / 60.0, 2),
    }
    with open(RESULTS_JSON, "w") as f:
        json.dump(final_out, f, indent=2)
    print(f"\nSaved complete comparison JSON to {RESULTS_JSON}")


if __name__ == "__main__":
    main()
