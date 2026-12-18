#!/home/ovais/miniconda/envs/qwen_vl/bin/python
"""
FULL 32,269-Image (`32K`) 100% Non-CoT Layer-10 Q-Former Training (Epochs 1..10)
+ Per-Epoch `Q-Eval-Full (8,566)` & Cross-Dataset Zero-Shot Evaluation
+ Stage-1 (9-Variant) & Stage-2 (10-Variant: All 4, LOO, Single-Loss, Desc50+Cos128) TTA Ablation Suite
=======================================================================================================
1. Uses ALL 32,269 `EvalMI-Train` images with 100% Non-CoT `Qwen3-VL-8B` 4-line descriptions
   (`evalmi_train_32k_prompted_Qwen3-VL-8B.csv`) and 100% Non-CoT SAE-50 (`[4, 50]`) target embeddings
   (`evalmi_32k_nocot_qwen3vl_linear50_embeddings.pt`).
2. Reuses cached ViT-g/14 features (`evalmi_train_10k_seed42_vit_cache.pt` + `evalmi_metagate_vit_cache.pt`)
   and extracts the remaining ~22K images once (`batch_size=96, num_workers=8`), saving the full 32,269
   cache to `/home/ovais/QFormer_IQA_TTA/scratch/evalmi_train_full32k_vit_cache.pt`.
3. Pre-tokenizes all 32,269 prompts and Non-CoT 4-line descriptions once before Epoch 1 and trains for
   10 epochs on all 32,269 images (`BATCH_SIZE=32`, `LR=1e-4`, `LAMBDA_AUX=0.5`, `TAP_LAYER=10`),
   saving every epoch checkpoint (`epoch_01.pth` .. `epoch_10.pth`) and evaluating at every epoch on:
     - `Q-Eval-Full (8,566)`
     - `Q-Eval (800)`
     - `AGHI-QA (800)`
     - `AGIQA-20K (800)`
     - `AGIQA-20K-Full (1,320)`
     - `EvalMI-Val (800)`
4. Runs the complete Stage-1 (`CleanMetaNet` 9 variants) and Stage-2 (`Query_Only` Episodic TTA 10 variants:
   `00_Full_4Loss`, 4 LOO, 4 Single-Loss, and `09_Desc50_Plus_Cos128`) ablation suite for `Epoch 1`,
   `Epoch 5`, `Epoch 10`, and Best Validation / Best `Q-Eval` Epochs.
"""

import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import sys
import gc
import json
import time
import random
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from scipy.stats import spearmanr, pearsonr
from lavis.models import load_model_and_preprocess

sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/scratch")
from train_qformer_best_of_all_v2 import PairwiseRankingLoss
from train_eval_4aspect_metagate import (
    ASPECT_COLS,
    compute_weighted_aux_cosine_loss,
)
from ablation_mos_calibrated_cosine_hadamard import mos_weighted_barlow_twins_loss
from ablation_clean_384d_unshared_metanet import CleanMetaNet

# ==============================================================================
# CONFIG & PATHS
# ==============================================================================
SEED = 42
TAP_LAYER = 10
LAMBDA_AUX = 0.5
EVA_CLIP_DIM = 50
QFORMER_DIM = 768
BATCH_SIZE = 32
NUM_EPOCHS = 10
LR = 1e-4
ALPHA_COS = 0.08
BETA_UNIV = 0.25

EVALMI_SPLIT_DIR = "/home/ovais/QFormer_IQA_TTA/Evalmi_new"
EVALMI_IMG_ROOT = "/home/ovais/EvalMi-50K/AIGI2025"

NOCOT_BASE_DIR = "/home/ovais/QFormer_IQA_TTA/checkpoints/linear50_nocot_qwen3vl_attnpool_layer10_seed42"
OUT_32K_DIR = "/home/ovais/QFormer_IQA_TTA/checkpoints/linear50_nocot_qwen3vl_attnpool_layer10_full32k_seed42"
EPOCH_CKPT_DIR = f"{OUT_32K_DIR}/epochs"
ABL_OUT_DIR = f"{OUT_32K_DIR}/ablation_nocot_4loss_loo_single"
os.makedirs(EPOCH_CKPT_DIR, exist_ok=True)
os.makedirs(ABL_OUT_DIR, exist_ok=True)

NOCOT_EVALMI_EMB_PT = f"{NOCOT_BASE_DIR}/evalmi_32k_nocot_qwen3vl_linear50_embeddings.pt"
NOCOT_EVALMI_CSV = "/home/ovais/QFormer_IQA_TTA/checkpoints/evalmi_train_32k_zero_cot/evalmi_train_32k_prompted_Qwen3-VL-8B.csv"

NOCOT_CROSS_DIR = "/home/ovais/QFormer_IQA_TTA/checkpoints/cross_dataset_4desc_nocot"
NOCOT_CROSS_EMB_PT = f"{NOCOT_CROSS_DIR}/cross_datasets_800each_nocot_linear50.pt"
AGHI_NOCOT_CSV = f"{NOCOT_CROSS_DIR}/AGHI-QA_800_nocot_4desc.csv"
A20K_NOCOT_CSV = f"{NOCOT_CROSS_DIR}/A20K_800_nocot_4desc.csv"
QEVAL_NOCOT_CSV = f"{NOCOT_CROSS_DIR}/Q-Eval_800_nocot_4desc.csv"

GALLERY_CACHE_PT = "/home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/galleries_4aspect_3000.pt"
EVALMI_METAGATE_BUNDLE_PT = "/home/ovais/QFormer_IQA_TTA/scratch/evalmi_cross_metagate_bundle.pt"
EVALMI_VIT_CACHE_PT = "/home/ovais/QFormer_IQA_TTA/scratch/evalmi_metagate_vit_cache.pt"
TRAIN10K_VIT_CACHE_PT = "/home/ovais/QFormer_IQA_TTA/scratch/evalmi_train_10k_seed42_vit_cache.pt"
TRAIN32K_VIT_CACHE_PT = "/home/ovais/QFormer_IQA_TTA/scratch/evalmi_train_full32k_vit_cache.pt"
CROSS_VIT_CACHE_PT = "/home/ovais/QFormer_IQA_TTA/scratch/cross3_vit_cache.pt"
QEVAL_FULL_CACHE_PT = "/home/ovais/QFormer_IQA_TTA/scratch/qeval_full_8566_metagate_features.pt"
EVALMI_VAL800_CACHE_PT = "/home/ovais/QFormer_IQA_TTA/scratch/evalmi_val_800_metagate_features.pt"

STAGE1_VARIANTS = [
    ("00_Stage1_Full_4Loss",   1.00, 0.50, 0.35, 0.06),
    ("01_Stage1_LOO_NoMSE",    0.00, 0.50, 0.35, 0.06),
    ("02_Stage1_LOO_NoRank",   1.00, 0.00, 0.35, 0.06),
    ("03_Stage1_LOO_NoKL",     1.00, 0.50, 0.00, 0.06),
    ("04_Stage1_LOO_NoMOSBT",  1.00, 0.50, 0.35, 0.00),
    ("05_Stage1_Only_MSE",     1.00, 0.00, 0.00, 0.00),
    ("06_Stage1_Only_Rank",    0.00, 0.50, 0.00, 0.00),
    ("07_Stage1_Only_KL",      0.00, 0.00, 0.35, 0.00),
    ("08_Stage1_Only_MOSBT",   0.00, 0.00, 0.00, 0.06),
]

STAGE2_VARIANTS = [
    ("00_Full_4Loss",         1.00, 0.20, 0.40, 0.15),
    ("01_LOO_NoDesc50",       0.00, 0.20, 0.40, 0.15),
    ("02_LOO_NoITC",          1.00, 0.00, 0.40, 0.15),
    ("03_LOO_NoPriorMSE",     1.00, 0.20, 0.00, 0.15),
    ("04_LOO_NoCos128",       1.00, 0.20, 0.40, 0.00),
    ("05_Only_Desc50",        1.00, 0.00, 0.00, 0.00),
    ("06_Only_ITC",           0.00, 0.20, 0.00, 0.00),
    ("07_Only_PriorMSE",      0.00, 0.00, 0.40, 0.00),
    ("08_Only_Cos128",        0.00, 0.00, 0.00, 0.15),
    ("09_Desc50_Plus_Cos128", 1.00, 0.00, 0.00, 0.15),
]


def set_seed(s=SEED):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def compute_srcc_plcc(preds, gts):
    preds = np.asarray(preds, dtype=np.float64)
    gts = np.asarray(gts, dtype=np.float64)
    if len(preds) < 2 or np.std(preds) < 1e-12 or np.std(gts) < 1e-12:
        return 0.0, 0.0
    srcc, _ = spearmanr(preds, gts)
    plcc, _ = pearsonr(preds, gts)
    return float(0.0 if np.isnan(srcc) else srcc), float(0.0 if np.isnan(plcc) else plcc)


# ==============================================================================
# MODEL ARCHITECTURE (`qformer_4desc_layer10.py` + Cached Batch API)
# ==============================================================================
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


class Layer10TappedQFormer(nn.Module):
    def __init__(self, device, tap_layer=TAP_LAYER, keep_vit=False):
        super().__init__()
        model, _, _ = load_model_and_preprocess(
            name="blip2_feature_extractor",
            model_type="pretrain",
            is_eval=False,
            device=device if keep_vit else "cpu",
        )
        if not keep_vit:
            if hasattr(model, "visual_encoder"):
                del model.visual_encoder
            if hasattr(model, "ln_vision"):
                del model.ln_vision
        self.model = model.to(device)
        self.device = device
        self.tap_layer = tap_layer
        self._inter_deep = None
        self.model.Qformer.bert.encoder.layer[tap_layer - 1].register_forward_hook(self._hook_deep)

        text_dim = getattr(self.model.text_proj, "out_features", 256)
        self.regressor_mm = Regressor(QFORMER_DIM, 256, 1).to(device)
        self.regressor_text = Regressor(text_dim, 128, 1).to(device)
        self.desc_heads_l10 = SharedAttentionDescriptionHeads(QFORMER_DIM, EVA_CLIP_DIM, num_heads=8).to(device)

    def _hook_deep(self, module, inp, out):
        self._inter_deep = out[0]

    def drop_vit(self):
        if hasattr(self.model, "visual_encoder"):
            del self.model.visual_encoder
        if hasattr(self.model, "ln_vision"):
            del self.model.ln_vision
        torch.cuda.empty_cache()

    def save_ckpt(self, path, epoch, extra=None):
        payload = {
            "qformer.Qformer": {k: v.detach().cpu() for k, v in self.model.Qformer.state_dict().items()},
            "query_tokens": self.model.query_tokens.detach().cpu(),
            "text_proj": {k: v.detach().cpu() for k, v in self.model.text_proj.state_dict().items()},
            "regressor_mm": {k: v.detach().cpu() for k, v in self.regressor_mm.state_dict().items()},
            "regressor_text": {k: v.detach().cpu() for k, v in self.regressor_text.state_dict().items()},
            "desc_heads": {k: v.detach().cpu() for k, v in self.desc_heads_l10.state_dict().items()},
            "epoch": epoch,
        }
        if extra:
            payload.update(extra)
        torch.save(payload, path)

    def load_layer10_ckpt(self, ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        self.model.Qformer.load_state_dict(ckpt["qformer.Qformer"])
        with torch.no_grad():
            self.model.query_tokens.copy_(ckpt["query_tokens"].to(self.device))
        self.model.text_proj.load_state_dict(ckpt["text_proj"])
        self.regressor_mm.load_state_dict(ckpt["regressor_mm"])
        self.regressor_text.load_state_dict(ckpt["regressor_text"])
        self.desc_heads_l10.load_state_dict(ckpt["desc_heads"])
        self.eval()

    @torch.no_grad()
    def encode_text_batch(self, texts, batch_size=256):
        tcls_list, tfeat_list, pred_list = [], [], []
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
            pt = self.regressor_text(tproj_raw).squeeze(-1)
            tcls_list.append(tcls)
            tfeat_list.append(tfeat)
            pred_list.append(pt)
        return torch.cat(tcls_list, dim=0), torch.cat(tfeat_list, dim=0), torch.cat(pred_list, dim=0)

    def forward_cached_batch(self, img_emb, input_ids, mm_mask, desc_ids=None, desc_mask=None, need_l10=True, need_itc=False):
        B = img_emb.size(0)
        img_atts = torch.ones(img_emb.size()[:-1], dtype=torch.long, device=self.device)
        query_tokens = self.model.query_tokens.expand(B, -1, -1)

        pred_text = None
        if desc_ids is not None:
            t_out = self.model.Qformer.bert(desc_ids, attention_mask=desc_mask, return_dict=True)
            t_cls = t_out.last_hidden_state[:, 0, :].float()
            with torch.amp.autocast("cuda", enabled=False):
                t_proj = self.model.text_proj(t_cls).float()
                pred_text = self.regressor_text(t_proj).squeeze(-1)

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
        inter_q10 = self._inter_deep[:, :n_q, :].float() if need_l10 else None

        with torch.amp.autocast("cuda", enabled=False):
            pred_mm = self.regressor_mm(mm_mean).squeeze(-1)
            mm_proj = self.model.text_proj(mm_mean).float() if need_itc else None
            pred_embs_l10 = self.desc_heads_l10(inter_q10) if need_l10 else None

        return {
            "pred_mm": pred_mm,
            "pred_text": pred_text,
            "mm_mean": mm_mean,
            "mm_proj": mm_proj,
            "pred_embs_l10": pred_embs_l10,
        }


# ==============================================================================
# FAST PRE-EXTRACTION & PRE-TOKENIZATION FOR ALL 32,269 EVALMI-TRAIN SAMPLES
# ==============================================================================
class RawImageDataset(Dataset):
    def __init__(self, img_root, image_names):
        self.img_root = img_root
        self.image_names = image_names
        self.tf = transforms.Compose([
            transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.48145466, 0.4578275, 0.40821073),
                std=(0.26862954, 0.26130258, 0.27577711),
            ),
        ])

    def __len__(self):
        return len(self.image_names)

    def __getitem__(self, idx):
        nm = str(self.image_names[idx])
        p = os.path.join(self.img_root, nm)
        if not os.path.exists(p):
            fb = os.path.join(self.img_root, os.path.basename(nm))
            if os.path.exists(fb):
                p = fb
            else:
                for sub in ("train", "val", "test"):
                    sf = os.path.join(self.img_root, sub, os.path.basename(nm))
                    if os.path.exists(sf):
                        p = sf
                        break
        img = self.tf(Image.open(p).convert("RGB"))
        return nm, img


def get_or_extract_train32k_vit_features(df_train32k, model, device):
    names = df_train32k["image_name"].astype(str).tolist()
    if os.path.exists(TRAIN32K_VIT_CACHE_PT):
        print(f"[Train32K ViT Cache] Loading cached 32,269 ViT-g/14 features from {TRAIN32K_VIT_CACHE_PT}...", flush=True)
        cache_obj = torch.load(TRAIN32K_VIT_CACHE_PT, map_location="cpu", weights_only=False)
        if cache_obj.get("image_names") == names:
            return cache_obj["img_embs_fp16"]

    vit_dict = {}
    if os.path.exists(EVALMI_VIT_CACHE_PT):
        print(f"[Train32K ViT Cache] Pre-loading {EVALMI_VIT_CACHE_PT}...", flush=True)
        d_ev = torch.load(EVALMI_VIT_CACHE_PT, map_location="cpu", weights_only=False)
        for k, v in d_ev.items():
            vit_dict[str(k)] = v.half().cpu()
        del d_ev

    if os.path.exists(TRAIN10K_VIT_CACHE_PT):
        print(f"[Train32K ViT Cache] Pre-loading 10,000 cached images from {TRAIN10K_VIT_CACHE_PT}...", flush=True)
        d_10k = torch.load(TRAIN10K_VIT_CACHE_PT, map_location="cpu", weights_only=False)
        for nm_k, emb_k in zip(d_10k["image_names"], d_10k["img_embs_fp16"]):
            vit_dict[str(nm_k)] = emb_k
        del d_10k

    missing_names = [nm for nm in names if nm not in vit_dict]
    print(f"[Train32K ViT Cache] Already cached: {len(names)-len(missing_names):,} | Extracting remaining: {len(missing_names):,} / {len(names):,}...", flush=True)
    if missing_names:
        ds_raw = RawImageDataset(EVALMI_IMG_ROOT, missing_names)
        loader = DataLoader(ds_raw, batch_size=96, shuffle=False, num_workers=8, pin_memory=True)
        model.eval()
        with torch.no_grad():
            for b_names, b_imgs in tqdm(loader, desc="ViT-g/14 [Train-32K]"):
                b_imgs = b_imgs.to(device, non_blocking=True)
                with model.model.maybe_autocast():
                    emb = model.model.ln_vision(model.model.visual_encoder(b_imgs))
                emb_half = emb.half().cpu()
                for i, nm in enumerate(b_names):
                    vit_dict[str(nm)] = emb_half[i]

    img_embs_fp16 = torch.stack([vit_dict[nm] for nm in names], dim=0)
    torch.save({"image_names": names, "img_embs_fp16": img_embs_fp16}, TRAIN32K_VIT_CACHE_PT)
    print(f"[Train32K ViT Cache] Saved {img_embs_fp16.shape} fp16 cache to {TRAIN32K_VIT_CACHE_PT}", flush=True)
    del vit_dict
    gc.collect()
    return img_embs_fp16


def pretokenize_all_32k_texts(tokenizer, prompts_list, descs_list, max_p_len=96, max_d_len=160):
    print(f"[Pre-Tokenize 32K] Tokenizing {len(prompts_list):,} prompts and {len(descs_list):,} Non-CoT descriptions once on CPU...", flush=True)
    t0 = time.time()
    p_ids_list, p_mask_list = [], []
    d_ids_list, d_mask_list = [], []
    chunk = 4096
    for i in range(0, len(prompts_list), chunk):
        tp = tokenizer(
            prompts_list[i : i + chunk],
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=max_p_len,
        )
        td = tokenizer(
            descs_list[i : i + chunk],
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=max_d_len,
        )
        p_ids_list.append(tp.input_ids.to(torch.int32))
        p_mask_list.append(tp.attention_mask.to(torch.uint8))
        d_ids_list.append(td.input_ids.to(torch.int32))
        d_mask_list.append(td.attention_mask.to(torch.uint8))

    p_ids = torch.cat(p_ids_list, dim=0)
    p_mask = torch.cat(p_mask_list, dim=0)
    d_ids = torch.cat(d_ids_list, dim=0)
    d_mask = torch.cat(d_mask_list, dim=0)
    print(f"[Pre-Tokenize 32K] Completed in {time.time()-t0:.1f}s!", flush=True)
    return p_ids, p_mask, d_ids, d_mask


def prepare_fast_eval_batches_from_bundle(model, d_dict):
    fast_batches = []
    for b in d_dict["cached_batches"]:
        idxs = b["idxs"]
        prompts = [str(p) if p is not None else "" for p in b["prompts"]]
        tok_p = model.model.tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=128)
        B = len(prompts)
        q_atts = torch.ones((B, 32), dtype=torch.long)
        mm_mask = torch.cat([q_atts, tok_p.attention_mask], dim=1)
        fast_batches.append({
            "idxs": idxs,
            "img_emb_fp16": b["img_emb"].half(),
            "input_ids": tok_p.input_ids,
            "mm_mask": mm_mask,
        })
    return {
        "N": len(d_dict["df"]),
        "gt_np": d_dict["gt"].numpy(),
        "batches": fast_batches,
    }


def prepare_fast_eval_batches_from_ordered(model, d_ordered, batch_size=64):
    N = len(d_ordered["df"])
    fast_batches = []
    for i0 in range(0, N, batch_size):
        idxs = torch.arange(i0, min(i0 + batch_size, N), dtype=torch.long)
        prompts = [d_ordered["_prompts_ordered"][i] for i in idxs.tolist()]
        tok_p = model.model.tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=128)
        B = len(prompts)
        q_atts = torch.ones((B, 32), dtype=torch.long)
        mm_mask = torch.cat([q_atts, tok_p.attention_mask], dim=1)
        fast_batches.append({
            "idxs": idxs,
            "img_emb_fp16": d_ordered["_img_emb_ordered"][idxs].half(),
            "input_ids": tok_p.input_ids,
            "mm_mask": mm_mask,
        })
    return {
        "N": N,
        "gt_np": d_ordered["gt"].numpy(),
        "batches": fast_batches,
    }


@torch.no_grad()
def evaluate_fast_pack(model, pack, device):
    model.eval()
    preds = torch.zeros(pack["N"], dtype=torch.float32)
    for b in pack["batches"]:
        idxs = b["idxs"]
        img_emb = b["img_emb_fp16"].to(device, dtype=torch.float32, non_blocking=True)
        input_ids = b["input_ids"].to(device, non_blocking=True)
        mm_mask = b["mm_mask"].to(device, non_blocking=True)
        out = model.forward_cached_batch(img_emb, input_ids, mm_mask, need_l10=False, need_itc=False)
        preds[idxs] = out["pred_mm"].cpu()
    return compute_srcc_plcc(preds.numpy(), pack["gt_np"])


# ==============================================================================
# BUILD NON-COT 3,000-PROTOTYPE GALLERY & STAGE-1 / STAGE-2 DATASET DICTS
# ==============================================================================
def build_nocot_3000_gallery(gal_base, nocot_evalmi_emb, device):
    gal_name_to_idx = gal_base["gal_name_to_idx"]
    G_mos = gal_base["G_mos"].to(device)
    M = len(G_mos)
    idx_to_name = [None] * M
    for nm, idx in gal_name_to_idx.items():
        idx_to_name[idx] = nm

    G_ae50_raw = torch.zeros((M, 4, 50), dtype=torch.float32, device=device)
    for idx, nm in enumerate(idx_to_name):
        G_ae50_raw[idx] = nocot_evalmi_emb[nm].float().to(device)

    G_ae50 = {k: F.normalize(G_ae50_raw[:, k, :], dim=-1) for k in range(4)}
    return {
        "G_ae50": G_ae50,
        "G_mos": G_mos,
        "gal_name_to_idx": gal_name_to_idx,
    }


def load_evalmi_nocot_desc_map(nocot_evalmi_csv_path):
    df_nc = pd.read_csv(nocot_evalmi_csv_path)
    df_nc.columns = df_nc.columns.str.strip()
    df_nc["image_name"] = df_nc["image_name"].astype(str).str.strip()
    df_nc = df_nc.drop_duplicates(subset=["image_name"]).reset_index(drop=True)
    for col in ASPECT_COLS:
        df_nc[col] = df_nc[col].fillna("").astype(str)
    df_nc["quality_desc"] = (
        df_nc["Technical Quality"] + " " +
        df_nc["Aesthetics"] + " " +
        df_nc["Naturalness"] + " " +
        df_nc["Generated Defects"]
    ).str.strip()
    return dict(zip(df_nc["image_name"], df_nc["quality_desc"])), df_nc


def attach_nocot_descriptions_to_evalmi_train(d_train, qdesc_map, nocot_evalmi_emb):
    df = d_train["df"].copy().reset_index(drop=True)
    df["image_name"] = df["image_name"].astype(str).str.strip()
    df["quality_desc"] = df["image_name"].map(lambda x: qdesc_map.get(x, ""))
    df["gen_answer"] = df["quality_desc"]

    N = len(df)
    order_idxs = torch.cat([b["idxs"] for b in d_train["cached_batches"]], dim=0)
    inv_perm = torch.argsort(order_idxs)
    img_emb_ordered = torch.cat([b["img_emb"] for b in d_train["cached_batches"]], dim=0)[inv_perm]

    tgt_embs_ordered = torch.zeros((N, 4, 50), dtype=torch.float32)
    has_emb_ordered = torch.ones(N, dtype=torch.bool)
    for i, nm in enumerate(df["image_name"].tolist()):
        tgt_embs_ordered[i] = nocot_evalmi_emb[nm].float()

    prompts_ordered = df["prompt"].fillna("").astype(str).tolist()
    return {
        "df": df,
        "gt": torch.tensor(df["gt_score"].astype(float).values, dtype=torch.float32),
        "_img_emb_ordered": img_emb_ordered,
        "_tgt_embs_ordered": tgt_embs_ordered,
        "_has_emb_ordered": has_emb_ordered,
        "_prompts_ordered": prompts_ordered,
    }


def split_ordered_data_dict(d_ordered, indices):
    idx_t = torch.tensor(indices, dtype=torch.long)
    df_sub = d_ordered["df"].iloc[indices].reset_index(drop=True)
    prompts_sub = [d_ordered["_prompts_ordered"][i] for i in indices]

    prompt_to_idxs = {}
    prompt_order = []
    for i, p_raw in enumerate(prompts_sub):
        p_key = str(p_raw).strip()
        if p_key not in prompt_to_idxs:
            prompt_to_idxs[p_key] = []
            prompt_order.append(p_key)
        prompt_to_idxs[p_key].append(i)

    return {
        "df": df_sub,
        "gt": d_ordered["gt"][idx_t].clone(),
        "_img_emb_ordered": d_ordered["_img_emb_ordered"][idx_t].clone(),
        "_tgt_embs_ordered": d_ordered["_tgt_embs_ordered"][idx_t].clone(),
        "_has_emb_ordered": d_ordered["_has_emb_ordered"][idx_t].clone(),
        "_prompts_ordered": prompts_sub,
        "_prompt_groups": [prompt_to_idxs[pk] for pk in prompt_order],
        "_ordered_ready": True,
    }


def build_cross_800_nocot_data_dict(csv_path, cross_vit_cache, nocot_cross_emb):
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()
    df["image_name"] = df["image_name"].astype(str).str.strip()
    if "prompt" not in df.columns:
        df["prompt"] = ""
    df["prompt"] = df["prompt"].fillna("").astype(str)
    for col in ASPECT_COLS:
        df[col] = df[col].fillna("").astype(str)
    df["quality_desc"] = (
        df["Technical Quality"] + " " +
        df["Aesthetics"] + " " +
        df["Naturalness"] + " " +
        df["Generated Defects"]
    ).str.strip()
    df["gen_answer"] = df["quality_desc"]

    N = len(df)
    names = df["image_name"].tolist()
    prompts_ordered = df["prompt"].tolist()

    img_emb_ordered = torch.stack([cross_vit_cache[nm].float() for nm in names], dim=0)
    tgt_embs_ordered = torch.stack([nocot_cross_emb[nm].float() for nm in names], dim=0)
    has_emb_ordered = torch.ones(N, dtype=torch.bool)

    prompt_to_idxs = {}
    prompt_order = []
    for i, p_raw in enumerate(prompts_ordered):
        p_key = str(p_raw).strip()
        if p_key not in prompt_to_idxs:
            prompt_to_idxs[p_key] = []
            prompt_order.append(p_key)
        prompt_to_idxs[p_key].append(i)

    return {
        "df": df,
        "gt": torch.tensor(df["gt_score"].astype(float).values, dtype=torch.float32),
        "_img_emb_ordered": img_emb_ordered,
        "_tgt_embs_ordered": tgt_embs_ordered,
        "_has_emb_ordered": has_emb_ordered,
        "_prompts_ordered": prompts_ordered,
        "_prompt_groups": [prompt_to_idxs[pk] for pk in prompt_order],
        "_ordered_ready": True,
    }


def build_prompt_coherent_batches(model, d_dict, seed=42, ds_idx=0, max_batch_size=64):
    groups = d_dict["_prompt_groups"]
    M = len(groups)
    if seed == 42:
        group_order = list(range(M))
    else:
        group_order = np.random.RandomState(seed * 100 + ds_idx).permutation(M).tolist()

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
            "text_feat_fixed": None,
        })
    return tok_batches


@torch.no_grad()
def extract_stage1_features_nocot(model, d_dict, tok_batches, galleries, device, mask_self=False):
    model.eval()
    df = d_dict["df"]
    N = len(df)

    prompts_all = df["prompt"].fillna("").astype(str).tolist()
    gen_all = df["gen_answer"].fillna("").astype(str).tolist()
    qdesc_all = df["quality_desc"].fillna("").astype(str).tolist()

    t_prompt_cls, _, _ = model.encode_text_batch(prompts_all)
    _, _, pt_gen = model.encode_text_batch(gen_all)
    _, tfeat_qdesc, _ = model.encode_text_batch(qdesc_all)

    pred_zs = torch.zeros(N, dtype=torch.float32)
    v_qformer = torch.zeros((N, 768), dtype=torch.float32)
    tfeat_qdesc_cpu = tfeat_qdesc.cpu()

    for b in tok_batches:
        idxs = b["idxs"]
        img_emb = b["img_emb"].to(device, dtype=torch.float32, non_blocking=True)
        input_ids = b["input_ids"].to(device, non_blocking=True)
        mm_mask = b["mm_mask"].to(device, non_blocking=True)
        out = model.forward_cached_batch(img_emb, input_ids, mm_mask, need_l10=False, need_itc=False)
        pred_zs[idxs] = out["pred_mm"].cpu()
        v_qformer[idxs] = F.normalize(out["mm_mean"], dim=-1).cpu()
        b["text_feat_fixed"] = tfeat_qdesc_cpu[idxs]

    img_names = df["image_name"].astype(str).str.strip().tolist()
    G_mos = galleries["G_mos"].to(device)
    gal_name_to_idx = galleries["gal_name_to_idx"]
    self_mask = torch.zeros((N, len(G_mos)), dtype=torch.bool, device=device)
    if mask_self:
        for row_i, nm in enumerate(img_names):
            if nm in gal_name_to_idx:
                self_mask[row_i, gal_name_to_idx[nm]] = True

    tgt_ae50 = d_dict["_tgt_embs_ordered"].float().to(device)
    ret_list = []
    for k in range(4):
        q_k = F.normalize(tgt_ae50[:, k, :], dim=-1)
        sim_a = torch.matmul(q_k, galleries["G_ae50"][k].to(device).T)
        if mask_self:
            sim_a = sim_a.masked_fill(self_mask, -1e9)
        w_full = F.softmax(sim_a / 0.03, dim=-1)
        ret_list.append(torch.matmul(w_full, G_mos).cpu())

    return {
        "t_prompt": t_prompt_cls.cpu(),
        "v_qformer": v_qformer,
        "S1_pt_gen": pt_gen.cpu(),
        "pred_zs": pred_zs,
        "y_ret_ae50_full": torch.stack(ret_list, dim=-1),
        "gt": d_dict["gt"].clone(),
    }


def train_stage1_ablation_metanet(tr_feat, va_feat, w_mse, w_rank, w_kl, w_mbt, seed, device, epochs=60, lr=1.5e-3):
    set_seed(seed)
    meta_net = CleanMetaNet(use_shared=False, use_cos_in_gate=False, hidden_dim=128, dropout=0.15, temp=0.65).to(device)
    optimizer = torch.optim.AdamW(meta_net.parameters(), lr=lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    rank_loss_fn = PairwiseRankingLoss(margin=0.025)

    N_tr = len(tr_feat["gt"])
    tp_tr = tr_feat["t_prompt"].to(device)
    vq_tr = tr_feat["v_qformer"].to(device)
    yr_tr = tr_feat["y_ret_ae50_full"].to(device)
    gt_tr = tr_feat["gt"].to(device)

    tp_va = va_feat["t_prompt"].to(device)
    vq_va = va_feat["v_qformer"].to(device)
    yr_va = va_feat["y_ret_ae50_full"].to(device)
    gt_va_np = va_feat["gt"].numpy()

    abs_err_tr = torch.abs(yr_tr - gt_tr.unsqueeze(-1))
    abs_err_centered = abs_err_tr - abs_err_tr.mean(dim=0, keepdim=True)
    oracle_prob_tr = F.softmax(-abs_err_centered / 0.02, dim=-1)

    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    best_val_srcc = -2.0
    best_state = None
    for _ in range(1, epochs + 1):
        meta_net.train()
        perm = torch.randperm(N_tr, generator=gen, device=device)
        for i0 in range(0, N_tr, 128):
            idx = perm[i0 : i0 + 128]
            optimizer.zero_grad()
            w_asp, logits, hp, hv, _, y_cos = meta_net(tp_tr[idx], vq_tr[idx])
            y_ret_pure = torch.sum(w_asp * yr_tr[idx], dim=-1)
            y_meta = (1.0 - ALPHA_COS) * y_ret_pure + ALPHA_COS * y_cos

            loss = torch.tensor(0.0, device=device)
            if w_mse > 0.0:
                loss = loss + w_mse * F.mse_loss(y_meta, gt_tr[idx])
            if w_rank > 0.0:
                loss = loss + w_rank * rank_loss_fn(y_meta, gt_tr[idx])
            if w_kl > 0.0:
                loss = loss + w_kl * F.kl_div(F.log_softmax(logits, dim=-1), oracle_prob_tr[idx], reduction="batchmean")
            if w_mbt > 0.0:
                loss = loss + w_mbt * mos_weighted_barlow_twins_loss(hp, hv, gt_tr[idx], lambda_off=0.02)

            loss.backward()
            optimizer.step()

        scheduler.step()
        meta_net.eval()
        with torch.no_grad():
            w_va, _, _, _, _, y_cos_va = meta_net(tp_va, vq_va)
            y_meta_va = (1.0 - ALPHA_COS) * torch.sum(w_va * yr_va, dim=-1) + ALPHA_COS * y_cos_va
            srcc_va, _ = compute_srcc_plcc(y_meta_va.cpu().numpy(), gt_va_np)
            if np.isnan(srcc_va):
                srcc_va = -1.0
            if srcc_va > best_val_srcc:
                best_val_srcc = float(srcc_va)
                best_state = {k: v.cpu().clone() for k, v in meta_net.state_dict().items()}

    meta_net.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    meta_net.eval()
    return meta_net


def run_stage2_loss_variant_tta(
    model,
    meta_net,
    w_cpu,
    y_prior_np,
    t_prompt_all,
    N,
    tok_batches,
    w_d10,
    w_itc,
    w_pri,
    w_cos,
    device,
    max_step=25,
    lr=1e-3,
):
    eval_steps_sub = tuple(s for s in (1, 5, 10, 15, 20, 25) if s <= max_step)
    need_l10 = w_d10 > 0.0
    need_itc = w_itc > 0.0

    for p in meta_net.parameters():
        p.requires_grad_(False)
    meta_net.eval()

    for p in model.parameters():
        p.requires_grad_(False)
    model.model.query_tokens.requires_grad_(True)
    model.eval()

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
        text_feat_fixed = b["text_feat_fixed"].to(device, non_blocking=True) if need_itc else None

        w_b = w_cpu[idxs_cpu].to(device, non_blocking=True) if need_l10 else None
        y_inloop = y_inloop_t[idxs_cpu].to(device, non_blocking=True) if (w_pri > 0.0 or w_cos > 0.0) else None
        tp_b = t_prompt_all[idxs_cpu].to(device, non_blocking=True) if w_cos > 0.0 else None

        optimizer = torch.optim.AdamW(tta_params, lr=lr)
        for s in range(1, max_step + 1):
            optimizer.zero_grad()
            out = model.forward_cached_batch(
                img_emb, input_ids, mm_mask, need_l10=need_l10, need_itc=need_itc
            )
            pred_mm = out["pred_mm"]

            if (s - 1) in eval_steps_sub:
                pure_by_step[s - 1][idxs_cpu] = pred_mm.detach().cpu()

            loss = 0.0
            if w_d10 > 0.0:
                loss = loss + w_d10 * compute_weighted_aux_cosine_loss(out["pred_embs_l10"], tgt_embs, has_emb, w_b)
            if w_itc > 0.0:
                mm_norm = F.normalize(out["mm_proj"], dim=-1)
                loss = loss + w_itc * (1.0 - (mm_norm * text_feat_fixed).sum(dim=-1)).mean()
            if w_pri > 0.0:
                loss = loss + w_pri * F.mse_loss(pred_mm, y_inloop.detach())
            if w_cos > 0.0:
                v_qf_live = F.normalize(out["mm_mean"], dim=-1)
                _, _, _, _, _, y_cos_live = meta_net(tp_b, v_qf_live)
                loss = loss + w_cos * F.mse_loss(y_cos_live, y_inloop.detach())

            loss.backward()
            optimizer.step()

        with torch.no_grad():
            out_end = model.forward_cached_batch(
                img_emb, input_ids, mm_mask, need_l10=False, need_itc=False
            )
            pure_by_step[max_step][idxs_cpu] = out_end["pred_mm"].cpu()
            model.model.query_tokens.copy_(q_snap)

        assert torch.equal(model.model.query_tokens, q_snap), "Episodic reset failed!"

    return {s: pure_by_step[s].numpy() for s in eval_steps_sub}


def run_ablation_suite_for_model(model, tag_label, evalmi_800_nocot, eval_benchmarks, galleries_nocot, device):
    print("\n" + "=" * 110, flush=True)
    print(f"  RUNNING STAGE-1 (9 VARIANTS) & STAGE-2 (10 VARIANTS) ABLATION FOR CHECKPOINT: [{tag_label}]", flush=True)
    print("=" * 110, flush=True)

    set_seed(SEED)
    perm_800 = np.random.RandomState(SEED).permutation(len(evalmi_800_nocot["df"])).tolist()
    train_640 = split_ordered_data_dict(evalmi_800_nocot, perm_800[:640])
    val_160 = split_ordered_data_dict(evalmi_800_nocot, perm_800[640:])

    tok_tr = build_prompt_coherent_batches(model, train_640, seed=SEED, ds_idx=99, max_batch_size=64)
    tok_va = build_prompt_coherent_batches(model, val_160, seed=SEED, ds_idx=98, max_batch_size=64)
    tr_feat = extract_stage1_features_nocot(model, train_640, tok_tr, galleries_nocot, device, mask_self=True)
    va_feat = extract_stage1_features_nocot(model, val_160, tok_va, galleries_nocot, device, mask_self=True)

    bench_tok_batches = {}
    bench_feats = {}
    for ds_idx, ds_label, d_sp, _, _ in eval_benchmarks:
        tb = build_prompt_coherent_batches(model, d_sp, seed=SEED, ds_idx=ds_idx, max_batch_size=64)
        bench_tok_batches[ds_label] = tb
        bench_feats[ds_label] = extract_stage1_features_nocot(model, d_sp, tb, galleries_nocot, device, mask_self=False)

    s1_rows = []
    full_metanet = None

    for v_name, wm, wr, wk, wb in STAGE1_VARIANTS:
        mn_abl = train_stage1_ablation_metanet(tr_feat, va_feat, wm, wr, wk, wb, seed=SEED, device=device)
        if v_name == "00_Stage1_Full_4Loss":
            full_metanet = mn_abl
            torch.save(mn_abl.state_dict(), os.path.join(ABL_OUT_DIR, f"metanet_{tag_label}_full_4loss.pth"))

        for _, ds_label, d_sp, _, _ in eval_benchmarks:
            bf = bench_feats[ds_label]
            gt_np = d_sp["gt"].numpy()
            zs_s, zs_p = compute_srcc_plcc(bf["pred_zs"].numpy(), gt_np)
            s1_s, s1_p = compute_srcc_plcc(bf["S1_pt_gen"].numpy(), gt_np)
            with torch.no_grad():
                w_d, _, _, _, _, yc_d = mn_abl(bf["t_prompt"].to(device), bf["v_qformer"].to(device))
            y_mg4 = (1.0 - ALPHA_COS) * (w_d.cpu() * bf["y_ret_ae50_full"]).sum(dim=-1).numpy() + ALPHA_COS * yc_d.cpu().numpy()
            y_pri = 0.50 * bf["S1_pt_gen"].numpy() + 0.50 * y_mg4
            y_s0 = (1.0 - BETA_UNIV) * bf["pred_zs"].numpy() + BETA_UNIV * y_pri

            mg4_s, mg4_p = compute_srcc_plcc(y_mg4, gt_np)
            pri_s, pri_p = compute_srcc_plcc(y_pri, gt_np)
            s0_s, s0_p = compute_srcc_plcc(y_s0, gt_np)
            s1_rows.append({
                "ckpt_tag": tag_label,
                "dataset": ds_label,
                "variant": v_name,
                "w_mse": wm, "w_rank": wr, "w_kl": wk, "w_mbt": wb,
                "zs_srcc": round(zs_s, 4), "zs_plcc": round(zs_p, 4),
                "s1_txt_srcc": round(s1_s, 4), "s1_txt_plcc": round(s1_p, 4),
                "mg4_srcc": round(mg4_s, 4), "mg4_plcc": round(mg4_p, 4),
                "prior_srcc": round(pri_s, 4), "prior_plcc": round(pri_p, 4),
                "step0_srcc": round(s0_s, 4), "step0_plcc": round(s0_p, 4),
                "step0_gain_srcc": round(s0_s - zs_s, 4),
            })

    df_s1 = pd.DataFrame(s1_rows)
    df_s1.to_csv(os.path.join(ABL_OUT_DIR, f"stage1_{tag_label}_metanet_ablation.csv"), index=False)
    print(f"\n--- Stage-1 MetaNet 9-Variant Ablation [{tag_label}] ---", flush=True)
    print(df_s1.to_string(index=False), flush=True)

    s2_rows = []
    for ds_idx, ds_label, d_sp, _, max_step in eval_benchmarks:
        N_ds = len(d_sp["df"])
        gt_np = d_sp["gt"].numpy()
        tb = bench_tok_batches[ds_label]
        bf = bench_feats[ds_label]

        pred_zs_np = bf["pred_zs"].numpy()
        s1_np = bf["S1_pt_gen"].numpy()
        y_ret_4 = bf["y_ret_ae50_full"]
        t_prompt_all = bf["t_prompt"]
        v_qformer_all = bf["v_qformer"]

        with torch.no_grad():
            w_dev, _, _, _, _, yc_dev = full_metanet(t_prompt_all.to(device), v_qformer_all.to(device))
            w_cpu = w_dev.cpu()
            y_cos_np = yc_dev.cpu().numpy()

        y_mg4_np = (1.0 - ALPHA_COS) * (w_cpu * y_ret_4).sum(dim=-1).numpy() + ALPHA_COS * y_cos_np
        y_prior_np = 0.50 * s1_np + 0.50 * y_mg4_np
        y_s0_np = (1.0 - BETA_UNIV) * pred_zs_np + BETA_UNIV * y_prior_np

        zs_s, zs_p = compute_srcc_plcc(pred_zs_np, gt_np)
        s0_s, s0_p = compute_srcc_plcc(y_s0_np, gt_np)
        mg4_s, mg4_p = compute_srcc_plcc(y_mg4_np, gt_np)
        pri_s, pri_p = compute_srcc_plcc(y_prior_np, gt_np)
        s1_s, s1_p = compute_srcc_plcc(s1_np, gt_np)

        print(
            f"\n>>> [{tag_label}] {ds_label} | ZS={zs_s:.4f}/{zs_p:.4f} | S1_Txt={s1_s:.4f} | MG4={mg4_s:.4f} | "
            f"Prior={pri_s:.4f}/{pri_p:.4f} | Step0={s0_s:.4f}/{s0_p:.4f} ({s0_s-zs_s:+.4f})",
            flush=True,
        )

        for v_name, wd10, witc, wpri, wcos in STAGE2_VARIANTS:
            t_v = time.time()
            pure_by_step = run_stage2_loss_variant_tta(
                model=model,
                meta_net=full_metanet,
                w_cpu=w_cpu,
                y_prior_np=y_prior_np,
                t_prompt_all=t_prompt_all,
                N=N_ds,
                tok_batches=tb,
                w_d10=wd10,
                w_itc=witc,
                w_pri=wpri,
                w_cos=wcos,
                device=device,
                max_step=max_step,
                lr=1e-3,
            )

            rec = {
                "ckpt_tag": tag_label,
                "dataset": ds_label,
                "variant": v_name,
                "w_d10": wd10, "w_itc": witc, "w_pri": wpri, "w_cos": wcos,
                "zs_srcc": round(zs_s, 4), "zs_plcc": round(zs_p, 4),
                "s1_txt_srcc": round(s1_s, 4), "mg4_srcc": round(mg4_s, 4),
                "prior_srcc": round(pri_s, 4), "prior_plcc": round(pri_p, 4),
                "step0_srcc": round(s0_s, 4), "step0_plcc": round(s0_p, 4),
            }

            best_pure_s, best_pure_p, best_pure_st = -1.0, -1.0, 0
            best_blend_s, best_blend_p, best_blend_st = -1.0, -1.0, 0

            for st in (1, 5, 10, 15, 20, 25):
                p_pure = pure_by_step[st]
                p_blend = (1.0 - BETA_UNIV) * p_pure + BETA_UNIV * y_prior_np
                ps, pp = compute_srcc_plcc(p_pure, gt_np)
                bs_val, bp_val = compute_srcc_plcc(p_blend, gt_np)

                rec[f"pure_s{st}_srcc"] = round(ps, 4)
                rec[f"pure_s{st}_plcc"] = round(pp, 4)
                rec[f"blend_s{st}_srcc"] = round(bs_val, 4)
                rec[f"blend_s{st}_plcc"] = round(bp_val, 4)

                if ps > best_pure_s:
                    best_pure_s, best_pure_p, best_pure_st = ps, pp, st
                if bs_val > best_blend_s:
                    best_blend_s, best_blend_p, best_blend_st = bs_val, bp_val, st

            rec["pure_s5_gain_srcc"] = round(rec["pure_s5_srcc"] - zs_s, 4)
            rec["pure_s25_gain_srcc"] = round(rec["pure_s25_srcc"] - zs_s, 4)
            rec["pure_best_step"] = best_pure_st
            rec["pure_best_srcc"] = round(best_pure_s, 4)
            rec["pure_best_plcc"] = round(best_pure_p, 4)
            rec["pure_best_gain_srcc"] = round(best_pure_s - zs_s, 4)

            rec["blend_s5_gain_srcc"] = round(rec["blend_s5_srcc"] - zs_s, 4)
            rec["blend_s25_gain_srcc"] = round(rec["blend_s25_srcc"] - zs_s, 4)
            rec["blend_best_step"] = best_blend_st
            rec["blend_best_srcc"] = round(best_blend_s, 4)
            rec["blend_best_plcc"] = round(best_blend_p, 4)
            rec["blend_best_gain_srcc"] = round(best_blend_s - zs_s, 4)

            s2_rows.append(rec)
            print(
                f"  [{v_name:<22}] "
                f"Pure@5={rec['pure_s5_srcc']:.4f}/{rec['pure_s5_plcc']:.4f} ({rec['pure_s5_gain_srcc']:+.4f}) | "
                f"Pure@25={rec['pure_s25_srcc']:.4f}/{rec['pure_s25_plcc']:.4f} ({rec['pure_s25_gain_srcc']:+.4f}) | "
                f"Blend@5={rec['blend_s5_srcc']:.4f}/{rec['blend_s5_plcc']:.4f} ({rec['blend_s5_gain_srcc']:+.4f}) | "
                f"Blend@25={rec['blend_s25_srcc']:.4f}/{rec['blend_s25_plcc']:.4f} ({rec['blend_s25_gain_srcc']:+.4f}) "
                f"[{time.time()-t_v:.1f}s]",
                flush=True,
            )

    df_s2 = pd.DataFrame(s2_rows)
    df_s2.to_csv(os.path.join(ABL_OUT_DIR, f"stage2_{tag_label}_tta_10variants_ablation.csv"), index=False)
    return df_s1, df_s2


def main():
    t_start = time.time()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("=" * 110, flush=True)
    print(f"FULL 32,269-IMAGE (32K) 100% Non-CoT Layer-10 Q-Former Training + Q-Eval (8,566) + 10-Variant Ablation | {device}", flush=True)
    print("=" * 110, flush=True)

    # 1. Load Non-CoT EvalMI descriptions & embeddings for ALL 32,269 images
    nocot_evalmi_emb = torch.load(NOCOT_EVALMI_EMB_PT, map_location="cpu", weights_only=False)
    nocot_cross_emb = torch.load(NOCOT_CROSS_EMB_PT, map_location="cpu", weights_only=False)
    qdesc_map, _ = load_evalmi_nocot_desc_map(NOCOT_EVALMI_CSV)

    set_seed(SEED)
    df_train_full = pd.read_csv(f"{EVALMI_SPLIT_DIR}/evalmi_train_full_gen_responses_PT1.csv")
    df_train_full.columns = df_train_full.columns.str.strip()
    df_train_full = df_train_full.dropna(subset=["gt_score"]).reset_index(drop=True)
    df_train_full["image_name"] = df_train_full["image_name"].astype(str).str.strip()
    df_train_full = df_train_full[df_train_full["image_name"].isin(nocot_evalmi_emb)].reset_index(drop=True)
    df_train_full["prompt"] = df_train_full["prompt"].fillna("").astype(str)
    df_train_full["nocot_desc"] = df_train_full["image_name"].map(lambda x: qdesc_map.get(x, ""))
    print(f"[Train-32K] Loaded {len(df_train_full):,} full EvalMI-Train images with 100% Non-CoT descriptions & SAE-50 embeddings.", flush=True)

    # 2. Initialize Layer-10 Q-Former & extract/load all 32,269 ViT-g/14 features
    need_vit = not os.path.exists(TRAIN32K_VIT_CACHE_PT)
    set_seed(SEED)
    model = Layer10TappedQFormer(device=device, tap_layer=TAP_LAYER, keep_vit=need_vit).to(device)
    img_embs_train32k_fp16 = get_or_extract_train32k_vit_features(df_train_full, model, device)
    model.drop_vit()

    # 3. Pre-tokenize all 32,269 training prompts & Non-CoT descriptions once on CPU
    prompts_tr = df_train_full["prompt"].tolist()
    descs_tr = df_train_full["nocot_desc"].tolist()
    p_ids_tr, p_mask_tr, d_ids_tr, d_mask_tr = pretokenize_all_32k_texts(
        model.model.tokenizer, prompts_tr, descs_tr, max_p_len=96, max_d_len=160
    )
    gt_tr_all = torch.tensor(df_train_full["gt_score"].astype(float).values, dtype=torch.float32)
    tgt_embs_tr_all = torch.stack(
        [nocot_evalmi_emb[nm].float() for nm in df_train_full["image_name"].tolist()], dim=0
    )

    # 4. Prepare fast pre-tokenized evaluation packs for ALL benchmarks (evaluated at EVERY epoch 1..10!)
    print("\n[Fast Eval Packs] Pre-tokenizing Q-Eval-Full (8,566), EvalMI-Val (800), AGHI-QA (800), A20K (800 & 1,320), Q-Eval (800)...", flush=True)
    bundle = torch.load(EVALMI_METAGATE_BUNDLE_PT, map_location="cpu", weights_only=False)
    cross_vit_cache = torch.load(CROSS_VIT_CACHE_PT, map_location="cpu", weights_only=False)
    evalmi_v800 = torch.load(EVALMI_VAL800_CACHE_PT, map_location="cpu", weights_only=False)
    qeval_full_raw = torch.load(QEVAL_FULL_CACHE_PT, map_location="cpu", weights_only=False)

    aghi_800 = build_cross_800_nocot_data_dict(AGHI_NOCOT_CSV, cross_vit_cache, nocot_cross_emb)
    a20k_800 = build_cross_800_nocot_data_dict(A20K_NOCOT_CSV, cross_vit_cache, nocot_cross_emb)
    qeval_800 = build_cross_800_nocot_data_dict(QEVAL_NOCOT_CSV, cross_vit_cache, nocot_cross_emb)

    fast_eval_packs = {
        "EvalMI-Val (800)": prepare_fast_eval_batches_from_bundle(model, evalmi_v800),
        "AGHI-QA (800)": prepare_fast_eval_batches_from_ordered(model, aghi_800),
        "AGIQA-20K (800)": prepare_fast_eval_batches_from_ordered(model, a20k_800),
        "AGIQA-20K-Full (1320)": prepare_fast_eval_batches_from_bundle(model, bundle["a20k_data"]),
        "Q-Eval (800)": prepare_fast_eval_batches_from_ordered(model, qeval_800),
        "Q-Eval-Full (8566)": prepare_fast_eval_batches_from_bundle(model, qeval_full_raw),
    }
    del qeval_full_raw, evalmi_v800
    gc.collect()

    # Configure trainable parameters
    for p in model.model.parameters():
        p.requires_grad = False
    model.model.query_tokens.requires_grad = True
    for p in model.model.Qformer.parameters():
        p.requires_grad = True
    for p in model.model.text_proj.parameters():
        p.requires_grad = True
    for p in model.regressor_mm.parameters():
        p.requires_grad = True
    for p in model.regressor_text.parameters():
        p.requires_grad = True
    for p in model.desc_heads_l10.parameters():
        p.requires_grad = True

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    N_tr = len(df_train_full)
    print(f"[Train-32K] Trainable parameters: {sum(p.numel() for p in trainable_params):,} | N={N_tr:,} | BS={BATCH_SIZE} ({int(np.ceil(N_tr/BATCH_SIZE))} steps/epoch)", flush=True)

    mse_loss_fn = nn.MSELoss()
    cos_loss_fn = nn.CosineEmbeddingLoss()
    optimizer = torch.optim.AdamW(trainable_params, lr=LR)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)
    scaler = torch.cuda.amp.GradScaler()

    epoch_eval_rows = []
    best_val_srcc = -1.0
    best_val_epoch = 1
    best_qeval_srcc = -1.0
    best_qeval_epoch = 1

    print("\n" + "=" * 110, flush=True)
    print("  PART 1: FULL 32K 10-EPOCH NON-COT LAYER-10 Q-FORMER TRAINING + PER-EPOCH Q-EVAL (8,566) & CROSS-DATASET EVAL", flush=True)
    print("=" * 110, flush=True)

    set_seed(SEED)
    for epoch in range(1, NUM_EPOCHS + 1):
        t_ep = time.time()
        model.train()

        perm = torch.randperm(N_tr)
        tot_loss = tot_mse = tot_aux = 0.0
        steps = 0

        for i0 in range(0, N_tr, BATCH_SIZE):
            b_idx_t = perm[i0 : i0 + BATCH_SIZE]
            B = b_idx_t.size(0)
            img_emb = img_embs_train32k_fp16[b_idx_t].to(device, dtype=torch.float32, non_blocking=True)
            gt = gt_tr_all[b_idx_t].to(device, non_blocking=True)
            tgt_embs = tgt_embs_tr_all[b_idx_t].to(device, non_blocking=True)

            # Slice pre-tokenized tensors and trim to max active token length in batch
            pm = p_mask_tr[b_idx_t]
            max_p = max(int(pm.sum(dim=1).max().item()), 4)
            p_ids_b = p_ids_tr[b_idx_t, :max_p].to(device, dtype=torch.long, non_blocking=True)
            p_mask_b = pm[:, :max_p].to(device, dtype=torch.long, non_blocking=True)
            q_atts = torch.ones((B, 32), dtype=torch.long, device=device)
            mm_mask = torch.cat([q_atts, p_mask_b], dim=1)

            dm = d_mask_tr[b_idx_t]
            max_d = max(int(dm.sum(dim=1).max().item()), 4)
            d_ids_b = d_ids_tr[b_idx_t, :max_d].to(device, dtype=torch.long, non_blocking=True)
            d_mask_b = dm[:, :max_d].to(device, dtype=torch.long, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out = model.forward_cached_batch(
                    img_emb,
                    p_ids_b,
                    mm_mask,
                    desc_ids=d_ids_b,
                    desc_mask=d_mask_b,
                    need_l10=True,
                    need_itc=False,
                )
                loss_mse = mse_loss_fn(out["pred_mm"], gt) + mse_loss_fn(out["pred_text"], gt)
                pred_flat = out["pred_embs_l10"].reshape(-1, EVA_CLIP_DIM)
                tgt_flat = tgt_embs.reshape(-1, EVA_CLIP_DIM)
                ones = torch.ones(pred_flat.size(0), device=device)
                loss_aux = cos_loss_fn(pred_flat, tgt_flat, ones)
                loss = loss_mse + LAMBDA_AUX * loss_aux

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            tot_loss += loss.item()
            tot_mse += loss_mse.item()
            tot_aux += loss_aux.item()
            steps += 1

        # Evaluate ALL benchmarks at end of Epoch `epoch`
        t_ev = time.time()
        ep_metrics = {
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            "train_loss": round(tot_loss / steps, 5),
            "train_mse": round(tot_mse / steps, 5),
            "train_aux": round(tot_aux / steps, 5),
        }
        for b_name, pack in fast_eval_packs.items():
            s_val, p_val = evaluate_fast_pack(model, pack, device)
            ep_metrics[f"{b_name}_srcc"] = round(s_val, 4)
            ep_metrics[f"{b_name}_plcc"] = round(p_val, 4)

        val_srcc = ep_metrics["EvalMI-Val (800)_srcc"]
        qeval_full_srcc = ep_metrics["Q-Eval-Full (8566)_srcc"]
        scheduler.step(val_srcc)

        if val_srcc > best_val_srcc:
            best_val_srcc = val_srcc
            best_val_epoch = epoch
            model.save_ckpt(os.path.join(EPOCH_CKPT_DIR, "best_evalmi_val_layer10.pth"), epoch, ep_metrics)

        if qeval_full_srcc > best_qeval_srcc:
            best_qeval_srcc = qeval_full_srcc
            best_qeval_epoch = epoch
            model.save_ckpt(os.path.join(EPOCH_CKPT_DIR, "best_qeval_full_layer10.pth"), epoch, ep_metrics)

        ep_ckpt_path = os.path.join(EPOCH_CKPT_DIR, f"epoch_{epoch:02d}.pth")
        model.save_ckpt(ep_ckpt_path, epoch, ep_metrics)

        ep_metrics["train_sec"] = round(t_ev - t_ep, 1)
        ep_metrics["eval_sec"] = round(time.time() - t_ev, 1)
        epoch_eval_rows.append(ep_metrics)
        pd.DataFrame(epoch_eval_rows).to_csv(os.path.join(ABL_OUT_DIR, "per_epoch_full32k_1_to_10_qeval8566_and_all.csv"), index=False)

        print(
            f"  [32K Ep {epoch:02d}/10 | lr={ep_metrics['lr']:.1e}] Loss={ep_metrics['train_loss']:.4f} (MSE={ep_metrics['train_mse']:.4f}, Aux={ep_metrics['train_aux']:.4f}) | "
            f"EvalMI-Val(800)={ep_metrics['EvalMI-Val (800)_srcc']:.4f}/{ep_metrics['EvalMI-Val (800)_plcc']:.4f} | "
            f"Q-Eval-Full(8566)={ep_metrics['Q-Eval-Full (8566)_srcc']:.4f}/{ep_metrics['Q-Eval-Full (8566)_plcc']:.4f} | "
            f"Q-Eval(800)={ep_metrics['Q-Eval (800)_srcc']:.4f}/{ep_metrics['Q-Eval (800)_plcc']:.4f} | "
            f"AGHI(800)={ep_metrics['AGHI-QA (800)_srcc']:.4f}/{ep_metrics['AGHI-QA (800)_plcc']:.4f} | "
            f"A20K(800)={ep_metrics['AGIQA-20K (800)_srcc']:.4f}/{ep_metrics['AGIQA-20K (800)_plcc']:.4f} | "
            f"A20K-Full(1320)={ep_metrics['AGIQA-20K-Full (1320)_srcc']:.4f} "
            f"[{ep_metrics['train_sec']:.1f}s+{ep_metrics['eval_sec']:.1f}s]",
            flush=True,
        )

    del img_embs_train32k_fp16, fast_eval_packs, p_ids_tr, p_mask_tr, d_ids_tr, d_mask_tr
    gc.collect()
    torch.cuda.empty_cache()

    df_epochs = pd.DataFrame(epoch_eval_rows)
    print("\n--- Full 32K Per-Epoch (Epochs 1 to 10) Zero-Shot Progression Summary ---", flush=True)
    print(df_epochs.to_string(index=False), flush=True)

    # ==============================================================================================
    # PART 2: STAGE-1 (9 VARIANTS) & STAGE-2 (10 VARIANTS) TTA ABLATION SUITE
    #   Run for Epoch 1, Epoch 5, Epoch 10 (and Best Q-Eval / Best Val Epoch if distinct)
    # ==============================================================================================
    gal_base = torch.load(GALLERY_CACHE_PT, map_location="cpu", weights_only=False)
    galleries_nocot = build_nocot_3000_gallery(gal_base, nocot_evalmi_emb, device)
    evalmi_800_nocot = attach_nocot_descriptions_to_evalmi_train(
        bundle["train_data"], qdesc_map, nocot_evalmi_emb
    )

    eval_benchmarks = [
        (0, "AGHI-QA (800)", aghi_800, 5, 25),
        (1, "AGIQA-20K (800)", a20k_800, 5, 25),
        (2, "Q-Eval (800)", qeval_800, 5, 25),
    ]

    target_epochs = sorted(set([1, 5, 10, best_val_epoch, best_qeval_epoch]))
    all_s1_dfs, all_s2_dfs = [], []

    for ep_num in target_epochs:
        ckpt_p = os.path.join(EPOCH_CKPT_DIR, f"epoch_{ep_num:02d}.pth")
        model.load_layer10_ckpt(ckpt_p)
        tag = f"full32k_epoch_{ep_num:02d}"
        df_s1_ep, df_s2_ep = run_ablation_suite_for_model(
            model, tag, evalmi_800_nocot, eval_benchmarks, galleries_nocot, device
        )
        all_s1_dfs.append(df_s1_ep)
        all_s2_dfs.append(df_s2_ep)

    df_s1_all = pd.concat(all_s1_dfs, ignore_index=True)
    df_s2_all = pd.concat(all_s2_dfs, ignore_index=True)
    df_s1_all.to_csv(os.path.join(ABL_OUT_DIR, "stage1_full32k_selected_epochs_metanet_ablation.csv"), index=False)
    df_s2_all.to_csv(os.path.join(ABL_OUT_DIR, "stage2_full32k_selected_epochs_tta_10variants_ablation.csv"), index=False)

    summary_json = {
        "best_evalmi_val_epoch": best_val_epoch,
        "best_evalmi_val_srcc": best_val_srcc,
        "best_qeval_full_epoch": best_qeval_epoch,
        "best_qeval_full_srcc": best_qeval_srcc,
        "per_epoch_progression": df_epochs.to_dict("records"),
        "ablation_selected_epochs": target_epochs,
        "elapsed_min": round((time.time() - t_start) / 60.0, 2),
    }
    json_out = os.path.join(ABL_OUT_DIR, "nocot_full32k_10epochs_qeval8566_and_full_ablations.json")
    with open(json_out, "w") as f:
        json.dump(summary_json, f, indent=2)

    print("\n" + "=" * 110, flush=True)
    print(f"✓ COMPLETED FULL 32K 10-EPOCH NON-COT TRAINING, Q-EVAL (8,566) EVALS & 10-VARIANT TTA ABLATIONS IN {(time.time()-t_start)/60.0:.2f} MIN!", flush=True)
    print(f"✓ Saved JSON -> {json_out}", flush=True)
    print("=" * 110, flush=True)


if __name__ == "__main__":
    main()
