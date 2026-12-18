#!/usr/bin/env python3
"""
Split-Layer Aspect-Routed Q-Former Trainer & Cross-Dataset Zero-Shot Evaluator
==============================================================================
Implements Hierarchical Aspect Routing across Q-Former Layers:
  - Lower Layer (Layer 4):  Aesthetics (idx 1) + Naturalness (idx 2)  -> [B, 2, 50]
    (Holistic scene, color harmony, lighting, and global naturalness already
     accessible within 2 cross-attention blocks over EVA-CLIP ViT-g/14 tokens)
  - Higher Layer (Layer 10): Technical Quality (idx 0) + Generated Defects (idx 3) -> [B, 2, 50]
    (Fine-grained structural defects like extra hands/fingers and localized
     rendering artifacts requiring multi-hop spatial cross-attention + prompt self-attention)

Keeps all other training settings 100% identical to Best-of-All V2 (12,000 Hybrid EvalMI
split, NormStabilizedAttentivePooling, PairwiseRankingLoss, uncollapsed text_proj) for a
strict apples-to-apples comparison, and evaluates Zero-Shot across:
  1. EvalMI-50K Val (1,469)
  2. AGHI-QA Test (800)
  3. AGIQA-20K Test (1,320)
  4. Q-Eval Test (500-sample subset + Full 8,566 test set)
  5. HPDv2 Test (7,725 pairs / 3,539 unique images)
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
from lavis.models import load_model_and_preprocess

sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/scratch")
from train_qformer_mar_unified import (
    NormStabilizedAttentivePooling,
    IQARegressor,
    TextRegressor,
    PairwiseRankingLoss,
    collate_fn,
    compute_srcc_plcc,
    EVA_CLIP_DIM,
    QFORMER_DIM,
    TAP_LAYER_EARLY,
    TAP_LAYER_DEEP,
    EVALMI_SPLIT_DIR,
    EVALMI_IMG_ROOT,
    SPLIT_BASE,
    DATASET_BASE,
    AGHI_IMG_ROOT,
    EMBEDDINGS_PT,
    CROSS_EMBEDDINGS_PT,
)
from train_qformer_best_of_all_v2 import (
    build_hybrid_train_df,
    HybridDataset,
)

parser = argparse.ArgumentParser(description="Train Split-Layer Aspect-Routed Q-Former")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--epochs", type=int, default=8)
parser.add_argument("--batch_size", type=int, default=32)
parser.add_argument("--lr", type=float, default=1e-4)
parser.add_argument("--extra_non_emb", type=int, default=3676)
parser.add_argument("--lambda_rank", type=float, default=0.5)
parser.add_argument("--lambda_aux", type=float, default=0.5)
parser.add_argument("--eval_only", action="store_true")
args = parser.parse_args()

SEED = args.seed
OUT_DIR = f"/home/ovais/QFormer_IQA_TTA/checkpoints/split_layer_routing_seed{SEED}"
os.makedirs(OUT_DIR, exist_ok=True)
CKPT_PATH = os.path.join(OUT_DIR, "best_split_layer_routing.pth")


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


set_seed(SEED)


class TwoAspectDescriptionHeads(nn.Module):
    """
    2-Aspect Shared 8-head MHA + 2 Linear Heads: [B, 32, 768] -> [B, 2, 50].
    Used at:
      - Layer 4  for (Aesthetics [idx 1], Naturalness [idx 2])
      - Layer 10 for (Technical Quality [idx 0], Generated Defects [idx 3])
    """
    def __init__(self, in_dim=QFORMER_DIM, out_dim=EVA_CLIP_DIM, num_heads=8):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(1, 2, in_dim))
        self.mha = nn.MultiheadAttention(embed_dim=in_dim, num_heads=num_heads, batch_first=True)
        self.head_0 = nn.Linear(in_dim, out_dim)
        self.head_1 = nn.Linear(in_dim, out_dim)

    def forward(self, x):
        q = self.queries.expand(x.size(0), -1, -1)
        attn_out, _ = self.mha(query=q, key=x, value=x)
        return torch.stack([
            self.head_0(attn_out[:, 0, :]),
            self.head_1(attn_out[:, 1, :]),
        ], dim=1)  # [B, 2, 50]


class SplitLayerRoutedQFormer(nn.Module):
    """
    Q-Former with Hierarchical Aspect Routing:
      - Layer 4 (`desc_heads_l4_aes_nat`): predicts [Aesthetics, Naturalness] ([B, 2, 50])
      - Layer 10 (`desc_heads_l10_tech_def`): predicts [Technical Quality, Generated Defects] ([B, 2, 50])
      - Also exposes assembled full [B, 4, 50] tensor in standard order [Tech, Aes, Nat, Def].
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

        # Layer 4: Aesthetics (idx 1) + Naturalness (idx 2)
        self.desc_heads_l4 = TwoAspectDescriptionHeads(QFORMER_DIM, EVA_CLIP_DIM).to(device)
        # Layer 10: Technical Quality (idx 0) + Generated Defects (idx 3)
        self.desc_heads_l10 = TwoAspectDescriptionHeads(QFORMER_DIM, EVA_CLIP_DIM).to(device)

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

        text_feat = None
        if descs is not None:
            tok_d = self.model.tokenizer(
                descs, return_tensors="pt", padding=True, truncation=True, max_length=512
            ).to(self.device)
            t_out = self.model.Qformer.bert(
                tok_d.input_ids, attention_mask=tok_d.attention_mask, return_dict=True
            )
            text_feat = self.model.text_proj(t_out.last_hidden_state[:, 0, :]).float()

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
        mm_proj = self.model.text_proj(mm_mean).float()

        inter_q4 = self._inter_early[:, :n_q, :].float()
        inter_q10 = self._inter_deep[:, :n_q, :].float()

        h_pooled, attn_weights = self.pooler(mm_q)
        pred_mm = self.regressor_mm(h_pooled)
        pred_text = self.regressor_text(text_feat) if text_feat is not None else None

        # Layer 4 predicts [Aesthetics (idx 1), Naturalness (idx 2)] -> [B, 2, 50]
        pred_l4_aes_nat = self.desc_heads_l4(inter_q4)
        # Layer 10 predicts [Technical Quality (idx 0), Generated Defects (idx 3)] -> [B, 2, 50]
        pred_l10_tech_def = self.desc_heads_l10(inter_q10)

        # Assemble full [B, 4, 50] in standard order: [0:Tech(L10), 1:Aes(L4), 2:Nat(L4), 3:Def(L10)]
        pred_embs_full4 = torch.stack([
            pred_l10_tech_def[:, 0, :],  # 0: Technical Quality (Layer 10)
            pred_l4_aes_nat[:, 0, :],    # 1: Aesthetics (Layer 4)
            pred_l4_aes_nat[:, 1, :],    # 2: Naturalness (Layer 4)
            pred_l10_tech_def[:, 1, :],  # 3: Generated Defects (Layer 10)
        ], dim=1)

        return {
            "pred_mm": pred_mm,
            "pred_text": pred_text,
            "text_feat": text_feat,
            "mm_mean": mm_mean,
            "mm_proj": mm_proj,
            "mm_q": mm_q,
            "inter_q4": inter_q4,
            "inter_q10": inter_q10,
            "pred_l4_aes_nat": pred_l4_aes_nat,
            "pred_l10_tech_def": pred_l10_tech_def,
            "pred_embs_full4": pred_embs_full4,
            "attn_weights": attn_weights,
        }

    def forward(self, images, prompts, descs=None, image_names=None, use_cache=False):
        img_emb, img_atts = self.extract_visual_features(images, image_names=image_names, use_cache=use_cache)
        return self.forward_from_img_emb(img_emb, img_atts, prompts, descs)


def compute_routed_cosine_loss(pred_2aspect, tgt_2aspect, has_emb_mask, cos_loss_fn):
    if not has_emb_mask.any():
        return torch.tensor(0.0, device=pred_2aspect.device)
    p_valid = pred_2aspect[has_emb_mask].reshape(-1, EVA_CLIP_DIM)
    t_valid = tgt_2aspect[has_emb_mask].reshape(-1, EVA_CLIP_DIM)
    ones = torch.ones(p_valid.size(0), device=pred_2aspect.device)
    return cos_loss_fn(p_valid, t_valid, ones)


def train_one_epoch_split(model, loader, optimizer, mse_loss, rank_loss, cos_loss, epoch, device):
    model.train()
    model.model.visual_encoder.eval()

    tot_loss = tot_mse = tot_rank = tot_aux4 = tot_aux10 = tot_itc_diag = 0.0
    steps = 0

    pbar = tqdm(
        loader,
        total=len(loader),
        desc=f"Epoch {epoch + 1}/{args.epochs} [Train Split-Layer]",
        bar_format="{l_bar}{bar:25}{r_bar}",
    )
    for batch in pbar:
        imgs = batch["images"]
        prompts = batch["prompts"]
        descs = batch["descs"]
        img_names = batch["image_names"]
        gt = batch["gt_scores"].to(device)
        tgt_embs = batch["desc_embeddings"].to(device)  # [B, 4, 50]
        has_emb = batch["has_emb"].to(device)

        # Split targets by semantic hierarchy:
        #   - Layer 4 targets:  [1: Aesthetics, 2: Naturalness]
        #   - Layer 10 targets: [0: Technical Quality, 3: Generated Defects]
        tgt_l4_aes_nat = tgt_embs[:, [1, 2], :]
        tgt_l10_tech_def = tgt_embs[:, [0, 3], :]

        optimizer.zero_grad()
        out = model(imgs, prompts, descs, image_names=img_names, use_cache=True)

        loss_mse_mm = mse_loss(out["pred_mm"], gt)
        loss_mse_txt = mse_loss(out["pred_text"], gt)
        loss_mse = loss_mse_mm + 0.5 * loss_mse_txt

        loss_rank = rank_loss(out["pred_mm"], gt) + 0.25 * rank_loss(out["pred_text"], gt)

        # Routed Auxiliary Cosine Losses
        loss_aux_l4 = compute_routed_cosine_loss(out["pred_l4_aes_nat"], tgt_l4_aes_nat, has_emb, cos_loss)
        loss_aux_l10 = compute_routed_cosine_loss(out["pred_l10_tech_def"], tgt_l10_tech_def, has_emb, cos_loss)
        loss_aux = 0.5 * (loss_aux_l4 + loss_aux_l10)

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
            "l4_AN": f"{loss_aux_l4.item():.3f}",
            "l10_TD": f"{loss_aux_l10.item():.3f}",
        })

    n = max(1, steps)
    return {
        "loss": tot_loss / n,
        "mse": tot_mse / n,
        "rank": tot_rank / n,
        "aux_l4_aes_nat": tot_aux4 / n,
        "aux_l10_tech_def": tot_aux10 / n,
        "itc_diag": tot_itc_diag / n,
    }


@torch.no_grad()
def evaluate_zero_shot(model, loader, device, vit_cache=None, desc_tag="Val"):
    model.eval()
    preds, gts = [], []
    cos_per_aspect = []
    for batch in tqdm(loader, total=len(loader), desc=desc_tag, bar_format="{l_bar}{bar:25}{r_bar}"):
        imgs = batch["images"]
        prompts = batch["prompts"]
        img_names = batch["image_names"]
        gt = batch["gt_scores"].to(device)
        tgt_embs = batch["desc_embeddings"].to(device)
        has_emb = batch["has_emb"].to(device)

        if vit_cache is not None and all(str(n) in vit_cache for n in img_names):
            img_emb = torch.stack([vit_cache[str(n)] for n in img_names], dim=0).to(device).float()
            img_atts = torch.ones(img_emb.size()[:-1], dtype=torch.long, device=device)
            out = model.forward_from_img_emb(img_emb, img_atts, prompts, descs=None)
        else:
            out = model(imgs, prompts, descs=None, image_names=img_names, use_cache=True)

        preds.append(out["pred_mm"].cpu())
        gts.append(gt.cpu())

        if has_emb.any():
            p_norm = F.normalize(out["pred_embs_full4"][has_emb], dim=-1)
            t_norm = F.normalize(tgt_embs[has_emb], dim=-1)
            cos_per_aspect.append((p_norm * t_norm).sum(dim=-1).cpu())

    p_np = torch.cat(preds).numpy()
    g_np = torch.cat(gts).numpy()
    srcc, plcc = compute_srcc_plcc(p_np, g_np)
    mse = float(np.mean((p_np - g_np) ** 2))
    res = {"srcc": srcc, "plcc": plcc, "mse": mse, "preds": p_np, "gts": g_np}
    if len(cos_per_aspect) > 0:
        c_mean = torch.cat(cos_per_aspect, dim=0).mean(dim=0).tolist()
        res["cos_tech_l10"] = round(c_mean[0], 4)
        res["cos_aes_l4"] = round(c_mean[1], 4)
        res["cos_nat_l4"] = round(c_mean[2], 4)
        res["cos_def_l10"] = round(c_mean[3], 4)
    return res


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    emb_dict = torch.load(EMBEDDINGS_PT, map_location="cpu")
    cross_emb_dict = torch.load(CROSS_EMBEDDINGS_PT, map_location="cpu")
    merged_emb = {}
    merged_emb.update(emb_dict)
    merged_emb.update(cross_emb_dict)

    model = SplitLayerRoutedQFormer(device=device).to(device)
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

    df_val = pd.read_csv(f"{EVALMI_SPLIT_DIR}/evalmi_val_full_gen_responses_PT1.csv")
    df_val.columns = df_val.columns.str.strip()
    df_val = df_val[df_val["image_name"].astype(str).isin(emb_dict)].reset_index(drop=True)
    val_ds = HybridDataset(EVALMI_IMG_ROOT, df_val, embeddings_dict=emb_dict)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn, num_workers=4, pin_memory=True)

    # Pre-setup cached Cross-Dataset Zero-Shot Loaders (~8 seconds total per eval!)
    cross_vit_cache = {}
    cross_cache_path = "/home/ovais/QFormer_IQA_TTA/scratch/cross3_vit_cache.pt"
    if os.path.exists(cross_cache_path):
        cross_vit_cache = torch.load(cross_cache_path, map_location="cpu")

    df_aghi = pd.read_csv(f"{SPLIT_BASE}/AGHI-QA/aghiqa_test_full_gen_responses_PT1.csv")
    df_aghi.columns = df_aghi.columns.str.strip()
    ds_aghi = HybridDataset(AGHI_IMG_ROOT, df_aghi, embeddings_dict=merged_emb)
    if all(str(x) in cross_vit_cache for x in df_aghi["image_name"]):
        ds_aghi.skip_pil = True
    loader_aghi = DataLoader(ds_aghi, batch_size=64, shuffle=False, collate_fn=collate_fn, num_workers=2)

    df_a20k = pd.read_csv(f"{SPLIT_BASE}/A20K_new/A20k_test_full_PT1_normalized.csv")
    df_a20k.columns = df_a20k.columns.str.strip()
    a20k_root = f"{DATASET_BASE}/agiqa-20k/AIGCQA-30K-Image/train"
    df_a20k = df_a20k[df_a20k["image_name"].apply(lambda x: os.path.exists(os.path.join(a20k_root, str(x))))].reset_index(drop=True)
    ds_a20k = HybridDataset(a20k_root, df_a20k, embeddings_dict=merged_emb)
    if all(str(x) in cross_vit_cache for x in df_a20k["image_name"]):
        ds_a20k.skip_pil = True
    loader_a20k = DataLoader(ds_a20k, batch_size=64, shuffle=False, collate_fn=collate_fn, num_workers=2)

    df_qeval = pd.read_csv(f"{SPLIT_BASE}/QEval_new/qeval_test_full_gen_responses_PT1_normalized.csv")
    df_qeval.columns = df_qeval.columns.str.strip()
    qeval_root = f"{DATASET_BASE}/Q-Eval-100K"
    df_qeval = df_qeval[df_qeval["image_name"].apply(lambda x: os.path.exists(os.path.join(qeval_root, str(x))))].reset_index(drop=True)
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
    ds_qeval_sub = HybridDataset(qeval_root, df_qeval_sub, embeddings_dict=merged_emb)
    if all(str(x) in cross_vit_cache for x in df_qeval_sub["image_name"]):
        ds_qeval_sub.skip_pil = True
    loader_qeval_sub = DataLoader(ds_qeval_sub, batch_size=64, shuffle=False, collate_fn=collate_fn, num_workers=2)

    from eval_hpd_benchmark import HPD_CSV, VIT_CACHE_PT, HPDUniqueEvalDataset, collate_hpd_unique, evaluate_pairs
    df_pairs = pd.read_csv(HPD_CSV)
    df_pairs.columns = df_pairs.columns.str.strip()
    unique_map = {}
    for _, r in df_pairs.iterrows():
        p = str(r["Prompt"])
        for im_c, ds_c, lb_c in [("Image1", "gen_response1", "Label1"), ("Image2", "gen_response2", "Label2")]:
            k = (str(r[im_c]), p)
            if k not in unique_map:
                unique_map[k] = {"key": k, "img_name": str(r[im_c]), "prompt": p, "desc": str(r[ds_c]), "label": float(r[lb_c])}
    unique_records = list(unique_map.values())
    hpd_vit_cache = torch.load(VIT_CACHE_PT, map_location="cpu")
    hpd_loader = DataLoader(HPDUniqueEvalDataset(unique_records), batch_size=64, shuffle=False, collate_fn=collate_hpd_unique)

    def eval_and_save_cross_table(res_val_cur, tag_str=""):
        res_aghi = evaluate_zero_shot(model, loader_aghi, device, vit_cache=cross_vit_cache, desc_tag="AGHI-QA (800)")
        res_a20k = evaluate_zero_shot(model, loader_a20k, device, vit_cache=cross_vit_cache, desc_tag="AGIQA-20K (1320)")
        res_qeval_sub = evaluate_zero_shot(model, loader_qeval_sub, device, vit_cache=cross_vit_cache, desc_tag="Q-Eval (500)")
        hpd_zs_map = {}
        with torch.no_grad():
            for batch in hpd_loader:
                img_emb = torch.stack([hpd_vit_cache[n] for n in batch["img_names"]], dim=0).to(device).float()
                img_atts = torch.ones(img_emb.size()[:-1], dtype=torch.long, device=device)
                out_zs = model.forward_from_img_emb(img_emb, img_atts, batch["prompts"], descs=None)
                for i, k in enumerate(batch["keys"]):
                    hpd_zs_map[k] = float(out_zs["pred_mm"][i].item())
        res_hpd = evaluate_pairs(df_pairs, hpd_zs_map)

        summary_rows = [
            {
                "Dataset": "EvalMI-50K Val (1,469)",
                "V2_All4_Both_Layers_SRCC": 0.8873,
                "V2_All4_Both_Layers_PLCC": 0.9098,
                "Split_L4(Aes,Nat)_L10(Tech,Def)_SRCC": round(res_val_cur["srcc"], 4),
                "Split_L4(Aes,Nat)_L10(Tech,Def)_PLCC": round(res_val_cur["plcc"], 4),
                "Delta_SRCC": round(res_val_cur["srcc"] - 0.8873, 4),
                "Delta_PLCC": round(res_val_cur["plcc"] - 0.9098, 4),
                "Cos_Aes_L4": res_val_cur.get("cos_aes_l4", None),
                "Cos_Nat_L4": res_val_cur.get("cos_nat_l4", None),
                "Cos_Tech_L10": res_val_cur.get("cos_tech_l10", None),
                "Cos_Def_L10": res_val_cur.get("cos_def_l10", None),
            },
            {
                "Dataset": "AGHI-QA Test (800)",
                "V2_All4_Both_Layers_SRCC": 0.5252,
                "V2_All4_Both_Layers_PLCC": 0.5330,
                "Split_L4(Aes,Nat)_L10(Tech,Def)_SRCC": round(res_aghi["srcc"], 4),
                "Split_L4(Aes,Nat)_L10(Tech,Def)_PLCC": round(res_aghi["plcc"], 4),
                "Delta_SRCC": round(res_aghi["srcc"] - 0.5252, 4),
                "Delta_PLCC": round(res_aghi["plcc"] - 0.5330, 4),
                "Cos_Aes_L4": res_aghi.get("cos_aes_l4", None),
                "Cos_Nat_L4": res_aghi.get("cos_nat_l4", None),
                "Cos_Tech_L10": res_aghi.get("cos_tech_l10", None),
                "Cos_Def_L10": res_aghi.get("cos_def_l10", None),
            },
            {
                "Dataset": "AGIQA-20K Test (1,320)",
                "V2_All4_Both_Layers_SRCC": 0.7595,
                "V2_All4_Both_Layers_PLCC": 0.7735,
                "Split_L4(Aes,Nat)_L10(Tech,Def)_SRCC": round(res_a20k["srcc"], 4),
                "Split_L4(Aes,Nat)_L10(Tech,Def)_PLCC": round(res_a20k["plcc"], 4),
                "Delta_SRCC": round(res_a20k["srcc"] - 0.7595, 4),
                "Delta_PLCC": round(res_a20k["plcc"] - 0.7735, 4),
                "Cos_Aes_L4": res_a20k.get("cos_aes_l4", None),
                "Cos_Nat_L4": res_a20k.get("cos_nat_l4", None),
                "Cos_Tech_L10": res_a20k.get("cos_tech_l10", None),
                "Cos_Def_L10": res_a20k.get("cos_def_l10", None),
            },
            {
                "Dataset": "Q-Eval Test (500)",
                "V2_All4_Both_Layers_SRCC": 0.3848,
                "V2_All4_Both_Layers_PLCC": 0.3951,
                "Split_L4(Aes,Nat)_L10(Tech,Def)_SRCC": round(res_qeval_sub["srcc"], 4),
                "Split_L4(Aes,Nat)_L10(Tech,Def)_PLCC": round(res_qeval_sub["plcc"], 4),
                "Delta_SRCC": round(res_qeval_sub["srcc"] - 0.3848, 4),
                "Delta_PLCC": round(res_qeval_sub["plcc"] - 0.3951, 4),
                "Cos_Aes_L4": res_qeval_sub.get("cos_aes_l4", None),
                "Cos_Nat_L4": res_qeval_sub.get("cos_nat_l4", None),
                "Cos_Tech_L10": res_qeval_sub.get("cos_tech_l10", None),
                "Cos_Def_L10": res_qeval_sub.get("cos_def_l10", None),
            },
            {
                "Dataset": "HPDv2 Test (7,725 Pairs)",
                "V2_All4_Both_Layers_SRCC": 0.6531,
                "V2_All4_Both_Layers_PLCC": 76.19,
                "Split_L4(Aes,Nat)_L10(Tech,Def)_SRCC": round(res_hpd["global_srcc"], 4),
                "Split_L4(Aes,Nat)_L10(Tech,Def)_PLCC": round(res_hpd["pair_acc"], 2),
                "Delta_SRCC": round(res_hpd["global_srcc"] - 0.6531, 4),
                "Delta_PLCC": round(res_hpd["pair_acc"] - 76.19, 2),
                "Cos_Aes_L4": None,
                "Cos_Nat_L4": None,
                "Cos_Tech_L10": None,
                "Cos_Def_L10": None,
            },
        ]
        df_sum = pd.DataFrame(summary_rows)
        csv_out = os.path.join(OUT_DIR, "split_layer_zero_shot_comparison.csv")
        df_sum.to_csv(csv_out, index=False)
        print("\n" + "=" * 105)
        print(f"  ZERO-SHOT CROSS-DATASET COMPARISON ({tag_str}): Split-Layer [L4: Aes+Nat | L10: Tech+Def] vs. V2")
        print("=" * 105)
        print(df_sum.to_string(index=False))
        print("=" * 105 + "\n")
        return {
            "aghi_srcc": round(res_aghi["srcc"], 4),
            "a20k_srcc": round(res_a20k["srcc"], 4),
            "qeval_srcc": round(res_qeval_sub["srcc"], 4),
            "hpd_acc": round(res_hpd["pair_acc"], 2),
            "hpd_srcc": round(res_hpd["global_srcc"], 4),
        }

    if not args.eval_only:
        df_train = build_hybrid_train_df(
            f"{EVALMI_SPLIT_DIR}/evalmi_train_full_gen_responses_PT1.csv",
            emb_dict,
            extra_non_emb=args.extra_non_emb,
        )
        train_ds = HybridDataset(EVALMI_IMG_ROOT, df_train, embeddings_dict=emb_dict)
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn, num_workers=4, pin_memory=True)

        mse_loss = nn.MSELoss()
        rank_loss = PairwiseRankingLoss(margin=0.05)
        cos_loss = nn.CosineEmbeddingLoss()
        optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=1e-2)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

        best_srcc = -1.0
        history = []

        for epoch in range(args.epochs):
            t0 = time.time()
            tr_m = train_one_epoch_split(model, train_loader, optimizer, mse_loss, rank_loss, cos_loss, epoch, device)
            val_m = evaluate_zero_shot(model, val_loader, device, desc_tag=f"Epoch {epoch+1}/{args.epochs} [Val]")
            if epoch == 0:
                train_ds.skip_pil = True
                val_ds.skip_pil = True
                print(f"  ✓ Cached {len(model.vit_cache):,} ViT-g/14 embeddings in RAM!")
            scheduler.step()
            elapsed = time.time() - t0

            val_srcc, val_plcc = val_m["srcc"], val_m["plcc"]
            imp = ""
            cross_m = {}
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
                cross_m = eval_and_save_cross_table(val_m, tag_str=f"Best @ Epoch {epoch+1}")

            row = {
                "epoch": epoch + 1,
                "train_loss": round(tr_m["loss"], 5),
                "train_mse": round(tr_m["mse"], 5),
                "train_rank": round(tr_m["rank"], 5),
                "train_aux_l4_aes_nat": round(tr_m["aux_l4_aes_nat"], 4),
                "train_aux_l10_tech_def": round(tr_m["aux_l10_tech_def"], 4),
                "itc_diag": round(tr_m["itc_diag"], 4),
                "val_srcc": round(val_srcc, 4),
                "val_plcc": round(val_plcc, 4),
                "cos_aes_l4": val_m.get("cos_aes_l4", 0.0),
                "cos_nat_l4": val_m.get("cos_nat_l4", 0.0),
                "cos_tech_l10": val_m.get("cos_tech_l10", 0.0),
                "cos_def_l10": val_m.get("cos_def_l10", 0.0),
                "best_srcc": round(best_srcc, 4),
                "elapsed_min": round(elapsed / 60.0, 2),
                **cross_m,
            }
            history.append(row)
            with open(os.path.join(OUT_DIR, "training_history_split_layer.json"), "w") as f:
                json.dump(history, f, indent=2)
            print(
                f"Epoch {epoch+1}/{args.epochs}{imp} ({elapsed/60:.1f}m) | Val SRCC={val_srcc:.4f} (Best={best_srcc:.4f}) | "
                f"PLCC={val_plcc:.4f} | L4(Aes/Nat)={row['cos_aes_l4']:.3f}/{row['cos_nat_l4']:.3f} | "
                f"L10(Tech/Def)={row['cos_tech_l10']:.3f}/{row['cos_def_l10']:.3f}"
            )

    model.vit_cache.clear()
    torch.cuda.empty_cache()

    print("\nLoading Best Split-Layer Routed Q-Former checkpoint for Final Cross-Dataset Zero-Shot Evaluation...")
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
    model.eval()

    val_ds.skip_pil = False
    res_val = evaluate_zero_shot(model, val_loader, device, desc_tag="EvalMI-Val (1469)")
    eval_and_save_cross_table(res_val, tag_str=f"Final Best Checkpoint (Epoch {ckpt['epoch']})")


if __name__ == "__main__":
    main()
