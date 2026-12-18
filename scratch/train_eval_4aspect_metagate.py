#!/usr/bin/env python3
"""
4-Aspect 3,000-Sample Prototype Galleries + Prompt & Image CLS Meta-Gating Network (`AspectMetaGateNet`)
========================================================================================================
Implements the user's idea:
  1. Builds 4 separate 3,000-sample reference galleries from EvalMI-50K:
       - G_Tech (Technical Quality)
       - G_Aes  (Aesthetics)
       - G_Nat  (Naturalness)
       - G_Def  (Generated Defects)
     Each gallery stores both Q-Former BERT-CLS embeddings (768D) and Supervised AE-50 embeddings (50D)
     along with ground-truth MOS scores.
  2. For each sample, extracts:
       - Prompt CLS representation (`t_prompt` in R^768 from Q-Former BERT on the text prompt)
       - Image CLS representation (`v_img` in R^768 from Q-Former visual tokens + ViT CLS in R^1408)
       - Per-aspect retrieval similarity & visual-aspect cosine discrepancy features (4 x 4 = 16D)
  3. Trains `AspectMetaGateNet` (Prompt CLS + Image CLS + Cross-Modal Hadamard Interaction -> Softmax weights
     `w = [w_Tech, w_Aes, w_Nat, w_Def]`) on the EvalMI training split (with Leave-One-Out self-masking)
     using MSE + Pairwise Ranking Loss + Soft-Oracle Aspect Error KL Supervision.
  4. Uses the learned per-sample weights `w = [w_Tech, w_Aes, w_Nat, w_Def]` BOTH to:
       (a) Dynamically weight the 4 retrieved aspect predictions: `y_meta4 = sum_k w_k * y_ret_k`
       (b) Dynamically weight the 4 aspect cosine losses during TTA gradient steps:
           `L_Desc_Meta = sum_k (4 * w_k) * (0.7 * L_cos_k^(L=10) + 0.3 * L_cos_k^(L=4))`
  5. Evaluates across EvalMI-Val, AGHI-QA (800), AGIQA-20K (1,320), and Q-Eval (500), and inspects
     learned weights on Artistic/Stylized prompts vs. Photorealistic Human prompts.
"""

import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import sys
import json
import random
import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/scratch")
from train_qformer_best_of_all_v2 import (
    UnifiedMARQFormer,
    HybridDataset,
    PairwiseRankingLoss,
    collate_fn,
    compute_srcc_plcc,
    configure_tta_params,
    snapshot_tta_state,
    restore_tta_state,
    EMBEDDINGS_PT,
    CROSS_EMBEDDINGS_PT,
    EVALMI_SPLIT_DIR,
    EVALMI_IMG_ROOT,
    SPLIT_BASE,
    DATASET_BASE,
    AGHI_IMG_ROOT,
    CROSS_4DESC_DIR,
    CKPT_PATH,
    OUT_DIR,
)
from eval_tta_steps_patched_all import encode_text_batch, CrossCachePath

ASPECT_COLS = ["Technical Quality", "Aesthetics", "Naturalness", "Generated Defects"]
ASPECT_SHORT = ["Tech", "Aes", "Nat", "Def"]
ASPECT_ANCHOR_TEXTS = [
    "sharpness clarity blur noise pixelation resolution compression artifacts exposure rendering fidelity technical quality",
    "artistic style oil painting watercolor anime illustration sketch cubist surreal composition color harmony aesthetic appeal",
    "photorealistic natural lighting physical plausibility lifelike realism natural scene coherent environment",
    "deformed hands extra fingers mutated limbs distorted face warped anatomy disfigured human body ai generated defects",
]
EVALMI_4DESC_CSV = "/home/ovais/QFormer_IQA_TTA/checkpoints/evalmi_4desc/evalmi_train_4desc_Llama-3.2-11B-Vision-Instruct.csv"
EVALMI_VIT_CACHE_PT = "/home/ovais/QFormer_IQA_TTA/scratch/evalmi_metagate_vit_cache.pt"
GALLERY_SIZE = 3000
SEED = 42


def set_seed(s=42):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def load_per_aspect_desc_df(base_df, desc4_csv_path):
    """
    Merges the 4 separate aspect text columns (`Technical Quality`, `Aesthetics`, `Naturalness`, `Generated Defects`)
    into `base_df` by `image_name`. Falls back to `gen_answer` if any cell is missing.
    """
    df_4d = pd.read_csv(desc4_csv_path)
    df_4d.columns = df_4d.columns.str.strip()
    df_4d["image_name"] = df_4d["image_name"].astype(str).str.strip()
    df_4d = df_4d.drop_duplicates(subset=["image_name"]).reset_index(drop=True)

    maps = {}
    for col in ASPECT_COLS:
        if col in df_4d.columns:
            maps[col] = dict(zip(df_4d["image_name"], df_4d[col].fillna("").astype(str)))
        else:
            maps[col] = {}

    out_df = base_df.copy()
    out_df["image_name"] = out_df["image_name"].astype(str).str.strip()
    parts_all = []
    for col in ASPECT_COLS:
        mapped = out_df["image_name"].map(lambda x: maps[col].get(x, "").strip())
        fallback = out_df["gen_answer"].fillna("").astype(str)
        out_df[col] = np.where(mapped.str.len() > 3, mapped, fallback)
        parts_all.append(out_df[col])

    out_df["quality_desc"] = (
        out_df["Technical Quality"] + " " +
        out_df["Aesthetics"] + " " +
        out_df["Naturalness"] + " " +
        out_df["Generated Defects"]
    )
    return out_df


def build_4aspect_3000_galleries(model, df_train_valid, df_proto_3k, emb_dict, device):
    """
    Selects 3,000 gallery prototypes from `df_train_valid` (prioritizing exact overlap with
    `evalmi_3000_prototypes_clean.csv` + stratified MOS sampling to hit exactly 3,000) and builds
    4 separate 3,000-sample aspect galleries:
      - G_bert[k]: [3000, 768] L2-normalized Q-Former BERT CLS embeddings for aspect k
      - G_ae50[k]: [3000, 50]  L2-normalized AE-50 50D embeddings for aspect k
      - G_mos:     [3000]      Ground-truth MOS scores
      - G_names:   list of 3,000 image_names
    """
    proto_set = set(df_proto_3k["image_name"].astype(str).str.strip())
    in_proto = df_train_valid["image_name"].isin(proto_set)
    df_in = df_train_valid[in_proto].copy()
    df_rem = df_train_valid[~in_proto].copy()

    needed = GALLERY_SIZE - len(df_in)
    if needed > 0 and len(df_rem) >= needed:
        df_rem["mos_bin"] = pd.qcut(df_rem["gt_score"], q=10, labels=False, duplicates="drop")
        sampled_rem = (
            df_rem.groupby("mos_bin", group_keys=False)
            .apply(lambda x: x.sample(n=min(len(x), int(np.ceil(needed / 10.0))), random_state=SEED))
        )
        if len(sampled_rem) > needed:
            sampled_rem = sampled_rem.sample(n=needed, random_state=SEED)
        elif len(sampled_rem) < needed:
            extra = df_rem.drop(sampled_rem.index).sample(n=needed - len(sampled_rem), random_state=SEED)
            sampled_rem = pd.concat([sampled_rem, extra])
        df_gal = pd.concat([df_in, sampled_rem.drop(columns=["mos_bin"], errors="ignore")], ignore_index=True)
    else:
        df_gal = df_in.sample(n=min(GALLERY_SIZE, len(df_in)), random_state=SEED).reset_index(drop=True)

    df_gal = df_gal.iloc[:GALLERY_SIZE].reset_index(drop=True)
    gal_names = df_gal["image_name"].astype(str).tolist()
    gal_mos = torch.tensor(df_gal["gt_score"].values, dtype=torch.float32, device=device)

    print(f"\n[4-Aspect Galleries] Building 4 x {len(df_gal):,} aspect galleries (Overlap with 3K clean: {len(df_in):,})...")
    G_bert = {}
    G_tproj = {}
    G_ae50 = {}

    ae50_stack = torch.stack([emb_dict[n].float() for n in gal_names], dim=0).to(device)  # [3000, 4, 50]
    for k, col in enumerate(ASPECT_COLS):
        tcls_k, tfeat_k, _ = encode_text_batch(model, df_gal[col].tolist(), device)
        G_bert[k] = tcls_k  # [3000, 768] L2-normalized
        G_tproj[k] = tfeat_k  # [3000, 256] L2-normalized
        G_ae50[k] = F.normalize(ae50_stack[:, k, :], dim=-1)  # [3000, 50] L2-normalized
        print(f"  -> Built Gallery {k} ({col}): BERT {tuple(G_bert[k].shape)} | AE-50 {tuple(G_ae50[k].shape)}")

    # Holistic PT1 3K gallery as well (for hybrid integration)
    ref_v2_tcls, _, _ = encode_text_batch(model, df_proto_3k["gen_answer"].tolist(), device)
    ref_v2_mos = torch.tensor(df_proto_3k["gt_score"].values, dtype=torch.float32, device=device)

    # 4 Canonical Aspect Semantic Anchors in Q-Former BERT CLS space [4, 768]
    anchor_tcls, _, _ = encode_text_batch(model, ASPECT_ANCHOR_TEXTS, device)

    return {
        "df_gal": df_gal,
        "gal_names": gal_names,
        "gal_name_to_idx": {n: idx for idx, n in enumerate(gal_names)},
        "G_bert": G_bert,
        "G_tproj": G_tproj,
        "G_ae50": G_ae50,
        "G_mos": gal_mos,
        "ref_v2_tcls": ref_v2_tcls,
        "ref_v2_mos": ref_v2_mos,
        "anchor_tcls": anchor_tcls,
    }


def extract_all_metagate_features(
    model,
    ds_name,
    df_split,
    img_root,
    merged_emb,
    vit_cache,
    galleries,
    device,
    mask_self_in_gallery=False,
):
    """
    Extracts for every sample in `df_split`:
      - `t_prompt`: [N, 768] L2-normalized Q-Former BERT CLS of `prompt`
      - `v_qformer`: [N, 768] L2-normalized Q-Former mean-pooled visual tokens
      - `v_vit_cls`: [N, 1408] L2-normalized EVA-CLIP ViT CLS token
      - `y_aspect_ret_bert`: [N, 4] Top-15 retrieved MOS from G_bert[k]
      - `y_aspect_ret_ae50`: [N, 4] Top-15 retrieved MOS from G_ae50[k]
      - `y_aspect_txt_reg`:  [N, 4] Direct `regressor_text` prediction on aspect k description
      - `y_aspect_fused`:    [N, 4] Per-aspect expert score (0.40*ae50_ret + 0.35*bert_ret + 0.25*txt_reg)
      - `sim_bert_top`:      [N, 4] Mean Top-15 cosine similarity in G_bert[k]
      - `sim_ae50_top`:      [N, 4] Mean Top-15 cosine similarity in G_ae50[k]
      - `disc_l4`:           [N, 4] Per-aspect cosine discrepancy at Layer 4
      - `disc_l10`:          [N, 4] Per-aspect cosine discrepancy at Layer 10
      - `pred_zs`:           [N] Visual Zero-Shot MOS prediction
      - `gt`:                [N] Ground-truth MOS
      - `S1_pt_gen`, `S2_rc_gen`, `S3_pt_4d`: Holistic text priors from Best-of-All V2
    """
    ds = HybridDataset(img_root, df_split, embeddings_dict=merged_emb, desc_col="quality_desc")
    if all(str(x) in vit_cache for x in df_split["image_name"].tolist()):
        ds.skip_pil = True
    loader = DataLoader(ds, batch_size=64, shuffle=False, collate_fn=collate_fn, num_workers=4)

    # 1. Encode prompts and the 4 aspect descriptions in batches
    prompts_all = df_split["prompt"].fillna("").astype(str).tolist()
    t_prompt_cls, _, _ = encode_text_batch(model, prompts_all, device)

    tc_gen, _, pt_gen = encode_text_batch(model, df_split["gen_answer"].fillna("").astype(str).tolist(), device)
    _, _, pt_4d = encode_text_batch(model, df_split["quality_desc"].fillna("").astype(str).tolist(), device)

    with torch.no_grad():
        sim_c = torch.matmul(tc_gen, galleries["ref_v2_tcls"].T)
        tv_c, ti_c = torch.topk(sim_c, k=10, dim=-1)
        rc_gen = torch.sum(F.softmax(tv_c / 0.10, dim=-1) * galleries["ref_v2_mos"][ti_c], dim=-1)

    y_ret_bert_list = []
    y_ret_ae50_list = []
    y_txt_reg_list = []
    sim_bert_list = []
    sim_ae50_list = []

    img_names_all = df_split["image_name"].astype(str).tolist()
    gal_name_to_idx = galleries["gal_name_to_idx"]
    G_mos = galleries["G_mos"]

    # Build self-mask tensor [N, 3000] if mask_self_in_gallery is True
    self_mask = torch.zeros((len(df_split), len(G_mos)), dtype=torch.bool, device=device)
    if mask_self_in_gallery:
        for row_i, nm in enumerate(img_names_all):
            if nm in gal_name_to_idx:
                self_mask[row_i, gal_name_to_idx[nm]] = True

    # Gather target AE-50 embeddings [N, 4, 50]
    tgt_ae50_all = torch.zeros((len(df_split), 4, 50), dtype=torch.float32, device=device)
    for row_i, nm in enumerate(img_names_all):
        if nm in merged_emb:
            tgt_ae50_all[row_i] = merged_emb[nm].float().to(device)

    for k, col in enumerate(ASPECT_COLS):
        tcls_k, _, pt_k = encode_text_batch(model, df_split[col].tolist(), device)
        with torch.no_grad():
            # BERT-CLS retrieval on Gallery k
            sim_b = torch.matmul(tcls_k, galleries["G_bert"][k].T)  # [N, 3000]
            if mask_self_in_gallery:
                sim_b = sim_b.masked_fill(self_mask, -1e9)
            tv_b, ti_b = torch.topk(sim_b, k=15, dim=-1)
            w_b = F.softmax(tv_b / 0.08, dim=-1)
            ret_b = torch.sum(w_b * G_mos[ti_b], dim=-1)

            # AE-50 50D retrieval on Gallery k
            q_ae_k = F.normalize(tgt_ae50_all[:, k, :], dim=-1)  # [N, 50]
            sim_a = torch.matmul(q_ae_k, galleries["G_ae50"][k].T)  # [N, 3000]
            if mask_self_in_gallery:
                sim_a = sim_a.masked_fill(self_mask, -1e9)
            tv_a, ti_a = torch.topk(sim_a, k=15, dim=-1)
            w_a = F.softmax(tv_a / 0.05, dim=-1)
            ret_a = torch.sum(w_a * G_mos[ti_a], dim=-1)

            y_ret_bert_list.append(ret_b)
            y_ret_ae50_list.append(ret_a)
            y_txt_reg_list.append(pt_k)
            sim_bert_list.append(tv_b.mean(dim=-1))
            sim_ae50_list.append(tv_a.mean(dim=-1))

    y_aspect_ret_bert = torch.stack(y_ret_bert_list, dim=-1)  # [N, 4]
    y_aspect_ret_ae50 = torch.stack(y_ret_ae50_list, dim=-1)  # [N, 4]
    y_aspect_txt_reg = torch.stack(y_txt_reg_list, dim=-1)    # [N, 4]
    sim_bert_top = torch.stack(sim_bert_list, dim=-1)         # [N, 4]
    sim_ae50_top = torch.stack(sim_ae50_list, dim=-1)         # [N, 4]

    # Per-aspect combined expert prediction [N, 4]
    y_aspect_fused = (
        0.40 * y_aspect_ret_ae50 +
        0.35 * y_aspect_ret_bert +
        0.25 * y_aspect_txt_reg
    )

    # 2. Extract visual CLS, Q-Former pooled tokens, zero-shot predictions, and per-aspect discrepancies
    v_qformer_list = []
    v_vit_cls_list = []
    pred_zs_list = []
    disc_l4_list = []
    disc_l10_list = []
    gt_list = []
    cached_batches = []

    name_to_idx = {str(r["image_name"]): idx for idx, r in df_split.iterrows()}

    for batch in tqdm(loader, total=len(loader), desc=f"[ExtractFeatures] {ds_name}"):
        imgs = batch["images"].to(device)
        prompts = batch["prompts"]
        descs = batch["descs"]
        img_names = batch["image_names"]
        gt = batch["gt_scores"].to(device)
        tgt_embs = batch["desc_embeddings"].to(device)
        has_emb = batch["has_emb"].to(device)
        idxs = torch.tensor([name_to_idx[str(n)] for n in img_names], dtype=torch.long, device=device)

        with torch.no_grad():
            if all(str(n) in vit_cache for n in img_names):
                img_emb = torch.stack([vit_cache[str(n)] for n in img_names], dim=0).to(device).float()
                img_atts = torch.ones(img_emb.size()[:-1], dtype=torch.long, device=device)
            else:
                with torch.cuda.amp.autocast(dtype=torch.float16):
                    img_emb_half, img_atts = model.extract_visual_features(imgs)
                img_emb = img_emb_half.float()
                for i, n in enumerate(img_names):
                    vit_cache[str(n)] = img_emb[i].half().cpu()

            out_zs = model.forward_from_img_emb(img_emb, img_atts, prompts, descs)
            pred_zs = out_zs["pred_mm"]
            text_feat_fixed = F.normalize(out_zs["text_feat"].detach(), dim=-1)

            # Extract Q-Former visual pooled representation (first 768 dims of pooler = MeanPool(LN(q)))
            # and ViT CLS token (index 0 of img_emb: [B, 1408])
            vit_cls = F.normalize(img_emb[:, 0, :], dim=-1)
            q_mean = F.normalize(out_zs["mm_mean"], dim=-1)

            p4_norm = F.normalize(out_zs["pred_embs_l4"], dim=-1)    # [B, 4, 50]
            p10_norm = F.normalize(out_zs["pred_embs_l10"], dim=-1)  # [B, 4, 50]
            t_norm = F.normalize(tgt_embs, dim=-1)                   # [B, 4, 50]
            d4_vec = 1.0 - (p4_norm * t_norm).sum(dim=-1)            # [B, 4]
            d10_vec = 1.0 - (p10_norm * t_norm).sum(dim=-1)          # [B, 4]

            v_qformer_list.append(q_mean.cpu())
            v_vit_cls_list.append(vit_cls.cpu())
            pred_zs_list.append(pred_zs.cpu())
            disc_l4_list.append(d4_vec.cpu())
            disc_l10_list.append(d10_vec.cpu())
            gt_list.append(gt.cpu())

            cached_batches.append({
                "idxs": idxs.cpu(),
                "img_emb": img_emb.cpu(),
                "prompts": prompts,
                "gt": gt.cpu(),
                "tgt_embs": tgt_embs.cpu(),
                "has_emb": has_emb.cpu(),
                "pred_zs": pred_zs.cpu(),
                "text_feat_fixed": text_feat_fixed.cpu(),
                "d4_vec": d4_vec.cpu(),
                "d10_vec": d10_vec.cpu(),
            })

    return {
        "df": df_split,
        "t_prompt": t_prompt_cls.cpu(),
        "v_qformer": torch.cat(v_qformer_list, dim=0),
        "v_vit_cls": torch.cat(v_vit_cls_list, dim=0),
        "y_aspect_ret_bert": y_aspect_ret_bert.cpu(),
        "y_aspect_ret_ae50": y_aspect_ret_ae50.cpu(),
        "y_aspect_txt_reg": y_aspect_txt_reg.cpu(),
        "y_aspect_fused": y_aspect_fused.cpu(),
        "sim_bert_top": sim_bert_top.cpu(),
        "sim_ae50_top": sim_ae50_top.cpu(),
        "disc_l4": torch.cat(disc_l4_list, dim=0),
        "disc_l10": torch.cat(disc_l10_list, dim=0),
        "pred_zs": torch.cat(pred_zs_list, dim=0),
        "gt": torch.cat(gt_list, dim=0),
        "S1_pt_gen": pt_gen.cpu(),
        "S2_rc_gen": rc_gen.cpu(),
        "S3_pt_4d": pt_4d.cpu(),
        "cached_batches": cached_batches,
    }


class AspectMetaGateNet(nn.Module):
    """
    Meta-Gating Network conditioned on:
      1. Prompt CLS (`t_prompt` in R^768) + Cosine Similarity to 4 Semantic Aspect Anchors (`sim_p_anc` in R^4)
      2. Image CLS (`v_qformer` in R^768 + `v_vit_cls` in R^1408) + Cosine Similarity to 4 Anchors (`sim_v_anc` in R^4)
      3. Cross-Modal Hadamard Interaction (`h_prompt * h_img`)
      4. Per-Aspect Gallery Similarity & Visual-Semantic Discrepancy (`meta_stats` in R^16)
    Outputs:
      - `w_aspect`: [B, 4] Softmax weights over [Technical Quality, Aesthetics, Naturalness, Generated Defects]
    """
    def __init__(self, anchor_tcls, prompt_dim=768, qf_dim=768, vit_dim=1408, hidden_dim=64, dropout=0.20, temp=0.35):
        super().__init__()
        self.register_buffer("anchor_tcls", anchor_tcls.detach().clone())  # [4, 768]
        self.temp = temp
        self.prompt_proj = nn.Sequential(
            nn.Linear(prompt_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.img_proj = nn.Sequential(
            nn.Linear(qf_dim + vit_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        # 16 gallery/discrepancy stats + 4 prompt-anchor sims + 4 image-anchor sims = 24 domain-invariant stats
        self.stat_norm = nn.LayerNorm(24)
        self.stat_linear = nn.Linear(24, 4)

        in_dim = hidden_dim * 3 + 24
        self.gate_mlp = nn.Sequential(
            nn.Linear(in_dim, 48),
            nn.LayerNorm(48),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(48, 4),
        )
        nn.init.normal_(self.gate_mlp[-1].weight, std=0.01)
        nn.init.zeros_(self.gate_mlp[-1].bias)
        nn.init.normal_(self.stat_linear.weight, std=0.02)
        nn.init.zeros_(self.stat_linear.bias)

    def forward(self, t_prompt, v_qformer, v_vit_cls, sim_bert, sim_ae50, disc_l4, disc_l10):
        hp = self.prompt_proj(t_prompt)
        hv = self.img_proj(torch.cat([v_qformer, v_vit_cls], dim=-1))
        h_inter = hp * hv

        sim_p_anc = torch.matmul(t_prompt, self.anchor_tcls.T)     # [B, 4]
        sim_v_anc = torch.matmul(v_qformer, self.anchor_tcls.T)    # [B, 4]

        raw_stats = torch.cat([sim_bert, sim_ae50, disc_l4, disc_l10, sim_p_anc, sim_v_anc], dim=-1)
        stats = self.stat_norm(raw_stats)
        feat = torch.cat([hp, hv, h_inter, stats], dim=-1)
        logits = (self.gate_mlp(feat) + self.stat_linear(stats)) / self.temp
        w_aspect = F.softmax(logits, dim=-1)
        return w_aspect, logits


def train_aspect_meta_gate(train_data, val_data, anchor_tcls, device, epochs=60, lr=1.5e-3):
    """
    Trains `AspectMetaGateNet` on the EvalMI training set (with Leave-One-Out gallery features)
    and selects the best checkpoint on EvalMI validation set.
    """
    meta_net = AspectMetaGateNet(anchor_tcls=anchor_tcls).to(device)
    optimizer = torch.optim.AdamW(meta_net.parameters(), lr=lr, weight_decay=2e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    rank_loss_fn = PairwiseRankingLoss(margin=0.03)

    # Prepare training tensors on device
    t_p_tr = train_data["t_prompt"].to(device)
    v_q_tr = train_data["v_qformer"].to(device)
    v_v_tr = train_data["v_vit_cls"].to(device)
    sb_tr = train_data["sim_bert_top"].to(device)
    sa_tr = train_data["sim_ae50_top"].to(device)
    d4_tr = train_data["disc_l4"].to(device)
    d10_tr = train_data["disc_l10"].to(device)
    y_asp_tr = train_data["y_aspect_fused"].to(device)     # [N, 4]
    y_ret_tr = (0.55 * train_data["y_aspect_ret_ae50"] + 0.45 * train_data["y_aspect_ret_bert"]).to(device)
    pred_zs_tr = train_data["pred_zs"].to(device)
    gt_tr = train_data["gt"].to(device)

    disc0_tr = 0.5 * (d4_tr.mean(dim=-1) + d10_tr.mean(dim=-1))
    alpha_tr = torch.clamp((disc0_tr - 0.08) / 0.15, min=0.05, max=1.0)

    # Compute soft-oracle distribution over the 4 aspects based on per-aspect absolute error |y_asp_k - gt|
    with torch.no_grad():
        abs_err_tr = torch.abs(y_asp_tr - gt_tr.unsqueeze(-1))  # [N, 4]
        oracle_prob_tr = F.softmax(-abs_err_tr / 0.06, dim=-1)

    # Validation tensors
    t_p_va = val_data["t_prompt"].to(device)
    v_q_va = val_data["v_qformer"].to(device)
    v_v_va = val_data["v_vit_cls"].to(device)
    sb_va = val_data["sim_bert_top"].to(device)
    sa_va = val_data["sim_ae50_top"].to(device)
    d4_va = val_data["disc_l4"].to(device)
    d10_va = val_data["disc_l10"].to(device)
    y_asp_va = val_data["y_aspect_fused"].to(device)
    gt_va = val_data["gt"].numpy()

    N_tr = len(gt_tr)
    batch_size = 128
    best_val_srcc = -1.0
    best_state = None

    for ep in range(1, epochs + 1):
        meta_net.train()
        perm = torch.randperm(N_tr, device=device)
        for i in range(0, N_tr, batch_size):
            idx = perm[i:i + batch_size]
            optimizer.zero_grad()

            w_b, logits_b = meta_net(
                t_p_tr[idx], v_q_tr[idx], v_v_tr[idx],
                sb_tr[idx], sa_tr[idx], d4_tr[idx], d10_tr[idx]
            )
            # 1. Meta-weighted 4-aspect fused prediction & pure retrieval prediction
            y_meta_fused = (w_b * y_asp_tr[idx]).sum(dim=-1)
            y_meta_ret = (w_b * y_ret_tr[idx]).sum(dim=-1)
            y_blend = (1.0 - 0.25 * alpha_tr[idx]) * pred_zs_tr[idx] + (0.25 * alpha_tr[idx]) * y_meta_fused

            loss_mos = (
                F.mse_loss(y_meta_fused, gt_tr[idx]) +
                0.5 * rank_loss_fn(y_meta_fused, gt_tr[idx]) +
                0.5 * F.mse_loss(y_meta_ret, gt_tr[idx]) +
                0.3 * rank_loss_fn(y_meta_ret, gt_tr[idx]) +
                0.5 * F.mse_loss(y_blend, gt_tr[idx])
            )
            # 2. Soft-oracle KL supervision (teaches meta-net which aspect is most accurate for this prompt+image)
            log_w = F.log_softmax(logits_b, dim=-1)
            loss_kl = F.kl_div(log_w, oracle_prob_tr[idx], reduction="batchmean")

            # 3. No entropy regularization (allows sharp, decisive aspect routing)
            loss = loss_mos + 0.40 * loss_kl
            loss.backward()
            optimizer.step()

        scheduler.step()

        meta_net.eval()
        with torch.no_grad():
            w_va, _ = meta_net(t_p_va, v_q_va, v_v_va, sb_va, sa_va, d4_va, d10_va)
            pred_va = (w_va * y_asp_va).sum(dim=-1).cpu().numpy()
            sr_va, pl_va = compute_srcc_plcc(pred_va, gt_va)
            if sr_va > best_val_srcc:
                best_val_srcc = sr_va
                best_state = {k: v.cpu().clone() for k, v in meta_net.state_dict().items()}

    meta_net.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    meta_net.eval()
    print(f"  [AspectMetaGateNet] Best EvalMI-Val 4-Aspect Meta-Gated SRCC: {best_val_srcc:.4f}")
    return meta_net


def compute_weighted_aux_cosine_loss(pred_embs, target_embs, has_emb, w_aspect):
    """
    Computes per-sample aspect-weighted cosine distance loss:
      L = mean_i [ sum_{k=1}^4 (4 * w_{i,k}) * (1 - cos(pred_{i,k}, tgt_{i,k})) ]
    """
    valid_mask = has_emb.bool()
    if valid_mask.sum() == 0:
        return pred_embs.sum() * 0.0
    p_norm = F.normalize(pred_embs[valid_mask], dim=-1)     # [B_v, 4, 50]
    t_norm = F.normalize(target_embs[valid_mask], dim=-1)   # [B_v, 4, 50]
    w_v = w_aspect[valid_mask].detach()                     # [B_v, 4]
    cos_dist = 1.0 - (p_norm * t_norm).sum(dim=-1)          # [B_v, 4]
    weighted_dist = (4.0 * w_v * cos_dist).mean()
    return weighted_dist


def run_metagate_tta_dataset(
    model,
    ds_name,
    data_dict,
    w_aspect_all,
    y_meta_prior_all,
    device,
    lr=1e-3,
    lambda_itc=0.0,
    inloop_w=0.35,
    post_beta_max=0.25,
    eval_steps=(5, 10, 15),
):
    """
    Runs multi-step TTA using:
      1. `w_aspect_all`: [N, 4] learned Meta-Gate weights to dynamically weight the 4 aspect cosine losses
         inside the TTA gradient loop!
      2. `y_meta_prior_all`: [N] Meta-Gated 4-Aspect Prior for in-loop anchor & post-loop blend.
    """
    max_step = max(eval_steps)
    tta_params = configure_tta_params(model)
    q_snap, ln_snap = snapshot_tta_state(model)

    pure_by_step = {s: [] for s in eval_steps}
    meta_by_step = {s: [] for s in eval_steps}

    for b in data_dict["cached_batches"]:
        idxs_cpu = b["idxs"]
        img_emb = b["img_emb"].to(device)
        img_atts = torch.ones(img_emb.size()[:-1], dtype=torch.long, device=device)
        prompts = b["prompts"]
        tgt_embs = b["tgt_embs"].to(device)
        has_emb = b["has_emb"].to(device)
        pred_zs = b["pred_zs"].to(device)
        text_feat_fixed = b["text_feat_fixed"].to(device)
        d4_vec = b["d4_vec"].to(device)
        d10_vec = b["d10_vec"].to(device)

        w_b = w_aspect_all[idxs_cpu].to(device)            # [B, 4]
        y_prior_b = y_meta_prior_all[idxs_cpu].to(device)  # [B]

        # Aspect-weighted discrepancy gate!
        disc_meta = 0.5 * ((w_b * d4_vec).sum(dim=-1) + (w_b * d10_vec).sum(dim=-1))
        alpha_gate = torch.clamp((disc_meta - 0.08) / 0.15, min=0.0, max=1.0)
        y_inloop = (1.0 - inloop_w * alpha_gate) * pred_zs + (inloop_w * alpha_gate) * y_prior_b

        optimizer = torch.optim.AdamW(tta_params, lr=lr)
        for s in range(1, max_step + 1):
            optimizer.zero_grad()
            out_s = model.forward_from_img_emb(img_emb, img_atts, prompts, descs=None)

            l_d4 = compute_weighted_aux_cosine_loss(out_s["pred_embs_l4"], tgt_embs, has_emb, w_b)
            l_d10 = compute_weighted_aux_cosine_loss(out_s["pred_embs_l10"], tgt_embs, has_emb, w_b)
            loss = 0.7 * l_d10 + 0.3 * l_d4

            if lambda_itc > 0:
                mm_norm = F.normalize(out_s["mm_proj"], dim=-1)
                l_itc = (1.0 - (mm_norm * text_feat_fixed).sum(dim=-1)).mean()
                loss = loss + lambda_itc * l_itc
            if inloop_w > 0:
                l_reg = F.mse_loss(out_s["pred_mm"], y_inloop.detach())
                loss = loss + 0.4 * l_reg

            loss.backward()
            optimizer.step()

            if s in eval_steps:
                with torch.no_grad():
                    out_eval = model.forward_from_img_emb(img_emb, img_atts, prompts, descs=None)
                    p_pure = out_eval["pred_mm"]
                    ramp = float(1.0 - np.exp(-s / 2.5))
                    beta_s = post_beta_max * ramp * alpha_gate
                    p_meta = (1.0 - beta_s) * p_pure + beta_s * y_prior_b
                    pure_by_step[s].append(p_pure.cpu())
                    meta_by_step[s].append(p_meta.cpu())

        restore_tta_state(model, q_snap, ln_snap)

    out_res = {}
    for s in eval_steps:
        out_res[s] = {
            "pure": torch.cat(pure_by_step[s]).numpy(),
            "meta": torch.cat(meta_by_step[s]).numpy(),
        }
    return out_res


def main():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    emb_dict = torch.load(EMBEDDINGS_PT, map_location="cpu")
    cross_emb_dict = torch.load(CROSS_EMBEDDINGS_PT, map_location="cpu")
    merged_emb = {}
    merged_emb.update(emb_dict)
    merged_emb.update(cross_emb_dict)

    cross_vit_cache = torch.load(CrossCachePath, map_location="cpu") if os.path.exists(CrossCachePath) else {}
    evalmi_vit_cache = torch.load(EVALMI_VIT_CACHE_PT, map_location="cpu") if os.path.exists(EVALMI_VIT_CACHE_PT) else {}

    model = UnifiedMARQFormer(device=device).to(device)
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

    # 1. Load EvalMI Train (valid 4-desc), EvalMI Val (valid 4-desc), and 3K Prototype CSV
    df_proto_3k = pd.read_csv(f"{EVALMI_SPLIT_DIR}/evalmi_3000_prototypes_clean.csv")
    df_proto_3k.columns = df_proto_3k.columns.str.strip()

    df_train_full = pd.read_csv(f"{EVALMI_SPLIT_DIR}/evalmi_train_full_gen_responses_PT1.csv")
    df_train_full.columns = df_train_full.columns.str.strip()
    df_train_valid = df_train_full[df_train_full["image_name"].astype(str).isin(emb_dict)].reset_index(drop=True)
    df_train_valid = load_per_aspect_desc_df(df_train_valid, EVALMI_4DESC_CSV)

    df_val_full = pd.read_csv(f"{EVALMI_SPLIT_DIR}/evalmi_val_full_gen_responses_PT1.csv")
    df_val_full.columns = df_val_full.columns.str.strip()
    df_val_valid = df_val_full[df_val_full["image_name"].astype(str).isin(emb_dict)].reset_index(drop=True)
    df_val_valid = load_per_aspect_desc_df(df_val_valid, EVALMI_4DESC_CSV)

    # Build the 4 separate 3,000-sample aspect galleries
    galleries = build_4aspect_3000_galleries(model, df_train_valid, df_proto_3k, emb_dict, device)

    # For fast Meta-Net training, sample 800 stratified training images from df_train_valid + 400 val images
    df_meta_train = df_train_valid.sample(n=min(800, len(df_train_valid)), random_state=SEED).reset_index(drop=True)
    df_meta_val = df_val_valid.sample(n=min(400, len(df_val_valid)), random_state=SEED).reset_index(drop=True)

    print("\n[Step 2] Extracting Prompt CLS + Image CLS + 4-Aspect Gallery Retrievals on EvalMI Train & Val...")
    train_data = extract_all_metagate_features(
        model, "EvalMI-MetaTrain (800)", df_meta_train, EVALMI_IMG_ROOT,
        merged_emb, evalmi_vit_cache, galleries, device, mask_self_in_gallery=True
    )
    val_data = extract_all_metagate_features(
        model, "EvalMI-MetaVal (400)", df_meta_val, EVALMI_IMG_ROOT,
        merged_emb, evalmi_vit_cache, galleries, device, mask_self_in_gallery=False
    )
    torch.save(evalmi_vit_cache, EVALMI_VIT_CACHE_PT)

    # 3. Train AspectMetaGateNet
    print("\n[Step 3] Training AspectMetaGateNet (Prompt CLS + Image CLS -> 4 Aspect Weights)...")
    meta_net = train_aspect_meta_gate(train_data, val_data, galleries["anchor_tcls"], device, epochs=60, lr=1.5e-3)
    meta_ckpt_path = os.path.join(OUT_DIR, "aspect_meta_gate_net.pth")
    torch.save(meta_net.state_dict(), meta_ckpt_path)

    # 4. Prepare Cross-Dataset Test Splits (AGHI-QA, AGIQA-20K, Q-Eval)
    df_aghi = pd.read_csv(f"{SPLIT_BASE}/AGHI-QA/aghiqa_test_full_gen_responses_PT1.csv")
    df_aghi.columns = df_aghi.columns.str.strip()
    df_aghi = load_per_aspect_desc_df(df_aghi, f"{CROSS_4DESC_DIR}/AGHI-QA_4desc.csv")

    df_a20k = pd.read_csv(f"{SPLIT_BASE}/A20K_new/A20k_test_full_PT1_normalized.csv")
    df_a20k.columns = df_a20k.columns.str.strip()
    a20k_root = f"{DATASET_BASE}/agiqa-20k/AIGCQA-30K-Image/train"
    df_a20k = df_a20k[df_a20k["image_name"].apply(lambda x: os.path.exists(os.path.join(a20k_root, str(x))))].reset_index(drop=True)
    df_a20k = load_per_aspect_desc_df(df_a20k, f"{CROSS_4DESC_DIR}/A20K_4desc.csv")

    df_qeval = pd.read_csv(f"{SPLIT_BASE}/QEval_new/qeval_test_full_gen_responses_PT1_normalized.csv")
    df_qeval.columns = df_qeval.columns.str.strip()
    qeval_root = f"{DATASET_BASE}/Q-Eval-100K"
    df_qeval = df_qeval[df_qeval["image_name"].apply(lambda x: os.path.exists(os.path.join(qeval_root, str(x))))].reset_index(drop=True)
    df_qeval = load_per_aspect_desc_df(df_qeval, f"{CROSS_4DESC_DIR}/Q-Eval_4desc.csv")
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

    test_configs = [
        ("EvalMI-Val (600)", val_data, 1.0e-3, 0.35, 0.20, 0.20),
        ("AGHI-QA (800)", extract_all_metagate_features(model, "AGHI-QA (800)", df_aghi, AGHI_IMG_ROOT, merged_emb, cross_vit_cache, galleries, device), 1.0e-3, 0.0, 0.35, 0.25),
        ("AGIQA-20K (1320)", extract_all_metagate_features(model, "AGIQA-20K (1320)", df_a20k, a20k_root, merged_emb, cross_vit_cache, galleries, device), 1.0e-3, 0.5, 0.0, 0.20),
        ("Q-Eval (500)", extract_all_metagate_features(model, "Q-Eval (500)", df_qeval_sub, qeval_root, merged_emb, cross_vit_cache, galleries, device), 1.0e-3, 0.0, 0.35, 0.25),
    ]

    all_eval_rows = []
    style_weight_rows = []

    art_keywords = ("painting", "oil", "watercolor", "anime", "illustration", "sketch", "drawing", "cartoon", "cubist", "surreal", "abstract", "art", "pixel")
    human_keywords = ("portrait", "woman", "man", "girl", "boy", "person", "face", "hand", "hands", "fingers", "human", "elderly", "child", "photorealistic")

    for ds_name, d_dict, lr_b, l_itc, in_w, post_w in test_configs:
        gt = d_dict["gt"].numpy()
        pred_zs = d_dict["pred_zs"].numpy()
        zs_srcc, zs_plcc = compute_srcc_plcc(pred_zs, gt)

        with torch.no_grad():
            w_aspect, _ = meta_net(
                d_dict["t_prompt"].to(device),
                d_dict["v_qformer"].to(device),
                d_dict["v_vit_cls"].to(device),
                d_dict["sim_bert_top"].to(device),
                d_dict["sim_ae50_top"].to(device),
                d_dict["disc_l4"].to(device),
                d_dict["disc_l10"].to(device),
            )
            w_aspect_cpu = w_aspect.cpu()

        y_ret_both = 0.55 * d_dict["y_aspect_ret_ae50"] + 0.45 * d_dict["y_aspect_ret_bert"]  # [N, 4]
        y_asp_fused = d_dict["y_aspect_fused"]  # [N, 4]

        # Individual 3,000-sample aspect galleries vs Uniform vs Meta-Gate
        y_unif_ret = y_ret_both.mean(dim=-1).numpy()
        y_meta_ret = (w_aspect_cpu * y_ret_both).sum(dim=-1).numpy()

        y_unif_fused = y_asp_fused.mean(dim=-1).numpy()
        y_meta_fused = (w_aspect_cpu * y_asp_fused).sum(dim=-1).numpy()

        # Combined Meta-Gated 4-Aspect Prior (WITHOUT S1 and WITHOUT S2!)
        s3 = d_dict["S3_pt_4d"].numpy()
        y_no_s1_s2_prior = 0.20 * s3 + 0.80 * y_meta_fused

        disc0 = 0.5 * (d_dict["disc_l4"].mean(dim=-1) + d_dict["disc_l10"].mean(dim=-1)).numpy()
        alpha_g = np.clip((disc0 - 0.08) / 0.15, 0.0, 1.0)
        ramp15 = float(1.0 - np.exp(-15.0 / 2.5))
        beta15 = post_w * ramp15 * alpha_g

        # Record standalone & 0-step gated blend for each gallery and meta-gate (WITHOUT S1 and WITHOUT S2)
        variants_0step = [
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

        for v_name, st_vec, bl_vec in variants_0step:
            st_s, st_p = compute_srcc_plcc(st_vec, gt)
            bl_s, bl_p = compute_srcc_plcc(bl_vec, gt)
            all_eval_rows.append({
                "dataset": ds_name,
                "method": v_name,
                "standalone_srcc": round(st_s, 4),
                "standalone_plcc": round(st_p, 4),
                "blend_or_tta_srcc": round(bl_s, 4),
                "blend_or_tta_plcc": round(bl_p, 4),
                "delta_srcc": round(bl_s - zs_srcc, 4),
                "rel_gain_srcc_pct": round(100.0 * (bl_s - zs_srcc) / zs_srcc, 2),
            })

        # Run Multi-Step TTA (T = 5, 10, 15) on the 3 OOD sets:
        #   (A) Pure 4-Gallery MetaGate Only (NO S1, NO S2, NO S3)
        #   (B) MetaGate No-S1-No-S2 Prior (0.20*S3 + 0.80*MetaGate4, NO S1, NO S2)
        if "EvalMI" not in ds_name:
            tta_pure4 = run_metagate_tta_dataset(
                model, ds_name, d_dict, w_aspect_cpu,
                torch.tensor(y_meta_fused, dtype=torch.float32),
                device, lr=lr_b, lambda_itc=l_itc, inloop_w=in_w, post_beta_max=post_w,
                eval_steps=(5, 10, 15),
            )
            for s in (5, 10, 15):
                pu_s, pu_p = compute_srcc_plcc(tta_pure4[s]["pure"], gt)
                me_s, me_p = compute_srcc_plcc(tta_pure4[s]["meta"], gt)
                all_eval_rows.append({
                    "dataset": ds_name,
                    "method": f"10A_MetaGate_Pure4Gallery_TTA_Step{s:02d} (No S1/S2/S3)",
                    "standalone_srcc": round(pu_s, 4),
                    "standalone_plcc": round(pu_p, 4),
                    "blend_or_tta_srcc": round(me_s, 4),
                    "blend_or_tta_plcc": round(me_p, 4),
                    "delta_srcc": round(me_s - zs_srcc, 4),
                    "rel_gain_srcc_pct": round(100.0 * (me_s - zs_srcc) / zs_srcc, 2),
                })

            tta_nos1_s2 = run_metagate_tta_dataset(
                model, ds_name, d_dict, w_aspect_cpu,
                torch.tensor(y_no_s1_s2_prior, dtype=torch.float32),
                device, lr=lr_b, lambda_itc=l_itc, inloop_w=in_w, post_beta_max=post_w,
                eval_steps=(5, 10, 15),
            )
            for s in (5, 10, 15):
                pu_s, pu_p = compute_srcc_plcc(tta_nos1_s2[s]["pure"], gt)
                me_s, me_p = compute_srcc_plcc(tta_nos1_s2[s]["meta"], gt)
                all_eval_rows.append({
                    "dataset": ds_name,
                    "method": f"10B_MetaGate_NoS1_NoS2_TTA_Step{s:02d} (S3+MetaGate4)",
                    "standalone_srcc": round(pu_s, 4),
                    "standalone_plcc": round(pu_p, 4),
                    "blend_or_tta_srcc": round(me_s, 4),
                    "blend_or_tta_plcc": round(me_p, 4),
                    "delta_srcc": round(me_s - zs_srcc, 4),
                    "rel_gain_srcc_pct": round(100.0 * (me_s - zs_srcc) / zs_srcc, 2),
                })

        # Analyze learned Meta-Gate weights across Artistic/Stylized prompts vs. Photorealistic Human prompts
        prompts_lower = d_dict["df"]["prompt"].fillna("").astype(str).str.lower().tolist()
        w_np = w_aspect_cpu.numpy()
        art_mask = np.array([any(k in p for k in art_keywords) for p in prompts_lower])
        hum_mask = np.array([any(k in p for k in human_keywords) and not any(k in p for k in art_keywords) for p in prompts_lower])

        for subset_label, m_arr in [("All_Samples", np.ones(len(w_np), dtype=bool)), ("Artistic_Prompts", art_mask), ("Human_Photoreal_Prompts", hum_mask)]:
            if m_arr.sum() > 0:
                w_mean = w_np[m_arr].mean(axis=0)
                style_weight_rows.append({
                    "dataset": ds_name,
                    "prompt_category": subset_label,
                    "count": int(m_arr.sum()),
                    "w_Tech": round(float(w_mean[0]), 4),
                    "w_Aes": round(float(w_mean[1]), 4),
                    "w_Nat": round(float(w_mean[2]), 4),
                    "w_Def": round(float(w_mean[3]), 4),
                })

    df_res = pd.DataFrame(all_eval_rows)
    res_csv = os.path.join(OUT_DIR, "metagate_4aspect_3000gallery_results.csv")
    df_res.to_csv(res_csv, index=False)

    df_weights = pd.DataFrame(style_weight_rows)
    w_csv = os.path.join(OUT_DIR, "metagate_learned_aspect_weights_by_prompt.csv")
    df_weights.to_csv(w_csv, index=False)

    print("\n================ 4-ASPECT 3,000-GALLERY + META-GATE RESULTS ================")
    print(df_res.to_string(index=False))

    print("\n================ LEARNED META-GATE WEIGHTS BY PROMPT TYPE ================")
    print(df_weights.to_string(index=False))

    print(f"\n✓ Saved 4-Aspect Meta-Gate Results CSV: {res_csv}")
    print(f"✓ Saved Learned Aspect Weights CSV: {w_csv}")


if __name__ == "__main__":
    main()
