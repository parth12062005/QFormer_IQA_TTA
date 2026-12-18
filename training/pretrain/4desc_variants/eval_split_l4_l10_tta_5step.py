#!/usr/bin/env python3
"""
5-Step Episodic TTA Evaluation for Basic Dual-Head + Split-Layer MHA Q-Former
(`best_split_l4_l10.pth`: Layer 4 [Aesthetics, Naturalness] + Layer 10 [Technical, Defects])

Evaluates 5-Step TTA (unfreezing query_tokens + Q-Former LayerNorms, lr=1e-3, steps=5)
with:
  1. MSE on 4-Aspect Embeddings + 0.5 * ITC Loss:
       L_TTA = MSE(pred_embs, tgt_embs) + 0.5 * (1 - cos(mm_proj, text_proj))
  2. Normalized MSE / Cosine on 4-Aspect Embeddings + 0.5 * ITC Loss:
       L_TTA = (1 - cos(pred_embs, tgt_embs)) + 0.5 * (1 - cos(mm_proj, text_proj))
"""

import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["WANDB_MODE"] = "offline"

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from tqdm import tqdm

from qformer_4desc_split_l4_l10 import (
    QformerSplitWrapper,
    Regressor,
    SplitLayerAttentionDescriptionHeads,
    spearmanr_numpy,
    pearsonr_numpy,
    EVA_CLIP_DIM,
    QFORMER_DIM,
    SPLIT_BASE,
    DATASET_BASE,
    AGHI_IMG_ROOT,
    OUT_DIR,
)

CKPT_PATH = os.path.join(OUT_DIR, "best_split_l4_l10.pth")
CROSS_EMB_PT = "/home/ovais/QFormer_IQA_TTA/checkpoints/cross_dataset_4desc/cross_datasets_4desc_linear50.pt"
EVALMI_EMB_PT = "/home/ovais/xaigd_work/evalmi_10_samples/linear50/evalmi_20k_4desc_linear50_embeddings.pt"
CROSS_4DESC_DIR = "/home/ovais/QFormer_IQA_TTA/checkpoints/cross_dataset_4desc"
VIT_CACHE_PT = "/home/ovais/QFormer_IQA_TTA/scratch/cross3_vit_cache.pt"


def load_4desc_map(csv_path):
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()
    cols = ["Technical Quality", "Aesthetics", "Naturalness", "Generated Defects"]
    avail = [c for c in cols if c in df.columns]
    m = {}
    for _, r in df.iterrows():
        m[str(r["image_name"])] = " ".join(str(r[c]).strip() for c in avail if pd.notna(r[c]))
    return m


def forward_mm_only(qformer, img_emb, prompts):
    B = img_emb.size(0)
    img_atts = torch.ones(img_emb.size()[:-1], dtype=torch.long, device=qformer.device)
    query_tokens = qformer.model.query_tokens.expand(B, -1, -1)

    tok_p = qformer.model.tokenizer(prompts, return_tensors="pt", padding=True, truncation=True).to(qformer.device)
    q_atts = torch.ones(query_tokens.size()[:-1], dtype=torch.long, device=qformer.device)
    mm_mask = torch.cat([q_atts, tok_p.attention_mask], dim=1)

    mm_out = qformer.model.Qformer.bert(
        tok_p.input_ids,
        query_embeds=query_tokens,
        attention_mask=mm_mask,
        encoder_hidden_states=img_emb,
        encoder_attention_mask=img_atts,
        return_dict=True,
    )
    nq = query_tokens.size(1)
    mm_q = mm_out.last_hidden_state[:, :nq, :]
    mm_mean = mm_q.mean(dim=1).float()
    inter_low = qformer._inter_low[:, :nq, :].float()
    inter_high = qformer._inter_high[:, :nq, :].float()
    return mm_mean, inter_low, inter_high


@torch.no_grad()
def forward_text_unimodal(qformer, descs):
    tok = qformer.model.tokenizer(descs, return_tensors="pt", padding=True, truncation=True, max_length=512).to(qformer.device)
    t_out = qformer.model.Qformer.bert(tok.input_ids, attention_mask=tok.attention_mask, return_dict=True)
    return t_out.last_hidden_state[:, 0, :].float()


def run_5step_tta_dataset(
    qformer,
    regressor_mm,
    desc_heads,
    df,
    emb_dict,
    vit_cache,
    device,
    ds_name,
    steps=5,
    lr=1e-3,
    itc_weight=0.5,
    loss_mode="mse",  # "mse" or "cosine"
):
    # Freeze all, unfreeze only query_tokens + Q-Former LayerNorms
    for p in qformer.parameters():
        p.requires_grad = False
    for p in regressor_mm.parameters():
        p.requires_grad = False
    for p in desc_heads.parameters():
        p.requires_grad = False

    qformer.model.query_tokens.requires_grad = True
    qf_layernorms = [m for m in qformer.model.Qformer.modules() if isinstance(m, nn.LayerNorm)]
    opt_params = [qformer.model.query_tokens]
    for m in qf_layernorms:
        if m.weight is not None:
            m.weight.requires_grad = True
            opt_params.append(m.weight)
        if m.bias is not None:
            m.bias.requires_grad = True
            opt_params.append(m.bias)

    orig_q = qformer.model.query_tokens.detach().clone()
    orig_ln = [
        {
            "w": m.weight.detach().clone() if m.weight is not None else None,
            "b": m.bias.detach().clone() if m.bias is not None else None,
        }
        for m in qf_layernorms
    ]

    cos_loss_fn = nn.CosineEmbeddingLoss()
    preds_zs, preds_tta, gts = [], [], []

    B_eval = 16
    N = len(df)
    for start_i in tqdm(range(0, N, B_eval), desc=f"5-Step TTA ({loss_mode.upper()}+ITC) [{ds_name}]"):
        sub = df.iloc[start_i : start_i + B_eval]
        names = [str(x) for x in sub["image_name"].tolist()]
        prompts = [str(x) if pd.notna(x) else "" for x in sub["prompt"].tolist()]
        q_descs = [str(x) if pd.notna(x) else "" for x in sub["quality_desc"].tolist()]
        gt_b = sub["gt_score"].values.astype(np.float64)
        gts.extend(gt_b.tolist())

        img_emb = torch.stack([vit_cache[nm] for nm in names], dim=0).to(device).float()
        tgt_embs = torch.stack([
            emb_dict[nm].float() if nm in emb_dict else torch.zeros(4, 50)
            for nm in names
        ], dim=0).to(device)

        # Reset to pretrained state
        with torch.no_grad():
            qformer.model.query_tokens.copy_(orig_q)
            for m, st in zip(qf_layernorms, orig_ln):
                if m.weight is not None:
                    m.weight.copy_(st["w"])
                if m.bias is not None:
                    m.bias.copy_(st["b"])

            qformer.eval()
            mm_mean_zs, _, _ = forward_mm_only(qformer, img_emb, prompts)
            pred_before = regressor_mm(mm_mean_zs).squeeze(-1)
            preds_zs.extend(pred_before.cpu().tolist())

            text_cls_frozen = forward_text_unimodal(qformer, q_descs)
            text_feat_proj = F.normalize(qformer.model.text_proj(text_cls_frozen), dim=-1)

        optimizer = torch.optim.AdamW(opt_params, lr=lr)
        for _ in range(steps):
            optimizer.zero_grad()
            mm_mean_s, inter_low_s, inter_high_s = forward_mm_only(qformer, img_emb, prompts)
            pred_embs = desc_heads(inter_low_s, inter_high_s)  # [B, 4, 50]

            if loss_mode == "mse":
                loss_desc = F.mse_loss(pred_embs, tgt_embs)
            elif loss_mode == "norm_mse":
                loss_desc = F.mse_loss(F.normalize(pred_embs, dim=-1), F.normalize(tgt_embs, dim=-1))
            else:
                p_flat = pred_embs.reshape(-1, 50)
                t_flat = tgt_embs.reshape(-1, 50)
                ones = torch.ones(p_flat.size(0), device=device)
                loss_desc = cos_loss_fn(p_flat, t_flat, ones)

            mm_feat_proj = F.normalize(qformer.model.text_proj(mm_mean_s), dim=-1)
            itc_loss = (1.0 - F.cosine_similarity(mm_feat_proj, text_feat_proj, dim=-1)).mean()

            loss = loss_desc + itc_weight * itc_loss
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            mm_mean_after, _, _ = forward_mm_only(qformer, img_emb, prompts)
            pred_after = regressor_mm(mm_mean_after).squeeze(-1)
            preds_tta.extend(pred_after.cpu().tolist())

    # Restore clean state
    with torch.no_grad():
        qformer.model.query_tokens.copy_(orig_q)
        for m, st in zip(qf_layernorms, orig_ln):
            if m.weight is not None:
                m.weight.copy_(st["w"])
            if m.bias is not None:
                m.bias.copy_(st["b"])

    zs_s = spearmanr_numpy(preds_zs, gts)
    zs_p = pearsonr_numpy(preds_zs, gts)
    tta_s = spearmanr_numpy(preds_tta, gts)
    tta_p = pearsonr_numpy(preds_tta, gts)
    return {
        "zs_srcc": round(zs_s, 4),
        "zs_plcc": round(zs_p, 4),
        "tta_srcc": round(tta_s, 4),
        "tta_plcc": round(tta_p, 4),
        "delta_srcc": round(tta_s - zs_s, 4),
        "delta_plcc": round(tta_p - zs_p, 4),
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading Split-Layer checkpoint: {CKPT_PATH}")
    qformer = QformerSplitWrapper(device=device, is_eval=True).to(device)
    regressor_mm = Regressor(QFORMER_DIM, 256).to(device)
    desc_heads = SplitLayerAttentionDescriptionHeads().to(device)

    ckpt = torch.load(CKPT_PATH, map_location=device)
    qformer.model.Qformer.load_state_dict(ckpt["qformer.Qformer"])
    qformer.model.query_tokens.data.copy_(ckpt["query_tokens"].to(device))
    regressor_mm.load_state_dict(ckpt["regressor_mm"])
    qformer.model.text_proj.load_state_dict(ckpt["text_proj"])
    desc_heads.load_state_dict(ckpt["desc_heads"])
    qformer.eval()
    regressor_mm.eval()
    desc_heads.eval()

    emb_dict = torch.load(CROSS_EMB_PT, map_location="cpu")
    emb_dict.update(torch.load(EVALMI_EMB_PT, map_location="cpu"))
    vit_cache = torch.load(VIT_CACHE_PT, map_location="cpu")

    # Prepare datasets with 4-aspect quality_desc
    df_aghi = pd.read_csv(f"{SPLIT_BASE}/AGHI-QA/aghiqa_test_full_gen_responses_PT1.csv")
    df_aghi.columns = df_aghi.columns.str.strip()
    aghi_4d = load_4desc_map(f"{CROSS_4DESC_DIR}/AGHI-QA_4desc.csv")
    df_aghi["quality_desc"] = df_aghi["image_name"].astype(str).map(lambda x: aghi_4d.get(x, ""))

    df_a20k = pd.read_csv(f"{SPLIT_BASE}/A20K_new/A20k_test_full_PT1_normalized.csv")
    df_a20k.columns = df_a20k.columns.str.strip()
    a20k_root = f"{DATASET_BASE}/agiqa-20k/AIGCQA-30K-Image/train"
    df_a20k = df_a20k[df_a20k["image_name"].apply(lambda x: os.path.exists(os.path.join(a20k_root, str(x))))].reset_index(drop=True)
    a20k_4d = load_4desc_map(f"{CROSS_4DESC_DIR}/A20K_4desc.csv")
    df_a20k["quality_desc"] = df_a20k["image_name"].astype(str).map(lambda x: a20k_4d.get(x, ""))

    df_qeval = pd.read_csv(f"{SPLIT_BASE}/QEval_new/qeval_test_full_gen_responses_PT1_normalized.csv")
    df_qeval.columns = df_qeval.columns.str.strip()
    qeval_root = f"{DATASET_BASE}/Q-Eval-100K"
    df_qeval = df_qeval[df_qeval["image_name"].apply(lambda x: os.path.exists(os.path.join(qeval_root, str(x))))].reset_index(drop=True)
    qeval_4d = load_4desc_map(f"{CROSS_4DESC_DIR}/Q-Eval_4desc.csv")
    df_qeval["quality_desc"] = df_qeval["image_name"].astype(str).map(lambda x: qeval_4d.get(x, ""))
    df_qeval_sub = df_qeval.sample(n=500, random_state=42).reset_index(drop=True)

    datasets = [
        ("AGHI-QA (800)", df_aghi),
        ("AGIQA-20K (1,320)", df_a20k),
        ("Q-Eval (500)", df_qeval_sub),
    ]

    rows = []
    for ds_name, df_ds in datasets:
        r_mse = run_5step_tta_dataset(
            qformer, regressor_mm, desc_heads, df_ds, emb_dict, vit_cache, device, ds_name, steps=5, lr=1e-3, itc_weight=0.5, loss_mode="mse"
        )
        r_cos = run_5step_tta_dataset(
            qformer, regressor_mm, desc_heads, df_ds, emb_dict, vit_cache, device, ds_name, steps=5, lr=1e-3, itc_weight=0.5, loss_mode="cosine"
        )
        rows.append({
            "Dataset": ds_name,
            "Zero_Shot_SRCC": r_mse["zs_srcc"],
            "Zero_Shot_PLCC": r_mse["zs_plcc"],
            "TTA_5Step_MSE_ITC_SRCC": r_mse["tta_srcc"],
            "TTA_5Step_MSE_ITC_PLCC": r_mse["tta_plcc"],
            "Delta_MSE_ITC_SRCC": r_mse["delta_srcc"],
            "Delta_MSE_ITC_PLCC": r_mse["delta_plcc"],
            "TTA_5Step_Cos_ITC_SRCC": r_cos["tta_srcc"],
            "TTA_5Step_Cos_ITC_PLCC": r_cos["tta_plcc"],
            "Delta_Cos_ITC_SRCC": r_cos["delta_srcc"],
            "Delta_Cos_ITC_PLCC": r_cos["delta_plcc"],
        })

    df_out = pd.DataFrame(rows)
    out_csv = os.path.join(OUT_DIR, "split_l4_l10_tta_5step_results.csv")
    df_out.to_csv(out_csv, index=False)

    print("\n" + "=" * 115)
    print("  5-STEP TTA RESULTS ON SPLIT MODEL [L4: Aesthetics+Naturalness | L10: Technical+Defects]")
    print("=" * 115)
    print(df_out.to_string(index=False))
    print("=" * 115)
    print(f"✓ Saved CSV to {out_csv}")


if __name__ == "__main__":
    main()
