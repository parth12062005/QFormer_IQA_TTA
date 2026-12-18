#!/usr/bin/env python3
"""
5-Step Episodic TTA with Retrieval Loss Ablation on Split-Layer MHA Q-Former
(`best_split_l4_l10.pth`: Layer 4 [Aesthetics, Naturalness] + Layer 10 [Technical, Defects])

Total TTA Loss (following `eval_desc_itc_retrieval_tta.py`):
  L_total = L_desc + lambda_ITC * L_ITC + lambda_ret * MSE(pred_mm, pseudo_label)

where `pseudo_label` is computed via Softmax Top-K KNN retrieval over the EvalMI
training gallery using the unimodal text CLS embedding.
Evaluates both:
  1. L_desc = MSE(pred_embs, tgt_embs)    + 0.5 * L_ITC + lambda_ret * L_ret
  2. L_desc = Cosine(pred_embs, tgt_embs) + 0.5 * L_ITC + lambda_ret * L_ret
"""

import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["WANDB_MODE"] = "offline"

import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import numpy as np
from tqdm import tqdm

from qformer_4desc_split_l4_l10 import (
    QformerSplitWrapper,
    Regressor,
    SplitLayerAttentionDescriptionHeads,
    spearmanr_numpy,
    pearsonr_numpy,
    QFORMER_DIM,
    SPLIT_BASE,
    DATASET_BASE,
    EVALMI_SPLIT_DIR,
    OUT_DIR,
)
from eval_split_l4_l10_tta_5step import (
    load_4desc_map,
    forward_mm_only,
    forward_text_unimodal,
    CKPT_PATH,
    CROSS_EMB_PT,
    EVALMI_EMB_PT,
    CROSS_4DESC_DIR,
    VIT_CACHE_PT,
)


@torch.no_grad()
def build_self_text_cls_gallery(qformer, proto_csv, device):
    df_p = pd.read_csv(proto_csv)
    df_p.columns = df_p.columns.str.strip()
    descs = [str(x) if pd.notna(x) else "" for x in df_p["gen_answer"].tolist()]
    scores = torch.tensor(df_p["gt_score"].values, dtype=torch.float32, device=device)
    cls_list = []
    for i in range(0, len(descs), 64):
        cls_b = forward_text_unimodal(qformer, descs[i : i + 64])
        cls_list.append(F.normalize(cls_b, p=2, dim=-1))
    ref_cls = torch.cat(cls_list, dim=0)
    return ref_cls, scores


def run_5step_desc_itc_ret_tta(
    qformer,
    regressor_mm,
    desc_heads,
    df,
    emb_dict,
    vit_cache,
    ref_text_cls,
    ref_gt_scores,
    device,
    ds_name,
    steps=5,
    lr=1e-3,
    itc_weight=0.5,
    ret_weight=1.0,
    ret_k=10,
    ret_tau=0.1,
    loss_mode="mse",
):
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
    for start_i in tqdm(range(0, N, B_eval), desc=f"5-Step {loss_mode.upper()}+ITC+Ret [{ds_name}]"):
        sub = df.iloc[start_i : start_i + B_eval]
        names = [str(x) for x in sub["image_name"].tolist()]
        prompts = [str(x) if pd.notna(x) else "" for x in sub["prompt"].tolist()]
        q_descs = [str(x) if pd.notna(x) else "" for x in sub["quality_desc"].tolist()]
        gen_ans = [str(x) if pd.notna(x) else "" for x in sub["gen_answer"].tolist()]
        gt_b = sub["gt_score"].values.astype(np.float64)
        gts.extend(gt_b.tolist())

        img_emb = torch.stack([vit_cache[nm] for nm in names], dim=0).to(device).float()
        tgt_embs = torch.stack([
            emb_dict[nm].float() if nm in emb_dict else torch.zeros(4, 50)
            for nm in names
        ], dim=0).to(device)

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

            # Frozen text features for ITC
            text_cls_frozen = forward_text_unimodal(qformer, q_descs)
            text_feat_proj = F.normalize(qformer.model.text_proj(text_cls_frozen), dim=-1)

            # Softmax Retrieval Pseudo-Label over EvalMI 3,000-prototype gallery
            gen_cls_frozen = forward_text_unimodal(qformer, gen_ans)
            gen_cls_norm = F.normalize(gen_cls_frozen, p=2, dim=-1)
            sims = torch.mm(gen_cls_norm, ref_text_cls.t())
            topk_sims, topk_idx = sims.topk(ret_k, dim=1)
            weights = F.softmax(topk_sims / ret_tau, dim=1)
            pseudo_label = (weights * ref_gt_scores[topk_idx]).sum(dim=1)

        optimizer = torch.optim.AdamW(opt_params, lr=lr)
        for _ in range(steps):
            optimizer.zero_grad()
            mm_mean_s, inter_low_s, inter_high_s = forward_mm_only(qformer, img_emb, prompts)
            pred_embs = desc_heads(inter_low_s, inter_high_s)

            # Loss 1: 4-Aspect Embedding Loss (MSE or Cosine)
            if loss_mode == "mse":
                loss_desc = F.mse_loss(pred_embs, tgt_embs)
            else:
                p_flat = pred_embs.reshape(-1, 50)
                t_flat = tgt_embs.reshape(-1, 50)
                ones = torch.ones(p_flat.size(0), device=device)
                loss_desc = cos_loss_fn(p_flat, t_flat, ones)

            # Loss 2: ITC Alignment Loss
            mm_feat_proj = F.normalize(qformer.model.text_proj(mm_mean_s), dim=-1)
            itc_loss = (1.0 - F.cosine_similarity(mm_feat_proj, text_feat_proj, dim=-1)).mean()

            # Loss 3: Softmax Retrieval Pseudo-Label MSE Loss
            pred_score = regressor_mm(mm_mean_s).squeeze(-1)
            ret_loss = F.mse_loss(pred_score, pseudo_label)

            loss = loss_desc + itc_weight * itc_loss + ret_weight * ret_loss
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            mm_mean_after, _, _ = forward_mm_only(qformer, img_emb, prompts)
            pred_after = regressor_mm(mm_mean_after).squeeze(-1)
            preds_tta.extend(pred_after.cpu().tolist())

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

    print("Building 3,000-prototype Softmax Retrieval Gallery...")
    ref_text_cls, ref_gt_scores = build_self_text_cls_gallery(
        qformer, f"{EVALMI_SPLIT_DIR}/evalmi_3000_prototypes_clean.csv", device
    )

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
        r_mse_ret = run_5step_desc_itc_ret_tta(
            qformer, regressor_mm, desc_heads, df_ds, emb_dict, vit_cache,
            ref_text_cls, ref_gt_scores, device, ds_name,
            steps=5, lr=1e-3, itc_weight=0.5, ret_weight=1.0, ret_k=10, ret_tau=0.1, loss_mode="mse"
        )
        r_cos_ret = run_5step_desc_itc_ret_tta(
            qformer, regressor_mm, desc_heads, df_ds, emb_dict, vit_cache,
            ref_text_cls, ref_gt_scores, device, ds_name,
            steps=5, lr=1e-3, itc_weight=0.5, ret_weight=1.0, ret_k=10, ret_tau=0.1, loss_mode="cosine"
        )
        rows.append({
            "Dataset": ds_name,
            "Zero_Shot_SRCC": r_mse_ret["zs_srcc"],
            "Zero_Shot_PLCC": r_mse_ret["zs_plcc"],
            "MSE_ITC_Ret_SRCC": r_mse_ret["tta_srcc"],
            "MSE_ITC_Ret_PLCC": r_mse_ret["tta_plcc"],
            "Delta_MSE_ITC_Ret_SRCC": r_mse_ret["delta_srcc"],
            "Delta_MSE_ITC_Ret_PLCC": r_mse_ret["delta_plcc"],
            "Cos_ITC_Ret_SRCC": r_cos_ret["tta_srcc"],
            "Cos_ITC_Ret_PLCC": r_cos_ret["tta_plcc"],
            "Delta_Cos_ITC_Ret_SRCC": r_cos_ret["delta_srcc"],
            "Delta_Cos_ITC_Ret_PLCC": r_cos_ret["delta_plcc"],
        })

    df_out = pd.DataFrame(rows)
    out_csv = os.path.join(OUT_DIR, "split_l4_l10_tta_5step_with_retrieval.csv")
    df_out.to_csv(out_csv, index=False)

    print("\n" + "=" * 120)
    print("  5-STEP TTA + RETRIEVAL LOSS ABLATION ON SPLIT MODEL [L4: Aesthetics+Naturalness | L10: Technical+Defects]")
    print("=" * 120)
    print(df_out.to_string(index=False))
    print("=" * 120)
    print(f"✓ Saved CSV to {out_csv}")


if __name__ == "__main__":
    main()
