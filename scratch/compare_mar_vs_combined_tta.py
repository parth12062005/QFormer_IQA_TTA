import os
import sys
import json
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import numpy as np
from scipy.stats import spearmanr, pearsonr
from tqdm import tqdm

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/scratch")
from train_qformer_mar_unified import (
    UnifiedMARQFormer,
    MARQualityDataset,
    collate_fn,
    build_ae50_prototype_gallery,
    retrieve_prototype_mos,
    configure_tta_params,
    snapshot_tta_state,
    restore_tta_state,
    compute_srcc_plcc,
    EVA_CLIP_DIM,
    SPLIT_BASE,
    DATASET_BASE,
    AGHI_IMG_ROOT,
    EVALMI_SPLIT_DIR,
    EMBEDDINGS_PT,
    CROSS_EMBEDDINGS_PT,
)
from torch.utils.data import DataLoader

TRAIN_CSV = f"{EVALMI_SPLIT_DIR}/evalmi_train_full_gen_responses_PT1.csv"
EMB_TRAIN_PT = EMBEDDINGS_PT
EMB_CROSS_PT = CROSS_EMBEDDINGS_PT

CKPT_MAR = "/home/ovais/QFormer_IQA_TTA/checkpoints/mar_unified_seed42/best_mar_unified.pth"
GALLERY_TEXT_CLS_PT = "/home/ovais/QFormer_IQA_TTA/checkpoints/galleries/evalmi_train_gallery_layer10.pt"
COMB_DIR = "/home/ovais/QFormer_IQA_TTA/checkpoints/linear50_3x_eval_desc_itc_ret"
CROSS_4DESC_DIR = "/home/ovais/QFormer_IQA_TTA/checkpoints/cross_dataset_4desc"
OUT_DIR = "/home/ovais/QFormer_IQA_TTA/checkpoints/mar_unified_seed42/head2head_analysis"


def load_4desc_map(csv_path):
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()
    aspect_cols = ["Technical Quality", "Aesthetics", "Naturalness", "Generated Defects"]
    desc_map = {}
    for _, row in df.iterrows():
        parts = [str(row[c]).strip() for c in aspect_cols if c in df.columns and pd.notna(row[c])]
        desc_map[str(row["image_name"])] = " ".join(parts)
    return desc_map


def evaluate_dataset_detailed(
    model,
    ds_name,
    csv_path,
    desc_4_csv,
    img_root,
    cross_emb_dict,
    ae50_gallery_mat,
    ae50_gallery_scores,
    ref_text_cls,
    ref_text_mos,
    device,
    steps=5,
    lr=1e-3,
    lambda_itc=0.5,
):
    ds = MARQualityDataset(
        img_root=img_root,
        csv_path=csv_path,
        embeddings_dict=cross_emb_dict,
        require_emb=False,
    )
    # Override descriptions with 4-aspect quality_desc (matching eval_desc_itc_retrieval_tta.py)
    desc_map = load_4desc_map(desc_4_csv)
    ds.df["quality_desc"] = ds.df["image_name"].astype(str).map(
        lambda x: desc_map.get(x, "")
    )
    # Fallback to gen_answer if missing
    ds.df["quality_desc"] = np.where(
        ds.df["quality_desc"].str.len() > 5,
        ds.df["quality_desc"],
        ds.df["gen_answer"].astype(str),
    )
    ds.desc_col = "quality_desc"

    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=4, collate_fn=collate_fn)

    model.eval()
    tta_params = configure_tta_params(model)
    q_snap, ln_snap = snapshot_tta_state(model)
    cos_loss_fn = nn.CosineEmbeddingLoss(reduction="mean")

    records = []

    for batch in tqdm(loader, desc=f"[{ds_name}] Instance B=1 TTA"):
        imgs = batch["images"].to(device)
        prompts = batch["prompts"]
        descs = batch["descs"]
        img_names = batch["image_names"]
        gts = batch["gt_scores"].to(device)
        tgt_embs = batch["desc_embeddings"].to(device)
        has_emb = batch["has_emb"].to(device)
        B = imgs.size(0)

        # 1. Batch pre-extract visual features & zero-shot outputs + text_cls
        with torch.no_grad():
            img_emb_b, img_atts_b = model.extract_visual_features(imgs)
            out_zs = model.forward_from_img_emb(img_emb_b, img_atts_b, prompts, descs)
            pred_zs_b = out_zs["pred_mm"]
            text_feat_b = F.normalize(out_zs["text_feat"].detach(), dim=-1)

            # Also get 768D text_cls for text_cls gallery retrieval comparison
            tok_d_b = model.model.tokenizer(
                descs, return_tensors="pt", padding=True, truncation=True, max_length=512
            ).to(device)
            t_out_b = model.model.Qformer.bert(
                tok_d_b.input_ids, attention_mask=tok_d_b.attention_mask, return_dict=True
            )
            text_cls_norm_b = F.normalize(t_out_b.last_hidden_state[:, 0, :].float(), dim=-1)

            # Retrieve via text_cls (K=10, tau=1.0, as in Combined TTA)
            sim_tcls = torch.matmul(text_cls_norm_b, ref_text_cls.T)
            top_v_tcls, top_i_tcls = torch.topk(sim_tcls, k=10, dim=-1)
            w_tcls = F.softmax(top_v_tcls / 1.0, dim=-1)
            ret_mos_tcls_b = torch.sum(w_tcls * ref_text_mos[top_i_tcls], dim=-1)

            # Retrieve via AE-50 (K=15, tau=0.05, as in Unified MAR-QFormer)
            ret_mos_ae50_b, has_ret_b = retrieve_prototype_mos(
                tgt_embs, ae50_gallery_mat, ae50_gallery_scores, top_k=15, temp=0.05
            )

            # Initial cosine discrepancies
            p4_norm = F.normalize(out_zs["pred_embs_l4"], dim=-1)
            p10_norm = F.normalize(out_zs["pred_embs_l10"], dim=-1)
            t_norm = F.normalize(tgt_embs, dim=-1)
            d4_b = (1.0 - (p4_norm * t_norm).sum(dim=-1)).mean(dim=-1)
            d10_b = (1.0 - (p10_norm * t_norm).sum(dim=-1)).mean(dim=-1)
            disc0_b = 0.5 * (d4_b + d10_b)

        # 2. Instance-Specific TTA (B=1 per sample, no batch cancellation!)
        for i in range(B):
            img_emb_i = img_emb_b[i : i + 1]
            img_atts_i = img_atts_b[i : i + 1]
            prompt_i = [prompts[i]]
            tgt_emb_i = tgt_embs[i : i + 1]
            has_emb_i = has_emb[i : i + 1]
            t_feat_i = text_feat_b[i : i + 1]
            ret_ae50_i = ret_mos_ae50_b[i : i + 1]

            tok_p_i = model.model.tokenizer(
                prompt_i, return_tensors="pt", padding=True, truncation=True, max_length=128
            ).to(device)
            q_atts_i = torch.ones((1, 32), dtype=torch.long, device=device)
            mm_mask_i = torch.cat([q_atts_i, tok_p_i.attention_mask], dim=1)

            # Variant 1: Instance B=1 Dual-Layer (L4+L10 + 0.5*ITC)
            optimizer = torch.optim.AdamW(tta_params, lr=lr)
            for _ in range(steps):
                optimizer.zero_grad()
                q_tok = model.model.query_tokens.expand(1, -1, -1)
                mm_out = model.model.Qformer.bert(
                    tok_p_i.input_ids,
                    query_embeds=q_tok,
                    attention_mask=mm_mask_i,
                    encoder_hidden_states=img_emb_i,
                    encoder_attention_mask=img_atts_i,
                    return_dict=True,
                )
                mm_q = mm_out.last_hidden_state[:, :32, :].float()
                mm_proj = F.normalize(model.model.text_proj(mm_q.mean(dim=1)).float(), dim=-1)
                p4 = model.desc_heads_l4(model._inter_early[:, :32, :].float())
                p10 = model.desc_heads_l10(model._inter_deep[:, :32, :].float())

                ones = torch.ones(4, device=device)
                l_d4 = cos_loss_fn(p4.reshape(4, EVA_CLIP_DIM), tgt_emb_i.reshape(4, EVA_CLIP_DIM), ones)
                l_d10 = cos_loss_fn(p10.reshape(4, EVA_CLIP_DIM), tgt_emb_i.reshape(4, EVA_CLIP_DIM), ones)
                l_itc = 1.0 - (mm_proj * t_feat_i).sum()
                loss = 0.5 * (l_d4 + l_d10) + lambda_itc * l_itc
                loss.backward()
                optimizer.step()

            with torch.no_grad():
                q_tok = model.model.query_tokens.expand(1, -1, -1)
                mm_out = model.model.Qformer.bert(
                    tok_p_i.input_ids,
                    query_embeds=q_tok,
                    attention_mask=mm_mask_i,
                    encoder_hidden_states=img_emb_i,
                    encoder_attention_mask=img_atts_i,
                    return_dict=True,
                )
                mm_q = mm_out.last_hidden_state[:, :32, :].float()
                h_pool, _ = model.pooler(mm_q)
                pred_b1_dual = model.regressor_mm(h_pool).item()

            restore_tta_state(model, q_snap, ln_snap)

            # Variant 2: Instance B=1 + In-Loop AE-50 Retrieval Loss (0.5*(L4+L10) + 0.5*ITC + 0.5*MSE(pred, ret_ae50))
            optimizer2 = torch.optim.AdamW(tta_params, lr=lr)
            for _ in range(steps):
                optimizer2.zero_grad()
                q_tok = model.model.query_tokens.expand(1, -1, -1)
                mm_out = model.model.Qformer.bert(
                    tok_p_i.input_ids,
                    query_embeds=q_tok,
                    attention_mask=mm_mask_i,
                    encoder_hidden_states=img_emb_i,
                    encoder_attention_mask=img_atts_i,
                    return_dict=True,
                )
                mm_q = mm_out.last_hidden_state[:, :32, :].float()
                mm_proj = F.normalize(model.model.text_proj(mm_q.mean(dim=1)).float(), dim=-1)
                h_pool, _ = model.pooler(mm_q)
                pred_s = model.regressor_mm(h_pool)
                p4 = model.desc_heads_l4(model._inter_early[:, :32, :].float())
                p10 = model.desc_heads_l10(model._inter_deep[:, :32, :].float())

                ones = torch.ones(4, device=device)
                l_d4 = cos_loss_fn(p4.reshape(4, EVA_CLIP_DIM), tgt_emb_i.reshape(4, EVA_CLIP_DIM), ones)
                l_d10 = cos_loss_fn(p10.reshape(4, EVA_CLIP_DIM), tgt_emb_i.reshape(4, EVA_CLIP_DIM), ones)
                l_itc = 1.0 - (mm_proj * t_feat_i).sum()
                l_ret = F.mse_loss(pred_s, ret_ae50_i)
                loss = 0.5 * (l_d4 + l_d10) + lambda_itc * l_itc + 0.5 * l_ret
                loss.backward()
                optimizer2.step()

            with torch.no_grad():
                q_tok = model.model.query_tokens.expand(1, -1, -1)
                mm_out = model.model.Qformer.bert(
                    tok_p_i.input_ids,
                    query_embeds=q_tok,
                    attention_mask=mm_mask_i,
                    encoder_hidden_states=img_emb_i,
                    encoder_attention_mask=img_atts_i,
                    return_dict=True,
                )
                mm_q = mm_out.last_hidden_state[:, :32, :].float()
                h_pool, _ = model.pooler(mm_q)
                pred_b1_inloop_ae50 = model.regressor_mm(h_pool).item()

            restore_tta_state(model, q_snap, ln_snap)

            records.append({
                "image_name": img_names[i],
                "prompt": prompts[i],
                "quality_desc": descs[i],
                "gt_score": float(gts[i].item()),
                "mar_zs": float(pred_zs_b[i].item()),
                "mar_b1_pure": float(pred_b1_dual),
                "mar_b1_inloop_ae50": float(pred_b1_inloop_ae50),
                "ret_mos_ae50": float(ret_mos_ae50_b[i].item()),
                "ret_mos_tcls": float(ret_mos_tcls_b[i].item()),
                "disc_l4": float(d4_b[i].item()),
                "disc_l10": float(d10_b[i].item()),
                "disc_0": float(disc0_b[i].item()),
            })

    df_res = pd.DataFrame(records)
    # Calibrated Post-Hoc MAR-TTA (tau=0.12, scale=0.15, beta=0.15)
    alpha = np.clip((df_res["disc_0"] - 0.12) / 0.15, 0.0, 1.0)
    p_gated = (1.0 - alpha) * df_res["mar_zs"] + alpha * df_res["mar_b1_pure"]
    df_res["mar_b1_posthoc"] = (1.0 - 0.15 * alpha) * p_gated + (0.15 * alpha) * df_res["ret_mos_ae50"]

    return df_res


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("1. Loading galleries & embeddings...")
    train_emb_dict = torch.load(EMB_TRAIN_PT, map_location="cpu")
    cross_emb_dict = torch.load(EMB_CROSS_PT, map_location="cpu")
    ae50_gallery_mat, ae50_gallery_scores = build_ae50_prototype_gallery(
        train_emb_dict, TRAIN_CSV, device
    )

    tcls_gallery = torch.load(GALLERY_TEXT_CLS_PT, map_location="cpu")
    ref_text_cls = F.normalize(tcls_gallery["text_cls"].float().to(device), dim=-1)
    ref_text_mos = tcls_gallery["gt_scores"].float().to(device)

    print("2. Loading Unified MAR-QFormer checkpoint...")
    model = UnifiedMARQFormer(device=device)
    ckpt = torch.load(CKPT_MAR, map_location=device)
    model.model.Qformer.load_state_dict(ckpt["qformer.Qformer"])
    with torch.no_grad():
        model.model.query_tokens.copy_(ckpt["query_tokens"].to(device))
    model.model.text_proj.load_state_dict(ckpt["text_proj"])
    model.pooler.load_state_dict(ckpt["pooler"])
    model.regressor_mm.load_state_dict(ckpt["regressor_mm"])
    model.regressor_text.load_state_dict(ckpt["regressor_text"])
    model.desc_heads_l4.load_state_dict(ckpt["desc_heads_l4"])
    model.desc_heads_l10.load_state_dict(ckpt["desc_heads_l10"])

    datasets = [
        (
            "AGHI-QA",
            f"{SPLIT_BASE}/AGHI-QA/aghiqa_test_full_gen_responses_PT1.csv",
            f"{CROSS_4DESC_DIR}/AGHI-QA_4desc.csv",
            AGHI_IMG_ROOT,
            f"{COMB_DIR}/results_linear50_desc_itc_ret_AGHI-QA_layer10_run1.csv",
        ),
        (
            "A20K",
            f"{SPLIT_BASE}/A20K_new/A20k_test_full_PT1_normalized.csv",
            f"{CROSS_4DESC_DIR}/A20K_4desc.csv",
            f"{DATASET_BASE}/agiqa-20k/AIGCQA-30K-Image/train",
            f"{COMB_DIR}/results_linear50_desc_itc_ret_A20K_layer10_run1.csv",
        ),
    ]

    summary = {}
    for ds_name, csv_p, desc4_p, img_r, comb_csv in datasets:
        df_mar = evaluate_dataset_detailed(
            model,
            ds_name,
            csv_p,
            desc4_p,
            img_r,
            cross_emb_dict,
            ae50_gallery_mat,
            ae50_gallery_scores,
            ref_text_cls,
            ref_text_mos,
            device,
        )
        df_comb = pd.read_csv(comb_csv)
        df_comb = df_comb.rename(
            columns={"pred_before": "comb_zs", "pred_after_itc_5": "comb_tta"}
        )
        df_merged = pd.merge(
            df_mar,
            df_comb[["image_name", "comb_zs", "comb_tta"]],
            on="image_name",
            how="inner",
        )
        out_csv = f"{OUT_DIR}/{ds_name}_head2head.csv"
        df_merged.to_csv(out_csv, index=False)

        gt = df_merged["gt_score"].values
        metrics = {}
        for col in [
            "comb_zs",
            "comb_tta",
            "mar_zs",
            "mar_b1_pure",
            "mar_b1_posthoc",
            "mar_b1_inloop_ae50",
            "ret_mos_ae50",
            "ret_mos_tcls",
        ]:
            s, p = compute_srcc_plcc(df_merged[col].values, gt)
            mae = float(np.mean(np.abs(df_merged[col].values - gt)))
            metrics[col] = {"srcc": s, "plcc": p, "mae": mae}

        summary[ds_name] = metrics
        print(f"\n=== {ds_name} (N={len(df_merged)}) ===")
        for k, v in metrics.items():
            print(f"  {k:22s}: SRCC={v['srcc']:.4f} | PLCC={v['plcc']:.4f} | MAE={v['mae']:.4f}")

    with open(f"{OUT_DIR}/head2head_summary.json", "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
