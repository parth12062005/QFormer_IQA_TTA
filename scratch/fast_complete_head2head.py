import os
import sys
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import numpy as np
from tqdm import tqdm
from torch.utils.data import DataLoader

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
     compute_aux_cosine_loss,
    EVA_CLIP_DIM,
    SPLIT_BASE,
    DATASET_BASE,
    EVALMI_SPLIT_DIR,
    EMBEDDINGS_PT,
    CROSS_EMBEDDINGS_PT,
)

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


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_emb_dict = torch.load(EMBEDDINGS_PT, map_location="cpu")
    cross_emb_dict = torch.load(CROSS_EMBEDDINGS_PT, map_location="cpu")
    merged_emb = {}
    merged_emb.update(train_emb_dict)
    merged_emb.update(cross_emb_dict)

    train_csv = f"{EVALMI_SPLIT_DIR}/evalmi_train_full_gen_responses_PT1.csv"
    ae50_gallery_mat, ae50_gallery_scores = build_ae50_prototype_gallery(
        train_emb_dict, train_csv, device
    )

    tcls_gallery = torch.load(GALLERY_TEXT_CLS_PT, map_location="cpu")
    ref_text_cls = F.normalize(tcls_gallery["text_cls"].float().to(device), dim=-1)
    ref_text_mos = tcls_gallery["gt_scores"].float().to(device)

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

    # Run A20K (1320 valid images)
    a20k_csv = f"{SPLIT_BASE}/A20K_new/A20k_test_full_PT1_normalized.csv"
    a20k_root = f"{DATASET_BASE}/agiqa-20k/AIGCQA-30K-Image/train"
    df_a20k = pd.read_csv(a20k_csv)
    df_a20k.columns = df_a20k.columns.str.strip()
    df_a20k_valid = df_a20k[
        df_a20k["image_name"].apply(lambda x: os.path.exists(os.path.join(a20k_root, str(x))))
    ].reset_index(drop=True)

    desc_map_a20k = load_4desc_map(f"{CROSS_4DESC_DIR}/A20K_4desc.csv")
    df_a20k_valid["quality_desc"] = df_a20k_valid["image_name"].astype(str).map(
        lambda x: desc_map_a20k.get(x, "")
    )
    df_a20k_valid["quality_desc"] = np.where(
        df_a20k_valid["quality_desc"].str.len() > 5,
        df_a20k_valid["quality_desc"],
        df_a20k_valid["gen_answer"].astype(str),
    )

    ds_a20k = MARQualityDataset(
        img_root=a20k_root,
        df=df_a20k_valid,
        embeddings_dict=merged_emb,
        desc_col="quality_desc",
    )
    loader = DataLoader(ds_a20k, batch_size=32, shuffle=False, num_workers=4, collate_fn=collate_fn)

    model.eval()
    tta_params = configure_tta_params(model)
    q_snap, ln_snap = snapshot_tta_state(model)
    cos_loss_fn = nn.CosineEmbeddingLoss(reduction="mean")

    records = []
    for batch in tqdm(loader, desc="[A20K] Fast TTA"):
        imgs = batch["images"].to(device)
        prompts = batch["prompts"]
        descs = batch["descs"]
        img_names = batch["image_names"]
        gts = batch["gt_scores"].to(device)
        tgt_embs = batch["desc_embeddings"].to(device)
        has_emb = batch["has_emb"].to(device)

        with torch.no_grad():
            img_emb, img_atts = model.extract_visual_features(imgs)
            out_zs = model.forward_from_img_emb(img_emb, img_atts, prompts, descs)
            pred_zs = out_zs["pred_mm"]
            text_feat_fixed = F.normalize(out_zs["text_feat"].detach(), dim=-1)

            tok_d = model.model.tokenizer(
                descs, return_tensors="pt", padding=True, truncation=True, max_length=512
            ).to(device)
            t_out = model.model.Qformer.bert(
                tok_d.input_ids, attention_mask=tok_d.attention_mask, return_dict=True
            )
            text_cls_norm = F.normalize(t_out.last_hidden_state[:, 0, :].float(), dim=-1)
            sim_tcls = torch.matmul(text_cls_norm, ref_text_cls.T)
            top_v_tcls, top_i_tcls = torch.topk(sim_tcls, k=10, dim=-1)
            w_tcls = F.softmax(top_v_tcls / 1.0, dim=-1)
            ret_mos_tcls = torch.sum(w_tcls * ref_text_mos[top_i_tcls], dim=-1)

            ret_mos_ae50, has_ret = retrieve_prototype_mos(
                tgt_embs, ae50_gallery_mat, ae50_gallery_scores, top_k=15, temp=0.05
            )

            p4_norm = F.normalize(out_zs["pred_embs_l4"], dim=-1)
            p10_norm = F.normalize(out_zs["pred_embs_l10"], dim=-1)
            t_norm = F.normalize(tgt_embs, dim=-1)
            d4 = (1.0 - (p4_norm * t_norm).sum(dim=-1)).mean(dim=-1)
            d10 = (1.0 - (p10_norm * t_norm).sum(dim=-1)).mean(dim=-1)
            disc_0 = 0.5 * (d4 + d10)

        optimizer = torch.optim.AdamW(tta_params, lr=1e-3)
        for _ in range(5):
            optimizer.zero_grad()
            out_s = model.forward_from_img_emb(img_emb, img_atts, prompts, descs=None)
            l_d4 = compute_aux_cosine_loss(out_s["pred_embs_l4"], tgt_embs, has_emb, cos_loss_fn)
            l_d10 = compute_aux_cosine_loss(out_s["pred_embs_l10"], tgt_embs, has_emb, cos_loss_fn)
            l_desc = 0.5 * (l_d4 + l_d10)
            mm_norm = F.normalize(out_s["mm_proj"], dim=-1)
            l_itc = (1.0 - (mm_norm * text_feat_fixed).sum(dim=-1)).mean()
            loss = l_desc + 0.5 * l_itc
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            out_tta = model.forward_from_img_emb(img_emb, img_atts, prompts, descs=None)
            pred_pure = out_tta["pred_mm"]

        restore_tta_state(model, q_snap, ln_snap)

        for i in range(len(img_names)):
            records.append({
                "image_name": img_names[i],
                "prompt": prompts[i],
                "quality_desc": descs[i],
                "gt_score": float(gts[i].item()),
                "mar_zs": float(pred_zs[i].item()),
                "mar_pure": float(pred_pure[i].item()),
                "ret_mos_ae50": float(ret_mos_ae50[i].item()),
                "ret_mos_tcls": float(ret_mos_tcls[i].item()),
                "disc_0": float(disc_0[i].item()),
            })

    df_a20k_res = pd.DataFrame(records)
    alpha = np.clip((df_a20k_res["disc_0"] - 0.12) / 0.15, 0.0, 1.0)
    p_gated = (1.0 - alpha) * df_a20k_res["mar_zs"] + alpha * df_a20k_res["mar_pure"]
    df_a20k_res["mar_posthoc"] = (1.0 - 0.10 * alpha) * p_gated + (0.10 * alpha) * df_a20k_res["ret_mos_ae50"]

    df_comb_a20k = pd.read_csv(f"{COMB_DIR}/results_linear50_desc_itc_ret_A20K_layer10_run1.csv")
    df_comb_a20k = df_comb_a20k.rename(columns={"pred_before": "comb_zs", "pred_after_itc_5": "comb_tta"})
    df_a20k_merged = pd.merge(df_a20k_res, df_comb_a20k[["image_name", "comb_zs", "comb_tta"]], on="image_name")
    df_a20k_merged.to_csv(f"{OUT_DIR}/A20K_head2head.csv", index=False)

    print("\n=== A20K (N=1320) ===")
    gt = df_a20k_merged["gt_score"].values
    for col in ["comb_zs", "comb_tta", "mar_zs", "mar_pure", "mar_posthoc", "ret_mos_ae50", "ret_mos_tcls"]:
        s, p = compute_srcc_plcc(df_a20k_merged[col].values, gt)
        mae = float(np.mean(np.abs(df_a20k_merged[col].values - gt)))
        print(f"  {col:18s}: SRCC={s:.4f} | PLCC={p:.4f} | MAE={mae:.4f}")


if __name__ == "__main__":
    main()
