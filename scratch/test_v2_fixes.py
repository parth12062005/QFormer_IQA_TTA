import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import pandas as pd
import numpy as np
from tqdm import tqdm

sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/scratch")
from train_qformer_best_of_all_v2 import (
    UnifiedMARQFormer,
    HybridDataset,
    collate_fn,
    compute_srcc_plcc,
    compute_aux_cosine_loss,
    configure_tta_params,
    snapshot_tta_state,
    restore_tta_state,
    build_ae50_prototype_gallery,
    retrieve_prototype_mos,
    load_4desc_map,
    EMBEDDINGS_PT,
    CROSS_EMBEDDINGS_PT,
    EVALMI_SPLIT_DIR,
    SPLIT_BASE,
    DATASET_BASE,
    AGHI_IMG_ROOT,
    CROSS_4DESC_DIR,
    CKPT_PATH,
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def main():
    emb_dict = torch.load(EMBEDDINGS_PT, map_location="cpu")
    cross_emb_dict = torch.load(CROSS_EMBEDDINGS_PT, map_location="cpu")
    merged_emb = {}
    merged_emb.update(emb_dict)
    merged_emb.update(cross_emb_dict)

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

    # Build V2's OWN text_feat / text_cls gallery from EvalMI 3000 prototypes!
    df_proto = pd.read_csv(f"{EVALMI_SPLIT_DIR}/evalmi_3000_prototypes_clean.csv")
    df_proto.columns = df_proto.columns.str.strip()
    evalmi_4d = load_4desc_map("/home/ovais/QFormer_IQA_TTA/checkpoints/evalmi_4desc/evalmi_train_4desc_Llama-3.2-11B-Vision-Instruct.csv")
    df_proto["q_desc"] = df_proto["image_name"].astype(str).map(lambda x: evalmi_4d.get(x, ""))
    df_proto["q_desc"] = np.where(df_proto["q_desc"].str.len() > 5, df_proto["q_desc"], df_proto["clean_desc"].astype(str))

    v2_tcls_list, v2_tfeat_list = [], []
    descs_proto = df_proto["q_desc"].tolist()
    with torch.no_grad():
        for i in range(0, len(descs_proto), 64):
            batch_d = descs_proto[i:i+64]
            tok = model.model.tokenizer(batch_d, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
            out_b = model.model.Qformer.bert(tok.input_ids, attention_mask=tok.attention_mask, return_dict=True)
            cls_h = out_b.last_hidden_state[:, 0, :].float()
            tfeat = model.model.text_proj(cls_h)
            v2_tcls_list.append(F.normalize(cls_h, dim=-1))
            v2_tfeat_list.append(F.normalize(tfeat, dim=-1))
    ref_v2_tcls = torch.cat(v2_tcls_list, dim=0)
    ref_v2_tfeat = torch.cat(v2_tfeat_list, dim=0)
    ref_v2_mos = torch.tensor(df_proto["gt_score"].values, dtype=torch.float32, device=device)

    ae50_gallery_mat, ae50_gallery_scores = build_ae50_prototype_gallery(
        emb_dict, f"{EVALMI_SPLIT_DIR}/evalmi_train_full_gen_responses_PT1.csv", device
    )

    # Prepare datasets
    df_aghi = pd.read_csv(f"{SPLIT_BASE}/AGHI-QA/aghiqa_test_full_gen_responses_PT1.csv")
    df_aghi.columns = df_aghi.columns.str.strip()
    aghi_4d = load_4desc_map(f"{CROSS_4DESC_DIR}/AGHI-QA_4desc.csv")
    df_aghi["quality_desc"] = df_aghi["image_name"].astype(str).map(lambda x: aghi_4d.get(x, ""))
    df_aghi["quality_desc"] = np.where(df_aghi["quality_desc"].str.len() > 5, df_aghi["quality_desc"], df_aghi["gen_answer"].astype(str))

    df_a20k = pd.read_csv(f"{SPLIT_BASE}/A20K_new/A20k_test_full_PT1_normalized.csv")
    df_a20k.columns = df_a20k.columns.str.strip()
    a20k_root = f"{DATASET_BASE}/agiqa-20k/AIGCQA-30K-Image/train"
    df_a20k = df_a20k[df_a20k["image_name"].apply(lambda x: os.path.exists(os.path.join(a20k_root, str(x))))].reset_index(drop=True)
    a20k_4d = load_4desc_map(f"{CROSS_4DESC_DIR}/A20K_4desc.csv")
    df_a20k["quality_desc"] = df_a20k["image_name"].astype(str).map(lambda x: a20k_4d.get(x, ""))
    df_a20k["quality_desc"] = np.where(df_a20k["quality_desc"].str.len() > 5, df_a20k["quality_desc"], df_a20k["gen_answer"].astype(str))

    df_qeval = pd.read_csv(f"{SPLIT_BASE}/QEval_new/qeval_test_full_gen_responses_PT1_normalized.csv")
    df_qeval.columns = df_qeval.columns.str.strip()
    qeval_root = f"{DATASET_BASE}/Q-Eval-100K"
    df_qeval = df_qeval[df_qeval["image_name"].apply(lambda x: os.path.exists(os.path.join(qeval_root, str(x))))].reset_index(drop=True)
    qeval_4d = load_4desc_map(f"{CROSS_4DESC_DIR}/Q-Eval_4desc.csv")
    df_qeval["quality_desc"] = df_qeval["image_name"].astype(str).map(lambda x: qeval_4d.get(x, ""))
    df_qeval["quality_desc"] = np.where(df_qeval["quality_desc"].str.len() > 5, df_qeval["quality_desc"], df_qeval["gen_answer"].astype(str))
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

    benchmarks = [
        ("AGHI-QA (800)", df_aghi, AGHI_IMG_ROOT),
        ("AGIQA-20K (1320)", df_a20k, a20k_root),
        ("Q-Eval (500)", df_qeval_sub, qeval_root),
    ]

    tta_params = configure_tta_params(model)
    q_snap, ln_snap = snapshot_tta_state(model)
    cos_loss_fn = nn.CosineEmbeddingLoss(reduction="mean")

    for b_name, b_df, b_root in benchmarks:
        ds = HybridDataset(b_root, b_df, embeddings_dict=merged_emb, desc_col="quality_desc")
        loader = DataLoader(ds, batch_size=32, shuffle=False, collate_fn=collate_fn, num_workers=4)

        gts_all = []
        p_zs, p_txt, p_ret_tcls, p_ret_tfeat, p_ret_ae50 = [], [], [], [], []
        p_noitc_s5, p_noitc_s10 = [], []
        p_inloop_s5 = []
        disc_all = []

        for batch in tqdm(loader, desc=b_name):
            imgs = batch["images"].to(device)
            prompts = batch["prompts"]
            descs = batch["descs"]
            img_names = batch["image_names"]
            gt = batch["gt_scores"].to(device)
            tgt_embs = batch["desc_embeddings"].to(device)
            has_emb = batch["has_emb"].to(device)

            with torch.no_grad():
                img_emb, img_atts = model.extract_visual_features(imgs)
                out_zs = model.forward_from_img_emb(img_emb, img_atts, prompts, descs)
                pred_zs = out_zs["pred_mm"]
                pred_txt = out_zs["pred_text"]

                tok_d = model.model.tokenizer(descs, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
                t_out = model.model.Qformer.bert(tok_d.input_ids, attention_mask=tok_d.attention_mask, return_dict=True)
                cls_h = t_out.last_hidden_state[:, 0, :].float()
                tcls_n = F.normalize(cls_h, dim=-1)
                tfeat_n = F.normalize(model.model.text_proj(cls_h), dim=-1)

                # V2's own gallery retrieval
                sim_c = torch.matmul(tcls_n, ref_v2_tcls.T)
                tv_c, ti_c = torch.topk(sim_c, k=10, dim=-1)
                ret_c = torch.sum(F.softmax(tv_c / 0.05, dim=-1) * ref_v2_mos[ti_c], dim=-1)

                sim_f = torch.matmul(tfeat_n, ref_v2_tfeat.T)
                tv_f, ti_f = torch.topk(sim_f, k=10, dim=-1)
                ret_f = torch.sum(F.softmax(tv_f / 0.05, dim=-1) * ref_v2_mos[ti_f], dim=-1)

                ret_ae50, has_ret = retrieve_prototype_mos(tgt_embs, ae50_gallery_mat, ae50_gallery_scores, top_k=15, temp=0.05)

                p4_norm = F.normalize(out_zs["pred_embs_l4"], dim=-1)
                p10_norm = F.normalize(out_zs["pred_embs_l10"], dim=-1)
                t_norm = F.normalize(tgt_embs, dim=-1)
                d4 = (1.0 - (p4_norm * t_norm).sum(dim=-1)).mean(dim=-1)
                d10 = (1.0 - (p10_norm * t_norm).sum(dim=-1)).mean(dim=-1)
                disc_0 = 0.5 * (d4 + d10)

            # Test 1: Pure Desc TTA WITHOUT unaligned l_itc (lambda_itc = 0.0)
            optimizer = torch.optim.AdamW(tta_params, lr=2e-3)
            for s in range(1, 11):
                optimizer.zero_grad()
                out_s = model.forward_from_img_emb(img_emb, img_atts, prompts, descs=None)
                l_d4 = compute_aux_cosine_loss(out_s["pred_embs_l4"], tgt_embs, has_emb, cos_loss_fn)
                l_d10 = compute_aux_cosine_loss(out_s["pred_embs_l10"], tgt_embs, has_emb, cos_loss_fn)
                loss = 0.7 * l_d10 + 0.3 * l_d4
                loss.backward()
                optimizer.step()
                if s in (5, 10):
                    with torch.no_grad():
                        p_s = model.forward_from_img_emb(img_emb, img_atts, prompts, descs=None)["pred_mm"]
                        if s == 5:
                            p_noitc_s5.append(p_s.cpu())
                        else:
                            p_noitc_s10.append(p_s.cpu())
            restore_tta_state(model, q_snap, ln_snap)

            # Test 2: In-Loop Regressor-Guided TTA (Desc + SmoothL1 to Gated Target)
            with torch.no_grad():
                alpha_g = torch.clamp((disc_0 - 0.08) / 0.15, min=0.0, max=1.0)
                # Gated target blends pred_zs with V2's own text_feat retrieval + pred_text
                txt_anchor = 0.5 * pred_txt + 0.5 * ret_f
                y_target = (1.0 - 0.25 * alpha_g) * pred_zs + (0.25 * alpha_g) * txt_anchor

            optimizer = torch.optim.AdamW(tta_params, lr=2e-3)
            for s in range(5):
                optimizer.zero_grad()
                out_s = model.forward_from_img_emb(img_emb, img_atts, prompts, descs=None)
                l_d4 = compute_aux_cosine_loss(out_s["pred_embs_l4"], tgt_embs, has_emb, cos_loss_fn)
                l_d10 = compute_aux_cosine_loss(out_s["pred_embs_l10"], tgt_embs, has_emb, cos_loss_fn)
                l_reg = F.mse_loss(out_s["pred_mm"], y_target.detach())
                loss = 0.7 * l_d10 + 0.3 * l_d4 + 0.5 * l_reg
                loss.backward()
                optimizer.step()
            with torch.no_grad():
                p_in = model.forward_from_img_emb(img_emb, img_atts, prompts, descs=None)["pred_mm"]
                p_inloop_s5.append(p_in.cpu())
            restore_tta_state(model, q_snap, ln_snap)

            gts_all.append(gt.cpu())
            p_zs.append(pred_zs.cpu())
            p_txt.append(pred_txt.cpu())
            p_ret_tcls.append(ret_c.cpu())
            p_ret_tfeat.append(ret_f.cpu())
            p_ret_ae50.append(ret_ae50.cpu())
            disc_all.append(disc_0.cpu())

        g = torch.cat(gts_all).numpy()
        zs = torch.cat(p_zs).numpy()
        txt = torch.cat(p_txt).numpy()
        rc = torch.cat(p_ret_tcls).numpy()
        rf = torch.cat(p_ret_tfeat).numpy()
        ra = torch.cat(p_ret_ae50).numpy()
        s5 = torch.cat(p_noitc_s5).numpy()
        s10 = torch.cat(p_noitc_s10).numpy()
        in5 = torch.cat(p_inloop_s5).numpy()

        print(f"\n================ {b_name} ================")
        for label, arr in [
            ("Zero-Shot (pred_mm)", zs),
            ("Unimodal Text Head (pred_text)", txt),
            ("V2 Own Gallery (text_cls)", rc),
            ("V2 Own Gallery (text_feat)", rf),
            ("AE-50 Gallery", ra),
            ("Pure Desc TTA (no ITC, s=5, lr=2e-3)", s5),
            ("Pure Desc TTA (no ITC, s=10, lr=2e-3)", s10),
            ("In-Loop Reg+Desc TTA (s=5)", in5),
            ("Blend: 0.85*s5 + 0.15*pred_text", 0.85*s5 + 0.15*txt),
            ("Blend: 0.85*s5 + 0.15*ret_tfeat", 0.85*s5 + 0.15*rf),
            ("Blend: 0.80*s10 + 0.10*txt + 0.10*rf", 0.80*s10 + 0.10*txt + 0.10*rf),
        ]:
            sr, pl = compute_srcc_plcc(arr, g)
            zs_sr, zs_pl = compute_srcc_plcc(zs, g)
            print(f"  {label:40s}: SRCC={sr:.4f} ({sr-zs_sr:+.4f}) | PLCC={pl:.4f} ({pl-zs_pl:+.4f})")

if __name__ == "__main__":
    main()
