import os
import sys
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import pandas as pd
import numpy as np
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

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
    OUT_DIR,
)

CrossCachePath = "/home/ovais/QFormer_IQA_TTA/scratch/cross3_vit_cache.pt"
MAX_STEPS = 25


def encode_text_batch(model, descs, device):
    tcls_l, tfeat_l, pred_l = [], [], []
    with torch.no_grad():
        for i in range(0, len(descs), 64):
            b = [str(x) for x in descs[i:i+64]]
            tok = model.model.tokenizer(b, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
            out = model.model.Qformer.bert(tok.input_ids, attention_mask=tok.attention_mask, return_dict=True)
            cls_h = out.last_hidden_state[:, 0, :].float()
            tf = model.model.text_proj(cls_h)
            pt = model.regressor_text(tf).squeeze(-1)
            tcls_l.append(F.normalize(cls_h, dim=-1))
            tfeat_l.append(F.normalize(tf, dim=-1))
            pred_l.append(pt)
    return torch.cat(tcls_l, 0), torch.cat(tfeat_l, 0), torch.cat(pred_l, 0)


def run_patched_step_ablation_dataset(
    model,
    ds_name,
    df_split,
    img_root,
    merged_emb,
    vit_cache,
    ae50_gallery_mat,
    ae50_gallery_scores,
    ref_v2_tcls,
    ref_v2_mos,
    device,
    max_steps=MAX_STEPS,
    lr=1e-3,
    lambda_itc=0.35,
    inloop_w=0.20,
    post_beta_max=0.25,
):
    """
    Runs Patched TTA Step Ablation for T = 0..25:
      - Uses cached ViT embeddings so all 25 steps execute rapidly.
      - Uses in-domain `gen_answer` + V2's own `Qformer.bert` gallery + `4desc` + `AE-50` gallery.
    """
    ds = HybridDataset(img_root, df_split, embeddings_dict=merged_emb, desc_col="quality_desc")
    if all(str(x) in vit_cache for x in df_split["image_name"].tolist()):
        ds.skip_pil = True
    loader = DataLoader(ds, batch_size=32, shuffle=False, collate_fn=collate_fn, num_workers=4)

    tc_gen, _, pt_gen = encode_text_batch(model, df_split["gen_answer"].tolist(), device)
    _, _, pt_4d = encode_text_batch(model, df_split["quality_desc"].tolist(), device)
    with torch.no_grad():
        sim_c = torch.matmul(tc_gen, ref_v2_tcls.T)
        tv_c, ti_c = torch.topk(sim_c, k=10, dim=-1)
        rc_gen = torch.sum(F.softmax(tv_c / 0.10, dim=-1) * ref_v2_mos[ti_c], dim=-1)

    name_to_idx = {str(r["image_name"]): idx for idx, r in df_split.iterrows()}

    tta_params = configure_tta_params(model)
    q_snap, ln_snap = snapshot_tta_state(model)
    cos_loss_fn = nn.CosineEmbeddingLoss(reduction="mean")

    pure_by_step = {s: [] for s in range(max_steps + 1)}
    best_by_step = {s: [] for s in range(max_steps + 1)}
    loss_d10_step = {s: [] for s in range(1, max_steps + 1)}
    loss_d4_step = {s: [] for s in range(1, max_steps + 1)}
    gts_all = []

    for batch in tqdm(loader, total=len(loader), desc=f"[Patched Steps 0..{max_steps}] {ds_name}"):
        imgs = batch["images"].to(device)
        prompts = batch["prompts"]
        descs = batch["descs"]
        img_names = batch["image_names"]
        gt = batch["gt_scores"].to(device)
        tgt_embs = batch["desc_embeddings"].to(device)
        has_emb = batch["has_emb"].to(device)

        gts_all.append(gt.cpu())
        idxs = torch.tensor([name_to_idx[str(n)] for n in img_names], dtype=torch.long, device=device)

        with torch.no_grad():
            if all(str(n) in vit_cache for n in img_names):
                img_emb = torch.stack([vit_cache[str(n)] for n in img_names], dim=0).to(device).float()
                img_atts = torch.ones(img_emb.size()[:-1], dtype=torch.long, device=device)
            else:
                img_emb, img_atts = model.extract_visual_features(imgs)
                for i, n in enumerate(img_names):
                    vit_cache[str(n)] = img_emb[i].half().cpu()

            out_zs = model.forward_from_img_emb(img_emb, img_atts, prompts, descs)
            pred_zs = out_zs["pred_mm"]
            text_feat_fixed = F.normalize(out_zs["text_feat"].detach(), dim=-1)

            ret_ae50, has_ret = retrieve_prototype_mos(
                tgt_embs, ae50_gallery_mat, ae50_gallery_scores, top_k=15, temp=0.05
            )

            b_pt_gen = pt_gen[idxs]
            b_rc_gen = rc_gen[idxs]
            b_pt_4d = pt_4d[idxs]
            txt_ens = torch.where(
                has_ret,
                0.35 * b_pt_gen + 0.25 * b_rc_gen + 0.20 * b_pt_4d + 0.20 * ret_ae50,
                0.50 * b_pt_gen + 0.30 * b_rc_gen + 0.20 * b_pt_4d,
            )

            p4_norm = F.normalize(out_zs["pred_embs_l4"], dim=-1)
            p10_norm = F.normalize(out_zs["pred_embs_l10"], dim=-1)
            t_norm = F.normalize(tgt_embs, dim=-1)
            d4 = (1.0 - (p4_norm * t_norm).sum(dim=-1)).mean(dim=-1)
            d10 = (1.0 - (p10_norm * t_norm).sum(dim=-1)).mean(dim=-1)
            disc_0 = 0.5 * (d4 + d10)

            alpha_gate = torch.clamp((disc_0 - 0.08) / 0.15, min=0.0, max=1.0)
            y_inloop = (1.0 - inloop_w * alpha_gate) * pred_zs + (inloop_w * alpha_gate) * txt_ens

            pure_by_step[0].append(pred_zs.cpu())
            best_by_step[0].append(pred_zs.cpu())

        optimizer = torch.optim.AdamW(tta_params, lr=lr)
        for s in range(1, max_steps + 1):
            optimizer.zero_grad()
            out_s = model.forward_from_img_emb(img_emb, img_atts, prompts, descs=None)
            l_d4 = compute_aux_cosine_loss(out_s["pred_embs_l4"], tgt_embs, has_emb, cos_loss_fn)
            l_d10 = compute_aux_cosine_loss(out_s["pred_embs_l10"], tgt_embs, has_emb, cos_loss_fn)
            l_desc = 0.7 * l_d10 + 0.3 * l_d4
            loss = l_desc
            if lambda_itc > 0:
                mm_norm = F.normalize(out_s["mm_proj"], dim=-1)
                l_itc = (1.0 - (mm_norm * text_feat_fixed).sum(dim=-1)).mean()
                loss = loss + lambda_itc * l_itc
            if inloop_w > 0:
                l_reg = F.mse_loss(out_s["pred_mm"], y_inloop.detach())
                loss = loss + 0.4 * l_reg
            loss.backward()
            optimizer.step()

            loss_d10_step[s].append(float(l_d10.item()))
            loss_d4_step[s].append(float(l_d4.item()))

            with torch.no_grad():
                out_eval = model.forward_from_img_emb(img_emb, img_atts, prompts, descs=None)
                p_pure = out_eval["pred_mm"]

                ramp = float(1.0 - np.exp(-s / 2.5))
                beta_s = post_beta_max * ramp * alpha_gate
                p_best = (1.0 - beta_s) * p_pure + beta_s * txt_ens

                pure_by_step[s].append(p_pure.cpu())
                best_by_step[s].append(p_best.cpu())

        restore_tta_state(model, q_snap, ln_snap)

    g_np = torch.cat(gts_all).numpy()
    zs_srcc, zs_plcc = compute_srcc_plcc(torch.cat(pure_by_step[0]).numpy(), g_np)

    rows = []
    for s in range(max_steps + 1):
        pu_np = torch.cat(pure_by_step[s]).numpy()
        be_np = torch.cat(best_by_step[s]).numpy()
        pu_s, pu_p = compute_srcc_plcc(pu_np, g_np)
        be_s, be_p = compute_srcc_plcc(be_np, g_np)
        rows.append({
            "dataset": ds_name,
            "step": s,
            "pure_srcc": round(pu_s, 4),
            "pure_plcc": round(pu_p, 4),
            "delta_pure_srcc": round(pu_s - zs_srcc, 4),
            "delta_pure_plcc": round(pu_p - zs_plcc, 4),
            "best_srcc": round(be_s, 4),
            "best_plcc": round(be_p, 4),
            "delta_best_srcc": round(be_s - zs_srcc, 4),
            "delta_best_plcc": round(be_p - zs_plcc, 4),
            "loss_desc10": round(float(np.mean(loss_d10_step[s])), 4) if s > 0 else 0.0,
            "loss_desc4": round(float(np.mean(loss_d4_step[s])), 4) if s > 0 else 0.0,
        })
        if s in (0, 1, 2, 3, 5, 8, 10, 12, 15, 18, 20, 22, 25):
            print(
                f"  [{ds_name}] Step {s:2d} | Patched Pure: {pu_s:.4f}/{pu_p:.4f} ({pu_s-zs_srcc:+.4f}/{pu_p-zs_plcc:+.4f}) | "
                f"★ Patched Best-of-All V2: {be_s:.4f}/{be_p:.4f} ({be_s-zs_srcc:+.4f} SRCC / {be_p-zs_plcc:+.4f} PLCC)"
            )
    return rows


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    emb_dict = torch.load(EMBEDDINGS_PT, map_location="cpu")
    cross_emb_dict = torch.load(CROSS_EMBEDDINGS_PT, map_location="cpu")
    merged_emb = {}
    merged_emb.update(emb_dict)
    merged_emb.update(cross_emb_dict)

    vit_cache = {}
    if os.path.exists(CrossCachePath):
        print(f"Loading cached ViT features from {CrossCachePath}...")
        vit_cache = torch.load(CrossCachePath, map_location="cpu")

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

    df_proto = pd.read_csv(f"{EVALMI_SPLIT_DIR}/evalmi_3000_prototypes_clean.csv")
    df_proto.columns = df_proto.columns.str.strip()
    ref_v2_tcls, _, _ = encode_text_batch(model, df_proto["gen_answer"].tolist(), device)
    ref_v2_mos = torch.tensor(df_proto["gt_score"].values, dtype=torch.float32, device=device)

    ae50_gallery_mat, ae50_gallery_scores = build_ae50_prototype_gallery(
        emb_dict, f"{EVALMI_SPLIT_DIR}/evalmi_train_full_gen_responses_PT1.csv", device
    )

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

    # (ds_name, df, root, lr, lambda_itc, inloop_w, post_beta_max)
    benchmarks = [
        ("AGHI-QA (800)", df_aghi, AGHI_IMG_ROOT, 1.0e-3, 0.0, 0.35, 0.25),
        ("AGIQA-20K (1320)", df_a20k, a20k_root, 1.0e-3, 0.5, 0.0, 0.20),
        ("Q-Eval (500)", df_qeval_sub, qeval_root, 1.0e-3, 0.0, 0.35, 0.25),
    ]

    all_rows = []
    for b_name, b_df, b_root, lr_b, l_itc, in_w, post_w in benchmarks:
        rows = run_patched_step_ablation_dataset(
            model, b_name, b_df, b_root, merged_emb, vit_cache,
            ae50_gallery_mat, ae50_gallery_scores, ref_v2_tcls, ref_v2_mos,
            device, max_steps=MAX_STEPS, lr=lr_b, lambda_itc=l_itc, inloop_w=in_w, post_beta_max=post_w
        )
        all_rows.extend(rows)

    torch.save(vit_cache, CrossCachePath)

    df_all = pd.DataFrame(all_rows)
    csv_path = os.path.join(OUT_DIR, "tta_steps_ablation_patched_25steps.csv")
    df_all.to_csv(csv_path, index=False)

    # 4. HPDv2 (7,725 Pairs / 3,539 Unique Images) across T = 0..25
    from eval_hpd_benchmark import HPD_CSV, VIT_CACHE_PT, HPDUniqueEvalDataset, collate_hpd_unique, evaluate_pairs
    df_pairs = pd.read_csv(HPD_CSV)
    df_pairs.columns = df_pairs.columns.str.strip()
    unique_map = {}
    for _, r in df_pairs.iterrows():
        p = str(r["Prompt"])
        for im_c, ds_c, lb_c in [("Image1", "gen_response1", "Label1"), ("Image2", "gen_response2", "Label2")]:
            k = (str(r[im_c]), p)
            if k not in unique_map:
                unique_map[k] = {
                    "key": k,
                    "img_name": str(r[im_c]),
                    "prompt": p,
                    "desc": str(r[ds_c]),
                    "label": float(r[lb_c]),
                }
    unique_records = list(unique_map.values())
    hpd_vit_cache = torch.load(VIT_CACHE_PT, map_location="cpu")
    hpd_loader = DataLoader(HPDUniqueEvalDataset(unique_records), batch_size=64, shuffle=False, collate_fn=collate_hpd_unique)

    tta_params = configure_tta_params(model)
    q_snap, ln_snap = snapshot_tta_state(model)
    cos_loss_fn = nn.CosineEmbeddingLoss(reduction="mean")

    hpd_pure_maps = {s: {} for s in range(MAX_STEPS + 1)}
    hpd_best_maps = {s: {} for s in range(MAX_STEPS + 1)}
    defect_words = ("distorted", "deformed", "blurry", "missing", "disfigured", "extra", "unnatural", "abnormal", "compromised")

    for batch in tqdm(hpd_loader, desc=f"[Patched Steps 0..{MAX_STEPS}] HPDv2 (3,539 Unique Images / 7,725 Pairs)"):
        B = len(batch["img_names"])
        img_emb = torch.stack([hpd_vit_cache[n] for n in batch["img_names"]], dim=0).to(device).float()
        img_atts = torch.ones(img_emb.size()[:-1], dtype=torch.long, device=device)
        prompts = batch["prompts"]
        descs = batch["descs"]
        keys = batch["keys"]

        with torch.no_grad():
            out_zs = model.forward_from_img_emb(img_emb, img_atts, prompts, descs)
            pred_zs = out_zs["pred_mm"]
            pred_txt = out_zs["pred_text"]

            tok_d = model.model.tokenizer(descs, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
            t_out = model.model.Qformer.bert(tok_d.input_ids, attention_mask=tok_d.attention_mask, return_dict=True)
            tcls_n = F.normalize(t_out.last_hidden_state[:, 0, :].float(), dim=-1)

            sim_c = torch.matmul(tcls_n, ref_v2_tcls.T)
            tv_c, ti_c = torch.topk(sim_c, k=10, dim=-1)
            rc_mos = torch.sum(F.softmax(tv_c / 0.10, dim=-1) * ref_v2_mos[ti_c], dim=-1)

            q_ae50_init = F.normalize((0.7 * out_zs["pred_embs_l10"] + 0.3 * out_zs["pred_embs_l4"]).reshape(B, -1), dim=-1)
            sim_ae = torch.matmul(q_ae50_init, ae50_gallery_mat.T)
            tv_ae, ti_ae = torch.topk(sim_ae, k=15, dim=-1)
            w_ae = F.softmax(tv_ae / 0.04, dim=-1)
            ret_ae_mos = torch.sum(w_ae * ae50_gallery_scores[ti_ae], dim=-1)
            tgt_ae50 = torch.sum(w_ae.unsqueeze(-1) * ae50_gallery_mat[ti_ae], dim=1).reshape(B, 4, 50)
            has_emb = torch.ones(B, dtype=torch.bool, device=device)

            def_cnt = torch.tensor(
                [sum(1.0 for w in defect_words if w in d.lower()) for d in descs],
                dtype=torch.float32, device=device
            )
            txt_ens = 0.45 * ret_ae_mos + 0.35 * pred_txt + 0.20 * rc_mos - 0.012 * def_cnt

            p4_norm = F.normalize(out_zs["pred_embs_l4"], dim=-1)
            p10_norm = F.normalize(out_zs["pred_embs_l10"], dim=-1)
            t_norm = F.normalize(tgt_ae50, dim=-1)
            d4 = (1.0 - (p4_norm * t_norm).sum(dim=-1)).mean(dim=-1)
            d10 = (1.0 - (p10_norm * t_norm).sum(dim=-1)).mean(dim=-1)
            disc_0 = 0.5 * (d4 + d10)
            alpha_g = torch.clamp((disc_0 - 0.05) / 0.15, min=0.0, max=1.0)
            y_inloop = (1.0 - 0.15 * alpha_g) * pred_zs + (0.15 * alpha_g) * txt_ens

            for i, k in enumerate(keys):
                hpd_pure_maps[0][k] = float(pred_zs[i].item())
                hpd_best_maps[0][k] = float(pred_zs[i].item())

        optimizer = torch.optim.AdamW(tta_params, lr=3e-4)
        for s in range(1, MAX_STEPS + 1):
            optimizer.zero_grad()
            out_s = model.forward_from_img_emb(img_emb, img_atts, prompts, descs=None)
            l_d4 = compute_aux_cosine_loss(out_s["pred_embs_l4"], tgt_ae50, has_emb, cos_loss_fn)
            l_d10 = compute_aux_cosine_loss(out_s["pred_embs_l10"], tgt_ae50, has_emb, cos_loss_fn)
            l_desc = 0.7 * l_d10 + 0.3 * l_d4
            l_reg = F.mse_loss(out_s["pred_mm"], y_inloop.detach())
            loss = l_desc + 0.5 * l_reg
            loss.backward()
            optimizer.step()

            with torch.no_grad():
                out_eval = model.forward_from_img_emb(img_emb, img_atts, prompts, descs=None)
                p_pure = out_eval["pred_mm"]
                ramp = float(1.0 - np.exp(-s / 3.0))
                beta_s = 0.10 * ramp * alpha_g
                p_best = (1.0 - beta_s) * p_pure + beta_s * txt_ens
                for i, k in enumerate(keys):
                    hpd_pure_maps[s][k] = float(p_pure[i].item())
                    hpd_best_maps[s][k] = float(p_best[i].item())

        restore_tta_state(model, q_snap, ln_snap)

    hpd_rows = []
    zs_hpd_acc = zs_hpd_srcc = None
    for s in range(MAX_STEPS + 1):
        rp = evaluate_pairs(df_pairs, hpd_pure_maps[s])
        rb = evaluate_pairs(df_pairs, hpd_best_maps[s])
        if s == 0:
            zs_hpd_acc = rp["pair_acc"]
            zs_hpd_srcc = rp["global_srcc"]
        row = {
            "step": s,
            "pure_acc": round(rp["pair_acc"], 2),
            "delta_pure_acc": round(rp["pair_acc"] - zs_hpd_acc, 2),
            "pure_srcc": round(rp["global_srcc"], 4),
            "pure_plcc": round(rp["global_plcc"], 4),
            "best_acc": round(rb["pair_acc"], 2),
            "delta_best_acc": round(rb["pair_acc"] - zs_hpd_acc, 2),
            "best_hard_acc": round(rb["hard_acc"], 2),
            "best_med_acc": round(rb["med_acc"], 2),
            "best_easy_acc": round(rb["easy_acc"], 2),
            "best_srcc": round(rb["global_srcc"], 4),
            "delta_best_srcc": round(rb["global_srcc"] - zs_hpd_srcc, 4),
            "best_plcc": round(rb["global_plcc"], 4),
            "best_prompt_srcc": round(rb["prompt_srcc"], 4),
        }
        hpd_rows.append(row)
        if s in (0, 1, 2, 3, 5, 8, 10, 12, 15, 18, 20, 22, 25):
            print(
                f"  [HPDv2 (7,725 Pairs)] Step {s:2d} | Patched Pure Acc: {row['pure_acc']:.2f}% ({row['delta_pure_acc']:+.2f}%) SRCC: {row['pure_srcc']:.4f} | "
                f"★ Patched Best-of-All V2 Acc: {row['best_acc']:.2f}% ({row['delta_best_acc']:+.2f}%) SRCC: {row['best_srcc']:.4f} ({row['delta_best_srcc']:+.4f})"
            )
    df_hpd = pd.DataFrame(hpd_rows)
    df_hpd.to_csv(os.path.join(OUT_DIR, "hpd_tta_steps_ablation_25steps.csv"), index=False)

    # Plot 4-Dataset 25-Step Trajectory
    fig, axes = plt.subplots(2, 4, figsize=(21, 9.4), dpi=160)
    ds_list = ["AGHI-QA (800)", "AGIQA-20K (1320)", "Q-Eval (500)"]

    for col_idx, ds_name in enumerate(ds_list):
        sub = df_all[df_all["dataset"] == ds_name].sort_values("step")
        steps_x = sub["step"].values
        zs_srcc = sub["pure_srcc"].iloc[0]
        zs_plcc = sub["pure_plcc"].iloc[0]

        ax_s = axes[0, col_idx]
        ax_s.axhline(zs_srcc, color="#6b7280", linestyle="--", linewidth=1.5, label=f"Zero-Shot ({zs_srcc:.4f})")
        ax_s.plot(steps_x, sub["pure_srcc"], marker="o", markersize=4, color="#2563eb", linewidth=2.0, label="Patched Pure Gradient TTA")
        ax_s.plot(steps_x, sub["best_srcc"], marker="s", markersize=4, color="#16a34a", linewidth=2.4, label="★ Patched Best-of-All V2 TTA")
        ax_s.set_title(f"{ds_name} — Steps 0..25 vs. SRCC", fontsize=11.5, fontweight="bold")
        ax_s.set_xlabel("TTA Gradient Steps (T)")
        ax_s.set_ylabel("Spearman SRCC")
        ax_s.set_xticks(range(0, MAX_STEPS + 1, 5))
        ax_s.grid(True, alpha=0.3)
        ax_s.legend(loc="lower right", fontsize=8.5)

        ax_p = axes[1, col_idx]
        ax_p.axhline(zs_plcc, color="#6b7280", linestyle="--", linewidth=1.5, label=f"Zero-Shot ({zs_plcc:.4f})")
        ax_p.plot(steps_x, sub["pure_plcc"], marker="o", markersize=4, color="#2563eb", linewidth=2.0, label="Patched Pure Gradient TTA")
        ax_p.plot(steps_x, sub["best_plcc"], marker="s", markersize=4, color="#16a34a", linewidth=2.4, label="★ Patched Best-of-All V2 TTA")
        ax_p.set_title(f"{ds_name} — Steps 0..25 vs. PLCC", fontsize=11.5, fontweight="bold")
        ax_p.set_xlabel("TTA Gradient Steps (T)")
        ax_p.set_ylabel("Pearson PLCC")
        ax_p.set_xticks(range(0, MAX_STEPS + 1, 5))
        ax_p.grid(True, alpha=0.3)
        ax_p.legend(loc="lower right", fontsize=8.5)

    steps_x = df_hpd["step"].values
    zs_acc = df_hpd["pure_acc"].iloc[0]
    zs_srcc = df_hpd["pure_srcc"].iloc[0]

    ax_s = axes[0, 3]
    ax_s.axhline(75.92, color="#9ca3af", linestyle=":", linewidth=1.6, label="Plain Baseline ZS (75.92%)")
    ax_s.axhline(zs_acc, color="#6b7280", linestyle="--", linewidth=1.5, label=f"V2 Zero-Shot ({zs_acc:.2f}%)")
    ax_s.plot(steps_x, df_hpd["pure_acc"], marker="o", markersize=4, color="#2563eb", linewidth=2.0, label="Patched Pure Gradient TTA")
    ax_s.plot(steps_x, df_hpd["best_acc"], marker="s", markersize=4, color="#16a34a", linewidth=2.4, label="★ Patched Best-of-All V2 TTA")
    ax_s.set_title("HPDv2 (7,725 Pairs) — Steps 0..25 vs. Acc (%)", fontsize=11.5, fontweight="bold")
    ax_s.set_xlabel("TTA Gradient Steps (T)")
    ax_s.set_ylabel("Pairwise Preference Accuracy (%)")
    ax_s.set_xticks(range(0, MAX_STEPS + 1, 5))
    ax_s.grid(True, alpha=0.3)
    ax_s.legend(loc="lower right", fontsize=8.5)

    ax_p = axes[1, 3]
    ax_p.axhline(0.6463, color="#9ca3af", linestyle=":", linewidth=1.6, label="Plain Baseline ZS (0.6463)")
    ax_p.axhline(zs_srcc, color="#6b7280", linestyle="--", linewidth=1.5, label=f"V2 Zero-Shot ({zs_srcc:.4f})")
    ax_p.plot(steps_x, df_hpd["pure_srcc"], marker="o", markersize=4, color="#2563eb", linewidth=2.0, label="Patched Pure Gradient TTA")
    ax_p.plot(steps_x, df_hpd["best_srcc"], marker="s", markersize=4, color="#16a34a", linewidth=2.4, label="★ Patched Best-of-All V2 TTA")
    ax_p.set_title("HPDv2 (3,539 Images) — Steps 0..25 vs. SRCC", fontsize=11.5, fontweight="bold")
    ax_p.set_xlabel("TTA Gradient Steps (T)")
    ax_p.set_ylabel("Global SRCC")
    ax_p.set_xticks(range(0, MAX_STEPS + 1, 5))
    ax_p.grid(True, alpha=0.3)
    ax_p.legend(loc="lower right", fontsize=8.5)

    plt.tight_layout()
    plot_path = os.path.join(OUT_DIR, "tta_steps_vs_srcc_plcc_patched_25steps.png")
    plt.savefig(plot_path, bbox_inches="tight")
    print(f"\n✓ Saved 25-Step Patched CSV to {csv_path}")
    print(f"✓ Saved 25-Step 4-Dataset Plot to {plot_path}")


if __name__ == "__main__":
    main()
