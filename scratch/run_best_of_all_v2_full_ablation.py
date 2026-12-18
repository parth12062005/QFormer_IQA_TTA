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
    OUT_DIR,
)
from eval_tta_steps_patched_all import encode_text_batch, CrossCachePath

EVAL_STEPS = [5, 10, 15, 20]
MAX_STEP = 20


def prepare_dataset_features(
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
):
    """
    Precomputes and caches per-batch tensors (img_emb, prompts, tgt_embs, has_emb, gt,
    pred_zs, text_feat_fixed, disc_0, alpha_gate, and all 4 text prior sources S1..S4)
    so all Ablation 1 & Ablation 2 configurations run identically and rapidly.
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

    cached_batches = []
    for batch in tqdm(loader, total=len(loader), desc=f"[PrecomputeZS] {ds_name}"):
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

            cached_batches.append({
                "img_emb": img_emb.cpu(),
                "prompts": prompts,
                "gt": gt.cpu(),
                "tgt_embs": tgt_embs.cpu(),
                "has_emb": has_emb.cpu(),
                "pred_zs": pred_zs.cpu(),
                "text_feat_fixed": text_feat_fixed.cpu(),
                "S1_pt_gen": b_pt_gen.cpu(),
                "S2_rc_gen": b_rc_gen.cpu(),
                "S3_pt_4d": b_pt_4d.cpu(),
                "S4_ret_ae50": ret_ae50.cpu(),
                "has_ret": has_ret.cpu(),
                "txt_ens": txt_ens.cpu(),
                "alpha_gate": alpha_gate.cpu(),
            })
    return cached_batches


def run_ablation2_txt_sources(ds_name, cached_batches, post_beta_max):
    """
    Ablation 2: Evaluates each of the 4 components of `txt_ens`:
      - Standalone correlation with GT MOS
      - 0-Step Gated Post-Blend with `pred_zs` (using step s=15 ramp & alpha_gate)
      - Leave-One-Out (LOO) removal from `txt_ens`
    """
    gt = torch.cat([b["gt"] for b in cached_batches]).numpy()
    pred_zs = torch.cat([b["pred_zs"] for b in cached_batches]).numpy()
    s1 = torch.cat([b["S1_pt_gen"] for b in cached_batches]).numpy()
    s2 = torch.cat([b["S2_rc_gen"] for b in cached_batches]).numpy()
    s3 = torch.cat([b["S3_pt_4d"] for b in cached_batches]).numpy()
    s4 = torch.cat([b["S4_ret_ae50"] for b in cached_batches]).numpy()
    txt_ens = torch.cat([b["txt_ens"] for b in cached_batches]).numpy()
    alpha_gate = torch.cat([b["alpha_gate"] for b in cached_batches]).numpy()

    zs_srcc, zs_plcc = compute_srcc_plcc(pred_zs, gt)
    ramp15 = float(1.0 - np.exp(-15.0 / 2.5))
    beta15 = post_beta_max * ramp15 * alpha_gate

    sources = [
        ("M0_Zero_Shot_Visual (pred_zs)", pred_zs),
        ("S1_Direct_TextReg_PT1 (regressor_text on gen_answer, w=0.35)", s1),
        ("S2_BERT_CLS_Gallery_Retrieval (Top-10 Softmax on 3K EvalMI, w=0.25)", s2),
        ("S3_Direct_TextReg_4Desc (regressor_text on 4-Aspect LLaMA, w=0.20)", s3),
        ("S4_AE50_4x50D_Gallery_Retrieval (Top-15 Softmax on AE-50, w=0.20)", s4),
        ("LOO_Minus_S1 (0.40*S2 + 0.30*S3 + 0.30*S4)", 0.40 * s2 + 0.30 * s3 + 0.30 * s4),
        ("LOO_Minus_S2 (0.47*S1 + 0.27*S3 + 0.26*S4)", 0.47 * s1 + 0.27 * s3 + 0.26 * s4),
        ("LOO_Minus_S3 (0.44*S1 + 0.31*S2 + 0.25*S4)", 0.44 * s1 + 0.31 * s2 + 0.25 * s4),
        ("LOO_Minus_S4 (0.44*S1 + 0.31*S2 + 0.25*S3)", 0.44 * s1 + 0.31 * s2 + 0.25 * s3),
        ("All4_Full_txt_ens (0.35*S1 + 0.25*S2 + 0.20*S3 + 0.20*S4)", txt_ens),
    ]

    rows = []
    for name, vec in sources:
        st_srcc, st_plcc = compute_srcc_plcc(vec, gt)
        blend_vec = (1.0 - beta15) * pred_zs + beta15 * vec
        bl_srcc, bl_plcc = compute_srcc_plcc(blend_vec, gt)
        rows.append({
            "dataset": ds_name,
            "source": name,
            "standalone_srcc": round(st_srcc, 4),
            "standalone_plcc": round(st_plcc, 4),
            "gated_blend_srcc": round(bl_srcc, 4),
            "gated_blend_plcc": round(bl_plcc, 4),
            "delta_blend_srcc": round(bl_srcc - zs_srcc, 4),
            "delta_blend_plcc": round(bl_plcc - zs_plcc, 4),
            "rel_gain_blend_srcc_pct": round(100.0 * (bl_srcc - zs_srcc) / zs_srcc, 2),
        })
    return rows


def run_trajectory(
    model,
    cached_batches,
    device,
    lr=1e-3,
    use_desc_loss=True,
    lambda_itc=0.0,
    inloop_w=0.0,
    max_steps=MAX_STEP,
):
    """
    Runs a TTA gradient trajectory on `cached_batches` and returns `p_pure` at each step 0..max_steps.
    """
    tta_params = configure_tta_params(model)
    q_snap, ln_snap = snapshot_tta_state(model)
    cos_loss_fn = nn.CosineEmbeddingLoss(reduction="mean")

    preds_by_step = {s: [] for s in range(max_steps + 1)}

    for b in cached_batches:
        img_emb = b["img_emb"].to(device)
        img_atts = torch.ones(img_emb.size()[:-1], dtype=torch.long, device=device)
        prompts = b["prompts"]
        tgt_embs = b["tgt_embs"].to(device)
        has_emb = b["has_emb"].to(device)
        pred_zs = b["pred_zs"].to(device)
        text_feat_fixed = b["text_feat_fixed"].to(device)
        txt_ens = b["txt_ens"].to(device)
        alpha_gate = b["alpha_gate"].to(device)

        y_inloop = (1.0 - inloop_w * alpha_gate) * pred_zs + (inloop_w * alpha_gate) * txt_ens
        preds_by_step[0].append(pred_zs.cpu())

        optimizer = torch.optim.AdamW(tta_params, lr=lr)
        for s in range(1, max_steps + 1):
            optimizer.zero_grad()
            out_s = model.forward_from_img_emb(img_emb, img_atts, prompts, descs=None)
            loss = 0.0
            if use_desc_loss:
                l_d4 = compute_aux_cosine_loss(out_s["pred_embs_l4"], tgt_embs, has_emb, cos_loss_fn)
                l_d10 = compute_aux_cosine_loss(out_s["pred_embs_l10"], tgt_embs, has_emb, cos_loss_fn)
                l_desc = 0.7 * l_d10 + 0.3 * l_d4
                loss = loss + l_desc
            if lambda_itc > 0:
                mm_norm = F.normalize(out_s["mm_proj"], dim=-1)
                l_itc = (1.0 - (mm_norm * text_feat_fixed).sum(dim=-1)).mean()
                loss = loss + lambda_itc * l_itc
            if inloop_w > 0:
                l_reg = F.mse_loss(out_s["pred_mm"], y_inloop.detach())
                loss = loss + 0.4 * l_reg
            loss.backward()
            optimizer.step()

            if s in EVAL_STEPS:
                with torch.no_grad():
                    out_eval = model.forward_from_img_emb(img_emb, img_atts, prompts, descs=None)
                    preds_by_step[s].append(out_eval["pred_mm"].cpu())

        restore_tta_state(model, q_snap, ln_snap)

    return {s: torch.cat(preds_by_step[s]).numpy() for s in [0] + EVAL_STEPS}


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    emb_dict = torch.load(EMBEDDINGS_PT, map_location="cpu")
    cross_emb_dict = torch.load(CROSS_EMBEDDINGS_PT, map_location="cpu")
    merged_emb = {}
    merged_emb.update(emb_dict)
    merged_emb.update(cross_emb_dict)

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

    # Load datasets identically to eval_tta_steps_patched_all.py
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
        ("AGHI-QA (800)", df_aghi, AGHI_IMG_ROOT, 1.0e-3, 0.0, 0.35, 0.25),
        ("AGIQA-20K (1320)", df_a20k, a20k_root, 1.0e-3, 0.5, 0.0, 0.20),
        ("Q-Eval (500)", df_qeval_sub, qeval_root, 1.0e-3, 0.0, 0.35, 0.25),
    ]

    ablation2_rows = []
    ablation1_rows = []

    for ds_name, df_split, img_root, lr_b, def_itc, def_inloop_w, def_post_beta in benchmarks:
        print(f"\n==================================================================")
        print(f"Running Full Ablation on {ds_name}")
        print(f"==================================================================")
        cached_batches = prepare_dataset_features(
            model, ds_name, df_split, img_root, merged_emb, vit_cache,
            ae50_gallery_mat, ae50_gallery_scores, ref_v2_tcls, ref_v2_mos, device
        )

        # 1. Ablation 2: 4-Source Decomposition of `txt_ens`
        rows_a2 = run_ablation2_txt_sources(ds_name, cached_batches, def_post_beta)
        ablation2_rows.extend(rows_a2)

        gt = torch.cat([b["gt"] for b in cached_batches]).numpy()
        pred_zs = torch.cat([b["pred_zs"] for b in cached_batches]).numpy()
        txt_ens = torch.cat([b["txt_ens"] for b in cached_batches]).numpy()
        alpha_gate = torch.cat([b["alpha_gate"] for b in cached_batches]).numpy()
        zs_srcc, zs_plcc = compute_srcc_plcc(pred_zs, gt)

        # 2. Ablation 1: Trajectories
        print(f"  -> Running Trajectory M1 (Pure L_Desc only: lambda_itc=0, inloop_w=0)...")
        traj_m1 = run_trajectory(
            model, cached_batches, device, lr=lr_b, use_desc_loss=True, lambda_itc=0.0, inloop_w=0.0
        )

        print(f"  -> Running Trajectory M2 (Pure L_Desc + 0.5*L_ITC: lambda_itc=0.5, inloop_w=0)...")
        traj_m2 = run_trajectory(
            model, cached_batches, device, lr=lr_b, use_desc_loss=True, lambda_itc=0.5, inloop_w=0.0
        )

        inloop_test_w = def_inloop_w if def_inloop_w > 0 else 0.20
        print(f"  -> Running Trajectory M3 (L_Desc + lambda_itc={def_itc} + In-Loop Pull w={inloop_test_w})...")
        traj_m3 = run_trajectory(
            model, cached_batches, device, lr=lr_b, use_desc_loss=True, lambda_itc=def_itc, inloop_w=inloop_test_w
        )

        print(f"  -> Running Trajectory M3_NoDesc (In-Loop Pull ONLY without L_Desc, w={inloop_test_w})...")
        traj_m3_nodesc = run_trajectory(
            model, cached_batches, device, lr=lr_b, use_desc_loss=False, lambda_itc=0.0, inloop_w=inloop_test_w
        )

        # Default trajectory for this dataset in Best-of-All V2
        traj_def = traj_m3 if def_inloop_w > 0 else traj_m2

        for s in EVAL_STEPS:
            ramp = float(1.0 - np.exp(-s / 2.5))
            beta_s = def_post_beta * ramp * alpha_gate

            p_m0 = pred_zs
            p_m1 = traj_m1[s]
            p_m2 = traj_m2[s]
            p_m3 = traj_m3[s]
            p_m3_nodesc = traj_m3_nodesc[s]
            p_m4 = (1.0 - beta_s) * pred_zs + beta_s * txt_ens
            p_m5 = (1.0 - beta_s) * p_m2 + beta_s * txt_ens
            p_m6 = (1.0 - beta_s) * traj_def[s] + beta_s * txt_ens

            configs = [
                ("M0_Zero_Shot", p_m0),
                ("M1_Pure_LDesc_Only", p_m1),
                ("M2_Pure_LDesc_Plus_ITC", p_m2),
                ("M3_NoDesc_InLoop_Reg_Only", p_m3_nodesc),
                ("M3_LDesc_Plus_InLoop_Pull (Patched Pure)", p_m3),
                ("M4_ZeroShot_Plus_PostBlend (0 Grad Steps)", p_m4),
                ("M5_PureGrad_M2_Plus_PostBlend", p_m5),
                ("M6_Full_Best_of_All_V2", p_m6),
            ]
            for m_name, p_vec in configs:
                sr, pl = compute_srcc_plcc(p_vec, gt)
                ablation1_rows.append({
                    "dataset": ds_name,
                    "step": s,
                    "method": m_name,
                    "srcc": round(sr, 4),
                    "plcc": round(pl, 4),
                    "delta_srcc": round(sr - zs_srcc, 4),
                    "delta_plcc": round(pl - zs_plcc, 4),
                    "rel_gain_srcc_pct": round(100.0 * (sr - zs_srcc) / zs_srcc, 2),
                })

    df_a2 = pd.DataFrame(ablation2_rows)
    a2_csv = os.path.join(OUT_DIR, "ablation2_txt_ens_sources.csv")
    df_a2.to_csv(a2_csv, index=False)

    df_a1 = pd.DataFrame(ablation1_rows)
    a1_csv = os.path.join(OUT_DIR, "ablation1_mechanism_decomposition.csv")
    df_a1.to_csv(a1_csv, index=False)

    # 3. Ablation 3: Pretraining Factor Comparison Table
    ablation3_rows = [
        {
            "model_variant": "P00_Plain_Baseline_QFormer (Scalar MOS Only)",
            "train_rows": "32,269 (PT1)",
            "aspect_routing": "None",
            "pooler_and_loss": "MeanPool + MSE",
            "text_branch_status": "None",
            "evalmi_val_srcc": 0.8750,
            "aghi_zs_srcc": 0.5122,
            "a20k_zs_srcc": 0.7366,
            "qeval_zs_srcc": 0.3543,
            "cross3_mean_zs_srcc": round((0.5122 + 0.7366 + 0.3543) / 3.0, 4),
        },
        {
            "model_variant": "P0_Split_Forward_L4(Aes,Nat)_L10(Tech,Def)",
            "train_rows": "8,324 (LLaMA 4-Desc)",
            "aspect_routing": "L4: Aes+Nat | L10: Tech+Def",
            "pooler_and_loss": "MeanPool + MSE + 0.2*Cos(L4,L10)",
            "text_branch_status": "None (Basic Dual-Head)",
            "evalmi_val_srcc": 0.8741,
            "aghi_zs_srcc": 0.5206,
            "a20k_zs_srcc": 0.7544,
            "qeval_zs_srcc": 0.3633,
            "cross3_mean_zs_srcc": round((0.5206 + 0.7544 + 0.3633) / 3.0, 4),
        },
        {
            "model_variant": "P1_Split_Inverse_L4(Tech,Def)_L10(Aes,Nat)",
            "train_rows": "8,324 (LLaMA 4-Desc)",
            "aspect_routing": "L4: Tech+Def | L10: Aes+Nat",
            "pooler_and_loss": "MeanPool + MSE + 0.2*Cos(L4,L10)",
            "text_branch_status": "None (Basic Dual-Head)",
            "evalmi_val_srcc": 0.8751,
            "aghi_zs_srcc": 0.5384,
            "a20k_zs_srcc": 0.7591,
            "qeval_zs_srcc": 0.3817,
            "cross3_mean_zs_srcc": round((0.5384 + 0.7591 + 0.3817) / 3.0, 4),
        },
        {
            "model_variant": "P2_MAR_Unified_V1 (All-4 at L4 & L10, 8.3K Valid AE-50)",
            "train_rows": "8,324 (LLaMA 4-Desc)",
            "aspect_routing": "All 4 Aspects at L4 (0.3) & L10 (0.7)",
            "pooler_and_loss": "MeanPool + MSE + 0.25*Cos + 0.1*ITC",
            "text_branch_status": "Collapsed (Detached / Unsupervised Text MOS)",
            "evalmi_val_srcc": 0.8777,
            "aghi_zs_srcc": 0.5284,
            "a20k_zs_srcc": 0.7582,
            "qeval_zs_srcc": 0.3712,
            "cross3_mean_zs_srcc": round((0.5284 + 0.7582 + 0.3712) / 3.0, 4),
        },
        {
            "model_variant": "P3_Best_of_All_V2 (12K Hybrid + Uncollapsed Text + AttnPool + Rank)",
            "train_rows": "12,000 (8.3K AE-50 + 3.7K PT1)",
            "aspect_routing": "All 4 Aspects at L4 (0.3) & L10 (0.7)",
            "pooler_and_loss": "AttnPool(2304D) + MSE + 0.3*PairRank + 0.25*Cos + 0.1*ITC",
            "text_branch_status": "Active! 0.5*L_text_IQA (0.826 Val Text SRCC)",
            "evalmi_val_srcc": 0.8712,
            "aghi_zs_srcc": 0.5252,
            "a20k_zs_srcc": 0.7595,
            "qeval_zs_srcc": 0.3848,
            "cross3_mean_zs_srcc": round((0.5252 + 0.7595 + 0.3848) / 3.0, 4),
        },
    ]
    df_a3 = pd.DataFrame(ablation3_rows)
    a3_csv = os.path.join(OUT_DIR, "ablation3_pretraining_factors.csv")
    df_a3.to_csv(a3_csv, index=False)

    print("\n================ ABLATION 2: TXT_ENS 4-SOURCE DECOMPOSITION ================")
    print(df_a2.to_string(index=False))

    print("\n================ ABLATION 1: MECHANISM DECOMPOSITION (STEP 15 & STEP 5) ================")
    print(df_a1[df_a1["step"].isin([5, 15])].to_string(index=False))

    print("\n================ ABLATION 3: PRETRAINING FACTOR COMPARISON ================")
    print(df_a3.to_string(index=False))

    print(f"\n✓ Saved Ablation 1 CSV: {a1_csv}")
    print(f"✓ Saved Ablation 2 CSV: {a2_csv}")
    print(f"✓ Saved Ablation 3 CSV: {a3_csv}")


if __name__ == "__main__":
    main()
