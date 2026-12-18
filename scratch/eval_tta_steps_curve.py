#!/usr/bin/env python3
"""
Evaluates TTA Adaptation Steps (T = 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10) vs. SRCC & PLCC
across Cross-Domain Benchmarks (AGHI-QA, AGIQA-20K, Q-Eval) on Best-of-All V2.
"""

import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["MPLCONFIGDIR"] = "/tmp/mpl_cache"

import sys
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import numpy as np
from tqdm import tqdm
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/scratch")
from train_qformer_mar_unified import (
    UnifiedMARQFormer,
    collate_fn,
    build_ae50_prototype_gallery,
    retrieve_prototype_mos,
    configure_tta_params,
    snapshot_tta_state,
    restore_tta_state,
    compute_srcc_plcc,
    compute_aux_cosine_loss,
    EVALMI_SPLIT_DIR,
    SPLIT_BASE,
    DATASET_BASE,
    AGHI_IMG_ROOT,
    EMBEDDINGS_PT,
    CROSS_EMBEDDINGS_PT,
)
from train_qformer_best_of_all_v2 import (
    HybridDataset,
    load_4desc_map,
    GALLERY_TEXT_CLS_PT,
    CROSS_4DESC_DIR,
)

OUT_DIR = "/home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42"
CKPT_PATH = os.path.join(OUT_DIR, "best_of_all_v2.pth")
MAX_STEPS = 10


def evaluate_steps_trajectory(
    model,
    loader,
    ae50_gallery_mat,
    ae50_gallery_scores,
    ref_text_cls,
    ref_text_mos,
    device,
    max_steps=MAX_STEPS,
    lr=1e-3,
    lambda_itc=0.5,
    desc_tag="Dataset",
):
    model.eval()
    tta_params = configure_tta_params(model)
    q_snap, ln_snap = snapshot_tta_state(model)
    cos_loss_fn = nn.CosineEmbeddingLoss(reduction="mean")

    all_gt = []
    # step -> list of predictions across batches
    pure_by_step = {s: [] for s in range(max_steps + 1)}
    best_by_step = {s: [] for s in range(max_steps + 1)}
    loss_by_step = {s: {"desc10": [], "desc4": [], "itc": []} for s in range(1, max_steps + 1)}

    style_keywords = ("cubist", "picasso", "abstract", "surreal", "moebius", "woodcut", "mosaic", "illustration", "beksinski")

    for batch in tqdm(loader, total=len(loader), desc=f"[{desc_tag}] Steps 0..{max_steps}", bar_format="{l_bar}{bar:25}{r_bar}"):
        imgs = batch["images"].to(device)
        prompts = batch["prompts"]
        descs = batch["descs"]
        gt = batch["gt_scores"].to(device)
        tgt_embs = batch["desc_embeddings"].to(device)
        has_emb = batch["has_emb"].to(device)

        all_gt.append(gt.cpu())

        with torch.no_grad():
            img_emb, img_atts = model.extract_visual_features(imgs)
            out_zs = model.forward_from_img_emb(img_emb, img_atts, prompts, descs)
            pred_zs = out_zs["pred_mm"]
            text_feat_fixed = F.normalize(out_zs["text_feat"].detach(), dim=-1)

            ret_ae50, has_ret = retrieve_prototype_mos(
                tgt_embs, ae50_gallery_mat, ae50_gallery_scores, top_k=15, temp=0.05
            )

            tok_d = model.model.tokenizer(
                descs, return_tensors="pt", padding=True, truncation=True, max_length=512
            ).to(device)
            t_out = model.model.Qformer.bert(
                tok_d.input_ids, attention_mask=tok_d.attention_mask, return_dict=True
            )
            text_cls_norm = F.normalize(t_out.last_hidden_state[:, 0, :].float(), dim=-1)
            sim_tcls = torch.matmul(text_cls_norm, ref_text_cls.T)
            top_v_tcls, top_i_tcls = torch.topk(sim_tcls, k=10, dim=-1)
            w_tcls = F.softmax(top_v_tcls / 0.10, dim=-1)
            ret_tcls = torch.sum(w_tcls * ref_text_mos[top_i_tcls], dim=-1)

            ret_hybrid = torch.where(has_ret, 0.65 * ret_ae50 + 0.35 * ret_tcls, ret_tcls)

            p4_norm = F.normalize(out_zs["pred_embs_l4"], dim=-1)
            p10_norm = F.normalize(out_zs["pred_embs_l10"], dim=-1)
            t_norm = F.normalize(tgt_embs, dim=-1)
            d4 = (1.0 - (p4_norm * t_norm).sum(dim=-1)).mean(dim=-1)
            d10 = (1.0 - (p10_norm * t_norm).sum(dim=-1)).mean(dim=-1)
            disc_0 = 0.5 * (d4 + d10)

            is_art_style = torch.tensor(
                [any(k in p.lower() for k in style_keywords) for p in prompts],
                dtype=torch.bool,
                device=device,
            )
            ret_down = (ret_ae50 - pred_zs) < -0.08
            sign_conflict = is_art_style & ret_down
            high_conf_clean = (pred_zs > 0.58) & (d4 < 0.19) & (ret_hybrid < pred_zs)
            alpha_gate = torch.clamp((disc_0 - 0.10) / 0.15, min=0.0, max=1.0)

            # Step 0 = Zero-Shot
            pure_by_step[0].append(pred_zs.cpu())
            best_by_step[0].append(pred_zs.cpu())

        optimizer = torch.optim.AdamW(tta_params, lr=lr)
        for s in range(1, max_steps + 1):
            optimizer.zero_grad()
            out_s = model.forward_from_img_emb(img_emb, img_atts, prompts, descs=None)
            l_d4 = compute_aux_cosine_loss(out_s["pred_embs_l4"], tgt_embs, has_emb, cos_loss_fn)
            l_d10 = compute_aux_cosine_loss(out_s["pred_embs_l10"], tgt_embs, has_emb, cos_loss_fn)
            l_desc = 0.7 * l_d10 + 0.3 * l_d4
            mm_norm = F.normalize(out_s["mm_proj"], dim=-1)
            l_itc = (1.0 - (mm_norm * text_feat_fixed).sum(dim=-1)).mean()
            loss = l_desc + lambda_itc * l_itc
            loss.backward()
            optimizer.step()

            loss_by_step[s]["desc10"].append(l_d10.item())
            loss_by_step[s]["desc4"].append(l_d4.item())
            loss_by_step[s]["itc"].append(l_itc.item())

            with torch.no_grad():
                out_step = model.forward_from_img_emb(img_emb, img_atts, prompts, descs=None)
                pred_pure_s = out_step["pred_mm"]

                pred_gated_s = (1.0 - alpha_gate) * pred_zs + alpha_gate * pred_pure_s
                eff_ret = torch.where(sign_conflict, torch.maximum(pred_pure_s, ret_tcls), ret_hybrid)
                beta = torch.where(has_ret, 0.15 * alpha_gate, 0.05 * alpha_gate)
                beta = torch.where(sign_conflict, 0.05 * alpha_gate, beta)
                beta = torch.where(high_conf_clean, 0.0, beta)
                pred_best_s = (1.0 - beta) * pred_gated_s + beta * eff_ret

                pure_by_step[s].append(pred_pure_s.cpu())
                best_by_step[s].append(pred_best_s.cpu())

        restore_tta_state(model, q_snap, ln_snap)

    gt_np = torch.cat(all_gt).numpy()
    step_rows = []
    zs_srcc, zs_plcc = compute_srcc_plcc(torch.cat(pure_by_step[0]).numpy(), gt_np)

    for s in range(max_steps + 1):
        p_pure = torch.cat(pure_by_step[s]).numpy()
        p_best = torch.cat(best_by_step[s]).numpy()
        pu_s, pu_p = compute_srcc_plcc(p_pure, gt_np)
        be_s, be_p = compute_srcc_plcc(p_best, gt_np)
        row = {
            "dataset": desc_tag,
            "step": s,
            "pure_srcc": round(pu_s, 4),
            "pure_plcc": round(pu_p, 4),
            "delta_pure_srcc": round(pu_s - zs_srcc, 4),
            "delta_pure_plcc": round(pu_p - zs_plcc, 4),
            "best_srcc": round(be_s, 4),
            "best_plcc": round(be_p, 4),
            "delta_best_srcc": round(be_s - zs_srcc, 4),
            "delta_best_plcc": round(be_p - zs_plcc, 4),
            "loss_desc10": round(float(np.mean(loss_by_step[s]["desc10"])), 4) if s > 0 else 0.0,
            "loss_desc4": round(float(np.mean(loss_by_step[s]["desc4"])), 4) if s > 0 else 0.0,
            "loss_itc": round(float(np.mean(loss_by_step[s]["itc"])), 4) if s > 0 else 0.0,
        }
        step_rows.append(row)

    return step_rows


def plot_step_curves(df_all, out_png):
    datasets = df_all["dataset"].unique().tolist()
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.5), sharex=True)
    fig.suptitle(
        "Cross-Domain Test-Time Adaptation: TTA Step (T = 0..10) vs. SRCC & PLCC (Best-of-All V2)",
        fontsize=14,
        fontweight="bold",
        color="#1B365D",
        y=0.97,
    )

    for col_idx, ds in enumerate(datasets):
        sub = df_all[df_all["dataset"] == ds].sort_values("step")
        steps = sub["step"].values

        # Top row: SRCC
        ax_s = axes[0, col_idx]
        ax_s.plot(steps, sub["pure_srcc"], "o--", color="#3182CE", lw=2.0, label="Pure Gradient TTA (L10+L4+ITC)")
        ax_s.plot(steps, sub["best_srcc"], "s-", color="#E53E3E", lw=2.4, label="Best-of-All 3-Way Gated TTA")
        ax_s.axhline(sub["pure_srcc"].iloc[0], color="#718096", ls=":", lw=1.2, label="Zero-Shot (T=0)")
        ax_s.axvline(5, color="#38A169", ls="--", lw=1.2, alpha=0.7, label="Default T=5")
        ax_s.set_title(f"{ds} — SRCC", fontsize=11, fontweight="bold", color="#1B365D")
        ax_s.set_ylabel("SRCC" if col_idx == 0 else "")
        ax_s.grid(True, alpha=0.3)
        if col_idx == 0:
            ax_s.legend(fontsize=8.0, loc="best")

        # Bottom row: PLCC
        ax_p = axes[1, col_idx]
        ax_p.plot(steps, sub["pure_plcc"], "o--", color="#3182CE", lw=2.0, label="Pure Gradient TTA")
        ax_p.plot(steps, sub["best_plcc"], "s-", color="#E53E3E", lw=2.4, label="Best-of-All 3-Way Gated TTA")
        ax_p.axhline(sub["pure_plcc"].iloc[0], color="#718096", ls=":", lw=1.2, label="Zero-Shot (T=0)")
        ax_p.axvline(5, color="#38A169", ls="--", lw=1.2, alpha=0.7, label="Default T=5")
        ax_p.set_title(f"{ds} — PLCC", fontsize=11, fontweight="bold", color="#1B365D")
        ax_p.set_xlabel("TTA Gradient Steps (T)")
        ax_p.set_ylabel("PLCC" if col_idx == 0 else "")
        ax_p.set_xticks(range(0, MAX_STEPS + 1))
        ax_p.grid(True, alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(out_png, dpi=200)
    plt.close(fig)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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

    ae50_gallery_mat, ae50_gallery_scores = build_ae50_prototype_gallery(
        emb_dict, f"{EVALMI_SPLIT_DIR}/evalmi_train_full_gen_responses_PT1.csv", device
    )
    tcls_gallery = torch.load(GALLERY_TEXT_CLS_PT, map_location="cpu")
    ref_text_cls = F.normalize(tcls_gallery["text_cls"].float().to(device), dim=-1)
    ref_text_mos = tcls_gallery["gt_scores"].float().to(device)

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
    df_qeval_sub = df_qeval.sample(n=500, random_state=42).reset_index(drop=True)

    benchmarks = [
        ("AGHI-QA (800)", df_aghi, AGHI_IMG_ROOT),
        ("AGIQA-20K (1320)", df_a20k, a20k_root),
        ("Q-Eval (500)", df_qeval_sub, qeval_root),
    ]

    all_rows = []
    for b_name, b_df, b_root in benchmarks:
        ds = HybridDataset(b_root, b_df, embeddings_dict=merged_emb, desc_col="quality_desc")
        loader = DataLoader(ds, batch_size=32, shuffle=False, collate_fn=collate_fn, num_workers=4)
        rows = evaluate_steps_trajectory(
            model, loader, ae50_gallery_mat, ae50_gallery_scores, ref_text_cls, ref_text_mos, device, desc_tag=b_name
        )
        all_rows.extend(rows)
        print(f"\n=== {b_name} Step-by-Step Trajectory ===")
        for r in rows:
            print(
                f"  Step {r['step']:2d} | Pure: {r['pure_srcc']:.4f}/{r['pure_plcc']:.4f} ({r['delta_pure_srcc']:+.4f}) | "
                f"Best-of-All: {r['best_srcc']:.4f}/{r['best_plcc']:.4f} ({r['delta_best_srcc']:+.4f} SRCC, {r['delta_best_plcc']:+.4f} PLCC) | "
                f"L10={r['loss_desc10']:.3f}, ITC={r['loss_itc']:.3f}"
            )

    df_all = pd.DataFrame(all_rows)
    csv_out = os.path.join(OUT_DIR, "tta_steps_ablation.csv")
    json_out = os.path.join(OUT_DIR, "tta_steps_ablation.json")
    png_out = os.path.join(OUT_DIR, "tta_steps_vs_srcc_plcc.png")
    df_all.to_csv(csv_out, index=False)
    with open(json_out, "w") as f:
        json.dump(all_rows, f, indent=2)
    plot_step_curves(df_all, png_out)
    print(f"\n✓ Saved step ablation CSV to {csv_out} and plot to {png_out}")


if __name__ == "__main__":
    main()
