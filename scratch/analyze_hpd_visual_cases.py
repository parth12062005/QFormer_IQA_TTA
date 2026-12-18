#!/home/ovais/miniconda/envs/qwen_vl/bin/python
"""
Visual & Quantitative Case-Study Analysis of HPDv2:
1. Quantifies Teacher (4-Desc AE-50 + Text) vs. Student (Zero-Shot Visual Q-Former) accuracy gap
   across AGHI-QA, AGIQA-20K, Q-Eval, and HPDv2.
2. Extracts concrete HPDv2 image pairs (Winner Image1 vs Loser Image2) where:
   - TTA flips Right -> Wrong (VLM penalizes artistic style / hallucinates defects on winner)
   - TTA flips Wrong -> Right (VLM catches real anatomical/structural AI defect missed by visual head)
3. Renders high-res side-by-side visual case study cards into the artifact directory.
"""

import os, sys, textwrap
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/scratch")
from train_qformer_best_of_all_v2 import (
    UnifiedMARQFormer,
    configure_tta_params,
    snapshot_tta_state,
    restore_tta_state,
    compute_aux_cosine_loss,
    build_ae50_prototype_gallery,
    retrieve_prototype_mos,
    load_4desc_map,
    EMBEDDINGS_PT,
    CROSS_EMBEDDINGS_PT,
    EVALMI_SPLIT_DIR,
    CKPT_PATH,
)
from eval_hpd_benchmark import HPD_CSV, VIT_CACHE_PT
from eval_hpd_with_4desc import encode_text_batch, ASPECTS, HPD_4DESC_CSV, LINEAR_DIR

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMG_ROOT = "/home/ovais/QFormer_IQA_TTA/dataset/HPDv2/images"
ART_DIR = "/home/ovais/.gemini/antigravity-cli/brain/3dea6cca-cb22-492a-9f6c-5511b59e5b43"


def main():
    df_pairs = pd.read_csv(HPD_CSV)
    df_pairs.columns = df_pairs.columns.str.strip()
    df_4desc = pd.read_csv(HPD_4DESC_CSV).drop_duplicates("image_name")
    desc4_rows = {str(r["image_name"]): r for _, r in df_4desc.iterrows()}

    hpd_ae50_dict = torch.load(CROSS_EMBEDDINGS_PT, map_location="cpu")
    hpd_4d_map = load_4desc_map(HPD_4DESC_CSV)
    hpd_vit_cache = torch.load(VIT_CACHE_PT, map_location="cpu")

    ae_w, ae_b = [], []
    for short, _ in ASPECTS:
        ckpt_ae = torch.load(os.path.join(LINEAR_DIR, f"{short}_linear_autoencoder.pt"), map_location="cpu")
        ae_w.append(ckpt_ae["predictor.weight"].squeeze(0))
        ae_b.append(float(ckpt_ae["predictor.bias"].item()))
    ae_w = torch.stack(ae_w, dim=0).to(DEVICE)
    ae_b = torch.tensor(ae_b, dtype=torch.float32, device=DEVICE)

    emb_dict = torch.load(EMBEDDINGS_PT, map_location="cpu")
    model = UnifiedMARQFormer(device=DEVICE).to(DEVICE)
    ckpt = torch.load(CKPT_PATH, map_location=DEVICE)
    model.model.Qformer.load_state_dict(ckpt["qformer.Qformer"])
    with torch.no_grad():
        model.model.query_tokens.copy_(ckpt["query_tokens"].to(DEVICE))
    model.model.text_proj.load_state_dict(ckpt["text_proj"])
    model.pooler.load_state_dict(ckpt["pooler"])
    model.regressor_mm.load_state_dict(ckpt["regressor_mm"])
    model.regressor_text.load_state_dict(ckpt["regressor_text"])
    model.desc_heads_l4.load_state_dict(ckpt["desc_heads_l4"])
    model.desc_heads_l10.load_state_dict(ckpt["desc_heads_l10"])
    model.eval()

    df_proto = pd.read_csv(f"{EVALMI_SPLIT_DIR}/evalmi_3000_prototypes_clean.csv")
    df_proto.columns = df_proto.columns.str.strip()
    ref_v2_tcls, _, _ = encode_text_batch(model, df_proto["gen_answer"].tolist(), DEVICE)
    ref_v2_mos = torch.tensor(df_proto["gt_score"].values, dtype=torch.float32, device=DEVICE)
    ae50_gallery_mat, ae50_gallery_scores = build_ae50_prototype_gallery(
        emb_dict, f"{EVALMI_SPLIT_DIR}/evalmi_train_full_gen_responses_PT1.csv", DEVICE
    )

    unique_map = {}
    for _, r in df_pairs.iterrows():
        p = str(r["Prompt"])
        for im_c, ds_c, lb_c in [("Image1", "gen_response1", "Label1"), ("Image2", "gen_response2", "Label2")]:
            im_str = str(r[im_c])
            k = (im_str, p)
            if k not in unique_map:
                unique_map[k] = {
                    "key": k,
                    "img_name": im_str,
                    "prompt": p,
                    "desc_pt1": str(r[ds_c]),
                    "desc_4": hpd_4d_map.get(im_str, str(r[ds_c])),
                    "label": float(r[lb_c]),
                }
    unique_records = list(unique_map.values())

    tta_params = configure_tta_params(model)
    q_snap, ln_snap = snapshot_tta_state(model)
    cos_loss_fn = torch.nn.CosineEmbeddingLoss(reduction="mean")
    defect_words = ("distorted", "deformed", "blurry", "missing", "disfigured", "extra", "unnatural", "abnormal", "compromised")

    info_map = {}
    bs = 64
    for idx0 in range(0, len(unique_records), bs):
        chunk = unique_records[idx0 : idx0 + bs]
        B = len(chunk)
        img_names = [c["img_name"] for c in chunk]
        prompts = [c["prompt"] for c in chunk]
        descs_pt1 = [c["desc_pt1"] for c in chunk]
        descs_4 = [c["desc_4"] for c in chunk]
        keys = [c["key"] for c in chunk]

        img_emb = torch.stack([hpd_vit_cache[n] for n in img_names], dim=0).to(DEVICE).float()
        img_atts = torch.ones(img_emb.size()[:-1], dtype=torch.long, device=DEVICE)
        target_embs = torch.stack([hpd_ae50_dict[n] for n in img_names], dim=0).to(DEVICE).float()
        has_emb = torch.ones(B, dtype=torch.bool, device=DEVICE)

        with torch.no_grad():
            out_pt1 = model.forward_from_img_emb(img_emb, img_atts, prompts, descs_pt1)
            out_zs = model.forward_from_img_emb(img_emb, img_atts, prompts, descs_4)
            pred_zs = out_zs["pred_mm"]
            pred_txt4 = out_zs["pred_text"]
            pred_txt_pt1 = out_pt1["pred_text"]

            tcls_pt1, tfeat_pt1, _ = encode_text_batch(model, descs_pt1, DEVICE)
            sim_c = torch.matmul(tcls_pt1, ref_v2_tcls.T)
            tv_c, ti_c = torch.topk(sim_c, k=10, dim=-1)
            rc_mos = torch.sum(F.softmax(tv_c / 0.10, dim=-1) * ref_v2_mos[ti_c], dim=-1)

            ret_ae_mos, _ = retrieve_prototype_mos(
                target_embs, ae50_gallery_mat, ae50_gallery_scores, top_k=15, temp=0.05
            )
            vlm_ae50_aspects = (target_embs * ae_w.unsqueeze(0)).sum(dim=-1) + ae_b.unsqueeze(0)  # [B, 4]
            vlm_ae50_mos = vlm_ae50_aspects.mean(dim=-1)

            def_cnt = torch.tensor(
                [sum(1.0 for w in defect_words if w in d.lower()) for d in descs_pt1],
                dtype=torch.float32, device=DEVICE
            )
            txt_ens = 0.35 * pred_txt_pt1 + 0.25 * rc_mos + 0.20 * pred_txt4 + 0.20 * ret_ae_mos - 0.010 * def_cnt

            p4_norm = F.normalize(out_zs["pred_embs_l4"], dim=-1)
            p10_norm = F.normalize(out_zs["pred_embs_l10"], dim=-1)
            t_norm = F.normalize(target_embs, dim=-1)
            disc_0 = 0.5 * ((1.0 - (p4_norm * t_norm).sum(-1)).mean(-1) + (1.0 - (p10_norm * t_norm).sum(-1)).mean(-1))
            alpha_gate = torch.clamp((disc_0 - 0.05) / 0.20, min=0.0, max=1.0)
            y_inloop = (1.0 - 0.20 * alpha_gate) * pred_zs + (0.20 * alpha_gate) * txt_ens

        optimizer = torch.optim.AdamW(tta_params, lr=5e-4)
        for s in range(1, 6):
            optimizer.zero_grad()
            out_s = model.forward_from_img_emb(img_emb, img_atts, prompts, descs=None)
            l_d4 = compute_aux_cosine_loss(out_s["pred_embs_l4"], target_embs, has_emb, cos_loss_fn)
            l_d10 = compute_aux_cosine_loss(out_s["pred_embs_l10"], target_embs, has_emb, cos_loss_fn)
            l_desc = 0.7 * l_d10 + 0.3 * l_d4
            v_feat = F.normalize(out_s["mm_proj"], dim=-1)
            l_itc = (1.0 - (v_feat * tfeat_pt1.detach()).sum(dim=-1)).mean()
            l_reg = F.mse_loss(out_s["pred_mm"], y_inloop.detach())
            loss = l_desc + 0.35 * l_itc + 0.25 * l_reg
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            out_eval = model.forward_from_img_emb(img_emb, img_atts, prompts, descs=None)
            p_pure5 = out_eval["pred_mm"]
            ramp = float(1.0 - np.exp(-5 / 2.5))
            beta_s = 0.15 * ramp * alpha_gate
            p_best5 = (1.0 - beta_s) * p_pure5 + beta_s * txt_ens

            for i, k in enumerate(keys):
                info_map[k] = {
                    "zs": float(pred_zs[i].item()),
                    "pure5": float(p_pure5[i].item()),
                    "best5": float(p_best5[i].item()),
                    "txt_ens": float(txt_ens[i].item()),
                    "txt_pt1": float(pred_txt_pt1[i].item()),
                    "txt_4": float(pred_txt4[i].item()),
                    "vlm_ae50": float(vlm_ae50_mos[i].item()),
                    "ae_tech": float(vlm_ae50_aspects[i, 0].item()),
                    "ae_aest": float(vlm_ae50_aspects[i, 1].item()),
                    "ae_nat": float(vlm_ae50_aspects[i, 2].item()),
                    "ae_def": float(vlm_ae50_aspects[i, 3].item()),
                }

        restore_tta_state(model, q_snap, ln_snap)

    # Analyze all 7,725 pairs: how many flip Right->Wrong vs Wrong->Right, and why!
    r2w_pairs = []
    w2r_pairs = []
    both_wrong_pairs = []
    agree_stats = {"vis_right_vlm_right": 0, "vis_right_vlm_wrong": 0, "vis_wrong_vlm_right": 0, "vis_wrong_vlm_wrong": 0}

    for idx, r in df_pairs.iterrows():
        p = str(r["Prompt"])
        im1, im2 = str(r["Image1"]), str(r["Image2"])
        k1, k2 = (im1, p), (im2, p)
        i1, i2 = info_map[k1], info_map[k2]

        zs_diff = i1["zs"] - i2["zs"]
        tta_diff = i1["best5"] - i2["best5"]
        vlm_diff = i1["vlm_ae50"] - i2["vlm_ae50"]
        txt_diff = i1["txt_ens"] - i2["txt_ens"]

        vis_ok = zs_diff > 0
        vlm_ok = vlm_diff > 0
        if vis_ok and vlm_ok:
            agree_stats["vis_right_vlm_right"] += 1
        elif vis_ok and not vlm_ok:
            agree_stats["vis_right_vlm_wrong"] += 1
        elif not vis_ok and vlm_ok:
            agree_stats["vis_wrong_vlm_right"] += 1
        else:
            agree_stats["vis_wrong_vlm_wrong"] += 1

        rec = {
            "pair_idx": idx,
            "prompt": p,
            "im1": im1,
            "im2": im2,
            "rank1": int(r["Label1"]),
            "rank2": int(r["Label2"]),
            "zs1": i1["zs"], "zs2": i2["zs"], "zs_diff": zs_diff,
            "tta1": i1["best5"], "tta2": i2["best5"], "tta_diff": tta_diff,
            "vlm1": i1["vlm_ae50"], "vlm2": i2["vlm_ae50"], "vlm_diff": vlm_diff,
            "txt1": i1["txt_ens"], "txt2": i2["txt_ens"], "txt_diff": txt_diff,
            "pt1_1": str(r["gen_response1"]), "pt1_2": str(r["gen_response2"]),
        }
        if zs_diff > 0 and tta_diff <= 0:
            r2w_pairs.append(rec)
        elif zs_diff <= 0 and tta_diff > 0:
            w2r_pairs.append(rec)
        elif zs_diff <= 0 and tta_diff <= 0:
            both_wrong_pairs.append(rec)

    total_p = len(df_pairs)
    print("\n" + "=" * 105)
    print("HPDv2 7,725-PAIR CONTINGENCY TABLE: VISUAL ZERO-SHOT vs. VLM 4-ASPECT AE-50 TEACHER")
    print("=" * 105)
    for k, v in agree_stats.items():
        print(f"  {k:25s}: {v:5d} / {total_p} pairs ({v/total_p*100:5.2f}%)")
    print(f"  Total Flips at Step 5    : Right->Wrong = {len(r2w_pairs)} pairs | Wrong->Right = {len(w2r_pairs)} pairs (Net = {len(w2r_pairs)-len(r2w_pairs):+d} pairs)")

    # Sort R2W by strongest negative VLM pull (vlm_diff most negative when rank2 - rank1 >= 4)
    r2w_sorted = sorted(r2w_pairs, key=lambda x: x["vlm_diff"])
    w2r_sorted = sorted(w2r_pairs, key=lambda x: -x["vlm_diff"])

    print("\n=== TOP 4 RIGHT -> WRONG FLIPS (WHERE VLM 4-DESC AE-50 + TEXT CORRUPTS VISUAL RANKING) ===")
    for c in r2w_sorted[:4]:
        d1 = desc4_rows[c["im1"]]
        d2 = desc4_rows[c["im2"]]
        print(f"\n[R2W Pair #{c['pair_idx']}] Prompt: {c['prompt']}")
        print(f"  Winner Image1 ({c['im1']}, GT Rank #{c['rank1']}): ZS={c['zs1']:.3f} -> TTA={c['tta1']:.3f} | VLM_AE50={c['vlm1']:.3f} | TxtEns={c['txt1']:.3f}")
        print(f"    Qwen Tech: {d1['Technical Quality']}")
        print(f"    Qwen Aest: {d1['Aesthetics']}")
        print(f"    Qwen Defe: {d1['Generated Defects']}")
        print(f"  Loser  Image2 ({c['im2']}, GT Rank #{c['rank2']}): ZS={c['zs2']:.3f} -> TTA={c['tta2']:.3f} | VLM_AE50={c['vlm2']:.3f} | TxtEns={c['txt2']:.3f}")
        print(f"    Qwen Tech: {d2['Technical Quality']}")
        print(f"    Qwen Aest: {d2['Aesthetics']}")
        print(f"    Qwen Defe: {d2['Generated Defects']}")

    print("\n=== TOP 3 WRONG -> RIGHT FLIPS (WHERE VLM 4-DESC AE-50 + TEXT FIXES VISUAL RANKING) ===")
    for c in w2r_sorted[:3]:
        d1 = desc4_rows[c["im1"]]
        d2 = desc4_rows[c["im2"]]
        print(f"\n[W2R Pair #{c['pair_idx']}] Prompt: {c['prompt']}")
        print(f"  Winner Image1 ({c['im1']}, GT Rank #{c['rank1']}): ZS={c['zs1']:.3f} -> TTA={c['tta1']:.3f} | VLM_AE50={c['vlm1']:.3f} | TxtEns={c['txt1']:.3f}")
        print(f"    Qwen Tech: {d1['Technical Quality']}")
        print(f"    Qwen Aest: {d1['Aesthetics']}")
        print(f"    Qwen Defe: {d1['Generated Defects']}")
        print(f"  Loser  Image2 ({c['im2']}, GT Rank #{c['rank2']}): ZS={c['zs2']:.3f} -> TTA={c['tta2']:.3f} | VLM_AE50={c['vlm2']:.3f} | TxtEns={c['txt2']:.3f}")
        print(f"    Qwen Tech: {d2['Technical Quality']}")
        print(f"    Qwen Aest: {d2['Aesthetics']}")
        print(f"    Qwen Defe: {d2['Generated Defects']}")

    # Render a 4-row visual comparison figure of 3 Right->Wrong cases + 1 Wrong->Right case
    selected = [
        ("FAILURE MODE 1 (Right->Wrong): VLM Penalizes Stylized Art / Praise Bland Loser", r2w_sorted[0], "#dc2626"),
        ("FAILURE MODE 2 (Right->Wrong): VLM Over-Criticizes Winner's Creative Details", r2w_sorted[1], "#dc2626"),
        ("FAILURE MODE 3 (Right->Wrong): VLM Hallucinates Defects on Dramatic Composition", r2w_sorted[2], "#dc2626"),
        ("SUCCESS CASE (Wrong->Right): VLM Catches Severe Anatomical/Rendering Flaw in Loser", w2r_sorted[0], "#16a34a"),
    ]

    fig, axes = plt.subplots(4, 2, figsize=(16, 22), dpi=140)
    for row_i, (title_str, c, col_border) in enumerate(selected):
        d1 = desc4_rows[c["im1"]]
        d2 = desc4_rows[c["im2"]]
        p_short = textwrap.shorten(c["prompt"], width=110, placeholder="...")

        for col_j, (im_key, rnk, zs_v, tta_v, vlm_v, d_row, role_lbl) in enumerate([
            ("im1", c["rank1"], c["zs1"], c["tta1"], c["vlm1"], d1, "HUMAN WINNER (Image1)"),
            ("im2", c["rank2"], c["zs2"], c["tta2"], c["vlm2"], d2, "HUMAN LOSER (Image2)"),
        ]):
            ax = axes[row_i, col_j]
            img_p = os.path.join(IMG_ROOT, c[im_key])
            im_pil = Image.open(img_p).convert("RGB").resize((448, 448))
            ax.imshow(im_pil)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#16a34a" if col_j == 0 else "#dc2626")
                sp.set_linewidth(3.0)

            hdr = (
                f"{role_lbl}: {c[im_key]} (GT Rank #{rnk})\n"
                f"Visual ZS: {zs_v:.3f}  |  VLM AE-50: {vlm_v:.3f}  |  Post-TTA: {tta_v:.3f}"
            )
            ax.set_title(hdr, fontsize=10, fontweight="bold", color="#111827", pad=6)

            caption = (
                f"Tech: {textwrap.shorten(str(d_row['Technical Quality']), width=95, placeholder='...')}\n"
                f"Aest: {textwrap.shorten(str(d_row['Aesthetics']), width=95, placeholder='...')}\n"
                f"Defe: {textwrap.shorten(str(d_row['Generated Defects']), width=95, placeholder='...')}"
            )
            ax.set_xlabel(
                f"{title_str if col_j == 0 else 'Prompt: ' + p_short}\n{caption}",
                fontsize=8.2, ha="left", x=0.0, labelpad=6,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#f8fafc", edgecolor=col_border, alpha=0.95)
            )

    plt.suptitle(
        "Visual Case-Study Analysis on HPDv2: Why Single-Image VLM TTA Flips Stylized Winners vs. Fixes Real Defects",
        fontsize=13.5, fontweight="bold", y=0.995
    )
    plt.tight_layout(rect=[0, 0, 1, 0.985])
    out_fig = os.path.join(ART_DIR, "hpd_failure_cases_grid.png")
    plt.savefig(out_fig, bbox_inches="tight")
    print(f"\nSaved visual case-study grid to {out_fig}")


if __name__ == "__main__":
    main()
