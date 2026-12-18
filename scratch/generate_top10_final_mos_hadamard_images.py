#!/usr/bin/env python3
"""
Extracts the Top-10 Highest-Weighted Images for Each of the 4 Quality Aspect Categories:
  1. Technical Quality (`w_Tech`)
  2. Aesthetics (`w_Aes`)
  3. Naturalness (`w_Nat`)
  4. Generated Defects (`w_Def`)
using the Final Decided Method (`MOSCalibratedHadamardMetaNet`, checkpoint
`unified_mos_calibrated_128d_hadamard_metanet.pth`), inscribes all 4 aspect weights + 128D Cosine `s_cos`
+ GT/Pred MOS + Prompt directly onto each image (40 Individual Images + 4 2x5 Grids), and packages
a compact ZIP archive for emailing.
"""

import os
import sys
import textwrap
import zipfile
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
import torch

sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/scratch")
from train_qformer_best_of_all_v2 import (
    EVALMI_IMG_ROOT,
    DATASET_BASE,
    AGHI_IMG_ROOT,
    EMBEDDINGS_PT,
    CROSS_EMBEDDINGS_PT,
    OUT_DIR,
)
from train_eval_metanet_full3k_ae50_softmax import attach_full3000_ae50_softmax
from ablation_mos_calibrated_cosine_hadamard import MOSCalibratedHadamardMetaNet

GALLERY_CACHE_PT = "/home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/galleries_4aspect_3000.pt"
EVALMI_METAGATE_BUNDLE_PT = "/home/ovais/QFormer_IQA_TTA/scratch/evalmi_cross_metagate_bundle.pt"
HPD_FEATURES_CACHE_PT = "/home/ovais/QFormer_IQA_TTA/scratch/hpd_metagate_extracted_features.pt"
METANET_FINAL_CKPT = os.path.join(OUT_DIR, "unified_mos_calibrated_128d_hadamard_metanet.pth")

ARTIFACT_DIR = "/home/ovais/.gemini/antigravity-cli/brain/3dea6cca-cb22-492a-9f6c-5511b59e5b43"
SAVE_IMG_DIR = "/home/ovais/QFormer_IQA_TTA/scratch/top10_final_mos_hadamard_images"

CATEGORIES = [
    (0, "Technical_Quality", "Technical Quality", "#1f77b4", (31, 119, 180)),
    (1, "Aesthetics", "Aesthetics", "#d62728", (214, 39, 40)),
    (2, "Naturalness", "Naturalness", "#2ca02c", (44, 160, 44)),
    (3, "Generated_Defects", "Generated Defects", "#ff7f0e", (255, 127, 14)),
]


def load_font(size=18, bold=False):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def inscribe_weights_on_image(img_path, rec, cat_idx, rank_num):
    """
    Opens `img_path`, resizes to 560x560, and inscribes a crisp top & bottom overlay HUD:
      - Top Banner: Rank #k, Category Name, Dataset, GT MOS, ZS, 128D Cos `s_cos`, Final Pred MOS
      - Bottom Banner: All 4 Aspect Weights (Tech, Aes, Nat, Def) with progress bars + Prompt
    """
    im = Image.open(img_path).convert("RGB")
    W, H = 560, 560
    im = im.resize((W, H), Image.Resampling.LANCZOS)

    top_h = 68
    bot_h = 162
    canvas = Image.new("RGB", (W, top_h + H + bot_h), (18, 22, 28))
    canvas.paste(im, (0, top_h))
    draw = ImageDraw.Draw(canvas)

    font_title = load_font(18, bold=True)
    font_sub = load_font(13, bold=False)
    font_bar = load_font(14, bold=True)
    font_prompt = load_font(13, bold=False)

    _, _, cat_title, _, cat_rgb = CATEGORIES[cat_idx]

    # Top Header Bar
    draw.rectangle([0, 0, W, top_h], fill=(24, 29, 38))
    draw.rectangle([0, 0, 10, top_h], fill=cat_rgb)
    header_line1 = f"#{rank_num:02d} HIGH {cat_title.upper()}  |  {rec['dataset']}"
    draw.text((20, 10), header_line1, fill=(255, 255, 255), font=font_title)

    gt_str = f"GT: {rec['gt']:.3f}" if rec["dataset"] != "HPDv2" else "HPDv2"
    header_line2 = (
        f"{gt_str} | ZS: {rec['pred_zs']:.3f} | 128D Cos: {rec['s_cos']:+.3f} (y_cos {rec['y_cos']:.3f}) | Pred: {rec['pred_meta']:.3f}"
    )
    draw.text((20, 39), header_line2, fill=(195, 210, 230), font=font_sub)

    # Bottom Weightage & Prompt Panel
    y0 = top_h + H
    draw.rectangle([0, y0, W, y0 + bot_h], fill=(20, 24, 32))

    weights = [rec["w_Tech"], rec["w_Aes"], rec["w_Nat"], rec["w_Def"]]
    short_names = ["Tech", "Aes", "Nat", "Def"]

    for k in range(4):
        col = k % 2
        row = k // 2
        bx = 18 + col * 270
        by = y0 + 12 + row * 42
        bw_max = 155
        bh = 22

        _, _, _, _, c_rgb = CATEGORIES[k]
        is_dom = (k == cat_idx)
        label_color = (255, 255, 120) if is_dom else (220, 225, 235)

        w_val = weights[k]
        txt = f"{short_names[k]}: {w_val*100:4.1f}%"
        draw.text((bx, by + 2), txt, fill=label_color, font=font_bar if is_dom else font_sub)

        bar_x0 = bx + 100
        draw.rectangle(
            [bar_x0, by + 2, bar_x0 + bw_max, by + bh],
            fill=(42, 48, 60),
            outline=(80, 90, 110) if not is_dom else (255, 230, 100),
            width=2 if is_dom else 1,
        )
        fill_w = int(np.clip(w_val / 0.55, 0.0, 1.0) * bw_max)
        if fill_w > 0:
            draw.rectangle([bar_x0, by + 2, bar_x0 + fill_w, by + bh], fill=c_rgb)

    prompt_clean = " ".join(str(rec["prompt"]).split())
    wrapped = textwrap.wrap(f"Prompt: {prompt_clean}", width=66)[:2]
    for li, line in enumerate(wrapped):
        draw.text((18, y0 + 102 + li * 22), line, fill=(210, 215, 225), font=font_prompt)

    return canvas


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    emb_dict = torch.load(EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    cross_emb_dict = torch.load(CROSS_EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    merged_emb = {}
    merged_emb.update(emb_dict)
    merged_emb.update(cross_emb_dict)

    galleries = torch.load(GALLERY_CACHE_PT, map_location=device, weights_only=False)
    bundle = torch.load(EVALMI_METAGATE_BUNDLE_PT, map_location="cpu", weights_only=False)

    meta_net = MOSCalibratedHadamardMetaNet(mode="unified_mos", hidden_dim=128, dropout=0.15, temp=0.65).to(device)
    meta_net.load_state_dict(torch.load(METANET_FINAL_CKPT, map_location=device, weights_only=False))
    meta_net.eval()

    datasets_info = [
        ("EvalMI-Val", bundle["val_data"], EVALMI_IMG_ROOT),
        ("AGHI-QA", bundle["aghi_data"], AGHI_IMG_ROOT),
        ("AGIQA-20K", bundle["a20k_data"], f"{DATASET_BASE}/agiqa-20k/AIGCQA-30K-Image/train"),
        ("Q-Eval", bundle["qeval_data"], f"{DATASET_BASE}/Q-Eval-100K"),
    ]
    if os.path.exists(HPD_FEATURES_CACHE_PT):
        hpd_data = torch.load(HPD_FEATURES_CACHE_PT, map_location="cpu", weights_only=False)
        datasets_info.append(("HPDv2", hpd_data, "/home/ovais/QFormer_IQA_TTA/dataset/HPDv2/images"))

    all_records = []

    for ds_label, d_dict, img_root in datasets_info:
        attach_full3000_ae50_softmax(d_dict, merged_emb, galleries, device, tau_g=0.03, mask_self=False)
        with torch.no_grad():
            w_asp, _, _, _, s_cos, y_cos = meta_net(
                d_dict["t_prompt"].to(device),
                d_dict["v_qformer"].to(device),
            )
            w_np = w_asp.cpu().numpy()
            s_cos_np = s_cos.cpu().numpy()
            y_cos_np = np.clip(y_cos.cpu().numpy(), 0.0, 1.0)

        y_mg4_ret = (w_asp.cpu() * d_dict["y_ret_ae50_full"]).sum(dim=-1).numpy()
        y_mg4_pure = (w_asp.cpu() * d_dict["y_fused_ae50_full"]).sum(dim=-1).numpy()
        y_mg4_fused = 0.92 * y_mg4_pure + 0.08 * y_cos_np
        s1 = d_dict["S1_pt_gen"].numpy()
        y_prior = 0.50 * s1 + 0.50 * y_mg4_fused
        pred_zs = d_dict["pred_zs"].numpy()
        pred_meta = 0.80 * pred_zs + 0.20 * y_prior
        gt_arr = d_dict["gt"].numpy()

        df_ds = d_dict["df"]
        for i in range(len(df_ds)):
            im_name = str(df_ds.iloc[i]["image_name"])
            full_path = os.path.join(img_root, im_name)
            if not os.path.exists(full_path):
                continue

            w_row = w_np[i]
            top_cat = int(np.argmax(w_row))

            all_records.append({
                "dataset": ds_label,
                "image_name": im_name,
                "img_path": full_path,
                "prompt": str(df_ds.iloc[i].get("prompt", "")),
                "gt": float(gt_arr[i]),
                "pred_zs": float(pred_zs[i]),
                "s_cos": float(s_cos_np[i]),
                "y_cos": float(y_cos_np[i]),
                "pred_ae50_ret": float(y_mg4_ret[i]),
                "pred_meta": float(pred_meta[i]),
                "w_Tech": float(w_row[0]),
                "w_Aes": float(w_row[1]),
                "w_Nat": float(w_row[2]),
                "w_Def": float(w_row[3]),
                "top_cat": top_cat,
            })

    df_all = pd.DataFrame(all_records)
    print(f"Total valid images evaluated by MOSCalibratedHadamardMetaNet: {len(df_all):,}")

    os.makedirs(SAVE_IMG_DIR, exist_ok=True)
    selected_rows = []
    used_paths = set()
    weight_cols = ["w_Tech", "w_Aes", "w_Nat", "w_Def"]

    for c_idx, c_key, c_title, c_hex, c_rgb in CATEGORIES:
        cat_dir = os.path.join(SAVE_IMG_DIR, f"top10_{c_idx+1}_{c_key}")
        os.makedirs(cat_dir, exist_ok=True)

        w_col = weight_cols[c_idx]
        # Rank all test images by highest weight `w_col` (excluding images already picked in prior categories)
        df_avail = df_all[~df_all["img_path"].isin(used_paths)].copy()
        df_cat = df_avail[df_avail["top_cat"] == c_idx].sort_values(by=w_col, ascending=False).drop_duplicates(subset=["img_path"]).head(10).reset_index(drop=True)
        if len(df_cat) < 10:
            df_cat = df_avail.sort_values(by=w_col, ascending=False).drop_duplicates(subset=["img_path"]).head(10).reset_index(drop=True)

        inscribed_pil_list = []
        for rank_i, row in df_cat.iterrows():
            rank_num = rank_i + 1
            used_paths.add(row["img_path"])
            pil_inscribed = inscribe_weights_on_image(row["img_path"], row, c_idx, rank_num)
            out_single_name = f"rank{rank_num:02d}_{row['dataset']}_{os.path.basename(row['image_name'])}"
            if not out_single_name.lower().endswith((".png", ".jpg", ".jpeg")):
                out_single_name += ".png"
            out_single_path = os.path.join(cat_dir, out_single_name)
            pil_inscribed.save(out_single_path, quality=95)
            inscribed_pil_list.append(pil_inscribed)

            row_dict = row.to_dict()
            row_dict["category_rank"] = rank_num
            row_dict["dominant_category"] = c_title
            row_dict["inscribed_image_path"] = out_single_path
            selected_rows.append(row_dict)

        if len(inscribed_pil_list) == 10:
            iw, ih = inscribed_pil_list[0].size
            pad = 16
            title_h = 74
            grid_w = 5 * iw + 6 * pad
            grid_h = title_h + 2 * ih + 3 * pad
            grid_im = Image.new("RGB", (grid_w, grid_h), (12, 15, 20))
            gdraw = ImageDraw.Draw(grid_im)
            gfont = load_font(26, bold=True)
            gdraw.rectangle([0, 0, grid_w, title_h], fill=c_rgb)
            gdraw.text(
                (28, 18),
                f"TOP 10 IMAGES — HIGH {c_title.upper()} (MOS-Calibrated 128D Hadamard MetaNet)",
                fill=(255, 255, 255),
                font=gfont,
            )

            for idx_im, pim in enumerate(inscribed_pil_list):
                r_i = idx_im // 5
                c_i = idx_im % 5
                x_pos = pad + c_i * (iw + pad)
                y_pos = title_h + pad + r_i * (ih + pad)
                grid_im.paste(pim, (x_pos, y_pos))

            scale = 2200.0 / grid_w
            grid_im_resized = grid_im.resize((2200, int(grid_h * scale)), Image.Resampling.LANCZOS)

            grid_filename = f"final_mos_hadamard_top10_grid_{c_idx+1}_{c_key}.png"
            grid_scratch_path = os.path.join(SAVE_IMG_DIR, grid_filename)
            grid_artifact_path = os.path.join(ARTIFACT_DIR, grid_filename)
            grid_im_resized.save(grid_scratch_path, optimize=True)
            grid_im_resized.save(grid_artifact_path, optimize=True)
            print(f"  ✓ Saved 2x5 Grid for {c_title}: {grid_scratch_path}")

    df_sel = pd.DataFrame(selected_rows)
    csv_out = os.path.join(SAVE_IMG_DIR, "top10_each_category_final_mos_hadamard_weights.csv")
    df_sel.to_csv(csv_out, index=False)

    zip_path = os.path.join(SAVE_IMG_DIR, "top10_final_mos_hadamard_40_inscribed_images.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(csv_out, arcname="top10_each_category_final_mos_hadamard_weights.csv")
        for r in selected_rows:
            p = r["inscribed_image_path"]
            rel = os.path.relpath(p, SAVE_IMG_DIR)
            rel_jpg = os.path.splitext(rel)[0] + ".jpg"
            im = Image.open(p).convert("RGB")
            tmp_jpg = p + ".tmp.jpg"
            im.save(tmp_jpg, format="JPEG", quality=92, optimize=True)
            zf.write(tmp_jpg, arcname=rel_jpg)
            os.remove(tmp_jpg)

    print(f"\n✓ Saved 40 individual inscribed images & CSV to: {SAVE_IMG_DIR}")
    print(f"✓ Saved ZIP archive: {zip_path}")

    cols_show = ["dominant_category", "category_rank", "dataset", "image_name", "w_Tech", "w_Aes", "w_Nat", "w_Def", "s_cos", "gt", "pred_meta"]
    print("\n================ TOP 10 IMAGES PER CATEGORY (FINAL MOS-CALIBRATED HADAMARD METANET) ================")
    print(df_sel[cols_show].to_string(index=False))


if __name__ == "__main__":
    main()
