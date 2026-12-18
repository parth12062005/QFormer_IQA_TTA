#!/usr/bin/env python3
"""
Extracts the Top-10 Images for Each of the 4 Quality Aspect Categories (`Technical Quality`,
`Aesthetics`, `Naturalness`, `Generated Defects`) Ranked by `Simple MetaNet` Trained Purely on
the Full-3,000 AE-50 Softmax Gallery (`simple_metanet_full3k_ae50.pth`, `use_ae50_only=True`),
Inscribes the 4 Category Weightages Directly onto Each Image (40 Individual Images + 4 2x5 Grids),
and Saves a Complete Metadata CSV + Compact ZIP Archive.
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
from train_eval_4aspect_metagate import AspectMetaGateNet
from train_eval_metanet_full3k_ae50_softmax import attach_full3000_ae50_softmax

GALLERY_CACHE_PT = "/home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/galleries_4aspect_3000.pt"
EVALMI_METAGATE_BUNDLE_PT = "/home/ovais/QFormer_IQA_TTA/scratch/evalmi_cross_metagate_bundle.pt"
HPD_FEATURES_CACHE_PT = "/home/ovais/QFormer_IQA_TTA/scratch/hpd_metagate_extracted_features.pt"
METANET_AE50_CKPT = os.path.join(OUT_DIR, "simple_metanet_full3k_ae50.pth")

ARTIFACT_DIR = "/home/ovais/.gemini/antigravity-cli/brain/3dea6cca-cb22-492a-9f6c-5511b59e5b43"
SAVE_IMG_DIR = "/home/ovais/QFormer_IQA_TTA/scratch/top10_metanet_ae50_softmax_images"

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
    Opens `img_path`, resizes to 560x560, and inscribes a crisp top & bottom overlay HUD
    directly onto the image showing:
      - Top Banner: Rank #k, Dominant Category Name, Dataset, GT MOS,ZS & AE-50 MetaNet+S1 Pred MOS
      - Bottom Banner: All 4 Category Weightages (Tech, Aes, Nat, Def) with progress bars + Prompt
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
    font_sub = load_font(14, bold=False)
    font_bar = load_font(14, bold=True)
    font_prompt = load_font(13, bold=False)

    _, _, cat_title, _, cat_rgb = CATEGORIES[cat_idx]

    # Top Header Bar
    draw.rectangle([0, 0, W, top_h], fill=(24, 29, 38))
    draw.rectangle([0, 0, 10, top_h], fill=cat_rgb)
    header_line1 = f"#{rank_num:02d} HIGH {cat_title.upper()}  |  {rec['dataset']}"
    draw.text((20, 10), header_line1, fill=(255, 255, 255), font=font_title)

    gt_str = f"GT MOS: {rec['gt']:.3f}" if rec["dataset"] != "HPDv2" else "HPDv2 Test"
    header_line2 = f"{gt_str}  |  ZS: {rec['pred_zs']:.3f}  |  AE50-MetaNet+S1: {rec['pred_meta']:.3f}"
    draw.text((20, 38), header_line2, fill=(195, 210, 230), font=font_sub)

    # Bottom Weightage & Prompt Panel
    y0 = top_h + H
    draw.rectangle([0, y0, W, y0 + bot_h], fill=(20, 24, 32))

    weights = [rec["w_Tech"], rec["w_Aes"], rec["w_Nat"], rec["w_Def"]]
    short_names = ["Tech", "Aes", "Nat", "Def"]

    # Draw 4 horizontal weight bars in a 2x2 grid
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

    # Prompt text at the bottom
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

    # Load Simple MetaNet trained purely on the Full-3,000 AE-50 Softmax Gallery (`use_ae50_only=True`)
    meta_net = AspectMetaGateNet(anchor_tcls=galleries["anchor_tcls"], hidden_dim=128, dropout=0.15, temp=0.65).to(device)
    meta_net.load_state_dict(torch.load(METANET_AE50_CKPT, map_location=device, weights_only=False))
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
        sim_ae = d_dict["sim_ae50_full"].to(device)
        with torch.no_grad():
            # Pure AE-50 Full-3,000 Softmax routing (`use_ae50_only=True`: both similarity slots use sim_ae50_full)
            w_asp, _ = meta_net(
                d_dict["t_prompt"].to(device),
                d_dict["v_qformer"].to(device),
                d_dict["v_vit_cls"].to(device),
                sim_ae,
                sim_ae,
                d_dict["disc_l4"].to(device),
                d_dict["disc_l10"].to(device),
            )
            w_np = w_asp.cpu().numpy()

        y_mg4_ret = (w_asp.cpu() * d_dict["y_ret_ae50_full"]).sum(dim=-1).numpy()
        y_mg4_fused = (w_asp.cpu() * d_dict["y_fused_ae50_full"]).sum(dim=-1).numpy()
        s1 = d_dict["S1_pt_gen"].numpy()
        y_prior = 0.50 * s1 + 0.50 * y_mg4_fused
        pred_zs = d_dict["pred_zs"].numpy()
        pred_meta = 0.80 * pred_zs + 0.20 * y_prior
        gt_arr = d_dict["gt"].numpy()
        sim_ae_np = d_dict["sim_ae50_full"].numpy()

        df_ds = d_dict["df"]
        for i in range(len(df_ds)):
            im_name = str(df_ds.iloc[i]["image_name"])
            full_path = os.path.join(img_root, im_name)
            if not os.path.exists(full_path):
                continue

            w_row = w_np[i]
            top_cat = int(np.argmax(w_row))
            sorted_w = np.sort(w_row)
            margin = float(sorted_w[-1] - sorted_w[-2])

            all_records.append({
                "dataset": ds_label,
                "image_name": im_name,
                "img_path": full_path,
                "prompt": str(df_ds.iloc[i].get("prompt", "")),
                "gt": float(gt_arr[i]),
                "pred_zs": float(pred_zs[i]),
                "pred_ae50_ret": float(y_mg4_ret[i]),
                "pred_meta": float(pred_meta[i]),
                "w_Tech": float(w_row[0]),
                "w_Aes": float(w_row[1]),
                "w_Nat": float(w_row[2]),
                "w_Def": float(w_row[3]),
                "sim_ae50_Tech": float(sim_ae_np[i, 0]),
                "sim_ae50_Aes": float(sim_ae_np[i, 1]),
                "sim_ae50_Nat": float(sim_ae_np[i, 2]),
                "sim_ae50_Def": float(sim_ae_np[i, 3]),
                "top_cat": top_cat,
                "margin": margin,
            })

    df_all = pd.DataFrame(all_records)
    print(f"Total valid images with AE-50 Full-3K Softmax MetaNet weights: {len(df_all):,}")
    for c_idx, c_key, c_title, _, _ in CATEGORIES:
        cnt = int((df_all["top_cat"] == c_idx).sum())
        print(f"  Category {c_idx} ({c_title}): {cnt:,} Top-1 winning images")

    os.makedirs(SAVE_IMG_DIR, exist_ok=True)
    selected_rows = []
    grid_paths = []

    weight_cols = ["w_Tech", "w_Aes", "w_Nat", "w_Def"]

    for c_idx, c_key, c_title, c_hex, c_rgb in CATEGORIES:
        cat_dir = os.path.join(SAVE_IMG_DIR, f"top10_{c_idx+1}_{c_key}")
        os.makedirs(cat_dir, exist_ok=True)

        w_col = weight_cols[c_idx]
        # Filter images where this category is #1 (or top overall by w_col if <10) and sort descending by w_col
        df_cat = df_all[df_all["top_cat"] == c_idx].sort_values(by=w_col, ascending=False).drop_duplicates(subset=["img_path"]).head(10).reset_index(drop=True)

        inscribed_pil_list = []
        for rank_i, row in df_cat.iterrows():
            rank_num = rank_i + 1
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

        # Build a 2x5 high-resolution grid image of the 10 inscribed images for this category
        if len(inscribed_pil_list) == 10:
            iw, ih = inscribed_pil_list[0].size
            pad = 16
            title_h = 74
            grid_w = 5 * iw + 6 * pad
            grid_h = title_h + 2 * ih + 3 * pad
            grid_im = Image.new("RGB", (grid_w, grid_h), (12, 15, 20))
            gdraw = ImageDraw.Draw(grid_im)
            gfont = load_font(28, bold=True)
            gdraw.rectangle([0, 0, grid_w, title_h], fill=c_rgb)
            gdraw.text(
                (28, 18),
                f"TOP 10 IMAGES — HIGH {c_title.upper()} (MetaNet Trained on Full-3,000 AE-50 Softmax)",
                fill=(255, 255, 255),
                font=gfont,
            )

            for idx_im, pim in enumerate(inscribed_pil_list):
                r_i = idx_im // 5
                c_i = idx_im % 5
                x_pos = pad + c_i * (iw + pad)
                y_pos = title_h + pad + r_i * (ih + pad)
                grid_im.paste(pim, (x_pos, y_pos))

            # Resize grid to 2200px width for crisp viewing & email attachment
            scale = 2200.0 / grid_w
            grid_im_resized = grid_im.resize((2200, int(grid_h * scale)), Image.Resampling.LANCZOS)

            grid_filename = f"ae50_softmax_top10_grid_{c_idx+1}_{c_key}.png"
            grid_scratch_path = os.path.join(SAVE_IMG_DIR, grid_filename)
            grid_artifact_path = os.path.join(ARTIFACT_DIR, grid_filename)
            grid_im_resized.save(grid_scratch_path, optimize=True)
            grid_im_resized.save(grid_artifact_path, optimize=True)
            grid_paths.append(grid_scratch_path)
            print(f"  ✓ Saved 2x5 Grid for {c_title}: {grid_scratch_path}")

    df_sel = pd.DataFrame(selected_rows)
    csv_out = os.path.join(SAVE_IMG_DIR, "top10_each_category_ae50_softmax_metanet_weights.csv")
    df_sel.to_csv(csv_out, index=False)

    # Create a compact JPEG ZIP archive of all 40 individual inscribed images + CSV
    zip_path = os.path.join(SAVE_IMG_DIR, "top10_ae50_softmax_metanet_40_inscribed_images.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(csv_out, arcname="top10_each_category_ae50_softmax_metanet_weights.csv")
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

    cols_show = ["dominant_category", "category_rank", "dataset", "image_name", "w_Tech", "w_Aes", "w_Nat", "w_Def", "gt", "pred_meta"]
    print("\n================ TOP 10 IMAGES PER CATEGORY (AE-50 FULL-3K SOFTMAX METANET) ================")
    print(df_sel[cols_show].to_string(index=False))


if __name__ == "__main__":
    main()
