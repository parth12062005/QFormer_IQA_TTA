#!/usr/bin/env python3
"""
Parse `/home/ovais/QFormer_IQA_TTA/dataset/pku_aigiqa4k_800/raw_unzip/PKU-AIGIQA-4K/annotation.xlsx`
using pure Python (`zipfile` + `xml.etree.ElementTree`, no openpyxl needed),
extract 800 random images (`seed=42`) and their Overall MOS scores (`gt_score` in [0, 1]) + prompts,
and save to `/home/ovais/QFormer_IQA_TTA/dataset/pku_aigiqa4k_800/`.
"""

import os
import re
import shutil
import zipfile
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd

SEED = 42
OUT_DIR = "/home/ovais/QFormer_IQA_TTA/dataset/pku_aigiqa4k_800"
IMG_DIR = os.path.join(OUT_DIR, "images")
RAW_DIR = os.path.join(OUT_DIR, "raw_unzip")
XLSX_PATH = os.path.join(RAW_DIR, "PKU-AIGIQA-4K", "annotation.xlsx")
os.makedirs(IMG_DIR, exist_ok=True)


def col_letters_to_idx(col_str):
    idx = 0
    for ch in col_str:
        if ch.isalpha():
            idx = idx * 26 + (ord(ch.upper()) - ord("A") + 1)
    return idx - 1


def read_xlsx_pure_python(xlsx_path):
    ns = {"main": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(xlsx_path, "r") as zf:
        shared_strings = []
        if "xl/sharedStrings.xml" in zf.namelist():
            root_ss = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in root_ss.findall("main:si", ns):
                texts = [t.text or "" for t in si.findall(".//main:t", ns)]
                shared_strings.append("".join(texts))

        sheet_files = sorted([n for n in zf.namelist() if n.startswith("xl/worksheets/sheet") and n.endswith(".xml")])
        all_dfs = []
        for sf in sheet_files:
            root_sh = ET.fromstring(zf.read(sf))
            rows_data = []
            max_col = 0
            for row_el in root_sh.findall(".//main:sheetData/main:row", ns):
                row_dict = {}
                for c_el in row_el.findall("main:c", ns):
                    ref = c_el.attrib.get("r", "A1")
                    col_let = "".join([ch for ch in ref if ch.isalpha()])
                    c_idx = col_letters_to_idx(col_let)
                    max_col = max(max_col, c_idx + 1)
                    t_attr = c_el.attrib.get("t", "")
                    v_el = c_el.find("main:v", ns)
                    is_el = c_el.find("main:is", ns)
                    val = ""
                    if t_attr == "s" and v_el is not None and v_el.text is not None:
                        s_idx = int(v_el.text)
                        val = shared_strings[s_idx] if s_idx < len(shared_strings) else ""
                    elif t_attr == "inlineStr" and is_el is not None:
                        val = "".join([t.text or "" for t in is_el.findall(".//main:t", ns)])
                    elif v_el is not None and v_el.text is not None:
                        val = v_el.text
                    row_dict[c_idx] = val
                if row_dict:
                    rows_data.append(row_dict)
            if not rows_data:
                continue
            header = [str(rows_data[0].get(c, f"col_{c}")).strip() for c in range(max_col)]
            records = []
            for r_d in rows_data[1:]:
                records.append({header[c]: r_d.get(c, "") for c in range(max_col)})
            d_sheet = pd.DataFrame(records)
            print(f"Loaded {sf}: shape={d_sheet.shape}, cols={list(d_sheet.columns)}", flush=True)
            print(d_sheet.head(3).to_string(), flush=True)
            all_dfs.append(d_sheet)
    return all_dfs


def main():
    img_map = {}
    for root, _, files in os.walk(RAW_DIR):
        for fn in files:
            low = fn.lower()
            if low.endswith((".jpg", ".jpeg", ".png", ".webp")):
                if "image_prompt" not in root.lower():
                    img_map[fn] = os.path.join(root, fn)
    print(f"Found {len(img_map)} generated images in {RAW_DIR}", flush=True)

    dfs = read_xlsx_pure_python(XLSX_PATH)
    df_ann = pd.concat(dfs, ignore_index=True) if len(dfs) > 1 else dfs[0]

    img_col = "Generated_image"
    prompt_col = "Text_prompt"
    score_col = "MOS_q"

    print(f"Matched columns -> img_col='{img_col}', prompt_col='{prompt_col}', score_col='{score_col}'", flush=True)
    df_ann[img_col] = df_ann[img_col].astype(str).str.strip()
    df_ann[score_col] = pd.to_numeric(df_ann[score_col], errors="coerce")
    df_valid = df_ann[df_ann[img_col].isin(img_map)].dropna(subset=[score_col]).drop_duplicates(subset=[img_col]).reset_index(drop=True)
    print(f"Valid PKU-AIGIQA-4K rows with images on disk: {len(df_valid)}", flush=True)

    rng = np.random.default_rng(SEED)
    idx_800 = np.sort(rng.choice(len(df_valid), size=800, replace=False))
    df_800 = df_valid.iloc[idx_800].reset_index(drop=True)

    raw_scores = df_800[score_col].astype(float).values
    s_min, s_max = float(np.min(raw_scores)), float(np.max(raw_scores))
    print(f"PKU-AIGIQA-4K Raw MOS ({score_col}): min={s_min:.4f}, max={s_max:.4f}, mean={np.mean(raw_scores):.4f}, std={np.std(raw_scores):.4f}", flush=True)

    if s_max > 1.0001 or s_min < -0.0001:
        norm_scores = (raw_scores - s_min) / (s_max - s_min + 1e-8)
    else:
        norm_scores = raw_scores

    rows = []
    for i, r in df_800.iterrows():
        nm = str(r[img_col]).strip()
        src = img_map[nm]
        dst = os.path.join(IMG_DIR, nm)
        if not os.path.exists(dst):
            shutil.copy2(src, dst)
        p_txt = str(r[prompt_col]).strip() if prompt_col and pd.notna(r[prompt_col]) and str(r[prompt_col]).strip() != "" else "An AI-generated image."
        rows.append({
            "image_name": nm,
            "prompt": p_txt,
            "gt_score": float(norm_scores[i]),
            "raw_mos": float(raw_scores[i]),
        })

    out_df = pd.DataFrame(rows)
    base_csv = os.path.join(OUT_DIR, "pku_800_base.csv")
    out_df.to_csv(base_csv, index=False)
    print(f"\n✓ Saved 800 random PKU-AIGIQA-4K images to {IMG_DIR} and metadata to {base_csv}", flush=True)
    print(out_df.head(5).to_string(), flush=True)


if __name__ == "__main__":
    main()
