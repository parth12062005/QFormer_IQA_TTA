#!/usr/bin/env python3
"""
Builds verified unified raw manifests for:
  1. SynArtifact-1k (1,310 images: 1,045 train + 265 eval, with localized bboxes, captions, 12-class taxonomy, T2I misalignment, and scalar Aesthetics score)
  2. HADM / Human Artifact Dataset (37,554 images: 33,374 train_ALL + 4,180 val_ALL, with localized body_parts + mild/severe levels + global missing/extra limb tags + prompts)
Prepares exact Figure-2 `<annotations>` visual-cue strings for LLM description synthesis.
"""

import os
import csv
import glob
import json
import pickle
from collections import Counter

OUT_DIR = "/home/ovais/QFormer_IQA_TTA/dataset/mllm_sft_descriptions"
os.makedirs(OUT_DIR, exist_ok=True)

SYN_CLASS_MAP = {
    "0": "illegible letters",
    "1": "awkward facial expression",
    "2": "distorted and deformed component",
    "3": "duplicated component",
    "4": "omitted component",
    "5": "chromatic irregularity",
    "6": "abnormal non-spatial relationship",
    "7": "abnormal spatial relationship",
    "8": "abnormal texture",
    "9": "luminance discrepancy",
    "10": "impractical luminosity",
    "11": "localized blur",
}


def bbox_region_str(x1, y1, x2, y2, w, h):
    if w <= 0 or h <= 0:
        return ""
    cx = 0.5 * (x1 + x2) / w
    cy = 0.5 * (y1 + y2) / h
    horiz = "left" if cx < 0.36 else ("right" if cx > 0.64 else "center")
    vert = "upper" if cy < 0.36 else ("lower" if cy > 0.64 else "middle")
    if vert == "middle" and horiz == "center":
        return "center region"
    if vert == "middle":
        return f"{horiz} side"
    if horiz == "center":
        return f"{vert} region"
    return f"{vert}-{horiz} region"


def build_synartifact():
    syn_root = "/home/ovais/QFormer_IQA_TTA/dataset/SynArtifact_repo/data"
    train_set = set(x.strip() for x in open(os.path.join(syn_root, "train.txt")) if x.strip())
    eval_set = set(x.strip() for x in open(os.path.join(syn_root, "eval.txt")) if x.strip())

    jsons = sorted(glob.glob(os.path.join(syn_root, "*/annotation_json_artifacts_class/*.json")))
    rows = []
    missing_imgs = 0
    for jp in jsons:
        d = json.load(open(jp))
        rel_img = d["Image path"].strip()
        abs_img = os.path.join(syn_root, rel_img)
        if not os.path.exists(abs_img):
            # Fallback match by stem inside same sub_data images folder
            sub_dir = os.path.dirname(os.path.dirname(jp))
            stem = os.path.splitext(os.path.basename(jp))[0]
            cand = glob.glob(os.path.join(sub_dir, "images", stem + ".*"))
            if cand:
                abs_img = cand[0]
                rel_img = os.path.relpath(abs_img, syn_root)
            else:
                missing_imgs += 1
                continue

        split = "train" if rel_img in train_set else ("val" if rel_img in eval_set else "train")
        prompt = str(d.get("Prompt", "")).strip()
        score = float(d.get("Aesthetics score", 0.5))

        cues = []
        for a in d.get("Artifacts annotation", []):
            cap = str(a.get("artifacts_caption", "")).strip()
            cls_id = str(a.get("artifacts_class", "")).strip()
            cls_name = SYN_CLASS_MAP.get(cls_id, "visual distortion")
            rs = a.get("rect_start", [0, 0])
            re_ = a.get("rect_end", [0, 0])
            cues.append(f"- Localized artifact ({cls_name}, bbox [{rs[0]},{rs[1]}]-[{re_[0]},{re_[1]}]): {cap}")

        other = str(d.get("Other artifacts caption", "None")).strip()
        if other and other.lower() != "none":
            cues.append(f"- Additional artifact: {other}")

        mis = str(d.get("T2I misalignment caption", "None")).strip()
        if mis and mis.lower() != "none":
            cues.append(f"- Prompt-image misalignment: {mis}")

        has_artifact = len(cues) > 0
        if not cues:
            cues_text = f"- No localized distortions or prompt misalignments annotated (human quality score: {score:.2f}/1.00)."
        else:
            cues_text = "\n".join(cues)

        rows.append(
            {
                "dataset": "SynArtifact",
                "split": split,
                "image_id": rel_img,
                "image_path": abs_img,
                "generator": str(d.get("Model Type", "")),
                "prompt": prompt,
                "gt_score": score,
                "has_gt_score": True,
                "has_artifact": has_artifact,
                "num_cues": len(cues),
                "coarse_annotations": cues_text,
            }
        )

    out_csv = os.path.join(OUT_DIR, "synartifact_raw_manifest.csv")
    fields = list(rows[0].keys())
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"[SynArtifact] Saved {len(rows)} rows (missing_imgs={missing_imgs}) -> {out_csv}")
    print("  Counts:", Counter((r["split"], r["has_artifact"]) for r in rows))
    return rows


def build_hadm():
    hadm_root = "/home/ovais/QFormer_IQA_TTA/dataset/HADM/human_artifact_dataset"
    info = pickle.load(open(os.path.join(hadm_root, "info.pkl"), "rb"))
    rows = []
    missing_imgs = 0

    for split_dir, split_name in [("train_ALL", "train"), ("val_ALL", "val")]:
        anno_dir = os.path.join(hadm_root, "annotations", split_dir)
        img_dir = os.path.join(hadm_root, "images", split_dir)
        jsons = sorted(glob.glob(os.path.join(anno_dir, "*.json")))
        for jp in jsons:
            d = json.load(open(jp))
            im_meta = d.get("image", {})
            fn = im_meta.get("file_name", os.path.basename(jp).replace(".json", ".png"))
            abs_img = os.path.join(img_dir, fn)
            if not os.path.exists(abs_img):
                missing_imgs += 1
                continue
            w = float(im_meta.get("width", 512))
            h = float(im_meta.get("height", 512))
            prompt = str(im_meta.get("prompt") or info.get(fn, "")).strip()
            gen = fn.split("_")[0]

            cues = []
            for a in d.get("annotation", []):
                part = str(a.get("body_parts", "")).strip()
                lvl = str(a.get("level", "")).strip()
                bb = a.get("bbox", [0, 0, 0, 0])
                x1, y1, x2, y2 = min(bb[0], bb[2]), min(bb[1], bb[3]), max(bb[0], bb[2]), max(bb[1], bb[3])
                reg = bbox_region_str(x1, y1, x2, y2, w, h)
                loc_note = f" in {reg}" if reg else ""
                cues.append(f"- Part: {part} | Level: {lvl}{loc_note}")

            for hum in d.get("human", []):
                tags = hum.get("tag", [])
                bb = hum.get("bbox", [0, 0, 0, 0])
                x1, y1, x2, y2 = min(bb[0], bb[2]), min(bb[1], bb[3]), max(bb[0], bb[2]), max(bb[1], bb[3])
                reg = bbox_region_str(x1, y1, x2, y2, w, h)
                loc_note = f" ({reg})" if reg else ""
                for t in tags:
                    cues.append(f"- Structural human defect: {t}{loc_note}")

            has_artifact = len(cues) > 0
            if not cues:
                cues_text = "- No localized human anatomical distortions observed; face, hands, limbs, and body proportions are intact."
            else:
                cues_text = "\n".join(cues)

            rows.append(
                {
                    "dataset": "HADM",
                    "split": split_name,
                    "image_id": f"{split_dir}/{fn}",
                    "image_path": abs_img,
                    "generator": gen,
                    "prompt": prompt,
                    "gt_score": None,
                    "has_gt_score": False,
                    "has_artifact": has_artifact,
                    "num_cues": len(cues),
                    "coarse_annotations": cues_text,
                }
            )

    out_csv = os.path.join(OUT_DIR, "hadm_raw_manifest.csv")
    fields = list(rows[0].keys())
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"[HADM] Saved {len(rows)} rows (missing_imgs={missing_imgs}) -> {out_csv}")
    print("  Counts:", Counter((r["split"], r["has_artifact"]) for r in rows))
    return rows


if __name__ == "__main__":
    build_synartifact()
    build_hadm()
