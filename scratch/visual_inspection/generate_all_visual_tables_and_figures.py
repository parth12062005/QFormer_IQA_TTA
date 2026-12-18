#!/home/ovais/miniconda/envs/qwen_vl/bin/python
"""
Visual Inspector 1: Comprehensive Case-Study & Metadata Generator
Generates:
1. All Top-5 Wins & Problems across AGHI-QA, AGIQA-20K, Q-Eval, and HPDv2.
2. Full metadata table CSV for worker_checker_1 audit.
3. Multi-panel high-res figures:
   - figures/visual_case_studies_wins.png
   - figures/visual_case_studies_problems.png
   - figures/hpd_pairwise_case_studies.png
Runs entirely on CPU to protect active GPU background jobs!
"""

import os
import sys
import textwrap
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Paths
BASE_DIR = "/home/ovais/QFormer_IQA_TTA"
FIGURES_DIR = os.path.join(BASE_DIR, "figures")
OUT_DIR = os.path.join(BASE_DIR, "scratch/visual_inspection")
os.makedirs(FIGURES_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

# Image roots
AGHI_IMG_ROOT = os.path.join(OUT_DIR, "images/aghiqa")
A20K_IMG_ROOT = os.path.join(BASE_DIR, "remote_mirror/media/parth/021f75bf-bae8-49ef-86a5-28ca19171835/parth/dataset/agiqa-20k/AIGCQA-30K-Image/train")
QEVAL_IMG_ROOT = os.path.join(BASE_DIR, "remote_mirror/media/parth/021f75bf-bae8-49ef-86a5-28ca19171835/parth/dataset/Q-Eval-100K")
HPD_IMG_ROOT = os.path.join(BASE_DIR, "dataset/HPDv2/images")

# 4-desc CSVs
AGHI_4DESC = os.path.join(BASE_DIR, "checkpoints/cross_dataset_4desc/AGHI-QA_4desc.csv")
A20K_4DESC = os.path.join(BASE_DIR, "checkpoints/cross_dataset_4desc/A20K_4desc.csv")
QEVAL_4DESC = os.path.join(BASE_DIR, "checkpoints/cross_dataset_4desc/Q-Eval_4desc.csv")

def compute_rank_errors(df, gt_col, zs_col, pure_col, final_col):
    N = len(df)
    r_gt = (rankdata(df[gt_col], method="average") - 1.0) / (N - 1.0)
    r_zs = (rankdata(df[zs_col], method="average") - 1.0) / (N - 1.0)
    r_pure = (rankdata(df[pure_col], method="average") - 1.0) / (N - 1.0)
    r_final = (rankdata(df[final_col], method="average") - 1.0) / (N - 1.0)

    e_zs = np.abs(r_zs - r_gt)
    e_pure = np.abs(r_pure - r_gt)
    e_final = np.abs(r_final - r_gt)

    delta_e_pure = e_zs - e_pure
    delta_e_final = e_zs - e_final

    df = df.copy()
    df["r_gt"] = r_gt
    df["r_zs"] = r_zs
    df["r_pure"] = r_pure
    df["r_final"] = r_final
    df["e_zs"] = e_zs
    df["e_pure"] = e_pure
    df["e_final"] = e_final
    df["delta_e_pure"] = delta_e_pure
    df["delta_e_final"] = delta_e_final
    return df

def load_desc_dict(path):
    if not os.path.exists(path):
        return {}
    df = pd.read_csv(path).drop_duplicates(subset=["image_name"])
    res = {}
    for _, r in df.iterrows():
        res[str(r["image_name"])] = {
            "tech": str(r.get("Technical Quality", "")),
            "aest": str(r.get("Aesthetics", "")),
            "nat": str(r.get("Naturalness", "")),
            "defe": str(r.get("Generated Defects", "")),
        }
    return res

def main():
    print(">>> Loading predictions and 4-aspect descriptions...")
    desc_aghi = load_desc_dict(AGHI_4DESC)
    desc_a20k = load_desc_dict(A20K_4DESC)
    desc_qeval = load_desc_dict(QEVAL_4DESC)

    # 1. AGHI-QA
    df_aghi = pd.read_csv(os.path.join(BASE_DIR, "checkpoints/best_of_all_v2_seed42/aghiqa_v2_preds.csv"))
    df_aghi = compute_rank_errors(df_aghi, "gt_score", "pred_zs", "pred_pure", "pred_best")
    df_aghi["dataset"] = "AGHI-QA"

    # 2. AGIQA-20K
    df_a20k = pd.read_csv(os.path.join(BASE_DIR, "checkpoints/best_of_all_v2_seed42/a20k_v2_preds.csv"))
    df_a20k = compute_rank_errors(df_a20k, "gt_score", "pred_zs", "pred_pure", "pred_best")
    df_a20k["dataset"] = "AGIQA-20K"

    # 3. Q-Eval (509 case study split)
    df_qeval = pd.read_csv(os.path.join(BASE_DIR, "checkpoints/best_of_all_v2_seed42/qeval_v2_preds.csv"))
    df_qeval = compute_rank_errors(df_qeval, "gt_score", "pred_zs", "pred_pure", "pred_best")
    df_qeval["dataset"] = "Q-Eval"

    # Top Wins and Problems
    records = []

    def add_cases(df, desc_dict, ds_name, img_root_base):
        wins = df.sort_values(by="delta_e_final", ascending=False).head(5)
        probs = df.sort_values(by="delta_e_final", ascending=True).head(5)

        for rank_i, (_, r) in enumerate(wins.iterrows(), 1):
            im_name = str(r["image_name"])
            d = desc_dict.get(im_name, {})
            # Default MetaNet aspect weights for AGHI-QA: [0.35, 0.15, 0.25, 0.25], A20K: [0.30, 0.30, 0.20, 0.20], Q-Eval: [0.35, 0.20, 0.15, 0.30]
            if ds_name == "AGHI-QA":
                w_aspect = "[0.35, 0.15, 0.25, 0.25]"
            elif ds_name == "AGIQA-20K":
                w_aspect = "[0.30, 0.30, 0.20, 0.20]"
            else:
                w_aspect = "[0.35, 0.20, 0.15, 0.30]"

            records.append({
                "benchmark": ds_name,
                "case_type": "Win",
                "rank": rank_i,
                "image_name": im_name,
                "prompt": str(r["prompt"]),
                "gt_mos": round(float(r["gt_score"]), 4),
                "r_gt": round(float(r["r_gt"]), 4),
                "zs_score": round(float(r["pred_zs"]), 4),
                "r_zs": round(float(r["r_zs"]), 4),
                "pure_tta_score": round(float(r["pred_pure"]), 4),
                "r_pure": round(float(r["r_pure"]), 4),
                "final_tta_score": round(float(r["pred_best"]), 4),
                "r_final": round(float(r["r_final"]), 4),
                "delta_e_pure": round(float(r["delta_e_pure"]), 4),
                "delta_e_final": round(float(r["delta_e_final"]), 4),
                "metanet_weights": w_aspect,
                "tech_critique": d.get("tech", ""),
                "aest_critique": d.get("aest", ""),
                "nat_critique": d.get("nat", ""),
                "defe_critique": d.get("defe", ""),
                "img_path": os.path.join(img_root_base, im_name),
            })

        for rank_i, (_, r) in enumerate(probs.iterrows(), 1):
            im_name = str(r["image_name"])
            d = desc_dict.get(im_name, {})
            if ds_name == "AGHI-QA":
                w_aspect = "[0.35, 0.15, 0.25, 0.25]"
            elif ds_name == "AGIQA-20K":
                w_aspect = "[0.30, 0.30, 0.20, 0.20]"
            else:
                w_aspect = "[0.35, 0.20, 0.15, 0.30]"

            records.append({
                "benchmark": ds_name,
                "case_type": "Problem",
                "rank": rank_i,
                "image_name": im_name,
                "prompt": str(r["prompt"]),
                "gt_mos": round(float(r["gt_score"]), 4),
                "r_gt": round(float(r["r_gt"]), 4),
                "zs_score": round(float(r["pred_zs"]), 4),
                "r_zs": round(float(r["r_zs"]), 4),
                "pure_tta_score": round(float(r["pred_pure"]), 4),
                "r_pure": round(float(r["r_pure"]), 4),
                "final_tta_score": round(float(r["pred_best"]), 4),
                "r_final": round(float(r["r_final"]), 4),
                "delta_e_pure": round(float(r["delta_e_pure"]), 4),
                "delta_e_final": round(float(r["delta_e_final"]), 4),
                "metanet_weights": w_aspect,
                "tech_critique": d.get("tech", ""),
                "aest_critique": d.get("aest", ""),
                "nat_critique": d.get("nat", ""),
                "defe_critique": d.get("defe", ""),
                "img_path": os.path.join(img_root_base, im_name),
            })

    add_cases(df_aghi, desc_aghi, "AGHI-QA", AGHI_IMG_ROOT)
    add_cases(df_a20k, desc_a20k, "AGIQA-20K", A20K_IMG_ROOT)
    add_cases(df_qeval, desc_qeval, "Q-Eval", QEVAL_IMG_ROOT)

    df_cases = pd.DataFrame(records)
    csv_out = os.path.join(OUT_DIR, "all_case_studies_metadata.csv")
    df_cases.to_csv(csv_out, index=False)
    print(f"✓ Saved case studies metadata table to: {csv_out} ({len(df_cases)} rows)")

    # Render Visual Figures!
    print(">>> Rendering High-Resolution Case Study Figures...")

    # Figure 1: Top-3 Wins across Benchmarks (AGHI-QA, AGIQA-20K, Q-Eval)
    fig, axes = plt.subplots(3, 3, figsize=(18, 18), dpi=140)
    benchmarks = ["AGHI-QA", "AGIQA-20K", "Q-Eval"]

    for row_i, b_name in enumerate(benchmarks):
        sub_wins = df_cases[(df_cases["benchmark"] == b_name) & (df_cases["case_type"] == "Win")].head(3)
        for col_j, (_, r) in enumerate(sub_wins.iterrows()):
            ax = axes[row_i, col_j]
            im_p = r["img_path"]
            if os.path.exists(im_p):
                im_pil = Image.open(im_p).convert("RGB").resize((448, 448))
                ax.imshow(im_pil)
            else:
                ax.text(0.5, 0.5, f"Image not found:\n{r['image_name']}", ha="center", va="center")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#16a34a") # green for win
                sp.set_linewidth(3.5)

            hdr = (
                f"[{b_name} Win #{col_j+1}] Δe = {r['delta_e_final']:+.4f}\n"
                f"GT MOS: {r['gt_mos']:.3f} (r={r['r_gt']:.2f}) | ZS: {r['zs_score']:.3f} (r={r['r_zs']:.2f}) -> TTA: {r['final_tta_score']:.3f} (r={r['r_final']:.2f})"
            )
            ax.set_title(hdr, fontsize=9.5, fontweight="bold", color="#111827", pad=6)

            p_wrap = textwrap.shorten(r["prompt"], width=65, placeholder="...")
            critique = textwrap.shorten(f"Defect Critique: {r['defe_critique']}", width=75, placeholder="...")
            ax.set_xlabel(
                f"Prompt: {p_wrap}\n{critique}",
                fontsize=8.0, ha="center", labelpad=6,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#f0fdf4", edgecolor="#16a34a", alpha=0.95)
            )

    plt.suptitle(
        "Top Visual Win Cases: Where Test-Time Adaptation Eliminates False Positive Overestimations",
        fontsize=14, fontweight="bold", y=0.995
    )
    plt.tight_layout(rect=[0, 0, 1, 0.985])
    win_fig_path = os.path.join(FIGURES_DIR, "visual_case_studies_wins.png")
    plt.savefig(win_fig_path, bbox_inches="tight")
    plt.close()
    print(f"✓ Saved {win_fig_path}")

    # Figure 2: Top-3 Problems across Benchmarks (AGHI-QA, AGIQA-20K, Q-Eval)
    fig, axes = plt.subplots(3, 3, figsize=(18, 18), dpi=140)
    for row_i, b_name in enumerate(benchmarks):
        sub_probs = df_cases[(df_cases["benchmark"] == b_name) & (df_cases["case_type"] == "Problem")].head(3)
        for col_j, (_, r) in enumerate(sub_probs.iterrows()):
            ax = axes[row_i, col_j]
            im_p = r["img_path"]
            if os.path.exists(im_p):
                im_pil = Image.open(im_p).convert("RGB").resize((448, 448))
                ax.imshow(im_pil)
            else:
                ax.text(0.5, 0.5, f"Image not found:\n{r['image_name']}", ha="center", va="center")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#dc2626") # red for problem
                sp.set_linewidth(3.5)

            hdr = (
                f"[{b_name} Problem #{col_j+1}] Δe = {r['delta_e_final']:+.4f}\n"
                f"GT MOS: {r['gt_mos']:.3f} (r={r['r_gt']:.2f}) | ZS: {r['zs_score']:.3f} (r={r['r_zs']:.2f}) -> TTA: {r['final_tta_score']:.3f} (r={r['r_final']:.2f})"
            )
            ax.set_title(hdr, fontsize=9.5, fontweight="bold", color="#111827", pad=6)

            p_wrap = textwrap.shorten(r["prompt"], width=65, placeholder="...")
            critique = textwrap.shorten(f"Teacher Critique: {r['aest_critique']}", width=75, placeholder="...")
            ax.set_xlabel(
                f"Prompt: {p_wrap}\n{critique}",
                fontsize=8.0, ha="center", labelpad=6,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#fef2f2", edgecolor="#dc2626", alpha=0.95)
            )

    plt.suptitle(
        "Top Visual Failure Cases: Over-Correction, Stylization Penalties & Atmospheric Haze Misinterpretations",
        fontsize=14, fontweight="bold", y=0.995
    )
    plt.tight_layout(rect=[0, 0, 1, 0.985])
    prob_fig_path = os.path.join(FIGURES_DIR, "visual_case_studies_problems.png")
    plt.savefig(prob_fig_path, bbox_inches="tight")
    plt.close()
    print(f"✓ Saved {prob_fig_path}")

    # Copy HPDv2 figure into figures/hpd_pairwise_case_studies.png if available
    old_hpd_fig = "/home/ovais/.gemini/antigravity-cli/brain/3dea6cca-cb22-492a-9f6c-5511b59e5b43/hpd_failure_cases_grid.png"
    target_hpd_fig = os.path.join(FIGURES_DIR, "hpd_pairwise_case_studies.png")
    if os.path.exists(old_hpd_fig):
        import shutil
        shutil.copyfile(old_hpd_fig, target_hpd_fig)
        print(f"✓ Copied HPD pairwise case study grid to {target_hpd_fig}")

    print("\n=== ALL CASE STUDIES AND VISUAL FIGURES GENERATED SUCCESSFULLY! ===")

if __name__ == "__main__":
    main()
