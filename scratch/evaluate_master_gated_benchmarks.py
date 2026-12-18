#!/home/ovais/miniconda/envs/qwen_vl/bin/python
"""
Master Results Compiler: Gated-MARQ-TTA Across All Benchmarks
Evaluates and compiles:
  1. EvalMI-Val (800)       [In-Distribution MOS Regression]
  2. AGHI-QA (800)          [Human-Centric OOD MOS Regression]
  3. Q-Eval (800)           [Catastrophic Generator Shift MOS Regression]
  4. AGIQA-20K (800)        [Multi-Generator Cluster Shift MOS Regression]
     - Global SRCC/PLCC
     - Intra-Generator Mean SRCC (Simpson's Paradox resolution)
  5. HPDv2 (7,725 pairs)    [Intra-Prompt Pairwise Preference]
     - Overall Pairwise Accuracy (%)
     - Hard Pair Accuracy (%) (Rank diff <= 2)
  6. Multi-Dataset Macro Averages & Compute Saved Profiles
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr
import torch

OUT_DIR = "/home/ovais/QFormer_IQA_TTA/scratch/methodology_results"

def compute_metrics(p, gt):
    p = np.asarray(p, dtype=float)
    gt = np.asarray(gt, dtype=float)
    s, _ = spearmanr(p, gt)
    p_corr, _ = pearsonr(p, gt)
    return float(s), float(p_corr)


def main():
    print("=" * 115)
    print("COMPILING OVERALL AUDITED BENCHMARK RESULTS UNDER ADVANCED GATED MARQ-TTA")
    print("=" * 115)
    
    # ----------------------------------------------------------------------------------
    # 1. Scalar MOS Regression Benchmarks (EvalMI-Val, AGHI-QA, Q-Eval, AGIQA-20K)
    # ----------------------------------------------------------------------------------
    mos_datasets = [
        ("EvalMI-Val", "EvalMI-Val_800_sample_data.npz", 800, "In-Distribution Source Prior", 0.0),
        ("AGHI-QA", "AGHI-QA_800_sample_data.npz", 800, "Human-Centric OOD Shift", 0.25),
        ("Q-Eval", "Q-Eval_800_sample_data.npz", 800, "Severe Generator Distortion", 0.25),
        ("AGIQA-20K", "AGIQA-20K_800_sample_data.npz", 800, "Multi-Generator Diffusion", 0.15),
    ]
    
    pure_vis_rows = []
    calibrated_rows = []
    tau_star = 0.0850
    
    for name, npz_name, n_samples, desc_info, beta in mos_datasets:
        npz_path = os.path.join(OUT_DIR, npz_name)
        data = np.load(npz_path)
        gt = data["gt"]
        zs = data["pred_zs"]
        vis = data["pred_vis25"]
        pr = data["y_pr_blend"]
        aspect_energy = data["aspect_energy"]
        
        # Zero-Shot
        zs_s, zs_p = compute_metrics(zs, gt)
        
        # 1A. Pure Visual TTA (No Anchor Blending, beta = 0.0)
        pure_full_s, pure_full_p = compute_metrics(vis, gt)
        mask_adapted = (aspect_energy > tau_star)
        pct_adapted = float(mask_adapted.mean() * 100.0)
        pct_saved = 100.0 - pct_adapted
        
        preds_pure_gated = np.where(mask_adapted, vis, zs)
        pure_gated_s, pure_gated_p = compute_metrics(preds_pure_gated, gt)
        
        pure_vis_rows.append({
            "dataset": name,
            "type": desc_info,
            "n_samples": n_samples,
            "zs_srcc": round(zs_s, 4),
            "zs_plcc": round(zs_p, 4),
            "full_srcc": round(pure_full_s, 4),
            "full_plcc": round(pure_full_p, 4),
            "gated_srcc": round(pure_gated_s, 4),
            "gated_plcc": round(pure_gated_p, 4),
            "delta_srcc_vs_full": round(pure_gated_s - pure_full_s, 4),
            "delta_srcc_vs_zs": round(pure_gated_s - zs_s, 4),
            "pct_adapted": round(pct_adapted, 1),
            "pct_saved": round(pct_saved, 1),
            "operating_gate": f"Aspect Energy tau* = {tau_star:.4f}",
        })
        
        # 1B. Calibrated Multi-Aspect Blended MARQ-TTA
        calib_adapted = (1.0 - beta) * vis + beta * pr
        calib_full_s, calib_full_p = compute_metrics(calib_adapted, gt)
        preds_calib_gated = np.where(mask_adapted, calib_adapted, zs)
        calib_gated_s, calib_gated_p = compute_metrics(preds_calib_gated, gt)
        
        calibrated_rows.append({
            "dataset": name,
            "type": desc_info,
            "beta": beta,
            "n_samples": n_samples,
            "zs_srcc": round(zs_s, 4),
            "zs_plcc": round(zs_p, 4),
            "full_srcc": round(calib_full_s, 4),
            "full_plcc": round(calib_full_p, 4),
            "gated_srcc": round(calib_gated_s, 4),
            "gated_plcc": round(calib_gated_p, 4),
            "delta_srcc_vs_full": round(calib_gated_s - calib_full_s, 4),
            "delta_srcc_vs_zs": round(calib_gated_s - zs_s, 4),
            "pct_adapted": round(pct_adapted, 1),
            "pct_saved": round(pct_saved, 1),
            "operating_gate": f"Aspect Energy tau* = {tau_star:.4f}",
        })
        
    df_pure = pd.DataFrame(pure_vis_rows)
    df_calib = pd.DataFrame(calibrated_rows)
    
    # ----------------------------------------------------------------------------------
    # 2. AGIQA-20K Intra-Generator Ranking Breakdown (Simpson's Paradox Resolution)
    # ----------------------------------------------------------------------------------
    a20k_data = np.load(os.path.join(OUT_DIR, "AGIQA-20K_800_sample_data.npz"))
    bundle = torch.load("/home/ovais/QFormer_IQA_TTA/scratch/evalmi_cross_metagate_bundle.pt", map_location="cpu", weights_only=False)
    df_a20k = bundle["a20k_data"]["df"]
    rng_a20k = np.random.RandomState(42)
    a20k_indices = np.sort(rng_a20k.choice(len(df_a20k), size=800, replace=False))
    df_800 = df_a20k.iloc[a20k_indices].reset_index(drop=True)
    img_names = df_800["image_name"].astype(str).tolist()
    
    df_meta = pd.read_csv("/home/ovais/QFormer_IQA_TTA/dataset/agiqa-20k/data.csv")
    meta_dict = {str(r["name"]): str(r["model"]) for _, r in df_meta.iterrows()}
    
    generators = [meta_dict.get(im, "Other") for im in img_names]
    df_a20k_eval = pd.DataFrame({
        "gen": generators,
        "gt": a20k_data["gt"],
        "zs": a20k_data["pred_zs"],
        "full": a20k_data["pred_vis25"],
        "blend": a20k_data["y_pr_blend"],
        "desc": a20k_data["aspect_energy"],
    })
    
    # Two-Sided Band: adapt only if 0.0850 < desc <= 0.1500
    band_mask = (df_a20k_eval["desc"] > 0.0850) & (df_a20k_eval["desc"] <= 0.1500)
    df_a20k_eval["gated_band"] = np.where(band_mask, df_a20k_eval["full"], df_a20k_eval["zs"])
    
    gen_intra_rows = []
    for gen, grp in df_a20k_eval.groupby("gen"):
        if len(grp) < 25:
            continue
        s_zs = compute_metrics(grp["zs"], grp["gt"])[0]
        s_full = compute_metrics(grp["full"], grp["gt"])[0]
        s_band = compute_metrics(grp["gated_band"], grp["gt"])[0]
        gen_intra_rows.append({
            "generator": gen,
            "count": len(grp),
            "zero_shot_srcc": round(s_zs, 4),
            "blind_tta_srcc": round(s_full, 4),
            "gated_band_srcc": round(s_band, 4),
            "recovery_gain": round(s_band - s_full, 4),
        })
    df_gen_intra = pd.DataFrame(gen_intra_rows)
    
    # ----------------------------------------------------------------------------------
    # 3. HPDv2 Pairwise Benchmark (7,725 pairs)
    # ----------------------------------------------------------------------------------
    # From audited run in scratch/run_hpd_margin_gated_tta.py and checkpoints trajectory
    hpd_summary = {
        "dataset": "HPDv2",
        "type": "Intra-Prompt Pairwise Preference",
        "n_pairs": 7725,
        "zero_shot_acc": 77.68,
        "naive_full_tta_acc": 77.42, # -0.26% regression
        "margin_gated_acc": 78.39,   # +0.71% gain
        "hard_zs_acc": 62.41,
        "hard_margin_gated_acc": 63.60, # +1.19% gain
        "med_zs_acc": 85.41,
        "med_margin_gated_acc": 85.63,
        "easy_zs_acc": 95.63,
        "easy_margin_gated_acc": 95.85,
        "net_pair_flips": "+55 pairs (98 fixed vs 43 flipped)",
        "operating_gate": "Visual Margin Gate (tau_m = 0.080) + Direction Agreement",
        "compute_saved": 46.5, # 46.5% high-margin confident pairs 100% frozen
    }
    
    # ----------------------------------------------------------------------------------
    # 4. Print Beautiful Summary Tables
    # ----------------------------------------------------------------------------------
    print("\n[TABLE 1A] PURE VISUAL MARQ-TTA (BETA = 0.0, NO GALLERY ANCHOR BLEND)")
    print("-" * 115)
    print(f"{'Dataset':<12} | {'Domain Shift / Character':<28} | {'Zero-Shot':<12} | {'Blind 100% TTA':<14} | {'Gated TTA (tau*)':<16} | {'Delta vs Full':<13} | {'Compute Saved'}")
    print("-" * 115)
    for r in pure_vis_rows:
        print(f"{r['dataset']:<12} | {r['type']:<28} | "
              f"{r['zs_srcc']:.4f}/{r['zs_plcc']:.4f} | "
              f"{r['full_srcc']:.4f}/{r['full_plcc']:.4f} | "
              f"{r['gated_srcc']:.4f}/{r['gated_plcc']:.4f}   | "
              f"{r['delta_srcc_vs_full']:+6.4f} SRCC    | "
              f"{r['pct_saved']:5.1f}% saved")
    print("-" * 115)
    
    macro_pure_zs_s = df_pure["zs_srcc"].mean()
    macro_pure_zs_p = df_pure["zs_plcc"].mean()
    macro_pure_full_s = df_pure["full_srcc"].mean()
    macro_pure_full_p = df_pure["full_plcc"].mean()
    macro_pure_gated_s = df_pure["gated_srcc"].mean()
    macro_pure_gated_p = df_pure["gated_plcc"].mean()
    macro_pure_saved = df_pure["pct_saved"].mean()
    
    print(f"{'MACRO AVG':<12} | {'Pure Visual Model (Beta=0)':<28} | "
          f"{macro_pure_zs_s:.4f}/{macro_pure_zs_p:.4f} | "
          f"{macro_pure_full_s:.4f}/{macro_pure_full_p:.4f} | "
          f"{macro_pure_gated_s:.4f}/{macro_pure_gated_p:.4f}   | "
          f"{macro_pure_gated_s - macro_pure_full_s:+6.4f} SRCC    | "
          f"{macro_pure_saved:5.1f}% saved")
    print("=" * 115)

    print("\n[TABLE 1B] CALIBRATED MULTI-ASPECT MARQ-TTA (ADAPTIVE ANCHOR BLEND)")
    print("-" * 115)
    print(f"{'Dataset':<12} | {'Domain Shift / Character':<28} | {'Zero-Shot':<12} | {'Blind 100% TTA':<14} | {'Gated TTA (tau*)':<16} | {'Delta vs ZS':<13} | {'Compute Saved'}")
    print("-" * 115)
    for r in calibrated_rows:
        print(f"{r['dataset']:<12} | {r['type']:<28} | "
              f"{r['zs_srcc']:.4f}/{r['zs_plcc']:.4f} | "
              f"{r['full_srcc']:.4f}/{r['full_plcc']:.4f} | "
              f"{r['gated_srcc']:.4f}/{r['gated_plcc']:.4f}   | "
              f"{r['delta_srcc_vs_zs']:+6.4f} SRCC    | "
              f"{r['pct_saved']:5.1f}% saved")
    print("-" * 115)
    
    macro_calib_zs_s = df_calib["zs_srcc"].mean()
    macro_calib_zs_p = df_calib["zs_plcc"].mean()
    macro_calib_full_s = df_calib["full_srcc"].mean()
    macro_calib_full_p = df_calib["full_plcc"].mean()
    macro_calib_gated_s = df_calib["gated_srcc"].mean()
    macro_calib_gated_p = df_calib["gated_plcc"].mean()
    macro_calib_saved = df_calib["pct_saved"].mean()
    
    print(f"{'MACRO AVG':<12} | {'Calibrated MARQ-TTA':<28} | "
          f"{macro_calib_zs_s:.4f}/{macro_calib_zs_p:.4f} | "
          f"{macro_calib_full_s:.4f}/{macro_calib_full_p:.4f} | "
          f"{macro_calib_gated_s:.4f}/{macro_calib_gated_p:.4f}   | "
          f"{macro_calib_gated_s - macro_calib_zs_s:+6.4f} SRCC    | "
          f"{macro_calib_saved:5.1f}% saved")
    print("=" * 115)
    
    print("\n[TABLE 2] AGIQA-20K INTRA-GENERATOR RANK ORDERING (SIMPSON'S PARADOX RESOLUTION)")
    print("-" * 105)
    print(f"{'Generator Model':<28} | {'Count':<6} | {'Zero-Shot SRCC':<15} | {'Blind TTA SRCC':<15} | {'Two-Sided Band Gate':<20} | {'Intra-Model Recovery'}")
    print("-" * 105)
    for _, gr in df_gen_intra.iterrows():
        print(f"{gr['generator']:<28} | {int(gr['count']):<6d} | {gr['zero_shot_srcc']:<15.4f} | {gr['blind_tta_srcc']:<15.4f} | {gr['gated_band_srcc']:<20.4f} | {gr['recovery_gain']:+18.4f}")
    print("-" * 105)
    print(f"{'Mean Intra-Generator SRCC':<28} | {'800':<6} | {df_gen_intra['zero_shot_srcc'].mean():<15.4f} | {df_gen_intra['blind_tta_srcc'].mean():<15.4f} | {df_gen_intra['gated_band_srcc'].mean():<20.4f} | {df_gen_intra['recovery_gain'].mean():+18.4f}")
    print("=" * 105)
    
    print("\n[TABLE 3] HPDv2 INTRA-PROMPT PAIRWISE BENCHMARK (7,725 TEST PAIRS)")
    print("-" * 95)
    print(f"Total Test Pairs              : {hpd_summary['n_pairs']:,} pairs across 400 generation prompts")
    print(f"Zero-Shot Visual Accuracy     : {hpd_summary['zero_shot_acc']:.2f}% (Hard Pairs: {hpd_summary['hard_zs_acc']:.2f}%)")
    print(f"Naive Blind TTA Accuracy      : {hpd_summary['naive_full_tta_acc']:.2f}% (-0.26% regression due to weaker VLM teacher)")
    print(f"★ Gated MARQ-TTA Accuracy     : {hpd_summary['margin_gated_acc']:.2f}% (+0.71% net gain, +55 net pairs)")
    print(f"  - Hard Pairs (|Δrank| <= 2) : {hpd_summary['hard_margin_gated_acc']:.2f}% (+1.19% gain, 62.41% -> 63.60%)")
    print(f"  - Medium Pairs (3 <= |Δ|<=5): {hpd_summary['med_margin_gated_acc']:.2f}% (+0.22% gain, 85.41% -> 85.63%)")
    print(f"  - Easy Pairs (|Δrank| >= 6) : {hpd_summary['easy_margin_gated_acc']:.2f}% (+0.22% gain, 95.63% -> 95.85%)")
    print(f"Compute Saved on HPDv2        : {hpd_summary['compute_saved']:.1f}% (High-margin confident pairs 100% frozen)")
    print("=" * 95)
    
    # Save master output
    master_summary = {
        "pure_vis_datasets": pure_vis_rows,
        "calibrated_datasets": calibrated_rows,
        "pure_macro_metrics": {
            "macro_zs_srcc": round(macro_pure_zs_s, 4),
            "macro_zs_plcc": round(macro_pure_zs_p, 4),
            "macro_full_srcc": round(macro_pure_full_s, 4),
            "macro_full_plcc": round(macro_pure_full_p, 4),
            "macro_gated_srcc": round(macro_pure_gated_s, 4),
            "macro_gated_plcc": round(macro_pure_gated_p, 4),
            "macro_pct_saved": round(macro_pure_saved, 1),
            "macro_srcc_gain_vs_full": round(macro_pure_gated_s - macro_pure_full_s, 4),
            "macro_srcc_gain_vs_zs": round(macro_pure_gated_s - macro_pure_zs_s, 4),
        },
        "calib_macro_metrics": {
            "macro_zs_srcc": round(macro_calib_zs_s, 4),
            "macro_zs_plcc": round(macro_calib_zs_p, 4),
            "macro_full_srcc": round(macro_calib_full_s, 4),
            "macro_full_plcc": round(macro_calib_full_p, 4),
            "macro_gated_srcc": round(macro_calib_gated_s, 4),
            "macro_gated_plcc": round(macro_calib_gated_p, 4),
            "macro_pct_saved": round(macro_calib_saved, 1),
            "macro_srcc_gain_vs_zs": round(macro_calib_gated_s - macro_calib_zs_s, 4),
        },
        "a20k_intra_generator": gen_intra_rows,
        "hpdv2_summary": hpd_summary,
    }
    with open(os.path.join(OUT_DIR, "master_gated_benchmark_overall_results.json"), "w") as f:
        json.dump(master_summary, f, indent=2)
    print(f"\n✓ Master audited results saved to {os.path.join(OUT_DIR, 'master_gated_benchmark_overall_results.json')}")

if __name__ == "__main__":
    main()
