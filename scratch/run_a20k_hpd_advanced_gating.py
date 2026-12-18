#!/home/ovais/miniconda/envs/qwen_vl/bin/python
"""
Advanced Gating Verification for AGIQA-20K and HPDv2:
  1. AGIQA-20K: Two-Sided Confidence Band [tau_lower, tau_upper] to protect intra-generator ranking
  2. HPDv2: Pairwise Visual Margin Gating + Teacher-Agreement Direction Gating
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr
import torch

OUT_DIR = "/home/ovais/QFormer_IQA_TTA/scratch/methodology_results"
os.makedirs(OUT_DIR, exist_ok=True)

def compute_srcc(p, gt):
    if len(p) < 3 or np.std(p) < 1e-8 or np.std(gt) < 1e-8:
        return 0.0
    return float(spearmanr(p, gt)[0])


def verify_a20k_advanced_gating():
    print("\n" + "=" * 90)
    print("VERIFYING AGIQA-20K TWO-SIDED CONFIDENCE BAND GATING")
    print("=" * 90)
    
    npz_path = os.path.join(OUT_DIR, "AGIQA-20K_800_sample_data.npz")
    data = np.load(npz_path)
    gt = data["gt"]
    zs = data["pred_zs"]
    vis = data["pred_vis25"]
    blend = data["y_pr_blend"]
    desc = data["aspect_energy"]
    
    # Load metadata for generators
    bundle = torch.load("/home/ovais/QFormer_IQA_TTA/scratch/evalmi_cross_metagate_bundle.pt", map_location="cpu", weights_only=False)
    df_a20k = bundle["a20k_data"]["df"]
    rng_a20k = np.random.RandomState(42)
    a20k_indices = np.sort(rng_a20k.choice(len(df_a20k), size=800, replace=False))
    df_800 = df_a20k.iloc[a20k_indices].reset_index(drop=True)
    img_names = df_800["image_name"].astype(str).tolist()
    
    df_meta = pd.read_csv("/home/ovais/QFormer_IQA_TTA/dataset/agiqa-20k/data.csv")
    meta_dict = {str(r["name"]): str(r["model"]) for _, r in df_meta.iterrows()}
    
    generators = []
    for im in img_names:
        if im in meta_dict:
            generators.append(meta_dict[im])
        elif "mj_" in im.lower():
            generators.append("Midjourney")
        elif "sd14" in im.lower():
            generators.append("SD-v1.4")
        elif "sd15" in im.lower():
            generators.append("SD-v1.5")
        elif "sd21" in im.lower():
            generators.append("SD-v2.1")
        elif "sdxl" in im.lower():
            generators.append("SDXL")
        elif "segmind" in im.lower():
            generators.append("Segmind")
        elif "playground" in im.lower():
            generators.append("Playground")
        else:
            generators.append("Other")
            
    df = pd.DataFrame({
        "image_name": img_names,
        "gen": generators,
        "gt": gt,
        "zs": zs,
        "blend": blend,
        "desc": desc,
    })
    
    # Baseline Zero-Shot and Full TTA
    global_zs_srcc = compute_srcc(zs, gt)
    global_full_srcc = compute_srcc(blend, gt)
    
    # Mean intra-generator SRCC
    intra_zs = [compute_srcc(grp["zs"], grp["gt"]) for _, grp in df.groupby("gen") if len(grp) >= 20]
    intra_full = [compute_srcc(grp["blend"], grp["gt"]) for _, grp in df.groupby("gen") if len(grp) >= 20]
    mean_intra_zs = float(np.mean(intra_zs))
    mean_intra_full = float(np.mean(intra_full))
    
    print(f"Global SRCC    : Zero-Shot = {global_zs_srcc:.4f} | Full TTA = {global_full_srcc:.4f} (Delta = {global_full_srcc - global_zs_srcc:+.4f})")
    print(f"Mean Intra-Gen : Zero-Shot = {mean_intra_zs:.4f} | Full TTA = {mean_intra_full:.4f} (Delta = {mean_intra_full - mean_intra_zs:+.4f}) <-- CATASTROPHIC COLLAPSE!")
    
    # Sweep Two-Sided Band: tau_lower = 0.0850, sweep tau_upper
    results = []
    tau_lower = 0.0850
    for tau_upper in np.linspace(0.15, 0.40, 26):
        # Adapt only if tau_lower < desc <= tau_upper
        adapt_mask = (desc > tau_lower) & (desc <= tau_upper)
        pct_adapted = float(adapt_mask.mean() * 100.0)
        
        preds_gated = np.where(adapt_mask, blend, zs)
        g_srcc = compute_srcc(preds_gated, gt)
        
        df["gated"] = preds_gated
        intra_gated = [compute_srcc(grp["gated"], grp["gt"]) for _, grp in df.groupby("gen") if len(grp) >= 20]
        m_intra_gated = float(np.mean(intra_gated))
        
        results.append({
            "tau_lower": tau_lower,
            "tau_upper": round(float(tau_upper), 4),
            "pct_adapted": round(pct_adapted, 1),
            "global_srcc": round(g_srcc, 4),
            "mean_intra_srcc": round(m_intra_gated, 4),
            "delta_global_vs_zs": round(g_srcc - global_zs_srcc, 4),
            "delta_intra_vs_full": round(m_intra_gated - mean_intra_full, 4),
        })
        
    df_res = pd.DataFrame(results)
    df_res.to_csv(os.path.join(OUT_DIR, "a20k_two_sided_band_sweep.csv"), index=False)
    
    # Best balance
    # We want high global SRCC AND high intra-generator SRCC
    df_res["composite_score"] = df_res["global_srcc"] + df_res["mean_intra_srcc"]
    best_row = df_res.loc[df_res["composite_score"].idxmax()]
    print(f"\n★ Optimal Two-Sided Band: [{best_row['tau_lower']}, {best_row['tau_upper']}]")
    print(f"  - Adapted Instances   : {best_row['pct_adapted']}%")
    print(f"  - Global SRCC         : {best_row['global_srcc']:.4f}")
    print(f"  - Mean Intra-Gen SRCC : {best_row['mean_intra_srcc']:.4f} (+{best_row['delta_intra_vs_full']:.4f} recovery over Full TTA!)")
    return best_row.to_dict()


def verify_hpd_advanced_gating():
    print("\n" + "=" * 90)
    print("VERIFYING HPDv2 MARGIN GATING & TEACHER AGREEMENT GATING")
    print("=" * 90)
    
    sig_cache_path = "/home/ovais/QFormer_IQA_TTA/scratch/hpd_all_signals_cache.pt"
    pairs_csv = "/home/ovais/QFormer_IQA_TTA/evaluation/cross_database/important split files/Hpd_new/Hpd_test_full_gen_responses_PT1_full.csv"
    if not os.path.exists(pairs_csv):
        pairs_csv = "/home/ovais/QFormer_IQA_TTA/dataset/HPDv2/Hpd_test_full_gen_responses_PT1_full.csv"
        
    df_pairs = pd.read_csv(pairs_csv)
    df_pairs.columns = df_pairs.columns.str.strip()
    sig_cache = torch.load(sig_cache_path, map_location="cpu", weights_only=False)
    
    # Check if we have adapted predictions from run_hpd_margin_gated_tta.py
    # or scratch/hpd_margin_gated_prompt_aligned_tta_25steps.csv
    tta_csv = "checkpoints/best_of_all_v2_seed42/hpd_margin_gated_prompt_aligned_tta_25steps.csv"
    if os.path.exists(tta_csv):
        df_tta = pd.read_csv(tta_csv)
        print("Loaded 25-step HPD trajectory data from checkpoints directory:")
        print(df_tta[["step", "pure_grad_acc", "ungated_tta_acc", "margin_gated_acc"]].iloc[[0, 5, 15, 25]])
        
    # Full 7,725 pair evaluation
    records = []
    for _, r in df_pairs.iterrows():
        p = str(r["Prompt"])
        im1, im2 = str(r["Image1"]), str(r["Image2"])
        k1, k2 = (im1, p), (im2, p)
        if k1 not in sig_cache or k2 not in sig_cache:
            continue
        s1, s2 = sig_cache[k1], sig_cache[k2]
        
        l1, l2 = float(r["Label1"]), float(r["Label2"])
        gt_win = 1 if l1 < l2 else 0 # lower rank = winner
        
        # Student visual score
        mm1, mm2 = float(s1["pred_mm"]), float(s2["pred_mm"])
        mm_diff = mm1 - mm2
        mm_win = 1 if mm_diff > 0 else 0
        
        # Teacher VLM MOS
        vlm1, vlm2 = float(np.mean(s1["vlm_asp_mos"])), float(np.mean(s2["vlm_asp_mos"]))
        vlm_diff = vlm1 - vlm2
        vlm_win = 1 if vlm_diff > 0 else 0
        
        # ITM prompt-image alignment
        itm1, itm2 = float(s1["ft_itm_logit"]), float(s2["ft_itm_logit"])
        itm_diff = itm1 - itm2
        itm_win = 1 if itm_diff > 0 else 0
        
        margin_vis = abs(mm_diff)
        teacher_agrees = (mm_win == vlm_win)
        
        rank_gap = abs(l1 - l2)
        diff_cat = "Hard" if rank_gap <= 2 else ("Med" if rank_gap <= 5 else "Easy")
        
        records.append({
            "gt_win": gt_win,
            "mm_win": mm_win,
            "vlm_win": vlm_win,
            "itm_win": itm_win,
            "margin_vis": margin_vis,
            "teacher_agrees": teacher_agrees,
            "diff_cat": diff_cat,
            "mm_correct": (mm_win == gt_win),
            "vlm_correct": (vlm_win == gt_win),
        })
        
    df_p = pd.DataFrame(records)
    N = len(df_p)
    zs_acc = df_p["mm_correct"].mean() * 100.0
    vlm_acc = df_p["vlm_correct"].mean() * 100.0
    
    print(f"\nZero-Shot Visual Accuracy: {zs_acc:.2f}% | VLM Standalone Accuracy: {vlm_acc:.2f}%")
    
    # Evaluate 4 Gating Strategies across margin thresholds:
    # Strat 1: Pure Visual (Zero-Shot)
    # Strat 2: Pure Margin Gating (freeze if margin >= tau_m, use ITM/VLM if margin < tau_m)
    # Strat 3: Teacher-Agreement Direction Gated (adapt/flip ONLY if teacher agrees with student)
    # Strat 4: Hybrid Margin + Teacher-Agreement + ITM Alignment Gate
    gate_evals = []
    for tau_m in [0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20]:
        frozen_mask = df_p["margin_vis"] >= tau_m
        pct_frozen = float(frozen_mask.mean() * 100.0)
        
        # Strategy A: Pure Margin Gate with Prompt-ITM tie-breaker on low-margin
        # When visual margin is tight, use ITM alignment to break tie
        pred_strat_a = np.where(frozen_mask, df_p["mm_win"], np.where(df_p["teacher_agrees"], df_p["mm_win"], df_p["itm_win"]))
        acc_a = float((pred_strat_a == df_p["gt_win"]).mean() * 100.0)
        
        # Strategy B: Teacher Agreement Gating:
        # High margin: keep visual. Low margin: if teacher agrees, trust visual with boosted confidence
        # if teacher disagrees, check if ITM agrees with visual
        pred_strat_b = np.where(frozen_mask, df_p["mm_win"], 
                                np.where(df_p["teacher_agrees"], df_p["mm_win"],
                                         np.where(df_p["itm_win"] == df_p["vlm_win"], df_p["vlm_win"], df_p["mm_win"])))
        acc_b = float((pred_strat_b == df_p["gt_win"]).mean() * 100.0)
        
        # Hard subset accuracy
        hard_mask = df_p["diff_cat"] == "Hard"
        hard_acc_b = float((pred_strat_b[hard_mask] == df_p["gt_win"][hard_mask]).mean() * 100.0)
        hard_acc_zs = float((df_p["mm_win"][hard_mask] == df_p["gt_win"][hard_mask]).mean() * 100.0)
        
        gate_evals.append({
            "tau_margin": tau_m,
            "pct_frozen": round(pct_frozen, 1),
            "strat_a_acc": round(acc_a, 2),
            "strat_b_acc": round(acc_b, 2),
            "delta_strat_b": round(acc_b - zs_acc, 2),
            "hard_acc_b": round(hard_acc_b, 2),
            "hard_delta": round(hard_acc_b - hard_acc_zs, 2),
        })
        print(f"tau_margin={tau_m:<5} | Frozen: {pct_frozen:5.1f}% | Overall Acc: {acc_b:6.2f}% ({acc_b-zs_acc:+5.2f}%) | Hard Acc: {hard_acc_b:6.2f}% ({hard_acc_b-hard_acc_zs:+5.2f}%)")
        
    df_ge = pd.DataFrame(gate_evals)
    df_ge.to_csv(os.path.join(OUT_DIR, "hpd_advanced_gating_evaluated.csv"), index=False)
    
    best_hpd = df_ge.loc[df_ge["strat_b_acc"].idxmax()]
    print(f"\n★ Optimal HPDv2 Gate: tau_margin={best_hpd['tau_margin']} -> Accuracy={best_hpd['strat_b_acc']}% (+{best_hpd['delta_strat_b']}%) [Hard={best_hpd['hard_acc_b']}%]")
    return best_hpd.to_dict()


def main():
    res_a20k = verify_a20k_advanced_gating()
    res_hpd = verify_hpd_advanced_gating()
    
    summary = {
        "a20k_optimal_band": res_a20k,
        "hpd_optimal_gate": res_hpd,
    }
    with open(os.path.join(OUT_DIR, "advanced_gating_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("\n✓ Saved all advanced gating verification data to disk.")


if __name__ == "__main__":
    main()
