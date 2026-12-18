"""
Audit Script for Skeptic Agent 1:
Prior Score Fusion (beta=0.25) vs Pure Visual (beta=0.0) Decomposition.
Runs on CPU only. Reads saved CSVs on disk.
"""

import os
import pandas as pd
import numpy as np

CSV_5S_RAW = "/home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/ablation_5seed_loo_single/stage2_tta_5seeds_raw.csv"
CSV_5S_S15 = "/home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/ablation_5seed_loo_single/stage2_tta_5seeds_step15_uniform_summary.csv"
CSV_5S_S20 = "/home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/ablation_5seed_loo_single/stage2_tta_5seeds_step20_uniform_summary.csv"
CSV_FULL_5S = "/home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/full_test_5seed/all_5seeds_full_test_raw.csv"
CSV_PIPE_A = "/home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/pipeline_a_clean_constant_beta_pureret_with_ycos_384d_results.csv"
CSV_UNIFORM = "/home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/ablation_uniform025_vs_metanet_pipeline_a_800.csv"

def audit_5seeds_full_4loss():
    print("=" * 100)
    print("1. 5-SEED AUDIT OF 00_Full_4Loss: STEP 0 (beta=0.0 & 0.25) vs FINAL / STEP 15 / STEP 20")
    print("=" * 100)
    df = pd.read_csv(CSV_5S_RAW)
    f4 = df[df["variant"] == "00_Full_4Loss"]

    results = []
    datasets = f4["dataset"].unique()

    for ds in datasets:
        sub = f4[f4["dataset"] == ds]
        fst = int(sub["final_step"].iloc[0])
        mode = sub["metric_mode"].iloc[0]

        # Metric 1
        zs_mean = sub["zs_m1"].mean()
        zs_std = sub["zs_m1"].std()

        s0_mean = sub["step0_m1"].mean()
        s0_std = sub["step0_m1"].std()

        pf_mean = sub["pure_final_m1"].mean()
        pf_std = sub["pure_final_m1"].std()

        fn_mean = sub["final_m1"].mean()
        fn_std = sub["final_m1"].std()

        s15_mean = sub["step_15_m1"].mean()
        s15_std = sub["step_15_m1"].std()

        s20_mean = sub["step_20_m1"].mean()
        s20_std = sub["step_20_m1"].std()

        tot_gain = fn_mean - zs_mean
        s0_prior_gain = s0_mean - zs_mean
        tta_grad_gain = fn_mean - s0_mean
        pure_gain = pf_mean - zs_mean

        pct_prior = (s0_prior_gain / tot_gain * 100) if abs(tot_gain) > 1e-6 else np.nan
        pct_grad = (tta_grad_gain / tot_gain * 100) if abs(tot_gain) > 1e-6 else np.nan

        results.append({
            "dataset": ds,
            "mode": mode,
            "final_step": fst,
            "ZS (beta=0.0)": f"{zs_mean:.4f} +/- {zs_std:.4f}",
            "Step0 (beta=0.25)": f"{s0_mean:.4f} +/- {s0_std:.4f}",
            "PureFinal (beta=0.0)": f"{pf_mean:.4f} +/- {pf_std:.4f}",
            "Final@fst (beta=0.25)": f"{fn_mean:.4f} +/- {fn_std:.4f}",
            "Step15 (beta=0.25)": f"{s15_mean:.4f} +/- {s15_std:.4f}",
            "Step20 (beta=0.25)": f"{s20_mean:.4f} +/- {s20_std:.4f}",
            "Tot Gain": f"{tot_gain:+.4f}",
            "Step0 Prior Gain": f"{s0_prior_gain:+.4f}",
            "Grad Gain": f"{tta_grad_gain:+.4f}",
            "Pure Gain": f"{pure_gain:+.4f}",
            "% Prior at S0": f"{pct_prior:.1f}%",
            "% Grad from TTA": f"{pct_grad:.1f}%",
        })

    res_df = pd.DataFrame(results)
    print(res_df.to_string(index=False))
    return res_df

def audit_per_seed_full_4loss():
    print("\n" + "=" * 100)
    print("2. PER-SEED BREAKDOWN FOR 00_Full_4Loss (SEEDS 42, 43, 44, 45, 46)")
    print("=" * 100)
    df = pd.read_csv(CSV_5S_RAW)
    f4 = df[df["variant"] == "00_Full_4Loss"]

    cols = ["seed", "dataset", "final_step", "zs_m1", "step0_m1", "pure_final_m1", "final_m1", "pure_gain_m1", "gain_m1"]
    sub_df = f4[cols].copy()
    sub_df["s0_prior_gain"] = sub_df["step0_m1"] - sub_df["zs_m1"]
    sub_df["tta_grad_gain"] = sub_df["final_m1"] - sub_df["step0_m1"]
    sub_df["pct_prior_at_s0"] = sub_df["s0_prior_gain"] / sub_df["gain_m1"] * 100

    for ds in sub_df["dataset"].unique():
        print(f"\n--- Dataset: {ds} ---")
        ds_rows = sub_df[sub_df["dataset"] == ds]
        print(ds_rows[["seed", "zs_m1", "step0_m1", "pure_final_m1", "final_m1", "pure_gain_m1", "s0_prior_gain", "tta_grad_gain", "gain_m1", "pct_prior_at_s0"]].to_string(index=False))

def audit_pure_degradation_cases():
    print("\n" + "=" * 100)
    print("3. CASES WHERE PURE VISUAL TTA (beta=0.0) DEGRADES (pure_gain_m1 < 0)")
    print("=" * 100)
    df = pd.read_csv(CSV_5S_RAW)
    neg = df[df["pure_gain_m1"] < 0]
    print(f"Total rows in stage2_tta_5seeds_raw.csv: {len(df)}")
    print(f"Rows where Pure Visual TTA DEGRADES (pure_gain_m1 < 0): {len(neg)} ({len(neg)/len(df)*100:.1f}%)")

    # Group by dataset and variant
    neg_grp = neg.groupby(["dataset", "variant"]).size().reset_index(name="neg_seed_count")
    print("\nNegative Pure Visual TTA Cases by Dataset & Variant:")
    print(neg_grp.to_string(index=False))

def audit_pipeline_a_all_steps():
    print("\n" + "=" * 100)
    print("4. PIPELINE A (SEED 42) AUDIT ACROSS ALL BENCHMARKS: STEP 0 vs STEP 15 vs STEP 20 vs STEP 25")
    print("=" * 100)
    df = pd.read_csv(CSV_PIPE_A)
    # Filter for standard rows: Univ_Constant_Beta_0.25 and PureTTA_beta=0
    # Also locked constant beta
    print("Columns available:", [c for c in df.columns if "srcc" in c or "plcc" in c][:10])

    cols_interest = [
        "dataset", "variant", "beta", "zs_srcc", "step00_srcc",
        "pure_step15_srcc", "pure_step20_srcc", "pure_step25_srcc",
        "tta_step15_srcc", "tta_step20_srcc", "tta_step25_srcc",
        "best_pure_step", "best_pure_srcc", "best_tta_step", "best_tta_srcc"
    ]
    sub = df[cols_interest].copy()
    print(sub.to_string(index=False))

if __name__ == "__main__":
    audit_5seeds_full_4loss()
    audit_per_seed_full_4loss()
    audit_pure_degradation_cases()
    audit_pipeline_a_all_steps()
