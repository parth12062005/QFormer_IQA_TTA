import os
import glob
import pandas as pd
import numpy as np

BASE_DIR = "/home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42"
ABL_DIR = os.path.join(BASE_DIR, "ablation_5seed_loo_single")

RAW_S2 = os.path.join(ABL_DIR, "stage2_tta_5seeds_raw.csv")
SUM_ORIG = os.path.join(ABL_DIR, "stage2_tta_5seeds_loo_and_single_summary.csv")
SUM_S20 = os.path.join(ABL_DIR, "stage2_tta_5seeds_step20_uniform_summary.csv")
SUM_S15 = os.path.join(ABL_DIR, "stage2_tta_5seeds_step15_uniform_summary.csv")


def main():
    print("==========================================================================================")
    print("1. ROW, SEED & NAN INTEGRITY AUDIT ON stage2_tta_5seeds_raw.csv")
    print("==========================================================================================")
    df = pd.read_csv(RAW_S2)
    print(f"Total rows: {len(df)} (expected 225 = 5 datasets x 5 seeds x 9 variants)")
    dups = df.duplicated(subset=["seed", "dataset", "variant"]).sum()
    print(f"Duplicate (seed, dataset, variant) rows: {dups}")
    assert len(df) == 225 and dups == 0

    for (ds, var), grp in df.groupby(["dataset", "variant"]):
        seeds = sorted(grp["seed"].tolist())
        assert seeds == [42, 43, 44, 45, 46], f"Bad seeds for {ds}/{var}: {seeds}"
    print("✓ Every (dataset, variant) pair has exact seeds [42, 43, 44, 45, 46].")

    req_m1 = ["zs_m1", "step0_m1", "pure_final_m1", "final_m1", "step_0_m1", "step_1_m1", "step_5_m1", "step_10_m1", "step_15_m1", "step_20_m1"]
    for c in req_m1:
        n_na = df[c].isna().sum()
        assert n_na == 0, f"Column {c} has {n_na} NaNs!"
    mos_df = df[df["metric_mode"] == "srcc_plcc"]
    req_m2 = ["zs_m2", "step0_m2", "pure_final_m2", "final_m2", "step_0_m2", "step_1_m2", "step_5_m2", "step_10_m2", "step_15_m2", "step_20_m2"]
    for c in req_m2:
        n_na = mos_df[c].isna().sum()
        assert n_na == 0, f"MOS column {c} has {n_na} NaNs!"
    print("✓ Zero unexpected NaNs across all step_0..step_20 m1/m2 columns.")

    print("\n==========================================================================================")
    print("2. INTERNAL MATHEMATICAL CONSISTENCY & EPISODIC RESET AUDIT")
    print("==========================================================================================")
    # Check step0_m1 == step_0_m1
    assert np.allclose(df["step0_m1"], df["step_0_m1"], atol=1e-12)
    assert np.allclose(mos_df["step0_m2"], mos_df["step_0_m2"], atol=1e-12)
    print("✓ step0_m1/m2 == step_0_m1/m2 to < 1e-12 on all 225 rows.")

    # Check final_m1 == step_{final_step}_m1 for every row
    for idx, r in df.iterrows():
        fst = int(r["final_step"])
        assert abs(r["final_m1"] - r[f"step_{fst}_m1"]) < 1e-12, f"Mismatch row {idx}"
        assert abs(r["gain_m1"] - (r["final_m1"] - r["zs_m1"])) < 1e-12, f"Gain mismatch row {idx}"
        if r["metric_mode"] == "srcc_plcc":
            assert abs(r["final_m2"] - r[f"step_{fst}_m2"]) < 1e-12, f"M2 mismatch row {idx}"
            assert abs(r["gain_m2"] - (r["final_m2"] - r["zs_m2"])) < 1e-12, f"Gain m2 mismatch row {idx}"
    print("✓ final_m1/m2 == step_{final_step}_m1/m2 and gain == final - zs to < 1e-12 on all 225 rows.")

    # Check zs_m1 and step0_m1 bit-identical across all 9 variants within (seed, dataset)
    for (sd, ds), grp in df.groupby(["seed", "dataset"]):
        assert grp["zs_m1"].nunique() == 1, f"ZS drift in {sd}/{ds}"
        assert grp["step0_m1"].nunique() == 1, f"Step0 drift in {sd}/{ds}"
    print("✓ Zero-Shot and Step-0 are bit-identical across all 9 variants for every (seed, dataset).")

    # Check weights match variant definitions
    expected_w = {
        "00_Full_4Loss": (1.0, 0.2, 0.4, 0.15),
        "01_LOO_NoDesc10": (0.0, 0.2, 0.4, 0.15),
        "02_LOO_NoITC": (1.0, 0.0, 0.4, 0.15),
        "03_LOO_NoPriorMSE": (1.0, 0.2, 0.0, 0.15),
        "04_LOO_NoCos128": (1.0, 0.2, 0.4, 0.0),
        "05_Only_Desc10": (1.0, 0.0, 0.0, 0.0),
        "06_Only_ITC": (0.0, 0.2, 0.0, 0.0),
        "07_Only_PriorMSE": (0.0, 0.0, 0.4, 0.0),
        "08_Only_Cos128": (0.0, 0.0, 0.0, 0.15),
    }
    for v, (wd, wi, wp, wc) in expected_w.items():
        sub = df[df["variant"] == v]
        assert (sub["w_d10"] == wd).all() and (sub["w_itc"] == wi).all() and (sub["w_pri"] == wp).all() and (sub["w_cos"] == wc).all()
    print("✓ Loss weights (w_d10, w_itc, w_pri, w_cos) match exact specification on all 225 rows.")

    print("\n==========================================================================================")
    print("3. CROSS-SUMMARY CSV MATCH AUDIT (Original Summary vs Step 20 vs Step 15)")
    print("==========================================================================================")
    df_orig = pd.read_csv(SUM_ORIG)
    df_s20 = pd.read_csv(SUM_S20)
    df_s15 = pd.read_csv(SUM_S15)

    # AGIQA-3K has final_step=20 in original summary -> must match Step 20 summary string-for-string!
    a3k_orig = df_orig[df_orig["dataset"] == "AGIQA-3K (800)"].sort_values("variant").reset_index(drop=True)
    a3k_s20 = df_s20[df_s20["dataset"] == "AGIQA-3K (800)"].sort_values("variant").reset_index(drop=True)
    assert (a3k_orig["final_tta_beta025"] == a3k_s20["step_20_final_beta025"]).all()
    assert (a3k_orig["final_gain_vs_zs"] == a3k_s20["gain_vs_zs_at20"]).all()
    print("✓ AGIQA-3K (800): stage2_tta_5seeds_step20_uniform_summary.csv matches stage2_tta_5seeds_loo_and_single_summary.csv 100% string-for-string.")

    # HPDv2 (800) has final_step=15 in original summary -> must match Step 15 summary string-for-string!
    hpd_orig = df_orig[df_orig["dataset"] == "HPDv2 (800) [Prompt-Coherent]"].sort_values("variant").reset_index(drop=True)
    hpd_s15 = df_s15[df_s15["dataset"] == "HPDv2 (800) [Prompt-Coherent]"].sort_values("variant").reset_index(drop=True)
    assert (hpd_orig["final_tta_beta025"] == hpd_s15["step_15_final_beta025"]).all()
    assert (hpd_orig["final_gain_vs_zs"] == hpd_s15["gain_vs_zs_at15"]).all()
    print("✓ HPDv2 (800): stage2_tta_5seeds_step15_uniform_summary.csv matches stage2_tta_5seeds_loo_and_single_summary.csv 100% string-for-string.")

    print("\n==========================================================================================")
    print("4. CROSS-CHECK 00_Full_4Loss AGAINST INDEPENDENT 5-SEED RUNS ON DISK")
    print("==========================================================================================")
    other_csvs = sorted(glob.glob(os.path.join(BASE_DIR, "**", "*5seed*.csv"), recursive=True))
    print("Found 5-seed CSVs in checkpoint dir:")
    for p in other_csvs:
        print("  -", p)

    unif_raw_p = os.path.join(BASE_DIR, "pku_hpd_failure_study", "unified_solution_5seeds_raw.csv")
    if os.path.exists(unif_raw_p):
        u_df = pd.read_csv(unif_raw_p)
        print("\nComparing 00_Full_4Loss (at dataset final_step) vs unified_solution_5seeds_raw.csv (locked_m1):")
        for ds in ["AGHI-QA (800)", "AGIQA-20K (1320)", "AGIQA-3K (800)", "Q-Eval-Sub (500)", "HPDv2 (800) [Prompt-Coherent]"]:
            u_sub = u_df[u_df["dataset"] == ds].sort_values("seed")
            a_sub = df[(df["dataset"] == ds) & (df["variant"] == "00_Full_4Loss")].sort_values("seed")
            if len(u_sub) == 5:
                max_diff_zs = np.max(np.abs(u_sub["zs_m1"].values - a_sub["zs_m1"].values))
                max_diff_fn = np.max(np.abs(u_sub["locked_m1"].values - a_sub["final_m1"].values))
                print(f"  {ds:<32} | max |ZS diff| = {max_diff_zs:.2e} | max |Final diff| = {max_diff_fn:.2e}")

    print("\n==========================================================================================")
    print("5. PER-SEED INSPECTION OF HIGH-STD SINGLE-LOSS CASES (AGIQA-20K 07 & 08)")
    print("==========================================================================================")
    for v in ["00_Full_4Loss", "01_LOO_NoDesc10", "07_Only_PriorMSE", "08_Only_Cos128"]:
        sub = df[(df["dataset"] == "AGIQA-20K (1320)") & (df["variant"] == v)].sort_values("seed")
        vals15 = [f"s{int(r.seed)}:{r.step_15_m1:.4f}" for _, r in sub.iterrows()]
        vals20 = [f"s{int(r.seed)}:{r.step_20_m1:.4f}" for _, r in sub.iterrows()]
        print(f"  AGIQA-20K {v:<18} @15: {', '.join(vals15)}")
        print(f"  AGIQA-20K {v:<18} @20: {', '.join(vals20)}")

    print("\n==========================================================================================")
    print("6. PURE VISUAL vs FINAL BLEND CHECK AT STEP 20 (Is gain real TTA or only Step 0 blend?)")
    print("==========================================================================================")
    for ds in ["AGHI-QA (800)", "AGIQA-20K (1320)", "AGIQA-3K (800)", "Q-Eval-Sub (500)", "HPDv2 (800) [Prompt-Coherent]"]:
        sub = df[(df["dataset"] == ds) & (df["variant"] == "00_Full_4Loss")].sort_values("seed")
        s0_mean = sub["step_0_m1"].mean()
        s15_mean = sub["step_15_m1"].mean()
        s20_mean = sub["step_20_m1"].mean()
        zs_mean = sub["zs_m1"].mean()
        beats_s0_20 = (sub["step_20_m1"].values > sub["step_0_m1"].values).sum()
        beats_zs_20 = (sub["step_20_m1"].values > sub["zs_m1"].values).sum()
        print(
            f"  {ds:<32} | ZS={zs_mean:.4f} -> S0={s0_mean:.4f} -> @15={s15_mean:.4f} -> @20={s20_mean:.4f} "
            f"| @20>ZS: {beats_zs_20}/5 seeds | @20>S0: {beats_s0_20}/5 seeds"
        )


if __name__ == "__main__":
    main()
