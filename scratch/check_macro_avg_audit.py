import os
import pandas as pd
import numpy as np

ABL_DIR = "/home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/ablation_5seed_loo_single"
df20 = pd.read_csv(os.path.join(ABL_DIR, "stage2_tta_5seeds_step20_uniform_summary.csv"))
df15 = pd.read_csv(os.path.join(ABL_DIR, "stage2_tta_5seeds_step15_uniform_summary.csv"))
raw = pd.read_csv(os.path.join(ABL_DIR, "stage2_tta_5seeds_raw.csv"))

for label, step_col, dsum in [("STEP 20", "step_20_m1", df20), ("STEP 15", "step_15_m1", df15)]:
    print(f"================ {label} MACRO SUMMARY ACROSS ALL 5 DATASETS ================")
    mos_ds = ["AGHI-QA (800)", "AGIQA-20K (1320)", "AGIQA-3K (800)", "Q-Eval-Sub (500)"]
    for v in dsum["variant"].unique():
        s_mos = dsum[(dsum["variant"] == v) & (dsum["dataset"].isin(mos_ds))]
        mean_4mos = s_mos["m1_mean"].mean()
        s_hpd = dsum[(dsum["variant"] == v) & (dsum["dataset"] == "HPDv2 (800) [Prompt-Coherent]")]["m1_mean"].iloc[0]
        # Convert HPD PairAcc% to [0,1] scale to compute 5-dataset unified mean
        mean_5all = (s_mos["m1_mean"].sum() + s_hpd / 100.0) / 5.0
        # Check how many datasets drop below Zero-Shot or below Step-0
        r_v = raw[raw["variant"] == v]
        below_zs = []
        below_s0 = []
        for ds in dsum["dataset"].unique():
            sub = r_v[r_v["dataset"] == ds]
            if sub[step_col].mean() < sub["zs_m1"].mean():
                below_zs.append(ds.split()[0])
            if sub[step_col].mean() < sub["step0_m1"].mean():
                below_s0.append(ds.split()[0])
        print(
            f"{v:<18} | 4-MOS Avg SRCC = {mean_4mos:.4f} | HPD = {s_hpd:.2f}% | "
            f"5-Set Avg = {mean_5all:.4f} | <ZS: {below_zs or 'NONE'} | <S0: {below_s0 or 'NONE'}"
        )
    print()
