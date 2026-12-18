import os
import pandas as pd
import numpy as np

ABL_DIR = "/home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/ablation_5seed_loo_single"
RAW_S2 = os.path.join(ABL_DIR, "stage2_tta_5seeds_raw.csv")
FULL_5S = "/home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/full_test_5seed/all_5seeds_full_test_raw.csv"

df = pd.read_csv(RAW_S2)
df_f5 = pd.read_csv(FULL_5S)

print("==========================================================================================")
print("A. EXACT DIFF: stage2_tta_5seeds_raw.csv (00_Full_4Loss) vs full_test_5seed/all_5seeds_full_test_raw.csv")
print("==========================================================================================")
pairs = [
    ("AGHI-QA (800)", "AGHI-QA (Full = 800)"),
    ("AGIQA-20K (1320)", "AGIQA-20K (Full = 1320)"),
    ("AGIQA-3K (800)", "AGIQA-3K (Full = 800)"),
]
for ds_abl, ds_f5 in pairs:
    a = df[(df["dataset"] == ds_abl) & (df["variant"] == "00_Full_4Loss")].sort_values("seed")
    b = df_f5[df_f5["dataset"] == ds_f5].sort_values("seed")
    print(
        f"{ds_abl:<20} | "
        f"ZS: {a['zs_m1'].mean():.4f} vs {b['zs_m1'].mean():.4f} (diff={abs(a['zs_m1'].mean()-b['zs_m1'].mean()):.6f}) | "
        f"@15: {a['step_15_m1'].mean():.4f} vs {b['step_15_m1'].mean():.4f} (diff={abs(a['step_15_m1'].mean()-b['step_15_m1'].mean()):.6f}) | "
        f"@20: {a['step_20_m1'].mean():.4f} vs {b['step_20_m1'].mean():.4f} (diff={abs(a['step_20_m1'].mean()-b['step_20_m1'].mean()):.6f})"
    )

print("\n==========================================================================================")
print("B. PURE VISUAL (beta=0) vs FINAL BLEND (beta=0.25) ACROSS ALL 9 VARIANTS (at dataset final_step)")
print("==========================================================================================")
for ds in ["AGHI-QA (800)", "AGIQA-20K (1320)", "AGIQA-3K (800)", "Q-Eval-Sub (500)", "HPDv2 (800) [Prompt-Coherent]"]:
    sub_ds = df[df["dataset"] == ds]
    fst = int(sub_ds["final_step"].iloc[0])
    zs = sub_ds[sub_ds["variant"] == "00_Full_4Loss"]["zs_m1"].mean()
    s0 = sub_ds[sub_ds["variant"] == "00_Full_4Loss"]["step0_m1"].mean()
    print(f"\n--- {ds} (final_step=@{fst}) | ZS={zs:.4f} | Step0(beta=0.25)={s0:.4f} ---")
    for v in sorted(sub_ds["variant"].unique()):
        s = sub_ds[sub_ds["variant"] == v]
        pf = s["pure_final_m1"].mean()
        pfg = s["pure_gain_m1"].mean()
        fn = s["final_m1"].mean()
        fng = s["gain_m1"].mean()
        s20 = s["step_20_m1"].mean()
        s15 = s["step_15_m1"].mean()
        print(
            f"  {v:<18} | Pure@{fst}={pf:.4f} ({pfg:+.4f} vs ZS) | "
            f"Final@15={s15:.4f} | Final@20={s20:.4f} | Final@{fst}={fn:.4f} ({fng:+.4f} vs ZS)"
        )
