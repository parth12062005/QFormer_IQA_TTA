import os
import pandas as pd
import numpy as np

ABL_DIR = "/home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/ablation_5seed_loo_single"
RAW_CSV = os.path.join(ABL_DIR, "stage2_tta_5seeds_raw.csv")
OUT_CSV = os.path.join(ABL_DIR, "stage2_tta_5seeds_step20_uniform_summary.csv")

DATASET_ORDER = [
    "AGHI-QA (800)",
    "AGIQA-20K (1320)",
    "AGIQA-3K (800)",
    "Q-Eval-Sub (500)",
    "HPDv2 (800) [Prompt-Coherent]",
]

VAR_ORDER = [
    "00_Full_4Loss",
    "01_LOO_NoDesc10",
    "02_LOO_NoITC",
    "03_LOO_NoPriorMSE",
    "04_LOO_NoCos128",
    "05_Only_Desc10",
    "06_Only_ITC",
    "07_Only_PriorMSE",
    "08_Only_Cos128",
]


def main():
    df = pd.read_csv(RAW_CSV)
    assert df["step_20_m1"].notna().all(), "Missing step_20_m1 values!"

    rows = []
    for ds in DATASET_ORDER:
        sub_ds = df[df["dataset"] == ds]
        mmode = sub_ds["metric_mode"].iloc[0]
        full_df = sub_ds[sub_ds["variant"] == "00_Full_4Loss"].sort_values("seed").reset_index(drop=True)

        for v in VAR_ORDER:
            sub = sub_ds[sub_ds["variant"] == v].sort_values("seed").reset_index(drop=True)
            assert len(sub) == 5, f"Expected 5 seeds for {ds} / {v}, got {len(sub)}"

            g1 = sub["step_20_m1"] - sub["zs_m1"]
            d1 = sub["step_20_m1"] - full_df["step_20_m1"]

            if mmode == "srcc_plcc":
                g2 = sub["step_20_m2"] - sub["zs_m2"]
                d2 = sub["step_20_m2"] - full_df["step_20_m2"]
                rows.append({
                    "dataset": ds,
                    "variant": v,
                    "weights": f"({sub['w_d10'].iloc[0]:.2f}, {sub['w_itc'].iloc[0]:.2f}, {sub['w_pri'].iloc[0]:.2f}, {sub['w_cos'].iloc[0]:.2f})",
                    "n_seeds": 5,
                    "eval_step": 20,
                    "zero_shot": f"{sub['zs_m1'].mean():.4f}±{sub['zs_m1'].std(ddof=0):.4f} / {sub['zs_m2'].mean():.4f}±{sub['zs_m2'].std(ddof=0):.4f}",
                    "step_0_blend": f"{sub['step0_m1'].mean():.4f}±{sub['step0_m1'].std(ddof=0):.4f} / {sub['step0_m2'].mean():.4f}±{sub['step0_m2'].std(ddof=0):.4f}",
                    "step_20_final_beta025": f"{sub['step_20_m1'].mean():.4f}±{sub['step_20_m1'].std(ddof=0):.4f} / {sub['step_20_m2'].mean():.4f}±{sub['step_20_m2'].std(ddof=0):.4f}",
                    "gain_vs_zs_at20": f"{g1.mean():+.4f}±{g1.std(ddof=0):.4f} / {g2.mean():+.4f}±{g2.std(ddof=0):.4f}",
                    "delta_vs_full_at20": f"{d1.mean():+.4f}±{d1.std(ddof=0):.4f} / {d2.mean():+.4f}±{d2.std(ddof=0):.4f}",
                    "m1_mean": float(sub["step_20_m1"].mean()),
                    "m1_std": float(sub["step_20_m1"].std(ddof=0)),
                    "m2_mean": float(sub["step_20_m2"].mean()),
                    "m2_std": float(sub["step_20_m2"].std(ddof=0)),
                })
            else:
                rows.append({
                    "dataset": ds,
                    "variant": v,
                    "weights": f"({sub['w_d10'].iloc[0]:.2f}, {sub['w_itc'].iloc[0]:.2f}, {sub['w_pri'].iloc[0]:.2f}, {sub['w_cos'].iloc[0]:.2f})",
                    "n_seeds": 5,
                    "eval_step": 20,
                    "zero_shot": f"{sub['zs_m1'].mean():.2f}±{sub['zs_m1'].std(ddof=0):.2f}%",
                    "step_0_blend": f"{sub['step0_m1'].mean():.2f}±{sub['step0_m1'].std(ddof=0):.2f}%",
                    "step_20_final_beta025": f"{sub['step_20_m1'].mean():.2f}±{sub['step_20_m1'].std(ddof=0):.2f}%",
                    "gain_vs_zs_at20": f"{g1.mean():+.2f}±{g1.std(ddof=0):.2f}%",
                    "delta_vs_full_at20": f"{d1.mean():+.2f}±{d1.std(ddof=0):.2f}%",
                    "m1_mean": float(sub["step_20_m1"].mean()),
                    "m1_std": float(sub["step_20_m1"].std(ddof=0)),
                    "m2_mean": np.nan,
                    "m2_std": np.nan,
                })

    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUT_CSV, index=False)
    print(f"Saved {len(out_df)} rows -> {OUT_CSV}\n")
    for ds in DATASET_ORDER:
        print(f"=== {ds} ===")
        s = out_df[out_df["dataset"] == ds]
        for _, r in s.iterrows():
            print(
                f"{r['variant']:<18} | {r['weights']:<24} | ZS={r['zero_shot']} | "
                f"S0={r['step_0_blend']} | Final@20={r['step_20_final_beta025']} | "
                f"Gain@20={r['gain_vs_zs_at20']} | dFull@20={r['delta_vs_full_at20']}"
            )
        print()


if __name__ == "__main__":
    main()
