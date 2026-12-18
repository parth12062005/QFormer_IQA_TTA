#!/usr/bin/env python3
"""
Constant `beta in [0.00, 1.00]` Ablation Sweep on the Finalized System (`Pipeline A`):
  - Stage 0 Q-Former: `qformer_l10only_meanpool_seq.pth` (`L10OnlyMeanPoolQFormer`)
  - Stage 1 CleanMetaNet: `metanet_clean_pureret_with_ycos_384d.pth` (`feat_384` only, 100% Pure Retrieval + `0.08 * y_cos`)
  - Stage 2 TTA: 25-Step 4-Loss `Query_Only` Episodic TTA (Keeping `0.15 * L_Cos128-TTA`)
  - Evaluated ONLY on the 4 Balanced 800 OOD Splits:
      1. `AGHI-QA (800)`
      2. `AGIQA-20K (800)`
      3. `Q-Eval (800)`
      4. `HPDv2 (800)` (`1,691` Preference Pairs, including per-step PairAcc / HardAcc / MedAcc / EasyAcc / PromptSRCC)
  - Sweeps `beta in [0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00]`
    across all steps `s in {0, 1, 5, 10, 15, 20, 25}`.
Saves:
  `/home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/pipeline_a_beta_0_to_1_ablation_results.csv`
"""

import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import sys
import time
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/scratch")
from train_qformer_best_of_all_v2 import (
    compute_srcc_plcc,
    EMBEDDINGS_PT,
    CROSS_EMBEDDINGS_PT,
    OUT_DIR,
)
from train_eval_metanet_full3k_ae50_softmax import (
    GALLERY_CACHE_PT,
    EVALMI_METAGATE_BUNDLE_PT,
    HPD_FEATURES_CACHE_PT,
    SEED,
    set_seed,
)
from eval_balanced_800_all_datasets import (
    QEVAL_FULL_CACHE_PT,
    TARGET_N,
    subsample_cached_data_dict,
    prepare_hpd_800_split,
)
from eval_hpd_benchmark import HPD_CSV, evaluate_pairs
from ablation_clean_384d_unshared_metanet import CleanMetaNet
from run_pipeline_a_sequential_l10only_meanpool import (
    L10OnlyMeanPoolQFormer,
    pretokenize_split_batches,
    EVAL_STEPS,
)
from run_clean_constant_beta_pureret_no_ycos_384d_tta import extract_stage1_features_pureret
from run_clean_constant_beta_pureret_with_ycos_384d_tta import run_strict_4loss_episodic_tta_with_ycos

BETA_GRID = [0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00]
ALL_STEPS = (0,) + tuple(EVAL_STEPS)


def eval_hpd_vec(df_pairs_hpd800, hpd_800, scores_np):
    df_hpd = hpd_800["df"]
    score_map = {
        (str(r["image_name"]), str(r["prompt"])): float(sc)
        for (_, r), sc in zip(df_hpd.iterrows(), scores_np)
    }
    return evaluate_pairs(df_pairs_hpd800, score_map)


def main():
    t0 = time.time()
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}", flush=True)

    emb_evalmi = torch.load(EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    emb_cross = torch.load(CROSS_EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    merged_emb = {**emb_evalmi, **emb_cross}
    galleries = torch.load(GALLERY_CACHE_PT, map_location="cpu", weights_only=False)

    bundle = torch.load(EVALMI_METAGATE_BUNDLE_PT, map_location="cpu", weights_only=False)
    aghi_800 = bundle["aghi_data"]
    a20k_1320 = bundle["a20k_data"]

    rng_a20k = np.random.RandomState(SEED)
    a20k_idx800 = np.sort(rng_a20k.choice(len(a20k_1320["df"]), size=TARGET_N, replace=False))
    a20k_800 = subsample_cached_data_dict(a20k_1320, a20k_idx800, batch_size=64)

    qeval_full = torch.load(QEVAL_FULL_CACHE_PT, map_location="cpu", weights_only=False)
    rng_qeval = np.random.RandomState(SEED)
    qeval_idx800 = np.sort(rng_qeval.choice(len(qeval_full["df"]), size=TARGET_N, replace=False))
    qeval_800 = subsample_cached_data_dict(qeval_full, qeval_idx800, batch_size=64)

    hpd_full = torch.load(HPD_FEATURES_CACHE_PT, map_location="cpu", weights_only=False)
    df_pairs_full = pd.read_csv(HPD_CSV)
    df_pairs_full.columns = df_pairs_full.columns.str.strip()
    hpd_800, df_pairs_hpd800 = prepare_hpd_800_split(hpd_full, df_pairs_full, seed=SEED)

    # Load Locked Stage-0 Q-Former & Finalized Stage-1 CleanMetaNet (`metanet_clean_pureret_with_ycos_384d.pth`)
    qf_seq_ckpt = os.path.join(OUT_DIR, "qformer_l10only_meanpool_seq.pth")
    model = L10OnlyMeanPoolQFormer(device=device, tap_deep=10).to(device)
    model.load_state_dict(torch.load(qf_seq_ckpt, map_location=device, weights_only=False))
    model.eval()

    meta_ckpt = os.path.join(OUT_DIR, "metanet_clean_pureret_with_ycos_384d.pth")
    meta_net = CleanMetaNet(use_shared=False, use_cos_in_gate=False, hidden_dim=128, dropout=0.15, temp=0.65).to(device)
    meta_net.load_state_dict(torch.load(meta_ckpt, map_location=device, weights_only=False))
    meta_net.eval()

    eval_splits = [
        ("AGHI-QA (800)", aghi_800),
        ("AGIQA-20K (800)", a20k_800),
        ("Q-Eval (800)", qeval_800),
        ("HPDv2 (800)", hpd_800),
    ]

    rows = []
    for ds_name, d_sp in eval_splits:
        print(f"\n==================== Running 25-Step 4-Loss TTA on {ds_name} ====================", flush=True)
        tok_sp = pretokenize_split_batches(model, d_sp)
        extract_stage1_features_pureret(
            model, d_sp, tok_sp, merged_emb, galleries, device, mask_self=False
        )
        pure_dict, y_mg4_np, y_pri_np, _ = run_strict_4loss_episodic_tta_with_ycos(
            model, meta_net, d_sp, tok_sp, device, lr=1e-3
        )
        gt_np = d_sp["gt"].numpy()
        pred_zs_np = d_sp["pred_zs"].numpy()
        zs_srcc, zs_plcc = compute_srcc_plcc(pred_zs_np, gt_np)
        mg4_srcc, mg4_plcc = compute_srcc_plcc(y_mg4_np, gt_np)
        pri_srcc, pri_plcc = compute_srcc_plcc(y_pri_np, gt_np)

        is_hpd = (ds_name == "HPDv2 (800)")
        if is_hpd:
            zs_hpd = eval_hpd_vec(df_pairs_hpd800, hpd_800, pred_zs_np)
            print(
                f"  Zero-Shot: SRCC={zs_srcc:.4f} / PLCC={zs_plcc:.4f} | "
                f"PairAcc={zs_hpd['pair_acc']:.2f}% (Hard={zs_hpd['hard_acc']:.2f}%, Med={zs_hpd['med_acc']:.2f}%, PromptSRCC={zs_hpd['prompt_srcc']:.4f})",
                flush=True,
            )
        else:
            print(f"  Zero-Shot: SRCC={zs_srcc:.4f} / PLCC={zs_plcc:.4f} | MG4={mg4_srcc:.4f}/{mg4_plcc:.4f} | Prior={pri_srcc:.4f}/{pri_plcc:.4f}", flush=True)

        for b_val in BETA_GRID:
            row = {
                "dataset": ds_name,
                "beta": round(float(b_val), 2),
                "zs_srcc": round(zs_srcc, 4),
                "zs_plcc": round(zs_plcc, 4),
                "mg4_srcc": round(mg4_srcc, 4),
                "mg4_plcc": round(mg4_plcc, 4),
                "prior_srcc": round(pri_srcc, 4),
                "prior_plcc": round(pri_plcc, 4),
            }
            best_s, best_p, best_st = -1e9, -1e9, 0
            best_pair_acc, best_hard_acc, best_pair_st = -1e9, -1e9, 0

            for st in ALL_STEPS:
                p_pure = pred_zs_np if st == 0 else pure_dict[st]
                p_tta = (1.0 - float(b_val)) * p_pure + float(b_val) * y_pri_np
                s_tta, l_tta = compute_srcc_plcc(p_tta, gt_np)
                row[f"step{st:02d}_srcc"] = round(s_tta, 4)
                row[f"step{st:02d}_plcc"] = round(l_tta, 4)
                if s_tta > best_s:
                    best_s, best_p, best_st = s_tta, l_tta, st

                if is_hpd:
                    hm = eval_hpd_vec(df_pairs_hpd800, hpd_800, p_tta)
                    row[f"step{st:02d}_pair_acc"] = round(hm["pair_acc"], 2)
                    row[f"step{st:02d}_hard_acc"] = round(hm["hard_acc"], 2)
                    row[f"step{st:02d}_med_acc"] = round(hm["med_acc"], 2)
                    row[f"step{st:02d}_prompt_srcc"] = round(hm["prompt_srcc"], 4)
                    if hm["pair_acc"] > best_pair_acc:
                        best_pair_acc = hm["pair_acc"]
                        best_hard_acc = hm["hard_acc"]
                        best_pair_st = st

            row["best_step"] = int(best_st)
            row["best_srcc"] = round(best_s, 4)
            row["best_plcc"] = round(best_p, 4)
            row["delta_srcc_vs_zs"] = round(best_s - zs_srcc, 4)
            row["delta_s25_srcc_vs_zs"] = round(row["step25_srcc"] - zs_srcc, 4)

            if is_hpd:
                row["best_pair_step"] = int(best_pair_st)
                row["best_pair_acc"] = round(best_pair_acc, 2)
                row["best_hard_acc"] = round(best_hard_acc, 2)
                print(
                    f"  beta={b_val:0.2f} | S00={row['step00_srcc']:.4f} ({row['step00_pair_acc']:.2f}%) | "
                    f"S05={row['step05_srcc']:.4f} ({row['step05_pair_acc']:.2f}%) | "
                    f"S10={row['step10_srcc']:.4f} ({row['step10_pair_acc']:.2f}%) | "
                    f"S15={row['step15_srcc']:.4f} ({row['step15_pair_acc']:.2f}%) | "
                    f"S20={row['step20_srcc']:.4f} ({row['step20_pair_acc']:.2f}%) | "
                    f"S25={row['step25_srcc']:.4f} ({row['step25_pair_acc']:.2f}%) | "
                    f"BestPair={row['best_pair_acc']:.2f}%(Hard={row['best_hard_acc']:.2f}%@S{int(row['best_pair_step']):02d})",
                    flush=True,
                )
            else:
                print(
                    f"  beta={b_val:0.2f} | S00={row['step00_srcc']:.4f}/{row['step00_plcc']:.4f} | "
                    f"S05={row['step05_srcc']:.4f} | S10={row['step10_srcc']:.4f} | "
                    f"S15={row['step15_srcc']:.4f} | S20={row['step20_srcc']:.4f} | "
                    f"S25={row['step25_srcc']:.4f}/{row['step25_plcc']:.4f} (dS25={row['delta_s25_srcc_vs_zs']:+.4f}) | "
                    f"Peak={row['best_srcc']:.4f}/{row['best_plcc']:.4f}(@S{int(row['best_step']):02d}, dPeak={row['delta_srcc_vs_zs']:+.4f})",
                    flush=True,
                )
            rows.append(row)

    out_csv = os.path.join(OUT_DIR, "pipeline_a_beta_0_to_1_ablation_results.csv")
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"\n✓ Saved Constant Beta in [0, 1] ablation across 4 OOD 800 splits to {out_csv} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
