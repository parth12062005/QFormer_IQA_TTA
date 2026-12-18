#!/usr/bin/env python3
"""
Per-Step HPDv2 (800) (`1,691` Preference Pairs) Pairwise Evaluation for:
  - `ZeroShot` (`step = 0`, `pred_zs_np`)
  - `FinalTTA_beta0.25` (`step = 0, 1, 5, 10, 15, 20, 25`, `06_RetrainedMetaNet_PureRet_With08YCos`)
  - `PureTTA_beta0.00` (`step = 0, 1, 5, 10, 15, 20, 25`, `04_RetrainedMetaNet_PureRet_With08YCos`)
  - `FinalTTA_beta0.15` (`step = 0, 1, 5, 10, 15, 20, 25`, `05_RetrainedMetaNet_PureRet_With08YCos`)
  - `LockedMetaNet_FinalTTA_beta0.25` (`step = 0, 1, 5, 10, 15, 20, 25`, `03_LockedMetaNet_PureRet_With08YCos`)
  - `LockedMetaNet_FinalTTA_beta0.15` (`step = 0, 1, 5, 10, 15, 20, 25`, `02_LockedMetaNet_PureRet_With08YCos`)
Saves:
  `/home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/hpd800_pairwise_per_step_constant_beta025.csv`
"""

import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import sys
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/scratch")
from train_qformer_best_of_all_v2 import (
    EMBEDDINGS_PT,
    CROSS_EMBEDDINGS_PT,
    OUT_DIR,
)
from train_eval_metanet_full3k_ae50_softmax import (
    GALLERY_CACHE_PT,
    HPD_FEATURES_CACHE_PT,
    SEED,
    set_seed,
)
from eval_balanced_800_all_datasets import prepare_hpd_800_split
from eval_hpd_benchmark import HPD_CSV, evaluate_pairs
from ablation_clean_384d_unshared_metanet import CleanMetaNet
from run_pipeline_a_sequential_l10only_meanpool import (
    L10OnlyMeanPoolQFormer,
    pretokenize_split_batches,
    EVAL_STEPS,
)
from run_clean_constant_beta_pureret_no_ycos_384d_tta import extract_stage1_features_pureret
from run_clean_constant_beta_pureret_with_ycos_384d_tta import run_strict_4loss_episodic_tta_with_ycos


def eval_score_vec(df_pairs_hpd800, hpd_800, scores_np):
    df_hpd = hpd_800["df"]
    score_map = {
        (str(r["image_name"]), str(r["prompt"])): float(sc)
        for (_, r), sc in zip(df_hpd.iterrows(), scores_np)
    }
    return evaluate_pairs(df_pairs_hpd800, score_map)


def main():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    emb_evalmi = torch.load(EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    emb_cross = torch.load(CROSS_EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    merged_emb = {**emb_evalmi, **emb_cross}
    galleries = torch.load(GALLERY_CACHE_PT, map_location="cpu", weights_only=False)

    hpd_full = torch.load(HPD_FEATURES_CACHE_PT, map_location="cpu", weights_only=False)
    df_pairs_full = pd.read_csv(HPD_CSV)
    df_pairs_full.columns = df_pairs_full.columns.str.strip()
    hpd_800, df_pairs_hpd800 = prepare_hpd_800_split(hpd_full, df_pairs_full, seed=SEED)

    # Load Stage 0 Q-Former
    qf_seq_ckpt = os.path.join(OUT_DIR, "qformer_l10only_meanpool_seq.pth")
    model = L10OnlyMeanPoolQFormer(device=device, tap_deep=10).to(device)
    model.load_state_dict(torch.load(qf_seq_ckpt, map_location=device, weights_only=False))
    model.eval()

    tok_hpd = pretokenize_split_batches(model, hpd_800)
    extract_stage1_features_pureret(
        model, hpd_800, tok_hpd, merged_emb, galleries, device, mask_self=False
    )

    # Load Retrained CleanMetaNet (`metanet_clean_pureret_with_ycos_384d.pth`) and Locked CleanMetaNet (`metanet_l10only_meanpool_seq.pth`)
    meta_retrained = CleanMetaNet(use_shared=False, use_cos_in_gate=False, hidden_dim=128, dropout=0.15, temp=0.65).to(device)
    meta_retrained.load_state_dict(torch.load(os.path.join(OUT_DIR, "metanet_clean_pureret_with_ycos_384d.pth"), map_location=device, weights_only=False))
    meta_retrained.eval()

    meta_locked = CleanMetaNet(use_shared=False, use_cos_in_gate=False, hidden_dim=128, dropout=0.15, temp=0.65).to(device)
    meta_locked.load_state_dict(torch.load(os.path.join(OUT_DIR, "metanet_l10only_meanpool_seq.pth"), map_location=device, weights_only=False))
    meta_locked.eval()

    pred_zs_np = hpd_800["pred_zs"].numpy()
    pure_retr, y_mg4_retr, y_pri_retr, _ = run_strict_4loss_episodic_tta_with_ycos(
        model, meta_retrained, hpd_800, tok_hpd, device, lr=1e-3
    )
    pure_lock, y_mg4_lock, y_pri_lock, _ = run_strict_4loss_episodic_tta_with_ycos(
        model, meta_locked, hpd_800, tok_hpd, device, lr=1e-3
    )

    rows = []

    def add_row(readout_name, step_val, scores_np):
        m = eval_score_vec(df_pairs_hpd800, hpd_800, scores_np)
        row = {
            "readout": readout_name,
            "step": int(step_val),
            "overall_pair_acc": round(m["pair_acc"], 4),
            "hard_pair_acc": round(m["hard_acc"], 4),
            "med_pair_acc": round(m["med_acc"], 4),
            "easy_pair_acc": round(m["easy_acc"], 4),
            "mean_prompt_srcc": round(m["prompt_srcc"], 4),
            "global_srcc": round(m["global_srcc"], 4),
            "global_plcc": round(m["global_plcc"], 4),
        }
        rows.append(row)
        print(
            f"  {readout_name:<32} | step={step_val:02d} | Overall={row['overall_pair_acc']:.2f}% | "
            f"Hard={row['hard_pair_acc']:.2f}% | Med={row['med_pair_acc']:.2f}% | Easy={row['easy_pair_acc']:.2f}% | "
            f"PromptSRCC={row['mean_prompt_srcc']:.4f} | Global={row['global_srcc']:.4f}/{row['global_plcc']:.4f}",
            flush=True,
        )

    # 1. ZeroShot (y_MM at step 0, no prior mixing)
    add_row("ZeroShot", 0, pred_zs_np)

    # 2. FinalTTA_beta0.25 (Variant 06: Retrained CleanMetaNet, beta = 0.25)
    for st in (0,) + tuple(EVAL_STEPS):
        p_pure = pred_zs_np if st == 0 else pure_retr[st]
        p_tta = (1.0 - 0.25) * p_pure + 0.25 * y_pri_retr
        add_row("FinalTTA_beta0.25", st, p_tta)

    # 3. PureTTA_beta0.00 (Variant 04: Retrained CleanMetaNet, beta = 0.00)
    for st in (0,) + tuple(EVAL_STEPS):
        p_pure = pred_zs_np if st == 0 else pure_retr[st]
        add_row("PureTTA_beta0.00", st, p_pure)

    # 4. FinalTTA_beta0.15 (Variant 05: Retrained CleanMetaNet, beta = 0.15)
    for st in (0,) + tuple(EVAL_STEPS):
        p_pure = pred_zs_np if st == 0 else pure_retr[st]
        p_tta = (1.0 - 0.15) * p_pure + 0.15 * y_pri_retr
        add_row("FinalTTA_beta0.15", st, p_tta)

    # 5. LockedMetaNet_FinalTTA_beta0.25 (Variant 03: Locked MetaNet, beta = 0.25)
    for st in (0,) + tuple(EVAL_STEPS):
        p_pure = pred_zs_np if st == 0 else pure_lock[st]
        p_tta = (1.0 - 0.25) * p_pure + 0.25 * y_pri_lock
        add_row("LockedMetaNet_FinalTTA_beta0.25", st, p_tta)

    # 6. LockedMetaNet_FinalTTA_beta0.15 (Variant 02: Locked MetaNet, beta = 0.15)
    for st in (0,) + tuple(EVAL_STEPS):
        p_pure = pred_zs_np if st == 0 else pure_lock[st]
        p_tta = (1.0 - 0.15) * p_pure + 0.15 * y_pri_lock
        add_row("LockedMetaNet_FinalTTA_beta0.15", st, p_tta)

    out_csv = os.path.join(OUT_DIR, "hpd800_pairwise_per_step_constant_beta025.csv")
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"\n✓ Saved HPDv2 per-step pairwise metrics to {out_csv}", flush=True)


if __name__ == "__main__":
    main()
