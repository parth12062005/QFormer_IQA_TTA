#!/usr/bin/env python3
"""
Evaluates the Locked `Pipeline A` (`L10OnlyMeanPoolQFormer` + Clean `384D` Unshared `MetaNet` +
25-Step `Query_Only` Episodic TTA with `y_inloop = y_prior = 0.50 * S_holistic + 0.50 * y_MG4` and
Simple Constant Linear Mixing `beta = 0.25`) on:
  1. `Q-Eval (800)` — Balanced 800-sample Q-Eval split (matching EvalMI-Val 800, AGHI-QA 800, AGIQA-20K 800)
  2. `Q-Eval-Full (8566)` — Full 8,566-sample Q-Eval test split on disk
and updates `pipeline_a_sequential_l10only_results.csv`.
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
    EMBEDDINGS_PT,
    CROSS_EMBEDDINGS_PT,
    CKPT_PATH,
    OUT_DIR,
)
from train_eval_metanet_full3k_ae50_softmax import (
    GALLERY_CACHE_PT,
    SEED,
    set_seed,
)
from eval_balanced_800_all_datasets import (
    QEVAL_FULL_CACHE_PT,
    TARGET_N,
    subsample_cached_data_dict,
)
from ablation_clean_384d_unshared_metanet import CleanMetaNet
from run_pipeline_a_sequential_l10only_meanpool import (
    L10OnlyMeanPoolQFormer,
    pretokenize_split_batches,
    refresh_split_features_with_model,
    run_locked_4loss_stage2_tta_l10only,
    EVAL_STEPS,
)


def main():
    t0 = time.time()
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    emb_dict = torch.load(EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    cross_emb_dict = torch.load(CROSS_EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    merged_emb = {}
    merged_emb.update(emb_dict)
    merged_emb.update(cross_emb_dict)

    galleries = torch.load(GALLERY_CACHE_PT, map_location=device, weights_only=False)

    # 1. Load Locked Pipeline A Checkpoints
    qf_seq_ckpt = os.path.join(OUT_DIR, "qformer_l10only_meanpool_seq.pth")
    meta_seq_ckpt = os.path.join(OUT_DIR, "metanet_l10only_meanpool_seq.pth")

    print(f"\n[Step 1] Loading Locked Pipeline A Checkpoints:")
    print(f"  -> Q-Former: {qf_seq_ckpt}")
    print(f"  -> MetaNet : {meta_seq_ckpt}")

    model = L10OnlyMeanPoolQFormer(device=device, tap_deep=10).to(device)
    model.load_state_dict(torch.load(qf_seq_ckpt, map_location=device, weights_only=False))
    model.eval()

    meta_net = CleanMetaNet(hidden_dim=128, dropout=0.15, temp=0.65, use_shared=False, use_cos_in_gate=False).to(device)
    meta_net.load_state_dict(torch.load(meta_seq_ckpt, map_location=device, weights_only=False))
    meta_net.eval()

    # 2. Load Full Q-Eval (8,566) Cache & Prepare Balanced Q-Eval (800) Split
    print(f"\n[Step 2] Loading Full Q-Eval Cache from {QEVAL_FULL_CACHE_PT} ...")
    qeval_full = torch.load(QEVAL_FULL_CACHE_PT, map_location="cpu", weights_only=False)
    print(f"  -> Loaded Q-Eval-Full: N = {len(qeval_full['df'])} samples ({len(qeval_full['cached_batches'])} batches)")

    rng_qeval = np.random.RandomState(SEED)
    qeval_idx800 = np.sort(rng_qeval.choice(len(qeval_full["df"]), size=TARGET_N, replace=False))
    qeval_800 = subsample_cached_data_dict(qeval_full, qeval_idx800, batch_size=64)
    print(f"  -> Prepared Q-Eval (800): N = {len(qeval_800['df'])} samples ({len(qeval_800['cached_batches'])} batches)")

    qeval_splits = [
        ("Q-Eval (800)", qeval_800, 0.25, False),
        ("Q-Eval-Full (8566)", qeval_full, 0.25, False),
    ]

    # 3. Pretokenize & Refresh Stage 1 Features on Q-Eval (800) and Q-Eval-Full (8566)
    tok_by_name = {}
    for sp_name, d_sp, _, m_self in qeval_splits:
        print(f"\n[Step 3] Pretokenizing & Refreshing Stage 1 Features for {sp_name} ...")
        t_s = time.time()
        tok_by_name[sp_name] = pretokenize_split_batches(model, d_sp)
        refresh_split_features_with_model(
            model, d_sp, tok_by_name[sp_name], merged_emb, galleries, device, mask_self=m_self
        )
        print(f"  -> Refreshed {sp_name} in {time.time() - t_s:.1f}s")

    # 4. Run Locked 4-Loss Stage 2 TTA across 25 Steps
    print("\n=======================================================================================")
    print("=== PIPELINE A (STAGE 2): LOCKED 4-LOSS TTA ON Q-EVAL (800) & Q-EVAL-FULL (8566)    ===")
    print("=======================================================================================")
    new_rows = []
    for ds_name, d_sp, post_w, is_evalmi in qeval_splits:
        t_s = time.time()
        res = run_locked_4loss_stage2_tta_l10only(
            model=model,
            meta_net=meta_net,
            d_dict=d_sp,
            tok_batches=tok_by_name[ds_name],
            post_w=post_w,
            is_evalmi=is_evalmi,
            device=device,
            lr=1e-3,
            eval_steps=EVAL_STEPS,
        )
        new_rows.append({"pipeline": "Pipeline_A_Sequential_L10Only_MeanPool", "dataset": ds_name, **res})
        print(
            f"  [{ds_name:<21}] ({time.time() - t_s:.1f}s) ZS={res['zs_srcc']:.4f}/{res['zs_plcc']:.4f} | "
            f"MG4={res['mg4_srcc']:.4f}/{res['mg4_plcc']:.4f} | Pri={res['prior_srcc']:.4f}/{res['prior_plcc']:.4f} | "
            f"S00={res['step00_srcc']:.4f}/{res['step00_plcc']:.4f} | "
            f"Pure={res['best_pure_srcc']:.4f}/{res['best_pure_plcc']:.4f} (@S{res['best_pure_step']:02d}, d={res['delta_pure_vs_zs']:+.4f}) | "
            f"FinalTTA={res['best_tta_srcc']:.4f}/{res['best_tta_plcc']:.4f} (@S{res['best_tta_step']:02d}, d={res['delta_tta_vs_zs']:+.4f})"
        )
        for s in EVAL_STEPS:
            print(
                f"      Step {s:02d}: Pure = {res[f'pure_step{s:02d}_srcc']:.4f} / {res[f'pure_step{s:02d}_plcc']:.4f} | "
                f"Final TTA = {res[f'tta_step{s:02d}_srcc']:.4f} / {res[f'tta_step{s:02d}_plcc']:.4f}"
            )

        # Save incrementally after each split completes
        out_csv = os.path.join(OUT_DIR, "pipeline_a_sequential_l10only_results.csv")
        df_new = pd.DataFrame(new_rows)
        if os.path.exists(out_csv):
            df_old = pd.read_csv(out_csv)
            df_old = df_old[~df_old["dataset"].isin([r["dataset"] for r in new_rows])].reset_index(drop=True)
            df_merged = pd.concat([df_old, df_new], ignore_index=True)
        else:
            df_merged = df_new
        df_merged.to_csv(out_csv, index=False)

    print(f"\n✓ Updated {out_csv} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
