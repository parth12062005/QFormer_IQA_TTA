#!/home/ovais/miniconda/envs/qwen_vl/bin/python
"""
exp_pseudo_zscore_ablation.py
=============================
Ablation Suite 2: Pseudo-Label Z-Score and MM-Affine Calibration Dissection

Objective:
  Determine whether the dramatic performance improvement of C4 (+0.0512 on AGIQA-20K)
  originates from within-batch pseudo-label normalization (removing teacher variance compression)
  or from the combination of pseudo-label normalization and multimodal student affine calibration.

Conditions Tested (P1 -> P7):
  ID   Name                              Formulation
  --------------------------------------------------------------------------------------------------------
  P1   Real Pseudo-Labels                y_i* = y_{i,ps}
  P2a  Z-Score Pseudo Only (Global)      y_i* = mu_global(ps) + sigma_global(ps) * z_b(y_{i,ps})
  P2b  Pure Correlation Loss (2*(1-r))   L_corr = 0.40 * 2 * (1 - Pearson_r(y_hat_MM, y_ps))
  P3   Mean-Shifted Pseudo (Affine Mean) y_i* = mu_b(y_MM0) + (y_{i,ps} - mu_b(y_ps))
  P4   Z-Score + MM Affine (C4)          y_i* = mu_b(y_MM0) + sigma_b(y_MM0) * z_b(y_{i,ps})
  P5   Batch Affine + MM Z-Score (C3c)   y_i* = mu_b(y_ps) + sigma_b(y_ps) * z_b(y_MM0)
  P6   Constant Global Mean (C2)         y_i* = mu_global(ps)
  P7   Batch Mean Only (C3)              y_i* = mu_b(y_ps)

Protocol:
  - Loss mode: Only_L_Prior_MSE (lambda = 0.40)
  - Trainable parameters: Query tokens ONLY (24,576 parameters, episodic reset per batch)
  - Optimizer: AdamW, lr=1e-3, S=20 steps per batch
  - Evaluated across 3 seeds (42, 101, 202) on:
      1) AGIQA-20K (1320)
      2) AGHI-QA (800)
      3) Q-Eval (800)
  - Outputs:
      exp_pseudo_zscore_summary.csv
      exp_pseudo_zscore_trajectory.csv
"""

import os
import sys
import time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

OUT_DIR = "/home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files"
SUMMARY_CSV = os.path.join(OUT_DIR, "exp_pseudo_zscore_summary.csv")
TRAJ_CSV = os.path.join(OUT_DIR, "exp_pseudo_zscore_trajectory.csv")

sys.path.insert(0, OUT_DIR)
sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/scratch")

from common_agent3 import (
    load_locked_models_and_splits,
    compute_srcc_plcc,
    set_seed,
)

EVAL_STEPS_SUBSET = [0, 1, 5, 10, 15, 20]
MAX_STEP = 20
LR = 1e-3
SEEDS = [42, 101, 202]
DATASETS = ["AGIQA-20K (1320)", "AGHI-QA (800)", "Q-Eval (800)"]

CONDITIONS = [
    ("P1_Real_Pseudo", "Original real pseudo-labels"),
    ("P2a_ZScore_Pseudo_GlobalScale", "Z-score pseudo only (global scale, no student affine)"),
    ("P2b_Correlation_Loss_ScaleFree", "Pure correlation loss 2*(1-r) (scale-free)"),
    ("P3_MeanShifted_Pseudo", "Mean-shifted pseudo only (affine mean, teacher variance)"),
    ("P4_C4_ZScore_Plus_MMAffine", "Z-score pseudo + MM affine calibration (C4)"),
    ("P5_C3c_BatchAffine_Plus_MMZScore", "Batch affine pseudo + MM Z-score (C3c)"),
    ("P6_C2_Constant_Global_Mean", "Constant global mean (C2)"),
    ("P7_C3_Batch_Mean_Only", "Batch mean only (C3)"),
]


def forward_cached_batch_fast(model, img_emb, input_ids, mm_mask):
    """V100 FP16 autocast forward pass through locked Q-Former."""
    B = img_emb.size(0)
    img_atts = torch.ones(img_emb.size()[:-1], dtype=torch.long, device=model.device)
    query_tokens = model.model.query_tokens.expand(B, -1, -1)

    with torch.amp.autocast("cuda", dtype=torch.float16):
        mm_out = model.model.Qformer.bert(
            input_ids,
            query_embeds=query_tokens,
            attention_mask=mm_mask,
            encoder_hidden_states=img_emb,
            encoder_attention_mask=img_atts,
            return_dict=True,
        )

    n_q = query_tokens.size(1)
    mm_q = mm_out.last_hidden_state[:, :n_q, :].float()
    mm_mean = mm_q.mean(dim=1)
    h_mean_ln = model.mean_ln(mm_mean)
    pred_mm = model.regressor_mm(h_mean_ln).squeeze(-1)
    return pred_mm


def compute_target_for_batch(cond_id, y_ps_b, y_mm0_b, mu_global_ps, std_global_ps):
    """
    Computes the target y* or returns None if pure correlation loss (P2b).
    """
    B = len(y_ps_b)
    eps = 1e-8
    mx = y_mm0_b.mean()
    sx = y_mm0_b.std() + eps
    my = y_ps_b.mean()
    sy = y_ps_b.std() + eps

    z_ps = (y_ps_b - my) / sy
    z_mm0 = (y_mm0_b - mx) / sx

    if cond_id == "P1_Real_Pseudo":
        return y_ps_b
    elif cond_id == "P2a_ZScore_Pseudo_GlobalScale":
        return mu_global_ps + std_global_ps * z_ps
    elif cond_id == "P2b_Correlation_Loss_ScaleFree":
        return None  # handled via correlation loss formula directly
    elif cond_id == "P3_MeanShifted_Pseudo":
        return mx + (y_ps_b - my)
    elif cond_id == "P4_C4_ZScore_Plus_MMAffine":
        return mx + sx * z_ps
    elif cond_id == "P5_C3c_BatchAffine_Plus_MMZScore":
        return my + sy * z_mm0
    elif cond_id == "P6_C2_Constant_Global_Mean":
        return torch.full((B,), mu_global_ps, device=y_ps_b.device, dtype=y_ps_b.dtype)
    elif cond_id == "P7_C3_Batch_Mean_Only":
        return torch.full((B,), my, device=y_ps_b.device, dtype=y_ps_b.dtype)
    else:
        raise ValueError(f"Unknown cond_id: {cond_id}")


def run_episode(
    model,
    sp_info,
    cond_id,
    seed,
    device,
    lr=LR,
    max_step=MAX_STEP,
):
    N = sp_info["N"]
    tok_batches = sp_info["tok_batches"]
    y_ps_all_np = sp_info["y_prior_np"]
    mu_global_ps = float(np.mean(y_ps_all_np))
    std_global_ps = float(np.std(y_ps_all_np) + 1e-8)
    y_ps_all_t = torch.from_numpy(y_ps_all_np).float()

    # Model parameters to adapt: query_tokens ONLY (24,576 parameters)
    q_snap = model.model.query_tokens.detach().clone()
    model.model.query_tokens.requires_grad_(True)
    for p in model.regressor_mm.parameters():
        p.requires_grad_(False)

    preds_by_step = {s: torch.zeros(N, dtype=torch.float32) for s in EVAL_STEPS_SUBSET}

    for b_idx, b in enumerate(tok_batches):
        idxs = b["idxs"]
        img_emb = b["img_emb"].to(device, dtype=torch.float32, non_blocking=True)
        input_ids = b["input_ids"].to(device, non_blocking=True)
        mm_mask = b["mm_mask"].to(device, non_blocking=True)
        y_ps_b = y_ps_all_t[idxs].to(device, non_blocking=True)

        set_seed(seed * 1000 + b_idx)
        optimizer = torch.optim.AdamW([model.model.query_tokens], lr=lr)

        # Step 0 prediction
        with torch.no_grad():
            pred0 = forward_cached_batch_fast(model, img_emb, input_ids, mm_mask)
            preds_by_step[0][idxs] = pred0.detach().cpu()
            y_mm0_b = pred0.detach().clone()

        # Compute static target for this batch
        y_target_b = compute_target_for_batch(
            cond_id, y_ps_b, y_mm0_b, mu_global_ps, std_global_ps
        )

        # TTA Steps 1 .. max_step
        for s in range(1, max_step + 1):
            optimizer.zero_grad()
            pred_mm = forward_cached_batch_fast(model, img_emb, input_ids, mm_mask)

            if cond_id == "P2b_Correlation_Loss_ScaleFree":
                # Pure Pearson correlation loss: 2 * (1 - r)
                pred_c = pred_mm - pred_mm.mean()
                yps_c = y_ps_b - y_ps_b.mean()
                num = (pred_c * yps_c).sum()
                den = torch.sqrt((pred_c ** 2).sum() * (yps_c ** 2).sum() + 1e-8)
                r_pearson = num / den
                loss = 0.40 * 2.0 * (1.0 - r_pearson)
            else:
                loss = 0.40 * F.mse_loss(pred_mm, y_target_b)

            loss.backward()
            optimizer.step()

            if s in preds_by_step:
                with torch.no_grad():
                    pred_s = forward_cached_batch_fast(model, img_emb, input_ids, mm_mask)
                    preds_by_step[s][idxs] = pred_s.detach().cpu()

        # Episodic Reset
        model.model.query_tokens.data.copy_(q_snap)

    return {s: preds_by_step[s].numpy() for s in EVAL_STEPS_SUBSET}


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Exp-ZScore] Initializing on {device}...", flush=True)

    model, meta_net, splits = load_locked_models_and_splits(
        device, include_val800=False, include_qeval500=False
    )
    print(f"[Exp-ZScore] Loaded locked Q-Former + CleanMetaNet + 3 benchmarks.", flush=True)

    # Resume handling
    if os.path.exists(SUMMARY_CSV):
        existing_df = pd.read_csv(SUMMARY_CSV)
        summary_rows = existing_df.to_dict("records")
        done_keys = set((r["dataset"], r["cond_id"], int(r["seed"])) for r in summary_rows)
        print(f"[Exp-ZScore] Resuming: found {len(summary_rows)} existing runs in {SUMMARY_CSV}", flush=True)
    else:
        summary_rows = []
        done_keys = set()

    traj_rows = []
    if os.path.exists(TRAJ_CSV):
        traj_df = pd.read_csv(TRAJ_CSV)
        traj_rows = traj_df.to_dict("records")

    total_runs = len(DATASETS) * len(CONDITIONS) * len(SEEDS)
    current_run = len(done_keys)
    print(f"[Exp-ZScore] Total planned configurations: {total_runs} (Remaining: {total_runs - current_run})", flush=True)

    for ds in DATASETS:
        sp_info = splits[ds]
        gt_np = sp_info["gt_np"]
        zs_np = sp_info["zs_np"]
        zs_srcc, zs_plcc = compute_srcc_plcc(zs_np, gt_np)

        for cond_id, desc in CONDITIONS:
            for seed in SEEDS:
                key = (ds, cond_id, seed)
                if key in done_keys:
                    continue

                t_run0 = time.time()
                preds_by_step = run_episode(
                    model=model,
                    sp_info=sp_info,
                    cond_id=cond_id,
                    seed=seed,
                    device=device,
                    lr=LR,
                    max_step=MAX_STEP,
                )
                dt_run = time.time() - t_run0

                srcc_at_step = {}
                plcc_at_step = {}
                for s in EVAL_STEPS_SUBSET:
                    s_srcc, s_plcc = compute_srcc_plcc(preds_by_step[s], gt_np)
                    srcc_at_step[s] = s_srcc
                    plcc_at_step[s] = s_plcc
                    traj_rows.append({
                        "dataset": ds,
                        "cond_id": cond_id,
                        "seed": seed,
                        "step": s,
                        "srcc": s_srcc,
                        "plcc": s_plcc,
                    })

                final_srcc = srcc_at_step[MAX_STEP]
                final_plcc = plcc_at_step[MAX_STEP]
                delta_srcc = final_srcc - zs_srcc
                delta_plcc = final_plcc - zs_plcc

                summary_rows.append({
                    "dataset": ds,
                    "cond_id": cond_id,
                    "cond_desc": desc,
                    "seed": seed,
                    "zs_srcc": zs_srcc,
                    "zs_plcc": zs_plcc,
                    "step0_srcc": srcc_at_step[0],
                    "step1_srcc": srcc_at_step[1],
                    "step5_srcc": srcc_at_step[5],
                    "step10_srcc": srcc_at_step[10],
                    "step15_srcc": srcc_at_step[15],
                    "final_srcc": final_srcc,
                    "final_plcc": final_plcc,
                    "delta_srcc": delta_srcc,
                    "delta_plcc": delta_plcc,
                    "runtime_s": dt_run,
                })

                # Incremental save
                pd.DataFrame(summary_rows).to_csv(SUMMARY_CSV, index=False)
                pd.DataFrame(traj_rows).to_csv(TRAJ_CSV, index=False)
                done_keys.add(key)

                current_run += 1
                sign = "+" if delta_srcc >= 0 else ""
                print(
                    f"[{current_run:2d}/{total_runs}] {ds:17s} | {cond_id:32s} | seed {seed:3d} "
                    f"| ZS={zs_srcc:.4f} -> Final={final_srcc:.4f} ({sign}{delta_srcc:.4f}) | {dt_run:.1f}s",
                    flush=True,
                )

    print(f"\n[DONE] Exp-ZScore complete in {time.time() - t0:.1f}s. Saved to:\n  {SUMMARY_CSV}\n  {TRAJ_CSV}", flush=True)


if __name__ == "__main__":
    main()
