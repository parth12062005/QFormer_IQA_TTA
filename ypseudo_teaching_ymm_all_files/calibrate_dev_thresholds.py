#!/usr/bin/env python3
"""
calibrate_dev_thresholds.py
Strict Zero-Test-Peeking Calibration on Held-Out Dev Splits:
  1. In-Distribution (ID) Dev: EvalMI Train-800 (disjoint from EvalMI-Val-800 test evaluation)
  2. Out-of-Distribution (OOD) Dev: PKU-AIGIQA-4K (800) (disjoint from all 6 test evaluation benchmarks)

Calibrates:
  - tau_ID, tau_OOD from Step-0 Layer-10 residual D_0 distributions
  - mu_ps_src, sig_ps_src, mu_cos_src, sig_cos_src from EvalMI-Dev
  - tau_src_sq = MSE_ps_src / MSE_mm_src from EvalMI-Dev
  - delta_mu = 90th percentile of |mu_b,0 - mu_b,ps*| from EvalMI-Dev
  - delta_z = 1.35 (standard 95% Gaussian breakpoint)

Saves to: /home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/dev_calibrated_thresholds.json
"""

import os, sys, json, time
os.environ["OMP_NUM_THREADS"] = "4"
sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files")
sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/scratch")

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from agent4_utils import (
    load_seed42_models,
    load_shared_embeddings_and_gallery,
    extract_stage1_all_signals,
    forward_cached_batch_fast,
)
from run_a3k_and_pku_800_marq_tta import build_data_dict
from train_eval_4aspect_metagate import load_per_aspect_desc_df
from train_eval_metanet_full3k_ae50_softmax import set_seed
from train_qformer_best_of_all_v2 import compute_srcc_plcc

OUT_DIR = "/home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files"


def main():
    t0 = time.time()
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[calibrate-dev] Initializing on device={device}...", flush=True)

    model, meta_net = load_seed42_models(device)
    merged_emb, galleries, a3k_emb = load_shared_embeddings_and_gallery(device)

    # ---------------- 1. Load EvalMI Train-800 (ID Dev) ----------------
    print("[calibrate-dev] Loading EvalMI Train-800 ID Dev split...", flush=True)
    c_vit = torch.load("/home/ovais/QFormer_IQA_TTA/scratch/evalmi_metagate_vit_cache.pt", map_location="cpu", weights_only=False)
    v800 = torch.load("/home/ovais/QFormer_IQA_TTA/scratch/evalmi_val_800_metagate_features.pt", map_location="cpu", weights_only=False)
    tr_csv = pd.read_csv("/home/ovais/QFormer_IQA_TTA/Evalmi_new/evalmi_train_full_gen_responses_PT1.csv")

    c_keys = set(c_vit.keys())
    v800_keys = set(v800["df"].image_name)
    tr_800_names = [k for k in c_keys if k not in v800_keys]
    df_evalmi_dev = tr_csv[tr_csv.image_name.isin(tr_800_names)].reset_index(drop=True)
    assert len(df_evalmi_dev) == 800, f"Expected 800 EvalMI train samples, got {len(df_evalmi_dev)}"

    evalmi_desc_csv = "/home/ovais/QFormer_IQA_TTA/checkpoints/evalmi_4desc/evalmi_train_4desc_Llama-3.2-11B-Vision-Instruct.csv"
    df_evalmi_dev = load_per_aspect_desc_df(df_evalmi_dev, evalmi_desc_csv)
    evalmi_ae50 = torch.load("/home/ovais/xaigd_work/evalmi_10_samples/linear50/evalmi_20k_4desc_linear50_embeddings.pt", map_location="cpu", weights_only=False)

    d_evalmi_dev = build_data_dict(
        df_evalmi_dev,
        "/home/ovais/EvalMi-50K/AIGI2025",
        "/home/ovais/QFormer_IQA_TTA/scratch/evalmi_metagate_vit_cache.pt",
        evalmi_ae50,
        device,
    )
    print(f"  EvalMI-Dev ready: {len(d_evalmi_dev['df'])} samples (zero overlap with Val-800 test set)", flush=True)

    # ---------------- 2. Load PKU-AIGIQA-4K (OOD Dev) ----------------
    print("[calibrate-dev] Loading PKU-AIGIQA-4K (800) OOD Dev split...", flush=True)
    pku_dir = "/home/ovais/QFormer_IQA_TTA/dataset/pku_aigiqa4k_800"
    pku_pt1_csv = os.path.join(pku_dir, "pku_800_PT1_normalized.csv")
    pku_4desc_csv = "/home/ovais/QFormer_IQA_TTA/checkpoints/cross_dataset_4desc/PKU_AIGIQA4K_800_4desc.csv"
    df_pku = load_per_aspect_desc_df(pd.read_csv(pku_pt1_csv), pku_4desc_csv)
    pku_emb = torch.load(os.path.join(pku_dir, "pku_800_ae50_embeddings.pt"), map_location="cpu", weights_only=False)
    merged_emb.update(pku_emb)

    d_pku_dev = build_data_dict(
        df_pku,
        os.path.join(pku_dir, "images"),
        os.path.join(pku_dir, "pku_800_vit_cache.pt"),
        pku_emb,
        device,
    )
    print(f"  PKU-Dev ready: {len(d_pku_dev['df'])} samples (zero overlap with 6 test benchmarks)", flush=True)

    # ---------------- 3. Extract Stage 1 Signals ----------------
    print("[calibrate-dev] Extracting Stage 1 signals on both dev splits...", flush=True)
    sig_evalmi = extract_stage1_all_signals(
        model, meta_net, d_evalmi_dev, merged_emb, galleries, device, ds_idx=10, mask_self=True
    )
    sig_pku = extract_stage1_all_signals(
        model, meta_net, d_pku_dev, merged_emb, galleries, device, ds_idx=99, mask_self=False
    )

    # ---------------- 4. Compute Step-0 Layer-10 Residual D_0 ----------------
    torch.cuda.empty_cache()
    @torch.no_grad()
    def compute_batch_and_sample_D(sig, batches):
        model.eval()
        sample_D = torch.zeros(sig["N"])
        batch_D = []
        for b in batches:
            idxs = b["idxs"]
            out = forward_cached_batch_fast(
                model,
                b["img_emb"].to(device, dtype=torch.float32),
                b["input_ids"].to(device),
                b["mm_mask"].to(device),
                need_l10=True,
                need_itc=False,
            )
            p = F.normalize(out["pred_embs_l10"].float(), dim=-1)
            t = F.normalize(b["tgt_embs"].to(device).float(), dim=-1)
            cd = (1.0 - (p * t).sum(-1)).mean(-1)  # [B]
            sample_D[idxs] = cd.cpu()
            batch_D.append(float(cd.mean().cpu()))
        return sample_D.numpy(), np.array(batch_D)

    evalmi_sample_D, evalmi_batch_D = compute_batch_and_sample_D(sig_evalmi, sig_evalmi["tok_pc_seed42"])
    pku_sample_D, pku_batch_D = compute_batch_and_sample_D(sig_pku, sig_pku["tok_pc_seed42"])

    # ID thresholds
    mu_D_id = float(np.mean(evalmi_batch_D))
    std_D_id = float(np.std(evalmi_batch_D))
    p95_D_id = float(np.percentile(evalmi_batch_D, 95))
    p975_D_id = float(np.percentile(evalmi_batch_D, 97.5))
    # tau_ID: set to 97.5th percentile / mu + 2.0*sigma of ID dev batches
    tau_ID = float(np.round(max(p975_D_id, mu_D_id + 2.0 * std_D_id), 4))

    # OOD thresholds
    mu_D_ood = float(np.mean(pku_batch_D))
    std_D_ood = float(np.std(pku_batch_D))
    p25_D_ood = float(np.percentile(pku_batch_D, 25))
    med_D_ood = float(np.median(pku_batch_D))
    # tau_OOD: set to 25th percentile of OOD dev batches
    tau_OOD = float(np.round(p25_D_ood, 4))

    print(f"\n[calibrate-dev] Layer-10 Residual D_0 Statistics:")
    print(f"  EvalMI-Dev (ID):  mean={mu_D_id:.4f}, std={std_D_id:.4f}, p95={p95_D_id:.4f}, p97.5={p975_D_id:.4f}")
    print(f"  PKU-Dev (OOD):    mean={mu_D_ood:.4f}, std={std_D_ood:.4f}, p25={p25_D_ood:.4f}, median={med_D_ood:.4f}")
    print(f"  => Calibrated tau_ID  = {tau_ID:.4f}")
    print(f"  => Calibrated tau_OOD = {tau_OOD:.4f}")

    # ---------------- 5. Source Moments on EvalMI-Dev ----------------
    y_ps_evalmi = sig_evalmi["y_prior_np"]
    y_cos_evalmi = sig_evalmi["y_cos_np"]
    y_mm0_evalmi = sig_evalmi["pred_zs_np"]
    gt_evalmi = sig_evalmi["gt_np"]

    mu_ps_src = float(np.mean(y_ps_evalmi))
    sig_ps_src = float(np.std(y_ps_evalmi, ddof=0))
    mu_cos_src = float(np.mean(y_cos_evalmi))
    sig_cos_src = float(np.std(y_cos_evalmi, ddof=0))

    # Calibrated Tri-Prior y_ps_star on EvalMI-Dev
    y_cos_cal_dev = mu_ps_src + (sig_ps_src / sig_cos_src) * (y_cos_evalmi - mu_cos_src)
    y_ps_star_dev = 0.75 * y_ps_evalmi + 0.25 * y_cos_cal_dev

    # Error variance ratio on EvalMI-Dev
    mse_ps_src = float(np.mean((y_ps_star_dev - gt_evalmi) ** 2))
    mse_mm_src = float(np.mean((y_mm0_evalmi - gt_evalmi) ** 2))
    tau_src_sq = float(np.round(mse_ps_src / mse_mm_src, 4))
    tau_src_sq_minus_1 = float(np.round(tau_src_sq - 1.0, 4))

    # Performance on dev sets
    sr_mm_dev, pl_mm_dev = compute_srcc_plcc(y_mm0_evalmi, gt_evalmi)
    sr_ps_dev, pl_ps_dev = compute_srcc_plcc(y_ps_star_dev, gt_evalmi)
    sr_pku_mm, _ = compute_srcc_plcc(sig_pku["pred_zs_np"], sig_pku["gt_np"])

    print(f"\n[calibrate-dev] Source Prior Calibration (EvalMI-Dev):")
    print(f"  mu_ps_src  = {mu_ps_src:.4f}, sig_ps_src  = {sig_ps_src:.4f}")
    print(f"  mu_cos_src = {mu_cos_src:.4f}, sig_cos_src = {sig_cos_src:.4f}")
    print(f"  MSE(y_ps*) = {mse_ps_src:.6f}, MSE(y_MM0) = {mse_mm_src:.6f}")
    print(f"  tau_src_sq = {tau_src_sq:.4f} (tau_src_sq - 1 = {tau_src_sq_minus_1:.4f})")
    print(f"  EvalMI-Dev Student ZS SRCC = {sr_mm_dev:.4f}, Teacher Tri-Prior SRCC = {sr_ps_dev:.4f}")
    print(f"  PKU-Dev    Student ZS SRCC = {sr_pku_mm:.4f}")

    # ---------------- 6. Batch Offset Difference delta_mu ----------------
    batch_offset_diffs = []
    for b in sig_evalmi["tok_pc_seed42"]:
        idxs = b["idxs"]
        mu_b_mm = float(np.mean(y_mm0_evalmi[idxs]))
        mu_b_ps = float(np.mean(y_ps_star_dev[idxs]))
        batch_offset_diffs.append(abs(mu_b_mm - mu_b_ps))
    delta_mu = float(np.round(np.percentile(batch_offset_diffs, 90), 4))
    delta_z = 1.35  # Standard 95% Gaussian robust breakpoint

    print(f"\n[calibrate-dev] Robust Loss Thresholds:")
    print(f"  delta_mu (90th percentile of |mu_b,0 - mu_b,ps*|) = {delta_mu:.4f}")
    print(f"  delta_z  (Gaussian 95% Huber breakpoint)         = {delta_z:.4f}")

    # ---------------- 7. Assemble Calibration Dictionary ----------------
    calib = {
        "metadata": {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "id_dev_dataset": "EvalMI Train-800 (disjoint from Val-800 test set)",
            "ood_dev_dataset": "PKU-AIGIQA-4K (800) (disjoint from 6 test benchmarks)",
            "zero_test_peeking": True,
        },
        "gate_thresholds": {
            "tau_ID": tau_ID,
            "tau_OOD": tau_OOD,
            "alpha_ema": 0.20,
            "id_batch_D_stats": {
                "mean": mu_D_id,
                "std": std_D_id,
                "p95": p95_D_id,
                "p975": p975_D_id,
            },
            "ood_batch_D_stats": {
                "mean": mu_D_ood,
                "std": std_D_ood,
                "p25": p25_D_ood,
                "median": med_D_ood,
            },
        },
        "tri_prior_moments": {
            "mu_ps_src": mu_ps_src,
            "sig_ps_src": sig_ps_src,
            "mu_cos_src": mu_cos_src,
            "sig_cos_src": sig_cos_src,
            "w_pseudo": 0.75,
            "w_cos": 0.25,
        },
        "readout_parameters": {
            "tau_src_sq": tau_src_sq,
            "tau_src_sq_minus_1": tau_src_sq_minus_1,
            "beta_max": 0.30,
            "gamma_pair_scale": 0.70,
            "eta_wp_margin": 0.10,
        },
        "robust_loss_parameters": {
            "delta_mu": delta_mu,
            "delta_z": delta_z,
            "dom_margin_center": 0.65,
            "dom_margin_scale": 0.20,
            "dom_ratio_mult": 1.10,
            "dom_ratio_scale": 0.25,
            "max_margin_clamp": 1.50,
        },
        "optimizer_parameters": {
            "lr": 1e-3,
            "S_steps": 20,
            "lambda_q0": 0.05,
            "rho_sem": 0.55,
            "tau_floor": 0.10,
            "w_task_omd": 1.0,
            "w_task_dma": 0.35,
            "w_sem_desc10": 1.0,
            "w_sem_q0_cos": 0.15,
        },
    }

    out_json = os.path.join(OUT_DIR, "dev_calibrated_thresholds.json")
    with open(out_json, "w") as f:
        json.dump(calib, f, indent=2)
    print(f"\n[DONE] Saved calibrated constants to {out_json} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
