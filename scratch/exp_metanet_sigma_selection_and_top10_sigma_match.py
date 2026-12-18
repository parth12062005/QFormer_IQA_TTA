#!/usr/bin/env python3
"""
MetaNet Aspect Sigma-Deviation Routing & Top-10 Source-Sigma Matching Ablation
==============================================================================
1. Inspects `CleanMetaNet` (32K-trained) aspect weights `w = [w_Tech, w_Aes, w_Nat, w_Def]`
   across the 3,000 source gallery and across the 800-image target benchmarks (`AGHI-QA`, `AGIQA-20K`, `Q-Eval`):
   - Prints per-aspect mean `mu_k`, std `sigma_k`, min, max, raw argmax counts, and
     sigma-deviation (`z_{i,k} = (w_{i,k} - mu_k) / sigma_k`) argmax counts (`k*(i) = argmax_k z_{i,k}`).
2. Part 1 (Most-Sigma Aspect Selection vs. Weighted Average):
   - Compares using the single most-sigma aspect retrieval `y_ret[i, k*(i)]` as `y_pseudo`
     against:
       (a) Standard 4-aspect weighted average `sum_k w_{i,k} y_ret[i,k]`
       (b) Raw argmax aspect `y_ret[i, argmax_k w_{i,k}]`
       (c) Softmax over sigma-deviations `sum_k Softmax_k(z_{i,k} / tau_z) * y_ret[i,k]`
3. Part 2 (Top-K Cutoff [K=10] + Interpretation B Source-to-Target Sigma Matching):
   - After taking the Top-10 gallery neighbors `m in N_10(i, k)` by `SAE-50` cosine similarity `s_{i,k,m}`,
     weights the Top-10 retrieved source images by how closely the source image's aspect sigma
     `z^{gal}_{m,k}` matches the test image's aspect sigma `z_{i,k}` (Interpretation B):
       - Pure Sigma-Match in Top-10: `Softmax_{m in Top10}( -|z_{i,k} - z^{gal}_{m,k}| / tau_sigma )`
       - Similarity + Sigma-Match in Top-10: `Softmax_{m in Top10}( s_{i,k,m}/tau_g - gamma * |z_{i,k} - z^{gal}_{m,k}| )`
       - 4D Sigma-Vector Cosine Match in Top-10: `Softmax_{m in Top10}( s_{i,k,m}/tau_g + gamma * cos(z_i, z^{gal}_m) )`
       - Source-Sigma Magnitude in Top-10 (Interp A): `Softmax_{m in Top10}( z^{gal}_{m,k} / tau_sigma )`
     Evaluated for both Most-Sigma Aspect `k*(i)` and Weighted Average!
"""

import os
import sys
import time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/scratch")
import run_nocot_full32k_10epochs_qeval_and_ablations as base
from run_nocot_full32k_metanet_32k_pure_ymg4 import (
    STAGE1_VARIANTS_10,
    slice_stage1_feat_dict,
    train_stage1_metanet_scalable,
)

ASPECT_SHORT = ["Tech", "Aes", "Nat", "Def"]


@torch.no_grad()
def extract_benchmark_qformer_stage1_cached(model, eval_benchmarks, galleries_nocot, device):
    bench_feats = {}
    for ds_idx, ds_label, d_sp, _, _ in eval_benchmarks:
        tb = base.build_prompt_coherent_batches(model, d_sp, seed=base.SEED, ds_idx=ds_idx, max_batch_size=64)
        bf = base.extract_stage1_features_nocot(model, d_sp, tb, galleries_nocot, device, mask_self=False)
        bf["tgt_ae50"] = d_sp["_tgt_embs_ordered"].float().clone()
        bench_feats[ds_label] = bf
    return bench_feats


@torch.no_grad()
def compute_topk_similarity_matrices(tgt_ae50_ds, galleries_nocot, device, K=10):
    """
    For a target dataset with `tgt_ae50_ds` (`[N, 4, 50]`), returns for each aspect `k in 0..3`:
      - `topk_sim[k]` : `[N, K]` cosine similarities of Top-K gallery neighbors
      - `topk_idx[k]` : `[N, K]` gallery indices `m in {0..2999}` of Top-K neighbors
      - `topk_mos[k]` : `[N, K]` ground-truth MOS scores of Top-K gallery neighbors
      - `full_sim[k]` : `[N, 3000]` full cosine similarity matrix
    """
    G_mos = galleries_nocot["G_mos"].to(device)
    topk_sim, topk_idx, topk_mos, full_sim = {}, {}, {}, {}
    tgt_dev = tgt_ae50_ds.to(device, dtype=torch.float32)

    for k in range(4):
        q_k = F.normalize(tgt_dev[:, k, :], dim=-1)
        g_k = galleries_nocot["G_ae50"][k].to(device, dtype=torch.float32)
        sim_k = torch.matmul(q_k, g_k.T)  # [N, 3000]
        vals, idxs = torch.topk(sim_k, k=K, dim=-1, largest=True, sorted=True)
        topk_sim[k] = vals
        topk_idx[k] = idxs
        topk_mos[k] = G_mos[idxs]
        full_sim[k] = sim_k

    return topk_sim, topk_idx, topk_mos, full_sim, G_mos


def print_aspect_weight_sigma_diagnostics(tag_name, w_gal_np, w_ds_map):
    print("\n" + "=" * 120, flush=True)
    print(f"  ASPECT WEIGHT & SIGMA-DEVIATION DIAGNOSTICS: [{tag_name}]", flush=True)
    print("=" * 120, flush=True)

    mu_gal = w_gal_np.mean(axis=0)
    sd_gal = w_gal_np.std(axis=0) + 1e-8
    z_gal = (w_gal_np - mu_gal[None, :]) / sd_gal[None, :]
    raw_win_gal = np.argmax(w_gal_np, axis=1)
    sig_win_gal = np.argmax(z_gal, axis=1)

    print(f"  [Source Gallery N=3,000]", flush=True)
    for k, a_nm in enumerate(ASPECT_SHORT):
        r_pct = 100.0 * np.mean(raw_win_gal == k)
        s_pct = 100.0 * np.mean(sig_win_gal == k)
        print(
            f"    Aspect {k} ({a_nm:<4}): Mean={mu_gal[k]:.4f} | Std(sigma)={sd_gal[k]:.4f} | "
            f"Min={w_gal_np[:,k].min():.4f} | Max={w_gal_np[:,k].max():.4f} | "
            f"Raw-Argmax={r_pct:5.1f}% | Most-Sigma-Out-Of-Mean={s_pct:5.1f}%",
            flush=True,
        )

    for ds_label, w_np in w_ds_map.items():
        mu_ds = w_np.mean(axis=0)
        sd_ds = w_np.std(axis=0) + 1e-8
        z_from_gal = (w_np - mu_gal[None, :]) / sd_gal[None, :]
        z_from_ds = (w_np - mu_ds[None, :]) / sd_ds[None, :]
        raw_w = np.argmax(w_np, axis=1)
        sig_gal_w = np.argmax(z_from_gal, axis=1)
        sig_ds_w = np.argmax(z_from_ds, axis=1)

        print(f"\n  [{ds_label}]", flush=True)
        for k, a_nm in enumerate(ASPECT_SHORT):
            print(
                f"    Aspect {k} ({a_nm:<4}): Mean={mu_ds[k]:.4f} | Std(sigma)={sd_ds[k]:.4f} | "
                f"Raw-Argmax={100.0*np.mean(raw_w==k):5.1f}% | "
                f"Most-Sigma(Gal mu/sd)={100.0*np.mean(sig_gal_w==k):5.1f}% | "
                f"Most-Sigma(DS mu/sd)={100.0*np.mean(sig_ds_w==k):5.1f}% | "
                f"Max-Z={z_from_ds[:,k].max():+.2f}sigma",
                flush=True,
            )


@torch.no_grad()
def evaluate_sigma_routing_and_top10_matching(
    ckpt_tag,
    mn_label,
    meta_net,
    gal_tp,
    gal_vq,
    bench_feats,
    galleries_nocot,
    device,
):
    meta_net.eval()
    # 1. Gallery weights & gallery sigma scores `z_gal [3000, 4]`
    w_gal_t, _, _, _, _, y_cos_gal_t = meta_net(gal_tp.to(device), gal_vq.to(device))
    w_gal_np = w_gal_t.cpu().numpy()  # [3000, 4]
    mu_gal = w_gal_np.mean(axis=0)    # [4]
    sd_gal = w_gal_np.std(axis=0) + 1e-8
    z_gal_np = (w_gal_np - mu_gal[None, :]) / sd_gal[None, :]  # [3000, 4]
    z_gal_t = torch.from_numpy(z_gal_np).float().to(device)
    z_gal_unit_t = F.normalize(z_gal_t, dim=-1)

    w_ds_map = {}
    rows = []

    for ds_label, bf in bench_feats.items():
        gt_np = bf["gt"].numpy()
        pred_zs_np = bf["pred_zs"].numpy()
        zs_s, zs_p = base.compute_srcc_plcc(pred_zs_np, gt_np)
        N = len(gt_np)

        w_ds_t, _, _, _, _, yc_ds_t = meta_net(bf["t_prompt"].to(device), bf["v_qformer"].to(device))
        w_np = w_ds_t.cpu().numpy()       # [N, 4]
        y_cos_np = yc_ds_t.cpu().numpy()  # [N]
        w_ds_map[ds_label] = w_np

        mu_ds = w_np.mean(axis=0)
        sd_ds = w_np.std(axis=0) + 1e-8

        # Sigma deviations z_{i,k}:
        #   - `z_gal_ref`: normalized using Source Gallery (mu_gal, sd_gal)
        #   - `z_ds_ref` : normalized using Target Dataset (mu_ds, sd_ds)
        #   - `z_row_ref`: within-image z-score across the 4 aspects
        z_gal_ref = (w_np - mu_gal[None, :]) / sd_gal[None, :]
        z_ds_ref = (w_np - mu_ds[None, :]) / sd_ds[None, :]
        z_row_ref = (w_np - w_np.mean(axis=1, keepdims=True)) / (w_np.std(axis=1, keepdims=True) + 1e-8)

        idx_raw_max = np.argmax(w_np, axis=1)
        idx_sig_gal = np.argmax(z_gal_ref, axis=1)
        idx_sig_ds = np.argmax(z_ds_ref, axis=1)

        # Standard Full-3000 Softmax per-aspect retrievals `y_ret_full [N, 4]`
        y_ret_full = bf["y_ret_ae50_full"].numpy()  # [N, 4]
        ar_idx = np.arange(N)

        # Compute Top-K (K=10) similarity & source-sigma matching matrices
        topk_sim, topk_idx, topk_mos, _, _ = compute_topk_similarity_matrices(
            bf["tgt_ae50"], galleries_nocot, device, K=10
        )

        z_ds_t = torch.from_numpy(z_ds_ref).float().to(device)
        z_gal_ref_t = torch.from_numpy(z_gal_ref).float().to(device)
        z_ds_unit_t = F.normalize(z_ds_t, dim=-1)

        # Build per-aspect retrieval matrices `[N, 4]` under different Top-10 weighting rules:
        y_top10_sim = np.zeros((N, 4), dtype=np.float32)         # Top-10 standard similarity softmax (tau=0.03)
        y_top10_uni = np.zeros((N, 4), dtype=np.float32)         # Top-10 uniform mean
        y_top10_intB_pure_t05 = np.zeros((N, 4), dtype=np.float32)   # Interp B: Softmax(-|z_i - z_m| / 0.5)
        y_top10_intB_pure_t10 = np.zeros((N, 4), dtype=np.float32)   # Interp B: Softmax(-|z_i - z_m| / 1.0)
        y_top10_intB_galref = np.zeros((N, 4), dtype=np.float32)     # Interp B using gallery-ref z_i: Softmax(-|z_i^gal - z_m^gal| / 0.5)
        y_top10_intB_comb = np.zeros((N, 4), dtype=np.float32)       # Interp B combined: Softmax(sim/0.03 - 0.5 * |z_i - z_m|)
        y_top10_intB_4dvec = np.zeros((N, 4), dtype=np.float32)      # Interp B 4D sigma cosine match: Softmax(cos(z_i, z_m) / 0.3)
        y_top10_intB_4dcomb = np.zeros((N, 4), dtype=np.float32)     # Interp B sim + 4D sigma cosine: Softmax(sim/0.03 + 2.0 * cos(z_i, z_m))
        y_top10_intA_pure = np.zeros((N, 4), dtype=np.float32)       # Interp A: Softmax(z_m / 0.5)
        y_top10_intA_comb = np.zeros((N, 4), dtype=np.float32)       # Interp A combined: Softmax(sim/0.03 + 0.5 * z_m)

        for k in range(4):
            sim_k = topk_sim[k]   # [N, 10]
            idx_k = topk_idx[k]   # [N, 10]
            mos_k = topk_mos[k]   # [N, 10]

            # Source gallery sigma on aspect k for each of the Top-10 retrieved images: `[N, 10]`
            z_src_k = z_gal_t[idx_k, k]  # [N, 10]
            z_tgt_k_ds = z_ds_t[:, k].unsqueeze(-1)       # [N, 1]
            z_tgt_k_gal = z_gal_ref_t[:, k].unsqueeze(-1) # [N, 1]

            diff_ds = torch.abs(z_tgt_k_ds - z_src_k)     # [N, 10]
            diff_gal = torch.abs(z_tgt_k_gal - z_src_k)   # [N, 10]

            # 4D sigma-profile cosine similarity between test image i and each Top-10 gallery image m
            z_src_4d = z_gal_unit_t[idx_k]  # [N, 10, 4]
            cos_4d = (z_ds_unit_t.unsqueeze(1) * z_src_4d).sum(dim=-1)  # [N, 10]

            w_sim = F.softmax(sim_k / 0.03, dim=-1)
            w_uni = torch.full_like(sim_k, 1.0 / sim_k.size(1))
            w_b_p05 = F.softmax(-diff_ds / 0.50, dim=-1)
            w_b_p10 = F.softmax(-diff_ds / 1.00, dim=-1)
            w_b_gal = F.softmax(-diff_gal / 0.50, dim=-1)
            w_b_cmb = F.softmax(sim_k / 0.03 - 0.50 * diff_ds, dim=-1)
            w_b_4d = F.softmax(cos_4d / 0.30, dim=-1)
            w_b_4dc = F.softmax(sim_k / 0.03 + 2.00 * cos_4d, dim=-1)
            w_a_pur = F.softmax(z_src_k / 0.50, dim=-1)
            w_a_cmb = F.softmax(sim_k / 0.03 + 0.50 * z_src_k, dim=-1)

            y_top10_sim[:, k] = torch.sum(w_sim * mos_k, dim=-1).cpu().numpy()
            y_top10_uni[:, k] = torch.sum(w_uni * mos_k, dim=-1).cpu().numpy()
            y_top10_intB_pure_t05[:, k] = torch.sum(w_b_p05 * mos_k, dim=-1).cpu().numpy()
            y_top10_intB_pure_t10[:, k] = torch.sum(w_b_p10 * mos_k, dim=-1).cpu().numpy()
            y_top10_intB_galref[:, k] = torch.sum(w_b_gal * mos_k, dim=-1).cpu().numpy()
            y_top10_intB_comb[:, k] = torch.sum(w_b_cmb * mos_k, dim=-1).cpu().numpy()
            y_top10_intB_4dvec[:, k] = torch.sum(w_b_4d * mos_k, dim=-1).cpu().numpy()
            y_top10_intB_4dcomb[:, k] = torch.sum(w_b_4dc * mos_k, dim=-1).cpu().numpy()
            y_top10_intA_pure[:, k] = torch.sum(w_a_pur * mos_k, dim=-1).cpu().numpy()
            y_top10_intA_comb[:, k] = torch.sum(w_a_cmb * mos_k, dim=-1).cpu().numpy()

        # Softmax over sigma-deviations across the 4 aspects
        w_sig_soft = F.softmax(torch.from_numpy(z_ds_ref).float() / 0.50, dim=-1).numpy()

        candidates = [
            # Baselines (Full-3000 Softmax per aspect)
            ("00_Single_Aspect0_Tech (Full3K)", y_ret_full[:, 0]),
            ("00_Single_Aspect1_Aes  (Full3K)", y_ret_full[:, 1]),
            ("00_Single_Aspect2_Nat  (Full3K)", y_ret_full[:, 2]),
            ("00_Single_Aspect3_Def  (Full3K)", y_ret_full[:, 3]),
            ("01_Equal_4Aspect_Avg   (Full3K)", y_ret_full.mean(axis=1)),
            ("02_MetaNet_Weighted_Avg (Full3K, No y_cos)", (w_np * y_ret_full).sum(axis=1)),
            ("03_MetaNet_Weighted_Avg (Full3K + 0.08 y_cos)", (1.0 - base.ALPHA_COS) * (w_np * y_ret_full).sum(axis=1) + base.ALPHA_COS * y_cos_np),
            # Part 1: Most-Sigma Aspect Selection on Full-3000 Retrieval
            ("04_Part1_Raw_Argmax_Aspect (Full3K)", y_ret_full[ar_idx, idx_raw_max]),
            ("05_Part1_Most_Sigma_Aspect_GalRef (Full3K)", y_ret_full[ar_idx, idx_sig_gal]),
            ("06_Part1_Most_Sigma_Aspect_DSRef  (Full3K)", y_ret_full[ar_idx, idx_sig_ds]),
            ("07_Part1_Most_Sigma_DSRef + 0.08 y_cos (Full3K)", (1.0 - base.ALPHA_COS) * y_ret_full[ar_idx, idx_sig_ds] + base.ALPHA_COS * y_cos_np),
            ("08_Part1_Sigma_Softmax_Weighted (Full3K)", (w_sig_soft * y_ret_full).sum(axis=1)),
            # Top-10 Baselines (Without Sigma Matching)
            ("09_Top10_SimSoftmax_Weighted_Avg", (w_np * y_top10_sim).sum(axis=1)),
            ("10_Top10_SimSoftmax_Most_Sigma_Aspect", y_top10_sim[ar_idx, idx_sig_ds]),
            # Part 2 (Interpretation B: Top-10 Weighted by Source-to-Target Sigma Match)
            ("11_Part2_InterpB_PureSigmaMatch_t05_MostSigma", y_top10_intB_pure_t05[ar_idx, idx_sig_ds]),
            ("12_Part2_InterpB_PureSigmaMatch_t10_MostSigma", y_top10_intB_pure_t10[ar_idx, idx_sig_ds]),
            ("13_Part2_InterpB_PureSigmaMatch_GalRef_MostSigma", y_top10_intB_galref[ar_idx, idx_sig_gal]),
            ("14_Part2_InterpB_SimPlusSigmaMatch_MostSigma", y_top10_intB_comb[ar_idx, idx_sig_ds]),
            ("15_Part2_InterpB_4DSigmaCos_MostSigma", y_top10_intB_4dvec[ar_idx, idx_sig_ds]),
            ("16_Part2_InterpB_SimPlus4DSigmaCos_MostSigma", y_top10_intB_4dcomb[ar_idx, idx_sig_ds]),
            ("17_Part2_InterpB_PureSigmaMatch_t05_WeightedAvg", (w_np * y_top10_intB_pure_t05).sum(axis=1)),
            ("18_Part2_InterpB_SimPlusSigmaMatch_WeightedAvg", (w_np * y_top10_intB_comb).sum(axis=1)),
            ("19_Part2_InterpB_SimPlus4DSigmaCos_WeightedAvg", (w_np * y_top10_intB_4dcomb).sum(axis=1)),
            ("20_Part2_InterpB_SimPlus4DSigmaCos_WAvg + y_cos", (1.0 - base.ALPHA_COS) * (w_np * y_top10_intB_4dcomb).sum(axis=1) + base.ALPHA_COS * y_cos_np),
            # Part 2 (Interpretation A for reference)
            ("21_Part2_InterpA_SourceSigma_MostSigma", y_top10_intA_pure[ar_idx, idx_sig_ds]),
            ("22_Part2_InterpA_SimPlusSourceSigma_WeightedAvg", (w_np * y_top10_intA_comb).sum(axis=1)),
        ]

        for m_name, y_pred in candidates:
            s_val, p_val = base.compute_srcc_plcc(y_pred, gt_np)
            s0_b25, p0_b25 = base.compute_srcc_plcc(0.75 * pred_zs_np + 0.25 * y_pred, gt_np)
            s0_b15, _ = base.compute_srcc_plcc(0.85 * pred_zs_np + 0.15 * y_pred, gt_np)
            rows.append(
                {
                    "ckpt_tag": ckpt_tag,
                    "metanet": mn_label,
                    "dataset": ds_label,
                    "method": m_name,
                    "zs_srcc": round(zs_s, 4),
                    "ypseudo_srcc": round(s_val, 4),
                    "ypseudo_plcc": round(p_val, 4),
                    "step0_b15_srcc": round(s0_b15, 4),
                    "step0_b25_srcc": round(s0_b25, 4),
                    "step0_b25_plcc": round(p0_b25, 4),
                    "step0_b25_gain": round(s0_b25 - zs_s, 4),
                }
            )

    print_aspect_weight_sigma_diagnostics(f"{ckpt_tag} | {mn_label}", w_gal_np, w_ds_map)
    return pd.DataFrame(rows)


def main():
    t0 = time.time()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("=" * 120, flush=True)
    print(f"METANET SIGMA-DEVIATION SELECTION & TOP-10 SOURCE-SIGMA MATCHING (INTERP B) | {device}", flush=True)
    print("=" * 120, flush=True)

    nocot_evalmi_emb = torch.load(base.NOCOT_EVALMI_EMB_PT, map_location="cpu", weights_only=False)
    nocot_cross_emb = torch.load(base.NOCOT_CROSS_EMB_PT, map_location="cpu", weights_only=False)
    gal_base = torch.load(base.GALLERY_CACHE_PT, map_location="cpu", weights_only=False)
    galleries_nocot = base.build_nocot_3000_gallery(gal_base, nocot_evalmi_emb, device)

    df_train_full = pd.read_csv(f"{base.EVALMI_SPLIT_DIR}/evalmi_train_full_gen_responses_PT1.csv")
    df_train_full.columns = df_train_full.columns.str.strip()
    df_train_full = df_train_full.dropna(subset=["gt_score"]).reset_index(drop=True)
    df_train_full["image_name"] = df_train_full["image_name"].astype(str).str.strip()
    df_train_full = df_train_full[df_train_full["image_name"].isin(nocot_evalmi_emb)].reset_index(drop=True)
    image_names_32k = df_train_full["image_name"].tolist()

    # Map the 3,000 gallery items in exact gallery index order `0..2999` into `image_names_32k`
    name_to_32k_idx = {nm: i for i, nm in enumerate(image_names_32k)}
    gal_name_to_idx = galleries_nocot["gal_name_to_idx"]
    M_gal = len(gal_name_to_idx)
    gal_ordered_32k_indices = [0] * M_gal
    for nm, g_idx in gal_name_to_idx.items():
        gal_ordered_32k_indices[g_idx] = name_to_32k_idx[nm]
    gal_ordered_32k_indices_t = torch.tensor(gal_ordered_32k_indices, dtype=torch.long)

    cross_vit_cache = torch.load(base.CROSS_VIT_CACHE_PT, map_location="cpu", weights_only=False)
    aghi_800 = base.build_cross_800_nocot_data_dict(base.AGHI_NOCOT_CSV, cross_vit_cache, nocot_cross_emb)
    a20k_800 = base.build_cross_800_nocot_data_dict(base.A20K_NOCOT_CSV, cross_vit_cache, nocot_cross_emb)
    qeval_800 = base.build_cross_800_nocot_data_dict(base.QEVAL_NOCOT_CSV, cross_vit_cache, nocot_cross_emb)
    del cross_vit_cache

    eval_benchmarks = [
        (0, "AGHI-QA (800)", aghi_800, 5, 25),
        (1, "AGIQA-20K (800)", a20k_800, 5, 25),
        (2, "Q-Eval (800)", qeval_800, 5, 25),
    ]

    base.set_seed(base.SEED)
    model = base.Layer10TappedQFormer(device=device, tap_layer=base.TAP_LAYER, keep_vit=False).to(device)

    all_dfs = []
    for ep_num in (2, 6):
        ckpt_tag = f"full32k_epoch_{ep_num:02d}"
        ckpt_p = os.path.join(base.EPOCH_CKPT_DIR, f"epoch_{ep_num:02d}.pth")
        model.load_layer10_ckpt(ckpt_p)

        feat_32k_path = f"/home/ovais/QFormer_IQA_TTA/scratch/stage1_32k_features_nocot_ep{ep_num:02d}.pt"
        feat_32k = torch.load(feat_32k_path, map_location="cpu", weights_only=False)

        gal_tp = feat_32k["t_prompt"][gal_ordered_32k_indices_t].clone()
        gal_vq = feat_32k["v_qformer"][gal_ordered_32k_indices_t].clone()

        bench_feats = extract_benchmark_qformer_stage1_cached(model, eval_benchmarks, galleries_nocot, device)

        # Load saved 32K MetaNets (`00_Stage1_Full_4Loss` and `09_Stage1_MSE_Plus_Rank`)
        mn_4loss = base.CleanMetaNet(use_shared=False, use_cos_in_gate=False, hidden_dim=128, dropout=0.15, temp=0.65).to(device)
        mn_4loss.load_state_dict(
            torch.load(os.path.join(base.ABL_OUT_DIR, f"metanet_32k_full4loss_{ckpt_tag}.pth"), map_location=device, weights_only=False)
        )

        mn_mserank = base.CleanMetaNet(use_shared=False, use_cos_in_gate=False, hidden_dim=128, dropout=0.15, temp=0.65).to(device)
        mn_mserank.load_state_dict(
            torch.load(os.path.join(base.ABL_OUT_DIR, f"metanet_32k_mse_plus_rank_{ckpt_tag}.pth"), map_location=device, weights_only=False)
        )

        for mn_label, mn_obj in [("32K_4Loss_MetaNet", mn_4loss), ("32K_MSE+Rank_MetaNet", mn_mserank)]:
            df_res = evaluate_sigma_routing_and_top10_matching(
                ckpt_tag, mn_label, mn_obj, gal_tp, gal_vq, bench_feats, galleries_nocot, device
            )
            all_dfs.append(df_res)
            print(f"\n--- Results for [{ckpt_tag} | {mn_label}] ---", flush=True)
            for ds_n in ("AGHI-QA (800)", "AGIQA-20K (800)", "Q-Eval (800)"):
                sub = df_res[df_res["dataset"] == ds_n]
                print(f"\n  >> {ds_n} (ZS = {sub['zs_srcc'].iloc[0]:.4f}):", flush=True)
                print(
                    sub[
                        ["method", "ypseudo_srcc", "ypseudo_plcc", "step0_b15_srcc", "step0_b25_srcc", "step0_b25_gain"]
                    ].to_string(index=False),
                    flush=True,
                )

    df_all = pd.concat(all_dfs, ignore_index=True)
    out_csv = os.path.join(base.ABL_OUT_DIR, "ablation_metanet_sigma_selection_and_top10_sigma_match.csv")
    df_all.to_csv(out_csv, index=False)
    print(f"\n✓ Saved full Sigma-Selection & Top-10 Sigma-Matching CSV -> {out_csv} in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
