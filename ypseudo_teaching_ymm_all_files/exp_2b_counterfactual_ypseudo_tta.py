#!/home/ovais/miniconda/envs/qwen_vl/bin/python
"""
Agent 2 — Resume-Safe Fast-Tracked Experiment 2B: Surgical Counterfactual Dissection of `y_pseudo`
Resumes seamlessly from existing `exp2b_counterfactual_summary.csv` & `exp2b_counterfactual_trajectories.csv`
without re-running already-saved `(dataset, loss_mode, batch_mode, counterfactual)` rows!

Evaluated strictly on the 3 core splits:
  1) `AGHI-QA (800)`
  2) `AGIQA-20K (1320)`
  3) `Q-Eval (800)`

Counterfactuals:
  1. `C1_Real_y_pseudo`: True `y_{i,pseudo} = 0.50 * S_holistic + 0.50 * y_MG4` (1 deterministic pass)
  2. `C2_Constant_Global_Mean`: `y_i^{cf} = mean(y_pseudo)` (1 deterministic pass)
  3. `C3_Batch_Mean_Only`: `y_i^{cf} = mean_{j in batch}(y_{j,pseudo})` (1 deterministic pass)
  3b.`C3b_Batch_Mean_Plus_MM_Centered`: `mu_batch(y_pseudo) + (y_MM^(0) - mu_batch(y_MM^(0)))` (1 deterministic pass)
  3c.`C3c_Batch_Affine_Plus_MM_ZScore`: `mu_batch(y_pseudo) + sigma_batch(y_pseudo) * z_batch(y_MM^(0))` (1 deterministic pass)
  4. `C4_Within_Batch_ZScore_Plus_MM_Affine`: `mu_batch(y_MM^(0)) + sigma_batch(y_MM^(0)) * z_batch(y_pseudo)` (1 deterministic pass)
  5. `C5_Shuffled_Within_Batch`: Random permutation within each batch (2 RNG subseeds: 101, 102)
  6. `C6_Synth_Noisy_GT_IID_MatchedSRCC`: `(1 - gamma) * z(y_GT) + gamma * eps_iid` matched to y_pseudo SRCC & mean/std (2 RNG subseeds: 201, 202)
  6b.`C6b_Synth_Noisy_GT_FeatCorr_MatchedSRCC`: Same exact SRCC & mean/std, with smooth feature-space error `eps_feat` (2 RNG subseeds: 301, 302)
"""

import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["MPLCONFIGDIR"] = "/tmp/mpl_cache"

import gc
import sys
import time
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(4)

sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/scratch")
sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/scratch/ypseudo_paradox_agents/agent_2")

from train_qformer_best_of_all_v2 import (
    compute_srcc_plcc,
    EMBEDDINGS_PT,
    CROSS_EMBEDDINGS_PT,
    OUT_DIR,
)
from train_eval_metanet_full3k_ae50_softmax import (
    GALLERY_CACHE_PT,
    EVALMI_METAGATE_BUNDLE_PT,
    set_seed,
)
from eval_balanced_800_all_datasets import (
    QEVAL_FULL_CACHE_PT,
    TARGET_N,
    subsample_cached_data_dict,
)
from ablation_clean_384d_unshared_metanet import CleanMetaNet
from run_full_test_5seed_prompt_coherent_tta import (
    LightweightL10OnlyMeanPoolQFormer,
    prepare_ordered_cache_arrays,
    build_prompt_coherent_batches,
    extract_stage1_features_pureret_full,
)
from exp_2a_2c_oracle_ceiling_and_error_orthogonality import (
    run_stage2_tta_configurable,
    zscore_np,
    attach_text_feat_fixed,
)

AGENT2_DIR = "/home/ovais/QFormer_IQA_TTA/scratch/ypseudo_paradox_agents/agent_2"
os.makedirs(AGENT2_DIR, exist_ok=True)

SEED = 42
ALPHA_COS = 0.08
STEPS = (0, 1, 5, 10, 15, 20, 25)


def build_random_shuffled_batches(model, d_dict, seed=777, batch_size=64):
    prepare_ordered_cache_arrays(d_dict)
    N = len(d_dict["df"])
    perm = np.random.RandomState(seed).permutation(N).tolist()
    img_emb_ordered = d_dict["_img_emb_ordered"]
    tgt_embs_ordered = d_dict["_tgt_embs_ordered"]
    has_emb_ordered = d_dict["_has_emb_ordered"]
    prompts_ordered = d_dict["_prompts_ordered"]

    tok_batches = []
    for i0 in range(0, N, batch_size):
        idxs_list = perm[i0 : i0 + batch_size]
        idxs = torch.tensor(idxs_list, dtype=torch.long)
        prompts = [prompts_ordered[i] for i in idxs_list]
        tok_p = model.model.tokenizer(
            prompts, return_tensors="pt", padding=True, truncation=True, max_length=128
        )
        B = len(prompts)
        q_atts = torch.ones((B, 32), dtype=torch.long)
        mm_mask = torch.cat([q_atts, tok_p.attention_mask], dim=1)
        tok_batches.append({
            "idxs": idxs,
            "img_emb": img_emb_ordered[idxs],
            "input_ids": tok_p.input_ids,
            "mm_mask": mm_mask,
            "tgt_embs": tgt_embs_ordered[idxs],
            "has_emb": has_emb_ordered[idxs],
            "text_feat_fixed": None,
        })
    return tok_batches


def solve_gamma_for_target_srcc(gt_np, noise_vec, target_srcc, mu_out, std_out):
    zg = zscore_np(gt_np)
    ze = zscore_np(noise_vec)
    ze = ze - float(np.dot(ze, zg) / len(zg)) * zg
    ze = zscore_np(ze)

    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        u = (1.0 - mid) * zg + mid * ze
        sr = float(spearmanr(u, gt_np)[0])
        if sr > target_srcc:
            lo = mid
        else:
            hi = mid

    best_g = 0.5 * (lo + hi)
    best_err = 999.0
    for g_try in np.linspace(max(0.0, best_g - 0.005), min(1.0, best_g + 0.005), 201):
        u_try = (1.0 - g_try) * zg + g_try * ze
        sr_try = float(spearmanr(u_try, gt_np)[0])
        err = abs(sr_try - target_srcc)
        if err < best_err:
            best_err = err
            best_g = float(g_try)

    u_final = (1.0 - best_g) * zg + best_g * ze
    y_cf = mu_out + std_out * zscore_np(u_final)
    return y_cf.astype(np.float64), best_g


def construct_counterfactual_targets(pred_zs_np, y_pseudo_np, gt_np, tok_batches, v_qf_np, t_pr_np):
    N = len(gt_np)
    mu_ps = float(y_pseudo_np.mean())
    std_ps = float(y_pseudo_np.std() + 1e-12)
    target_srcc = float(spearmanr(y_pseudo_np, gt_np)[0])

    y_c1 = y_pseudo_np.copy()
    y_c2 = np.full(N, mu_ps, dtype=np.float64)

    y_c3 = np.zeros(N, dtype=np.float64)
    y_c3b = np.zeros(N, dtype=np.float64)
    y_c3c = np.zeros(N, dtype=np.float64)
    y_c4 = np.zeros(N, dtype=np.float64)

    for b in tok_batches:
        idx = b["idxs"].numpy()
        xb = pred_zs_np[idx]
        yb = y_pseudo_np[idx]
        mx, my = float(xb.mean()), float(yb.mean())
        sx, sy = float(xb.std()), float(yb.std())

        y_c3[idx] = my
        y_c3b[idx] = my + (xb - mx)
        if len(idx) > 1 and sx > 1e-8 and sy > 1e-8:
            y_c3c[idx] = my + sy * ((xb - mx) / sx)
            y_c4[idx] = mx + sx * ((yb - my) / sy)
        else:
            y_c3c[idx] = my
            y_c4[idx] = mx

    y_c5_list = []
    for rseed in (101, 102):
        rng5 = np.random.RandomState(rseed)
        y_shuf = np.zeros(N, dtype=np.float64)
        for b in tok_batches:
            idx = b["idxs"].numpy()
            perm_idx = rng5.permutation(len(idx))
            y_shuf[idx] = y_pseudo_np[idx[perm_idx]]
        y_c5_list.append(y_shuf)

    y_c6_list, gammas_c6 = [], []
    for rseed in (201, 202):
        rng6 = np.random.RandomState(rseed)
        eps_iid = rng6.randn(N)
        y_cf6, g6 = solve_gamma_for_target_srcc(gt_np, eps_iid, target_srcc, mu_ps, std_ps)
        y_c6_list.append(y_cf6)
        gammas_c6.append(g6)

    feat_mat = np.concatenate([v_qf_np, t_pr_np], axis=1).astype(np.float64)
    feat_mat = (feat_mat - feat_mat.mean(axis=0, keepdims=True)) / (feat_mat.std(axis=0, keepdims=True) + 1e-8)
    y_c6b_list, gammas_c6b = [], []
    for rseed in (301, 302):
        rng6b = np.random.RandomState(rseed)
        w_rand = rng6b.randn(feat_mat.shape[1])
        eps_feat = feat_mat @ w_rand
        y_cf6b, g6b = solve_gamma_for_target_srcc(gt_np, eps_feat, target_srcc, mu_ps, std_ps)
        y_c6b_list.append(y_cf6b)
        gammas_c6b.append(g6b)

    return [
        ("C1_Real_y_pseudo", [y_c1], {"gamma": np.nan}),
        ("C2_Constant_Global_Mean", [y_c2], {"gamma": np.nan}),
        ("C3_Batch_Mean_Only", [y_c3], {"gamma": np.nan}),
        ("C3b_Batch_Mean_Plus_MM_Centered", [y_c3b], {"gamma": np.nan}),
        ("C3c_Batch_Affine_Plus_MM_ZScore", [y_c3c], {"gamma": np.nan}),
        ("C4_Within_Batch_ZScore_Plus_MM_Affine", [y_c4], {"gamma": np.nan}),
        ("C5_Shuffled_Within_Batch", y_c5_list, {"gamma": np.nan}),
        ("C6_Synth_Noisy_GT_IID_MatchedSRCC", y_c6_list, {"gamma": float(np.mean(gammas_c6))}),
        ("C6b_Synth_Noisy_GT_FeatCorr_MatchedSRCC", y_c6b_list, {"gamma": float(np.mean(gammas_c6b))}),
    ]


def safe_srcc_plcc(pred, gt):
    pred = np.asarray(pred, dtype=np.float64)
    if np.std(pred) < 1e-12:
        return 0.0, 0.0
    sr, pl = compute_srcc_plcc(pred, gt)
    return (0.0 if np.isnan(sr) else float(sr)), (0.0 if np.isnan(pl) else float(pl))


def flush_2b_csvs(summary_rows, traj_rows):
    df_s = pd.DataFrame(summary_rows)
    df_s.to_csv(os.path.join(AGENT2_DIR, "exp2b_counterfactual_summary.csv"), index=False)
    df_s.to_csv(os.path.join(AGENT2_DIR, "exp2b_counterfactual_ypseudo_summary.csv"), index=False)
    pd.DataFrame(traj_rows).to_csv(
        os.path.join(AGENT2_DIR, "exp2b_counterfactual_trajectories.csv"), index=False
    )


def main():
    t0 = time.time()
    set_seed(SEED)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[Agent 2 — Resume-Safe Exp 2B Counterfactuals] Running on {device}...", flush=True)

    # Load existing rows for seamless resume
    sum_csv_path = os.path.join(AGENT2_DIR, "exp2b_counterfactual_summary.csv")
    traj_csv_path = os.path.join(AGENT2_DIR, "exp2b_counterfactual_trajectories.csv")
    summary_rows = []
    traj_rows = []
    done_keys = set()
    if os.path.exists(sum_csv_path) and os.path.exists(traj_csv_path):
        df_prev_s = pd.read_csv(sum_csv_path)
        df_prev_t = pd.read_csv(traj_csv_path)
        summary_rows = df_prev_s.to_dict("records")
        traj_rows = df_prev_t.to_dict("records")
        done_keys = {
            (str(r["dataset"]), str(r["loss_mode"]), str(r["batch_mode"]), str(r["counterfactual"]))
            for r in summary_rows
        }
        print(f"✓ Resuming with {len(done_keys)} already-saved counterfactual rows!", flush=True)

    emb_dict = torch.load(EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    cross_emb_dict = torch.load(CROSS_EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    merged_emb = {**emb_dict, **cross_emb_dict}
    galleries = torch.load(GALLERY_CACHE_PT, map_location=device, weights_only=False)

    bundle = torch.load(EVALMI_METAGATE_BUNDLE_PT, map_location="cpu", weights_only=False)
    aghi_800 = bundle["aghi_data"]
    a20k_1320 = bundle["a20k_data"]
    del bundle
    gc.collect()

    qeval800_local_pt = os.path.join(AGENT2_DIR, "_qeval800_subsampled.pt")
    if os.path.exists(qeval800_local_pt):
        qeval_800 = torch.load(qeval800_local_pt, map_location="cpu", weights_only=False)
    else:
        qeval_full = torch.load(QEVAL_FULL_CACHE_PT, map_location="cpu", weights_only=False)
        rng_qeval = np.random.RandomState(SEED)
        qeval_idx800 = np.sort(rng_qeval.choice(len(qeval_full["df"]), size=TARGET_N, replace=False))
        qeval_800 = subsample_cached_data_dict(qeval_full, qeval_idx800, batch_size=64)
        del qeval_full
        gc.collect()

    datasets = [
        (0, "AGHI-QA (800)", aghi_800),
        (1, "AGIQA-20K (1320)", a20k_1320),
        (2, "Q-Eval (800)", qeval_800),
    ]
    for _, _, d_sp in datasets:
        prepare_ordered_cache_arrays(d_sp)

    qf_ckpt = os.path.join(OUT_DIR, "qformer_l10only_meanpool_seq.pth")
    mn_ckpt = os.path.join(OUT_DIR, "metanet_clean_pureret_with_ycos_384d.pth")

    model = LightweightL10OnlyMeanPoolQFormer(device=device, tap_deep=10).to(device)
    model.load_state_dict(torch.load(qf_ckpt, map_location=device, weights_only=False))
    model.eval()

    meta_net = CleanMetaNet(use_shared=False, use_cos_in_gate=False, hidden_dim=128, dropout=0.15, temp=0.65).to(device)
    meta_net.load_state_dict(torch.load(mn_ckpt, map_location=device, weights_only=False))
    meta_net.eval()

    for ds_idx, ds_name, d_sp in datasets:
        t_ds = time.time()
        N = len(d_sp["df"])
        gt_np = d_sp["gt"].numpy().astype(np.float64)

        tok_pc = build_prompt_coherent_batches(model, d_sp, seed=SEED, ds_idx=ds_idx, max_batch_size=64)
        stage1_out = extract_stage1_features_pureret_full(model, d_sp, tok_pc, merged_emb, galleries, device)

        qdesc_all = d_sp["df"]["quality_desc"].fillna("").astype(str).tolist()
        _, tfeat_qdesc, _ = model.encode_text_batch(qdesc_all)
        tfeat_qdesc_cpu = tfeat_qdesc.cpu()

        tok_rand = build_random_shuffled_batches(model, d_sp, seed=777 + ds_idx, batch_size=64)
        attach_text_feat_fixed(d_sp, tok_rand, tfeat_qdesc_cpu)

        with torch.no_grad():
            w_list, ycos_list = [], []
            for i0 in range(0, N, 512):
                wb, _, _, _, _, ycb = meta_net(
                    stage1_out["t_prompt"][i0 : i0 + 512].to(device),
                    stage1_out["v_qformer"][i0 : i0 + 512].to(device),
                )
                w_list.append(wb.cpu())
                ycos_list.append(ycb.cpu())
            w_cpu = torch.cat(w_list, dim=0)
            y_cos_np = torch.cat(ycos_list, dim=0).numpy()

        s1_np = stage1_out["S1_pt_gen"].numpy()
        y_ret_gated_np = (w_cpu * stage1_out["y_ret_ae50_full"]).sum(dim=-1).numpy()
        y_mg4_np = (1.0 - ALPHA_COS) * y_ret_gated_np + ALPHA_COS * y_cos_np
        y_pseudo_np = (0.50 * s1_np + 0.50 * y_mg4_np).astype(np.float64)
        pred_zs_np = stage1_out["pred_zs"].numpy().astype(np.float64)
        v_qf_np = stage1_out["v_qformer"].numpy()
        t_pr_np = stage1_out["t_prompt"].numpy()

        zs_srcc, zs_plcc = safe_srcc_plcc(pred_zs_np, gt_np)
        ps_srcc, ps_plcc = safe_srcc_plcc(y_pseudo_np, gt_np)

        print(f"\n==================== {ds_name} (N={N}, ZS={zs_srcc:.4f}, y_pseudo={ps_srcc:.4f}) ====================", flush=True)

        full4_subset = (
            None
            if ds_name == "AGIQA-20K (1320)"
            else {
                "C1_Real_y_pseudo",
                "C6_Synth_Noisy_GT_IID_MatchedSRCC",
                "C6b_Synth_Noisy_GT_FeatCorr_MatchedSRCC",
            }
        )
        configs = [
            # 1) Primary Mandate: Only_L_Prior_MSE under PromptCoherent across all 9 counterfactuals
            ("Only_L_Prior_MSE", (0.0, 0.0, 0.40, 0.0), "PromptCoherent", tok_pc, None),
            # 2) Batch-Coherence Control: Only_L_Prior_MSE under RandomShuffled on C1, C3, C3b, C4
            (
                "Only_L_Prior_MSE",
                (0.0, 0.0, 0.40, 0.0),
                "RandomShuffled",
                tok_rand,
                {
                    "C1_Real_y_pseudo",
                    "C3_Batch_Mean_Only",
                    "C3b_Batch_Mean_Plus_MM_Centered",
                    "C4_Within_Batch_ZScore_Plus_MM_Affine",
                },
            ),
            # 3) Full 4-Loss Pipeline Check (all 9 counterfactuals on AGIQA-20K, C1/C6/C6b on AGHI-QA & Q-Eval)
            ("Full_4Loss", (1.0, 0.20, 0.40, 0.15), "PromptCoherent", tok_pc, full4_subset),
        ]

        for loss_mode, lweights, bmode, tbatches, subset_filter in configs:
            cf_specs = construct_counterfactual_targets(
                pred_zs_np, y_pseudo_np, gt_np, tbatches, v_qf_np, t_pr_np
            )
            for cf_name, y_cf_list, meta_info in cf_specs:
                if subset_filter is not None and cf_name not in subset_filter:
                    continue
                key = (ds_name, loss_mode, bmode, cf_name)
                if key in done_keys:
                    print(f"  [SKIP DONE] {key}", flush=True)
                    continue

                t_cf = time.time()
                cf_srccs, cf_plccs = [], []
                pure_sr_by_s = {s: [] for s in STEPS}
                pure_pl_by_s = {s: [] for s in STEPS}
                bcf_sr_by_s = {s: [] for s in STEPS}
                breal_sr_by_s = {s: [] for s in STEPS}
                snr_sig_s20, snr_noi_s20 = [], []

                for y_cf_arr in y_cf_list:
                    cs, cp = safe_srcc_plcc(y_cf_arr, gt_np)
                    cf_srccs.append(cs)
                    cf_plccs.append(cp)

                    pure_dict = run_stage2_tta_configurable(
                        model, meta_net, stage1_out, w_cpu, y_cf_arr, N, tbatches, device,
                        weights=lweights, max_step=25, lr=1e-3
                    )

                    delta_s20 = pure_dict[20] - pred_zs_np
                    if np.std(delta_s20) > 1e-10:
                        zx, zg = zscore_np(pred_zs_np), zscore_np(gt_np)
                        zcf = zscore_np(y_cf_arr) if np.std(y_cf_arr) > 1e-10 else np.zeros_like(zg)
                        snr_sig_s20.append(float(pearsonr(delta_s20, zg - zx)[0]))
                        snr_noi_s20.append(float(pearsonr(delta_s20, zcf - zg)[0]) if np.std(zcf - zg) > 1e-10 else 0.0)
                    else:
                        snr_sig_s20.append(0.0)
                        snr_noi_s20.append(0.0)

                    for s in STEPS:
                        p_pure = pure_dict[s]
                        p_bcf = 0.75 * p_pure + 0.25 * y_cf_arr
                        p_breal = 0.75 * p_pure + 0.25 * y_pseudo_np

                        sp, plp = safe_srcc_plcc(p_pure, gt_np)
                        sbc, _ = safe_srcc_plcc(p_bcf, gt_np)
                        sbr, _ = safe_srcc_plcc(p_breal, gt_np)

                        pure_sr_by_s[s].append(sp)
                        pure_pl_by_s[s].append(plp)
                        bcf_sr_by_s[s].append(sbc)
                        breal_sr_by_s[s].append(sbr)

                mean_pure_sr = {s: float(np.mean(pure_sr_by_s[s])) for s in STEPS}
                mean_pure_pl = {s: float(np.mean(pure_pl_by_s[s])) for s in STEPS}
                mean_bcf_sr = {s: float(np.mean(bcf_sr_by_s[s])) for s in STEPS}
                mean_breal_sr = {s: float(np.mean(breal_sr_by_s[s])) for s in STEPS}

                for s in STEPS:
                    traj_rows.append({
                        "dataset": ds_name,
                        "loss_mode": loss_mode,
                        "batch_mode": bmode,
                        "counterfactual": cf_name,
                        "step": s,
                        "y_cf_srcc": float(np.mean(cf_srccs)),
                        "pure_b00_srcc": mean_pure_sr[s],
                        "pure_b00_plcc": mean_pure_pl[s],
                        "blend_cf_b25_srcc": mean_bcf_sr[s],
                        "blend_real_b25_srcc": mean_breal_sr[s],
                    })

                tta_steps = (1, 5, 10, 15, 20, 25)
                best_pure_s = max(tta_steps, key=lambda s: mean_pure_sr[s])
                best_bcf_s = max(tta_steps, key=lambda s: mean_bcf_sr[s])
                best_breal_s = max(tta_steps, key=lambda s: mean_breal_sr[s])

                row_sum = {
                    "dataset": ds_name,
                    "N": N,
                    "loss_mode": loss_mode,
                    "batch_mode": bmode,
                    "counterfactual": cf_name,
                    "n_subseeds": len(y_cf_list),
                    "gamma_noise": meta_info["gamma"],
                    "zs_srcc": zs_srcc,
                    "zs_plcc": zs_plcc,
                    "real_ypseudo_srcc": ps_srcc,
                    "y_cf_srcc": float(np.mean(cf_srccs)),
                    "y_cf_plcc": float(np.mean(cf_plccs)),
                    "pure_s05_srcc": mean_pure_sr[5],
                    "pure_s10_srcc": mean_pure_sr[10],
                    "pure_s20_srcc": mean_pure_sr[20],
                    "pure_s25_srcc": mean_pure_sr[25],
                    "pure_best_srcc": mean_pure_sr[best_pure_s],
                    "pure_best_step": best_pure_s,
                    "delta_pure_s20_vs_zs": mean_pure_sr[20] - zs_srcc,
                    "delta_pure_best_vs_zs": mean_pure_sr[best_pure_s] - zs_srcc,
                    "blend_cf_b25_s00_srcc": mean_bcf_sr[0],
                    "blend_cf_b25_s20_srcc": mean_bcf_sr[20],
                    "blend_cf_b25_s25_srcc": mean_bcf_sr[25],
                    "blend_cf_b25_best_srcc": mean_bcf_sr[best_bcf_s],
                    "blend_cf_b25_best_step": best_bcf_s,
                    "delta_blend_cf_s20_vs_s00": mean_bcf_sr[20] - mean_bcf_sr[0],
                    "delta_blend_cf_s20_vs_zs": mean_bcf_sr[20] - zs_srcc,
                    "blend_real_b25_s00_srcc": mean_breal_sr[0],
                    "blend_real_b25_s20_srcc": mean_breal_sr[20],
                    "blend_real_b25_best_srcc": mean_breal_sr[best_breal_s],
                    "delta_s20_corr_true_signal": float(np.mean(snr_sig_s20)),
                    "delta_s20_corr_cf_noise": float(np.mean(snr_noi_s20)),
                }
                summary_rows.append(row_sum)
                done_keys.add(key)

                print(
                    f"  [{loss_mode:<16} | {bmode:<14} | {cf_name:<39}] y_cf={np.mean(cf_srccs):.4f} | "
                    f"Pure: S05={mean_pure_sr[5]:.4f}, S20={mean_pure_sr[20]:.4f}({mean_pure_sr[20]-zs_srcc:+.4f}), "
                    f"Best={mean_pure_sr[best_pure_s]:.4f}@S{best_pure_s:02d} | "
                    f"B25(cf): S00={mean_bcf_sr[0]:.4f}->S20={mean_bcf_sr[20]:.4f} | "
                    f"Sig/NoiCorr={np.mean(snr_sig_s20):+.3f}/{np.mean(snr_noi_s20):+.3f} [{time.time()-t_cf:.1f}s]",
                    flush=True,
                )
                flush_2b_csvs(summary_rows, traj_rows)

        print(f"  ✓ Finished {ds_name} ({time.time() - t_ds:.1f}s).", flush=True)

    print(f"\n✓ Completed ALL Exp 2B Counterfactual runs in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
