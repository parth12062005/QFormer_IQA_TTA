#!/home/ovais/miniconda/envs/qwen_vl/bin/python
"""
Experiments 4B & 4C (Fast-Track, <1.6 GiB VRAM Safe, Zero Redundant Runs) —
  Runs on the 4 core OOD splits: `AGIQA-20K (1320)`, `Q-Eval (800)`, `AGHI-QA (800)`, `HPDv2 (800)`
  with `EVAL_STEPS = (0, 1, 5, 10, 15, 20)` (`max_step = 20`) and incremental CSV saving after EVERY dataset!

  - Exp 4B: Crisp head-to-head (`seed=42`) across `PromptCoherent_BS64`, `RandomShuffled_BS64`,
            `Sequential_BS64`, `RandomShuffled_BS8`, and `RandomShuffled_BS4` on
            `07_Only_PriorMSE` and `00_Full_4Loss` (plus `01_LOO_NoDesc10` on `PromptCoherent_BS64` vs `RandomShuffled_BS64`).
  - Exp 4C: Full 6-target `y_pseudo` branch decomposition inside `L_Prior-MSE`
            (`Only_S_holistic`, `Only_y_MG4`, `Only_y_ret_AE50`, `Only_y_cos`, `Locked_y_pseudo_50_50`,
            `HistAnchored_80ZS_20yPseudo`) + Step-0 Oracle gradient cosines in R^24576 under both
            `PromptCoherent_BS64` and `RandomShuffled_BS64` (reusing exact `T5_Locked_y_pseudo_50_50` trajectories from Exp 4B).
"""

import os
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["MPLCONFIGDIR"] = "/tmp/mpl_cache"

import sys
import time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

torch.set_num_threads(4)

sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/scratch")
sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/scratch/ypseudo_paradox_agents/agent_4")

from train_qformer_best_of_all_v2 import EMBEDDINGS_PT, CROSS_EMBEDDINGS_PT
from train_eval_metanet_full3k_ae50_softmax import (
    GALLERY_CACHE_PT,
    EVALMI_METAGATE_BUNDLE_PT,
    HPD_FEATURES_CACHE_PT,
)
from eval_balanced_800_all_datasets import (
    QEVAL_FULL_CACHE_PT,
    subsample_cached_data_dict,
    prepare_hpd_800_split,
)
from eval_hpd_benchmark import HPD_CSV
from run_full_test_5seed_prompt_coherent_tta import prepare_ordered_cache_arrays
from run_full_test_5seed_loo_and_single_loss_ablations import build_fast_hpd_pair_indexer

from agent4_utils import (
    AGENT4_DIR,
    BETA_UNIV,
    AMP_GRAD_SCALE,
    PairwiseRankingLoss,
    compute_srcc_plcc,
    set_seed,
    load_seed42_models,
    build_batches_by_mode,
    extract_stage1_all_signals,
    run_tta_with_custom_target,
    choose_adaptive_micro_bs,
    forward_cached_batch_fast,
)

EVAL_STEPS = (0, 1, 5, 10, 15, 20)


def choose_safe_micro_bs(device):
    return choose_adaptive_micro_bs(device)


def load_ood4_datasets_and_embeddings():
    emb_evalmi = torch.load(EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    emb_cross = torch.load(CROSS_EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    merged_emb = {**emb_evalmi, **emb_cross}
    galleries = torch.load(GALLERY_CACHE_PT, map_location="cpu", weights_only=False)

    bundle = torch.load(EVALMI_METAGATE_BUNDLE_PT, map_location="cpu", weights_only=False)
    train_imgs = set(bundle["train_data"]["df"]["image_name"].astype(str).str.strip().tolist())
    aghi_800 = bundle["aghi_data"]
    a20k_1320 = bundle["a20k_data"]
    del bundle

    qeval_full = torch.load(QEVAL_FULL_CACHE_PT, map_location="cpu", weights_only=False)
    rng_qeval = np.random.RandomState(42)
    qeval_idx800 = np.sort(rng_qeval.choice(len(qeval_full["df"]), size=800, replace=False))
    qeval_800 = subsample_cached_data_dict(qeval_full, qeval_idx800, batch_size=64)
    del qeval_full

    hpd_full = torch.load(HPD_FEATURES_CACHE_PT, map_location="cpu", weights_only=False)
    df_pairs_full = pd.read_csv(HPD_CSV)
    df_pairs_full.columns = df_pairs_full.columns.str.strip()
    hpd_800, df_pairs_hpd800 = prepare_hpd_800_split(hpd_full, df_pairs_full, seed=42)
    del hpd_full

    datasets = {
        "AGIQA-20K (1320)": {
            "d_dict": a20k_1320,
            "mask_self": False,
            "ds_idx": 1,
            "fast_pair_fn": None,
        },
        "Q-Eval (800)": {
            "d_dict": qeval_800,
            "mask_self": False,
            "ds_idx": 3,
            "fast_pair_fn": None,
        },
        "AGHI-QA (800)": {
            "d_dict": aghi_800,
            "mask_self": False,
            "ds_idx": 0,
            "fast_pair_fn": None,
        },
        "HPDv2 (800)": {
            "d_dict": hpd_800,
            "mask_self": False,
            "ds_idx": 4,
            "fast_pair_fn": build_fast_hpd_pair_indexer(df_pairs_hpd800, hpd_800),
        },
    }

    for name, info in datasets.items():
        sp_imgs = set(info["d_dict"]["df"]["image_name"].astype(str).str.strip().tolist())
        overlap = len(train_imgs.intersection(sp_imgs))
        assert overlap == 0, f"LEAKAGE DETECTED on {name}: {overlap} images overlap with EvalMI-Train!"
        prepare_ordered_cache_arrays(info["d_dict"])

    return merged_emb, galleries, datasets


def compute_step0_all_targets_oracle_cosines(model, s1, tok_batches, targets_4c, device, micro_bs=64):
    """
    Computes exact Step-0 R^24576 Oracle gradient cosines for ALL 6 in-loop targets in ONE pass
    over `tok_batches` (reusing the exact same zero-shot forward graph & Oracle gradients).
    """
    for p in model.parameters():
        p.requires_grad_(False)
    model.model.query_tokens.requires_grad_(True)
    model.eval()
    q_param = model.model.query_tokens
    rank_loss_fn = PairwiseRankingLoss(margin=0.025)

    gt_t = s1["gt_t"]
    tgt_tensors = {
        t_name: torch.from_numpy(np.asarray(y_np, dtype=np.float32))
        for t_name, y_np in targets_4c
    }
    t_names = [t_name for t_name, _ in targets_4c]

    acc = {t_name: {"orc": [], "mse": [], "rnk": [], "jeta": []} for t_name in t_names}
    b_weights = []

    for b in tok_batches:
        idxs_cpu = b["idxs"]
        B = len(idxs_cpu)
        img_emb_all = b["img_emb"]
        input_ids_all = b["input_ids"]
        mm_mask_all = b["mm_mask"]
        gt_b = gt_t[idxs_cpu].to(device, non_blocking=True)
        yt_b_dict = {tn: tgt_tensors[tn][idxs_cpu].to(device, non_blocking=True) for tn in t_names}

        g_pri_dict = {tn: torch.zeros(24576, dtype=torch.float32, device=device) for tn in t_names}
        g_mse = torch.zeros(24576, dtype=torch.float32, device=device)
        g_rnk = torch.zeros(24576, dtype=torch.float32, device=device)

        if B <= micro_bs:
            out_m = forward_cached_batch_fast(
                model,
                img_emb_all.to(device, dtype=torch.float32, non_blocking=True),
                input_ids_all.to(device, non_blocking=True),
                mm_mask_all.to(device, non_blocking=True),
                need_l10=False,
                need_itc=False,
            )
            pm_m = out_m["pred_mm"]
            pred_det = pm_m.detach()

            z_var = pred_det.clone().requires_grad_(True)
            c_pri_dict = {
                tn: torch.autograd.grad(F.mse_loss(z_var, yt_b_dict[tn]), z_var, retain_graph=True)[0].detach()
                for tn in t_names
            }
            c_mse = torch.autograd.grad(F.mse_loss(z_var, gt_b), z_var, retain_graph=True)[0].detach()
            if B >= 2:
                l_rnk = rank_loss_fn(z_var, gt_b)
                c_rnk = (
                    torch.autograd.grad(l_rnk, z_var, retain_graph=False)[0].detach()
                    if l_rnk.requires_grad
                    else torch.zeros_like(c_mse)
                )
            else:
                c_rnk = torch.zeros_like(c_mse)

            for tn in t_names:
                g_pri_dict[tn] = (
                    torch.autograd.grad((pm_m * (AMP_GRAD_SCALE * c_pri_dict[tn])).sum(), q_param, retain_graph=True)[0]
                    .detach()
                    .float()
                    .flatten()
                    / AMP_GRAD_SCALE
                )
            need_r = bool(c_rnk.abs().sum() > 0)
            g_mse = (
                torch.autograd.grad((pm_m * (AMP_GRAD_SCALE * c_mse)).sum(), q_param, retain_graph=need_r)[0]
                .detach()
                .float()
                .flatten()
                / AMP_GRAD_SCALE
            )
            if need_r:
                g_rnk = (
                    torch.autograd.grad((pm_m * (AMP_GRAD_SCALE * c_rnk)).sum(), q_param, retain_graph=False)[0]
                    .detach()
                    .float()
                    .flatten()
                    / AMP_GRAD_SCALE
                )
        else:
            pred_det = torch.zeros(B, dtype=torch.float32, device=device)
            with torch.no_grad():
                for m0 in range(0, B, micro_bs):
                    m1 = min(m0 + micro_bs, B)
                    out0 = forward_cached_batch_fast(
                        model,
                        img_emb_all[m0:m1].to(device, dtype=torch.float32, non_blocking=True),
                        input_ids_all[m0:m1].to(device, non_blocking=True),
                        mm_mask_all[m0:m1].to(device, non_blocking=True),
                        need_l10=False,
                        need_itc=False,
                    )
                    pred_det[m0:m1] = out0["pred_mm"]

            z_var = pred_det.clone().requires_grad_(True)
            c_pri_dict = {
                tn: torch.autograd.grad(F.mse_loss(z_var, yt_b_dict[tn]), z_var, retain_graph=True)[0].detach()
                for tn in t_names
            }
            c_mse = torch.autograd.grad(F.mse_loss(z_var, gt_b), z_var, retain_graph=True)[0].detach()
            if B >= 2:
                l_rnk = rank_loss_fn(z_var, gt_b)
                c_rnk = (
                    torch.autograd.grad(l_rnk, z_var, retain_graph=False)[0].detach()
                    if l_rnk.requires_grad
                    else torch.zeros_like(c_mse)
                )
            else:
                c_rnk = torch.zeros_like(c_mse)

            for m0 in range(0, B, micro_bs):
                m1 = min(m0 + micro_bs, B)
                out_m = forward_cached_batch_fast(
                    model,
                    img_emb_all[m0:m1].to(device, dtype=torch.float32, non_blocking=True),
                    input_ids_all[m0:m1].to(device, non_blocking=True),
                    mm_mask_all[m0:m1].to(device, non_blocking=True),
                    need_l10=False,
                    need_itc=False,
                )
                pm_m = out_m["pred_mm"]
                for tn in t_names:
                    g_pri_dict[tn] += (
                        torch.autograd.grad(
                            (pm_m * (AMP_GRAD_SCALE * c_pri_dict[tn][m0:m1])).sum(), q_param, retain_graph=True
                        )[0]
                        .detach()
                        .float()
                        .flatten()
                        / AMP_GRAD_SCALE
                    )
                need_r = bool(c_rnk[m0:m1].abs().sum() > 0)
                g_mse += (
                    torch.autograd.grad(
                        (pm_m * (AMP_GRAD_SCALE * c_mse[m0:m1])).sum(), q_param, retain_graph=need_r
                    )[0]
                    .detach()
                    .float()
                    .flatten()
                    / AMP_GRAD_SCALE
                )
                if need_r:
                    g_rnk += (
                        torch.autograd.grad(
                            (pm_m * (AMP_GRAD_SCALE * c_rnk[m0:m1])).sum(), q_param, retain_graph=False
                        )[0]
                        .detach()
                        .float()
                        .flatten()
                        / AMP_GRAD_SCALE
                    )

        g_orc = g_mse + 0.5 * g_rnk

        def _c(a, b_vec):
            na, nb = float(torch.norm(a)), float(torch.norm(b_vec))
            return float(torch.dot(a, b_vec) / (na * nb)) if (na > 1e-12 and nb > 1e-12) else 0.0

        for tn in t_names:
            gp = g_pri_dict[tn]
            acc[tn]["orc"].append(_c(gp, g_orc))
            acc[tn]["mse"].append(_c(gp, g_mse))
            acc[tn]["rnk"].append(_c(gp, g_rnk))
            acc[tn]["jeta"].append(float(torch.norm(g_mse - gp)))
        b_weights.append(float(B))

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    w = np.array(b_weights)
    return {
        tn: {
            "step0_cos_Prior_vs_GTOracle": float(np.average(acc[tn]["orc"], weights=w)),
            "step0_cos_Prior_vs_GTMSE": float(np.average(acc[tn]["mse"], weights=w)),
            "step0_cos_Prior_vs_GTRank": float(np.average(acc[tn]["rnk"], weights=w)),
            "step0_norm_JacEta_TeacherNoise": float(np.average(acc[tn]["jeta"], weights=w)),
        }
        for tn in t_names
    }


def evaluate_prompt_coherence_stats(d_dict, tok_batches):
    prompts_ord = d_dict["_prompts_ordered"]
    shares, uniq_ratios, b_sizes = [], [], []
    for b in tok_batches:
        idxs = b["idxs"].tolist()
        B = len(idxs)
        ps = [prompts_ord[i].strip() for i in idxs]
        counts = pd.Series(ps).value_counts()
        shares.append(float(counts.iloc[0] / B))
        uniq_ratios.append(float(len(counts) / B))
        b_sizes.append(float(B))
    w = np.array(b_sizes)
    return float(np.average(uniq_ratios, weights=w)), float(np.average(shares, weights=w))


def main():
    t0 = time.time()
    set_seed(42)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[Agent 4 | Exp 4B & 4C Fast-Track] Running Batching Interaction + y_pseudo Decomposition on {device}", flush=True)

    model, meta_net = load_seed42_models(device)
    merged_emb, galleries, datasets = load_ood4_datasets_and_embeddings()

    ood_4_splits = [
        "AGIQA-20K (1320)",
        "Q-Eval (800)",
        "AGHI-QA (800)",
        "HPDv2 (800)",
    ]

    exp4b_rows = []
    exp4c_rows = []
    exp4c_cos_rows = []

    p_4b_main = os.path.join(AGENT4_DIR, "exp4b_batching_prompt_coherent_vs_shuffled.csv")
    p_4b_sum = os.path.join(AGENT4_DIR, "exp4b_batching_interaction_summary.csv")
    p_4c_main = os.path.join(AGENT4_DIR, "exp4c_ypseudo_decomposition_audit.csv")
    p_4c = os.path.join(AGENT4_DIR, "exp4c_ypseudo_decomposition.csv")
    p_4c_cos = os.path.join(AGENT4_DIR, "exp4c_ypseudo_step0_oracle_cosines.csv")

    def flush_4b():
        df_4b = pd.DataFrame(exp4b_rows)
        df_4b.to_csv(p_4b_main, index=False)
        df_4b.to_csv(p_4b_sum, index=False)

    def flush_4c():
        if exp4c_cos_rows:
            pd.DataFrame(exp4c_cos_rows).to_csv(p_4c_cos, index=False)
        if exp4c_rows:
            df_4c = pd.DataFrame(exp4c_rows)
            df_4c.to_csv(p_4c_main, index=False)
            df_4c.to_csv(p_4c, index=False)

    for ds_name in ood_4_splits:
        t_ds = time.time()
        m_bs = choose_safe_micro_bs(device)
        info = datasets[ds_name]
        d_dict = info["d_dict"]
        ds_idx = info["ds_idx"]
        fast_pair_fn = info["fast_pair_fn"]

        s1 = extract_stage1_all_signals(
            model, meta_net, d_dict, merged_emb, galleries, device, ds_idx=ds_idx, mask_self=info["mask_self"]
        )
        gt_np = s1["gt_np"]
        mm_zs_np = s1["pred_zs_np"]
        y_prior_np = s1["y_prior_np"]

        zs_srcc, zs_plcc = compute_srcc_plcc(mm_zs_np, gt_np)
        zs_pair = fast_pair_fn(mm_zs_np) if fast_pair_fn is not None else np.nan
        zs_mse = float(np.mean((mm_zs_np - gt_np) ** 2))

        tok_pc42 = s1["tok_pc_seed42"]
        tok_rd42 = build_batches_by_mode(model, d_dict, mode="random", seed=42, ds_idx=ds_idx, batch_size=64)
        tok_sq42 = build_batches_by_mode(model, d_dict, mode="sequential", seed=42, ds_idx=ds_idx, batch_size=64)
        tok_b16 = build_batches_by_mode(model, d_dict, mode="random", seed=42, ds_idx=ds_idx, batch_size=16)

        batch_configs = [
            ("PromptCoherent_BS64", "prompt_coherent", 64, tok_pc42, [
                ("07_Only_PriorMSE", 0.00, 0.00, 0.40, 0.00),
                ("01_LOO_NoDesc10",  0.00, 0.20, 0.40, 0.15),
                ("00_Full_4Loss",    1.00, 0.20, 0.40, 0.15),
            ]),
            ("RandomShuffled_BS64", "random", 64, tok_rd42, [
                ("07_Only_PriorMSE", 0.00, 0.00, 0.40, 0.00),
                ("01_LOO_NoDesc10",  0.00, 0.20, 0.40, 0.15),
                ("00_Full_4Loss",    1.00, 0.20, 0.40, 0.15),
            ]),
            ("Sequential_BS64", "sequential", 64, tok_sq42, [
                ("07_Only_PriorMSE", 0.00, 0.00, 0.40, 0.00),
                ("00_Full_4Loss",    1.00, 0.20, 0.40, 0.15),
            ]),
            ("RandomShuffled_BS16", "random", 16, tok_b16, [
                ("07_Only_PriorMSE", 0.00, 0.00, 0.40, 0.00),
                ("00_Full_4Loss",    1.00, 0.20, 0.40, 0.15),
            ]),
        ]

        cached_t5 = {}
        print(f"\n=== [{ds_name} | micro_bs={m_bs}] Exp 4B: Running {len(batch_configs)} batching configs ===", flush=True)
        for b_label, b_mode, b_sz, tok_b, var_list in batch_configs:
            uniq_p_ratio, top_p_share = evaluate_prompt_coherence_stats(d_dict, tok_b)

            for v_name, w_d10, w_itc, w_pri, w_cos in var_list:
                t_cfg = time.time()
                pure_by_s = run_tta_with_custom_target(
                    model,
                    meta_net,
                    s1["w_cpu"],
                    y_prior_np,
                    s1["t_prompt_cpu"],
                    s1["N"],
                    tok_b,
                    w_d10,
                    w_itc,
                    w_pri,
                    w_cos,
                    device,
                    eval_steps=EVAL_STEPS,
                    lr=1e-3,
                    micro_bs=m_bs,
                )
                if b_label in ("PromptCoherent_BS64", "RandomShuffled_BS64") and v_name in ("07_Only_PriorMSE", "00_Full_4Loss"):
                    cached_t5[(b_label, v_name)] = pure_by_s

                for s in EVAL_STEPS:
                    p_np = pure_by_s[s]
                    b_np = (1.0 - BETA_UNIV) * p_np + BETA_UNIV * y_prior_np
                    p_srcc, p_plcc = compute_srcc_plcc(p_np, gt_np)
                    b_srcc, b_plcc = compute_srcc_plcc(b_np, gt_np)
                    p_pair = fast_pair_fn(p_np) if fast_pair_fn is not None else np.nan
                    b_pair = fast_pair_fn(b_np) if fast_pair_fn is not None else np.nan
                    p_mse = float(np.mean((p_np - gt_np) ** 2))

                    exp4b_rows.append({
                        "dataset": ds_name,
                        "batch_regime": b_label,
                        "batch_mode": b_mode,
                        "batch_size": b_sz,
                        "uniq_prompt_ratio": uniq_p_ratio,
                        "top_prompt_share": top_p_share,
                        "variant": v_name,
                        "step": s,
                        "pure_srcc": float(p_srcc),
                        "pure_plcc": float(p_plcc),
                        "pure_pair_acc": float(p_pair) if not np.isnan(p_pair) else np.nan,
                        "pure_mse_gt": p_mse,
                        "pure_gain_srcc": float(p_srcc - zs_srcc),
                        "pure_gain_pair_acc": float(p_pair - zs_pair) if not np.isnan(p_pair) else np.nan,
                        "blend_srcc": float(b_srcc),
                        "blend_plcc": float(b_plcc),
                        "blend_pair_acc": float(b_pair) if not np.isnan(b_pair) else np.nan,
                        "blend_gain_srcc": float(b_srcc - zs_srcc),
                        "blend_gain_pair_acc": float(b_pair - zs_pair) if not np.isnan(b_pair) else np.nan,
                    })
                flush_4b()
                s20_p = exp4b_rows[-1]["pure_srcc"]
                s20_b = exp4b_rows[-1]["blend_srcc"]
                print(
                    f"  [Exp4B | {b_label} | {v_name}] Step20 Pure={s20_p:.4f} ({s20_p - zs_srcc:+.4f}), "
                    f"Blend={s20_b:.4f} ({s20_b - zs_srcc:+.4f}) [{time.time() - t_cfg:.1f}s]",
                    flush=True,
                )

        targets_4c = [
            ("T1_Only_S_holistic",             s1["s1_np"]),
            ("T2_Only_y_MG4_092Ret_008Cos",    s1["y_mg4_np"]),
            ("T3_Only_y_ret_AE50_Pure",        s1["y_ret_gated_np"]),
            ("T4_Only_y_cos_128D",             s1["y_cos_np"]),
            ("T5_Locked_y_pseudo_50_50",       y_prior_np),
            ("T6_HistAnchored_80ZS_20yPseudo", 0.80 * mm_zs_np + 0.20 * y_prior_np),
        ]

        print(f"=== [{ds_name} | micro_bs={m_bs}] Exp 4C: Running {len(targets_4c)} in-loop targets ===", flush=True)
        cos_pc_all = compute_step0_all_targets_oracle_cosines(model, s1, tok_pc42, targets_4c, device, micro_bs=m_bs)
        cos_rd_all = compute_step0_all_targets_oracle_cosines(model, s1, tok_rd42, targets_4c, device, micro_bs=m_bs)
        for t_name, y_tgt_np in targets_4c:
            t_srcc, t_plcc = compute_srcc_plcc(y_tgt_np, gt_np)
            t_pair = fast_pair_fn(y_tgt_np) if fast_pair_fn is not None else np.nan
            t_mse = float(np.mean((y_tgt_np - gt_np) ** 2))
            t_bias = float(np.mean(y_tgt_np - gt_np))

            cos_pc = cos_pc_all[t_name]
            cos_rd = cos_rd_all[t_name]
            exp4c_cos_rows.append({
                "dataset": ds_name,
                "inloop_target": t_name,
                "target_srcc": float(t_srcc),
                "target_plcc": float(t_plcc),
                "target_pair_acc": float(t_pair) if not np.isnan(t_pair) else np.nan,
                "delta_target_srcc_vs_yMM": float(t_srcc - zs_srcc),
                "target_mse_gt": t_mse,
                "delta_mse_yMM_minus_target": float(zs_mse - t_mse),
                "target_mean_bias": t_bias,
                "PC_BS64_cos_Prior_vs_GTOracle_s0": cos_pc["step0_cos_Prior_vs_GTOracle"],
                "PC_BS64_cos_Prior_vs_GTMSE_s0": cos_pc["step0_cos_Prior_vs_GTMSE"],
                "PC_BS64_cos_Prior_vs_GTRank_s0": cos_pc["step0_cos_Prior_vs_GTRank"],
                "PC_BS64_norm_JacEta_s0": cos_pc["step0_norm_JacEta_TeacherNoise"],
                "Rand_BS64_cos_Prior_vs_GTOracle_s0": cos_rd["step0_cos_Prior_vs_GTOracle"],
                "Rand_BS64_cos_Prior_vs_GTMSE_s0": cos_rd["step0_cos_Prior_vs_GTMSE"],
                "Rand_BS64_cos_Prior_vs_GTRank_s0": cos_rd["step0_cos_Prior_vs_GTRank"],
                "Rand_BS64_norm_JacEta_s0": cos_rd["step0_norm_JacEta_TeacherNoise"],
            })
            flush_4c()

            for b_tag, tok_use in [("PromptCoherent_BS64", tok_pc42), ("RandomShuffled_BS64", tok_rd42)]:
                var_4c = [("07_Only_PriorMSE", 0.00, 0.00, 0.40, 0.00)]
                if b_tag == "PromptCoherent_BS64" or t_name in (
                    "T1_Only_S_holistic",
                    "T2_Only_y_MG4_092Ret_008Cos",
                    "T5_Locked_y_pseudo_50_50",
                ):
                    var_4c.append(("00_Full_4Loss", 1.00, 0.20, 0.40, 0.15))

                for v_name, w_d10, w_itc, w_pri, w_cos in var_4c:
                    t_cfg = time.time()
                    if t_name == "T5_Locked_y_pseudo_50_50" and (b_tag, v_name) in cached_t5:
                        pure_by_s = cached_t5[(b_tag, v_name)]
                    else:
                        pure_by_s = run_tta_with_custom_target(
                            model,
                            meta_net,
                            s1["w_cpu"],
                            y_tgt_np,
                            s1["t_prompt_cpu"],
                            s1["N"],
                            tok_use,
                            w_d10,
                            w_itc,
                            w_pri,
                            w_cos,
                            device,
                            eval_steps=EVAL_STEPS,
                            lr=1e-3,
                            micro_bs=m_bs,
                        )
                    for s in EVAL_STEPS:
                        p_np = pure_by_s[s]
                        b_fixed_np = (1.0 - BETA_UNIV) * p_np + BETA_UNIV * y_prior_np
                        b_match_np = (1.0 - BETA_UNIV) * p_np + BETA_UNIV * y_tgt_np

                        p_srcc, p_plcc = compute_srcc_plcc(p_np, gt_np)
                        bf_srcc, bf_plcc = compute_srcc_plcc(b_fixed_np, gt_np)
                        bm_srcc, bm_plcc = compute_srcc_plcc(b_match_np, gt_np)
                        p_pair = fast_pair_fn(p_np) if fast_pair_fn is not None else np.nan
                        bf_pair = fast_pair_fn(b_fixed_np) if fast_pair_fn is not None else np.nan
                        bm_pair = fast_pair_fn(b_match_np) if fast_pair_fn is not None else np.nan
                        p_mse = float(np.mean((p_np - gt_np) ** 2))

                        exp4c_rows.append({
                            "dataset": ds_name,
                            "batch_regime": b_tag,
                            "inloop_target": t_name,
                            "target_srcc": float(t_srcc),
                            "target_mse_gt": t_mse,
                            "variant": v_name,
                            "step": s,
                            "pure_srcc": float(p_srcc),
                            "pure_plcc": float(p_plcc),
                            "pure_pair_acc": float(p_pair) if not np.isnan(p_pair) else np.nan,
                            "pure_mse_gt": p_mse,
                            "pure_gain_srcc": float(p_srcc - zs_srcc),
                            "pure_gain_pair_acc": float(p_pair - zs_pair) if not np.isnan(p_pair) else np.nan,
                            "blend_fixedPrior_srcc": float(bf_srcc),
                            "blend_fixedPrior_plcc": float(bf_plcc),
                            "blend_fixedPrior_pair_acc": float(bf_pair) if not np.isnan(bf_pair) else np.nan,
                            "blend_fixedPrior_gain_srcc": float(bf_srcc - zs_srcc),
                            "blend_matchedTarget_srcc": float(bm_srcc),
                            "blend_matchedTarget_plcc": float(bm_plcc),
                            "blend_matchedTarget_pair_acc": float(bm_pair) if not np.isnan(bm_pair) else np.nan,
                        })
                    flush_4c()
                    s20_p = exp4c_rows[-1]["pure_srcc"]
                    print(
                        f"  [Exp4C | {b_tag} | {t_name} | {v_name}] Step20 Pure={s20_p:.4f} ({s20_p - zs_srcc:+.4f}) [{time.time() - t_cfg:.1f}s]",
                        flush=True,
                    )

        print(f"  ✓ Saved {ds_name} (Exp 4B + 4C) incrementally in {time.time() - t_ds:.1f}s.", flush=True)

    print(f"\n✓ Exp 4B & 4C Fast-Track Complete in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
