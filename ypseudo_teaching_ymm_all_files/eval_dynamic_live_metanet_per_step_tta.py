#!/home/ovais/miniconda/envs/qwen_vl/bin/python
"""
Evaluation of Dynamic Per-Step `CleanMetaNet` Weight & Prior Recalculation During Episodic `Query_Only` TTA.

Tests what happens when, at every TTA step `s = 0..25`, as Q-Former's shared query tokens `Q^(s)` (`[1, 32, 768]`,
`24,576` params) update, the live normalized visual query representation `v_qf^(s) = norm(mm_mean(Q^(s)))` is fed
into frozen `CleanMetaNet` to recalculate:
  1. Live 4-aspect gate weights: `w^(s) in Delta^3` (`[B, 4]`: Technical, Aesthetics, Naturalness, Defects)
  2. Live 128D prompt-visual cosine score: `y_cos^(s)`
  3. Live MetaGate & Pseudo-Label prior:
       `y_MG4^(s)    = 0.92 * sum_k w_k^(s) * y_ret_k + 0.08 * y_cos^(s)`
       `y_pseudo^(s) = 0.50 * S_holistic + 0.50 * y_MG4^(s)`

Evaluates 6 controlled variants (`V0`..`V5`) across all 6 core benchmarks (+ `AGIQA-20K [RandomBS64]`) under both
`Full_4Loss` (`1.00 L_Desc^(10) + 0.20 L_ITC + 0.40 L_Prior-MSE + 0.15 L_Cos128`) and `Only_PriorMSE` (`0.40 L_Prior-MSE`),
saving all trajectories, summaries, gate-shift diagnostics, and report into:
  `/home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/`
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

sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files")
sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/scratch")

from train_qformer_best_of_all_v2 import compute_srcc_plcc
from train_eval_4aspect_metagate import compute_weighted_aux_cosine_loss
from train_eval_metanet_full3k_ae50_softmax import set_seed
from agent4_utils import (
    ALPHA_COS,
    BETA_UNIV,
    AMP_GRAD_SCALE,
    forward_cached_batch_fast,
    load_seed42_models,
    load_shared_embeddings_and_gallery,
    load_all_datasets,
    build_batches_by_mode,
    extract_stage1_all_signals,
    attach_hpd_continuous_gt,
)

UNIFIED_DIR = "/home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files"
os.makedirs(UNIFIED_DIR, exist_ok=True)

EVAL_STEPS = (0, 1, 5, 10, 15, 20, 25)


def compute_live_metanet_prior(meta_net, tp_b, v_qf_live, s1_b, y_ret_4_b):
    """
    Computes live `(w_live, y_cos_live, y_mg4_live, y_pseudo_live)` from `v_qf_live = norm(mm_mean(Q^(s)))`.
    Note: `meta_net` parameters have `requires_grad=False`, `meta_net.eval()` is active (Dropout disabled),
    so if `v_qf_live` requires grad, `w_live`, `y_cos_live`, and `y_pseudo_live` preserve exact autograd graph wrt `Q`.
    """
    w_live, _, _, _, _, y_cos_live = meta_net(tp_b, v_qf_live)
    y_ret_gated_live = (w_live * y_ret_4_b).sum(dim=-1)
    y_mg4_live = (1.0 - ALPHA_COS) * y_ret_gated_live + ALPHA_COS * y_cos_live
    y_pseudo_live = 0.50 * s1_b + 0.50 * y_mg4_live
    return w_live, y_cos_live, y_mg4_live, y_pseudo_live


def run_dynamic_metanet_tta_variant(
    model,
    meta_net,
    s1_signals,
    tok_batches,
    loss_mode_name,
    w_d10,
    w_itc,
    w_pri,
    w_cos,
    variant_name,
    device,
    eval_steps=EVAL_STEPS,
    lr=1e-3,
):
    """
    Variants:
      - `V0_Static_Step0`:
          w_use = w_0, y_use = y_pseudo_0 (locked baseline)
      - `V1_Live_Detached_Both`:
          w_use = w_live.detach(), y_use = y_pseudo_live.detach()
      - `V2_Live_yi_Only_Detached`:
          w_use = w_0, y_use = y_pseudo_live.detach()
      - `V3_Live_wi_Only_Detached`:
          w_use = w_live.detach(), y_use = y_pseudo_0
      - `V4_Live_Differentiable_NoDetach`:
          w_use = w_live (differentiable wrt Q!), y_use = y_pseudo_live (differentiable wrt Q!)
      - `V5_EMA_Smoothed_Live_Both`:
          w_ema = 0.5 * w_ema + 0.5 * w_live.detach(), y_ema = 0.5 * y_ema + 0.5 * y_pseudo_live.detach()
    """
    max_step = max(eval_steps)
    need_l10 = w_d10 > 0.0
    need_itc = w_itc > 0.0

    for p in meta_net.parameters():
        p.requires_grad_(False)
    meta_net.eval()

    for p in model.parameters():
        p.requires_grad_(False)
    model.model.query_tokens.requires_grad_(True)
    model.eval()

    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 24576
    assert sum(p.numel() for p in meta_net.parameters() if p.requires_grad) == 0

    tta_params = [model.model.query_tokens]
    q_snap = model.model.query_tokens.detach().clone()

    N = s1_signals["N"]
    w0_cpu = s1_signals["w_cpu"].float()
    yp0_cpu = torch.from_numpy(s1_signals["y_prior_np"]).float()
    ymg0_cpu = torch.from_numpy(s1_signals["y_mg4_np"]).float()
    ycos0_cpu = torch.from_numpy(s1_signals["y_cos_np"]).float()
    s1_cpu = torch.from_numpy(s1_signals["s1_np"]).float()
    yret4_cpu = torch.from_numpy(s1_signals["y_ret_4_np"]).float()
    tp_cpu = s1_signals["t_prompt_cpu"].float()

    pure_by_step = {s: torch.zeros(N, dtype=torch.float32) for s in eval_steps}
    yp_live_by_step = {s: torch.zeros(N, dtype=torch.float32) for s in eval_steps}
    ymg_live_by_step = {s: torch.zeros(N, dtype=torch.float32) for s in eval_steps}
    ycos_live_by_step = {s: torch.zeros(N, dtype=torch.float32) for s in eval_steps}
    w_live_by_step = {s: torch.zeros((N, 4), dtype=torch.float32) for s in eval_steps}
    yp_used_by_step = {s: torch.zeros(N, dtype=torch.float32) for s in eval_steps}

    for b in tok_batches:
        idxs_cpu = b["idxs"]
        img_dev = b["img_emb"].to(device, dtype=torch.float32, non_blocking=True)
        ids_dev = b["input_ids"].to(device, non_blocking=True)
        msk_dev = b["mm_mask"].to(device, non_blocking=True)

        te_dev = b["tgt_embs"].to(device, non_blocking=True) if need_l10 else None
        he_dev = b["has_emb"].to(device, non_blocking=True) if need_l10 else None
        tf_dev = b["text_feat_fixed"].to(device, non_blocking=True) if need_itc else None

        w0_b = w0_cpu[idxs_cpu].to(device, non_blocking=True)
        yp0_b = yp0_cpu[idxs_cpu].to(device, non_blocking=True)
        s1_b = s1_cpu[idxs_cpu].to(device, non_blocking=True)
        yret4_b = yret4_cpu[idxs_cpu].to(device, non_blocking=True)
        tp_b = tp_cpu[idxs_cpu].to(device, non_blocking=True)

        w_ema = w0_b.clone()
        yp_ema = yp0_b.clone()

        optimizer = torch.optim.AdamW(tta_params, lr=lr)

        for s in range(1, max_step + 1):
            optimizer.zero_grad(set_to_none=True)
            out = forward_cached_batch_fast(
                model, img_dev, ids_dev, msk_dev, need_l10=need_l10, need_itc=need_itc
            )
            pred_mm = out["pred_mm"]
            v_qf_live = F.normalize(out["mm_mean"], dim=-1)

            w_live, y_cos_live, y_mg4_live, y_pseudo_live = compute_live_metanet_prior(
                meta_net, tp_b, v_qf_live, s1_b, yret4_b
            )

            if variant_name == "V0_Static_Step0":
                w_use = w0_b
                y_use = yp0_b
            elif variant_name == "V1_Live_Detached_Both":
                w_use = w_live.detach()
                y_use = y_pseudo_live.detach()
            elif variant_name == "V2_Live_yi_Only_Detached":
                w_use = w0_b
                y_use = y_pseudo_live.detach()
            elif variant_name == "V3_Live_wi_Only_Detached":
                w_use = w_live.detach()
                y_use = yp0_b
            elif variant_name == "V4_Live_Differentiable_NoDetach":
                w_use = w_live
                y_use = y_pseudo_live
            elif variant_name == "V5_EMA_Smoothed_Live_Both":
                if s == 1:
                    w_ema = w_live.detach().clone()
                    yp_ema = y_pseudo_live.detach().clone()
                else:
                    w_ema = 0.50 * w_ema + 0.50 * w_live.detach()
                    yp_ema = 0.50 * yp_ema + 0.50 * y_pseudo_live.detach()
                w_use = w_ema
                y_use = yp_ema
            else:
                raise ValueError(f"Unknown variant: {variant_name}")

            prev_s = s - 1
            if prev_s in eval_steps:
                pure_by_step[prev_s][idxs_cpu] = pred_mm.detach().cpu()
                yp_live_by_step[prev_s][idxs_cpu] = y_pseudo_live.detach().cpu()
                ymg_live_by_step[prev_s][idxs_cpu] = y_mg4_live.detach().cpu()
                ycos_live_by_step[prev_s][idxs_cpu] = y_cos_live.detach().cpu()
                w_live_by_step[prev_s][idxs_cpu] = w_live.detach().cpu()
                yp_used_by_step[prev_s][idxs_cpu] = y_use.detach().cpu()

            loss = torch.tensor(0.0, device=device)
            if w_d10 > 0.0:
                l_d10 = compute_weighted_aux_cosine_loss(out["pred_embs_l10"], te_dev, he_dev, w_use)
                loss = loss + w_d10 * l_d10
            if w_itc > 0.0:
                mm_norm = F.normalize(out["mm_proj"], dim=-1)
                l_itc = (1.0 - (mm_norm * tf_dev).sum(dim=-1)).mean()
                loss = loss + w_itc * l_itc
            if w_pri > 0.0:
                loss = loss + w_pri * F.mse_loss(pred_mm, y_use)
            if w_cos > 0.0:
                loss = loss + w_cos * F.mse_loss(y_cos_live, y_use)

            (AMP_GRAD_SCALE * loss).backward()
            if model.model.query_tokens.grad is not None:
                model.model.query_tokens.grad.mul_(1.0 / AMP_GRAD_SCALE)
            optimizer.step()

        with torch.no_grad():
            if max_step in eval_steps:
                out_end = forward_cached_batch_fast(
                    model, img_dev, ids_dev, msk_dev, need_l10=False, need_itc=False
                )
                v_qf_end = F.normalize(out_end["mm_mean"], dim=-1)
                w_end, ycos_end, ymg_end, yp_end = compute_live_metanet_prior(
                    meta_net, tp_b, v_qf_end, s1_b, yret4_b
                )
                if variant_name == "V5_EMA_Smoothed_Live_Both":
                    yp_end_use = 0.50 * yp_ema + 0.50 * yp_end
                elif variant_name in ("V0_Static_Step0", "V3_Live_wi_Only_Detached"):
                    yp_end_use = yp0_b
                else:
                    yp_end_use = yp_end

                pure_by_step[max_step][idxs_cpu] = out_end["pred_mm"].cpu()
                yp_live_by_step[max_step][idxs_cpu] = yp_end.cpu()
                ymg_live_by_step[max_step][idxs_cpu] = ymg_end.cpu()
                ycos_live_by_step[max_step][idxs_cpu] = ycos_end.cpu()
                w_live_by_step[max_step][idxs_cpu] = w_end.cpu()
                yp_used_by_step[max_step][idxs_cpu] = yp_end_use.cpu()

            model.model.query_tokens.copy_(q_snap)
        assert torch.equal(model.model.query_tokens, q_snap), "Episodic reset failed!"

    return {
        "pure": {s: pure_by_step[s].numpy() for s in eval_steps},
        "yp_live": {s: yp_live_by_step[s].numpy() for s in eval_steps},
        "ymg_live": {s: ymg_live_by_step[s].numpy() for s in eval_steps},
        "ycos_live": {s: ycos_live_by_step[s].numpy() for s in eval_steps},
        "w_live": {s: w_live_by_step[s].numpy() for s in eval_steps},
        "yp_used": {s: yp_used_by_step[s].numpy() for s in eval_steps},
    }


def main():
    t0 = time.time()
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Dynamic-MetaNet-TTA] Running on {device} ...")

    model, meta_net = load_seed42_models(device)
    merged_emb, galleries, a3k_emb = load_shared_embeddings_and_gallery(device)
    datasets = load_all_datasets(device, a3k_emb, include_extended=False)

    # Attach continuous GT on HPDv2 (800) so we log BOTH SRCC/PLCC and exact Pairwise Accuracy!
    attach_hpd_continuous_gt(datasets["HPDv2 (800)"]["d_dict"], datasets["HPDv2 (800)"]["pairs_df"])

    # Build split configs: 6 canonical PromptCoherent splits + AGIQA-20K RandomShuffled_BS64
    split_configs = []
    for ds_name in [
        "EvalMI-Val (800)",
        "AGIQA-3K (800)",
        "AGIQA-20K (1320)",
        "HPDv2 (800)",
        "AGHI-QA (800)",
        "Q-Eval (800)",
    ]:
        info = datasets[ds_name]
        s1_sig = extract_stage1_all_signals(
            model,
            meta_net,
            info["d_dict"],
            merged_emb,
            galleries,
            device,
            ds_idx=info["ds_idx"],
            mask_self=info["mask_self"],
        )
        split_configs.append({
            "split_label": ds_name,
            "batch_mode": "PromptCoherent_BS64",
            "info": info,
            "s1_sig": s1_sig,
            "tok_batches": s1_sig["tok_pc_seed42"],
        })
        if ds_name == "AGIQA-20K (1320)":
            tok_rand = build_batches_by_mode(
                model, info["d_dict"], mode="random", seed=42, ds_idx=info["ds_idx"], batch_size=64
            )
            split_configs.append({
                "split_label": "AGIQA-20K (1320) [RandomBS64]",
                "batch_mode": "RandomShuffled_BS64",
                "info": info,
                "s1_sig": s1_sig,
                "tok_batches": tok_rand,
            })

    loss_configs = [
        ("Full_4Loss", 1.00, 0.20, 0.40, 0.15, [
            "V0_Static_Step0",
            "V1_Live_Detached_Both",
            "V2_Live_yi_Only_Detached",
            "V3_Live_wi_Only_Detached",
            "V4_Live_Differentiable_NoDetach",
            "V5_EMA_Smoothed_Live_Both",
        ]),
        ("Only_PriorMSE", 0.00, 0.00, 0.40, 0.00, [
            "V0_Static_Step0",
            "V1_Live_Detached_Both",
            "V4_Live_Differentiable_NoDetach",
            "V5_EMA_Smoothed_Live_Both",
        ]),
    ]

    traj_rows = []
    summary_rows = []

    # Resume support: keep already-flushed splits from a previous (interrupted) run.
    _traj_path = os.path.join(UNIFIED_DIR, "exp_dynamic_metanet_per_step_trajectory.csv")
    _summ_path = os.path.join(UNIFIED_DIR, "exp_dynamic_metanet_per_step_summary.csv")
    done_datasets = set()
    if os.path.exists(_traj_path) and os.path.exists(_summ_path):
        _old_traj = pd.read_csv(_traj_path)
        _old_summ = pd.read_csv(_summ_path)
        expected_runs = sum(len(v[5]) for v in loss_configs)
        for _ds, _g in _old_summ.groupby("dataset"):
            if len(_g) == expected_runs:
                done_datasets.add(_ds)
        traj_rows = _old_traj[_old_traj["dataset"].isin(done_datasets)].to_dict("records")
        summary_rows = _old_summ[_old_summ["dataset"].isin(done_datasets)].to_dict("records")
        print(f"[RESUME] Keeping completed splits: {sorted(done_datasets)}", flush=True)

    for sc in split_configs:
        sp_label = sc["split_label"]
        if sp_label in done_datasets:
            continue
        b_mode = sc["batch_mode"]
        info = sc["info"]
        s1_sig = sc["s1_sig"]
        tok_batches = sc["tok_batches"]

        gt_np = s1_sig["gt_np"]
        yp0_np = s1_sig["y_prior_np"]
        w0_np = s1_sig["w_cpu"].numpy()
        fast_pair_fn = info["fast_pair_fn"]
        is_id = "EvalMI" in sp_label
        beta_eval = 0.0 if is_id else BETA_UNIV

        zs_srcc, zs_plcc = compute_srcc_plcc(s1_sig["pred_zs_np"], gt_np)
        yp0_srcc, yp0_plcc = compute_srcc_plcc(yp0_np, gt_np)
        zs_pair = float(fast_pair_fn(s1_sig["pred_zs_np"])) if fast_pair_fn is not None else np.nan
        yp0_pair = float(fast_pair_fn(yp0_np)) if fast_pair_fn is not None else np.nan

        for loss_name, wd10, witc, wpri, wcos, variants in loss_configs:
            for var_name in variants:
                t_run = time.time()
                res = run_dynamic_metanet_tta_variant(
                    model=model,
                    meta_net=meta_net,
                    s1_signals=s1_sig,
                    tok_batches=tok_batches,
                    loss_mode_name=loss_name,
                    w_d10=wd10,
                    w_itc=witc,
                    w_pri=wpri,
                    w_cos=wcos,
                    variant_name=var_name,
                    device=device,
                    eval_steps=EVAL_STEPS,
                    lr=1e-3,
                )
                dt_run = time.time() - t_run

                best_pure_srcc = -9.0
                best_pure_step = 0
                best_live_blend_srcc = -9.0
                best_live_blend_step = 0

                for s in EVAL_STEPS:
                    pure_s = res["pure"][s]
                    yp_live_s = res["yp_live"][s]
                    ymg_live_s = res["ymg_live"][s]
                    ycos_live_s = res["ycos_live"][s]
                    w_live_s = res["w_live"][s]

                    blend_static_yp0 = (1.0 - beta_eval) * pure_s + beta_eval * yp0_np
                    blend_live_yps = (1.0 - beta_eval) * pure_s + beta_eval * yp_live_s

                    pure_srcc, pure_plcc = compute_srcc_plcc(pure_s, gt_np)
                    ypl_srcc, ypl_plcc = compute_srcc_plcc(yp_live_s, gt_np)
                    ymgl_srcc, _ = compute_srcc_plcc(ymg_live_s, gt_np)
                    ycosl_srcc, _ = compute_srcc_plcc(ycos_live_s, gt_np)
                    bst_srcc, bst_plcc = compute_srcc_plcc(blend_static_yp0, gt_np)
                    blv_srcc, blv_plcc = compute_srcc_plcc(blend_live_yps, gt_np)

                    pure_mse_gt = float(np.mean((pure_s - gt_np) ** 2))
                    ypl_mse_gt = float(np.mean((yp_live_s - gt_np) ** 2))
                    mse_mm_vs_ypl = float(np.mean((pure_s - yp_live_s) ** 2))
                    yp_l1_drift = float(np.mean(np.abs(yp_live_s - yp0_np)))
                    w_l1_drift = float(np.mean(np.sum(np.abs(w_live_s - w0_np), axis=-1)))
                    w_mean = np.mean(w_live_s, axis=0)

                    pure_pair = float(fast_pair_fn(pure_s)) if fast_pair_fn is not None else np.nan
                    bst_pair = float(fast_pair_fn(blend_static_yp0)) if fast_pair_fn is not None else np.nan
                    blv_pair = float(fast_pair_fn(blend_live_yps)) if fast_pair_fn is not None else np.nan
                    ypl_pair = float(fast_pair_fn(yp_live_s)) if fast_pair_fn is not None else np.nan

                    if s > 0 and pure_srcc > best_pure_srcc:
                        best_pure_srcc = pure_srcc
                        best_pure_step = s
                    if s > 0 and blv_srcc > best_live_blend_srcc:
                        best_live_blend_srcc = blv_srcc
                        best_live_blend_step = s

                    traj_rows.append({
                        "dataset": sp_label,
                        "batch_mode": b_mode,
                        "loss_mode": loss_name,
                        "variant": var_name,
                        "step": s,
                        "pure_mm_srcc": pure_srcc,
                        "pure_mm_plcc": pure_plcc,
                        "pure_mm_mse_gt": pure_mse_gt,
                        "live_ypseudo_srcc": ypl_srcc,
                        "live_ypseudo_plcc": ypl_plcc,
                        "live_ypseudo_mse_gt": ypl_mse_gt,
                        "live_ymg4_srcc": ymgl_srcc,
                        "live_ycos_srcc": ycosl_srcc,
                        "blend_static_yp0_srcc": bst_srcc,
                        "blend_static_yp0_plcc": bst_plcc,
                        "blend_live_yps_srcc": blv_srcc,
                        "blend_live_yps_plcc": blv_plcc,
                        "mse_mm_vs_live_ypseudo": mse_mm_vs_ypl,
                        "ypseudo_l1_drift_from_s0": yp_l1_drift,
                        "gate_w_l1_drift_from_s0": w_l1_drift,
                        "w_tech_mean": float(w_mean[0]),
                        "w_aes_mean": float(w_mean[1]),
                        "w_nat_mean": float(w_mean[2]),
                        "w_def_mean": float(w_mean[3]),
                        "hpd_pure_pair_acc": pure_pair,
                        "hpd_blend_static_pair_acc": bst_pair,
                        "hpd_blend_live_pair_acc": blv_pair,
                        "hpd_live_ypseudo_pair_acc": ypl_pair,
                    })

                r_s0 = [r for r in traj_rows if r["dataset"] == sp_label and r["loss_mode"] == loss_name and r["variant"] == var_name and r["step"] == 0][0]
                r_s15 = [r for r in traj_rows if r["dataset"] == sp_label and r["loss_mode"] == loss_name and r["variant"] == var_name and r["step"] == 15][0]
                r_s20 = [r for r in traj_rows if r["dataset"] == sp_label and r["loss_mode"] == loss_name and r["variant"] == var_name and r["step"] == 20][0]
                r_s25 = [r for r in traj_rows if r["dataset"] == sp_label and r["loss_mode"] == loss_name and r["variant"] == var_name and r["step"] == 25][0]

                summary_rows.append({
                    "dataset": sp_label,
                    "batch_mode": b_mode,
                    "loss_mode": loss_name,
                    "variant": var_name,
                    "zs_pure_srcc": zs_srcc,
                    "step0_ypseudo_srcc": yp0_srcc,
                    "step0_blend_srcc": r_s0["blend_static_yp0_srcc"],
                    "pure_s15_srcc": r_s15["pure_mm_srcc"],
                    "pure_s20_srcc": r_s20["pure_mm_srcc"],
                    "pure_s25_srcc": r_s25["pure_mm_srcc"],
                    "pure_best_srcc": best_pure_srcc,
                    "pure_best_step": best_pure_step,
                    "live_ypseudo_s20_srcc": r_s20["live_ypseudo_srcc"],
                    "live_ypseudo_s25_srcc": r_s25["live_ypseudo_srcc"],
                    "delta_live_ypseudo_s25_vs_s0": r_s25["live_ypseudo_srcc"] - yp0_srcc,
                    "blend_static_yp0_s20_srcc": r_s20["blend_static_yp0_srcc"],
                    "blend_static_yp0_s25_srcc": r_s25["blend_static_yp0_srcc"],
                    "blend_live_yps_s20_srcc": r_s20["blend_live_yps_srcc"],
                    "blend_live_yps_s25_srcc": r_s25["blend_live_yps_srcc"],
                    "blend_live_best_srcc": best_live_blend_srcc,
                    "blend_live_best_step": best_live_blend_step,
                    "gate_w_l1_drift_s25": r_s25["gate_w_l1_drift_from_s0"],
                    "ypseudo_l1_drift_s25": r_s25["ypseudo_l1_drift_from_s0"],
                    "w_def_s0": r_s0["w_def_mean"],
                    "w_def_s25": r_s25["w_def_mean"],
                    "hpd_zs_pair_acc": zs_pair,
                    "hpd_pure_s15_pair_acc": r_s15["hpd_pure_pair_acc"],
                    "hpd_blend_static_s15_pair_acc": r_s15["hpd_blend_static_pair_acc"],
                    "hpd_blend_live_s15_pair_acc": r_s15["hpd_blend_live_pair_acc"],
                })

                print(
                    f"[{sp_label} | {loss_name} | {var_name}] ({dt_run:.1f}s) "
                    f"Pure@20={r_s20['pure_mm_srcc']:.4f} Pure@25={r_s25['pure_mm_srcc']:.4f} | "
                    f"LiveYP(0->25)={yp0_srcc:.4f}->{r_s25['live_ypseudo_srcc']:.4f} | "
                    f"BlendLive@25={r_s25['blend_live_yps_srcc']:.4f} (StaticYP0={r_s25['blend_static_yp0_srcc']:.4f}) | "
                    f"GateL1={r_s25['gate_w_l1_drift_from_s0']:.4f}"
                )
                sys.stdout.flush()

        # Incremental crash-safe CSV flush after every split!
        pd.DataFrame(traj_rows).to_csv(
            os.path.join(UNIFIED_DIR, "exp_dynamic_metanet_per_step_trajectory.csv"), index=False
        )
        pd.DataFrame(summary_rows).to_csv(
            os.path.join(UNIFIED_DIR, "exp_dynamic_metanet_per_step_summary.csv"), index=False
        )

    print(f"\n[DONE] Dynamic-MetaNet-TTA completed in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
