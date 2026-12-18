#!/home/ovais/miniconda/envs/qwen_vl/bin/python
"""
Master Causal & Structural Ablation Suite (2026) — QFormer_IQA_TTA
==================================================================
Executes all 7 missing high-impact ablations identified in
`Genuine_Adaptation_Signals_and_Master_Ablation_Roadmap.md` across all 6 benchmarks:
  - In-Domain : `EvalMI-Val (400)`
  - 5 OOD Sets: `AGIQA-3K (800)`, `HPDv2 (800) [Prompt-Coherent]`,
                `AGHI-QA (800)`, `Q-Eval-Sub (500)`, `AGIQA-20K (1320)`

Suites Executed (Incremental & Resumable CSV Saving):
  Suite 1 (`suite1_stage1_to_stage2_propagation.csv`):
    Propagates Stage-1 `CleanMetaNet` training objectives (`Full_4Loss`, `LOO_NoMOSBT`,
    `LOO_NoKL`, `MSE_Plus_Rank`, `Only_MSE`, `Only_Rank_SrcCal`) into Stage-2 TTA
    under both `50/50 Prior` and `Pure y_MG4`, and both `Full_4Loss` and `Desc50_Plus_Cos128`.

  Suite 2 (`suite2_scalefree_vs_mse_bs64_bs16.csv` & `suite2_5seed_clean_winner.csv`):
    Tests Raw MSE vs. Unanchored Pure PLCC vs. Zero-Shot-Moment-Anchored Scale-Free Alignment
    (`ZSAnchored_Cos128`, `ZSAnchored_MM`, `ZSAnchored_Dual`) vs. Pairwise Rank across all 6
    datasets at BOTH `BS=64` and `BS=16` (zero `ITC`), plus 5-Seed (`42..46`) verification of
    the clean Zero-`ITC` / Zero-`MOSBT` Scale-Free winner.

  Suite 3 (`suite3a_aspect_loo_and_singles.csv` & `suite3b_router_architectures.csv`):
    (3A) Leave-One-Aspect-Out (`-Tech`, `-Aes`, `-Nat`, `-Def`) & Single-Aspect TTA (`Tech`, `Aes`, `Nat`, `Def`)
         propagated through BOTH Stage-1 retrieval and Stage-2 Layer-10 `Desc50`.
    (3B) Router Architecture Ablation (`Uniform 0.25`, `Prompt-Only`, `Visual-Only`,
         `Linear-Concat`, `Hadamard-Only`, `Full-Bilinear-Hadamard`) propagated through Stage-2 TTA.

  Suite 4 (`suite4a_falsification_and_vlm_baselines.csv`, `suite4b_dual_tap_l4_vs_l10.csv`, `suite4c_nocot_full32k_scalefree.csv`):
    (4A) Weak-to-Strong & Causal Falsification: Zero-Shot Q-Former vs. Direct VLM Scalar Score vs.
         Unimodal VLM Text MLP vs. Pure `SAE-50` Retrieval vs. `Shuffled-4Desc` Broken-Pairing TTA
         vs. `Random-Unit-Gaussian` Target TTA vs. Genuine Paired TTA.
    (4B) Tap Depth in Stage-2 TTA on `UnifiedMARQFormer` (`best_of_all_v2.pth` with pre-trained L4 & L10 heads):
         `Only_Layer4` vs. `Only_Layer10` vs. `Dual_0.3L4_0.7L10` (both `Desc-Only` and `+ ZSAnchored_Dual`).
    (4C) Cross-VLM `Qwen3-VL` Non-CoT `Full32K` (`epoch_02` & `epoch_06`, Pure `y_MG4`) Raw MSE vs.
         Scale-Free `ZSAnchored` + Clean `MSE+Rank` MetaNet.

  Suite 5 (`suite5a_gallery_compression_and_tau.csv` & `suite5b_unified_zero_oracle_gate_and_latency.csv`):
    (5A) Source Prototype Gallery Compression (`M in {32, 100, 250, 500, 1000, 3000}` K-Means centroids
         vs. Random subsamples) + Softmax Temperature Sensitivity (`tau in {0.01, 0.03, 0.05, 0.10, 0.25}`).
    (5B) Unified Zero-Oracle 2D Structural Gate `D_S(x) = E(x)*(1 - s_AE(x))` (calibrated strictly on
         `EvalMI-Train` p98.5, zero target/OOD labels) + Active Batch Slicing at `BS=16` & `BS=64`
         + Multi-Pass CUDA Latency Breakdown.
"""

import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["MPLCONFIGDIR"] = "/tmp/mpl_cache"

import sys
import gc
import time
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import MiniBatchKMeans

sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/scratch")

from train_qformer_best_of_all_v2 import (
    UnifiedMARQFormer,
    PairwiseRankingLoss,
    compute_srcc_plcc,
    EMBEDDINGS_PT,
    CROSS_EMBEDDINGS_PT,
    OUT_DIR,
    CKPT_PATH,
)
from train_eval_4aspect_metagate import (
    load_per_aspect_desc_df,
    compute_weighted_aux_cosine_loss,
)
from train_eval_metanet_full3k_ae50_softmax import (
    GALLERY_CACHE_PT,
    EVALMI_METAGATE_BUNDLE_PT,
    HPD_FEATURES_CACHE_PT,
    set_seed,
)
from eval_balanced_800_all_datasets import prepare_hpd_800_split
from eval_hpd_benchmark import HPD_CSV
from ablation_mos_calibrated_cosine_hadamard import mos_weighted_barlow_twins_loss
from ablation_clean_384d_unshared_metanet import CleanMetaNet
from run_pipeline_a_sequential_l10only_meanpool import pretokenize_split_batches
from run_a3k_and_pku_800_marq_tta import build_data_dict
from run_full_test_5seed_prompt_coherent_tta import (
    LightweightL10OnlyMeanPoolQFormer,
    prepare_ordered_cache_arrays,
    build_prompt_coherent_batches,
    extract_stage1_features_pureret_full,
    eval_hpd_metrics_safe,
)
from run_5seed_loo_and_single_loss_ablations import (
    extract_train_val_stage1_features,
    train_stage1_ablation_metanet,
    SEED_CKPT_DIR,
    SEEDS,
)

MASTER_OUT_DIR = "/home/ovais/QFormer_IQA_TTA/checkpoints/master_ablations_2026"
os.makedirs(MASTER_OUT_DIR, exist_ok=True)
LOG_FILE_PATH = os.path.join(MASTER_OUT_DIR, "master_ablations.log")

ALPHA_COS = 0.08
BETA_UNIV = 0.25
REPORT_STEPS = (0, 1, 5, 10, 15, 20, 25)


class TeeLogger:
    def __init__(self, filepath):
        self.terminal = sys.stdout
        self.log = open(filepath, "a", buffering=1)

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)

    def flush(self):
        self.terminal.flush()
        self.log.flush()

    def isatty(self):
        return False

    def __getattr__(self, name):
        return getattr(self.terminal, name)


sys.stdout = TeeLogger(LOG_FILE_PATH)


def ensure_quality_desc_col(d_dict):
    df = d_dict["df"]
    if "quality_desc" not in df.columns:
        df["quality_desc"] = df["gen_answer"].fillna("").astype(str)


def fit_ols_calibration(x_tr, y_tr):
    """Fits 2-parameter linear calibration `y ~ a * x + b` strictly on source training data."""
    x = np.asarray(x_tr, dtype=np.float64)
    y = np.asarray(y_tr, dtype=np.float64)
    vx = np.var(x)
    if vx < 1e-10:
        return 1.0, float(np.mean(y) - np.mean(x))
    cov = np.mean((x - np.mean(x)) * (y - np.mean(y)))
    a = float(cov / vx)
    if a < 0:
        a = abs(a)
    b = float(np.mean(y) - a * np.mean(x))
    return a, b


def pure_plcc_loss(pred, target):
    """Scale-free Pearson loss `2 * (1 - r)` with zero mean/std constraint."""
    if pred.numel() < 3:
        return F.mse_loss(pred - pred.mean(), target - target.mean())
    pc = pred - pred.mean()
    tc = target - target.mean()
    ps = torch.sqrt((pc ** 2).mean() + 1e-8)
    ts = torch.sqrt((tc ** 2).mean() + 1e-8)
    if float(ts.detach()) < 1e-6:
        return torch.tensor(0.0, device=pred.device, requires_grad=True)
    r = (pc * tc).mean() / (ps * ts + 1e-8)
    return 2.0 * (1.0 - r)


def zs_moment_anchored_scalefree_loss(pred, target, u0_ref):
    """
    Exact Zero-Shot-Moment-Anchored Scale-Free Alignment:
      tilde_y = mean(u0) + std(u0) * (target - mean(target)) / (std(target) + eps)
      MSE(pred, tilde_y) == (mean(pred)-mean(u0))^2 + (std(pred)-std(u0))^2 + 2*std(pred)*std(u0)*(1 - r(pred, target))
    100% invariant to teacher compression/inflation while locking episodic batch mean/spread to Step-0 reference!
    """
    if pred.numel() < 2:
        return F.mse_loss(pred, u0_ref)
    t_mean = target.mean()
    t_std = torch.sqrt(((target - t_mean) ** 2).mean() + 1e-8)
    u0_mean = u0_ref.mean()
    u0_std = torch.sqrt(((u0_ref - u0_mean) ** 2).mean() + 1e-8)
    if float(t_std.detach()) < 1e-5:
        tilde_y = u0_ref
    else:
        z_t = (target - t_mean) / (t_std + 1e-6)
        tilde_y = u0_mean + u0_std * z_t
    return F.mse_loss(pred, tilde_y.detach())


def run_flexible_stage2_tta(
    model,
    meta_net,
    w_cpu,
    y_inloop_np,
    t_prompt_all,
    N,
    tok_batches,
    device,
    w_d10=1.0,
    w_itc=0.0,
    w_pri=0.0,
    w_cos=0.0,
    loss_mode="raw_mse",  # "raw_mse" | "pure_plcc" | "zs_anchored" | "pairwise_rank"
    max_step=25,
    lr=1e-3,
    cos_cal_ab=None,
    override_tgt_embs=None,
    active_batch_mask=None,  # Optional per-sample bool array [N] for physical active slicing (`C3-SG`)
):
    """
    Universal, leak-free episodic Query-Only Stage-2 TTA runner supporting:
      - `raw_mse`, `pure_plcc`, `zs_anchored`, `pairwise_rank`
      - Optional source-fitted linear calibration `(a_cos, b_cos)` for rank-trained MetaNet `y_cos`
      - Optional shuffled/synthetic `override_tgt_embs` (`[N, 4, 50]`) for causal falsification
      - Optional `active_batch_mask` (`[N]` bool) for physical OOD gate slicing (0 backward steps on skipped samples!)
    """
    eval_steps_sub = tuple(s for s in (1, 5, 10, 15, 20, 25) if s <= max_step)
    need_l10 = w_d10 > 0.0
    need_itc = w_itc > 0.0
    rank_fn = PairwiseRankingLoss(margin=0.025) if loss_mode == "pairwise_rank" else None

    if meta_net is not None:
        for p in meta_net.parameters():
            p.requires_grad_(False)
        meta_net.eval()

    for p in model.parameters():
        p.requires_grad_(False)
    model.model.query_tokens.requires_grad_(True)
    model.eval()

    tta_params = [model.model.query_tokens]
    q_snap = model.model.query_tokens.detach().clone()

    pure_by_step = {s: torch.zeros(N, dtype=torch.float32) for s in eval_steps_sub}
    y_inloop_t = torch.from_numpy(np.asarray(y_inloop_np, dtype=np.float32))

    skipped_samples = 0
    adapted_samples = 0

    for b in tok_batches:
        idxs_full = b["idxs"]
        if active_batch_mask is not None:
            act_sel_np = active_batch_mask[idxs_full.numpy()]
            if not np.any(act_sel_np):
                # 100% physical skip: run single no-grad ZS pass (or reuse) & skip all T backward steps!
                with torch.no_grad():
                    img_emb_f = b["img_emb"].to(device, dtype=torch.float32, non_blocking=True)
                    inp_f = b["input_ids"].to(device, non_blocking=True)
                    msk_f = b["mm_mask"].to(device, non_blocking=True)
                    out0 = model.forward_cached_batch(img_emb_f, inp_f, msk_f, need_l10=False, need_itc=False)
                    p0_cpu = out0["pred_mm"].cpu()
                    for s in eval_steps_sub:
                        pure_by_step[s][idxs_full] = p0_cpu
                skipped_samples += len(idxs_full)
                continue
            elif not np.all(act_sel_np):
                # Mixed batch: keep skipped samples at exact Step-0 ZS and physically slice active subset!
                sel_t = torch.from_numpy(act_sel_np)
                inact_idxs = idxs_full[~sel_t]
                with torch.no_grad():
                    img_inact = b["img_emb"][~sel_t].to(device, dtype=torch.float32, non_blocking=True)
                    inp_inact = b["input_ids"][~sel_t].to(device, non_blocking=True)
                    msk_inact = b["mm_mask"][~sel_t].to(device, non_blocking=True)
                    out_inact = model.forward_cached_batch(img_inact, inp_inact, msk_inact, need_l10=False, need_itc=False)
                    p_inact = out_inact["pred_mm"].cpu()
                    for s in eval_steps_sub:
                        pure_by_step[s][inact_idxs] = p_inact
                skipped_samples += int((~sel_t).sum().item())
                idxs_cpu = idxs_full[sel_t]
                img_emb = b["img_emb"][sel_t].to(device, dtype=torch.float32, non_blocking=True)
                input_ids = b["input_ids"][sel_t].to(device, non_blocking=True)
                mm_mask = b["mm_mask"][sel_t].to(device, non_blocking=True)
                tgt_raw = override_tgt_embs[idxs_cpu] if override_tgt_embs is not None else b["tgt_embs"][sel_t]
                tgt_embs = tgt_raw.to(device, non_blocking=True) if need_l10 else None
                has_emb = b["has_emb"][sel_t].to(device, non_blocking=True) if need_l10 else None
                text_feat_fixed = b["text_feat_fixed"][sel_t].to(device, non_blocking=True) if need_itc else None
            else:
                idxs_cpu = idxs_full
                img_emb = b["img_emb"].to(device, dtype=torch.float32, non_blocking=True)
                input_ids = b["input_ids"].to(device, non_blocking=True)
                mm_mask = b["mm_mask"].to(device, non_blocking=True)
                tgt_raw = override_tgt_embs[idxs_cpu] if override_tgt_embs is not None else b["tgt_embs"]
                tgt_embs = tgt_raw.to(device, non_blocking=True) if need_l10 else None
                has_emb = b["has_emb"].to(device, non_blocking=True) if need_l10 else None
                text_feat_fixed = b["text_feat_fixed"].to(device, non_blocking=True) if need_itc else None
        else:
            idxs_cpu = idxs_full
            img_emb = b["img_emb"].to(device, dtype=torch.float32, non_blocking=True)
            input_ids = b["input_ids"].to(device, non_blocking=True)
            mm_mask = b["mm_mask"].to(device, non_blocking=True)
            tgt_raw = override_tgt_embs[idxs_cpu] if override_tgt_embs is not None else b["tgt_embs"]
            tgt_embs = tgt_raw.to(device, non_blocking=True) if need_l10 else None
            has_emb = b["has_emb"].to(device, non_blocking=True) if need_l10 else None
            text_feat_fixed = b["text_feat_fixed"].to(device, non_blocking=True) if need_itc else None

        adapted_samples += len(idxs_cpu)
        w_b = w_cpu[idxs_cpu].to(device, non_blocking=True) if need_l10 else None
        y_inloop = y_inloop_t[idxs_cpu].to(device, non_blocking=True) if (w_pri > 0.0 or w_cos > 0.0) else None
        tp_b = t_prompt_all[idxs_cpu].to(device, non_blocking=True) if w_cos > 0.0 else None

        pred_mm_0_ref = None
        y_cos_0_ref = None

        optimizer = torch.optim.AdamW(tta_params, lr=lr)
        for s in range(1, max_step + 1):
            optimizer.zero_grad()
            out = model.forward_cached_batch(
                img_emb, input_ids, mm_mask, need_l10=need_l10, need_itc=need_itc
            )
            pred_mm = out["pred_mm"]

            if s == 1:
                pred_mm_0_ref = pred_mm.detach().clone()

            if (s - 1) in eval_steps_sub:
                pure_by_step[s - 1][idxs_cpu] = pred_mm.detach().cpu()

            loss = torch.tensor(0.0, device=device)
            if w_d10 > 0.0:
                loss = loss + w_d10 * compute_weighted_aux_cosine_loss(out["pred_embs_l10"], tgt_embs, has_emb, w_b)
            if w_itc > 0.0:
                mm_norm = F.normalize(out["mm_proj"], dim=-1)
                loss = loss + w_itc * (1.0 - (mm_norm * text_feat_fixed).sum(dim=-1)).mean()
            if w_pri > 0.0:
                if loss_mode == "raw_mse":
                    loss = loss + w_pri * F.mse_loss(pred_mm, y_inloop.detach())
                elif loss_mode == "pure_plcc":
                    loss = loss + w_pri * pure_plcc_loss(pred_mm, y_inloop.detach())
                elif loss_mode == "zs_anchored":
                    loss = loss + w_pri * zs_moment_anchored_scalefree_loss(pred_mm, y_inloop.detach(), pred_mm_0_ref)
                elif loss_mode == "pairwise_rank":
                    loss = loss + w_pri * rank_fn(pred_mm, y_inloop.detach())

            if w_cos > 0.0:
                v_qf_live = F.normalize(out["mm_mean"], dim=-1)
                _, _, _, _, _, y_cos_live = meta_net(tp_b, v_qf_live)
                if cos_cal_ab is not None:
                    y_cos_live = cos_cal_ab[0] * y_cos_live + cos_cal_ab[1]
                if s == 1:
                    y_cos_0_ref = y_cos_live.detach().clone()

                if loss_mode == "raw_mse":
                    loss = loss + w_cos * F.mse_loss(y_cos_live, y_inloop.detach())
                elif loss_mode == "pure_plcc":
                    loss = loss + w_cos * pure_plcc_loss(y_cos_live, y_inloop.detach())
                elif loss_mode == "zs_anchored":
                    loss = loss + w_cos * zs_moment_anchored_scalefree_loss(y_cos_live, y_inloop.detach(), y_cos_0_ref)
                elif loss_mode == "pairwise_rank":
                    loss = loss + w_cos * rank_fn(y_cos_live, y_inloop.detach())

            loss.backward()
            optimizer.step()

        with torch.no_grad():
            out_end = model.forward_cached_batch(
                img_emb, input_ids, mm_mask, need_l10=False, need_itc=False
            )
            pure_by_step[max_step][idxs_cpu] = out_end["pred_mm"].cpu()
            model.model.query_tokens.copy_(q_snap)

        assert torch.equal(model.model.query_tokens, q_snap), "Episodic reset failed!"

    pure_np_by_step = {s: pure_by_step[s].numpy() for s in eval_steps_sub}
    return pure_np_by_step, adapted_samples, skipped_samples


def evaluate_trajectory_record(
    ds_label,
    mmode,
    final_step,
    d_sp,
    pairs_df,
    pred_zs_np,
    y_prior_np,
    pure_by_step,
    meta_cols,
    beta_val=BETA_UNIV,
):
    """Evaluates both Pure Visual (beta=0) and Blended (beta=beta_val) across all steps."""
    # Scale-calibrate y_prior_np to zero-shot batch/dataset spread IF y_prior has extreme scale shift?
    # Note: keep exact standard `(1 - beta) * pure + beta * y_prior` for apples-to-apples comparison!
    y_s0_np = (1.0 - beta_val) * pred_zs_np + beta_val * y_prior_np
    pure_fin = pure_by_step[final_step]
    blend_fin = (1.0 - beta_val) * pure_fin + beta_val * y_prior_np

    rec = dict(meta_cols)
    rec["dataset"] = ds_label
    rec["metric_mode"] = mmode
    rec["final_step"] = final_step

    if mmode == "srcc_plcc":
        gt_np = d_sp["gt"].numpy()
        zs_s, zs_p = compute_srcc_plcc(pred_zs_np, gt_np)
        pri_s, pri_p = compute_srcc_plcc(y_prior_np, gt_np)
        s0_s, s0_p = compute_srcc_plcc(y_s0_np, gt_np)
        pf_s, pf_p = compute_srcc_plcc(pure_fin, gt_np)
        bf_s, bf_p = compute_srcc_plcc(blend_fin, gt_np)

        rec.update({
            "zs_srcc": round(float(zs_s), 4),
            "zs_plcc": round(float(zs_p), 4),
            "prior_srcc": round(float(pri_s), 4),
            "prior_plcc": round(float(pri_p), 4),
            "step0_blend_srcc": round(float(s0_s), 4),
            "step0_blend_plcc": round(float(s0_p), 4),
            "pure_final_srcc": round(float(pf_s), 4),
            "pure_final_plcc": round(float(pf_p), 4),
            "pure_gain_srcc": round(float(pf_s - zs_s), 4),
            "pure_gain_plcc": round(float(pf_p - zs_p), 4),
            "blend_final_srcc": round(float(bf_s), 4),
            "blend_final_plcc": round(float(bf_p), 4),
            "blend_gain_srcc": round(float(bf_s - zs_s), 4),
            "blend_gain_plcc": round(float(bf_p - zs_p), 4),
            "net_tta_over_step0_srcc": round(float(bf_s - s0_s), 4),
        })
        best_p_s, best_p_st = zs_s, 0
        for st in (1, 5, 10, 15, 20, 25):
            if st in pure_by_step:
                ps, pp = compute_srcc_plcc(pure_by_step[st], gt_np)
                bs, bp = compute_srcc_plcc((1.0 - beta_val) * pure_by_step[st] + beta_val * y_prior_np, gt_np)
                rec[f"pure_s{st}_srcc"] = round(float(ps), 4)
                rec[f"pure_s{st}_plcc"] = round(float(pp), 4)
                rec[f"blend_s{st}_srcc"] = round(float(bs), 4)
                if ps > best_p_s:
                    best_p_s, best_p_st = ps, st
        rec["peak_pure_srcc"] = round(float(best_p_s), 4)
        rec["peak_pure_step"] = int(best_p_st)
    else:
        zs_a = eval_hpd_metrics_safe(pairs_df, d_sp, pred_zs_np)["pair_acc"]
        pri_a = eval_hpd_metrics_safe(pairs_df, d_sp, y_prior_np)["pair_acc"]
        s0_a = eval_hpd_metrics_safe(pairs_df, d_sp, y_s0_np)["pair_acc"]
        pf_a = eval_hpd_metrics_safe(pairs_df, d_sp, pure_fin)["pair_acc"]
        bf_a = eval_hpd_metrics_safe(pairs_df, d_sp, blend_fin)["pair_acc"]
        rec.update({
            "zs_srcc": round(float(zs_a), 2),
            "zs_plcc": np.nan,
            "prior_srcc": round(float(pri_a), 2),
            "prior_plcc": np.nan,
            "step0_blend_srcc": round(float(s0_a), 2),
            "step0_blend_plcc": np.nan,
            "pure_final_srcc": round(float(pf_a), 2),
            "pure_final_plcc": np.nan,
            "pure_gain_srcc": round(float(pf_a - zs_a), 2),
            "pure_gain_plcc": np.nan,
            "blend_final_srcc": round(float(bf_a), 2),
            "blend_final_plcc": np.nan,
            "blend_gain_srcc": round(float(bf_a - zs_a), 2),
            "blend_gain_plcc": np.nan,
            "net_tta_over_step0_srcc": round(float(bf_a - s0_a), 2),
        })
        best_p_a, best_p_st = zs_a, 0
        for st in (1, 5, 10, 15, 20, 25):
            if st in pure_by_step:
                pa = eval_hpd_metrics_safe(pairs_df, d_sp, pure_by_step[st])["pair_acc"]
                ba = eval_hpd_metrics_safe(pairs_df, d_sp, (1.0 - beta_val) * pure_by_step[st] + beta_val * y_prior_np)["pair_acc"]
                rec[f"pure_s{st}_srcc"] = round(float(pa), 2)
                rec[f"pure_s{st}_plcc"] = np.nan
                rec[f"blend_s{st}_srcc"] = round(float(ba), 2)
                if pa > best_p_a:
                    best_p_a, best_p_st = pa, st
        rec["peak_pure_srcc"] = round(float(best_p_a), 2)
        rec["peak_pure_step"] = int(best_p_st)
    return rec


# ==================================================================================================
# CUSTOM ROUTER ARCHITECTURES FOR SUITE 3B
# ==================================================================================================
class AblationRouterMetaNet(nn.Module):
    """
    Tests Router Input & Bilinear Interaction Topologies:
      mode == "prompt_only" : Gate(h_p)                           [128D]
      mode == "visual_only" : Gate(h_v)                           [128D]
      mode == "concat"      : Gate([h_p || h_v])                  [256D]
      mode == "hadamard"    : Gate(h_p * h_v)                     [128D]
      mode == "full"        : Gate([h_p || h_v || h_p * h_v])     [384D]
    """
    def __init__(self, mode="full", dim_in=768, hidden_dim=128, dropout=0.15, temp=0.65):
        super().__init__()
        self.mode = mode
        self.temp = temp
        self.prompt_proj = nn.Sequential(
            nn.Linear(dim_in, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(), nn.Dropout(dropout)
        )
        self.img_proj = nn.Sequential(
            nn.Linear(dim_in, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(), nn.Dropout(dropout)
        )
        self.cos_scale = nn.Parameter(torch.tensor(0.80))
        self.cos_bias = nn.Parameter(torch.tensor(0.25))

        in_d = {"prompt_only": hidden_dim, "visual_only": hidden_dim, "hadamard": hidden_dim, "concat": hidden_dim * 2, "full": hidden_dim * 3}[mode]
        self.gate_mlp = nn.Sequential(
            nn.Linear(in_d, 48), nn.LayerNorm(48), nn.GELU(), nn.Dropout(dropout), nn.Linear(48, 4)
        )
        nn.init.normal_(self.gate_mlp[-1].weight, std=0.01)
        nn.init.zeros_(self.gate_mlp[-1].bias)

    def forward(self, t_prompt, v_qformer):
        hp = self.prompt_proj(t_prompt)
        hv = self.img_proj(v_qformer)
        hp_n = F.normalize(hp, dim=-1)
        hv_n = F.normalize(hv, dim=-1)
        s_cos = (hp_n * hv_n).sum(dim=-1)
        y_cos = self.cos_scale * s_cos + self.cos_bias

        if self.mode == "prompt_only":
            g_in = hp
        elif self.mode == "visual_only":
            g_in = hv
        elif self.mode == "concat":
            g_in = torch.cat([hp, hv], dim=-1)
        elif self.mode == "hadamard":
            g_in = hp * hv
        else:
            g_in = torch.cat([hp, hv, hp * hv], dim=-1)

        logits = self.gate_mlp(g_in) / self.temp
        w = F.softmax(logits, dim=-1)
        return w, logits, hp, hv, s_cos, y_cos


def train_router_variant(tr_feat, va_feat, mode, seed, device, epochs=60, lr=1.5e-3):
    set_seed(seed)
    net = AblationRouterMetaNet(mode=mode).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    rank_fn = PairwiseRankingLoss(margin=0.025)

    N_tr = len(tr_feat["gt"])
    tp_tr, vq_tr, yr_tr, gt_tr = (
        tr_feat["t_prompt"].to(device),
        tr_feat["v_qformer"].to(device),
        tr_feat["y_ret_ae50_full"].to(device),
        tr_feat["gt"].to(device),
    )
    tp_va, vq_va, yr_va, gt_va_np = (
        va_feat["t_prompt"].to(device),
        va_feat["v_qformer"].to(device),
        va_feat["y_ret_ae50_full"].to(device),
        va_feat["gt"].numpy(),
    )
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    best_srcc, best_sd = -2.0, None
    for _ in range(epochs):
        net.train()
        perm = torch.randperm(N_tr, generator=gen, device=device)
        for i0 in range(0, N_tr, 128):
            idx = perm[i0 : i0 + 128]
            opt.zero_grad()
            w, _, _, _, _, y_cos = net(tp_tr[idx], vq_tr[idx])
            y_meta = (1.0 - ALPHA_COS) * (w * yr_tr[idx]).sum(dim=-1) + ALPHA_COS * y_cos
            loss = F.mse_loss(y_meta, gt_tr[idx]) + 0.50 * rank_fn(y_meta, gt_tr[idx])
            loss.backward()
            opt.step()
        sch.step()
        net.eval()
        with torch.no_grad():
            wv, _, _, _, _, ycv = net(tp_va, vq_va)
            ymv = (1.0 - ALPHA_COS) * (wv * yr_va).sum(dim=-1) + ALPHA_COS * ycv
            sv, _ = compute_srcc_plcc(ymv.cpu().numpy(), gt_va_np)
            if not np.isnan(sv) and sv > best_srcc:
                best_srcc = float(sv)
                best_sd = {k: v.cpu().clone() for k, v in net.state_dict().items()}
    net.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
    net.eval()
    return net


# ==================================================================================================
# LIGHTWEIGHT CACHED WRAPPER FOR DUAL-LAYER UnifiedMARQFormer (SUITE 4B: L4 vs L10 vs L4+L10)
# ==================================================================================================
class CachedUnifiedDualTapQFormer(nn.Module):
    """Wraps `UnifiedMARQFormer` (`best_of_all_v2.pth`) without heavy ViT-g/14 for fast L4 vs L10 TTA."""
    def __init__(self, ckpt_path, device):
        super().__init__()
        full_m = UnifiedMARQFormer(device="cpu")
        sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if "model_state_dict" in sd:
            sd = sd["model_state_dict"]
        full_m.load_state_dict(sd, strict=False)
        if hasattr(full_m.model, "visual_encoder"):
            del full_m.model.visual_encoder
        if hasattr(full_m.model, "ln_vision"):
            del full_m.model.ln_vision
        self.u = full_m.to(device)
        self.model = self.u.model
        self.device = device

    def forward_dual_cached(self, img_emb, input_ids, mm_mask, need_l4=False, need_l10=False):
        B = img_emb.size(0)
        img_atts = torch.ones(img_emb.size()[:-1], dtype=torch.long, device=self.device)
        query_tokens = self.model.query_tokens.expand(B, -1, -1)
        mm_out = self.model.Qformer.bert(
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
        h_pooled, _ = self.u.pooler(mm_q)
        pred_mm = self.u.regressor_mm(h_pooled)
        p_l4 = self.u.desc_heads_l4(self.u._inter_early[:, :n_q, :].float()) if need_l4 else None
        p_l10 = self.u.desc_heads_l10(self.u._inter_deep[:, :n_q, :].float()) if need_l10 else None
        return {"pred_mm": pred_mm, "mm_mean": mm_mean, "pred_embs_l4": p_l4, "pred_embs_l10": p_l10}


def main():
    t_start = time.time()
    set_seed(42)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("=" * 120, flush=True)
    print(f"MASTER CAUSAL & STRUCTURAL ABLATION SUITE (2026) | Device: {device}", flush=True)
    print(f"Output Directory: {MASTER_OUT_DIR}", flush=True)
    print("=" * 120, flush=True)

    # 1. Load all shared caches & 6 datasets (1 In-Domain + 5 Cross-Domain)
    emb_evalmi = torch.load(EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    emb_cross = torch.load(CROSS_EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    a3k_dir = "/home/ovais/QFormer_IQA_TTA/dataset/a3k_800"
    a3k_emb = torch.load(os.path.join(a3k_dir, "a3k_800_ae50_embeddings.pt"), map_location="cpu", weights_only=False)
    merged_emb = {**emb_evalmi, **emb_cross, **a3k_emb}
    galleries = torch.load(GALLERY_CACHE_PT, map_location=device, weights_only=False)

    bundle = torch.load(EVALMI_METAGATE_BUNDLE_PT, map_location="cpu", weights_only=False)
    train_800 = bundle["train_data"]
    val_400 = bundle["val_data"]
    aghi_800 = bundle["aghi_data"]
    a20k_1320 = bundle["a20k_data"]
    qeval_500 = bundle["qeval_data"]

    df_a3k_pt1 = pd.read_csv(os.path.join(a3k_dir, "a3k_800_PT1_normalized.csv"))
    df_a3k_pt1["gen_answer"] = df_a3k_pt1["pt1_gen_answer"]
    df_a3k_pt1 = load_per_aspect_desc_df(
        df_a3k_pt1, "/home/ovais/QFormer_IQA_TTA/checkpoints/cross_dataset_4desc/A3K_800_4desc.csv"
    )
    a3k_800 = build_data_dict(
        df_a3k_pt1,
        os.path.join(a3k_dir, "images"),
        os.path.join(a3k_dir, "a3k_800_vit_cache.pt"),
        a3k_emb,
        device,
    )

    hpd_full = torch.load(HPD_FEATURES_CACHE_PT, map_location="cpu", weights_only=False)
    df_pairs_full = pd.read_csv(HPD_CSV)
    df_pairs_full.columns = df_pairs_full.columns.str.strip()
    hpd_800, df_pairs_hpd800 = prepare_hpd_800_split(hpd_full, df_pairs_full, seed=42)
    del hpd_full

    for d_item in (train_800, val_400, aghi_800, a20k_1320, qeval_500, a3k_800, hpd_800):
        ensure_quality_desc_col(d_item)

    # Keep `tok_tr_raw` before `prepare_ordered_cache_arrays` clears `cached_batches` on train_800!
    model = LightweightL10OnlyMeanPoolQFormer(device=device, tap_deep=10).to(device)
    qf_seed42_sd = torch.load(os.path.join(OUT_DIR, "qformer_l10only_meanpool_seq.pth"), map_location="cpu", weights_only=False)
    mn_seed42_sd = torch.load(os.path.join(OUT_DIR, "metanet_clean_pureret_with_ycos_384d.pth"), map_location="cpu", weights_only=False)
    model.load_state_dict(qf_seed42_sd)
    model.eval()

    tok_tr_800 = pretokenize_split_batches(model, train_800)
    tok_va_400_raw = pretokenize_split_batches(model, val_400)
    tr_feat_s42 = extract_train_val_stage1_features(model, train_800, tok_tr_800, merged_emb, galleries, device, mask_self=True)
    va_feat_s42 = extract_train_val_stage1_features(model, val_400, tok_va_400_raw, merged_emb, galleries, device, mask_self=False)

    all_6_benchmarks = [
        (9, "EvalMI-Val (400) [In-Domain]", val_400, 25, 25, "srcc_plcc", None),
        (2, "AGIQA-3K (800)", a3k_800, 20, 25, "srcc_plcc", None),
        (4, "HPDv2 (800) [Prompt-Coherent]", hpd_800, 15, 20, "pair_acc", df_pairs_hpd800),
        (0, "AGHI-QA (800)", aghi_800, 25, 25, "srcc_plcc", None),
        (3, "Q-Eval-Sub (500)", qeval_500, 25, 25, "srcc_plcc", None),
        (1, "AGIQA-20K (1320)", a20k_1320, 25, 25, "srcc_plcc", None),
    ]

    for _, _, d_sp, _, _, _, _ in all_6_benchmarks:
        prepare_ordered_cache_arrays(d_sp)

    # Pre-build canonical Seed-42 prompt-coherent batches (`BS=64` and `BS=16`) & Stage-1 features once!
    batches_bs64 = {}
    batches_bs16 = {}
    s1_feats_s42 = {}
    for ds_idx, ds_label, d_sp, _, _, _, _ in all_6_benchmarks:
        tb64 = build_prompt_coherent_batches(model, d_sp, seed=42, ds_idx=ds_idx, max_batch_size=64)
        s1_out = extract_stage1_features_pureret_full(model, d_sp, tb64, merged_emb, galleries, device)
        batches_bs64[ds_label] = tb64
        s1_feats_s42[ds_label] = s1_out

        tb16 = build_prompt_coherent_batches(model, d_sp, seed=42, ds_idx=ds_idx, max_batch_size=16)
        # Attach `text_feat_fixed` onto tb16 using the same `quality_desc` features
        qdesc_all = d_sp["df"]["quality_desc"].fillna("").astype(str).tolist()
        _, tfeat_qd, _ = model.encode_text_batch(qdesc_all)
        tfeat_qd_cpu = tfeat_qd.cpu()
        for b16 in tb16:
            b16["text_feat_fixed"] = tfeat_qd_cpu[b16["idxs"]]
        batches_bs16[ds_label] = tb16

    base_meta = CleanMetaNet(use_shared=False, use_cos_in_gate=False, hidden_dim=128, dropout=0.15, temp=0.65).to(device)
    base_meta.load_state_dict(mn_seed42_sd)
    base_meta.eval()

    # ==============================================================================================
    # SUITE 1: PROPAGATING STAGE-1 CleanMetaNet OBJECTIVES INTO STAGE-2 TTA (ALL 6 DATASETS)
    # ==============================================================================================
    s1_prop_csv = os.path.join(MASTER_OUT_DIR, "suite1_stage1_to_stage2_propagation.csv")
    trained_s1_nets = {"S1_00_Full_4Loss_Locked": (base_meta, None)}

    s1_specs = [
        ("S1_01_LOO_NoMOSBT",       1.00, 0.50, 0.35, 0.00, False),
        ("S1_02_LOO_NoKL",          1.00, 0.50, 0.00, 0.06, False),
        ("S1_03_MSE_Plus_Rank",     1.00, 0.50, 0.00, 0.00, False),
        ("S1_04_Only_MSE",          1.00, 0.00, 0.00, 0.00, False),
        ("S1_05_Only_Rank_SrcCal",  0.00, 0.50, 0.00, 0.00, True),
    ]
    for s1_name, wm, wr, wk, wb, need_src_cal in s1_specs:
        mn_tmp = train_stage1_ablation_metanet(tr_feat_s42, va_feat_s42, wm, wr, wk, wb, seed=42, device=device)
        cal_dict = None
        if need_src_cal:
            with torch.no_grad():
                w_tr, _, _, _, _, yc_tr = mn_tmp(tr_feat_s42["t_prompt"].to(device), tr_feat_s42["v_qformer"].to(device))
                ymg4_tr = ((1.0 - ALPHA_COS) * (w_tr.cpu() * tr_feat_s42["y_ret_ae50_full"]).sum(dim=-1) + ALPHA_COS * yc_tr.cpu()).numpy()
                gt_tr_np = tr_feat_s42["gt"].numpy()
                a_mg4, b_mg4 = fit_ols_calibration(ymg4_tr, gt_tr_np)
                a_cos, b_cos = fit_ols_calibration(yc_tr.cpu().numpy(), gt_tr_np)
                cal_dict = {"mg4_ab": (a_mg4, b_mg4), "cos_ab": (a_cos, b_cos)}
        trained_s1_nets[s1_name] = (mn_tmp, cal_dict)

    if not os.path.exists(s1_prop_csv):
        print("\n" + "=" * 120, flush=True)
        print(">>> [SUITE 1/5] Stage-1 CleanMetaNet Objective Propagation into Stage-2 TTA (6 Datasets)", flush=True)
        print("=" * 120, flush=True)
        t_s1 = time.time()
        suite1_rows = []

        s2_configs_s1 = [
            ("S2_Full4_MSE",          1.00, 0.20, 0.40, 0.15, "raw_mse"),
            ("S2_Desc50_Cos128_MSE",  1.00, 0.00, 0.00, 0.15, "raw_mse"),
            ("S2_Desc50_Dual_ZSAnch", 1.00, 0.00, 0.40, 0.15, "zs_anchored"),
        ]

        for s1_name, (mn_cur, cal_d) in trained_s1_nets.items():
            for prior_mix_tag, use_pure_mg4 in [("Mix_50S1_50MG4", False), ("Pure_100MG4", True)]:
                if prior_mix_tag == "Pure_100MG4" and s1_name not in ("S1_00_Full_4Loss_Locked", "S1_03_MSE_Plus_Rank", "S1_05_Only_Rank_SrcCal"):
                    continue
                for s2_tag, wd10, witc, wpri, wcos, lmode in s2_configs_s1:
                    for _, ds_label, d_sp, final_step, max_step, mmode, pairs_df in all_6_benchmarks:
                        bf = s1_feats_s42[ds_label]
                        N_ds = len(d_sp["df"])
                        pred_zs_np = bf["pred_zs"].numpy()
                        s1_np = bf["S1_pt_gen"].numpy()
                        with torch.no_grad():
                            w_d, _, _, _, _, yc_d = mn_cur(bf["t_prompt"].to(device), bf["v_qformer"].to(device))
                            w_cpu = w_d.cpu()
                            yc_np = yc_d.cpu().numpy()
                        y_mg4_np = (1.0 - ALPHA_COS) * (w_cpu * bf["y_ret_ae50_full"]).sum(dim=-1).numpy() + ALPHA_COS * yc_np
                        cos_ab = None
                        if cal_d is not None:
                            a_m, b_m = cal_d["mg4_ab"]
                            y_mg4_np = a_m * y_mg4_np + b_m
                            cos_ab = cal_d["cos_ab"]

                        y_prior_np = y_mg4_np if use_pure_mg4 else (0.50 * s1_np + 0.50 * y_mg4_np)
                        pure_by_step, _, _ = run_flexible_stage2_tta(
                            model=model,
                            meta_net=mn_cur,
                            w_cpu=w_cpu,
                            y_inloop_np=y_prior_np,
                            t_prompt_all=bf["t_prompt"],
                            N=N_ds,
                            tok_batches=batches_bs64[ds_label],
                            device=device,
                            w_d10=wd10, w_itc=witc, w_pri=wpri, w_cos=wcos,
                            loss_mode=lmode,
                            max_step=max_step,
                            cos_cal_ab=cos_ab,
                        )
                        mg4_metric = (
                            round(float(compute_srcc_plcc(y_mg4_np, d_sp["gt"].numpy())[0]), 4)
                            if mmode == "srcc_plcc"
                            else round(float(eval_hpd_metrics_safe(pairs_df, d_sp, y_mg4_np)["pair_acc"]), 2)
                        )
                        rec = evaluate_trajectory_record(
                            ds_label, mmode, final_step, d_sp, pairs_df, pred_zs_np, y_prior_np, pure_by_step,
                            meta_cols={
                                "s1_teacher": s1_name,
                                "prior_mix": prior_mix_tag,
                                "s2_objective": s2_tag,
                                "standalone_ymg4": mg4_metric,
                            },
                        )
                        suite1_rows.append(rec)
                    print(
                        f"  [Suite1] {s1_name:<25} | {prior_mix_tag:<14} | {s2_tag:<22} -> "
                        f"A20K Pure={suite1_rows[-1]['pure_final_srcc']:.4f} Blend={suite1_rows[-1]['blend_final_srcc']:.4f} | "
                        f"AGHI Pure={suite1_rows[-3]['pure_final_srcc']:.4f} | HPD Blend={suite1_rows[-4]['blend_final_srcc']:.2f}%",
                        flush=True,
                    )
        pd.DataFrame(suite1_rows).to_csv(s1_prop_csv, index=False)
        print(f"✓ Saved Suite 1 ({len(suite1_rows)} rows, {time.time()-t_s1:.1f}s) -> {s1_prop_csv}", flush=True)
    else:
        print(f"✓ Suite 1 already exists -> {s1_prop_csv}", flush=True)

    # ==============================================================================================
    # SUITE 2: SCALE-FREE OBJECTIVES VS. RAW MSE ACROSS ALL 6 DATASETS (`BS=64` & `BS=16` + 5-SEED)
    # ==============================================================================================
    s2_sf_csv = os.path.join(MASTER_OUT_DIR, "suite2_scalefree_vs_mse_bs64_bs16.csv")
    if not os.path.exists(s2_sf_csv):
        print("\n" + "=" * 120, flush=True)
        print(">>> [SUITE 2/5] Scale-Free Alignment vs. Raw MSE Across All 6 Datasets (BS=64 & BS=16, Zero ITC)", flush=True)
        print("=" * 120, flush=True)
        t_s2 = time.time()
        suite2_rows = []

        loss_variants_s2 = [
            ("00_Full4_RawMSE",                  1.00, 0.20, 0.40, 0.15, "raw_mse"),
            ("01_Desc50_Plus_Cos128_RawMSE",     1.00, 0.00, 0.00, 0.15, "raw_mse"),
            ("02_Only_Desc50",                   1.00, 0.00, 0.00, 0.00, "raw_mse"),
            ("03_Desc50_Plus_PurePLCC_Dual",     1.00, 0.00, 0.40, 0.15, "pure_plcc"),
            ("04_Desc50_Plus_ZSAnch_Cos128",     1.00, 0.00, 0.00, 0.15, "zs_anchored"),
            ("05_Desc50_Plus_ZSAnch_MM",         1.00, 0.00, 0.40, 0.00, "zs_anchored"),
            ("06_Desc50_Plus_ZSAnch_Dual_NoITC", 1.00, 0.00, 0.40, 0.15, "zs_anchored"),
            ("07_Desc50_Plus_PairRank_Dual",     1.00, 0.00, 0.40, 0.15, "pairwise_rank"),
        ]

        # Test with Clean `MSE+Rank` MetaNet AND Standard Locked MetaNet!
        mn_clean, _ = trained_s1_nets["S1_03_MSE_Plus_Rank"]
        for batch_sz, batch_map in [(64, batches_bs64), (16, batches_bs16)]:
            for teacher_tag, mn_use in [("Locked_Full4_MetaNet", base_meta), ("Clean_MSERank_MetaNet", mn_clean)]:
                if batch_sz == 16 and teacher_tag == "Locked_Full4_MetaNet":
                    # Keep BS=16 focused on key baselines + Clean_MSERank_MetaNet
                    active_lvars = [loss_variants_s2[0], loss_variants_s2[1], loss_variants_s2[6]]
                else:
                    active_lvars = loss_variants_s2

                for v_name, wd10, witc, wpri, wcos, lmode in active_lvars:
                    for _, ds_label, d_sp, final_step, max_step, mmode, pairs_df in all_6_benchmarks:
                        bf = s1_feats_s42[ds_label]
                        N_ds = len(d_sp["df"])
                        pred_zs_np = bf["pred_zs"].numpy()
                        s1_np = bf["S1_pt_gen"].numpy()
                        with torch.no_grad():
                            w_d, _, _, _, _, yc_d = mn_use(bf["t_prompt"].to(device), bf["v_qformer"].to(device))
                            w_cpu = w_d.cpu()
                            yc_np = yc_d.cpu().numpy()
                        y_mg4_np = (1.0 - ALPHA_COS) * (w_cpu * bf["y_ret_ae50_full"]).sum(dim=-1).numpy() + ALPHA_COS * yc_np
                        y_prior_np = 0.50 * s1_np + 0.50 * y_mg4_np

                        pure_by_step, _, _ = run_flexible_stage2_tta(
                            model=model,
                            meta_net=mn_use,
                            w_cpu=w_cpu,
                            y_inloop_np=y_prior_np,
                            t_prompt_all=bf["t_prompt"],
                            N=N_ds,
                            tok_batches=batch_map[ds_label],
                            device=device,
                            w_d10=wd10, w_itc=witc, w_pri=wpri, w_cos=wcos,
                            loss_mode=lmode,
                            max_step=max_step,
                        )
                        rec = evaluate_trajectory_record(
                            ds_label, mmode, final_step, d_sp, pairs_df, pred_zs_np, y_prior_np, pure_by_step,
                            meta_cols={
                                "batch_size": batch_sz,
                                "s1_teacher": teacher_tag,
                                "s2_variant": v_name,
                                "loss_mode": lmode,
                            },
                        )
                        suite2_rows.append(rec)
                    print(
                        f"  [Suite2 BS={batch_sz:2d} | {teacher_tag:<21} | {v_name:<30}] "
                        f"A20K Pure={suite2_rows[-1]['pure_final_srcc']:.4f} (Peak={suite2_rows[-1]['peak_pure_srcc']:.4f}) | "
                        f"AGHI Pure={suite2_rows[-3]['pure_final_srcc']:.4f} | QEval Pure={suite2_rows[-2]['pure_final_srcc']:.4f} | "
                        f"HPD Blend={suite2_rows[-4]['blend_final_srcc']:.2f}%",
                        flush=True,
                    )
        pd.DataFrame(suite2_rows).to_csv(s2_sf_csv, index=False)
        print(f"✓ Saved Suite 2 ({len(suite2_rows)} rows, {time.time()-t_s2:.1f}s) -> {s2_sf_csv}", flush=True)
    else:
        print(f"✓ Suite 2 already exists -> {s2_sf_csv}", flush=True)

    # Suite 2B: 5-Seed Verification (`Seeds = [42..46]`) of Clean Zero-ITC Scale-Free Winner vs Full_4Loss
    s2_5seed_csv = os.path.join(MASTER_OUT_DIR, "suite2b_5seed_clean_scalefree_summary.csv")
    if not os.path.exists(s2_5seed_csv):
        print("\n>>> [SUITE 2B] 5-Seed Verification of Clean `MSERank_MetaNet + Desc50_ZSAnch_Dual_NoITC`...", flush=True)
        t_2b = time.time()
        raw_5s = []
        for seed in SEEDS:
            set_seed(seed)
            if seed == 42:
                q_sd = qf_seed42_sd
                m_locked_sd = mn_seed42_sd
            else:
                q_sd = torch.load(os.path.join(SEED_CKPT_DIR, f"qformer_seed_{seed}.pth"), map_location="cpu", weights_only=False)
                m_locked_sd = torch.load(os.path.join(SEED_CKPT_DIR, f"metanet_seed_{seed}.pth"), map_location="cpu", weights_only=False)
            model.load_state_dict(q_sd)
            model.eval()

            tr_f_s = extract_train_val_stage1_features(model, train_800, tok_tr_800, merged_emb, galleries, device, mask_self=True)
            va_f_s = extract_train_val_stage1_features(model, val_400, tok_va_400_raw, merged_emb, galleries, device, mask_self=False)
            mn_clean_s = train_stage1_ablation_metanet(tr_f_s, va_f_s, 1.00, 0.50, 0.00, 0.00, seed=seed, device=device)
            mn_lock_s = CleanMetaNet(use_shared=False, use_cos_in_gate=False, hidden_dim=128, dropout=0.15, temp=0.65).to(device)
            mn_lock_s.load_state_dict(m_locked_sd)
            mn_lock_s.eval()

            for ds_idx, ds_label, d_sp, final_step, max_step, mmode, pairs_df in all_6_benchmarks:
                tb_s = build_prompt_coherent_batches(model, d_sp, seed=seed, ds_idx=ds_idx, max_batch_size=64)
                bf_s = extract_stage1_features_pureret_full(model, d_sp, tb_s, merged_emb, galleries, device)
                N_ds = len(d_sp["df"])
                pred_zs_np = bf_s["pred_zs"].numpy()
                s1_np = bf_s["S1_pt_gen"].numpy()

                for tag_5s, mn_cur, wd10, witc, wpri, wcos, lmode in [
                    ("Clean_ZeroITC_ZSAnch_Dual", mn_clean_s, 1.00, 0.00, 0.40, 0.15, "zs_anchored"),
                    ("Clean_ZeroITC_ZSAnch_Cos2Loss", mn_clean_s, 1.00, 0.00, 0.00, 0.15, "zs_anchored"),
                    ("Locked_ZSAnch_Dual_NoITC", mn_lock_s, 1.00, 0.00, 0.40, 0.15, "zs_anchored"),
                ]:
                    with torch.no_grad():
                        wd, _, _, _, _, ycd = mn_cur(bf_s["t_prompt"].to(device), bf_s["v_qformer"].to(device))
                        w_cpu = wd.cpu()
                        yc_np = ycd.cpu().numpy()
                    ymg4_np = (1.0 - ALPHA_COS) * (w_cpu * bf_s["y_ret_ae50_full"]).sum(dim=-1).numpy() + ALPHA_COS * yc_np
                    ypri_np = 0.50 * s1_np + 0.50 * ymg4_np
                    pure_by_st, _, _ = run_flexible_stage2_tta(
                        model=model, meta_net=mn_cur, w_cpu=w_cpu, y_inloop_np=ypri_np,
                        t_prompt_all=bf_s["t_prompt"], N=N_ds, tok_batches=tb_s, device=device,
                        w_d10=wd10, w_itc=witc, w_pri=wpri, w_cos=wcos, loss_mode=lmode, max_step=max_step,
                    )
                    rec = evaluate_trajectory_record(
                        ds_label, mmode, final_step, d_sp, pairs_df, pred_zs_np, ypri_np, pure_by_st,
                        meta_cols={"seed": seed, "method": tag_5s},
                    )
                    raw_5s.append(rec)

        df_raw_5s = pd.DataFrame(raw_5s)
        df_raw_5s.to_csv(os.path.join(MASTER_OUT_DIR, "suite2b_5seed_clean_scalefree_raw.csv"), index=False)
        sum_5s = []
        for _, ds_label, _, fstep, _, mmode, _ in all_6_benchmarks:
            for mtag in ["Clean_ZeroITC_ZSAnch_Dual", "Clean_ZeroITC_ZSAnch_Cos2Loss", "Locked_ZSAnch_Dual_NoITC"]:
                sub = df_raw_5s[(df_raw_5s["dataset"] == ds_label) & (df_raw_5s["method"] == mtag)]
                if mmode == "srcc_plcc":
                    sum_5s.append({
                        "dataset": ds_label, "method": mtag, "n_seeds": len(sub), "final_step": fstep,
                        "zero_shot": f"{sub['zs_srcc'].mean():.4f}±{sub['zs_srcc'].std(ddof=0):.4f}",
                        "step0_blend": f"{sub['step0_blend_srcc'].mean():.4f}±{sub['step0_blend_srcc'].std(ddof=0):.4f}",
                        "pure_final": f"{sub['pure_final_srcc'].mean():.4f}±{sub['pure_final_srcc'].std(ddof=0):.4f} ({sub['pure_gain_srcc'].mean():+.4f})",
                        "peak_pure": f"{sub['peak_pure_srcc'].mean():.4f}±{sub['peak_pure_srcc'].std(ddof=0):.4f}",
                        "blend_final": f"{sub['blend_final_srcc'].mean():.4f}±{sub['blend_final_srcc'].std(ddof=0):.4f} ({sub['blend_gain_srcc'].mean():+.4f})",
                        "blend_plcc": f"{sub['blend_final_plcc'].mean():.4f}±{sub['blend_final_plcc'].std(ddof=0):.4f}",
                    })
                else:
                    sum_5s.append({
                        "dataset": ds_label, "method": mtag, "n_seeds": len(sub), "final_step": fstep,
                        "zero_shot": f"{sub['zs_srcc'].mean():.2f}±{sub['zs_srcc'].std(ddof=0):.2f}%",
                        "step0_blend": f"{sub['step0_blend_srcc'].mean():.2f}±{sub['step0_blend_srcc'].std(ddof=0):.2f}%",
                        "pure_final": f"{sub['pure_final_srcc'].mean():.2f}±{sub['pure_final_srcc'].std(ddof=0):.2f}% ({sub['pure_gain_srcc'].mean():+.2f}%)",
                        "peak_pure": f"{sub['peak_pure_srcc'].mean():.2f}±{sub['peak_pure_srcc'].std(ddof=0):.2f}%",
                        "blend_final": f"{sub['blend_final_srcc'].mean():.2f}±{sub['blend_final_srcc'].std(ddof=0):.2f}% ({sub['blend_gain_srcc'].mean():+.2f}%)",
                        "blend_plcc": "N/A",
                    })
        df_sum_5s = pd.DataFrame(sum_5s)
        df_sum_5s.to_csv(s2_5seed_csv, index=False)
        print(df_sum_5s.to_string(index=False), flush=True)
        print(f"✓ Saved Suite 2B 5-Seed Summary ({time.time()-t_2b:.1f}s) -> {s2_5seed_csv}", flush=True)
        # Restore Seed-42 weights on `model`
        model.load_state_dict(qf_seed42_sd)
        model.eval()
    else:
        print(f"✓ Suite 2B already exists -> {s2_5seed_csv}", flush=True)

    # ==============================================================================================
    # SUITE 3: 4-ASPECT NECESSITY (LOO & SINGLES) + ROUTER TOPOLOGY ABLATION (ALL 6 DATASETS)
    # ==============================================================================================
    s3a_csv = os.path.join(MASTER_OUT_DIR, "suite3a_aspect_loo_and_singles.csv")
    mn_clean, _ = trained_s1_nets["S1_03_MSE_Plus_Rank"]
    if not os.path.exists(s3a_csv):
        print("\n" + "=" * 120, flush=True)
        print(">>> [SUITE 3A/5] Leave-One-Aspect-Out & Single-Aspect TTA Across All 6 Datasets", flush=True)
        print("=" * 120, flush=True)
        t_3a = time.time()
        aspect_configs = [
            ("A0_All_4_Aspects",  [1.0, 1.0, 1.0, 1.0]),
            ("A1_LOO_NoTech",     [0.0, 1.0, 1.0, 1.0]),
            ("A2_LOO_NoAes",      [1.0, 0.0, 1.0, 1.0]),
            ("A3_LOO_NoNat",      [1.0, 1.0, 0.0, 1.0]),
            ("A4_LOO_NoDef",      [1.0, 1.0, 1.0, 0.0]),
            ("A5_Only_Technical", [1.0, 0.0, 0.0, 0.0]),
            ("A6_Only_Aesthetics",[0.0, 1.0, 0.0, 0.0]),
            ("A7_Only_Naturalness",[0.0, 0.0, 1.0, 0.0]),
            ("A8_Only_Defects",   [0.0, 0.0, 0.0, 1.0]),
        ]
        rows_3a = []
        for asp_tag, mask_list in aspect_configs:
            mask_t = torch.tensor(mask_list, dtype=torch.float32).unsqueeze(0)  # [1, 4]
            for _, ds_label, d_sp, final_step, max_step, mmode, pairs_df in all_6_benchmarks:
                bf = s1_feats_s42[ds_label]
                N_ds = len(d_sp["df"])
                pred_zs_np = bf["pred_zs"].numpy()
                s1_np = bf["S1_pt_gen"].numpy()
                with torch.no_grad():
                    w_raw, _, _, _, _, yc_d = mn_clean(bf["t_prompt"].to(device), bf["v_qformer"].to(device))
                    w_masked = w_raw.cpu() * mask_t
                    w_cpu = w_masked / (w_masked.sum(dim=-1, keepdim=True) + 1e-8)
                    yc_np = yc_d.cpu().numpy()

                y_mg4_np = (1.0 - ALPHA_COS) * (w_cpu * bf["y_ret_ae50_full"]).sum(dim=-1).numpy() + ALPHA_COS * yc_np
                y_prior_np = 0.50 * s1_np + 0.50 * y_mg4_np

                pure_by_st, _, _ = run_flexible_stage2_tta(
                    model=model, meta_net=mn_clean, w_cpu=w_cpu, y_inloop_np=y_prior_np,
                    t_prompt_all=bf["t_prompt"], N=N_ds, tok_batches=batches_bs64[ds_label], device=device,
                    w_d10=1.00, w_itc=0.00, w_pri=0.40, w_cos=0.15, loss_mode="zs_anchored", max_step=max_step,
                )
                mg4_m = (
                    round(float(compute_srcc_plcc(y_mg4_np, d_sp["gt"].numpy())[0]), 4)
                    if mmode == "srcc_plcc"
                    else round(float(eval_hpd_metrics_safe(pairs_df, d_sp, y_mg4_np)["pair_acc"]), 2)
                )
                rec = evaluate_trajectory_record(
                    ds_label, mmode, final_step, d_sp, pairs_df, pred_zs_np, y_prior_np, pure_by_st,
                    meta_cols={"aspect_subset": asp_tag, "standalone_ymg4": mg4_m},
                )
                rows_3a.append(rec)
            print(
                f"  [Suite3A | {asp_tag:<20}] AGHI Pure={rows_3a[-3]['pure_final_srcc']:.4f} (yMG4={rows_3a[-3]['standalone_ymg4']}) | "
                f"A20K Pure={rows_3a[-1]['pure_final_srcc']:.4f} | QEval Pure={rows_3a[-2]['pure_final_srcc']:.4f} | "
                f"HPD Blend={rows_3a[-4]['blend_final_srcc']:.2f}%",
                flush=True,
            )
        pd.DataFrame(rows_3a).to_csv(s3a_csv, index=False)
        print(f"✓ Saved Suite 3A ({time.time()-t_3a:.1f}s) -> {s3a_csv}", flush=True)
    else:
        print(f"✓ Suite 3A already exists -> {s3a_csv}", flush=True)

    s3b_csv = os.path.join(MASTER_OUT_DIR, "suite3b_router_architectures.csv")
    if not os.path.exists(s3b_csv):
        print("\n>>> [SUITE 3B/5] Router Input & Hadamard Interaction Ablation Across All 6 Datasets...", flush=True)
        t_3b = time.time()
        router_specs = [
            ("R0_Uniform_025_NoRouter",  None),
            ("R1_Prompt_Only_128D",      "prompt_only"),
            ("R2_Visual_Only_128D",      "visual_only"),
            ("R3_Linear_Concat_256D",    "concat"),
            ("R4_Hadamard_Only_128D",    "hadamard"),
            ("R5_Full_Bilinear_384D",    "full"),
        ]
        rows_3b = []
        for r_tag, r_mode in router_specs:
            r_net = mn_clean if r_mode is None else train_router_variant(tr_feat_s42, va_feat_s42, r_mode, seed=42, device=device)
            for _, ds_label, d_sp, final_step, max_step, mmode, pairs_df in all_6_benchmarks:
                bf = s1_feats_s42[ds_label]
                N_ds = len(d_sp["df"])
                pred_zs_np = bf["pred_zs"].numpy()
                s1_np = bf["S1_pt_gen"].numpy()
                with torch.no_grad():
                    w_d, _, _, _, _, yc_d = r_net(bf["t_prompt"].to(device), bf["v_qformer"].to(device))
                    if r_mode is None:
                        w_cpu = torch.full((N_ds, 4), 0.25, dtype=torch.float32)
                        y_mg4_np = (w_cpu * bf["y_ret_ae50_full"]).sum(dim=-1).numpy()
                    else:
                        w_cpu = w_d.cpu()
                        y_mg4_np = (1.0 - ALPHA_COS) * (w_cpu * bf["y_ret_ae50_full"]).sum(dim=-1).numpy() + ALPHA_COS * yc_d.cpu().numpy()

                y_prior_np = 0.50 * s1_np + 0.50 * y_mg4_np
                w_cos_use = 0.00 if r_mode is None else 0.15
                pure_by_st, _, _ = run_flexible_stage2_tta(
                    model=model, meta_net=r_net, w_cpu=w_cpu, y_inloop_np=y_prior_np,
                    t_prompt_all=bf["t_prompt"], N=N_ds, tok_batches=batches_bs64[ds_label], device=device,
                    w_d10=1.00, w_itc=0.00, w_pri=0.40, w_cos=w_cos_use, loss_mode="zs_anchored", max_step=max_step,
                )
                mg4_m = (
                    round(float(compute_srcc_plcc(y_mg4_np, d_sp["gt"].numpy())[0]), 4)
                    if mmode == "srcc_plcc"
                    else round(float(eval_hpd_metrics_safe(pairs_df, d_sp, y_mg4_np)["pair_acc"]), 2)
                )
                rec = evaluate_trajectory_record(
                    ds_label, mmode, final_step, d_sp, pairs_df, pred_zs_np, y_prior_np, pure_by_st,
                    meta_cols={"router_arch": r_tag, "standalone_ymg4": mg4_m},
                )
                rows_3b.append(rec)
            print(
                f"  [Suite3B | {r_tag:<25}] AGHI yMG4={rows_3b[-3]['standalone_ymg4']} Pure={rows_3b[-3]['pure_final_srcc']:.4f} | "
                f"A20K yMG4={rows_3b[-1]['standalone_ymg4']} Pure={rows_3b[-1]['pure_final_srcc']:.4f} | "
                f"HPD yMG4={rows_3b[-4]['standalone_ymg4']}% Blend={rows_3b[-4]['blend_final_srcc']:.2f}%",
                flush=True,
            )
        pd.DataFrame(rows_3b).to_csv(s3b_csv, index=False)
        print(f"✓ Saved Suite 3B ({time.time()-t_3b:.1f}s) -> {s3b_csv}", flush=True)
    else:
        print(f"✓ Suite 3B already exists -> {s3b_csv}", flush=True)

    # ==============================================================================================
    # SUITE 4: CAUSAL FALSIFICATION (`SHUFFLED-4DESC`), VLM BASELINES, TAP DEPTH (`L4 vs L10`), & NON-COT
    # ==============================================================================================
    s4a_csv = os.path.join(MASTER_OUT_DIR, "suite4a_falsification_and_vlm_baselines.csv")
    if not os.path.exists(s4a_csv):
        print("\n" + "=" * 120, flush=True)
        print(">>> [SUITE 4A/5] Causal Falsification (`Shuffled-4Desc` / `Random-Gaussian`) & Weak-to-Strong Baselines", flush=True)
        print("=" * 120, flush=True)
        t_4a = time.time()
        vlm_direct_path = "/home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/true_vlm_direct_scores_800.pt"
        vlm_direct_bundle = torch.load(vlm_direct_path, map_location="cpu", weights_only=False) if os.path.exists(vlm_direct_path) else {}

        rows_4a = []
        rng_shuf = np.random.RandomState(2026)
        for _, ds_label, d_sp, final_step, max_step, mmode, pairs_df in all_6_benchmarks:
            bf = s1_feats_s42[ds_label]
            N_ds = len(d_sp["df"])
            pred_zs_np = bf["pred_zs"].numpy()
            s1_np = bf["S1_pt_gen"].numpy()
            y_ret_mean_np = bf["y_ret_ae50_full"].mean(dim=-1).numpy()

            with torch.no_grad():
                wd, _, _, _, _, ycd = mn_clean(bf["t_prompt"].to(device), bf["v_qformer"].to(device))
                w_cpu = wd.cpu()
                yc_np = ycd.cpu().numpy()
            y_mg4_np = (1.0 - ALPHA_COS) * (w_cpu * bf["y_ret_ae50_full"]).sum(dim=-1).numpy() + ALPHA_COS * yc_np
            y_prior_np = 0.50 * s1_np + 0.50 * y_mg4_np

            def _score_static(arr_np, name_tag):
                if mmode == "srcc_plcc":
                    s_v, p_v = compute_srcc_plcc(arr_np, d_sp["gt"].numpy())
                    zs_s, zs_p = compute_srcc_plcc(pred_zs_np, d_sp["gt"].numpy())
                    return {
                        "dataset": ds_label, "condition": name_tag, "metric_mode": mmode,
                        "pure_final_srcc": round(float(s_v), 4), "pure_final_plcc": round(float(p_v), 4),
                        "pure_gain_vs_zs": round(float(s_v - zs_s), 4),
                        "blend_final_srcc": round(float(s_v), 4),
                    }
                else:
                    acc_v = eval_hpd_metrics_safe(pairs_df, d_sp, arr_np)["pair_acc"]
                    zs_a = eval_hpd_metrics_safe(pairs_df, d_sp, pred_zs_np)["pair_acc"]
                    return {
                        "dataset": ds_label, "condition": name_tag, "metric_mode": mmode,
                        "pure_final_srcc": round(float(acc_v), 2), "pure_final_plcc": np.nan,
                        "pure_gain_vs_zs": round(float(acc_v - zs_a), 2),
                        "blend_final_srcc": round(float(acc_v), 2),
                    }

            rows_4a.append(_score_static(pred_zs_np, "B0_ZeroShot_Visual_QFormer"))
            rows_4a.append(_score_static(s1_np, "B1_Unimodal_VLM_Text_MLP (S1_txt)"))
            rows_4a.append(_score_static(y_ret_mean_np, "B2_Pure_SAE50_Gallery_Retrieval (No Visual)"))
            rows_4a.append(_score_static(y_mg4_np, "B3_Stage1_Routed_y_MG4"))
            rows_4a.append(_score_static(y_prior_np, "B4_Stage1_Combined_Teacher (y_prior)"))

            # GT-Oracle Best Static Convex Blend Ceiling `max_{beta in [0,1]} SRCC((1-b)*y_ZS + b*y_prior)`
            best_ora_pred = pred_zs_np
            best_ora_val = -999.0
            for b_grid in np.linspace(0.0, 1.0, 101):
                cand = (1.0 - b_grid) * pred_zs_np + b_grid * y_prior_np
                v_cand = (
                    compute_srcc_plcc(cand, d_sp["gt"].numpy())[0]
                    if mmode == "srcc_plcc"
                    else eval_hpd_metrics_safe(pairs_df, d_sp, cand)["pair_acc"]
                )
                if v_cand > best_ora_val:
                    best_ora_val = v_cand
                    best_ora_pred = cand
            rows_4a.append(_score_static(best_ora_pred, "B5_Cheating_GTOracle_Static_Blend_Ceiling"))

            # Check cached Direct VLM Scalar Prompting scores if matching dataset key exists
            for vk, vv in vlm_direct_bundle.items():
                if isinstance(vv, dict) and ds_label.split()[0] in vk:
                    for sub_k, sub_arr in vv.items():
                        arr_np = np.asarray(sub_arr)
                        if len(arr_np) == N_ds:
                            rows_4a.append(_score_static(arr_np, f"B6_Direct_VLM_Score_{sub_k}"))

            # Falsification 1: `Shuffled-4Desc` (permute image<->description pairing across dataset!)
            perm_idx = rng_shuf.permutation(N_ds)
            shuf_tgt = d_sp["_tgt_embs_ordered"][torch.from_numpy(perm_idx)]
            shuf_w = w_cpu[torch.from_numpy(perm_idx)]
            shuf_ypri = y_prior_np[perm_idx]
            pure_shuf, _, _ = run_flexible_stage2_tta(
                model=model, meta_net=mn_clean, w_cpu=shuf_w, y_inloop_np=shuf_ypri,
                t_prompt_all=bf["t_prompt"], N=N_ds, tok_batches=batches_bs64[ds_label], device=device,
                w_d10=1.00, w_itc=0.00, w_pri=0.40, w_cos=0.15, loss_mode="zs_anchored",
                max_step=max_step, override_tgt_embs=shuf_tgt,
            )
            rec_shuf = _score_static(pure_shuf[final_step], "F1_Falsification_Shuffled_4Desc_BrokenPairing")
            rows_4a.append(rec_shuf)

            # Falsification 2: `Random_Gaussian_Unit_SAE50` (`Desc50` toward random unit vectors)
            gen_g = torch.Generator().manual_seed(2026)
            rand_tgt = F.normalize(torch.randn((N_ds, 4, 50), generator=gen_g), dim=-1)
            pure_rand, _, _ = run_flexible_stage2_tta(
                model=model, meta_net=mn_clean, w_cpu=w_cpu, y_inloop_np=y_prior_np,
                t_prompt_all=bf["t_prompt"], N=N_ds, tok_batches=batches_bs64[ds_label], device=device,
                w_d10=1.00, w_itc=0.00, w_pri=0.00, w_cos=0.00, loss_mode="zs_anchored",
                max_step=max_step, override_tgt_embs=rand_tgt,
            )
            rows_4a.append(_score_static(pure_rand[final_step], "F2_Falsification_RandomGaussian_Desc50"))

            # Genuine Paired TTA (`Pure beta=0` & `Blend beta=0.25`)
            pure_gen, _, _ = run_flexible_stage2_tta(
                model=model, meta_net=mn_clean, w_cpu=w_cpu, y_inloop_np=y_prior_np,
                t_prompt_all=bf["t_prompt"], N=N_ds, tok_batches=batches_bs64[ds_label], device=device,
                w_d10=1.00, w_itc=0.00, w_pri=0.40, w_cos=0.15, loss_mode="zs_anchored", max_step=max_step,
            )
            r_gen = _score_static(pure_gen[final_step], "G1_Genuine_Paired_TTA_Pure_Beta0")
            blend_gen = (1.0 - BETA_UNIV) * pure_gen[final_step] + BETA_UNIV * y_prior_np
            r_gen["blend_final_srcc"] = _score_static(blend_gen, "tmp")["pure_final_srcc"]
            rows_4a.append(r_gen)

            print(
                f"  [Suite4A | {ds_label:<28}] ZS={rows_4a[-9]['pure_final_srcc']} | "
                f"Teacher={rows_4a[-5]['pure_final_srcc']} | Shuf4Desc={rec_shuf['pure_final_srcc']} ({rec_shuf['pure_gain_vs_zs']:+}) | "
                f"GenuinePure={r_gen['pure_final_srcc']} ({r_gen['pure_gain_vs_zs']:+}) | Blend={r_gen['blend_final_srcc']}",
                flush=True,
            )
        pd.DataFrame(rows_4a).to_csv(s4a_csv, index=False)
        print(f"✓ Saved Suite 4A ({time.time()-t_4a:.1f}s) -> {s4a_csv}", flush=True)
    else:
        print(f"✓ Suite 4A already exists -> {s4a_csv}", flush=True)

    # Suite 4B: Layer 4 vs Layer 10 vs Dual (0.3*L4 + 0.7*L10) Tap Depth on `UnifiedMARQFormer` (`best_of_all_v2.pth`)
    s4b_csv = os.path.join(MASTER_OUT_DIR, "suite4b_dual_tap_l4_vs_l10.csv")
    if not os.path.exists(s4b_csv):
        print("\n>>> [SUITE 4B/5] Tap Depth Ablation (`Layer 4` vs `Layer 10` vs `0.3*L4 + 0.7*L10`) on `best_of_all_v2.pth`...", flush=True)
        t_4b = time.time()
        dual_qf = CachedUnifiedDualTapQFormer(CKPT_PATH, device)
        q_snap_u = dual_qf.model.query_tokens.detach().clone()

        tap_variants = [
            ("T0_Only_Layer4_Desc",              1.0, 0.0, 0.00, 0.00),
            ("T1_Only_Layer10_Desc",             0.0, 1.0, 0.00, 0.00),
            ("T2_Dual_03L4_07L10_Desc",          0.3, 0.7, 0.00, 0.00),
            ("T3_Layer4_Plus_ZSAnch_Dual",       1.0, 0.0, 0.40, 0.15),
            ("T4_Layer10_Plus_ZSAnch_Dual",      0.0, 1.0, 0.40, 0.15),
            ("T5_Dual_03L4_07L10_Plus_ZSAnch",   0.3, 0.7, 0.40, 0.15),
        ]
        rows_4b = []
        for _, ds_label, d_sp, final_step, max_step, mmode, pairs_df in all_6_benchmarks:
            bf = s1_feats_s42[ds_label]
            N_ds = len(d_sp["df"])
            tb = batches_bs64[ds_label]

            # Extract exact Zero-Shot predictions & v_qformer of `dual_qf`
            pred_zs_u = torch.zeros(N_ds, dtype=torch.float32)
            v_qf_u = torch.zeros((N_ds, 768), dtype=torch.float32)
            with torch.no_grad():
                for b in tb:
                    id_c = b["idxs"]
                    out0 = dual_qf.forward_dual_cached(
                        b["img_emb"].to(device, dtype=torch.float32),
                        b["input_ids"].to(device),
                        b["mm_mask"].to(device),
                    )
                    pred_zs_u[id_c] = out0["pred_mm"].cpu()
                    v_qf_u[id_c] = F.normalize(out0["mm_mean"], dim=-1).cpu()
                wd, _, _, _, _, ycd = mn_clean(bf["t_prompt"].to(device), v_qf_u.to(device))
                w_cpu = wd.cpu()
                yc_np = ycd.cpu().numpy()
            pred_zs_u_np = pred_zs_u.numpy()
            y_mg4_np = (1.0 - ALPHA_COS) * (w_cpu * bf["y_ret_ae50_full"]).sum(dim=-1).numpy() + ALPHA_COS * yc_np
            y_prior_np = 0.50 * bf["S1_pt_gen"].numpy() + 0.50 * y_mg4_np
            y_inloop_t = torch.from_numpy(y_prior_np).float()

            for t_name, wl4, wl10, wpri, wcos in tap_variants:
                for p in dual_qf.parameters():
                    p.requires_grad_(False)
                dual_qf.model.query_tokens.requires_grad_(True)
                dual_qf.eval()

                eval_steps_sub = tuple(s for s in (1, 5, 10, 15, 20, 25) if s <= max_step)
                pure_by_st = {s: torch.zeros(N_ds, dtype=torch.float32) for s in eval_steps_sub}

                for b in tb:
                    id_c = b["idxs"]
                    img_e = b["img_emb"].to(device, dtype=torch.float32)
                    inp_i = b["input_ids"].to(device)
                    mm_m = b["mm_mask"].to(device)
                    tgt_e = b["tgt_embs"].to(device)
                    has_e = b["has_emb"].to(device)
                    wb = w_cpu[id_c].to(device)
                    yin = y_inloop_t[id_c].to(device)
                    tpb = bf["t_prompt"][id_c].to(device)

                    opt_u = torch.optim.AdamW([dual_qf.model.query_tokens], lr=1e-3)
                    p0_ref, yc0_ref = None, None
                    for s in range(1, max_step + 1):
                        opt_u.zero_grad()
                        out = dual_qf.forward_dual_cached(img_e, inp_i, mm_m, need_l4=(wl4 > 0), need_l10=(wl10 > 0))
                        pmm = out["pred_mm"]
                        if s == 1:
                            p0_ref = pmm.detach().clone()
                        if (s - 1) in eval_steps_sub:
                            pure_by_st[s - 1][id_c] = pmm.detach().cpu()

                        loss = torch.tensor(0.0, device=device)
                        if wl4 > 0:
                            loss = loss + wl4 * compute_weighted_aux_cosine_loss(out["pred_embs_l4"], tgt_e, has_e, wb)
                        if wl10 > 0:
                            loss = loss + wl10 * compute_weighted_aux_cosine_loss(out["pred_embs_l10"], tgt_e, has_e, wb)
                        if wpri > 0:
                            loss = loss + wpri * zs_moment_anchored_scalefree_loss(pmm, yin, p0_ref)
                        if wcos > 0:
                            vq_l = F.normalize(out["mm_mean"], dim=-1)
                            _, _, _, _, _, ycl = mn_clean(tpb, vq_l)
                            if s == 1:
                                yc0_ref = ycl.detach().clone()
                            loss = loss + wcos * zs_moment_anchored_scalefree_loss(ycl, yin, yc0_ref)
                        loss.backward()
                        opt_u.step()

                    with torch.no_grad():
                        out_e = dual_qf.forward_dual_cached(img_e, inp_i, mm_m)
                        pure_by_st[max_step][id_c] = out_e["pred_mm"].cpu()
                        dual_qf.model.query_tokens.copy_(q_snap_u)

                pure_np_st = {s: pure_by_st[s].numpy() for s in eval_steps_sub}
                rec = evaluate_trajectory_record(
                    ds_label, mmode, final_step, d_sp, pairs_df, pred_zs_u_np, y_prior_np, pure_np_st,
                    meta_cols={"tap_variant": t_name, "w_l4": wl4, "w_l10": wl10},
                )
                rows_4b.append(rec)
            print(
                f"  [Suite4B | {ds_label:<28}] L4_Only={rows_4b[-6]['pure_final_srcc']} | "
                f"L10_Only={rows_4b[-5]['pure_final_srcc']} | L4+L10={rows_4b[-4]['pure_final_srcc']} | "
                f"Dual+SF={rows_4b[-1]['pure_final_srcc']}",
                flush=True,
            )
        pd.DataFrame(rows_4b).to_csv(s4b_csv, index=False)
        del dual_qf
        gc.collect()
        torch.cuda.empty_cache()
        print(f"✓ Saved Suite 4B ({time.time()-t_4b:.1f}s) -> {s4b_csv}", flush=True)
    else:
        print(f"✓ Suite 4B already exists -> {s4b_csv}", flush=True)

    # Suite 4C: Non-CoT `Full32K` (`Qwen3-VL-8B`, Pure `y_MG4`, No `S1_txt`) Raw MSE vs Scale-Free + Clean MetaNet
    s4c_csv = os.path.join(MASTER_OUT_DIR, "suite4c_nocot_full32k_scalefree.csv")
    if not os.path.exists(s4c_csv):
        print("\n>>> [SUITE 4C/5] Non-CoT Full-32K (`Qwen3-VL` Pure y_MG4) Raw MSE vs. Scale-Free Alignment...", flush=True)
        t_4c = time.time()
        import run_nocot_full32k_10epochs_qeval_and_ablations as nocot_base

        nocot_evalmi_emb = torch.load(nocot_base.NOCOT_EVALMI_EMB_PT, map_location="cpu", weights_only=False)
        nocot_cross_emb = torch.load(nocot_base.NOCOT_CROSS_EMB_PT, map_location="cpu", weights_only=False)
        qdesc_map_nc, _ = nocot_base.load_evalmi_nocot_desc_map(nocot_base.NOCOT_EVALMI_CSV)
        bundle_nc = torch.load(nocot_base.EVALMI_METAGATE_BUNDLE_PT, map_location="cpu", weights_only=False)
        cross_vit_nc = torch.load(nocot_base.CROSS_VIT_CACHE_PT, map_location="cpu", weights_only=False)
        gal_base_nc = torch.load(nocot_base.GALLERY_CACHE_PT, map_location="cpu", weights_only=False)

        aghi_nc = nocot_base.build_cross_800_nocot_data_dict(nocot_base.AGHI_NOCOT_CSV, cross_vit_nc, nocot_cross_emb)
        a20k_nc = nocot_base.build_cross_800_nocot_data_dict(nocot_base.A20K_NOCOT_CSV, cross_vit_nc, nocot_cross_emb)
        qeval_nc = nocot_base.build_cross_800_nocot_data_dict(nocot_base.QEVAL_NOCOT_CSV, cross_vit_nc, nocot_cross_emb)
        gal_nocot = nocot_base.build_nocot_3000_gallery(gal_base_nc, nocot_evalmi_emb, device)
        evalmi_800_nc = nocot_base.attach_nocot_descriptions_to_evalmi_train(
            bundle_nc["train_data"], qdesc_map_nc, nocot_evalmi_emb
        )
        del bundle_nc, cross_vit_nc, gal_base_nc, nocot_evalmi_emb, nocot_cross_emb

        nc_benchmarks = [
            (0, "AGHI-QA (800)", aghi_nc, 25),
            (1, "AGIQA-20K (800)", a20k_nc, 25),
            (2, "Q-Eval (800)", qeval_nc, 25),
        ]
        perm_nc = np.random.RandomState(42).permutation(len(evalmi_800_nc["df"])).tolist()
        tr_640_nc = nocot_base.split_ordered_data_dict(evalmi_800_nc, perm_nc[:640])
        va_160_nc = nocot_base.split_ordered_data_dict(evalmi_800_nc, perm_nc[640:])

        nc_model = nocot_base.Layer10TappedQFormer(device=device, tap_layer=nocot_base.TAP_LAYER, keep_vit=False).to(device)
        rows_4c = []
        for ep_num in (2, 6):
            ep_ckpt = os.path.join(nocot_base.EPOCH_CKPT_DIR, f"epoch_{ep_num:02d}.pth")
            if not os.path.exists(ep_ckpt):
                continue
            nc_model.load_layer10_ckpt(ep_ckpt)

            tb_tr_nc = nocot_base.build_prompt_coherent_batches(nc_model, tr_640_nc, seed=42, ds_idx=99, max_batch_size=64)
            tb_va_nc = nocot_base.build_prompt_coherent_batches(nc_model, va_160_nc, seed=42, ds_idx=98, max_batch_size=64)
            tr_f_nc = nocot_base.extract_stage1_features_nocot(nc_model, tr_640_nc, tb_tr_nc, gal_nocot, device, mask_self=True)
            va_f_nc = nocot_base.extract_stage1_features_nocot(nc_model, va_160_nc, tb_va_nc, gal_nocot, device, mask_self=True)

            mn_nc_full = nocot_base.train_stage1_ablation_metanet(tr_f_nc, va_f_nc, 1.00, 0.50, 0.35, 0.06, seed=42, device=device)
            mn_nc_clean = nocot_base.train_stage1_ablation_metanet(tr_f_nc, va_f_nc, 1.00, 0.50, 0.00, 0.00, seed=42, device=device)

            for ds_idx, ds_label, d_nc, fstep in nc_benchmarks:
                tb_nc = nocot_base.build_prompt_coherent_batches(nc_model, d_nc, seed=42, ds_idx=ds_idx, max_batch_size=64)
                bf_nc = nocot_base.extract_stage1_features_nocot(nc_model, d_nc, tb_nc, gal_nocot, device, mask_self=False)
                N_nc = len(d_nc["df"])
                pzs_nc = bf_nc["pred_zs"].numpy()

                for m_tag, mn_use, wd10, witc, wpri, wcos, lmode in [
                    ("Full4_MetaNet + Full4_RawMSE",             mn_nc_full,  1.00, 0.20, 0.40, 0.15, "raw_mse"),
                    ("Full4_MetaNet + Desc50_Cos128_RawMSE",     mn_nc_full,  1.00, 0.00, 0.00, 0.15, "raw_mse"),
                    ("Clean_MSERank_MetaNet + Desc50_ZSAnch_Dual", mn_nc_clean, 1.00, 0.00, 0.40, 0.15, "zs_anchored"),
                    ("Clean_MSERank_MetaNet + Desc50_ZSAnch_Cos",  mn_nc_clean, 1.00, 0.00, 0.00, 0.15, "zs_anchored"),
                ]:
                    with torch.no_grad():
                        wd, _, _, _, _, ycd = mn_use(bf_nc["t_prompt"].to(device), bf_nc["v_qformer"].to(device))
                        w_cpu = wd.cpu()
                        yc_np = ycd.cpu().numpy()
                    ymg4_np = (1.0 - ALPHA_COS) * (w_cpu * bf_nc["y_ret_ae50_full"]).sum(dim=-1).numpy() + ALPHA_COS * yc_np
                    # Pure y_MG4 (0% S1_txt!)
                    pure_nc, _, _ = run_flexible_stage2_tta(
                        model=nc_model, meta_net=mn_use, w_cpu=w_cpu, y_inloop_np=ymg4_np,
                        t_prompt_all=bf_nc["t_prompt"], N=N_nc, tok_batches=tb_nc, device=device,
                        w_d10=wd10, w_itc=witc, w_pri=wpri, w_cos=wcos, loss_mode=lmode, max_step=fstep,
                    )
                    # Calibrate y_mg4 spread to pred_zs for clean Step-0/Step-T blend comparison
                    ymg4_cal = (ymg4_np - np.mean(ymg4_np)) / (np.std(ymg4_np) + 1e-8) * np.std(pzs_nc) + np.mean(pzs_nc)
                    rec = evaluate_trajectory_record(
                        ds_label, "srcc_plcc", fstep, d_nc, None, pzs_nc, ymg4_cal, pure_nc,
                        meta_cols={"ckpt": f"full32k_ep{ep_num:02d}", "config": m_tag},
                    )
                    rows_4c.append(rec)
                print(
                    f"  [Suite4C Ep{ep_num:02d} | {ds_label:<16}] RawMSE_Full4 Pure={rows_4c[-4]['pure_final_srcc']:.4f} | "
                    f"Clean_ZSAnch_Dual Pure={rows_4c[-2]['pure_final_srcc']:.4f} (Peak={rows_4c[-2]['peak_pure_srcc']:.4f})",
                    flush=True,
                )
        pd.DataFrame(rows_4c).to_csv(s4c_csv, index=False)
        del nc_model, gal_nocot, evalmi_800_nc, aghi_nc, a20k_nc, qeval_nc
        gc.collect()
        torch.cuda.empty_cache()
        print(f"✓ Saved Suite 4C ({time.time()-t_4c:.1f}s) -> {s4c_csv}", flush=True)
    else:
        print(f"✓ Suite 4C already exists -> {s4c_csv}", flush=True)

    # ==============================================================================================
    # SUITE 5: GALLERY K-MEANS COMPRESSION & TAU SWEEP + UNIFIED ZERO-ORACLE `C3-SG` GATE & LATENCY
    # ==============================================================================================
    s5a_csv = os.path.join(MASTER_OUT_DIR, "suite5a_gallery_compression_and_tau.csv")
    if not os.path.exists(s5a_csv):
        print("\n" + "=" * 120, flush=True)
        print(">>> [SUITE 5A/5] Gallery Prototype Compression (`M = 32..3000` K-Means vs Random) & Softmax Tau Sweep", flush=True)
        print("=" * 120, flush=True)
        t_5a = time.time()

        G_mos_full = galleries["G_mos"].cpu().numpy()  # [3000]
        G_ae50_list = [F.normalize(galleries["G_ae50"][k].cpu().float(), dim=-1).numpy() for k in range(4)]  # 4 x [3000, 50]
        G_concat_200 = np.concatenate(G_ae50_list, axis=1)  # [3000, 200]

        def _build_compressed_gallery(method_kind, M_proto, seed_g=42):
            if M_proto == 3000 and method_kind == "full":
                return [torch.from_numpy(g).to(device) for g in G_ae50_list], torch.from_numpy(G_mos_full).float().to(device)
            if method_kind == "random":
                idx_sub = np.random.RandomState(seed_g).choice(3000, size=M_proto, replace=False)
                g_sub = [torch.from_numpy(g[idx_sub]).to(device) for g in G_ae50_list]
                m_sub = torch.from_numpy(G_mos_full[idx_sub]).float().to(device)
                return g_sub, m_sub
            else:
                km = MiniBatchKMeans(n_clusters=M_proto, random_state=seed_g, batch_size=512, n_init=5)
                labels = km.fit_predict(G_concat_200)
                c_list = [[] for _ in range(4)]
                m_list = []
                for c_id in range(M_proto):
                    sel = labels == c_id
                    if not np.any(sel):
                        continue
                    m_list.append(float(np.mean(G_mos_full[sel])))
                    for k in range(4):
                        c_vec = G_ae50_list[k][sel].mean(axis=0)
                        c_vec = c_vec / (np.linalg.norm(c_vec) + 1e-8)
                        c_list[k].append(c_vec)
                g_km = [torch.from_numpy(np.stack(c_list[k], axis=0)).float().to(device) for k in range(4)]
                m_km = torch.tensor(m_list, dtype=torch.float32, device=device)
                return g_km, m_km

        gallery_sweeps = [
            ("G01_KMeans_M0032_tau003 (12.8KB)", "kmeans", 32,   0.03),
            ("G02_KMeans_M0100_tau003 (40KB)",   "kmeans", 100,  0.03),
            ("G03_KMeans_M0250_tau003 (100KB)",  "kmeans", 250,  0.03),
            ("G04_KMeans_M0500_tau003 (200KB)",  "kmeans", 500,  0.03),
            ("G05_KMeans_M1000_tau003 (400KB)",  "kmeans", 1000, 0.03),
            ("G06_Random_M0032_tau003",          "random", 32,   0.03),
            ("G07_Random_M0100_tau003",          "random", 100,  0.03),
            ("G08_Random_M0500_tau003",          "random", 500,  0.03),
            ("G09_Full3000_tau001",              "full",   3000, 0.01),
            ("G10_Full3000_tau003 (Default)",    "full",   3000, 0.03),
            ("G11_Full3000_tau005",              "full",   3000, 0.05),
            ("G12_Full3000_tau010",              "full",   3000, 0.10),
            ("G13_Full3000_tau025",              "full",   3000, 0.25),
        ]

        rows_5a = []
        for g_tag, g_kind, M_val, tau_val in gallery_sweeps:
            g_vecs, g_mos_t = _build_compressed_gallery(g_kind, M_val)
            mem_kb = round((len(g_mos_t) * 4 * 50 * 2 + len(g_mos_t) * 2) / 1024.0, 1)
            for _, ds_label, d_sp, final_step, max_step, mmode, pairs_df in all_6_benchmarks:
                bf = s1_feats_s42[ds_label]
                N_ds = len(d_sp["df"])
                pred_zs_np = bf["pred_zs"].numpy()
                s1_np = bf["S1_pt_gen"].numpy()

                # Recompute 4-aspect retrieval using `(g_vecs, g_mos_t, tau_val)`
                tgt_ae50 = d_sp["_tgt_embs_ordered"].to(device, dtype=torch.float32)
                ret_cols = []
                with torch.no_grad():
                    for k in range(4):
                        qk = F.normalize(tgt_ae50[:, k, :], dim=-1)
                        sim_k = torch.matmul(qk, g_vecs[k].T)
                        wk = F.softmax(sim_k / tau_val, dim=-1)
                        ret_cols.append(torch.matmul(wk, g_mos_t).cpu())
                    y_ret_custom = torch.stack(ret_cols, dim=-1)  # [N, 4]
                    wd, _, _, _, _, ycd = mn_clean(bf["t_prompt"].to(device), bf["v_qformer"].to(device))
                    w_cpu = wd.cpu()
                    yc_np = ycd.cpu().numpy()

                y_mg4_np = (1.0 - ALPHA_COS) * (w_cpu * y_ret_custom).sum(dim=-1).numpy() + ALPHA_COS * yc_np
                y_prior_np = 0.50 * s1_np + 0.50 * y_mg4_np

                pure_by_st, _, _ = run_flexible_stage2_tta(
                    model=model, meta_net=mn_clean, w_cpu=w_cpu, y_inloop_np=y_prior_np,
                    t_prompt_all=bf["t_prompt"], N=N_ds, tok_batches=batches_bs64[ds_label], device=device,
                    w_d10=1.00, w_itc=0.00, w_pri=0.40, w_cos=0.15, loss_mode="zs_anchored", max_step=max_step,
                )
                mg4_m = (
                    round(float(compute_srcc_plcc(y_mg4_np, d_sp["gt"].numpy())[0]), 4)
                    if mmode == "srcc_plcc"
                    else round(float(eval_hpd_metrics_safe(pairs_df, d_sp, y_mg4_np)["pair_acc"]), 2)
                )
                rec = evaluate_trajectory_record(
                    ds_label, mmode, final_step, d_sp, pairs_df, pred_zs_np, y_prior_np, pure_by_st,
                    meta_cols={
                        "gallery_config": g_tag,
                        "method_kind": g_kind,
                        "M_prototypes": int(len(g_mos_t)),
                        "tau": tau_val,
                        "memory_fp16_kb": mem_kb,
                        "standalone_ymg4": mg4_m,
                    },
                )
                rows_5a.append(rec)
            print(
                f"  [Suite5A | {g_tag:<32}] AGHI yMG4={rows_5a[-3]['standalone_ymg4']} Pure={rows_5a[-3]['pure_final_srcc']:.4f} | "
                f"A20K yMG4={rows_5a[-1]['standalone_ymg4']} Pure={rows_5a[-1]['pure_final_srcc']:.4f} | "
                f"QEval Pure={rows_5a[-2]['pure_final_srcc']:.4f}",
                flush=True,
            )
        pd.DataFrame(rows_5a).to_csv(s5a_csv, index=False)
        print(f"✓ Saved Suite 5A ({time.time()-t_5a:.1f}s) -> {s5a_csv}", flush=True)
    else:
        print(f"✓ Suite 5A already exists -> {s5a_csv}", flush=True)

    # Suite 5B: Unified Zero-Oracle `C3-SG` 2D Hyperbolic Gate + Clean Scale-Free TTA Across All 6 Datasets + Latency
    s5b_csv = os.path.join(MASTER_OUT_DIR, "suite5b_unified_zero_oracle_gate_and_latency.csv")
    if not os.path.exists(s5b_csv):
        print("\n" + "=" * 120, flush=True)
        print(">>> [SUITE 5B/5] Unified Zero-Oracle 2D Hyperbolic Gate (`C3-SG`) + Clean Scale-Free TTA (All 6 Datasets)", flush=True)
        print("=" * 120, flush=True)
        t_5b = time.time()

        def _compute_step0_gate_signals(d_dict, tok_b, w_cpu, mask_self_gal=False):
            """Computes zero-oracle `E(x) = L_Desc^(0)(x)` and `s_AE(x)` -> `D_S(x) = E(x) * (1 - s_AE(x))`."""
            N_loc = len(d_dict["df"])
            e_vec = torch.zeros(N_loc, dtype=torch.float32)
            with torch.no_grad():
                for b in tok_b:
                    id_c = b["idxs"]
                    out0 = model.forward_cached_batch(
                        b["img_emb"].to(device, dtype=torch.float32),
                        b["input_ids"].to(device),
                        b["mm_mask"].to(device),
                        need_l10=True, need_itc=False,
                    )
                    p10 = F.normalize(out0["pred_embs_l10"].float(), dim=-1)
                    t10 = F.normalize(b["tgt_embs"].to(device).float(), dim=-1)
                    cd = 1.0 - (p10 * t10).sum(dim=-1)  # [B, 4]
                    wb = w_cpu[id_c].to(device)
                    hb = b["has_emb"].to(device).float()
                    e_vec[id_c] = ((cd * wb).sum(dim=-1) * hb).cpu()

            img_names = d_dict["df"]["image_name"].astype(str).str.strip().tolist()
            gal_idx = galleries["gal_name_to_idx"]
            tgt_all = torch.zeros((N_loc, 4, 50), dtype=torch.float32, device=device)
            self_m = torch.zeros((N_loc, len(galleries["G_mos"])), dtype=torch.bool, device=device)
            for ri, nm in enumerate(img_names):
                if nm in merged_emb:
                    tgt_all[ri] = merged_emb[nm].float().to(device)
                if mask_self_gal and nm in gal_idx:
                    self_m[ri, gal_idx[nm]] = True

            sim_cols = []
            with torch.no_grad():
                for k in range(4):
                    qk = F.normalize(tgt_all[:, k, :], dim=-1)
                    sk = torch.matmul(qk, galleries["G_ae50"][k].to(device).T)
                    if mask_self_gal:
                        sk = sk.masked_fill(self_m, -1e9)
                    wk = F.softmax(sk / 0.03, dim=-1)
                    sim_cols.append((wk * sk).sum(dim=-1).cpu())
            s_ae_4 = torch.stack(sim_cols, dim=-1)  # [N, 4]
            s_ae = (w_cpu * s_ae_4).sum(dim=-1).numpy()
            e_np = e_vec.numpy()
            d_s = e_np * (1.0 - s_ae)
            return e_np, s_ae, d_s

        # Calibrate `tau_D` STRICTLY on source `EvalMI-Train (800)` (zero target/OOD labels!)
        with torch.no_grad():
            w_tr_c, _, _, _, _, _ = mn_clean(tr_feat_s42["t_prompt"].to(device), tr_feat_s42["v_qformer"].to(device))
        # Build ordered train batches for exact Step-0 E(x) calibration
        ensure_quality_desc_col(train_800)
        prepare_ordered_cache_arrays(train_800)
        tb_tr_cal = build_prompt_coherent_batches(model, train_800, seed=42, ds_idx=99, max_batch_size=16)
        _, _, d_s_train = _compute_step0_gate_signals(train_800, tb_tr_cal, w_tr_c.cpu(), mask_self_gal=True)
        tau_D_src_p985 = float(np.quantile(d_s_train, 0.985))
        tau_D_src_p990 = float(np.quantile(d_s_train, 0.990))
        print(f"  [Zero-Oracle Source Calibration on EvalMI-Train] p98.5={tau_D_src_p985:.6f} | p99.0={tau_D_src_p990:.6f}", flush=True)

        rows_5b = []
        for batch_sz, batch_map in [(16, batches_bs16), (64, batches_bs64)]:
            for _, ds_label, d_sp, final_step, max_step, mmode, pairs_df in all_6_benchmarks:
                bf = s1_feats_s42[ds_label]
                N_ds = len(d_sp["df"])
                pred_zs_np = bf["pred_zs"].numpy()
                s1_np = bf["S1_pt_gen"].numpy()
                tb = batch_map[ds_label]

                with torch.no_grad():
                    wd, _, _, _, _, ycd = mn_clean(bf["t_prompt"].to(device), bf["v_qformer"].to(device))
                    w_cpu = wd.cpu()
                    yc_np = ycd.cpu().numpy()
                y_mg4_np = (1.0 - ALPHA_COS) * (w_cpu * bf["y_ret_ae50_full"]).sum(dim=-1).numpy() + ALPHA_COS * yc_np
                y_prior_np = 0.50 * s1_np + 0.50 * y_mg4_np

                _, _, d_s_cur = _compute_step0_gate_signals(d_sp, tb, w_cpu, mask_self_gal=False)
                act_mask = d_s_cur > tau_D_src_p985
                u_soft = np.clip((d_s_cur - tau_D_src_p985) / (0.0042 + 1e-8), 0.0, 1.0)

                # 1. Ungated Blind TTA vs 2. Zero-Oracle Gated Active-Sliced TTA (with exact CUDA timing!)
                for gate_mode, mask_arg in [("Ungated_Blind_TTA", None), ("ZeroOracle_C3SG_Gated_TTA", act_mask)]:
                    torch.cuda.synchronize()
                    t_run0 = time.perf_counter()
                    pure_by_st, n_adap, n_skip = run_flexible_stage2_tta(
                        model=model, meta_net=mn_clean, w_cpu=w_cpu, y_inloop_np=y_prior_np,
                        t_prompt_all=bf["t_prompt"], N=N_ds, tok_batches=tb, device=device,
                        w_d10=1.00, w_itc=0.00, w_pri=0.40, w_cos=0.15, loss_mode="zs_anchored",
                        max_step=max_step, active_batch_mask=mask_arg,
                    )
                    torch.cuda.synchronize()
                    ms_per_img = (time.perf_counter() - t_run0) * 1000.0 / max(N_ds, 1)

                    # For Gated TTA, blend weight is ALSO modulated by `u_soft` (`beta_i = 0.25 * u_soft_i`)
                    # so skipped source images get EXACT `0.0000` static-blend distortion too!
                    if gate_mode == "ZeroOracle_C3SG_Gated_TTA":
                        beta_vec = BETA_UNIV * u_soft
                        # Scale-align y_prior_np to pred_zs_np mean/std on active samples to avoid DC cliff!
                        if np.sum(act_mask) >= 4:
                            mu_v, sd_v = np.mean(pred_zs_np[act_mask]), np.std(pred_zs_np[act_mask]) + 1e-8
                            mu_t, sd_t = np.mean(y_prior_np[act_mask]), np.std(y_prior_np[act_mask]) + 1e-8
                            ypri_aligned = (y_prior_np - mu_t) / sd_t * sd_v + mu_v
                        else:
                            ypri_aligned = pred_zs_np.copy()

                        p_fin = pure_by_st[final_step]
                        b_fin = (1.0 - beta_vec) * p_fin + beta_vec * ypri_aligned
                        s0_b = (1.0 - beta_vec) * pred_zs_np + beta_vec * ypri_aligned
                        p_s10 = pure_by_st[10] if 10 in pure_by_st else p_fin
                        b_s10 = (1.0 - beta_vec) * p_s10 + beta_vec * ypri_aligned
                    else:
                        p_fin = pure_by_st[final_step]
                        b_fin = (1.0 - BETA_UNIV) * p_fin + BETA_UNIV * y_prior_np
                        s0_b = (1.0 - BETA_UNIV) * pred_zs_np + BETA_UNIV * y_prior_np
                        p_s10 = pure_by_st[10] if 10 in pure_by_st else p_fin
                        b_s10 = (1.0 - BETA_UNIV) * p_s10 + BETA_UNIV * y_prior_np

                    if mmode == "srcc_plcc":
                        gt_np = d_sp["gt"].numpy()
                        zs_s, zs_p = compute_srcc_plcc(pred_zs_np, gt_np)
                        s0_s, _ = compute_srcc_plcc(s0_b, gt_np)
                        pf_s, pf_p = compute_srcc_plcc(p_fin, gt_np)
                        bf_s, bf_p = compute_srcc_plcc(b_fin, gt_np)
                        p10_s, _ = compute_srcc_plcc(p_s10, gt_np)
                        b10_s, _ = compute_srcc_plcc(b_s10, gt_np)
                    else:
                        zs_s = eval_hpd_metrics_safe(pairs_df, d_sp, pred_zs_np)["pair_acc"]
                        zs_p = np.nan
                        s0_s = eval_hpd_metrics_safe(pairs_df, d_sp, s0_b)["pair_acc"]
                        pf_s = eval_hpd_metrics_safe(pairs_df, d_sp, p_fin)["pair_acc"]
                        pf_p = np.nan
                        bf_s = eval_hpd_metrics_safe(pairs_df, d_sp, b_fin)["pair_acc"]
                        bf_p = np.nan
                        p10_s = eval_hpd_metrics_safe(pairs_df, d_sp, p_s10)["pair_acc"]
                        b10_s = eval_hpd_metrics_safe(pairs_df, d_sp, b_s10)["pair_acc"]

                    rows_5b.append({
                        "batch_size": batch_sz,
                        "dataset": ds_label,
                        "gate_mode": gate_mode,
                        "tau_D_src": round(tau_D_src_p985, 6),
                        "adapted_pct": round(100.0 * n_adap / max(N_ds, 1), 2),
                        "skipped_pct": round(100.0 * n_skip / max(N_ds, 1), 2),
                        "qformer_tta_ms_per_img": round(ms_per_img, 2),
                        "zs_metric": round(float(zs_s), 4 if mmode == "srcc_plcc" else 2),
                        "step0_blend_metric": round(float(s0_s), 4 if mmode == "srcc_plcc" else 2),
                        "pure_s10_metric": round(float(p10_s), 4 if mmode == "srcc_plcc" else 2),
                        "blend_s10_metric": round(float(b10_s), 4 if mmode == "srcc_plcc" else 2),
                        "pure_final_metric": round(float(pf_s), 4 if mmode == "srcc_plcc" else 2),
                        "pure_gain": round(float(pf_s - zs_s), 4 if mmode == "srcc_plcc" else 2),
                        "blend_final_metric": round(float(bf_s), 4 if mmode == "srcc_plcc" else 2),
                        "blend_final_plcc": round(float(bf_p), 4) if mmode == "srcc_plcc" else np.nan,
                        "blend_gain": round(float(bf_s - zs_s), 4 if mmode == "srcc_plcc" else 2),
                    })
                print(
                    f"  [Suite5B BS={batch_sz:2d} | {ds_label:<28}] "
                    f"Adapted={rows_5b[-1]['adapted_pct']:5.1f}% | "
                    f"Blind(Pure/Blend)={rows_5b[-2]['pure_final_metric']}/{rows_5b[-2]['blend_final_metric']} | "
                    f"Gated(Pure/Blend)={rows_5b[-1]['pure_final_metric']}/{rows_5b[-1]['blend_final_metric']} "
                    f"({rows_5b[-1]['qformer_tta_ms_per_img']:.2f} ms/img)",
                    flush=True,
                )
        pd.DataFrame(rows_5b).to_csv(s5b_csv, index=False)
        print(f"✓ Saved Suite 5B ({time.time()-t_5b:.1f}s) -> {s5b_csv}", flush=True)
    else:
        print(f"✓ Suite 5B already exists -> {s5b_csv}", flush=True)

    print("\n" + "=" * 120, flush=True)
    print(f"ALL 5 MASTER ABLATION SUITES COMPLETED SUCCESSFULLY IN {(time.time() - t_start)/60.0:.2f} MIN!", flush=True)
    print(f"All CSV tables saved in: {MASTER_OUT_DIR}", flush=True)
    print("=" * 120, flush=True)


if __name__ == "__main__":
    main()
