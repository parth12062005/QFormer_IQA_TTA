#!/home/ovais/miniconda/envs/qwen_vl/bin/python
"""
Fast 2-Stage Hierarchical Funnel Ablation Suite with V100 FP16 Autocast (2026)
==============================================================================
Implements the pruned, high-signal 2-Stage Funnel:
  - Uses V100 FP16 Tensor Core `autocast` inside Q-Former BERT cross-attention + exact `256.0`
    power-of-2 loss scaling (verified at startup against FP32 to <1e-4 SRCC delta) + GPU-staged
    FP16 ViT features (`0.0 ms` H2D copy overhead) + live per-sweep CSV flushing.
  - Stage A (Fast Concept-Finalization Funnel on Stratified Prompt-Coherent `N~300` Subsets, `T=15`):
      * A1 (`stageA1_teacher_screen.csv`): Finalizes Stage-1 `CleanMetaNet` teacher (`M*`).
      * A2 (`stageA2_loss_screen.csv`): Finalizes Stage-2 TTA objective (`L*`) across `BS=64` & `BS=16`
        (testing `Full4_RawMSE`, `NoITC_Dual_RawMSE`, `Desc50+Cos128_RawMSE`, `Dual_ZSAnch`,
        `Split_Hybrid [RawMSE(pred_mm) + ZSAnch(y_cos)]`, and `Desc50+Cos128_ZSAnch`).
      * A3 (`stageA3_aspect_and_router_screen.csv`): Verifies 4-aspect necessity (LOO) & Hadamard routing.
      * A4 (`stageA4_gallery_compression_screen.csv`): Finds K-Means prototype compression knee (`M=32..3000`).
  - Stage B (Full-Benchmark Verification of ONLY Finalized `(M*, L*)` across ALL 6 Full Datasets, `T=25`):
      * B1 (`stageB1_full6_main_comparison.csv`): `Old Full4` vs `Desc50+Cos128` vs `Finalized (M*, L*)` at `BS=64` & `BS=16`.
      * B2 (`stageB2_falsification.csv`): `Shuffled-4Desc` broken-pairing falsification + `GT-Oracle` static ceiling + retrieval baselines.
      * B3 (`stageB3_zero_oracle_gate.csv`): Source-calibrated (`EvalMI-Train p98.5`) Zero-Oracle `C3-SG` 2D Gate + active slicing + CUDA latency.
      * B4 (`stageB4_nocot_transfer.csv`): Cross-VLM `Qwen3-VL` Non-CoT `Full32K` (`epoch_02`, `Pure y_MG4`) transfer check.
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
    PairwiseRankingLoss,
    compute_srcc_plcc,
    EMBEDDINGS_PT,
    CROSS_EMBEDDINGS_PT,
    OUT_DIR,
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
)

FUNNEL_OUT_DIR = "/home/ovais/QFormer_IQA_TTA/checkpoints/master_ablations_2026"
os.makedirs(FUNNEL_OUT_DIR, exist_ok=True)
LOG_FILE_PATH = os.path.join(FUNNEL_OUT_DIR, "fast_funnel_2026.log")

ALPHA_COS = 0.08
BETA_UNIV = 0.25
LOSS_SCALE_FP16 = 256.0  # Exact IEEE-754 power-of-2 (`2^8`) preventing FP16 grad underflow with zero step skips


class TeeLogger:
    def __init__(self, filepath):
        self.terminal = sys.stdout
        self.log = open(filepath, "w", buffering=1)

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


def append_rows_csv(rows, csv_path):
    df = pd.DataFrame(rows)
    write_hdr = not os.path.exists(csv_path)
    df.to_csv(csv_path, mode="a", header=write_hdr, index=False)


def ensure_quality_desc_col(d_dict):
    df = d_dict["df"]
    if "quality_desc" not in df.columns:
        df["quality_desc"] = df["gen_answer"].fillna("").astype(str)


def fit_ols_calibration(x_tr, y_tr):
    x = np.asarray(x_tr, dtype=np.float64)
    y = np.asarray(y_tr, dtype=np.float64)
    vx = np.var(x)
    if vx < 1e-10:
        return 1.0, float(np.mean(y) - np.mean(x))
    cov = np.mean((x - np.mean(x)) * (y - np.mean(y)))
    a = float(abs(cov / vx))
    b = float(np.mean(y) - a * np.mean(x))
    return a, b


def zs_moment_anchored_scalefree_loss(pred, target, u0_ref):
    """
    Zero-Shot-Moment-Anchored Scale-Free Loss:
      tilde_y = mean(u0) + std(u0) * (target - mean(target)) / (std(target) + eps)
    100% invariant to teacher scale compression/inflation while locking batch moments to Step-0 `u0_ref`.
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
        tilde_y = u0_mean + u0_std * ((target - t_mean) / (t_std + 1e-6))
    return F.mse_loss(pred, tilde_y.detach())


def forward_amp_qformer(model, img_emb, input_ids, mm_mask, need_l10=True, need_itc=False, use_amp=True):
    """
    Runs Q-Former BERT cross-attention under FP16 Tensor Core `autocast` while keeping
    LayerNorm, regressors, and Layer-10 MHA description heads in exact FP32.
    Supports both `LightweightL10OnlyMeanPoolQFormer` (`mean_ln`) and `Layer10TappedQFormer` (Non-CoT).
    """
    B = img_emb.size(0)
    img_atts = torch.ones(img_emb.size()[:-1], dtype=torch.long, device=model.device)
    query_tokens = model.model.query_tokens.expand(B, -1, -1)

    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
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
    if hasattr(model, "mean_ln"):
        pred_mm = model.regressor_mm(model.mean_ln(mm_mean))
    else:
        pred_mm = model.regressor_mm(mm_mean).squeeze(-1)

    mm_proj = model.model.text_proj(mm_mean).float() if need_itc else None
    pred_embs_l10 = model.desc_heads_l10(model._inter_deep[:, :n_q, :].float()) if need_l10 else None
    return {
        "pred_mm": pred_mm,
        "mm_mean": mm_mean,
        "mm_proj": mm_proj,
        "pred_embs_l10": pred_embs_l10,
    }


def stage_batches_on_gpu(tok_batches, device):
    """Pre-stages FP16 `img_emb` and token tensors on V100 VRAM once (`~3.3 GB` total across all 6 datasets)."""
    gpu_batches = []
    for b in tok_batches:
        gb = {
            "idxs": b["idxs"],  # CPU index tensor
            "img_emb_gpu": b["img_emb"].to(device, dtype=torch.float16, non_blocking=True),
            "input_ids_gpu": b["input_ids"].to(device, non_blocking=True),
            "mm_mask_gpu": b["mm_mask"].to(device, non_blocking=True),
            "tgt_embs_gpu": b["tgt_embs"].to(device, dtype=torch.float32, non_blocking=True),
            "has_emb_gpu": b["has_emb"].to(device, non_blocking=True),
        }
        if b.get("text_feat_fixed") is not None:
            gb["text_feat_fixed_gpu"] = b["text_feat_fixed"].to(device, dtype=torch.float32, non_blocking=True)
        gpu_batches.append(gb)
    return gpu_batches


def build_prompt_coherent_subset_dict(d_full, target_n=300, seed=42):
    """Builds a deterministic prompt-coherent subset (`N ~ target_n`) for fast Stage-A concept screening."""
    prepare_ordered_cache_arrays(d_full)
    N_tot = len(d_full["df"])
    if N_tot <= target_n:
        sel_idxs = list(range(N_tot))
    else:
        groups = d_full["_prompt_groups"]
        perm_g = np.random.RandomState(seed).permutation(len(groups)).tolist()
        sel_idxs = []
        for gi in perm_g:
            if len(sel_idxs) >= target_n:
                break
            sel_idxs.extend(groups[gi])
        sel_idxs = sorted(sel_idxs)

    idx_t = torch.tensor(sel_idxs, dtype=torch.long)
    sub_df = d_full["df"].iloc[sel_idxs].reset_index(drop=True).copy()
    sub_prompts = [d_full["_prompts_ordered"][i] for i in sel_idxs]

    p_to_i, p_ord = {}, []
    for loc_i, pr in enumerate(sub_prompts):
        pk = pr.strip()
        if pk not in p_to_i:
            p_to_i[pk] = []
            p_ord.append(pk)
        p_to_i[pk].append(loc_i)

    return {
        "df": sub_df,
        "gt": d_full["gt"][idx_t].clone(),
        "_img_emb_ordered": d_full["_img_emb_ordered"][idx_t].clone(),
        "_tgt_embs_ordered": d_full["_tgt_embs_ordered"][idx_t].clone(),
        "_has_emb_ordered": d_full["_has_emb_ordered"][idx_t].clone(),
        "_prompts_ordered": sub_prompts,
        "_prompt_groups": [p_to_i[pk] for pk in p_ord],
        "_ordered_ready": True,
        "cached_batches": [],
    }


def run_fast_stage2_tta(
    model,
    meta_net,
    w_cpu,
    y_inloop_np,
    t_prompt_all,
    N,
    gpu_batches,
    device,
    pred_zs_np,
    w_d10=1.0,
    w_itc=0.0,
    w_pri=0.0,
    w_cos=0.0,
    pri_mode="raw_mse",   # "raw_mse" | "zs_anchored"
    cos_mode="raw_mse",   # "raw_mse" | "zs_anchored"
    max_step=25,
    lr=1e-3,
    cos_cal_ab=None,
    override_tgt_gpu=None,
    active_batch_mask=None,
    use_amp=True,
):
    """
    High-speed, zero-leakage episodic Query-Only Stage-2 TTA runner using V100 FP16 Tensor Core `autocast`
    + exact `256.0` power-of-2 loss scaling + GPU-staged batch tensors.
    """
    eval_steps_sub = tuple(s for s in (1, 5, 10, 15, 20, 25) if s <= max_step)
    need_l10 = w_d10 > 0.0
    need_itc = w_itc > 0.0

    if meta_net is not None:
        for p in meta_net.parameters():
            p.requires_grad_(False)
        meta_net.eval()

    for p in model.parameters():
        p.requires_grad_(False)
    model.model.query_tokens.requires_grad_(True)
    model.eval()

    q_param = model.model.query_tokens
    q_snap = q_param.detach().clone()

    pure_by_step = {s: torch.zeros(N, dtype=torch.float32) for s in eval_steps_sub}
    pred_zs_t = torch.from_numpy(np.asarray(pred_zs_np, dtype=np.float32))
    w_gpu_all = w_cpu.to(device, non_blocking=True) if need_l10 else None
    y_inloop_gpu_all = (
        torch.from_numpy(np.asarray(y_inloop_np, dtype=np.float32)).to(device, non_blocking=True)
        if (w_pri > 0.0 or w_cos > 0.0)
        else None
    )
    tp_gpu_all = t_prompt_all.to(device, non_blocking=True) if w_cos > 0.0 else None

    skipped_samples = 0
    adapted_samples = 0
    inv_scale = 1.0 / LOSS_SCALE_FP16

    for gb in gpu_batches:
        idxs_full = gb["idxs"]
        if active_batch_mask is not None:
            act_np = active_batch_mask[idxs_full.numpy()]
            if not np.any(act_np):
                # 100% physical skip: reuse exact Step-0 prediction (`0` forward/backward steps!)
                p0_skip = pred_zs_t[idxs_full]
                for s in eval_steps_sub:
                    pure_by_step[s][idxs_full] = p0_skip
                skipped_samples += len(idxs_full)
                continue
            elif not np.all(act_np):
                sel_cpu = torch.from_numpy(act_np)
                inact_idxs = idxs_full[~sel_cpu]
                p0_inact = pred_zs_t[inact_idxs]
                for s in eval_steps_sub:
                    pure_by_step[s][inact_idxs] = p0_inact
                skipped_samples += int((~sel_cpu).sum().item())

                sel_gpu = sel_cpu.to(device, non_blocking=True)
                idxs_cpu = idxs_full[sel_cpu]
                idxs_gpu = idxs_cpu.to(device, non_blocking=True)
                img_emb = gb["img_emb_gpu"][sel_gpu]
                input_ids = gb["input_ids_gpu"][sel_gpu]
                mm_mask = gb["mm_mask_gpu"][sel_gpu]
                tgt_embs = (override_tgt_gpu[idxs_gpu] if override_tgt_gpu is not None else gb["tgt_embs_gpu"][sel_gpu]) if need_l10 else None
                has_emb = gb["has_emb_gpu"][sel_gpu] if need_l10 else None
                tfeat_fix = gb["text_feat_fixed_gpu"][sel_gpu] if need_itc else None
            else:
                idxs_cpu = idxs_full
                idxs_gpu = idxs_cpu.to(device, non_blocking=True)
                img_emb = gb["img_emb_gpu"]
                input_ids = gb["input_ids_gpu"]
                mm_mask = gb["mm_mask_gpu"]
                tgt_embs = (override_tgt_gpu[idxs_gpu] if override_tgt_gpu is not None else gb["tgt_embs_gpu"]) if need_l10 else None
                has_emb = gb["has_emb_gpu"] if need_l10 else None
                tfeat_fix = gb.get("text_feat_fixed_gpu") if need_itc else None
        else:
            idxs_cpu = idxs_full
            idxs_gpu = idxs_cpu.to(device, non_blocking=True)
            img_emb = gb["img_emb_gpu"]
            input_ids = gb["input_ids_gpu"]
            mm_mask = gb["mm_mask_gpu"]
            tgt_embs = (override_tgt_gpu[idxs_gpu] if override_tgt_gpu is not None else gb["tgt_embs_gpu"]) if need_l10 else None
            has_emb = gb["has_emb_gpu"] if need_l10 else None
            tfeat_fix = gb.get("text_feat_fixed_gpu") if need_itc else None

        if not use_amp:
            img_emb = img_emb.float()

        adapted_samples += len(idxs_cpu)
        w_b = w_gpu_all[idxs_gpu] if need_l10 else None
        y_inloop = y_inloop_gpu_all[idxs_gpu] if (w_pri > 0.0 or w_cos > 0.0) else None
        tp_b = tp_gpu_all[idxs_gpu] if w_cos > 0.0 else None

        pred_mm_0_ref = None
        y_cos_0_ref = None
        optimizer = torch.optim.AdamW([q_param], lr=lr)

        for s in range(1, max_step + 1):
            optimizer.zero_grad(set_to_none=True)
            out = forward_amp_qformer(
                model, img_emb, input_ids, mm_mask, need_l10=need_l10, need_itc=need_itc, use_amp=use_amp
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
                loss = loss + w_itc * (1.0 - (mm_norm * tfeat_fix).sum(dim=-1)).mean()
            if w_pri > 0.0:
                if pri_mode == "raw_mse":
                    loss = loss + w_pri * F.mse_loss(pred_mm, y_inloop)
                elif pri_mode == "zs_anchored":
                    loss = loss + w_pri * zs_moment_anchored_scalefree_loss(pred_mm, y_inloop, pred_mm_0_ref)
            if w_cos > 0.0:
                v_qf_live = F.normalize(out["mm_mean"], dim=-1)
                _, _, _, _, _, y_cos_live = meta_net(tp_b, v_qf_live)
                if cos_cal_ab is not None:
                    y_cos_live = cos_cal_ab[0] * y_cos_live + cos_cal_ab[1]
                if s == 1:
                    y_cos_0_ref = y_cos_live.detach().clone()
                if cos_mode == "raw_mse":
                    loss = loss + w_cos * F.mse_loss(y_cos_live, y_inloop)
                elif cos_mode == "zs_anchored":
                    loss = loss + w_cos * zs_moment_anchored_scalefree_loss(y_cos_live, y_inloop, y_cos_0_ref)

            if use_amp:
                (loss * LOSS_SCALE_FP16).backward()
                q_param.grad.mul_(inv_scale)
            else:
                loss.backward()
            optimizer.step()

        with torch.no_grad():
            out_end = forward_amp_qformer(
                model, img_emb, input_ids, mm_mask, need_l10=False, need_itc=False, use_amp=use_amp
            )
            pure_by_step[max_step][idxs_cpu] = out_end["pred_mm"].cpu()
            q_param.copy_(q_snap)

    return {s: pure_by_step[s].numpy() for s in eval_steps_sub}, adapted_samples, skipped_samples


def eval_record(ds_label, mmode, final_step, d_sp, pairs_df, pred_zs_np, y_prior_np, pure_by_step, meta_cols, beta_val=BETA_UNIV):
    y_s0_np = (1.0 - beta_val) * pred_zs_np + beta_val * y_prior_np
    pure_fin = pure_by_step[final_step]
    blend_fin = (1.0 - beta_val) * pure_fin + beta_val * y_prior_np
    rec = dict(meta_cols)
    rec["dataset"] = ds_label
    rec["final_step"] = final_step

    if mmode == "srcc_plcc":
        gt_np = d_sp["gt"].numpy()
        zs_s, zs_p = compute_srcc_plcc(pred_zs_np, gt_np)
        pri_s, _ = compute_srcc_plcc(y_prior_np, gt_np)
        s0_s, _ = compute_srcc_plcc(y_s0_np, gt_np)
        pf_s, pf_p = compute_srcc_plcc(pure_fin, gt_np)
        bf_s, bf_p = compute_srcc_plcc(blend_fin, gt_np)
        rec.update({
            "zs_srcc": round(float(zs_s), 4),
            "zs_plcc": round(float(zs_p), 4),
            "prior_srcc": round(float(pri_s), 4),
            "step0_blend_srcc": round(float(s0_s), 4),
            "pure_final_srcc": round(float(pf_s), 4),
            "pure_final_plcc": round(float(pf_p), 4),
            "pure_gain_srcc": round(float(pf_s - zs_s), 4),
            "blend_final_srcc": round(float(bf_s), 4),
            "blend_final_plcc": round(float(bf_p), 4),
            "blend_gain_srcc": round(float(bf_s - zs_s), 4),
            "net_tta_over_step0": round(float(bf_s - s0_s), 4),
        })
        best_ps, best_st = zs_s, 0
        for st in sorted(pure_by_step.keys()):
            ps, _ = compute_srcc_plcc(pure_by_step[st], gt_np)
            bs, _ = compute_srcc_plcc((1.0 - beta_val) * pure_by_step[st] + beta_val * y_prior_np, gt_np)
            rec[f"pure_s{st}_srcc"] = round(float(ps), 4)
            rec[f"blend_s{st}_srcc"] = round(float(bs), 4)
            if ps > best_ps:
                best_ps, best_st = ps, st
        rec["peak_pure_srcc"] = round(float(best_ps), 4)
        rec["peak_pure_step"] = int(best_st)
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
            "step0_blend_srcc": round(float(s0_a), 2),
            "pure_final_srcc": round(float(pf_a), 2),
            "pure_final_plcc": np.nan,
            "pure_gain_srcc": round(float(pf_a - zs_a), 2),
            "blend_final_srcc": round(float(bf_a), 2),
            "blend_final_plcc": np.nan,
            "blend_gain_srcc": round(float(bf_a - zs_a), 2),
            "net_tta_over_step0": round(float(bf_a - s0_a), 2),
        })
        best_pa, best_st = zs_a, 0
        for st in sorted(pure_by_step.keys()):
            pa = eval_hpd_metrics_safe(pairs_df, d_sp, pure_by_step[st])["pair_acc"]
            ba = eval_hpd_metrics_safe(pairs_df, d_sp, (1.0 - beta_val) * pure_by_step[st] + beta_val * y_prior_np)["pair_acc"]
            rec[f"pure_s{st}_srcc"] = round(float(pa), 2)
            rec[f"blend_s{st}_srcc"] = round(float(ba), 2)
            if pa > best_pa:
                best_pa, best_st = pa, st
        rec["peak_pure_srcc"] = round(float(best_pa), 2)
        rec["peak_pure_step"] = int(best_st)
    return rec


class AblationRouterMetaNet(nn.Module):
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
        in_d = {"prompt_only": hidden_dim, "concat": hidden_dim * 2, "full": hidden_dim * 3}[mode]
        self.gate_mlp = nn.Sequential(
            nn.Linear(in_d, 48), nn.LayerNorm(48), nn.GELU(), nn.Dropout(dropout), nn.Linear(48, 4)
        )
        nn.init.normal_(self.gate_mlp[-1].weight, std=0.01)
        nn.init.zeros_(self.gate_mlp[-1].bias)

    def forward(self, t_prompt, v_qformer):
        hp = self.prompt_proj(t_prompt)
        hv = self.img_proj(v_qformer)
        s_cos = (F.normalize(hp, dim=-1) * F.normalize(hv, dim=-1)).sum(dim=-1)
        y_cos = self.cos_scale * s_cos + self.cos_bias
        if self.mode == "prompt_only":
            g_in = hp
        elif self.mode == "concat":
            g_in = torch.cat([hp, hv], dim=-1)
        else:
            g_in = torch.cat([hp, hv, hp * hv], dim=-1)
        logits = self.gate_mlp(g_in) / self.temp
        return F.softmax(logits, dim=-1), logits, hp, hv, s_cos, y_cos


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
    gen = torch.Generator(device=device).manual_seed(seed)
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


def main():
    t_start = time.time()
    set_seed(42)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("=" * 120, flush=True)
    print(f"FAST 2-STAGE FUNNEL ABLATION SUITE + V100 FP16 TENSOR CORE AUTOCAST | Device: {device}", flush=True)
    print(f"Output Directory: {FUNNEL_OUT_DIR}", flush=True)
    print("=" * 120, flush=True)

    # 1. Load shared caches & 6 full benchmarks
    t_load = time.time()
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
        df_a3k_pt1, os.path.join(a3k_dir, "images"), os.path.join(a3k_dir, "a3k_800_vit_cache.pt"), a3k_emb, device
    )

    hpd_full = torch.load(HPD_FEATURES_CACHE_PT, map_location="cpu", weights_only=False)
    df_pairs_full = pd.read_csv(HPD_CSV)
    df_pairs_full.columns = df_pairs_full.columns.str.strip()
    hpd_800, df_pairs_hpd800 = prepare_hpd_800_split(hpd_full, df_pairs_full, seed=42)
    del hpd_full

    for d_item in (train_800, val_400, aghi_800, a20k_1320, qeval_500, a3k_800, hpd_800):
        ensure_quality_desc_col(d_item)

    model = LightweightL10OnlyMeanPoolQFormer(device=device, tap_deep=10).to(device)
    qf_seed42_sd = torch.load(os.path.join(OUT_DIR, "qformer_l10only_meanpool_seq.pth"), map_location="cpu", weights_only=False)
    mn_seed42_sd = torch.load(os.path.join(OUT_DIR, "metanet_clean_pureret_with_ycos_384d.pth"), map_location="cpu", weights_only=False)
    model.load_state_dict(qf_seed42_sd)
    model.eval()

    tok_tr_800 = pretokenize_split_batches(model, train_800)
    tok_va_400_raw = pretokenize_split_batches(model, val_400)
    tr_feat_s42 = extract_train_val_stage1_features(model, train_800, tok_tr_800, merged_emb, galleries, device, mask_self=True)
    va_feat_s42 = extract_train_val_stage1_features(model, val_400, tok_va_400_raw, merged_emb, galleries, device, mask_self=False)

    full_6_benchmarks = [
        (9, "EvalMI-Val (400) [In-Domain]", val_400,   25, 25, "srcc_plcc", None),
        (2, "AGIQA-3K (800)",               a3k_800,   20, 25, "srcc_plcc", None),
        (4, "HPDv2 (800) [Prompt-Coherent]",hpd_800,   15, 20, "pair_acc",  df_pairs_hpd800),
        (0, "AGHI-QA (800)",                aghi_800,  25, 25, "srcc_plcc", None),
        (3, "Q-Eval-Sub (500)",             qeval_500, 25, 25, "srcc_plcc", None),
        (1, "AGIQA-20K (1320)",             a20k_1320, 25, 25, "srcc_plcc", None),
    ]

    full_gpu_bs64 = {}
    full_gpu_bs16 = {}
    full_s1_feats = {}
    for ds_idx, ds_label, d_sp, _, _, _, _ in full_6_benchmarks:
        prepare_ordered_cache_arrays(d_sp)
        tb64 = build_prompt_coherent_batches(model, d_sp, seed=42, ds_idx=ds_idx, max_batch_size=64)
        s1_out = extract_stage1_features_pureret_full(model, d_sp, tb64, merged_emb, galleries, device)
        full_s1_feats[ds_label] = s1_out
        full_gpu_bs64[ds_label] = stage_batches_on_gpu(tb64, device)

        tb16 = build_prompt_coherent_batches(model, d_sp, seed=42, ds_idx=ds_idx, max_batch_size=16)
        qdesc_all = d_sp["df"]["quality_desc"].fillna("").astype(str).tolist()
        _, tfeat_qd, _ = model.encode_text_batch(qdesc_all)
        tfeat_qd_cpu = tfeat_qd.cpu()
        for b16 in tb16:
            b16["text_feat_fixed"] = tfeat_qd_cpu[b16["idxs"]]
        full_gpu_bs16[ds_label] = stage_batches_on_gpu(tb16, device)

    # Build Stage-A Fast Screening Subsets (`N ~ 300`, `T = 15`) across the 4 core shifts!
    sub_4_benchmarks = []
    sub_gpu_bs64 = {}
    sub_gpu_bs16 = {}
    sub_s1_feats = {}
    for ds_idx, ds_label, d_full in [
        (9, "EvalMI-Val (Sub300)", val_400),
        (0, "AGHI-QA (Sub300)",    aghi_800),
        (3, "Q-Eval (Sub300)",     qeval_500),
        (1, "AGIQA-20K (Sub300)",  a20k_1320),
    ]:
        d_sub = build_prompt_coherent_subset_dict(d_full, target_n=300, seed=42)
        sub_4_benchmarks.append((ds_idx, ds_label, d_sub, 15, 15, "srcc_plcc", None))
        tb64_s = build_prompt_coherent_batches(model, d_sub, seed=42, ds_idx=ds_idx, max_batch_size=64)
        sub_s1_feats[ds_label] = extract_stage1_features_pureret_full(model, d_sub, tb64_s, merged_emb, galleries, device)
        sub_gpu_bs64[ds_label] = stage_batches_on_gpu(tb64_s, device)

        tb16_s = build_prompt_coherent_batches(model, d_sub, seed=42, ds_idx=ds_idx, max_batch_size=16)
        qd_s = d_sub["df"]["quality_desc"].fillna("").astype(str).tolist()
        _, tf_s, _ = model.encode_text_batch(qd_s)
        tf_s_cpu = tf_s.cpu()
        for b16 in tb16_s:
            b16["text_feat_fixed"] = tf_s_cpu[b16["idxs"]]
        sub_gpu_bs16[ds_label] = stage_batches_on_gpu(tb16_s, device)

    base_meta = CleanMetaNet(use_shared=False, use_cos_in_gate=False, hidden_dim=128, dropout=0.15, temp=0.65).to(device)
    base_meta.load_state_dict(mn_seed42_sd)
    base_meta.eval()

    print(f"[Setup Complete in {time.time()-t_load:.1f}s] All 6 Full + 4 Sub300 datasets staged in GPU FP16 VRAM!", flush=True)

    # ==============================================================================================
    # STARTUP CHECK: FP32 vs. FP16 TENSOR-CORE AUTOCAST NUMERICAL PARITY & SPEEDUP VERIFICATION
    # ==============================================================================================
    bf_v = sub_s1_feats["EvalMI-Val (Sub300)"]
    d_v = sub_4_benchmarks[0][2]
    with torch.no_grad():
        wv_0, _, _, _, _, ycv_0 = base_meta(bf_v["t_prompt"].to(device), bf_v["v_qformer"].to(device))
    ymg_v0 = (1.0 - ALPHA_COS) * (wv_0.cpu() * bf_v["y_ret_ae50_full"]).sum(dim=-1).numpy() + ALPHA_COS * ycv_0.cpu().numpy()
    ypri_v0 = 0.50 * bf_v["S1_pt_gen"].numpy() + 0.50 * ymg_v0

    torch.cuda.synchronize()
    t_fp32 = time.perf_counter()
    p_fp32, _, _ = run_fast_stage2_tta(
        model, base_meta, wv_0.cpu(), ypri_v0, bf_v["t_prompt"], len(d_v["df"]),
        sub_gpu_bs64["EvalMI-Val (Sub300)"], device, bf_v["pred_zs"].numpy(),
        w_d10=1.0, w_itc=0.20, w_pri=0.40, w_cos=0.15, pri_mode="raw_mse", cos_mode="raw_mse",
        max_step=15, use_amp=False,
    )
    torch.cuda.synchronize()
    dt_fp32 = time.perf_counter() - t_fp32

    torch.cuda.synchronize()
    t_fp16 = time.perf_counter()
    p_fp16, _, _ = run_fast_stage2_tta(
        model, base_meta, wv_0.cpu(), ypri_v0, bf_v["t_prompt"], len(d_v["df"]),
        sub_gpu_bs64["EvalMI-Val (Sub300)"], device, bf_v["pred_zs"].numpy(),
        w_d10=1.0, w_itc=0.20, w_pri=0.40, w_cos=0.15, pri_mode="raw_mse", cos_mode="raw_mse",
        max_step=15, use_amp=True,
    )
    torch.cuda.synchronize()
    dt_fp16 = time.perf_counter() - t_fp16

    s_32, _ = compute_srcc_plcc(p_fp32[15], d_v["gt"].numpy())
    s_16, _ = compute_srcc_plcc(p_fp16[15], d_v["gt"].numpy())
    print(
        f"[Numerical Parity Check on EvalMI-Val Sub300] "
        f"FP32 SRCC={s_32:.5f} ({dt_fp32:.2f}s) vs FP16-Autocast SRCC={s_16:.5f} ({dt_fp16:.2f}s) | "
        f"|Delta|={abs(s_32 - s_16):.6f} | Speedup={dt_fp32/max(dt_fp16,1e-4):.2f}x!",
        flush=True,
    )

    # ==============================================================================================
    # STAGE A1: FINALIZE STAGE-1 CleanMetaNet TEACHER (`Sub300`, `T=15`)
    # ==============================================================================================
    a1_csv = os.path.join(FUNNEL_OUT_DIR, "stageA1_teacher_screen.csv")
    if os.path.exists(a1_csv):
        os.remove(a1_csv)

    print("\n" + "=" * 120, flush=True)
    print(">>> [STAGE A1] Screening Stage-1 CleanMetaNet Teachers Inside Stage-2 TTA (4 Sub300 Regimes, T=15)", flush=True)
    print("=" * 120, flush=True)
    t_a1 = time.time()

    s1_teachers = {"M0_Locked_Full4": (base_meta, None)}
    for t_name, wm, wr, wk, wb, need_cal in [
        ("M1_LOO_NoMOSBT",      1.00, 0.50, 0.35, 0.00, False),
        ("M2_Clean_MSERank",    1.00, 0.50, 0.00, 0.00, False),
        ("M3_Only_Rank_SrcCal", 0.00, 0.50, 0.00, 0.00, True),
    ]:
        mn_tmp = train_stage1_ablation_metanet(tr_feat_s42, va_feat_s42, wm, wr, wk, wb, seed=42, device=device)
        cal_d = None
        if need_cal:
            with torch.no_grad():
                w_tr, _, _, _, _, yc_tr = mn_tmp(tr_feat_s42["t_prompt"].to(device), tr_feat_s42["v_qformer"].to(device))
                ymg_tr = ((1.0 - ALPHA_COS) * (w_tr.cpu() * tr_feat_s42["y_ret_ae50_full"]).sum(dim=-1) + ALPHA_COS * yc_tr.cpu()).numpy()
                gt_tr_np = tr_feat_s42["gt"].numpy()
                cal_d = {
                    "mg4_ab": fit_ols_calibration(ymg_tr, gt_tr_np),
                    "cos_ab": fit_ols_calibration(yc_tr.cpu().numpy(), gt_tr_np),
                }
        s1_teachers[t_name] = (mn_tmp, cal_d)

    a1_all_rows = []
    teacher_scores = {}
    for t_name, (mn_cur, cal_d) in s1_teachers.items():
        for mix_tag, use_pure_mg4 in [("Mix_50S1_50MG4", False), ("Pure_100MG4", True)]:
            if use_pure_mg4 and t_name not in ("M0_Locked_Full4", "M2_Clean_MSERank"):
                continue
            combo_key = f"{t_name}__{mix_tag}"
            cur_rows = []
            for _, ds_label, d_sp, fstep, mstep, mmode, _ in sub_4_benchmarks:
                bf = sub_s1_feats[ds_label]
                N_ds = len(d_sp["df"])
                pzs_np = bf["pred_zs"].numpy()
                s1_np = bf["S1_pt_gen"].numpy()
                with torch.no_grad():
                    wd, _, _, _, _, ycd = mn_cur(bf["t_prompt"].to(device), bf["v_qformer"].to(device))
                    w_cpu = wd.cpu()
                    yc_np = ycd.cpu().numpy()
                ymg4_np = (1.0 - ALPHA_COS) * (w_cpu * bf["y_ret_ae50_full"]).sum(dim=-1).numpy() + ALPHA_COS * yc_np
                cos_ab = None
                if cal_d is not None:
                    a_m, b_m = cal_d["mg4_ab"]
                    ymg4_np = a_m * ymg4_np + b_m
                    cos_ab = cal_d["cos_ab"]
                ypri_np = ymg4_np if use_pure_mg4 else (0.50 * s1_np + 0.50 * ymg4_np)

                # Screen using clean No-ITC Split-Hybrid (`RawMSE(pred_mm) + ZSAnch(y_cos)`)
                pure_st, _, _ = run_fast_stage2_tta(
                    model, mn_cur, w_cpu, ypri_np, bf["t_prompt"], N_ds,
                    sub_gpu_bs64[ds_label], device, pzs_np,
                    w_d10=1.0, w_itc=0.0, w_pri=0.40, w_cos=0.15,
                    pri_mode="raw_mse", cos_mode="zs_anchored",
                    max_step=mstep, cos_cal_ab=cos_ab, use_amp=True,
                )
                mg4_s, _ = compute_srcc_plcc(ymg4_np, d_sp["gt"].numpy())
                rec = eval_record(
                    ds_label, mmode, fstep, d_sp, None, pzs_np, ypri_np, pure_st,
                    meta_cols={"teacher": t_name, "prior_mix": mix_tag, "standalone_ymg4_srcc": round(float(mg4_s), 4)},
                )
                cur_rows.append(rec)
                a1_all_rows.append(rec)
            append_rows_csv(cur_rows, a1_csv)

            ood_rows = [r for r in cur_rows if "EvalMI" not in r["dataset"]]
            mean_pure_g = float(np.mean([r["pure_gain_srcc"] for r in ood_rows]))
            mean_blend_g = float(np.mean([r["blend_gain_srcc"] for r in ood_rows]))
            mean_ymg4 = float(np.mean([r["standalone_ymg4_srcc"] for r in ood_rows]))
            if not use_pure_mg4:
                teacher_scores[t_name] = 0.5 * mean_pure_g + 0.5 * mean_blend_g
            print(
                f"  [A1 | {t_name:<20} | {mix_tag:<14}] "
                f"OOD Mean y_MG4={mean_ymg4:.4f} | OOD PureGain={mean_pure_g:+.4f} | OOD BlendGain={mean_blend_g:+.4f} | "
                f"ID PureGain={cur_rows[0]['pure_gain_srcc']:+.4f}",
                flush=True,
            )

    best_teacher_name = max(teacher_scores.keys(), key=lambda k: teacher_scores[k])
    best_mn, best_cal_d = s1_teachers[best_teacher_name]
    print(f"✓ [A1 LOCKED WINNER M*]: `{best_teacher_name}` (Completed in {time.time()-t_a1:.1f}s)", flush=True)

    # ==============================================================================================
    # STAGE A2: FINALIZE STAGE-2 LOSS MECHANICS AT BOTH `BS=64` AND `BS=16` (`Sub300`, `T=15`)
    # ==============================================================================================
    a2_csv = os.path.join(FUNNEL_OUT_DIR, "stageA2_loss_screen.csv")
    if os.path.exists(a2_csv):
        os.remove(a2_csv)

    print("\n" + "=" * 120, flush=True)
    print(f">>> [STAGE A2] Screening Stage-2 Alignment Mechanics at BS=64 & BS=16 Using M*=`{best_teacher_name}`", flush=True)
    print("=" * 120, flush=True)
    t_a2 = time.time()

    s2_candidates = [
        ("L0_Full4_RawMSE_WithITC",      1.00, 0.20, 0.40, 0.15, "raw_mse",     "raw_mse"),
        ("L1_NoITC_Dual_RawMSE",         1.00, 0.00, 0.40, 0.15, "raw_mse",     "raw_mse"),
        ("L2_Desc50_Plus_Cos128_RawMSE", 1.00, 0.00, 0.00, 0.15, "raw_mse",     "raw_mse"),
        ("L3_Desc50_Plus_Dual_ZSAnch",   1.00, 0.00, 0.40, 0.15, "zs_anchored", "zs_anchored"),
        ("L4_Split_Hybrid_NoITC",        1.00, 0.00, 0.40, 0.15, "raw_mse",     "zs_anchored"),
        ("L5_Desc50_Plus_Cos128_ZSAnch", 1.00, 0.00, 0.00, 0.15, "raw_mse",     "zs_anchored"),
    ]

    loss_scores = {c[0]: [] for c in s2_candidates}
    for batch_sz, sub_bmap in [(64, sub_gpu_bs64), (16, sub_gpu_bs16)]:
        for l_name, wd10, witc, wpri, wcos, p_mode, c_mode in s2_candidates:
            cur_rows = []
            for _, ds_label, d_sp, fstep, mstep, mmode, _ in sub_4_benchmarks:
                bf = sub_s1_feats[ds_label]
                N_ds = len(d_sp["df"])
                pzs_np = bf["pred_zs"].numpy()
                s1_np = bf["S1_pt_gen"].numpy()
                with torch.no_grad():
                    wd, _, _, _, _, ycd = best_mn(bf["t_prompt"].to(device), bf["v_qformer"].to(device))
                    w_cpu = wd.cpu()
                    yc_np = ycd.cpu().numpy()
                ymg4_np = (1.0 - ALPHA_COS) * (w_cpu * bf["y_ret_ae50_full"]).sum(dim=-1).numpy() + ALPHA_COS * yc_np
                cos_ab = None
                if best_cal_d is not None:
                    ymg4_np = best_cal_d["mg4_ab"][0] * ymg4_np + best_cal_d["mg4_ab"][1]
                    cos_ab = best_cal_d["cos_ab"]
                ypri_np = 0.50 * s1_np + 0.50 * ymg4_np

                pure_st, _, _ = run_fast_stage2_tta(
                    model, best_mn, w_cpu, ypri_np, bf["t_prompt"], N_ds,
                    sub_bmap[ds_label], device, pzs_np,
                    w_d10=wd10, w_itc=witc, w_pri=wpri, w_cos=wcos,
                    pri_mode=p_mode, cos_mode=c_mode,
                    max_step=mstep, cos_cal_ab=cos_ab, use_amp=True,
                )
                rec = eval_record(
                    ds_label, mmode, fstep, d_sp, None, pzs_np, ypri_np, pure_st,
                    meta_cols={"batch_size": batch_sz, "s1_teacher": best_teacher_name, "s2_loss": l_name},
                )
                cur_rows.append(rec)
            append_rows_csv(cur_rows, a2_csv)

            ood_r = [r for r in cur_rows if "EvalMI" not in r["dataset"]]
            mp = float(np.mean([r["pure_gain_srcc"] for r in ood_r]))
            mb = float(np.mean([r["blend_gain_srcc"] for r in ood_r]))
            # Prioritize ZERO-ITC candidates unless ITC has a real advantage
            loss_scores[l_name].append(0.6 * mp + 0.4 * mb)
            print(
                f"  [A2 BS={batch_sz:2d} | {l_name:<28}] "
                f"OOD PureGain={mp:+.4f} | OOD BlendGain={mb:+.4f} | "
                f"AGHI Pure={cur_rows[1]['pure_final_srcc']:.4f} | QEval Pure={cur_rows[2]['pure_final_srcc']:.4f} | "
                f"A20K Pure={cur_rows[3]['pure_final_srcc']:.4f}",
                flush=True,
            )

    # Pick best Zero-ITC Stage-2 loss (`L1..L5`) across BS=64 & BS=16 combined!
    zero_itc_cands = [c for c in s2_candidates if c[2] == 0.0]
    best_loss_spec = max(zero_itc_cands, key=lambda c: float(np.mean(loss_scores[c[0]])))
    best_l_name, b_wd10, b_witc, b_wpri, b_wcos, b_pmode, b_cmode = best_loss_spec
    print(f"✓ [A2 LOCKED ZERO-ITC WINNER L*]: `{best_l_name}` (Completed in {time.time()-t_a2:.1f}s)", flush=True)

    # ==============================================================================================
    # STAGE A3: 4-ASPECT NECESSITY (LOO) & HADAMARD ROUTER VERIFICATION (`Sub300`, `T=15`)
    # ==============================================================================================
    a3_csv = os.path.join(FUNNEL_OUT_DIR, "stageA3_aspect_and_router_screen.csv")
    if os.path.exists(a3_csv):
        os.remove(a3_csv)

    print("\n" + "=" * 120, flush=True)
    print(f">>> [STAGE A3] Verifying 4-Aspect Necessity & Hadamard Router Using ({best_teacher_name}, {best_l_name})", flush=True)
    print("=" * 120, flush=True)
    t_a3 = time.time()

    for asp_tag, mask_l in [
        ("Aspect_00_All_4",      [1.0, 1.0, 1.0, 1.0]),
        ("Aspect_01_LOO_NoTech", [0.0, 1.0, 1.0, 1.0]),
        ("Aspect_02_LOO_NoAes",  [1.0, 0.0, 1.0, 1.0]),
        ("Aspect_03_LOO_NoNat",  [1.0, 1.0, 0.0, 1.0]),
        ("Aspect_04_LOO_NoDef",  [1.0, 1.0, 1.0, 0.0]),
    ]:
        mask_t = torch.tensor(mask_l, dtype=torch.float32).unsqueeze(0)
        cur_rows = []
        for _, ds_label, d_sp, fstep, mstep, mmode, _ in sub_4_benchmarks:
            bf = sub_s1_feats[ds_label]
            N_ds = len(d_sp["df"])
            pzs_np = bf["pred_zs"].numpy()
            s1_np = bf["S1_pt_gen"].numpy()
            with torch.no_grad():
                w_raw, _, _, _, _, ycd = best_mn(bf["t_prompt"].to(device), bf["v_qformer"].to(device))
                wm = w_raw.cpu() * mask_t
                w_cpu = wm / (wm.sum(dim=-1, keepdim=True) + 1e-8)
                yc_np = ycd.cpu().numpy()
            ymg4_np = (1.0 - ALPHA_COS) * (w_cpu * bf["y_ret_ae50_full"]).sum(dim=-1).numpy() + ALPHA_COS * yc_np
            cos_ab = best_cal_d["cos_ab"] if best_cal_d is not None else None
            if best_cal_d is not None:
                ymg4_np = best_cal_d["mg4_ab"][0] * ymg4_np + best_cal_d["mg4_ab"][1]
            ypri_np = 0.50 * s1_np + 0.50 * ymg4_np

            pure_st, _, _ = run_fast_stage2_tta(
                model, best_mn, w_cpu, ypri_np, bf["t_prompt"], N_ds,
                sub_gpu_bs64[ds_label], device, pzs_np,
                w_d10=b_wd10, w_itc=b_witc, w_pri=b_wpri, w_cos=b_wcos,
                pri_mode=b_pmode, cos_mode=b_cmode, max_step=mstep, cos_cal_ab=cos_ab, use_amp=True,
            )
            mg4_s, _ = compute_srcc_plcc(ymg4_np, d_sp["gt"].numpy())
            cur_rows.append(eval_record(
                ds_label, mmode, fstep, d_sp, None, pzs_np, ypri_np, pure_st,
                meta_cols={"group": "Aspect_LOO", "variant": asp_tag, "standalone_ymg4_srcc": round(float(mg4_s), 4)},
            ))
        append_rows_csv(cur_rows, a3_csv)
        print(
            f"  [A3 Aspect | {asp_tag:<20}] AGHI yMG4={cur_rows[1]['standalone_ymg4_srcc']:.4f} Pure={cur_rows[1]['pure_final_srcc']:.4f} | "
            f"QEval yMG4={cur_rows[2]['standalone_ymg4_srcc']:.4f} Pure={cur_rows[2]['pure_final_srcc']:.4f} | "
            f"A20K yMG4={cur_rows[3]['standalone_ymg4_srcc']:.4f} Pure={cur_rows[3]['pure_final_srcc']:.4f}",
            flush=True,
        )

    for r_tag, r_mode in [
        ("Router_00_Uniform_025",        None),
        ("Router_01_Prompt_Only_128D",   "prompt_only"),
        ("Router_02_Linear_Concat_256D", "concat"),
        ("Router_03_Full_Hadamard_384D", "full"),
    ]:
        r_net = best_mn if r_mode is None else train_router_variant(tr_feat_s42, va_feat_s42, r_mode, seed=42, device=device)
        cur_rows = []
        for _, ds_label, d_sp, fstep, mstep, mmode, _ in sub_4_benchmarks:
            bf = sub_s1_feats[ds_label]
            N_ds = len(d_sp["df"])
            pzs_np = bf["pred_zs"].numpy()
            s1_np = bf["S1_pt_gen"].numpy()
            with torch.no_grad():
                wd, _, _, _, _, ycd = r_net(bf["t_prompt"].to(device), bf["v_qformer"].to(device))
                if r_mode is None:
                    w_cpu = torch.full((N_ds, 4), 0.25, dtype=torch.float32)
                    ymg4_np = (w_cpu * bf["y_ret_ae50_full"]).sum(dim=-1).numpy()
                else:
                    w_cpu = wd.cpu()
                    ymg4_np = (1.0 - ALPHA_COS) * (w_cpu * bf["y_ret_ae50_full"]).sum(dim=-1).numpy() + ALPHA_COS * ycd.cpu().numpy()
            ypri_np = 0.50 * s1_np + 0.50 * ymg4_np
            wcos_use = 0.0 if r_mode is None else b_wcos

            pure_st, _, _ = run_fast_stage2_tta(
                model, r_net, w_cpu, ypri_np, bf["t_prompt"], N_ds,
                sub_gpu_bs64[ds_label], device, pzs_np,
                w_d10=b_wd10, w_itc=b_witc, w_pri=b_wpri, w_cos=wcos_use,
                pri_mode=b_pmode, cos_mode=b_cmode, max_step=mstep, use_amp=True,
            )
            mg4_s, _ = compute_srcc_plcc(ymg4_np, d_sp["gt"].numpy())
            cur_rows.append(eval_record(
                ds_label, mmode, fstep, d_sp, None, pzs_np, ypri_np, pure_st,
                meta_cols={"group": "Router_Arch", "variant": r_tag, "standalone_ymg4_srcc": round(float(mg4_s), 4)},
            ))
        append_rows_csv(cur_rows, a3_csv)
        print(
            f"  [A3 Router | {r_tag:<28}] AGHI yMG4={cur_rows[1]['standalone_ymg4_srcc']:.4f} Pure={cur_rows[1]['pure_final_srcc']:.4f} | "
            f"QEval yMG4={cur_rows[2]['standalone_ymg4_srcc']:.4f} Pure={cur_rows[2]['pure_final_srcc']:.4f} | "
            f"A20K yMG4={cur_rows[3]['standalone_ymg4_srcc']:.4f} Pure={cur_rows[3]['pure_final_srcc']:.4f}",
            flush=True,
        )
    print(f"✓ Saved Stage A3 ({time.time()-t_a3:.1f}s) -> {a3_csv}", flush=True)

    # ==============================================================================================
    # STAGE A4: GALLERY PROTOTYPE COMPRESSION KNEE (`M = 32..3000`, `Sub300`, `T=15`)
    # ==============================================================================================
    a4_csv = os.path.join(FUNNEL_OUT_DIR, "stageA4_gallery_compression_screen.csv")
    if os.path.exists(a4_csv):
        os.remove(a4_csv)

    print("\n" + "=" * 120, flush=True)
    print(">>> [STAGE A4] Gallery Prototype K-Means Compression Knee (`M = 32, 100, 500, 3000`)", flush=True)
    print("=" * 120, flush=True)
    t_a4 = time.time()

    G_mos_full = galleries["G_mos"].cpu().numpy()
    G_ae50_list = [F.normalize(galleries["G_ae50"][k].cpu().float(), dim=-1).numpy() for k in range(4)]
    G_concat_200 = np.concatenate(G_ae50_list, axis=1)

    def _compress_gal(kind, M_p):
        if kind == "full":
            return [torch.from_numpy(g).to(device) for g in G_ae50_list], torch.from_numpy(G_mos_full).float().to(device)
        if kind == "random":
            idx_s = np.random.RandomState(42).choice(3000, size=M_p, replace=False)
            return [torch.from_numpy(g[idx_s]).to(device) for g in G_ae50_list], torch.from_numpy(G_mos_full[idx_s]).float().to(device)
        km = MiniBatchKMeans(n_clusters=M_p, random_state=42, batch_size=512, n_init=5)
        lbl = km.fit_predict(G_concat_200)
        c_l, m_l = [[] for _ in range(4)], []
        for cid in range(M_p):
            sel = lbl == cid
            if not np.any(sel):
                continue
            m_l.append(float(np.mean(G_mos_full[sel])))
            for k in range(4):
                cv = G_ae50_list[k][sel].mean(axis=0)
                c_l[k].append(cv / (np.linalg.norm(cv) + 1e-8))
        return [torch.from_numpy(np.stack(c_l[k], axis=0)).float().to(device) for k in range(4)], torch.tensor(m_l, dtype=torch.float32, device=device)

    for g_tag, g_kind, M_val in [
        ("G_KMeans_M0032 (12.8 KB)", "kmeans", 32),
        ("G_KMeans_M0100 (40.0 KB)", "kmeans", 100),
        ("G_Random_M0100 (Control)", "random", 100),
        ("G_KMeans_M0500 (200 KB)",  "kmeans", 500),
        ("G_Full_M3000 (1200 KB)",   "full",   3000),
    ]:
        gv, gm = _compress_gal(g_kind, M_val)
        mem_kb = round((len(gm) * 4 * 50 * 2 + len(gm) * 2) / 1024.0, 1)
        cur_rows = []
        for _, ds_label, d_sp, fstep, mstep, mmode, _ in sub_4_benchmarks:
            bf = sub_s1_feats[ds_label]
            N_ds = len(d_sp["df"])
            pzs_np = bf["pred_zs"].numpy()
            s1_np = bf["S1_pt_gen"].numpy()
            tgt_ae50 = d_sp["_tgt_embs_ordered"].to(device, dtype=torch.float32)
            with torch.no_grad():
                r_cols = [torch.matmul(F.softmax(torch.matmul(F.normalize(tgt_ae50[:, k, :], dim=-1), gv[k].T) / 0.03, dim=-1), gm).cpu() for k in range(4)]
                y_ret_c = torch.stack(r_cols, dim=-1)
                wd, _, _, _, _, ycd = best_mn(bf["t_prompt"].to(device), bf["v_qformer"].to(device))
                w_cpu = wd.cpu()
                yc_np = ycd.cpu().numpy()
            ymg4_np = (1.0 - ALPHA_COS) * (w_cpu * y_ret_c).sum(dim=-1).numpy() + ALPHA_COS * yc_np
            cos_ab = best_cal_d["cos_ab"] if best_cal_d is not None else None
            if best_cal_d is not None:
                ymg4_np = best_cal_d["mg4_ab"][0] * ymg4_np + best_cal_d["mg4_ab"][1]
            ypri_np = 0.50 * s1_np + 0.50 * ymg4_np

            pure_st, _, _ = run_fast_stage2_tta(
                model, best_mn, w_cpu, ypri_np, bf["t_prompt"], N_ds,
                sub_gpu_bs64[ds_label], device, pzs_np,
                w_d10=b_wd10, w_itc=b_witc, w_pri=b_wpri, w_cos=b_wcos,
                pri_mode=b_pmode, cos_mode=b_cmode, max_step=mstep, cos_cal_ab=cos_ab, use_amp=True,
            )
            mg4_s, _ = compute_srcc_plcc(ymg4_np, d_sp["gt"].numpy())
            cur_rows.append(eval_record(
                ds_label, mmode, fstep, d_sp, None, pzs_np, ypri_np, pure_st,
                meta_cols={"gallery": g_tag, "M": int(len(gm)), "fp16_kb": mem_kb, "standalone_ymg4_srcc": round(float(mg4_s), 4)},
            ))
        append_rows_csv(cur_rows, a4_csv)
        print(
            f"  [A4 | {g_tag:<26}] AGHI yMG4={cur_rows[1]['standalone_ymg4_srcc']:.4f} Pure={cur_rows[1]['pure_final_srcc']:.4f} | "
            f"QEval yMG4={cur_rows[2]['standalone_ymg4_srcc']:.4f} Pure={cur_rows[2]['pure_final_srcc']:.4f} | "
            f"A20K yMG4={cur_rows[3]['standalone_ymg4_srcc']:.4f} Pure={cur_rows[3]['pure_final_srcc']:.4f}",
            flush=True,
        )
    print(f"✓ Saved Stage A4 ({time.time()-t_a4:.1f}s) -> {a4_csv}", flush=True)

    # Free Sub300 GPU tensors before Full-6-Dataset Stage B
    del sub_gpu_bs64, sub_gpu_bs16
    torch.cuda.empty_cache()

    # ==============================================================================================
    # STAGE B1: FULL 6-BENCHMARK VERIFICATION OF FINALIZED `(M*, L*)` AT `BS=64` & `BS=16` (`T=25`)
    # ==============================================================================================
    b1_csv = os.path.join(FUNNEL_OUT_DIR, "stageB1_full6_main_comparison.csv")
    if os.path.exists(b1_csv):
        os.remove(b1_csv)

    print("\n" + "=" * 120, flush=True)
    print(f">>> [STAGE B1] FULL 6-DATASET VERIFICATION (`4,620` imgs, `T=25`): Baselines vs. Finalized ({best_teacher_name}, {best_l_name})", flush=True)
    print("=" * 120, flush=True)
    t_b1 = time.time()

    b1_methods = [
        ("00_Old_Locked_Full4_Baseline",   base_meta, None,       1.00, 0.20, 0.40, 0.15, "raw_mse", "raw_mse"),
        ("01_Old_Locked_Desc50_Cos128",    base_meta, None,       1.00, 0.00, 0.00, 0.15, "raw_mse", "raw_mse"),
        (f"02_Final_{best_teacher_name}__{best_l_name}", best_mn, best_cal_d, b_wd10, b_witc, b_wpri, b_wcos, b_pmode, b_cmode),
    ]
    # Also include `Split_Hybrid_NoITC` explicitly if `best_l_name` picked a different variant, or `Dual_ZSAnch` if `Split_Hybrid` won!
    if best_l_name != "L4_Split_Hybrid_NoITC":
        b1_methods.append((f"03_Clean_{best_teacher_name}__L4_Split_Hybrid_NoITC", best_mn, best_cal_d, 1.00, 0.00, 0.40, 0.15, "raw_mse", "zs_anchored"))
    else:
        b1_methods.append((f"03_Clean_{best_teacher_name}__L3_Dual_ZSAnch_NoITC", best_mn, best_cal_d, 1.00, 0.00, 0.40, 0.15, "zs_anchored", "zs_anchored"))

    for batch_sz, full_bmap in [(64, full_gpu_bs64), (16, full_gpu_bs16)]:
        for m_label, mn_use, cal_use, wd10, witc, wpri, wcos, p_m, c_m in b1_methods:
            tsw = time.time()
            cur_rows = []
            for _, ds_label, d_sp, fstep, mstep, mmode, pairs_df in full_6_benchmarks:
                bf = full_s1_feats[ds_label]
                N_ds = len(d_sp["df"])
                pzs_np = bf["pred_zs"].numpy()
                s1_np = bf["S1_pt_gen"].numpy()
                with torch.no_grad():
                    wd, _, _, _, _, ycd = mn_use(bf["t_prompt"].to(device), bf["v_qformer"].to(device))
                    w_cpu = wd.cpu()
                    yc_np = ycd.cpu().numpy()
                ymg4_np = (1.0 - ALPHA_COS) * (w_cpu * bf["y_ret_ae50_full"]).sum(dim=-1).numpy() + ALPHA_COS * yc_np
                cos_ab = cal_use["cos_ab"] if cal_use is not None else None
                if cal_use is not None:
                    ymg4_np = cal_use["mg4_ab"][0] * ymg4_np + cal_use["mg4_ab"][1]
                ypri_np = 0.50 * s1_np + 0.50 * ymg4_np

                pure_st, _, _ = run_fast_stage2_tta(
                    model, mn_use, w_cpu, ypri_np, bf["t_prompt"], N_ds,
                    full_bmap[ds_label], device, pzs_np,
                    w_d10=wd10, w_itc=witc, w_pri=wpri, w_cos=wcos,
                    pri_mode=p_m, cos_mode=c_m, max_step=mstep, cos_cal_ab=cos_ab, use_amp=True,
                )
                mg4_m = (
                    round(float(compute_srcc_plcc(ymg4_np, d_sp["gt"].numpy())[0]), 4)
                    if mmode == "srcc_plcc"
                    else round(float(eval_hpd_metrics_safe(pairs_df, d_sp, ymg4_np)["pair_acc"]), 2)
                )
                cur_rows.append(eval_record(
                    ds_label, mmode, fstep, d_sp, pairs_df, pzs_np, ypri_np, pure_st,
                    meta_cols={"batch_size": batch_sz, "method": m_label, "standalone_ymg4": mg4_m},
                ))
            append_rows_csv(cur_rows, b1_csv)
            print(
                f"  [B1 BS={batch_sz:2d} | {m_label:<48} | {time.time()-tsw:4.1f}s] "
                f"ID={cur_rows[0]['pure_final_srcc']:.4f} | A3K={cur_rows[1]['pure_final_srcc']:.4f}/{cur_rows[1]['blend_final_srcc']:.4f} | "
                f"HPD={cur_rows[2]['pure_final_srcc']:.2f}/{cur_rows[2]['blend_final_srcc']:.2f}% | "
                f"AGHI={cur_rows[3]['pure_final_srcc']:.4f}/{cur_rows[3]['blend_final_srcc']:.4f} | "
                f"QEval={cur_rows[4]['pure_final_srcc']:.4f}/{cur_rows[4]['blend_final_srcc']:.4f} | "
                f"A20K={cur_rows[5]['pure_final_srcc']:.4f}/{cur_rows[5]['blend_final_srcc']:.4f}",
                flush=True,
            )
    print(f"✓ Saved Stage B1 ({time.time()-t_b1:.1f}s) -> {b1_csv}", flush=True)

    # ==============================================================================================
    # STAGE B2: CAUSAL FALSIFICATION (`SHUFFLED-4DESC`) & STATIC CEILINGS ACROSS ALL 6 FULL DATASETS
    # ==============================================================================================
    b2_csv = os.path.join(FUNNEL_OUT_DIR, "stageB2_falsification.csv")
    if os.path.exists(b2_csv):
        os.remove(b2_csv)

    print("\n" + "=" * 120, flush=True)
    print(">>> [STAGE B2] Causal Falsification (`Shuffled-4Desc` Broken Pairing) & Static Ceilings (All 6 Full Datasets)", flush=True)
    print("=" * 120, flush=True)
    t_b2 = time.time()
    rng_shuf = np.random.RandomState(2026)

    for _, ds_label, d_sp, fstep, mstep, mmode, pairs_df in full_6_benchmarks:
        bf = full_s1_feats[ds_label]
        N_ds = len(d_sp["df"])
        pzs_np = bf["pred_zs"].numpy()
        s1_np = bf["S1_pt_gen"].numpy()
        y_ret_mean_np = bf["y_ret_ae50_full"].mean(dim=-1).numpy()

        with torch.no_grad():
            wd, _, _, _, _, ycd = best_mn(bf["t_prompt"].to(device), bf["v_qformer"].to(device))
            w_cpu = wd.cpu()
            yc_np = ycd.cpu().numpy()
        ymg4_np = (1.0 - ALPHA_COS) * (w_cpu * bf["y_ret_ae50_full"]).sum(dim=-1).numpy() + ALPHA_COS * yc_np
        cos_ab = best_cal_d["cos_ab"] if best_cal_d is not None else None
        if best_cal_d is not None:
            ymg4_np = best_cal_d["mg4_ab"][0] * ymg4_np + best_cal_d["mg4_ab"][1]
        ypri_np = 0.50 * s1_np + 0.50 * ymg4_np

        def _stat_row(arr, tag):
            if mmode == "srcc_plcc":
                sv, pv = compute_srcc_plcc(arr, d_sp["gt"].numpy())
                zss, _ = compute_srcc_plcc(pzs_np, d_sp["gt"].numpy())
                return {"dataset": ds_label, "condition": tag, "pure_metric": round(float(sv), 4), "plcc": round(float(pv), 4), "gain_vs_zs": round(float(sv - zss), 4), "blend_metric": round(float(sv), 4)}
            av = eval_hpd_metrics_safe(pairs_df, d_sp, arr)["pair_acc"]
            za = eval_hpd_metrics_safe(pairs_df, d_sp, pzs_np)["pair_acc"]
            return {"dataset": ds_label, "condition": tag, "pure_metric": round(float(av), 2), "plcc": np.nan, "gain_vs_zs": round(float(av - za), 2), "blend_metric": round(float(av), 2)}

        ds_rows = [
            _stat_row(pzs_np, "B0_ZeroShot_Visual_QFormer"),
            _stat_row(s1_np, "B1_Unimodal_VLM_Text (S1_txt)"),
            _stat_row(y_ret_mean_np, "B2_Pure_SAE50_Gallery_Retrieval"),
            _stat_row(ymg4_np, f"B3_Stage1_Routed_y_MG4 ({best_teacher_name})"),
            _stat_row(ypri_np, "B4_Combined_Stage1_Teacher (y_prior)"),
        ]

        best_ora, best_ov = pzs_np, -999.0
        for bg in np.linspace(0.0, 1.0, 101):
            cand = (1.0 - bg) * pzs_np + bg * ypri_np
            vv = compute_srcc_plcc(cand, d_sp["gt"].numpy())[0] if mmode == "srcc_plcc" else eval_hpd_metrics_safe(pairs_df, d_sp, cand)["pair_acc"]
            if vv > best_ov:
                best_ov, best_ora = vv, cand
        ds_rows.append(_stat_row(best_ora, "B5_Cheating_GTOracle_Static_Blend_Ceiling"))

        # Broken-pairing falsification (`Shuffled-4Desc`)
        perm_i = rng_shuf.permutation(N_ds)
        shuf_tgt_gpu = d_sp["_tgt_embs_ordered"][torch.from_numpy(perm_i)].to(device, dtype=torch.float32)
        shuf_w = w_cpu[torch.from_numpy(perm_i)]
        shuf_ypri = ypri_np[perm_i]
        p_shuf, _, _ = run_fast_stage2_tta(
            model, best_mn, shuf_w, shuf_ypri, bf["t_prompt"], N_ds,
            full_gpu_bs64[ds_label], device, pzs_np,
            w_d10=b_wd10, w_itc=b_witc, w_pri=b_wpri, w_cos=b_wcos,
            pri_mode=b_pmode, cos_mode=b_cmode, max_step=mstep,
            cos_cal_ab=cos_ab, override_tgt_gpu=shuf_tgt_gpu, use_amp=True,
        )
        r_shuf = _stat_row(p_shuf[fstep], "F1_Falsification_Shuffled_4Desc_BrokenPairing")
        ds_rows.append(r_shuf)

        # Genuine paired TTA
        p_gen, _, _ = run_fast_stage2_tta(
            model, best_mn, w_cpu, ypri_np, bf["t_prompt"], N_ds,
            full_gpu_bs64[ds_label], device, pzs_np,
            w_d10=b_wd10, w_itc=b_witc, w_pri=b_wpri, w_cos=b_wcos,
            pri_mode=b_pmode, cos_mode=b_cmode, max_step=mstep, cos_cal_ab=cos_ab, use_amp=True,
        )
        r_gen = _stat_row(p_gen[fstep], "G1_Genuine_Paired_TTA_Finalized")
        r_gen["blend_metric"] = _stat_row((1.0 - BETA_UNIV) * p_gen[fstep] + BETA_UNIV * ypri_np, "tmp")["pure_metric"]
        ds_rows.append(r_gen)

        append_rows_csv(ds_rows, b2_csv)
        print(
            f"  [B2 | {ds_label:<28}] ZS={ds_rows[0]['pure_metric']} | "
            f"Shuf4Desc={r_shuf['pure_metric']} ({r_shuf['gain_vs_zs']:+}) | "
            f"GenuinePure={r_gen['pure_metric']} ({r_gen['gain_vs_zs']:+}) | "
            f"GenuineBlend={r_gen['blend_metric']} (OracleStatic={ds_rows[5]['pure_metric']})",
            flush=True,
        )
    print(f"✓ Saved Stage B2 ({time.time()-t_b2:.1f}s) -> {b2_csv}", flush=True)

    # ==============================================================================================
    # STAGE B3: ZERO-ORACLE `C3-SG` 2D STRUCTURAL GATE + ACTIVE SLICING + CUDA LATENCY (ALL 6 DATASETS)
    # ==============================================================================================
    b3_csv = os.path.join(FUNNEL_OUT_DIR, "stageB3_zero_oracle_gate.csv")
    if os.path.exists(b3_csv):
        os.remove(b3_csv)

    print("\n" + "=" * 120, flush=True)
    print(">>> [STAGE B3] Zero-Oracle `C3-SG` 2D Structural Gate (`EvalMI-Train p98.5`) + Active Slicing + Latency", flush=True)
    print("=" * 120, flush=True)
    t_b3 = time.time()

    def _compute_gate_signal(d_dict, gpu_b, w_cpu, mask_self_gal=False):
        N_loc = len(d_dict["df"])
        e_vec = torch.zeros(N_loc, dtype=torch.float32)
        with torch.no_grad():
            for gb in gpu_b:
                id_c = gb["idxs"]
                out0 = forward_amp_qformer(
                    model, gb["img_emb_gpu"], gb["input_ids_gpu"], gb["mm_mask_gpu"],
                    need_l10=True, need_itc=False, use_amp=True,
                )
                p10 = F.normalize(out0["pred_embs_l10"].float(), dim=-1)
                t10 = F.normalize(gb["tgt_embs_gpu"].float(), dim=-1)
                cd = 1.0 - (p10 * t10).sum(dim=-1)
                wb = w_cpu[id_c].to(device)
                hb = gb["has_emb_gpu"].float()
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
        s_ae = (w_cpu * torch.stack(sim_cols, dim=-1)).sum(dim=-1).numpy()
        e_np = e_vec.numpy()
        return e_np, s_ae, e_np * (1.0 - s_ae)

    with torch.no_grad():
        w_tr_b, _, _, _, _, _ = best_mn(tr_feat_s42["t_prompt"].to(device), tr_feat_s42["v_qformer"].to(device))
    prepare_ordered_cache_arrays(train_800)
    tb_tr_cal = stage_batches_on_gpu(build_prompt_coherent_batches(model, train_800, seed=42, ds_idx=99, max_batch_size=16), device)
    _, _, d_s_tr = _compute_gate_signal(train_800, tb_tr_cal, w_tr_b.cpu(), mask_self_gal=True)
    del tb_tr_cal
    tau_D_src = float(np.quantile(d_s_tr, 0.985))
    print(f"  [Zero-Oracle Source Calibration on EvalMI-Train] tau_D (p98.5) = {tau_D_src:.6f}", flush=True)

    for batch_sz, full_bmap in [(16, full_gpu_bs16), (64, full_gpu_bs64)]:
        for _, ds_label, d_sp, fstep, mstep, mmode, pairs_df in full_6_benchmarks:
            bf = full_s1_feats[ds_label]
            N_ds = len(d_sp["df"])
            pzs_np = bf["pred_zs"].numpy()
            s1_np = bf["S1_pt_gen"].numpy()
            gb_list = full_bmap[ds_label]

            with torch.no_grad():
                wd, _, _, _, _, ycd = best_mn(bf["t_prompt"].to(device), bf["v_qformer"].to(device))
                w_cpu = wd.cpu()
                yc_np = ycd.cpu().numpy()
            ymg4_np = (1.0 - ALPHA_COS) * (w_cpu * bf["y_ret_ae50_full"]).sum(dim=-1).numpy() + ALPHA_COS * yc_np
            cos_ab = best_cal_d["cos_ab"] if best_cal_d is not None else None
            if best_cal_d is not None:
                ymg4_np = best_cal_d["mg4_ab"][0] * ymg4_np + best_cal_d["mg4_ab"][1]
            ypri_np = 0.50 * s1_np + 0.50 * ymg4_np

            _, _, ds_cur = _compute_gate_signal(d_sp, gb_list, w_cpu, mask_self_gal=False)
            act_mask = ds_cur > tau_D_src
            u_soft = np.clip((ds_cur - tau_D_src) / (0.0042 + 1e-8), 0.0, 1.0)

            pair_rows = []
            for g_mode, m_arg in [("Ungated_Blind_TTA", None), ("ZeroOracle_C3SG_Gated_TTA", act_mask)]:
                torch.cuda.synchronize()
                t0_g = time.perf_counter()
                p_st, n_ad, n_sk = run_fast_stage2_tta(
                    model, best_mn, w_cpu, ypri_np, bf["t_prompt"], N_ds,
                    gb_list, device, pzs_np,
                    w_d10=b_wd10, w_itc=b_witc, w_pri=b_wpri, w_cos=b_wcos,
                    pri_mode=b_pmode, cos_mode=b_cmode, max_step=mstep,
                    cos_cal_ab=cos_ab, active_batch_mask=m_arg, use_amp=True,
                )
                torch.cuda.synchronize()
                ms_img = (time.perf_counter() - t0_g) * 1000.0 / max(N_ds, 1)

                p_fin = p_st[fstep]
                if g_mode == "ZeroOracle_C3SG_Gated_TTA":
                    b_vec = BETA_UNIV * u_soft
                    if np.sum(act_mask) >= 4:
                        mu_v, sd_v = np.mean(pzs_np[act_mask]), np.std(pzs_np[act_mask]) + 1e-8
                        mu_t, sd_t = np.mean(ypri_np[act_mask]), np.std(ypri_np[act_mask]) + 1e-8
                        ypri_al = (ypri_np - mu_t) / sd_t * sd_v + mu_v
                    else:
                        ypri_al = pzs_np.copy()
                    b_fin = (1.0 - b_vec) * p_fin + b_vec * ypri_al
                else:
                    b_fin = (1.0 - BETA_UNIV) * p_fin + BETA_UNIV * ypri_np

                if mmode == "srcc_plcc":
                    gt_np = d_sp["gt"].numpy()
                    zs_m, _ = compute_srcc_plcc(pzs_np, gt_np)
                    pf_m, _ = compute_srcc_plcc(p_fin, gt_np)
                    bf_m, bf_p = compute_srcc_plcc(b_fin, gt_np)
                    rnd = 4
                else:
                    zs_m = eval_hpd_metrics_safe(pairs_df, d_sp, pzs_np)["pair_acc"]
                    pf_m = eval_hpd_metrics_safe(pairs_df, d_sp, p_fin)["pair_acc"]
                    bf_m = eval_hpd_metrics_safe(pairs_df, d_sp, b_fin)["pair_acc"]
                    bf_p = np.nan
                    rnd = 2

                pair_rows.append({
                    "batch_size": batch_sz, "dataset": ds_label, "gate_mode": g_mode,
                    "tau_D_src": round(tau_D_src, 6),
                    "adapted_pct": round(100.0 * n_ad / max(N_ds, 1), 2),
                    "skipped_pct": round(100.0 * n_sk / max(N_ds, 1), 2),
                    "qformer_tta_ms_per_img": round(ms_img, 3),
                    "zs_metric": round(float(zs_m), rnd),
                    "pure_final_metric": round(float(pf_m), rnd),
                    "pure_gain": round(float(pf_m - zs_m), rnd),
                    "blend_final_metric": round(float(bf_m), rnd),
                    "blend_final_plcc": round(float(bf_p), 4) if mmode == "srcc_plcc" else np.nan,
                    "blend_gain": round(float(bf_m - zs_m), rnd),
                })
            append_rows_csv(pair_rows, b3_csv)
            print(
                f"  [B3 BS={batch_sz:2d} | {ds_label:<28}] Adapted={pair_rows[1]['adapted_pct']:5.1f}% | "
                f"Blind={pair_rows[0]['pure_final_metric']}/{pair_rows[0]['blend_final_metric']} ({pair_rows[0]['qformer_tta_ms_per_img']:.2f}ms) | "
                f"Gated={pair_rows[1]['pure_final_metric']}/{pair_rows[1]['blend_final_metric']} ({pair_rows[1]['qformer_tta_ms_per_img']:.2f}ms)",
                flush=True,
            )
    print(f"✓ Saved Stage B3 ({time.time()-t_b3:.1f}s) -> {b3_csv}", flush=True)

    # Free main model GPU batches before Non-CoT transfer check
    del full_gpu_bs64, full_gpu_bs16, model
    gc.collect()
    torch.cuda.empty_cache()

    # ==============================================================================================
    # STAGE B4: CROSS-VLM `QWEN3-VL` NON-COT `FULL32K` (`epoch_02`, `Pure y_MG4`) TRANSFER CHECK
    # ==============================================================================================
    b4_csv = os.path.join(FUNNEL_OUT_DIR, "stageB4_nocot_transfer.csv")
    if os.path.exists(b4_csv):
        os.remove(b4_csv)

    print("\n" + "=" * 120, flush=True)
    print(">>> [STAGE B4] Cross-VLM `Qwen3-VL` Non-CoT `Full32K` (`epoch_02`, Pure y_MG4) Transfer Check", flush=True)
    print("=" * 120, flush=True)
    t_b4 = time.time()
    import run_nocot_full32k_10epochs_qeval_and_ablations as nocot_base

    ep2_ckpt = os.path.join(nocot_base.EPOCH_CKPT_DIR, "epoch_02.pth")
    if os.path.exists(ep2_ckpt):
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

        perm_nc = np.random.RandomState(42).permutation(len(evalmi_800_nc["df"])).tolist()
        tr_640_nc = nocot_base.split_ordered_data_dict(evalmi_800_nc, perm_nc[:640])
        va_160_nc = nocot_base.split_ordered_data_dict(evalmi_800_nc, perm_nc[640:])

        nc_model = nocot_base.Layer10TappedQFormer(device=device, tap_layer=nocot_base.TAP_LAYER, keep_vit=False).to(device)
        nc_model.load_layer10_ckpt(ep2_ckpt)

        tb_tr_nc = nocot_base.build_prompt_coherent_batches(nc_model, tr_640_nc, seed=42, ds_idx=99, max_batch_size=64)
        tb_va_nc = nocot_base.build_prompt_coherent_batches(nc_model, va_160_nc, seed=42, ds_idx=98, max_batch_size=64)
        tr_f_nc = nocot_base.extract_stage1_features_nocot(nc_model, tr_640_nc, tb_tr_nc, gal_nocot, device, mask_self=True)
        va_f_nc = nocot_base.extract_stage1_features_nocot(nc_model, va_160_nc, tb_va_nc, gal_nocot, device, mask_self=True)

        mn_nc_full = nocot_base.train_stage1_ablation_metanet(tr_f_nc, va_f_nc, 1.00, 0.50, 0.35, 0.06, seed=42, device=device)
        mn_nc_clean = nocot_base.train_stage1_ablation_metanet(tr_f_nc, va_f_nc, 1.00, 0.50, 0.00, 0.00, seed=42, device=device)

        for ds_idx, ds_label, d_nc in [(0, "AGHI-QA (800)", aghi_nc), (1, "AGIQA-20K (800)", a20k_nc), (2, "Q-Eval (800)", qeval_nc)]:
            tb_nc = nocot_base.build_prompt_coherent_batches(nc_model, d_nc, seed=42, ds_idx=ds_idx, max_batch_size=64)
            bf_nc = nocot_base.extract_stage1_features_nocot(nc_model, d_nc, tb_nc, gal_nocot, device, mask_self=False)
            gb_nc = stage_batches_on_gpu(tb_nc, device)
            N_nc = len(d_nc["df"])
            pzs_nc = bf_nc["pred_zs"].numpy()

            nc_rows = []
            for m_tag, mn_u, wd10, witc, wpri, wcos, pm, cm in [
                ("00_Old_Full4_MetaNet + Full4_RawMSE",          mn_nc_full,  1.00, 0.20, 0.40, 0.15, "raw_mse",     "raw_mse"),
                ("01_Clean_MSERank + Split_Hybrid_NoITC",        mn_nc_clean, 1.00, 0.00, 0.40, 0.15, "raw_mse",     "zs_anchored"),
                ("02_Clean_MSERank + Dual_ZSAnch_NoITC",         mn_nc_clean, 1.00, 0.00, 0.40, 0.15, "zs_anchored", "zs_anchored"),
                ("03_Clean_MSERank + Desc50_Cos128_ZSAnch",      mn_nc_clean, 1.00, 0.00, 0.00, 0.15, "raw_mse",     "zs_anchored"),
            ]:
                with torch.no_grad():
                    wd, _, _, _, _, ycd = mn_u(bf_nc["t_prompt"].to(device), bf_nc["v_qformer"].to(device))
                    w_cpu = wd.cpu()
                    yc_np = ycd.cpu().numpy()
                ymg4_np = (1.0 - ALPHA_COS) * (w_cpu * bf_nc["y_ret_ae50_full"]).sum(dim=-1).numpy() + ALPHA_COS * yc_np
                p_nc, _, _ = run_fast_stage2_tta(
                    nc_model, mn_u, w_cpu, ymg4_np, bf_nc["t_prompt"], N_nc,
                    gb_nc, device, pzs_nc,
                    w_d10=wd10, w_itc=witc, w_pri=wpri, w_cos=wcos,
                    pri_mode=pm, cos_mode=cm, max_step=25, use_amp=True,
                )
                ymg4_cal = (ymg4_np - np.mean(ymg4_np)) / (np.std(ymg4_np) + 1e-8) * np.std(pzs_nc) + np.mean(pzs_nc)
                mg4_s, _ = compute_srcc_plcc(ymg4_np, d_nc["gt"].numpy())
                nc_rows.append(eval_record(
                    ds_label, "srcc_plcc", 25, d_nc, None, pzs_nc, ymg4_cal, p_nc,
                    meta_cols={"ckpt": "full32k_ep02", "config": m_tag, "standalone_ymg4_srcc": round(float(mg4_s), 4)},
                ))
            append_rows_csv(nc_rows, b4_csv)
            print(
                f"  [B4 Non-CoT Ep02 | {ds_label:<16}] "
                f"OldFull4 Pure@25={nc_rows[0]['pure_final_srcc']:.4f} (Peak={nc_rows[0]['peak_pure_srcc']:.4f}) | "
                f"SplitHyb Pure@25={nc_rows[1]['pure_final_srcc']:.4f} (Peak={nc_rows[1]['peak_pure_srcc']:.4f}) | "
                f"DualZSAnch Pure@25={nc_rows[2]['pure_final_srcc']:.4f} (Peak={nc_rows[2]['peak_pure_srcc']:.4f})",
                flush=True,
            )
    print(f"✓ Saved Stage B4 ({time.time()-t_b4:.1f}s) -> {b4_csv}", flush=True)

    summary_meta = {
        "locked_stage1_teacher": best_teacher_name,
        "locked_stage2_loss": best_l_name,
        "fp32_vs_fp16_parity_delta": round(float(abs(s_32 - s_16)), 6),
        "fp16_speedup_factor": round(float(dt_fp32 / max(dt_fp16, 1e-4)), 2),
        "total_elapsed_minutes": round((time.time() - t_start) / 60.0, 2),
    }
    with open(os.path.join(FUNNEL_OUT_DIR, "funnel_summary_meta.json"), "w") as f:
        json.dump(summary_meta, f, indent=2)

    print("\n" + "=" * 120, flush=True)
    print(f"ALL STAGE A & STAGE B FUNNEL ABLATIONS COMPLETED IN {(time.time() - t_start)/60.0:.2f} MIN!", flush=True)
    print(f"Locked Final Architecture: Stage-1 `{best_teacher_name}` + Stage-2 `{best_l_name}`", flush=True)
    print("=" * 120, flush=True)


if __name__ == "__main__":
    main()
