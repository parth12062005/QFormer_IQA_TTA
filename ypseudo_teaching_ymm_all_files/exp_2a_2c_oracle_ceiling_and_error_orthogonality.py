#!/home/ovais/miniconda/envs/qwen_vl/bin/python
"""
Agent 2 — Fast-Tracked Experiments 2A & 2C:
  - Core splits with live Stage-2 TTA:
      1) `AGHI-QA (800)` [PromptCoherent]
      2) `AGIQA-20K (1320)` [PromptCoherent]
      3) `Q-Eval (800)` [PromptCoherent]
      4) `HPDv2 (800)` [PromptCoherent & SequentialCached — SRCC/PLCC + PairAcc %]
  - Plus `Q-Eval-Full (8566)` Zero-TTA exact Stage-1 Static Oracle Ceiling & Exp 2C Error Orthogonality (<3s)
    paired with the exact Seed-42 PromptCoherent TTA results from `full_test_stage2_tta_5seeds_raw.csv`.
  - Saves CSVs incrementally after EVERY dataset inside:
      `/home/ovais/QFormer_IQA_TTA/scratch/ypseudo_paradox_agents/agent_2/`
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
from scipy.stats import spearmanr, pearsonr, rankdata
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(4)

sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/scratch")
from train_qformer_best_of_all_v2 import (
    compute_srcc_plcc,
    EMBEDDINGS_PT,
    CROSS_EMBEDDINGS_PT,
    OUT_DIR,
)
from train_eval_4aspect_metagate import compute_weighted_aux_cosine_loss
from train_eval_metanet_full3k_ae50_softmax import (
    GALLERY_CACHE_PT,
    EVALMI_METAGATE_BUNDLE_PT,
    HPD_FEATURES_CACHE_PT,
    set_seed,
)
from eval_balanced_800_all_datasets import (
    QEVAL_FULL_CACHE_PT,
    TARGET_N,
    subsample_cached_data_dict,
    prepare_hpd_800_split,
)
from eval_hpd_benchmark import HPD_CSV
from ablation_clean_384d_unshared_metanet import CleanMetaNet
from run_full_test_5seed_prompt_coherent_tta import (
    LightweightL10OnlyMeanPoolQFormer,
    prepare_ordered_cache_arrays,
    build_prompt_coherent_batches,
    extract_stage1_features_pureret_full,
    eval_hpd_metrics_safe,
)

AGENT2_DIR = "/home/ovais/QFormer_IQA_TTA/scratch/ypseudo_paradox_agents/agent_2"
os.makedirs(AGENT2_DIR, exist_ok=True)

SEED = 42
ALPHA_COS = 0.08
EVAL_STEPS = (0, 1, 5, 10, 15, 20, 25)


def build_sequential_batches_from_orig(model, d_dict, orig_batch_idxs):
    prepare_ordered_cache_arrays(d_dict)
    img_emb_ordered = d_dict["_img_emb_ordered"]
    tgt_embs_ordered = d_dict["_tgt_embs_ordered"]
    has_emb_ordered = d_dict["_has_emb_ordered"]
    prompts_ordered = d_dict["_prompts_ordered"]

    tok_batches = []
    for idxs_list in orig_batch_idxs:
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


def attach_text_feat_fixed(d_dict, tok_batches, tfeat_qdesc_cpu):
    for b in tok_batches:
        b["text_feat_fixed"] = tfeat_qdesc_cpu[b["idxs"]]


def run_stage2_tta_configurable(
    model,
    meta_net,
    stage1_out,
    w_cpu,
    y_inloop_np,
    N,
    tok_batches,
    device,
    weights=(1.0, 0.20, 0.40, 0.15),
    max_step=25,
    lr=1e-3,
):
    w_d10, w_itc, w_pri, w_cos = weights
    eval_steps_sub = tuple(s for s in (1, 5, 10, 15, 20, 25) if s <= max_step)

    for p in meta_net.parameters():
        p.requires_grad_(False)
    meta_net.eval()

    for p in model.parameters():
        p.requires_grad_(False)
    model.model.query_tokens.requires_grad_(True)
    model.eval()

    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 24576
    tta_params = [model.model.query_tokens]
    q_snap = model.model.query_tokens.detach().clone()

    t_prompt_all = stage1_out["t_prompt"]
    y_inloop_t = torch.from_numpy(np.asarray(y_inloop_np, dtype=np.float32)).float()

    pure_by_step = {s: torch.zeros(N, dtype=torch.float32) for s in eval_steps_sub}
    need_l10 = (w_d10 != 0.0)
    need_itc = (w_itc != 0.0)

    for b in tok_batches:
        idxs_cpu = b["idxs"]
        img_emb = b["img_emb"].to(device, dtype=torch.float32, non_blocking=True)
        input_ids = b["input_ids"].to(device, non_blocking=True)
        mm_mask = b["mm_mask"].to(device, non_blocking=True)
        tgt_embs = b["tgt_embs"].to(device, non_blocking=True) if need_l10 else None
        has_emb = b["has_emb"].to(device, non_blocking=True) if need_l10 else None
        text_feat_fixed = b["text_feat_fixed"].to(device, non_blocking=True) if need_itc else None

        w_b = w_cpu[idxs_cpu].to(device, non_blocking=True) if need_l10 else None
        y_inloop = y_inloop_t[idxs_cpu].to(device, non_blocking=True)
        tp_b = t_prompt_all[idxs_cpu].to(device, non_blocking=True) if (w_cos != 0.0) else None

        optimizer = torch.optim.AdamW(tta_params, lr=lr)
        for s in range(1, max_step + 1):
            optimizer.zero_grad()
            out = model.forward_cached_batch(
                img_emb, input_ids, mm_mask, need_l10=need_l10, need_itc=need_itc
            )
            pred_mm = out["pred_mm"]

            if (s - 1) in eval_steps_sub:
                pure_by_step[s - 1][idxs_cpu] = pred_mm.detach().cpu()

            loss = 0.0
            if w_d10 != 0.0:
                loss = loss + w_d10 * compute_weighted_aux_cosine_loss(out["pred_embs_l10"], tgt_embs, has_emb, w_b)
            if w_itc != 0.0:
                mm_norm = F.normalize(out["mm_proj"], dim=-1)
                loss = loss + w_itc * (1.0 - (mm_norm * text_feat_fixed).sum(dim=-1)).mean()
            if w_pri != 0.0:
                loss = loss + w_pri * F.mse_loss(pred_mm, y_inloop.detach())
            if w_cos != 0.0:
                v_qf_live = F.normalize(out["mm_mean"], dim=-1)
                _, _, _, _, _, y_cos_live = meta_net(tp_b, v_qf_live)
                loss = loss + w_cos * F.mse_loss(y_cos_live, y_inloop.detach())

            loss.backward()
            optimizer.step()

        with torch.no_grad():
            out_end = model.forward_cached_batch(
                img_emb, input_ids, mm_mask, need_l10=False, need_itc=False
            )
            pure_by_step[max_step][idxs_cpu] = out_end["pred_mm"].cpu()
            model.model.query_tokens.copy_(q_snap)

        assert torch.equal(model.model.query_tokens, q_snap), "Episodic reset failed!"

    pure_np_by_step = {0: stage1_out["pred_zs"].numpy().copy()}
    for s in eval_steps_sub:
        pure_np_by_step[s] = pure_by_step[s].numpy()
    return pure_np_by_step


def zscore_np(x):
    x = np.asarray(x, dtype=np.float64)
    return (x - x.mean()) / (x.std() + 1e-12)


def norm_rank_np(x):
    x = np.asarray(x, dtype=np.float64)
    if len(x) <= 1:
        return np.zeros_like(x)
    return (rankdata(x, method="average") - 1.0) / (len(x) - 1.0)


def compute_static_oracle_grid(x_mm, y_ps, gt, df_pairs=None, d_hpd=None):
    alphas = np.round(np.linspace(0.0, 1.0, 101), 2)
    zx = zscore_np(x_mm)
    zy = zscore_np(y_ps)
    rx = norm_rank_np(x_mm)
    ry = norm_rank_np(y_ps)

    grid_rows = []
    for a in alphas:
        s_raw = (1.0 - a) * x_mm + a * y_ps
        s_z = (1.0 - a) * zx + a * zy
        s_rk = (1.0 - a) * rx + a * ry

        sr_raw, pl_raw = compute_srcc_plcc(s_raw, gt)
        sr_z, pl_z = compute_srcc_plcc(s_z, gt)
        sr_rk, pl_rk = compute_srcc_plcc(s_rk, gt)

        row = {
            "alpha": float(a),
            "raw_srcc": float(sr_raw),
            "raw_plcc": float(pl_raw),
            "zscore_srcc": float(sr_z),
            "zscore_plcc": float(pl_z),
            "rank_srcc": float(sr_rk),
            "rank_plcc": float(pl_rk),
        }
        if df_pairs is not None and d_hpd is not None:
            row["raw_pair_acc"] = eval_hpd_metrics_safe(df_pairs, d_hpd, s_raw)["pair_acc"]
            row["zscore_pair_acc"] = eval_hpd_metrics_safe(df_pairs, d_hpd, s_z)["pair_acc"]
            row["rank_pair_acc"] = eval_hpd_metrics_safe(df_pairs, d_hpd, s_rk)["pair_acc"]
        grid_rows.append(row)

    df_g = pd.DataFrame(grid_rows)

    def best_of(col_metric, col_plcc=None):
        idx = int(df_g[col_metric].idxmax())
        res = {
            "best_val": float(df_g.loc[idx, col_metric]),
            "best_alpha": float(df_g.loc[idx, "alpha"]),
        }
        if col_plcc is not None:
            res["at_best_plcc"] = float(df_g.loc[idx, col_plcc])
        return res

    summary = {
        "raw": best_of("raw_srcc", "raw_plcc"),
        "zscore": best_of("zscore_srcc", "zscore_plcc"),
        "rank": best_of("rank_srcc", "rank_plcc"),
    }
    summary["grand_oracle_srcc"] = max(
        summary["raw"]["best_val"],
        summary["zscore"]["best_val"],
        summary["rank"]["best_val"],
    )
    summary["grand_oracle_plcc"] = max(
        float(df_g["raw_plcc"].max()),
        float(df_g["zscore_plcc"].max()),
        float(df_g["rank_plcc"].max()),
    )
    if df_pairs is not None and d_hpd is not None:
        summary["raw_pair"] = best_of("raw_pair_acc")
        summary["zscore_pair"] = best_of("zscore_pair_acc")
        summary["rank_pair"] = best_of("rank_pair_acc")
        summary["grand_oracle_pair_acc"] = max(
            summary["raw_pair"]["best_val"],
            summary["zscore_pair"]["best_val"],
            summary["rank_pair"]["best_val"],
        )
    return df_g, summary


def compute_error_orthogonality_and_pairwise_stats(
    ds_name,
    x_mm,
    y_ps,
    gt,
    pure_prior_s20,
    pure_full_s20,
    tok_batches,
    df_pairs=None,
    d_hpd=None,
    device=None,
):
    N = len(gt)
    zx, zy, zg = zscore_np(x_mm), zscore_np(y_ps), zscore_np(gt)
    rx, ry, rg = norm_rank_np(x_mm), norm_rank_np(y_ps), norm_rank_np(gt)

    e_mm_raw = x_mm - gt
    e_ps_raw = y_ps - gt
    e_mm_z = zx - zg
    e_ps_z = zy - zg
    e_mm_rk = rx - rg
    e_ps_rk = ry - rg

    rho_x_plcc = float(pearsonr(zx, zg)[0])
    rho_y_plcc = float(pearsonr(zy, zg)[0])
    r_xy_pearson = float(pearsonr(zx, zy)[0])
    e_mm_ols = zx - rho_x_plcc * zg
    e_ps_ols = zy - rho_y_plcc * zg

    rho_x_srcc = float(pearsonr(rx, rg)[0])
    rho_y_srcc = float(pearsonr(ry, rg)[0])
    r_xy_spearman = float(pearsonr(rx, ry)[0])
    e_mm_rk_orth = zscore_np(rx) - rho_x_srcc * zscore_np(rg)
    e_ps_rk_orth = zscore_np(ry) - rho_y_srcc * zscore_np(rg)

    part_corr_z = (rho_y_plcc - r_xy_pearson * rho_x_plcc) / (
        np.sqrt(max(1e-12, (1.0 - r_xy_pearson**2) * (1.0 - rho_x_plcc**2)))
    )
    part_corr_rk = (rho_y_srcc - r_xy_spearman * rho_x_srcc) / (
        np.sqrt(max(1e-12, (1.0 - r_xy_spearman**2) * (1.0 - rho_x_srcc**2)))
    )

    theo_plcc_ceil = float(
        np.sqrt(
            (rho_x_plcc**2 + rho_y_plcc**2 - 2.0 * r_xy_pearson * rho_x_plcc * rho_y_plcc)
            / max(1e-12, 1.0 - r_xy_pearson**2)
        )
    )
    num_w_z = rho_y_plcc - r_xy_pearson * rho_x_plcc
    den_w_z = (rho_x_plcc - r_xy_pearson * rho_y_plcc) + num_w_z
    theo_alpha_z = float(num_w_z / den_w_z) if abs(den_w_z) > 1e-12 else 0.0
    std_ratio = float(np.std(y_ps) / (np.std(x_mm) + 1e-12))
    theo_alpha_raw = float(theo_alpha_z / (theo_alpha_z + (1.0 - theo_alpha_z) * std_ratio)) if theo_alpha_z > 0 else 0.0

    batch_means_x, batch_means_y, batch_means_g = [], [], []
    within_dx, within_dy, within_dg = np.zeros(N), np.zeros(N), np.zeros(N)
    batch_weights = []
    for b in tok_batches:
        idx = b["idxs"].numpy()
        if len(idx) == 0:
            continue
        mx, my, mg = zx[idx].mean(), zy[idx].mean(), zg[idx].mean()
        batch_means_x.append(mx)
        batch_means_y.append(my)
        batch_means_g.append(mg)
        batch_weights.append(len(idx))
        within_dx[idx] = zx[idx] - mx
        within_dy[idx] = zy[idx] - my
        within_dg[idx] = zg[idx] - mg

    bm_x, bm_y, bm_g = np.array(batch_means_x), np.array(batch_means_y), np.array(batch_means_g)
    between_mm_corr = float(pearsonr(bm_x, bm_g)[0]) if len(bm_x) > 2 else np.nan
    between_ps_corr = float(pearsonr(bm_y, bm_g)[0]) if len(bm_y) > 2 else np.nan
    between_err_corr = float(pearsonr(bm_x - bm_g, bm_y - bm_g)[0]) if len(bm_x) > 2 else np.nan
    within_mm_corr = float(pearsonr(within_dx, within_dg)[0])
    within_ps_corr = float(pearsonr(within_dy, within_dg)[0])
    within_err_corr = float(pearsonr(within_dx - within_dg, within_dy - within_dg)[0])

    var_between_gt = float(np.average((bm_g - zg.mean()) ** 2, weights=batch_weights))
    var_between_mm_err = float(np.average(((bm_x - bm_g) - (zx - zg).mean()) ** 2, weights=batch_weights)) / float(np.var(zx - zg) + 1e-12)

    delta_target_raw = y_ps - x_mm
    oracle_corr_vec = zg - zx
    teacher_noise_vec = zy - zg

    corr_dtgt_signal = float(pearsonr(delta_target_raw, oracle_corr_vec)[0])
    corr_dtgt_noise = float(pearsonr(delta_target_raw, teacher_noise_vec)[0])

    has_tta_vecs = (pure_prior_s20 is not None) and (pure_full_s20 is not None)
    if has_tta_vecs:
        delta_tta_prior = pure_prior_s20 - x_mm
        delta_tta_full = pure_full_s20 - x_mm
        corr_dprior_signal = float(pearsonr(delta_tta_prior, oracle_corr_vec)[0])
        corr_dprior_noise = float(pearsonr(delta_tta_prior, teacher_noise_vec)[0])
        corr_dfull_signal = float(pearsonr(delta_tta_full, oracle_corr_vec)[0])
        corr_dfull_noise = float(pearsonr(delta_tta_full, teacher_noise_vec)[0])
    else:
        corr_dprior_signal = corr_dprior_noise = corr_dfull_signal = corr_dfull_noise = np.nan

    dev_pair = device if (device is not None and torch.cuda.is_available()) else torch.device("cpu")
    tx = torch.from_numpy(x_mm).to(dev_pair, dtype=torch.float32)
    ty = torch.from_numpy(y_ps).to(dev_pair, dtype=torch.float32)
    tg = torch.from_numpy(gt).to(dev_pair, dtype=torch.float32)
    tzx = torch.from_numpy(zx).to(dev_pair, dtype=torch.float32)
    tzy = torch.from_numpy(zy).to(dev_pair, dtype=torch.float32)
    tzg = torch.from_numpy(zg).to(dev_pair, dtype=torch.float32)
    tp_pri = torch.from_numpy(pure_prior_s20 if has_tta_vecs else x_mm).to(dev_pair, dtype=torch.float32)
    tp_ful = torch.from_numpy(pure_full_s20 if has_tta_vecs else x_mm).to(dev_pair, dtype=torch.float32)

    chunk = 1024
    total_valid = 0
    cnt_both_right = 0
    cnt_mm_wrong_ps_right = 0
    cnt_mm_right_ps_wrong = 0
    cnt_both_wrong = 0

    cell_cnt = np.zeros(4, dtype=np.int64)
    cell_sum_abs_dy_raw = np.zeros(4, dtype=np.float64)
    cell_sum_abs_dy_z = np.zeros(4, dtype=np.float64)
    cell_sum_abs_dx_raw = np.zeros(4, dtype=np.float64)
    cell_sum_abs_dx_z = np.zeros(4, dtype=np.float64)
    cell_sum_dg_z = np.zeros(4, dtype=np.float64)

    cnt_mm_wrong_rescued_by_prior_pure = 0
    cnt_mm_right_broken_by_prior_pure = 0
    cnt_mm_wrong_rescued_by_full_pure = 0
    cnt_mm_right_broken_by_full_pure = 0

    if N <= 1500:
        ii, jj = torch.triu_indices(N, N, offset=1, device=dev_pair)
        dg_s = tzg[ii] - tzg[jj]
        valid_m = dg_s.abs() > 1e-9
        dg_abs_sample = dg_s[valid_m].abs()
        sgn = torch.sign(dg_s[valid_m])
        dx_oriented = sgn * (tzx[ii[valid_m]] - tzx[jj[valid_m]])
        mm_wrong_margins = (-dx_oriented[dx_oriented <= 0.0])
    else:
        rng_p = np.random.RandomState(42)
        i_s = torch.from_numpy(rng_p.randint(0, N, size=600000)).to(dev_pair)
        j_s = torch.from_numpy(rng_p.randint(0, N, size=600000)).to(dev_pair)
        neq = i_s != j_s
        i_s, j_s = i_s[neq], j_s[neq]
        dg_s = tzg[i_s] - tzg[j_s]
        valid_m = dg_s.abs() > 1e-9
        dg_abs_sample = dg_s[valid_m].abs()
        sgn = torch.sign(dg_s[valid_m])
        dx_oriented = sgn * (tzx[i_s[valid_m]] - tzx[j_s[valid_m]])
        mm_wrong_margins = (-dx_oriented[dx_oriented <= 0.0])

    q25_g, q50_g, q75_g = [float(x) for x in torch.quantile(dg_abs_sample, torch.tensor([0.25, 0.50, 0.75], device=dev_pair)).cpu().numpy()]
    p75_mm_inv, p90_mm_inv = [float(x) for x in torch.quantile(mm_wrong_margins, torch.tensor([0.75, 0.90], device=dev_pair)).cpu().numpy()]

    strata_names = [
        "GT_Gap_Q1_SmallTie",
        "GT_Gap_Q2_ModLow",
        "GT_Gap_Q3_ModHigh",
        "GT_Gap_Q4_LargeDiff",
        "MM_Inv_Mild_Bottom75pct",
        "MM_Inv_Severe_Top25pct",
        "MM_Inv_Catastrophic_Top10pct",
    ]
    st_cnt = {k: 0 for k in strata_names}
    st_mm_right = {k: 0 for k in strata_names}
    st_ps_right = {k: 0 for k in strata_names}
    st_ps_signed_z = {k: 0.0 for k in strata_names}
    st_ps_abs_raw = {k: 0.0 for k in strata_names}
    st_prior_pure_right = {k: 0 for k in strata_names}
    st_full_pure_right = {k: 0 for k in strata_names}

    for i0 in range(0, N, chunk):
        i1 = min(N, i0 + chunk)
        for j0 in range(i0, N, chunk):
            j1 = min(N, j0 + chunk)
            dg_blk = tg[i0:i1, None] - tg[None, j0:j1]
            if i0 == j0:
                tri_mask = torch.triu(torch.ones((i1 - i0, j1 - j0), dtype=torch.bool, device=dev_pair), diagonal=1)
                valid = tri_mask & (dg_blk.abs() > 1e-9)
            else:
                valid = dg_blk.abs() > 1e-9

            if not valid.any():
                continue

            sgn = torch.sign(dg_blk[valid])
            dx_raw = sgn * (tx[i0:i1, None] - tx[None, j0:j1])[valid]
            dy_raw = sgn * (ty[i0:i1, None] - ty[None, j0:j1])[valid]
            dx_z = sgn * (tzx[i0:i1, None] - tzx[None, j0:j1])[valid]
            dy_z = sgn * (tzy[i0:i1, None] - tzy[None, j0:j1])[valid]
            dg_z = (tzg[i0:i1, None] - tzg[None, j0:j1])[valid].abs()
            dpri = sgn * (tp_pri[i0:i1, None] - tp_pri[None, j0:j1])[valid]
            dful = sgn * (tp_ful[i0:i1, None] - tp_ful[None, j0:j1])[valid]

            mm_r = dx_raw > 0.0
            ps_r = dy_raw > 0.0
            pri_r = dpri > 0.0
            ful_r = dful > 0.0

            c0 = mm_r & ps_r
            c1 = (~mm_r) & ps_r
            c2 = mm_r & (~ps_r)
            c3 = (~mm_r) & (~ps_r)

            n_v = int(valid.sum().item())
            total_valid += n_v
            cnt_both_right += int(c0.sum().item())
            cnt_mm_wrong_ps_right += int(c1.sum().item())
            cnt_mm_right_ps_wrong += int(c2.sum().item())
            cnt_both_wrong += int(c3.sum().item())

            for ci, cmask in enumerate((c0, c1, c2, c3)):
                cnt_c = int(cmask.sum().item())
                if cnt_c > 0:
                    cell_cnt[ci] += cnt_c
                    cell_sum_abs_dy_raw[ci] += float(dy_raw[cmask].abs().sum().item())
                    cell_sum_abs_dy_z[ci] += float(dy_z[cmask].abs().sum().item())
                    cell_sum_abs_dx_raw[ci] += float(dx_raw[cmask].abs().sum().item())
                    cell_sum_abs_dx_z[ci] += float(dx_z[cmask].abs().sum().item())
                    cell_sum_dg_z[ci] += float(dg_z[cmask].sum().item())

            cnt_mm_wrong_rescued_by_prior_pure += int(((~mm_r) & pri_r).sum().item())
            cnt_mm_right_broken_by_prior_pure += int((mm_r & (~pri_r)).sum().item())
            cnt_mm_wrong_rescued_by_full_pure += int(((~mm_r) & ful_r).sum().item())
            cnt_mm_right_broken_by_full_pure += int((mm_r & (~ful_r)).sum().item())

            m_q1 = dg_z <= q25_g
            m_q2 = (dg_z > q25_g) & (dg_z <= q50_g)
            m_q3 = (dg_z > q50_g) & (dg_z <= q75_g)
            m_q4 = dg_z > q75_g
            mm_inv_mag = -dx_z
            m_inv_mild = (~mm_r) & (mm_inv_mag <= p75_mm_inv)
            m_inv_sev = (~mm_r) & (mm_inv_mag > p75_mm_inv)
            m_inv_cat = (~mm_r) & (mm_inv_mag > p90_mm_inv)

            for sname, smask in [
                ("GT_Gap_Q1_SmallTie", m_q1),
                ("GT_Gap_Q2_ModLow", m_q2),
                ("GT_Gap_Q3_ModHigh", m_q3),
                ("GT_Gap_Q4_LargeDiff", m_q4),
                ("MM_Inv_Mild_Bottom75pct", m_inv_mild),
                ("MM_Inv_Severe_Top25pct", m_inv_sev),
                ("MM_Inv_Catastrophic_Top10pct", m_inv_cat),
            ]:
                sc = int(smask.sum().item())
                if sc > 0:
                    st_cnt[sname] += sc
                    st_mm_right[sname] += int(mm_r[smask].sum().item())
                    st_ps_right[sname] += int(ps_r[smask].sum().item())
                    st_ps_signed_z[sname] += float(dy_z[smask].sum().item())
                    st_ps_abs_raw[sname] += float(dy_raw[smask].abs().sum().item())
                    st_prior_pure_right[sname] += int(pri_r[smask].sum().item())
                    st_full_pure_right[sname] += int(ful_r[smask].sum().item())

    tot_mm_wrong = cnt_mm_wrong_ps_right + cnt_both_wrong
    tot_mm_right = cnt_both_right + cnt_mm_right_ps_wrong

    def safe_div(a, b):
        return float(a) / float(b) if b > 0 else np.nan

    hpd_official_rescue_rate = np.nan
    hpd_official_net_flips_full = np.nan
    if df_pairs is not None and d_hpd is not None and has_tta_vecs:
        df_h = d_hpd["df"]
        smap_x, smap_y, smap_ful = {}, {}, {}
        for (_, r), vx, vy, vf in zip(df_h.iterrows(), x_mm, y_ps, pure_full_s20):
            k = (str(r["image_name"]).strip(), str(r["prompt"]).strip())
            smap_x[k] = float(vx)
            smap_y[k] = float(vy)
            smap_ful[k] = float(vf)
        mm_ok_h, ps_ok_h, ful_ok_h = [], [], []
        for _, r in df_pairs.iterrows():
            k1 = (str(r["Image1"]).strip(), str(r["Prompt"]).strip())
            k2 = (str(r["Image2"]).strip(), str(r["Prompt"]).strip())
            pref1 = float(r["Label1"]) < float(r["Label2"])
            mm_ok_h.append((smap_x[k1] > smap_x[k2]) == pref1)
            ps_ok_h.append((smap_y[k1] > smap_y[k2]) == pref1)
            ful_ok_h.append((smap_ful[k1] > smap_ful[k2]) == pref1)
        mm_ok_h = np.array(mm_ok_h)
        ps_ok_h = np.array(ps_ok_h)
        ful_ok_h = np.array(ful_ok_h)
        hpd_official_rescue_rate = float(ps_ok_h[~mm_ok_h].mean() * 100.0)
        hpd_official_net_flips_full = int((ful_ok_h & (~mm_ok_h)).sum() - ((~ful_ok_h) & mm_ok_h).sum())

    summary_2c = {
        "dataset": ds_name,
        "N": N,
        "total_strict_gt_pairs": total_valid,
        "zs_srcc": rho_x_srcc,
        "ypseudo_srcc": rho_y_srcc,
        "zs_plcc": rho_x_plcc,
        "ypseudo_plcc": rho_y_plcc,
        "pred_corr_pearson": r_xy_pearson,
        "pred_corr_spearman": r_xy_spearman,
        "threshold_rXY_times_rhoX_plcc": r_xy_pearson * rho_x_plcc,
        "excess_info_rhoY_minus_rXY_rhoX_plcc": rho_y_plcc - r_xy_pearson * rho_x_plcc,
        "threshold_rXY_times_rhoX_srcc": r_xy_spearman * rho_x_srcc,
        "excess_info_rhoY_minus_rXY_rhoX_srcc": rho_y_srcc - r_xy_spearman * rho_x_srcc,
        "partial_corr_ypseudo_gt_given_mm_z": float(part_corr_z),
        "partial_corr_ypseudo_gt_given_mm_rank": float(part_corr_rk),
        "theo_closed_form_plcc_ceiling": theo_plcc_ceil,
        "theo_optimal_alpha_zscore": theo_alpha_z,
        "std_ratio_ypseudo_over_mm": std_ratio,
        "theo_optimal_alpha_raw": theo_alpha_raw,
        "err_corr_raw": float(pearsonr(e_mm_raw, e_ps_raw)[0]),
        "err_corr_zscore": float(pearsonr(e_mm_z, e_ps_z)[0]),
        "err_corr_rank": float(pearsonr(e_mm_rk, e_ps_rk)[0]),
        "err_corr_ols_orth": float(pearsonr(e_mm_ols, e_ps_ols)[0]),
        "err_corr_rank_orth": float(pearsonr(e_mm_rk_orth, e_ps_rk_orth)[0]),
        "gt_between_batch_var_frac": var_between_gt,
        "mm_err_between_batch_var_frac": var_between_mm_err,
        "between_batch_mm_gt_corr": between_mm_corr,
        "between_batch_ps_gt_corr": between_ps_corr,
        "between_batch_err_corr": between_err_corr,
        "within_batch_mm_gt_corr": within_mm_corr,
        "within_batch_ps_gt_corr": within_ps_corr,
        "within_batch_err_corr": within_err_corr,
        "static_delta_corr_true_signal": corr_dtgt_signal,
        "static_delta_corr_teacher_noise": corr_dtgt_noise,
        "tta_prior_s20_delta_corr_true_signal": corr_dprior_signal,
        "tta_prior_s20_delta_corr_teacher_noise": corr_dprior_noise,
        "tta_full_s20_delta_corr_true_signal": corr_dfull_signal,
        "tta_full_s20_delta_corr_teacher_noise": corr_dfull_noise,
        "mm_pair_acc_pct": safe_div(tot_mm_right, total_valid) * 100.0,
        "ypseudo_pair_acc_pct": safe_div(cnt_both_right + cnt_mm_wrong_ps_right, total_valid) * 100.0,
        "cond_rescue_rate_ps_right_given_mm_wrong_pct": safe_div(cnt_mm_wrong_ps_right, tot_mm_wrong) * 100.0,
        "cond_disagree_rate_ps_wrong_given_mm_right_pct": safe_div(cnt_mm_right_ps_wrong, tot_mm_right) * 100.0,
        "mean_abs_dy_raw_on_RESCUE_mmW_psR": safe_div(cell_sum_abs_dy_raw[1], cell_cnt[1]),
        "mean_abs_dy_raw_on_RISK_mmR_psW": safe_div(cell_sum_abs_dy_raw[2], cell_cnt[2]),
        "rescue_over_risk_ypseudo_margin_ratio": safe_div(
            safe_div(cell_sum_abs_dy_raw[1], cell_cnt[1]),
            safe_div(cell_sum_abs_dy_raw[2], cell_cnt[2]),
        ),
        "mean_abs_dy_z_on_RESCUE_mmW_psR": safe_div(cell_sum_abs_dy_z[1], cell_cnt[1]),
        "mean_abs_dy_z_on_RISK_mmR_psW": safe_div(cell_sum_abs_dy_z[2], cell_cnt[2]),
        "mean_abs_dx_z_on_RESCUE_mmW_psR": safe_div(cell_sum_abs_dx_z[1], cell_cnt[1]),
        "mean_abs_dx_z_on_RISK_mmR_psW": safe_div(cell_sum_abs_dx_z[2], cell_cnt[2]),
        "mean_gt_gap_z_on_RESCUE_mmW_psR": safe_div(cell_sum_dg_z[1], cell_cnt[1]),
        "mean_gt_gap_z_on_RISK_mmR_psW": safe_div(cell_sum_dg_z[2], cell_cnt[2]),
        "prior_pure_s20_rescued_pairs_pct_of_mm_wrong": (safe_div(cnt_mm_wrong_rescued_by_prior_pure, tot_mm_wrong) * 100.0) if has_tta_vecs else np.nan,
        "prior_pure_s20_broken_pairs_pct_of_mm_right": (safe_div(cnt_mm_right_broken_by_prior_pure, tot_mm_right) * 100.0) if has_tta_vecs else np.nan,
        "prior_pure_s20_net_pair_gain_cnt": int(cnt_mm_wrong_rescued_by_prior_pure - cnt_mm_right_broken_by_prior_pure) if has_tta_vecs else np.nan,
        "prior_pure_s20_pair_acc_pct": (safe_div(tot_mm_right + cnt_mm_wrong_rescued_by_prior_pure - cnt_mm_right_broken_by_prior_pure, total_valid) * 100.0) if has_tta_vecs else np.nan,
        "full_pure_s20_rescued_pairs_pct_of_mm_wrong": (safe_div(cnt_mm_wrong_rescued_by_full_pure, tot_mm_wrong) * 100.0) if has_tta_vecs else np.nan,
        "full_pure_s20_broken_pairs_pct_of_mm_right": (safe_div(cnt_mm_right_broken_by_full_pure, tot_mm_right) * 100.0) if has_tta_vecs else np.nan,
        "full_pure_s20_net_pair_gain_cnt": int(cnt_mm_wrong_rescued_by_full_pure - cnt_mm_right_broken_by_full_pure) if has_tta_vecs else np.nan,
        "full_pure_s20_pair_acc_pct": (safe_div(tot_mm_right + cnt_mm_wrong_rescued_by_full_pure - cnt_mm_right_broken_by_full_pure, total_valid) * 100.0) if has_tta_vecs else np.nan,
        "hpd_official_cond_rescue_pct": hpd_official_rescue_rate,
        "hpd_official_net_pair_flips_full_pure_s20": hpd_official_net_flips_full,
    }

    strat_rows = []
    for sname in strata_names:
        sc = st_cnt[sname]
        strat_rows.append({
            "dataset": ds_name,
            "stratum": sname,
            "n_pairs": sc,
            "frac_of_pairs": safe_div(sc, total_valid),
            "mm_pair_acc_pct": safe_div(st_mm_right[sname], sc) * 100.0,
            "ypseudo_pair_acc_pct": safe_div(st_ps_right[sname], sc) * 100.0,
            "ypseudo_mean_signed_z_margin": safe_div(st_ps_signed_z[sname], sc),
            "ypseudo_mean_abs_raw_margin": safe_div(st_ps_abs_raw[sname], sc),
            "prior_pure_s20_pair_acc_pct": (safe_div(st_prior_pure_right[sname], sc) * 100.0) if has_tta_vecs else np.nan,
            "full_pure_s20_pair_acc_pct": (safe_div(st_full_pure_right[sname], sc) * 100.0) if has_tta_vecs else np.nan,
        })

    return summary_2c, strat_rows


def flush_all_csvs(rows_2a, rows_grid_all, rows_2c_summary, rows_2c_strata):
    if rows_2a:
        pd.DataFrame(rows_2a).to_csv(os.path.join(AGENT2_DIR, "exp2a_oracle_static_ceiling_vs_tta.csv"), index=False)
    if rows_grid_all:
        pd.concat(rows_grid_all, ignore_index=True).to_csv(os.path.join(AGENT2_DIR, "exp2a_alpha_grid_curves.csv"), index=False)
    if rows_2c_summary:
        pd.DataFrame(rows_2c_summary).to_csv(os.path.join(AGENT2_DIR, "exp2c_error_orthogonality_summary.csv"), index=False)
    if rows_2c_strata:
        pd.DataFrame(rows_2c_strata).to_csv(os.path.join(AGENT2_DIR, "exp2c_pairwise_inversion_stratified.csv"), index=False)


def main():
    t0 = time.time()
    set_seed(SEED)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[Agent 2 — Fast-Tracked Exp 2A & 2C] Running on {device}...", flush=True)

    emb_dict = torch.load(EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    cross_emb_dict = torch.load(CROSS_EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    merged_emb = {**emb_dict, **cross_emb_dict}
    galleries = torch.load(GALLERY_CACHE_PT, map_location=device, weights_only=False)

    bundle = torch.load(EVALMI_METAGATE_BUNDLE_PT, map_location="cpu", weights_only=False)
    aghi_800 = bundle["aghi_data"]
    a20k_1320 = bundle["a20k_data"]
    del bundle
    gc.collect()

    qeval_full = torch.load(QEVAL_FULL_CACHE_PT, map_location="cpu", weights_only=False)
    rng_qeval = np.random.RandomState(SEED)
    qeval_idx800 = np.sort(rng_qeval.choice(len(qeval_full["df"]), size=TARGET_N, replace=False))
    qeval_800 = subsample_cached_data_dict(qeval_full, qeval_idx800, batch_size=64)

    # Save lightweight qeval_800 cache in agent_2 so Exp 2B skips loading the 12 GB qeval_full cache!
    qeval800_local_pt = os.path.join(AGENT2_DIR, "_qeval800_subsampled.pt")
    if not os.path.exists(qeval800_local_pt):
        torch.save(qeval_800, qeval800_local_pt)

    hpd_full = torch.load(HPD_FEATURES_CACHE_PT, map_location="cpu", weights_only=False)
    df_pairs_full = pd.read_csv(HPD_CSV)
    df_pairs_full.columns = df_pairs_full.columns.str.strip()
    hpd_800, df_pairs_hpd800 = prepare_hpd_800_split(hpd_full, df_pairs_full, seed=SEED)
    del hpd_full
    gc.collect()

    hpd_orig_seq_idxs = [b["idxs"].tolist() for b in hpd_800["cached_batches"]]
    for d_sp in (aghi_800, a20k_1320, qeval_800, hpd_800, qeval_full):
        prepare_ordered_cache_arrays(d_sp)

    qf_ckpt = os.path.join(OUT_DIR, "qformer_l10only_meanpool_seq.pth")
    mn_ckpt = os.path.join(OUT_DIR, "metanet_clean_pureret_with_ycos_384d.pth")

    model = LightweightL10OnlyMeanPoolQFormer(device=device, tap_deep=10).to(device)
    model.load_state_dict(torch.load(qf_ckpt, map_location=device, weights_only=False))
    model.eval()

    meta_net = CleanMetaNet(use_shared=False, use_cos_in_gate=False, hidden_dim=128, dropout=0.15, temp=0.65).to(device)
    meta_net.load_state_dict(torch.load(mn_ckpt, map_location=device, weights_only=False))
    meta_net.eval()

    datasets = [
        # (ds_idx, name, d_dict, locked_beta, df_pairs, run_live_tta, also_run_seq)
        (0, "AGHI-QA (800)", aghi_800, 0.25, None, True, False),
        (1, "AGIQA-20K (1320)", a20k_1320, 0.20, None, True, False),
        (2, "Q-Eval (800)", qeval_800, 0.25, None, True, False),
        (4, "HPDv2 (800)", hpd_800, 0.15, df_pairs_hpd800, True, True),
        (6, "Q-Eval-Full (8566)", qeval_full, 0.25, None, False, False),
    ]

    rows_2a = []
    rows_grid_all = []
    rows_2c_summary = []
    rows_2c_strata = []

    for ds_idx, ds_name, d_sp, locked_beta, df_pairs, run_live_tta, also_run_seq in datasets:
        t_ds = time.time()
        N = len(d_sp["df"])
        gt_np = d_sp["gt"].numpy().astype(np.float64)

        tok_pc = build_prompt_coherent_batches(model, d_sp, seed=SEED, ds_idx=ds_idx, max_batch_size=64)
        stage1_out = extract_stage1_features_pureret_full(model, d_sp, tok_pc, merged_emb, galleries, device)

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

        # ---- EXP 2A Part 1: Exact 101-Point Static Oracle Grid Search ----
        df_grid, stat_sum = compute_static_oracle_grid(
            pred_zs_np, y_pseudo_np, gt_np, df_pairs=df_pairs, d_hpd=(d_sp if df_pairs is not None else None)
        )
        df_grid.insert(0, "dataset", ds_name)
        rows_grid_all.append(df_grid)

        zs_srcc, zs_plcc = compute_srcc_plcc(pred_zs_np, gt_np)
        ps_srcc, ps_plcc = compute_srcc_plcc(y_pseudo_np, gt_np)
        s1_srcc, _ = compute_srcc_plcc(s1_np, gt_np)
        mg4_srcc, _ = compute_srcc_plcc(y_mg4_np, gt_np)
        s0_b025_srcc, _ = compute_srcc_plcc(0.75 * pred_zs_np + 0.25 * y_pseudo_np, gt_np)
        s0_lock_srcc, _ = compute_srcc_plcc((1.0 - locked_beta) * pred_zs_np + locked_beta * y_pseudo_np, gt_np)
        grand_ceil = stat_sum["grand_oracle_srcc"]

        pure_pc_prior_s20 = None
        pure_pc_full_s20 = None

        if run_live_tta:
            batch_modes = [("PromptCoherent", tok_pc)]
            if also_run_seq:
                qdesc_all = d_sp["df"]["quality_desc"].fillna("").astype(str).tolist()
                _, tfeat_qdesc, _ = model.encode_text_batch(qdesc_all)
                tok_seq = build_sequential_batches_from_orig(model, d_sp, hpd_orig_seq_idxs)
                attach_text_feat_fixed(d_sp, tok_seq, tfeat_qdesc.cpu())
                batch_modes.append(("SequentialCached", tok_seq))

            for bmode_name, tbatches in batch_modes:
                pure_prior = run_stage2_tta_configurable(
                    model, meta_net, stage1_out, w_cpu, y_pseudo_np, N, tbatches, device,
                    weights=(0.0, 0.0, 0.40, 0.0), max_step=25, lr=1e-3
                )
                pure_full = run_stage2_tta_configurable(
                    model, meta_net, stage1_out, w_cpu, y_pseudo_np, N, tbatches, device,
                    weights=(1.0, 0.20, 0.40, 0.15), max_step=25, lr=1e-3
                )

                if bmode_name == "PromptCoherent":
                    pure_pc_prior_s20 = pure_prior[20]
                    pure_pc_full_s20 = pure_full[20]

                def eval_traj(pure_dict, beta_val):
                    best_s, best_sr, best_pl = 0, -1.0, -1.0
                    best_pa, best_pa_s = -1.0, 0
                    by_s = {}
                    for st in (1, 5, 10, 15, 20, 25):
                        pred = (1.0 - beta_val) * pure_dict[st] + beta_val * y_pseudo_np
                        sr, pl = compute_srcc_plcc(pred, gt_np)
                        pa = eval_hpd_metrics_safe(df_pairs, d_sp, pred)["pair_acc"] if df_pairs is not None else np.nan
                        by_s[st] = (float(sr), float(pl), float(pa))
                        if sr > best_sr:
                            best_sr, best_pl, best_s = float(sr), float(pl), st
                        if df_pairs is not None and pa > best_pa:
                            best_pa, best_pa_s = float(pa), st
                    return by_s, best_sr, best_pl, best_s, best_pa, best_pa_s

                pri_b0_s, pri_b0_best_sr, _, pri_b0_bs, _, _ = eval_traj(pure_prior, 0.0)
                pri_b25_s, pri_b25_best_sr, _, pri_b25_bs, _, _ = eval_traj(pure_prior, 0.25)
                ful_b0_s, ful_b0_best_sr, _, ful_b0_bs, _, _ = eval_traj(pure_full, 0.0)
                ful_b25_s, ful_b25_best_sr, _, ful_b25_bs, ful_b25_best_pa, _ = eval_traj(pure_full, 0.25)
                ful_blk_s, ful_blk_best_sr, _, _, _, _ = eval_traj(pure_full, locked_beta)

                _, post_tta_stat = compute_static_oracle_grid(pure_full[20], y_pseudo_np, gt_np)

                zs_pa = eval_hpd_metrics_safe(df_pairs, d_sp, pred_zs_np)["pair_acc"] if df_pairs is not None else np.nan
                ps_pa = eval_hpd_metrics_safe(df_pairs, d_sp, y_pseudo_np)["pair_acc"] if df_pairs is not None else np.nan
                s0_b25_pa = eval_hpd_metrics_safe(df_pairs, d_sp, 0.75 * pred_zs_np + 0.25 * y_pseudo_np)["pair_acc"] if df_pairs is not None else np.nan
                grand_pa_ceil = stat_sum.get("grand_oracle_pair_acc", np.nan)

                row_2a = {
                    "dataset": ds_name,
                    "N": N,
                    "n_prompt_groups": len(d_sp["_prompt_groups"]),
                    "n_batches": len(tbatches),
                    "batch_mode": bmode_name,
                    "zs_srcc": float(zs_srcc),
                    "zs_plcc": float(zs_plcc),
                    "s1_holistic_srcc": float(s1_srcc),
                    "mg4_srcc": float(mg4_srcc),
                    "ypseudo_srcc": float(ps_srcc),
                    "ypseudo_plcc": float(ps_plcc),
                    "ypseudo_minus_zs_srcc": float(ps_srcc - zs_srcc),
                    "step0_beta025_srcc": float(s0_b025_srcc),
                    "step0_locked_beta_srcc": float(s0_lock_srcc),
                    "oracle_raw_srcc": stat_sum["raw"]["best_val"],
                    "oracle_raw_alpha": stat_sum["raw"]["best_alpha"],
                    "oracle_raw_plcc": stat_sum["raw"]["at_best_plcc"],
                    "oracle_zscore_srcc": stat_sum["zscore"]["best_val"],
                    "oracle_zscore_alpha": stat_sum["zscore"]["best_alpha"],
                    "oracle_zscore_plcc": stat_sum["zscore"]["at_best_plcc"],
                    "oracle_rank_srcc": stat_sum["rank"]["best_val"],
                    "oracle_rank_alpha": stat_sum["rank"]["best_alpha"],
                    "oracle_rank_plcc": stat_sum["rank"]["at_best_plcc"],
                    "grand_static_oracle_srcc": grand_ceil,
                    "only_prior_pure_s20_srcc": pri_b0_s[20][0],
                    "only_prior_pure_s25_srcc": pri_b0_s[25][0],
                    "only_prior_pure_best_srcc": pri_b0_best_sr,
                    "only_prior_pure_best_step": pri_b0_bs,
                    "only_prior_b025_s20_srcc": pri_b25_s[20][0],
                    "only_prior_b025_s25_srcc": pri_b25_s[25][0],
                    "only_prior_b025_best_srcc": pri_b25_best_sr,
                    "only_prior_b025_best_step": pri_b25_bs,
                    "full4_pure_s20_srcc": ful_b0_s[20][0],
                    "full4_pure_s25_srcc": ful_b0_s[25][0],
                    "full4_pure_best_srcc": ful_b0_best_sr,
                    "full4_pure_best_step": ful_b0_bs,
                    "full4_b025_s20_srcc": ful_b25_s[20][0],
                    "full4_b025_s25_srcc": ful_b25_s[25][0],
                    "full4_b025_best_srcc": ful_b25_best_sr,
                    "full4_b025_best_step": ful_b25_bs,
                    "full4_locked_beta_s20_srcc": ful_blk_s[20][0],
                    "full4_locked_beta_best_srcc": ful_blk_best_sr,
                    "post_tta_full4_s20_grand_oracle_srcc": post_tta_stat["grand_oracle_srcc"],
                    "margin_only_prior_pure_best_vs_static_oracle": pri_b0_best_sr - grand_ceil,
                    "margin_only_prior_b025_best_vs_static_oracle": pri_b25_best_sr - grand_ceil,
                    "margin_full4_pure_best_vs_static_oracle": ful_b0_best_sr - grand_ceil,
                    "margin_full4_b025_best_vs_static_oracle": ful_b25_best_sr - grand_ceil,
                    "margin_full4_locked_best_vs_static_oracle": ful_blk_best_sr - grand_ceil,
                    "hpd_zs_pair_acc": zs_pa,
                    "hpd_ypseudo_pair_acc": ps_pa,
                    "hpd_step0_b025_pair_acc": s0_b25_pa,
                    "hpd_grand_static_oracle_pair_acc": grand_pa_ceil,
                    "hpd_only_prior_pure_s15_pair_acc": pri_b0_s[15][2],
                    "hpd_only_prior_b025_s15_pair_acc": pri_b25_s[15][2],
                    "hpd_full4_pure_s15_pair_acc": ful_b0_s[15][2],
                    "hpd_full4_b025_s15_pair_acc": ful_b25_s[15][2],
                    "hpd_full4_locked_s15_pair_acc": ful_blk_s[15][2],
                    "hpd_full4_b025_best_pair_acc": ful_b25_best_pa,
                }
                rows_2a.append(row_2a)

                pa_msg = ""
                if df_pairs is not None:
                    pa_msg = (
                        f" | PairAcc: ZS={zs_pa:.2f}%, yPs={ps_pa:.2f}%, StatCeil={grand_pa_ceil:.2f}%, "
                        f"FullPure@15={ful_b0_s[15][2]:.2f}%, FullB25@15={ful_b25_s[15][2]:.2f}% (LockedB15={ful_blk_s[15][2]:.2f}%)"
                    )
                print(
                    f"[{ds_name:<18} | {bmode_name:<16}] ZS={zs_srcc:.4f} | yPs={ps_srcc:.4f} ({ps_srcc - zs_srcc:+.4f}) | "
                    f"StatCeil(Raw/Z/Rk)={stat_sum['raw']['best_val']:.4f}@{stat_sum['raw']['best_alpha']:.2f}/"
                    f"{stat_sum['zscore']['best_val']:.4f}@{stat_sum['zscore']['best_alpha']:.2f}/"
                    f"{stat_sum['rank']['best_val']:.4f}@{stat_sum['rank']['best_alpha']:.2f} [Max={grand_ceil:.4f}] | "
                    f"OnlyPri(Pure/B25)={pri_b0_best_sr:.4f}(@S{pri_b0_bs})/{pri_b25_best_sr:.4f}(@S{pri_b25_bs}) | "
                    f"Full4(Pure/B25)={ful_b0_best_sr:.4f}(@S{ful_b0_bs})/{ful_b25_best_sr:.4f}(@S{ful_b25_bs}){pa_msg} "
                    f"[{time.time() - t_ds:.1f}s]",
                    flush=True,
                )
        else:
            # Q-Eval-Full (8566): Zero-TTA exact Static Oracle Ceiling + pull audited Seed-42 TTA rows from disk!
            raw5_csv = os.path.join(OUT_DIR, "ablation_5seed_loo_single", "full_test_stage2_tta_5seeds_raw.csv")
            df_r5 = pd.read_csv(raw5_csv)
            r_ful = df_r5[(df_r5["seed"] == 42) & (df_r5["dataset"] == "Q-Eval-Full (8566)") & (df_r5["variant"] == "00_Full_4Loss")].iloc[0]
            r_pri = df_r5[(df_r5["seed"] == 42) & (df_r5["dataset"] == "Q-Eval-Full (8566)") & (df_r5["variant"] == "07_Only_PriorMSE")].iloc[0]

            pri_pure_s20 = float(r_pri["pure_step_20_m1"])
            pri_pure_s25 = float(r_pri["pure_final_m1"])
            pri_b25_s20 = float(r_pri["step_20_m1"])
            pri_b25_s25 = float(r_pri["step_25_m1"])
            ful_pure_s20 = float(r_ful["pure_step_20_m1"])
            ful_pure_s25 = float(r_ful["pure_final_m1"])
            ful_b25_s20 = float(r_ful["step_20_m1"])
            ful_b25_s25 = float(r_ful["step_25_m1"])

            row_2a = {
                "dataset": ds_name,
                "N": N,
                "n_prompt_groups": len(d_sp["_prompt_groups"]),
                "n_batches": len(tok_pc),
                "batch_mode": "PromptCoherent (CachedSeed42TTA)",
                "zs_srcc": float(zs_srcc),
                "zs_plcc": float(zs_plcc),
                "s1_holistic_srcc": float(s1_srcc),
                "mg4_srcc": float(mg4_srcc),
                "ypseudo_srcc": float(ps_srcc),
                "ypseudo_plcc": float(ps_plcc),
                "ypseudo_minus_zs_srcc": float(ps_srcc - zs_srcc),
                "step0_beta025_srcc": float(s0_b025_srcc),
                "step0_locked_beta_srcc": float(s0_lock_srcc),
                "oracle_raw_srcc": stat_sum["raw"]["best_val"],
                "oracle_raw_alpha": stat_sum["raw"]["best_alpha"],
                "oracle_raw_plcc": stat_sum["raw"]["at_best_plcc"],
                "oracle_zscore_srcc": stat_sum["zscore"]["best_val"],
                "oracle_zscore_alpha": stat_sum["zscore"]["best_alpha"],
                "oracle_zscore_plcc": stat_sum["zscore"]["at_best_plcc"],
                "oracle_rank_srcc": stat_sum["rank"]["best_val"],
                "oracle_rank_alpha": stat_sum["rank"]["best_alpha"],
                "oracle_rank_plcc": stat_sum["rank"]["at_best_plcc"],
                "grand_static_oracle_srcc": grand_ceil,
                "only_prior_pure_s20_srcc": pri_pure_s20,
                "only_prior_pure_s25_srcc": pri_pure_s25,
                "only_prior_pure_best_srcc": max(pri_pure_s20, pri_pure_s25),
                "only_prior_pure_best_step": 25,
                "only_prior_b025_s20_srcc": pri_b25_s20,
                "only_prior_b025_s25_srcc": pri_b25_s25,
                "only_prior_b025_best_srcc": max(pri_b25_s20, pri_b25_s25),
                "only_prior_b025_best_step": 25,
                "full4_pure_s20_srcc": ful_pure_s20,
                "full4_pure_s25_srcc": ful_pure_s25,
                "full4_pure_best_srcc": max(ful_pure_s20, ful_pure_s25),
                "full4_pure_best_step": 25,
                "full4_b025_s20_srcc": ful_b25_s20,
                "full4_b025_s25_srcc": ful_b25_s25,
                "full4_b025_best_srcc": max(ful_b25_s20, ful_b25_s25),
                "full4_b025_best_step": 25,
                "full4_locked_beta_s20_srcc": ful_b25_s20,
                "full4_locked_beta_best_srcc": max(ful_b25_s20, ful_b25_s25),
                "post_tta_full4_s20_grand_oracle_srcc": np.nan,
                "margin_only_prior_pure_best_vs_static_oracle": max(pri_pure_s20, pri_pure_s25) - grand_ceil,
                "margin_only_prior_b025_best_vs_static_oracle": max(pri_b25_s20, pri_b25_s25) - grand_ceil,
                "margin_full4_pure_best_vs_static_oracle": max(ful_pure_s20, ful_pure_s25) - grand_ceil,
                "margin_full4_b025_best_vs_static_oracle": max(ful_b25_s20, ful_b25_s25) - grand_ceil,
                "margin_full4_locked_best_vs_static_oracle": max(ful_b25_s20, ful_b25_s25) - grand_ceil,
                "hpd_zs_pair_acc": np.nan,
                "hpd_ypseudo_pair_acc": np.nan,
                "hpd_step0_b025_pair_acc": np.nan,
                "hpd_grand_static_oracle_pair_acc": np.nan,
                "hpd_only_prior_pure_s15_pair_acc": np.nan,
                "hpd_only_prior_b025_s15_pair_acc": np.nan,
                "hpd_full4_pure_s15_pair_acc": np.nan,
                "hpd_full4_b025_s15_pair_acc": np.nan,
                "hpd_full4_locked_s15_pair_acc": np.nan,
                "hpd_full4_b025_best_pair_acc": np.nan,
            }
            rows_2a.append(row_2a)
            print(
                f"[{ds_name:<18} | ZeroTTAFast+Raw ] ZS={zs_srcc:.4f} | yPs={ps_srcc:.4f} ({ps_srcc - zs_srcc:+.4f}) | "
                f"StatCeil(Raw/Z/Rk)={stat_sum['raw']['best_val']:.4f}@{stat_sum['raw']['best_alpha']:.2f}/"
                f"{stat_sum['zscore']['best_val']:.4f}@{stat_sum['zscore']['best_alpha']:.2f}/"
                f"{stat_sum['rank']['best_val']:.4f}@{stat_sum['rank']['best_alpha']:.2f} [Max={grand_ceil:.4f}] | "
                f"OnlyPri(Pure/B25)={pri_pure_s25:.4f}/{pri_b25_s25:.4f} | "
                f"Full4(Pure/B25)={ful_pure_s25:.4f}/{ful_b25_s25:.4f} [{time.time() - t_ds:.1f}s]",
                flush=True,
            )

        # ---- EXP 2C: Error Orthogonality & Pairwise Inversion Margin Analysis ----
        sum_2c, strat_2c = compute_error_orthogonality_and_pairwise_stats(
            ds_name,
            pred_zs_np,
            y_pseudo_np,
            gt_np,
            pure_pc_prior_s20,
            pure_pc_full_s20,
            tok_pc,
            df_pairs=df_pairs,
            d_hpd=(d_sp if df_pairs is not None else None),
            device=device,
        )
        rows_2c_summary.append(sum_2c)
        rows_2c_strata.extend(strat_2c)
        print(
            f"  [2C {ds_name:<18}] ErrCorr(Z/Rk/OLS)={sum_2c['err_corr_zscore']:.4f}/{sum_2c['err_corr_rank']:.4f}/{sum_2c['err_corr_ols_orth']:.4f} | "
            f"PartialCorr(yPs,GT|MM)={sum_2c['partial_corr_ypseudo_gt_given_mm_rank']:+.4f} | "
            f"RescueRate={sum_2c['cond_rescue_rate_ps_right_given_mm_wrong_pct']:.2f}% | "
            f"|dy| Rescue vs Risk={sum_2c['mean_abs_dy_raw_on_RESCUE_mmW_psR']:.4f} vs {sum_2c['mean_abs_dy_raw_on_RISK_mmR_psW']:.4f} "
            f"(Ratio={sum_2c['rescue_over_risk_ypseudo_margin_ratio']:.3f}x)",
            flush=True,
        )

        # Incremental flush after every dataset!
        flush_all_csvs(rows_2a, rows_grid_all, rows_2c_summary, rows_2c_strata)

    print(f"\n✓ Completed & saved all Exp 2A & 2C CSVs in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
