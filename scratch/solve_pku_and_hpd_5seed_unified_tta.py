#!/home/ovais/miniconda/envs/qwen_vl/bin/python
"""
5-Seed Verification (`Seeds = [42, 43, 44, 45, 46]`) of Unified Zero-Leakage
Consensus-Gated & Manifold-Coherent `MARQ-TTA` Across All Datasets:
  - `PKU-AIGIQA-4K (800)`            (Failure Case 1: Dual-VLM Collapse + Generator-Sorted Batching)
  - `HPDv2-Full (3539 / 7725 pairs)` (Failure Case 2: Cross-Style Aesthetic Preference + Over-Blended Text Prior)
  - `HPDv2 (800 / 1691 pairs)`       (Balanced 800 Pairwise Benchmark)
  - `AGIQA-3K (800, Qwen8B)`         (Controlled Qwen3-VL-8B Holistic Corruption Check)
  - `AGHI-QA (Full = 800)`           (Healthy OOD MOS Benchmark)
  - `AGIQA-20K (Full = 1320)`        (Healthy OOD MOS Benchmark)
  - `AGIQA-3K (Full = 800, PT1)`     (Healthy OOD MOS Benchmark)
  - `Q-Eval-Full (8566)`             (Healthy Severe-Shift OOD MOS Benchmark)

100% Zero-Leakage Closed-Form Formulation (Zero Ground-Truth Labels Ever Touched):
  1. Unsupervised Cross-Branch Teacher Consensus Gates:
       r_S1  = 0.5 * (Spearman(S1, y_ZS) + Spearman(S1, y_cos))
       r_ret = 0.5 * (Spearman(y_ret, y_ZS) + Spearman(y_ret, y_cos))
       g_S1  = clip((r_S1 - 0.20) / 0.15, 0, 1)
       g_ret = clip((r_ret - 0.15) / 0.12, 0, 1)

  2. Unsupervised Cross-Prompt Manifold Coherence Gate:
       g_man = clip((Spearman(y_cos, y_ZS) - 0.72) / 0.15, 0, 1)

  3. Consensus Prior (Exact `y_prior_locked` whenever `g_S1 = g_ret = 1`):
       w_S1  = 0.50 * g_S1
       w_MG4 = 0.50 * g_ret
       w_cos = 1.0 - (w_S1 + w_MG4)
       y_prior_cons = w_S1 * S1 + w_MG4 * y_MG4 + w_cos * y_cos_cal

  4. Unified Stage-2 `Query_Only` Objective (`24,576` params, strict reset `Q <- Q_0` per prompt-coherent batch):
       lambda_d10  = 1.00 * g_ret
       lambda_itc  = 0.20 * g_S1  * g_man
       lambda_pri  = 0.40
       lambda_cos  = 0.15
       lambda_rnk  = 0.35 * (1.0 - g_man)
       beta_eff    = 0.06 + 0.19 * g_man
"""

import os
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
from scipy.stats import spearmanr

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
from eval_balanced_800_all_datasets import (
    QEVAL_FULL_CACHE_PT,
    prepare_hpd_800_split,
)
from eval_hpd_benchmark import HPD_CSV
from ablation_clean_384d_unshared_metanet import CleanMetaNet
from run_a3k_and_pku_800_marq_tta import build_data_dict
from run_full_test_5seed_prompt_coherent_tta import (
    SEEDS,
    ALPHA_COS,
    SEED_CKPT_DIR,
    FULL_OUT_DIR,
    LightweightL10OnlyMeanPoolQFormer,
    prepare_ordered_cache_arrays,
    build_prompt_coherent_batches,
    extract_stage1_features_pureret_full,
    eval_hpd_metrics_safe,
)

STUDY_DIR = os.path.join(OUT_DIR, "pku_hpd_failure_study")
os.makedirs(STUDY_DIR, exist_ok=True)


def safe_spearman(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if np.std(a) < 1e-10 or np.std(b) < 1e-10:
        return 0.0
    r = spearmanr(a, b).statistic
    return 0.0 if np.isnan(r) else float(r)


def compute_unified_gates_and_prior(pred_zs, y_cos, s1, y_ret_pure, y_mg4):
    """
    100% Zero-Leakage Closed-Form Gate & Consensus Prior Computation.
    Touches ONLY unlabeled forward predictions `(pred_zs, y_cos, s1, y_ret_pure, y_mg4)`.
    """
    c_s1_zs = safe_spearman(s1, pred_zs)
    c_s1_cos = safe_spearman(s1, y_cos)
    c_ret_zs = safe_spearman(y_ret_pure, pred_zs)
    c_ret_cos = safe_spearman(y_ret_pure, y_cos)
    c_cos_zs = safe_spearman(y_cos, pred_zs)

    r_s1 = 0.5 * (c_s1_zs + c_s1_cos)
    r_ret = 0.5 * (c_ret_zs + c_ret_cos)

    g_s1 = float(np.clip((r_s1 - 0.20) / 0.15, 0.0, 1.0))
    g_ret = float(np.clip((r_ret - 0.15) / 0.12, 0.0, 1.0))
    g_man = float(np.clip((c_cos_zs - 0.72) / 0.15, 0.0, 1.0))

    yc_std = max(float(np.std(y_cos)), 1e-6)
    zs_mean, zs_std = float(np.mean(pred_zs)), max(float(np.std(pred_zs)), 1e-6)
    y_cos_cal = ((y_cos - float(np.mean(y_cos))) / yc_std * zs_std + zs_mean).astype(np.float32)

    w_s1 = 0.50 * g_s1
    w_mg4 = 0.50 * g_ret
    w_cos = max(0.0, 1.0 - (w_s1 + w_mg4))

    y_prior_cons = (w_s1 * s1 + w_mg4 * y_mg4 + w_cos * y_cos_cal).astype(np.float32)

    w_d10 = 1.00 * g_ret
    w_itc = 0.20 * g_s1 * g_man
    w_pri = 0.40
    w_cos_tta = 0.15
    w_rnk = 0.35 * (1.0 - g_man)
    beta_eff = 0.06 + 0.19 * g_man

    is_exact_locked = (
        abs(g_s1 - 1.0) < 1e-9
        and abs(g_ret - 1.0) < 1e-9
        and abs(g_man - 1.0) < 1e-9
    )

    return {
        "y_prior_cons": y_prior_cons,
        "y_cos_cal": y_cos_cal,
        "c_s1_zs": c_s1_zs,
        "c_ret_zs": c_ret_zs,
        "c_cos_zs": c_cos_zs,
        "g_s1": g_s1,
        "g_ret": g_ret,
        "g_man": g_man,
        "w_d10": w_d10,
        "w_itc": w_itc,
        "w_pri": w_pri,
        "w_cos_tta": w_cos_tta,
        "w_rnk": w_rnk,
        "beta_eff": beta_eff,
        "is_exact_locked": is_exact_locked,
    }


def build_naive_sequential_batches(model, d_dict, seed, ds_idx, batch_size=64):
    """Naive non-prompt-coherent batching (used ONLY to measure how much naive batching hurt PKU previously)."""
    prepare_ordered_cache_arrays(d_dict)
    N = len(d_dict["df"])
    if seed == 42:
        order = np.arange(N).tolist()
    else:
        order = np.random.RandomState(seed * 100 + ds_idx).permutation(N).tolist()

    img_emb_ordered = d_dict["_img_emb_ordered"]
    tgt_embs_ordered = d_dict["_tgt_embs_ordered"]
    has_emb_ordered = d_dict["_has_emb_ordered"]
    prompts_ordered = d_dict["_prompts_ordered"]

    tok_batches = []
    for s0 in range(0, N, batch_size):
        idxs_list = order[s0 : s0 + batch_size]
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


def run_unified_or_locked_tta(
    model,
    meta_net,
    tok_batches,
    N,
    w_cpu,
    t_prompt_all,
    y_target_np,
    pred_zs_np,
    y_cos_cal_np,
    prompts_all,
    device,
    w_d10=1.00,
    w_itc=0.20,
    w_pri=0.40,
    w_cos=0.15,
    w_rnk=0.00,
    max_step=25,
    lr=1e-3,
):
    eval_steps_sub = tuple(s for s in (1, 5, 10, 15, 20, 25) if s <= max_step)
    need_l10 = w_d10 > 1e-8
    need_itc = w_itc > 1e-8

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
    pure_by_step = {s: torch.zeros(N, dtype=torch.float32) for s in eval_steps_sub}

    y_tgt_t = torch.from_numpy(y_target_np).float()
    y_rel_t = torch.from_numpy(0.75 * pred_zs_np + 0.25 * y_cos_cal_np).float()
    rank_fn = PairwiseRankingLoss(margin=0.015)

    for b in tok_batches:
        idxs_cpu = b["idxs"]
        idxs_list = idxs_cpu.tolist()
        img_emb = b["img_emb"].to(device, dtype=torch.float32, non_blocking=True)
        input_ids = b["input_ids"].to(device, non_blocking=True)
        mm_mask = b["mm_mask"].to(device, non_blocking=True)
        tgt_embs = b["tgt_embs"].to(device, non_blocking=True) if need_l10 else None
        has_emb = b["has_emb"].to(device, non_blocking=True) if need_l10 else None
        text_feat_fixed = b["text_feat_fixed"].to(device, non_blocking=True) if need_itc else None
        w_b = w_cpu[idxs_cpu].to(device, non_blocking=True) if need_l10 else None
        y_inloop = y_tgt_t[idxs_cpu].to(device, non_blocking=True)
        y_rel_b = y_rel_t[idxs_cpu].to(device, non_blocking=True)
        tp_b = t_prompt_all[idxs_cpu].to(device, non_blocking=True) if w_cos > 0.0 else None

        local_pgrps = []
        if w_rnk > 1e-8:
            pmap = {}
            for loc_i, glob_i in enumerate(idxs_list):
                pmap.setdefault(str(prompts_all[glob_i]).strip(), []).append(loc_i)
            for g_locs in pmap.values():
                if len(g_locs) >= 2:
                    local_pgrps.append(torch.tensor(g_locs, dtype=torch.long, device=device))

        optimizer = torch.optim.AdamW(tta_params, lr=lr)
        for s in range(1, max_step + 1):
            optimizer.zero_grad()
            out = model.forward_cached_batch(img_emb, input_ids, mm_mask, need_l10=need_l10, need_itc=need_itc)
            pred_mm = out["pred_mm"]

            if (s - 1) in eval_steps_sub:
                pure_by_step[s - 1][idxs_cpu] = pred_mm.detach().cpu()

            loss = torch.tensor(0.0, device=device)
            if need_l10:
                loss = loss + w_d10 * compute_weighted_aux_cosine_loss(out["pred_embs_l10"], tgt_embs, has_emb, w_b)
            if need_itc:
                mm_norm = F.normalize(out["mm_proj"], dim=-1)
                loss = loss + w_itc * (1.0 - (mm_norm * text_feat_fixed).sum(dim=-1)).mean()
            if w_pri > 0.0:
                loss = loss + w_pri * F.mse_loss(pred_mm, y_inloop.detach())
            if w_cos > 0.0:
                v_qf_live = F.normalize(out["mm_mean"], dim=-1)
                _, _, _, _, _, y_cos_live = meta_net(tp_b, v_qf_live)
                loss = loss + w_cos * F.mse_loss(y_cos_live, y_inloop.detach())
            if w_rnk > 1e-8 and local_pgrps:
                rloss = torch.tensor(0.0, device=device)
                for gl in local_pgrps:
                    rloss = rloss + rank_fn(pred_mm[gl], y_rel_b[gl].detach())
                loss = loss + w_rnk * (rloss / len(local_pgrps))

            loss.backward()
            optimizer.step()

        with torch.no_grad():
            out_end = model.forward_cached_batch(img_emb, input_ids, mm_mask, need_l10=False, need_itc=False)
            pure_by_step[max_step][idxs_cpu] = out_end["pred_mm"].cpu()
            model.model.query_tokens.copy_(q_snap)

        assert torch.equal(model.model.query_tokens, q_snap)

    return {s: pure_by_step[s].numpy() for s in eval_steps_sub}


def eval_scores(mmode, d_sp, pairs_df, scores_np):
    if mmode == "srcc_plcc":
        s, p = compute_srcc_plcc(scores_np, d_sp["gt"].numpy())
        return float(s), float(p)
    m = eval_hpd_metrics_safe(pairs_df, d_sp, scores_np)
    return float(m["pair_acc"]), float(m["hard_acc"])


def main():
    t0 = time.time()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("====================================================================================================", flush=True)
    print(f"5-Seed Unified Zero-Leakage Consensus-Gated MARQ-TTA Verification | Seeds={SEEDS} | {device}", flush=True)
    print("====================================================================================================", flush=True)

    # Load embeddings & galleries
    emb_evalmi = torch.load(EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    emb_cross = torch.load(CROSS_EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    a3k_dir = "/home/ovais/QFormer_IQA_TTA/dataset/a3k_800"
    pku_dir = "/home/ovais/QFormer_IQA_TTA/dataset/pku_aigiqa4k_800"
    a3k_emb = torch.load(os.path.join(a3k_dir, "a3k_800_ae50_embeddings.pt"), map_location="cpu", weights_only=False)
    pku_emb = torch.load(os.path.join(pku_dir, "pku_800_ae50_embeddings.pt"), map_location="cpu", weights_only=False)
    merged_emb = {**emb_evalmi, **emb_cross, **a3k_emb, **pku_emb}
    galleries = torch.load(GALLERY_CACHE_PT, map_location=device, weights_only=False)

    # Load datasets
    bundle = torch.load(EVALMI_METAGATE_BUNDLE_PT, map_location="cpu", weights_only=False)
    aghi_full = bundle["aghi_data"]
    a20k_full = bundle["a20k_data"]
    qeval_full = torch.load(QEVAL_FULL_CACHE_PT, map_location="cpu", weights_only=False)

    df_a3k_base = pd.read_csv(os.path.join(a3k_dir, "a3k_800_PT1_normalized.csv"))
    a3k_4desc_csv = "/home/ovais/QFormer_IQA_TTA/checkpoints/cross_dataset_4desc/A3K_800_4desc.csv"

    df_a3k_pt1 = df_a3k_base.copy()
    df_a3k_pt1["gen_answer"] = df_a3k_pt1["pt1_gen_answer"]
    df_a3k_pt1 = load_per_aspect_desc_df(df_a3k_pt1, a3k_4desc_csv)
    a3k_pt1 = build_data_dict(df_a3k_pt1, os.path.join(a3k_dir, "images"), os.path.join(a3k_dir, "a3k_800_vit_cache.pt"), a3k_emb, device)

    df_a3k_qwen = df_a3k_base.copy()
    df_a3k_qwen["gen_answer"] = df_a3k_qwen["qwen_gen_answer"].fillna(df_a3k_pt1["gen_answer"])
    df_a3k_qwen = load_per_aspect_desc_df(df_a3k_qwen, a3k_4desc_csv)
    a3k_qwen = build_data_dict(df_a3k_qwen, os.path.join(a3k_dir, "images"), os.path.join(a3k_dir, "a3k_800_vit_cache.pt"), a3k_emb, device)

    df_pku = load_per_aspect_desc_df(
        pd.read_csv(os.path.join(pku_dir, "pku_800_PT1_normalized.csv")),
        "/home/ovais/QFormer_IQA_TTA/checkpoints/cross_dataset_4desc/PKU_AIGIQA4K_800_4desc.csv",
    )
    pku_800 = build_data_dict(df_pku, os.path.join(pku_dir, "images"), os.path.join(pku_dir, "pku_800_vit_cache.pt"), pku_emb, device)

    hpd_full = torch.load(HPD_FEATURES_CACHE_PT, map_location="cpu", weights_only=False)
    df_pairs_full = pd.read_csv(HPD_CSV)
    df_pairs_full.columns = df_pairs_full.columns.str.strip()
    hpd_800, df_pairs_800 = prepare_hpd_800_split(hpd_full, df_pairs_full, seed=42)

    # Pre-load all 5 seed checkpoints
    seed_ckpts = {}
    for seed in SEEDS:
        if seed == 42:
            qf_p = os.path.join(OUT_DIR, "qformer_l10only_meanpool_seq.pth")
            mn_p = os.path.join(OUT_DIR, "metanet_clean_pureret_with_ycos_384d.pth")
        else:
            qf_p = os.path.join(SEED_CKPT_DIR, f"qformer_seed_{seed}.pth")
            mn_p = os.path.join(SEED_CKPT_DIR, f"metanet_seed_{seed}.pth")
        seed_ckpts[seed] = (
            torch.load(qf_p, map_location="cpu", weights_only=False),
            torch.load(mn_p, map_location="cpu", weights_only=False),
        )

    # Load saved 5-seed Locked Full-Test raw CSV so we can reuse exact Locked numbers where already computed
    saved_full_csv = os.path.join(FULL_OUT_DIR, "raw_all_seeds_full_test.csv")
    df_saved_locked = pd.read_csv(saved_full_csv) if os.path.exists(saved_full_csv) else pd.DataFrame()

    model = LightweightL10OnlyMeanPoolQFormer(device=device, tap_deep=10).to(device)
    meta_net = CleanMetaNet(use_shared=False, use_cos_in_gate=False, hidden_dim=128, dropout=0.15, temp=0.65).to(device)

    benchmarks = [
        # (ds_idx, label, saved_key_in_full_test, d_sp, final_step, max_step, mmode, pairs_df, also_run_naive_pku)
        (20, "PKU-AIGIQA-4K (800)",            None,                             pku_800,    20, 20, "srcc_plcc", None,          True),
        (5,  "HPDv2-Full (3539 / 7725 pairs)", "HPDv2-Full (3539 / 7725 pairs)", hpd_full,   15, 15, "pair_acc",  df_pairs_full, False),
        (4,  "HPDv2 (800) [Prompt-Coherent]",  "HPDv2 (800) [Prompt-Coherent]",  hpd_800,    15, 15, "pair_acc",  df_pairs_800,  False),
        (21, "AGIQA-3K (800, Qwen8B)",         None,                             a3k_qwen,   20, 20, "srcc_plcc", None,          False),
        (0,  "AGHI-QA (Full = 800)",           "AGHI-QA (Full = 800)",           aghi_full,  25, 25, "srcc_plcc", None,          False),
        (1,  "AGIQA-20K (Full = 1320)",        "AGIQA-20K (Full = 1320)",        a20k_full,  25, 25, "srcc_plcc", None,          False),
        (2,  "AGIQA-3K (Full = 800)",          "AGIQA-3K (Full = 800)",          a3k_pt1,    20, 20, "srcc_plcc", None,          False),
        (6,  "Q-Eval-Full (8566)",             "Q-Eval-Full (8566)",             qeval_full, 25, 25, "srcc_plcc", None,          False),
    ]

    raw_rows = []
    raw_csv_path = os.path.join(STUDY_DIR, "unified_solution_5seeds_raw.csv")

    for ds_idx, ds_label, saved_key, d_sp, fstep, mstep, mmode, pairs_df, run_naive in benchmarks:
        prepare_ordered_cache_arrays(d_sp)
        N_ds = len(d_sp["df"])
        prompts_all = d_sp["df"]["prompt"].fillna("").astype(str).tolist()
        print(f"\n==================== {ds_label} (N={N_ds}, Final=@{fstep}) ====================", flush=True)

        for seed in SEEDS:
            t_s = time.time()
            set_seed(seed)
            qf_sd, mn_sd = seed_ckpts[seed]
            model.load_state_dict(qf_sd)
            model.eval()
            meta_net.load_state_dict(mn_sd)
            meta_net.eval()

            tb = build_prompt_coherent_batches(model, d_sp, seed=seed, ds_idx=ds_idx, max_batch_size=64)
            s1_out = extract_stage1_features_pureret_full(model, d_sp, tb, merged_emb, galleries, device)

            pred_zs = s1_out["pred_zs"].numpy()
            s1_np = s1_out["S1_pt_gen"].numpy()
            y_ret_4 = s1_out["y_ret_ae50_full"]
            tp = s1_out["t_prompt"]
            vq = s1_out["v_qformer"]

            with torch.no_grad():
                w_list, yc_list = [], []
                for i0 in range(0, N_ds, 512):
                    wb, _, _, _, _, ycb = meta_net(tp[i0 : i0 + 512].to(device), vq[i0 : i0 + 512].to(device))
                    w_list.append(wb.cpu())
                    yc_list.append(ycb.cpu())
                w_cpu = torch.cat(w_list, dim=0)
                y_cos = torch.cat(yc_list, dim=0).numpy()

            y_ret_pure = (w_cpu * y_ret_4).sum(dim=-1).numpy()
            y_mg4 = (1.0 - ALPHA_COS) * y_ret_pure + ALPHA_COS * y_cos
            y_prior_locked = (0.50 * s1_np + 0.50 * y_mg4).astype(np.float32)

            uni = compute_unified_gates_and_prior(pred_zs, y_cos, s1_np, y_ret_pure, y_mg4)
            zs_m1, zs_m2 = eval_scores(mmode, d_sp, pairs_df, pred_zs)

            # Optional Naive Batching baseline on PKU to quantify exact batching vs VLM effect across 5 seeds
            naive_m1, naive_m2 = np.nan, np.nan
            if run_naive:
                tb_naive = build_naive_sequential_batches(model, d_sp, seed=seed, ds_idx=ds_idx, batch_size=64)
                _ = extract_stage1_features_pureret_full(model, d_sp, tb_naive, merged_emb, galleries, device)
                pure_nv = run_unified_or_locked_tta(
                    model, meta_net, tb_naive, N_ds, w_cpu, tp,
                    y_prior_locked, pred_zs, uni["y_cos_cal"], prompts_all, device,
                    w_d10=1.00, w_itc=0.20, w_pri=0.40, w_cos=0.15, w_rnk=0.00, max_step=mstep, lr=1e-3,
                )
                nv_fin = 0.75 * pure_nv[fstep] + 0.25 * y_prior_locked
                naive_m1, naive_m2 = eval_scores(mmode, d_sp, pairs_df, nv_fin)

            # 1. Locked Prompt-Coherent MARQ-TTA (reuse verified saved run if available, else compute)
            sub_lk = pd.DataFrame()
            if saved_key is not None and len(df_saved_locked) > 0:
                sub_lk = df_saved_locked[(df_saved_locked["dataset"] == saved_key) & (df_saved_locked["seed"] == seed)]

            if len(sub_lk) == 1:
                lk_m1 = float(sub_lk["final_m1"].iloc[0])
                lk_m2 = float(sub_lk["final_m2"].iloc[0]) if not pd.isna(sub_lk["final_m2"].iloc[0]) else np.nan
                lk_pure_m1 = float(sub_lk["pure_final_m1"].iloc[0])
            else:
                pure_lk = run_unified_or_locked_tta(
                    model, meta_net, tb, N_ds, w_cpu, tp,
                    y_prior_locked, pred_zs, uni["y_cos_cal"], prompts_all, device,
                    w_d10=1.00, w_itc=0.20, w_pri=0.40, w_cos=0.15, w_rnk=0.00, max_step=mstep, lr=1e-3,
                )
                lk_pure_m1, _ = eval_scores(mmode, d_sp, pairs_df, pure_lk[fstep])
                lk_fin = 0.75 * pure_lk[fstep] + 0.25 * y_prior_locked
                lk_m1, lk_m2 = eval_scores(mmode, d_sp, pairs_df, lk_fin)

            # 2. Unified Zero-Leakage Consensus-Gated MARQ-TTA
            if uni["is_exact_locked"]:
                # Mathematical identity: g_S1=1, g_ret=1, g_man=1 => identical loss weights, prior, and beta=0.25!
                un_pure_m1 = lk_pure_m1
                un_m1, un_m2 = lk_m1, lk_m2
            else:
                pure_un = run_unified_or_locked_tta(
                    model, meta_net, tb, N_ds, w_cpu, tp,
                    uni["y_prior_cons"], pred_zs, uni["y_cos_cal"], prompts_all, device,
                    w_d10=uni["w_d10"], w_itc=uni["w_itc"], w_pri=uni["w_pri"],
                    w_cos=uni["w_cos_tta"], w_rnk=uni["w_rnk"], max_step=mstep, lr=1e-3,
                )
                un_pure_m1, _ = eval_scores(mmode, d_sp, pairs_df, pure_un[fstep])
                un_fin = (1.0 - uni["beta_eff"]) * pure_un[fstep] + uni["beta_eff"] * uni["y_prior_cons"]
                un_m1, un_m2 = eval_scores(mmode, d_sp, pairs_df, un_fin)

            nv_str = f" | NaiveBatch={naive_m1:.4f} ({naive_m1 - zs_m1:+.4f})" if not np.isnan(naive_m1) else ""
            print(
                f"  [Seed {seed}] ZS={zs_m1:.4f}{nv_str} | Locked={lk_m1:.4f} ({lk_m1 - zs_m1:+.4f}) | "
                f"Unified={un_m1:.4f} ({un_m1 - zs_m1:+.4f}) [Pure={un_pure_m1:.4f}] | "
                f"gates=({uni['g_s1']:.2f},{uni['g_ret']:.2f},{uni['g_man']:.2f}, b={uni['beta_eff']:.2f}) [{time.time() - t_s:.1f}s]",
                flush=True,
            )

            raw_rows.append({
                "dataset": ds_label,
                "seed": seed,
                "metric_mode": mmode,
                "final_step": fstep,
                "zs_m1": zs_m1,
                "zs_m2": zs_m2 if mmode == "srcc_plcc" else np.nan,
                "naive_batch_m1": naive_m1,
                "naive_batch_m2": naive_m2,
                "locked_pure_m1": lk_pure_m1,
                "locked_m1": lk_m1,
                "locked_m2": lk_m2 if mmode == "srcc_plcc" else np.nan,
                "locked_gain_m1": lk_m1 - zs_m1,
                "unified_pure_m1": un_pure_m1,
                "unified_m1": un_m1,
                "unified_m2": un_m2 if mmode == "srcc_plcc" else np.nan,
                "unified_gain_m1": un_m1 - zs_m1,
                "unified_gain_m2": (un_m2 - zs_m2) if mmode == "srcc_plcc" else np.nan,
                "delta_unified_vs_locked": un_m1 - lk_m1,
                "g_s1": uni["g_s1"],
                "g_ret": uni["g_ret"],
                "g_man": uni["g_man"],
                "beta_eff": uni["beta_eff"],
                "is_exact_locked": uni["is_exact_locked"],
            })
            pd.DataFrame(raw_rows).to_csv(raw_csv_path, index=False)
            del tb

        d_sp.pop("_img_emb_ordered", None)
        d_sp.pop("_tgt_embs_ordered", None)
        torch.cuda.empty_cache()

    # Build 5-Seed Mean ± Std Summary Table
    df_raw = pd.DataFrame(raw_rows)
    sum_rows = []
    for _, ds_label, _, _, fstep, _, mmode, _, _ in benchmarks:
        sub = df_raw[df_raw["dataset"] == ds_label].sort_values("seed")
        if mmode == "srcc_plcc":
            zs_str = f"{sub['zs_m1'].mean():.4f}±{sub['zs_m1'].std(ddof=0):.4f} / {sub['zs_m2'].mean():.4f}±{sub['zs_m2'].std(ddof=0):.4f}"
            nv_str = (
                f"{sub['naive_batch_m1'].mean():.4f}±{sub['naive_batch_m1'].std(ddof=0):.4f} ({(sub['naive_batch_m1'] - sub['zs_m1']).mean():+.4f})"
                if not sub["naive_batch_m1"].isna().all()
                else "—"
            )
            lk_str = f"{sub['locked_m1'].mean():.4f}±{sub['locked_m1'].std(ddof=0):.4f} / {sub['locked_m2'].mean():.4f}±{sub['locked_m2'].std(ddof=0):.4f}"
            lkg_str = f"{sub['locked_gain_m1'].mean():+.4f}±{sub['locked_gain_m1'].std(ddof=0):.4f}"
            un_str = f"{sub['unified_m1'].mean():.4f}±{sub['unified_m1'].std(ddof=0):.4f} / {sub['unified_m2'].mean():.4f}±{sub['unified_m2'].std(ddof=0):.4f}"
            ung_str = f"{sub['unified_gain_m1'].mean():+.4f}±{sub['unified_gain_m1'].std(ddof=0):.4f} / {sub['unified_gain_m2'].mean():+.4f}±{sub['unified_gain_m2'].std(ddof=0):.4f}"
            dlt_str = f"{sub['delta_unified_vs_locked'].mean():+.4f}±{sub['delta_unified_vs_locked'].std(ddof=0):.4f}"
        else:
            zs_str = f"{sub['zs_m1'].mean():.2f}±{sub['zs_m1'].std(ddof=0):.2f}%"
            nv_str = "—"
            lk_str = f"{sub['locked_m1'].mean():.2f}±{sub['locked_m1'].std(ddof=0):.2f}%"
            lkg_str = f"{sub['locked_gain_m1'].mean():+.2f}±{sub['locked_gain_m1'].std(ddof=0):.2f}%"
            un_str = f"{sub['unified_m1'].mean():.2f}±{sub['unified_m1'].std(ddof=0):.2f}%"
            ung_str = f"{sub['unified_gain_m1'].mean():+.2f}±{sub['unified_gain_m1'].std(ddof=0):.2f}%"
            dlt_str = f"{sub['delta_unified_vs_locked'].mean():+.2f}±{sub['delta_unified_vs_locked'].std(ddof=0):.2f}%"

        sum_rows.append({
            "dataset": ds_label,
            "n_seeds": len(sub),
            "final_step": fstep,
            "zero_shot": zs_str,
            "naive_batch_locked": nv_str,
            "prompt_coherent_locked": lk_str,
            "locked_gain_vs_zs": lkg_str,
            "unified_consensus_tta": un_str,
            "unified_gain_vs_zs": ung_str,
            "unified_vs_locked": dlt_str,
            "gates_mean (S1/Ret/Man, beta)": (
                f"{sub['g_s1'].mean():.2f}/{sub['g_ret'].mean():.2f}/{sub['g_man'].mean():.2f} "
                f"(b={sub['beta_eff'].mean():.2f})"
            ),
        })

    df_sum = pd.DataFrame(sum_rows)
    sum_csv_path = os.path.join(STUDY_DIR, "unified_solution_5seeds_summary.csv")
    df_sum.to_csv(sum_csv_path, index=False)

    print("\n====================================================================================================", flush=True)
    print("✓ COMPLETED 5-SEED UNIFIED ZERO-LEAKAGE CONSENSUS-GATED MARQ-TTA SUMMARY:", flush=True)
    print("====================================================================================================", flush=True)
    print(df_sum.to_string(index=False), flush=True)
    print(f"\nElapsed: {(time.time() - t0)/60.0:.1f} min | Summary saved to: {sum_csv_path}", flush=True)


if __name__ == "__main__":
    main()
