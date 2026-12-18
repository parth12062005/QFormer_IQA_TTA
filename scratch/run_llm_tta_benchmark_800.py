#!/home/ovais/miniconda/envs/qwen_vl/bin/python
"""
Benchmark of LLM-TTA (Bashir et al., ACM MM 2025) vs. MARQ-TTA and MARQ-TTA + LLM-TTA
across N = 800 per dataset:
  1. AGIQA-3K (800) [PT1 + Llama-11B]
  2. AGHI-QA (800)
  3. Q-Eval (800)
  4. HPDv2 (800)

Evaluates 5 methods (25 steps, lr = 1e-3, Query-Only, BS = 64):
  - M1_LLM_TTA_PureGC_Holistic   : Pure LLM-TTA Group Contrastive (clustered by holistic VLM S1)
  - M2_LLM_TTA_GCRank_Holistic   : LLM-TTA Group Contrastive + Cluster Rank Loss (guided by VLM S1)
  - M3_LLM_TTA_GCRank_MARQPrior  : LLM-TTA Group Contrastive + Cluster Rank Loss (guided by MARQ Prior)
  - M4_MARQ_TTA_Baseline         : Locked 4-Loss MARQ-TTA
  - M5_MARQ_Plus_LLM_TTA         : 4-Loss MARQ-TTA + 0.10 * L_LLM-GC + 0.20 * L_LLM-Rank
"""

import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import sys
import time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/scratch")
from train_qformer_best_of_all_v2 import (
    compute_srcc_plcc,
    EMBEDDINGS_PT,
    CROSS_EMBEDDINGS_PT,
    OUT_DIR,
)
from train_eval_4aspect_metagate import load_per_aspect_desc_df
from train_eval_metanet_full3k_ae50_softmax import (
    GALLERY_CACHE_PT,
    EVALMI_METAGATE_BUNDLE_PT,
    HPD_FEATURES_CACHE_PT,
    SEED,
    set_seed,
)
from eval_hpd_benchmark import HPD_CSV, evaluate_pairs
from eval_balanced_800_all_datasets import (
    QEVAL_FULL_CACHE_PT,
    subsample_cached_data_dict,
    prepare_hpd_800_split,
)
from ablation_clean_384d_unshared_metanet import CleanMetaNet
from run_pipeline_a_sequential_l10only_meanpool import (
    L10OnlyMeanPoolQFormer,
    pretokenize_split_batches,
    compute_weighted_aux_cosine_loss,
)
from run_clean_constant_beta_pureret_no_ycos_384d_tta import extract_stage1_features_pureret
from run_clean_constant_beta_pureret_with_ycos_384d_tta import ALPHA_COS
from run_a3k_and_pku_800_marq_tta import build_data_dict

METHODS = (
    "M1_LLM_TTA_PureGC_Holistic",
    "M2_LLM_TTA_GCRank_Holistic",
    "M3_LLM_TTA_GCRank_MARQPrior",
    "M4_MARQ_TTA_Baseline",
    "M5_MARQ_Plus_LLM_TTA",
)
KEY_STEPS = (0, 1, 3, 5, 10, 15, 20, 25)


def compute_llm_gc_loss(feats, cluster_scores, temperature=0.5):
    """
    Exact vectorized implementation of LLMTTALoss (Bashir et al., ACM MM 2025 / losses.py L515-591):
    Splits batch into high-quality C1 (top 50% by LLM score) and low-quality C2 (bottom 50% by LLM score),
    pulling within-cluster representations together and pushing cross-cluster representations apart.
    """
    B = feats.size(0)
    half = B // 2
    if half < 2:
        return torch.tensor(0.0, device=feats.device, requires_grad=True)

    sorted_idx = torch.argsort(cluster_scores, descending=True)
    c1_idx = sorted_idx[:half]
    c2_idx = sorted_idx[half:]

    z1 = F.normalize(feats[c1_idx], dim=-1)
    z2 = F.normalize(feats[c2_idx], dim=-1)
    n1, n2 = z1.size(0), z2.size(0)

    sim_11 = torch.mm(z1, z1.t()) / temperature
    sim_12 = torch.mm(z1, z2.t()) / temperature
    neg_sum_1 = torch.sum(torch.exp(sim_12), dim=1, keepdim=True)
    mask_1 = ~torch.eye(n1, dtype=torch.bool, device=feats.device)
    loss_1 = -torch.log(torch.exp(sim_11) / (neg_sum_1 + 1e-8) + 1e-12)[mask_1].sum()
    cnt_1 = n1 * (n1 - 1)

    sim_22 = torch.mm(z2, z2.t()) / temperature
    sim_21 = torch.mm(z2, z1.t()) / temperature
    neg_sum_2 = torch.sum(torch.exp(sim_21), dim=1, keepdim=True)
    mask_2 = ~torch.eye(n2, dtype=torch.bool, device=feats.device)
    loss_2 = -torch.log(torch.exp(sim_22) / (neg_sum_2 + 1e-8) + 1e-12)[mask_2].sum()
    cnt_2 = n2 * (n2 - 1)

    return (loss_1 + loss_2) / float(cnt_1 + cnt_2)


def compute_llm_rank_loss(pred_mm, cluster_scores, margin=0.05):
    """
    Enforces that high-quality cluster C1 receives higher predicted scores than low-quality cluster C2,
    plus pairwise ordinal alignment within the batch according to LLM rankings.
    """
    B = pred_mm.size(0)
    half = B // 2
    if half < 1:
        return torch.tensor(0.0, device=pred_mm.device, requires_grad=True)
    sorted_idx = torch.argsort(cluster_scores, descending=True)
    p_high = pred_mm[sorted_idx[:half]].unsqueeze(1)
    p_low = pred_mm[sorted_idx[half:]].unsqueeze(0)
    return F.relu(margin - (p_high - p_low)).mean()


def run_method_25step_tta(model, meta_net, d_dict, tok_batches, w_cpu, s1_np, y_prior_np, device, method_name, lr=1e-3):
    max_step = 25
    for p in meta_net.parameters():
        p.requires_grad_(False)
    meta_net.eval()

    for p in model.parameters():
        p.requires_grad_(False)
    model.model.query_tokens.requires_grad_(True)
    model.eval()

    tta_params = [model.model.query_tokens]
    q_snap = model.model.query_tokens.detach().clone()

    pure_by_step = {s: [] for s in range(1, max_step + 1)}
    t_prompt_all = d_dict["t_prompt"]
    s1_t = torch.from_numpy(s1_np).float()
    y_inloop_t = torch.from_numpy(y_prior_np).float()

    need_marq = method_name in ("M4_MARQ_TTA_Baseline", "M5_MARQ_Plus_LLM_TTA")

    for b in tok_batches:
        idxs_cpu = b["idxs"]
        img_emb = b["img_emb"].to(device, dtype=torch.float32, non_blocking=True)
        input_ids = b["input_ids"].to(device, non_blocking=True)
        mm_mask = b["mm_mask"].to(device, non_blocking=True)
        tgt_embs = b["tgt_embs"].to(device, non_blocking=True)
        has_emb = b["has_emb"].to(device, non_blocking=True)
        text_feat_fixed = b["text_feat_fixed"].to(device, non_blocking=True)

        w_b = w_cpu[idxs_cpu].to(device, non_blocking=True)
        s1_b = s1_t[idxs_cpu].to(device, non_blocking=True)
        y_inloop = y_inloop_t[idxs_cpu].to(device, non_blocking=True)
        tp_b = t_prompt_all[idxs_cpu].to(device, non_blocking=True)

        optimizer = torch.optim.AdamW(tta_params, lr=lr)
        for s in range(1, max_step + 1):
            optimizer.zero_grad()
            out = model.forward_cached_batch(
                img_emb, input_ids, mm_mask, need_l10=need_marq, need_itc=need_marq
            )
            pred_mm = out["pred_mm"]
            mm_mean = out["mm_mean"]

            if (s - 1) >= 1:
                pure_by_step[s - 1].append(pred_mm.detach().cpu())

            if method_name == "M1_LLM_TTA_PureGC_Holistic":
                loss = compute_llm_gc_loss(mm_mean, s1_b)
            elif method_name == "M2_LLM_TTA_GCRank_Holistic":
                loss_gc = compute_llm_gc_loss(mm_mean, s1_b)
                loss_rk = compute_llm_rank_loss(pred_mm, s1_b, margin=0.05)
                loss = 1.00 * loss_gc + 0.50 * loss_rk
            elif method_name == "M3_LLM_TTA_GCRank_MARQPrior":
                loss_gc = compute_llm_gc_loss(mm_mean, y_inloop)
                loss_rk = compute_llm_rank_loss(pred_mm, y_inloop, margin=0.05)
                loss = 1.00 * loss_gc + 0.50 * loss_rk
            elif method_name == "M4_MARQ_TTA_Baseline":
                mm_proj = out["mm_proj"]
                pred_l10 = out["pred_embs_l10"]
                loss_d10 = compute_weighted_aux_cosine_loss(pred_l10, tgt_embs, has_emb, w_b)
                mm_norm = F.normalize(mm_proj, dim=-1)
                loss_itc = (1.0 - (mm_norm * text_feat_fixed).sum(dim=-1)).mean()
                loss_pri = F.mse_loss(pred_mm, y_inloop.detach())
                v_qf_live = F.normalize(mm_mean, dim=-1)
                _, _, _, _, _, y_cos_live = meta_net(tp_b, v_qf_live)
                loss_cos = F.mse_loss(y_cos_live, y_inloop.detach())
                loss = 1.00 * loss_d10 + 0.20 * loss_itc + 0.40 * loss_pri + 0.15 * loss_cos
            elif method_name == "M5_MARQ_Plus_LLM_TTA":
                mm_proj = out["mm_proj"]
                pred_l10 = out["pred_embs_l10"]
                loss_d10 = compute_weighted_aux_cosine_loss(pred_l10, tgt_embs, has_emb, w_b)
                mm_norm = F.normalize(mm_proj, dim=-1)
                loss_itc = (1.0 - (mm_norm * text_feat_fixed).sum(dim=-1)).mean()
                loss_pri = F.mse_loss(pred_mm, y_inloop.detach())
                v_qf_live = F.normalize(mm_mean, dim=-1)
                _, _, _, _, _, y_cos_live = meta_net(tp_b, v_qf_live)
                loss_cos = F.mse_loss(y_cos_live, y_inloop.detach())
                loss_gc = compute_llm_gc_loss(mm_mean, y_inloop)
                loss_rk = compute_llm_rank_loss(pred_mm, y_inloop, margin=0.05)
                loss = (
                    1.00 * loss_d10
                    + 0.20 * loss_itc
                    + 0.40 * loss_pri
                    + 0.15 * loss_cos
                    + 0.10 * loss_gc
                    + 0.20 * loss_rk
                )

            loss.backward()
            optimizer.step()

        with torch.no_grad():
            out_end = model.forward_cached_batch(
                img_emb, input_ids, mm_mask, need_l10=False, need_itc=False
            )
            pure_by_step[max_step].append(out_end["pred_mm"].cpu())
            model.model.query_tokens.copy_(q_snap)

    pure_np_by_step = {s: torch.cat(pure_by_step[s]).numpy() for s in range(1, max_step + 1)}
    return pure_np_by_step


def main():
    t0 = time.time()
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}", flush=True)

    # 1. Load AGIQA-3K (800, PT1 + Llama11B)
    a3k_dir = "/home/ovais/QFormer_IQA_TTA/dataset/a3k_800"
    a3k_pt1_csv = os.path.join(a3k_dir, "a3k_800_PT1_normalized.csv")
    a3k_4desc_csv = "/home/ovais/QFormer_IQA_TTA/checkpoints/cross_dataset_4desc/A3K_800_4desc.csv"
    df_a3k = pd.read_csv(a3k_pt1_csv)
    df_a3k["gen_answer"] = df_a3k["pt1_gen_answer"]
    df_a3k = load_per_aspect_desc_df(df_a3k, a3k_4desc_csv)
    a3k_emb = torch.load(os.path.join(a3k_dir, "a3k_800_ae50_embeddings.pt"), map_location="cpu", weights_only=False)
    d_a3k = build_data_dict(df_a3k, os.path.join(a3k_dir, "images"), os.path.join(a3k_dir, "a3k_800_vit_cache.pt"), a3k_emb, device)

    # 2. Load AGHI-QA (800)
    bundle = torch.load(EVALMI_METAGATE_BUNDLE_PT, map_location="cpu", weights_only=False)
    d_aghi = bundle["aghi_data"]

    # 3. Load Q-Eval (800)
    qeval_full = torch.load(QEVAL_FULL_CACHE_PT, map_location="cpu", weights_only=False)
    rng_qe = np.random.default_rng(SEED)
    qe_idx = np.sort(rng_qe.choice(len(qeval_full["df"]), size=800, replace=False))
    d_qeval = subsample_cached_data_dict(qeval_full, qe_idx, batch_size=64)

    # 4. Load HPDv2 (800)
    hpd_full = torch.load(HPD_FEATURES_CACHE_PT, map_location="cpu", weights_only=False)
    df_pairs_full = pd.read_csv(HPD_CSV)
    df_pairs_full.columns = df_pairs_full.columns.str.strip()
    d_hpd, df_pairs_hpd800 = prepare_hpd_800_split(hpd_full, df_pairs_full, seed=SEED)

    emb_evalmi = torch.load(EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    emb_cross = torch.load(CROSS_EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    merged_emb = {**emb_evalmi, **emb_cross, **a3k_emb}
    galleries = torch.load(GALLERY_CACHE_PT, map_location=device, weights_only=False)

    qf_seq_ckpt = os.path.join(OUT_DIR, "qformer_l10only_meanpool_seq.pth")
    model = L10OnlyMeanPoolQFormer(device=device, tap_deep=10).to(device)
    model.load_state_dict(torch.load(qf_seq_ckpt, map_location=device, weights_only=False))
    model.eval()

    meta_ckpt = os.path.join(OUT_DIR, "metanet_clean_pureret_with_ycos_384d.pth")
    meta_net = CleanMetaNet(use_shared=False, use_cos_in_gate=False, hidden_dim=128, dropout=0.15, temp=0.65).to(device)
    meta_net.load_state_dict(torch.load(meta_ckpt, map_location=device, weights_only=False))
    meta_net.eval()

    datasets = [
        ("AGIQA-3K (800)", d_a3k),
        ("AGHI-QA (800)", d_aghi),
        ("Q-Eval (800)", d_qeval),
        ("HPDv2 (800)", d_hpd),
    ]

    print("\n================ LLM-TTA (Bashir et al.) vs. MARQ-TTA BENCHMARK (N=800, 25 STEPS, LR=1e-3) ================", flush=True)
    rows = []
    for ds_name, d_sp in datasets:
        tok_sp = pretokenize_split_batches(model, d_sp)
        extract_stage1_features_pureret(model, d_sp, tok_sp, merged_emb, galleries, device, mask_self=False)

        s1_np = d_sp["S1_pt_gen"].numpy()
        y_ret_4 = d_sp["y_ret_ae50_full"]
        with torch.no_grad():
            w_dev, _, _, _, _, y_cos_dev = meta_net(
                d_sp["t_prompt"].to(device), d_sp["v_qformer"].to(device)
            )
            w_cpu = w_dev.cpu()
            y_cos_np = y_cos_dev.cpu().numpy()

        y_ret_gated_np = (w_cpu * y_ret_4).sum(dim=-1).numpy()
        y_mg4_np = (1.0 - ALPHA_COS) * y_ret_gated_np + ALPHA_COS * y_cos_np
        y_pri_np = 0.50 * s1_np + 0.50 * y_mg4_np

        gt_np = d_sp["gt"].numpy()
        zs_np = d_sp["pred_zs"].numpy()
        zs_s, zs_p = compute_srcc_plcc(zs_np, gt_np)
        s1_s, s1_p = compute_srcc_plcc(s1_np, gt_np)
        pri_s, pri_p = compute_srcc_plcc(y_pri_np, gt_np)

        if ds_name == "HPDv2 (800)":
            img_names_800 = d_sp["df"]["image_name"].astype(str).tolist()
            prompts_800 = d_sp["df"]["prompt"].astype(str).tolist()
            make_map_800 = lambda vals: {(img_names_800[i], prompts_800[i]): float(vals[i]) for i in range(len(img_names_800))}
            hp_zs = evaluate_pairs(df_pairs_hpd800, make_map_800(zs_np))
            print(f"\n==================== {ds_name} | ZS: {zs_s:.4f}/{zs_p:.4f} (PairAcc={hp_zs['pair_acc']:.2f}%, Hard={hp_zs['hard_acc']:.2f}%) | S1: {s1_s:.4f}/{s1_p:.4f} | Prior: {pri_s:.4f}/{pri_p:.4f} ====================", flush=True)
        else:
            print(f"\n==================== {ds_name} | ZS: {zs_s:.4f}/{zs_p:.4f} | S1: {s1_s:.4f}/{s1_p:.4f} | Prior: {pri_s:.4f}/{pri_p:.4f} ====================", flush=True)

        for m_name in METHODS:
            t_m = time.time()
            pure_dict = run_method_25step_tta(
                model, meta_net, d_sp, tok_sp, w_cpu, s1_np, y_pri_np, device, method_name=m_name, lr=1e-3
            )

            best_pure_s, best_pure_p, best_pure_st = -1e9, -1e9, 0
            best_tta_s, best_tta_p, best_tta_st = -1e9, -1e9, 0
            for st in range(1, 26):
                p_pure = pure_dict[st]
                p_tta = 0.75 * p_pure + 0.25 * y_pri_np
                ps, pp = compute_srcc_plcc(p_pure, gt_np)
                ts, tp = compute_srcc_plcc(p_tta, gt_np)
                if ps > best_pure_s:
                    best_pure_s, best_pure_p, best_pure_st = ps, pp, st
                if ts > best_tta_s:
                    best_tta_s, best_tta_p, best_tta_st = ts, tp, st

                rows.append({
                    "dataset": ds_name,
                    "method": m_name,
                    "step": st,
                    "zs_srcc": zs_s,
                    "zs_plcc": zs_p,
                    "pure_srcc": ps,
                    "pure_plcc": pp,
                    "blended_srcc": ts,
                    "blended_plcc": tp,
                })

            p5_s, p5_p = compute_srcc_plcc(pure_dict[5], gt_np)
            p10_s, p10_p = compute_srcc_plcc(pure_dict[10], gt_np)
            p15_s, p15_p = compute_srcc_plcc(pure_dict[15], gt_np)
            p25_s, p25_p = compute_srcc_plcc(pure_dict[25], gt_np)

            b15 = 0.75 * pure_dict[15] + 0.25 * y_pri_np
            b25 = 0.75 * pure_dict[25] + 0.25 * y_pri_np
            b15_s, b15_p = compute_srcc_plcc(b15, gt_np)
            b25_s, b25_p = compute_srcc_plcc(b25, gt_np)

            extra_str = ""
            if ds_name == "HPDv2 (800)":
                hp_p15 = evaluate_pairs(df_pairs_hpd800, make_map_800(pure_dict[15]))
                hp_b15 = evaluate_pairs(df_pairs_hpd800, make_map_800(b15))
                hp_p25 = evaluate_pairs(df_pairs_hpd800, make_map_800(pure_dict[25]))
                hp_b25 = evaluate_pairs(df_pairs_hpd800, make_map_800(b25))
                extra_str = (
                    f" | @S15 PairAcc(Pure/Blend)={hp_p15['pair_acc']:.2f}%/{hp_b15['pair_acc']:.2f}% "
                    f"| @S25 PairAcc(Pure/Blend)={hp_p25['pair_acc']:.2f}%/{hp_b25['pair_acc']:.2f}%"
                )

            print(
                f"  {m_name:<28} ({time.time()-t_m:4.1f}s) | "
                f"Pure @S05:{p5_s:.4f} @S10:{p10_s:.4f} @S15:{p15_s:.4f}/{p15_p:.4f} @S25:{p25_s:.4f}/{p25_p:.4f} (PeakPure={best_pure_s:.4f}@S{best_pure_st:02d}) | "
                f"Blend @S15:{b15_s:.4f}/{b15_p:.4f} @S25:{b25_s:.4f}/{b25_p:.4f}{extra_str}",
                flush=True,
            )

    out_csv = os.path.join(OUT_DIR, "llm_tta_vs_marq_tta_800_results.csv")
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"\n✓ Finished LLM-TTA benchmark in {time.time() - t0:.1f}s -> {out_csv}", flush=True)


if __name__ == "__main__":
    main()
