#!/home/ovais/miniconda/envs/qwen_vl/bin/python
"""
Benchmark removing the Unimodal Text Regressor MOS (`S1_pt_gen` / `S_holistic`) from Stage 2 TTA
and using 100% Retrieval-Only Quality Priors across all 8 N=800 Splits:
  1. PKU-AIGIQA-4K (800)
  2. AGIQA-3K (800)       [Now 100% invariant to PT1 vs Qwen8B gen_answer!]
  3. AGIQA-20K (800)
  4. AGHI-QA (800)
  5. Q-Eval (800)
  6. HPDv2 (800)          [Including 1,691 preference pairs]
  7. RichHF-18K (800)
  8. EvalMI-Val (800)     [In-Distribution]

Compares 4 Stage-2 TTA configurations (25 steps, lr=1e-3, Query-Only 24,576 params, BS=64):
  - Old_Mix50_S1_MG4      : Reference baseline with S1 (`y_prior = 0.50 * S1 + 0.50 * y_MG4`)
  - R1_RetOnly_MG4        : Retrieval-Only w/ MetaNet calibration (`y_prior = y_MG4 = 0.92 * sum w_k y_ret_k + 0.08 * y_cos`, ZERO S1!)
  - R2_RetOnly_PureGal    : 100% Pure Gallery Retrieval (`y_prior = sum w_k y_ret_k`, ZERO S1 and ZERO y_cos in prior!)
  - R3_RetOnly_MG4_PlusGC : Retrieval-Only `y_MG4` + Group Contrastive & Rank Loss (`0.10 * L_GC + 0.20 * L_Rank`, ZERO S1!)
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
    EVALMI_VAL800_CACHE_PT,
    QEVAL_FULL_CACHE_PT,
    TARGET_N,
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
from run_llm_tta_benchmark_800 import compute_llm_gc_loss, compute_llm_rank_loss

EVAL_STEPS_LOG = (0, 1, 5, 10, 15, 20, 25)


def run_25step_tta_given_prior(
    model, meta_net, d_dict, tok_batches, w_cpu, y_prior_np, device, use_gc_rank=False, lr=1e-3
):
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
    y_inloop_t = torch.from_numpy(y_prior_np).float()

    for b in tok_batches:
        idxs_cpu = b["idxs"]
        img_emb = b["img_emb"].to(device, dtype=torch.float32, non_blocking=True)
        input_ids = b["input_ids"].to(device, non_blocking=True)
        mm_mask = b["mm_mask"].to(device, non_blocking=True)
        tgt_embs = b["tgt_embs"].to(device, non_blocking=True)
        has_emb = b["has_emb"].to(device, non_blocking=True)
        text_feat_fixed = b["text_feat_fixed"].to(device, non_blocking=True)

        w_b = w_cpu[idxs_cpu].to(device, non_blocking=True)
        y_inloop = y_inloop_t[idxs_cpu].to(device, non_blocking=True)
        tp_b = t_prompt_all[idxs_cpu].to(device, non_blocking=True)

        optimizer = torch.optim.AdamW(tta_params, lr=lr)
        for s in range(1, max_step + 1):
            optimizer.zero_grad()
            out = model.forward_cached_batch(
                img_emb, input_ids, mm_mask, need_l10=True, need_itc=True
            )
            pred_mm = out["pred_mm"]
            mm_mean = out["mm_mean"]
            mm_proj = out["mm_proj"]
            pred_l10 = out["pred_embs_l10"]

            if (s - 1) >= 1:
                pure_by_step[s - 1].append(pred_mm.detach().cpu())

            loss_d10 = compute_weighted_aux_cosine_loss(pred_l10, tgt_embs, has_emb, w_b)
            mm_norm = F.normalize(mm_proj, dim=-1)
            loss_itc = (1.0 - (mm_norm * text_feat_fixed).sum(dim=-1)).mean()
            loss_pri = F.mse_loss(pred_mm, y_inloop.detach())

            v_qf_live = F.normalize(mm_mean, dim=-1)
            _, _, _, _, _, y_cos_live = meta_net(tp_b, v_qf_live)
            loss_cos = F.mse_loss(y_cos_live, y_inloop.detach())

            loss = 1.00 * loss_d10 + 0.20 * loss_itc + 0.40 * loss_pri + 0.15 * loss_cos
            if use_gc_rank:
                loss_gc = compute_llm_gc_loss(mm_mean, y_inloop)
                loss_rk = compute_llm_rank_loss(pred_mm, y_inloop, margin=0.05)
                loss = loss + 0.10 * loss_gc + 0.20 * loss_rk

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

    # 1. PKU-AIGIQA-4K (800)
    pku_dir = "/home/ovais/QFormer_IQA_TTA/dataset/pku_aigiqa4k_800"
    df_pku = load_per_aspect_desc_df(
        pd.read_csv(os.path.join(pku_dir, "pku_800_PT1_normalized.csv")),
        "/home/ovais/QFormer_IQA_TTA/checkpoints/cross_dataset_4desc/PKU_AIGIQA4K_800_4desc.csv",
    )
    pku_emb = torch.load(os.path.join(pku_dir, "pku_800_ae50_embeddings.pt"), map_location="cpu", weights_only=False)
    d_pku = build_data_dict(df_pku, os.path.join(pku_dir, "images"), os.path.join(pku_dir, "pku_800_vit_cache.pt"), pku_emb, device)

    # 2. AGIQA-3K (800) [Using PT1 for Old_Mix50 reference; R1/R2/R3 do NOT use gen_answer at all!]
    a3k_dir = "/home/ovais/QFormer_IQA_TTA/dataset/a3k_800"
    df_a3k = pd.read_csv(os.path.join(a3k_dir, "a3k_800_PT1_normalized.csv"))
    df_a3k["gen_answer"] = df_a3k["pt1_gen_answer"]
    df_a3k = load_per_aspect_desc_df(
        df_a3k,
        "/home/ovais/QFormer_IQA_TTA/checkpoints/cross_dataset_4desc/A3K_800_4desc.csv",
    )
    a3k_emb = torch.load(os.path.join(a3k_dir, "a3k_800_ae50_embeddings.pt"), map_location="cpu", weights_only=False)
    d_a3k = build_data_dict(df_a3k, os.path.join(a3k_dir, "images"), os.path.join(a3k_dir, "a3k_800_vit_cache.pt"), a3k_emb, device)

    # 3. AGIQA-20K (800), AGHI-QA (800), EvalMI-Val (800)
    bundle = torch.load(EVALMI_METAGATE_BUNDLE_PT, map_location="cpu", weights_only=False)
    d_aghi = bundle["aghi_data"]
    a20k_1320 = bundle["a20k_data"]
    rng_a20k = np.random.RandomState(SEED)
    a20k_idx800 = np.sort(rng_a20k.choice(len(a20k_1320["df"]), size=TARGET_N, replace=False))
    d_a20k = subsample_cached_data_dict(a20k_1320, a20k_idx800, batch_size=64)
    d_evalmi_val = torch.load(EVALMI_VAL800_CACHE_PT, map_location="cpu", weights_only=False)

    # 4. Q-Eval (800)
    qeval_full = torch.load(QEVAL_FULL_CACHE_PT, map_location="cpu", weights_only=False)
    rng_qe = np.random.default_rng(SEED)
    qe_idx = np.sort(rng_qe.choice(len(qeval_full["df"]), size=800, replace=False))
    d_qeval = subsample_cached_data_dict(qeval_full, qe_idx, batch_size=64)

    # 5. HPDv2 (800)
    hpd_full = torch.load(HPD_FEATURES_CACHE_PT, map_location="cpu", weights_only=False)
    df_pairs_full = pd.read_csv(HPD_CSV)
    df_pairs_full.columns = df_pairs_full.columns.str.strip()
    d_hpd, df_pairs_hpd800 = prepare_hpd_800_split(hpd_full, df_pairs_full, seed=SEED)

    # 6. RichHF-18K (800)
    richhf_dir = "/home/ovais/QFormer_IQA_TTA/dataset/richhf_1k"
    df_rhf_1k = load_per_aspect_desc_df(
        pd.read_csv(os.path.join(richhf_dir, "richhf_1k_PT1_normalized.csv")),
        "/home/ovais/QFormer_IQA_TTA/checkpoints/cross_dataset_4desc/RichHF_1k_4desc.csv",
    )
    rhf_emb = torch.load(os.path.join(richhf_dir, "richhf_1k_ae50_embeddings.pt"), map_location="cpu", weights_only=False)
    rng_rhf = np.random.RandomState(SEED)
    rhf_idx800 = np.sort(rng_rhf.choice(len(df_rhf_1k), size=800, replace=False))
    df_rhf_800 = df_rhf_1k.iloc[rhf_idx800].reset_index(drop=True)
    d_rhf = build_data_dict(df_rhf_800, os.path.join(richhf_dir, "images"), os.path.join(richhf_dir, "richhf_1k_vit_cache.pt"), rhf_emb, device)

    emb_evalmi = torch.load(EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    emb_cross = torch.load(CROSS_EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    merged_emb = {**emb_evalmi, **emb_cross, **pku_emb, **a3k_emb, **rhf_emb}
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
        ("PKU-AIGIQA-4K (800)", d_pku),
        ("AGIQA-3K (800)", d_a3k),
        ("AGIQA-20K (800)", d_a20k),
        ("AGHI-QA (800)", d_aghi),
        ("Q-Eval (800)", d_qeval),
        ("HPDv2 (800)", d_hpd),
        ("RichHF-18K (800)", d_rhf),
        ("EvalMI-Val (800)", d_evalmi_val),
    ]

    print("\n================ RETRIEVAL-ONLY PRIOR (NO S1 UNIMODAL TEXT REGRESSOR) BENCHMARK (8x800, 25 STEPS) ================", flush=True)
    rows = []

    for ds_name, d_sp in datasets:
        tok_sp = pretokenize_split_batches(model, d_sp)
        is_id = ds_name == "EvalMI-Val (800)"
        extract_stage1_features_pureret(model, d_sp, tok_sp, merged_emb, galleries, device, mask_self=is_id)

        s1_np = d_sp["S1_pt_gen"].numpy()
        y_ret_4 = d_sp["y_ret_ae50_full"]
        with torch.no_grad():
            w_dev, _, _, _, _, y_cos_dev = meta_net(
                d_sp["t_prompt"].to(device), d_sp["v_qformer"].to(device)
            )
            w_cpu = w_dev.cpu()
            y_cos_np = y_cos_dev.cpu().numpy()

        y_ret_pure_np = (w_cpu * y_ret_4).sum(dim=-1).numpy()
        y_mg4_np = (1.0 - ALPHA_COS) * y_ret_pure_np + ALPHA_COS * y_cos_np
        y_old_mix_np = 0.50 * s1_np + 0.50 * y_mg4_np

        gt_np = d_sp["gt"].numpy()
        zs_np = d_sp["pred_zs"].numpy()
        zs_s, zs_p = compute_srcc_plcc(zs_np, gt_np)
        s1_s, s1_p = compute_srcc_plcc(s1_np, gt_np)
        ret_s, ret_p = compute_srcc_plcc(y_ret_pure_np, gt_np)
        mg4_s, mg4_p = compute_srcc_plcc(y_mg4_np, gt_np)
        old_s, old_p = compute_srcc_plcc(y_old_mix_np, gt_np)

        if ds_name == "HPDv2 (800)":
            img_names_800 = d_sp["df"]["image_name"].astype(str).tolist()
            prompts_800 = d_sp["df"]["prompt"].astype(str).tolist()
            make_map_800 = lambda vals: {(img_names_800[i], prompts_800[i]): float(vals[i]) for i in range(len(img_names_800))}
            hp_zs = evaluate_pairs(df_pairs_hpd800, make_map_800(zs_np))
            print(
                f"\n==================== {ds_name} | ZS: {zs_s:.4f}/{zs_p:.4f} (PairAcc={hp_zs['pair_acc']:.2f}%) | "
                f"S1: {s1_s:.4f} | PureGal: {ret_s:.4f} | MG4(RetOnly): {mg4_s:.4f}/{mg4_p:.4f} | OldMix(S1+MG4): {old_s:.4f}/{old_p:.4f} ====================",
                flush=True,
            )
        else:
            print(
                f"\n==================== {ds_name} | ZS: {zs_s:.4f}/{zs_p:.4f} | "
                f"S1: {s1_s:.4f} | PureGal: {ret_s:.4f} | MG4(RetOnly): {mg4_s:.4f}/{mg4_p:.4f} | OldMix(S1+MG4): {old_s:.4f}/{old_p:.4f} ====================",
                flush=True,
            )

        configs = [
            ("Old_Mix50_S1_MG4", y_old_mix_np, False),
            ("R1_RetOnly_MG4", y_mg4_np, False),
            ("R2_RetOnly_PureGal", y_ret_pure_np, False),
            ("R3_RetOnly_MG4_PlusGC", y_mg4_np, True),
        ]

        for m_name, prior_vec, use_gc in configs:
            t_m = time.time()
            pure_dict = run_25step_tta_given_prior(
                model, meta_net, d_sp, tok_sp, w_cpu, prior_vec, device, use_gc_rank=use_gc, lr=1e-3
            )
            pri_s, pri_p = compute_srcc_plcc(prior_vec, gt_np)

            best_pure_s, best_pure_p, best_pure_st = zs_s, zs_p, 0
            best_b25_s, best_b25_p, best_b25_st = -1e9, -1e9, 0

            for st in range(0, 26):
                p_pure = zs_np if st == 0 else pure_dict[st]
                p_b15 = 0.85 * p_pure + 0.15 * prior_vec
                p_b20 = 0.80 * p_pure + 0.20 * prior_vec
                p_b25 = 0.75 * p_pure + 0.25 * prior_vec

                ps, pp = compute_srcc_plcc(p_pure, gt_np)
                b15s, b15p = compute_srcc_plcc(p_b15, gt_np)
                b20s, b20p = compute_srcc_plcc(p_b20, gt_np)
                b25s, b25p = compute_srcc_plcc(p_b25, gt_np)

                if st >= 1 and ps > best_pure_s:
                    best_pure_s, best_pure_p, best_pure_st = ps, pp, st
                if b25s > best_b25_s:
                    best_b25_s, best_b25_p, best_b25_st = b25s, b25p, st

                rows.append({
                    "dataset": ds_name,
                    "method": m_name,
                    "step": st,
                    "zs_srcc": round(zs_s, 4),
                    "zs_plcc": round(zs_p, 4),
                    "s1_srcc": round(s1_s, 4),
                    "prior_srcc": round(pri_s, 4),
                    "prior_plcc": round(pri_p, 4),
                    "pure_srcc": round(ps, 4),
                    "pure_plcc": round(pp, 4),
                    "beta15_srcc": round(b15s, 4),
                    "beta15_plcc": round(b15p, 4),
                    "beta20_srcc": round(b20s, 4),
                    "beta20_plcc": round(b20p, 4),
                    "beta25_srcc": round(b25s, 4),
                    "beta25_plcc": round(b25p, 4),
                })

            p5_s, p5_p = compute_srcc_plcc(pure_dict[5], gt_np)
            p10_s, p10_p = compute_srcc_plcc(pure_dict[10], gt_np)
            p15_s, p15_p = compute_srcc_plcc(pure_dict[15], gt_np)
            p25_s, p25_p = compute_srcc_plcc(pure_dict[25], gt_np)

            b15_05_s, _ = compute_srcc_plcc(0.75 * pure_dict[5] + 0.25 * prior_vec, gt_np)
            b25_15_s, b25_15_p = compute_srcc_plcc(0.75 * pure_dict[15] + 0.25 * prior_vec, gt_np)
            b25_25_s, b25_25_p = compute_srcc_plcc(0.75 * pure_dict[25] + 0.25 * prior_vec, gt_np)

            extra_str = ""
            if ds_name == "HPDv2 (800)":
                hp_p15 = evaluate_pairs(df_pairs_hpd800, make_map_800(pure_dict[15]))
                hp_b15 = evaluate_pairs(df_pairs_hpd800, make_map_800(0.85 * pure_dict[15] + 0.15 * prior_vec))
                hp_p25 = evaluate_pairs(df_pairs_hpd800, make_map_800(pure_dict[25]))
                hp_b25 = evaluate_pairs(df_pairs_hpd800, make_map_800(0.85 * pure_dict[25] + 0.15 * prior_vec))
                extra_str = (
                    f" | @S15 PairAcc(Pure/b.15)={hp_p15['pair_acc']:.2f}%/{hp_b15['pair_acc']:.2f}%"
                    f" | @S25 PairAcc(Pure/b.15)={hp_p25['pair_acc']:.2f}%/{hp_b25['pair_acc']:.2f}%"
                )

            print(
                f"  {m_name:<22} ({time.time()-t_m:4.1f}s) | Prior={pri_s:.4f} | "
                f"Pure @S05:{p5_s:.4f} @S10:{p10_s:.4f} @S15:{p15_s:.4f}/{p15_p:.4f} @S25:{p25_s:.4f}/{p25_p:.4f} (dS25={p25_s-zs_s:+.4f}) | "
                f"b=.25 @S05:{b15_05_s:.4f} @S15:{b25_15_s:.4f}/{b25_15_p:.4f} @S25:{b25_25_s:.4f}/{b25_25_p:.4f} (dS25={b25_25_s-zs_s:+.4f}){extra_str}",
                flush=True,
            )

    out_csv = os.path.join(OUT_DIR, "retrieval_only_prior_tta_800_results.csv")
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"\n✓ Saved Retrieval-Only Prior TTA results (8 datasets x 4 configs) in {time.time() - t0:.1f}s -> {out_csv}", flush=True)


if __name__ == "__main__":
    main()
