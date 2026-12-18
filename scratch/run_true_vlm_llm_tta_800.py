#!/home/ovais/miniconda/envs/qwen_vl/bin/python
"""
True On-Board VLM LLM-TTA Benchmark (Bashir et al., ACM MM 2025) across N = 800 per dataset:
  1. AGIQA-3K (800)
  2. AGHI-QA (800)
  3. Q-Eval (800)
  4. HPDv2 (800)

Stage 1: Direct VLM Next-Token Logit Score Extraction (no text description, no Stage-1 prior):
  Prompts on-board VLMs (Qwen2-VL-7B-Instruct and Qwen3-VL-8B-Instruct) with:
    "The quality of the image is"
  and extracts next-token logits for:
    - 2-Level Binary ("good" vs "poor"): sigmoid(LogSumExp(good) - LogSumExp(poor)) [Exact precompute_qwen_scores.py]
    - 5-Level ITU ("excellent"=5, "good"=4, "fair"=3, "poor"=2, "bad"=1): expected softmax rating

Stage 2: 25-Step Episodic TTA (lr = 1e-3, BS = 8) comparing:
  - L1_True_LLM_TTA_Qwen2VL_2lvl_GC   : Pure LLM-TTA GC clustered by Qwen2-VL-7B (good/poor logits)
  - L2_True_LLM_TTA_Qwen2VL_5lvl_GC   : Pure LLM-TTA GC clustered by Qwen2-VL-7B (5-level ITU logits)
  - L3_True_LLM_TTA_Qwen2VL_GCRank    : LLM-TTA GC + Rank clustered by Qwen2-VL-7B logits
  - L4_True_LLM_TTA_Qwen3VL_2lvl_GC   : Pure LLM-TTA GC clustered by Qwen3-VL-8B (good/poor logits)
  - L5_True_LLM_TTA_Qwen3VL_5lvl_GC   : Pure LLM-TTA GC clustered by Qwen3-VL-8B (5-level ITU logits)
  - L6_MARQ_Prior_GC                  : Group Contrastive + Rank clustered by our Stage-1 MARQ Prior
  - L7_MARQ_TTA_Baseline              : Our Locked 4-Loss MARQ-TTA
  - L8_MARQ_Plus_True_LLM_TTA         : 4-Loss MARQ-TTA + True LLM-TTA (direct VLM logits)
"""

import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import gc
import sys
import time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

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
from run_llm_tta_benchmark_800 import compute_llm_gc_loss, compute_llm_rank_loss

VLM_SCORE_CACHE_PT = os.path.join(OUT_DIR, "true_vlm_direct_scores_800.pt")


def get_dataset_image_paths():
    """Return dict mapping dataset_name -> (list of 800 image_paths, gt_np)."""
    # 1. AGIQA-3K (800)
    a3k_dir = "/home/ovais/QFormer_IQA_TTA/dataset/a3k_800"
    df_a3k = pd.read_csv(os.path.join(a3k_dir, "a3k_800_PT1_normalized.csv"))
    a3k_paths = [os.path.join(a3k_dir, "images", str(x)) for x in df_a3k["image_name"]]
    a3k_gt = df_a3k["gt_score"].to_numpy(dtype=np.float32)

    # 2. AGHI-QA (800)
    bundle = torch.load(EVALMI_METAGATE_BUNDLE_PT, map_location="cpu", weights_only=False)
    df_aghi = bundle["aghi_data"]["df"]
    aghi_root = "/home/ovais/dataset_extract/AGHI-QA/images/images"
    aghi_paths = [os.path.join(aghi_root, str(x)) for x in df_aghi["image_name"]]
    aghi_gt = bundle["aghi_data"]["gt"].numpy()

    # 3. Q-Eval (800)
    qeval_full = torch.load(QEVAL_FULL_CACHE_PT, map_location="cpu", weights_only=False)
    rng_qe = np.random.default_rng(SEED)
    qe_idx = np.sort(rng_qe.choice(len(qeval_full["df"]), size=800, replace=False))
    df_qe = qeval_full["df"].iloc[qe_idx].reset_index(drop=True)
    qe_root = "/home/ovais/QFormer_IQA_TTA/remote_mirror/media/parth/021f75bf-bae8-49ef-86a5-28ca19171835/parth/dataset/Q-Eval-100K"
    qe_paths = []
    for x in df_qe["image_name"]:
        p1 = os.path.join(qe_root, str(x))
        p2 = os.path.join(qe_root, "test", str(x))
        qe_paths.append(p1 if os.path.exists(p1) else p2)
    qe_gt = qeval_full["gt"][qe_idx].numpy()

    # 4. HPDv2 (800)
    hpd_full = torch.load(HPD_FEATURES_CACHE_PT, map_location="cpu", weights_only=False)
    df_pairs_full = pd.read_csv(HPD_CSV)
    df_pairs_full.columns = df_pairs_full.columns.str.strip()
    d_hpd, _ = prepare_hpd_800_split(hpd_full, df_pairs_full, seed=SEED)
    df_hpd = d_hpd["df"]
    hpd_root = "/home/ovais/QFormer_IQA_TTA/dataset/HPDv2/images"
    hpd_paths = [os.path.join(hpd_root, str(x)) for x in df_hpd["image_name"]]
    hpd_gt = d_hpd["gt"].numpy()

    return {
        "AGIQA-3K (800)": (a3k_paths, a3k_gt),
        "AGHI-QA (800)": (aghi_paths, aghi_gt),
        "Q-Eval (800)": (qe_paths, qe_gt),
        "HPDv2 (800)": (hpd_paths, hpd_gt),
    }


def resolve_word_token_ids(tokenizer, words):
    ids = []
    for w in words:
        for variant in (w, " " + w, w.capitalize(), " " + w.capitalize()):
            toks = tokenizer.encode(variant, add_special_tokens=False)
            if len(toks) == 1 and toks[0] not in ids:
                ids.append(toks[0])
    return ids


def extract_vlm_scores_for_model(model_tag, model_id, model_cls, ds_paths_dict, cache_dict, batch_size=4):
    from transformers import AutoProcessor
    from qwen_vl_utils import process_vision_info

    needed = [ds for ds in ds_paths_dict if f"{model_tag}_{ds}" not in cache_dict]
    if not needed:
        print(f"  ✓ Cached VLM scores found for {model_tag} across all 4 datasets.", flush=True)
        return

    print(f"\n[Stage 1] Loading {model_id} ({model_tag}) for direct VLM logit scoring...", flush=True)
    t0 = time.time()
    model = model_cls.from_pretrained(
        model_id, torch_dtype=torch.float16, device_map="cuda:0"
    )
    model.eval()
    processor = AutoProcessor.from_pretrained(model_id)
    processor.tokenizer.padding_side = "left"

    good_ids = [1661, 18536, 7684, 15216]
    poor_ids = [7852, 5368, 44673, 84103]
    exc_ids = [9073, 327]
    fair_ids = [6624, 40900]
    bad_ids = [3873, 13855]
    print(
        f"  Loaded {model_tag} in {time.time()-t0:.1f}s | Token IDs: "
        f"exc={exc_ids}, good={good_ids}, fair={fair_ids}, poor={poor_ids}, bad={bad_ids}",
        flush=True,
    )

    level_ids_list = [bad_ids, poor_ids, fair_ids, good_ids, exc_ids]
    level_weights = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0], device="cuda:0")

    for ds_name in needed:
        paths, gt_np = ds_paths_dict[ds_name]
        t_ds = time.time()
        scores_2lvl = []
        scores_5lvl = []

        for start in range(0, len(paths), batch_size):
            batch_paths = paths[start : start + batch_size]
            messages_list = [
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": p, "min_pixels": 224 * 224, "max_pixels": 336 * 336},
                            {
                                "type": "text",
                                "text": "How would you rate the quality of this image? Choose one from: excellent, good, fair, poor, bad.",
                            },
                        ],
                    }
                ]
                for p in batch_paths
            ]
            texts = [
                processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
                + "The quality of the image is"
                for m in messages_list
            ]
            image_inputs, video_inputs = process_vision_info(messages_list)
            inputs = processor(
                text=texts,
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
            ).to("cuda:0")

            with torch.no_grad():
                outputs = model(**inputs, use_cache=False, logits_to_keep=1)
                last_logits = outputs.logits[:, -1, :].float()  # [B, V]

                l_good = torch.logsumexp(last_logits[:, good_ids], dim=-1)
                l_poor = torch.logsumexp(last_logits[:, poor_ids], dim=-1)
                s2 = torch.sigmoid(l_good - l_poor).cpu().numpy()

                lvl_logits = torch.stack(
                    [torch.logsumexp(last_logits[:, ids], dim=-1) for ids in level_ids_list],
                    dim=-1,
                )  # [B, 5]
                probs_5 = F.softmax(lvl_logits, dim=-1)
                s5 = (probs_5 * level_weights).sum(dim=-1).cpu().numpy()

                scores_2lvl.append(s2)
                scores_5lvl.append(s5)

            if (start // batch_size + 1) % 10 == 0 or (start + batch_size) >= len(paths):
                done = min(start + batch_size, len(paths))
                print(f"    [{model_tag} | {ds_name}] {done}/{len(paths)} ({time.time()-t_ds:.1f}s)", flush=True)

        s2_np = np.concatenate(scores_2lvl).astype(np.float32)
        s5_np = np.concatenate(scores_5lvl).astype(np.float32)
        s2_srcc, s2_plcc = compute_srcc_plcc(s2_np, gt_np)
        s5_srcc, s5_plcc = compute_srcc_plcc(s5_np, gt_np)
        print(
            f"  ✓ {model_tag} on {ds_name} ({time.time()-t_ds:.1f}s): "
            f"2-Level ('good'/'poor') SRCC/PLCC = {s2_srcc:.4f}/{s2_plcc:.4f} | "
            f"5-Level ITU SRCC/PLCC = {s5_srcc:.4f}/{s5_plcc:.4f}",
            flush=True,
        )

        cache_dict[f"{model_tag}_{ds_name}"] = {
            "s2": s2_np,
            "s5": s5_np,
        }
        torch.save(cache_dict, VLM_SCORE_CACHE_PT)

    del model, processor
    gc.collect()
    torch.cuda.empty_cache()


def run_tta_method(model, meta_net, d_dict, tok_batches, w_cpu, vlm_scores_np, y_prior_np, device, mode, lr=1e-3):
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
    vlm_t = torch.from_numpy(vlm_scores_np).float()
    y_inloop_t = torch.from_numpy(y_prior_np).float()

    need_marq = mode in ("MARQ_Baseline", "MARQ_Plus_True_LLM_TTA")

    for b in tok_batches:
        idxs_cpu = b["idxs"]
        img_emb = b["img_emb"].to(device, dtype=torch.float32, non_blocking=True)
        input_ids = b["input_ids"].to(device, non_blocking=True)
        mm_mask = b["mm_mask"].to(device, non_blocking=True)
        tgt_embs = b["tgt_embs"].to(device, non_blocking=True)
        has_emb = b["has_emb"].to(device, non_blocking=True)
        text_feat_fixed = b["text_feat_fixed"].to(device, non_blocking=True)

        w_b = w_cpu[idxs_cpu].to(device, non_blocking=True)
        vlm_b = vlm_t[idxs_cpu].to(device, non_blocking=True)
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

            if mode == "Pure_GC":
                loss = compute_llm_gc_loss(mm_mean, vlm_b)
            elif mode == "GC_Plus_Rank":
                loss_gc = compute_llm_gc_loss(mm_mean, vlm_b)
                loss_rk = compute_llm_rank_loss(pred_mm, vlm_b, margin=0.05)
                loss = 1.00 * loss_gc + 0.50 * loss_rk
            elif mode == "MARQ_Baseline":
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
            elif mode == "MARQ_Plus_True_LLM_TTA":
                mm_proj = out["mm_proj"]
                pred_l10 = out["pred_embs_l10"]
                loss_d10 = compute_weighted_aux_cosine_loss(pred_l10, tgt_embs, has_emb, w_b)
                mm_norm = F.normalize(mm_proj, dim=-1)
                loss_itc = (1.0 - (mm_norm * text_feat_fixed).sum(dim=-1)).mean()
                loss_pri = F.mse_loss(pred_mm, y_inloop.detach())
                v_qf_live = F.normalize(mm_mean, dim=-1)
                _, _, _, _, _, y_cos_live = meta_net(tp_b, v_qf_live)
                loss_cos = F.mse_loss(y_cos_live, y_inloop.detach())
                loss_gc = compute_llm_gc_loss(mm_mean, vlm_b)
                loss_rk = compute_llm_rank_loss(pred_mm, vlm_b, margin=0.05)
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

    return {s: torch.cat(pure_by_step[s]).numpy() for s in range(1, max_step + 1)}


def main():
    t0 = time.time()
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds_paths_dict = get_dataset_image_paths()
    if os.path.exists(VLM_SCORE_CACHE_PT):
        cache_dict = torch.load(VLM_SCORE_CACHE_PT, map_location="cpu", weights_only=False)
    else:
        cache_dict = {}

    from transformers import Qwen2VLForConditionalGeneration, Qwen3VLForConditionalGeneration

    extract_vlm_scores_for_model(
        "Qwen2VL_7B",
        "Qwen/Qwen2-VL-7B-Instruct",
        Qwen2VLForConditionalGeneration,
        ds_paths_dict,
        cache_dict,
        batch_size=4,
    )
    extract_vlm_scores_for_model(
        "Qwen3VL_8B",
        "Qwen/Qwen3-VL-8B-Instruct",
        Qwen3VLForConditionalGeneration,
        ds_paths_dict,
        cache_dict,
        batch_size=4,
    )

    print("\n================ STANDALONE ZERO-SHOT VLM LOGIT SCORES vs. MARQ PRIOR (N=800) ================", flush=True)
    for ds_name, (_, gt_np) in ds_paths_dict.items():
        q2_s2 = cache_dict[f"Qwen2VL_7B_{ds_name}"]["s2"]
        q2_s5 = cache_dict[f"Qwen2VL_7B_{ds_name}"]["s5"]
        q3_s2 = cache_dict[f"Qwen3VL_8B_{ds_name}"]["s2"]
        q3_s5 = cache_dict[f"Qwen3VL_8B_{ds_name}"]["s5"]
        print(
            f"  {ds_name:<16} | "
            f"Qwen2-VL-7B (2lvl={compute_srcc_plcc(q2_s2, gt_np)[0]:.4f}/{compute_srcc_plcc(q2_s2, gt_np)[1]:.4f}, "
            f"5lvl={compute_srcc_plcc(q2_s5, gt_np)[0]:.4f}/{compute_srcc_plcc(q2_s5, gt_np)[1]:.4f}) | "
            f"Qwen3-VL-8B (2lvl={compute_srcc_plcc(q3_s2, gt_np)[0]:.4f}/{compute_srcc_plcc(q3_s2, gt_np)[1]:.4f}, "
            f"5lvl={compute_srcc_plcc(q3_s5, gt_np)[0]:.4f}/{compute_srcc_plcc(q3_s5, gt_np)[1]:.4f})",
            flush=True,
        )

    # Now load Q-Former & Stage 1 caches for Stage 2 TTA Benchmark
    a3k_dir = "/home/ovais/QFormer_IQA_TTA/dataset/a3k_800"
    a3k_pt1_csv = os.path.join(a3k_dir, "a3k_800_PT1_normalized.csv")
    a3k_4desc_csv = "/home/ovais/QFormer_IQA_TTA/checkpoints/cross_dataset_4desc/A3K_800_4desc.csv"
    df_a3k = pd.read_csv(a3k_pt1_csv)
    df_a3k["gen_answer"] = df_a3k["pt1_gen_answer"]
    df_a3k = load_per_aspect_desc_df(df_a3k, a3k_4desc_csv)
    a3k_emb = torch.load(os.path.join(a3k_dir, "a3k_800_ae50_embeddings.pt"), map_location="cpu", weights_only=False)

    qf_seq_ckpt = os.path.join(OUT_DIR, "qformer_l10only_meanpool_seq.pth")
    model = L10OnlyMeanPoolQFormer(device=device, tap_deep=10).to(device)
    model.load_state_dict(torch.load(qf_seq_ckpt, map_location=device, weights_only=False))
    model.eval()

    d_a3k = build_data_dict(df_a3k, os.path.join(a3k_dir, "images"), os.path.join(a3k_dir, "a3k_800_vit_cache.pt"), a3k_emb, device)
    bundle = torch.load(EVALMI_METAGATE_BUNDLE_PT, map_location="cpu", weights_only=False)
    d_aghi = bundle["aghi_data"]

    qeval_full = torch.load(QEVAL_FULL_CACHE_PT, map_location="cpu", weights_only=False)
    rng_qe = np.random.default_rng(SEED)
    qe_idx = np.sort(rng_qe.choice(len(qeval_full["df"]), size=800, replace=False))
    d_qeval = subsample_cached_data_dict(qeval_full, qe_idx, batch_size=64)

    hpd_full = torch.load(HPD_FEATURES_CACHE_PT, map_location="cpu", weights_only=False)
    df_pairs_full = pd.read_csv(HPD_CSV)
    df_pairs_full.columns = df_pairs_full.columns.str.strip()
    d_hpd, df_pairs_hpd800 = prepare_hpd_800_split(hpd_full, df_pairs_full, seed=SEED)

    emb_evalmi = torch.load(EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    emb_cross = torch.load(CROSS_EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    merged_emb = {**emb_evalmi, **emb_cross, **a3k_emb}
    galleries = torch.load(GALLERY_CACHE_PT, map_location=device, weights_only=False)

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

    print("\n================ STAGE 2: TRUE ON-BOARD VLM LLM-TTA BENCHMARK (N=800, 25 STEPS, LR=1e-3) ================", flush=True)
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

        q2_s2 = cache_dict[f"Qwen2VL_7B_{ds_name}"]["s2"]
        q2_s5 = cache_dict[f"Qwen2VL_7B_{ds_name}"]["s5"]
        q3_s2 = cache_dict[f"Qwen3VL_8B_{ds_name}"]["s2"]
        q3_s5 = cache_dict[f"Qwen3VL_8B_{ds_name}"]["s5"]

        gt_np = d_sp["gt"].numpy()
        zs_np = d_sp["pred_zs"].numpy()
        zs_s, zs_p = compute_srcc_plcc(zs_np, gt_np)
        pri_s, pri_p = compute_srcc_plcc(y_pri_np, gt_np)
        q2_s, q2_p = compute_srcc_plcc(q2_s2, gt_np)
        q3_s, q3_p = compute_srcc_plcc(q3_s2, gt_np)

        if ds_name == "HPDv2 (800)":
            img_names_800 = d_sp["df"]["image_name"].astype(str).tolist()
            prompts_800 = d_sp["df"]["prompt"].astype(str).tolist()
            make_map_800 = lambda vals: {(img_names_800[i], prompts_800[i]): float(vals[i]) for i in range(len(img_names_800))}
            hp_zs = evaluate_pairs(df_pairs_hpd800, make_map_800(zs_np))
            print(
                f"\n==================== {ds_name} | ZS: {zs_s:.4f}/{zs_p:.4f} (Pair={hp_zs['pair_acc']:.2f}%) | "
                f"Qwen2VL_2lvl: {q2_s:.4f}/{q2_p:.4f} | Qwen3VL_2lvl: {q3_s:.4f}/{q3_p:.4f} | MARQ_Prior: {pri_s:.4f}/{pri_p:.4f} ====================",
                flush=True,
            )
        else:
            print(
                f"\n==================== {ds_name} | ZS: {zs_s:.4f}/{zs_p:.4f} | "
                f"Qwen2VL_2lvl: {q2_s:.4f}/{q2_p:.4f} | Qwen3VL_2lvl: {q3_s:.4f}/{q3_p:.4f} | MARQ_Prior: {pri_s:.4f}/{pri_p:.4f} ====================",
                flush=True,
            )

        method_configs = [
            ("L1_True_LLM_TTA_Qwen2VL_2lvl_GC", q2_s2, "Pure_GC"),
            ("L2_True_LLM_TTA_Qwen2VL_5lvl_GC", q2_s5, "Pure_GC"),
            ("L3_True_LLM_TTA_Qwen2VL_GCRank", q2_s5, "GC_Plus_Rank"),
            ("L4_True_LLM_TTA_Qwen3VL_2lvl_GC", q3_s2, "Pure_GC"),
            ("L5_True_LLM_TTA_Qwen3VL_5lvl_GC", q3_s5, "Pure_GC"),
            ("L6_True_LLM_TTA_Qwen3VL_GCRank", q3_s5, "GC_Plus_Rank"),
            ("L7_MARQ_TTA_Baseline", y_pri_np, "MARQ_Baseline"),
            ("L8_MARQ_Plus_True_Qwen3VL_TTA", q3_s5, "MARQ_Plus_True_LLM_TTA"),
        ]

        for m_name, vlm_sc, mode in method_configs:
            t_m = time.time()
            pure_dict = run_tta_method(
                model, meta_net, d_sp, tok_sp, w_cpu, vlm_sc, y_pri_np, device, mode=mode, lr=1e-3
            )
            best_pure_s, best_pure_st = -1e9, 0
            for st in range(1, 26):
                p_pure = pure_dict[st]
                p_tta = 0.75 * p_pure + 0.25 * y_pri_np
                ps, pp = compute_srcc_plcc(p_pure, gt_np)
                ts, tp = compute_srcc_plcc(p_tta, gt_np)
                if ps > best_pure_s:
                    best_pure_s, best_pure_st = ps, st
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

            p3_s, p3_p = compute_srcc_plcc(pure_dict[3], gt_np)
            p5_s, p5_p = compute_srcc_plcc(pure_dict[5], gt_np)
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
                    f" | @S15 Pair(Pure/Blend)={hp_p15['pair_acc']:.2f}%/{hp_b15['pair_acc']:.2f}% "
                    f"| @S25 Pair={hp_p25['pair_acc']:.2f}%/{hp_b25['pair_acc']:.2f}%"
                )

            print(
                f"  {m_name:<32} ({time.time()-t_m:4.1f}s) | "
                f"Pure @S03:{p3_s:.4f} @S05:{p5_s:.4f} @S15:{p15_s:.4f}/{p15_p:.4f} @S25:{p25_s:.4f}/{p25_p:.4f} (Peak={best_pure_s:.4f}@S{best_pure_st:02d}) | "
                f"Blend @S15:{b15_s:.4f}/{b15_p:.4f} @S25:{b25_s:.4f}/{b25_p:.4f}{extra_str}",
                flush=True,
            )

    out_csv = os.path.join(OUT_DIR, "true_vlm_llm_tta_800_results.csv")
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"\n✓ Finished True VLM LLM-TTA benchmark in {time.time() - t0:.1f}s -> {out_csv}", flush=True)


if __name__ == "__main__":
    main()
