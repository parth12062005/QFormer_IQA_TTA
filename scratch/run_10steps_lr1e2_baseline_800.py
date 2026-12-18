#!/home/ovais/miniconda/envs/qwen_vl/bin/python
"""
Fast 10-Step Baseline MARQ-TTA Evaluation with lr = 1e-2 across N = 800 per dataset:
  1. AGIQA-3K (800) [PT1 + Llama-11B]
  2. AGHI-QA (800)
  3. Q-Eval (800)
  4. HPDv2 (800)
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

STEPS_10 = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10)


def run_10step_tta(model, meta_net, d_dict, tok_batches, device, lr=1e-2):
    max_step = 10
    for p in meta_net.parameters():
        p.requires_grad_(False)
    meta_net.eval()

    for p in model.parameters():
        p.requires_grad_(False)
    model.model.query_tokens.requires_grad_(True)
    model.eval()

    tta_params = [model.model.query_tokens]
    q_snap = model.model.query_tokens.detach().clone()

    s1_np = d_dict["S1_pt_gen"].numpy()
    y_ret_4 = d_dict["y_ret_ae50_full"]

    with torch.no_grad():
        w_dev, _, _, _, _, y_cos_dev = meta_net(
            d_dict["t_prompt"].to(device), d_dict["v_qformer"].to(device)
        )
        w_cpu = w_dev.cpu()
        y_cos_np = y_cos_dev.cpu().numpy()

    y_ret_gated_np = (w_cpu * y_ret_4).sum(dim=-1).numpy()
    y_mg4_np = (1.0 - ALPHA_COS) * y_ret_gated_np + ALPHA_COS * y_cos_np
    y_prior_np = 0.50 * s1_np + 0.50 * y_mg4_np

    pure_by_step = {s: [] for s in STEPS_10}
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

            if (s - 1) in STEPS_10:
                pure_by_step[s - 1].append(pred_mm.detach().cpu())

            loss_d10 = compute_weighted_aux_cosine_loss(pred_l10, tgt_embs, has_emb, w_b)
            mm_norm = F.normalize(mm_proj, dim=-1)
            loss_itc = (1.0 - (mm_norm * text_feat_fixed).sum(dim=-1)).mean()
            loss_pri = F.mse_loss(pred_mm, y_inloop.detach())

            v_qf_live = F.normalize(mm_mean, dim=-1)
            _, _, _, _, _, y_cos_live = meta_net(tp_b, v_qf_live)
            loss_cos = F.mse_loss(y_cos_live, y_inloop.detach())

            loss = 1.00 * loss_d10 + 0.20 * loss_itc + 0.40 * loss_pri + 0.15 * loss_cos
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            out_end = model.forward_cached_batch(
                img_emb, input_ids, mm_mask, need_l10=False, need_itc=False
            )
            pure_by_step[max_step].append(out_end["pred_mm"].cpu())
            model.model.query_tokens.copy_(q_snap)

    pure_np_by_step = {s: torch.cat(pure_by_step[s]).numpy() for s in STEPS_10}
    return pure_np_by_step, y_mg4_np, y_prior_np


def main():
    t0 = time.time()
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}", flush=True)

    a3k_emb = {}
    d_a3k, d_aghi, d_qeval = None, None, None
    if os.environ.get("ONLY_HPD") != "1":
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
        ("HPDv2 (800)", d_hpd),
    ] if os.environ.get("ONLY_HPD") == "1" else [
        ("AGIQA-3K (800)", d_a3k),
        ("AGHI-QA (800)", d_aghi),
        ("Q-Eval (800)", d_qeval),
        ("HPDv2 (800)", d_hpd),
    ]

    print("\n================ 10-STEP BASELINE TTA (LR = 1e-2) ON N=800 ================", flush=True)
    rows = []
    for ds_name, d_sp in datasets:
        t_ds = time.time()
        tok_sp = pretokenize_split_batches(model, d_sp)
        extract_stage1_features_pureret(model, d_sp, tok_sp, merged_emb, galleries, device, mask_self=False)

        pure_dict, y_mg4_np, y_pri_np = run_10step_tta(
            model, meta_net, d_sp, tok_sp, device, lr=1e-2
        )

        gt_np = d_sp["gt"].numpy()
        zs_np = d_sp["pred_zs"].numpy()
        zs_s, zs_p = compute_srcc_plcc(zs_np, gt_np)
        pri_s, pri_p = compute_srcc_plcc(y_pri_np, gt_np)

        print(f"\n--- {ds_name} [Time: {time.time() - t_ds:.1f}s] ---", flush=True)
        print(f"  Zero-Shot: {zs_s:.4f} / {zs_p:.4f} | Stage 1 Prior: {pri_s:.4f} / {pri_p:.4f}", flush=True)
        for st in (0,) + STEPS_10:
            p_pure = zs_np if st == 0 else pure_dict[st]
            p_tta = 0.75 * p_pure + 0.25 * y_pri_np
            ps, pp = compute_srcc_plcc(p_pure, gt_np)
            ts, tp = compute_srcc_plcc(p_tta, gt_np)
            ds_pure = ps - zs_s
            ds_tta = ts - zs_s

            extra = ""
            if ds_name == "HPDv2 (800)":
                img_names_800 = d_sp["df"]["image_name"].astype(str).tolist()
                prompts_800 = d_sp["df"]["prompt"].astype(str).tolist()
                make_map_800 = lambda vals: {(img_names_800[i], prompts_800[i]): float(vals[i]) for i in range(len(img_names_800))}
                hp_pure = evaluate_pairs(df_pairs_hpd800, make_map_800(p_pure))
                hp_tta = evaluate_pairs(df_pairs_hpd800, make_map_800(p_tta))
                extra = (
                    f" | PairAcc(Pure/TTA)={hp_pure['pair_acc']:.2f}%/{hp_tta['pair_acc']:.2f}%"
                    f" | HardAcc(Pure/TTA)={hp_pure['hard_acc']:.2f}%/{hp_tta['hard_acc']:.2f}%"
                )

            print(
                f"  Step {st:02d} | Pure(b=0.0): {ps:.4f}/{pp:.4f} ({ds_pure:+.4f}) | "
                f"Blended(b=0.25): {ts:.4f}/{tp:.4f} ({ds_tta:+.4f}){extra}",
                flush=True,
            )
            rows.append({
                "dataset": ds_name,
                "step": st,
                "zs_srcc": zs_s,
                "zs_plcc": zs_p,
                "prior_srcc": pri_s,
                "prior_plcc": pri_p,
                "pure_srcc": ps,
                "pure_plcc": pp,
                "tta_srcc": ts,
                "tta_plcc": tp,
                "delta_pure_srcc": ds_pure,
                "delta_tta_srcc": ds_tta,
            })

    out_csv = os.path.join(OUT_DIR, "baseline_10steps_lr1e2_800_results.csv")
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"\n✓ Finished in {time.time() - t0:.1f}s -> {out_csv}", flush=True)


if __name__ == "__main__":
    main()
