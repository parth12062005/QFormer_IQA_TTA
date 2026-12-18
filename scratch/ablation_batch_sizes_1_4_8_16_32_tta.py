#!/home/ovais/miniconda/envs/qwen_vl/bin/python
"""
Final Batch Size Ablation: 25-Step Baseline MARQ-TTA at lr = 1e-3 across
Episodic Batch Sizes G in {1, 4, 8, 16, 32} (plus G = 64 reference) on N = 800 per dataset:
  1. AGIQA-3K (800) [PT1 + Llama-11B]
  2. AGHI-QA (800)
  3. Q-Eval (800)
  4. HPDv2 (800)

Uses exact Vectorized Sub-Batch Grouping (`[K, 32, 768]` where K = B / G and loss = K * loss_mean),
which is 100% mathematically and numerically identical to sequential batch size G while running
at full B = 64 GPU throughput.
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

BATCH_SIZES = (1, 4, 8, 16, 32, 64)
KEY_STEPS = (0, 1, 5, 10, 15, 20, 25)


def forward_cached_batch_custom_q(model, q_batch, img_emb, input_ids, mm_mask, need_l10=True, need_itc=True):
    img_atts = torch.ones(img_emb.size()[:-1], dtype=torch.long, device=model.device)
    mm_out = model.model.Qformer.bert(
        input_ids,
        query_embeds=q_batch,
        attention_mask=mm_mask,
        encoder_hidden_states=img_emb,
        encoder_attention_mask=img_atts,
        return_dict=True,
    )
    n_q = q_batch.size(1)
    mm_q = mm_out.last_hidden_state[:, :n_q, :].float()
    mm_mean = mm_q.mean(dim=1)
    h_mean_ln = model.mean_ln(mm_mean)
    pred_mm = model.regressor_mm(h_mean_ln)

    mm_proj = model.model.text_proj(mm_mean).float() if need_itc else None
    pred_embs_l10 = None
    if need_l10:
        inter_q10 = model._inter_deep[:, :n_q, :].float()
        pred_embs_l10 = model.desc_heads_l10(inter_q10)

    return {
        "pred_mm": pred_mm,
        "mm_mean": mm_mean,
        "mm_proj": mm_proj,
        "pred_embs_l10": pred_embs_l10,
    }


def run_grouped_25step_tta(model, meta_net, d_dict, tok_batches, w_cpu, y_prior_np, device, group_bs, lr=1e-3):
    max_step = 25
    for p in meta_net.parameters():
        p.requires_grad_(False)
    meta_net.eval()

    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()

    q_snap = model.model.query_tokens.detach().clone()  # [1, 32, 768]
    pure_by_step = {s: [] for s in range(1, max_step + 1)}
    t_prompt_all = d_dict["t_prompt"]
    y_inloop_t = torch.from_numpy(y_prior_np).float()

    for b in tok_batches:
        idxs_cpu = b["idxs"]
        B = len(idxs_cpu)
        eff_g = min(group_bs, B)
        assert B % eff_g == 0, f"Batch size {B} not divisible by group_bs {eff_g}"
        K = B // eff_g

        img_emb = b["img_emb"].to(device, dtype=torch.float32, non_blocking=True)
        input_ids = b["input_ids"].to(device, non_blocking=True)
        mm_mask = b["mm_mask"].to(device, non_blocking=True)
        tgt_embs = b["tgt_embs"].to(device, non_blocking=True)
        has_emb = b["has_emb"].to(device, non_blocking=True)
        text_feat_fixed = b["text_feat_fixed"].to(device, non_blocking=True)

        w_b = w_cpu[idxs_cpu].to(device, non_blocking=True)
        y_inloop = y_inloop_t[idxs_cpu].to(device, non_blocking=True)
        tp_b = t_prompt_all[idxs_cpu].to(device, non_blocking=True)

        q_groups = q_snap.expand(K, -1, -1).clone().detach().requires_grad_(True)
        optimizer = torch.optim.AdamW([q_groups], lr=lr)

        for s in range(1, max_step + 1):
            optimizer.zero_grad()
            q_batch = q_groups.unsqueeze(1).expand(K, eff_g, 32, 768).reshape(B, 32, 768)
            out = forward_cached_batch_custom_q(
                model, q_batch, img_emb, input_ids, mm_mask, need_l10=True, need_itc=True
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

            loss_mean = 1.00 * loss_d10 + 0.20 * loss_itc + 0.40 * loss_pri + 0.15 * loss_cos
            loss = loss_mean * float(K)
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            q_batch = q_groups.unsqueeze(1).expand(K, eff_g, 32, 768).reshape(B, 32, 768)
            out_end = forward_cached_batch_custom_q(
                model, q_batch, img_emb, input_ids, mm_mask, need_l10=False, need_itc=False
            )
            pure_by_step[max_step].append(out_end["pred_mm"].cpu())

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

    print("\n================ 25-STEP BASELINE TTA (LR = 1e-3) ACROSS BATCH SIZES {1, 4, 8, 16, 32, 64} ================", flush=True)
    rows = []
    for ds_name, d_sp in datasets:
        t_ds = time.time()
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
        pri_s, pri_p = compute_srcc_plcc(y_pri_np, gt_np)

        if ds_name == "HPDv2 (800)":
            img_names_800 = d_sp["df"]["image_name"].astype(str).tolist()
            prompts_800 = d_sp["df"]["prompt"].astype(str).tolist()
            make_map_800 = lambda vals: {(img_names_800[i], prompts_800[i]): float(vals[i]) for i in range(len(img_names_800))}
            hp_zs = evaluate_pairs(df_pairs_hpd800, make_map_800(zs_np))
            print(f"\n==================== {ds_name} | ZS: {zs_s:.4f}/{zs_p:.4f} (PairAcc={hp_zs['pair_acc']:.2f}%, Hard={hp_zs['hard_acc']:.2f}%) | Prior: {pri_s:.4f}/{pri_p:.4f} ====================", flush=True)
        else:
            print(f"\n==================== {ds_name} | ZS: {zs_s:.4f}/{zs_p:.4f} | Prior: {pri_s:.4f}/{pri_p:.4f} ====================", flush=True)

        for g_bs in BATCH_SIZES:
            t_b = time.time()
            pure_dict = run_grouped_25step_tta(
                model, meta_net, d_sp, tok_sp, w_cpu, y_pri_np, device, group_bs=g_bs, lr=1e-3
            )

            best_tta_s, best_tta_p, best_st = -1e9, -1e9, 0
            best_pure_s, best_pure_p, best_pure_st = -1e9, -1e9, 0
            for st in range(0, 26):
                p_pure = zs_np if st == 0 else pure_dict[st]
                p_tta = 0.75 * p_pure + 0.25 * y_pri_np
                ps, pp = compute_srcc_plcc(p_pure, gt_np)
                ts, tp = compute_srcc_plcc(p_tta, gt_np)
                if ts > best_tta_s:
                    best_tta_s, best_tta_p, best_st = ts, tp, st
                if ps > best_pure_s:
                    best_pure_s, best_pure_p, best_pure_st = ps, pp, st

                extra_dict = {}
                if ds_name == "HPDv2 (800)" and st in KEY_STEPS:
                    hp_p = evaluate_pairs(df_pairs_hpd800, make_map_800(p_pure))
                    hp_t = evaluate_pairs(df_pairs_hpd800, make_map_800(p_tta))
                    extra_dict = {
                        "pair_acc_pure": hp_p["pair_acc"],
                        "pair_acc_tta": hp_t["pair_acc"],
                        "hard_acc_pure": hp_p["hard_acc"],
                        "hard_acc_tta": hp_t["hard_acc"],
                    }

                rows.append({
                    "dataset": ds_name,
                    "batch_size": g_bs,
                    "step": st,
                    "zs_srcc": zs_s,
                    "zs_plcc": zs_p,
                    "pure_srcc": ps,
                    "pure_plcc": pp,
                    "tta_srcc": ts,
                    "tta_plcc": tp,
                    "delta_pure_srcc": ps - zs_s,
                    "delta_tta_srcc": ts - zs_s,
                    **extra_dict,
                })

            p_s10 = 0.75 * pure_dict[10] + 0.25 * y_pri_np
            p_s15 = 0.75 * pure_dict[15] + 0.25 * y_pri_np
            p_s25 = 0.75 * pure_dict[25] + 0.25 * y_pri_np
            s10_s, s10_p = compute_srcc_plcc(p_s10, gt_np)
            s15_s, s15_p = compute_srcc_plcc(p_s15, gt_np)
            s25_s, s25_p = compute_srcc_plcc(p_s25, gt_np)
            pure25_s, pure25_p = compute_srcc_plcc(pure_dict[25], gt_np)
            pure15_s, pure15_p = compute_srcc_plcc(pure_dict[15], gt_np)

            extra_str = ""
            if ds_name == "HPDv2 (800)":
                hp_15_p = evaluate_pairs(df_pairs_hpd800, make_map_800(pure_dict[15]))
                hp_15_t = evaluate_pairs(df_pairs_hpd800, make_map_800(p_s15))
                hp_25_t = evaluate_pairs(df_pairs_hpd800, make_map_800(p_s25))
                extra_str = (
                    f" | @S15 PairAcc(Pure/TTA)={hp_15_p['pair_acc']:.2f}%/{hp_15_t['pair_acc']:.2f}% "
                    f"(Hard={hp_15_p['hard_acc']:.2f}%/{hp_15_t['hard_acc']:.2f}%) | @S25 PairAcc={hp_25_t['pair_acc']:.2f}%"
                )

            print(
                f"  BS={g_bs:2d} ({time.time()-t_b:4.1f}s) | "
                f"Pure(@S15/@S25): {pure15_s:.4f}/{pure25_s:.4f} | "
                f"TTA @S10: {s10_s:.4f}/{s10_p:.4f} | @S15: {s15_s:.4f}/{s15_p:.4f} | "
                f"@S25: {s25_s:.4f}/{s25_p:.4f} ({s25_s-zs_s:+.4f}) | "
                f"Peak: {best_tta_s:.4f}/{best_tta_p:.4f}(@S{best_st:02d}, {best_tta_s-zs_s:+.4f}){extra_str}",
                flush=True,
            )

    out_csv = os.path.join(OUT_DIR, "ablation_batch_sizes_1_4_8_16_32_64_tta_results.csv")
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"\n✓ Finished all batch sizes in {time.time() - t0:.1f}s -> {out_csv}", flush=True)


if __name__ == "__main__":
    main()
