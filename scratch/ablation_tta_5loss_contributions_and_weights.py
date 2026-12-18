#!/usr/bin/env python3
"""
Comprehensive 4-Block Ablation of All 5 TTA Loss Components & Their Weightages
===============================================================================
Evaluates on the 5 Balanced `N = 800` splits (`EvalMI-Val 800`, `AGHI-QA 800`, `AGIQA-20K 800`, `Q-Eval 800`, `HPDv2 800`)
using `best_of_all_v2.pth` (`UnifiedMARQFormer`, `Query_Only` = 24,576 trainable params) and the frozen
3-Loss `EVACLIPSharedHadamardMetaNet` (`final_evaclip_3loss_shared_hadamard_metanet_best_of_all_v2.pth`).

General 5-Term TTA Objective:
  L_TTA(Q) = w_d10 * L_Desc^(10)(Q)
           + w_d4  * L_Desc^(4)(Q)
           + w_itc * L_ITC(Q)
           + w_pri * L_Prior-MSE(Q)
           + w_cos * L_Cos128-TTA(Q)

Blocks:
  - Block 1: Single-Loss Standalone Isolation (1-by-1 Only)
  - Block 2: Cumulative Forward Addition & Leave-One-Out Attribution
  - Block 3: Fine-Grained Weight Sensitivity Grids (Layer Ratio, w_itc, w_pri, w_cos)
  - Block 4: Best Uniform Cross-Dataset Weight Vector vs. Per-Dataset Oracle Weights
"""

import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import sys
import time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/scratch")
from train_qformer_best_of_all_v2 import (
    UnifiedMARQFormer,
    compute_srcc_plcc,
    EMBEDDINGS_PT,
    CROSS_EMBEDDINGS_PT,
    CKPT_PATH,
    OUT_DIR,
)
from train_eval_4aspect_metagate import (
    compute_weighted_aux_cosine_loss,
    snapshot_tta_state,
    restore_tta_state,
)
from train_eval_metanet_full3k_ae50_softmax import (
    GALLERY_CACHE_PT,
    EVALMI_METAGATE_BUNDLE_PT,
    HPD_FEATURES_CACHE_PT,
    SEED,
    set_seed,
)
from eval_hpd_benchmark import HPD_CSV
from ablation_tta_ln_vs_query_vs_both import configure_tta_subset
from eval_balanced_800_all_datasets import (
    QEVAL_FULL_CACHE_PT,
    EVALMI_VAL800_CACHE_PT,
    TARGET_N,
    subsample_cached_data_dict,
    prepare_hpd_800_split,
)
from run_finalized_evaclip_3loss_metanet_2loss_tta import (
    EVACLIPSharedHadamardMetaNet,
    extract_or_load_evaclip_1024_features,
    train_3loss_evaclip_metanet,
)
from run_finalized_evaclip_3loss_metanet_2loss_tta_best_of_all_v2 import (
    attach_full3000_ae50_softmax_clean,
)

ABLATION_STEPS = (1, 3, 5, 10, 15)


def prepare_tokenized_batches(model, data_dict, w_aspect_all, y_prior_all, inloop_w, device):
    """
    Pre-tokenizes prompts and moves static batch tensors to fast access format once per dataset.
    """
    t_eva_all = data_dict["t_eva"]
    v_eva_all = data_dict["v_eva"]
    t_prompt_all = data_dict["t_prompt"]

    prepped = []
    for b in data_dict["cached_batches"]:
        idxs_cpu = b["idxs"]
        prompts = b["prompts"]
        tok_p = model.model.tokenizer(
            prompts, return_tensors="pt", padding=True, truncation=True, max_length=128
        )
        B = len(prompts)
        q_atts = torch.ones((B, 32), dtype=torch.long)
        mm_mask = torch.cat([q_atts, tok_p.attention_mask], dim=1)

        pred_zs = b["pred_zs"]
        y_prior_b = y_prior_all[idxs_cpu]
        y_inloop = (1.0 - inloop_w) * pred_zs + inloop_w * y_prior_b

        prepped.append({
            "idxs": idxs_cpu,
            "img_emb": b["img_emb"],
            "input_ids": tok_p.input_ids,
            "mm_mask": mm_mask,
            "tgt_embs": b["tgt_embs"],
            "has_emb": b["has_emb"],
            "pred_zs": pred_zs,
            "text_feat_fixed": b["text_feat_fixed"],
            "w_b": w_aspect_all[idxs_cpu],
            "y_inloop": y_inloop,
            "t_eva_b": t_eva_all[idxs_cpu],
            "v_eva_b": v_eva_all[idxs_cpu],
            "t_prompt_b": t_prompt_all[idxs_cpu],
        })
    return prepped


def fast_forward_qformer(model, img_emb, img_atts, input_ids, mm_mask, need_l4_l10=True):
    B = img_emb.size(0)
    query_tokens = model.model.query_tokens.expand(B, -1, -1)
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
    mm_proj = model.model.text_proj(mm_mean).float()
    h_pooled, _ = model.pooler(mm_q)
    pred_mm = model.regressor_mm(h_pooled)

    pred_embs_l4 = None
    pred_embs_l10 = None
    if need_l4_l10:
        inter_q4 = model._inter_early[:, :n_q, :].float()
        inter_q10 = model._inter_deep[:, :n_q, :].float()
        pred_embs_l4 = model.desc_heads_l4(inter_q4)
        pred_embs_l10 = model.desc_heads_l10(inter_q10)

    return pred_mm, mm_mean, mm_proj, pred_embs_l4, pred_embs_l10


def run_5loss_ablation_on_dataset(
    model,
    meta_net,
    prepped_batches,
    gt_np,
    zs_srcc,
    zs_plcc,
    s0_srcc,
    s0_plcc,
    y_pr_blend_np,
    post_w,
    is_evalmi,
    weights_tuple,
    device,
    lr=1e-3,
    eval_steps=ABLATION_STEPS,
):
    """
    Runs Episodic `Query_Only` TTA for `weights_tuple = (w_d10, w_d4, w_itc, w_pri, w_cos)`.
    Reuses the forward pass at step `s+1` as the exact post-step-`s` evaluation!
    """
    w_d10, w_d4, w_itc, w_pri, w_cos = weights_tuple
    max_step = max(eval_steps)
    need_l4_l10 = (w_d10 > 0.0) or (w_d4 > 0.0)

    tta_params, _ = configure_tta_subset(model, param_mode="query_only")
    q_snap, ln_snap = snapshot_tta_state(model)

    pure_by_step = {s: [] for s in eval_steps}

    for b in prepped_batches:
        img_emb = b["img_emb"].to(device, dtype=torch.float32, non_blocking=True)
        img_atts = torch.ones(img_emb.size()[:-1], dtype=torch.long, device=device)
        input_ids = b["input_ids"].to(device, non_blocking=True)
        mm_mask = b["mm_mask"].to(device, non_blocking=True)

        tgt_embs = b["tgt_embs"].to(device, non_blocking=True) if need_l4_l10 else None
        has_emb = b["has_emb"].to(device, non_blocking=True) if need_l4_l10 else None
        w_b = b["w_b"].to(device, non_blocking=True) if need_l4_l10 else None
        text_feat_fixed = b["text_feat_fixed"].to(device, non_blocking=True) if (w_itc > 0.0) else None
        y_inloop = b["y_inloop"].to(device, non_blocking=True) if ((w_pri > 0.0) or (w_cos > 0.0)) else None

        t_eva_b = b["t_eva_b"].to(device, non_blocking=True) if (w_cos > 0.0) else None
        v_eva_b = b["v_eva_b"].to(device, non_blocking=True) if (w_cos > 0.0) else None
        t_prompt_b = b["t_prompt_b"].to(device, non_blocking=True) if (w_cos > 0.0) else None

        optimizer = torch.optim.AdamW(tta_params, lr=lr)
        for s in range(1, max_step + 1):
            optimizer.zero_grad()
            pred_mm, mm_mean, mm_proj, pred_l4, pred_l10 = fast_forward_qformer(
                model, img_emb, img_atts, input_ids, mm_mask, need_l4_l10=need_l4_l10
            )

            # Record post-step-(s-1) prediction if (s-1) in eval_steps
            if (s - 1) in eval_steps:
                pure_by_step[s - 1].append(pred_mm.detach().cpu())

            loss = torch.tensor(0.0, device=device)
            if w_d10 > 0.0:
                l_d10 = compute_weighted_aux_cosine_loss(pred_l10, tgt_embs, has_emb, w_b)
                loss = loss + w_d10 * l_d10
            if w_d4 > 0.0:
                l_d4 = compute_weighted_aux_cosine_loss(pred_l4, tgt_embs, has_emb, w_b)
                loss = loss + w_d4 * l_d4
            if w_itc > 0.0:
                mm_norm = F.normalize(mm_proj, dim=-1)
                l_itc = (1.0 - (mm_norm * text_feat_fixed).sum(dim=-1)).mean()
                loss = loss + w_itc * l_itc
            if w_pri > 0.0:
                l_pri = F.mse_loss(pred_mm, y_inloop.detach())
                loss = loss + w_pri * l_pri
            if w_cos > 0.0:
                v_qf_live = F.normalize(mm_mean, dim=-1)
                _, _, _, _, _, y_cos_live = meta_net(t_eva_b, v_eva_b, t_prompt_b, v_qf_live)
                l_cos = F.mse_loss(y_cos_live, y_inloop.detach())
                loss = loss + w_cos * l_cos

            loss.backward()
            optimizer.step()

        # Final post-step-max_step forward pass
        with torch.no_grad():
            pred_mm_end, _, _, _, _ = fast_forward_qformer(
                model, img_emb, img_atts, input_ids, mm_mask, need_l4_l10=False
            )
            pure_by_step[max_step].append(pred_mm_end.cpu())

        restore_tta_state(model, q_snap, ln_snap)

    res = {
        "zs_srcc": zs_srcc,
        "zs_plcc": zs_plcc,
        "step00_srcc": s0_srcc,
        "step00_plcc": s0_plcc,
    }
    best_tta_s = s0_srcc
    best_tta_p = s0_plcc
    best_step = 0
    best_pure_s = zs_srcc
    best_pure_p = zs_plcc

    for s in eval_steps:
        pure_s = torch.cat(pure_by_step[s]).numpy()
        ps_pure, pp_pure = compute_srcc_plcc(pure_s, gt_np)
        beta_s = 0.0 if is_evalmi else (post_w * float(1.0 - np.exp(-s / 2.5)))
        bl_s = (1.0 - beta_s) * pure_s + beta_s * y_pr_blend_np
        ts, tp = compute_srcc_plcc(bl_s, gt_np)

        res[f"pure_step{s:02d}_srcc"] = round(ps_pure, 4)
        res[f"pure_step{s:02d}_plcc"] = round(pp_pure, 4)
        res[f"tta_step{s:02d}_srcc"] = round(ts, 4)
        res[f"tta_step{s:02d}_plcc"] = round(tp, 4)

        if ts > best_tta_s:
            best_tta_s = ts
            best_tta_p = tp
            best_step = s
        if ps_pure > best_pure_s:
            best_pure_s = ps_pure
            best_pure_p = pp_pure

    res["best_step"] = best_step
    res["best_tta_srcc"] = round(best_tta_s, 4)
    res["best_tta_plcc"] = round(best_tta_p, 4)
    res["best_pure_srcc"] = round(best_pure_s, 4)
    res["best_pure_plcc"] = round(best_pure_p, 4)
    res["pure_gain_srcc"] = round(res["pure_step15_srcc"] - zs_srcc, 4)
    res["tta_gain_srcc"] = round(best_tta_s - zs_srcc, 4)
    res["tta_rel_gain_pct"] = round(100.0 * (best_tta_s - zs_srcc) / zs_srcc, 2)
    return res


def main():
    t0 = time.time()
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    emb_dict = torch.load(EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    cross_emb_dict = torch.load(CROSS_EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    merged_emb = {}
    merged_emb.update(emb_dict)
    merged_emb.update(cross_emb_dict)

    galleries = torch.load(GALLERY_CACHE_PT, map_location=device, weights_only=False)
    bundle = torch.load(EVALMI_METAGATE_BUNDLE_PT, map_location="cpu", weights_only=False)

    train_data = bundle["train_data"]
    val_400 = bundle["val_data"]
    aghi_800 = bundle["aghi_data"]
    a20k_1320 = bundle["a20k_data"]
    qeval_500 = bundle["qeval_data"]

    val_800 = torch.load(EVALMI_VAL800_CACHE_PT, map_location="cpu", weights_only=False)
    qeval_8566 = torch.load(QEVAL_FULL_CACHE_PT, map_location="cpu", weights_only=False)
    hpd_3539 = torch.load(HPD_FEATURES_CACHE_PT, map_location="cpu", weights_only=False)
    df_pairs_full = pd.read_csv(HPD_CSV)
    df_pairs_full.columns = df_pairs_full.columns.str.strip()

    rng_a20k = np.random.RandomState(SEED)
    a20k_idx800 = np.sort(rng_a20k.choice(len(a20k_1320["df"]), size=TARGET_N, replace=False))
    a20k_800 = subsample_cached_data_dict(a20k_1320, a20k_idx800, batch_size=64)

    rng_qeval = np.random.RandomState(SEED)
    qeval_idx800 = np.sort(rng_qeval.choice(len(qeval_8566["df"]), size=TARGET_N, replace=False))
    qeval_800 = subsample_cached_data_dict(qeval_8566, qeval_idx800, batch_size=64)

    hpd_800, _ = prepare_hpd_800_split(hpd_3539, df_pairs_full, seed=SEED)

    all_splits = {
        "train_800": train_data,
        "val_400": val_400,
        "val_800": val_800,
        "aghi_800": aghi_800,
        "a20k_800": a20k_800,
        "qeval_800": qeval_800,
        "hpd_800": hpd_800,
    }
    extract_or_load_evaclip_1024_features(all_splits, device)
    for sp_key, d_sp in all_splits.items():
        attach_full3000_ae50_softmax_clean(d_sp, merged_emb, galleries, device, tau_g=0.03, mask_self=(sp_key == "train_800"))

    # Load frozen 3-Loss EVACLIPSharedHadamardMetaNet
    final_meta_ckpt = os.path.join(OUT_DIR, "final_evaclip_3loss_shared_hadamard_metanet_best_of_all_v2.pth")
    if os.path.exists(final_meta_ckpt):
        meta_net = EVACLIPSharedHadamardMetaNet(eva_dim=1024, dim_768=768, hidden_dim=128, dropout=0.15, temp=0.65).to(device)
        meta_net.load_state_dict(torch.load(final_meta_ckpt, map_location=device, weights_only=False))
        meta_net.eval()
        print(f"✓ Loaded frozen 3-Loss EVACLIPSharedHadamardMetaNet from {final_meta_ckpt}")
    else:
        meta_net = train_3loss_evaclip_metanet(train_data, val_400, device, epochs=60, lr=1.5e-3, lambda_bt=0.06, lambda_cos_cal=0.12)
        torch.save(meta_net.state_dict(), final_meta_ckpt)
    for p in meta_net.parameters():
        p.requires_grad_(False)

    # Load UnifiedMARQFormer (`best_of_all_v2.pth`)
    model = UnifiedMARQFormer(device=device).to(device)
    ckpt = torch.load(CKPT_PATH, map_location=device, weights_only=False)
    model.model.Qformer.load_state_dict(ckpt["qformer.Qformer"])
    with torch.no_grad():
        model.model.query_tokens.copy_(ckpt["query_tokens"].to(device))
    model.model.text_proj.load_state_dict(ckpt["text_proj"])
    model.pooler.load_state_dict(ckpt["pooler"])
    model.regressor_mm.load_state_dict(ckpt["regressor_mm"])
    model.regressor_text.load_state_dict(ckpt["regressor_text"])
    model.desc_heads_l4.load_state_dict(ckpt["desc_heads_l4"])
    model.desc_heads_l10.load_state_dict(ckpt["desc_heads_l10"])
    model.eval()

    # Pre-build dataset structures for the 5 Balanced N=800 splits
    ds_specs = [
        ("EvalMI-Val (800)", val_800, 0.20, 0.20),
        ("AGHI-QA (800)", aghi_800, 0.35, 0.25),
        ("AGIQA-20K (800)", a20k_800, 0.20, 0.20),
        ("Q-Eval (800)", qeval_800, 0.35, 0.25),
        ("HPDv2 (800)", hpd_800, 0.35, 0.15),
    ]

    prepped_datasets = {}
    for ds_name, d_dict, in_w, post_w in ds_specs:
        gt = d_dict["gt"].numpy()
        pred_zs = d_dict["pred_zs"].numpy()
        zs_srcc, zs_plcc = compute_srcc_plcc(pred_zs, gt)
        s1 = d_dict["S1_pt_gen"].numpy()
        s3 = d_dict["S3_pt_4d"].numpy()
        y_fused_4 = d_dict["y_fused_ae50_full"]

        with torch.no_grad():
            w_dev, _, _, _, s_cos_0, y_cos_0 = meta_net(
                d_dict["t_eva"].to(device),
                d_dict["v_eva"].to(device),
                d_dict["t_prompt"].to(device),
                d_dict["v_qformer"].to(device),
            )
            w_cpu = w_dev.cpu()
            y_cos_0_np = np.clip(y_cos_0.cpu().numpy(), 0.0, 1.0)

        y_fus_pure = (w_cpu * y_fused_4).sum(dim=-1).numpy()
        y_fus = 0.92 * y_fus_pure + 0.08 * y_cos_0_np
        use_s1_s3 = ("Q-Eval" in ds_name) or ("HPDv2" in ds_name)
        y_pr_blend = (0.35 * s1 + 0.15 * s3 + 0.50 * y_fus_pure) if use_s1_s3 else (0.50 * s1 + 0.50 * y_fus_pure)
        y_pr_inloop = (0.35 * s1 + 0.15 * s3 + 0.50 * y_fus) if use_s1_s3 else (0.50 * s1 + 0.50 * y_fus)

        is_evalmi = ("EvalMI" in ds_name)
        beta0 = 0.0 if is_evalmi else (post_w * float(1.0 - np.exp(-15.0 / 2.5)))
        y_st0 = (1.0 - beta0) * pred_zs + beta0 * y_pr_blend
        s0_srcc, s0_plcc = compute_srcc_plcc(y_st0, gt)

        prepped_batches = prepare_tokenized_batches(
            model, d_dict, w_cpu, torch.tensor(y_pr_inloop, dtype=torch.float32), in_w, device
        )
        prepped_datasets[ds_name] = {
            "prepped_batches": prepped_batches,
            "gt": gt,
            "zs_srcc": round(zs_srcc, 4),
            "zs_plcc": round(zs_plcc, 4),
            "s0_srcc": round(s0_srcc, 4),
            "s0_plcc": round(s0_plcc, 4),
            "y_pr_blend": y_pr_blend,
            "post_w": post_w,
            "is_evalmi": is_evalmi,
        }

    # Define all experiments across Blocks 1, 2, 3:
    # Tuple format: (block_name, exp_name, (w_d10, w_d4, w_itc, w_pri, w_cos))
    experiments = [
        # BLOCK 1: Single-Loss Standalone Isolation (1-by-1 Only)
        ("Block1_SingleLoss", "1.1_Only_L_Desc_L10 (1,0,0,0,0)", (1.00, 0.00, 0.00, 0.00, 0.00)),
        ("Block1_SingleLoss", "1.2_Only_L_Desc_L4 (0,1,0,0,0)", (0.00, 1.00, 0.00, 0.00, 0.00)),
        ("Block1_SingleLoss", "1.3_Only_L_ITC (0,0,1,0,0)", (0.00, 0.00, 1.00, 0.00, 0.00)),
        ("Block1_SingleLoss", "1.4_Only_L_Prior_MSE (0,0,0,1,0)", (0.00, 0.00, 0.00, 1.00, 0.00)),
        ("Block1_SingleLoss", "1.5_Only_L_Cos128_TTA (0,0,0,0,1)", (0.00, 0.00, 0.00, 0.00, 1.00)),

        # BLOCK 2: Cumulative Forward Addition & Leave-One-Out Attribution
        ("Block2_Attribution", "2.1_Dual_AE50_Only (0.7,0.3,0,0,0)", (0.70, 0.30, 0.00, 0.00, 0.00)),
        ("Block2_Attribution", "2.2_2Loss_Prior_ITC (0,0,0.5,1.0,0)", (0.00, 0.00, 0.50, 1.00, 0.00)),
        ("Block2_Attribution", "2.3_Dual_AE50_plus_ITC (0.7,0.3,0.5,0,0)", (0.70, 0.30, 0.50, 0.00, 0.00)),
        ("Block2_Attribution", "2.4_Dual_AE50_plus_Prior (0.7,0.3,0,0.4,0)", (0.70, 0.30, 0.00, 0.40, 0.00)),
        ("Block2_Attribution", "2.5_Full_w/o_L_ITC (0.7,0.3,0,0.4,0.15)", (0.70, 0.30, 0.00, 0.40, 0.15)),
        ("Block2_Attribution", "2.6_Full_5Loss_ITC0.25 (0.7,0.3,0.25,0.4,0.15)", (0.70, 0.30, 0.25, 0.40, 0.15)),
        ("Block2_Attribution", "2.7_Full_w/o_L_Desc_L10 (0,0.3,0.25,0.4,0.15)", (0.00, 0.30, 0.25, 0.40, 0.15)),
        ("Block2_Attribution", "2.8_Full_w/o_L_Desc_L4 (0.7,0,0.25,0.4,0.15)", (0.70, 0.00, 0.25, 0.40, 0.15)),
        ("Block2_Attribution", "2.9_Full_w/o_L_Prior (0.7,0.3,0.25,0,0.15)", (0.70, 0.30, 0.25, 0.00, 0.15)),
        ("Block2_Attribution", "2.10_Full_w/o_L_Cos128 (0.7,0.3,0.25,0.4,0)", (0.70, 0.30, 0.25, 0.40, 0.00)),

        # BLOCK 3A: Layer-10 vs Layer-4 Depth Ratio Sweep
        ("Block3A_LayerRatio", "3A.1_L10=1.0_L4=0.0 (1.0,0.0,0,0.4,0.15)", (1.00, 0.00, 0.00, 0.40, 0.15)),
        ("Block3A_LayerRatio", "3A.2_L10=0.7_L4=0.3 (0.7,0.3,0,0.4,0.15)", (0.70, 0.30, 0.00, 0.40, 0.15)),
        ("Block3A_LayerRatio", "3A.3_L10=0.5_L4=0.5 (0.5,0.5,0,0.4,0.15)", (0.50, 0.50, 0.00, 0.40, 0.15)),
        ("Block3A_LayerRatio", "3A.4_L10=0.3_L4=0.7 (0.3,0.7,0,0.4,0.15)", (0.30, 0.70, 0.00, 0.40, 0.15)),
        ("Block3A_LayerRatio", "3A.5_L10=0.0_L4=1.0 (0.0,1.0,0,0.4,0.15)", (0.00, 1.00, 0.00, 0.40, 0.15)),

        # BLOCK 3B: ITC Weight Sweep
        ("Block3B_ITCSweep", "3B.1_wITC=0.00 (0.7,0.3,0.00,0.4,0.15)", (0.70, 0.30, 0.00, 0.40, 0.15)),
        ("Block3B_ITCSweep", "3B.2_wITC=0.10 (0.7,0.3,0.10,0.4,0.15)", (0.70, 0.30, 0.10, 0.40, 0.15)),
        ("Block3B_ITCSweep", "3B.3_wITC=0.25 (0.7,0.3,0.25,0.4,0.15)", (0.70, 0.30, 0.25, 0.40, 0.15)),
        ("Block3B_ITCSweep", "3B.4_wITC=0.50 (0.7,0.3,0.50,0.4,0.15)", (0.70, 0.30, 0.50, 0.40, 0.15)),
        ("Block3B_ITCSweep", "3B.5_wITC=1.00 (0.7,0.3,1.00,0.4,0.15)", (0.70, 0.30, 1.00, 0.40, 0.15)),

        # BLOCK 3C: In-Loop Prior Weight Sweep
        ("Block3C_PriorSweep", "3C.1_wPri=0.00 (0.7,0.3,0.00,0.00,0.15)", (0.70, 0.30, 0.00, 0.00, 0.15)),
        ("Block3C_PriorSweep", "3C.2_wPri=0.20 (0.7,0.3,0.00,0.20,0.15)", (0.70, 0.30, 0.00, 0.20, 0.15)),
        ("Block3C_PriorSweep", "3C.3_wPri=0.40 (0.7,0.3,0.00,0.40,0.15)", (0.70, 0.30, 0.00, 0.40, 0.15)),
        ("Block3C_PriorSweep", "3C.4_wPri=0.80 (0.7,0.3,0.00,0.80,0.15)", (0.70, 0.30, 0.00, 0.80, 0.15)),

        # BLOCK 3D: Live 128D Cosine Weight Sweep
        ("Block3D_Cos128Sweep", "3D.1_wCos=0.00 (0.7,0.3,0.00,0.40,0.00)", (0.70, 0.30, 0.00, 0.40, 0.00)),
        ("Block3D_Cos128Sweep", "3D.2_wCos=0.05 (0.7,0.3,0.00,0.40,0.05)", (0.70, 0.30, 0.00, 0.40, 0.05)),
        ("Block3D_Cos128Sweep", "3D.3_wCos=0.15 (0.7,0.3,0.00,0.40,0.15)", (0.70, 0.30, 0.00, 0.40, 0.15)),
        ("Block3D_Cos128Sweep", "3D.4_wCos=0.35 (0.7,0.3,0.00,0.40,0.35)", (0.70, 0.30, 0.00, 0.40, 0.35)),
    ]

    # Deduplicate unique weight tuples so each unique (w_d10, w_d4, w_itc, w_pri, w_cos) is computed once per dataset!
    unique_tuples = []
    for _, _, wt in experiments:
        if wt not in unique_tuples:
            unique_tuples.append(wt)

    print(f"\n[Running {len(unique_tuples)} Unique 5-Loss Weight Combinations Across 5 Balanced N=800 Datasets]...")
    cache_results = {}

    for idx_u, wt in enumerate(unique_tuples, start=1):
        t_u = time.time()
        cache_results[wt] = {}
        for ds_name, _ in [(x[0], x[1]) for x in ds_specs]:
            p_ds = prepped_datasets[ds_name]
            res_ds = run_5loss_ablation_on_dataset(
                model=model,
                meta_net=meta_net,
                prepped_batches=p_ds["prepped_batches"],
                gt_np=p_ds["gt"],
                zs_srcc=p_ds["zs_srcc"],
                zs_plcc=p_ds["zs_plcc"],
                s0_srcc=p_ds["s0_srcc"],
                s0_plcc=p_ds["s0_plcc"],
                y_pr_blend_np=p_ds["y_pr_blend"],
                post_w=p_ds["post_w"],
                is_evalmi=p_ds["is_evalmi"],
                weights_tuple=wt,
                device=device,
                lr=1.0e-3,
                eval_steps=ABLATION_STEPS,
            )
            cache_results[wt][ds_name] = res_ds

        print(
            f"  [{idx_u:2d}/{len(unique_tuples):2d}] Weights={wt} ({time.time()-t_u:.1f}s) -> "
            f"AGHI={cache_results[wt]['AGHI-QA (800)']['tta_step15_srcc']:.4f} (Pure={cache_results[wt]['AGHI-QA (800)']['pure_step15_srcc']:.4f}) | "
            f"A20K={cache_results[wt]['AGIQA-20K (800)']['tta_step15_srcc']:.4f} (Pure={cache_results[wt]['AGIQA-20K (800)']['pure_step15_srcc']:.4f}) | "
            f"QEval={cache_results[wt]['Q-Eval (800)']['tta_step15_srcc']:.4f} (Pure={cache_results[wt]['Q-Eval (800)']['pure_step15_srcc']:.4f}) | "
            f"HPD={cache_results[wt]['HPDv2 (800)']['tta_step05_srcc']:.4f}"
        )

    # Assemble long & wide DataFrames for all 4 Blocks
    all_rows = []
    wide_rows = []
    for block_name, exp_name, wt in experiments:
        w_d10, w_d4, w_itc, w_pri, w_cos = wt
        w_row = {
            "block": block_name,
            "experiment": exp_name,
            "w_d10": w_d10,
            "w_d4": w_d4,
            "w_itc": w_itc,
            "w_pri": w_pri,
            "w_cos": w_cos,
        }
        ood_tta_gains = []
        ood_pure_gains = []
        for ds_name, _, _, _ in ds_specs:
            r = cache_results[wt][ds_name]
            all_rows.append({
                "block": block_name,
                "experiment": exp_name,
                "dataset": ds_name,
                "w_d10": w_d10,
                "w_d4": w_d4,
                "w_itc": w_itc,
                "w_pri": w_pri,
                "w_cos": w_cos,
                **r,
            })
            short = ds_name.split(" ")[0]
            w_row[f"{short}_Pure_S15"] = r["pure_step15_srcc"]
            w_row[f"{short}_TTA_S5"] = r["tta_step05_srcc"]
            w_row[f"{short}_TTA_S15"] = r["tta_step15_srcc"]
            w_row[f"{short}_Best_TTA"] = r["best_tta_srcc"]
            if "EvalMI" not in ds_name:
                ood_tta_gains.append(r["tta_step15_srcc"] - r["zs_srcc"])
                ood_pure_gains.append(r["pure_step15_srcc"] - r["zs_srcc"])
        w_row["Mean_OOD_Pure_Gain_S15"] = round(float(np.mean(ood_pure_gains)), 4)
        w_row["Mean_OOD_TTA_Gain_S15"] = round(float(np.mean(ood_tta_gains)), 4)
        wide_rows.append(w_row)

    df_long = pd.DataFrame(all_rows)
    df_wide = pd.DataFrame(wide_rows)

    long_csv = os.path.join(OUT_DIR, "ablation_5loss_tta_contributions_long.csv")
    wide_csv = os.path.join(OUT_DIR, "ablation_5loss_tta_contributions_wide.csv")
    df_long.to_csv(long_csv, index=False)
    df_wide.to_csv(wide_csv, index=False)

    print("\n================ 4-BLOCK TTA LOSS CONTRIBUTION & WEIGHTAGE SUMMARY (WIDE) ================")
    print(df_wide.to_string(index=False))
    print(f"\n✓ Saved Long CSV: {long_csv}")
    print(f"✓ Saved Wide CSV: {wide_csv} in {(time.time() - t0)/60.0:.2f} minutes")


if __name__ == "__main__":
    main()
