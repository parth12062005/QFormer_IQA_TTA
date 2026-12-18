#!/usr/bin/env python3
"""
Evaluates our Locked `Pipeline A` (`L10OnlyMeanPoolQFormer` + Clean `384D` Unshared `MetaNet` +
Locked 4-Loss Stage 2 TTA with `y_inloop = y_prior = 0.50 * S_holistic + 0.50 * y_MG4` and
Simple Constant Linear Mixing) under:
  1. `1_LN_Only`           : Unfreezes ONLY Q-Former BERT LayerNorm weights & biases (`66,048` params), `query_tokens` frozen
  2. `2_Query_Only`        : Unfreezes ONLY the 32 visual query tokens (`24,576` params, Locked Pipeline A)
  3. `3_Both_Query_and_LN` : Unfreezes BOTH `query_tokens` + Q-Former BERT LayerNorms (`90,624` params)
across:
  - `EvalMI-Val (800)`
  - `AGHI-QA (800)`
  - `AGIQA-20K (800)`
  - `AGIQA-20K-Full (1320)`
  - `Q-Eval-Sub (500)`
  - `Q-Eval (800)`
"""

import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import sys
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/scratch")
from train_qformer_best_of_all_v2 import (
    compute_srcc_plcc,
    EMBEDDINGS_PT,
    CROSS_EMBEDDINGS_PT,
    OUT_DIR,
)
from train_eval_4aspect_metagate import (
    compute_weighted_aux_cosine_loss,
)
from train_eval_metanet_full3k_ae50_softmax import (
    GALLERY_CACHE_PT,
    EVALMI_METAGATE_BUNDLE_PT,
    SEED,
    set_seed,
)
from eval_balanced_800_all_datasets import (
    EVALMI_VAL800_CACHE_PT,
    QEVAL_FULL_CACHE_PT,
    TARGET_N,
    subsample_cached_data_dict,
)
from ablation_clean_384d_unshared_metanet import CleanMetaNet
from run_pipeline_a_sequential_l10only_meanpool import (
    L10OnlyMeanPoolQFormer,
    pretokenize_split_batches,
    refresh_split_features_with_model,
    EVAL_STEPS,
    ALPHA_COS,
)


def configure_pipeline_a_tta_params(model, param_mode="ln_only"):
    """
    Configures trainable parameters on `L10OnlyMeanPoolQFormer`:
      - `ln_only`:    ONLY `nn.LayerNorm` inside `model.model.Qformer` (66,048 params)
      - `query_only`: ONLY `model.model.query_tokens` (24,576 params)
      - `both`:       BOTH `query_tokens` + `model.model.Qformer` LayerNorms (90,624 params)
    """
    for p in model.parameters():
        p.requires_grad_(False)

    tta_params = []
    if param_mode in ("query_only", "both"):
        model.model.query_tokens.requires_grad_(True)
        tta_params.append(model.model.query_tokens)

    if param_mode in ("ln_only", "both"):
        for _, module in model.model.Qformer.named_modules():
            if isinstance(module, nn.LayerNorm):
                for p in module.parameters():
                    p.requires_grad_(True)
                    tta_params.append(p)

    n_params = sum(p.numel() for p in tta_params)
    return tta_params, n_params


def snapshot_qformer_tta_state(model):
    q_snap = model.model.query_tokens.detach().clone()
    ln_snap = {}
    for name, module in model.model.Qformer.named_modules():
        if isinstance(module, nn.LayerNorm):
            ln_snap[name] = (
                module.weight.detach().clone(),
                module.bias.detach().clone(),
            )
    return q_snap, ln_snap


def restore_qformer_tta_state(model, q_snap, ln_snap):
    with torch.no_grad():
        model.model.query_tokens.copy_(q_snap)
        for name, module in model.model.Qformer.named_modules():
            if name in ln_snap:
                w_s, b_s = ln_snap[name]
                module.weight.copy_(w_s)
                module.bias.copy_(b_s)


def run_pipeline_a_tta_by_param_mode(
    model,
    meta_net,
    d_dict,
    tok_batches,
    post_w,
    is_evalmi,
    device,
    param_mode="ln_only",
    lr=1e-3,
    eval_steps=EVAL_STEPS,
):
    max_step = max(eval_steps)
    for p in meta_net.parameters():
        p.requires_grad_(False)
    meta_net.eval()

    tta_params, n_trainable = configure_pipeline_a_tta_params(model, param_mode=param_mode)
    q_snap, ln_snap = snapshot_qformer_tta_state(model)

    gt_np = d_dict["gt"].numpy()
    pred_zs_np = d_dict["pred_zs"].numpy()
    zs_srcc, zs_plcc = compute_srcc_plcc(pred_zs_np, gt_np)
    s1_np = d_dict["S1_pt_gen"].numpy()
    y_fused_4 = d_dict["y_fused_ae50_full"]

    with torch.no_grad():
        w_dev, _, _, _, _, y_cos_0 = meta_net(
            d_dict["t_prompt"].to(device), d_dict["v_qformer"].to(device)
        )
        w_cpu = w_dev.cpu()
        y_cos_np = y_cos_0.cpu().numpy()

    y_fus_pure = (w_cpu * y_fused_4).sum(dim=-1).numpy()
    y_mg4_np = (1.0 - ALPHA_COS) * y_fus_pure + ALPHA_COS * y_cos_np
    mg4_srcc, mg4_plcc = compute_srcc_plcc(y_mg4_np, gt_np)

    # Locked 01_LOO_NoZS In-Loop Prior: y_inloop = y_prior = 0.50 * S_holistic + 0.50 * y_MG4
    y_prior_np = 0.50 * s1_np + 0.50 * y_mg4_np
    pri_srcc, pri_plcc = compute_srcc_plcc(y_prior_np, gt_np)

    beta_const = 0.0 if is_evalmi else post_w
    y_st0 = (1.0 - beta_const) * pred_zs_np + beta_const * y_prior_np
    s0_srcc, s0_plcc = compute_srcc_plcc(y_st0, gt_np)

    pure_by_step = {s: [] for s in eval_steps}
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

            if (s - 1) in eval_steps:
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

        restore_qformer_tta_state(model, q_snap, ln_snap)

    res = {
        "trainable_params": n_trainable,
        "zs_srcc": round(zs_srcc, 4),
        "zs_plcc": round(zs_plcc, 4),
        "mg4_srcc": round(mg4_srcc, 4),
        "mg4_plcc": round(mg4_plcc, 4),
        "prior_srcc": round(pri_srcc, 4),
        "prior_plcc": round(pri_plcc, 4),
        "step00_srcc": round(s0_srcc, 4),
        "step00_plcc": round(s0_plcc, 4),
    }

    best_pure_s, best_pure_p, best_pure_step = zs_srcc, zs_plcc, 0
    best_tta_s, best_tta_p, best_tta_step = s0_srcc, s0_plcc, 0

    for s in eval_steps:
        pure_s = torch.cat(pure_by_step[s]).numpy()
        ps_pure, pp_pure = compute_srcc_plcc(pure_s, gt_np)
        bl_s = (1.0 - beta_const) * pure_s + beta_const * y_prior_np
        ts, tp = compute_srcc_plcc(bl_s, gt_np)

        res[f"pure_step{s:02d}_srcc"] = round(ps_pure, 4)
        res[f"pure_step{s:02d}_plcc"] = round(pp_pure, 4)
        res[f"tta_step{s:02d}_srcc"] = round(ts, 4)
        res[f"tta_step{s:02d}_plcc"] = round(tp, 4)

        if ps_pure > best_pure_s:
            best_pure_s, best_pure_p, best_pure_step = ps_pure, pp_pure, s
        if ts > best_tta_s:
            best_tta_s, best_tta_p, best_tta_step = ts, tp, s

    res["best_pure_step"] = best_pure_step
    res["best_pure_srcc"] = round(best_pure_s, 4)
    res["best_pure_plcc"] = round(best_pure_p, 4)
    res["delta_pure_vs_zs"] = round(best_pure_s - zs_srcc, 4)

    res["best_tta_step"] = best_tta_step
    res["best_tta_srcc"] = round(best_tta_s, 4)
    res["best_tta_plcc"] = round(best_tta_p, 4)
    res["delta_tta_vs_zs"] = round(best_tta_s - zs_srcc, 4)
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

    val_800 = torch.load(EVALMI_VAL800_CACHE_PT, map_location="cpu", weights_only=False)
    aghi_800 = bundle["aghi_data"]
    a20k_1320 = bundle["a20k_data"]
    qeval_500 = bundle["qeval_data"]

    rng_a20k = np.random.RandomState(SEED)
    a20k_idx800 = np.sort(rng_a20k.choice(len(a20k_1320["df"]), size=TARGET_N, replace=False))
    a20k_800 = subsample_cached_data_dict(a20k_1320, a20k_idx800, batch_size=64)

    qeval_full = torch.load(QEVAL_FULL_CACHE_PT, map_location="cpu", weights_only=False)
    rng_qeval = np.random.RandomState(SEED)
    qeval_idx800 = np.sort(rng_qeval.choice(len(qeval_full["df"]), size=TARGET_N, replace=False))
    qeval_800 = subsample_cached_data_dict(qeval_full, qeval_idx800, batch_size=64)

    qf_seq_ckpt = os.path.join(OUT_DIR, "qformer_l10only_meanpool_seq.pth")
    meta_seq_ckpt = os.path.join(OUT_DIR, "metanet_l10only_meanpool_seq.pth")

    model = L10OnlyMeanPoolQFormer(device=device, tap_deep=10).to(device)
    model.load_state_dict(torch.load(qf_seq_ckpt, map_location=device, weights_only=False))
    model.eval()

    meta_net = CleanMetaNet(hidden_dim=128, dropout=0.15, temp=0.65, use_shared=False, use_cos_in_gate=False).to(device)
    meta_net.load_state_dict(torch.load(meta_seq_ckpt, map_location=device, weights_only=False))
    meta_net.eval()

    eval_splits = [
        ("EvalMI-Val (800)", val_800, 0.0, True),
        ("AGHI-QA (800)", aghi_800, 0.25, False),
        ("AGIQA-20K (800)", a20k_800, 0.20, False),
        ("AGIQA-20K-Full (1320)", a20k_1320, 0.20, False),
        ("Q-Eval-Sub (500)", qeval_500, 0.25, False),
        ("Q-Eval (800)", qeval_800, 0.25, False),
    ]

    tok_by_name = {}
    for sp_name, d_sp, _, _ in eval_splits:
        tok_by_name[sp_name] = pretokenize_split_batches(model, d_sp)
        refresh_split_features_with_model(
            model, d_sp, tok_by_name[sp_name], merged_emb, galleries, device, mask_self=False
        )

    # Load existing `2_Query_Only` results from `pipeline_a_sequential_l10only_results.csv`
    base_csv = os.path.join(OUT_DIR, "pipeline_a_sequential_l10only_results.csv")
    df_query_only = pd.read_csv(base_csv)

    all_rows = []
    for ds_name, d_sp, post_w, is_evalmi in eval_splits:
        print(f"\n>>> Dataset: {ds_name}")
        for mode_label, p_mode in [
            ("1_LN_Only (66,048 params)", "ln_only"),
            ("2_Query_Only (24,576 params)", "query_only"),
            ("3_Both_Query_and_LN (90,624 params)", "both"),
        ]:
            if p_mode == "query_only" and (df_query_only["dataset"] == ds_name).any():
                r_q = df_query_only[df_query_only["dataset"] == ds_name].iloc[0].to_dict()
                r_q["param_mode"] = mode_label
                r_q["trainable_params"] = 24576
                all_rows.append(r_q)
                res = r_q
            else:
                res = run_pipeline_a_tta_by_param_mode(
                    model=model,
                    meta_net=meta_net,
                    d_dict=d_sp,
                    tok_batches=tok_by_name[ds_name],
                    post_w=post_w,
                    is_evalmi=is_evalmi,
                    device=device,
                    param_mode=p_mode,
                    lr=1e-3,
                    eval_steps=EVAL_STEPS,
                )
                row_d = {
                    "pipeline": "Pipeline_A_Sequential_L10Only_MeanPool",
                    "dataset": ds_name,
                    "param_mode": mode_label,
                    **res,
                }
                all_rows.append(row_d)

            print(
                f"  [{mode_label:<35}] ZS={res['zs_srcc']:.4f} | S00={res['step00_srcc']:.4f} | "
                f"Pure: S01={res['pure_step01_srcc']:.4f}, S05={res['pure_step05_srcc']:.4f}, S10={res['pure_step10_srcc']:.4f}, "
                f"S15={res['pure_step15_srcc']:.4f}, S20={res['pure_step20_srcc']:.4f}, S25={res['pure_step25_srcc']:.4f} "
                f"(Best={res['best_pure_srcc']:.4f} @S{int(res['best_pure_step']):02d}) | "
                f"Final: S01={res['tta_step01_srcc']:.4f}, S05={res['tta_step05_srcc']:.4f}, S10={res['tta_step10_srcc']:.4f}, "
                f"S15={res['tta_step15_srcc']:.4f}, S20={res['tta_step20_srcc']:.4f}, S25={res['tta_step25_srcc']:.4f} "
                f"(Best={res['best_tta_srcc']:.4f} @S{int(res['best_tta_step']):02d})"
            )

    out_csv = os.path.join(OUT_DIR, "pipeline_a_ln_only_vs_query_only_results.csv")
    pd.DataFrame(all_rows).to_csv(out_csv, index=False)
    print(f"\n✓ Saved Pipeline A LN_Only vs Query_Only vs Both CSV to {out_csv} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
