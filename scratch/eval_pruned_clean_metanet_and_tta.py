#!/usr/bin/env python3
"""
Evaluate Pruned Clean Stage 1 `MOSCalibratedHadamardMetaNet` (Removing `L_Blk4x32`, `L_Bal`, `L_Cos_Rank`, `L_Cos_Corr`, `L_Cos_Cal`)
Across Stage 1 (All 9 Splits) and Stage 2 (25-Step `BS=64` `Query_Only` Episodic TTA Across All 5 Balanced `N=800` Splits).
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
from run_finalized_evaclip_3loss_metanet_2loss_tta_best_of_all_v2 import (
    attach_full3000_ae50_softmax_clean,
)
from ablation_tta_5loss_contributions_and_weights import fast_forward_qformer
from ablation_stage1_metanet_loo_and_minimal import (
    train_metanet_with_loss_weights,
    evaluate_metanet_loo_split,
)

EVAL_STEPS = (1, 5, 10, 15, 20, 25)


def run_tta_for_pruned_metanet(
    model,
    meta_net,
    d_dict,
    cached_tok_batches,
    w_aspect_all,
    y_pr_inloop_np,
    y_pr_blend_np,
    zs_srcc,
    zs_plcc,
    mg4_srcc,
    mg4_plcc,
    s0_srcc,
    s0_plcc,
    l_itc,
    in_w,
    post_w,
    w_cos_tta,
    is_evalmi,
    device,
    lr=1e-3,
    eval_steps=EVAL_STEPS,
):
    max_step = max(eval_steps)
    for p in meta_net.parameters():
        p.requires_grad_(False)
    meta_net.eval()

    tta_params, _ = configure_tta_subset(model, param_mode="query_only")
    q_snap, ln_snap = snapshot_tta_state(model)

    pure_by_step = {s: [] for s in eval_steps}
    t_prompt_all = d_dict["t_prompt"]
    y_prior_t = torch.from_numpy(y_pr_inloop_np).float()

    for cb in cached_tok_batches:
        idxs_cpu = cb["idxs"]
        img_emb = cb["img_emb"].to(device, dtype=torch.float32, non_blocking=True)
        img_atts = torch.ones(img_emb.size()[:-1], dtype=torch.long, device=device)
        input_ids = cb["input_ids"].to(device, non_blocking=True)
        mm_mask = cb["mm_mask"].to(device, non_blocking=True)
        tgt_embs = cb["tgt_embs"].to(device, non_blocking=True)
        has_emb = cb["has_emb"].to(device, non_blocking=True)
        pred_zs = cb["pred_zs"].to(device, non_blocking=True)
        text_feat_fixed = cb["text_feat_fixed"].to(device, non_blocking=True)

        w_b = w_aspect_all[idxs_cpu].to(device, non_blocking=True)
        y_prior_b = y_prior_t[idxs_cpu].to(device, non_blocking=True)
        y_inloop = (1.0 - in_w) * pred_zs + in_w * y_prior_b
        tp_b = t_prompt_all[idxs_cpu].to(device, non_blocking=True) if w_cos_tta > 0.0 else None

        optimizer = torch.optim.AdamW(tta_params, lr=lr)
        for s in range(1, max_step + 1):
            optimizer.zero_grad()
            pred_mm, mm_mean, mm_proj, pred_l4, pred_l10 = fast_forward_qformer(
                model, img_emb, img_atts, input_ids, mm_mask, need_l4_l10=True
            )

            if (s - 1) in eval_steps:
                pure_by_step[s - 1].append(pred_mm.detach().cpu())

            l_d10 = compute_weighted_aux_cosine_loss(pred_l10, tgt_embs, has_emb, w_b)
            l_d4 = compute_weighted_aux_cosine_loss(pred_l4, tgt_embs, has_emb, w_b)
            loss = 0.70 * l_d10 + 0.30 * l_d4

            if l_itc > 0.0:
                mm_norm = F.normalize(mm_proj, dim=-1)
                loss_itc = (1.0 - (mm_norm * text_feat_fixed).sum(dim=-1)).mean()
                loss = loss + l_itc * loss_itc

            if in_w > 0.0:
                loss_pri = F.mse_loss(pred_mm, y_inloop.detach())
                loss = loss + 0.40 * loss_pri

            if w_cos_tta > 0.0:
                v_qf_live = F.normalize(mm_mean, dim=-1)
                _, _, _, _, _, y_cos_live = meta_net(tp_b, v_qf_live)
                loss_cos = F.mse_loss(y_cos_live, y_inloop.detach())
                loss = loss + w_cos_tta * loss_cos

            loss.backward()
            optimizer.step()

        with torch.no_grad():
            pred_mm_end, _, _, _, _ = fast_forward_qformer(
                model, img_emb, img_atts, input_ids, mm_mask, need_l4_l10=False
            )
            pure_by_step[max_step].append(pred_mm_end.cpu())

        restore_tta_state(model, q_snap, ln_snap)

    gt_np = d_dict["gt"].numpy()
    res = {
        "zs_srcc": round(zs_srcc, 4),
        "zs_plcc": round(zs_plcc, 4),
        "mg4_srcc": round(mg4_srcc, 4),
        "mg4_plcc": round(mg4_plcc, 4),
        "step00_srcc": round(s0_srcc, 4),
        "step00_plcc": round(s0_plcc, 4),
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
    res["delta_tta_vs_zs"] = round(best_tta_s - zs_srcc, 4)
    res["delta_pure_vs_zs"] = round(best_pure_s - zs_srcc, 4)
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

    all_splits = [
        ("EvalMI-Train (800)", train_data, 0.0, True),
        ("EvalMI-Val (400)", val_400, 0.0, False),
        ("EvalMI-Val (800)", val_800, 0.0, False),
        ("AGHI-QA (800)", aghi_800, 0.25, False),
        ("AGIQA-20K (800)", a20k_800, 0.20, False),
        ("AGIQA-20K-Full (1320)", a20k_1320, 0.20, False),
        ("Q-Eval (800)", qeval_800, 0.25, False),
        ("Q-Eval-Sub (500)", qeval_500, 0.25, False),
        ("HPDv2 (800)", hpd_800, 0.15, False),
    ]
    for _, d_sp, _, m_self in all_splits:
        attach_full3000_ae50_softmax_clean(d_sp, merged_emb, galleries, device, tau_g=0.03, mask_self=m_self)

    img_names_tr = train_data["df"]["image_name"].astype(str).str.strip().tolist()
    tgt_ae50_tr = torch.zeros((len(img_names_tr), 4, 50), dtype=torch.float32)
    for row_i, nm in enumerate(img_names_tr):
        if nm in merged_emb:
            tgt_ae50_tr[row_i] = merged_emb[nm].float()

    # Removed: L_Blk4x32 (0), L_Bal (0), L_Cos_Rank (0), L_Cos_Corr (0), L_Cos_Cal (0)
    pruned_5loss_cfg = {
        "w_mse": 1.00,
        "w_rank": 0.50,
        "w_kl": 0.35,
        "w_bal": 0.00,
        "w_ent": 0.02,
        "w_mbt": 0.06,
        "w_blk": 0.00,
        "w_cos_rank": 0.00,
        "w_cos_corr": 0.00,
        "w_cos_cal": 0.00,
        "alpha_cos": 0.08,
    }
    pruned_4loss_cfg = {**pruned_5loss_cfg, "w_ent": 0.00}
    full_10loss_cfg = {
        "w_mse": 1.00,
        "w_rank": 0.50,
        "w_kl": 0.35,
        "w_bal": 0.10,
        "w_ent": 0.02,
        "w_mbt": 0.06,
        "w_blk": 0.05,
        "w_cos_rank": 0.15,
        "w_cos_corr": 0.10,
        "w_cos_cal": 0.12,
        "alpha_cos": 0.08,
    }

    configs = [
        ("00_Full_10Loss_Unified_MOS", full_10loss_cfg),
        ("01_Pruned_5Loss (w/ Entropy)", pruned_5loss_cfg),
        ("02_Pruned_4Loss (No Entropy)", pruned_4loss_cfg),
    ]

    print("\n=======================================================================================")
    print("=== STAGE 1: PRUNED CLEAN METANET vs. FULL 10-LOSS METANET ACROSS ALL 9 SPLITS      ===")
    print("=======================================================================================")

    trained_nets = {}
    stage1_rows = []
    ood_800 = ["AGHI-QA (800)", "AGIQA-20K (800)", "Q-Eval (800)", "HPDv2 (800)"]

    for name, cfg in configs:
        net, best_val = train_metanet_with_loss_weights(
            train_data, val_400, tgt_ae50_tr, device, cfg, epochs=60, lr=1.5e-3
        )
        trained_nets[name] = net
        print(f"\n>>> `{name}` | Best Val-400 MG4 SRCC = {best_val:.4f}")
        res_map = {}
        for ds_name, d_sp, post_w, _ in all_splits:
            r = evaluate_metanet_loo_split(net, cfg["alpha_cos"], ds_name, d_sp, post_w, device)
            res_map[ds_name] = r
            stage1_rows.append({"variant": name, "dataset": ds_name, **r})
            print(
                f"  [{ds_name:22s}] MG4={r['mg4_srcc']:.4f}/{r['mg4_plcc']:.4f} (PureFus={r['pure_fus_srcc']:.4f}) | "
                f"Cos128={r['cos128_srcc']:.4f} (Diag={r['diag_corr']:+.4f}, Gap={r['gap_hi_lo']:+.4f}) | "
                f"Prior={r['prior_srcc']:.4f} | Step0={r['step0_srcc']:.4f}"
            )
        m_mg4 = np.mean([res_map[d]["mg4_srcc"] for d in ood_800])
        m_pri = np.mean([res_map[d]["prior_srcc"] for d in ood_800])
        m_diag = np.mean([res_map[d]["diag_corr"] for d in ood_800])
        print(f"  --> Mean OOD (800): MG4 = {m_mg4:.4f} | Prior = {m_pri:.4f} | DiagCorr = {m_diag:+.4f}")

    df_s1 = pd.DataFrame(stage1_rows)
    s1_csv = os.path.join(OUT_DIR, "pruned_clean_metanet_stage1.csv")
    df_s1.to_csv(s1_csv, index=False)

    print("\n=======================================================================================")
    print("=== STAGE 2: 25-STEP `BS=64` `Query_Only` EPISODIC TTA ON PRUNED CLEAN METANET      ===")
    print("=======================================================================================")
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

    tta_splits = [
        ("EvalMI-Val (800)", val_800, 0.35, 0.20, 0.20),
        ("AGHI-QA (800)", aghi_800, 0.0, 0.35, 0.25),
        ("AGIQA-20K (800)", a20k_800, 0.5, 0.0, 0.20),
        ("Q-Eval (800)", qeval_800, 0.0, 0.35, 0.25),
        ("HPDv2 (800)", hpd_800, 0.0, 0.35, 0.15),
    ]

    cached_tok_by_ds = {}
    for ds_name, d_dict, _, _, _ in tta_splits:
        tok_list = []
        for b in d_dict["cached_batches"]:
            prompts = b["prompts"]
            tok_p = model.model.tokenizer(
                prompts, return_tensors="pt", padding=True, truncation=True, max_length=128
            )
            B = len(prompts)
            q_atts = torch.ones((B, 32), dtype=torch.long)
            mm_mask = torch.cat([q_atts, tok_p.attention_mask], dim=1)
            tok_list.append({
                "idxs": b["idxs"],
                "img_emb": b["img_emb"],
                "input_ids": tok_p.input_ids,
                "mm_mask": mm_mask,
                "tgt_embs": b["tgt_embs"],
                "has_emb": b["has_emb"],
                "pred_zs": b["pred_zs"],
                "text_feat_fixed": b["text_feat_fixed"],
            })
        cached_tok_by_ds[ds_name] = tok_list

    # Run TTA for `02_Pruned_4Loss (No Entropy)` (which has identical MG4 to `01_Pruned_5Loss` to 0.0001)
    # under both w_cos_tta = 0.15 and w_cos_tta = 0.00
    tta_rows = []
    for tta_label, net_key, w_cos_tta in [
        ("01_Pruned_4Loss_MetaNet + 5Loss_TTA (w_cos=0.15)", "02_Pruned_4Loss (No Entropy)", 0.15),
        ("02_Pruned_4Loss_MetaNet + 4Loss_TTA (w_cos=0.00)", "02_Pruned_4Loss (No Entropy)", 0.00),
    ]:
        meta_net = trained_nets[net_key]
        print(f"\n>>> Running 25-Step TTA: `{tta_label}` ...")
        for ds_name, d_dict, l_itc, in_w, post_w in tta_splits:
            gt = d_dict["gt"].numpy()
            pred_zs = d_dict["pred_zs"].numpy()
            zs_srcc, zs_plcc = compute_srcc_plcc(pred_zs, gt)
            s1 = d_dict["S1_pt_gen"].numpy()
            s3 = d_dict["S3_pt_4d"].numpy()
            y_fused_4 = d_dict["y_fused_ae50_full"]

            with torch.no_grad():
                w_dev, _, _, _, _, y_cos_0 = meta_net(
                    d_dict["t_prompt"].to(device), d_dict["v_qformer"].to(device)
                )
                w_cpu = w_dev.cpu()
                y_cos_np = np.clip(y_cos_0.cpu().numpy(), 0.0, 1.0)

            y_fus_pure = (w_cpu * y_fused_4).sum(dim=-1).numpy()
            y_mg4 = 0.92 * y_fus_pure + 0.08 * y_cos_np
            mg4_s, mg4_p = compute_srcc_plcc(y_mg4, gt)

            use_s1_s3 = ("Q-Eval" in ds_name) or ("HPDv2" in ds_name)
            y_pr_blend = (0.35 * s1 + 0.15 * s3 + 0.50 * y_fus_pure) if use_s1_s3 else (0.50 * s1 + 0.50 * y_fus_pure)
            y_pr_inloop = (0.35 * s1 + 0.15 * s3 + 0.50 * y_mg4) if use_s1_s3 else (0.50 * s1 + 0.50 * y_mg4)

            beta0 = 0.0 if ("EvalMI" in ds_name) else (post_w * float(1.0 - np.exp(-15.0 / 2.5)))
            y_st0 = (1.0 - beta0) * pred_zs + beta0 * y_pr_blend
            s0_s, s0_p = compute_srcc_plcc(y_st0, gt)

            res_tta = run_tta_for_pruned_metanet(
                model=model,
                meta_net=meta_net,
                d_dict=d_dict,
                cached_tok_batches=cached_tok_by_ds[ds_name],
                w_aspect_all=w_cpu,
                y_pr_inloop_np=y_pr_inloop,
                y_pr_blend_np=y_pr_blend,
                zs_srcc=zs_srcc,
                zs_plcc=zs_plcc,
                mg4_srcc=mg4_s,
                mg4_plcc=mg4_p,
                s0_srcc=s0_s,
                s0_plcc=s0_p,
                l_itc=l_itc,
                in_w=in_w,
                post_w=post_w,
                w_cos_tta=w_cos_tta,
                is_evalmi=("EvalMI" in ds_name),
                device=device,
                lr=1e-3,
                eval_steps=EVAL_STEPS,
            )
            tta_rows.append({"tta_variant": tta_label, "dataset": ds_name, **res_tta})
            print(
                f"  [{ds_name:<18}] ZS={res_tta['zs_srcc']:.4f} | MG4={res_tta['mg4_srcc']:.4f} | "
                f"S00={res_tta['step00_srcc']:.4f} | S05={res_tta['tta_step05_srcc']:.4f} | "
                f"S10={res_tta['tta_step10_srcc']:.4f} | S15={res_tta['tta_step15_srcc']:.4f} | "
                f"S25={res_tta['tta_step25_srcc']:.4f} (Pure={res_tta['pure_step25_srcc']:.4f}) | "
                f"Best={res_tta['best_tta_srcc']:.4f}/{res_tta['best_tta_plcc']:.4f} (@S{res_tta['best_step']:02d})"
            )

    df_s2 = pd.DataFrame(tta_rows)
    s2_csv = os.path.join(OUT_DIR, "pruned_clean_metanet_stage2_tta.csv")
    df_s2.to_csv(s2_csv, index=False)
    print(f"\n✓ Saved Stage 2 TTA CSV to {s2_csv} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
