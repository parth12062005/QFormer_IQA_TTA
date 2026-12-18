#!/usr/bin/env python3
"""
Episodic TTA Comparison (`BS=64`, `Query_Only` = 24,576 params, 25 Steps) for:
  1. `1_Shared_768to128 (Unified_MOS)`
  2. `2_Unshared_768to128 (Unified_MOS)`
  3. `3_Shared_768to128 (3Loss_Only)`
  4. `4_Unshared_768to128 (3Loss_Only)`

Evaluated across all 5 Balanced `N = 800` Benchmarks (`EvalMI-Val (800)`, `AGHI-QA (800)`, `AGIQA-20K (800)`,
`Q-Eval (800)`, `HPDv2 (800)`) under both:
  - `Regime_A_Full_5Loss_TTA`      : (w_d10=0.70, w_d4=0.30, w_itc=0.20, w_pri=0.40, w_cos=0.15)
  - `Regime_B_2Loss_Prior_ITC_TTA` : (w_d10=0.00, w_d4=0.00, w_itc=0.50, w_pri=1.00, w_cos=0.00)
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
from ablation_unshared_vs_shared_768_to_128_metanet import (
    ConfigurableHadamardMetaNet,
    train_metanet_variant,
)
from ablation_tta_5loss_contributions_and_weights import fast_forward_qformer

EVAL_STEPS = (1, 5, 10, 15, 25)


def prepare_batches_for_768d_metanet(data_dict, w_aspect_all, y_prior_all, inloop_w, cached_tok_batches):
    """
    Reuses pre-tokenized batches and attaches `w_b`, `y_inloop`, and `t_prompt_b` for the given MetaNet variant.
    """
    t_prompt_all = data_dict["t_prompt"]
    prepped = []
    for cb in cached_tok_batches:
        idxs_cpu = cb["idxs"]
        pred_zs = cb["pred_zs"]
        y_prior_b = y_prior_all[idxs_cpu]
        y_inloop = (1.0 - inloop_w) * pred_zs + inloop_w * y_prior_b
        prepped.append({
            **cb,
            "w_b": w_aspect_all[idxs_cpu],
            "y_inloop": y_inloop,
            "t_prompt_b": t_prompt_all[idxs_cpu],
        })
    return prepped


def run_tta_768d_metanet_on_dataset(
    model,
    meta_net,
    prepped_batches,
    gt_np,
    zs_srcc,
    zs_plcc,
    mg4_srcc,
    mg4_plcc,
    s0_srcc,
    s0_plcc,
    y_pr_blend_np,
    post_w,
    is_evalmi,
    weights_tuple,
    device,
    lr=1e-3,
    eval_steps=EVAL_STEPS,
):
    w_d10, w_d4, w_itc, w_pri, w_cos = weights_tuple
    max_step = max(eval_steps)
    need_l4_l10 = (w_d10 > 0.0) or (w_d4 > 0.0)

    for p in meta_net.parameters():
        p.requires_grad_(False)
    meta_net.eval()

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
        t_prompt_b = b["t_prompt_b"].to(device, non_blocking=True) if (w_cos > 0.0) else None

        optimizer = torch.optim.AdamW(tta_params, lr=lr)
        for s in range(1, max_step + 1):
            optimizer.zero_grad()
            pred_mm, mm_mean, mm_proj, pred_l4, pred_l10 = fast_forward_qformer(
                model, img_emb, img_atts, input_ids, mm_mask, need_l4_l10=need_l4_l10
            )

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
                _, _, _, _, _, y_cos_live = meta_net(t_prompt_b, v_qf_live)
                l_cos = F.mse_loss(y_cos_live, y_inloop.detach())
                loss = loss + w_cos * l_cos

            loss.backward()
            optimizer.step()

        with torch.no_grad():
            pred_mm_end, _, _, _, _ = fast_forward_qformer(
                model, img_emb, img_atts, input_ids, mm_mask, need_l4_l10=False
            )
            pure_by_step[max_step].append(pred_mm_end.cpu())

        restore_tta_state(model, q_snap, ln_snap)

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

    attach_full3000_ae50_softmax_clean(train_data, merged_emb, galleries, device, tau_g=0.03, mask_self=True)
    attach_full3000_ae50_softmax_clean(val_400, merged_emb, galleries, device, tau_g=0.03, mask_self=False)

    ds_specs = [
        ("EvalMI-Val (800)", val_800, 0.20, 0.20),
        ("AGHI-QA (800)", aghi_800, 0.35, 0.25),
        ("AGIQA-20K (800)", a20k_800, 0.20, 0.20),
        ("Q-Eval (800)", qeval_800, 0.35, 0.25),
        ("HPDv2 (800)", hpd_800, 0.35, 0.15),
    ]
    for _, d_dict, _, _ in ds_specs:
        attach_full3000_ae50_softmax_clean(d_dict, merged_emb, galleries, device, tau_g=0.03, mask_self=False)

    img_names_tr = train_data["df"]["image_name"].astype(str).str.strip().tolist()
    tgt_ae50_tr = torch.zeros((len(img_names_tr), 4, 50), dtype=torch.float32)
    for row_i, nm in enumerate(img_names_tr):
        if nm in merged_emb:
            tgt_ae50_tr[row_i] = merged_emb[nm].float()

    print("\n[Step 1] Loading `UnifiedMARQFormer` (`best_of_all_v2.pth`)...")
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

    # Pre-tokenize batches once per dataset
    cached_tok_by_ds = {}
    for ds_name, d_dict, _, _ in ds_specs:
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

    metanet_variants = [
        ("1_Shared_768to128 (Unified_MOS)", True, "unified_mos"),
        ("2_Unshared_768to128 (Unified_MOS)", False, "unified_mos"),
        ("3_Shared_768to128 (3Loss_Only)", True, "3loss_only"),
        ("4_Unshared_768to128 (3Loss_Only)", False, "3loss_only"),
    ]

    tta_regimes = [
        ("Regime_A_Full_5Loss_TTA", (0.70, 0.30, 0.20, 0.40, 0.15)),
        ("Regime_B_2Loss_Prior_ITC_TTA", (0.00, 0.00, 0.50, 1.00, 0.00)),
    ]

    all_rows = []
    for var_name, use_shared, loss_mode in metanet_variants:
        meta_net, best_val = train_metanet_variant(
            train_data, val_400, tgt_ae50_tr, device,
            use_shared=use_shared, loss_mode=loss_mode, epochs=60, lr=1.5e-3
        )
        print(f"\n=====================================================================================")
        print(f"=== MetaNet Variant: `{var_name}` (Best Val-400 MG4 = {best_val:.4f}) ===")
        print(f"=====================================================================================")

        for reg_name, w_tuple in tta_regimes:
            print(f"\n  --- TTA Regime: `{reg_name}` {w_tuple} ---")
            for ds_name, d_dict, inloop_w, post_w in ds_specs:
                is_evalmi = ("EvalMI" in ds_name)
                gt_np = d_dict["gt"].numpy()
                pred_zs = d_dict["pred_zs"].numpy()
                zs_srcc, zs_plcc = compute_srcc_plcc(pred_zs, gt_np)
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
                mg4_srcc, mg4_plcc = compute_srcc_plcc(y_mg4, gt_np)

                use_s1_s3 = ("Q-Eval" in ds_name) or ("HPDv2" in ds_name)
                y_hyb = (0.35 * s1 + 0.15 * s3 + 0.50 * y_mg4) if use_s1_s3 else y_mg4
                y_pr_blend_np = y_hyb if use_s1_s3 else y_mg4

                y_step0 = pred_zs if is_evalmi else (0.90 * pred_zs + 0.10 * y_pr_blend_np)
                s0_srcc, s0_plcc = compute_srcc_plcc(y_step0, gt_np)

                prepped = prepare_batches_for_768d_metanet(
                    d_dict, w_cpu, torch.from_numpy(y_mg4).float(), inloop_w, cached_tok_by_ds[ds_name]
                )

                res = run_tta_768d_metanet_on_dataset(
                    model=model,
                    meta_net=meta_net,
                    prepped_batches=prepped,
                    gt_np=gt_np,
                    zs_srcc=zs_srcc,
                    zs_plcc=zs_plcc,
                    mg4_srcc=mg4_srcc,
                    mg4_plcc=mg4_plcc,
                    s0_srcc=s0_srcc,
                    s0_plcc=s0_plcc,
                    y_pr_blend_np=y_pr_blend_np,
                    post_w=post_w,
                    is_evalmi=is_evalmi,
                    weights_tuple=w_tuple,
                    device=device,
                    lr=1e-3,
                    eval_steps=EVAL_STEPS,
                )

                row = {
                    "metanet_variant": var_name,
                    "use_shared": use_shared,
                    "loss_mode": loss_mode,
                    "tta_regime": reg_name,
                    "dataset": ds_name,
                    **res,
                }
                all_rows.append(row)
                print(
                    f"    [{ds_name:<18}] ZS={res['zs_srcc']:.4f} | MG4={res['mg4_srcc']:.4f} | "
                    f"S00={res['step00_srcc']:.4f} | S05={res['tta_step05_srcc']:.4f} (Pure={res['pure_step05_srcc']:.4f}) | "
                    f"S10={res['tta_step10_srcc']:.4f} | S25={res['tta_step25_srcc']:.4f} (Pure={res['pure_step25_srcc']:.4f}) | "
                    f"Best={res['best_tta_srcc']:.4f}/{res['best_tta_plcc']:.4f} (@S{res['best_step']:02d})"
                )

    df_out = pd.DataFrame(all_rows)
    out_csv = os.path.join(OUT_DIR, "ablation_tta_unshared_vs_shared_768_to_128.csv")
    df_out.to_csv(out_csv, index=False)
    print(f"\n✓ Saved full TTA comparison CSV to {out_csv} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
