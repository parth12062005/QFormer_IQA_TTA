#!/usr/bin/env python3
"""
Fast Evaluation of Adding `0.20 * L_ITC` to the Final 3-Loss Stage 2 TTA Objective on `AGIQA-20K (800)` & `AGIQA-20K-Full (1320)`
(and `EvalMI-Val 800`, `AGHI-QA 800`, `Q-Eval-Sub 500`) using the saved `final_4loss_hadamard_metanet.pth`.

Compares on `AGIQA-20K (800)` and `AGIQA-20K-Full (1320)`:
  1. `00_3Loss_NoITC (w_itc=0.00, in_w=0.20)` : `1.00 L_Desc^(10) + 0.40 L_Prior(in_w=0.20) + 0.15 L_Cos128`
  2. `01_4Loss_ITC0.20 (w_itc=0.20, in_w=0.20)`: `1.00 L_Desc^(10) + 0.20 L_ITC + 0.40 L_Prior(in_w=0.20) + 0.15 L_Cos128`
  3. `02_4Loss_ITC0.20 (w_itc=0.20, in_w=0.00)`: `1.00 L_Desc^(10) + 0.20 L_ITC + 0.15 L_Cos128(vs ZS)` (no low-SRCC prior pull in loop)
  4. `03_2Loss_ITC0.20 (w_itc=0.20, No Prior/Cos in loop)`: `1.00 L_Desc^(10) + 0.20 L_ITC` (pure semantic + ITC in loop, blended post-TTA)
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
    SEED,
    set_seed,
)
from ablation_mos_calibrated_cosine_hadamard import MOSCalibratedHadamardMetaNet
from ablation_tta_ln_vs_query_vs_both import configure_tta_subset
from eval_balanced_800_all_datasets import (
    TARGET_N,
    subsample_cached_data_dict,
)
from run_finalized_evaclip_3loss_metanet_2loss_tta_best_of_all_v2 import (
    attach_full3000_ae50_softmax_clean,
)

EVAL_STEPS = (1, 5, 10, 15, 20, 25)
ALPHA_COS = 0.08


def fast_forward_qformer_l10_and_itc(model, img_emb, img_atts, input_ids, mm_mask, need_l10=True, need_itc=True):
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
    mm_proj = model.model.text_proj(mm_mean).float() if need_itc else None
    h_pooled, _ = model.pooler(mm_q)
    pred_mm = model.regressor_mm(h_pooled)

    pred_embs_l10 = None
    if need_l10:
        inter_q10 = model._inter_deep[:, :n_q, :].float()
        pred_embs_l10 = model.desc_heads_l10(inter_q10)
    return pred_mm, mm_mean, mm_proj, pred_embs_l10


def run_tta_with_itc_variant(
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
    w_d10,
    w_itc,
    w_pri,
    w_cos,
    in_w,
    post_w,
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
        text_feat_fixed = cb["text_feat_fixed"].to(device, non_blocking=True) if w_itc > 0.0 else None

        w_b = w_aspect_all[idxs_cpu].to(device, non_blocking=True)
        y_prior_b = y_prior_t[idxs_cpu].to(device, non_blocking=True)
        y_inloop = (1.0 - in_w) * pred_zs + in_w * y_prior_b
        tp_b = t_prompt_all[idxs_cpu].to(device, non_blocking=True) if w_cos > 0.0 else None

        optimizer = torch.optim.AdamW(tta_params, lr=lr)
        for s in range(1, max_step + 1):
            optimizer.zero_grad()
            pred_mm, mm_mean, mm_proj, pred_l10 = fast_forward_qformer_l10_and_itc(
                model, img_emb, img_atts, input_ids, mm_mask, need_l10=True, need_itc=(w_itc > 0.0)
            )

            if (s - 1) in eval_steps:
                pure_by_step[s - 1].append(pred_mm.detach().cpu())

            loss = w_d10 * compute_weighted_aux_cosine_loss(pred_l10, tgt_embs, has_emb, w_b)

            if w_itc > 0.0:
                mm_norm = F.normalize(mm_proj, dim=-1)
                loss_itc = (1.0 - (mm_norm * text_feat_fixed).sum(dim=-1)).mean()
                loss = loss + w_itc * loss_itc

            if w_pri > 0.0:
                loss = loss + w_pri * F.mse_loss(pred_mm, y_inloop.detach())

            if w_cos > 0.0:
                v_qf_live = F.normalize(mm_mean, dim=-1)
                _, _, _, _, _, y_cos_live = meta_net(tp_b, v_qf_live)
                loss = loss + w_cos * F.mse_loss(y_cos_live, y_inloop.detach())

            loss.backward()
            optimizer.step()

        with torch.no_grad():
            pred_mm_end, _, _, _ = fast_forward_qformer_l10_and_itc(
                model, img_emb, img_atts, input_ids, mm_mask, need_l10=False, need_itc=False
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
        beta_s = post_w * float(1.0 - np.exp(-s / 2.5))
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

    aghi_800 = bundle["aghi_data"]
    a20k_1320 = bundle["a20k_data"]
    qeval_500 = bundle["qeval_data"]

    rng_a20k = np.random.RandomState(SEED)
    a20k_idx800 = np.sort(rng_a20k.choice(len(a20k_1320["df"]), size=TARGET_N, replace=False))
    a20k_800 = subsample_cached_data_dict(a20k_1320, a20k_idx800, batch_size=64)

    for d_sp in (a20k_800, a20k_1320, aghi_800, qeval_500):
        attach_full3000_ae50_softmax_clean(d_sp, merged_emb, galleries, device, tau_g=0.03, mask_self=False)

    meta_ckpt = os.path.join(OUT_DIR, "final_4loss_hadamard_metanet.pth")
    meta_net = MOSCalibratedHadamardMetaNet(mode="unified_mos", hidden_dim=128, dropout=0.15, temp=0.65).to(device)
    meta_net.load_state_dict(torch.load(meta_ckpt, map_location=device, weights_only=False))
    meta_net.eval()
    print(f"✓ Loaded Final 4-Loss Stage 1 MetaNet from {meta_ckpt}")

    model = UnifiedMARQFormer(device=device).to(device)
    ckpt = torch.load(CKPT_PATH, map_location=device, weights_only=False)
    model.model.Qformer.load_state_dict(ckpt["qformer.Qformer"])
    with torch.no_grad():
        model.model.query_tokens.copy_(ckpt["query_tokens"].to(device))
    model.model.text_proj.load_state_dict(ckpt["text_proj"])
    model.pooler.load_state_dict(ckpt["pooler"])
    model.regressor_mm.load_state_dict(ckpt["regressor_mm"])
    model.desc_heads_l10.load_state_dict(ckpt["desc_heads_l10"])
    if hasattr(model.model, "visual_encoder"):
        del model.model.visual_encoder
    if hasattr(model.model, "ln_vision"):
        del model.model.ln_vision
    torch.cuda.empty_cache()
    model.eval()

    splits = [
        ("AGIQA-20K (800)", a20k_800, 0.20, 0.20),
        ("AGIQA-20K-Full (1320)", a20k_1320, 0.20, 0.20),
        ("AGHI-QA (800)", aghi_800, 0.35, 0.25),
        ("Q-Eval-Sub (500)", qeval_500, 0.35, 0.25),
    ]

    cached_tok_by_ds = {}
    for ds_name, d_dict, _, _ in splits:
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

    # Format: (label, w_d10, w_itc, w_pri, w_cos, override_a20k_inw)
    variants = [
        ("01_Add_0.20_ITC (1.0 d10 + 0.20 ITC + 0.4 Pri + 0.15 Cos, in_w=0.20)", 1.00, 0.20, 0.40, 0.15, None),
        ("02_Add_0.20_ITC_NoA20KInLoopPull (1.0 d10 + 0.20 ITC, a20k_in_w=0.00)", 1.00, 0.20, 0.40, 0.15, 0.00),
        ("03_Add_0.20_ITC_NoCos (1.0 d10 + 0.20 ITC + 0.4 Pri, No Cos)", 1.00, 0.20, 0.40, 0.00, None),
    ]

    print("\n=======================================================================================")
    print("=== EFFECT OF ADDING `0.20 * L_ITC` TO PRUNED STAGE 2 TTA ON AGIQA-20K & OOD        ===")
    print("=======================================================================================")

    rows = []
    for v_label, w_d10, w_itc, w_pri, w_cos, a20k_inw_override in variants:
        print(f"\n>>> Variant: `{v_label}`")
        for ds_name, d_dict, default_in_w, post_w in splits:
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
                y_cos_np = y_cos_0.cpu().numpy()

            y_fus_pure = (w_cpu * y_fused_4).sum(dim=-1).numpy()
            y_mg4 = (1.0 - ALPHA_COS) * y_fus_pure + ALPHA_COS * y_cos_np
            mg4_s, mg4_p = compute_srcc_plcc(y_mg4, gt)

            use_s1_s3 = ("Q-Eval" in ds_name) or ("HPDv2" in ds_name)
            y_pr_blend = (0.35 * s1 + 0.15 * s3 + 0.50 * y_fus_pure) if use_s1_s3 else (0.50 * s1 + 0.50 * y_fus_pure)
            y_pr_inloop = (0.35 * s1 + 0.15 * s3 + 0.50 * y_mg4) if use_s1_s3 else (0.50 * s1 + 0.50 * y_mg4)

            beta0 = post_w * float(1.0 - np.exp(-15.0 / 2.5))
            y_st0 = (1.0 - beta0) * pred_zs + beta0 * y_pr_blend
            s0_s, s0_p = compute_srcc_plcc(y_st0, gt)

            in_w_eff = a20k_inw_override if (a20k_inw_override is not None and "AGIQA-20K" in ds_name) else default_in_w
            w_pri_eff = 0.0 if (in_w_eff == 0.0 and "AGIQA-20K" in ds_name and a20k_inw_override == 0.0) else w_pri
            w_cos_eff = 0.0 if (in_w_eff == 0.0 and "AGIQA-20K" in ds_name and a20k_inw_override == 0.0) else w_cos

            res = run_tta_with_itc_variant(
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
                w_d10=w_d10,
                w_itc=w_itc,
                w_pri=w_pri_eff,
                w_cos=w_cos_eff,
                in_w=in_w_eff,
                post_w=post_w,
                device=device,
                lr=1e-3,
                eval_steps=EVAL_STEPS,
            )
            rows.append({"variant": v_label, "dataset": ds_name, **res})
            print(
                f"  [{ds_name:<21}] ZS={res['zs_srcc']:.4f} | S00={res['step00_srcc']:.4f} | "
                f"S05={res['tta_step05_srcc']:.4f} | S10={res['tta_step10_srcc']:.4f} | "
                f"S15={res['tta_step15_srcc']:.4f} (Pure={res['pure_step15_srcc']:.4f}) | "
                f"S20={res['tta_step20_srcc']:.4f} | S25={res['tta_step25_srcc']:.4f} (Pure={res['pure_step25_srcc']:.4f}) | "
                f"Best={res['best_tta_srcc']:.4f}/{res['best_tta_plcc']:.4f} (@S{res['best_step']:02d})"
            )

    out_csv = os.path.join(OUT_DIR, "ablation_a20k_with_020_itc.csv")
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"\n✓ Saved `0.20 * L_ITC` evaluation CSV to {out_csv} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
