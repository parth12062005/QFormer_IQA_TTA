#!/usr/bin/env python3
"""
Complete 3-Way In-Loop Target (`y_inloop`) Component Ablation (Full 3-Way, Leave-One-Out, Leave-Two-Out)
+ Post-TTA Mixing Check (No Mixing `beta=0` vs Simple Constant Mixing `beta=w_post` vs Old Exponential Ramp)
on the Locked 4-Loss Stage 2 TTA (`1.00 L_Desc^(10) + 0.20 L_ITC + 0.40 L_Prior + 0.15 L_Cos128`)
with the Clean `03_Unshared_384D` `MetaNet`.

Components of `y_inloop`:
  1. `y_ZS`       : Zero-Shot Q-Former visual score at Step 0
  2. `S_holistic` : Unimodal text-branch holistic score (`S1`)
  3. `y_MG4`      : Clean `MetaNet` 4-aspect quality score

7 Variants of `y_inloop`:
  - `00_Full_3Way`         : `(1 - w_in) * y_ZS + w_in * (0.50 * S_holistic + 0.50 * y_MG4)`
  - `01_LOO_NoZS`          : `0.50 * S_holistic + 0.50 * y_MG4` (Drop `y_ZS`)
  - `02_LOO_NoHolistic`    : `(1 - w_in) * y_ZS + w_in * y_MG4` (Drop `S_holistic`)
  - `03_LOO_NoMG4`         : `(1 - w_in) * y_ZS + w_in * S_holistic` (Drop `y_MG4`)
  - `04_L2O_Only_MG4`      : `y_MG4` (Drop `y_ZS` and `S_holistic` — Pure `MetaNet` 4-Aspect Target!)
  - `05_L2O_Only_Holistic` : `S_holistic` (Drop `y_ZS` and `y_MG4`)
  - `06_L2O_Only_ZS`       : `y_ZS` (Drop `S_holistic` and `y_MG4`)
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
from ablation_tta_ln_vs_query_vs_both import configure_tta_subset
from eval_balanced_800_all_datasets import (
    TARGET_N,
    subsample_cached_data_dict,
)
from run_finalized_evaclip_3loss_metanet_2loss_tta_best_of_all_v2 import (
    attach_full3000_ae50_softmax_clean,
)
from ablation_clean_384d_unshared_metanet import (
    CleanMetaNet,
    train_4loss_variant,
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


def run_tta_for_inloop_target(
    model,
    meta_net,
    d_dict,
    cached_tok_batches,
    w_aspect_all,
    y_inloop_all_np,
    y_mg4_np,
    y_pri_5050_np,
    zs_srcc,
    zs_plcc,
    mg4_srcc,
    mg4_plcc,
    w_d10,
    w_itc,
    w_pri,
    w_cos,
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
    y_inloop_t = torch.from_numpy(y_inloop_all_np).float()

    for cb in cached_tok_batches:
        idxs_cpu = cb["idxs"]
        img_emb = cb["img_emb"].to(device, dtype=torch.float32, non_blocking=True)
        img_atts = torch.ones(img_emb.size()[:-1], dtype=torch.long, device=device)
        input_ids = cb["input_ids"].to(device, non_blocking=True)
        mm_mask = cb["mm_mask"].to(device, non_blocking=True)
        tgt_embs = cb["tgt_embs"].to(device, non_blocking=True)
        has_emb = cb["has_emb"].to(device, non_blocking=True)
        text_feat_fixed = cb["text_feat_fixed"].to(device, non_blocking=True)

        w_b = w_aspect_all[idxs_cpu].to(device, non_blocking=True)
        y_inloop = y_inloop_t[idxs_cpu].to(device, non_blocking=True)
        tp_b = t_prompt_all[idxs_cpu].to(device, non_blocking=True)

        optimizer = torch.optim.AdamW(tta_params, lr=lr)
        for s in range(1, max_step + 1):
            optimizer.zero_grad()
            pred_mm, mm_mean, mm_proj, pred_l10 = fast_forward_qformer_l10_and_itc(
                model, img_emb, img_atts, input_ids, mm_mask, need_l10=True, need_itc=True
            )

            if (s - 1) in eval_steps:
                pure_by_step[s - 1].append(pred_mm.detach().cpu())

            loss_d10 = compute_weighted_aux_cosine_loss(pred_l10, tgt_embs, has_emb, w_b)
            mm_norm = F.normalize(mm_proj, dim=-1)
            loss_itc = (1.0 - (mm_norm * text_feat_fixed).sum(dim=-1)).mean()
            loss_pri = F.mse_loss(pred_mm, y_inloop.detach())

            v_qf_live = F.normalize(mm_mean, dim=-1)
            _, _, _, _, _, y_cos_live = meta_net(tp_b, v_qf_live)
            loss_cos = F.mse_loss(y_cos_live, y_inloop.detach())

            loss = w_d10 * loss_d10 + w_itc * loss_itc + w_pri * loss_pri + w_cos * loss_cos
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            pred_mm_end, _, _, _ = fast_forward_qformer_l10_and_itc(
                model, img_emb, img_atts, input_ids, mm_mask, need_l10=False, need_itc=False
            )
            pure_by_step[max_step].append(pred_mm_end.cpu())

        restore_tta_state(model, q_snap, ln_snap)

    gt_np = d_dict["gt"].numpy()
    inloop_srcc, inloop_plcc = compute_srcc_plcc(y_inloop_all_np, gt_np)

    res = {
        "zs_srcc": round(zs_srcc, 4),
        "zs_plcc": round(zs_plcc, 4),
        "mg4_srcc": round(mg4_srcc, 4),
        "mg4_plcc": round(mg4_plcc, 4),
        "inloop_srcc": round(inloop_srcc, 4),
        "inloop_plcc": round(inloop_plcc, 4),
    }

    best_pure_s, best_pure_p, best_pure_step = zs_srcc, zs_plcc, 0
    best_const_mg4_s, best_const_mg4_p, best_const_mg4_step = -1.0, -1.0, 0
    best_const_pri_s, best_const_pri_p, best_const_pri_step = -1.0, -1.0, 0
    best_exp_pri_s, best_exp_pri_p, best_exp_pri_step = -1.0, -1.0, 0

    for s in eval_steps:
        pure_s = torch.cat(pure_by_step[s]).numpy()
        ps_pure, pp_pure = compute_srcc_plcc(pure_s, gt_np)

        # Mode B: Simple Constant Mixing (beta = post_w, NO exponential ramp) with Pure MG4
        bl_const_mg4 = (1.0 - post_w) * pure_s + post_w * y_mg4_np
        cs_mg4, cp_mg4 = compute_srcc_plcc(bl_const_mg4, gt_np)

        # Mode C: Simple Constant Mixing (beta = post_w, NO exponential ramp) with 0.50 S1 + 0.50 MG4
        bl_const_pri = (1.0 - post_w) * pure_s + post_w * y_pri_5050_np
        cs_pri, cp_pri = compute_srcc_plcc(bl_const_pri, gt_np)

        # Mode D: Old Exponential Ramp (beta_s = post_w * (1 - exp(-s/2.5))) with 0.50 S1 + 0.50 MG4
        beta_exp = post_w * float(1.0 - np.exp(-s / 2.5))
        bl_exp_pri = (1.0 - beta_exp) * pure_s + beta_exp * y_pri_5050_np
        es_pri, ep_pri = compute_srcc_plcc(bl_exp_pri, gt_np)

        res[f"pure_step{s:02d}_srcc"] = round(ps_pure, 4)
        res[f"pure_step{s:02d}_plcc"] = round(pp_pure, 4)
        res[f"const_mg4_step{s:02d}_srcc"] = round(cs_mg4, 4)
        res[f"const_pri_step{s:02d}_srcc"] = round(cs_pri, 4)
        res[f"exp_pri_step{s:02d}_srcc"] = round(es_pri, 4)

        if ps_pure > best_pure_s:
            best_pure_s, best_pure_p, best_pure_step = ps_pure, pp_pure, s
        if cs_mg4 > best_const_mg4_s:
            best_const_mg4_s, best_const_mg4_p, best_const_mg4_step = cs_mg4, cp_mg4, s
        if cs_pri > best_const_pri_s:
            best_const_pri_s, best_const_pri_p, best_const_pri_step = cs_pri, cp_pri, s
        if es_pri > best_exp_pri_s:
            best_exp_pri_s, best_exp_pri_p, best_exp_pri_step = es_pri, ep_pri, s

    res["best_pure_step"] = best_pure_step
    res["best_pure_srcc"] = round(best_pure_s, 4)
    res["best_pure_plcc"] = round(best_pure_p, 4)
    res["delta_pure_vs_zs"] = round(best_pure_s - zs_srcc, 4)

    res["best_const_mg4_step"] = best_const_mg4_step
    res["best_const_mg4_srcc"] = round(best_const_mg4_s, 4)
    res["best_const_mg4_plcc"] = round(best_const_mg4_p, 4)

    res["best_const_pri_step"] = best_const_pri_step
    res["best_const_pri_srcc"] = round(best_const_pri_s, 4)
    res["best_const_pri_plcc"] = round(best_const_pri_p, 4)

    res["best_exp_pri_step"] = best_exp_pri_step
    res["best_exp_pri_srcc"] = round(best_exp_pri_s, 4)
    res["best_exp_pri_plcc"] = round(best_exp_pri_p, 4)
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

    tr_data = bundle["train_data"]
    va_data = bundle["val_data"]
    aghi_800 = bundle["aghi_data"]
    a20k_1320 = bundle["a20k_data"]
    qeval_500 = bundle["qeval_data"]

    rng_a20k = np.random.RandomState(SEED)
    a20k_idx800 = np.sort(rng_a20k.choice(len(a20k_1320["df"]), size=TARGET_N, replace=False))
    a20k_800 = subsample_cached_data_dict(a20k_1320, a20k_idx800, batch_size=64)

    attach_full3000_ae50_softmax_clean(tr_data, merged_emb, galleries, device, tau_g=0.03, mask_self=True)
    for d_sp in (va_data, a20k_800, a20k_1320, aghi_800, qeval_500):
        attach_full3000_ae50_softmax_clean(d_sp, merged_emb, galleries, device, tau_g=0.03, mask_self=False)

    # Train or load the Clean 03_Unshared_384D MetaNet
    clean_meta_ckpt = os.path.join(OUT_DIR, "clean_384d_unshared_metanet.pth")
    meta_net, val_srcc = train_4loss_variant(
        train_data=tr_data,
        val_data=va_data,
        use_shared=False,
        use_cos_in_gate=False,
        device=device,
        epochs=60,
        lr=1.5e-3,
    )
    torch.save(meta_net.state_dict(), clean_meta_ckpt)
    print(f"✓ Trained & saved Clean `03_Unshared_384D` MetaNet (Val400 SRCC={val_srcc:.4f}) to {clean_meta_ckpt}")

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
        ("AGHI-QA (800)", aghi_800, 0.35, 0.25),
        ("AGIQA-20K (800)", a20k_800, 0.20, 0.20),
        ("AGIQA-20K-Full (1320)", a20k_1320, 0.20, 0.20),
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

    variant_names = [
        "00_Full_3Way (ZS + Holistic + MG4)",
        "01_LOO_NoZS (0.50 Holistic + 0.50 MG4)",
        "02_LOO_NoHolistic ((1-w_in) ZS + w_in MG4)",
        "03_LOO_NoMG4 ((1-w_in) ZS + w_in Holistic)",
        "04_L2O_Only_MG4 (Pure MG4 Only)",
        "05_L2O_Only_Holistic (Pure Holistic Only)",
        "06_L2O_Only_ZS (Pure ZS Only)",
    ]

    print("\n=========================================================================================================")
    print("=== 3-WAY IN-LOOP TARGET ABLATION (FULL, LOO, L2O) + POST-MIX CHECK (PURE vs CONST vs EXP)            ===")
    print("=========================================================================================================")

    rows = []
    for ds_name, d_dict, in_w, post_w in splits:
        gt = d_dict["gt"].numpy()
        pred_zs = d_dict["pred_zs"].numpy()
        zs_srcc, zs_plcc = compute_srcc_plcc(pred_zs, gt)
        s1 = d_dict["S1_pt_gen"].numpy()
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

        y_pri_5050 = 0.50 * s1 + 0.50 * y_mg4

        # Construct the 7 in-loop targets for this dataset
        inloop_targets = {
            "00_Full_3Way (ZS + Holistic + MG4)": (1.0 - in_w) * pred_zs + in_w * y_pri_5050,
            "01_LOO_NoZS (0.50 Holistic + 0.50 MG4)": y_pri_5050,
            "02_LOO_NoHolistic ((1-w_in) ZS + w_in MG4)": (1.0 - in_w) * pred_zs + in_w * y_mg4,
            "03_LOO_NoMG4 ((1-w_in) ZS + w_in Holistic)": (1.0 - in_w) * pred_zs + in_w * s1,
            "04_L2O_Only_MG4 (Pure MG4 Only)": y_mg4,
            "05_L2O_Only_Holistic (Pure Holistic Only)": s1,
            "06_L2O_Only_ZS (Pure ZS Only)": pred_zs,
        }

        print(f"\n>>> Dataset: {ds_name} (ZS={zs_srcc:.4f}/{zs_plcc:.4f} | MG4={mg4_s:.4f}/{mg4_p:.4f})")
        for v_name in variant_names:
            y_inloop_np = inloop_targets[v_name]
            res = run_tta_for_inloop_target(
                model=model,
                meta_net=meta_net,
                d_dict=d_dict,
                cached_tok_batches=cached_tok_by_ds[ds_name],
                w_aspect_all=w_cpu,
                y_inloop_all_np=y_inloop_np,
                y_mg4_np=y_mg4,
                y_pri_5050_np=y_pri_5050,
                zs_srcc=zs_srcc,
                zs_plcc=zs_plcc,
                mg4_srcc=mg4_s,
                mg4_plcc=mg4_p,
                w_d10=1.00,
                w_itc=0.20,
                w_pri=0.40,
                w_cos=0.15,
                post_w=post_w,
                device=device,
                lr=1e-3,
                eval_steps=EVAL_STEPS,
            )
            rows.append({"dataset": ds_name, "variant": v_name, **res})
            print(
                f"  [{v_name:<43}] InLoop={res['inloop_srcc']:.4f} | "
                f"Pure(b=0)={res['best_pure_srcc']:.4f}/{res['best_pure_plcc']:.4f} (@S{res['best_pure_step']:02d}, d={res['delta_pure_vs_zs']:+.4f}) | "
                f"Const(MG4)={res['best_const_mg4_srcc']:.4f} | "
                f"Const(Pri)={res['best_const_pri_srcc']:.4f} | "
                f"Exp(Pri)={res['best_exp_pri_srcc']:.4f}"
            )

    out_csv = os.path.join(OUT_DIR, "ablation_3way_inloop_and_postmix.csv")
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"\n✓ Saved 3-Way In-Loop & Post-Mix Ablation CSV to {out_csv} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
