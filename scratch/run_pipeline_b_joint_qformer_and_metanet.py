#!/usr/bin/env python3
"""
Pipeline B (Joint End-to-End Training of Layer-10-Only + Simple Mean Pool Q-Former AND Clean 384D Unshared MetaNet):
  1. Joint Stage (Q-Former + MetaNet Trained Together Simultaneously):
     - Both `L10OnlyMeanPoolQFormer` (Simple Mean Pool + Layer-10 Hook ONLY) and `CleanMetaNet`
       (Unshared `768->128` + Clean `384D` Gate) are trained TOGETHER in a single joint optimization loop:
         `L_Joint = L_QF(y_MM, y_txt, Z_hat^(10); w_i) + 0.50 * L_Stage1(y_MG4, w_i, h_p, h_v, y)`
       where:
         - Live `t_prompt = Norm(BERT_QF(prompt)[CLS])` and live `v_qformer = Norm(mm_mean)` flow directly
           from the Q-Former into `CleanMetaNet` at every training step.
         - `MetaNet`'s live aspect routing weights `w_i` weight the Q-Former's Layer-10 4-aspect cosine loss `L_Desc^(10)`.
         - `L_MOS-BT` and `L_Stage1` jointly align the Q-Former's visual query manifold and `MetaNet`'s 128D Hadamard space.
  2. Stage 2 Evaluation:
     - Runs the exact same Locked 4-Loss `Query_Only` Episodic TTA:
         `L_TTA(Q) = 1.00 L_Desc^(10)(Q; w_i) + 0.20 L_ITC(Q) + 0.40 L_Prior(Q) + 0.15 L_Cos128(Q)`
       with the locked `01_LOO_NoZS` in-loop prior:
         `y_inloop = y_prior = 0.50 * S_holistic + 0.50 * y_MG4`
       and simple constant linear post-mixing (`(1 - beta) * y_pure + beta * y_prior`).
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
    PairwiseRankingLoss,
    compute_srcc_plcc,
    EMBEDDINGS_PT,
    CROSS_EMBEDDINGS_PT,
    CKPT_PATH,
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
from ablation_mos_calibrated_cosine_hadamard import mos_weighted_barlow_twins_loss
from run_pipeline_a_sequential_l10only_meanpool import (
    EVAL_STEPS,
    ALPHA_COS,
    L10OnlyMeanPoolQFormer,
    pretokenize_split_batches,
    refresh_split_features_with_model,
    run_locked_4loss_stage2_tta_l10only,
)


def train_joint_qformer_and_metanet(
    model,
    meta_net,
    train_data,
    val_400,
    val_800,
    train_batches,
    val800_batches,
    device,
    epochs=12,
    lr_qf=2e-5,
    lr_meta=8e-4,
):
    set_seed(SEED)
    for p in model.parameters():
        p.requires_grad_(True)
    for p in meta_net.parameters():
        p.requires_grad_(True)

    optimizer = torch.optim.AdamW(
        [
            {"params": list(model.model.Qformer.parameters()) + [model.model.query_tokens] + list(model.model.text_proj.parameters()), "lr": lr_qf},
            {"params": list(model.mean_ln.parameters()) + list(model.regressor_mm.parameters()) + list(model.regressor_text.parameters()) + list(model.desc_heads_l10.parameters()), "lr": lr_qf * 3.0},
            {"params": list(meta_net.parameters()), "lr": lr_meta, "weight_decay": 1e-3},
        ],
        weight_decay=1e-2,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    rank_qf_fn = PairwiseRankingLoss(margin=0.05)
    rank_meta_fn = PairwiseRankingLoss(margin=0.025)

    # Precompute Soft-Oracle KL target distribution from Leave-One-Out 3K gallery retrieval errors
    y_ret_tr_all = train_data["y_ret_ae50_full"].to(device)
    y_asp_tr_all = train_data["y_fused_ae50_full"].to(device)
    gt_tr_all = train_data["gt"].to(device)
    abs_err_tr = torch.abs(y_ret_tr_all - gt_tr_all.unsqueeze(-1))
    abs_err_centered = abs_err_tr - abs_err_tr.mean(dim=0, keepdim=True)
    oracle_prob_tr_all = F.softmax(-abs_err_centered / 0.02, dim=-1)

    val800_gt_np = val_800["gt"].numpy()
    val400_gt_np = val_400["gt"].numpy()
    y_asp_va400 = val_400["y_fused_ae50_full"].to(device)

    best_joint_score = -1.0
    best_qf_state = None
    best_meta_state = None

    for ep in range(1, epochs + 1):
        model.train()
        meta_net.train()
        perm = np.random.RandomState(SEED + ep).permutation(len(train_batches))
        tot_loss = tot_qf = tot_meta = 0.0

        for bi in perm:
            b = train_batches[bi]
            idxs = b["idxs"].to(device)
            img_emb = b["img_emb"].to(device, dtype=torch.float32, non_blocking=True)
            input_ids = b["input_ids"].to(device, non_blocking=True)
            mm_mask = b["mm_mask"].to(device, non_blocking=True)
            desc_ids = b["desc_ids"].to(device, non_blocking=True)
            desc_mask = b["desc_mask"].to(device, non_blocking=True)
            tgt_embs = b["tgt_embs"].to(device, non_blocking=True)
            has_emb = b["has_emb"].to(device, non_blocking=True)
            gt = b["gt"].to(device, non_blocking=True)

            optimizer.zero_grad()

            # 1. Live Q-Former Forward Pass (Multimodal + Unimodal Text + Layer-10 Hook)
            out = model.forward_cached_batch(
                img_emb, input_ids, mm_mask, desc_ids=desc_ids, desc_mask=desc_mask, need_l10=True, need_itc=False
            )

            # 2. Live Prompt BERT [CLS] + Live Visual Pooled Queries -> Clean 384D MetaNet
            p_mask = mm_mask[:, 32:]
            p_out = model.model.Qformer.bert(input_ids, attention_mask=p_mask, return_dict=True)
            t_prompt_live = F.normalize(p_out.last_hidden_state[:, 0, :].float(), dim=-1)
            v_qf_live = F.normalize(out["mm_mean"], dim=-1)

            w_asp, logits, hp, hv, s_cos, y_cos = meta_net(t_prompt_live, v_qf_live)
            y_asp_b = y_asp_tr_all[idxs]
            y_fus_pure = torch.sum(w_asp * y_asp_b, dim=-1)
            y_meta = (1.0 - ALPHA_COS) * y_fus_pure + ALPHA_COS * y_cos

            # 3. Q-Former Loss (with MetaNet's dynamic aspect weights w_asp weighting Layer-10 cosine loss!)
            loss_mse_qf = F.mse_loss(out["pred_mm"], gt) + 0.50 * F.mse_loss(out["pred_text"], gt)
            loss_rank_qf = rank_qf_fn(out["pred_mm"], gt) + 0.25 * rank_qf_fn(out["pred_text"], gt)
            loss_aux10 = compute_weighted_aux_cosine_loss(out["pred_embs_l10"], tgt_embs, has_emb, w_asp.detach())
            loss_qf = loss_mse_qf + 0.50 * loss_rank_qf + 0.50 * loss_aux10

            # 4. MetaNet 4-Loss Objective (jointly shaping v_qf_live, t_prompt_live, and MetaNet!)
            loss_mse_m = F.mse_loss(y_meta, gt)
            loss_rank_m = rank_meta_fn(y_meta, gt)
            loss_kl_m = F.kl_div(F.log_softmax(logits, dim=-1), oracle_prob_tr_all[idxs], reduction="batchmean")
            loss_mbt_m = mos_weighted_barlow_twins_loss(hp, hv, gt, lambda_off=0.02)
            loss_meta = 1.00 * loss_mse_m + 0.50 * loss_rank_m + 0.35 * loss_kl_m + 0.06 * loss_mbt_m

            loss = loss_qf + 0.50 * loss_meta
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(meta_net.parameters()), max_norm=1.0)
            optimizer.step()

            tot_loss += loss.item()
            tot_qf += loss_qf.item()
            tot_meta += loss_meta.item()

        scheduler.step()
        model.eval()
        meta_net.eval()

        preds_va800 = torch.zeros(len(val800_gt_np), dtype=torch.float32)
        with torch.no_grad():
            for b in val800_batches:
                idxs = b["idxs"]
                img_emb = b["img_emb"].to(device, dtype=torch.float32, non_blocking=True)
                input_ids = b["input_ids"].to(device, non_blocking=True)
                mm_mask = b["mm_mask"].to(device, non_blocking=True)
                out = model.forward_cached_batch(img_emb, input_ids, mm_mask, need_l10=False, need_itc=False)
                preds_va800[idxs] = out["pred_mm"].cpu()

            w_va400, _, _, _, _, y_cos_va400 = meta_net(
                val_400["t_prompt"].to(device), val_400["v_qformer"].to(device)
            )
            y_fus_va400 = torch.sum(w_va400 * y_asp_va400, dim=-1)
            y_mg4_va400 = (1.0 - ALPHA_COS) * y_fus_va400 + ALPHA_COS * y_cos_va400

        srcc_zs800, plcc_zs800 = compute_srcc_plcc(preds_va800.numpy(), val800_gt_np)
        srcc_mg400, _ = compute_srcc_plcc(y_mg4_va400.cpu().numpy(), val400_gt_np)
        joint_score = 0.70 * srcc_zs800 + 0.30 * srcc_mg400

        if joint_score > best_joint_score:
            best_joint_score = joint_score
            best_qf_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_meta_state = {k: v.cpu().clone() for k, v in meta_net.state_dict().items()}

        print(
            f"  [Joint QF+MetaNet Ep {ep:02d}/{epochs:02d}] "
            f"L_QF={tot_qf/len(train_batches):.4f} L_Meta={tot_meta/len(train_batches):.4f} | "
            f"Val800 ZS={srcc_zs800:.4f}/{plcc_zs800:.4f} | Val400 MG4={srcc_mg400:.4f}"
        )

    model.load_state_dict({k: v.to(device) for k, v in best_qf_state.items()})
    meta_net.load_state_dict({k: v.to(device) for k, v in best_meta_state.items()})
    model.eval()
    meta_net.eval()
    return model, meta_net


def main():
    t0 = time.time()
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Pipeline B — Joint End-to-End Q-Former + MetaNet] Using device: {device}")

    emb_dict = torch.load(EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    cross_emb_dict = torch.load(CROSS_EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    merged_emb = {**emb_dict, **cross_emb_dict}

    galleries = torch.load(GALLERY_CACHE_PT, map_location=device, weights_only=False)
    bundle = torch.load(EVALMI_METAGATE_BUNDLE_PT, map_location="cpu", weights_only=False)

    train_800 = bundle["train_data"]
    val_400 = bundle["val_data"]
    aghi_800 = bundle["aghi_data"]
    a20k_1320 = bundle["a20k_data"]
    qeval_500 = bundle["qeval_data"]
    val_800 = torch.load(EVALMI_VAL800_CACHE_PT, map_location="cpu", weights_only=False)

    rng_a20k = np.random.RandomState(SEED)
    a20k_idx800 = np.sort(rng_a20k.choice(len(a20k_1320["df"]), size=TARGET_N, replace=False))
    a20k_800 = subsample_cached_data_dict(a20k_1320, a20k_idx800, batch_size=64)

    model = L10OnlyMeanPoolQFormer(device=device, tap_deep=10).to(device)
    model.init_from_base_ckpt(CKPT_PATH)

    splits_all = [
        ("EvalMI-Train (800)", train_800, 0.0, True),
        ("EvalMI-Val (400)", val_400, 0.0, False),
        ("EvalMI-Val (800)", val_800, 0.0, False),
        ("AGHI-QA (800)", aghi_800, 0.25, False),
        ("AGIQA-20K (800)", a20k_800, 0.20, False),
        ("AGIQA-20K-Full (1320)", a20k_1320, 0.20, False),
        ("Q-Eval-Sub (500)", qeval_500, 0.25, False),
    ]

    tok_by_name = {}
    for sp_name, d_sp, _, m_self in splits_all:
        tok_by_name[sp_name] = pretokenize_split_batches(model, d_sp)
        attach_full3000_ae50_softmax_clean(d_sp, merged_emb, galleries, device, tau_g=0.03, mask_self=m_self)

    # Warm-start CleanMetaNet for 30 quick epochs (~1s) before joint end-to-end training
    meta_net, _ = train_4loss_variant(
        train_data=train_800,
        val_data=val_400,
        use_shared=False,
        use_cos_in_gate=False,
        device=device,
        epochs=30,
        lr=1.5e-3,
    )

    print("\n=======================================================================================")
    print("=== PIPELINE B (JOINT STAGE): TRAIN L10-ONLY Q-FORMER + METANET TOGETHER END-TO-END ===")
    print("=======================================================================================")
    model, meta_net = train_joint_qformer_and_metanet(
        model=model,
        meta_net=meta_net,
        train_data=train_800,
        val_400=val_400,
        val_800=val_800,
        train_batches=tok_by_name["EvalMI-Train (800)"],
        val800_batches=tok_by_name["EvalMI-Val (800)"],
        device=device,
        epochs=12,
        lr_qf=2e-5,
        lr_meta=8e-4,
    )

    print("\n[Pipeline B — Refreshing Split Features From Jointly Trained Q-Former + Fine-Tuning MetaNet]")
    for sp_name, d_sp, _, m_self in splits_all:
        refresh_split_features_with_model(
            model, d_sp, tok_by_name[sp_name], merged_emb, galleries, device, mask_self=m_self
        )

    # 20-epoch calibration polish on the final jointly-trained Q-Former features
    meta_net, best_meta_val = train_4loss_variant(
        train_data=train_800,
        val_data=val_400,
        use_shared=False,
        use_cos_in_gate=False,
        device=device,
        epochs=60,
        lr=1.5e-3,
    )

    qf_joint_ckpt = os.path.join(OUT_DIR, "qformer_l10only_meanpool_joint.pth")
    meta_joint_ckpt = os.path.join(OUT_DIR, "metanet_l10only_meanpool_joint.pth")
    torch.save(model.state_dict(), qf_joint_ckpt)
    torch.save(meta_net.state_dict(), meta_joint_ckpt)
    print(f"✓ Saved Joint Q-Former & MetaNet checkpoints (Val400 MG4={best_meta_val:.4f})")

    print("\n=======================================================================================")
    print("=== PIPELINE B (STAGE 2): LOCKED 4-LOSS TTA (`01_LOO_NoZS` + SIMPLE CONSTANT MIX)   ===")
    print("=======================================================================================")
    eval_splits = [
        ("EvalMI-Val (800)", val_800, 0.0, True),
        ("AGHI-QA (800)", aghi_800, 0.25, False),
        ("AGIQA-20K (800)", a20k_800, 0.20, False),
        ("AGIQA-20K-Full (1320)", a20k_1320, 0.20, False),
        ("Q-Eval-Sub (500)", qeval_500, 0.25, False),
    ]
    rows = []
    for ds_name, d_sp, post_w, is_evalmi in eval_splits:
        res = run_locked_4loss_stage2_tta_l10only(
            model=model,
            meta_net=meta_net,
            d_dict=d_sp,
            tok_batches=tok_by_name[ds_name],
            post_w=post_w,
            is_evalmi=is_evalmi,
            device=device,
            lr=1e-3,
            eval_steps=EVAL_STEPS,
        )
        rows.append({"pipeline": "Pipeline_B_Joint_L10Only_MeanPool_Plus_MetaNet", "dataset": ds_name, **res})
        print(
            f"  [{ds_name:<21}] ZS={res['zs_srcc']:.4f}/{res['zs_plcc']:.4f} | "
            f"MG4={res['mg4_srcc']:.4f} | Pri={res['prior_srcc']:.4f} | S00={res['step00_srcc']:.4f} | "
            f"Pure={res['best_pure_srcc']:.4f}/{res['best_pure_plcc']:.4f} (@S{res['best_pure_step']:02d}, d={res['delta_pure_vs_zs']:+.4f}) | "
            f"FinalTTA={res['best_tta_srcc']:.4f}/{res['best_tta_plcc']:.4f} (@S{res['best_tta_step']:02d}, d={res['delta_tta_vs_zs']:+.4f})"
        )

    out_csv = os.path.join(OUT_DIR, "pipeline_b_joint_l10only_results.csv")
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"\n✓ Completed Pipeline B in {time.time() - t0:.1f}s -> {out_csv}")


if __name__ == "__main__":
    main()
