#!/usr/bin/env python3
"""
Train Simple MetaNet (`AspectMetaGateNet`) Across the 4 Aspects on Full-3,000 AE-50 Softmax Gallery Retrieval
and Run Full 0-Step & Multi-Step TTA Evaluation Across All 5 Datasets:
  1. Within each of the 4 aspect galleries (k = 1..4), instead of Top-10 truncation, we weight ALL 3,000
     gallery items by their AE-50 cosine similarity via Softmax:
       w^{gal}_{i,k,m} = Softmax_m( s^{ae50}_{i,k,m} / tau_g )
       y^{ret-ae50-full}_{i,k} = sum_{m=1}^{3000} w^{gal}_{i,k,m} * y^{gal}_m
     and compute the Softmax-expected AE-50 similarity:
       s_bar^{ae50-full}_{i,k} = sum_{m=1}^{3000} w^{gal}_{i,k,m} * s^{ae50}_{i,k,m}
     (with Leave-One-Out self-masking on EvalMI-Train so the training sample cannot match itself!).
  2. Across the 4 aspects, we train `Simple MetaNet` (`AspectMetaGateNet`) directly on these Full-3,000
     AE-50 Softmax aspect predictions.
  3. We then run full 0-Step and Multi-Step TTA (Steps 5, 10, 15) across:
       - EvalMI-Val (400)
       - AGHI-QA (800)
       - AGIQA-20K (1,320)
       - Q-Eval (500)
       - HPDv2 (7,725 pairs / 3,539 images)
"""

import os
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/scratch")
from train_qformer_best_of_all_v2 import (
    UnifiedMARQFormer,
    PairwiseRankingLoss,
    compute_srcc_plcc,
    EMBEDDINGS_PT,
    CROSS_EMBEDDINGS_PT,
    CKPT_PATH,
    OUT_DIR,
)
from train_eval_4aspect_metagate import (
    AspectMetaGateNet,
    run_metagate_tta_dataset,
)
from eval_hpd_benchmark import HPD_CSV, evaluate_pairs

GALLERY_CACHE_PT = "/home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/galleries_4aspect_3000.pt"
EVALMI_METAGATE_BUNDLE_PT = "/home/ovais/QFormer_IQA_TTA/scratch/evalmi_cross_metagate_bundle.pt"
HPD_FEATURES_CACHE_PT = "/home/ovais/QFormer_IQA_TTA/scratch/hpd_metagate_extracted_features.pt"
SEED = 42


def set_seed(seed=SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def attach_full3000_ae50_softmax(d_dict, merged_emb, galleries, device, tau_g=0.03, mask_self=False):
    """
    Replaces Top-K truncation with Full-3,000 Softmax over AE-50 cosine similarities:
      w^{gal}_{i,k,m} = Softmax_m( s^{ae50}_{i,k,m} / tau_g )
      y_ret_ae50_full_{i,k} = sum_{m=1}^{3000} w^{gal}_{i,k,m} * G_mos_m
      sim_ae50_full_{i,k}   = sum_{m=1}^{3000} w^{gal}_{i,k,m} * s^{ae50}_{i,k,m}
    """
    df_split = d_dict["df"]
    img_names = df_split["image_name"].astype(str).tolist()
    N = len(img_names)
    G_mos = galleries["G_mos"]  # [3000]
    gal_name_to_idx = galleries["gal_name_to_idx"]

    self_mask = torch.zeros((N, len(G_mos)), dtype=torch.bool, device=device)
    if mask_self:
        for row_i, nm in enumerate(img_names):
            if nm in gal_name_to_idx:
                self_mask[row_i, gal_name_to_idx[nm]] = True

    tgt_ae50 = torch.zeros((N, 4, 50), dtype=torch.float32, device=device)
    for row_i, nm in enumerate(img_names):
        if nm in merged_emb:
            tgt_ae50[row_i] = merged_emb[nm].float().to(device)

    ret_ae50_full_list = []
    sim_ae50_full_list = []

    with torch.no_grad():
        for k in range(4):
            q_k = F.normalize(tgt_ae50[:, k, :], dim=-1)  # [N, 50]
            sim_a = torch.matmul(q_k, galleries["G_ae50"][k].T)  # [N, 3000]
            if mask_self:
                sim_a = sim_a.masked_fill(self_mask, -1e9)

            w_full = F.softmax(sim_a / tau_g, dim=-1)  # [N, 3000]
            ret_full = torch.matmul(w_full, G_mos)     # [N]
            # Expected similarity under the Full-3,000 Softmax distribution
            sim_masked_zero = sim_a.masked_fill(self_mask, 0.0) if mask_self else sim_a
            sim_exp = torch.sum(w_full * sim_masked_zero, dim=-1)  # [N]

            ret_ae50_full_list.append(ret_full.cpu())
            sim_ae50_full_list.append(sim_exp.cpu())

    y_ret_ae50_full = torch.stack(ret_ae50_full_list, dim=-1)  # [N, 4]
    sim_ae50_full = torch.stack(sim_ae50_full_list, dim=-1)    # [N, 4]

    # Store both AE50-Only Fused (0.75 * AE50_Full + 0.25 * txt_reg) and Dual Fused (0.40 * AE50_Full + 0.35 * BERT + 0.25 * txt_reg)
    txt_reg = d_dict["y_aspect_txt_reg"]
    ret_bert = d_dict["y_aspect_ret_bert"]

    d_dict["y_ret_ae50_full"] = y_ret_ae50_full
    d_dict["sim_ae50_full"] = sim_ae50_full
    d_dict["y_fused_ae50_full"] = 0.75 * y_ret_ae50_full + 0.25 * txt_reg
    d_dict["y_fused_dual_full"] = 0.40 * y_ret_ae50_full + 0.35 * ret_bert + 0.25 * txt_reg
    return d_dict


def train_simple_metanet_on_full3k_ae50(train_data, val_data, anchor_tcls, device, use_ae50_only=True, epochs=60, lr=1.5e-3):
    """
    Trains `AspectMetaGateNet` across the 4 aspects using the Full-3,000 AE-50 Softmax gallery retrievals.
    """
    meta_net = AspectMetaGateNet(anchor_tcls=anchor_tcls, hidden_dim=128, dropout=0.15, temp=0.65).to(device)
    optimizer = torch.optim.AdamW(meta_net.parameters(), lr=lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    rank_loss_fn = PairwiseRankingLoss(margin=0.025)

    y_key = "y_fused_ae50_full" if use_ae50_only else "y_fused_dual_full"

    N_tr = len(train_data["gt"])
    t_prompt_tr = train_data["t_prompt"].to(device)
    v_qf_tr = train_data["v_qformer"].to(device)
    v_vit_tr = train_data["v_vit_cls"].to(device)
    sim_ae_tr = train_data["sim_ae50_full"].to(device)
    sim_b_tr = sim_ae_tr if use_ae50_only else train_data["sim_bert_top"].to(device)
    d_l4_tr = train_data["disc_l4"].to(device)
    d_l10_tr = train_data["disc_l10"].to(device)
    y_asp_tr = train_data[y_key].to(device)
    gt_tr = train_data["gt"].to(device)

    t_prompt_va = val_data["t_prompt"].to(device)
    v_qf_va = val_data["v_qformer"].to(device)
    v_vit_va = val_data["v_vit_cls"].to(device)
    sim_ae_va = val_data["sim_ae50_full"].to(device)
    sim_b_va = sim_ae_va if use_ae50_only else val_data["sim_bert_top"].to(device)
    d_l4_va = val_data["disc_l4"].to(device)
    d_l10_va = val_data["disc_l10"].to(device)
    y_asp_va = val_data[y_key].to(device)
    gt_va = val_data["gt"].to(device)

    abs_err_tr = torch.abs(y_asp_tr - gt_tr.unsqueeze(-1))
    oracle_prob_tr = F.softmax(-abs_err_tr / 0.03, dim=-1)

    batch_size = 128
    best_val_srcc = -1.0
    best_state = None

    for ep in range(1, epochs + 1):
        meta_net.train()
        perm = torch.randperm(N_tr, device=device)
        for i0 in range(0, N_tr, batch_size):
            idx = perm[i0 : i0 + batch_size]
            optimizer.zero_grad()

            w_asp, logits = meta_net(
                t_prompt_tr[idx], v_qf_tr[idx], v_vit_tr[idx],
                sim_b_tr[idx], sim_ae_tr[idx],
                d_l4_tr[idx], d_l10_tr[idx],
            )
            y_meta = torch.sum(w_asp * y_asp_tr[idx], dim=-1)

            loss_mse = F.mse_loss(y_meta, gt_tr[idx])
            loss_rank = rank_loss_fn(y_meta, gt_tr[idx])
            loss_kl = F.kl_div(F.log_softmax(logits / meta_net.temp, dim=-1), oracle_prob_tr[idx], reduction="batchmean")
            entropy = -torch.sum(w_asp * torch.log(torch.clamp(w_asp, min=1e-6)), dim=-1).mean()

            loss = loss_mse + 0.5 * loss_rank + 0.25 * loss_kl - 0.02 * entropy
            loss.backward()
            optimizer.step()

        scheduler.step()

        meta_net.eval()
        with torch.no_grad():
            w_va, _ = meta_net(t_prompt_va, v_qf_va, v_vit_va, sim_b_va, sim_ae_va, d_l4_va, d_l10_va)
            y_meta_va = torch.sum(w_va * y_asp_va, dim=-1).cpu().numpy()
            srcc_va, plcc_va = compute_srcc_plcc(y_meta_va, gt_va.cpu().numpy())
            if srcc_va > best_val_srcc:
                best_val_srcc = srcc_va
                best_state = {k: v.cpu().clone() for k, v in meta_net.state_dict().items()}

    meta_net.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    meta_net.eval()
    print(f"  [Trained SimpleMetaNet on Full-3K AE-50 Softmax ({y_key})] Best Val SRCC: {best_val_srcc:.4f}")
    return meta_net


def infer_weights(meta_net, d_dict, device, use_ae50_only=True):
    sim_ae = d_dict["sim_ae50_full"].to(device)
    sim_b = sim_ae if use_ae50_only else d_dict["sim_bert_top"].to(device)
    with torch.no_grad():
        w_asp, _ = meta_net(
            d_dict["t_prompt"].to(device),
            d_dict["v_qformer"].to(device),
            d_dict["v_vit_cls"].to(device),
            sim_b,
            sim_ae,
            d_dict["disc_l4"].to(device),
            d_dict["disc_l10"].to(device),
        )
    return w_asp.cpu()


def main():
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
    val_data = bundle["val_data"]
    aghi_data = bundle["aghi_data"]
    a20k_data = bundle["a20k_data"]
    qeval_data = bundle["qeval_data"]

    # 1. Compute Full-3,000 AE-50 Softmax retrievals on Train (LOO masked), Val, AGHI-QA, AGIQA-20K, Q-Eval
    print("\n[Step 1] Computing Full-3,000 AE-50 Softmax Gallery Retrievals (tau_g = 0.03)...")
    attach_full3000_ae50_softmax(train_data, merged_emb, galleries, device, tau_g=0.03, mask_self=True)
    attach_full3000_ae50_softmax(val_data, merged_emb, galleries, device, tau_g=0.03, mask_self=False)
    attach_full3000_ae50_softmax(aghi_data, merged_emb, galleries, device, tau_g=0.03, mask_self=False)
    attach_full3000_ae50_softmax(a20k_data, merged_emb, galleries, device, tau_g=0.03, mask_self=False)
    attach_full3000_ae50_softmax(qeval_data, merged_emb, galleries, device, tau_g=0.03, mask_self=False)

    # 2. Train SimpleMetaNet on Full-3,000 AE-50 Softmax (both AE50-Only and Dual BERT+AE50_Full)
    print("\n[Step 2] Training SimpleMetaNet Across the 4 Aspects on Full-3,000 AE-50 Softmax...")
    meta_net_ae50 = train_simple_metanet_on_full3k_ae50(train_data, val_data, galleries["anchor_tcls"], device, use_ae50_only=True)
    meta_net_dual = train_simple_metanet_on_full3k_ae50(train_data, val_data, galleries["anchor_tcls"], device, use_ae50_only=False)

    torch.save(meta_net_ae50.state_dict(), os.path.join(OUT_DIR, "simple_metanet_full3k_ae50.pth"))
    torch.save(meta_net_dual.state_dict(), os.path.join(OUT_DIR, "simple_metanet_full3k_dual.pth"))

    # 3. Load UnifiedMARQFormer for Full TTA Evaluation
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

    test_configs = [
        ("EvalMI-Val (400)", val_data, 1.0e-3, 0.35, 0.20, 0.20),
        ("AGHI-QA (800)", aghi_data, 1.0e-3, 0.0, 0.35, 0.25),
        ("AGIQA-20K (1320)", a20k_data, 1.0e-3, 0.5, 0.0, 0.20),
        ("Q-Eval (500)", qeval_data, 1.0e-3, 0.0, 0.35, 0.25),
    ]

    all_rows = []
    weight_rows = []

    for ds_name, d_dict, lr_b, l_itc, in_w, post_w in test_configs:
        gt = d_dict["gt"].numpy()
        pred_zs = d_dict["pred_zs"].numpy()
        zs_srcc, zs_plcc = compute_srcc_plcc(pred_zs, gt)
        s1 = d_dict["S1_pt_gen"].numpy()
        s3 = d_dict["S3_pt_4d"].numpy()

        for mode_label, net_obj, use_ae_only, fused_key in [
            ("AE50_Full3K_Softmax_Only", meta_net_ae50, True, "y_fused_ae50_full"),
            ("Dual_BERT_plus_AE50_Full3K_Softmax", meta_net_dual, False, "y_fused_dual_full"),
        ]:
            w_cpu = infer_weights(net_obj, d_dict, device, use_ae50_only=use_ae_only)
            w_np = w_cpu.numpy()
            win_idx = np.argmax(w_np, axis=1)
            w_mean = w_np.mean(axis=0)
            weight_rows.append({
                "dataset": ds_name,
                "mode": mode_label,
                "w_Tech": round(float(w_mean[0]), 4),
                "w_Aes": round(float(w_mean[1]), 4),
                "w_Nat": round(float(w_mean[2]), 4),
                "w_Def": round(float(w_mean[3]), 4),
                "top1_Tech%": round(float((win_idx == 0).mean() * 100), 1),
                "top1_Aes%": round(float((win_idx == 1).mean() * 100), 1),
                "top1_Nat%": round(float((win_idx == 2).mean() * 100), 1),
                "top1_Def%": round(float((win_idx == 3).mean() * 100), 1),
            })

            y_ret_4 = d_dict["y_ret_ae50_full"] if use_ae_only else (0.55 * d_dict["y_ret_ae50_full"] + 0.45 * d_dict["y_aspect_ret_bert"])
            y_fused_4 = d_dict[fused_key]

            y_meta_ret = (w_cpu * y_ret_4).sum(dim=-1).numpy()
            y_meta_fused = (w_cpu * y_fused_4).sum(dim=-1).numpy()
            y_s1_mg4 = 0.50 * s1 + 0.50 * y_meta_fused
            y_s1_s3_mg4 = 0.35 * s1 + 0.15 * s3 + 0.50 * y_meta_fused

            d_meta = 0.5 * ((w_cpu * d_dict["disc_l4"]).sum(dim=-1) + (w_cpu * d_dict["disc_l10"]).sum(dim=-1)).numpy()
            alpha_g = np.clip((d_meta - 0.08) / 0.15, 0.0, 1.0)
            beta0 = post_w * float(1.0 - np.exp(-15.0 / 2.5)) * alpha_g if "EvalMI" not in ds_name else np.zeros_like(pred_zs)

            tta_res = None
            if "EvalMI" not in ds_name and use_ae_only:
                tta_res = run_metagate_tta_dataset(
                    model, f"{ds_name}_{mode_label}", d_dict, w_cpu,
                    torch.tensor(y_s1_s3_mg4 if "Q-Eval" in ds_name else y_s1_mg4, dtype=torch.float32),
                    device, lr=lr_b, lambda_itc=l_itc, inloop_w=in_w, post_beta_max=post_w,
                    eval_steps=(5, 10, 15),
                )
                cached_tta_res = tta_res
            elif "EvalMI" not in ds_name:
                tta_res = cached_tta_res

            for m_name, prior_vec in [
                ("01_MetaNet_4Gal_Pure_Retrieval (No S1)", y_meta_ret),
                ("02_MetaNet_4Gal_Fused (No S1)", y_meta_fused),
                ("03_S1_plus_MetaNet_4Gal (0.50*S1+0.50*MG4)", y_s1_mg4),
                ("04_S1_S3_plus_MetaNet_4Gal (0.35*S1+0.15*S3+0.50*MG4)", y_s1_s3_mg4),
            ]:
                st_s, st_p = compute_srcc_plcc(prior_vec, gt)
                bl0 = (1.0 - beta0) * pred_zs + beta0 * prior_vec
                b0_s, b0_p = compute_srcc_plcc(bl0, gt)

                row_d = {
                    "dataset": ds_name,
                    "gallery_mode": mode_label,
                    "method": m_name,
                    "prior_srcc": round(st_s, 4),
                    "prior_plcc": round(st_p, 4),
                    "step00_srcc": round(b0_s, 4),
                    "step00_plcc": round(b0_p, 4),
                }
                if tta_res is not None:
                    for s in (5, 10, 15):
                        pure_s = tta_res[s]["pure"]
                        beta_s = post_w * float(1.0 - np.exp(-s / 2.5)) * alpha_g
                        bl_s = (1.0 - beta_s) * pure_s + beta_s * prior_vec
                        ts, tp = compute_srcc_plcc(bl_s, gt)
                        row_d[f"tta_step{s:02d}_srcc"] = round(ts, 4)
                        row_d[f"tta_step{s:02d}_plcc"] = round(tp, 4)
                else:
                    for s in (5, 10, 15):
                        row_d[f"tta_step{s:02d}_srcc"] = round(b0_s, 4)
                        row_d[f"tta_step{s:02d}_plcc"] = round(b0_p, 4)

                all_rows.append(row_d)

    # 4. Also Evaluate HPDv2 (7,725 Pairs)
    if os.path.exists(HPD_FEATURES_CACHE_PT):
        hpd_data = torch.load(HPD_FEATURES_CACHE_PT, map_location="cpu", weights_only=False)
        attach_full3000_ae50_softmax(hpd_data, merged_emb, galleries, device, tau_g=0.03, mask_self=False)
        df_pairs = pd.read_csv(HPD_CSV)
        df_pairs.columns = df_pairs.columns.str.strip()
        img_names = hpd_data["df"]["image_name"].astype(str).tolist()
        prompts_all = hpd_data["df"]["prompt"].astype(str).tolist()

        def make_score_map(vals):
            return {(img_names[i], prompts_all[i]): float(vals[i]) for i in range(len(img_names))}

        pred_zs_h = hpd_data["pred_zs"].numpy()
        s1_h = hpd_data["S1_pt_gen"].numpy()
        s3_h = hpd_data["S3_pt_4d"].numpy()

        print("\n================ HPDv2 FULL-3000 AE-50 SOFTMAX + RETRAINED METANET ================")
        for mode_label, net_obj, use_ae_only, fused_key in [
            ("AE50_Full3K_Softmax_Only", meta_net_ae50, True, "y_fused_ae50_full"),
            ("Dual_BERT_plus_AE50_Full3K_Softmax", meta_net_dual, False, "y_fused_dual_full"),
        ]:
            w_h = infer_weights(net_obj, hpd_data, device, use_ae50_only=use_ae_only)
            y_ret_4_h = hpd_data["y_ret_ae50_full"] if use_ae_only else (0.55 * hpd_data["y_ret_ae50_full"] + 0.45 * hpd_data["y_aspect_ret_bert"])
            y_meta_ret_h = (w_h * y_ret_4_h).sum(dim=-1).numpy()
            y_meta_fused_h = (w_h * hpd_data[fused_key]).sum(dim=-1).numpy()
            y_s1_mg4_h = 0.50 * s1_h + 0.50 * y_meta_fused_h
            y_s1_s3_mg4_h = 0.35 * s1_h + 0.15 * s3_h + 0.50 * y_meta_fused_h

            d_meta_h = 0.5 * ((w_h * hpd_data["disc_l4"]).sum(dim=-1) + (w_h * hpd_data["disc_l10"]).sum(dim=-1)).numpy()
            alpha_gh = np.clip((d_meta_h - 0.08) / 0.15, 0.0, 1.0)
            beta15_h = 0.15 * float(1.0 - np.exp(-15.0 / 2.5)) * alpha_gh

            r_ret = evaluate_pairs(df_pairs, make_score_map(y_meta_ret_h))
            r_s1 = evaluate_pairs(df_pairs, make_score_map(y_s1_mg4_h))
            r_s13 = evaluate_pairs(df_pairs, make_score_map(y_s1_s3_mg4_h))
            r_bl_m = evaluate_pairs(df_pairs, make_score_map((1 - beta15_h) * pred_zs_h + beta15_h * y_meta_fused_h))
            r_bl_s13 = evaluate_pairs(df_pairs, make_score_map((1 - beta15_h) * pred_zs_h + beta15_h * y_s1_s3_mg4_h))

            print(
                f"  [{mode_label:34s}] PureRet: {r_ret['pair_acc']:5.2f}% ({r_ret['prompt_srcc']:.4f}) | "
                f"S1+MG4 Prior: {r_s1['pair_acc']:5.2f}% | S1+S3+MG4 Prior: {r_s13['pair_acc']:5.2f}% ({r_s13['prompt_srcc']:.4f}) | "
                f"0-Step Blend: {r_bl_m['pair_acc']:5.2f}% (Hard {r_bl_m['hard_acc']:5.2f}%)"
            )

    df_res = pd.DataFrame(all_rows)
    df_w = pd.DataFrame(weight_rows)
    out_csv = os.path.join(OUT_DIR, "metanet_trained_on_full3k_ae50_softmax_results.csv")
    df_res.to_csv(out_csv, index=False)

    print("\n================ RETRAINED SIMPLE METANET ON FULL-3000 AE-50 SOFTMAX RESULTS ================")
    print(df_res.to_string(index=False))

    print("\n================ LEARNED ASPECT WEIGHTS SUMMARY ================")
    print(df_w.to_string(index=False))
    print(f"\n✓ Saved CSV: {out_csv}")


if __name__ == "__main__":
    main()
