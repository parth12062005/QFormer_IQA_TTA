#!/usr/bin/env python3
"""
Ablation Study: Removing the Layer 4 & Layer 10 Discrepancy Meter (`disc_l4`, `disc_l10`)
in the Full-3,000 AE-50 Softmax + Retrained `Simple MetaNet` Pipeline (`AE50_Full3K_Softmax_Only`).

We evaluate 4 configurations across all 5 benchmarks (`EvalMI-Val`, `AGHI-QA`, `AGIQA-20K`, `Q-Eval`, `HPDv2`):
  1. [Full Model (With L4 & L10 Discrepancy Meter)]
       - `Simple MetaNet` conditioned on `disc_l4, disc_l10` (24D stats)
       - Discrepancy Gate `alpha_gate = clip((d_meta - 0.08)/0.15, 0, 1)` active in 0-Step & Multi-Step TTA
  2. [Ablation A: Remove L4 & L10 Discrepancy from `Simple MetaNet` Input Only]
       - Retrain `Simple MetaNet` (`AspectMetaGateNetNoDisc`, 16D stats without `disc_l4, disc_l10`) on Full-3,000 AE-50 Softmax
       - Keep `alpha_gate` active during 0-Step & Multi-Step TTA
  3. [Ablation B: Remove L4 & L10 Discrepancy Gate `alpha_gate` Only (`alpha_gate = 1.0`)]
       - Keep Full `Simple MetaNet`, but disable sample-wise discrepancy gating (`alpha_gate = 1.0` constant)
  4. [Ablation C: Remove L4 & L10 Discrepancy Meter Everywhere (Both MetaNet Input & `alpha_gate = 1.0`)]
       - Retrained `Simple MetaNet` without `disc_l4, disc_l10` AND `alpha_gate = 1.0` (no discrepancy meter anywhere)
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
    configure_tta_params,
    snapshot_tta_state,
    restore_tta_state,
    compute_weighted_aux_cosine_loss,
)
from train_eval_metanet_full3k_ae50_softmax import (
    GALLERY_CACHE_PT,
    EVALMI_METAGATE_BUNDLE_PT,
    HPD_FEATURES_CACHE_PT,
    SEED,
    set_seed,
    attach_full3000_ae50_softmax,
    infer_weights,
)
from eval_hpd_benchmark import HPD_CSV, evaluate_pairs


class AspectMetaGateNetNoDisc(nn.Module):
    """
    Ablated `Simple MetaNet` WITHOUT Layer 4 & Layer 10 Discrepancy Meter (`disc_l4`, `disc_l10` removed).
    Conditioned only on:
      - Prompt CLS (`t_prompt` in R^768) + 4 Prompt-Anchor cosine similarities (`sim_p_anc` in R^4)
      - Image CLS (`v_qformer` in R^768 + `v_vit_cls` in R^1408) + 4 Image-Anchor cosine similarities (`sim_v_anc` in R^4)
      - Cross-Modal Hadamard Interaction (`h_prompt * h_img`)
      - Full-3,000 AE-50 Softmax Gallery Similarities (`[sim_ae50, sim_ae50]` in R^8)
      Total `raw_stats` = 16 dims (down from 24 dims).
    """
    def __init__(self, anchor_tcls, prompt_dim=768, qf_dim=768, vit_dim=1408, hidden_dim=128, dropout=0.15, temp=0.65):
        super().__init__()
        self.register_buffer("anchor_tcls", anchor_tcls.detach().clone())  # [4, 768]
        self.temp = temp
        self.prompt_proj = nn.Sequential(
            nn.Linear(prompt_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.img_proj = nn.Sequential(
            nn.Linear(qf_dim + vit_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        # 8 gallery sims + 4 prompt-anchor sims + 4 image-anchor sims = 16 stats (NO disc_l4, NO disc_l10)
        self.stat_norm = nn.LayerNorm(16)
        self.stat_linear = nn.Linear(16, 4)

        in_dim = hidden_dim * 3 + 16
        self.gate_mlp = nn.Sequential(
            nn.Linear(in_dim, 48),
            nn.LayerNorm(48),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(48, 4),
        )
        nn.init.normal_(self.gate_mlp[-1].weight, std=0.01)
        nn.init.zeros_(self.gate_mlp[-1].bias)
        nn.init.normal_(self.stat_linear.weight, std=0.02)
        nn.init.zeros_(self.stat_linear.bias)

    def forward(self, t_prompt, v_qformer, v_vit_cls, sim_ae50):
        hp = self.prompt_proj(t_prompt)
        hv = self.img_proj(torch.cat([v_qformer, v_vit_cls], dim=-1))
        h_inter = hp * hv

        sim_p_anc = torch.matmul(t_prompt, self.anchor_tcls.T)     # [B, 4]
        sim_v_anc = torch.matmul(v_qformer, self.anchor_tcls.T)    # [B, 4]

        raw_stats = torch.cat([sim_ae50, sim_ae50, sim_p_anc, sim_v_anc], dim=-1)  # [B, 16]
        stats = self.stat_norm(raw_stats)
        feat = torch.cat([hp, hv, h_inter, stats], dim=-1)
        logits = (self.gate_mlp(feat) + self.stat_linear(stats)) / self.temp
        w_aspect = F.softmax(logits, dim=-1)
        return w_aspect, logits


def train_metanet_no_disc(train_data, val_data, anchor_tcls, device, epochs=60, lr=1.5e-3):
    """
    Trains `AspectMetaGateNetNoDisc` (without Layer 4 & Layer 10 Discrepancy Meter) on Full-3,000 AE-50 Softmax.
    """
    set_seed(SEED)
    meta_net = AspectMetaGateNetNoDisc(anchor_tcls=anchor_tcls, hidden_dim=128, dropout=0.15, temp=0.65).to(device)
    optimizer = torch.optim.AdamW(meta_net.parameters(), lr=lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    rank_loss_fn = PairwiseRankingLoss(margin=0.025)

    N_tr = len(train_data["gt"])
    t_prompt_tr = train_data["t_prompt"].to(device)
    v_qf_tr = train_data["v_qformer"].to(device)
    v_vit_tr = train_data["v_vit_cls"].to(device)
    sim_ae_tr = train_data["sim_ae50_full"].to(device)
    y_asp_tr = train_data["y_fused_ae50_full"].to(device)
    gt_tr = train_data["gt"].to(device)

    t_prompt_va = val_data["t_prompt"].to(device)
    v_qf_va = val_data["v_qformer"].to(device)
    v_vit_va = val_data["v_vit_cls"].to(device)
    sim_ae_va = val_data["sim_ae50_full"].to(device)
    y_asp_va = val_data["y_fused_ae50_full"].to(device)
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
                t_prompt_tr[idx], v_qf_tr[idx], v_vit_tr[idx], sim_ae_tr[idx]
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
            w_va, _ = meta_net(t_prompt_va, v_qf_va, v_vit_va, sim_ae_va)
            y_meta_va = torch.sum(w_va * y_asp_va, dim=-1).cpu().numpy()
            srcc_va, _ = compute_srcc_plcc(y_meta_va, gt_va.cpu().numpy())
            if srcc_va > best_val_srcc:
                best_val_srcc = srcc_va
                best_state = {k: v.cpu().clone() for k, v in meta_net.state_dict().items()}

    meta_net.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    meta_net.eval()
    print(f"  [Trained SimpleMetaNet NO-DISC on Full-3K AE-50 Softmax] Best Val SRCC: {best_val_srcc:.4f}")
    return meta_net


def infer_weights_no_disc(meta_net_no_disc, d_dict, device):
    with torch.no_grad():
        w_asp, _ = meta_net_no_disc(
            d_dict["t_prompt"].to(device),
            d_dict["v_qformer"].to(device),
            d_dict["v_vit_cls"].to(device),
            d_dict["sim_ae50_full"].to(device),
        )
    return w_asp.cpu()


def run_tta_ablation(
    model,
    data_dict,
    w_aspect_all,
    y_meta_prior_all,
    device,
    use_disc_gate=True,
    lr=1e-3,
    lambda_itc=0.0,
    inloop_w=0.35,
    eval_steps=(5, 10, 15),
):
    """
    Runs Multi-Step TTA with or without the Layer 4 & Layer 10 Discrepancy Gate (`use_disc_gate`).
    """
    max_step = max(eval_steps)
    tta_params = configure_tta_params(model)
    q_snap, ln_snap = snapshot_tta_state(model)

    pure_by_step = {s: [] for s in eval_steps}

    for b in data_dict["cached_batches"]:
        idxs_cpu = b["idxs"]
        img_emb = b["img_emb"].to(device)
        img_atts = torch.ones(img_emb.size()[:-1], dtype=torch.long, device=device)
        prompts = b["prompts"]
        tgt_embs = b["tgt_embs"].to(device)
        has_emb = b["has_emb"].to(device)
        pred_zs = b["pred_zs"].to(device)
        text_feat_fixed = b["text_feat_fixed"].to(device)
        d4_vec = b["d4_vec"].to(device)
        d10_vec = b["d10_vec"].to(device)

        w_b = w_aspect_all[idxs_cpu].to(device)
        y_prior_b = y_meta_prior_all[idxs_cpu].to(device)

        if use_disc_gate:
            disc_meta = 0.5 * ((w_b * d4_vec).sum(dim=-1) + (w_b * d10_vec).sum(dim=-1))
            alpha_gate = torch.clamp((disc_meta - 0.08) / 0.15, min=0.0, max=1.0)
        else:
            alpha_gate = torch.ones_like(pred_zs)

        y_inloop = (1.0 - inloop_w * alpha_gate) * pred_zs + (inloop_w * alpha_gate) * y_prior_b

        optimizer = torch.optim.AdamW(tta_params, lr=lr)
        for s in range(1, max_step + 1):
            optimizer.zero_grad()
            out_s = model.forward_from_img_emb(img_emb, img_atts, prompts, descs=None)

            l_d4 = compute_weighted_aux_cosine_loss(out_s["pred_embs_l4"], tgt_embs, has_emb, w_b)
            l_d10 = compute_weighted_aux_cosine_loss(out_s["pred_embs_l10"], tgt_embs, has_emb, w_b)
            loss = 0.7 * l_d10 + 0.3 * l_d4

            if lambda_itc > 0:
                mm_norm = F.normalize(out_s["mm_proj"], dim=-1)
                l_itc = (1.0 - (mm_norm * text_feat_fixed).sum(dim=-1)).mean()
                loss = loss + lambda_itc * l_itc
            if inloop_w > 0:
                l_reg = F.mse_loss(out_s["pred_mm"], y_inloop.detach())
                loss = loss + 0.4 * l_reg

            loss.backward()
            optimizer.step()

            if s in eval_steps:
                with torch.no_grad():
                    out_eval = model.forward_from_img_emb(img_emb, img_atts, prompts, descs=None)
                    pure_by_step[s].append(out_eval["pred_mm"].cpu())

        restore_tta_state(model, q_snap, ln_snap)

    return {s: torch.cat(pure_by_step[s]).numpy() for s in eval_steps}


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

    for d_split, m_self in [
        (train_data, True),
        (val_data, False),
        (aghi_data, False),
        (a20k_data, False),
        (qeval_data, False),
    ]:
        attach_full3000_ae50_softmax(d_split, merged_emb, galleries, device, tau_g=0.03, mask_self=m_self)

    # 1. Load Full SimpleMetaNet (with L4 & L10 Discrepancy Meter)
    meta_net_with_disc = AspectMetaGateNet(anchor_tcls=galleries["anchor_tcls"], hidden_dim=128, dropout=0.15, temp=0.65).to(device)
    meta_net_with_disc.load_state_dict(torch.load(os.path.join(OUT_DIR, "simple_metanet_full3k_ae50.pth"), map_location=device, weights_only=False))
    meta_net_with_disc.eval()

    # 2. Train Ablated SimpleMetaNet WITHOUT L4 & L10 Discrepancy Meter
    meta_net_no_disc = train_metanet_no_disc(train_data, val_data, galleries["anchor_tcls"], device, epochs=60, lr=1.5e-3)
    torch.save(meta_net_no_disc.state_dict(), os.path.join(OUT_DIR, "simple_metanet_full3k_ae50_no_disc.pth"))

    # 3. Load UnifiedMARQFormer for TTA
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

    rows = []
    weight_comp_rows = []

    for ds_name, d_dict, lr_b, l_itc, in_w, post_w in test_configs:
        gt = d_dict["gt"].numpy()
        pred_zs = d_dict["pred_zs"].numpy()
        s1 = d_dict["S1_pt_gen"].numpy()
        s3 = d_dict["S3_pt_4d"].numpy()
        y_ret_4 = d_dict["y_ret_ae50_full"]
        y_fused_4 = d_dict["y_fused_ae50_full"]

        w_with = infer_weights(meta_net_with_disc, d_dict, device, use_ae50_only=True)
        w_nodisc = infer_weights_no_disc(meta_net_no_disc, d_dict, device)

        for w_label, w_cpu in [("With_L4_L10_Disc", w_with), ("No_L4_L10_Disc", w_nodisc)]:
            wm = w_cpu.numpy().mean(axis=0)
            win = np.argmax(w_cpu.numpy(), axis=1)
            weight_comp_rows.append({
                "dataset": ds_name,
                "metanet_input": w_label,
                "w_Tech": round(float(wm[0]), 4),
                "w_Aes": round(float(wm[1]), 4),
                "w_Nat": round(float(wm[2]), 4),
                "w_Def": round(float(wm[3]), 4),
                "top1_Tech%": round(float((win == 0).mean() * 100), 1),
                "top1_Aes%": round(float((win == 1).mean() * 100), 1),
                "top1_Nat%": round(float((win == 2).mean() * 100), 1),
                "top1_Def%": round(float((win == 3).mean() * 100), 1),
            })

        ablation_variants = [
            ("1_Full_With_L4L10_Disc (MetaNet + Gate)", w_with, True),
            ("2_Remove_Disc_from_MetaNet_Only (NoDisc_MetaNet + Gate)", w_nodisc, True),
            ("3_Remove_Disc_from_Gate_Only (MetaNet + NoGate)", w_with, False),
            ("4_Remove_Disc_Everywhere (NoDisc_MetaNet + NoGate)", w_nodisc, False),
        ]

        for ab_name, w_cpu, use_d_gate in ablation_variants:
            y_meta_ret = (w_cpu * y_ret_4).sum(dim=-1).numpy()
            y_meta_fused = (w_cpu * y_fused_4).sum(dim=-1).numpy()
            y_s1_mg4 = 0.50 * s1 + 0.50 * y_meta_fused
            y_s1_s3_mg4 = 0.35 * s1 + 0.15 * s3 + 0.50 * y_meta_fused

            prior_main = y_s1_s3_mg4 if "Q-Eval" in ds_name else y_s1_mg4

            if use_d_gate:
                d_meta = 0.5 * ((w_cpu * d_dict["disc_l4"]).sum(dim=-1) + (w_cpu * d_dict["disc_l10"]).sum(dim=-1)).numpy()
                alpha_g = np.clip((d_meta - 0.08) / 0.15, 0.0, 1.0)
                beta0 = post_w * float(1.0 - np.exp(-15.0 / 2.5)) * alpha_g if "EvalMI" not in ds_name else np.zeros_like(pred_zs)
            else:
                # Without the L4 & L10 Discrepancy Gate, every dataset (including EvalMI-Val!) gets constant un-gated blending!
                alpha_g = np.ones_like(pred_zs)
                beta0 = post_w * float(1.0 - np.exp(-15.0 / 2.5)) * alpha_g

            ret_s, ret_p = compute_srcc_plcc(y_meta_ret, gt)
            fused_s, fused_p = compute_srcc_plcc(y_meta_fused, gt)
            pr_s, pr_p = compute_srcc_plcc(prior_main, gt)

            bl0 = (1.0 - beta0) * pred_zs + beta0 * prior_main
            b0_s, b0_p = compute_srcc_plcc(bl0, gt)

            row_d = {
                "dataset": ds_name,
                "ablation_setting": ab_name,
                "pure_ret_srcc": round(ret_s, 4),
                "pure_ret_plcc": round(ret_p, 4),
                "fused_mg4_srcc": round(fused_s, 4),
                "fused_mg4_plcc": round(fused_p, 4),
                "hybrid_prior_srcc": round(pr_s, 4),
                "hybrid_prior_plcc": round(pr_p, 4),
                "step00_srcc": round(b0_s, 4),
                "step00_plcc": round(b0_p, 4),
            }

            if "EvalMI" in ds_name and use_d_gate:
                for s in (5, 10, 15):
                    row_d[f"tta_step{s:02d}_srcc"] = round(b0_s, 4)
                    row_d[f"tta_step{s:02d}_plcc"] = round(b0_p, 4)
            else:
                pure_steps = run_tta_ablation(
                    model, d_dict, w_cpu,
                    torch.tensor(prior_main, dtype=torch.float32),
                    device, use_disc_gate=use_d_gate,
                    lr=lr_b, lambda_itc=l_itc, inloop_w=in_w, eval_steps=(5, 10, 15)
                )
                for s in (5, 10, 15):
                    beta_s = post_w * float(1.0 - np.exp(-s / 2.5)) * alpha_g
                    bl_s = (1.0 - beta_s) * pure_steps[s] + beta_s * prior_main
                    ts, tp = compute_srcc_plcc(bl_s, gt)
                    row_d[f"tta_step{s:02d}_srcc"] = round(ts, 4)
                    row_d[f"tta_step{s:02d}_plcc"] = round(tp, 4)

            rows.append(row_d)

    # Also evaluate HPDv2 (7,725 pairs)
    if os.path.exists(HPD_FEATURES_CACHE_PT):
        hpd_data = torch.load(HPD_FEATURES_CACHE_PT, map_location="cpu", weights_only=False)
        attach_full3000_ae50_softmax(hpd_data, merged_emb, galleries, device, tau_g=0.03, mask_self=False)
        df_pairs = pd.read_csv(HPD_CSV)
        df_pairs.columns = df_pairs.columns.str.strip()
        img_names = hpd_data["df"]["image_name"].astype(str).tolist()
        prompts_all = hpd_data["df"]["prompt"].astype(str).tolist()
        make_score_map = lambda vals: {(img_names[i], prompts_all[i]): float(vals[i]) for i in range(len(img_names))}

        pred_zs_h = hpd_data["pred_zs"].numpy()
        s1_h = hpd_data["S1_pt_gen"].numpy()
        s3_h = hpd_data["S3_pt_4d"].numpy()

        w_h_with = infer_weights(meta_net_with_disc, hpd_data, device, use_ae50_only=True)
        w_h_nodisc = infer_weights_no_disc(meta_net_no_disc, hpd_data, device)

        print("\n================ HPDv2 L4/L10 DISCREPANCY METER ABLATION ================")
        for ab_name, w_h, use_d_gate in [
            ("1_Full_With_L4L10_Disc (MetaNet + Gate)", w_h_with, True),
            ("2_Remove_Disc_from_MetaNet_Only (NoDisc_MetaNet + Gate)", w_h_nodisc, True),
            ("3_Remove_Disc_from_Gate_Only (MetaNet + NoGate)", w_h_with, False),
            ("4_Remove_Disc_Everywhere (NoDisc_MetaNet + NoGate)", w_h_nodisc, False),
        ]:
            y_ret_h = (w_h * hpd_data["y_ret_ae50_full"]).sum(dim=-1).numpy()
            y_fused_h = (w_h * hpd_data["y_fused_ae50_full"]).sum(dim=-1).numpy()
            y_s13_h = 0.35 * s1_h + 0.15 * s3_h + 0.50 * y_fused_h
            if use_d_gate:
                d_meta_h = 0.5 * ((w_h * hpd_data["disc_l4"]).sum(dim=-1) + (w_h * hpd_data["disc_l10"]).sum(dim=-1)).numpy()
                alpha_gh = np.clip((d_meta_h - 0.08) / 0.15, 0.0, 1.0)
            else:
                alpha_gh = np.ones_like(pred_zs_h)
            beta_h = 0.15 * float(1.0 - np.exp(-15.0 / 2.5)) * alpha_gh
            r_ret = evaluate_pairs(df_pairs, make_score_map(y_ret_h))
            r_pr = evaluate_pairs(df_pairs, make_score_map(y_s13_h))
            r_bl = evaluate_pairs(df_pairs, make_score_map((1 - beta_h) * pred_zs_h + beta_h * y_s13_h))
            print(
                f"  [{ab_name:54s}] PureRet: {r_ret['pair_acc']:5.2f}% ({r_ret['prompt_srcc']:.4f}) | "
                f"Prior: {r_pr['pair_acc']:5.2f}% ({r_pr['prompt_srcc']:.4f}) | "
                f"0-Step: {r_bl['pair_acc']:5.2f}% (Hard {r_bl['hard_acc']:5.2f}%)"
            )

    df_res = pd.DataFrame(rows)
    df_w = pd.DataFrame(weight_comp_rows)
    out_csv = os.path.join(OUT_DIR, "ablation_remove_l4_l10_discrepancy_meter.csv")
    df_res.to_csv(out_csv, index=False)

    print("\n================ ABLATION: REMOVING LAYER 4 & 10 DISCREPANCY METER ================")
    print(df_res.to_string(index=False))
    print("\n================ ASPECT WEIGHT DISTRIBUTION COMPARISON ================")
    print(df_w.to_string(index=False))
    print(f"\n✓ Saved CSV: {out_csv}")


if __name__ == "__main__":
    main()
