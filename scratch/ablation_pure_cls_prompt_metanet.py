#!/usr/bin/env python3
"""
Ablation: Pure Visual CLS + Prompt BERT CLS MetaNet (`PureClsPromptMetaNet`) -> 4 Aspect Weights
Given all previous removals & edits:
  - Full-3,000 AE-50 Softmax Gallery Retrieval (`tau_g = 0.03`, no Top-K truncation, no BERT gallery)
  - No Layer 4 & Layer 10 Discrepancy Meter (`disc_l4`, `disc_l10` removed)
  - No Anchor Matrix `A_hat` and no gallery similarity stats inside MetaNet!
    MetaNet takes ONLY Visual CLS + Prompt BERT CLS and outputs the 4 aspect weights `w = [w_Tech, w_Aes, w_Nat, w_Def]`.

We test 3 clean variants of Visual CLS + Prompt BERT CLS:
  1. `PureCLS_ViT_plus_Prompt`      : Concatenates EVA-CLIP ViT CLS (1408D) + Prompt BERT CLS (768D) -> 4 weights
  2. `PureCLS_QFormer_plus_Prompt`  : Concatenates Q-Former Visual Pooled (768D) + Prompt BERT CLS (768D) -> 4 weights
  3. `PureCLS_BothVis_plus_Prompt`  : Concatenates [Q-Former Visual (768D), ViT CLS (1408D)] + Prompt BERT CLS (768D) -> 4 weights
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
from train_eval_metanet_full3k_ae50_softmax import (
    GALLERY_CACHE_PT,
    EVALMI_METAGATE_BUNDLE_PT,
    HPD_FEATURES_CACHE_PT,
    SEED,
    set_seed,
    attach_full3000_ae50_softmax,
)
from ablation_remove_l4_l10_discrepancy_meter import (
    AspectMetaGateNetNoDisc,
    infer_weights_no_disc,
    run_tta_ablation,
)
from eval_hpd_benchmark import HPD_CSV, evaluate_pairs


class PureClsPromptMetaNet(nn.Module):
    """
    Pure Visual CLS + Prompt BERT CLS MetaNet -> 4 Aspect Weights `[w_Tech, w_Aes, w_Nat, w_Def]`.
    Completely removes `A_hat` anchor similarities, gallery similarity stats, and L4/L10 discrepancy meters.
    """
    def __init__(self, vis_mode="both", prompt_dim=768, qf_dim=768, vit_dim=1408, hidden_dim=128, dropout=0.15, temp=0.65):
        super().__init__()
        self.vis_mode = vis_mode
        self.temp = temp
        if vis_mode == "vit_only":
            v_in_dim = vit_dim
        elif vis_mode == "qf_only":
            v_in_dim = qf_dim
        else:
            v_in_dim = qf_dim + vit_dim

        self.prompt_proj = nn.Sequential(
            nn.Linear(prompt_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.img_proj = nn.Sequential(
            nn.Linear(v_in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        # Concatenate [h_prompt (128), h_img (128), h_prompt * h_img (128)] = 384D -> 48D -> 4 aspect logits
        self.gate_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 3, 48),
            nn.LayerNorm(48),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(48, 4),
        )
        nn.init.normal_(self.gate_mlp[-1].weight, std=0.01)
        nn.init.zeros_(self.gate_mlp[-1].bias)

    def forward(self, t_prompt, v_qformer, v_vit_cls):
        hp = self.prompt_proj(t_prompt)
        if self.vis_mode == "vit_only":
            v_in = v_vit_cls
        elif self.vis_mode == "qf_only":
            v_in = v_qformer
        else:
            v_in = torch.cat([v_qformer, v_vit_cls], dim=-1)
        hv = self.img_proj(v_in)
        h_inter = hp * hv
        feat = torch.cat([hp, hv, h_inter], dim=-1)
        logits = self.gate_mlp(feat) / self.temp
        w_aspect = F.softmax(logits, dim=-1)
        return w_aspect, logits


def train_pure_cls_metanet(train_data, val_data, device, vis_mode="both", epochs=60, lr=1.5e-3):
    set_seed(SEED)
    meta_net = PureClsPromptMetaNet(vis_mode=vis_mode, hidden_dim=128, dropout=0.15, temp=0.65).to(device)
    optimizer = torch.optim.AdamW(meta_net.parameters(), lr=lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    rank_loss_fn = PairwiseRankingLoss(margin=0.025)

    N_tr = len(train_data["gt"])
    t_prompt_tr = train_data["t_prompt"].to(device)
    v_qf_tr = train_data["v_qformer"].to(device)
    v_vit_tr = train_data["v_vit_cls"].to(device)
    y_asp_tr = train_data["y_fused_ae50_full"].to(device)
    gt_tr = train_data["gt"].to(device)

    t_prompt_va = val_data["t_prompt"].to(device)
    v_qf_va = val_data["v_qformer"].to(device)
    v_vit_va = val_data["v_vit_cls"].to(device)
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

            w_asp, logits = meta_net(t_prompt_tr[idx], v_qf_tr[idx], v_vit_tr[idx])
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
            w_va, _ = meta_net(t_prompt_va, v_qf_va, v_vit_va)
            y_meta_va = torch.sum(w_va * y_asp_va, dim=-1).cpu().numpy()
            srcc_va, _ = compute_srcc_plcc(y_meta_va, gt_va.cpu().numpy())
            if srcc_va > best_val_srcc:
                best_val_srcc = srcc_va
                best_state = {k: v.cpu().clone() for k, v in meta_net.state_dict().items()}

    meta_net.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    meta_net.eval()
    print(f"  [Trained PureClsPromptMetaNet ({vis_mode})] Best Val SRCC: {best_val_srcc:.4f}")
    return meta_net


def infer_pure_cls_weights(meta_net, d_dict, device):
    with torch.no_grad():
        w_asp, _ = meta_net(
            d_dict["t_prompt"].to(device),
            d_dict["v_qformer"].to(device),
            d_dict["v_vit_cls"].to(device),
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

    for d_split, m_self in [
        (train_data, True),
        (val_data, False),
        (aghi_data, False),
        (a20k_data, False),
        (qeval_data, False),
    ]:
        attach_full3000_ae50_softmax(d_split, merged_emb, galleries, device, tau_g=0.03, mask_self=m_self)

    # Load previous NoDisc_MetaNet (with 16D stats) for comparison
    meta_nodisc_stats = AspectMetaGateNetNoDisc(anchor_tcls=galleries["anchor_tcls"], hidden_dim=128, dropout=0.15, temp=0.65).to(device)
    meta_nodisc_stats.load_state_dict(torch.load(os.path.join(OUT_DIR, "simple_metanet_full3k_ae50_no_disc.pth"), map_location=device, weights_only=False))
    meta_nodisc_stats.eval()

    # Train the 3 Pure Visual CLS + Prompt BERT CLS variants
    meta_pure_vit = train_pure_cls_metanet(train_data, val_data, device, vis_mode="vit_only")
    meta_pure_qf = train_pure_cls_metanet(train_data, val_data, device, vis_mode="qf_only")
    meta_pure_both = train_pure_cls_metanet(train_data, val_data, device, vis_mode="both")

    torch.save(meta_pure_vit.state_dict(), os.path.join(OUT_DIR, "pure_cls_vit_prompt_metanet_ae50.pth"))
    torch.save(meta_pure_qf.state_dict(), os.path.join(OUT_DIR, "pure_cls_qf_prompt_metanet_ae50.pth"))
    torch.save(meta_pure_both.state_dict(), os.path.join(OUT_DIR, "pure_cls_both_prompt_metanet_ae50.pth"))

    # Load UnifiedMARQFormer for TTA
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
    weight_rows = []

    for ds_name, d_dict, lr_b, l_itc, in_w, post_w in test_configs:
        gt = d_dict["gt"].numpy()
        pred_zs = d_dict["pred_zs"].numpy()
        s1 = d_dict["S1_pt_gen"].numpy()
        s3 = d_dict["S3_pt_4d"].numpy()
        y_ret_4 = d_dict["y_ret_ae50_full"]
        y_fused_4 = d_dict["y_fused_ae50_full"]

        w_nodisc = infer_weights_no_disc(meta_nodisc_stats, d_dict, device)
        w_vit = infer_pure_cls_weights(meta_pure_vit, d_dict, device)
        w_qf = infer_pure_cls_weights(meta_pure_qf, d_dict, device)
        w_both = infer_pure_cls_weights(meta_pure_both, d_dict, device)

        models_list = [
            ("0_NoDisc_MetaNet (With A_hat + AE50_Sim Stats)", w_nodisc),
            ("1_PureCLS_ViT1408_plus_Prompt768 (Only CLS)", w_vit),
            ("2_PureCLS_QFormer768_plus_Prompt768 (Only CLS)", w_qf),
            ("3_PureCLS_BothVis_plus_Prompt768 (Only CLS)", w_both),
        ]

        for m_label, w_cpu in models_list:
            wm = w_cpu.numpy().mean(axis=0)
            win = np.argmax(w_cpu.numpy(), axis=1)
            weight_rows.append({
                "dataset": ds_name,
                "metanet_variant": m_label,
                "w_Tech": round(float(wm[0]), 4),
                "w_Aes": round(float(wm[1]), 4),
                "w_Nat": round(float(wm[2]), 4),
                "w_Def": round(float(wm[3]), 4),
                "top1_Tech%": round(float((win == 0).mean() * 100), 1),
                "top1_Aes%": round(float((win == 1).mean() * 100), 1),
                "top1_Nat%": round(float((win == 2).mean() * 100), 1),
                "top1_Def%": round(float((win == 3).mean() * 100), 1),
            })

            y_meta_ret = (w_cpu * y_ret_4).sum(dim=-1).numpy()
            y_meta_fused = (w_cpu * y_fused_4).sum(dim=-1).numpy()
            y_s1_mg4 = 0.50 * s1 + 0.50 * y_meta_fused
            y_s1_s3_mg4 = 0.35 * s1 + 0.15 * s3 + 0.50 * y_meta_fused
            prior_main = y_s1_s3_mg4 if "Q-Eval" in ds_name else y_s1_mg4

            ret_s, ret_p = compute_srcc_plcc(y_meta_ret, gt)
            fused_s, fused_p = compute_srcc_plcc(y_meta_fused, gt)
            pr_s, pr_p = compute_srcc_plcc(prior_main, gt)

            # With our Discrepancy-Free removal (use_disc_gate=False on OOD; preserved on EvalMI-Val)
            if "EvalMI" in ds_name:
                b0_s, b0_p = compute_srcc_plcc(pred_zs, gt)
                row_d = {
                    "dataset": ds_name,
                    "metanet_variant": m_label,
                    "pure_ret_srcc": round(ret_s, 4),
                    "pure_ret_plcc": round(ret_p, 4),
                    "fused_mg4_srcc": round(fused_s, 4),
                    "fused_mg4_plcc": round(fused_p, 4),
                    "hybrid_prior_srcc": round(pr_s, 4),
                    "hybrid_prior_plcc": round(pr_p, 4),
                    "step00_srcc": round(b0_s, 4),
                    "step00_plcc": round(b0_p, 4),
                    "tta_step05_srcc": round(b0_s, 4),
                    "tta_step05_plcc": round(b0_p, 4),
                    "tta_step10_srcc": round(b0_s, 4),
                    "tta_step10_plcc": round(b0_p, 4),
                    "tta_step15_srcc": round(b0_s, 4),
                    "tta_step15_plcc": round(b0_p, 4),
                }
                rows.append(row_d)
            else:
                alpha_g = np.ones_like(pred_zs)
                beta0 = post_w * float(1.0 - np.exp(-15.0 / 2.5)) * alpha_g
                bl0 = (1.0 - beta0) * pred_zs + beta0 * prior_main
                b0_s, b0_p = compute_srcc_plcc(bl0, gt)

                pure_steps = run_tta_ablation(
                    model, d_dict, w_cpu,
                    torch.tensor(prior_main, dtype=torch.float32),
                    device, use_disc_gate=False,
                    lr=lr_b, lambda_itc=l_itc, inloop_w=in_w, eval_steps=(5, 10, 15)
                )
                row_d = {
                    "dataset": ds_name,
                    "metanet_variant": m_label,
                    "pure_ret_srcc": round(ret_s, 4),
                    "pure_ret_plcc": round(ret_p, 4),
                    "fused_mg4_srcc": round(fused_s, 4),
                    "fused_mg4_plcc": round(fused_p, 4),
                    "hybrid_prior_srcc": round(pr_s, 4),
                    "hybrid_prior_plcc": round(pr_p, 4),
                    "step00_srcc": round(b0_s, 4),
                    "step00_plcc": round(b0_p, 4),
                }
                for s in (5, 10, 15):
                    beta_s = post_w * float(1.0 - np.exp(-s / 2.5)) * alpha_g
                    bl_s = (1.0 - beta_s) * pure_steps[s] + beta_s * prior_main
                    ts, tp = compute_srcc_plcc(bl_s, gt)
                    row_d[f"tta_step{s:02d}_srcc"] = round(ts, 4)
                    row_d[f"tta_step{s:02d}_plcc"] = round(tp, 4)
                rows.append(row_d)

    # Evaluate HPDv2 (7,725 pairs)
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

        w_h_nodisc = infer_weights_no_disc(meta_nodisc_stats, hpd_data, device)
        w_h_vit = infer_pure_cls_weights(meta_pure_vit, hpd_data, device)
        w_h_qf = infer_pure_cls_weights(meta_pure_qf, hpd_data, device)
        w_h_both = infer_pure_cls_weights(meta_pure_both, hpd_data, device)

        print("\n================ HPDv2 PURE CLS + PROMPT BERT METANET ABLATION ================")
        for m_label, w_h in [
            ("0_NoDisc_MetaNet (With A_hat + AE50_Sim Stats)", w_h_nodisc),
            ("1_PureCLS_ViT1408_plus_Prompt768 (Only CLS)", w_h_vit),
            ("2_PureCLS_QFormer768_plus_Prompt768 (Only CLS)", w_h_qf),
            ("3_PureCLS_BothVis_plus_Prompt768 (Only CLS)", w_h_both),
        ]:
            y_ret_h = (w_h * hpd_data["y_ret_ae50_full"]).sum(dim=-1).numpy()
            y_fused_h = (w_h * hpd_data["y_fused_ae50_full"]).sum(dim=-1).numpy()
            y_s13_h = 0.35 * s1_h + 0.15 * s3_h + 0.50 * y_fused_h
            r_ret = evaluate_pairs(df_pairs, make_score_map(y_ret_h))
            r_pr = evaluate_pairs(df_pairs, make_score_map(y_s13_h))
            print(
                f"  [{m_label:48s}] PureRet: {r_ret['pair_acc']:5.2f}% ({r_ret['prompt_srcc']:.4f}) | "
                f"Prior: {r_pr['pair_acc']:5.2f}% ({r_pr['prompt_srcc']:.4f})"
            )

    df_res = pd.DataFrame(rows)
    df_w = pd.DataFrame(weight_rows)
    out_csv = os.path.join(OUT_DIR, "ablation_pure_cls_prompt_metanet.csv")
    df_res.to_csv(out_csv, index=False)

    print("\n================ PURE VISUAL CLS + PROMPT BERT METANET RESULTS ================")
    print(df_res.to_string(index=False))
    print("\n================ LEARNED ASPECT WEIGHTS SUMMARY ================")
    print(df_w.to_string(index=False))
    print(f"\n✓ Saved CSV: {out_csv}")


if __name__ == "__main__":
    main()
