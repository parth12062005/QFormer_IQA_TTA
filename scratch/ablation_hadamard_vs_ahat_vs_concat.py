#!/usr/bin/env python3
"""
Complete 5-Way Ablation of MetaNet Design Components on Full-3,000 AE-50 Softmax Gallery:
  0. `0_None_Uniform (w = 0.25 each)`                   : No MetaNet at all (`w = [0.25, 0.25, 0.25, 0.25]`)
  1. `1_Pure_CLS_Concat_Only (No Hadamard, No A_hat)`   : `[h_prompt || h_vis] -> MLP -> 4 weights`
  2. `2_CLS_with_Hadamard_Only (Hadamard, No A_hat)`    : `[h_prompt || h_vis || (h_prompt * h_vis)] -> MLP -> 4 weights`
  3. `3_CLS_with_A_hat_Only (No Hadamard, With A_hat)`  : `[h_prompt || h_vis || stats(A_hat)] -> MLP -> 4 weights`
  4. `4_Both_Hadamard_and_A_hat (Hadamard + A_hat)`     : `[h_prompt || h_vis || (h_prompt * h_vis) || stats(A_hat)] -> MLP -> 4 weights`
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
from ablation_remove_l4_l10_discrepancy_meter import run_tta_ablation
from eval_hpd_benchmark import HPD_CSV, evaluate_pairs


class ModularMetaNet(nn.Module):
    def __init__(self, anchor_tcls, use_hadamard=True, use_ahat=False, prompt_dim=768, qf_dim=768, hidden_dim=128, dropout=0.15, temp=0.65):
        super().__init__()
        self.register_buffer("anchor_tcls", anchor_tcls.detach().clone())  # [4, 768]
        self.use_hadamard = use_hadamard
        self.use_ahat = use_ahat
        self.temp = temp

        self.prompt_proj = nn.Sequential(
            nn.Linear(prompt_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.img_proj = nn.Sequential(
            nn.Linear(qf_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        in_dim = hidden_dim * (3 if use_hadamard else 2)
        if use_ahat:
            # 4 prompt-anchor sims + 4 vis-anchor sims = 8 A_hat stats
            self.stat_norm = nn.LayerNorm(8)
            self.stat_linear = nn.Linear(8, 4)
            nn.init.normal_(self.stat_linear.weight, std=0.02)
            nn.init.zeros_(self.stat_linear.bias)
            in_dim += 8

        self.gate_mlp = nn.Sequential(
            nn.Linear(in_dim, 48),
            nn.LayerNorm(48),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(48, 4),
        )
        nn.init.normal_(self.gate_mlp[-1].weight, std=0.01)
        nn.init.zeros_(self.gate_mlp[-1].bias)

    def forward(self, t_prompt, v_qformer):
        hp = self.prompt_proj(t_prompt)
        hv = self.img_proj(v_qformer)
        parts = [hp, hv]
        if self.use_hadamard:
            parts.append(hp * hv)
        if self.use_ahat:
            sim_p_anc = torch.matmul(t_prompt, self.anchor_tcls.T)
            sim_v_anc = torch.matmul(v_qformer, self.anchor_tcls.T)
            stats = self.stat_norm(torch.cat([sim_p_anc, sim_v_anc], dim=-1))
            parts.append(stats)
            feat = torch.cat(parts, dim=-1)
            logits = (self.gate_mlp(feat) + self.stat_linear(stats)) / self.temp
        else:
            feat = torch.cat(parts, dim=-1)
            logits = self.gate_mlp(feat) / self.temp
        w_aspect = F.softmax(logits, dim=-1)
        return w_aspect, logits


def train_modular_metanet(train_data, val_data, anchor_tcls, device, use_hadamard=True, use_ahat=False, epochs=60, lr=1.5e-3):
    set_seed(SEED)
    meta_net = ModularMetaNet(anchor_tcls, use_hadamard=use_hadamard, use_ahat=use_ahat).to(device)
    optimizer = torch.optim.AdamW(meta_net.parameters(), lr=lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    rank_loss_fn = PairwiseRankingLoss(margin=0.025)

    N_tr = len(train_data["gt"])
    t_prompt_tr = train_data["t_prompt"].to(device)
    v_qf_tr = train_data["v_qformer"].to(device)
    y_asp_tr = train_data["y_fused_ae50_full"].to(device)
    gt_tr = train_data["gt"].to(device)

    t_prompt_va = val_data["t_prompt"].to(device)
    v_qf_va = val_data["v_qformer"].to(device)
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
            w_asp, logits = meta_net(t_prompt_tr[idx], v_qf_tr[idx])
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
            w_va, _ = meta_net(t_prompt_va, v_qf_va)
            y_meta_va = torch.sum(w_va * y_asp_va, dim=-1).cpu().numpy()
            srcc_va, _ = compute_srcc_plcc(y_meta_va, gt_va.cpu().numpy())
            if srcc_va > best_val_srcc:
                best_val_srcc = srcc_va
                best_state = {k: v.cpu().clone() for k, v in meta_net.state_dict().items()}

    meta_net.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    meta_net.eval()
    return meta_net


def main():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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

    for d_split, m_self in [(train_data, True), (val_data, False), (aghi_data, False), (a20k_data, False), (qeval_data, False)]:
        attach_full3000_ae50_softmax(d_split, merged_emb, galleries, device, tau_g=0.03, mask_self=m_self)

    anc = galleries["anchor_tcls"]
    m_concat = train_modular_metanet(train_data, val_data, anc, device, use_hadamard=False, use_ahat=False)
    m_had = train_modular_metanet(train_data, val_data, anc, device, use_hadamard=True, use_ahat=False)
    m_ahat = train_modular_metanet(train_data, val_data, anc, device, use_hadamard=False, use_ahat=True)
    m_both = train_modular_metanet(train_data, val_data, anc, device, use_hadamard=True, use_ahat=True)

    rows = []
    w_rows = []
    for ds_name, d_dict in [
        ("EvalMI-Val (400)", val_data),
        ("AGHI-QA (800)", aghi_data),
        ("AGIQA-20K (1320)", a20k_data),
        ("Q-Eval (500)", qeval_data),
    ]:
        N = len(d_dict["gt"])
        gt = d_dict["gt"].numpy()
        pred_zs = d_dict["pred_zs"].numpy()
        s1 = d_dict["S1_pt_gen"].numpy()
        s3 = d_dict["S3_pt_4d"].numpy()
        y_ret_4 = d_dict["y_ret_ae50_full"]
        y_fused_4 = d_dict["y_fused_ae50_full"]

        with torch.no_grad():
            tp = d_dict["t_prompt"].to(device)
            vq = d_dict["v_qformer"].to(device)
            w_none = torch.full((N, 4), 0.25)
            w_concat = m_concat(tp, vq)[0].cpu()
            w_had = m_had(tp, vq)[0].cpu()
            w_ahat = m_ahat(tp, vq)[0].cpu()
            w_both = m_both(tp, vq)[0].cpu()

        for v_name, w_cpu in [
            ("0_None (Uniform 0.25)", w_none),
            ("1_Pure_Concat_Only (No Hadamard, No A_hat)", w_concat),
            ("2_With_Hadamard_Only (Hadamard, No A_hat)", w_had),
            ("3_With_A_hat_Only (No Hadamard, With A_hat)", w_ahat),
            ("4_Both (Hadamard + A_hat)", w_both),
        ]:
            wm = w_cpu.numpy().mean(axis=0)
            win = np.argmax(w_cpu.numpy(), axis=1)
            w_rows.append({
                "dataset": ds_name,
                "variant": v_name,
                "top1_Tech%": round(float((win == 0).mean() * 100), 1),
                "top1_Aes%": round(float((win == 1).mean() * 100), 1),
                "top1_Nat%": round(float((win == 2).mean() * 100), 1),
                "top1_Def%": round(float((win == 3).mean() * 100), 1),
            })
            y_ret = (w_cpu * y_ret_4).sum(dim=-1).numpy()
            y_fus = (w_cpu * y_fused_4).sum(dim=-1).numpy()
            y_pr = (0.35 * s1 + 0.15 * s3 + 0.50 * y_fus) if "Q-Eval" in ds_name else (0.50 * s1 + 0.50 * y_fus)
            rs, rp = compute_srcc_plcc(y_ret, gt)
            fs, fp = compute_srcc_plcc(y_fus, gt)
            ps, pp = compute_srcc_plcc(y_pr, gt)
            rows.append({
                "dataset": ds_name,
                "variant": v_name,
                "pure_ret_srcc": round(rs, 4),
                "pure_ret_plcc": round(rp, 4),
                "fused_mg4_srcc": round(fs, 4),
                "fused_mg4_plcc": round(fp, 4),
                "hybrid_prior_srcc": round(ps, 4),
                "hybrid_prior_plcc": round(pp, 4),
            })

    print("\n================ 5-WAY ABLATION: NONE vs CONCAT vs HADAMARD vs A_HAT vs BOTH ================")
    print(pd.DataFrame(rows).to_string(index=False))
    print("\n================ TOP-1 ASPECT ROUTING DISTRIBUTION ================")
    print(pd.DataFrame(w_rows).to_string(index=False))


if __name__ == "__main__":
    main()
