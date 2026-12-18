#!/usr/bin/env python3
"""
Fast Stage 1 Ablation for Presentation Cleanup (4-Loss `MetaNet`: `1.00 L_MSE + 0.50 L_Rank + 0.35 L_KL + 0.06 L_MOS_BT`):
  Tests across all 9 splits:
    00_Shared_389D (Baseline)     : Shared-Residual `768->128` + `389D` Gate (`[hp(128) || hv(128) || hp*hv(128) || s_cos(1) || block_cos(4)]`)
    01_Shared_384D (No Cos/Blk4)  : Shared-Residual `768->128` + Clean `384D` Gate (`[hp(128) || hv(128) || hp*hv(128)]`)
    02_Unshared_389D              : Unshared `768->128` (`prompt_proj`, `img_proj`) + `389D` Gate
    03_Unshared_384D (Cleanest)   : Unshared `768->128` (`prompt_proj`, `img_proj`) + Clean `384D` Gate (`[hp(128) || hv(128) || hp*hv(128)]`)

  Also compares for `y_prior`:
    - `prior_old_srcc`: `0.35 S1 + 0.15 S3 + 0.50 MG4` (on Q-Eval/HPDv2) else `0.50 S1 + 0.50 MG4`
    - `prior_uni_srcc`: Uniform `0.50 S1 + 0.50 MG4` across ALL datasets (no S3, no dataset if/else switch!)
"""

import os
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
    OUT_DIR,
)
from train_eval_metanet_full3k_ae50_softmax import (
    GALLERY_CACHE_PT,
    EVALMI_METAGATE_BUNDLE_PT,
    HPD_FEATURES_CACHE_PT,
    SEED,
    set_seed,
)
from eval_hpd_benchmark import HPD_CSV
from ablation_mos_calibrated_cosine_hadamard import (
    mos_weighted_barlow_twins_loss,
    evaluate_cosine_mos_diagnostics,
)
from eval_balanced_800_all_datasets import (
    QEVAL_FULL_CACHE_PT,
    EVALMI_VAL800_CACHE_PT,
    TARGET_N,
    prepare_hpd_800_split,
)
from run_finalized_evaclip_3loss_metanet_2loss_tta_best_of_all_v2 import (
    attach_full3000_ae50_softmax_clean,
)

ALPHA_COS = 0.08


def fast_subsample_1d2d_only(d_dict, idx_np):
    """Fast subsampling of 1D/2D Stage 1 tensors without touching heavy 3D ViT `cached_batches`."""
    idx_t = torch.from_numpy(idx_np).long()
    out = {"df": d_dict["df"].iloc[idx_np].reset_index(drop=True)}
    for k in ("t_prompt", "v_qformer", "gt", "pred_zs", "S1_pt_gen", "S3_pt_4d", "y_aspect_txt_reg"):
        if k in d_dict:
            out[k] = d_dict[k][idx_t].clone()
    return out


class CleanMetaNet(nn.Module):
    """
    Configurable 128D Hadamard `MetaNet` testing:
      - `use_shared`: True (Shared-Residual 768->128) vs False (Unshared `prompt_proj` & `img_proj` 768->128)
      - `use_cos_in_gate`: True (389D Gate input with `s_cos` + `block_cos`) vs False (Clean 384D Gate `[hp || hv || hp*hv]`)
    """
    def __init__(self, use_shared=False, use_cos_in_gate=False, dim_in=768, hidden_dim=128, dropout=0.15, temp=0.65):
        super().__init__()
        self.use_shared = use_shared
        self.use_cos_in_gate = use_cos_in_gate
        self.hidden_dim = hidden_dim
        self.temp = temp

        if self.use_shared:
            self.shared_linear = nn.Linear(dim_in, hidden_dim)
            self.res_p = nn.Linear(dim_in, hidden_dim)
            self.res_v = nn.Linear(dim_in, hidden_dim)
            nn.init.zeros_(self.res_p.weight)
            nn.init.zeros_(self.res_p.bias)
            nn.init.zeros_(self.res_v.weight)
            nn.init.zeros_(self.res_v.bias)
            self.ln_p = nn.LayerNorm(hidden_dim)
            self.ln_v = nn.LayerNorm(hidden_dim)
            self.drop = nn.Dropout(dropout)
        else:
            self.prompt_proj = nn.Sequential(
                nn.Linear(dim_in, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.img_proj = nn.Sequential(
                nn.Linear(dim_in, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )

        # Keep RNG sequence identical if needed
        self.aspect_proj = nn.ModuleList([nn.Linear(50, hidden_dim // 4, bias=False) for _ in range(4)])

        self.cos_scale = nn.Parameter(torch.tensor(0.80))
        self.cos_bias = nn.Parameter(torch.tensor(0.25))

        gate_in_dim = (hidden_dim * 3 + 5) if self.use_cos_in_gate else (hidden_dim * 3)
        self.gate_mlp = nn.Sequential(
            nn.Linear(gate_in_dim, 48),
            nn.LayerNorm(48),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(48, 4),
        )
        nn.init.normal_(self.gate_mlp[-1].weight, std=0.01)
        nn.init.zeros_(self.gate_mlp[-1].bias)

    def encode_128d(self, t_prompt, v_qformer):
        if self.use_shared:
            hp = self.drop(F.gelu(self.ln_p(self.shared_linear(t_prompt) + 0.30 * self.res_p(t_prompt))))
            hv = self.drop(F.gelu(self.ln_v(self.shared_linear(v_qformer) + 0.30 * self.res_v(v_qformer))))
        else:
            hp = self.prompt_proj(t_prompt)
            hv = self.img_proj(v_qformer)
        return hp, hv

    def forward(self, t_prompt, v_qformer):
        hp, hv = self.encode_128d(t_prompt, v_qformer)
        hp_unit = F.normalize(hp, dim=-1)
        hv_unit = F.normalize(hv, dim=-1)

        s_cos = (hp_unit * hv_unit).sum(dim=-1)
        y_cos = self.cos_scale * s_cos + self.cos_bias

        hp_n = hp_unit * np.sqrt(self.hidden_dim)
        hv_n = hv_unit * np.sqrt(self.hidden_dim)
        h_inter = hp_n * hv_n

        if self.use_cos_in_gate:
            block_cos = (hp_unit.view(-1, 4, 32) * hv_unit.view(-1, 4, 32)).sum(dim=-1) * 4.0
            feat = torch.cat([hp_n, hv_n, h_inter, s_cos.unsqueeze(-1), block_cos], dim=-1)
        else:
            feat = torch.cat([hp_n, hv_n, h_inter], dim=-1)

        logits = self.gate_mlp(feat) / self.temp
        w = F.softmax(logits, dim=-1)
        return w, logits, hp, hv, s_cos, y_cos


def train_4loss_variant(train_data, val_data, use_shared, use_cos_in_gate, device, epochs=60, lr=1.5e-3):
    set_seed(SEED)
    meta_net = CleanMetaNet(use_shared=use_shared, use_cos_in_gate=use_cos_in_gate, hidden_dim=128, dropout=0.15, temp=0.65).to(device)
    optimizer = torch.optim.AdamW(meta_net.parameters(), lr=lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    rank_loss_fn = PairwiseRankingLoss(margin=0.025)

    N_tr = len(train_data["gt"])
    t_prompt_tr = train_data["t_prompt"].to(device)
    v_qf_tr = train_data["v_qformer"].to(device)
    y_asp_tr = train_data["y_fused_ae50_full"].to(device)
    y_ret_tr = train_data["y_ret_ae50_full"].to(device)
    gt_tr = train_data["gt"].to(device)

    t_prompt_va = val_data["t_prompt"].to(device)
    v_qf_va = val_data["v_qformer"].to(device)
    y_asp_va = val_data["y_fused_ae50_full"].to(device)
    gt_va = val_data["gt"].to(device)

    abs_err_tr = torch.abs(y_ret_tr - gt_tr.unsqueeze(-1))
    abs_err_centered = abs_err_tr - abs_err_tr.mean(dim=0, keepdim=True)
    oracle_prob_tr = F.softmax(-abs_err_centered / 0.02, dim=-1)

    batch_size = 128
    best_val_srcc = -1.0
    best_state = None

    for ep in range(1, epochs + 1):
        meta_net.train()
        perm = torch.randperm(N_tr, device=device)
        for i0 in range(0, N_tr, batch_size):
            idx = perm[i0 : i0 + batch_size]
            optimizer.zero_grad()

            w_asp, logits, hp, hv, s_cos, y_cos = meta_net(t_prompt_tr[idx], v_qf_tr[idx])
            y_fus_pure = torch.sum(w_asp * y_asp_tr[idx], dim=-1)
            y_meta = (1.0 - ALPHA_COS) * y_fus_pure + ALPHA_COS * y_cos

            loss_mse = F.mse_loss(y_meta, gt_tr[idx])
            loss_rank = rank_loss_fn(y_meta, gt_tr[idx])
            loss_kl = F.kl_div(F.log_softmax(logits, dim=-1), oracle_prob_tr[idx], reduction="batchmean")
            loss_mbt = mos_weighted_barlow_twins_loss(hp, hv, gt_tr[idx], lambda_off=0.02)

            loss = 1.00 * loss_mse + 0.50 * loss_rank + 0.35 * loss_kl + 0.06 * loss_mbt
            loss.backward()
            optimizer.step()

        scheduler.step()
        meta_net.eval()
        with torch.no_grad():
            w_va, _, _, _, _, y_cos_va = meta_net(t_prompt_va, v_qf_va)
            y_fus_va = torch.sum(w_va * y_asp_va, dim=-1)
            y_meta_va = (1.0 - ALPHA_COS) * y_fus_va + ALPHA_COS * y_cos_va
            srcc_va, _ = compute_srcc_plcc(y_meta_va.cpu().numpy(), gt_va.cpu().numpy())
            if srcc_va > best_val_srcc:
                best_val_srcc = srcc_va
                best_state = {k: v.cpu().clone() for k, v in meta_net.state_dict().items()}

    meta_net.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    meta_net.eval()
    return meta_net, best_val_srcc


def eval_split(meta_net, ds_name, d_dict, post_w, device):
    diag = evaluate_cosine_mos_diagnostics(meta_net, d_dict, device)
    gt = d_dict["gt"].numpy()
    pred_zs = d_dict["pred_zs"].numpy()
    s1 = d_dict["S1_pt_gen"].numpy()
    s3 = d_dict["S3_pt_4d"].numpy()
    y_fused_4 = d_dict["y_fused_ae50_full"]

    with torch.no_grad():
        w_dev, _, _, _, _, y_cos_0 = meta_net(d_dict["t_prompt"].to(device), d_dict["v_qformer"].to(device))
        w_cpu = w_dev.cpu()
        y_cos_np = y_cos_0.cpu().numpy()

    y_fus_pure = (w_cpu * y_fused_4).sum(dim=-1).numpy()
    y_mg4 = (1.0 - ALPHA_COS) * y_fus_pure + ALPHA_COS * y_cos_np

    # Old prior (dataset if/else switch with S1 + S3) vs Uniform single formula `0.50 * S1 + 0.50 * y_mg4`
    use_s1_s3 = ("Q-Eval" in ds_name) or ("HPDv2" in ds_name)
    y_pr_old = (0.35 * s1 + 0.15 * s3 + 0.50 * y_mg4) if use_s1_s3 else (0.50 * s1 + 0.50 * y_mg4)
    y_pr_uni = 0.50 * s1 + 0.50 * y_mg4

    beta0 = 0.0 if ("EvalMI" in ds_name) else (post_w * float(1.0 - np.exp(-15.0 / 2.5)))
    y_st0_uni = (1.0 - beta0) * pred_zs + beta0 * y_pr_uni

    pf_s, _ = compute_srcc_plcc(y_fus_pure, gt)
    mg4_s, mg4_p = compute_srcc_plcc(y_mg4, gt)
    pri_old_s, _ = compute_srcc_plcc(y_pr_old, gt)
    pri_uni_s, _ = compute_srcc_plcc(y_pr_uni, gt)
    s0_uni_s, _ = compute_srcc_plcc(y_st0_uni, gt)

    return {
        "mg4_srcc": round(mg4_s, 4),
        "mg4_plcc": round(mg4_p, 4),
        "pure_fus_srcc": round(pf_s, 4),
        "cos128_srcc": diag["cos_vs_mos_srcc"],
        "diag_corr": diag["diag_channel_corr"],
        "gap_hi_lo": diag["delta_hi_minus_lo"],
        "prior_old_srcc": round(pri_old_s, 4),
        "prior_uni_srcc": round(pri_uni_s, 4),
        "step0_uni_srcc": round(s0_uni_s, 4),
    }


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
    a20k_800 = fast_subsample_1d2d_only(a20k_1320, a20k_idx800)

    rng_qeval = np.random.RandomState(SEED)
    qeval_idx800 = np.sort(rng_qeval.choice(len(qeval_8566["df"]), size=TARGET_N, replace=False))
    qeval_800 = fast_subsample_1d2d_only(qeval_8566, qeval_idx800)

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

    configs = [
        ("00_Shared_389D (Baseline: w/ s_cos + block_cos)", True, True),
        ("01_Shared_384D (Remove s_cos + block_cos from Gate)", True, False),
        ("02_Unshared_389D (Unshared 768->128, 389D Gate)", False, True),
        ("03_Unshared_384D (Cleanest: Unshared 768->128 + 384D Gate)", False, False),
    ]

    ood_800 = ["AGHI-QA (800)", "AGIQA-20K (800)", "Q-Eval (800)", "HPDv2 (800)"]
    rows = []

    print("\n=======================================================================================")
    print("=== STAGE 1 ABLATION: 389D vs 384D GATE (NO BLOCK_COS) & SHARED vs UNSHARED 768->128 ===")
    print("=======================================================================================")

    for name, use_sh, use_cos_g in configs:
        net, best_val = train_4loss_variant(train_data, val_400, use_sh, use_cos_g, device, epochs=60, lr=1.5e-3)
        print(f"\n>>> `{name}` | Val-400 MG4 SRCC = {best_val:.4f}")
        rmap = {}
        for ds_name, d_sp, post_w, _ in all_splits:
            r = eval_split(net, ds_name, d_sp, post_w, device)
            rmap[ds_name] = r
            rows.append({"variant": name, "dataset": ds_name, **r})
            print(
                f"  [{ds_name:22s}] MG4={r['mg4_srcc']:.4f}/{r['mg4_plcc']:.4f} (PureFus={r['pure_fus_srcc']:.4f}) | "
                f"Cos128={r['cos128_srcc']:.4f} (Diag={r['diag_corr']:+.4f}) | "
                f"Prior(Old/Uni)={r['prior_old_srcc']:.4f}/{r['prior_uni_srcc']:.4f} | Step0={r['step0_uni_srcc']:.4f}"
            )
        m_mg4 = np.mean([rmap[d]["mg4_srcc"] for d in ood_800])
        m_pri_old = np.mean([rmap[d]["prior_old_srcc"] for d in ood_800])
        m_pri_uni = np.mean([rmap[d]["prior_uni_srcc"] for d in ood_800])
        m_diag = np.mean([rmap[d]["diag_corr"] for d in ood_800])
        print(
            f"  --> Mean OOD (800): MG4 = {m_mg4:.4f} | Prior(Old) = {m_pri_old:.4f} | Prior(Uni 0.5*S1+0.5*MG4) = {m_pri_uni:.4f} | Diag = {m_diag:+.4f}"
        )

    out_csv = os.path.join(OUT_DIR, "ablation_clean_384d_unshared_metanet.csv")
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"\n✓ Saved CSV to {out_csv} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
