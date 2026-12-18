#!/usr/bin/env python3
"""
Side-by-Side Comparison of UNSHARED (`W_p != W_v`) vs. SHARED (`W_shared + 0.30*res`) 768D -> 128D Projections
in `MOSCalibratedHadamardMetaNet` on Q-Former 768D Inputs (`t_prompt`, `v_qformer`).

Compares 4 Variants across `EvalMI-Train (800)` (Meta-Train), `EvalMI-Val (400 & 800)`, `AGHI-QA (800)`,
`AGIQA-20K (800 & 1320)`, `Q-Eval (500 & 800)`, and `HPDv2 (800 & 7725 pairs)`:
  1. `1_Shared_768_to_128 (Unified_MOS)`
  2. `2_Unshared_768_to_128 (Unified_MOS)`
  3. `3_Shared_768_to_128 (3Loss_Only)`
  4. `4_Unshared_768_to_128 (3Loss_Only)`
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
from eval_hpd_benchmark import HPD_CSV, evaluate_pairs
from ablation_mos_calibrated_cosine_hadamard import (
    mos_weighted_barlow_twins_loss,
    pearson_corr_loss,
    block4x32_mos_aspect_loss,
    evaluate_cosine_mos_diagnostics,
)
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


class ConfigurableHadamardMetaNet(nn.Module):
    """
    128D Hadamard MetaNet on 768D Q-Former inputs (`t_prompt`, `v_qformer`) supporting:
      - `use_shared = True` : Tied `shared_linear (768 -> 128)` + zero-initialized modality residuals `res_p`, `res_v`
      - `use_shared = False`: Separate, independent `prompt_proj (768 -> 128)` and `img_proj (768 -> 128)` (`W_p != W_v`)
    """
    def __init__(self, use_shared=True, dim_in=768, hidden_dim=128, dropout=0.15, temp=0.65):
        super().__init__()
        self.use_shared = use_shared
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

        self.aspect_proj = nn.ModuleList([nn.Linear(50, hidden_dim // 4, bias=False) for _ in range(4)])
        self.cos_scale = nn.Parameter(torch.tensor(0.80))
        self.cos_bias = nn.Parameter(torch.tensor(0.25))

        gate_in_dim = hidden_dim * 3 + 5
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
        block_cos = (hp_unit.view(-1, 4, 32) * hv_unit.view(-1, 4, 32)).sum(dim=-1) * 4.0

        feat = torch.cat([hp_n, hv_n, h_inter, s_cos.unsqueeze(-1), block_cos], dim=-1)
        logits = self.gate_mlp(feat) / self.temp
        w_aspect = F.softmax(logits, dim=-1)
        return w_aspect, logits, hp, hv, s_cos, y_cos


def train_metanet_variant(
    train_data,
    val_data,
    tgt_ae50_tr,
    device,
    use_shared=True,
    loss_mode="unified_mos",
    epochs=60,
    lr=1.5e-3,
):
    set_seed(SEED)
    meta_net = ConfigurableHadamardMetaNet(use_shared=use_shared, dim_in=768, hidden_dim=128, dropout=0.15, temp=0.65).to(device)
    optimizer = torch.optim.AdamW(meta_net.parameters(), lr=lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    rank_loss_fn = PairwiseRankingLoss(margin=0.025)

    N_tr = len(train_data["gt"])
    t_prompt_tr = train_data["t_prompt"].to(device)
    v_qf_tr = train_data["v_qformer"].to(device)
    y_asp_tr = train_data["y_fused_ae50_full"].to(device)
    y_ret_tr = train_data["y_ret_ae50_full"].to(device)
    gt_tr = train_data["gt"].to(device)
    ae50_tr = tgt_ae50_tr.to(device)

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
            y_meta = 0.92 * torch.sum(w_asp * y_asp_tr[idx], dim=-1) + 0.08 * y_cos

            loss_mse = F.mse_loss(y_meta, gt_tr[idx])
            loss_mbt = mos_weighted_barlow_twins_loss(hp, hv, gt_tr[idx], lambda_off=0.02)
            loss_cos_cal = F.mse_loss(y_cos, gt_tr[idx])

            if loss_mode == "3loss_only":
                loss = loss_mse + 0.06 * loss_mbt + 0.12 * loss_cos_cal
            else:
                loss_rank = rank_loss_fn(y_meta, gt_tr[idx])
                loss_kl = F.kl_div(F.log_softmax(logits, dim=-1), oracle_prob_tr[idx], reduction="batchmean")
                entropy = -torch.sum(w_asp * torch.log(torch.clamp(w_asp, min=1e-6)), dim=-1).mean()
                batch_mean_w = w_asp.mean(dim=0)
                loss_bal = F.mse_loss(batch_mean_w, oracle_prob_tr[idx].mean(dim=0))
                loss_blk = block4x32_mos_aspect_loss(meta_net, hp, hv, ae50_tr[idx], gt_tr[idx])
                loss_cos_rank = rank_loss_fn(s_cos, gt_tr[idx])
                loss_cos_corr = pearson_corr_loss(s_cos, gt_tr[idx])
                loss = (
                    loss_mse
                    + 0.50 * loss_rank
                    + 0.35 * loss_kl
                    + 0.10 * loss_bal
                    - 0.02 * entropy
                    + 0.06 * loss_mbt
                    + 0.05 * loss_blk
                    + 0.15 * loss_cos_rank
                    + 0.10 * loss_cos_corr
                    + 0.12 * loss_cos_cal
                )

            loss.backward()
            optimizer.step()

        scheduler.step()
        meta_net.eval()
        with torch.no_grad():
            w_va, _, _, _, _, y_cos_va = meta_net(t_prompt_va, v_qf_va)
            y_meta_va = 0.92 * torch.sum(w_va * y_asp_va, dim=-1) + 0.08 * y_cos_va
            srcc_va, _ = compute_srcc_plcc(y_meta_va.cpu().numpy(), gt_va.cpu().numpy())
            if srcc_va > best_val_srcc:
                best_val_srcc = srcc_va
                best_state = {k: v.cpu().clone() for k, v in meta_net.state_dict().items()}

    meta_net.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    meta_net.eval()
    return meta_net, best_val_srcc


def evaluate_metanet_on_split(meta_net, ds_name, d_dict, post_w, device, df_pairs=None):
    diag = evaluate_cosine_mos_diagnostics(meta_net, d_dict, device)
    gt = d_dict["gt"].numpy()
    pred_zs = d_dict["pred_zs"].numpy()
    zs_srcc, zs_plcc = compute_srcc_plcc(pred_zs, gt)
    s1 = d_dict["S1_pt_gen"].numpy()
    s3 = d_dict["S3_pt_4d"].numpy()
    y_ret_4 = d_dict["y_ret_ae50_full"]
    y_fused_4 = d_dict["y_fused_ae50_full"]

    with torch.no_grad():
        w_dev, _, _, _, s_cos_0, y_cos_0 = meta_net(d_dict["t_prompt"].to(device), d_dict["v_qformer"].to(device))
        w_cpu = w_dev.cpu()
        s_cos_np = s_cos_0.cpu().numpy()
        y_cos_np = np.clip(y_cos_0.cpu().numpy(), 0.0, 1.0)

    y_ret = (w_cpu * y_ret_4).sum(dim=-1).numpy()
    y_fus_pure = (w_cpu * y_fused_4).sum(dim=-1).numpy()
    y_mg4 = 0.92 * y_fus_pure + 0.08 * y_cos_np

    use_s1_s3 = ("Q-Eval" in ds_name) or ("HPDv2" in ds_name)
    y_pr_blend = (0.35 * s1 + 0.15 * s3 + 0.50 * y_fus_pure) if use_s1_s3 else (0.50 * s1 + 0.50 * y_fus_pure)
    y_pr_inloop = (0.35 * s1 + 0.15 * s3 + 0.50 * y_mg4) if use_s1_s3 else (0.50 * s1 + 0.50 * y_mg4)

    beta0 = 0.0 if "EvalMI" in ds_name else (post_w * float(1.0 - np.exp(-15.0 / 2.5)))
    y_st0 = (1.0 - beta0) * pred_zs + beta0 * y_pr_blend

    ret_s, ret_p = compute_srcc_plcc(y_ret, gt)
    mg4_s, mg4_p = compute_srcc_plcc(y_mg4, gt)
    pri_s, pri_p = compute_srcc_plcc(y_pr_inloop, gt)
    s0_s, s0_p = compute_srcc_plcc(y_st0, gt)

    pair_acc_cos = None
    pair_acc_mg4 = None
    if df_pairs is not None:
        keys = list(zip(d_dict["df"]["image_name"].astype(str), d_dict["df"]["prompt"].astype(str)))
        cos_map = {k: float(s_cos_np[i]) for i, k in enumerate(keys)}
        mg4_map = {k: float(y_mg4[i]) for i, k in enumerate(keys)}
        pair_acc_cos = round(evaluate_pairs(df_pairs, cos_map)["pair_acc"], 2)
        pair_acc_mg4 = round(evaluate_pairs(df_pairs, mg4_map)["pair_acc"], 2)

    return {
        "zs_srcc": round(zs_srcc, 4),
        "zs_plcc": round(zs_plcc, 4),
        "cos_vs_mos_srcc": diag["cos_vs_mos_srcc"],
        "cos_vs_mos_plcc": diag["cos_vs_mos_plcc"],
        "delta_hi_minus_lo": diag["delta_hi_minus_lo"],
        "diag_channel_corr": diag["diag_channel_corr"],
        "pure_ret_srcc": round(ret_s, 4),
        "mg4_srcc": round(mg4_s, 4),
        "mg4_plcc": round(mg4_p, 4),
        "prior_srcc": round(pri_s, 4),
        "step0_srcc": round(s0_s, 4),
        "step0_plcc": round(s0_p, 4),
        "hpd_cos_pair_acc": pair_acc_cos,
        "hpd_mg4_pair_acc": pair_acc_mg4,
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
    a20k_800 = subsample_cached_data_dict(a20k_1320, a20k_idx800, batch_size=64)

    rng_qeval = np.random.RandomState(SEED)
    qeval_idx800 = np.sort(rng_qeval.choice(len(qeval_8566["df"]), size=TARGET_N, replace=False))
    qeval_800 = subsample_cached_data_dict(qeval_8566, qeval_idx800, batch_size=64)

    hpd_800, df_pairs_800 = prepare_hpd_800_split(hpd_3539, df_pairs_full, seed=SEED)

    all_splits = {
        "EvalMI-Train (800) [Meta-Train]": (train_data, 0.0, None),
        "EvalMI-Val (400)": (val_400, 0.0, None),
        "EvalMI-Val (800)": (val_800, 0.0, None),
        "AGHI-QA (800)": (aghi_800, 0.25, None),
        "AGIQA-20K (800)": (a20k_800, 0.20, None),
        "AGIQA-20K-Full (1320)": (a20k_1320, 0.20, None),
        "Q-Eval (800)": (qeval_800, 0.25, None),
        "Q-Eval-Sub (500)": (qeval_500, 0.25, None),
        "HPDv2 (800)": (hpd_800, 0.15, df_pairs_800),
    }

    for sp_name, (d_sp, _, _) in all_splits.items():
        attach_full3000_ae50_softmax_clean(d_sp, merged_emb, galleries, device, tau_g=0.03, mask_self=("Meta-Train" in sp_name))

    # Build target AE-50 tensor for train_data
    img_names_tr = train_data["df"]["image_name"].astype(str).str.strip().tolist()
    tgt_ae50_tr = torch.zeros((len(img_names_tr), 4, 50), dtype=torch.float32)
    for row_i, nm in enumerate(img_names_tr):
        if nm in merged_emb:
            tgt_ae50_tr[row_i] = merged_emb[nm].float()

    variants = [
        ("1_Shared_768to128 (Unified_MOS)", True, "unified_mos"),
        ("2_Unshared_768to128 (Unified_MOS)", False, "unified_mos"),
        ("3_Shared_768to128 (3Loss_Only)", True, "3loss_only"),
        ("4_Unshared_768to128 (3Loss_Only)", False, "3loss_only"),
    ]

    rows = []
    for var_name, use_shared, loss_mode in variants:
        meta_net, best_val = train_metanet_variant(
            train_data, val_400, tgt_ae50_tr, device, use_shared=use_shared, loss_mode=loss_mode, epochs=60, lr=1.5e-3
        )
        print(f"\n>>> Variant `{var_name}` | Best Val-400 MG4 SRCC = {best_val:.4f}")
        for sp_name, (d_sp, post_w, df_p) in all_splits.items():
            res = evaluate_metanet_on_split(meta_net, sp_name, d_sp, post_w, device, df_pairs=df_p)
            rows.append({
                "variant": var_name,
                "use_shared": use_shared,
                "loss_mode": loss_mode,
                "dataset": sp_name,
                **res,
            })
            print(
                f"  [{sp_name:31s}] Cos128={res['cos_vs_mos_srcc']:.4f}/{res['cos_vs_mos_plcc']:.4f} "
                f"(DiagCorr={res['diag_channel_corr']:+.4f}, Gap={res['delta_hi_minus_lo']:+.4f}) | "
                f"MG4={res['mg4_srcc']:.4f}/{res['mg4_plcc']:.4f} | Step0={res['step0_srcc']:.4f}/{res['step0_plcc']:.4f}"
            )

    df_out = pd.DataFrame(rows)
    out_csv = os.path.join(OUT_DIR, "ablation_unshared_vs_shared_768_to_128_metanet.csv")
    df_out.to_csv(out_csv, index=False)
    print(f"\n✓ Saved comparison CSV to {out_csv} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
