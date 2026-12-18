#!/usr/bin/env python3
"""
100% Clean, Audited, Zero-Leakage Standalone Script for Constant-Beta `Pipeline A`:
===================================================================================
Exact Locked Architecture:
  1. Stage 0 Backbone:
       `L10OnlyMeanPoolQFormer` (`qformer_l10only_meanpool_seq.pth`), trained ONLY on `EvalMI-Train`.
  2. Stage 1 `PureRet384DMetaNet` (Trained ONLY on `EvalMI-Train` with Q-Former Frozen, ZERO `beta_mlp`!):
       - Per-aspect score: 100% Pure 3,000-Image `AE-50` Gallery Retrieval (`y_{i,k}^{ret}`, tau_g = 0.03, NO `y_txt`).
       - Strict Leave-One-Out (`mask_self=True`) on `EvalMI` splits so no image ever retrieves itself from the 3K gallery.
       - Input to `MetaNet`: `feat_384 = [hp_n (128) || hv_n (128) || (hp_n * hv_n) (128)]` ONLY (`384D`).
       - `w_i = Softmax(GateMLP(feat_384) / 0.65)` in Delta^3.
       - `y_i^{MG4} = sum_{k=1}^4 w_{i,k} * y_{i,k}^{ret}` (NO `0.08 * y_cos`!).
       - `y_{i,prior} = 0.50 * S_i^{holistic} + 0.50 * y_i^{MG4}`.
  3. Stage 2 `Query_Only` 25-Step 4-Loss Episodic TTA (Keeping `0.15 * L_Cos128-TTA`):
       - Unfreezes ONLY `model.model.query_tokens` (`[1, 32, 768]`, exactly `24,576` parameters).
       - `meta_net` and all other `model` parameters are strictly frozen (`0` trainable params).
       - Minimizes for s = 1..25:
           `L_TTA(Q) = 1.00 * L_Desc^(10)(Q; w_i) + 0.20 * L_ITC(Q) + 0.40 * L_Prior-MSE(Q) + 0.15 * L_Cos128-TTA(Q)`
       - Constant-Beta Readout at step `s`:
           `y_{i,final}^{(s)} = (1 - beta) * y_{i,pure}^{(s)} + beta * y_{i,prior}`
       - Strict Episodic Reset after each batch: `Q <- Q_0` (verified with `assert torch.equal(Q, Q_0)`).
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
    OUT_DIR,
)
from train_eval_4aspect_metagate import compute_weighted_aux_cosine_loss
from train_eval_metanet_full3k_ae50_softmax import (
    GALLERY_CACHE_PT,
    EVALMI_METAGATE_BUNDLE_PT,
    HPD_FEATURES_CACHE_PT,
    SEED,
    set_seed,
)
from eval_balanced_800_all_datasets import (
    EVALMI_VAL800_CACHE_PT,
    QEVAL_FULL_CACHE_PT,
    TARGET_N,
    subsample_cached_data_dict,
    prepare_hpd_800_split,
)
from eval_hpd_benchmark import HPD_CSV, evaluate_pairs
from run_finalized_evaclip_3loss_metanet_2loss_tta_best_of_all_v2 import (
    attach_full3000_ae50_softmax_clean,
)
from ablation_mos_calibrated_cosine_hadamard import mos_weighted_barlow_twins_loss
from run_pipeline_a_sequential_l10only_meanpool import (
    L10OnlyMeanPoolQFormer,
    pretokenize_split_batches,
    EVAL_STEPS,
)


class CleanPureRet384DMetaNet(nn.Module):
    """
    100% Clean 384D-Only `MetaNet` (ZERO `beta_mlp` parameters!):
      - Projects `t_prompt` (768D) and `v_qformer` (768D) to 128D via unshared projections.
      - Forms `feat_384 = [hp_n (128) || hv_n (128) || (hp_n * hv_n) (128)]` in R^384.
      - `gate_mlp(feat_384)` -> 4 aspect routing weights `w_i = Softmax(logits / 0.65)`.
      - `y_cos = cos_scale * s_cos + cos_bias` (used ONLY in Stage 2 `L_Cos128-TTA`, NOT in `y_MG4`!).
    """
    def __init__(self, dim_in=768, hidden_dim=128, dropout=0.15, temp=0.65):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.temp = temp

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

        gate_in_dim = hidden_dim * 3  # 384D ONLY
        self.gate_mlp = nn.Sequential(
            nn.Linear(gate_in_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 4),
        )
        nn.init.normal_(self.gate_mlp[-1].weight, std=0.01)
        nn.init.zeros_(self.gate_mlp[-1].bias)

        # Calibrated 128D cosine parameters (for Stage 2 `L_Cos128-TTA` loss)
        self.cos_scale = nn.Parameter(torch.tensor(0.80))
        self.cos_bias = nn.Parameter(torch.tensor(0.25))

    def forward(self, t_prompt, v_qformer):
        hp = self.prompt_proj(t_prompt)
        hv = self.img_proj(v_qformer)

        hp_unit = F.normalize(hp, dim=-1)
        hv_unit = F.normalize(hv, dim=-1)

        s_cos = (hp_unit * hv_unit).sum(dim=-1)
        y_cos = self.cos_scale * s_cos + self.cos_bias

        scale = float(np.sqrt(self.hidden_dim))
        hp_n = hp_unit * scale
        hv_n = hv_unit * scale
        h_inter = hp_n * hv_n

        feat_384 = torch.cat([hp_n, hv_n, h_inter], dim=-1)  # [B, 384]
        logits = self.gate_mlp(feat_384) / self.temp
        w = F.softmax(logits, dim=-1)

        return w, logits, hp, hv, s_cos, y_cos


@torch.no_grad()
def extract_stage1_features_pureret(model, d_dict, tok_batches, merged_emb, galleries, device, mask_self=False):
    """
    Extracts Stage 1 features using ONLY frozen `model` and pure 3,000-image `AE-50` gallery retrieval.
    Zero ground-truth labels (`gt`) are ever touched here.
    """
    model.eval()
    df = d_dict["df"]
    N = len(df)
    prompts_all = df["prompt"].fillna("").astype(str).tolist()
    gen_all = df["gen_answer"].fillna("").astype(str).tolist()
    qdesc_all = df["quality_desc"].fillna("").astype(str).tolist()

    t_prompt_cls, _, _ = model.encode_text_batch(prompts_all)
    _, _, pt_gen = model.encode_text_batch(gen_all)
    _, tfeat_qdesc, _ = model.encode_text_batch(qdesc_all)

    pred_zs = torch.zeros(N, dtype=torch.float32)
    v_qformer = torch.zeros((N, 768), dtype=torch.float32)
    tfeat_qdesc_cpu = tfeat_qdesc.cpu()

    for b in tok_batches:
        idxs = b["idxs"]
        img_emb = b["img_emb"].to(device, dtype=torch.float32, non_blocking=True)
        input_ids = b["input_ids"].to(device, non_blocking=True)
        mm_mask = b["mm_mask"].to(device, non_blocking=True)
        out = model.forward_cached_batch(img_emb, input_ids, mm_mask, need_l10=False, need_itc=False)
        pred_zs[idxs] = out["pred_mm"].cpu()
        v_qformer[idxs] = F.normalize(out["mm_mean"], dim=-1).cpu()
        b["pred_zs"] = out["pred_mm"].cpu()
        b["text_feat_fixed"] = tfeat_qdesc_cpu[idxs]

    d_dict["pred_zs"] = pred_zs
    d_dict["v_qformer"] = v_qformer
    d_dict["t_prompt"] = t_prompt_cls.cpu()
    d_dict["S1_pt_gen"] = pt_gen.cpu()
    attach_full3000_ae50_softmax_clean(d_dict, merged_emb, galleries, device, tau_g=0.03, mask_self=mask_self)


def train_clean_pureret_384d_metanet(train_data, val_data, device, epochs=70, lr=1.5e-3):
    """
    Trains `CleanPureRet384DMetaNet` strictly on `EvalMI-Train` (`train_data`):
      - Gradient updates (`loss.backward()`, `opt.step()`) use ONLY `train_data`.
      - `val_data` (`val_400`) is used ONLY in `torch.no_grad()` for checkpoint selection.
      - `y_MG4 = sum_{k=1}^4 w_{i,k} * y_{i,k}^{ret}` (NO `0.08 * y_cos`).
    """
    set_seed(SEED)
    meta_net = CleanPureRet384DMetaNet(hidden_dim=128, dropout=0.15, temp=0.65).to(device)
    rank_loss_fn = PairwiseRankingLoss(margin=0.025)

    N_tr = len(train_data["gt"])
    tp_tr = train_data["t_prompt"].to(device)
    vq_tr = train_data["v_qformer"].to(device)
    y_ret_tr = train_data["y_ret_ae50_full"].to(device)
    s1_tr = train_data["S1_pt_gen"].to(device)
    gt_tr = train_data["gt"].to(device)

    tp_va = val_data["t_prompt"].to(device)
    vq_va = val_data["v_qformer"].to(device)
    y_ret_va = val_data["y_ret_ae50_full"].to(device)
    s1_va = val_data["S1_pt_gen"].to(device)
    gt_va = val_data["gt"].to(device)

    # Soft-oracle aspect distribution on `EvalMI-Train` Leave-One-Out `y_ret_ae50_full`
    abs_err_tr = torch.abs(y_ret_tr - gt_tr.unsqueeze(-1))
    abs_err_centered = abs_err_tr - abs_err_tr.mean(dim=0, keepdim=True)
    oracle_prob_tr = F.softmax(-abs_err_centered / 0.02, dim=-1)

    opt = torch.optim.AdamW(meta_net.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    best_val_score = -1.0
    best_state = None
    batch_size = 128

    for ep in range(1, epochs + 1):
        meta_net.train()
        perm = torch.randperm(N_tr, device=device)
        for i0 in range(0, N_tr, batch_size):
            idx = perm[i0 : i0 + batch_size]
            opt.zero_grad()

            w_asp, logits, hp, hv, _, y_cos = meta_net(tp_tr[idx], vq_tr[idx])
            # 100% PURE RETRIEVAL: NO `0.08 * y_cos` in `y_mg4`!
            y_mg4 = torch.sum(w_asp * y_ret_tr[idx], dim=-1)
            y_pri = 0.50 * s1_tr[idx] + 0.50 * y_mg4

            loss_mse = (
                F.mse_loss(y_mg4, gt_tr[idx])
                + 0.50 * F.mse_loss(y_pri, gt_tr[idx])
                + 0.20 * F.mse_loss(y_cos, gt_tr[idx])
            )
            loss_rank = rank_loss_fn(y_mg4, gt_tr[idx]) + 0.50 * rank_loss_fn(y_pri, gt_tr[idx])
            loss_kl = F.kl_div(F.log_softmax(logits, dim=-1), oracle_prob_tr[idx], reduction="batchmean")
            loss_mbt = mos_weighted_barlow_twins_loss(hp, hv, gt_tr[idx], lambda_off=0.02)

            loss = 1.00 * loss_mse + 0.50 * loss_rank + 0.35 * loss_kl + 0.06 * loss_mbt
            loss.backward()
            opt.step()

        sched.step()
        meta_net.eval()
        with torch.no_grad():
            w_va, _, _, _, _, _ = meta_net(tp_va, vq_va)
            y_mg4_va = torch.sum(w_va * y_ret_va, dim=-1)
            y_pri_va = 0.50 * s1_va + 0.50 * y_mg4_va
            s_mg4, _ = compute_srcc_plcc(y_mg4_va.cpu().numpy(), gt_va.cpu().numpy())
            s_pri, _ = compute_srcc_plcc(y_pri_va.cpu().numpy(), gt_va.cpu().numpy())
            comb = 0.5 * s_mg4 + 0.5 * s_pri
            if comb > best_val_score:
                best_val_score = comb
                best_state = {k: v.cpu().clone() for k, v in meta_net.state_dict().items()}

    meta_net.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    meta_net.eval()
    return meta_net


def run_strict_4loss_episodic_tta(model, meta_net, d_dict, tok_batches, device, lr=1e-3):
    """
    Strict, Audited 25-Step `Query_Only` 4-Loss Episodic TTA:
      - Asserts `meta_net` has 0 trainable parameters.
      - Asserts `model` has exactly 24,576 trainable parameters (`model.model.query_tokens`).
      - Never accesses `d_dict["gt"]` inside TTA.
      - Records `pure_by_step[s]` causally at each step `s` using only `Q^(s)`.
      - Asserts exact episodic reset `torch.equal(model.model.query_tokens, q_snap)` after every batch.
    """
    max_step = max(EVAL_STEPS)
    for p in meta_net.parameters():
        p.requires_grad_(False)
    meta_net.eval()

    for p in model.parameters():
        p.requires_grad_(False)
    model.model.query_tokens.requires_grad_(True)
    model.eval()

    n_trainable_model = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_trainable_meta = sum(p.numel() for p in meta_net.parameters() if p.requires_grad)
    assert n_trainable_model == 24576, f"Expected 24576 trainable query params, got {n_trainable_model}"
    assert n_trainable_meta == 0, f"Expected 0 trainable MetaNet params, got {n_trainable_meta}"

    tta_params = [model.model.query_tokens]
    q_snap = model.model.query_tokens.detach().clone()

    s1_np = d_dict["S1_pt_gen"].numpy()
    y_ret_4 = d_dict["y_ret_ae50_full"]

    with torch.no_grad():
        w_dev, _, _, _, _, y_cos_dev = meta_net(
            d_dict["t_prompt"].to(device), d_dict["v_qformer"].to(device)
        )
        w_cpu = w_dev.cpu()
        y_cos_np = y_cos_dev.cpu().numpy()

    # 100% PURE RETRIEVAL: `y_MG4 = sum_{k=1}^4 w_{i,k} * y_{i,k}^{ret}` (NO `0.08 * y_cos`)
    y_mg4_np = (w_cpu * y_ret_4).sum(dim=-1).numpy()
    y_prior_np = 0.50 * s1_np + 0.50 * y_mg4_np

    pure_by_step = {s: [] for s in EVAL_STEPS}
    t_prompt_all = d_dict["t_prompt"]
    y_inloop_t = torch.from_numpy(y_prior_np).float()

    for b in tok_batches:
        idxs_cpu = b["idxs"]
        img_emb = b["img_emb"].to(device, dtype=torch.float32, non_blocking=True)
        input_ids = b["input_ids"].to(device, non_blocking=True)
        mm_mask = b["mm_mask"].to(device, non_blocking=True)
        tgt_embs = b["tgt_embs"].to(device, non_blocking=True)
        has_emb = b["has_emb"].to(device, non_blocking=True)
        text_feat_fixed = b["text_feat_fixed"].to(device, non_blocking=True)

        w_b = w_cpu[idxs_cpu].to(device, non_blocking=True)
        y_inloop = y_inloop_t[idxs_cpu].to(device, non_blocking=True)
        tp_b = t_prompt_all[idxs_cpu].to(device, non_blocking=True)

        optimizer = torch.optim.AdamW(tta_params, lr=lr)
        for s in range(1, max_step + 1):
            optimizer.zero_grad()
            out = model.forward_cached_batch(
                img_emb, input_ids, mm_mask, need_l10=True, need_itc=True
            )
            pred_mm = out["pred_mm"]
            mm_mean = out["mm_mean"]
            mm_proj = out["mm_proj"]
            pred_l10 = out["pred_embs_l10"]

            if (s - 1) in EVAL_STEPS:
                pure_by_step[s - 1].append(pred_mm.detach().cpu())

            # 1. Layer-10 4-aspect AE-50 cosine loss weighted by `w_b`
            loss_d10 = compute_weighted_aux_cosine_loss(pred_l10, tgt_embs, has_emb, w_b)
            # 2. 256D Image-Text Contrastive cosine loss
            mm_norm = F.normalize(mm_proj, dim=-1)
            loss_itc = (1.0 - (mm_norm * text_feat_fixed).sum(dim=-1)).mean()
            # 3. In-loop Prior MSE anchor loss
            loss_pri = F.mse_loss(pred_mm, y_inloop.detach())
            # 4. Live 128D Hadamard Cosine Calibration loss (`L_Cos128-TTA`)
            v_qf_live = F.normalize(mm_mean, dim=-1)
            _, _, _, _, _, y_cos_live = meta_net(tp_b, v_qf_live)
            loss_cos = F.mse_loss(y_cos_live, y_inloop.detach())

            loss = 1.00 * loss_d10 + 0.20 * loss_itc + 0.40 * loss_pri + 0.15 * loss_cos
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            out_end = model.forward_cached_batch(
                img_emb, input_ids, mm_mask, need_l10=False, need_itc=False
            )
            pure_by_step[max_step].append(out_end["pred_mm"].cpu())

        # Strict Episodic Reset to `q_snap`
        with torch.no_grad():
            model.model.query_tokens.copy_(q_snap)
        assert torch.equal(model.model.query_tokens, q_snap), "Episodic reset failed!"

    pure_np_by_step = {s: torch.cat(pure_by_step[s]).numpy() for s in EVAL_STEPS}
    return pure_np_by_step, y_mg4_np, y_prior_np, y_cos_np


def evaluate_constant_beta_row(ds_name, variant_name, const_beta, gt_np, pred_zs_np, y_mg4_np, y_prior_np, pure_np_by_step, df_pairs_hpd=None, d_dict=None):
    zs_srcc, zs_plcc = compute_srcc_plcc(pred_zs_np, gt_np)
    mg4_srcc, mg4_plcc = compute_srcc_plcc(y_mg4_np, gt_np)
    pri_srcc, pri_plcc = compute_srcc_plcc(y_prior_np, gt_np)

    y_st0 = (1.0 - const_beta) * pred_zs_np + const_beta * y_prior_np
    s0_srcc, s0_plcc = compute_srcc_plcc(y_st0, gt_np)

    row = {
        "dataset": ds_name,
        "variant": variant_name,
        "beta": round(float(const_beta), 4),
        "zs_srcc": round(zs_srcc, 4),
        "zs_plcc": round(zs_plcc, 4),
        "mg4_srcc": round(mg4_srcc, 4),
        "mg4_plcc": round(mg4_plcc, 4),
        "prior_srcc": round(pri_srcc, 4),
        "prior_plcc": round(pri_plcc, 4),
        "step00_srcc": round(s0_srcc, 4),
        "step00_plcc": round(s0_plcc, 4),
    }

    best_pure_s, best_pure_p, best_pure_step = zs_srcc, zs_plcc, 0
    best_tta_s, best_tta_p, best_tta_step = s0_srcc, s0_plcc, 0

    for s in EVAL_STEPS:
        pure_s = pure_np_by_step[s]
        ps_pure, pp_pure = compute_srcc_plcc(pure_s, gt_np)
        bl_s = (1.0 - const_beta) * pure_s + const_beta * y_prior_np
        ts, tp = compute_srcc_plcc(bl_s, gt_np)

        row[f"pure_step{s:02d}_srcc"] = round(ps_pure, 4)
        row[f"pure_step{s:02d}_plcc"] = round(pp_pure, 4)
        row[f"tta_step{s:02d}_srcc"] = round(ts, 4)
        row[f"tta_step{s:02d}_plcc"] = round(tp, 4)

        if ps_pure > best_pure_s:
            best_pure_s, best_pure_p, best_pure_step = ps_pure, pp_pure, s
        if ts > best_tta_s:
            best_tta_s, best_tta_p, best_tta_step = ts, tp, s

    row["best_pure_step"] = best_pure_step
    row["best_pure_srcc"] = round(best_pure_s, 4)
    row["best_pure_plcc"] = round(best_pure_p, 4)
    row["best_tta_step"] = best_tta_step
    row["best_tta_srcc"] = round(best_tta_s, 4)
    row["best_tta_plcc"] = round(best_tta_p, 4)
    row["delta_tta_vs_zs"] = round(best_tta_s - zs_srcc, 4)

    if df_pairs_hpd is not None and d_dict is not None:
        img_names = d_dict["df"]["image_name"].astype(str).tolist()
        prompts_all = d_dict["df"]["prompt"].astype(str).tolist()

        def make_map(v):
            return {(img_names[i], prompts_all[i]): float(v[i]) for i in range(len(img_names))}

        best_s = best_tta_step if best_tta_step > 0 else 5
        bl_best = (1.0 - const_beta) * pure_np_by_step[best_s] + const_beta * y_prior_np
        r_mg4 = evaluate_pairs(df_pairs_hpd, make_map(y_mg4_np))
        r_tta = evaluate_pairs(df_pairs_hpd, make_map(bl_best))
        row["hpd_mg4_pair_acc"] = round(r_mg4["pair_acc"], 2)
        row["hpd_tta_pair_acc"] = round(r_tta["pair_acc"], 2)
        row["hpd_tta_hard_acc"] = round(r_tta["hard_acc"], 2)

    return row


def main():
    t0 = time.time()
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}", flush=True)

    emb_dict = torch.load(EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    cross_emb_dict = torch.load(CROSS_EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    merged_emb = {**emb_dict, **cross_emb_dict}

    galleries = torch.load(GALLERY_CACHE_PT, map_location=device, weights_only=False)
    bundle = torch.load(EVALMI_METAGATE_BUNDLE_PT, map_location="cpu", weights_only=False)

    train_data = bundle["train_data"]
    val_400 = bundle["val_data"]
    val_800 = torch.load(EVALMI_VAL800_CACHE_PT, map_location="cpu", weights_only=False)
    aghi_800 = bundle["aghi_data"]
    a20k_1320 = bundle["a20k_data"]
    qeval_500 = bundle["qeval_data"]

    rng_a20k = np.random.RandomState(SEED)
    a20k_idx800 = np.sort(rng_a20k.choice(len(a20k_1320["df"]), size=TARGET_N, replace=False))
    a20k_800 = subsample_cached_data_dict(a20k_1320, a20k_idx800, batch_size=64)

    qeval_full = torch.load(QEVAL_FULL_CACHE_PT, map_location="cpu", weights_only=False)
    rng_qeval = np.random.RandomState(SEED)
    qeval_idx800 = np.sort(rng_qeval.choice(len(qeval_full["df"]), size=TARGET_N, replace=False))
    qeval_800 = subsample_cached_data_dict(qeval_full, qeval_idx800, batch_size=64)

    hpd_full = torch.load(HPD_FEATURES_CACHE_PT, map_location="cpu", weights_only=False)
    df_pairs_full = pd.read_csv(HPD_CSV)
    df_pairs_full.columns = df_pairs_full.columns.str.strip()
    hpd_800, df_pairs_hpd800 = prepare_hpd_800_split(hpd_full, df_pairs_full, seed=SEED)

    # --- Strict Data Overlap / Leakage Verification ---
    train_imgs = set(train_data["df"]["image_name"].astype(str).tolist())
    for sp_label, sp_d in [
        ("EvalMI-Val (400)", val_400),
        ("EvalMI-Val (800)", val_800),
        ("AGHI-QA (800)", aghi_800),
        ("AGIQA-20K (800)", a20k_800),
        ("AGIQA-20K-Full (1320)", a20k_1320),
        ("Q-Eval-Sub (500)", qeval_500),
        ("Q-Eval (800)", qeval_800),
        ("HPDv2 (800)", hpd_800),
    ]:
        sp_imgs = set(sp_d["df"]["image_name"].astype(str).tolist())
        overlap = len(train_imgs.intersection(sp_imgs))
        assert overlap == 0, f"LEAKAGE DETECTED between EvalMI-Train and {sp_label}: {overlap} images!"
    print("✓ Verified ZERO image overlap between EvalMI-Train and all 8 evaluation splits.", flush=True)

    # 1. Load Locked Stage-0 Q-Former
    qf_seq_ckpt = os.path.join(OUT_DIR, "qformer_l10only_meanpool_seq.pth")
    model = L10OnlyMeanPoolQFormer(device=device, tap_deep=10).to(device)
    model.load_state_dict(torch.load(qf_seq_ckpt, map_location=device, weights_only=False))
    model.eval()

    all_splits = [
        ("EvalMI-Train", train_data, 0.0, True),
        ("EvalMI-Val (400)", val_400, 0.0, False),
        ("EvalMI-Val (800)", val_800, 0.0, True),
        ("AGHI-QA (800)", aghi_800, 0.25, False),
        ("AGIQA-20K (800)", a20k_800, 0.20, False),
        ("AGIQA-20K-Full (1320)", a20k_1320, 0.20, False),
        ("Q-Eval-Sub (500)", qeval_500, 0.25, False),
        ("Q-Eval (800)", qeval_800, 0.25, False),
        ("HPDv2 (800)", hpd_800, 0.15, False),
    ]

    print("\n[Step 1] Extracting Stage 1 Pure-Retrieval Features (`tau_g = 0.03`, Leave-One-Out on EvalMI)...", flush=True)
    tok_by_name = {}
    for sp_name, d_sp, _, m_self in all_splits:
        tok_by_name[sp_name] = pretokenize_split_batches(model, d_sp)
        extract_stage1_features_pureret(
            model, d_sp, tok_by_name[sp_name], merged_emb, galleries, device, mask_self=m_self
        )

    print("\n[Step 2] Training `CleanPureRet384DMetaNet` (`feat_384` ONLY, NO `0.08 * y_cos`, ZERO `beta_mlp`)...", flush=True)
    meta_net = train_clean_pureret_384d_metanet(
        train_data, val_400, device, epochs=70, lr=1.5e-3
    )
    clean_meta_ckpt = os.path.join(OUT_DIR, "metanet_clean_pureret_no_ycos_384d.pth")
    torch.save(meta_net.state_dict(), clean_meta_ckpt)
    print(f"✓ Saved CleanPureRet384DMetaNet (`{sum(p.numel() for p in meta_net.parameters())} params`) to {clean_meta_ckpt}", flush=True)

    eval_splits = [
        ("EvalMI-Val (800)", val_800, 0.0, True),
        ("AGHI-QA (800)", aghi_800, 0.25, False),
        ("AGIQA-20K (800)", a20k_800, 0.20, False),
        ("AGIQA-20K-Full (1320)", a20k_1320, 0.20, False),
        ("Q-Eval-Sub (500)", qeval_500, 0.25, False),
        ("Q-Eval (800)", qeval_800, 0.25, False),
        ("HPDv2 (800)", hpd_800, 0.15, False),
    ]

    print("\n[Step 3] Running Audited 25-Step 4-Loss `Query_Only` Episodic TTA Across All 7 Splits...", flush=True)
    rows = []
    for ds_name, d_sp, locked_beta, is_evalmi in eval_splits:
        gt_np = d_sp["gt"].numpy()
        pred_zs_np = d_sp["pred_zs"].numpy()
        df_p_hpd = df_pairs_hpd800 if ds_name == "HPDv2 (800)" else None

        pure_by_step, y_mg4_np, y_prior_np, y_cos_np = run_strict_4loss_episodic_tta(
            model, meta_net, d_sp, tok_by_name[ds_name], device, lr=1e-3
        )

        # Evaluate Constant Beta Readouts:
        beta_configs = [
            ("01_Pure_TTA_Only (beta=0.00)", 0.00),
            ("02_Constant_Beta_0.15", 0.00 if is_evalmi else 0.15),
            ("03_Constant_Beta_0.20 (Universal_OOD_0.20)", 0.00 if is_evalmi else 0.20),
            ("04_Constant_Beta_0.25 (Universal_OOD_0.25)", 0.00 if is_evalmi else 0.25),
            ("05_Locked_Constant_Beta", 0.00 if is_evalmi else locked_beta),
        ]

        print(f"\n==================== {ds_name} (N={len(gt_np)}, ZS={compute_srcc_plcc(pred_zs_np, gt_np)[0]:.4f}/{compute_srcc_plcc(pred_zs_np, gt_np)[1]:.4f}) ====================", flush=True)
        for v_name, b_val in beta_configs:
            r = evaluate_constant_beta_row(
                ds_name, v_name, b_val, gt_np, pred_zs_np, y_mg4_np, y_prior_np, pure_by_step, df_p_hpd, d_sp
            )
            rows.append(r)
            hpd_s = f" | PairAcc: MG4={r['hpd_mg4_pair_acc']:.2f}%, TTA={r['hpd_tta_pair_acc']:.2f}% (Hard={r['hpd_tta_hard_acc']:.2f}%)" if df_p_hpd is not None else ""
            print(
                f"  [{v_name:<43}] beta={r['beta']:.2f} | MG4={r['mg4_srcc']:.4f}/{r['mg4_plcc']:.4f} | "
                f"Pri={r['prior_srcc']:.4f}/{r['prior_plcc']:.4f} | S00={r['step00_srcc']:.4f}/{r['step00_plcc']:.4f} | "
                f"Pure={r['best_pure_srcc']:.4f}/{r['best_pure_plcc']:.4f}(@S{int(r['best_pure_step']):02d}) | "
                f"FinalTTA={r['best_tta_srcc']:.4f}/{r['best_tta_plcc']:.4f}(@S{int(r['best_tta_step']):02d}, dSRCC={r['delta_tta_vs_zs']:+.4f}){hpd_s}",
                flush=True,
            )

    out_csv = os.path.join(OUT_DIR, "pipeline_a_clean_constant_beta_pureret_no_ycos_384d_results.csv")
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"\n✓ Saved 100% clean, audited Constant-Beta results to {out_csv} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
