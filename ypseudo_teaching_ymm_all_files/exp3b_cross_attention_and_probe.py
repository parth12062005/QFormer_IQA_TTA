#!/home/ovais/miniconda/envs/qwen_vl/bin/python
"""
Experiment 3B — Direct Measurement of Q-Former Cross-Attention Re-Steering, Self-Attention Prompt Coupling,
Query Diversity, and 5-Fold Cross-Validated Ground-Truth Information Probe (`Step 0 -> Step 20`).

Hooks all 6 Q-Former Cross-Attention layers (`L0, L2, L4, L6, L8, L10`, shape `[B, 12, 32, 257]`)
and all 12 Self-Attention layers (`L0..L11`, shape `[B, 12, 32+L_p, 32+L_p]`) at Step 0 (`Q^(0)`) vs
Step 20 (`Q^(20)`) under BOTH `Only_L_Prior_MSE` and `Full_4Loss` across:
  - `AGHI-QA (800)`
  - `AGIQA-20K (1320)`
  - `Q-Eval (800)`
  - `Q-Eval-Sub (500)`

Also runs strict 5-Fold Cross-Validated Ridge Probes (both Stratified KFold and Episodic-Batch-Disjoint GroupKFold
with inner-CV alpha selection) on `h_mean(Q^(0))` vs `h_mean(Q^(20))` predicting true Ground-Truth MOS `y_GT`!
"""

import os
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, GroupKFold
from sklearn.preprocessing import StandardScaler

from common_agent3 import (
    AGENT3_DIR,
    SEED,
    set_seed,
    compute_srcc_plcc,
    compute_weighted_aux_cosine_loss,
    load_locked_models_and_splits,
)


def compute_query_diversity_metrics(q_tensor):
    """
    `q_tensor`: `[B, 32, 768]` float tensor on GPU/CPU.
    Returns per-sample arrays (`[B]`):
      - `offdiag_cos`: mean off-diagonal pairwise cosine similarity among the 32 queries
      - `eff_rank`: effective rank `exp(entropy of normalized singular values)` of `[32, 768]`
    """
    B, K, D = q_tensor.shape
    q_norm = F.normalize(q_tensor.float(), dim=-1)
    sim = torch.bmm(q_norm, q_norm.transpose(1, 2))  # [B, 32, 32]
    eye = torch.eye(K, device=q_tensor.device).unsqueeze(0)
    offdiag_cos = ((sim * (1.0 - eye)).sum(dim=(1, 2)) / (K * (K - 1))).cpu().numpy()

    # Center across the 32 queries per sample to measure true token diversity subspace rank (max 31)
    # Also compute uncentered effective rank (max 32)
    svals_raw = torch.linalg.svdvals(q_tensor.float())  # [B, 32]
    p_raw = svals_raw / (svals_raw.sum(dim=-1, keepdim=True) + 1e-12)
    erank_raw = torch.exp(-(p_raw * torch.log(p_raw + 1e-12)).sum(dim=-1)).cpu().numpy()

    q_centered = q_tensor.float() - q_tensor.float().mean(dim=1, keepdim=True)
    svals_c = torch.linalg.svdvals(q_centered)
    p_c = svals_c / (svals_c.sum(dim=-1, keepdim=True) + 1e-12)
    erank_centered = torch.exp(-(p_c * torch.log(p_c + 1e-12)).sum(dim=-1)).cpu().numpy()
    return offdiag_cos, erank_raw, erank_centered


@torch.no_grad()
def forward_with_attention_probes(model, img_emb, input_ids, mm_mask):
    """
    Runs Q-Former with `output_attentions=True` and hooks all 6 cross-attention `self` modules
    and 12 self-attention `self` modules to extract exact attention maps and context vectors.
    """
    xattn_probs = {}
    xattn_ctx = {}
    sattn_probs = {}
    handles = []

    for l_idx, layer_mod in enumerate(model.model.Qformer.bert.encoder.layer):
        def make_sattn_hook(lid):
            def _h(mod, inp, out):
                sattn_probs[lid] = out[1].detach().float()
            return _h
        handles.append(layer_mod.attention.self.register_forward_hook(make_sattn_hook(l_idx)))

        if getattr(layer_mod, "has_cross_attention", False):
            def make_xattn_hook(lid):
                def _h(mod, inp, out):
                    xattn_ctx[lid] = out[0].detach().float()    # [B, 32, 768]
                    xattn_probs[lid] = out[1].detach().float()  # [B, 12, 32, 257]
                return _h
            handles.append(layer_mod.crossattention.self.register_forward_hook(make_xattn_hook(l_idx)))

    try:
        B = img_emb.size(0)
        img_atts = torch.ones(img_emb.size()[:-1], dtype=torch.long, device=model.device)
        query_tokens = model.model.query_tokens.expand(B, -1, -1)
        mm_out = model.model.Qformer.bert(
            input_ids,
            query_embeds=query_tokens,
            attention_mask=mm_mask,
            encoder_hidden_states=img_emb,
            encoder_attention_mask=img_atts,
            output_attentions=True,
            return_dict=True,
        )
        q12 = mm_out.last_hidden_state[:, :32, :].float().detach()
        q10 = model._inter_deep[:, :32, :].float().detach()
        mm_mean = q12.mean(dim=1)
        h_ln = model.mean_ln(mm_mean)
        pred_mm = model.regressor_mm(h_ln)
    finally:
        for h in handles:
            h.remove()

    return {
        "pred_mm": pred_mm,
        "mm_mean": mm_mean,
        "h_ln": h_ln,
        "q10": q10,
        "q12": q12,
        "q0_input": query_tokens.detach().float(),
        "xattn_probs": xattn_probs,  # dict: lid in [0,2,4,6,8,10] -> [B, 12, 32, 257]
        "xattn_ctx": xattn_ctx,      # dict: lid in [0,2,4,6,8,10] -> [B, 32, 768]
        "sattn_probs": sattn_probs,  # dict: lid in 0..11 -> [B, 12, 32+Lp, 32+Lp]
    }


def summarize_xattn_pair(probe0, probe20, mm_mask):
    """
    Computes per-layer and aggregated cross-attention + self-attention shift statistics
    on a batch `[B, ...]` between Step 0 (`probe0`) and Step 20 (`probe20`).
    """
    xlayers = sorted(probe0["xattn_probs"].keys())  # [0, 2, 4, 6, 8, 10]
    per_layer_stats = {}

    for lid in xlayers:
        a0 = probe0["xattn_probs"][lid]   # [B, 12, 32, 257]
        a20 = probe20["xattn_probs"][lid] # [B, 12, 32, 257]

        # 1. [CLS] (index 0) vs Spatial Patches (indices 1..256)
        cls0 = a0[..., 0].mean(dim=(1, 2))     # [B]
        cls20 = a20[..., 0].mean(dim=(1, 2))   # [B]
        spat0 = a0[..., 1:].sum(dim=-1).mean(dim=(1, 2))
        spat20 = a20[..., 1:].sum(dim=-1).mean(dim=(1, 2))

        # 2. Conditional spatial patch distribution p_tilde over 1..256
        sp_p0 = a0[..., 1:] / (a0[..., 1:].sum(dim=-1, keepdim=True) + 1e-12)
        sp_p20 = a20[..., 1:] / (a20[..., 1:].sum(dim=-1, keepdim=True) + 1e-12)

        ent0 = -(sp_p0 * torch.log(sp_p0 + 1e-12)).sum(dim=-1).mean(dim=(1, 2))     # [B]
        ent20 = -(sp_p20 * torch.log(sp_p20 + 1e-12)).sum(dim=-1).mean(dim=(1, 2))  # [B]

        # Top-16 out of 256 spatial patches (top 6.25% of spatial area) concentration
        top16_0 = torch.topk(sp_p0, k=16, dim=-1).values.sum(dim=-1).mean(dim=(1, 2))
        top16_20 = torch.topk(sp_p20, k=16, dim=-1).values.sum(dim=-1).mean(dim=(1, 2))

        # 3. Direct Cross-Attention Map Shift (Step 0 -> Step 20)
        # Total variation distance 0.5 * L1 in [0, 1]
        tv_all = 0.5 * (a20 - a0).abs().sum(dim=-1).mean(dim=(1, 2))        # [B]
        tv_max_hq = 0.5 * (a20 - a0).abs().sum(dim=-1).amax(dim=(1, 2))     # [B] max head-query shift!
        tv_spatial = 0.5 * (sp_p20 - sp_p0).abs().sum(dim=-1).mean(dim=(1, 2))

        # Jensen-Shannon divergence (nats) on full 257 distribution
        m_all = 0.5 * (a0 + a20)
        kl0 = (a0 * (torch.log(a0 + 1e-12) - torch.log(m_all + 1e-12))).sum(dim=-1)
        kl20 = (a20 * (torch.log(a20 + 1e-12) - torch.log(m_all + 1e-12))).sum(dim=-1)
        jsd_all = 0.5 * (kl0 + kl20).mean(dim=(1, 2))

        # Cosine distance of attended visual context vectors `c_{i,q}` [B, 32, 768]
        c0 = F.normalize(probe0["xattn_ctx"][lid], dim=-1)
        c20 = F.normalize(probe20["xattn_ctx"][lid], dim=-1)
        ctx_cos_shift = (1.0 - (c0 * c20).sum(dim=-1)).mean(dim=-1)  # [B]

        # Spatial center-of-mass shift across 32 queries (16x16 grid coordinates in [0, 1])
        grid_idx = torch.arange(256, device=a0.device, dtype=torch.float32)
        gy = (grid_idx // 16) / 15.0
        gx = (grid_idx % 16) / 15.0
        cy0 = (sp_p0 * gy).sum(dim=-1)   # [B, 12, 32]
        cx0 = (sp_p0 * gx).sum(dim=-1)
        cy20 = (sp_p20 * gy).sum(dim=-1)
        cx20 = (sp_p20 * gx).sum(dim=-1)
        com_shift = torch.sqrt((cy20 - cy0) ** 2 + (cx20 - cx0) ** 2 + 1e-12).mean(dim=(1, 2))

        per_layer_stats[lid] = {
            "cls_mass_0": cls0.cpu().numpy(),
            "cls_mass_20": cls20.cpu().numpy(),
            "spatial_mass_0": spat0.cpu().numpy(),
            "spatial_mass_20": spat20.cpu().numpy(),
            "spatial_entropy_0": ent0.cpu().numpy(),
            "spatial_entropy_20": ent20.cpu().numpy(),
            "top16_conc_0": top16_0.cpu().numpy(),
            "top16_conc_20": top16_20.cpu().numpy(),
            "tv_all": tv_all.cpu().numpy(),
            "tv_max_hq": tv_max_hq.cpu().numpy(),
            "tv_spatial": tv_spatial.cpu().numpy(),
            "jsd_all": jsd_all.cpu().numpy(),
            "ctx_cos_shift": ctx_cos_shift.cpu().numpy(),
            "com_shift": com_shift.cpu().numpy(),
        }

    # Self-attention Query-to-Prompt mass across the 12 BERT layers
    q2p_0_list, q2p_20_list, q2p_tv_list = [], [], []
    for lid in sorted(probe0["sattn_probs"].keys()):
        s0 = probe0["sattn_probs"][lid][:, :, :32, :]    # [B, 12, 32, 32+Lp]
        s20 = probe20["sattn_probs"][lid][:, :, :32, :]
        # Prompt columns are 32..end (already zeroed on padding by attention_mask before softmax)
        q2p_0_list.append(s0[..., 32:].sum(dim=-1).mean(dim=(1, 2)).cpu().numpy())
        q2p_20_list.append(s20[..., 32:].sum(dim=-1).mean(dim=(1, 2)).cpu().numpy())
        q2p_tv_list.append((0.5 * (s20 - s0).abs().sum(dim=-1).mean(dim=(1, 2))).cpu().numpy())

    sattn_summary = {
        "q2p_mass_0": np.mean(np.stack(q2p_0_list, axis=0), axis=0),
        "q2p_mass_20": np.mean(np.stack(q2p_20_list, axis=0), axis=0),
        "sattn_tv": np.mean(np.stack(q2p_tv_list, axis=0), axis=0),
    }
    return per_layer_stats, sattn_summary


def evaluate_cv_ridge_probe(X, y, batch_ids, seed=42):
    """
    Evaluates linear decodability of true Ground-Truth MOS `y` from representation `X` (`[N, D]`)
    under BOTH:
      1. 5-Fold Shuffled KFold CV (`random_state=seed`)
      2. 5-Fold Episodic-Batch-Disjoint GroupKFold CV (`groups=batch_ids`, zero shared batch offset!)
    Uses inner `RidgeCV` on training folds only (`alphas=[0.1, 1, 10, 50, 100, 300, 1000, 3000]`).
    """
    alphas = np.array([0.1, 1.0, 10.0, 50.0, 100.0, 300.0, 1000.0, 3000.0])
    out = {}

    # 1. Standard 5-Fold KFold
    kf = KFold(n_splits=5, shuffle=True, random_state=seed)
    preds_kf = np.zeros_like(y, dtype=np.float64)
    for tr_idx, te_idx in kf.split(X):
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X[tr_idx])
        X_te = scaler.transform(X[te_idx])
        reg = RidgeCV(alphas=alphas, scoring="neg_mean_squared_error")
        reg.fit(X_tr, y[tr_idx])
        preds_kf[te_idx] = reg.predict(X_te)

    ss_res_kf = np.sum((y - preds_kf) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    out["kfold_r2"] = float(1.0 - ss_res_kf / ss_tot)
    out["kfold_srcc"], out["kfold_plcc"] = compute_srcc_plcc(preds_kf, y)
    out["kfold_preds"] = preds_kf

    # 2. Episodic-Batch-Disjoint GroupKFold
    n_groups = len(np.unique(batch_ids))
    n_splits_g = min(5, n_groups)
    gkf = GroupKFold(n_splits=n_splits_g)
    preds_gkf = np.zeros_like(y, dtype=np.float64)
    for tr_idx, te_idx in gkf.split(X, y, groups=batch_ids):
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X[tr_idx])
        X_te = scaler.transform(X[te_idx])
        reg = RidgeCV(alphas=alphas, scoring="neg_mean_squared_error")
        reg.fit(X_tr, y[tr_idx])
        preds_gkf[te_idx] = reg.predict(X_te)

    ss_res_gkf = np.sum((y - preds_gkf) ** 2)
    out["group_r2"] = float(1.0 - ss_res_gkf / ss_tot)
    out["group_srcc"], out["group_plcc"] = compute_srcc_plcc(preds_gkf, y)
    out["group_preds"] = preds_gkf
    return out


def run_step20_internal_probe_for_split(model, meta_net, sp_name, sp_info, loss_mode, device, target_step=20, lr=1e-3):
    for p in meta_net.parameters():
        p.requires_grad_(False)
    meta_net.eval()

    for p in model.parameters():
        p.requires_grad_(False)
    model.model.query_tokens.requires_grad_(True)
    model.eval()

    q_snap = model.model.query_tokens.detach().clone()
    tta_params = [model.model.query_tokens]

    N = sp_info["N"]
    tok_batches = sp_info["tok_batches"]
    w_cpu = sp_info["w_cpu"]
    t_prompt_all = sp_info["d_dict"]["t_prompt"]
    y_inloop_t = torch.from_numpy(sp_info["y_prior_np"]).float()

    h0_all = np.zeros((N, 768), dtype=np.float32)
    h20_all = np.zeros((N, 768), dtype=np.float32)
    hln0_all = np.zeros((N, 768), dtype=np.float32)
    hln20_all = np.zeros((N, 768), dtype=np.float32)
    pred0_all = np.zeros(N, dtype=np.float32)
    pred20_all = np.zeros(N, dtype=np.float32)
    batch_id_all = np.zeros(N, dtype=np.int64)

    xlayers = [0, 2, 4, 6, 8, 10]
    layer_accum = {lid: {k: np.zeros(N, dtype=np.float32) for k in [
        "cls_mass_0", "cls_mass_20", "spatial_mass_0", "spatial_mass_20",
        "spatial_entropy_0", "spatial_entropy_20", "top16_conc_0", "top16_conc_20",
        "tv_all", "tv_max_hq", "tv_spatial", "jsd_all", "ctx_cos_shift", "com_shift"
    ]} for lid in xlayers}

    sattn_accum = {k: np.zeros(N, dtype=np.float32) for k in ["q2p_mass_0", "q2p_mass_20", "sattn_tv"]}
    qdiv_accum = {k: np.zeros(N, dtype=np.float32) for k in [
        "q0_in_cos_0", "q0_in_cos_20", "q0_in_erank_0", "q0_in_erank_20", "q0_in_erank_c_0", "q0_in_erank_c_20",
        "q10_cos_0", "q10_cos_20", "q10_erank_0", "q10_erank_20", "q10_erank_c_0", "q10_erank_c_20",
        "q12_cos_0", "q12_cos_20", "q12_erank_0", "q12_erank_20", "q12_erank_c_0", "q12_erank_c_20",
    ]}

    need_extra = (loss_mode == "Full_4Loss")

    for b_idx, b in enumerate(tok_batches):
        idxs_cpu = b["idxs"]
        idxs_np = idxs_cpu.numpy()
        batch_id_all[idxs_np] = b_idx

        img_emb = b["img_emb"].to(device, dtype=torch.float32, non_blocking=True)
        input_ids = b["input_ids"].to(device, non_blocking=True)
        mm_mask = b["mm_mask"].to(device, non_blocking=True)
        tgt_embs = b["tgt_embs"].to(device, non_blocking=True)
        has_emb = b["has_emb"].to(device, non_blocking=True)
        text_feat_fixed = b["text_feat_fixed"].to(device, non_blocking=True)

        w_b = w_cpu[idxs_cpu].to(device, non_blocking=True)
        y_inloop = y_inloop_t[idxs_cpu].to(device, non_blocking=True)
        tp_b = t_prompt_all[idxs_cpu].to(device, non_blocking=True)

        # 1. Step-0 Full Internal Probe
        probe0 = forward_with_attention_probes(model, img_emb, input_ids, mm_mask)

        # 2. Run 20 TTA Optimization Steps
        optimizer = torch.optim.AdamW(tta_params, lr=lr)
        for s in range(1, target_step + 1):
            optimizer.zero_grad()
            out = model.forward_cached_batch(
                img_emb, input_ids, mm_mask, need_l10=need_extra, need_itc=need_extra
            )
            loss_pri = F.mse_loss(out["pred_mm"], y_inloop)
            if loss_mode == "Only_L_Prior_MSE":
                loss = 0.40 * loss_pri
            else:
                loss_d10 = compute_weighted_aux_cosine_loss(out["pred_embs_l10"], tgt_embs, has_emb, w_b)
                mm_norm = F.normalize(out["mm_proj"], dim=-1)
                loss_itc = (1.0 - (mm_norm * text_feat_fixed).sum(dim=-1)).mean()
                v_qf_live = F.normalize(out["mm_mean"], dim=-1)
                _, _, _, _, _, y_cos_live = meta_net(tp_b, v_qf_live)
                loss_cos = F.mse_loss(y_cos_live, y_inloop)
                loss = 1.00 * loss_d10 + 0.20 * loss_itc + 0.40 * loss_pri + 0.15 * loss_cos
            loss.backward()
            optimizer.step()

        # 3. Step-20 Full Internal Probe
        probe20 = forward_with_attention_probes(model, img_emb, input_ids, mm_mask)

        h0_all[idxs_np] = probe0["mm_mean"].cpu().numpy()
        h20_all[idxs_np] = probe20["mm_mean"].cpu().numpy()
        hln0_all[idxs_np] = probe0["h_ln"].cpu().numpy()
        hln20_all[idxs_np] = probe20["h_ln"].cpu().numpy()
        pred0_all[idxs_np] = probe0["pred_mm"].cpu().numpy()
        pred20_all[idxs_np] = probe20["pred_mm"].cpu().numpy()

        per_layer_stats, sattn_stats = summarize_xattn_pair(probe0, probe20, mm_mask)
        for lid in xlayers:
            for k, arr in per_layer_stats[lid].items():
                layer_accum[lid][k][idxs_np] = arr
        for k, arr in sattn_stats.items():
            sattn_accum[k][idxs_np] = arr

        # Query diversity at Layer 0 input, Layer 10, and Layer 12
        for tag, t0, t20 in [
            ("q0_in", probe0["q0_input"], probe20["q0_input"]),
            ("q10", probe0["q10"], probe20["q10"]),
            ("q12", probe0["q12"], probe20["q12"]),
        ]:
            c0, er0, erc0 = compute_query_diversity_metrics(t0)
            c20, er20, erc20 = compute_query_diversity_metrics(t20)
            qdiv_accum[f"{tag}_cos_0"][idxs_np] = c0
            qdiv_accum[f"{tag}_cos_20"][idxs_np] = c20
            qdiv_accum[f"{tag}_erank_0"][idxs_np] = er0
            qdiv_accum[f"{tag}_erank_20"][idxs_np] = er20
            qdiv_accum[f"{tag}_erank_c_0"][idxs_np] = erc0
            qdiv_accum[f"{tag}_erank_c_20"][idxs_np] = erc20

        # Episodic reset
        with torch.no_grad():
            model.model.query_tokens.copy_(q_snap)
        assert torch.equal(model.model.query_tokens, q_snap), "Episodic reset failed!"

    return {
        "h0": h0_all,
        "h20": h20_all,
        "hln0": hln0_all,
        "hln20": hln20_all,
        "pred0": pred0_all,
        "pred20": pred20_all,
        "batch_ids": batch_id_all,
        "layer_accum": layer_accum,
        "sattn_accum": sattn_accum,
        "qdiv_accum": qdiv_accum,
    }


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Exp 3B] Using device: {device}", flush=True)

    model, meta_net, splits = load_locked_models_and_splits(device, include_val800=False, include_qeval500=True)
    loss_modes = ["Only_L_Prior_MSE", "Full_4Loss"]

    per_layer_rows = []
    shift_summary_rows = []
    probe_rows = []

    for sp_name, sp_info in splits.items():
        gt_np = sp_info["gt_np"]
        zs_srcc, zs_plcc = compute_srcc_plcc(sp_info["zs_np"], gt_np)
        pri_srcc, _ = compute_srcc_plcc(sp_info["y_prior_np"], gt_np)

        # Baseline Step-0 linear probe (computed once per dataset)
        probe_h0_raw = None
        probe_hln0 = None

        for loss_mode in loss_modes:
            res = run_step20_internal_probe_for_split(
                model, meta_net, sp_name, sp_info, loss_mode, device, target_step=20, lr=1e-3
            )
            p20_srcc, p20_plcc = compute_srcc_plcc(res["pred20"], gt_np)

            xlayers = [0, 2, 4, 6, 8, 10]
            for lid in xlayers:
                la = res["layer_accum"][lid]
                per_layer_rows.append({
                    "Dataset": sp_name,
                    "Loss_Mode": loss_mode,
                    "BERT_Layer": lid,
                    "CLS_Mass_Step0": float(np.mean(la["cls_mass_0"])),
                    "CLS_Mass_Step20": float(np.mean(la["cls_mass_20"])),
                    "Delta_CLS_Mass": float(np.mean(la["cls_mass_20"] - la["cls_mass_0"])),
                    "Spatial_Mass_Step0": float(np.mean(la["spatial_mass_0"])),
                    "Spatial_Mass_Step20": float(np.mean(la["spatial_mass_20"])),
                    "Delta_Spatial_Mass": float(np.mean(la["spatial_mass_20"] - la["spatial_mass_0"])),
                    "Spatial_Entropy_Step0": float(np.mean(la["spatial_entropy_0"])),
                    "Spatial_Entropy_Step20": float(np.mean(la["spatial_entropy_20"])),
                    "Delta_Spatial_Entropy": float(np.mean(la["spatial_entropy_20"] - la["spatial_entropy_0"])),
                    "Top16_Patch_Conc_Step0": float(np.mean(la["top16_conc_0"])),
                    "Top16_Patch_Conc_Step20": float(np.mean(la["top16_conc_20"])),
                    "Delta_Top16_Patch_Conc": float(np.mean(la["top16_conc_20"] - la["top16_conc_0"])),
                    "XAttn_TV_Mean": float(np.mean(la["tv_all"])),
                    "XAttn_TV_MaxHeadQuery": float(np.mean(la["tv_max_hq"])),
                    "Spatial_Cond_TV_Mean": float(np.mean(la["tv_spatial"])),
                    "XAttn_JSD_Nats": float(np.mean(la["jsd_all"])),
                    "Attended_Context_CosShift": float(np.mean(la["ctx_cos_shift"])),
                    "Spatial_CoM_GridShift": float(np.mean(la["com_shift"])),
                })

            # Aggregate across the 6 cross-attention layers + query diversity + self-attention
            sub_l = [r for r in per_layer_rows if r["Dataset"] == sp_name and r["Loss_Mode"] == loss_mode]
            qd = res["qdiv_accum"]
            sa = res["sattn_accum"]

            shift_summary_rows.append({
                "Dataset": sp_name,
                "Loss_Mode": loss_mode,
                "ZS_yMM_SRCC": zs_srcc,
                "Teacher_yPrior_SRCC": pri_srcc,
                "Pure_yMM_Step20_SRCC": p20_srcc,
                "Delta_Pure20_vs_ZS": p20_srcc - zs_srcc,
                "Mean_CLS_Mass_Step0": float(np.mean([r["CLS_Mass_Step0"] for r in sub_l])),
                "Mean_CLS_Mass_Step20": float(np.mean([r["CLS_Mass_Step20"] for r in sub_l])),
                "Mean_Delta_CLS_Mass": float(np.mean([r["Delta_CLS_Mass"] for r in sub_l])),
                "Mean_Spatial_Mass_Step0": float(np.mean([r["Spatial_Mass_Step0"] for r in sub_l])),
                "Mean_Spatial_Mass_Step20": float(np.mean([r["Spatial_Mass_Step20"] for r in sub_l])),
                "Mean_Delta_Spatial_Mass": float(np.mean([r["Delta_Spatial_Mass"] for r in sub_l])),
                "L8_L10_Delta_Spatial_Mass": float(np.mean([r["Delta_Spatial_Mass"] for r in sub_l if r["BERT_Layer"] in (8, 10)])),
                "Mean_Spatial_Entropy_Step0": float(np.mean([r["Spatial_Entropy_Step0"] for r in sub_l])),
                "Mean_Spatial_Entropy_Step20": float(np.mean([r["Spatial_Entropy_Step20"] for r in sub_l])),
                "Mean_Delta_Spatial_Entropy": float(np.mean([r["Delta_Spatial_Entropy"] for r in sub_l])),
                "Mean_XAttn_TV_Shift": float(np.mean([r["XAttn_TV_Mean"] for r in sub_l])),
                "Max_Layer_XAttn_TV_MaxHQ": float(np.max([r["XAttn_TV_MaxHeadQuery"] for r in sub_l])),
                "Mean_Context_CosShift": float(np.mean([r["Attended_Context_CosShift"] for r in sub_l])),
                "SelfAttn_Q2Prompt_Mass_Step0": float(np.mean(sa["q2p_mass_0"])),
                "SelfAttn_Q2Prompt_Mass_Step20": float(np.mean(sa["q2p_mass_20"])),
                "Delta_SelfAttn_Q2Prompt_Mass": float(np.mean(sa["q2p_mass_20"] - sa["q2p_mass_0"])),
                "SelfAttn_TV_Shift": float(np.mean(sa["sattn_tv"])),
                "Q0_OffDiagCos_Step0": float(np.mean(qd["q0_in_cos_0"])),
                "Q0_OffDiagCos_Step20": float(np.mean(qd["q0_in_cos_20"])),
                "Q0_EffRank_Step0": float(np.mean(qd["q0_in_erank_0"])),
                "Q0_EffRank_Step20": float(np.mean(qd["q0_in_erank_20"])),
                "Q10_OffDiagCos_Step0": float(np.mean(qd["q10_cos_0"])),
                "Q10_OffDiagCos_Step20": float(np.mean(qd["q10_cos_20"])),
                "Q10_EffRankCentered_Step0": float(np.mean(qd["q10_erank_c_0"])),
                "Q10_EffRankCentered_Step20": float(np.mean(qd["q10_erank_c_20"])),
                "Q12_OffDiagCos_Step0": float(np.mean(qd["q12_cos_0"])),
                "Q12_OffDiagCos_Step20": float(np.mean(qd["q12_cos_20"])),
                "Q12_EffRankCentered_Step0": float(np.mean(qd["q12_erank_c_0"])),
                "Q12_EffRankCentered_Step20": float(np.mean(qd["q12_erank_c_20"])),
            })

            # 5-Fold Cross-Validated Ground-Truth MOS Linear Probe (`h_mean` & `mean_ln(h_mean)`)
            if probe_h0_raw is None:
                probe_h0_raw = evaluate_cv_ridge_probe(res["h0"], gt_np, res["batch_ids"], seed=SEED)
                probe_hln0 = evaluate_cv_ridge_probe(res["hln0"], gt_np, res["batch_ids"], seed=SEED)

            probe_h20_raw = evaluate_cv_ridge_probe(res["h20"], gt_np, res["batch_ids"], seed=SEED)
            probe_hln20 = evaluate_cv_ridge_probe(res["hln20"], gt_np, res["batch_ids"], seed=SEED)
            probe_concat = evaluate_cv_ridge_probe(
                np.concatenate([res["hln0"], res["hln20"] - res["hln0"]], axis=1),
                gt_np, res["batch_ids"], seed=SEED
            )
            # Also probe whether delta_h = hln20 - hln0 predicts the Zero-Shot GT residual (y_GT - y_MM^(0))!
            zs_residual = gt_np - res["pred0"]
            probe_delta_on_resid = evaluate_cv_ridge_probe(
                res["hln20"] - res["hln0"], zs_residual, res["batch_ids"], seed=SEED
            )

            probe_rows.append({
                "Dataset": sp_name,
                "Loss_Mode": loss_mode,
                "ZS_MLP_SRCC": zs_srcc,
                "Teacher_yPrior_SRCC": pri_srcc,
                "Step20_Pure_MLP_SRCC": p20_srcc,
                # Raw h_mean(768) 5-Fold KFold
                "H0_Raw_KFold_R2": probe_h0_raw["kfold_r2"],
                "H20_Raw_KFold_R2": probe_h20_raw["kfold_r2"],
                "Delta_Raw_KFold_R2": probe_h20_raw["kfold_r2"] - probe_h0_raw["kfold_r2"],
                "H0_Raw_KFold_SRCC": probe_h0_raw["kfold_srcc"],
                "H20_Raw_KFold_SRCC": probe_h20_raw["kfold_srcc"],
                "Delta_Raw_KFold_SRCC": probe_h20_raw["kfold_srcc"] - probe_h0_raw["kfold_srcc"],
                # Raw h_mean(768) Batch-Disjoint GroupKFold
                "H0_Raw_BatchGroup_R2": probe_h0_raw["group_r2"],
                "H20_Raw_BatchGroup_R2": probe_h20_raw["group_r2"],
                "Delta_Raw_BatchGroup_R2": probe_h20_raw["group_r2"] - probe_h0_raw["group_r2"],
                "H0_Raw_BatchGroup_SRCC": probe_h0_raw["group_srcc"],
                "H20_Raw_BatchGroup_SRCC": probe_h20_raw["group_srcc"],
                "Delta_Raw_BatchGroup_SRCC": probe_h20_raw["group_srcc"] - probe_h0_raw["group_srcc"],
                # Post-LN h_ln(768) Batch-Disjoint GroupKFold
                "HLN0_BatchGroup_R2": probe_hln0["group_r2"],
                "HLN20_BatchGroup_R2": probe_hln20["group_r2"],
                "Delta_HLN_BatchGroup_R2": probe_hln20["group_r2"] - probe_hln0["group_r2"],
                "HLN0_BatchGroup_SRCC": probe_hln0["group_srcc"],
                "HLN20_BatchGroup_SRCC": probe_hln20["group_srcc"],
                "Delta_HLN_BatchGroup_SRCC": probe_hln20["group_srcc"] - probe_hln0["group_srcc"],
                "Concat_HLN0_plus_Delta_BatchGroup_SRCC": probe_concat["group_srcc"],
                # Delta-H predicting Zero-Shot GT error (y_GT - y_MM^(0)) across disjoint batches!
                "DeltaH_Predicting_ZS_GT_Residual_Group_SRCC": probe_delta_on_resid["group_srcc"],
                "DeltaH_Predicting_ZS_GT_Residual_Group_PLCC": probe_delta_on_resid["group_plcc"],
            })

            print(
                f"=== {sp_name} [{loss_mode}] ===\n"
                f"  Pure@20 SRCC: {zs_srcc:.4f} -> {p20_srcc:.4f} ({p20_srcc-zs_srcc:+.4f})\n"
                f"  XAttn Mean TV={shift_summary_rows[-1]['Mean_XAttn_TV_Shift']:.4f} "
                f"(MaxHQ={shift_summary_rows[-1]['Max_Layer_XAttn_TV_MaxHQ']:.4f}) | "
                f"dSpatialMass={shift_summary_rows[-1]['Mean_Delta_Spatial_Mass']:+.4f} "
                f"(L8-10: {shift_summary_rows[-1]['L8_L10_Delta_Spatial_Mass']:+.4f}) | "
                f"dQ2Prompt={shift_summary_rows[-1]['Delta_SelfAttn_Q2Prompt_Mass']:+.4f}\n"
                f"  5-Fold BatchGroup Probe on GT MOS (h_ln): "
                f"R2 {probe_hln0['group_r2']:.4f} -> {probe_hln20['group_r2']:.4f} ({probe_hln20['group_r2']-probe_hln0['group_r2']:+.4f}), "
                f"SRCC {probe_hln0['group_srcc']:.4f} -> {probe_hln20['group_srcc']:.4f} ({probe_hln20['group_srcc']-probe_hln0['group_srcc']:+.4f}) | "
                f"DeltaH->(yGT-yZS) SRCC={probe_delta_on_resid['group_srcc']:.4f}",
                flush=True,
            )

    p_layer = os.path.join(AGENT3_DIR, "exp3b_per_layer_cross_attn.csv")
    p_shift = os.path.join(AGENT3_DIR, "exp3b_cross_attention_shift.csv")
    p_probe = os.path.join(AGENT3_DIR, "exp3b_linear_probe_info_gain.csv")

    pd.DataFrame(per_layer_rows).to_csv(p_layer, index=False)
    pd.DataFrame(shift_summary_rows).to_csv(p_shift, index=False)
    pd.DataFrame(probe_rows).to_csv(p_probe, index=False)

    print(f"\n[Exp 3B] Done in {time.time() - t0:.1f}s.", flush=True)
    print(f"  Saved: {p_shift}", flush=True)
    print(f"  Saved: {p_layer}", flush=True)
    print(f"  Saved: {p_probe}", flush=True)


if __name__ == "__main__":
    main()
