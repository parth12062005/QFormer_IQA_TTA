#!/home/ovais/miniconda/envs/qwen_vl/bin/python
"""
Experiment 3A — Pre-Cross-Attention `Query_Only` vs. Post-Cross-Attention Feature Adapters
(& Surgical Frozen-Cross-Attention-Map Control).

Tests the Smoking-Gun Architectural Hypothesis:
  Why does updating `Q` (`[1, 32, 768]`, `24,576` params) against a lower-SRCC pseudo-label `y_prior`
  enable `Pure y_MM(Q^(s))` (`beta = 0`) to beat BOTH Zero-Shot `y_MM(Q_0)` AND `y_prior` (and static blends)?

Compares under BOTH `Only_L_Prior_MSE` (`0.40 * (y_MM - y_prior)^2` ALONE) and `Full_4Loss`:
  1. `01_PostQF_Shift_768`           (768 params, lr=1e-3): Frozen Q_0; shared shift `delta` on `h_mean` & `Q^(10)`.
  2. `02_PostQF_TokenDelta_32x768`   (24,576 params, lr=1e-3 & 5e-3): Exact shape `[1,32,768]` & param-count match
                                     added to `Q^(12) + Delta` and `Q^(10) + Delta` AFTER Q-Former cross-attention.
  3. `03_PostQF_LinearRank16_768x768`(24,576 params, lr=1e-3 & 5e-3): Exact `24,576`-param sample-dependent low-rank
                                     adapter `h + (h W_down^T) W_up^T` (`768 -> 16 -> 768`) on frozen post-QF features.
  4. `04_PreQF_FrozenCrossAttnMap`   (24,576 params, lr=1e-3): `Q` (`[1,32,768]`) updated at Layer-0 input through ALL
                                     12 Q-Former self-attention layers (with prompt `P_i`) and FFNs, EXCEPT the 6
                                     cross-attention context maps `A_cross^(l) V_i` are frozen to Step 0!
  5. `05_PreQF_Query_Only_LiveXAttn` (24,576 params, lr=1e-3): Actual Stage-2 `Query_Only` with live cross-attention
                                     re-steering over the 257 ViT tokens (`[CLS]` + 256 spatial patches).
"""

import os
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from common_agent3 import (
    AGENT3_DIR,
    BETA_UNIV,
    EVAL_STEPS,
    SEED,
    set_seed,
    compute_srcc_plcc,
    compute_weighted_aux_cosine_loss,
    load_locked_models_and_splits,
)


def compute_tta_loss(loss_mode, pred_mm, mm_mean, mm_proj, pred_l10, tgt_embs, has_emb, w_b, text_feat_fixed, tp_b, y_inloop, meta_net):
    loss_pri = F.mse_loss(pred_mm, y_inloop)
    if loss_mode == "Only_L_Prior_MSE":
        return 0.40 * loss_pri

    # Full_4Loss
    loss_d10 = compute_weighted_aux_cosine_loss(pred_l10, tgt_embs, has_emb, w_b)
    mm_norm = F.normalize(mm_proj, dim=-1)
    loss_itc = (1.0 - (mm_norm * text_feat_fixed).sum(dim=-1)).mean()
    v_qf_live = F.normalize(mm_mean, dim=-1)
    _, _, _, _, _, y_cos_live = meta_net(tp_b, v_qf_live)
    loss_cos = F.mse_loss(y_cos_live, y_inloop)
    return 1.00 * loss_d10 + 0.20 * loss_itc + 0.40 * loss_pri + 0.15 * loss_cos


@torch.no_grad()
def extract_step0_postqf_batch(model, img_emb, input_ids, mm_mask):
    """Extracts frozen Step-0 Layer-12 queries `[B, 32, 768]` and Layer-10 queries `[B, 32, 768]`."""
    B = img_emb.size(0)
    img_atts = torch.ones(img_emb.size()[:-1], dtype=torch.long, device=model.device)
    query_tokens = model.model.query_tokens.expand(B, -1, -1)
    mm_out = model.model.Qformer.bert(
        input_ids,
        query_embeds=query_tokens,
        attention_mask=mm_mask,
        encoder_hidden_states=img_emb,
        encoder_attention_mask=img_atts,
        return_dict=True,
    )
    q12_0 = mm_out.last_hidden_state[:, :32, :].float().detach()
    q10_0 = model._inter_deep[:, :32, :].float().detach()
    return q12_0, q10_0


def run_postqf_adapter_tta(model, meta_net, sp_info, adapter_kind, loss_mode, device, lr=1e-3, max_step=25):
    """
    Runs episodic TTA on post-cross-attention features (`q12_0`, `q10_0` strictly frozen at Step 0).
    """
    for p in model.parameters():
        p.requires_grad_(False)
    for p in meta_net.parameters():
        p.requires_grad_(False)
    model.eval()
    meta_net.eval()

    N = sp_info["N"]
    tok_batches = sp_info["tok_batches"]
    w_cpu = sp_info["w_cpu"]
    t_prompt_all = sp_info["d_dict"]["t_prompt"]
    y_inloop_t = torch.from_numpy(sp_info["y_prior_np"]).float()

    pure_by_step = {s: torch.zeros(N, dtype=torch.float32) for s in EVAL_STEPS}
    n_params_checked = None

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

        # Frozen Step-0 Q-Former outputs (cross-attention over V_i is 100% fixed!)
        q12_0, q10_0 = extract_step0_postqf_batch(model, img_emb, input_ids, mm_mask)
        h_mean_0 = q12_0.mean(dim=1)  # [B, 768]

        # Fresh episodic adapter initialization per batch (exact identity at Step 0)
        set_seed(SEED)
        if adapter_kind == "Shift_768":
            delta = nn.Parameter(torch.zeros(1, 768, device=device))
            tta_params = [delta]
        elif adapter_kind == "TokenDelta_32x768":
            delta_tok = nn.Parameter(torch.zeros(1, 32, 768, device=device))
            tta_params = [delta_tok]
        elif adapter_kind == "LinearRank16_768x768":
            # 16 * 768 + 768 * 16 = 24,576 params (exact match to Query_Only!)
            w_down = nn.Parameter(torch.randn(16, 768, device=device) * (1.0 / np.sqrt(768.0)))
            w_up = nn.Parameter(torch.zeros(768, 16, device=device))
            tta_params = [w_down, w_up]
        else:
            raise ValueError(f"Unknown adapter_kind: {adapter_kind}")

        if n_params_checked is None:
            n_params_checked = sum(p.numel() for p in tta_params)

        def forward_postqf():
            if adapter_kind == "Shift_768":
                mm_mean = h_mean_0 + delta
                q10 = q10_0 + delta.unsqueeze(1)
            elif adapter_kind == "TokenDelta_32x768":
                q12 = q12_0 + delta_tok
                mm_mean = q12.mean(dim=1)
                q10 = q10_0 + delta_tok
            elif adapter_kind == "LinearRank16_768x768":
                mm_mean = h_mean_0 + F.linear(F.linear(h_mean_0, w_down), w_up)
                q10 = q10_0 + F.linear(F.linear(q10_0, w_down), w_up)

            pred_mm = model.regressor_mm(model.mean_ln(mm_mean))
            need_extra = (loss_mode == "Full_4Loss")
            mm_proj = model.model.text_proj(mm_mean).float() if need_extra else None
            pred_l10 = model.desc_heads_l10(q10) if need_extra else None
            return pred_mm, mm_mean, mm_proj, pred_l10

        optimizer = torch.optim.AdamW(tta_params, lr=lr)
        for s in range(1, max_step + 1):
            optimizer.zero_grad()
            pred_mm, mm_mean, mm_proj, pred_l10 = forward_postqf()
            if (s - 1) in pure_by_step:
                pure_by_step[s - 1][idxs_cpu] = pred_mm.detach().cpu()

            loss = compute_tta_loss(
                loss_mode, pred_mm, mm_mean, mm_proj, pred_l10,
                tgt_embs, has_emb, w_b, text_feat_fixed, tp_b, y_inloop, meta_net
            )
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            pred_end, _, _, _ = forward_postqf()
            pure_by_step[max_step][idxs_cpu] = pred_end.cpu()

    return {s: pure_by_step[s].numpy() for s in EVAL_STEPS}, n_params_checked


def run_preqf_query_tta(model, meta_net, sp_info, loss_mode, device, freeze_cross_attn_map=False, lr=1e-3, max_step=25):
    """
    Runs episodic Layer-0 `Query_Only` (`[1, 32, 768]`, `24,576` params) TTA:
      - `freeze_cross_attn_map=False`: Standard Stage-2 `Query_Only` (live cross-attention over 257 ViT tokens).
      - `freeze_cross_attn_map=True`: `Q` still updates through all 12 Q-Former self-attention layers (with prompt `P_i`),
        LayerNorms, residuals, and FFNs, EXCEPT the 6 cross-attention context outputs `A_cross^(l) V_i` are frozen
        to their exact Step-0 values `A_cross^(l)(Q_0) V_i`!
    """
    for p in meta_net.parameters():
        p.requires_grad_(False)
    meta_net.eval()

    for p in model.parameters():
        p.requires_grad_(False)
    model.model.query_tokens.requires_grad_(True)
    model.eval()

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert n_params == 24576, f"Expected 24576 params, got {n_params}"

    q_snap = model.model.query_tokens.detach().clone()
    tta_params = [model.model.query_tokens]

    # Optional surgical hooks on the 6 cross-attention `self` modules (layers 0, 2, 4, 6, 8, 10)
    cached_xattn_ctx = {}
    hook_mode = {"state": "off"}
    handles = []

    if freeze_cross_attn_map:
        for l_idx, layer_mod in enumerate(model.model.Qformer.bert.encoder.layer):
            if getattr(layer_mod, "has_cross_attention", False):
                def make_xattn_hook(lid):
                    def _hook(mod, inp, out):
                        if hook_mode["state"] == "record":
                            cached_xattn_ctx[lid] = out[0].detach()
                            return out
                        elif hook_mode["state"] == "replay":
                            return (cached_xattn_ctx[lid],) + out[1:]
                        return out
                    return _hook
                handles.append(layer_mod.crossattention.self.register_forward_hook(make_xattn_hook(l_idx)))

    N = sp_info["N"]
    tok_batches = sp_info["tok_batches"]
    w_cpu = sp_info["w_cpu"]
    t_prompt_all = sp_info["d_dict"]["t_prompt"]
    y_inloop_t = torch.from_numpy(sp_info["y_prior_np"]).float()

    pure_by_step = {s: torch.zeros(N, dtype=torch.float32) for s in EVAL_STEPS}
    need_extra = (loss_mode == "Full_4Loss")

    try:
        for b_idx, b in enumerate(tok_batches):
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

            if freeze_cross_attn_map:
                cached_xattn_ctx.clear()
                hook_mode["state"] = "record"
                with torch.no_grad():
                    out_rec = model.forward_cached_batch(img_emb, input_ids, mm_mask, need_l10=False, need_itc=False)
                hook_mode["state"] = "replay"
                if b_idx == 0:
                    with torch.no_grad():
                        out_chk = model.forward_cached_batch(img_emb, input_ids, mm_mask, need_l10=False, need_itc=False)
                        max_diff = (out_rec["pred_mm"] - out_chk["pred_mm"]).abs().max().item()
                        assert max_diff < 1e-6, f"Step-0 replay mismatch: {max_diff}"

            optimizer = torch.optim.AdamW(tta_params, lr=lr)
            for s in range(1, max_step + 1):
                optimizer.zero_grad()
                out = model.forward_cached_batch(
                    img_emb, input_ids, mm_mask, need_l10=need_extra, need_itc=need_extra
                )
                pred_mm = out["pred_mm"]
                if (s - 1) in pure_by_step:
                    pure_by_step[s - 1][idxs_cpu] = pred_mm.detach().cpu()

                loss = compute_tta_loss(
                    loss_mode, pred_mm, out["mm_mean"], out["mm_proj"], out["pred_embs_l10"],
                    tgt_embs, has_emb, w_b, text_feat_fixed, tp_b, y_inloop, meta_net
                )
                loss.backward()
                optimizer.step()

            with torch.no_grad():
                out_end = model.forward_cached_batch(img_emb, input_ids, mm_mask, need_l10=False, need_itc=False)
                pure_by_step[max_step][idxs_cpu] = out_end["pred_mm"].cpu()
                model.model.query_tokens.copy_(q_snap)
            assert torch.equal(model.model.query_tokens, q_snap), "Episodic reset failed!"
    finally:
        for h in handles:
            h.remove()

    return {s: pure_by_step[s].numpy() for s in EVAL_STEPS}, n_params


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Exp 3A] Using device: {device}", flush=True)

    model, meta_net, splits = load_locked_models_and_splits(device, include_val800=False, include_qeval500=True)
    peak_mem_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if torch.cuda.is_available() else 0.0
    print(f"[Exp 3A] Loaded locked Q-Former + CleanMetaNet + 4 OOD splits (Peak VRAM: {peak_mem_mb:.1f} MB)", flush=True)

    adapter_specs = [
        ("01_PostQF_Shift_768_lr1e-3", "post", "Shift_768", 1e-3),
        ("02_PostQF_TokenDelta_32x768_lr1e-3", "post", "TokenDelta_32x768", 1e-3),
        ("02b_PostQF_TokenDelta_32x768_lr5e-3", "post", "TokenDelta_32x768", 5e-3),
        ("03_PostQF_LinearRank16_768x768_lr1e-3", "post", "LinearRank16_768x768", 1e-3),
        ("03b_PostQF_LinearRank16_768x768_lr5e-3", "post", "LinearRank16_768x768", 5e-3),
        ("04_PreQF_FrozenCrossAttnMap_32x768_lr1e-3", "pre_frozen_xattn", None, 1e-3),
        ("05_PreQF_Query_Only_LiveXAttn_32x768_lr1e-3", "pre_live", None, 1e-3),
    ]
    loss_modes = ["Only_L_Prior_MSE", "Full_4Loss"]

    traj_rows = []
    summary_rows = []

    for sp_name, sp_info in splits.items():
        gt_np = sp_info["gt_np"]
        zs_np = sp_info["zs_np"]
        y_prior_np = sp_info["y_prior_np"]

        zs_srcc, zs_plcc = compute_srcc_plcc(zs_np, gt_np)
        pri_srcc, pri_plcc = compute_srcc_plcc(y_prior_np, gt_np)
        blend0_np = (1.0 - BETA_UNIV) * zs_np + BETA_UNIV * y_prior_np
        b0_srcc, b0_plcc = compute_srcc_plcc(blend0_np, gt_np)

        print(
            f"\n=== {sp_name} | ZS y_MM={zs_srcc:.4f}/{zs_plcc:.4f} | "
            f"Teacher y_prior={pri_srcc:.4f}/{pri_plcc:.4f} | "
            f"Step0 Blend(0.25)={b0_srcc:.4f}/{b0_plcc:.4f} ===",
            flush=True,
        )

        for loss_mode in loss_modes:
            for label, family, kind, lr in adapter_specs:
                if family == "post":
                    pure_steps, n_params = run_postqf_adapter_tta(
                        model, meta_net, sp_info, kind, loss_mode, device, lr=lr, max_step=25
                    )
                elif family == "pre_frozen_xattn":
                    pure_steps, n_params = run_preqf_query_tta(
                        model, meta_net, sp_info, loss_mode, device, freeze_cross_attn_map=True, lr=lr, max_step=25
                    )
                elif family == "pre_live":
                    pure_steps, n_params = run_preqf_query_tta(
                        model, meta_net, sp_info, loss_mode, device, freeze_cross_attn_map=False, lr=lr, max_step=25
                    )

                # Sanity check: Step 0 Pure y_MM must match ZS y_MM identically
                s0_diff = float(np.max(np.abs(pure_steps[0] - zs_np)))
                assert s0_diff < 1e-5, f"Step 0 mismatch ({s0_diff}) on {sp_name} / {label}"

                for s in EVAL_STEPS:
                    p_np = pure_steps[s]
                    p_srcc, p_plcc = compute_srcc_plcc(p_np, gt_np)
                    bl_np = (1.0 - BETA_UNIV) * p_np + BETA_UNIV * y_prior_np
                    bl_srcc, bl_plcc = compute_srcc_plcc(bl_np, gt_np)
                    fit_mse_prior = float(np.mean((p_np - y_prior_np) ** 2))
                    fit_srcc_prior, _ = compute_srcc_plcc(p_np, y_prior_np)

                    traj_rows.append({
                        "Dataset": sp_name,
                        "Loss_Mode": loss_mode,
                        "Adapter": label,
                        "Trainable_Params": n_params,
                        "LR": lr,
                        "Step": s,
                        "ZS_SRCC": zs_srcc,
                        "Teacher_Prior_SRCC": pri_srcc,
                        "Step0_Blend025_SRCC": b0_srcc,
                        "Pure_yMM_SRCC": p_srcc,
                        "Pure_yMM_PLCC": p_plcc,
                        "Delta_Pure_vs_ZS_SRCC": p_srcc - zs_srcc,
                        "Delta_Pure_vs_Teacher_SRCC": p_srcc - pri_srcc,
                        "Blend025_SRCC": bl_srcc,
                        "Blend025_PLCC": bl_plcc,
                        "Delta_Blend025_vs_Step0Blend_SRCC": bl_srcc - b0_srcc,
                        "MSE_to_yPrior": fit_mse_prior,
                        "SRCC_to_yPrior": fit_srcc_prior,
                    })

                r20 = [r for r in traj_rows if r["Dataset"] == sp_name and r["Loss_Mode"] == loss_mode and r["Adapter"] == label and r["Step"] == 20][0]
                r25 = [r for r in traj_rows if r["Dataset"] == sp_name and r["Loss_Mode"] == loss_mode and r["Adapter"] == label and r["Step"] == 25][0]
                best_pure_step_row = max(
                    [r for r in traj_rows if r["Dataset"] == sp_name and r["Loss_Mode"] == loss_mode and r["Adapter"] == label and r["Step"] > 0],
                    key=lambda x: x["Pure_yMM_SRCC"],
                )

                summary_rows.append({
                    "Dataset": sp_name,
                    "Loss_Mode": loss_mode,
                    "Adapter": label,
                    "Trainable_Params": n_params,
                    "LR": lr,
                    "ZS_yMM_SRCC": zs_srcc,
                    "Teacher_yPrior_SRCC": pri_srcc,
                    "Step0_Blend025_SRCC": b0_srcc,
                    "Pure_yMM_Step20_SRCC": r20["Pure_yMM_SRCC"],
                    "Pure_yMM_Step20_PLCC": r20["Pure_yMM_PLCC"],
                    "Pure_yMM_Step25_SRCC": r25["Pure_yMM_SRCC"],
                    "Pure_yMM_Step25_PLCC": r25["Pure_yMM_PLCC"],
                    "Best_Pure_Step": best_pure_step_row["Step"],
                    "Best_Pure_yMM_SRCC": best_pure_step_row["Pure_yMM_SRCC"],
                    "Delta_Pure20_vs_ZS": r20["Pure_yMM_SRCC"] - zs_srcc,
                    "Delta_Pure25_vs_ZS": r25["Pure_yMM_SRCC"] - zs_srcc,
                    "Delta_Pure25_vs_Teacher": r25["Pure_yMM_SRCC"] - pri_srcc,
                    "Blend025_Step20_SRCC": r20["Blend025_SRCC"],
                    "Blend025_Step25_SRCC": r25["Blend025_SRCC"],
                    "Step25_MSE_to_yPrior": r25["MSE_to_yPrior"],
                    "Step25_SRCC_to_yPrior": r25["SRCC_to_yPrior"],
                })
                print(
                    f"  [{loss_mode:16s}] {label:44s} | Pure@20={r20['Pure_yMM_SRCC']:.4f} "
                    f"Pure@25={r25['Pure_yMM_SRCC']:.4f} (dZS={r25['Pure_yMM_SRCC']-zs_srcc:+.4f}) | "
                    f"Blend@25={r25['Blend025_SRCC']:.4f} | MSE(pri)={r25['MSE_to_yPrior']:.5f}",
                    flush=True,
                )

    traj_path = os.path.join(AGENT3_DIR, "exp3a_pre_vs_post_cross_attn_trajectory.csv")
    sum_path = os.path.join(AGENT3_DIR, "exp3a_pre_vs_post_cross_attn_summary.csv")
    pd.DataFrame(traj_rows).to_csv(traj_path, index=False)
    pd.DataFrame(summary_rows).to_csv(sum_path, index=False)

    peak_mem_end = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if torch.cuda.is_available() else 0.0
    print(f"\n[Exp 3A] Done in {time.time() - t0:.1f}s (Peak VRAM: {peak_mem_end:.1f} MB).", flush=True)
    print(f"  Saved: {sum_path}", flush=True)
    print(f"  Saved: {traj_path}", flush=True)


if __name__ == "__main__":
    main()
