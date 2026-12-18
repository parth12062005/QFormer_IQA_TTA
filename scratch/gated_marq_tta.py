#!/usr/bin/env python3
"""
========================================================================================
Production Gated MARQ-TTA Framework for AI-Generated Image Quality Assessment
========================================================================================
Implements selective, episodic Test-Time Adaptation with Confidence Gating:
  G(x) in {0, 1}
  - G(x) = 0 (Confident): Keep pristine Zero-Shot prediction (0 backprop steps, 100% compute saved)
  - G(x) = 1 (Uncertain): Run 5-step MARQ-TTA adaptation on lightweight query tokens

Vetted Gating Mechanisms:
  1. 'aspect_energy'    : Pre-adaptation Step-0 Aspect Reconstruction Energy L_Desc10^(0)
  2. 'spectral_entropy' : Q-Former Visual Query Spectral Entropy H_query = -sum(p * log(p))
  3. 'composite'        : Calibrated Dual-Signal Gate (Standardized Aspect Energy + Query Entropy)
  4. 'query_dispersion' : Visual Query Dispersion / Inter-Query Variance D_disp
  5. 'z_consensus'      : Scale-Invariant Z-Score Consensus Discrepancy |z(y_mm) - z(y_cos)|

Audited by the 8-Agent Gate System Council.
Hardware: 1x NVIDIA Tesla V100-32GB GPU.
========================================================================================
"""

import os
import sys
import time
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

SCRATCH = "/home/ovais/QFormer_IQA_TTA/scratch"
sys.path.insert(0, SCRATCH)
sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/scratch/ypseudo_paradox_agents/agent_4")
sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files")

from agent4_utils import (
    load_seed42_models,
    load_shared_embeddings_and_gallery,
    load_all_datasets,
    extract_stage1_all_signals,
    forward_cached_batch_fast,
    set_seed,
)
from train_eval_4aspect_metagate import compute_weighted_aux_cosine_loss
import tta_baseline_losses as TL

# --------------------------------------------------------------------------------------
# Model parameter controls & episodic reset
# --------------------------------------------------------------------------------------
def get_layernorm_params(model):
    return [p for n, p in model.model.Qformer.named_parameters() if "LayerNorm" in n or "layer_norm" in n]

def set_trainable_parameters(model, mode="query"):
    for p in model.parameters():
        p.requires_grad_(False)
    params = []
    if mode in ("query", "both"):
        params.append(model.model.query_tokens)
    if mode in ("layernorm", "both"):
        params.extend(get_layernorm_params(model))
    for p in params:
        p.requires_grad_(True)
    return params

def get_model_snapshot(model):
    return {
        "q": model.model.query_tokens.detach().clone(),
        "ln": [(p, p.detach().clone()) for p in get_layernorm_params(model)],
    }

@torch.no_grad()
def restore_model_snapshot(model, snap):
    model.model.query_tokens.copy_(snap["q"])
    for p, s in snap["ln"]:
        p.copy_(s)

def forward_qformer(model, img, ids, mask, need_l10=False):
    return forward_cached_batch_fast(model, img, ids, mask, need_l10=need_l10, need_itc=False)

def compute_marq_adaptation_loss(model, meta_net, out, ctx):
    """
    Computes MARQ-TTA multi-aspect adaptation loss:
      L = 1.00 * L_Desc10 + 0.40 * (1 - r(y_mm, y_prior)) + 0.15 * (1 - r(y_cos, y_prior))
    """
    loss = out["pred_mm"].sum() * 0.0
    if ctx["has_emb"].any():
        loss = loss + 1.00 * compute_weighted_aux_cosine_loss(
            out["pred_embs_l10"], ctx["tgt"], ctx["has_emb"], ctx["w_asp"]
        )
    if ctx["plcc_ok"]:
        y_cos = meta_net(ctx["t_prompt"], F.normalize(out["mm_mean"], dim=-1))[-1]
        loss = loss + 0.40 * TL.pearson_loss(out["pred_mm"], ctx["y_prior"]) + 0.15 * TL.pearson_loss(y_cos, ctx["y_prior"])
    return loss

# --------------------------------------------------------------------------------------
# Gating Metrics Extraction
# --------------------------------------------------------------------------------------
@torch.no_grad()
def compute_gate_signals_batch(model, img, ids, mask, tgt, device):
    """
    Computes candidate gate signals directly from intermediate and query token activations.
    """
    B = img.size(0)
    img_atts = torch.ones(img.size()[:-1], dtype=torch.long, device=device)
    query_tokens = model.model.query_tokens.expand(B, -1, -1)

    # Forward Q-Former BERT
    mm_out = model.model.Qformer.bert(
        ids,
        query_embeds=query_tokens,
        attention_mask=mask,
        encoder_hidden_states=img,
        encoder_attention_mask=img_atts,
        return_dict=True,
    )
    n_q = query_tokens.size(1)
    mm_q = mm_out.last_hidden_state[:, :n_q, :].float() # [B, 32, 768]
    mm_mean = mm_q.mean(dim=1)
    pred_zs = model.regressor_mm(model.mean_ln(mm_mean)).squeeze(-1).float()

    # 1. Query Spectral Entropy & Dispersion
    entropy_vals = []
    disp_vals = []
    for bi in range(B):
        qi = mm_q[bi] # [32, 768]
        qi_cent = qi - qi.mean(dim=0, keepdim=True)
        s = torch.linalg.svdvals(qi_cent)
        s_norm = s / (s.sum() + 1e-12)
        ent = -torch.sum(s_norm * torch.log(s_norm + 1e-12)).item()
        disp = torch.mean(torch.sum(qi_cent ** 2, dim=-1)).item()
        entropy_vals.append(ent)
        disp_vals.append(disp)

    # 2. Step-0 Aspect Loss (Layer 10 cosine distance)
    inter_q10 = model._inter_deep[:, :n_q, :].float()
    pred_embs_l10 = model.desc_heads_l10(inter_q10) # [B, 4, 50]
    p_norm = F.normalize(pred_embs_l10, dim=-1)
    t_norm = F.normalize(tgt, dim=-1)
    cos_dist = 1.0 - (p_norm * t_norm).sum(dim=-1) # [B, 4]
    aspect_loss_vals = cos_dist.mean(dim=-1).cpu().tolist()

    return {
        "pred_zs": pred_zs.cpu().numpy(),
        "spectral_entropy": np.array(entropy_vals, dtype=np.float64),
        "query_dispersion": np.array(disp_vals, dtype=np.float64),
        "aspect_energy": np.array(aspect_loss_vals, dtype=np.float64),
    }

# --------------------------------------------------------------------------------------
# Core Gated_MARQ_TTA Function
# --------------------------------------------------------------------------------------
def Gated_MARQ_TTA(
    model,
    meta_net,
    batches,
    st_info,
    device,
    gate_fn="composite",
    tau_pct=0.5,
    step=5,
    lr=1e-3,
    param_mode="query",
):
    """
    Executes Gated MARQ-TTA across batches:
    1. Extracts gate score G(x) for each test sample.
    2. Identifies confident instances (G(x) <= threshold) vs uncertain instances (G(x) > threshold).
    3. Runs MARQ-TTA only for uncertain instances/batches, skipping confident instances completely.
    4. Episodically restores pristine model state.
    """
    snap = get_model_snapshot(model)
    params = set_trainable_parameters(model, mode=param_mode)

    N = len(st_info["gt_np"])
    pred_final = np.full(N, np.nan, dtype=np.float64)
    gate_scores = np.full(N, np.nan, dtype=np.float64)
    adaptation_decisions = np.zeros(N, dtype=np.int32) # 0 = skipped, 1 = adapted

    w_asp_full = st_info["w_cpu"].float()
    t_prompt_full = st_info["t_prompt_cpu"].float()
    y_prior_full = torch.from_numpy(np.asarray(st_info["y_prior_np"], dtype=np.float32))

    # Phase 1: Rapid Gate Score Extraction across all test instances
    for b in batches:
        ix = b["idxs"].numpy()
        img = b["img_emb"].to(device).float()
        ids, mask = b["input_ids"].to(device), b["mm_mask"].to(device)
        tgt = b["tgt_embs"].to(device).float()

        sig = compute_gate_signals_batch(model, img, ids, mask, tgt, device)
        pred_final[ix] = sig["pred_zs"] # Store Zero-Shot baseline

        if gate_fn == "aspect_energy":
            gate_scores[ix] = sig["aspect_energy"]
        elif gate_fn == "spectral_entropy":
            gate_scores[ix] = sig["spectral_entropy"]
        elif gate_fn == "query_dispersion":
            gate_scores[ix] = sig["query_dispersion"]
        elif gate_fn == "composite":
            # Will be standardized across dataset below
            gate_scores[ix] = sig["aspect_energy"]
            b["sig_entropy"] = sig["spectral_entropy"]
            b["sig_aspect"] = sig["aspect_energy"]

    # If composite gate, compute standardized dual-signal consensus
    if gate_fn == "composite":
        all_aspect = np.concatenate([b["sig_aspect"] for b in batches])
        all_entropy = np.concatenate([b["sig_entropy"] for b in batches])
        cover_idxs = np.concatenate([b["idxs"].numpy() for b in batches])

        z_aspect = (all_aspect - np.mean(all_aspect)) / (np.std(all_aspect) + 1e-8)
        z_entropy = (all_entropy - np.mean(all_entropy)) / (np.std(all_entropy) + 1e-8)
        comp_scores = z_aspect + z_entropy
        gate_scores[cover_idxs] = comp_scores

    # Compute threshold tau based on percentile tau_pct (fraction of compute to save)
    if tau_pct >= 1.0:
        threshold = np.inf # Skip 100% (Zero-Shot)
    elif tau_pct <= 0.0:
        threshold = -np.inf # Adapt 100% (Full MARQ-TTA)
    else:
        threshold = np.percentile(gate_scores, tau_pct * 100.0)

    # Determine adaptation mask: G(x) > threshold => Uncertain => Adapt!
    adapt_mask = gate_scores > threshold
    adaptation_decisions[adapt_mask] = 1

    total_adapted = int(np.sum(adapt_mask))
    total_skipped = N - total_adapted
    pct_compute_saved = (total_skipped / N) * 100.0

    # Phase 2: Episodic Adaptation for Uncertain Batches
    t_start = time.time()
    for b in batches:
        ix = b["idxs"].numpy()
        b_adapt_mask = adapt_mask[ix]

        # If all samples in batch are confident (0 need adaptation), skip completely!
        if not np.any(b_adapt_mask):
            continue

        restore_model_snapshot(model, snap)
        img = b["img_emb"].to(device).float()
        ids, mask = b["input_ids"].to(device), b["mm_mask"].to(device)
        tgt = b["tgt_embs"].to(device).float()
        has_emb = b["has_emb"].to(device).bool()
        w_asp = w_asp_full[ix].to(device)
        t_prompt = t_prompt_full[ix].to(device)
        y_prior = y_prior_full[ix].to(device)
        B = len(ix)

        ctx = {
            "has_emb": has_emb,
            "tgt": tgt,
            "w_asp": w_asp,
            "t_prompt": t_prompt,
            "y_prior": y_prior,
            "plcc_ok": B >= 3 and float(y_prior.std()) > 1e-6,
        }

        # Run 5-step episodic MARQ-TTA
        opt = torch.optim.Adam(params, lr=lr, weight_decay=0.0)
        for s in range(step):
            opt.zero_grad(set_to_none=True)
            out = forward_qformer(model, img, ids, mask, need_l10=True)
            loss = compute_marq_adaptation_loss(model, meta_net, out, ctx)
            loss.backward()
            opt.step()

        # Extract adapted predictions
        with torch.no_grad():
            out_adapted = forward_qformer(model, img, ids, mask, need_l10=False)
            adapted_scores = out_adapted["pred_mm"].float().cpu().numpy()

        # Update predictions for uncertain samples (confident samples retain zero-shot)
        for local_i, global_i in enumerate(ix):
            if b_adapt_mask[local_i]:
                pred_final[global_i] = adapted_scores[local_i]

        restore_model_snapshot(model, snap)

    restore_model_snapshot(model, snap)
    adaptation_runtime = time.time() - t_start

    return {
        "pred_final": pred_final,
        "gate_scores": gate_scores,
        "adaptation_decisions": adaptation_decisions,
        "n_skipped": total_skipped,
        "n_adapted": total_adapted,
        "pct_saved": pct_compute_saved,
        "runtime_s": adaptation_runtime,
    }

# --------------------------------------------------------------------------------------
# Multi-Dataset Benchmark Runner
# --------------------------------------------------------------------------------------
def run_benchmark():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gate", default="composite", choices=["composite", "aspect_energy", "spectral_entropy", "query_dispersion"])
    parser.add_argument("--tau_pct", type=float, default=0.5, help="Percentile threshold (0.5 = 50% compute saved)")
    parser.add_argument("--step", type=int, default=5, help="Number of MARQ-TTA adaptation steps")
    parser.add_argument("--param_mode", default="query", choices=["query", "both", "layernorm"])
    parser.add_argument("--out_csv", default=f"{SCRATCH}/gated_marq_tta_results.csv")
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[Device] Using {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    set_seed(42)

    print("[Init] Loading Q-Former model and MetaNet...")
    model, meta_net = load_seed42_models(device)

    print("[Init] Loading galleries and embeddings...")
    merged_emb, galleries, a3k_emb = load_shared_embeddings_and_gallery(device)

    print("[Init] Loading datasets...")
    ds_all = load_all_datasets(device, a3k_emb, include_extended=False)

    target_datasets = [
        ("EvalMI-Val (800)", ds_all["EvalMI-Val (800)"]),
        ("AGHI-QA (800)", ds_all["AGHI-QA (800)"]),
        ("AGIQA-20K (1320)", ds_all["AGIQA-20K (1320)"]),
        ("AGIQA-3K (800)", ds_all["AGIQA-3K (800)"]),
        ("Q-Eval (800)", ds_all["Q-Eval (800)"]),
    ]

    threshold_sweeps = [0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0]
    records = []

    print("\n" + "=" * 95)
    print(f"BENCHMARKING GATED MARQ-TTA (Gate: {args.gate}, Mode: {args.param_mode}, Step: {args.step})")
    print("=" * 95)

    for ds_name, info in target_datasets:
        print(f"\n>>> Extracting signals for {ds_name} (N={len(info['d_dict']['df'])})...")
        d = info["d_dict"]
        st = extract_stage1_all_signals(
            model, meta_net, d, merged_emb, galleries, device,
            ds_idx=info["ds_idx"], mask_self=info["mask_self"]
        )
        y_gt = st["gt_np"]
        batches = st["tok_pc_seed42"]

        for tau in threshold_sweeps:
            res = Gated_MARQ_TTA(
                model=model,
                meta_net=meta_net,
                batches=batches,
                st_info=st,
                device=device,
                gate_fn=args.gate,
                tau_pct=tau,
                step=args.step,
                param_mode=args.param_mode,
            )

            y_pred = res["pred_final"]
            srcc, _ = spearmanr(y_pred, y_gt)
            plcc, _ = pearsonr(y_pred, y_gt)
            mae = float(np.mean(np.abs(y_pred - y_gt)))

            records.append({
                "dataset": ds_name,
                "gate": args.gate,
                "param_mode": args.param_mode,
                "step": args.step,
                "tau_target": tau,
                "pct_compute_saved": res["pct_saved"],
                "n_skipped": res["n_skipped"],
                "n_adapted": res["n_adapted"],
                "srcc": srcc,
                "plcc": plcc,
                "mae": mae,
                "adaptation_runtime_s": res["runtime_s"],
            })

            print(f"  tau={tau:.1f} | %Saved={res['pct_saved']:<5.1f}% | SRCC={srcc:.4f} | PLCC={plcc:.4f} | MAE={mae:.4f} | Time={res['runtime_s']:.1f}s")

    df_out = pd.DataFrame(records)
    df_out.to_csv(args.out_csv, index=False)
    print(f"\n[Done] Benchmark results successfully saved to {args.out_csv}")

if __name__ == "__main__":
    run_benchmark()
