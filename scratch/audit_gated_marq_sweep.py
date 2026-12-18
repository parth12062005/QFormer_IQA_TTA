#!/usr/bin/env python3
"""
Audit Gated MARQ-TTA across Multiple Thresholds
Saves zero-shot and 5-step adapted predictions, along with all candidate gate metrics,
and simulates gating thresholds tau from 0% to 100% compute saved.
"""

import os
import sys
import time
import json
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

def ln_params(model):
    return [p for n, p in model.model.Qformer.named_parameters() if "LayerNorm" in n or "layer_norm" in n]

def set_trainable(model, mode="query"):
    for p in model.parameters():
        p.requires_grad_(False)
    params = []
    if mode in ("query", "both"):
        params.append(model.model.query_tokens)
    if mode in ("layernorm", "both"):
        params.extend(ln_params(model))
    for p in params:
        p.requires_grad_(True)
    return params

def snapshot(model):
    return {
        "q": model.model.query_tokens.detach().clone(),
        "ln": [(p, p.detach().clone()) for p in ln_params(model)],
    }

@torch.no_grad()
def restore(model, snap):
    model.model.query_tokens.copy_(snap["q"])
    for p, s in snap["ln"]:
        p.copy_(s)

def fwd(model, img, ids, mask, need_l10=False):
    return forward_cached_batch_fast(model, img, ids, mask, need_l10=need_l10, need_itc=False)

def compute_marq_loss(model, meta_net, out, ctx):
    loss = out["pred_mm"].sum() * 0.0
    if ctx["has_emb"].any():
        loss = loss + 1.00 * compute_weighted_aux_cosine_loss(
            out["pred_embs_l10"], ctx["tgt"], ctx["has_emb"], ctx["w_asp"]
        )
    if ctx["plcc_ok"]:
        y_cos = meta_net(ctx["t_prompt"], F.normalize(out["mm_mean"], dim=-1))[-1]
        loss = loss + 0.40 * TL.pearson_loss(out["pred_mm"], ctx["y_prior"]) + 0.15 * TL.pearson_loss(y_cos, ctx["y_prior"])
    return loss

def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[Device] Using {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    set_seed(42)

    print("[Init] Loading Q-Former model and MetaNet...")
    model, meta_net = load_seed42_models(device)
    snap = snapshot(model)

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

    all_data = {}

    for ds_name, info in target_datasets:
        print(f"\n=======================================================")
        print(f"Dataset: {ds_name} (N={len(info['d_dict']['df'])})")
        print(f"=======================================================")
        d = info["d_dict"]
        st = extract_stage1_all_signals(
            model, meta_net, d, merged_emb, galleries, device,
            ds_idx=info["ds_idx"], mask_self=info["mask_self"]
        )

        y_mm_stage1 = st["pred_zs_np"]
        y_cos = st["y_cos_np"]
        y_mg = st["y_mg4_np"]
        y_gt = st["gt_np"]
        N = len(y_gt)

        batches = st["tok_pc_seed42"]
        params = set_trainable(model, mode="query")

        pred_zs_list = np.full(N, np.nan, dtype=np.float64)
        pred_step5_list = np.full(N, np.nan, dtype=np.float64)

        gate_spectral_entropy = np.full(N, np.nan, dtype=np.float64)
        gate_query_disp = np.full(N, np.nan, dtype=np.float64)
        gate_l_desc10 = np.full(N, np.nan, dtype=np.float64)
        gate_aspect_ent = np.full(N, np.nan, dtype=np.float64)

        w_asp_full = st["w_cpu"].float()
        t_prompt_full = st["t_prompt_cpu"].float()
        y_prior_full = torch.from_numpy(np.asarray(st["y_prior_np"], dtype=np.float32))

        t0 = time.time()
        for b in batches:
            restore(model, snap)
            ix = b["idxs"].numpy()
            B = len(ix)

            img = b["img_emb"].to(device).float()
            ids, mask = b["input_ids"].to(device), b["mm_mask"].to(device)
            tgt = b["tgt_embs"].to(device).float()
            has_emb = b["has_emb"].to(device).bool()
            w_asp = w_asp_full[ix].to(device)
            t_prompt = t_prompt_full[ix].to(device)
            y_prior = y_prior_full[ix].to(device)

            # Step 0: Extract Zero-Shot and Internal Representation Gate Metrics
            with torch.no_grad():
                out0 = fwd(model, img, ids, mask, need_l10=True)
                pred_zs = out0["pred_mm"].float().cpu().numpy()
                pred_zs_list[ix] = pred_zs

                # 1. Query Spectral Entropy & Dispersion
                # Extract Q-Former queries for each sample
                img_atts = torch.ones(img.size()[:-1], dtype=torch.long, device=device)
                query_tokens = model.model.query_tokens.expand(B, -1, -1)
                mm_out = model.model.Qformer.bert(
                    ids,
                    query_embeds=query_tokens,
                    attention_mask=mask,
                    encoder_hidden_states=img,
                    encoder_attention_mask=img_atts,
                    return_dict=True,
                )
                mm_q = mm_out.last_hidden_state[:, :32, :].float()

                for bi in range(B):
                    qi = mm_q[bi]
                    qi_cent = qi - qi.mean(dim=0, keepdim=True)
                    s = torch.linalg.svdvals(qi_cent)
                    s_norm = s / (s.sum() + 1e-12)
                    ent = -torch.sum(s_norm * torch.log(s_norm + 1e-12)).item()
                    gate_spectral_entropy[ix[bi]] = ent

                    disp = torch.mean(torch.sum(qi_cent ** 2, dim=-1)).item()
                    gate_query_disp[ix[bi]] = disp

                    # MetaNet Aspect Entropy
                    wi = w_asp[bi]
                    w_ent = -torch.sum(wi * torch.log(wi + 1e-12)).item()
                    gate_aspect_ent[ix[bi]] = w_ent

                # 2. Step-0 Aspect Loss
                p_norm = F.normalize(out0["pred_embs_l10"], dim=-1)
                t_norm = F.normalize(tgt, dim=-1)
                cos_dist = 1.0 - (p_norm * t_norm).sum(dim=-1)
                cos_mean = cos_dist.mean(dim=-1).cpu().numpy()
                gate_l_desc10[ix] = cos_mean

            # Prepare TTA context
            ctx = {
                "has_emb": has_emb,
                "tgt": tgt,
                "w_asp": w_asp,
                "t_prompt": t_prompt,
                "y_prior": y_prior,
                "plcc_ok": B >= 3 and float(y_prior.std()) > 1e-6,
            }

            # Run 5 MARQ-TTA steps
            opt = torch.optim.Adam(params, lr=1e-3, weight_decay=0.0)
            for s in range(5):
                opt.zero_grad(set_to_none=True)
                out = fwd(model, img, ids, mask, need_l10=True)
                loss = compute_marq_loss(model, meta_net, out, ctx)
                loss.backward()
                opt.step()

            # Record step 5 predictions
            with torch.no_grad():
                out5 = fwd(model, img, ids, mask, need_l10=False)
                pred_step5_list[ix] = out5["pred_mm"].float().cpu().numpy()

            restore(model, snap)

        elapsed = time.time() - t0
        print(f"  TTA completed in {elapsed:.1f}s")

        # Zero-Shot & Step 5 metrics
        srcc_zs, _ = spearmanr(pred_zs_list, y_gt)
        plcc_zs, _ = pearsonr(pred_zs_list, y_gt)
        mae_zs = np.mean(np.abs(pred_zs_list - y_gt))

        srcc_5, _ = spearmanr(pred_step5_list, y_gt)
        plcc_5, _ = pearsonr(pred_step5_list, y_gt)
        mae_5 = np.mean(np.abs(pred_step5_list - y_gt))

        print(f"  Step 0 (Zero-Shot): SRCC={srcc_zs:.4f}, PLCC={plcc_zs:.4f}, MAE={mae_zs:.4f}")
        print(f"  Step 5 (Full MARQ): SRCC={srcc_5:.4f}, PLCC={plcc_5:.4f}, MAE={mae_5:.4f} (Delta SRCC: {srcc_5 - srcc_zs:+.4f})")

        # Z-score discrepancy
        z_mm = (pred_zs_list - np.mean(pred_zs_list)) / (np.std(pred_zs_list) + 1e-8)
        z_cos = (y_cos - np.mean(y_cos)) / (np.std(y_cos) + 1e-8)
        gate_z_cos = np.abs(z_mm - z_cos)

        all_data[ds_name] = {
            "y_gt": y_gt,
            "pred_zs": pred_zs_list,
            "pred_step5": pred_step5_list,
            "gates": {
                "spectral_entropy": gate_spectral_entropy,
                "query_disp": gate_query_disp,
                "l_desc10": gate_l_desc10,
                "aspect_ent": gate_aspect_ent,
                "z_cos": gate_z_cos,
            }
        }

    # Save all raw predictions and gate metrics for comprehensive gating analysis
    torch.save(all_data, f"{SCRATCH}/gated_marq_audit_data.pt")
    print(f"\n[Saved] All audit data saved to {SCRATCH}/gated_marq_audit_data.pt")

if __name__ == "__main__":
    main()
