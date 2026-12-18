#!/home/ovais/miniconda/envs/qwen_vl/bin/python
"""
Probe 1: Query Jacobian Singular-Value Spectrum (J_Q) and Effective Rank
Empirical Diagnostic Probe for Theory Council (worker_1)

Mathematical Foundation:
  Let the regressed MOS prediction be y_hat = f(q; x, p), where q in R^{32 x 768} (D = 24,576).
  The Jacobian vector of scalar MOS w.r.t. the query tokens is:
    J_y = d(y_hat)/d(q) in R^{1 x 24,576}
  Across N samples, the representation sensitivity matrix is J in R^{N x 24,576}.
  Similarly, for the 4 aspect heads at Layer 10 (z_k in R^{50}, k=1..4), the multi-aspect
  Jacobian matrix is J_aspect in R^{(4N) x 24,576}.

  SVD: J = U Sigma V^T, singular values sigma_1 >= sigma_2 >= ... >= sigma_R > 0.
  Effective Rank (Roy & Vetterli, 2007):
    p_i = sigma_i / sum_j sigma_j
    erank(J) = exp( - sum_{i=1}^R p_i ln(p_i) )
  Stable Rank:
    srank(J) = ||J||_F^2 / ||J||_2^2 = sum_i sigma_i^2 / sigma_1^2
  Condition Number:
    kappa = sigma_max / sigma_min

Evaluated at t = 0 (before TTA), t = 5 (optimal TTA step), and t = 15 (extended TTA)
across EvalMI-Val (in-distribution), AGHI-QA (severe human OOD), and Q-Eval (severe artifact OOD).
"""

import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["MPLCONFIGDIR"] = "/tmp/mpl_cache"

import sys
import gc
import json
import time
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/scratch")
_orig_argv = list(sys.argv)
sys.argv = [sys.argv[0]]
from run_full_test_5seed_prompt_coherent_tta import (
    LightweightL10OnlyMeanPoolQFormer,
    compute_weighted_aux_cosine_loss,
)
from ablation_clean_384d_unshared_metanet import CleanMetaNet
sys.argv = _orig_argv

SEED = 42
ALPHA_COS = 0.08
RESULTS_DIR = "/home/ovais/QFormer_IQA_TTA/scratch/theory_probes/results"
os.makedirs(RESULTS_DIR, exist_ok=True)

CKPT_QF = "/home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/qformer_l10only_meanpool_seq.pth"
CKPT_MN = "/home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/metanet_clean_pureret_with_ycos_384d.pth"
BUNDLE_PT = "/home/ovais/QFormer_IQA_TTA/scratch/evalmi_cross_metagate_bundle.pt"


def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_spectral_metrics(matrix_np):
    """Computes SVD singular spectrum, condition number, effective rank, and stable rank."""
    M = matrix_np.astype(np.float64)
    # Center rows
    M_centered = M - np.mean(M, axis=0, keepdims=True)
    U, S, Vt = np.linalg.svd(M_centered, full_matrices=False)
    
    # Filter strictly positive singular values
    eps = 1e-12
    pos_mask = S > eps
    S_pos = S[pos_mask]
    
    if len(S_pos) == 0:
        return {
            "num_samples": M.shape[0],
            "feature_dim": M.shape[1],
            "sigma_max": 0.0,
            "sigma_min": 0.0,
            "condition_number": np.nan,
            "erank": 1.0,
            "srank": 1.0,
            "spectral_energy_top1": 1.0,
            "spectral_energy_top5": 1.0,
            "singular_values": [],
        }

    p = S_pos / np.sum(S_pos)
    erank = float(np.exp(-np.sum(p * np.log(p + 1e-15))))
    srank = float(np.sum(S_pos**2) / (S_pos[0]**2))
    kappa = float(S_pos[0] / max(S_pos[-1], eps))
    top1_ratio = float(S_pos[0] / np.sum(S_pos))
    top5_ratio = float(np.sum(S_pos[:min(5, len(S_pos))]) / np.sum(S_pos))
    
    return {
        "num_samples": int(M.shape[0]),
        "feature_dim": int(M.shape[1]),
        "sigma_max": float(S_pos[0]),
        "sigma_min": float(S_pos[-1]),
        "condition_number": kappa,
        "erank": erank,
        "srank": srank,
        "spectral_energy_top1": top1_ratio,
        "spectral_energy_top5": top5_ratio,
        "singular_values": S_pos[:min(30, len(S_pos))].tolist(),
    }


def adapt_single_instance(model, meta_net, sample_dict, steps, device, lr=1e-3):
    """
    Runs episodic TTA on a single sample for a specified number of steps.
    Returns the adapted query tokens and model state.
    """
    img_emb = sample_dict["img_emb"].to(device)
    input_ids = sample_dict["input_ids"].to(device)
    mm_mask = sample_dict["mm_mask"].to(device)
    tgt_embs = sample_dict["tgt_embs"].to(device)
    has_emb = sample_dict["has_emb"].to(device)
    text_feat_fixed = sample_dict["text_feat_fixed"].to(device)
    w_b = sample_dict["w_b"].to(device)
    y_inloop = sample_dict["y_inloop"].to(device)
    tp_b = sample_dict["t_prompt"].to(device)

    # Enable gradients ONLY for query_tokens
    for p in model.parameters():
        p.requires_grad_(False)
    model.model.query_tokens.requires_grad_(True)
    
    optimizer = torch.optim.AdamW([model.model.query_tokens], lr=lr)
    
    for s in range(steps):
        optimizer.zero_grad()
        out = model.forward_cached_batch(
            img_emb, input_ids, mm_mask, need_l10=True, need_itc=True
        )
        pred_mm = out["pred_mm"]
        mm_mean = out["mm_mean"]
        mm_proj = out["mm_proj"]
        pred_l10 = out["pred_embs_l10"]

        loss_d10 = compute_weighted_aux_cosine_loss(pred_l10, tgt_embs, has_emb, w_b)
        mm_norm = F.normalize(mm_proj, dim=-1)
        loss_itc = (1.0 - (mm_norm * text_feat_fixed).sum(dim=-1)).mean()
        loss_pri = F.mse_loss(pred_mm, y_inloop.detach())

        v_qf_live = F.normalize(mm_mean, dim=-1)
        _, _, _, _, _, y_cos_live = meta_net(tp_b, v_qf_live)
        loss_cos = F.mse_loss(y_cos_live, y_inloop.detach())

        loss = 1.00 * loss_d10 + 0.20 * loss_itc + 0.40 * loss_pri + 0.15 * loss_cos
        loss.backward()
        optimizer.step()


def extract_jacobians_for_dataset(model, meta_net, dataset_samples, tta_steps, device):
    """
    Computes J_y (scalar MOS Jacobian) and J_aspect (Layer 10 4-aspect Jacobians)
    at a specific adaptation step t in {0, 5, 15}.
    """
    q_snap = model.model.query_tokens.detach().clone()
    
    grad_y_list = []
    grad_aspect_list = []
    scores_list = []

    for i, s_dict in enumerate(dataset_samples):
        # Reset to base snapshot before instance adaptation
        model.model.query_tokens.data.copy_(q_snap)
        
        # If tta_steps > 0, adapt query tokens for tta_steps
        if tta_steps > 0:
            adapt_single_instance(model, meta_net, s_dict, tta_steps, device)

        img_emb = s_dict["img_emb"].to(device)
        input_ids = s_dict["input_ids"].to(device)
        mm_mask = s_dict["mm_mask"].to(device)

        # 1. Compute Jacobian of scalar MOS w.r.t. query_tokens
        model.model.query_tokens.requires_grad_(True)
        if model.model.query_tokens.grad is not None:
            model.model.query_tokens.grad.zero_()

        out = model.forward_cached_batch(
            img_emb, input_ids, mm_mask, need_l10=True, need_itc=False
        )
        pred_mm = out["pred_mm"][0]
        scores_list.append(pred_mm.item())

        # Gradient w.r.t. query_tokens
        grad_y = torch.autograd.grad(pred_mm, model.model.query_tokens, retain_graph=True)[0]
        grad_y_flat = grad_y.detach().cpu().view(-1).numpy()
        grad_y_list.append(grad_y_flat)

        # 2. Compute per-aspect Jacobians at Layer 10 (for the 4 aspect heads)
        pred_l10 = out["pred_embs_l10"]  # [B, 4, 50]
        for asp_idx in range(4):
            asp_mean = pred_l10[0, asp_idx, :].mean()
            grad_asp = torch.autograd.grad(asp_mean, model.model.query_tokens, retain_graph=True)[0]
            grad_aspect_list.append(grad_asp.detach().cpu().view(-1).numpy())

    # Restore base snapshot
    model.model.query_tokens.data.copy_(q_snap)

    J_y = np.stack(grad_y_list, axis=0)           # [N, 24576]
    J_aspect = np.stack(grad_aspect_list, axis=0) # [4N, 24576]
    return J_y, J_aspect, np.array(scores_list)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--num_samples", type=int, default=64, help="Number of samples per dataset for Jacobian probe")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device(args.device)
    print(f"==================================================================================", flush=True)
    print(f"[Probe 1] Query Jacobian Singular Spectrum & Effective Rank Probe (Device: {device})", flush=True)
    print(f"==================================================================================", flush=True)

    # 1. Load model and CleanMetaNet
    print("Loading LightweightL10OnlyMeanPoolQFormer and CleanMetaNet...", flush=True)
    model = LightweightL10OnlyMeanPoolQFormer(device=device, tap_deep=10).to(device)
    meta_net = CleanMetaNet(use_shared=False, use_cos_in_gate=False, hidden_dim=128, dropout=0.15, temp=0.65).to(device)

    sd_qf = torch.load(CKPT_QF, map_location="cpu", weights_only=False)
    sd_mn = torch.load(CKPT_MN, map_location="cpu", weights_only=False)
    model.load_state_dict(sd_qf)
    meta_net.load_state_dict(sd_mn)
    model.eval()
    meta_net.eval()
    print("✓ Checkpoints loaded successfully.", flush=True)

    # 2. Load bundle datasets
    print("Loading dataset bundle from evalmi_cross_metagate_bundle.pt...", flush=True)
    bundle = torch.load(BUNDLE_PT, map_location="cpu", weights_only=False)
    
    datasets_to_probe = [
        ("EvalMI-Val (In-Dist)", bundle["val_data"]),
        ("AGHI-QA (Human OOD)", bundle["aghi_data"]),
        ("Q-Eval (Artifact OOD)", bundle["qeval_data"]),
    ]

    tta_steps_list = [0, 5, 15]
    summary_records = []
    detailed_singular_values = []
    full_json_results = {}

    for ds_name, d_dict in datasets_to_probe:
        print(f"\n----------------------------------------------------------------------------------", flush=True)
        print(f">>> Evaluating Dataset: {ds_name} (Total items = {len(d_dict['df'])})", flush=True)
        print(f"----------------------------------------------------------------------------------", flush=True)
        
        # Prepare individual sample dicts
        N_avail = len(d_dict["df"])
        N_eval = min(args.num_samples, N_avail)
        
        # Unpack ordered arrays
        cached_batches = d_dict["cached_batches"]
        all_imgs, all_tgts, all_has, all_texts, all_prompts, all_gts = [], [], [], [], [], []
        for b in cached_batches:
            all_imgs.append(b["img_emb"])
            all_tgts.append(b["tgt_embs"])
            all_has.append(b["has_emb"])
            all_texts.append(b["text_feat_fixed"])
            all_prompts.extend(b["prompts"])
            all_gts.append(b["gt"])
        
        cat_imgs = torch.cat(all_imgs, dim=0)[:N_eval]
        cat_tgts = torch.cat(all_tgts, dim=0)[:N_eval]
        cat_has = torch.cat(all_has, dim=0)[:N_eval]
        cat_texts = torch.cat(all_texts, dim=0)[:N_eval]
        sub_prompts = all_prompts[:N_eval]
        cat_gt = torch.cat(all_gts, dim=0)[:N_eval]
        
        # Compute priors with CleanMetaNet
        t_prompt_all = d_dict["t_prompt"][:N_eval].to(device)
        v_qformer_all = d_dict["v_qformer"][:N_eval].to(device)
        with torch.no_grad():
            w_b_all, _, _, _, _, yc_b_all = meta_net(t_prompt_all, v_qformer_all)
            w_cpu = w_b_all.cpu()
            y_cos_np = yc_b_all.cpu().numpy()
        
        y_ret_4 = d_dict["y_aspect_ret_ae50"][:N_eval]
        s1_np = d_dict["S1_pt_gen"][:N_eval].numpy()
        y_ret_gated_np = (w_cpu * y_ret_4).sum(dim=-1).numpy()
        y_mg4_np = (1.0 - ALPHA_COS) * y_ret_gated_np + ALPHA_COS * y_cos_np
        y_prior_np = 0.50 * s1_np + 0.50 * y_mg4_np

        sample_dicts = []
        for idx in range(N_eval):
            pr = str(sub_prompts[idx])
            tok_p = model.model.tokenizer(
                [pr], return_tensors="pt", padding=True, truncation=True, max_length=128
            )
            q_atts = torch.ones((1, 32), dtype=torch.long)
            mm_mask = torch.cat([q_atts, tok_p.attention_mask], dim=1)
            
            sample_dicts.append({
                "idx": idx,
                "img_emb": cat_imgs[idx : idx + 1],
                "input_ids": tok_p.input_ids,
                "mm_mask": mm_mask,
                "tgt_embs": cat_tgts[idx : idx + 1],
                "has_emb": cat_has[idx : idx + 1],
                "text_feat_fixed": cat_texts[idx : idx + 1],
                "w_b": w_cpu[idx : idx + 1],
                "y_inloop": torch.tensor([y_prior_np[idx]], dtype=torch.float32),
                "t_prompt": t_prompt_all[idx : idx + 1],
                "gt": cat_gt[idx].item(),
            })

        full_json_results[ds_name] = {}

        for st in tta_steps_list:
            t_start = time.time()
            J_y, J_aspect, scores = extract_jacobians_for_dataset(model, meta_net, sample_dicts, st, device)
            elapsed = time.time() - t_start

            # Compute SVD metrics
            m_y = compute_spectral_metrics(J_y)
            m_asp = compute_spectral_metrics(J_aspect)

            print(f"  Step T={st:2d} ({elapsed:.1f}s): "
                  f"J_y [N={m_y['num_samples']}, D={m_y['feature_dim']}] | "
                  f"erank={m_y['erank']:.2f} | srank={m_y['srank']:.2f} | "
                  f"kappa={m_y['condition_number']:.2e} | Top-1 energy={m_y['spectral_energy_top1']*100:.1f}% | "
                  f"J_aspect erank={m_asp['erank']:.2f}", flush=True)

            summary_records.append({
                "dataset": ds_name,
                "step": st,
                "num_samples": m_y["num_samples"],
                "jacobian_type": "scalar_MOS_J_y",
                "erank": m_y["erank"],
                "srank": m_y["srank"],
                "condition_number": m_y["condition_number"],
                "spectral_energy_top1_pct": m_y["spectral_energy_top1"] * 100.0,
                "spectral_energy_top5_pct": m_y["spectral_energy_top5"] * 100.0,
                "sigma_max": m_y["sigma_max"],
                "sigma_min": m_y["sigma_min"],
                "elapsed_sec": round(elapsed, 2),
            })
            summary_records.append({
                "dataset": ds_name,
                "step": st,
                "num_samples": m_asp["num_samples"],
                "jacobian_type": "4aspect_J_aspect",
                "erank": m_asp["erank"],
                "srank": m_asp["srank"],
                "condition_number": m_asp["condition_number"],
                "spectral_energy_top1_pct": m_asp["spectral_energy_top1"] * 100.0,
                "spectral_energy_top5_pct": m_asp["spectral_energy_top5"] * 100.0,
                "sigma_max": m_asp["sigma_max"],
                "sigma_min": m_asp["sigma_min"],
                "elapsed_sec": round(elapsed, 2),
            })

            # Record top singular values for CSV
            for r_idx, s_val in enumerate(m_y["singular_values"][:20]):
                detailed_singular_values.append({
                    "dataset": ds_name,
                    "step": st,
                    "jacobian_type": "scalar_MOS_J_y",
                    "singular_rank": r_idx + 1,
                    "singular_value": float(s_val),
                    "normalized_weight": float(s_val / (np.sum(m_y["singular_values"]) + 1e-12)),
                })

            full_json_results[ds_name][f"step_{st}"] = {
                "scalar_MOS_J_y": m_y,
                "4aspect_J_aspect": m_asp,
            }

    # Save CSV outputs
    df_sum = pd.DataFrame(summary_records)
    out_sum_csv = os.path.join(RESULTS_DIR, "probe1_jacobian_spectrum_summary.csv")
    df_sum.to_csv(out_sum_csv, index=False)
    print(f"\n✓ Saved summary to: {out_sum_csv}", flush=True)

    df_sing = pd.DataFrame(detailed_singular_values)
    out_sing_csv = os.path.join(RESULTS_DIR, "probe1_jacobian_singular_values.csv")
    df_sing.to_csv(out_sing_csv, index=False)
    print(f"✓ Saved singular values to: {out_sing_csv}", flush=True)

    out_json = os.path.join(RESULTS_DIR, "probe1_jacobian_spectrum.json")
    with open(out_json, "w") as f:
        json.dump(full_json_results, f, indent=2)
    print(f"✓ Saved JSON results to: {out_json}", flush=True)
    print("==================================================================================", flush=True)
    print("[Probe 1 Complete]", flush=True)
    print("==================================================================================", flush=True)


if __name__ == "__main__":
    main()
