#!/home/ovais/miniconda/envs/qwen_vl/bin/python
"""
Probe 3: Directional vs. Radial Gradient and Weight Update Decomposition
Empirical Diagnostic Probe for Theory Council (worker_1)

Mathematical Foundation:
  Let theta_0 be the initial parameter vector at t = 0, and theta_t be the adapted vector at step t.
  Weight update vector: Delta theta_t = theta_t - theta_0.
  Instantaneous gradient at step t: g_t = grad_theta L_t.

  Decomposition Metrics:
  1. Radial Scaling Ratio:
       R(t) = ||theta_t||_2 / ||theta_0||_2
     (R = 1.0 indicates exact conservation of parameter norm / sphere preservation).
  2. Directional Cosine Alignment:
       cos(theta_t, theta_0) = <theta_t, theta_0> / (||theta_t||_2 * ||theta_0||_2)
  3. Geodesic Angular Shift on the Sphere:
       alpha(t) = arccos( clamp(cos(theta_t, theta_0), -1, 1) ) * 180 / pi  (in degrees)
  4. Relative Update Magnitude:
       delta_rel(t) = ||Delta theta_t||_2 / ||theta_0||_2
  5. Gradient Orthogonality & Tangential Decomposition:
       Let u_r = theta_{t-1} / ||theta_{t-1}||_2 be the radial unit vector.
       Radial gradient component:      g_r = <g_t, u_r>
       Tangential gradient vector:    g_tau = g_t - g_r * u_r
       Radial fraction:               |g_r| / ||g_t||_2
       Tangential fraction:           ||g_tau||_2 / ||g_t||_2

  Decomposed separately across 3 parameter groups:
    (a) Query tokens (`query_tokens`, 24,576 parameters)
    (b) Q-Former LayerNorm weights (`ln.weight`, mean_ln + BertLayerNorms)
    (c) Q-Former LayerNorm biases (`ln.bias`, mean_ln + BertLayerNorms)

Evaluated across steps t in {1, 2, 5, 10, 15, 20} on EvalMI-Val, AGHI-QA, and Q-Eval.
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
import torch.nn as nn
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


def collect_param_group_tensors(model):
    """
    Returns flattened parameter tensors for:
      1. 'query_tokens': model.model.query_tokens
      2. 'ln_weights': all LayerNorm weights in mean_ln and Q-Former BERT
      3. 'ln_biases': all LayerNorm biases in mean_ln and Q-Former BERT
    """
    q_vec = model.model.query_tokens.view(-1)
    
    ln_w_list = [model.mean_ln.weight.view(-1)]
    ln_b_list = [model.mean_ln.bias.view(-1)]
    
    for name, mod in model.model.Qformer.bert.named_modules():
        if isinstance(mod, nn.LayerNorm) or "LayerNorm" in mod.__class__.__name__:
            if hasattr(mod, "weight") and mod.weight is not None:
                ln_w_list.append(mod.weight.view(-1))
            if hasattr(mod, "bias") and mod.bias is not None:
                ln_b_list.append(mod.bias.view(-1))
                
    ln_w_vec = torch.cat(ln_w_list, dim=0)
    ln_b_vec = torch.cat(ln_b_list, dim=0)
    
    return {
        "query_tokens": q_vec,
        "ln_weights": ln_w_vec,
        "ln_biases": ln_b_vec,
    }


def collect_param_group_grads(model):
    """Returns flattened gradient vectors for the 3 parameter groups."""
    q_grad = model.model.query_tokens.grad.view(-1) if model.model.query_tokens.grad is not None else torch.zeros_like(model.model.query_tokens.view(-1))
    
    ln_w_list = []
    ln_b_list = []
    
    w_g = model.mean_ln.weight.grad
    b_g = model.mean_ln.bias.grad
    ln_w_list.append(w_g.view(-1) if w_g is not None else torch.zeros_like(model.mean_ln.weight.view(-1)))
    ln_b_list.append(b_g.view(-1) if b_g is not None else torch.zeros_like(model.mean_ln.bias.view(-1)))
    
    for name, mod in model.model.Qformer.bert.named_modules():
        if isinstance(mod, nn.LayerNorm) or "LayerNorm" in mod.__class__.__name__:
            if hasattr(mod, "weight") and mod.weight is not None:
                wg = mod.weight.grad
                ln_w_list.append(wg.view(-1) if wg is not None else torch.zeros_like(mod.weight.view(-1)))
            if hasattr(mod, "bias") and mod.bias is not None:
                bg = mod.bias.grad
                ln_b_list.append(bg.view(-1) if bg is not None else torch.zeros_like(mod.bias.view(-1)))
                
    ln_w_grad = torch.cat(ln_w_list, dim=0)
    ln_b_grad = torch.cat(ln_b_list, dim=0)
    
    return {
        "query_tokens": q_grad,
        "ln_weights": ln_w_grad,
        "ln_biases": ln_b_grad,
    }


def compute_decomposition_stats(theta_0, theta_t, g_t=None):
    """
    Computes:
      - norm(theta_0), norm(theta_t), norm(delta_theta)
      - radial_scaling = norm(theta_t) / norm(theta_0)
      - cosine_alignment = <theta_t, theta_0> / (norm(theta_t) * norm(theta_0))
      - angular_shift_deg = arccos(cos) * 180 / pi
      - relative_update_norm = norm(delta_theta) / norm(theta_0)
      - radial vs tangential gradient decomposition (if g_t is provided)
    """
    eps = 1e-12
    t0 = theta_0.double()
    tt = theta_t.double()
    delta = tt - t0

    norm_0 = torch.norm(t0).item()
    norm_t = torch.norm(tt).item()
    norm_delta = torch.norm(delta).item()

    radial_scaling = norm_t / max(norm_0, eps)
    dot = torch.dot(tt, t0).item()
    cos_sim = dot / (norm_t * norm_0 + eps)
    cos_sim = max(-1.0, min(1.0, cos_sim))
    angle_deg = np.arccos(cos_sim) * 180.0 / np.pi
    rel_update = norm_delta / max(norm_0, eps)

    stats = {
        "norm_0": float(norm_0),
        "norm_t": float(norm_t),
        "norm_delta": float(norm_delta),
        "radial_scaling": float(radial_scaling),
        "radial_drift_pct": float((radial_scaling - 1.0) * 100.0),
        "cos_sim_vs_0": float(cos_sim),
        "angle_deg": float(angle_deg),
        "rel_update_norm": float(rel_update),
        "rad_grad_frac": 0.0,
        "tan_grad_frac": 1.0,
    }

    if g_t is not None and torch.norm(g_t) > eps:
        g = g_t.double()
        norm_g = torch.norm(g).item()
        u_r = tt / max(norm_t, eps)
        g_r = torch.dot(g, u_r).item()
        g_tau_norm = np.sqrt(max(0.0, norm_g**2 - g_r**2))

        stats["rad_grad_frac"] = float(abs(g_r) / norm_g)
        stats["tan_grad_frac"] = float(g_tau_norm / norm_g)

    return stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--num_samples", type=int, default=64, help="Number of samples per dataset for probe")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device(args.device)
    print(f"==================================================================================", flush=True)
    print(f"[Probe 3] Directional vs. Radial Gradient and Weight Update Probe (Device: {device})", flush=True)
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

    # Capture initial parameter snapshots
    param_groups_0 = collect_param_group_tensors(model)
    param_group_sizes = {k: v.numel() for k, v in param_groups_0.items()}
    print(f"✓ Parameter Groups: {param_group_sizes}", flush=True)

    # 2. Load bundle datasets
    print("Loading dataset bundle from evalmi_cross_metagate_bundle.pt...", flush=True)
    bundle = torch.load(BUNDLE_PT, map_location="cpu", weights_only=False)
    
    datasets_to_probe = [
        ("EvalMI-Val (In-Dist)", bundle["val_data"]),
        ("AGHI-QA (Human OOD)", bundle["aghi_data"]),
        ("Q-Eval (Artifact OOD)", bundle["qeval_data"]),
    ]

    eval_steps = [1, 2, 5, 10, 15, 20]
    trajectory_records = []
    summary_records = []
    full_json_results = {}

    # We evaluate two regimes:
    # 1. Canonical 'query_only' adaptation (24,576 parameters, LayerNorms frozen)
    # 2. Joint 'query_plus_ln' adaptation (evaluating LayerNorm dynamics under gradient descent)
    regimes = ["query_only", "query_plus_ln"]

    for regime in regimes:
        print(f"\n==================================================================================", flush=True)
        print(f">>> Evaluating Parameter Adaptation Regime: [{regime.upper()}]", flush=True)
        print(f"==================================================================================", flush=True)
        full_json_results[regime] = {}

        for ds_name, d_dict in datasets_to_probe:
            print(f"\n--- Dataset: {ds_name} ---", flush=True)
            N_avail = len(d_dict["df"])
            N_eval = min(args.num_samples, N_avail)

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

            # Full snapshot of model parameters to reset cleanly
            full_sd_base = {k: v.detach().clone() for k, v in model.state_dict().items()}
            theta_0_groups = {k: v.detach().clone().cpu() for k, v in param_groups_0.items()}

            # Tracking across samples: step -> group -> list of stat dicts
            step_group_stats = {st: {grp: [] for grp in ["query_tokens", "ln_weights", "ln_biases"]} for st in eval_steps}

            t0_run = time.time()
            for idx, s_dict in enumerate(sample_dicts):
                # Reset model to base snapshot
                model.load_state_dict(full_sd_base)
                
                # Configure trainable parameters according to regime
                for p in model.parameters():
                    p.requires_grad_(False)
                
                trainable_params = []
                model.model.query_tokens.requires_grad_(True)
                trainable_params.append(model.model.query_tokens)

                if regime == "query_plus_ln":
                    model.mean_ln.weight.requires_grad_(True)
                    model.mean_ln.bias.requires_grad_(True)
                    trainable_params.extend([model.mean_ln.weight, model.mean_ln.bias])
                    for name, mod in model.model.Qformer.bert.named_modules():
                        if isinstance(mod, nn.LayerNorm) or "LayerNorm" in mod.__class__.__name__:
                            if hasattr(mod, "weight") and mod.weight is not None:
                                mod.weight.requires_grad_(True)
                                trainable_params.append(mod.weight)
                            if hasattr(mod, "bias") and mod.bias is not None:
                                mod.bias.requires_grad_(True)
                                trainable_params.append(mod.bias)

                optimizer = torch.optim.AdamW(trainable_params, lr=1e-3)
                max_step = max(eval_steps)

                img_emb = s_dict["img_emb"].to(device)
                input_ids = s_dict["input_ids"].to(device)
                mm_mask = s_dict["mm_mask"].to(device)
                tgt_embs = s_dict["tgt_embs"].to(device)
                has_emb = s_dict["has_emb"].to(device)
                text_feat_fixed = s_dict["text_feat_fixed"].to(device)
                w_b = s_dict["w_b"].to(device)
                y_inloop = s_dict["y_inloop"].to(device)
                tp_b = s_dict["t_prompt"].to(device)

                for st in range(1, max_step + 1):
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

                    if st in eval_steps:
                        cur_grads = collect_param_group_grads(model)
                        cur_params = collect_param_group_tensors(model)
                        for grp in ["query_tokens", "ln_weights", "ln_biases"]:
                            s_dec = compute_decomposition_stats(
                                theta_0_groups[grp], cur_params[grp].cpu(), cur_grads[grp].cpu()
                            )
                            step_group_stats[st][grp].append(s_dec)

                    optimizer.step()

            # Restore clean base state
            model.load_state_dict(full_sd_base)
            elapsed_ds = time.time() - t0_run

            full_json_results[regime][ds_name] = {}

            # Summarize metrics across samples
            for st in eval_steps:
                full_json_results[regime][ds_name][f"step_{st}"] = {}
                for grp in ["query_tokens", "ln_weights", "ln_biases"]:
                    stat_list = step_group_stats[st][grp]
                    if len(stat_list) == 0:
                        continue
                    keys = stat_list[0].keys()
                    avg_s = {k: float(np.mean([x[k] for x in stat_list])) for k in keys}
                    std_s = {k: float(np.std([x[k] for x in stat_list])) for k in keys}

                    full_json_results[regime][ds_name][f"step_{st}"][grp] = {
                        "mean": avg_s,
                        "std": std_s,
                    }

                    trajectory_records.append({
                        "regime": regime,
                        "dataset": ds_name,
                        "step": st,
                        "param_group": grp,
                        "param_count": param_group_sizes[grp],
                        "radial_scaling": round(avg_s["radial_scaling"], 6),
                        "radial_drift_pct": round(avg_s["radial_drift_pct"], 4),
                        "cos_sim_vs_0": round(avg_s["cos_sim_vs_0"], 6),
                        "angle_deg": round(avg_s["angle_deg"], 4),
                        "rel_update_norm": round(avg_s["rel_update_norm"], 6),
                        "rad_grad_frac": round(avg_s["rad_grad_frac"], 4),
                        "tan_grad_frac": round(avg_s["tan_grad_frac"], 4),
                    })

                q_s = full_json_results[regime][ds_name][f"step_{st}"]["query_tokens"]["mean"]
                print(f"  [{regime}] Step {st:2d}: "
                      f"||theta_t||/||theta_0|| = {q_s['radial_scaling']:.5f} (drift = {q_s['radial_drift_pct']:+.3f}%) | "
                      f"cos(theta_t, theta_0) = {q_s['cos_sim_vs_0']:.6f} | "
                      f"angle = {q_s['angle_deg']:.2f}° | "
                      f"rel_upd = {q_s['rel_update_norm']*100:.2f}% | "
                      f"tan_frac = {q_s['tan_grad_frac']*100:.1f}%", flush=True)

            # Summary record at optimal Step 5
            q5 = full_json_results[regime][ds_name]["step_5"]["query_tokens"]["mean"]
            summary_records.append({
                "regime": regime,
                "dataset": ds_name,
                "step_5_radial_scaling": round(q5["radial_scaling"], 6),
                "step_5_radial_drift_pct": round(q5["radial_drift_pct"], 4),
                "step_5_cosine_alignment": round(q5["cos_sim_vs_0"], 6),
                "step_5_angular_shift_deg": round(q5["angle_deg"], 4),
                "step_5_rel_update_pct": round(q5["rel_update_norm"] * 100.0, 3),
                "step_5_tangential_grad_pct": round(q5["tan_grad_frac"] * 100.0, 2),
                "step_5_radial_grad_pct": round(q5["rad_grad_frac"] * 100.0, 2),
            })

    # Save CSV outputs
    df_traj = pd.DataFrame(trajectory_records)
    out_traj_csv = os.path.join(RESULTS_DIR, "probe3_gradient_trajectory.csv")
    df_traj.to_csv(out_traj_csv, index=False)
    print(f"\n✓ Saved gradient trajectory to: {out_traj_csv}", flush=True)

    df_sum = pd.DataFrame(summary_records)
    out_sum_csv = os.path.join(RESULTS_DIR, "probe3_gradient_decomposition_summary.csv")
    df_sum.to_csv(out_sum_csv, index=False)
    print(f"✓ Saved summary CSV to: {out_sum_csv}", flush=True)

    out_json = os.path.join(RESULTS_DIR, "probe3_gradient_decomposition.json")
    with open(out_json, "w") as f:
        json.dump(full_json_results, f, indent=2)
    print(f"✓ Saved JSON results to: {out_json}", flush=True)
    print("==================================================================================", flush=True)
    print("[Probe 3 Complete]", flush=True)
    print("==================================================================================", flush=True)


if __name__ == "__main__":
    main()
