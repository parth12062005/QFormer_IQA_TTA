#!/home/ovais/miniconda/envs/qwen_vl/bin/python
"""
Probe 2: Cross-Attention Shift & Spatial Attention Entropy (H_attn)
Empirical Diagnostic Probe for Theory Council (worker_1)

Mathematical Foundation:
  In Q-Former BERT, each layer contains a cross-attention module where 32 query tokens
  attend to 257 visual tokens (1 CLS token + 256 spatial image patches arranged in a 16x16 grid).
  Let A_{i, j}^{(l)} in [0, 1] be the attention probability from query i in {1..32} to visual token
  j in {0..256} at layer l (averaged across 12 attention heads), such that sum_{j=0}^{256} A_{i, j}^{(l)} = 1.

  Metrics:
  1. Total Spatial Attention Entropy:
       H_{total}(A_i) = - sum_{j=0}^{256} A_{i, j} ln(A_{i, j} + 1e-12)
     Theoretical max = ln(257) = 5.549 (uniform diffusion).
  2. Patch-Only Spatial Entropy (renormalized over the 256 spatial patches):
       p_{i, j}^{patch} = A_{i, j} / sum_{k=1}^{256} A_{i, k}
       H_{patch}(A_i) = - sum_{j=1}^{256} p_{i, j}^{patch} ln(p_{i, j}^{patch} + 1e-12)
     Theoretical max = ln(256) = 5.545.
  3. Spatial Gini Sparsity Coefficient over 256 patches:
       Gini = sum_{a=1}^{256} sum_{b=1}^{256} |p_a - p_b| / (2 * 256 * sum_a p_a)
  4. Cross-Attention Shift / Alignment from Initial State (t=0 to t):
       CosineSim(A_i^{(0)}, A_i^{(t)}) = <A_i^{(0)}, A_i^{(t)}> / (||A_i^{(0)}||_2 ||A_i^{(t)}||_2)
       Total Variation Distance:
       D_{TV}(A_i^{(0)}, A_i^{(t)}) = 0.5 * sum_{j=0}^{256} |A_{i, j}^{(0)} - A_{i, j}^{(t)}|
  5. CLS vs Patch Attention Allocation:
       W_{CLS} = A_{i, 0},   W_{patch} = sum_{j=1}^{256} A_{i, j}

Evaluated at steps t in {0, 1, 5, 10, 15, 20} across:
  - AGHI-QA (severe OOD human/defect domain)
  - Q-Eval (severe OOD artifact domain)
  - EvalMI-Val (in-distribution control)
At Layer 4 (early/intermediate grounding) and Layer 10 (deep tapped representation).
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


def compute_gini(p_arr):
    """Calculates Gini coefficient of a 1D probability distribution array."""
    p = np.sort(np.asarray(p_arr, dtype=np.float64).flatten())
    n = len(p)
    if n <= 1 or np.sum(p) <= 0:
        return 0.0
    index = np.arange(1, n + 1)
    return float((2.0 * np.sum(index * p) / (n * np.sum(p))) - (n + 1.0) / n)


def extract_cross_attentions(model, sample_dict, device, layers=(4, 8)):
    """
    Runs forward pass with output_attentions=True and extracts cross-attention
    matrices for the specified layer indices (0-indexed: layer 4 = L5 intermediate, layer 8 = L9 deep).
    Returns dict mapping layer_idx to [32, 257] numpy array (averaged over 12 heads).
    """
    img_emb = sample_dict["img_emb"].to(device)
    input_ids = sample_dict["input_ids"].to(device)
    mm_mask = sample_dict["mm_mask"].to(device)
    B = img_emb.size(0)
    img_atts = torch.ones(img_emb.size()[:-1], dtype=torch.long, device=device)
    query_tokens = model.model.query_tokens.expand(B, -1, -1)

    with torch.no_grad():
        out = model.model.Qformer.bert(
            input_ids,
            query_embeds=query_tokens,
            attention_mask=mm_mask,
            encoder_hidden_states=img_emb,
            encoder_attention_mask=img_atts,
            output_attentions=True,
            return_dict=True,
        )

    # out.cross_attentions is a tuple of 12 tensors: each [B, 12, 32, 257]
    cross_layer_dict = {}
    for l_idx in layers:
        # shape [B, 12, 32, 257] -> mean over heads -> [B, 32, 257] -> sample 0: [32, 257]
        attn_l = out.cross_attentions[l_idx][0].mean(dim=0).cpu().numpy()
        cross_layer_dict[l_idx] = attn_l

    return cross_layer_dict


def compute_attention_metrics(attn_t, attn_0=None):
    """
    Computes spatial entropy, patch entropy, Gini, TV distance, and cosine similarity.
    attn_t: [32, 257] numpy array
    attn_0: [32, 257] initial attention at t=0 (optional)
    """
    eps = 1e-12
    # 1. Total entropy per query
    H_tot = -np.sum(attn_t * np.log(attn_t + eps), axis=1) # [32]
    
    # 2. Patch-only entropy (tokens 1..256)
    patches = attn_t[:, 1:] # [32, 256]
    patch_sum = np.sum(patches, axis=1, keepdims=True) + eps
    p_norm = patches / patch_sum
    H_patch = -np.sum(p_norm * np.log(p_norm + eps), axis=1) # [32]

    # 3. Allocation
    cls_weight = attn_t[:, 0] # [32]
    patch_weight = np.sum(patches, axis=1) # [32]

    # 4. Gini coefficient over patches
    ginis = [compute_gini(p_norm[i]) for i in range(32)]

    # 5. Shift metrics vs t=0 if available
    cos_sims, tv_dists = [], []
    if attn_0 is not None:
        for i in range(32):
            v0 = attn_0[i]
            vt = attn_t[i]
            norm0 = np.linalg.norm(v0)
            normt = np.linalg.norm(vt)
            c = float(np.dot(v0, vt) / (norm0 * normt + eps)) if norm0 > 0 and normt > 0 else 1.0
            tv = float(0.5 * np.sum(np.abs(v0 - vt)))
            cos_sims.append(c)
            tv_dists.append(tv)
    else:
        cos_sims = [1.0] * 32
        tv_dists = [0.0] * 32

    return {
        "H_total_mean": float(np.mean(H_tot)),
        "H_total_std": float(np.std(H_tot)),
        "H_patch_mean": float(np.mean(H_patch)),
        "H_patch_std": float(np.std(H_patch)),
        "cls_weight_mean": float(np.mean(cls_weight)),
        "patch_weight_mean": float(np.mean(patch_weight)),
        "gini_mean": float(np.mean(ginis)),
        "cos_sim_vs_0_mean": float(np.mean(cos_sims)),
        "tv_dist_vs_0_mean": float(np.mean(tv_dists)),
    }


def adapt_instance_step(model, meta_net, sample_dict, device, optimizer):
    """Executes a single TTA gradient step on query_tokens."""
    img_emb = sample_dict["img_emb"].to(device)
    input_ids = sample_dict["input_ids"].to(device)
    mm_mask = sample_dict["mm_mask"].to(device)
    tgt_embs = sample_dict["tgt_embs"].to(device)
    has_emb = sample_dict["has_emb"].to(device)
    text_feat_fixed = sample_dict["text_feat_fixed"].to(device)
    w_b = sample_dict["w_b"].to(device)
    y_inloop = sample_dict["y_inloop"].to(device)
    tp_b = sample_dict["t_prompt"].to(device)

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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--num_samples", type=int, default=64, help="Number of samples per dataset for probe")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device(args.device)
    print(f"==================================================================================", flush=True)
    print(f"[Probe 2] Cross-Attention Shift & Spatial Attention Entropy Probe (Device: {device})", flush=True)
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
        ("AGHI-QA (Human OOD)", bundle["aghi_data"]),
        ("Q-Eval (Artifact OOD)", bundle["qeval_data"]),
        ("EvalMI-Val (In-Dist)", bundle["val_data"]),
    ]

    tta_steps_eval = [0, 1, 5, 10, 15, 20]
    target_layers = [(4, "Layer_5_Intermediate"), (8, "Layer_9_Deep")]

    trajectory_records = []
    summary_records = []
    full_json_results = {}

    for ds_name, d_dict in datasets_to_probe:
        print(f"\n----------------------------------------------------------------------------------", flush=True)
        print(f">>> Evaluating Cross-Attention on Dataset: {ds_name} (Total items = {len(d_dict['df'])})", flush=True)
        print(f"----------------------------------------------------------------------------------", flush=True)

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

        q_snap = model.model.query_tokens.detach().clone()
        max_step = max(tta_steps_eval)

        # Storage for attention matrices across samples and steps:
        # per sample: layer -> step -> [32, 257]
        sample_layer_step_attns = {idx: {l_idx: {} for l_idx, _ in target_layers} for idx in range(N_eval)}

        t0_ds = time.time()
        for idx, s_dict in enumerate(sample_dicts):
            # Reset query tokens for each test instance
            model.model.query_tokens.data.copy_(q_snap)
            model.model.query_tokens.requires_grad_(True)
            optimizer = torch.optim.AdamW([model.model.query_tokens], lr=1e-3)

            # Step 0 capture
            attn_step0 = extract_cross_attentions(model, s_dict, device, layers=[l for l, _ in target_layers])
            for l_idx, _ in target_layers:
                sample_layer_step_attns[idx][l_idx][0] = attn_step0[l_idx]

            # Step 1..max_step
            for step_cur in range(1, max_step + 1):
                adapt_instance_step(model, meta_net, s_dict, device, optimizer)
                if step_cur in tta_steps_eval:
                    attn_step_k = extract_cross_attentions(model, s_dict, device, layers=[l for l, _ in target_layers])
                    for l_idx, _ in target_layers:
                        sample_layer_step_attns[idx][l_idx][step_cur] = attn_step_k[l_idx]

        model.model.query_tokens.data.copy_(q_snap)
        elapsed_ds = time.time() - t0_ds
        print(f"  Completed all {N_eval} sample adaptation trajectories in {elapsed_ds:.1f}s.", flush=True)

        full_json_results[ds_name] = {}

        # Aggregate across samples for each layer and step
        for l_idx, l_name in target_layers:
            full_json_results[ds_name][l_name] = {}
            for st in tta_steps_eval:
                metric_list = []
                for idx in range(N_eval):
                    a_t = sample_layer_step_attns[idx][l_idx][st]
                    a_0 = sample_layer_step_attns[idx][l_idx][0]
                    m = compute_attention_metrics(a_t, a_0)
                    metric_list.append(m)

                # Compute mean and std across samples
                avg_m = {k: float(np.mean([m[k] for m in metric_list])) for k in metric_list[0]}
                std_m = {k: float(np.std([m[k] for m in metric_list])) for k in metric_list[0]}

                print(f"  [{l_name}] Step {st:2d}: "
                      f"H_total = {avg_m['H_total_mean']:.4f}±{std_m['H_total_mean']:.4f} | "
                      f"H_patch = {avg_m['H_patch_mean']:.4f}±{std_m['H_patch_mean']:.4f} | "
                      f"Patch Wt = {avg_m['patch_weight_mean']:.3f} | "
                      f"Gini = {avg_m['gini_mean']:.4f} | "
                      f"CosSim(0, t) = {avg_m['cos_sim_vs_0_mean']:.4f} | "
                      f"TV = {avg_m['tv_dist_vs_0_mean']:.4f}", flush=True)

                row_traj = {
                    "dataset": ds_name,
                    "layer": l_name,
                    "step": st,
                    "num_samples": N_eval,
                    "H_total_mean": round(avg_m["H_total_mean"], 4),
                    "H_total_std": round(std_m["H_total_mean"], 4),
                    "H_patch_mean": round(avg_m["H_patch_mean"], 4),
                    "H_patch_std": round(std_m["H_patch_mean"], 4),
                    "patch_weight_mean": round(avg_m["patch_weight_mean"], 4),
                    "cls_weight_mean": round(avg_m["cls_weight_mean"], 4),
                    "gini_mean": round(avg_m["gini_mean"], 4),
                    "cos_sim_vs_0_mean": round(avg_m["cos_sim_vs_0_mean"], 4),
                    "tv_dist_vs_0_mean": round(avg_m["tv_dist_vs_0_mean"], 4),
                }
                trajectory_records.append(row_traj)
                full_json_results[ds_name][l_name][f"step_{st}"] = {
                    "mean": avg_m,
                    "std": std_m,
                }

            # Summary row (Step 0 vs Step 5 vs Step 20)
            m0 = full_json_results[ds_name][l_name]["step_0"]["mean"]
            m5 = full_json_results[ds_name][l_name]["step_5"]["mean"]
            m20 = full_json_results[ds_name][l_name]["step_20"]["mean"]
            summary_records.append({
                "dataset": ds_name,
                "layer": l_name,
                "H_total_step0": round(m0["H_total_mean"], 4),
                "H_total_step5": round(m5["H_total_mean"], 4),
                "H_total_step20": round(m20["H_total_mean"], 4),
                "delta_H_total_step5": round(m5["H_total_mean"] - m0["H_total_mean"], 4),
                "H_patch_step0": round(m0["H_patch_mean"], 4),
                "H_patch_step5": round(m5["H_patch_mean"], 4),
                "delta_H_patch_step5": round(m5["H_patch_mean"] - m0["H_patch_mean"], 4),
                "patch_weight_step0": round(m0["patch_weight_mean"], 4),
                "patch_weight_step5": round(m5["patch_weight_mean"], 4),
                "gini_step0": round(m0["gini_mean"], 4),
                "gini_step5": round(m5["gini_mean"], 4),
                "cos_sim_step5_vs_0": round(m5["cos_sim_vs_0_mean"], 4),
                "tv_dist_step5_vs_0": round(m5["tv_dist_vs_0_mean"], 4),
            })

    # Save CSV outputs
    df_traj = pd.DataFrame(trajectory_records)
    out_traj_csv = os.path.join(RESULTS_DIR, "probe2_cross_attention_trajectory.csv")
    df_traj.to_csv(out_traj_csv, index=False)
    print(f"\n✓ Saved trajectory CSV to: {out_traj_csv}", flush=True)

    df_sum = pd.DataFrame(summary_records)
    out_sum_csv = os.path.join(RESULTS_DIR, "probe2_cross_attention_entropy_summary.csv")
    df_sum.to_csv(out_sum_csv, index=False)
    print(f"✓ Saved summary CSV to: {out_sum_csv}", flush=True)

    out_json = os.path.join(RESULTS_DIR, "probe2_cross_attention_entropy.json")
    with open(out_json, "w") as f:
        json.dump(full_json_results, f, indent=2)
    print(f"✓ Saved JSON results to: {out_json}", flush=True)
    print("==================================================================================", flush=True)
    print("[Probe 2 Complete]", flush=True)
    print("==================================================================================", flush=True)


if __name__ == "__main__":
    main()
