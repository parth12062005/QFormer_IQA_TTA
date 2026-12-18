#!/home/ovais/miniconda/envs/qwen_vl/bin/python
"""
Probe 4: Counterfactual Visual-Token Permutation Test (V_perm)
Empirical Diagnostic Probe for Theory Council (worker_1)

Mathematical Foundation:
  To refute the skeptic hypothesis that the Q-Former is 'visually blind' or driven solely by
  text prompt priors, we evaluate the system under 4 visual token conditions:
    1. V_{orig} in R^{B x 257 x 1408}: unmodified ViT image token representation.
    2. V_{perm}: CLS token (j=0) preserved; spatial patch tokens j in {1..256} randomly shuffled
       via a uniform permutation pi in S_{256}. This destroys 2D spatial coherence, geometry,
       anatomy, and local artifacts while preserving the exact marginal feature distribution.
    3. V_{noise}: visual tokens replaced with Gaussian noise N(mu_V, sigma_V^2) matching the
       empirical mean and variance of V.
    4. V_{zero}: visual token obliteration (V = 0).

  For each condition, we evaluate:
    - Predicted scalar MOS: y_hat (zero-shot and adapted at T=5)
    - Score divergence: Delta MOS = |y_hat_{orig} - y_hat_{cf}|
    - TTA Objective loss: L_{TTA}
    - Correlation with human Mean Opinion Scores: SRCC and PLCC
    - Statistical hypothesis testing:
        * Paired two-tailed Student's t-test (t-statistic, p-value)
        * Wilcoxon signed-rank test (W-statistic, p-value)
        * Effect size (Cohen's d)

Evaluated on N = 100 samples each across:
  - AGHI-QA (severe human anatomy/facial distortion domain)
  - Q-Eval (severe rendering and structural artifact domain)
  - EvalMI-Val (in-distribution control)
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
from scipy import stats
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/scratch")
_orig_argv = list(sys.argv)
sys.argv = [sys.argv[0]]
from run_full_test_5seed_prompt_coherent_tta import (
    LightweightL10OnlyMeanPoolQFormer,
    compute_weighted_aux_cosine_loss,
    compute_srcc_plcc,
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


def create_counterfactual_tokens(v_orig, mode="perm", seed=42):
    """
    Constructs counterfactual visual tokens:
      - 'orig': unmodified
      - 'perm': spatial permutation of patches 1..256 (preserves CLS token 0)
      - 'noise': Gaussian noise matching mean and variance
      - 'zero': complete zero obliteration
    """
    v_cf = v_orig.clone()
    B, N_tokens, D = v_cf.shape

    if mode == "orig":
        return v_cf

    elif mode == "perm":
        rng = np.random.RandomState(seed)
        perm_idx = rng.permutation(N_tokens - 1) + 1  # 1..256 permuted
        for b in range(B):
            v_cf[b, 1:, :] = v_orig[b, perm_idx, :]
        return v_cf

    elif mode == "noise":
        mu = v_orig.mean()
        std = v_orig.std()
        torch.manual_seed(seed)
        noise = torch.randn_like(v_orig) * std + mu
        return noise

    elif mode == "zero":
        return torch.zeros_like(v_orig)

    else:
        raise ValueError(f"Unknown counterfactual mode: {mode}")


def evaluate_condition_single(model, meta_net, s_dict, v_tokens, tta_steps, device, lr=1e-3):
    """
    Evaluates scalar MOS prediction and TTA loss for a given visual token input.
    If tta_steps > 0, adapts query_tokens for tta_steps before predicting.
    """
    q_snap = model.model.query_tokens.detach().clone()
    input_ids = s_dict["input_ids"].to(device)
    mm_mask = s_dict["mm_mask"].to(device)
    tgt_embs = s_dict["tgt_embs"].to(device)
    has_emb = s_dict["has_emb"].to(device)
    text_feat_fixed = s_dict["text_feat_fixed"].to(device)
    w_b = s_dict["w_b"].to(device)
    y_inloop = s_dict["y_inloop"].to(device)
    tp_b = s_dict["t_prompt"].to(device)
    img_emb = v_tokens.to(device)

    # 1. Zero-shot forward pass & loss
    with torch.no_grad():
        out0 = model.forward_cached_batch(
            img_emb, input_ids, mm_mask, need_l10=True, need_itc=True
        )
        pred_zs = out0["pred_mm"].item()
        loss_d10 = compute_weighted_aux_cosine_loss(out0["pred_embs_l10"], tgt_embs, has_emb, w_b)
        mm_norm = F.normalize(out0["mm_proj"], dim=-1)
        loss_itc = (1.0 - (mm_norm * text_feat_fixed).sum(dim=-1)).mean()
        loss_pri = F.mse_loss(out0["pred_mm"], y_inloop)
        v_qf_live = F.normalize(out0["mm_mean"], dim=-1)
        _, _, _, _, _, y_cos_live = meta_net(tp_b, v_qf_live)
        loss_cos = F.mse_loss(y_cos_live, y_inloop)
        loss_0 = (1.00 * loss_d10 + 0.20 * loss_itc + 0.40 * loss_pri + 0.15 * loss_cos).item()

    # 2. Adaptation if tta_steps > 0
    pred_tta = pred_zs
    loss_tta = loss_0
    if tta_steps > 0:
        model.model.query_tokens.requires_grad_(True)
        optimizer = torch.optim.AdamW([model.model.query_tokens], lr=lr)
        for s in range(tta_steps):
            optimizer.zero_grad()
            out = model.forward_cached_batch(
                img_emb, input_ids, mm_mask, need_l10=True, need_itc=True
            )
            l_d10 = compute_weighted_aux_cosine_loss(out["pred_embs_l10"], tgt_embs, has_emb, w_b)
            m_norm = F.normalize(out["mm_proj"], dim=-1)
            l_itc = (1.0 - (m_norm * text_feat_fixed).sum(dim=-1)).mean()
            l_pri = F.mse_loss(out["pred_mm"], y_inloop.detach())
            v_qf = F.normalize(out["mm_mean"], dim=-1)
            _, _, _, _, _, y_c = meta_net(tp_b, v_qf)
            l_cos = F.mse_loss(y_c, y_inloop.detach())
            l_tot = 1.00 * l_d10 + 0.20 * l_itc + 0.40 * l_pri + 0.15 * l_cos
            l_tot.backward()
            optimizer.step()

        with torch.no_grad():
            out_end = model.forward_cached_batch(
                img_emb, input_ids, mm_mask, need_l10=True, need_itc=True
            )
            pred_tta = out_end["pred_mm"].item()
            l_d10 = compute_weighted_aux_cosine_loss(out_end["pred_embs_l10"], tgt_embs, has_emb, w_b)
            m_norm = F.normalize(out_end["mm_proj"], dim=-1)
            l_itc = (1.0 - (m_norm * text_feat_fixed).sum(dim=-1)).mean()
            l_pri = F.mse_loss(out_end["pred_mm"], y_inloop)
            v_qf = F.normalize(out_end["mm_mean"], dim=-1)
            _, _, _, _, _, y_c = meta_net(tp_b, v_qf)
            l_cos = F.mse_loss(y_c, y_inloop)
            loss_tta = (1.00 * l_d10 + 0.20 * l_itc + 0.40 * l_pri + 0.15 * l_cos).item()

    # Reset
    model.model.query_tokens.data.copy_(q_snap)

    return {
        "pred_zs": pred_zs,
        "pred_tta": pred_tta,
        "loss_0": loss_0,
        "loss_tta": loss_tta,
    }


def compute_paired_stats(orig_arr, cf_arr):
    """Computes paired t-test, Wilcoxon signed-rank test, Cohen's d, and mean delta."""
    diff = cf_arr - orig_arr
    abs_diff = np.abs(diff)
    mean_abs_delta = float(np.mean(abs_diff))
    mean_delta = float(np.mean(diff))
    std_delta = float(np.std(diff, ddof=1)) + 1e-12

    # Paired t-test
    t_res = stats.ttest_rel(cf_arr, orig_arr)
    t_stat, t_pval = float(t_res.statistic), float(t_res.pvalue)

    # Wilcoxon signed-rank test
    try:
        w_res = stats.wilcoxon(cf_arr, orig_arr)
        w_stat, w_pval = float(w_res.statistic), float(w_res.pvalue)
    except Exception:
        w_stat, w_pval = np.nan, np.nan

    # Cohen's d (effect size for paired samples)
    cohens_d = float(mean_delta / std_delta)

    return {
        "mean_abs_delta": mean_abs_delta,
        "mean_signed_delta": mean_delta,
        "std_delta": std_delta,
        "t_statistic": t_stat,
        "t_pvalue": t_pval,
        "wilcoxon_stat": w_stat,
        "wilcoxon_pvalue": w_pval,
        "cohens_d": cohens_d,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--num_samples", type=int, default=100, help="Number of samples per dataset for probe")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device(args.device)
    print(f"==================================================================================", flush=True)
    print(f"[Probe 4] Counterfactual Visual-Token Permutation Probe (Device: {device})", flush=True)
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

    conditions = ["orig", "perm", "noise", "zero"]
    per_sample_records = []
    summary_records = []
    full_json_results = {}

    for ds_name, d_dict in datasets_to_probe:
        print(f"\n----------------------------------------------------------------------------------", flush=True)
        print(f">>> Evaluating Counterfactual Probes on: {ds_name} (Total items = {len(d_dict['df'])})", flush=True)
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
        cat_gt = torch.cat(all_gts, dim=0)[:N_eval].numpy()
        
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
                "gt": cat_gt[idx],
            })

        # Storage for results per condition: {cond: {"pred_zs": [], "pred_tta": [], "loss_0": [], "loss_tta": []}}
        cond_results = {c: {"pred_zs": [], "pred_tta": [], "loss_0": [], "loss_tta": []} for c in conditions}

        t0_ds = time.time()
        for idx, s_dict in enumerate(sample_dicts):
            v_orig = s_dict["img_emb"]
            
            for cond in conditions:
                v_cf = create_counterfactual_tokens(v_orig, mode=cond, seed=args.seed + idx)
                res = evaluate_condition_single(model, meta_net, s_dict, v_cf, tta_steps=5, device=device)
                cond_results[cond]["pred_zs"].append(res["pred_zs"])
                cond_results[cond]["pred_tta"].append(res["pred_tta"])
                cond_results[cond]["loss_0"].append(res["loss_0"])
                cond_results[cond]["loss_tta"].append(res["loss_tta"])

                per_sample_records.append({
                    "dataset": ds_name,
                    "sample_idx": idx,
                    "condition": cond,
                    "gt_score": float(cat_gt[idx]),
                    "pred_zs": round(res["pred_zs"], 5),
                    "pred_tta_step5": round(res["pred_tta"], 5),
                    "loss_step0": round(res["loss_0"], 5),
                    "loss_step5": round(res["loss_tta"], 5),
                })

        elapsed_ds = time.time() - t0_ds
        print(f"  Completed {N_eval} samples across 4 conditions in {elapsed_ds:.1f}s.", flush=True)

        full_json_results[ds_name] = {}

        # Convert to numpy arrays
        y_gt = cat_gt
        zs_orig = np.array(cond_results["orig"]["pred_zs"])
        tta_orig = np.array(cond_results["orig"]["pred_tta"])
        loss0_orig = np.array(cond_results["orig"]["loss_0"])

        orig_srcc, orig_plcc = compute_srcc_plcc(zs_orig, y_gt)
        orig_tta_srcc, orig_tta_plcc = compute_srcc_plcc(tta_orig, y_gt)

        print(f"\n  [Ground Truth Benchmark] N={N_eval}:")
        print(f"    Original Zero-Shot : SRCC = {orig_srcc:.4f} | PLCC = {orig_plcc:.4f} | Mean Loss = {loss0_orig.mean():.4f}")
        print(f"    Original Step 5 TTA: SRCC = {orig_tta_srcc:.4f} | PLCC = {orig_tta_plcc:.4f}")

        for cond in conditions:
            zs_c = np.array(cond_results[cond]["pred_zs"])
            tta_c = np.array(cond_results[cond]["pred_tta"])
            l0_c = np.array(cond_results[cond]["loss_0"])
            ltta_c = np.array(cond_results[cond]["loss_tta"])

            srcc_c, plcc_c = compute_srcc_plcc(zs_c, y_gt)
            p_stats_zs = compute_paired_stats(zs_orig, zs_c)
            p_stats_tta = compute_paired_stats(tta_orig, tta_c)
            loss_diff = float(np.mean(l0_c - loss0_orig))

            print(f"\n  Condition [{cond.upper()}]:")
            print(f"    ZS SRCC/PLCC       : {srcc_c:.4f} / {plcc_c:.4f} (Delta SRCC = {srcc_c - orig_srcc:+.4f})")
            print(f"    Delta MOS (Mean|D|): {p_stats_zs['mean_abs_delta']:.4f} ± {p_stats_zs['std_delta']:.4f}")
            print(f"    Paired t-test      : t = {p_stats_zs['t_statistic']:.3f}, p = {p_stats_zs['t_pvalue']:.2e}")
            print(f"    Wilcoxon p-value   : p = {p_stats_zs['wilcoxon_pvalue']:.2e}")
            print(f"    Cohen's d          : d = {p_stats_zs['cohens_d']:.3f}")
            print(f"    Delta Loss Step 0  : {loss_diff:+.4f} (Orig: {loss0_orig.mean():.4f} -> {l0_c.mean():.4f})")

            summary_records.append({
                "dataset": ds_name,
                "condition": cond,
                "num_samples": N_eval,
                "srcc": round(float(srcc_c), 4),
                "plcc": round(float(plcc_c), 4),
                "delta_srcc_vs_orig": round(float(srcc_c - orig_srcc), 4),
                "delta_plcc_vs_orig": round(float(plcc_c - orig_plcc), 4),
                "mean_abs_delta_mos": round(p_stats_zs["mean_abs_delta"], 4),
                "mean_signed_delta_mos": round(p_stats_zs["mean_signed_delta"], 4),
                "t_statistic": round(p_stats_zs["t_statistic"], 4),
                "t_pvalue": p_stats_zs["t_pvalue"],
                "wilcoxon_pvalue": p_stats_zs["wilcoxon_pvalue"],
                "cohens_d": round(p_stats_zs["cohens_d"], 4),
                "mean_loss_step0": round(float(np.mean(l0_c)), 5),
                "delta_loss_vs_orig": round(loss_diff, 5),
                "statistically_significant_p001": bool(p_stats_zs["t_pvalue"] < 0.001),
            })

            full_json_results[ds_name][cond] = {
                "srcc": float(srcc_c),
                "plcc": float(plcc_c),
                "delta_srcc": float(srcc_c - orig_srcc),
                "mean_abs_delta_mos": p_stats_zs["mean_abs_delta"],
                "paired_t_test": {
                    "statistic": p_stats_zs["t_statistic"],
                    "pvalue": p_stats_zs["t_pvalue"],
                },
                "wilcoxon": {
                    "statistic": p_stats_zs["wilcoxon_stat"],
                    "pvalue": p_stats_zs["wilcoxon_pvalue"],
                },
                "cohens_d": p_stats_zs["cohens_d"],
                "mean_loss_step0": float(np.mean(l0_c)),
                "delta_loss_vs_orig": loss_diff,
            }

    # Save CSV outputs
    df_sample = pd.DataFrame(per_sample_records)
    out_samp_csv = os.path.join(RESULTS_DIR, "probe4_counterfactual_per_sample.csv")
    df_sample.to_csv(out_samp_csv, index=False)
    print(f"\n✓ Saved per-sample CSV to: {out_samp_csv}", flush=True)

    df_sum = pd.DataFrame(summary_records)
    out_sum_csv = os.path.join(RESULTS_DIR, "probe4_counterfactual_summary.csv")
    df_sum.to_csv(out_sum_csv, index=False)
    print(f"✓ Saved summary CSV to: {out_sum_csv}", flush=True)

    out_json = os.path.join(RESULTS_DIR, "probe4_counterfactual_permutation.json")
    with open(out_json, "w") as f:
        json.dump(full_json_results, f, indent=2)
    print(f"✓ Saved JSON results to: {out_json}", flush=True)
    print("==================================================================================", flush=True)
    print("[Probe 4 Complete]", flush=True)
    print("==================================================================================", flush=True)


if __name__ == "__main__":
    main()
