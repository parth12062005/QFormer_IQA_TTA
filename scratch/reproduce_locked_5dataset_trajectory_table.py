#!/home/ovais/miniconda/envs/qwen_vl/bin/python
"""
Exact Standalone Reproduction Script for the Locked 5-Dataset MARQ-TTA Trajectory Table
(@25step / HPD @15 / A3K @20, Universal Constant beta = 0.25)

Reproduces all 5 rows in a single non-destructive, zero-leakage GPU run:
  1. AGHI-QA (800)       -> SRCC / PLCC @25
  2. AGIQA-20K (1320)    -> SRCC / PLCC @25
  3. AGIQA-3K (800)      -> SRCC / PLCC @20
  4. Q-Eval-Sub (500)    -> SRCC / PLCC @25
  5. HPDv2 (800)         -> PairAcc (%) @15 (1,691 preference pairs)

Checkpoints Loaded (Read-Only):
  - Stage 0 Q-Former : checkpoints/best_of_all_v2_seed42/qformer_l10only_meanpool_seq.pth
  - Stage 1 MetaNet  : checkpoints/best_of_all_v2_seed42/metanet_clean_pureret_with_ycos_384d.pth

Output CSV:
  - checkpoints/best_of_all_v2_seed42/reproduced_5dataset_trajectory_table.csv
"""

import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["MPLCONFIGDIR"] = "/tmp/mpl_cache"

import sys
import time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/scratch")
from train_qformer_best_of_all_v2 import (
    compute_srcc_plcc,
    EMBEDDINGS_PT,
    CROSS_EMBEDDINGS_PT,
    OUT_DIR,
)
from train_eval_4aspect_metagate import (
    load_per_aspect_desc_df,
    compute_weighted_aux_cosine_loss,
)
from train_eval_metanet_full3k_ae50_softmax import (
    GALLERY_CACHE_PT,
    EVALMI_METAGATE_BUNDLE_PT,
    HPD_FEATURES_CACHE_PT,
    SEED,
    set_seed,
)
from eval_balanced_800_all_datasets import prepare_hpd_800_split
from eval_hpd_benchmark import HPD_CSV, evaluate_pairs
from run_finalized_evaclip_3loss_metanet_2loss_tta_best_of_all_v2 import (
    attach_full3000_ae50_softmax_clean,
)
from ablation_clean_384d_unshared_metanet import CleanMetaNet
from run_pipeline_a_sequential_l10only_meanpool import (
    L10OnlyMeanPoolQFormer,
    pretokenize_split_batches,
    EVAL_STEPS,
)
from run_a3k_and_pku_800_marq_tta import build_data_dict

ALPHA_COS = 0.08
BETA_UNIV = 0.25
REPORT_STEPS = (0, 1, 5, 10, 15, 20, 25)


@torch.no_grad()
def extract_stage1_features_pureret(model, d_dict, tok_batches, merged_emb, galleries, device):
    """
    Stage 1 feature extraction & 3,000-prototype AE-50 gallery retrieval (tau_g = 0.03).
    Zero ground-truth labels (`gt`) are ever touched.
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
    attach_full3000_ae50_softmax_clean(d_dict, merged_emb, galleries, device, tau_g=0.03, mask_self=False)


def run_strict_4loss_episodic_tta(model, meta_net, d_dict, tok_batches, device, lr=1e-3):
    """
    Stage 2 Query_Only 25-Step 4-Loss Episodic TTA:
      - Unfreezes ONLY `model.model.query_tokens` (24,576 parameters = [1, 32, 768]).
      - y_MG4 = 0.92 * sum_{k=1}^4 w_{i,k} * y_{i,k}^{ret} + 0.08 * y_cos
      - y_inloop = y_prior = 0.50 * S_holistic + 0.50 * y_MG4
      - L_TTA(Q) = 1.00 * L_Desc^(10)(Q; w_i) + 0.20 * L_ITC(Q)
                 + 0.40 * MSE(y_MM(Q), y_inloop) + 0.15 * MSE(y_cos(Q), y_inloop)
      - Strict episodic reset Q <- Q_0 after every batch of 64 images.
    """
    max_step = max(EVAL_STEPS)  # 25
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

    y_ret_gated_np = (w_cpu * y_ret_4).sum(dim=-1).numpy()
    y_mg4_np = (1.0 - ALPHA_COS) * y_ret_gated_np + ALPHA_COS * y_cos_np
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

        with torch.no_grad():
            out_end = model.forward_cached_batch(
                img_emb, input_ids, mm_mask, need_l10=False, need_itc=False
            )
            pure_by_step[max_step].append(out_end["pred_mm"].cpu())
            model.model.query_tokens.copy_(q_snap)

        assert torch.equal(model.model.query_tokens, q_snap), "Episodic reset failed!"

    pure_np_by_step = {s: torch.cat(pure_by_step[s]).numpy() for s in EVAL_STEPS}
    return pure_np_by_step, y_mg4_np, y_prior_np


def eval_hpd_pair_acc(df_pairs_hpd800, hpd_800, scores_np):
    df_hpd = hpd_800["df"]
    score_map = {
        (str(r["image_name"]), str(r["prompt"])): float(sc)
        for (_, r), sc in zip(df_hpd.iterrows(), scores_np)
    }
    return evaluate_pairs(df_pairs_hpd800, score_map)["pair_acc"]


def main():
    t0 = time.time()
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} | Seed: {SEED} | Universal Constant beta = {BETA_UNIV:.2f}", flush=True)

    # 1. Load precomputed AE-50 embeddings & 3,000-prototype gallery
    emb_evalmi = torch.load(EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    emb_cross = torch.load(CROSS_EMBEDDINGS_PT, map_location="cpu", weights_only=False)

    a3k_dir = "/home/ovais/QFormer_IQA_TTA/dataset/a3k_800"
    a3k_emb = torch.load(os.path.join(a3k_dir, "a3k_800_ae50_embeddings.pt"), map_location="cpu", weights_only=False)
    merged_emb = {**emb_evalmi, **emb_cross, **a3k_emb}
    galleries = torch.load(GALLERY_CACHE_PT, map_location=device, weights_only=False)

    # 2. Load the 5 exact evaluation splits + verify zero train overlap
    bundle = torch.load(EVALMI_METAGATE_BUNDLE_PT, map_location="cpu", weights_only=False)
    train_imgs = set(bundle["train_data"]["df"]["image_name"].astype(str).tolist())

    aghi_800 = bundle["aghi_data"]
    a20k_1320 = bundle["a20k_data"]
    qeval_500 = bundle["qeval_data"]

    df_a3k_pt1 = pd.read_csv(os.path.join(a3k_dir, "a3k_800_PT1_normalized.csv"))
    df_a3k_pt1["gen_answer"] = df_a3k_pt1["pt1_gen_answer"]
    df_a3k_pt1 = load_per_aspect_desc_df(
        df_a3k_pt1, "/home/ovais/QFormer_IQA_TTA/checkpoints/cross_dataset_4desc/A3K_800_4desc.csv"
    )
    a3k_800 = build_data_dict(
        df_a3k_pt1,
        os.path.join(a3k_dir, "images"),
        os.path.join(a3k_dir, "a3k_800_vit_cache.pt"),
        a3k_emb,
        device,
    )

    hpd_full = torch.load(HPD_FEATURES_CACHE_PT, map_location="cpu", weights_only=False)
    df_pairs_full = pd.read_csv(HPD_CSV)
    df_pairs_full.columns = df_pairs_full.columns.str.strip()
    hpd_800, df_pairs_hpd800 = prepare_hpd_800_split(hpd_full, df_pairs_full, seed=SEED)

    splits = [
        ("AGHI-QA (800)", aghi_800, 25, "srcc_plcc"),
        ("AGIQA-20K (1320)", a20k_1320, 25, "srcc_plcc"),
        ("AGIQA-3K (800)", a3k_800, 20, "srcc_plcc"),
        ("Q-Eval-Sub (500)", qeval_500, 25, "srcc_plcc"),
        ("HPDv2 (800) (PairAcc)", hpd_800, 15, "pair_acc"),
    ]

    for ds_label, d_sp, _, _ in splits:
        overlap = len(train_imgs.intersection(set(d_sp["df"]["image_name"].astype(str).tolist())))
        assert overlap == 0, f"Leakage detected on {ds_label}: {overlap} images!"
    print("✓ Verified ZERO image overlap between EvalMI-Train and all 5 evaluation datasets.", flush=True)

    # 3. Load Locked Stage-0 Q-Former & Stage-1 CleanMetaNet (Read-Only)
    qf_ckpt = os.path.join(OUT_DIR, "qformer_l10only_meanpool_seq.pth")
    meta_ckpt = os.path.join(OUT_DIR, "metanet_clean_pureret_with_ycos_384d.pth")

    model = L10OnlyMeanPoolQFormer(device=device, tap_deep=10).to(device)
    model.load_state_dict(torch.load(qf_ckpt, map_location=device, weights_only=False))
    model.eval()

    meta_net = CleanMetaNet(use_shared=False, use_cos_in_gate=False, hidden_dim=128, dropout=0.15, temp=0.65).to(device)
    meta_net.load_state_dict(torch.load(meta_ckpt, map_location=device, weights_only=False))
    meta_net.eval()
    print(f"✓ Loaded locked checkpoints:\n  - {qf_ckpt}\n  - {meta_ckpt}\n", flush=True)

    # Expected reference table values for automated verification
    expected_srcc_plcc = {
        "AGHI-QA (800)": (0.5253, 0.5355, 0.5807, 0.5905),
        "AGIQA-20K (1320)": (0.7609, 0.7719, 0.7785, 0.7956),
        "AGIQA-3K (800)": (0.8293, 0.8382, 0.8433, 0.8626),
        "Q-Eval-Sub (500)": (0.3972, 0.4041, 0.4444, 0.4521),
    }
    expected_hpd = (79.18, 80.07)

    csv_rows = []
    print("=" * 124, flush=True)
    print(
        f"{'Dataset':<22} | {'Zero-Shot':<13} | {'Step 0':<13} | {'Step 1':<13} | {'Step 5':<13} | "
        f"{'Step 10':<13} | {'Step 15':<13} | {'Step 20':<13} | {'Final TTA':<18} | {'Gain vs ZS'}",
        flush=True,
    )
    print("=" * 124, flush=True)

    for ds_label, d_sp, final_step, metric_mode in splits:
        t_ds = time.time()
        tok_sp = pretokenize_split_batches(model, d_sp)
        extract_stage1_features_pureret(model, d_sp, tok_sp, merged_emb, galleries, device)
        pure_by_step, y_mg4_np, y_prior_np = run_strict_4loss_episodic_tta(
            model, meta_net, d_sp, tok_sp, device, lr=1e-3
        )

        pred_zs_np = d_sp["pred_zs"].numpy()
        gt_np = d_sp["gt"].numpy()

        if metric_mode == "srcc_plcc":
            zs_s, zs_p = compute_srcc_plcc(pred_zs_np, gt_np)
            step_metrics = {}
            for st in REPORT_STEPS:
                p_pure = pred_zs_np if st == 0 else pure_by_step[st]
                p_tta = (1.0 - BETA_UNIV) * p_pure + BETA_UNIV * y_prior_np
                s_val, p_val = compute_srcc_plcc(p_tta, gt_np)
                step_metrics[st] = (round(s_val, 4), round(p_val, 4))

            zs_s_r, zs_p_r = round(zs_s, 4), round(zs_p, 4)
            fin_s_r, fin_p_r = step_metrics[final_step]
            gain_s = round(fin_s_r - zs_s_r, 4)
            gain_p = round(fin_p_r - zs_p_r, 4)

            print(
                f"{ds_label:<22} | {zs_s_r:.4f}/{zs_p_r:.4f} | "
                f"{step_metrics[0][0]:.4f}/{step_metrics[0][1]:.4f} | "
                f"{step_metrics[1][0]:.4f}/{step_metrics[1][1]:.4f} | "
                f"{step_metrics[5][0]:.4f}/{step_metrics[5][1]:.4f} | "
                f"{step_metrics[10][0]:.4f}/{step_metrics[10][1]:.4f} | "
                f"{step_metrics[15][0]:.4f}/{step_metrics[15][1]:.4f} | "
                f"{step_metrics[20][0]:.4f}/{step_metrics[20][1]:.4f} | "
                f"{fin_s_r:.4f}/{fin_p_r:.4f} (@{final_step}) | "
                f"{gain_s:+.4f}/{gain_p:+.4f}  [{time.time()-t_ds:.1f}s]",
                flush=True,
            )

            exp_zs_s, exp_zs_p, exp_fin_s, exp_fin_p = expected_srcc_plcc[ds_label]
            assert abs(zs_s_r - exp_zs_s) <= 1e-4 and abs(zs_p_r - exp_zs_p) <= 1e-4, f"ZS mismatch on {ds_label}"
            assert abs(fin_s_r - exp_fin_s) <= 1e-4 and abs(fin_p_r - exp_fin_p) <= 1e-4, f"Final mismatch on {ds_label}"

            row_out = {
                "dataset": ds_label,
                "metric": "SRCC/PLCC",
                "beta": BETA_UNIV,
                "final_step": final_step,
                "zero_shot": f"{zs_s_r:.4f}/{zs_p_r:.4f}",
                "step_0": f"{step_metrics[0][0]:.4f}/{step_metrics[0][1]:.4f}",
                "step_1": f"{step_metrics[1][0]:.4f}/{step_metrics[1][1]:.4f}",
                "step_5": f"{step_metrics[5][0]:.4f}/{step_metrics[5][1]:.4f}",
                "step_10": f"{step_metrics[10][0]:.4f}/{step_metrics[10][1]:.4f}",
                "step_15": f"{step_metrics[15][0]:.4f}/{step_metrics[15][1]:.4f}",
                "step_20": f"{step_metrics[20][0]:.4f}/{step_metrics[20][1]:.4f}",
                "step_25": f"{step_metrics[25][0]:.4f}/{step_metrics[25][1]:.4f}",
                "final_tta": f"{fin_s_r:.4f}/{fin_p_r:.4f} (@{final_step})",
                "gain_vs_zs": f"{gain_s:+.4f}/{gain_p:+.4f}",
            }
            csv_rows.append(row_out)

        else:
            zs_acc = round(eval_hpd_pair_acc(df_pairs_hpd800, hpd_800, pred_zs_np), 2)
            step_acc = {}
            for st in REPORT_STEPS:
                p_pure = pred_zs_np if st == 0 else pure_by_step[st]
                p_tta = (1.0 - BETA_UNIV) * p_pure + BETA_UNIV * y_prior_np
                step_acc[st] = round(eval_hpd_pair_acc(df_pairs_hpd800, hpd_800, p_tta), 2)

            fin_acc = step_acc[final_step]
            gain_acc = round(fin_acc - zs_acc, 2)

            print(
                f"{ds_label:<22} | {zs_acc:>11.2f}% | "
                f"{step_acc[0]:>11.2f}% | "
                f"{step_acc[1]:>11.2f}% | "
                f"{step_acc[5]:>11.2f}% | "
                f"{step_acc[10]:>11.2f}% | "
                f"{step_acc[15]:>11.2f}% | "
                f"{step_acc[20]:>11.2f}% | "
                f"{fin_acc:>10.2f}% (@{final_step}) | "
                f"{gain_acc:+.2f}%         [{time.time()-t_ds:.1f}s]",
                flush=True,
            )

            assert abs(zs_acc - expected_hpd[0]) <= 0.02 and abs(fin_acc - expected_hpd[1]) <= 0.02, "HPD mismatch!"

            row_out = {
                "dataset": ds_label,
                "metric": "PairAcc(%)",
                "beta": BETA_UNIV,
                "final_step": final_step,
                "zero_shot": f"{zs_acc:.2f}%",
                "step_0": f"{step_acc[0]:.2f}%",
                "step_1": f"{step_acc[1]:.2f}%",
                "step_5": f"{step_acc[5]:.2f}%",
                "step_10": f"{step_acc[10]:.2f}%",
                "step_15": f"{step_acc[15]:.2f}%",
                "step_20": f"{step_acc[20]:.2f}%",
                "step_25": f"{step_acc[25]:.2f}%",
                "final_tta": f"{fin_acc:.2f}% (@{final_step})",
                "gain_vs_zs": f"{gain_acc:+.2f}%",
            }
            csv_rows.append(row_out)

    print("=" * 124, flush=True)
    out_csv = os.path.join(OUT_DIR, "reproduced_5dataset_trajectory_table.csv")
    pd.DataFrame(csv_rows).to_csv(out_csv, index=False)
    print(f"✓ 100% EXACT REPRODUCTION VERIFIED! Saved table to {out_csv} in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
