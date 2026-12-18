#!/home/ovais/miniconda/envs/qwen_vl/bin/python
"""
Exact Slide-16 5-Dataset Pipeline + 5-Seed Prompt-Coherent Evaluation of `09_Desc50_Plus_Cos128`
(`1.00 * L_Desc50 + 0.15 * L_Cos128`, dropping L_ITC and L_PriorMSE)
================================================================================================
Part A: Exact Slide-16 Sequential Pipeline (`reproduce_locked_5dataset_trajectory_table.py`)
  - Checkpoints: `qformer_l10only_meanpool_seq.pth` + `metanet_clean_pureret_with_ycos_384d.pth`
  - Evaluates all 5 datasets (`AGHI-QA (800)`, `AGIQA-20K (1320)`, `AGIQA-3K (800)`, `Q-Eval-Sub (500)`, `HPDv2 (800)`)
  - Compares `00_Full_4Loss`, `09_Desc50_Plus_Cos128`, `05_Only_Desc50`, `08_Only_Cos128`, `02_LOO_NoITC`, `03_LOO_NoPriorMSE`
    at Steps `0, 1, 5, 10, 15, 20, 25` (both Blended beta=0.25 and Pure beta=0.00).

Part B: 5-Seed (`Seeds = [42, 43, 44, 45, 46]`) Prompt-Coherent Evaluation of `09_Desc50_Plus_Cos128`
  - Appends `09_Desc50_Plus_Cos128` directly into `stage2_tta_5seeds_raw.csv` and updates
    `stage2_tta_5seeds_loo_and_single_summary.csv`.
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
from ablation_clean_384d_unshared_metanet import CleanMetaNet
from run_pipeline_a_sequential_l10only_meanpool import (
    pretokenize_split_batches,
    EVAL_STEPS,
)
from run_a3k_and_pku_800_marq_tta import build_data_dict
from reproduce_locked_5dataset_trajectory_table import (
    extract_stage1_features_pureret,
    eval_hpd_pair_acc,
)
from run_full_test_5seed_prompt_coherent_tta import (
    LightweightL10OnlyMeanPoolQFormer,
    prepare_ordered_cache_arrays,
    build_prompt_coherent_batches,
    extract_stage1_features_pureret_full,
    eval_hpd_metrics_safe,
)
from run_5seed_loo_and_single_loss_ablations import (
    run_stage2_loss_variant_tta,
    SEED_CKPT_DIR,
    ABL_OUT_DIR,
    SEEDS,
)

ALPHA_COS = 0.08
BETA_UNIV = 0.25
REPORT_STEPS = (0, 1, 5, 10, 15, 20, 25)

SLIDE16_VARIANTS = [
    ("00_Full_4Loss",         1.00, 0.20, 0.40, 0.15),
    ("09_Desc50_Plus_Cos128", 1.00, 0.00, 0.00, 0.15),
    ("02_LOO_NoITC",          1.00, 0.00, 0.40, 0.15),
    ("03_LOO_NoPriorMSE",     1.00, 0.20, 0.00, 0.15),
    ("05_Only_Desc50",        1.00, 0.00, 0.00, 0.00),
    ("08_Only_Cos128",        0.00, 0.00, 0.00, 0.15),
]


def run_slide16_sequential_variant_tta(
    model, meta_net, d_dict, tok_batches, w_d10, w_itc, w_pri, w_cos, device, lr=1e-3
):
    max_step = max(EVAL_STEPS)  # 25
    need_l10 = w_d10 > 0.0
    need_itc = w_itc > 0.0

    for p in meta_net.parameters():
        p.requires_grad_(False)
    meta_net.eval()

    for p in model.parameters():
        p.requires_grad_(False)
    model.model.query_tokens.requires_grad_(True)
    model.eval()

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
        tgt_embs = b["tgt_embs"].to(device, non_blocking=True) if need_l10 else None
        has_emb = b["has_emb"].to(device, non_blocking=True) if need_l10 else None
        text_feat_fixed = b["text_feat_fixed"].to(device, non_blocking=True) if need_itc else None

        w_b = w_cpu[idxs_cpu].to(device, non_blocking=True) if need_l10 else None
        y_inloop = y_inloop_t[idxs_cpu].to(device, non_blocking=True) if (w_pri > 0.0 or w_cos > 0.0) else None
        tp_b = t_prompt_all[idxs_cpu].to(device, non_blocking=True) if w_cos > 0.0 else None

        optimizer = torch.optim.AdamW(tta_params, lr=lr)
        for s in range(1, max_step + 1):
            optimizer.zero_grad()
            out = model.forward_cached_batch(
                img_emb, input_ids, mm_mask, need_l10=need_l10, need_itc=need_itc
            )
            pred_mm = out["pred_mm"]

            if (s - 1) in EVAL_STEPS:
                pure_by_step[s - 1].append(pred_mm.detach().cpu())

            loss = 0.0
            if w_d10 > 0.0:
                loss = loss + w_d10 * compute_weighted_aux_cosine_loss(
                    out["pred_embs_l10"], tgt_embs, has_emb, w_b
                )
            if w_itc > 0.0:
                mm_norm = F.normalize(out["mm_proj"], dim=-1)
                loss = loss + w_itc * (1.0 - (mm_norm * text_feat_fixed).sum(dim=-1)).mean()
            if w_pri > 0.0:
                loss = loss + w_pri * F.mse_loss(pred_mm, y_inloop.detach())
            if w_cos > 0.0:
                v_qf_live = F.normalize(out["mm_mean"], dim=-1)
                _, _, _, _, _, y_cos_live = meta_net(tp_b, v_qf_live)
                loss = loss + w_cos * F.mse_loss(y_cos_live, y_inloop.detach())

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


def main():
    t0 = time.time()
    set_seed(SEED)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("=" * 125, flush=True)
    print(f"SLIDE-16 5-DATASET PIPELINE: `09_Desc50_Plus_Cos128` (1.00*L_Desc50 + 0.15*L_Cos128) | {device}", flush=True)
    print("=" * 125, flush=True)

    emb_evalmi = torch.load(EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    emb_cross = torch.load(CROSS_EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    a3k_dir = "/home/ovais/QFormer_IQA_TTA/dataset/a3k_800"
    a3k_emb = torch.load(os.path.join(a3k_dir, "a3k_800_ae50_embeddings.pt"), map_location="cpu", weights_only=False)
    merged_emb = {**emb_evalmi, **emb_cross, **a3k_emb}
    galleries = torch.load(GALLERY_CACHE_PT, map_location=device, weights_only=False)

    bundle = torch.load(EVALMI_METAGATE_BUNDLE_PT, map_location="cpu", weights_only=False)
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
    del hpd_full

    splits = [
        ("AGHI-QA (800)", aghi_800, 25, "srcc_plcc"),
        ("AGIQA-20K (1320)", a20k_1320, 25, "srcc_plcc"),
        ("AGIQA-3K (800)", a3k_800, 20, "srcc_plcc"),
        ("Q-Eval-Sub (500)", qeval_500, 25, "srcc_plcc"),
        ("HPDv2 (800) (PairAcc)", hpd_800, 15, "pair_acc"),
    ]

    qf_ckpt = os.path.join(OUT_DIR, "qformer_l10only_meanpool_seq.pth")
    meta_ckpt = os.path.join(OUT_DIR, "metanet_clean_pureret_with_ycos_384d.pth")

    model = LightweightL10OnlyMeanPoolQFormer(device=device, tap_deep=10).to(device)
    model.load_state_dict(torch.load(qf_ckpt, map_location=device, weights_only=False))
    model.eval()

    meta_net = CleanMetaNet(use_shared=False, use_cos_in_gate=False, hidden_dim=128, dropout=0.15, temp=0.65).to(device)
    meta_net.load_state_dict(torch.load(meta_ckpt, map_location=device, weights_only=False))
    meta_net.eval()

    # ==============================================================================================
    # PART A: Exact Slide-16 Sequential 5-Dataset Trajectory Table
    # ==============================================================================================
    print("\n" + "=" * 125, flush=True)
    print("PART A: EXACT SLIDE-16 5-DATASET TRAJECTORY COMPARISON (`00_Full_4Loss` vs `09_Desc50_Plus_Cos128` vs LOO/Single)", flush=True)
    print("=" * 125, flush=True)

    seq_rows = []
    for ds_label, d_sp, final_step, metric_mode in splits:
        tok_sp = pretokenize_split_batches(model, d_sp)
        extract_stage1_features_pureret(model, d_sp, tok_sp, merged_emb, galleries, device)
        pred_zs_np = d_sp["pred_zs"].numpy()
        gt_np = d_sp["gt"].numpy()

        print(f"\n>>> Dataset: {ds_label} (Final Step = @{final_step})", flush=True)
        print(
            f"{'Variant':<24} | {'Mode':<9} | {'Zero-Shot':<13} | {'Step 0':<13} | {'Step 1':<13} | "
            f"{'Step 5':<13} | {'Step 10':<13} | {'Step 15':<13} | {'Step 20':<13} | {'Step 25':<13} | {'Final (@'+str(final_step)+')':<13} | {'Gain vs ZS'}",
            flush=True,
        )
        print("-" * 185, flush=True)

        for v_name, wd10, witc, wpri, wcos in SLIDE16_VARIANTS:
            pure_by_step, y_mg4_np, y_prior_np = run_slide16_sequential_variant_tta(
                model, meta_net, d_sp, tok_sp, wd10, witc, wpri, wcos, device, lr=1e-3
            )

            if metric_mode == "srcc_plcc":
                zs_s, zs_p = compute_srcc_plcc(pred_zs_np, gt_np)
                zs_s_r, zs_p_r = round(zs_s, 4), round(zs_p, 4)

                for mode_tag, beta_val in [("Blend.25", BETA_UNIV), ("Pure.00", 0.00)]:
                    step_metrics = {}
                    for st in REPORT_STEPS:
                        p_pure = pred_zs_np if st == 0 else pure_by_step[st]
                        p_tta = (1.0 - beta_val) * p_pure + beta_val * y_prior_np
                        s_val, p_val = compute_srcc_plcc(p_tta, gt_np)
                        step_metrics[st] = (round(s_val, 4), round(p_val, 4))

                    fin_s_r, fin_p_r = step_metrics[final_step]
                    gain_s = round(fin_s_r - zs_s_r, 4)
                    gain_p = round(fin_p_r - zs_p_r, 4)

                    print(
                        f"{v_name:<24} | {mode_tag:<9} | {zs_s_r:.4f}/{zs_p_r:.4f} | "
                        f"{step_metrics[0][0]:.4f}/{step_metrics[0][1]:.4f} | "
                        f"{step_metrics[1][0]:.4f}/{step_metrics[1][1]:.4f} | "
                        f"{step_metrics[5][0]:.4f}/{step_metrics[5][1]:.4f} | "
                        f"{step_metrics[10][0]:.4f}/{step_metrics[10][1]:.4f} | "
                        f"{step_metrics[15][0]:.4f}/{step_metrics[15][1]:.4f} | "
                        f"{step_metrics[20][0]:.4f}/{step_metrics[20][1]:.4f} | "
                        f"{step_metrics[25][0]:.4f}/{step_metrics[25][1]:.4f} | "
                        f"{fin_s_r:.4f}/{fin_p_r:.4f} | "
                        f"{gain_s:+.4f}/{gain_p:+.4f}",
                        flush=True,
                    )

                    seq_rows.append({
                        "dataset": ds_label,
                        "variant": v_name,
                        "mode": mode_tag,
                        "beta": beta_val,
                        "final_step": final_step,
                        "zero_shot": f"{zs_s_r:.4f}/{zs_p_r:.4f}",
                        "step_0": f"{step_metrics[0][0]:.4f}/{step_metrics[0][1]:.4f}",
                        "step_1": f"{step_metrics[1][0]:.4f}/{step_metrics[1][1]:.4f}",
                        "step_5": f"{step_metrics[5][0]:.4f}/{step_metrics[5][1]:.4f}",
                        "step_10": f"{step_metrics[10][0]:.4f}/{step_metrics[10][1]:.4f}",
                        "step_15": f"{step_metrics[15][0]:.4f}/{step_metrics[15][1]:.4f}",
                        "step_20": f"{step_metrics[20][0]:.4f}/{step_metrics[20][1]:.4f}",
                        "step_25": f"{step_metrics[25][0]:.4f}/{step_metrics[25][1]:.4f}",
                        "final_tta": f"{fin_s_r:.4f}/{fin_p_r:.4f}",
                        "gain_vs_zs": f"{gain_s:+.4f}/{gain_p:+.4f}",
                    })
            else:
                zs_acc = round(eval_hpd_pair_acc(df_pairs_hpd800, hpd_800, pred_zs_np), 2)
                for mode_tag, beta_val in [("Blend.25", BETA_UNIV), ("Pure.00", 0.00)]:
                    step_acc = {}
                    for st in REPORT_STEPS:
                        p_pure = pred_zs_np if st == 0 else pure_by_step[st]
                        p_tta = (1.0 - beta_val) * p_pure + beta_val * y_prior_np
                        step_acc[st] = round(eval_hpd_pair_acc(df_pairs_hpd800, hpd_800, p_tta), 2)

                    fin_acc = step_acc[final_step]
                    gain_acc = round(fin_acc - zs_acc, 2)

                    print(
                        f"{v_name:<24} | {mode_tag:<9} | {zs_acc:>11.2f}% | "
                        f"{step_acc[0]:>11.2f}% | "
                        f"{step_acc[1]:>11.2f}% | "
                        f"{step_acc[5]:>11.2f}% | "
                        f"{step_acc[10]:>11.2f}% | "
                        f"{step_acc[15]:>11.2f}% | "
                        f"{step_acc[20]:>11.2f}% | "
                        f"{step_acc[25]:>11.2f}% | "
                        f"{fin_acc:>11.2f}% | "
                        f"{gain_acc:+.2f}%",
                        flush=True,
                    )

                    seq_rows.append({
                        "dataset": ds_label,
                        "variant": v_name,
                        "mode": mode_tag,
                        "beta": beta_val,
                        "final_step": final_step,
                        "zero_shot": f"{zs_acc:.2f}%",
                        "step_0": f"{step_acc[0]:.2f}%",
                        "step_1": f"{step_acc[1]:.2f}%",
                        "step_5": f"{step_acc[5]:.2f}%",
                        "step_10": f"{step_acc[10]:.2f}%",
                        "step_15": f"{step_acc[15]:.2f}%",
                        "step_20": f"{step_acc[20]:.2f}%",
                        "step_25": f"{step_acc[25]:.2f}%",
                        "final_tta": f"{fin_acc:.2f}%",
                        "gain_vs_zs": f"{gain_acc:+.2f}%",
                    })

    seq_csv = os.path.join(OUT_DIR, "slide16_desc50_plus_cos128_5dataset_trajectory.csv")
    pd.DataFrame(seq_rows).to_csv(seq_csv, index=False)
    print(f"\n✓ Saved Slide-16 5-Dataset Trajectory Comparison to {seq_csv}", flush=True)

    # ==============================================================================================
    # PART B: 5-Seed Prompt-Coherent Evaluation of `09_Desc50_Plus_Cos128`
    # ==============================================================================================
    print("\n" + "=" * 125, flush=True)
    print("PART B: 5-SEED PROMPT-COHERENT EVALUATION OF `09_Desc50_Plus_Cos128` ACROSS ALL 5 DATASETS", flush=True)
    print("=" * 125, flush=True)

    seed_ckpts = {}
    for seed in SEEDS:
        if seed == 42:
            qf_path = os.path.join(OUT_DIR, "qformer_l10only_meanpool_seq.pth")
            mn_path = os.path.join(OUT_DIR, "metanet_clean_pureret_with_ycos_384d.pth")
        else:
            qf_path = os.path.join(SEED_CKPT_DIR, f"qformer_seed_{seed}.pth")
            mn_path = os.path.join(SEED_CKPT_DIR, f"metanet_seed_{seed}.pth")
        seed_ckpts[seed] = (
            torch.load(qf_path, map_location="cpu", weights_only=False),
            torch.load(mn_path, map_location="cpu", weights_only=False),
        )

    eval_benchmarks = [
        (2, "AGIQA-3K (800)", a3k_800, 20, 20, "srcc_plcc", None),
        (4, "HPDv2 (800) [Prompt-Coherent]", hpd_800, 15, 20, "pair_acc", df_pairs_hpd800),
        (0, "AGHI-QA (800)", aghi_800, 25, 25, "srcc_plcc", None),
        (3, "Q-Eval-Sub (500)", qeval_500, 25, 25, "srcc_plcc", None),
        (1, "AGIQA-20K (1320)", a20k_1320, 25, 25, "srcc_plcc", None),
    ]

    s2_raw_path = os.path.join(ABL_OUT_DIR, "stage2_tta_5seeds_raw.csv")
    df_s2_raw = pd.read_csv(s2_raw_path)
    s2_rows = df_s2_raw.to_dict("records")
    done_s2 = {(int(r["seed"]), str(r["dataset"]), str(r["variant"])) for r in s2_rows}

    v_name, wd10, witc, wpri, wcos = ("09_Desc10_Plus_Cos128", 1.00, 0.00, 0.00, 0.15)

    for ds_idx, ds_label, d_sp, final_step, max_step, mmode, pairs_df in eval_benchmarks:
        prepare_ordered_cache_arrays(d_sp)
        N_ds = len(d_sp["df"])
        for seed in SEEDS:
            if (seed, ds_label, v_name) in done_s2:
                continue
            set_seed(seed)
            qf_sd, mn_sd = seed_ckpts[seed]
            model.load_state_dict(qf_sd)
            model.eval()
            meta_net.load_state_dict(mn_sd)
            meta_net.eval()

            tok_batches = build_prompt_coherent_batches(model, d_sp, seed=seed, ds_idx=ds_idx, max_batch_size=64)
            stage1_out = extract_stage1_features_pureret_full(model, d_sp, tok_batches, merged_emb, galleries, device)

            pred_zs_np = stage1_out["pred_zs"].numpy()
            s1_np = stage1_out["S1_pt_gen"].numpy()
            y_ret_4 = stage1_out["y_ret_ae50_full"]
            t_prompt_all = stage1_out["t_prompt"]
            v_qformer_all = stage1_out["v_qformer"]

            with torch.no_grad():
                w_dev, _, _, _, _, yc_dev = meta_net(t_prompt_all.to(device), v_qformer_all.to(device))
                w_cpu = w_dev.cpu()
                y_cos_np = yc_dev.cpu().numpy()

            y_mg4_np = (1.0 - ALPHA_COS) * (w_cpu * y_ret_4).sum(dim=-1).numpy() + ALPHA_COS * y_cos_np
            y_prior_np = 0.50 * s1_np + 0.50 * y_mg4_np
            y_s0_np = (1.0 - BETA_UNIV) * pred_zs_np + BETA_UNIV * y_prior_np

            t_v = time.time()
            pure_by_step = run_stage2_loss_variant_tta(
                model=model,
                meta_net=meta_net,
                w_cpu=w_cpu,
                y_prior_np=y_prior_np,
                t_prompt_all=t_prompt_all,
                N=N_ds,
                tok_batches=tok_batches,
                w_d10=wd10,
                w_itc=witc,
                w_pri=wpri,
                w_cos=wcos,
                device=device,
                max_step=max_step,
                lr=1e-3,
            )

            pure_fin_np = pure_by_step[final_step]
            tta_fin_np = (1.0 - BETA_UNIV) * pure_fin_np + BETA_UNIV * y_prior_np

            if mmode == "srcc_plcc":
                gt_np = d_sp["gt"].numpy()
                zs_s, zs_p = compute_srcc_plcc(pred_zs_np, gt_np)
                s0_s, s0_p = compute_srcc_plcc(y_s0_np, gt_np)
                pf_s, pf_p = compute_srcc_plcc(pure_fin_np, gt_np)
                fn_s, fn_p = compute_srcc_plcc(tta_fin_np, gt_np)

                step_cols = {}
                for st in REPORT_STEPS:
                    if st == 0:
                        step_cols["step_0_m1"], step_cols["step_0_m2"] = float(s0_s), float(s0_p)
                    elif st <= max_step:
                        p_st = (1.0 - BETA_UNIV) * pure_by_step[st] + BETA_UNIV * y_prior_np
                        sv, pv = compute_srcc_plcc(p_st, gt_np)
                        step_cols[f"step_{st}_m1"], step_cols[f"step_{st}_m2"] = float(sv), float(pv)
                    else:
                        step_cols[f"step_{st}_m1"], step_cols[f"step_{st}_m2"] = np.nan, np.nan

                print(
                    f"  [Seed {seed} | {ds_label:<28} | {v_name:<21}] "
                    f"Pure(@{final_step})={pf_s:.4f}/{pf_p:.4f} ({pf_s-zs_s:+.4f}) | "
                    f"Final(@{final_step})={fn_s:.4f}/{fn_p:.4f} ({fn_s-zs_s:+.4f}) [{time.time()-t_v:.1f}s]",
                    flush=True,
                )
                rec = {
                    "seed": seed, "dataset": ds_label, "variant": v_name,
                    "w_d10": wd10, "w_itc": witc, "w_pri": wpri, "w_cos": wcos,
                    "metric_mode": mmode, "final_step": final_step,
                    "zs_m1": float(zs_s), "zs_m2": float(zs_p),
                    "step0_m1": float(s0_s), "step0_m2": float(s0_p),
                    "pure_final_m1": float(pf_s), "pure_final_m2": float(pf_p),
                    "pure_gain_m1": float(pf_s - zs_s), "pure_gain_m2": float(pf_p - zs_p),
                    "final_m1": float(fn_s), "final_m2": float(fn_p),
                    "gain_m1": float(fn_s - zs_s), "gain_m2": float(fn_p - zs_p),
                    **step_cols,
                }
            else:
                zs_a = eval_hpd_metrics_safe(pairs_df, d_sp, pred_zs_np)["pair_acc"]
                s0_a = eval_hpd_metrics_safe(pairs_df, d_sp, y_s0_np)["pair_acc"]
                pf_a = eval_hpd_metrics_safe(pairs_df, d_sp, pure_fin_np)["pair_acc"]
                fn_a = eval_hpd_metrics_safe(pairs_df, d_sp, tta_fin_np)["pair_acc"]

                step_cols = {}
                for st in REPORT_STEPS:
                    if st == 0:
                        step_cols["step_0_m1"], step_cols["step_0_m2"] = float(s0_a), np.nan
                    elif st <= max_step:
                        p_st = (1.0 - BETA_UNIV) * pure_by_step[st] + BETA_UNIV * y_prior_np
                        sa = eval_hpd_metrics_safe(pairs_df, d_sp, p_st)["pair_acc"]
                        step_cols[f"step_{st}_m1"], step_cols[f"step_{st}_m2"] = float(sa), np.nan
                    else:
                        step_cols[f"step_{st}_m1"], step_cols[f"step_{st}_m2"] = np.nan, np.nan

                print(
                    f"  [Seed {seed} | {ds_label:<28} | {v_name:<21}] "
                    f"Pure(@{final_step})={pf_a:.2f}% ({pf_a-zs_a:+.2f}%) | "
                    f"Final(@{final_step})={fn_a:.2f}% ({fn_a-zs_a:+.2f}%) [{time.time()-t_v:.1f}s]",
                    flush=True,
                )
                rec = {
                    "seed": seed, "dataset": ds_label, "variant": v_name,
                    "w_d10": wd10, "w_itc": witc, "w_pri": wpri, "w_cos": wcos,
                    "metric_mode": mmode, "final_step": final_step,
                    "zs_m1": float(zs_a), "zs_m2": np.nan,
                    "step0_m1": float(s0_a), "step0_m2": np.nan,
                    "pure_final_m1": float(pf_a), "pure_final_m2": np.nan,
                    "pure_gain_m1": float(pf_a - zs_a), "pure_gain_m2": np.nan,
                    "final_m1": float(fn_a), "final_m2": np.nan,
                    "gain_m1": float(fn_a - zs_a), "gain_m2": np.nan,
                    **step_cols,
                }

            s2_rows.append(rec)
            done_s2.add((seed, ds_label, v_name))

    df_s2_out = pd.DataFrame(s2_rows)
    df_s2_out.to_csv(s2_raw_path, index=False)

    # Rebuild 10-variant summary
    dataset_order = [
        "AGIQA-3K (800)",
        "HPDv2 (800) [Prompt-Coherent]",
        "AGHI-QA (800)",
        "Q-Eval-Sub (500)",
        "AGIQA-20K (1320)",
    ]
    var_order = [
        "00_Full_4Loss",
        "01_LOO_NoDesc10",
        "02_LOO_NoITC",
        "03_LOO_NoPriorMSE",
        "04_LOO_NoCos128",
        "05_Only_Desc10",
        "06_Only_ITC",
        "07_Only_PriorMSE",
        "08_Only_Cos128",
        "09_Desc10_Plus_Cos128",
    ]
    rows = []
    for ds_label in dataset_order:
        sub_ds = df_s2_out[df_s2_out["dataset"] == ds_label]
        if len(sub_ds) == 0:
            continue
        mmode = sub_ds["metric_mode"].iloc[0]
        fstep = int(sub_ds["final_step"].iloc[0])
        for vn in var_order:
            sub = sub_ds[sub_ds["variant"] == vn].sort_values("seed")
            if len(sub) == 0:
                continue
            if mmode == "srcc_plcc":
                rows.append({
                    "dataset": ds_label,
                    "variant": vn,
                    "n_seeds": len(sub),
                    "final_step": fstep,
                    "zero_shot": f"{sub['zs_m1'].mean():.4f}±{sub['zs_m1'].std(ddof=0):.4f} / {sub['zs_m2'].mean():.4f}±{sub['zs_m2'].std(ddof=0):.4f}",
                    "step_0_blend": f"{sub['step0_m1'].mean():.4f}±{sub['step0_m1'].std(ddof=0):.4f} / {sub['step0_m2'].mean():.4f}±{sub['step0_m2'].std(ddof=0):.4f}",
                    "pure_visual_final": f"{sub['pure_final_m1'].mean():.4f}±{sub['pure_final_m1'].std(ddof=0):.4f} / {sub['pure_final_m2'].mean():.4f}±{sub['pure_final_m2'].std(ddof=0):.4f}",
                    "pure_gain_vs_zs": f"{sub['pure_gain_m1'].mean():+.4f}±{sub['pure_gain_m1'].std(ddof=0):.4f} / {sub['pure_gain_m2'].mean():+.4f}±{sub['pure_gain_m2'].std(ddof=0):.4f}",
                    "final_tta_beta025": f"{sub['final_m1'].mean():.4f}±{sub['final_m1'].std(ddof=0):.4f} / {sub['final_m2'].mean():.4f}±{sub['final_m2'].std(ddof=0):.4f}",
                    "final_gain_vs_zs": f"{sub['gain_m1'].mean():+.4f}±{sub['gain_m1'].std(ddof=0):.4f} / {sub['gain_m2'].mean():+.4f}±{sub['gain_m2'].std(ddof=0):.4f}",
                })
            else:
                rows.append({
                    "dataset": ds_label,
                    "variant": vn,
                    "n_seeds": len(sub),
                    "final_step": fstep,
                    "zero_shot": f"{sub['zs_m1'].mean():.2f}±{sub['zs_m1'].std(ddof=0):.2f}%",
                    "step_0_blend": f"{sub['step0_m1'].mean():.2f}±{sub['step0_m1'].std(ddof=0):.2f}%",
                    "pure_visual_final": f"{sub['pure_final_m1'].mean():.2f}±{sub['pure_final_m1'].std(ddof=0):.2f}%",
                    "pure_gain_vs_zs": f"{sub['pure_gain_m1'].mean():+.2f}±{sub['pure_gain_m1'].std(ddof=0):.2f}%",
                    "final_tta_beta025": f"{sub['final_m1'].mean():.2f}±{sub['final_m1'].std(ddof=0):.2f}%",
                    "final_gain_vs_zs": f"{sub['gain_m1'].mean():+.2f}±{sub['gain_m1'].std(ddof=0):.2f}%",
                })
    df_sum = pd.DataFrame(rows)
    sum_path = os.path.join(ABL_OUT_DIR, "stage2_tta_5seeds_loo_and_single_summary.csv")
    df_sum.to_csv(sum_path, index=False)
    print(f"\n✓ Updated 5-Seed Summary CSV with `09_Desc10_Plus_Cos128` -> {sum_path} in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
