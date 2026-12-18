#!/home/ovais/miniconda/envs/qwen_vl/bin/python
"""
Strict Apples-to-Apples Ablation on Locked Pipeline A (N=800 per dataset, 25 steps, lr=1e-3, Query-Only 24,576 params):
Uniform Combination of Aspect MOS (w = [0.25, 0.25, 0.25, 0.25]) vs. Dynamic CleanMetaNet Routing!

Evaluates and combines 5 exact configurations across 7 N=800 splits:
  - U1_Uniform025_NoMetaNet_WithS1  : w=[0.25]*4, y_asp = 0.25*sum(y_ret_k), mos_pseudo = 0.50*S1 + 0.50*y_asp, NO L_Cos128
  - U2_Uniform025_GateOnly_WithS1   : w=[0.25]*4, y_mg_unif = 0.92*y_asp + 0.08*y_cos, mos_pseudo = 0.50*S1 + 0.50*y_mg_unif, WITH L_Cos128
  - M1_MetaNet_Dynamic_WithS1       : Dynamic w_i from CleanMetaNet, mos_pseudo = 0.50*S1 + 0.50*y_MG4 (Locked MARQ-TTA)
  - U3_Uniform025_PureAspect_NoS1   : w=[0.25]*4, mos_pseudo = 0.25*sum(y_ret_k) ONLY (ZERO S1, ZERO MetaNet, NO L_Cos128!)
  - M2_MetaNet_Dynamic_NoS1         : Dynamic w_i from CleanMetaNet, mos_pseudo = y_MG4 ONLY (ZERO S1!)
"""

import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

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
from train_eval_4aspect_metagate import load_per_aspect_desc_df
from train_eval_metanet_full3k_ae50_softmax import (
    GALLERY_CACHE_PT,
    EVALMI_METAGATE_BUNDLE_PT,
    HPD_FEATURES_CACHE_PT,
    SEED,
    set_seed,
)
from eval_hpd_benchmark import HPD_CSV, evaluate_pairs
from eval_balanced_800_all_datasets import (
    EVALMI_VAL800_CACHE_PT,
    QEVAL_FULL_CACHE_PT,
    TARGET_N,
    subsample_cached_data_dict,
    prepare_hpd_800_split,
)
from ablation_clean_384d_unshared_metanet import CleanMetaNet
from run_pipeline_a_sequential_l10only_meanpool import (
    L10OnlyMeanPoolQFormer,
    pretokenize_split_batches,
    compute_weighted_aux_cosine_loss,
)
from run_clean_constant_beta_pureret_no_ycos_384d_tta import extract_stage1_features_pureret
from run_clean_constant_beta_pureret_with_ycos_384d_tta import ALPHA_COS
from run_a3k_and_pku_800_marq_tta import build_data_dict


def wait_for_pid_if_running(pid=3691988):
    reported = False
    while True:
        try:
            os.kill(pid, 0)
            if not reported:
                print(f"Waiting for prior GPU benchmark PID {pid} to finish so V100 runs contention-free...", flush=True)
                reported = True
            time.sleep(5)
        except OSError:
            if reported:
                print(f"PID {pid} finished! Starting Uniform-0.25 vs. MetaNet ablation on GPU 0 now...", flush=True)
            break


def run_25step_tta_uniform_or_meta(
    model, meta_net, d_dict, tok_batches, w_cpu, y_prior_np, device, use_cos_loss=True, lr=1e-3
):
    max_step = 25
    for p in meta_net.parameters():
        p.requires_grad_(False)
    meta_net.eval()

    for p in model.parameters():
        p.requires_grad_(False)
    model.model.query_tokens.requires_grad_(True)
    model.eval()

    tta_params = [model.model.query_tokens]
    q_snap = model.model.query_tokens.detach().clone()

    pure_by_step = {s: [] for s in range(1, max_step + 1)}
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

            if (s - 1) >= 1:
                pure_by_step[s - 1].append(pred_mm.detach().cpu())

            loss_d10 = compute_weighted_aux_cosine_loss(pred_l10, tgt_embs, has_emb, w_b)
            mm_norm = F.normalize(mm_proj, dim=-1)
            loss_itc = (1.0 - (mm_norm * text_feat_fixed).sum(dim=-1)).mean()
            loss_pri = F.mse_loss(pred_mm, y_inloop.detach())

            loss = 1.00 * loss_d10 + 0.20 * loss_itc + 0.40 * loss_pri
            if use_cos_loss:
                v_qf_live = F.normalize(mm_mean, dim=-1)
                _, _, _, _, _, y_cos_live = meta_net(tp_b, v_qf_live)
                loss_cos = F.mse_loss(y_cos_live, y_inloop.detach())
                loss = loss + 0.15 * loss_cos

            loss.backward()
            optimizer.step()

        with torch.no_grad():
            out_end = model.forward_cached_batch(
                img_emb, input_ids, mm_mask, need_l10=False, need_itc=False
            )
            pure_by_step[max_step].append(out_end["pred_mm"].cpu())
            model.model.query_tokens.copy_(q_snap)

    pure_np_by_step = {s: torch.cat(pure_by_step[s]).numpy() for s in range(1, max_step + 1)}
    return pure_np_by_step


def main():
    t0 = time.time()
    set_seed(SEED)

    # Pre-load CPU caches while waiting for GPU PID if active
    print("Pre-loading dataset caches on CPU...", flush=True)
    pku_dir = "/home/ovais/QFormer_IQA_TTA/dataset/pku_aigiqa4k_800"
    df_pku = load_per_aspect_desc_df(
        pd.read_csv(os.path.join(pku_dir, "pku_800_PT1_normalized.csv")),
        "/home/ovais/QFormer_IQA_TTA/checkpoints/cross_dataset_4desc/PKU_AIGIQA4K_800_4desc.csv",
    )
    pku_emb = torch.load(os.path.join(pku_dir, "pku_800_ae50_embeddings.pt"), map_location="cpu", weights_only=False)

    a3k_dir = "/home/ovais/QFormer_IQA_TTA/dataset/a3k_800"
    df_a3k = pd.read_csv(os.path.join(a3k_dir, "a3k_800_PT1_normalized.csv"))
    df_a3k["gen_answer"] = df_a3k["pt1_gen_answer"]
    df_a3k = load_per_aspect_desc_df(
        df_a3k,
        "/home/ovais/QFormer_IQA_TTA/checkpoints/cross_dataset_4desc/A3K_800_4desc.csv",
    )
    a3k_emb = torch.load(os.path.join(a3k_dir, "a3k_800_ae50_embeddings.pt"), map_location="cpu", weights_only=False)

    bundle = torch.load(EVALMI_METAGATE_BUNDLE_PT, map_location="cpu", weights_only=False)
    d_aghi = bundle["aghi_data"]
    a20k_1320 = bundle["a20k_data"]
    rng_a20k = np.random.RandomState(SEED)
    a20k_idx800 = np.sort(rng_a20k.choice(len(a20k_1320["df"]), size=TARGET_N, replace=False))
    d_a20k = subsample_cached_data_dict(a20k_1320, a20k_idx800, batch_size=64)
    d_evalmi_val = torch.load(EVALMI_VAL800_CACHE_PT, map_location="cpu", weights_only=False)

    qeval_full = torch.load(QEVAL_FULL_CACHE_PT, map_location="cpu", weights_only=False)
    rng_qe = np.random.default_rng(SEED)
    qe_idx = np.sort(rng_qe.choice(len(qeval_full["df"]), size=800, replace=False))
    d_qeval = subsample_cached_data_dict(qeval_full, qe_idx, batch_size=64)

    hpd_full = torch.load(HPD_FEATURES_CACHE_PT, map_location="cpu", weights_only=False)
    df_pairs_full = pd.read_csv(HPD_CSV)
    df_pairs_full.columns = df_pairs_full.columns.str.strip()
    d_hpd, df_pairs_hpd800 = prepare_hpd_800_split(hpd_full, df_pairs_full, seed=SEED)

    emb_evalmi = torch.load(EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    emb_cross = torch.load(CROSS_EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    merged_emb = {**emb_evalmi, **emb_cross, **pku_emb, **a3k_emb}

    wait_for_pid_if_running(3691988)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d_pku = build_data_dict(df_pku, os.path.join(pku_dir, "images"), os.path.join(pku_dir, "pku_800_vit_cache.pt"), pku_emb, device)
    d_a3k = build_data_dict(df_a3k, os.path.join(a3k_dir, "images"), os.path.join(a3k_dir, "a3k_800_vit_cache.pt"), a3k_emb, device)
    galleries = torch.load(GALLERY_CACHE_PT, map_location=device, weights_only=False)

    qf_seq_ckpt = os.path.join(OUT_DIR, "qformer_l10only_meanpool_seq.pth")
    model = L10OnlyMeanPoolQFormer(device=device, tap_deep=10).to(device)
    model.load_state_dict(torch.load(qf_seq_ckpt, map_location=device, weights_only=False))
    model.eval()

    meta_ckpt = os.path.join(OUT_DIR, "metanet_clean_pureret_with_ycos_384d.pth")
    meta_net = CleanMetaNet(use_shared=False, use_cos_in_gate=False, hidden_dim=128, dropout=0.15, temp=0.65).to(device)
    meta_net.load_state_dict(torch.load(meta_ckpt, map_location=device, weights_only=False))
    meta_net.eval()

    # Load M1 & M2 from retrieval_only_prior_tta_800_results.csv if available so we don't recompute them!
    ret_csv_path = os.path.join(OUT_DIR, "retrieval_only_prior_tta_800_results.csv")
    cached_meta_df = pd.read_csv(ret_csv_path) if os.path.exists(ret_csv_path) else None

    datasets = [
        ("AGIQA-3K (800)", d_a3k),
        ("AGIQA-20K (800)", d_a20k),
        ("AGHI-QA (800)", d_aghi),
        ("Q-Eval (800)", d_qeval),
        ("HPDv2 (800)", d_hpd),
        ("PKU-AIGIQA-4K (800)", d_pku),
        ("EvalMI-Val (800)", d_evalmi_val),
    ]

    print("\n================ UNIFORM 0.25 ASPECT MOS vs. DYNAMIC METANET ABLATION (N=800, 25 STEPS) ================", flush=True)
    rows = []

    for ds_name, d_sp in datasets:
        tok_sp = pretokenize_split_batches(model, d_sp)
        is_id = ds_name == "EvalMI-Val (800)"
        extract_stage1_features_pureret(model, d_sp, tok_sp, merged_emb, galleries, device, mask_self=is_id)

        N = len(d_sp["gt"])
        s1_np = d_sp["S1_pt_gen"].numpy()
        y_ret_4 = d_sp["y_ret_ae50_full"]  # [N, 4]
        w_unif = torch.full((N, 4), 0.25, dtype=torch.float32)

        with torch.no_grad():
            w_dev, _, _, _, _, y_cos_dev = meta_net(
                d_sp["t_prompt"].to(device), d_sp["v_qformer"].to(device)
            )
            w_meta = w_dev.cpu()
            y_cos_np = y_cos_dev.cpu().numpy()

        # Aspect combinations:
        y_unif_pure_np = (w_unif * y_ret_4).sum(dim=-1).numpy()  # 0.25 * sum_{k=1}^4 y_{i,k}^{ret}
        y_unif_mg4_np = (1.0 - ALPHA_COS) * y_unif_pure_np + ALPHA_COS * y_cos_np
        y_meta_pure_np = (w_meta * y_ret_4).sum(dim=-1).numpy()
        y_meta_mg4_np = (1.0 - ALPHA_COS) * y_meta_pure_np + ALPHA_COS * y_cos_np

        # Pseudo-MOS Priors:
        pri_u1 = 0.50 * s1_np + 0.50 * y_unif_pure_np   # Uniform 0.25 + S1 (No MetaNet at all)
        pri_u2 = 0.50 * s1_np + 0.50 * y_unif_mg4_np    # Uniform 0.25 Gate + 0.08*y_cos + S1
        pri_m1 = 0.50 * s1_np + 0.50 * y_meta_mg4_np    # Dynamic MetaNet + 0.08*y_cos + S1
        pri_u3 = y_unif_pure_np                         # 100% Pure Uniform 0.25 Aspect MOS ONLY (No S1, No MetaNet)
        pri_m2 = y_meta_mg4_np                          # Dynamic MetaNet MG4 ONLY (No S1)

        gt_np = d_sp["gt"].numpy()
        zs_np = d_sp["pred_zs"].numpy()
        zs_s, zs_p = compute_srcc_plcc(zs_np, gt_np)

        u_pure_s, _ = compute_srcc_plcc(y_unif_pure_np, gt_np)
        m_pure_s, _ = compute_srcc_plcc(y_meta_pure_np, gt_np)
        u_mg4_s, _ = compute_srcc_plcc(y_unif_mg4_np, gt_np)
        m_mg4_s, _ = compute_srcc_plcc(y_meta_mg4_np, gt_np)

        print(
            f"\n==================== {ds_name} | ZS: {zs_s:.4f}/{zs_p:.4f} | "
            f"Unif025_Asp={u_pure_s:.4f} vs Meta_Asp={m_pure_s:.4f} | Unif_MG4={u_mg4_s:.4f} vs Meta_MG4={m_mg4_s:.4f} ====================",
            flush=True,
        )

        if ds_name == "HPDv2 (800)":
            img_names_800 = d_sp["df"]["image_name"].astype(str).tolist()
            prompts_800 = d_sp["df"]["prompt"].astype(str).tolist()
            make_map_800 = lambda vals: {(img_names_800[i], prompts_800[i]): float(vals[i]) for i in range(len(img_names_800))}

        # Run the 3 Uniform-0.25 variants (and M1/M2 only if not already cached in ret_csv_path)
        run_configs = [
            ("U1_Uniform025_NoMetaNet_WithS1", w_unif, pri_u1, False),
            ("U2_Uniform025_GateOnly_WithS1", w_unif, pri_u2, True),
            ("U3_Uniform025_PureAspect_NoS1", w_unif, pri_u3, False),
        ]
        need_m1_m2 = cached_meta_df is None or (ds_name not in set(cached_meta_df["dataset"]))
        if need_m1_m2:
            run_configs.append(("M1_MetaNet_Dynamic_WithS1", w_meta, pri_m1, True))
            run_configs.append(("M2_MetaNet_Dynamic_NoS1", w_meta, pri_m2, True))

        for m_name, w_use, prior_vec, use_cos in run_configs:
            t_m = time.time()
            pure_dict = run_25step_tta_uniform_or_meta(
                model, meta_net, d_sp, tok_sp, w_use, prior_vec, device, use_cos_loss=use_cos, lr=1e-3
            )
            pri_s, pri_p = compute_srcc_plcc(prior_vec, gt_np)

            for st in range(0, 26):
                p_pure = zs_np if st == 0 else pure_dict[st]
                p_b15 = 0.85 * p_pure + 0.15 * prior_vec
                p_b20 = 0.80 * p_pure + 0.20 * prior_vec
                p_b25 = 0.75 * p_pure + 0.25 * prior_vec

                ps, pp = compute_srcc_plcc(p_pure, gt_np)
                b15s, b15p = compute_srcc_plcc(p_b15, gt_np)
                b20s, b20p = compute_srcc_plcc(p_b20, gt_np)
                b25s, b25p = compute_srcc_plcc(p_b25, gt_np)

                rows.append({
                    "dataset": ds_name,
                    "method": m_name,
                    "step": st,
                    "zs_srcc": round(zs_s, 4),
                    "zs_plcc": round(zs_p, 4),
                    "prior_srcc": round(pri_s, 4),
                    "prior_plcc": round(pri_p, 4),
                    "pure_srcc": round(ps, 4),
                    "pure_plcc": round(pp, 4),
                    "beta15_srcc": round(b15s, 4),
                    "beta15_plcc": round(b15p, 4),
                    "beta20_srcc": round(b20s, 4),
                    "beta20_plcc": round(b20p, 4),
                    "beta25_srcc": round(b25s, 4),
                    "beta25_plcc": round(b25p, 4),
                })

            p5_s, _ = compute_srcc_plcc(pure_dict[5], gt_np)
            p15_s, p15_p = compute_srcc_plcc(pure_dict[15], gt_np)
            p25_s, p25_p = compute_srcc_plcc(pure_dict[25], gt_np)
            b25_15_s, b25_15_p = compute_srcc_plcc(0.75 * pure_dict[15] + 0.25 * prior_vec, gt_np)
            b25_25_s, b25_25_p = compute_srcc_plcc(0.75 * pure_dict[25] + 0.25 * prior_vec, gt_np)

            extra_str = ""
            if ds_name == "HPDv2 (800)":
                hp_p15 = evaluate_pairs(df_pairs_hpd800, make_map_800(pure_dict[15]))
                hp_b15 = evaluate_pairs(df_pairs_hpd800, make_map_800(0.85 * pure_dict[15] + 0.15 * prior_vec))
                extra_str = f" | @S15 PairAcc(Pure/b.15)={hp_p15['pair_acc']:.2f}%/{hp_b15['pair_acc']:.2f}%"

            print(
                f"  {m_name:<30} ({time.time()-t_m:4.1f}s) | mos_pseudo={pri_s:.4f}/{pri_p:.4f} | "
                f"Pure @S05:{p5_s:.4f} @S15:{p15_s:.4f}/{p15_p:.4f} @S25:{p25_s:.4f}/{p25_p:.4f} | "
                f"b=.25 @S15:{b25_15_s:.4f}/{b25_15_p:.4f} @S25:{b25_25_s:.4f}/{b25_25_p:.4f}{extra_str}",
                flush=True,
            )

        if not need_m1_m2:
            for src_m, dst_m in [
                ("Old_Mix50_S1_MG4", "M1_MetaNet_Dynamic_WithS1"),
                ("R1_RetOnly_MG4", "M2_MetaNet_Dynamic_NoS1"),
            ]:
                sub = cached_meta_df[(cached_meta_df["dataset"] == ds_name) & (cached_meta_df["method"] == src_m)].copy()
                for _, r in sub.iterrows():
                    d_r = r.to_dict()
                    d_r["method"] = dst_m
                    d_r.pop("s1_srcc", None)
                    rows.append(d_r)
                r15 = sub[sub["step"] == 15].iloc[0]
                r25 = sub[sub["step"] == 25].iloc[0]
                r05 = sub[sub["step"] == 5].iloc[0]
                print(
                    f"  {dst_m:<30} (cached) | mos_pseudo={r25['prior_srcc']:.4f}/{r25['prior_plcc']:.4f} | "
                    f"Pure @S05:{r05['pure_srcc']:.4f} @S15:{r15['pure_srcc']:.4f}/{r15['pure_plcc']:.4f} @S25:{r25['pure_srcc']:.4f}/{r25['pure_plcc']:.4f} | "
                    f"b=.25 @S15:{r15['beta25_srcc']:.4f}/{r15['beta25_plcc']:.4f} @S25:{r25['beta25_srcc']:.4f}/{r25['beta25_plcc']:.4f}",
                    flush=True,
                )

    out_csv = os.path.join(OUT_DIR, "ablation_uniform025_vs_metanet_pipeline_a_800.csv")
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"\n✓ Saved Uniform-0.25 vs. Dynamic MetaNet ablation to {out_csv} in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
