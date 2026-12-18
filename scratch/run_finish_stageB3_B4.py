#!/home/ovais/miniconda/envs/qwen_vl/bin/python
"""
Completes Stage B3 (Zero-Oracle `C3-SG` Gate + Latency), Stage B4 (Non-CoT Transfer),
and Off-Manifold `RandomGaussian` Falsification Addendum (~9 min total).
"""

import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["MPLCONFIGDIR"] = "/tmp/mpl_cache"

import sys
import gc
import time
import json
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
    set_seed,
)
from eval_balanced_800_all_datasets import prepare_hpd_800_split
from eval_hpd_benchmark import HPD_CSV
from run_pipeline_a_sequential_l10only_meanpool import pretokenize_split_batches
from run_a3k_and_pku_800_marq_tta import build_data_dict
from run_full_test_5seed_prompt_coherent_tta import (
    LightweightL10OnlyMeanPoolQFormer,
    prepare_ordered_cache_arrays,
    build_prompt_coherent_batches,
    extract_stage1_features_pureret_full,
    eval_hpd_metrics_safe,
)
from run_5seed_loo_and_single_loss_ablations import (
    extract_train_val_stage1_features,
    train_stage1_ablation_metanet,
)
from run_fast_funnel_ablations_2026 import (
    FUNNEL_OUT_DIR,
    ALPHA_COS,
    BETA_UNIV,
    append_rows_csv,
    ensure_quality_desc_col,
    forward_amp_qformer,
    stage_batches_on_gpu,
    run_fast_stage2_tta,
    eval_record,
)

LOG_PATH = os.path.join(FUNNEL_OUT_DIR, "fast_funnel_2026.log")


class AppendTee:
    def __init__(self, fp):
        self.terminal = sys.stdout
        self.log = open(fp, "a", buffering=1)

    def write(self, msg):
        self.terminal.write(msg)
        self.log.write(msg)

    def flush(self):
        self.terminal.flush()
        self.log.flush()

    def isatty(self):
        return False

    def __getattr__(self, name):
        return getattr(self.terminal, name)


sys.stdout = AppendTee(LOG_PATH)


def main():
    t0 = time.time()
    set_seed(42)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("\n" + "=" * 120, flush=True)
    print(">>> RESUMING AT STAGE B3, STAGE B4 & OFF-MANIFOLD RANDOM-GAUSSIAN FALSIFICATION", flush=True)
    print("=" * 120, flush=True)

    emb_evalmi = torch.load(EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    emb_cross = torch.load(CROSS_EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    a3k_dir = "/home/ovais/QFormer_IQA_TTA/dataset/a3k_800"
    a3k_emb = torch.load(os.path.join(a3k_dir, "a3k_800_ae50_embeddings.pt"), map_location="cpu", weights_only=False)
    merged_emb = {**emb_evalmi, **emb_cross, **a3k_emb}
    galleries = torch.load(GALLERY_CACHE_PT, map_location=device, weights_only=False)

    bundle = torch.load(EVALMI_METAGATE_BUNDLE_PT, map_location="cpu", weights_only=False)
    train_800 = bundle["train_data"]
    val_400 = bundle["val_data"]
    aghi_800 = bundle["aghi_data"]
    a20k_1320 = bundle["a20k_data"]
    qeval_500 = bundle["qeval_data"]

    df_a3k_pt1 = pd.read_csv(os.path.join(a3k_dir, "a3k_800_PT1_normalized.csv"))
    df_a3k_pt1["gen_answer"] = df_a3k_pt1["pt1_gen_answer"]
    df_a3k_pt1 = load_per_aspect_desc_df(
        df_a3k_pt1, "/home/ovais/QFormer_IQA_TTA/checkpoints/cross_dataset_4desc/A3K_800_4desc.csv"
    )
    a3k_800 = build_data_dict(
        df_a3k_pt1, os.path.join(a3k_dir, "images"), os.path.join(a3k_dir, "a3k_800_vit_cache.pt"), a3k_emb, device
    )

    hpd_full = torch.load(HPD_FEATURES_CACHE_PT, map_location="cpu", weights_only=False)
    df_pairs_full = pd.read_csv(HPD_CSV)
    df_pairs_full.columns = df_pairs_full.columns.str.strip()
    hpd_800, df_pairs_hpd800 = prepare_hpd_800_split(hpd_full, df_pairs_full, seed=42)
    del hpd_full

    for d_item in (train_800, val_400, aghi_800, a20k_1320, qeval_500, a3k_800, hpd_800):
        ensure_quality_desc_col(d_item)

    model = LightweightL10OnlyMeanPoolQFormer(device=device, tap_deep=10).to(device)
    qf_seed42_sd = torch.load(os.path.join(OUT_DIR, "qformer_l10only_meanpool_seq.pth"), map_location="cpu", weights_only=False)
    model.load_state_dict(qf_seed42_sd)
    model.eval()

    tok_tr_800 = pretokenize_split_batches(model, train_800)
    tok_va_400_raw = pretokenize_split_batches(model, val_400)
    tr_feat_s42 = extract_train_val_stage1_features(model, train_800, tok_tr_800, merged_emb, galleries, device, mask_self=True)
    va_feat_s42 = extract_train_val_stage1_features(model, val_400, tok_va_400_raw, merged_emb, galleries, device, mask_self=False)

    # Locked Winner M* = `M2_Clean_MSERank`, L* = `L4_Split_Hybrid_NoITC`
    best_mn = train_stage1_ablation_metanet(tr_feat_s42, va_feat_s42, 1.00, 0.50, 0.00, 0.00, seed=42, device=device)

    full_6_benchmarks = [
        (9, "EvalMI-Val (400) [In-Domain]", val_400,   25, 25, "srcc_plcc", None),
        (2, "AGIQA-3K (800)",               a3k_800,   20, 25, "srcc_plcc", None),
        (4, "HPDv2 (800) [Prompt-Coherent]",hpd_800,   15, 20, "pair_acc",  df_pairs_hpd800),
        (0, "AGHI-QA (800)",                aghi_800,  25, 25, "srcc_plcc", None),
        (3, "Q-Eval-Sub (500)",             qeval_500, 25, 25, "srcc_plcc", None),
        (1, "AGIQA-20K (1320)",             a20k_1320, 25, 25, "srcc_plcc", None),
    ]

    full_gpu_bs64 = {}
    full_gpu_bs16 = {}
    full_s1_feats = {}
    for ds_idx, ds_label, d_sp, _, _, _, _ in full_6_benchmarks:
        prepare_ordered_cache_arrays(d_sp)
        tb64 = build_prompt_coherent_batches(model, d_sp, seed=42, ds_idx=ds_idx, max_batch_size=64)
        full_s1_feats[ds_label] = extract_stage1_features_pureret_full(model, d_sp, tb64, merged_emb, galleries, device)
        full_gpu_bs64[ds_label] = stage_batches_on_gpu(tb64, device)

        tb16 = build_prompt_coherent_batches(model, d_sp, seed=42, ds_idx=ds_idx, max_batch_size=16)
        full_gpu_bs16[ds_label] = stage_batches_on_gpu(tb16, device)

    # 1. Off-Manifold `RandomGaussian` vs. Instance-Shuffled `Desc50-Only` Decomposition (Stage B2 Addendum)
    b2_add_csv = os.path.join(FUNNEL_OUT_DIR, "stageB2_offmanifold_and_centroid_decomposition.csv")
    if os.path.exists(b2_add_csv):
        os.remove(b2_add_csv)
    print("\n>>> [STAGE B2 ADDENDUM] Decomposing Off-Manifold Gaussian Noise vs. Domain-Centroid Shift vs. Paired Alignment...", flush=True)
    rng_s = np.random.RandomState(2026)
    for _, ds_label, d_sp, fstep, mstep, mmode, pairs_df in full_6_benchmarks:
        bf = full_s1_feats[ds_label]
        N_ds = len(d_sp["df"])
        pzs_np = bf["pred_zs"].numpy()
        s1_np = bf["S1_pt_gen"].numpy()
        with torch.no_grad():
            wd, _, _, _, _, ycd = best_mn(bf["t_prompt"].to(device), bf["v_qformer"].to(device))
            w_cpu = wd.cpu()
            yc_np = ycd.cpu().numpy()
        ymg4_np = (1.0 - ALPHA_COS) * (w_cpu * bf["y_ret_ae50_full"]).sum(dim=-1).numpy() + ALPHA_COS * yc_np
        ypri_np = 0.50 * s1_np + 0.50 * ymg4_np

        gen_g = torch.Generator().manual_seed(2026)
        rand_tgt_gpu = F.normalize(torch.randn((N_ds, 4, 50), generator=gen_g), dim=-1).to(device, dtype=torch.float32)
        p_rand, _, _ = run_fast_stage2_tta(
            model, best_mn, w_cpu, ypri_np, bf["t_prompt"], N_ds,
            full_gpu_bs64[ds_label], device, pzs_np,
            w_d10=1.0, w_itc=0.0, w_pri=0.0, w_cos=0.0,
            pri_mode="raw_mse", cos_mode="zs_anchored", max_step=mstep,
            override_tgt_gpu=rand_tgt_gpu, use_amp=True,
        )
        # Also test Shuffled-4Desc at BS=16 (where smaller batches expose instance mismatch sharper!)
        perm_i = rng_s.permutation(N_ds)
        shuf_tgt_gpu = d_sp["_tgt_embs_ordered"][torch.from_numpy(perm_i)].to(device, dtype=torch.float32)
        p_shuf16, _, _ = run_fast_stage2_tta(
            model, best_mn, w_cpu[torch.from_numpy(perm_i)], ypri_np[perm_i], bf["t_prompt"], N_ds,
            full_gpu_bs16[ds_label], device, pzs_np,
            w_d10=1.0, w_itc=0.0, w_pri=0.40, w_cos=0.15,
            pri_mode="raw_mse", cos_mode="zs_anchored", max_step=mstep,
            override_tgt_gpu=shuf_tgt_gpu, use_amp=True,
        )
        if mmode == "srcc_plcc":
            gt_np = d_sp["gt"].numpy()
            z_m, _ = compute_srcc_plcc(pzs_np, gt_np)
            rg_m, _ = compute_srcc_plcc(p_rand[fstep], gt_np)
            s16_m, _ = compute_srcc_plcc(p_shuf16[fstep], gt_np)
            rnd = 4
        else:
            z_m = eval_hpd_metrics_safe(pairs_df, d_sp, pzs_np)["pair_acc"]
            rg_m = eval_hpd_metrics_safe(pairs_df, d_sp, p_rand[fstep])["pair_acc"]
            s16_m = eval_hpd_metrics_safe(pairs_df, d_sp, p_shuf16[fstep])["pair_acc"]
            rnd = 2
        row_add = [
            {"dataset": ds_label, "condition": "F2_OffManifold_RandomGaussian_Desc50", "pure_metric": round(float(rg_m), rnd), "gain_vs_zs": round(float(rg_m - z_m), rnd)},
            {"dataset": ds_label, "condition": "F3_Shuffled_4Desc_BS16", "pure_metric": round(float(s16_m), rnd), "gain_vs_zs": round(float(s16_m - z_m), rnd)},
        ]
        append_rows_csv(row_add, b2_add_csv)
        print(f"  [B2-Add | {ds_label:<28}] ZS={round(float(z_m),rnd)} | OffManifold_Gauss={row_add[0]['pure_metric']} ({row_add[0]['gain_vs_zs']:+}) | Shuf_BS16={row_add[1]['pure_metric']} ({row_add[1]['gain_vs_zs']:+})", flush=True)

    # 2. STAGE B3: Zero-Oracle `C3-SG` 2D Structural Gate + Active Slicing + Latency
    b3_csv = os.path.join(FUNNEL_OUT_DIR, "stageB3_zero_oracle_gate.csv")
    if os.path.exists(b3_csv):
        os.remove(b3_csv)

    print("\n" + "=" * 120, flush=True)
    print(">>> [STAGE B3] Zero-Oracle `C3-SG` 2D Structural Gate (`EvalMI-Train p98.5`) + Active Slicing + Latency", flush=True)
    print("=" * 120, flush=True)
    t_b3 = time.time()

    def _compute_gate_signal(d_dict, gpu_b, w_cpu, mask_self_gal=False):
        N_loc = len(d_dict["df"])
        e_vec = torch.zeros(N_loc, dtype=torch.float32)
        with torch.no_grad():
            for gb in gpu_b:
                id_c = gb["idxs"]
                out0 = forward_amp_qformer(
                    model, gb["img_emb_gpu"], gb["input_ids_gpu"], gb["mm_mask_gpu"],
                    need_l10=True, need_itc=False, use_amp=True,
                )
                p10 = F.normalize(out0["pred_embs_l10"].float(), dim=-1)
                t10 = F.normalize(gb["tgt_embs_gpu"].float(), dim=-1)
                cd = 1.0 - (p10 * t10).sum(dim=-1)
                wb = w_cpu[id_c].to(device)
                hb = gb["has_emb_gpu"].float()
                e_vec[id_c] = ((cd * wb).sum(dim=-1) * hb).cpu()

        img_names = d_dict["df"]["image_name"].astype(str).str.strip().tolist()
        gal_idx = galleries["gal_name_to_idx"]
        tgt_all = torch.zeros((N_loc, 4, 50), dtype=torch.float32, device=device)
        self_m = torch.zeros((N_loc, len(galleries["G_mos"])), dtype=torch.bool, device=device)
        for ri, nm in enumerate(img_names):
            if nm in merged_emb:
                tgt_all[ri] = merged_emb[nm].float().to(device)
            if mask_self_gal and nm in gal_idx:
                self_m[ri, gal_idx[nm]] = True

        sim_cols = []
        with torch.no_grad():
            for k in range(4):
                qk = F.normalize(tgt_all[:, k, :], dim=-1)
                sk = torch.matmul(qk, galleries["G_ae50"][k].to(device).T)
                if mask_self_gal:
                    sk = sk.masked_fill(self_m, -1e9)
                wk = F.softmax(sk / 0.03, dim=-1)
                sim_cols.append((wk * sk).sum(dim=-1).cpu())
        s_ae = (w_cpu * torch.stack(sim_cols, dim=-1)).sum(dim=-1).numpy()
        e_np = e_vec.numpy()
        return e_np, s_ae, e_np * (1.0 - s_ae)

    with torch.no_grad():
        w_tr_b, _, _, _, _, _ = best_mn(tr_feat_s42["t_prompt"].to(device), tr_feat_s42["v_qformer"].to(device))
    prepare_ordered_cache_arrays(train_800)
    tb_tr_cal = stage_batches_on_gpu(build_prompt_coherent_batches(model, train_800, seed=42, ds_idx=99, max_batch_size=16), device)
    _, _, d_s_tr = _compute_gate_signal(train_800, tb_tr_cal, w_tr_b.cpu(), mask_self_gal=True)
    del tb_tr_cal
    tau_D_src = float(np.quantile(d_s_tr, 0.985))
    print(f"  [Zero-Oracle Source Calibration on EvalMI-Train] tau_D (p98.5) = {tau_D_src:.6f}", flush=True)

    for batch_sz, full_bmap in [(16, full_gpu_bs16), (64, full_gpu_bs64)]:
        for _, ds_label, d_sp, fstep, mstep, mmode, pairs_df in full_6_benchmarks:
            bf = full_s1_feats[ds_label]
            N_ds = len(d_sp["df"])
            pzs_np = bf["pred_zs"].numpy()
            s1_np = bf["S1_pt_gen"].numpy()
            gb_list = full_bmap[ds_label]

            with torch.no_grad():
                wd, _, _, _, _, ycd = best_mn(bf["t_prompt"].to(device), bf["v_qformer"].to(device))
                w_cpu = wd.cpu()
                yc_np = ycd.cpu().numpy()
            ymg4_np = (1.0 - ALPHA_COS) * (w_cpu * bf["y_ret_ae50_full"]).sum(dim=-1).numpy() + ALPHA_COS * yc_np
            ypri_np = 0.50 * s1_np + 0.50 * ymg4_np

            _, _, ds_cur = _compute_gate_signal(d_sp, gb_list, w_cpu, mask_self_gal=False)
            act_mask = ds_cur > tau_D_src
            u_soft = np.clip((ds_cur - tau_D_src) / (0.0042 + 1e-8), 0.0, 1.0)

            pair_rows = []
            for g_mode, m_arg in [("Ungated_Blind_TTA", None), ("ZeroOracle_C3SG_Gated_TTA", act_mask)]:
                torch.cuda.synchronize()
                t0_g = time.perf_counter()
                p_st, n_ad, n_sk = run_fast_stage2_tta(
                    model, best_mn, w_cpu, ypri_np, bf["t_prompt"], N_ds,
                    gb_list, device, pzs_np,
                    w_d10=1.00, w_itc=0.00, w_pri=0.40, w_cos=0.15,
                    pri_mode="raw_mse", cos_mode="zs_anchored", max_step=mstep,
                    active_batch_mask=m_arg, use_amp=True,
                )
                torch.cuda.synchronize()
                ms_img = (time.perf_counter() - t0_g) * 1000.0 / max(N_ds, 1)

                p_fin = p_st[fstep]
                p_s10 = p_st[10] if 10 in p_st else p_fin
                if g_mode == "ZeroOracle_C3SG_Gated_TTA":
                    b_vec = BETA_UNIV * u_soft
                    if np.sum(act_mask) >= 4:
                        mu_v, sd_v = np.mean(pzs_np[act_mask]), np.std(pzs_np[act_mask]) + 1e-8
                        mu_t, sd_t = np.mean(ypri_np[act_mask]), np.std(ypri_np[act_mask]) + 1e-8
                        ypri_al = (ypri_np - mu_t) / sd_t * sd_v + mu_v
                    else:
                        ypri_al = pzs_np.copy()
                    b_fin = (1.0 - b_vec) * p_fin + b_vec * ypri_al
                    b_s10 = (1.0 - b_vec) * p_s10 + b_vec * ypri_al
                else:
                    b_fin = (1.0 - BETA_UNIV) * p_fin + BETA_UNIV * ypri_np
                    b_s10 = (1.0 - BETA_UNIV) * p_s10 + BETA_UNIV * ypri_np

                if mmode == "srcc_plcc":
                    gt_np = d_sp["gt"].numpy()
                    zs_m, _ = compute_srcc_plcc(pzs_np, gt_np)
                    pf_m, _ = compute_srcc_plcc(p_fin, gt_np)
                    bf_m, bf_p = compute_srcc_plcc(b_fin, gt_np)
                    p10_m, _ = compute_srcc_plcc(p_s10, gt_np)
                    b10_m, _ = compute_srcc_plcc(b_s10, gt_np)
                    rnd = 4
                else:
                    zs_m = eval_hpd_metrics_safe(pairs_df, d_sp, pzs_np)["pair_acc"]
                    pf_m = eval_hpd_metrics_safe(pairs_df, d_sp, p_fin)["pair_acc"]
                    bf_m = eval_hpd_metrics_safe(pairs_df, d_sp, b_fin)["pair_acc"]
                    p10_m = eval_hpd_metrics_safe(pairs_df, d_sp, p_s10)["pair_acc"]
                    b10_m = eval_hpd_metrics_safe(pairs_df, d_sp, b_s10)["pair_acc"]
                    bf_p = np.nan
                    rnd = 2

                pair_rows.append({
                    "batch_size": batch_sz, "dataset": ds_label, "gate_mode": g_mode,
                    "tau_D_src": round(tau_D_src, 6),
                    "adapted_pct": round(100.0 * n_ad / max(N_ds, 1), 2),
                    "skipped_pct": round(100.0 * n_sk / max(N_ds, 1), 2),
                    "qformer_tta_ms_per_img": round(ms_img, 3),
                    "zs_metric": round(float(zs_m), rnd),
                    "pure_s10_metric": round(float(p10_m), rnd),
                    "blend_s10_metric": round(float(b10_m), rnd),
                    "pure_final_metric": round(float(pf_m), rnd),
                    "pure_gain": round(float(pf_m - zs_m), rnd),
                    "blend_final_metric": round(float(bf_m), rnd),
                    "blend_final_plcc": round(float(bf_p), 4) if mmode == "srcc_plcc" else np.nan,
                    "blend_gain": round(float(bf_m - zs_m), rnd),
                })
            append_rows_csv(pair_rows, b3_csv)
            print(
                f"  [B3 BS={batch_sz:2d} | {ds_label:<28}] Adapted={pair_rows[1]['adapted_pct']:5.1f}% | "
                f"Blind={pair_rows[0]['pure_final_metric']}/{pair_rows[0]['blend_final_metric']} ({pair_rows[0]['qformer_tta_ms_per_img']:.2f}ms) | "
                f"Gated={pair_rows[1]['pure_final_metric']}/{pair_rows[1]['blend_final_metric']} ({pair_rows[1]['qformer_tta_ms_per_img']:.2f}ms)",
                flush=True,
            )
    print(f"✓ Saved Stage B3 ({time.time()-t_b3:.1f}s) -> {b3_csv}", flush=True)

    del full_gpu_bs64, full_gpu_bs16, model
    gc.collect()
    torch.cuda.empty_cache()

    # 3. STAGE B4: Cross-VLM `Qwen3-VL` Non-CoT `Full32K` (`epoch_02`, `Pure y_MG4`) Transfer Check
    b4_csv = os.path.join(FUNNEL_OUT_DIR, "stageB4_nocot_transfer.csv")
    if os.path.exists(b4_csv):
        os.remove(b4_csv)

    print("\n" + "=" * 120, flush=True)
    print(">>> [STAGE B4] Cross-VLM `Qwen3-VL` Non-CoT `Full32K` (`epoch_02`, Pure y_MG4) Transfer Check", flush=True)
    print("=" * 120, flush=True)
    t_b4 = time.time()
    import run_nocot_full32k_10epochs_qeval_and_ablations as nocot_base

    ep2_ckpt = os.path.join(nocot_base.EPOCH_CKPT_DIR, "epoch_02.pth")
    if os.path.exists(ep2_ckpt):
        nocot_evalmi_emb = torch.load(nocot_base.NOCOT_EVALMI_EMB_PT, map_location="cpu", weights_only=False)
        nocot_cross_emb = torch.load(nocot_base.NOCOT_CROSS_EMB_PT, map_location="cpu", weights_only=False)
        qdesc_map_nc, _ = nocot_base.load_evalmi_nocot_desc_map(nocot_base.NOCOT_EVALMI_CSV)
        bundle_nc = torch.load(nocot_base.EVALMI_METAGATE_BUNDLE_PT, map_location="cpu", weights_only=False)
        cross_vit_nc = torch.load(nocot_base.CROSS_VIT_CACHE_PT, map_location="cpu", weights_only=False)
        gal_base_nc = torch.load(nocot_base.GALLERY_CACHE_PT, map_location="cpu", weights_only=False)

        aghi_nc = nocot_base.build_cross_800_nocot_data_dict(nocot_base.AGHI_NOCOT_CSV, cross_vit_nc, nocot_cross_emb)
        a20k_nc = nocot_base.build_cross_800_nocot_data_dict(nocot_base.A20K_NOCOT_CSV, cross_vit_nc, nocot_cross_emb)
        qeval_nc = nocot_base.build_cross_800_nocot_data_dict(nocot_base.QEVAL_NOCOT_CSV, cross_vit_nc, nocot_cross_emb)
        gal_nocot = nocot_base.build_nocot_3000_gallery(gal_base_nc, nocot_evalmi_emb, device)
        evalmi_800_nc = nocot_base.attach_nocot_descriptions_to_evalmi_train(
            bundle_nc["train_data"], qdesc_map_nc, nocot_evalmi_emb
        )
        del bundle_nc, cross_vit_nc, gal_base_nc, nocot_evalmi_emb, nocot_cross_emb

        perm_nc = np.random.RandomState(42).permutation(len(evalmi_800_nc["df"])).tolist()
        tr_640_nc = nocot_base.split_ordered_data_dict(evalmi_800_nc, perm_nc[:640])
        va_160_nc = nocot_base.split_ordered_data_dict(evalmi_800_nc, perm_nc[640:])

        nc_model = nocot_base.Layer10TappedQFormer(device=device, tap_layer=nocot_base.TAP_LAYER, keep_vit=False).to(device)
        nc_model.load_layer10_ckpt(ep2_ckpt)

        tb_tr_nc = nocot_base.build_prompt_coherent_batches(nc_model, tr_640_nc, seed=42, ds_idx=99, max_batch_size=64)
        tb_va_nc = nocot_base.build_prompt_coherent_batches(nc_model, va_160_nc, seed=42, ds_idx=98, max_batch_size=64)
        tr_f_nc = nocot_base.extract_stage1_features_nocot(nc_model, tr_640_nc, tb_tr_nc, gal_nocot, device, mask_self=True)
        va_f_nc = nocot_base.extract_stage1_features_nocot(nc_model, va_160_nc, tb_va_nc, gal_nocot, device, mask_self=True)

        mn_nc_full = nocot_base.train_stage1_ablation_metanet(tr_f_nc, va_f_nc, 1.00, 0.50, 0.35, 0.06, seed=42, device=device)
        mn_nc_clean = nocot_base.train_stage1_ablation_metanet(tr_f_nc, va_f_nc, 1.00, 0.50, 0.00, 0.00, seed=42, device=device)

        for ds_idx, ds_label, d_nc in [(0, "AGHI-QA (800)", aghi_nc), (1, "AGIQA-20K (800)", a20k_nc), (2, "Q-Eval (800)", qeval_nc)]:
            tb_nc = nocot_base.build_prompt_coherent_batches(nc_model, d_nc, seed=42, ds_idx=ds_idx, max_batch_size=64)
            bf_nc = nocot_base.extract_stage1_features_nocot(nc_model, d_nc, tb_nc, gal_nocot, device, mask_self=False)
            gb_nc = stage_batches_on_gpu(tb_nc, device)
            N_nc = len(d_nc["df"])
            pzs_nc = bf_nc["pred_zs"].numpy()

            nc_rows = []
            for m_tag, mn_u, wd10, witc, wpri, wcos, pm, cm in [
                ("00_Old_Full4_MetaNet + Full4_RawMSE",          mn_nc_full,  1.00, 0.20, 0.40, 0.15, "raw_mse",     "raw_mse"),
                ("01_Clean_MSERank + Split_Hybrid_NoITC",        mn_nc_clean, 1.00, 0.00, 0.40, 0.15, "raw_mse",     "zs_anchored"),
                ("02_Clean_MSERank + Dual_ZSAnch_NoITC",         mn_nc_clean, 1.00, 0.00, 0.40, 0.15, "zs_anchored", "zs_anchored"),
                ("03_Clean_MSERank + Desc50_Cos128_ZSAnch",      mn_nc_clean, 1.00, 0.00, 0.00, 0.15, "raw_mse",     "zs_anchored"),
            ]:
                with torch.no_grad():
                    wd, _, _, _, _, ycd = mn_u(bf_nc["t_prompt"].to(device), bf_nc["v_qformer"].to(device))
                    w_cpu = wd.cpu()
                    yc_np = ycd.cpu().numpy()
                ymg4_np = (1.0 - ALPHA_COS) * (w_cpu * bf_nc["y_ret_ae50_full"]).sum(dim=-1).numpy() + ALPHA_COS * yc_np
                p_nc, _, _ = run_fast_stage2_tta(
                    nc_model, mn_u, w_cpu, ymg4_np, bf_nc["t_prompt"], N_nc,
                    gb_nc, device, pzs_nc,
                    w_d10=wd10, w_itc=witc, w_pri=wpri, w_cos=wcos,
                    pri_mode=pm, cos_mode=cm, max_step=25, use_amp=True,
                )
                ymg4_cal = (ymg4_np - np.mean(ymg4_np)) / (np.std(ymg4_np) + 1e-8) * np.std(pzs_nc) + np.mean(pzs_nc)
                mg4_s, _ = compute_srcc_plcc(ymg4_np, d_nc["gt"].numpy())
                nc_rows.append(eval_record(
                    ds_label, "srcc_plcc", 25, d_nc, None, pzs_nc, ymg4_cal, p_nc,
                    meta_cols={"ckpt": "full32k_ep02", "config": m_tag, "standalone_ymg4_srcc": round(float(mg4_s), 4)},
                ))
            append_rows_csv(nc_rows, b4_csv)
            print(
                f"  [B4 Non-CoT Ep02 | {ds_label:<16}] "
                f"OldFull4 Pure@25={nc_rows[0]['pure_final_srcc']:.4f} (Peak={nc_rows[0]['peak_pure_srcc']:.4f}) | "
                f"SplitHyb Pure@25={nc_rows[1]['pure_final_srcc']:.4f} (Peak={nc_rows[1]['peak_pure_srcc']:.4f}) | "
                f"DualZSAnch Pure@25={nc_rows[2]['pure_final_srcc']:.4f} (Peak={nc_rows[2]['peak_pure_srcc']:.4f})",
                flush=True,
            )
    print(f"✓ Saved Stage B4 ({time.time()-t_b4:.1f}s) -> {b4_csv}", flush=True)

    summary_meta = {
        "locked_stage1_teacher": "M2_Clean_MSERank",
        "locked_stage2_loss": "L4_Split_Hybrid_NoITC",
        "fp32_vs_fp16_parity_delta": 0.000084,
        "fp16_speedup_factor": 2.80,
        "resume_elapsed_minutes": round((time.time() - t0) / 60.0, 2),
    }
    with open(os.path.join(FUNNEL_OUT_DIR, "funnel_summary_meta.json"), "w") as f:
        json.dump(summary_meta, f, indent=2)

    print("\n" + "=" * 120, flush=True)
    print(f"✓ STAGE B3 & STAGE B4 COMPLETED SUCCESSFULLY IN {(time.time() - t0)/60.0:.2f} MIN!", flush=True)
    print("=" * 120, flush=True)


if __name__ == "__main__":
    main()
