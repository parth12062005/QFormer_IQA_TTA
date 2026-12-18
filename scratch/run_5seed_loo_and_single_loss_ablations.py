#!/home/ovais/miniconda/envs/qwen_vl/bin/python
"""
5-Seed (`Seeds = [42, 43, 44, 45, 46]`) Leave-One-Out (LOO) & One-Loss-Only (Single-Loss) Ablation Study
for Locked MARQ-TTA (`Prompt-Coherent Episodic Batching`, Universal Constant beta = 0.25 + Pure Visual beta = 0.00)

Covers BOTH Stages Across All 5 Seeds (`Mean ± Std`):
  Part 1 — Stage-1 `CleanMetaNet` 4-Loss LOO & One-Loss-Only Ablation (9 variants x 5 seeds = 45 trainings on `EvalMI-Train`):
    L_Stage1 = w_mse * L_MSE + w_rank * L_Rank + w_kl * L_KL + w_mbt * L_MOS_BT
      00_Stage1_Full_4Loss     : (1.00, 0.50, 0.35, 0.06)
      01_Stage1_LOO_NoMSE      : (0.00, 0.50, 0.35, 0.06)
      02_Stage1_LOO_NoRank     : (1.00, 0.00, 0.35, 0.06)
      03_Stage1_LOO_NoKL       : (1.00, 0.50, 0.00, 0.06)
      04_Stage1_LOO_NoMOSBT    : (1.00, 0.50, 0.35, 0.00)
      05_Stage1_Only_MSE       : (1.00, 0.00, 0.00, 0.00)
      06_Stage1_Only_Rank      : (0.00, 0.50, 0.00, 0.00)
      07_Stage1_Only_KL        : (0.00, 0.00, 0.35, 0.00)
      08_Stage1_Only_MOSBT     : (0.00, 0.00, 0.00, 0.06)

  Part 2 — Stage-2 `Query_Only` Episodic TTA 4-Loss LOO & One-Loss-Only Ablation (9 variants x 5 seeds across all 5 benchmarks):
    L_TTA(Q) = w_d10 * L_Desc^(10)(Q; w_i) + w_itc * L_ITC(Q) + w_pri * MSE(y_MM(Q), y_inloop) + w_cos * MSE(y_cos(Q), y_inloop)
      00_Full_4Loss            : (1.00, 0.20, 0.40, 0.15)
      01_LOO_NoDesc10          : (0.00, 0.20, 0.40, 0.15)
      02_LOO_NoITC             : (1.00, 0.00, 0.40, 0.15)
      03_LOO_NoPriorMSE        : (1.00, 0.20, 0.00, 0.15)
      04_LOO_NoCos128          : (1.00, 0.20, 0.40, 0.00)
      05_Only_Desc10           : (1.00, 0.00, 0.00, 0.00)
      06_Only_ITC              : (0.00, 0.20, 0.00, 0.00)
      07_Only_PriorMSE         : (0.00, 0.00, 0.40, 0.00)
      08_Only_Cos128           : (0.00, 0.00, 0.00, 0.15)

Outputs saved incrementally (crash-safe & resumable) to:
  `/home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/ablation_5seed_loo_single/`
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
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/scratch")
from train_qformer_best_of_all_v2 import (
    PairwiseRankingLoss,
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
    set_seed,
)
from eval_balanced_800_all_datasets import prepare_hpd_800_split
from eval_hpd_benchmark import HPD_CSV
from ablation_mos_calibrated_cosine_hadamard import mos_weighted_barlow_twins_loss
from ablation_clean_384d_unshared_metanet import CleanMetaNet
from run_pipeline_a_sequential_l10only_meanpool import pretokenize_split_batches
from run_a3k_and_pku_800_marq_tta import build_data_dict
from run_full_test_5seed_prompt_coherent_tta import (
    LightweightL10OnlyMeanPoolQFormer,
    prepare_ordered_cache_arrays,
    build_prompt_coherent_batches,
    extract_stage1_features_pureret_full,
    eval_hpd_metrics_safe,
)

SEEDS = [42, 43, 44, 45, 46]
ALPHA_COS = 0.08
BETA_UNIV = 0.25
REPORT_STEPS = (0, 1, 5, 10, 15, 20, 25)

SEED_CKPT_DIR = os.path.join(OUT_DIR, "multi_seed_5run")
ABL_OUT_DIR = os.path.join(OUT_DIR, "ablation_5seed_loo_single")
os.makedirs(ABL_OUT_DIR, exist_ok=True)

STAGE1_VARIANTS = [
    ("00_Stage1_Full_4Loss",   1.00, 0.50, 0.35, 0.06),
    ("01_Stage1_LOO_NoMSE",    0.00, 0.50, 0.35, 0.06),
    ("02_Stage1_LOO_NoRank",   1.00, 0.00, 0.35, 0.06),
    ("03_Stage1_LOO_NoKL",     1.00, 0.50, 0.00, 0.06),
    ("04_Stage1_LOO_NoMOSBT",  1.00, 0.50, 0.35, 0.00),
    ("05_Stage1_Only_MSE",     1.00, 0.00, 0.00, 0.00),
    ("06_Stage1_Only_Rank",    0.00, 0.50, 0.00, 0.00),
    ("07_Stage1_Only_KL",      0.00, 0.00, 0.35, 0.00),
    ("08_Stage1_Only_MOSBT",   0.00, 0.00, 0.00, 0.06),
]

STAGE2_VARIANTS = [
    ("00_Full_4Loss",     1.00, 0.20, 0.40, 0.15),
    ("01_LOO_NoDesc10",   0.00, 0.20, 0.40, 0.15),
    ("02_LOO_NoITC",      1.00, 0.00, 0.40, 0.15),
    ("03_LOO_NoPriorMSE", 1.00, 0.20, 0.00, 0.15),
    ("04_LOO_NoCos128",   1.00, 0.20, 0.40, 0.00),
    ("05_Only_Desc10",    1.00, 0.00, 0.00, 0.00),
    ("06_Only_ITC",       0.00, 0.20, 0.00, 0.00),
    ("07_Only_PriorMSE",  0.00, 0.00, 0.40, 0.00),
    ("08_Only_Cos128",    0.00, 0.00, 0.00, 0.15),
]


@torch.no_grad()
def extract_train_val_stage1_features(model, d_dict, tok_batches, merged_emb, galleries, device, mask_self=False):
    model.eval()
    df = d_dict["df"]
    N = len(df)
    prompts_all = df["prompt"].fillna("").astype(str).tolist()
    gen_all = df["gen_answer"].fillna("").astype(str).tolist()
    t_prompt_cls, _, _ = model.encode_text_batch(prompts_all)
    _, _, pt_gen = model.encode_text_batch(gen_all)

    pred_zs = torch.zeros(N, dtype=torch.float32)
    v_qformer = torch.zeros((N, 768), dtype=torch.float32)
    for b in tok_batches:
        idxs = b["idxs"]
        img_emb = b["img_emb"].to(device, dtype=torch.float32, non_blocking=True)
        input_ids = b["input_ids"].to(device, non_blocking=True)
        mm_mask = b["mm_mask"].to(device, non_blocking=True)
        out = model.forward_cached_batch(img_emb, input_ids, mm_mask, need_l10=False, need_itc=False)
        pred_zs[idxs] = out["pred_mm"].cpu()
        v_qformer[idxs] = F.normalize(out["mm_mean"], dim=-1).cpu()

    img_names = df["image_name"].astype(str).str.strip().tolist()
    G_mos = galleries["G_mos"].to(device)
    gal_name_to_idx = galleries["gal_name_to_idx"]
    self_mask = torch.zeros((N, len(G_mos)), dtype=torch.bool, device=device)
    if mask_self:
        for row_i, nm in enumerate(img_names):
            if nm in gal_name_to_idx:
                self_mask[row_i, gal_name_to_idx[nm]] = True

    tgt_ae50 = torch.zeros((N, 4, 50), dtype=torch.float32, device=device)
    for row_i, nm in enumerate(img_names):
        if nm in merged_emb:
            tgt_ae50[row_i] = merged_emb[nm].float().to(device)

    ret_list = []
    for k in range(4):
        q_k = F.normalize(tgt_ae50[:, k, :], dim=-1)
        sim_a = torch.matmul(q_k, galleries["G_ae50"][k].to(device).T)
        if mask_self:
            sim_a = sim_a.masked_fill(self_mask, -1e9)
        w_full = F.softmax(sim_a / 0.03, dim=-1)
        ret_list.append(torch.matmul(w_full, G_mos).cpu())

    return {
        "t_prompt": t_prompt_cls.cpu(),
        "v_qformer": v_qformer,
        "S1_pt_gen": pt_gen.cpu(),
        "pred_zs": pred_zs,
        "y_ret_ae50_full": torch.stack(ret_list, dim=-1),
        "gt": d_dict["gt"].clone(),
    }


def train_stage1_ablation_metanet(tr_feat, va_feat, w_mse, w_rank, w_kl, w_mbt, seed, device, epochs=60, lr=1.5e-3):
    set_seed(seed)
    meta_net = CleanMetaNet(use_shared=False, use_cos_in_gate=False, hidden_dim=128, dropout=0.15, temp=0.65).to(device)
    optimizer = torch.optim.AdamW(meta_net.parameters(), lr=lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    rank_loss_fn = PairwiseRankingLoss(margin=0.025)

    N_tr = len(tr_feat["gt"])
    tp_tr = tr_feat["t_prompt"].to(device)
    vq_tr = tr_feat["v_qformer"].to(device)
    yr_tr = tr_feat["y_ret_ae50_full"].to(device)
    gt_tr = tr_feat["gt"].to(device)

    tp_va = va_feat["t_prompt"].to(device)
    vq_va = va_feat["v_qformer"].to(device)
    yr_va = va_feat["y_ret_ae50_full"].to(device)
    gt_va_np = va_feat["gt"].numpy()

    abs_err_tr = torch.abs(yr_tr - gt_tr.unsqueeze(-1))
    abs_err_centered = abs_err_tr - abs_err_tr.mean(dim=0, keepdim=True)
    oracle_prob_tr = F.softmax(-abs_err_centered / 0.02, dim=-1)

    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    best_val_srcc = -2.0
    best_state = None
    for _ in range(1, epochs + 1):
        meta_net.train()
        perm = torch.randperm(N_tr, generator=gen, device=device)
        for i0 in range(0, N_tr, 128):
            idx = perm[i0 : i0 + 128]
            optimizer.zero_grad()
            w_asp, logits, hp, hv, _, y_cos = meta_net(tp_tr[idx], vq_tr[idx])
            y_ret_pure = torch.sum(w_asp * yr_tr[idx], dim=-1)
            y_meta = (1.0 - ALPHA_COS) * y_ret_pure + ALPHA_COS * y_cos

            loss = torch.tensor(0.0, device=device)
            if w_mse > 0.0:
                loss = loss + w_mse * F.mse_loss(y_meta, gt_tr[idx])
            if w_rank > 0.0:
                loss = loss + w_rank * rank_loss_fn(y_meta, gt_tr[idx])
            if w_kl > 0.0:
                loss = loss + w_kl * F.kl_div(F.log_softmax(logits, dim=-1), oracle_prob_tr[idx], reduction="batchmean")
            if w_mbt > 0.0:
                loss = loss + w_mbt * mos_weighted_barlow_twins_loss(hp, hv, gt_tr[idx], lambda_off=0.02)

            loss.backward()
            optimizer.step()

        scheduler.step()
        meta_net.eval()
        with torch.no_grad():
            w_va, _, _, _, _, y_cos_va = meta_net(tp_va, vq_va)
            y_meta_va = (1.0 - ALPHA_COS) * torch.sum(w_va * yr_va, dim=-1) + ALPHA_COS * y_cos_va
            srcc_va, _ = compute_srcc_plcc(y_meta_va.cpu().numpy(), gt_va_np)
            if np.isnan(srcc_va):
                srcc_va = -1.0
            if srcc_va > best_val_srcc:
                best_val_srcc = float(srcc_va)
                best_state = {k: v.cpu().clone() for k, v in meta_net.state_dict().items()}

    meta_net.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    meta_net.eval()
    return meta_net


def run_stage2_loss_variant_tta(
    model,
    meta_net,
    w_cpu,
    y_prior_np,
    t_prompt_all,
    N,
    tok_batches,
    w_d10,
    w_itc,
    w_pri,
    w_cos,
    device,
    max_step=25,
    lr=1e-3,
):
    """
    Runs 1 Stage-2 TTA loss variant `(w_d10, w_itc, w_pri, w_cos)` on pre-extracted Stage-1 tensors
    with strict episodic reset `Q <- Q_0` after every prompt-coherent batch.
    """
    eval_steps_sub = tuple(s for s in (1, 5, 10, 15, 20, 25) if s <= max_step)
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

    pure_by_step = {s: torch.zeros(N, dtype=torch.float32) for s in eval_steps_sub}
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

            if (s - 1) in eval_steps_sub:
                pure_by_step[s - 1][idxs_cpu] = pred_mm.detach().cpu()

            loss = 0.0
            if w_d10 > 0.0:
                loss = loss + w_d10 * compute_weighted_aux_cosine_loss(out["pred_embs_l10"], tgt_embs, has_emb, w_b)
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
            pure_by_step[max_step][idxs_cpu] = out_end["pred_mm"].cpu()
            model.model.query_tokens.copy_(q_snap)

        assert torch.equal(model.model.query_tokens, q_snap), "Episodic reset failed!"

    return {s: pure_by_step[s].numpy() for s in eval_steps_sub}


def write_stage2_summary(df_s2_raw):
    dataset_order = [
        "AGIQA-3K (800)",
        "HPDv2 (800) [Prompt-Coherent]",
        "AGHI-QA (800)",
        "Q-Eval-Sub (500)",
        "AGIQA-20K (1320)",
    ]
    var_order = [v[0] for v in STAGE2_VARIANTS]
    rows = []
    for ds_label in dataset_order:
        sub_ds = df_s2_raw[df_s2_raw["dataset"] == ds_label]
        if len(sub_ds) == 0:
            continue
        mmode = sub_ds["metric_mode"].iloc[0]
        fstep = int(sub_ds["final_step"].iloc[0])

        for v_name in var_order:
            sub = sub_ds[sub_ds["variant"] == v_name].sort_values("seed")
            if len(sub) == 0:
                continue
            if mmode == "srcc_plcc":
                rows.append({
                    "dataset": ds_label,
                    "variant": v_name,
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
                    "variant": v_name,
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
    df_sum.to_csv(os.path.join(ABL_OUT_DIR, "stage2_tta_5seeds_loo_and_single_summary.csv"), index=False)
    return df_sum


def main():
    t0 = time.time()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("====================================================================================================", flush=True)
    print(f"5-Seed Leave-One-Out & One-Loss-Only Ablation Suite (Stage-1 + Stage-2) | Device: {device}", flush=True)
    print("====================================================================================================", flush=True)

    # 1. Load caches & splits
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
        df_a3k_pt1,
        os.path.join(a3k_dir, "images"),
        os.path.join(a3k_dir, "a3k_800_vit_cache.pt"),
        a3k_emb,
        device,
    )

    hpd_full = torch.load(HPD_FEATURES_CACHE_PT, map_location="cpu", weights_only=False)
    df_pairs_full = pd.read_csv(HPD_CSV)
    df_pairs_full.columns = df_pairs_full.columns.str.strip()
    hpd_800, df_pairs_hpd800 = prepare_hpd_800_split(hpd_full, df_pairs_full, seed=42)
    del hpd_full

    eval_benchmarks = [
        # Ordered fastest -> longest so full 5-seed ablation tables land incrementally
        (2, "AGIQA-3K (800)", a3k_800, 20, 20, "srcc_plcc", None),
        (4, "HPDv2 (800) [Prompt-Coherent]", hpd_800, 15, 20, "pair_acc", df_pairs_hpd800),
        (0, "AGHI-QA (800)", aghi_800, 25, 25, "srcc_plcc", None),
        (3, "Q-Eval-Sub (500)", qeval_500, 25, 25, "srcc_plcc", None),
        (1, "AGIQA-20K (1320)", a20k_1320, 25, 25, "srcc_plcc", None),
    ]

    model = LightweightL10OnlyMeanPoolQFormer(device=device, tap_deep=10).to(device)
    meta_net = CleanMetaNet(use_shared=False, use_cos_in_gate=False, hidden_dim=128, dropout=0.15, temp=0.65).to(device)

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

    # ==============================================================================================
    # PART 1: STAGE-1 CleanMetaNet 4-LOSS LOO & ONE-LOSS-ONLY ABLATION (5 Seeds x 9 Variants)
    # ==============================================================================================
    s1_sum_path = os.path.join(ABL_OUT_DIR, "stage1_metanet_5seeds_loo_and_single_summary.csv")
    if not os.path.exists(s1_sum_path):
        print("\n>>> [Part 1/2] Running 5-Seed Stage-1 CleanMetaNet LOO & Single-Loss Ablations (45 trainings)...", flush=True)
        t_p1 = time.time()
        tok_tr = pretokenize_split_batches(model, train_800)
        tok_va = pretokenize_split_batches(model, val_400)

        for _, _, d_sp, _, _, _, _ in eval_benchmarks:
            prepare_ordered_cache_arrays(d_sp)

        s1_raw_rows = []
        for seed in SEEDS:
            qf_sd, _ = seed_ckpts[seed]
            model.load_state_dict(qf_sd)
            model.eval()
            tr_feat = extract_train_val_stage1_features(model, train_800, tok_tr, merged_emb, galleries, device, mask_self=True)
            va_feat = extract_train_val_stage1_features(model, val_400, tok_va, merged_emb, galleries, device, mask_self=False)

            bench_feats = {}
            for ds_idx, ds_label, d_sp, _, _, _, _ in eval_benchmarks:
                tb = build_prompt_coherent_batches(model, d_sp, seed=seed, ds_idx=ds_idx, max_batch_size=64)
                bench_feats[ds_label] = extract_stage1_features_pureret_full(model, d_sp, tb, merged_emb, galleries, device)

            for v_name, wm, wr, wk, wb in STAGE1_VARIANTS:
                mn_abl = train_stage1_ablation_metanet(tr_feat, va_feat, wm, wr, wk, wb, seed=seed, device=device)
                for _, ds_label, d_sp, _, _, mmode, pairs_df in eval_benchmarks:
                    bf = bench_feats[ds_label]
                    with torch.no_grad():
                        w_d, _, _, _, _, yc_d = mn_abl(bf["t_prompt"].to(device), bf["v_qformer"].to(device))
                    y_mg4 = (1.0 - ALPHA_COS) * (w_d.cpu() * bf["y_ret_ae50_full"]).sum(dim=-1).numpy() + ALPHA_COS * yc_d.cpu().numpy()
                    y_pri = 0.50 * bf["S1_pt_gen"].numpy() + 0.50 * y_mg4
                    y_s0 = (1.0 - BETA_UNIV) * bf["pred_zs"].numpy() + BETA_UNIV * y_pri

                    if mmode == "srcc_plcc":
                        gt_np = d_sp["gt"].numpy()
                        mg4_s, mg4_p = compute_srcc_plcc(y_mg4, gt_np)
                        pri_s, pri_p = compute_srcc_plcc(y_pri, gt_np)
                        s0_s, s0_p = compute_srcc_plcc(y_s0, gt_np)
                        s1_raw_rows.append({
                            "seed": seed, "dataset": ds_label, "variant": v_name, "metric_mode": mmode,
                            "mg4_m1": mg4_s, "mg4_m2": mg4_p, "prior_m1": pri_s, "prior_m2": pri_p, "step0_m1": s0_s, "step0_m2": s0_p,
                        })
                    else:
                        mg4_a = eval_hpd_metrics_safe(pairs_df, d_sp, y_mg4)["pair_acc"]
                        pri_a = eval_hpd_metrics_safe(pairs_df, d_sp, y_pri)["pair_acc"]
                        s0_a = eval_hpd_metrics_safe(pairs_df, d_sp, y_s0)["pair_acc"]
                        s1_raw_rows.append({
                            "seed": seed, "dataset": ds_label, "variant": v_name, "metric_mode": mmode,
                            "mg4_m1": mg4_a, "mg4_m2": np.nan, "prior_m1": pri_a, "prior_m2": np.nan, "step0_m1": s0_a, "step0_m2": np.nan,
                        })

        df_s1_raw = pd.DataFrame(s1_raw_rows)
        df_s1_raw.to_csv(os.path.join(ABL_OUT_DIR, "stage1_metanet_5seeds_raw.csv"), index=False)

        s1_sum_rows = []
        for _, ds_label, _, _, _, mmode, _ in eval_benchmarks:
            for v_name, _, _, _, _ in STAGE1_VARIANTS:
                sub = df_s1_raw[(df_s1_raw["dataset"] == ds_label) & (df_s1_raw["variant"] == v_name)]
                if mmode == "srcc_plcc":
                    s1_sum_rows.append({
                        "dataset": ds_label, "variant": v_name, "n_seeds": len(sub),
                        "mg4": f"{sub['mg4_m1'].mean():.4f}±{sub['mg4_m1'].std(ddof=0):.4f} / {sub['mg4_m2'].mean():.4f}±{sub['mg4_m2'].std(ddof=0):.4f}",
                        "prior": f"{sub['prior_m1'].mean():.4f}±{sub['prior_m1'].std(ddof=0):.4f} / {sub['prior_m2'].mean():.4f}±{sub['prior_m2'].std(ddof=0):.4f}",
                        "step0_blend": f"{sub['step0_m1'].mean():.4f}±{sub['step0_m1'].std(ddof=0):.4f} / {sub['step0_m2'].mean():.4f}±{sub['step0_m2'].std(ddof=0):.4f}",
                    })
                else:
                    s1_sum_rows.append({
                        "dataset": ds_label, "variant": v_name, "n_seeds": len(sub),
                        "mg4": f"{sub['mg4_m1'].mean():.2f}±{sub['mg4_m1'].std(ddof=0):.2f}%",
                        "prior": f"{sub['prior_m1'].mean():.2f}±{sub['prior_m1'].std(ddof=0):.2f}%",
                        "step0_blend": f"{sub['step0_m1'].mean():.2f}±{sub['step0_m1'].std(ddof=0):.2f}%",
                    })
        pd.DataFrame(s1_sum_rows).to_csv(s1_sum_path, index=False)
        print(f"✓ Completed Part 1 (Stage-1 5-Seed LOO + Single-Loss) in {time.time() - t_p1:.1f}s -> {s1_sum_path}", flush=True)
    else:
        print(f"✓ Part 1 (Stage-1 5-Seed LOO + Single-Loss) already saved at {s1_sum_path} — skipping.", flush=True)

    # ==============================================================================================
    # PART 2: STAGE-2 Query_Only EPISODIC TTA 4-LOSS LOO & ONE-LOSS-ONLY ABLATION (5 Seeds x 9 Variants)
    # ==============================================================================================
    s2_raw_path = os.path.join(ABL_OUT_DIR, "stage2_tta_5seeds_raw.csv")
    s2_rows = []
    done_s2 = set()
    if os.path.exists(s2_raw_path):
        df_prev = pd.read_csv(s2_raw_path)
        s2_rows = df_prev.to_dict("records")
        done_s2 = {(int(r["seed"]), str(r["dataset"]), str(r["variant"])) for r in s2_rows}
        print(f"✓ Resuming Part 2 with {len(done_s2)} completed (seed, dataset, variant) rows.", flush=True)

    for ds_idx, ds_label, d_sp, final_step, max_step, mmode, pairs_df in eval_benchmarks:
        prepare_ordered_cache_arrays(d_sp)
        N_ds = len(d_sp["df"])
        print(f"\n====================================================================================================", flush=True)
        print(f">>> [Part 2/2] Stage-2 Loss Ablations on {ds_label} (N={N_ds}, Final=@{final_step}, 5 Seeds x 9 Variants)", flush=True)
        print(f"====================================================================================================", flush=True)

        for seed in SEEDS:
            pending_vars = [v for v in STAGE2_VARIANTS if (seed, ds_label, v[0]) not in done_s2]
            if not pending_vars:
                print(f"  [Seed {seed} | {ds_label}] All 9 variants already completed — skipping.", flush=True)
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

            for v_name, wd10, witc, wpri, wcos in pending_vars:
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
                        f"  [Seed {seed} | {ds_label:<28} | {v_name:<18}] "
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
                        f"  [Seed {seed} | {ds_label:<28} | {v_name:<18}] "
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
                df_s2 = pd.DataFrame(s2_rows)
                df_s2.to_csv(s2_raw_path, index=False)
                write_stage2_summary(df_s2)

            del tok_batches

        print(f"  >>> Completed all 5 seeds x 9 variants on {ds_label}!", flush=True)
        d_sp.pop("_img_emb_ordered", None)
        d_sp.pop("_tgt_embs_ordered", None)
        torch.cuda.empty_cache()

    df_final = write_stage2_summary(pd.DataFrame(s2_rows))
    print("\n====================================================================================================", flush=True)
    print("✓ COMPLETED ALL 5-SEED LOO & ONE-LOSS-ONLY ABLATIONS! STAGE-2 SUMMARY:", flush=True)
    print("====================================================================================================", flush=True)
    print(df_final.to_string(index=False), flush=True)
    print(f"\nTotal runtime: {(time.time() - t0)/60.0:.1f} min | Saved in: {ABL_OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
