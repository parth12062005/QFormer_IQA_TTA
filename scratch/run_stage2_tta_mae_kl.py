#!/home/ovais/miniconda/envs/qwen_vl/bin/python
"""
Stage 2 (25-Step MARQ-TTA) evaluation comparing:
  - M0_Baseline_Current
  - M1b_MAE_Plus_KL_0.15
  - M1d_MAE_Rank_Plus_KL
Across:
  - AGHI-QA (800)
  - AGIQA-20K-Full (1320)
  - Q-Eval-Sub (500)
  - HPDv2 (800)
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
    PairwiseRankingLoss,
    compute_srcc_plcc,
    EMBEDDINGS_PT,
    CROSS_EMBEDDINGS_PT,
    OUT_DIR,
)
from train_eval_metanet_full3k_ae50_softmax import (
    GALLERY_CACHE_PT,
    EVALMI_METAGATE_BUNDLE_PT,
    HPD_FEATURES_CACHE_PT,
    SEED,
    set_seed,
)
from eval_hpd_benchmark import HPD_CSV, evaluate_pairs
from ablation_mos_calibrated_cosine_hadamard import mos_weighted_barlow_twins_loss
from run_pipeline_a_sequential_l10only_meanpool import (
    L10OnlyMeanPoolQFormer,
    pretokenize_split_batches,
    EVAL_STEPS,
)
from run_clean_constant_beta_pureret_no_ycos_384d_tta import extract_stage1_features_pureret
from run_clean_constant_beta_pureret_with_ycos_384d_tta import (
    ALPHA_COS,
    run_strict_4loss_episodic_tta_with_ycos,
)
from ablation_clean_384d_unshared_metanet import CleanMetaNet
from eval_balanced_800_all_datasets import prepare_hpd_800_split

TARGET_VARIANTS = [
    "M0_Baseline_Current",
    "M1b_MAE_Plus_KL_0.15",
    "M1d_MAE_Rank_Plus_KL",
]

def train_metanet_variant(variant_name, train_data, val_data, device, epochs=60, lr=1.5e-3):
    set_seed(SEED)
    meta_net = CleanMetaNet(use_shared=False, use_cos_in_gate=False, hidden_dim=128, dropout=0.15, temp=0.65).to(device)
    optimizer = torch.optim.AdamW(meta_net.parameters(), lr=lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    rank_loss_fn = PairwiseRankingLoss(margin=0.025)

    N_tr = len(train_data["gt"])
    t_prompt_tr = train_data["t_prompt"].to(device)
    v_qf_tr = train_data["v_qformer"].to(device)
    y_ret_tr = train_data["y_ret_ae50_full"].to(device)
    gt_tr = train_data["gt"].to(device)

    t_prompt_va = val_data["t_prompt"].to(device)
    v_qf_va = val_data["v_qformer"].to(device)
    y_ret_va = val_data["y_ret_ae50_full"].to(device)
    gt_va = val_data["gt"].to(device)

    abs_err_tr = torch.abs(y_ret_tr - gt_tr.unsqueeze(-1))
    abs_err_centered = abs_err_tr - abs_err_tr.mean(dim=0, keepdim=True)
    oracle_prob_tr = F.softmax(-abs_err_centered / 0.02, dim=-1)

    batch_size = 128
    best_val_score = -1e9
    best_state = None

    for ep in range(1, epochs + 1):
        meta_net.train()
        perm = torch.randperm(N_tr, device=device)
        for i0 in range(0, N_tr, batch_size):
            idx = perm[i0 : i0 + batch_size]
            optimizer.zero_grad()

            w_asp, logits, hp, hv, s_cos, y_cos = meta_net(t_prompt_tr[idx], v_qf_tr[idx])
            y_ret_pure = torch.sum(w_asp * y_ret_tr[idx], dim=-1)
            y_meta = (1.0 - ALPHA_COS) * y_ret_pure + ALPHA_COS * y_cos

            loss_mse = F.mse_loss(y_meta, gt_tr[idx])
            loss_mae = F.l1_loss(y_meta, gt_tr[idx])
            loss_rank = rank_loss_fn(y_meta, gt_tr[idx])
            loss_kl = F.kl_div(F.log_softmax(logits, dim=-1), oracle_prob_tr[idx], reduction="batchmean")
            loss_mbt = mos_weighted_barlow_twins_loss(hp, hv, gt_tr[idx], lambda_off=0.02)

            if variant_name == "M0_Baseline_Current":
                loss = 1.00 * loss_mse + 0.50 * loss_rank + 0.35 * loss_kl + 0.06 * loss_mbt
            elif variant_name == "M1b_MAE_Plus_KL_0.15":
                loss = 1.00 * loss_mae + 0.15 * loss_kl + 0.06 * loss_mbt
            elif variant_name == "M1d_MAE_Rank_Plus_KL":
                loss = 1.00 * loss_mae + 0.50 * loss_rank + 0.35 * loss_kl + 0.06 * loss_mbt

            loss.backward()
            optimizer.step()

        scheduler.step()
        meta_net.eval()
        with torch.no_grad():
            w_va, _, _, _, _, y_cos_va = meta_net(t_prompt_va, v_qf_va)
            y_ret_va_pure = torch.sum(w_va * y_ret_va, dim=-1)
            y_meta_va = (1.0 - ALPHA_COS) * y_ret_va_pure + ALPHA_COS * y_cos_va
            srcc_va, plcc_va = compute_srcc_plcc(y_meta_va.cpu().numpy(), gt_va.cpu().numpy())
            mae_va = float(torch.abs(y_meta_va - gt_va).mean().item())
            val_score = srcc_va + plcc_va - mae_va if variant_name != "M0_Baseline_Current" else srcc_va
            if val_score > best_val_score:
                best_val_score = val_score
                best_state = {k: v.cpu().clone() for k, v in meta_net.state_dict().items()}

    meta_net.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    meta_net.eval()
    return meta_net

def main():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}", flush=True)

    emb_dict = torch.load(EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    cross_emb_dict = torch.load(CROSS_EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    merged_emb = {**emb_dict, **cross_emb_dict}

    galleries = torch.load(GALLERY_CACHE_PT, map_location=device, weights_only=False)
    bundle = torch.load(EVALMI_METAGATE_BUNDLE_PT, map_location="cpu", weights_only=False)

    train_data = bundle["train_data"]
    val_400 = bundle["val_data"]
    aghi_800 = bundle["aghi_data"]
    a20k_1320 = bundle["a20k_data"]
    qeval_500 = bundle["qeval_data"]

    hpd_full = torch.load(HPD_FEATURES_CACHE_PT, map_location="cpu", weights_only=False)
    df_pairs_full = pd.read_csv(HPD_CSV)
    df_pairs_full.columns = df_pairs_full.columns.str.strip()
    hpd_800, df_pairs_hpd800 = prepare_hpd_800_split(hpd_full, df_pairs_full, seed=SEED)

    qf_seq_ckpt = os.path.join(OUT_DIR, "qformer_l10only_meanpool_seq.pth")
    model = L10OnlyMeanPoolQFormer(device=device, tap_deep=10).to(device)
    model.load_state_dict(torch.load(qf_seq_ckpt, map_location=device, weights_only=False))
    model.eval()

    all_splits = [
        ("EvalMI-Train", train_data, True),
        ("EvalMI-Val (400)", val_400, False),
        ("AGHI-QA (800)", aghi_800, False),
        ("AGIQA-20K-Full (1320)", a20k_1320, False),
        ("Q-Eval-Sub (500)", qeval_500, False),
        ("HPDv2 (800)", hpd_800, False),
    ]

    print("[Step 1] Pretokenizing & extracting Stage 1 features...", flush=True)
    tok_by_name = {}
    for sp_name, d_sp, m_self in all_splits:
        tok_by_name[sp_name] = pretokenize_split_batches(model, d_sp)
        extract_stage1_features_pureret(model, d_sp, tok_by_name[sp_name], merged_emb, galleries, device, mask_self=m_self)

    print("\n[Step 2] Training MetaNet variants...", flush=True)
    trained_nets = {}
    for v_name in TARGET_VARIANTS:
        t_start = time.time()
        trained_nets[v_name] = train_metanet_variant(v_name, train_data, val_400, device, epochs=60, lr=1.5e-3)
        print(f"  Trained {v_name} in {time.time() - t_start:.2f}s", flush=True)

    eval_splits = [
        ("AGHI-QA (800)", aghi_800, 0.25, 25),
        ("AGIQA-20K-Full (1320)", a20k_1320, 0.25, 25),
        ("Q-Eval-Sub (500)", qeval_500, 0.25, 25),
        ("HPDv2 (800)", hpd_800, 0.25, 15),
    ]

    print("\n==================== STAGE 2 TTA EVALUATION ====================", flush=True)
    results = []
    for sp_name, d_sp, b_val, st_eval in eval_splits:
        gt_np = d_sp["gt"].numpy()
        zs_np = d_sp["pred_zs"].numpy()
        zs_s, zs_p = compute_srcc_plcc(zs_np, gt_np)
        print(f"\n--- {sp_name} (Zero-Shot SRCC/PLCC = {zs_s:.4f} / {zs_p:.4f}) ---", flush=True)

        for v_name in TARGET_VARIANTS:
            m_net = trained_nets[v_name]
            pure_dict, y_mg4_np, y_pri_np, _ = run_strict_4loss_episodic_tta_with_ycos(
                model, m_net, d_sp, tok_by_name[sp_name], device, lr=1e-3
            )
            pure_pred = pure_dict[st_eval]
            tta_pred = (1.0 - b_val) * pure_pred + b_val * y_pri_np

            pure_s, pure_p = compute_srcc_plcc(pure_pred, gt_np)
            tta_s, tta_p = compute_srcc_plcc(tta_pred, gt_np)
            tta_mae = float(np.abs(tta_pred - gt_np).mean())
            delta_s = tta_s - zs_s
            delta_p = tta_p - zs_p

            extra_str = ""
            if sp_name == "HPDv2 (800)":
                hpd_res = evaluate_pairs(df_pairs_hpd800, d_sp["df"]["image_name"].tolist(), tta_pred)
                extra_str = f" | PairAcc={hpd_res['overall_acc']:.2f}% (Hard={hpd_res['hard_acc']:.2f}%)"

            print(
                f"  {v_name:<22} | Pure(@S{st_eval:02d}): {pure_s:.4f}/{pure_p:.4f} | "
                f"TTA(@S{st_eval:02d}, b={b_val:.2f}): {tta_s:.4f}/{tta_p:.4f} (dSRCC={delta_s:+.4f}, dPLCC={delta_p:+.4f}, MAE={tta_mae:.4f}){extra_str}",
                flush=True,
            )
            results.append({
                "dataset": sp_name, "variant": v_name,
                "zs_srcc": zs_s, "zs_plcc": zs_p,
                "pure_srcc": pure_s, "pure_plcc": pure_p,
                "tta_srcc": tta_s, "tta_plcc": tta_p,
                "delta_srcc": delta_s, "delta_plcc": delta_p,
                "mae": tta_mae,
            })

    out_csv = os.path.join(OUT_DIR, "stage2_tta_mae_kl_ablation.csv")
    pd.DataFrame(results).to_csv(out_csv, index=False)
    print(f"\n✓ Saved results to {out_csv}", flush=True)

if __name__ == "__main__":
    main()
