#!/home/ovais/miniconda/envs/qwen_vl/bin/python
"""
Experiment 1B (Fast-Track 25-Step) — Parameter Unfreezing Hierarchy Under Pure `L_Prior-MSE` Only (`BS = 64`, `beta = 0`).

Tests whether freezing `Qformer.bert` + `mean_ln` + `regressor_mm` (`MLP_IQA`) while sharing
`query_tokens` (`24,576` input prompt params) across `BS = 64` is the structural inductive bottleneck
that prevents `y_MM` from memorizing per-image errors in `y_pseudo`.

Compares 8 parameter/LR regimes across `s in {0, 1, 3, 5, 10, 15, 20, 25}` at `BS = 64` across
the 3 core splits:
  - `AGIQA-20K (1320) [Shuffled-IID]`
  - `Q-Eval (800) [Canonical]`
  - `AGHI-QA (800) [Canonical]`
"""

import os
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import sys
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
torch.set_num_threads(4)

sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/scratch")
sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/scratch/ypseudo_paradox_agents/agent_1")
from train_qformer_best_of_all_v2 import compute_srcc_plcc, OUT_DIR
from train_eval_metanet_full3k_ae50_softmax import SEED, set_seed
from ablation_clean_384d_unshared_metanet import CleanMetaNet
from run_full_test_5seed_prompt_coherent_tta import LightweightL10OnlyMeanPoolQFormer

AGENT_DIR = "/home/ovais/QFormer_IQA_TTA/scratch/ypseudo_paradox_agents/agent_1"
PREP_CACHE_PT = os.path.join(AGENT_DIR, "stage1_prepared_cache.pt")
TRAJ_CSV = os.path.join(AGENT_DIR, "exp1b_unfreeze_hierarchy_trajectory.csv")
SUM_CSV = os.path.join(AGENT_DIR, "exp1b_unfreeze_hierarchy_summary.csv")

EVAL_STEPS_1B = (0, 1, 3, 5, 10, 15, 20, 25)
MAX_STEP_1B = 25

VARIANTS = [
    ("01_Query_Only (lr=1e-3)",            "query_only",       1e-3),
    ("02_LN_Only (lr=1e-3)",               "ln_only",          1e-3),
    ("03_Query_plus_LN (lr=1e-3)",         "query_plus_ln",    1e-3),
    ("04_MLP_IQA_Only (lr=1e-3)",          "mlp_only",         1e-3),
    ("05_MLP_IQA_Only (lr=1e-4)",          "mlp_only",         1e-4),
    ("06_Query_plus_MLP_IQA (lr=1e-3)",    "query_plus_mlp",   1e-3),
    ("07_Full_QFormer_plus_MLP (lr=1e-4)", "full_qf_plus_mlp", 1e-4),
    ("08_Full_QFormer_plus_MLP (lr=1e-3)", "full_qf_plus_mlp", 1e-3),
]


def forward_q_only_pred(model, q_batch, img_emb, input_ids, mm_mask):
    img_atts = torch.ones(img_emb.size()[:-1], dtype=torch.long, device=model.device)
    mm_out = model.model.Qformer.bert(
        input_ids,
        query_embeds=q_batch,
        attention_mask=mm_mask,
        encoder_hidden_states=img_emb,
        encoder_attention_mask=img_atts,
        return_dict=True,
    )
    n_q = q_batch.size(1)
    mm_q = mm_out.last_hidden_state[:, :n_q, :].float()
    mm_mean = mm_q.mean(dim=1)
    return model.regressor_mm(model.mean_ln(mm_mean))


def configure_trainable_params(model, mode):
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()

    if mode == "query_only":
        model.model.query_tokens.requires_grad_(True)
    elif mode == "ln_only":
        for m in model.model.Qformer.bert.modules():
            if isinstance(m, nn.LayerNorm):
                for p in m.parameters():
                    p.requires_grad_(True)
    elif mode == "query_plus_ln":
        model.model.query_tokens.requires_grad_(True)
        for m in model.model.Qformer.bert.modules():
            if isinstance(m, nn.LayerNorm):
                for p in m.parameters():
                    p.requires_grad_(True)
    elif mode == "mlp_only":
        for p in model.mean_ln.parameters():
            p.requires_grad_(True)
        for p in model.regressor_mm.parameters():
            p.requires_grad_(True)
    elif mode == "query_plus_mlp":
        model.model.query_tokens.requires_grad_(True)
        for p in model.mean_ln.parameters():
            p.requires_grad_(True)
        for p in model.regressor_mm.parameters():
            p.requires_grad_(True)
    elif mode == "full_qf_plus_mlp":
        model.model.query_tokens.requires_grad_(True)
        for p in model.model.Qformer.bert.parameters():
            p.requires_grad_(True)
        for p in model.mean_ln.parameters():
            p.requires_grad_(True)
        for p in model.regressor_mm.parameters():
            p.requires_grad_(True)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    named_trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    n_params = sum(p.numel() for _, p in named_trainable)
    return named_trainable, n_params


def run_unfreeze_variant_bs64(model, sp, order_perm, mode, lr, device, bs=64, max_step=MAX_STEP_1B):
    N = sp["N"]
    named_trainable, n_params = configure_trainable_params(model, mode)
    trainable_params = [p for _, p in named_trainable]
    snap_gpu = [p.detach().clone() for p in trainable_params]

    img_emb_all = sp["img_emb"][order_perm]
    input_ids_all = sp["input_ids"][order_perm]
    mm_mask_all = sp["mm_mask"][order_perm]
    y_pseudo_ord = torch.from_numpy(sp["y_pseudo_np"][order_perm]).float()

    preds_ord_by_step = {s: np.zeros(N, dtype=np.float32) for s in EVAL_STEPS_1B if s > 0}
    preds_ord_by_step[0] = sp["pred_zs_np"][order_perm].copy()

    episode_slices = [(i0, min(N, i0 + bs)) for i0 in range(0, N, bs)]

    for i0, i1 in episode_slices:
        B = i1 - i0
        img_b = img_emb_all[i0:i1].to(device, dtype=torch.float32, non_blocking=True)
        ids_b = input_ids_all[i0:i1].to(device, non_blocking=True)
        msk_b = mm_mask_all[i0:i1].to(device, non_blocking=True)
        yp_b = y_pseudo_ord[i0:i1].to(device, non_blocking=True)

        opt = torch.optim.AdamW(trainable_params, lr=lr)

        if mode == "mlp_only":
            with torch.no_grad():
                img_atts = torch.ones(img_b.size()[:-1], dtype=torch.long, device=device)
                q_batch = model.model.query_tokens.expand(B, -1, -1)
                mm_out = model.model.Qformer.bert(
                    ids_b,
                    query_embeds=q_batch,
                    attention_mask=msk_b,
                    encoder_hidden_states=img_b,
                    encoder_attention_mask=img_atts,
                    return_dict=True,
                )
                mm_mean_fixed = mm_out.last_hidden_state[:, :32, :].float().mean(dim=1).detach()

            for s in range(1, max_step + 1):
                opt.zero_grad()
                pred_b = model.regressor_mm(model.mean_ln(mm_mean_fixed))
                if (s - 1) in EVAL_STEPS_1B and (s - 1) > 0:
                    preds_ord_by_step[s - 1][i0:i1] = pred_b.detach().cpu().numpy()
                loss = F.mse_loss(pred_b, yp_b)
                loss.backward()
                opt.step()

            with torch.no_grad():
                pred_end = model.regressor_mm(model.mean_ln(mm_mean_fixed))
                preds_ord_by_step[max_step][i0:i1] = pred_end.cpu().numpy()
        else:
            for s in range(1, max_step + 1):
                opt.zero_grad()
                q_batch = model.model.query_tokens.expand(B, -1, -1)
                pred_b = forward_q_only_pred(model, q_batch, img_b, ids_b, msk_b)
                if (s - 1) in EVAL_STEPS_1B and (s - 1) > 0:
                    preds_ord_by_step[s - 1][i0:i1] = pred_b.detach().cpu().numpy()
                loss = F.mse_loss(pred_b, yp_b)
                loss.backward()
                opt.step()

            with torch.no_grad():
                q_batch = model.model.query_tokens.expand(B, -1, -1)
                pred_end = forward_q_only_pred(model, q_batch, img_b, ids_b, msk_b)
                preds_ord_by_step[max_step][i0:i1] = pred_end.cpu().numpy()

        with torch.no_grad():
            for p, p_init in zip(trainable_params, snap_gpu):
                p.copy_(p_init)

    for p, p_init in zip(trainable_params, snap_gpu):
        assert torch.equal(p, p_init), "Episodic parameter restoration failed!"
    del snap_gpu

    inv_ord = np.argsort(order_perm)
    yp_ord_np = sp["y_pseudo_np"][order_perm]
    gt_np = sp["gt_np"]
    yp_np = sp["y_pseudo_np"]
    zs_srcc, zs_plcc = compute_srcc_plcc(sp["pred_zs_np"], gt_np)
    yp_srcc, yp_plcc = compute_srcc_plcc(yp_np, gt_np)

    rows = []
    for s in EVAL_STEPS_1B:
        p_ord = preds_ord_by_step[s]
        p_orig = p_ord[inv_ord]

        mse_yp = float(np.mean((p_orig - yp_np) ** 2))
        mse_gt = float(np.mean((p_orig - gt_np) ** 2))
        between_sq = 0.0
        within_sq = 0.0
        for e0, e1 in episode_slices:
            pe = p_ord[e0:e1]
            ye = yp_ord_np[e0:e1]
            m_p = float(np.mean(pe))
            m_y = float(np.mean(ye))
            between_sq += (e1 - e0) * ((m_p - m_y) ** 2)
            within_sq += float(np.sum(((pe - m_p) - (ye - m_y)) ** 2))

        srcc_yp, plcc_yp = compute_srcc_plcc(p_orig, yp_np)
        srcc_gt, plcc_gt = compute_srcc_plcc(p_orig, gt_np)

        rows.append({
            "n_trainable_params": int(n_params),
            "lr": float(lr),
            "step": int(s),
            "zs_srcc": float(zs_srcc),
            "zs_plcc": float(zs_plcc),
            "ypseudo_srcc": float(yp_srcc),
            "ypseudo_plcc": float(yp_plcc),
            "mse_vs_ypseudo": mse_yp,
            "between_batch_mse_ypseudo": between_sq / float(N),
            "within_batch_mse_ypseudo": within_sq / float(N),
            "srcc_vs_ypseudo": float(srcc_yp),
            "plcc_vs_ypseudo": float(plcc_yp),
            "srcc_vs_gt": float(srcc_gt),
            "plcc_vs_gt": float(plcc_gt),
            "delta_srcc_vs_zs": float(srcc_gt - zs_srcc),
            "delta_plcc_vs_zs": float(plcc_gt - zs_plcc),
            "mse_vs_gt": mse_gt,
        })
    return rows


def main():
    t0 = time.time()
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Exp 1B] Device: {device}", flush=True)

    qf_ckpt = os.path.join(OUT_DIR, "qformer_l10only_meanpool_seq.pth")
    model = LightweightL10OnlyMeanPoolQFormer(device=device, tap_deep=10).to(device)
    model.load_state_dict(torch.load(qf_ckpt, map_location=device, weights_only=False))
    model.eval()

    prepared = torch.load(PREP_CACHE_PT, map_location="cpu", weights_only=False)

    configs = [
        ("AGIQA-20K (1320) [Shuffled-IID]", "AGIQA-20K (1320)", "shuffled"),
        ("Q-Eval (800) [Canonical]", "Q-Eval (800)", "canonical"),
        ("AGHI-QA (800) [Canonical]", "AGHI-QA (800)", "canonical"),
    ]

    all_traj = []
    sum_rows = []

    for cfg_label, ds_key, ord_mode in configs:
        sp = prepared[ds_key]
        N = sp["N"]
        perm = np.arange(N, dtype=np.int64) if ord_mode == "canonical" else np.random.RandomState(42).permutation(N).astype(np.int64)

        print(f"\n==================== [Exp 1B | BS=64 | 25 Steps] {cfg_label} (N={N}) ====================", flush=True)
        for v_label, mode, lr in VARIANTS:
            tv = time.time()
            v_rows = run_unfreeze_variant_bs64(model, sp, perm, mode, lr, device, bs=64, max_step=MAX_STEP_1B)
            for r in v_rows:
                all_traj.append({"config": cfg_label, "dataset": ds_key, "order_mode": ord_mode, "variant": v_label, "mode": mode, **r})

            df_v = pd.DataFrame(v_rows)
            r0 = df_v[df_v["step"] == 0].iloc[0]
            r5 = df_v[df_v["step"] == 5].iloc[0]
            r15 = df_v[df_v["step"] == 15].iloc[0]
            r25 = df_v[df_v["step"] == 25].iloc[0]
            df_pos = df_v[df_v["step"] > 0]
            r_best = df_v.loc[df_pos["srcc_vs_gt"].idxmax()]

            sum_rows.append({
                "config": cfg_label,
                "dataset": ds_key,
                "order_mode": ord_mode,
                "variant": v_label,
                "n_trainable_params": int(r0["n_trainable_params"]),
                "lr": float(lr),
                "zs_srcc": r0["zs_srcc"],
                "zs_plcc": r0["zs_plcc"],
                "ypseudo_srcc": r0["ypseudo_srcc"],
                "ypseudo_plcc": r0["ypseudo_plcc"],
                "mse_yp_s0": r0["mse_vs_ypseudo"],
                "mse_yp_s15": r15["mse_vs_ypseudo"],
                "mse_yp_s25": r25["mse_vs_ypseudo"],
                "within_mse_yp_s25": r25["within_batch_mse_ypseudo"],
                "between_mse_yp_s25": r25["between_batch_mse_ypseudo"],
                "srcc_yp_s0": r0["srcc_vs_ypseudo"],
                "srcc_yp_s15": r15["srcc_vs_ypseudo"],
                "srcc_yp_s25": r25["srcc_vs_ypseudo"],
                "srcc_gt_s5": r5["srcc_vs_gt"],
                "srcc_gt_s15": r15["srcc_vs_gt"],
                "srcc_gt_s25": r25["srcc_vs_gt"],
                "plcc_gt_s25": r25["plcc_vs_gt"],
                "best_srcc_gt": r_best["srcc_vs_gt"],
                "best_plcc_gt": r_best["plcc_vs_gt"],
                "best_step": int(r_best["step"]),
                "delta_s25_vs_zs": r25["delta_srcc_vs_zs"],
                "delta_plcc_s25_vs_zs": r25["delta_plcc_vs_zs"],
            })

            print(
                f"  {v_label:<36} ({int(r0['n_trainable_params']):>9,d} params) | "
                f"MSE_yp: {r0['mse_vs_ypseudo']:.4f}->{r25['mse_vs_ypseudo']:.5f} (within@25={r25['within_batch_mse_ypseudo']:.5f}) | "
                f"SRCC(y,yp)@25: {r25['srcc_vs_ypseudo']:.4f} | "
                f"SRCC(y,GT) [ZS={r0['zs_srcc']:.4f}, yp={r0['ypseudo_srcc']:.4f}]: "
                f"S5={r5['srcc_vs_gt']:.4f}, S15={r15['srcc_vs_gt']:.4f}, S25={r25['srcc_vs_gt']:.4f} "
                f"(PLCC={r25['plcc_vs_gt']:.4f}) [{time.time() - tv:.1f}s]",
                flush=True,
            )

            pd.DataFrame(all_traj).to_csv(TRAJ_CSV, index=False)
            pd.DataFrame(sum_rows).to_csv(SUM_CSV, index=False)
        torch.cuda.empty_cache()

    peak_vram = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if torch.cuda.is_available() else 0.0
    print(f"\n[Exp 1B] Completed in {time.time() - t0:.1f}s (Peak VRAM: {peak_vram:.1f} MB).", flush=True)


if __name__ == "__main__":
    main()
