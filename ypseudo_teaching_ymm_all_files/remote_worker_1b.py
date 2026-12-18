#!/usr/bin/env python3
"""
Colab GPU Worker 1B: Completes remaining `Exp 1B` (`01_Query_Only` through `07_Full_QFormer_plus_MLP`)
across `AGIQA-20K [Shuffled-IID]`, `AGHI-QA (800) [Canonical]`, and `Q-Eval (800) [Canonical]`.
"""

import os
import sys
import gc
import time
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/content")
from standalone_qformer import StandaloneLightweightQFormer, compute_srcc_plcc

BUNDLE_PT = "/content/bundle_ag1_fp16.pt"
OUT_DIR = "/content/out_1b"

EXP1B_TRAJ_CSV = os.path.join(OUT_DIR, "exp1b_unfreeze_hierarchy_trajectory.csv")
EXP1B_SUM_CSV = os.path.join(OUT_DIR, "exp1b_unfreeze_hierarchy_summary.csv")

EVAL_STEPS = (0, 1, 3, 5, 10, 15, 20, 25)
MAX_STEP = 25


def set_seed(s=42):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def trim_tokens(ids_b, msk_b, n_q=32):
    txt_msk = msk_b[:, n_q:]
    active_cols = torch.nonzero(txt_msk.sum(dim=0) > 0, as_tuple=False)
    l_act = int(active_cols[-1].item()) + 1 if active_cols.numel() > 0 else 1
    return ids_b[:, :l_act], msk_b[:, : n_q + l_act]


def forward_q_only_pred(model, q_batch, img_emb, input_ids, mm_mask, amp_dtype):
    n_q = q_batch.size(1)
    ids_t, msk_t = trim_tokens(input_ids, mm_mask, n_q=n_q)
    img_atts = torch.ones(img_emb.size()[:-1], dtype=torch.long, device=img_emb.device)
    with torch.amp.autocast("cuda", dtype=amp_dtype):
        mm_out = model.model.Qformer.bert(
            ids_t,
            query_embeds=q_batch,
            attention_mask=msk_t,
            encoder_hidden_states=img_emb,
            encoder_attention_mask=img_atts,
            return_dict=True,
        )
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


def evaluate_predictions_across_steps(sp, order_perm, episode_slices, preds_ord_by_step, extra_meta):
    N = sp["N"]
    inv_ord = np.argsort(order_perm)
    yp_ord_np = sp["y_pseudo_np"][order_perm]
    gt_np = sp["gt_np"]
    yp_np = sp["y_pseudo_np"]
    zs_srcc, zs_plcc = compute_srcc_plcc(sp["pred_zs_np"], gt_np)
    yp_srcc, yp_plcc = compute_srcc_plcc(yp_np, gt_np)

    rows = []
    for s in EVAL_STEPS:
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
            **extra_meta,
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


def run_unfreeze_variant_bs64_safe(model, sp, order_perm, mode, lr, device, amp_dtype, bs=64, max_step=MAX_STEP):
    N = sp["N"]
    named_trainable, n_params = configure_trainable_params(model, mode)
    trainable_params = [p for _, p in named_trainable]
    snap_gpu = [p.detach().clone() for p in trainable_params]

    img_emb_all = sp["img_emb"][order_perm]
    input_ids_all = sp["input_ids"][order_perm]
    mm_mask_all = sp["mm_mask"][order_perm]
    y_pseudo_ord = torch.from_numpy(sp["y_pseudo_np"][order_perm]).float()

    preds_ord_by_step = {s: np.zeros(N, dtype=np.float32) for s in EVAL_STEPS if s > 0}
    preds_ord_by_step[0] = sp["pred_zs_np"][order_perm].copy()

    episode_slices = [(i0, min(N, i0 + bs)) for i0 in range(0, N, bs)]
    vram_gb = torch.cuda.get_device_properties(device).total_memory / (1024**3)
    micro_bs = 64 if vram_gb >= 35.0 else (32 if mode == "full_qf_plus_mlp" else bs)
    use_scaler = (amp_dtype == torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    for i0, i1 in episode_slices:
        B = i1 - i0
        img_b = img_emb_all[i0:i1].to(device, dtype=amp_dtype, non_blocking=True)
        ids_b = input_ids_all[i0:i1].to(device, non_blocking=True)
        msk_b = mm_mask_all[i0:i1].to(device, non_blocking=True)
        yp_b = y_pseudo_ord[i0:i1].to(device, non_blocking=True)

        opt = torch.optim.AdamW(trainable_params, lr=lr)

        if mode == "mlp_only":
            with torch.no_grad():
                ids_t, msk_t = trim_tokens(ids_b, msk_b, n_q=32)
                img_atts = torch.ones(img_b.size()[:-1], dtype=torch.long, device=device)
                q_batch = model.model.query_tokens.expand(B, -1, -1)
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    mm_out = model.model.Qformer.bert(
                        ids_t,
                        query_embeds=q_batch,
                        attention_mask=msk_t,
                        encoder_hidden_states=img_b,
                        encoder_attention_mask=img_atts,
                        return_dict=True,
                    )
                mm_mean_fixed = mm_out.last_hidden_state[:, :32, :].float().mean(dim=1).detach()

            for s in range(1, max_step + 1):
                opt.zero_grad(set_to_none=True)
                pred_b = model.regressor_mm(model.mean_ln(mm_mean_fixed))
                if (s - 1) in EVAL_STEPS and (s - 1) > 0:
                    preds_ord_by_step[s - 1][i0:i1] = pred_b.detach().cpu().numpy()
                loss = F.mse_loss(pred_b, yp_b)
                loss.backward()
                opt.step()

            with torch.no_grad():
                preds_ord_by_step[max_step][i0:i1] = (
                    model.regressor_mm(model.mean_ln(mm_mean_fixed)).cpu().numpy()
                )
        else:
            for s in range(1, max_step + 1):
                opt.zero_grad(set_to_none=True)
                step_preds = []
                for m0 in range(0, B, micro_bs):
                    m1 = min(B, m0 + micro_bs)
                    q_mb = model.model.query_tokens.expand(m1 - m0, -1, -1)
                    pred_mb = forward_q_only_pred(model, q_mb, img_b[m0:m1], ids_b[m0:m1], msk_b[m0:m1], amp_dtype)
                    step_preds.append(pred_mb.detach())
                    loss_mb = F.mse_loss(pred_mb, yp_b[m0:m1], reduction="sum") / float(B)
                    if use_scaler:
                        scaler.scale(loss_mb).backward()
                    else:
                        loss_mb.backward()
                if (s - 1) in EVAL_STEPS and (s - 1) > 0:
                    preds_ord_by_step[s - 1][i0:i1] = torch.cat(step_preds, dim=0).cpu().numpy()
                if use_scaler:
                    scaler.step(opt)
                    scaler.update()
                else:
                    opt.step()

            with torch.no_grad():
                end_preds = []
                for m0 in range(0, B, micro_bs):
                    m1 = min(B, m0 + micro_bs)
                    q_mb = model.model.query_tokens.expand(m1 - m0, -1, -1)
                    end_preds.append(
                        forward_q_only_pred(model, q_mb, img_b[m0:m1], ids_b[m0:m1], msk_b[m0:m1], amp_dtype)
                    )
                preds_ord_by_step[max_step][i0:i1] = torch.cat(end_preds, dim=0).cpu().numpy()

        opt.zero_grad(set_to_none=True)
        del opt
        with torch.no_grad():
            for p, p_init in zip(trainable_params, snap_gpu):
                p.copy_(p_init)

    del snap_gpu
    gc.collect()
    torch.cuda.empty_cache()

    rows = evaluate_predictions_across_steps(
        sp, order_perm, episode_slices, preds_ord_by_step,
        {"n_trainable_params": int(n_params), "lr": float(lr)},
    )
    return rows


def make_exp1b_summary_row(cfg_label, ds_key, ord_mode, v_label, lr, v_rows):
    df_v = pd.DataFrame(v_rows)
    r0 = df_v[df_v["step"] == 0].iloc[0]
    r5 = df_v[df_v["step"] == 5].iloc[0]
    r15 = df_v[df_v["step"] == 15].iloc[0]
    r25 = df_v[df_v["step"] == 25].iloc[0]
    df_pos = df_v[df_v["step"] > 0]
    r_best = df_v.loc[df_pos["srcc_vs_gt"].idxmax()]
    return {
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
    }


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.time()
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8) else torch.float16
    print(f"[Worker 1B] Device: {torch.cuda.get_device_name(0)} | amp_dtype={amp_dtype}", flush=True)

    b = torch.load(BUNDLE_PT, map_location="cpu", weights_only=False)
    sd_fp32 = {k: (v.float() if torch.is_floating_point(v) else v) for k, v in b["qf_sd"].items()}
    model = StandaloneLightweightQFormer(cfg_dict=b["cfg_dict"], device=device, tap_deep=10).to(device)
    model.load_state_dict(sd_fp32, strict=True)
    model.eval()
    prepared = b["prepared"]

    exp1b_traj = pd.read_csv(EXP1B_TRAJ_CSV).to_dict("records") if os.path.exists(EXP1B_TRAJ_CSV) else []
    exp1b_sum = pd.read_csv(EXP1B_SUM_CSV).to_dict("records") if os.path.exists(EXP1B_SUM_CSV) else []
    done_1b = {(r["config"], r["variant"]) for r in exp1b_sum}
    print(f"[Exp 1B Resume] Preserved {len(exp1b_sum)} existing rows!", flush=True)

    core_variants = [
        ("01_Query_Only (lr=1e-3)",            "query_only",       1e-3),
        ("02_LN_Only (lr=1e-3)",               "ln_only",          1e-3),
        ("03_Query_plus_LN (lr=1e-3)",         "query_plus_ln",    1e-3),
        ("04_MLP_IQA_Only (lr=1e-3)",          "mlp_only",         1e-3),
        ("05_MLP_IQA_Only (lr=1e-4)",          "mlp_only",         1e-4),
        ("06_Query_plus_MLP_IQA (lr=1e-3)",    "query_plus_mlp",   1e-3),
        ("07_Full_QFormer_plus_MLP (lr=1e-4)", "full_qf_plus_mlp", 1e-4),
    ]
    exp1b_plan = [
        ("AGIQA-20K (1320) [Shuffled-IID]", "AGIQA-20K (1320)", "shuffled",  core_variants),
        ("AGHI-QA (800) [Canonical]",       "AGHI-QA (800)",    "canonical", core_variants),
        ("Q-Eval (800) [Canonical]",        "Q-Eval (800)",     "canonical", core_variants),
    ]

    for cfg_label, ds_key, ord_mode, variants in exp1b_plan:
        sp = prepared[ds_key]
        N = sp["N"]
        perm = np.arange(N, dtype=np.int64) if ord_mode == "canonical" else np.random.RandomState(42).permutation(N).astype(np.int64)
        for v_label, mode, lr in variants:
            if (cfg_label, v_label) in done_1b:
                continue
            tv = time.time()
            v_rows = run_unfreeze_variant_bs64_safe(model, sp, perm, mode, lr, device, amp_dtype, bs=64, max_step=MAX_STEP)
            for r in v_rows:
                exp1b_traj.append({"config": cfg_label, "dataset": ds_key, "order_mode": ord_mode, "variant": v_label, "mode": mode, **r})
            s_row = make_exp1b_summary_row(cfg_label, ds_key, ord_mode, v_label, lr, v_rows)
            exp1b_sum.append(s_row)
            done_1b.add((cfg_label, v_label))
            print(
                f"  [{cfg_label} | {v_label}] ({s_row['n_trainable_params']:,}p) "
                f"S15={s_row['srcc_gt_s15']:.4f}, S25={s_row['srcc_gt_s25']:.4f}, Best={s_row['best_srcc_gt']:.4f}@S{s_row['best_step']} [{time.time()-tv:.1f}s]",
                flush=True,
            )
            pd.DataFrame(exp1b_traj).to_csv(EXP1B_TRAJ_CSV, index=False)
            pd.DataFrame(exp1b_sum).to_csv(EXP1B_SUM_CSV, index=False)

    print(f"WORKER_1B_ALL_DONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
