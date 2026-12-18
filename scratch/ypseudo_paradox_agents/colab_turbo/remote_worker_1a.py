#!/usr/bin/env python3
"""
Colab GPU Worker 1A: Completes remaining `Exp 1A` (`BS in {4, 8, 16, 32, 64, Full}`)
+ `100-Step BS=64 Asymptotic Floor` using `bfloat16` Tensor Core autocast & FP32 master weights.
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
from standalone_qformer import (
    StandaloneLightweightQFormer,
    compute_srcc_plcc,
    compute_hpd_pairwise_acc,
)

BUNDLE_PT = "/content/bundle_ag1_fp16.pt"
OUT_DIR = "/content/out_1a"

EXP1A_TRAJ_CSV = os.path.join(OUT_DIR, "exp1a_prior_mse_bs_trajectory.csv")
EXP1A_SUM_CSV = os.path.join(OUT_DIR, "exp1a_prior_mse_bs_summary.csv")
EXP1A_100STEP_BS64_CSV = os.path.join(OUT_DIR, "exp1a_100step_bs64_floor.csv")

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


def build_episode_plan(sp, ord_mode, eff_bs):
    N = sp["N"]
    if ord_mode == "canonical":
        perm = np.arange(N, dtype=np.int64)
        slices = [(i0, min(N, i0 + eff_bs)) for i0 in range(0, N, eff_bs)]
        return perm, slices
    elif ord_mode == "shuffled":
        perm = np.random.RandomState(42).permutation(N).astype(np.int64)
        slices = [(i0, min(N, i0 + eff_bs)) for i0 in range(0, N, eff_bs)]
        return perm, slices
    elif ord_mode == "prompt_coherent":
        prompt_to_idxs = {}
        prompt_order = []
        for i, p_raw in enumerate(sp["prompts"]):
            pk = str(p_raw).strip()
            if pk not in prompt_to_idxs:
                prompt_to_idxs[pk] = []
                prompt_order.append(pk)
            prompt_to_idxs[pk].append(i)
        groups = [prompt_to_idxs[pk] for pk in prompt_order]
        group_order = np.random.RandomState(43 * 100 + 0).permutation(len(groups)).tolist()

        batch_index_lists = []
        cur_idxs = []
        for gi in group_order:
            g_idxs = groups[gi]
            if len(g_idxs) > eff_bs:
                if cur_idxs:
                    batch_index_lists.append(cur_idxs)
                    cur_idxs = []
                for s0 in range(0, len(g_idxs), eff_bs):
                    batch_index_lists.append(g_idxs[s0 : s0 + eff_bs])
            else:
                if cur_idxs and (len(cur_idxs) + len(g_idxs) > eff_bs):
                    batch_index_lists.append(cur_idxs)
                    cur_idxs = list(g_idxs)
                else:
                    cur_idxs.extend(g_idxs)
        if cur_idxs:
            batch_index_lists.append(cur_idxs)

        perm = np.array([idx for b in batch_index_lists for idx in b], dtype=np.int64)
        slices = []
        cur = 0
        for b in batch_index_lists:
            slices.append((cur, cur + len(b)))
            cur += len(b)
        assert cur == N and len(np.unique(perm)) == N
        return perm, slices
    else:
        raise ValueError(f"Unknown ord_mode: {ord_mode}")


def evaluate_predictions_across_steps(
    sp, order_perm, episode_slices, preds_ord_by_step, extra_meta, eval_steps=EVAL_STEPS
):
    N = sp["N"]
    inv_ord = np.argsort(order_perm)
    yp_ord_np = sp["y_pseudo_np"][order_perm]
    gt_np = sp["gt_np"]
    yp_np = sp["y_pseudo_np"]
    zs_srcc, zs_plcc = compute_srcc_plcc(sp["pred_zs_np"], gt_np)
    yp_srcc, yp_plcc = compute_srcc_plcc(yp_np, gt_np)

    has_pairs = sp.get("pairs_df") is not None
    zs_pair_acc = (
        compute_hpd_pairwise_acc(sp["pairs_df"], sp["image_names"], sp["pred_zs_np"])
        if has_pairs
        else np.nan
    )
    yp_pair_acc = (
        compute_hpd_pairwise_acc(sp["pairs_df"], sp["image_names"], yp_np)
        if has_pairs
        else np.nan
    )

    rows = []
    for s in eval_steps:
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

        row = {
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
        }
        if "include_pair_acc" in extra_meta:
            del row["include_pair_acc"]
            pair_acc = (
                compute_hpd_pairwise_acc(sp["pairs_df"], sp["image_names"], p_orig)
                if has_pairs
                else np.nan
            )
            row["zs_pair_acc"] = float(zs_pair_acc) if has_pairs else np.nan
            row["ypseudo_pair_acc"] = float(yp_pair_acc) if has_pairs else np.nan
            row["pair_acc_gt"] = float(pair_acc) if has_pairs else np.nan
        rows.append(row)
    return rows


def run_packed_query_only_bs(
    model, sp, ord_mode, bs_raw, device, amp_dtype, max_step=MAX_STEP, eval_steps=EVAL_STEPS, lr=1e-3, pack_cap=64
):
    N = sp["N"]
    eff_bs = N if bs_raw == -1 else int(bs_raw)
    order_perm, episode_slices = build_episode_plan(sp, ord_mode, eff_bs)

    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    q_snap = model.model.query_tokens.detach().clone()

    img_emb_all = sp["img_emb"][order_perm]
    input_ids_all = sp["input_ids"][order_perm]
    mm_mask_all = sp["mm_mask"][order_perm]
    y_pseudo_ord = torch.from_numpy(sp["y_pseudo_np"][order_perm]).float()

    preds_ord_by_step = {s: np.zeros(N, dtype=np.float32) for s in eval_steps if s > 0}
    preds_ord_by_step[0] = sp["pred_zs_np"][order_perm].copy()

    use_scaler = (amp_dtype == torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    if bs_raw == -1:
        q_var = q_snap.clone().requires_grad_(True)
        opt = torch.optim.AdamW([q_var], lr=lr)
        for s in range(1, max_step + 1):
            opt.zero_grad(set_to_none=True)
            step_preds = []
            for c0 in range(0, N, pack_cap):
                c1 = min(N, c0 + pack_cap)
                img_c = img_emb_all[c0:c1].to(device, dtype=amp_dtype, non_blocking=True)
                ids_c = input_ids_all[c0:c1].to(device, non_blocking=True)
                msk_c = mm_mask_all[c0:c1].to(device, non_blocking=True)
                yp_c = y_pseudo_ord[c0:c1].to(device, non_blocking=True)
                q_c = q_var.expand(c1 - c0, -1, -1)
                pred_c = forward_q_only_pred(model, q_c, img_c, ids_c, msk_c, amp_dtype)
                step_preds.append(pred_c.detach().cpu())
                loss_c = F.mse_loss(pred_c, yp_c, reduction="sum") / float(N)
                if use_scaler:
                    scaler.scale(loss_c).backward()
                else:
                    loss_c.backward()
            if (s - 1) in eval_steps and (s - 1) > 0:
                preds_ord_by_step[s - 1][:] = torch.cat(step_preds, dim=0).numpy()
            if use_scaler:
                scaler.step(opt)
                scaler.update()
            else:
                opt.step()

        with torch.no_grad():
            end_preds = []
            for c0 in range(0, N, pack_cap):
                c1 = min(N, c0 + pack_cap)
                img_c = img_emb_all[c0:c1].to(device, dtype=amp_dtype, non_blocking=True)
                ids_c = input_ids_all[c0:c1].to(device, non_blocking=True)
                msk_c = mm_mask_all[c0:c1].to(device, non_blocking=True)
                end_preds.append(
                    forward_q_only_pred(model, q_var.expand(c1 - c0, -1, -1), img_c, ids_c, msk_c, amp_dtype).cpu()
                )
            preds_ord_by_step[max_step][:] = torch.cat(end_preds, dim=0).numpy()
        del opt, q_var
    else:
        packed_groups = []
        cur_group = []
        cur_cnt = 0
        for e0, e1 in episode_slices:
            elen = e1 - e0
            if cur_cnt + elen > pack_cap and len(cur_group) > 0:
                packed_groups.append(cur_group)
                cur_group = [(e0, e1)]
                cur_cnt = elen
            else:
                cur_group.append((e0, e1))
                cur_cnt += elen
        if len(cur_group) > 0:
            packed_groups.append(cur_group)

        for grp in packed_groups:
            c0 = grp[0][0]
            c1 = grp[-1][1]
            G = len(grp)
            lengths = [e1 - e0 for e0, e1 in grp]
            len_t = torch.tensor(lengths, dtype=torch.long, device=device)
            group_idx = torch.repeat_interleave(torch.arange(G, device=device), len_t)
            inv_len_per_sample = (1.0 / len_t.float())[group_idx]

            img_c = img_emb_all[c0:c1].to(device, dtype=amp_dtype, non_blocking=True)
            ids_c = input_ids_all[c0:c1].to(device, non_blocking=True)
            msk_c = mm_mask_all[c0:c1].to(device, non_blocking=True)
            yp_c = y_pseudo_ord[c0:c1].to(device, non_blocking=True)

            q_packed = q_snap.expand(G, -1, -1).clone().requires_grad_(True)
            opt = torch.optim.AdamW([q_packed], lr=lr)

            for s in range(1, max_step + 1):
                opt.zero_grad(set_to_none=True)
                q_batch = q_packed[group_idx]
                pred_c = forward_q_only_pred(model, q_batch, img_c, ids_c, msk_c, amp_dtype)
                if (s - 1) in eval_steps and (s - 1) > 0:
                    preds_ord_by_step[s - 1][c0:c1] = pred_c.detach().cpu().numpy()
                loss_sum = (((pred_c - yp_c) ** 2) * inv_len_per_sample).sum()
                if use_scaler:
                    scaler.scale(loss_sum).backward()
                    scaler.step(opt)
                    scaler.update()
                else:
                    loss_sum.backward()
                    opt.step()

            with torch.no_grad():
                pred_end = forward_q_only_pred(model, q_packed[group_idx], img_c, ids_c, msk_c, amp_dtype)
                preds_ord_by_step[max_step][c0:c1] = pred_end.cpu().numpy()
            del opt, q_packed

    bs_label = f"Full ({N})" if bs_raw == -1 else f"BS={eff_bs}"
    rows = evaluate_predictions_across_steps(
        sp,
        order_perm,
        episode_slices,
        preds_ord_by_step,
        {
            "batch_size": int(eff_bs),
            "bs_label": bs_label,
            "num_episodes": len(episode_slices),
            "include_pair_acc": True,
        },
        eval_steps=eval_steps,
    )
    return rows


def make_exp1a_summary_row(cfg_label, ds_key, ord_mode, bs_rows):
    df_bs = pd.DataFrame(bs_rows)
    r0 = df_bs[df_bs["step"] == 0].iloc[0]
    r5 = df_bs[df_bs["step"] == 5].iloc[0]
    r15 = df_bs[df_bs["step"] == 15].iloc[0]
    r20 = df_bs[df_bs["step"] == 20].iloc[0]
    r25 = df_bs[df_bs["step"] == 25].iloc[0]
    df_pos = df_bs[df_bs["step"] > 0]
    r_best = df_bs.loc[df_pos["srcc_vs_gt"].idxmax()]
    return {
        "config": cfg_label,
        "dataset": ds_key,
        "order_mode": ord_mode,
        "batch_size": int(r0["batch_size"]),
        "bs_label": r0["bs_label"],
        "num_episodes": int(r0["num_episodes"]),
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
        "srcc_gt_s20": r20["srcc_vs_gt"],
        "srcc_gt_s25": r25["srcc_vs_gt"],
        "plcc_gt_s15": r15["plcc_vs_gt"],
        "plcc_gt_s25": r25["plcc_vs_gt"],
        "best_srcc_gt": r_best["srcc_vs_gt"],
        "best_plcc_gt": r_best["plcc_vs_gt"],
        "best_step": int(r_best["step"]),
        "delta_s15_vs_zs": r15["delta_srcc_vs_zs"],
        "delta_s25_vs_zs": r25["delta_srcc_vs_zs"],
        "delta_best_vs_zs": r_best["delta_srcc_vs_zs"],
        "pair_acc_s0": r0["zs_pair_acc"],
        "pair_acc_ypseudo": r0["ypseudo_pair_acc"],
        "pair_acc_s15": r15["pair_acc_gt"],
        "pair_acc_s25": r25["pair_acc_gt"],
    }


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.time()
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8) else torch.float16
    print(f"[Worker 1A] Device: {torch.cuda.get_device_name(0)} | amp_dtype={amp_dtype}", flush=True)

    b = torch.load(BUNDLE_PT, map_location="cpu", weights_only=False)
    sd_fp32 = {k: (v.float() if torch.is_floating_point(v) else v) for k, v in b["qf_sd"].items()}
    model = StandaloneLightweightQFormer(cfg_dict=b["cfg_dict"], device=device, tap_deep=10).to(device)
    model.load_state_dict(sd_fp32, strict=True)
    model.eval()
    prepared = b["prepared"]

    exp1a_traj = pd.read_csv(EXP1A_TRAJ_CSV).to_dict("records") if os.path.exists(EXP1A_TRAJ_CSV) else []
    exp1a_sum = pd.read_csv(EXP1A_SUM_CSV).to_dict("records") if os.path.exists(EXP1A_SUM_CSV) else []
    done_1a = {(r["config"], r["bs_label"]) for r in exp1a_sum}
    print(f"[Exp 1A Resume] Preserved {len(exp1a_sum)} existing rows!", flush=True)

    exp1a_configs = [
        ("AGIQA-20K (1320) [Shuffled-IID]",        "AGIQA-20K (1320)", "shuffled"),
        ("AGIQA-20K (1320) [Prompt-Coherent]",     "AGIQA-20K (1320)", "prompt_coherent"),
        ("AGIQA-20K (1320) [Canonical-GenSorted]", "AGIQA-20K (1320)", "canonical"),
        ("AGHI-QA (800) [Canonical]",              "AGHI-QA (800)",    "canonical"),
        ("Q-Eval (800) [Canonical]",               "Q-Eval (800)",     "canonical"),
        ("HPDv2 (800) [Shuffled-IID]",             "HPDv2 (800)",      "shuffled"),
    ]
    batch_sizes_1a = (4, 8, 16, 32, 64, -1)

    for cfg_label, ds_key, ord_mode in exp1a_configs:
        sp = prepared[ds_key]
        N = sp["N"]
        for bs_raw in batch_sizes_1a:
            eff_bs = N if bs_raw == -1 else int(bs_raw)
            bs_label = f"Full ({N})" if bs_raw == -1 else f"BS={eff_bs}"
            if (cfg_label, bs_label) in done_1a:
                continue
            tbs = time.time()
            bs_rows = run_packed_query_only_bs(model, sp, ord_mode, bs_raw, device, amp_dtype, max_step=MAX_STEP, lr=1e-3)
            for r in bs_rows:
                exp1a_traj.append({"config": cfg_label, "dataset": ds_key, "order_mode": ord_mode, **r})
            s_row = make_exp1a_summary_row(cfg_label, ds_key, ord_mode, bs_rows)
            exp1a_sum.append(s_row)
            done_1a.add((cfg_label, bs_label))
            print(
                f"  [{cfg_label} | {bs_label}] S15={s_row['srcc_gt_s15']:.4f}, S25={s_row['srcc_gt_s25']:.4f}, "
                f"Best={s_row['best_srcc_gt']:.4f}@S{s_row['best_step']} [{time.time()-tbs:.1f}s]",
                flush=True,
            )
            pd.DataFrame(exp1a_traj).to_csv(EXP1A_TRAJ_CSV, index=False)
            pd.DataFrame(exp1a_sum).to_csv(EXP1A_SUM_CSV, index=False)

    steps_100 = (0, 1, 3, 5, 10, 15, 20, 25, 50, 100)
    floor_rows = []
    for cfg_label, ds_key, ord_mode in [
        ("AGIQA-20K (1320) [Shuffled-IID]", "AGIQA-20K (1320)", "shuffled"),
        ("AGHI-QA (800) [Canonical]",       "AGHI-QA (800)",    "canonical"),
        ("Q-Eval (800) [Canonical]",        "Q-Eval (800)",     "canonical"),
    ]:
        t100 = time.time()
        sp = prepared[ds_key]
        r100 = run_packed_query_only_bs(
            model, sp, ord_mode, 64, device, amp_dtype, max_step=100, eval_steps=steps_100, lr=1e-3
        )
        for r in r100:
            floor_rows.append({"config": cfg_label, "dataset": ds_key, "order_mode": ord_mode, **r})
        df100 = pd.DataFrame(r100)
        s100 = df100[df100["step"] == 100].iloc[0]
        print(f"  [100-Step BS=64 Floor | {cfg_label}] SRCC@100={s100['srcc_vs_gt']:.4f} [{time.time()-t100:.1f}s]", flush=True)
    pd.DataFrame(floor_rows).to_csv(EXP1A_100STEP_BS64_CSV, index=False)
    print(f"WORKER_1A_ALL_DONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
