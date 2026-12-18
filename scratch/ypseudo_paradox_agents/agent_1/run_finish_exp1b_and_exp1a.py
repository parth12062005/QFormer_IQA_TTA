#!/home/ovais/miniconda/envs/qwen_vl/bin/python
"""
Unified Fast-Track Completion Script for Agent 1 (`Exp 1A` + `Exp 1B` + `100-Step BS=64 Floor`):
1. Preserves all already-saved rows in `exp1a_prior_mse_bs_*.csv` and `exp1b_unfreeze_hierarchy_*.csv`.
2. Runs Group-Packed `Exp 1A` (`BS in {4, 8, 16, 32, 64, Full}`, `s in {0, 1, 3, 5, 10, 15, 20, 25}`)
   across `AGIQA-20K [Shuffled-IID]`, `AGIQA-20K [Prompt-Coherent]`, `AGIQA-20K [Canonical-GenSorted]`,
   `AGHI-QA (800) [Canonical]`, `Q-Eval (800) [Canonical]`, and `HPDv2 (800) [Shuffled-IID]`.
3. Runs 100-step `BS=64` asymptotic floor check (`s in {0, 1, 3, 5, 10, 15, 20, 25, 50, 100}`) on
   `AGIQA-20K [Shuffled-IID]`, `AGHI-QA (800)`, and `Q-Eval (800)` -> `exp1a_100step_bs64_floor.csv`.
4. Completes `Exp 1B` (`01_Query_Only` through `07_Full_QFormer_plus_MLP` = 109M params) across
   `AGIQA-20K [Shuffled-IID]`, `AGHI-QA (800) [Canonical]`, and `Q-Eval (800) [Canonical]`.
"""

import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import sys
import gc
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
from eval_hpd_benchmark import evaluate_pairs
from run_full_test_5seed_prompt_coherent_tta import LightweightL10OnlyMeanPoolQFormer


def compute_hpd_pairwise_acc(pairs_df, image_names, scores_np):
    sc_map = dict(zip(image_names, np.asarray(scores_np).tolist()))
    return float(evaluate_pairs(pairs_df, sc_map)["overall_acc"])


AGENT_DIR = "/home/ovais/QFormer_IQA_TTA/scratch/ypseudo_paradox_agents/agent_1"
PREP_CACHE_PT = os.path.join(AGENT_DIR, "stage1_prepared_cache.pt")

EXP1B_TRAJ_CSV = os.path.join(AGENT_DIR, "exp1b_unfreeze_hierarchy_trajectory.csv")
EXP1B_SUM_CSV = os.path.join(AGENT_DIR, "exp1b_unfreeze_hierarchy_summary.csv")

EXP1A_TRAJ_CSV = os.path.join(AGENT_DIR, "exp1a_prior_mse_bs_trajectory.csv")
EXP1A_SUM_CSV = os.path.join(AGENT_DIR, "exp1a_prior_mse_bs_summary.csv")
EXP1A_100STEP_BS64_CSV = os.path.join(AGENT_DIR, "exp1a_100step_bs64_floor.csv")

EVAL_STEPS = (0, 1, 3, 5, 10, 15, 20, 25)
MAX_STEP = 25


def trim_tokens(ids_b, msk_b, n_q=32):
    """Slices off trailing all-zero right-padding columns (mathematically bit-identical in BERT)."""
    txt_msk = msk_b[:, n_q:]
    active_cols = torch.nonzero(txt_msk.sum(dim=0) > 0, as_tuple=False)
    l_act = int(active_cols[-1].item()) + 1 if active_cols.numel() > 0 else 1
    return ids_b[:, :l_act], msk_b[:, : n_q + l_act]


def forward_q_only_pred(model, q_batch, img_emb, input_ids, mm_mask):
    n_q = q_batch.size(1)
    ids_t, msk_t = trim_tokens(input_ids, mm_mask, n_q=n_q)
    img_atts = torch.ones(img_emb.size()[:-1], dtype=torch.long, device=img_emb.device)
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
    """
    Returns `(order_perm, episode_slices)` for:
      - `canonical`: dataset arrival order `[0..N-1]`
      - `shuffled`: i.i.d. random permutation (`seed=42`)
      - `prompt_coherent`: zero-leakage prompt-group coherent batching (`seed=43`, matching
        `build_prompt_coherent_batches` in `run_full_test_5seed_prompt_coherent_tta.py`)
    """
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


def run_unfreeze_variant_bs64_safe(model, sp, order_perm, mode, lr, device, bs=64, max_step=MAX_STEP):
    N = sp["N"]
    named_trainable, n_params = configure_trainable_params(model, mode)
    trainable_params = [p for _, p in named_trainable]
    snap_cpu = [p.detach().cpu().clone() for p in trainable_params]

    img_emb_all = sp["img_emb"][order_perm]
    input_ids_all = sp["input_ids"][order_perm]
    mm_mask_all = sp["mm_mask"][order_perm]
    y_pseudo_ord = torch.from_numpy(sp["y_pseudo_np"][order_perm]).float()

    preds_ord_by_step = {s: np.zeros(N, dtype=np.float32) for s in EVAL_STEPS if s > 0}
    preds_ord_by_step[0] = sp["pred_zs_np"][order_perm].copy()

    episode_slices = [(i0, min(N, i0 + bs)) for i0 in range(0, N, bs)]
    micro_bs = 32 if mode == "full_qf_plus_mlp" else bs

    for i0, i1 in episode_slices:
        B = i1 - i0
        img_b = img_emb_all[i0:i1].to(device, dtype=torch.float32, non_blocking=True)
        ids_b = input_ids_all[i0:i1].to(device, non_blocking=True)
        msk_b = mm_mask_all[i0:i1].to(device, non_blocking=True)
        yp_b = y_pseudo_ord[i0:i1].to(device, non_blocking=True)

        opt = torch.optim.AdamW(trainable_params, lr=lr)

        if mode == "mlp_only":
            with torch.no_grad():
                ids_t, msk_t = trim_tokens(ids_b, msk_b, n_q=32)
                img_atts = torch.ones(img_b.size()[:-1], dtype=torch.long, device=device)
                q_batch = model.model.query_tokens.expand(B, -1, -1)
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
                    pred_mb = forward_q_only_pred(
                        model, q_mb, img_b[m0:m1], ids_b[m0:m1], msk_b[m0:m1]
                    )
                    step_preds.append(pred_mb.detach())
                    loss_mb = F.mse_loss(pred_mb, yp_b[m0:m1], reduction="sum") / float(B)
                    loss_mb.backward()
                if (s - 1) in EVAL_STEPS and (s - 1) > 0:
                    preds_ord_by_step[s - 1][i0:i1] = torch.cat(step_preds, dim=0).cpu().numpy()
                opt.step()

            with torch.no_grad():
                end_preds = []
                for m0 in range(0, B, micro_bs):
                    m1 = min(B, m0 + micro_bs)
                    q_mb = model.model.query_tokens.expand(m1 - m0, -1, -1)
                    end_preds.append(
                        forward_q_only_pred(model, q_mb, img_b[m0:m1], ids_b[m0:m1], msk_b[m0:m1])
                    )
                preds_ord_by_step[max_step][i0:i1] = torch.cat(end_preds, dim=0).cpu().numpy()

        opt.zero_grad(set_to_none=True)
        del opt
        with torch.no_grad():
            for p, p_init_cpu in zip(trainable_params, snap_cpu):
                p.copy_(p_init_cpu.to(device, non_blocking=True))
        if mode == "full_qf_plus_mlp":
            torch.cuda.empty_cache()

    del snap_cpu
    gc.collect()
    torch.cuda.empty_cache()

    rows = evaluate_predictions_across_steps(
        sp,
        order_perm,
        episode_slices,
        preds_ord_by_step,
        {"n_trainable_params": int(n_params), "lr": float(lr)},
    )
    return rows, preds_ord_by_step


def run_packed_query_only_bs(
    model, sp, ord_mode, bs_raw, device, max_step=MAX_STEP, eval_steps=EVAL_STEPS, lr=1e-3, pack_cap=64
):
    """
    Mathematically exact Group-Packed `Query_Only` TTA for `bs_raw in {4, 8, 16, 32, 64, -1}`.
    """
    N = sp["N"]
    eff_bs = N if bs_raw == -1 else int(bs_raw)
    order_perm, episode_slices = build_episode_plan(sp, ord_mode, eff_bs)

    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    q_snap = model.model.query_tokens.detach().clone()  # [1, 32, 768]

    img_emb_all = sp["img_emb"][order_perm]
    input_ids_all = sp["input_ids"][order_perm]
    mm_mask_all = sp["mm_mask"][order_perm]
    y_pseudo_ord = torch.from_numpy(sp["y_pseudo_np"][order_perm]).float()

    preds_ord_by_step = {s: np.zeros(N, dtype=np.float32) for s in eval_steps if s > 0}
    preds_ord_by_step[0] = sp["pred_zs_np"][order_perm].copy()

    if bs_raw == -1:
        q_var = q_snap.clone().requires_grad_(True)
        opt = torch.optim.AdamW([q_var], lr=lr)
        for s in range(1, max_step + 1):
            opt.zero_grad(set_to_none=True)
            step_preds = []
            for c0 in range(0, N, pack_cap):
                c1 = min(N, c0 + pack_cap)
                img_c = img_emb_all[c0:c1].to(device, dtype=torch.float32, non_blocking=True)
                ids_c = input_ids_all[c0:c1].to(device, non_blocking=True)
                msk_c = mm_mask_all[c0:c1].to(device, non_blocking=True)
                yp_c = y_pseudo_ord[c0:c1].to(device, non_blocking=True)
                q_c = q_var.expand(c1 - c0, -1, -1)
                pred_c = forward_q_only_pred(model, q_c, img_c, ids_c, msk_c)
                step_preds.append(pred_c.detach().cpu())
                loss_c = F.mse_loss(pred_c, yp_c, reduction="sum") / float(N)
                loss_c.backward()
            if (s - 1) in eval_steps and (s - 1) > 0:
                preds_ord_by_step[s - 1][:] = torch.cat(step_preds, dim=0).numpy()
            opt.step()

        with torch.no_grad():
            end_preds = []
            for c0 in range(0, N, pack_cap):
                c1 = min(N, c0 + pack_cap)
                img_c = img_emb_all[c0:c1].to(device, dtype=torch.float32, non_blocking=True)
                ids_c = input_ids_all[c0:c1].to(device, non_blocking=True)
                msk_c = mm_mask_all[c0:c1].to(device, non_blocking=True)
                end_preds.append(
                    forward_q_only_pred(model, q_var.expand(c1 - c0, -1, -1), img_c, ids_c, msk_c).cpu()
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

            img_c = img_emb_all[c0:c1].to(device, dtype=torch.float32, non_blocking=True)
            ids_c = input_ids_all[c0:c1].to(device, non_blocking=True)
            msk_c = mm_mask_all[c0:c1].to(device, non_blocking=True)
            yp_c = y_pseudo_ord[c0:c1].to(device, non_blocking=True)

            q_packed = q_snap.expand(G, -1, -1).clone().requires_grad_(True)
            opt = torch.optim.AdamW([q_packed], lr=lr)

            for s in range(1, max_step + 1):
                opt.zero_grad(set_to_none=True)
                q_batch = q_packed[group_idx]
                pred_c = forward_q_only_pred(model, q_batch, img_c, ids_c, msk_c)
                if (s - 1) in eval_steps and (s - 1) > 0:
                    preds_ord_by_step[s - 1][c0:c1] = pred_c.detach().cpu().numpy()
                loss_sum = (((pred_c - yp_c) ** 2) * inv_len_per_sample).sum()
                loss_sum.backward()
                opt.step()

            with torch.no_grad():
                pred_end = forward_q_only_pred(model, q_packed[group_idx], img_c, ids_c, msk_c)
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


def verify_packed_equivalence(model, sp, device):
    """Proves numerically (`< 1e-6`) that Group-Packed `Q_packed` == Sequential Episode TTA."""
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    q_snap = model.model.query_tokens.detach().clone()

    img8 = sp["img_emb"][:8].to(device, dtype=torch.float32)
    ids8 = sp["input_ids"][:8].to(device)
    msk8 = sp["mm_mask"][:8].to(device)
    yp8 = torch.from_numpy(sp["y_pseudo_np"][:8]).float().to(device)

    seq_preds = []
    for g in range(2):
        qg = q_snap.clone().requires_grad_(True)
        opt = torch.optim.AdamW([qg], lr=1e-3)
        for _ in range(3):
            opt.zero_grad()
            p_g = forward_q_only_pred(model, qg.expand(4, -1, -1), img8[4*g:4*(g+1)], ids8[4*g:4*(g+1)], msk8[4*g:4*(g+1)])
            F.mse_loss(p_g, yp8[4*g:4*(g+1)]).backward()
            opt.step()
        with torch.no_grad():
            seq_preds.append(forward_q_only_pred(model, qg.expand(4, -1, -1), img8[4*g:4*(g+1)], ids8[4*g:4*(g+1)], msk8[4*g:4*(g+1)]))
    seq_cat = torch.cat(seq_preds, dim=0)

    qp = q_snap.expand(2, -1, -1).clone().requires_grad_(True)
    opt_p = torch.optim.AdamW([qp], lr=1e-3)
    gidx = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1], dtype=torch.long, device=device)
    for _ in range(3):
        opt_p.zero_grad()
        pp = forward_q_only_pred(model, qp[gidx], img8, ids8, msk8)
        ((((pp - yp8) ** 2) * 0.25).sum()).backward()
        opt_p.step()
    with torch.no_grad():
        pack_cat = forward_q_only_pred(model, qp[gidx], img8, ids8, msk8)

    max_err = float(torch.max(torch.abs(seq_cat - pack_cat)).item())
    print(f"[Self-Test] Group-Packed vs Sequential TTA max |diff| after 3 AdamW steps = {max_err:.2e}", flush=True)
    assert max_err < 1e-5, f"Packed equivalence failed: {max_err}"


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
    t0 = time.time()
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Fast-Track Revival Runner] Device: {device}", flush=True)

    qf_ckpt = os.path.join(OUT_DIR, "qformer_l10only_meanpool_seq.pth")
    model = LightweightL10OnlyMeanPoolQFormer(device=device, tap_deep=10).to(device)
    model.load_state_dict(torch.load(qf_ckpt, map_location=device, weights_only=False))
    model.eval()

    prepared = torch.load(PREP_CACHE_PT, map_location="cpu", weights_only=False)
    verify_packed_equivalence(model, prepared["Q-Eval (800)"], device)

    # =========================================================================
    # PART 1: Resume & Complete Group-Packed `Exp 1A` (`BS in {4, 8, 16, 32, 64, Full}`)
    # Preserving already-saved `BS=1` row in `exp1a_prior_mse_bs_summary.csv`!
    # =========================================================================
    exp1a_traj = pd.read_csv(EXP1A_TRAJ_CSV).to_dict("records") if os.path.exists(EXP1A_TRAJ_CSV) else []
    exp1a_sum = pd.read_csv(EXP1A_SUM_CSV).to_dict("records") if os.path.exists(EXP1A_SUM_CSV) else []
    done_1a = {(r["config"], r["bs_label"]) for r in exp1a_sum}
    print(f"\n[Exp 1A Resume] Preserved {len(exp1a_sum)} existing summary rows: {sorted(done_1a)}", flush=True)

    exp1a_configs = [
        ("AGIQA-20K (1320) [Shuffled-IID]",       "AGIQA-20K (1320)", "shuffled"),
        ("AGIQA-20K (1320) [Prompt-Coherent]",    "AGIQA-20K (1320)", "prompt_coherent"),
        ("AGIQA-20K (1320) [Canonical-GenSorted]", "AGIQA-20K (1320)", "canonical"),
        ("AGHI-QA (800) [Canonical]",             "AGHI-QA (800)",    "canonical"),
        ("Q-Eval (800) [Canonical]",              "Q-Eval (800)",     "canonical"),
        ("HPDv2 (800) [Shuffled-IID]",            "HPDv2 (800)",      "shuffled"),
    ]
    batch_sizes_1a = (4, 8, 16, 32, 64, -1)

    bs64_query_cache = {}

    for cfg_label, ds_key, ord_mode in exp1a_configs:
        sp = prepared[ds_key]
        N = sp["N"]
        print(f"\n==================== [Exp 1A Packed | 25 Steps] {cfg_label} (N={N}) ====================", flush=True)

        for bs_raw in batch_sizes_1a:
            eff_bs = N if bs_raw == -1 else int(bs_raw)
            bs_label = f"Full ({N})" if bs_raw == -1 else f"BS={eff_bs}"
            if (cfg_label, bs_label) in done_1a:
                print(f"  [Skip — already saved] {bs_label}", flush=True)
                continue

            tbs = time.time()
            bs_rows = run_packed_query_only_bs(model, sp, ord_mode, bs_raw, device, max_step=MAX_STEP, lr=1e-3)
            for r in bs_rows:
                exp1a_traj.append({"config": cfg_label, "dataset": ds_key, "order_mode": ord_mode, **r})
            s_row = make_exp1a_summary_row(cfg_label, ds_key, ord_mode, bs_rows)
            exp1a_sum.append(s_row)
            done_1a.add((cfg_label, bs_label))

            if bs_raw == 64 and ord_mode in ("canonical", "shuffled"):
                bs64_query_cache[cfg_label] = bs_rows

            pair_str = f" | PairAcc@25={s_row['pair_acc_s25']:.2f}%" if not np.isnan(s_row["pair_acc_s25"]) else ""
            print(
                f"  {s_row['bs_label']:>11} | MSE_yp: {s_row['mse_yp_s0']:.4f}->{s_row['mse_yp_s25']:.5f} "
                f"(within@25={s_row['within_mse_yp_s25']:.5f}) | SRCC(y,yp)@25={s_row['srcc_yp_s25']:.4f} | "
                f"SRCC(y,GT) [ZS={s_row['zs_srcc']:.4f}, yp={s_row['ypseudo_srcc']:.4f}]: "
                f"S5={s_row['srcc_gt_s5']:.4f}, S15={s_row['srcc_gt_s15']:.4f}, S25={s_row['srcc_gt_s25']:.4f} "
                f"(PLCC@25={s_row['plcc_gt_s25']:.4f}){pair_str} [{time.time() - tbs:.1f}s]",
                flush=True,
            )
            pd.DataFrame(exp1a_traj).to_csv(EXP1A_TRAJ_CSV, index=False)
            pd.DataFrame(exp1a_sum).to_csv(EXP1A_SUM_CSV, index=False)

    # =========================================================================
    # PART 1.5: 100-Step Asymptotic Structural Floor Check at `BS=64` (~20s total)
    # Directly pairs with `exp1a_preserved_100step_bs1_2_4_a20k.csv`!
    # =========================================================================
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
            model, sp, ord_mode, 64, device, max_step=100, eval_steps=steps_100, lr=1e-3
        )
        for r in r100:
            floor_rows.append({"config": cfg_label, "dataset": ds_key, "order_mode": ord_mode, **r})
        df100 = pd.DataFrame(r100)
        s25 = df100[df100["step"] == 25].iloc[0]
        s50 = df100[df100["step"] == 50].iloc[0]
        s100 = df100[df100["step"] == 100].iloc[0]
        print(
            f"[100-Step BS=64 Floor] {cfg_label}: "
            f"MSE_yp@25={s25['mse_vs_ypseudo']:.5f}, @50={s50['mse_vs_ypseudo']:.5f}, @100={s100['mse_vs_ypseudo']:.5f} "
            f"(within@100={s100['within_batch_mse_ypseudo']:.5f}) | "
            f"SRCC(y,yp)@100={s100['srcc_vs_ypseudo']:.4f} | "
            f"SRCC(y,GT): @25={s25['srcc_vs_gt']:.4f}, @50={s50['srcc_vs_gt']:.4f}, @100={s100['srcc_vs_gt']:.4f} "
            f"(yp={s100['ypseudo_srcc']:.4f}) [{time.time() - t100:.1f}s]",
            flush=True,
        )
    pd.DataFrame(floor_rows).to_csv(EXP1A_100STEP_BS64_CSV, index=False)

    # =========================================================================
    # PART 2: Resume & Complete `Exp 1B` (`exp1b_unfreeze_hierarchy_*.csv`)
    # Preserving all 6 already-saved `AGIQA-20K [Shuffled-IID]` rows!
    # =========================================================================
    exp1b_traj = pd.read_csv(EXP1B_TRAJ_CSV).to_dict("records") if os.path.exists(EXP1B_TRAJ_CSV) else []
    exp1b_sum = pd.read_csv(EXP1B_SUM_CSV).to_dict("records") if os.path.exists(EXP1B_SUM_CSV) else []
    done_1b = {(r["config"], r["variant"]) for r in exp1b_sum}
    print(f"\n[Exp 1B Resume] Preserved {len(exp1b_sum)} existing summary rows from disk.", flush=True)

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
        perm = (
            np.arange(N, dtype=np.int64)
            if ord_mode == "canonical"
            else np.random.RandomState(42).permutation(N).astype(np.int64)
        )
        print(f"\n==================== [Exp 1B Resume | BS=64 | 25 Steps] {cfg_label} (N={N}) ====================", flush=True)

        for v_label, mode, lr in variants:
            if (cfg_label, v_label) in done_1b:
                print(f"  [Skip — already saved] {v_label}", flush=True)
                continue

            tv = time.time()
            if mode == "query_only" and abs(lr - 1e-3) < 1e-9 and cfg_label in bs64_query_cache:
                v_rows = []
                for r in bs64_query_cache[cfg_label]:
                    rc = {k: v for k, v in r.items() if k not in ("batch_size", "bs_label", "num_episodes", "zs_pair_acc", "ypseudo_pair_acc", "pair_acc_gt")}
                    rc["n_trainable_params"] = 24576
                    rc["lr"] = 1e-3
                    v_rows.append(rc)
            else:
                v_rows, _ = run_unfreeze_variant_bs64_safe(model, sp, perm, mode, lr, device, bs=64, max_step=MAX_STEP)

            for r in v_rows:
                exp1b_traj.append({"config": cfg_label, "dataset": ds_key, "order_mode": ord_mode, "variant": v_label, "mode": mode, **r})
            s_row = make_exp1b_summary_row(cfg_label, ds_key, ord_mode, v_label, lr, v_rows)
            exp1b_sum.append(s_row)
            done_1b.add((cfg_label, v_label))

            print(
                f"  {v_label:<36} ({s_row['n_trainable_params']:>9,d} params) | "
                f"MSE_yp: {s_row['mse_yp_s0']:.4f}->{s_row['mse_yp_s25']:.5f} (within@25={s_row['within_mse_yp_s25']:.5f}) | "
                f"SRCC(y,yp)@25: {s_row['srcc_yp_s25']:.4f} | "
                f"SRCC(y,GT) [ZS={s_row['zs_srcc']:.4f}, yp={s_row['ypseudo_srcc']:.4f}]: "
                f"S5={s_row['srcc_gt_s5']:.4f}, S15={s_row['srcc_gt_s15']:.4f}, S25={s_row['srcc_gt_s25']:.4f} "
                f"(PLCC={s_row['plcc_gt_s25']:.4f}) [{time.time() - tv:.1f}s]",
                flush=True,
            )
            pd.DataFrame(exp1b_traj).to_csv(EXP1B_TRAJ_CSV, index=False)
            pd.DataFrame(exp1b_sum).to_csv(EXP1B_SUM_CSV, index=False)

    peak_vram = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if torch.cuda.is_available() else 0.0
    print(f"\n[All Fast-Track Experiments Completed] Total time: {time.time() - t0:.1f}s | Peak VRAM: {peak_vram:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
