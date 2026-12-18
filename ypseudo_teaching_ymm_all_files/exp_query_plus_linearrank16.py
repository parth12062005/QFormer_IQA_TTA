#!/home/ovais/miniconda/envs/qwen_vl/bin/python
"""
exp_query_plus_linearrank16.py
==============================
Ablation Suite 1: Query + LinearRank16 Complementarity Investigation

Objective:
  Test whether input query token adaptation (pre-Q-Former cross-attention steering)
  and post-Q-Former representation adaptation (low-rank bottleneck adapter before MLP_IQA)
  are complementary, redundant, or antagonistic.

Conditions Tested:
  ID   Trainable Components             Param Count   Description
  --------------------------------------------------------------------------------------
  A    Query only                       24,576        Pre-QF query tokens [1, 32, 768]
  B    LinearRank16 only                24,576        Post-QF adapter W_down (16x768) + W_up (768x16)
  C    Query + LinearRank16             49,152        Pre-QF query + Post-QF adapter jointly
  D    Query + MLP_IQA                  485,121       Pre-QF query + Unconstrained MLP regressor
  E    Query + LinearRank16 + MLP_IQA   509,697       Combined Pre-QF query + adapter + MLP regressor

Loss Modes:
  1) Prior_MSE:  0.40 * MSE(y_MM, y_prior)
  2) Full_4Loss: 1.00 * L_Desc10 + 0.20 * L_ITC + 0.40 * L_Prior + 0.15 * L_Cos128

Evaluated across 3 seeds (42, 101, 202) on:
  - AGIQA-20K (1320)
  - AGHI-QA (800)
  - Q-Eval (800)

Evaluated at Step 20 (tracking steps 0, 1, 5, 10, 15, 20) with lr=1e-3, AdamW.
"""

import os
import sys
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

OUT_DIR = "/home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files"
SUMMARY_CSV = os.path.join(OUT_DIR, "exp_query_linearrank16_summary.csv")
TRAJ_CSV = os.path.join(OUT_DIR, "exp_query_linearrank16_trajectory.csv")

sys.path.insert(0, OUT_DIR)
sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/scratch")

from common_agent3 import (
    load_locked_models_and_splits,
    compute_srcc_plcc,
    compute_weighted_aux_cosine_loss,
    set_seed,
    EVAL_STEPS,
)

EVAL_STEPS_SUBSET = [0, 1, 5, 10, 15, 20]
MAX_STEP = 20
LR = 1e-3
SEEDS = [42, 101, 202]
LOSS_MODES = ["Prior_MSE", "Full_4Loss"]
DATASETS = ["AGIQA-20K (1320)", "AGHI-QA (800)", "Q-Eval (800)"]

CONDITIONS = [
    ("A_Query_Only", "Query only", True, False, False),
    ("B_LinearRank16_Only", "LinearRank16 only", False, True, False),
    ("C_Query_Plus_LinearRank16", "Query + LinearRank16", True, True, False),
    ("D_Query_Plus_MLP", "Query + MLP_IQA", True, False, True),
    ("E_Query_Plus_LinearRank16_Plus_MLP", "Query + LinearRank16 + MLP_IQA", True, True, True),
]


class LinearRank16(nn.Module):
    """
    Symmetric Low-Rank Bottleneck Adapter:
      h_adapted = h + (h @ W_down.T) @ W_up.T
    Parameters: 16 * 768 + 768 * 16 = 24,576 parameters.
    Initialized with W_up = 0 so that at step 0:
      h_adapted = h + 0 = h (exact zero-shot preservation).
    """
    def __init__(self, in_dim=768, rank=16, device="cuda"):
        super().__init__()
        self.w_down = nn.Parameter(torch.randn(rank, in_dim, device=device) * (1.0 / np.sqrt(in_dim)))
        self.w_up = nn.Parameter(torch.zeros(in_dim, rank, device=device))

    def forward(self, x):
        return x + F.linear(F.linear(x, self.w_down), self.w_up)


def forward_step(model, img_emb, input_ids, mm_mask, adapter=None, need_extra=False):
    """
    Forward pass through Q-Former, applying the low-rank bottleneck adapter
    to both pooled mm_mean and intermediate Layer-10 queries.
    """
    B = img_emb.size(0)
    img_atts = torch.ones(img_emb.size()[:-1], dtype=torch.long, device=model.device)
    query_tokens = model.model.query_tokens.expand(B, -1, -1)

    with torch.amp.autocast("cuda", dtype=torch.float16):
        mm_out = model.model.Qformer.bert(
            input_ids,
            query_embeds=query_tokens,
            attention_mask=mm_mask,
            encoder_hidden_states=img_emb,
            encoder_attention_mask=img_atts,
            return_dict=True,
        )

    n_q = query_tokens.size(1)
    mm_q = mm_out.last_hidden_state[:, :n_q, :].float()
    mm_mean = mm_q.mean(dim=1)  # [B, 768]

    if adapter is not None:
        mm_mean = adapter(mm_mean)

    h_mean_ln = model.mean_ln(mm_mean)
    pred_mm = model.regressor_mm(h_mean_ln).squeeze(-1)  # [B]

    mm_proj = model.model.text_proj(mm_mean).float() if need_extra else None
    pred_l10 = None
    if need_extra:
        q10 = model._inter_deep[:, :n_q, :].float()
        if adapter is not None:
            q10 = adapter(q10)
        pred_l10 = model.desc_heads_l10(q10)

    return pred_mm, mm_mean, mm_proj, pred_l10


def compute_loss(loss_mode, pred_mm, mm_mean, mm_proj, pred_l10, tgt_embs, has_emb, w_b, text_feat_fixed, tp_b, y_inloop, meta_net):
    loss_pri = F.mse_loss(pred_mm, y_inloop)
    if loss_mode == "Prior_MSE":
        return 0.40 * loss_pri

    # Full_4Loss
    loss_d10 = compute_weighted_aux_cosine_loss(pred_l10, tgt_embs, has_emb, w_b)
    mm_norm = F.normalize(mm_proj, dim=-1)
    loss_itc = (1.0 - (mm_norm * text_feat_fixed).sum(dim=-1)).mean()
    v_qf_live = F.normalize(mm_mean, dim=-1)
    _, _, _, _, _, y_cos_live = meta_net(tp_b, v_qf_live)
    loss_cos = F.mse_loss(y_cos_live.squeeze(-1), y_inloop)
    return 1.00 * loss_d10 + 0.20 * loss_itc + 0.40 * loss_pri + 0.15 * loss_cos


def run_episode(
    model,
    meta_net,
    sp_info,
    cond_id,
    train_query,
    use_adapter,
    train_mlp,
    loss_mode,
    seed,
    device,
    lr=LR,
    max_step=MAX_STEP,
):
    N = sp_info["N"]
    tok_batches = sp_info["tok_batches"]
    w_cpu = sp_info["w_cpu"]
    t_prompt_all = sp_info["d_dict"]["t_prompt"]
    y_inloop_t = torch.from_numpy(sp_info["y_prior_np"]).float()
    need_extra = (loss_mode == "Full_4Loss")

    # Snapshot base weights
    q_snap = model.model.query_tokens.detach().clone()
    mlp_snap = {k: v.detach().clone() for k, v in model.regressor_mm.state_dict().items()}

    preds_by_step = {s: torch.zeros(N, dtype=torch.float32) for s in EVAL_STEPS_SUBSET}
    n_train_params = 0

    for b_idx, b in enumerate(tok_batches):
        idxs = b["idxs"]
        img_emb = b["img_emb"].to(device, dtype=torch.float32, non_blocking=True)
        input_ids = b["input_ids"].to(device, non_blocking=True)
        mm_mask = b["mm_mask"].to(device, non_blocking=True)
        tgt_embs = b["tgt_embs"].to(device, non_blocking=True)
        has_emb = b["has_emb"].to(device, non_blocking=True)
        text_feat_fixed = b["text_feat_fixed"].to(device, non_blocking=True) if b["text_feat_fixed"] is not None else None

        w_b = w_cpu[idxs].to(device, non_blocking=True)
        y_inloop = y_inloop_t[idxs].to(device, non_blocking=True)
        tp_b = t_prompt_all[idxs].to(device, non_blocking=True)

        # Set up adapter if enabled
        set_seed(seed * 1000 + b_idx)
        adapter = LinearRank16(in_dim=768, rank=16, device=device) if use_adapter else None

        # Parameter trainability
        trainable_params = []
        if train_query:
            model.model.query_tokens.requires_grad_(True)
            trainable_params.append(model.model.query_tokens)
        else:
            model.model.query_tokens.requires_grad_(False)

        if use_adapter:
            for p in adapter.parameters():
                p.requires_grad_(True)
            trainable_params.extend(list(adapter.parameters()))

        if train_mlp:
            for p in model.regressor_mm.parameters():
                p.requires_grad_(True)
            trainable_params.extend(list(model.regressor_mm.parameters()))
        else:
            for p in model.regressor_mm.parameters():
                p.requires_grad_(False)

        if n_train_params == 0:
            n_train_params = sum(p.numel() for p in trainable_params)

        optimizer = torch.optim.AdamW(trainable_params, lr=lr)

        # Step 0 prediction
        with torch.no_grad():
            pred0, _, _, _ = forward_step(model, img_emb, input_ids, mm_mask, adapter=adapter, need_extra=False)
            preds_by_step[0][idxs] = pred0.detach().cpu()

        # TTA Steps 1 .. max_step
        for s in range(1, max_step + 1):
            optimizer.zero_grad()
            pred_mm, mm_mean, mm_proj, pred_l10 = forward_step(
                model, img_emb, input_ids, mm_mask, adapter=adapter, need_extra=need_extra
            )
            loss = compute_loss(
                loss_mode, pred_mm, mm_mean, mm_proj, pred_l10,
                tgt_embs, has_emb, w_b, text_feat_fixed, tp_b, y_inloop, meta_net
            )
            loss.backward()
            optimizer.step()

            if s in preds_by_step:
                with torch.no_grad():
                    pred_s, _, _, _ = forward_step(model, img_emb, input_ids, mm_mask, adapter=adapter, need_extra=False)
                    preds_by_step[s][idxs] = pred_s.detach().cpu()

        # Episodic Reset
        model.model.query_tokens.data.copy_(q_snap)
        if train_mlp:
            model.regressor_mm.load_state_dict(mlp_snap)

    return {s: preds_by_step[s].numpy() for s in EVAL_STEPS_SUBSET}, n_train_params


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Exp-Rank16] Initializing on {device}...", flush=True)

    model, meta_net, splits = load_locked_models_and_splits(
        device, include_val800=False, include_qeval500=False
    )
    print(f"[Exp-Rank16] Loaded locked Q-Former + CleanMetaNet + 3 benchmarks.", flush=True)

    # Resume handling
    if os.path.exists(SUMMARY_CSV):
        existing_df = pd.read_csv(SUMMARY_CSV)
        summary_rows = existing_df.to_dict("records")
        done_keys = set((r["dataset"], r["loss_mode"], r["cond_id"], int(r["seed"])) for r in summary_rows)
        print(f"[Exp-Rank16] Resuming: found {len(summary_rows)} existing runs in {SUMMARY_CSV}", flush=True)
    else:
        summary_rows = []
        done_keys = set()

    traj_rows = []
    if os.path.exists(TRAJ_CSV):
        traj_df = pd.read_csv(TRAJ_CSV)
        traj_rows = traj_df.to_dict("records")

    total_runs = len(DATASETS) * len(LOSS_MODES) * len(CONDITIONS) * len(SEEDS)
    current_run = len(done_keys)
    print(f"[Exp-Rank16] Total planned configurations: {total_runs} (Remaining: {total_runs - current_run})", flush=True)

    for ds in DATASETS:
        sp_info = splits[ds]
        gt_np = sp_info["gt_np"]
        zs_np = sp_info["zs_np"]
        zs_srcc, zs_plcc = compute_srcc_plcc(zs_np, gt_np)

        for lmode in LOSS_MODES:
            for cond_id, desc, tr_q, tr_ad, tr_mlp in CONDITIONS:
                for seed in SEEDS:
                    key = (ds, lmode, cond_id, seed)
                    if key in done_keys:
                        continue

                    t_run0 = time.time()
                    preds_by_step, n_params = run_episode(
                        model=model,
                        meta_net=meta_net,
                        sp_info=sp_info,
                        cond_id=cond_id,
                        train_query=tr_q,
                        use_adapter=tr_ad,
                        train_mlp=tr_mlp,
                        loss_mode=lmode,
                        seed=seed,
                        device=device,
                        lr=LR,
                        max_step=MAX_STEP,
                    )
                    dt_run = time.time() - t_run0

                    srcc_at_step = {}
                    plcc_at_step = {}
                    for s in EVAL_STEPS_SUBSET:
                        s_srcc, s_plcc = compute_srcc_plcc(preds_by_step[s], gt_np)
                        srcc_at_step[s] = s_srcc
                        plcc_at_step[s] = s_plcc
                        traj_rows.append({
                            "dataset": ds,
                            "loss_mode": lmode,
                            "cond_id": cond_id,
                            "seed": seed,
                            "step": s,
                            "srcc": s_srcc,
                            "plcc": s_plcc,
                        })

                    final_srcc = srcc_at_step[MAX_STEP]
                    final_plcc = plcc_at_step[MAX_STEP]
                    delta_srcc = final_srcc - zs_srcc
                    delta_plcc = final_plcc - zs_plcc

                    summary_rows.append({
                        "dataset": ds,
                        "loss_mode": lmode,
                        "cond_id": cond_id,
                        "cond_desc": desc,
                        "seed": seed,
                        "num_params": n_params,
                        "zs_srcc": zs_srcc,
                        "zs_plcc": zs_plcc,
                        "step0_srcc": srcc_at_step[0],
                        "step1_srcc": srcc_at_step[1],
                        "step5_srcc": srcc_at_step[5],
                        "step10_srcc": srcc_at_step[10],
                        "step15_srcc": srcc_at_step[15],
                        "final_srcc": final_srcc,
                        "final_plcc": final_plcc,
                        "delta_srcc": delta_srcc,
                        "delta_plcc": delta_plcc,
                        "runtime_s": dt_run,
                    })

                    # Incremental save
                    pd.DataFrame(summary_rows).to_csv(SUMMARY_CSV, index=False)
                    pd.DataFrame(traj_rows).to_csv(TRAJ_CSV, index=False)
                    done_keys.add(key)

                    current_run += 1
                    sign = "+" if delta_srcc >= 0 else ""
                    print(
                        f"[{current_run:2d}/{total_runs}] {ds:17s} | {lmode:10s} | {cond_id:34s} | seed {seed:3d} "
                        f"| ZS={zs_srcc:.4f} -> Final={final_srcc:.4f} ({sign}{delta_srcc:.4f}) | {dt_run:.1f}s",
                        flush=True,
                    )

    print(f"\n[DONE] Exp-Rank16 complete in {time.time() - t0:.1f}s. Saved to:\n  {SUMMARY_CSV}\n  {TRAJ_CSV}", flush=True)


if __name__ == "__main__":
    main()
