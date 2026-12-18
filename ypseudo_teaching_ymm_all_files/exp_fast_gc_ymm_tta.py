#!/home/ovais/miniconda/envs/qwen_vl/bin/python
"""
exp_fast_gc_ymm_tta.py
======================
Fast Ablation: Group Contrastive (GC) Loss on the Output 768D Embedding using y_MM

User Specification:
  - Loss: GC loss on the output 768 embedding using y_MM (top 25% vs bottom 25%)
  - Trainable parameters: query_tokens ONLY (24,576 parameters, lr=1e-3, AdamW)
  - Number of steps: S = 25 per batch
  - Data: 500 samples each of the OOD datasets:
      1) AGIQA-20K (500)
      2) AGHI-QA (500)
      3) Q-Eval (500)
      4) AGIQA-3K (500)
  - Track steps: 0, 1, 5, 10, 15, 20, 25
  - Outputs:
      exp_fast_gc_ymm_summary.csv
      exp_fast_gc_ymm_trajectory.csv
"""

import os
import sys
import time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

OUT_DIR = "/home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files"
SUMMARY_CSV = os.path.join(OUT_DIR, "exp_fast_gc_ymm_summary.csv")
TRAJ_CSV = os.path.join(OUT_DIR, "exp_fast_gc_ymm_trajectory.csv")

sys.path.insert(0, OUT_DIR)
sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/scratch")

from common_agent3 import (
    load_locked_models_and_splits,
    compute_srcc_plcc,
    set_seed,
)

EVAL_STEPS = [0, 1, 5, 10, 15, 20, 25]
MAX_STEP = 25
LR = 1e-3
TARGET_N = 500
SEED = 42

DATASETS = ["AGIQA-20K (1320)", "AGHI-QA (800)", "Q-Eval (800)"]


def compute_gc_loss_vec(feats, preds, p=0.25, temperature=0.10):
    """
    Vectorized Group Contrastive (GC) loss on output 768D visual embeddings using y_mm.
    feats: [B, 768] (mean-pooled visual query tokens)
    preds: [B] (y_mm predicted quality scores)
    p: fraction of batch in high/low groups (0.25)
    temperature: 0.10
    """
    B = feats.size(0)
    k = max(2, int(B * p))
    if B < 4:
        return torch.tensor(0.0, device=feats.device, requires_grad=True)

    idx = torch.argsort(preds)
    low_feats = F.normalize(feats[idx[:k]], dim=-1)
    high_feats = F.normalize(feats[idx[-k:]], dim=-1)
    diag_mask = torch.eye(k, device=feats.device, dtype=torch.bool)

    # High group contrastive loss
    S_hh = (high_feats @ high_feats.T) / temperature
    S_hl = (high_feats @ low_feats.T) / temperature
    exp_hh = torch.exp(S_hh).masked_fill(diag_mask, 0.0)
    exp_hl = torch.exp(S_hl)
    pos_h = exp_hh.sum(dim=-1)
    denom_h = pos_h + exp_hl.sum(dim=-1) + 1e-8
    loss_h = -torch.log((pos_h / denom_h).clamp(min=1e-8)).mean()

    # Low group contrastive loss
    S_ll = (low_feats @ low_feats.T) / temperature
    S_lh = (low_feats @ high_feats.T) / temperature
    exp_ll = torch.exp(S_ll).masked_fill(diag_mask, 0.0)
    exp_lh = torch.exp(S_lh)
    pos_l = exp_ll.sum(dim=-1)
    denom_l = pos_l + exp_lh.sum(dim=-1) + 1e-8
    loss_l = -torch.log((pos_l / denom_l).clamp(min=1e-8)).mean()

    return 0.5 * (loss_h + loss_l)


def forward_batch(model, img_emb, input_ids, mm_mask):
    """V100 FP16 autocast forward pass returning both output 768 embedding and y_mm."""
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
    mm_mean = mm_q.mean(dim=1)  # [B, 768] Output embedding
    h_mean_ln = model.mean_ln(mm_mean)
    pred_mm = model.regressor_mm(h_mean_ln).squeeze(-1)  # [B] y_mm
    return mm_mean, pred_mm


def slice_batches_to_500(tok_batches, target_n=500):
    """Slices pretokenized batches to exactly target_n samples."""
    sliced = []
    collected = 0
    all_idxs = []
    for b in tok_batches:
        b_len = len(b["idxs"])
        if collected + b_len <= target_n:
            sliced.append(b)
            collected += b_len
            all_idxs.append(b["idxs"])
        else:
            rem = target_n - collected
            if rem > 0:
                sliced.append({
                    "idxs": b["idxs"][:rem],
                    "img_emb": b["img_emb"][:rem],
                    "input_ids": b["input_ids"][:rem],
                    "mm_mask": b["mm_mask"][:rem],
                })
                collected += rem
                all_idxs.append(b["idxs"][:rem])
            break
    all_idxs = torch.cat(all_idxs, dim=0).numpy()
    return sliced, all_idxs


def run_gc_tta_on_split(model, tok_batches, idxs_sub, gt_sub, ds_name, device):
    N = len(idxs_sub)
    q_snap = model.model.query_tokens.detach().clone()
    model.model.query_tokens.requires_grad_(True)
    for p in model.regressor_mm.parameters():
        p.requires_grad_(False)

    preds_by_step = {s: torch.zeros(N, dtype=torch.float32) for s in EVAL_STEPS}
    local_offset = 0

    t_start = time.time()
    for b_idx, b in enumerate(tok_batches):
        B = len(b["idxs"])
        img_emb = b["img_emb"].to(device, dtype=torch.float32, non_blocking=True)
        input_ids = b["input_ids"].to(device, non_blocking=True)
        mm_mask = b["mm_mask"].to(device, non_blocking=True)

        set_seed(SEED * 1000 + b_idx)
        optimizer = torch.optim.AdamW([model.model.query_tokens], lr=LR)

        loc_slice = slice(local_offset, local_offset + B)

        # Step 0 prediction
        with torch.no_grad():
            _, pred0 = forward_batch(model, img_emb, input_ids, mm_mask)
            preds_by_step[0][loc_slice] = pred0.detach().cpu()

        # TTA Steps 1 .. MAX_STEP
        for s in range(1, MAX_STEP + 1):
            optimizer.zero_grad()
            feats, pred_mm = forward_batch(model, img_emb, input_ids, mm_mask)

            # Compute GC loss using y_mm
            loss = compute_gc_loss_vec(feats, pred_mm.detach(), p=0.25, temperature=0.10)
            loss.backward()
            optimizer.step()

            if s in preds_by_step:
                with torch.no_grad():
                    _, pred_s = forward_batch(model, img_emb, input_ids, mm_mask)
                    preds_by_step[s][loc_slice] = pred_s.detach().cpu()

        # Episodic reset back to Q0
        model.model.query_tokens.data.copy_(q_snap)
        local_offset += B

    dt = time.time() - t_start

    srcc_by_step = {}
    plcc_by_step = {}
    for s in EVAL_STEPS:
        p_np = preds_by_step[s].numpy()
        s_srcc, s_plcc = compute_srcc_plcc(p_np, gt_sub)
        srcc_by_step[s] = s_srcc
        plcc_by_step[s] = s_plcc

    return srcc_by_step, plcc_by_step, dt


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Fast-GC] Initializing on {device}...", flush=True)

    model, meta_net, splits = load_locked_models_and_splits(
        device, include_val800=False, include_qeval500=True
    )
    print(f"[Fast-GC] Loaded locked Q-Former.", flush=True)

    summary_rows = []
    traj_rows = []

    # Target 500-sample splits
    ood_splits = [
        ("AGIQA-20K (500)", "AGIQA-20K (1320)"),
        ("AGHI-QA (500)", "AGHI-QA (800)"),
        ("Q-Eval (500)", "Q-Eval (800)"),
    ]

    print("\n" + "="*80)
    print("FAST ABLATION: GROUP CONTRASTIVE (GC) LOSS ON OUTPUT 768 EMBEDDING USING y_MM")
    print("Parameters: query_tokens ONLY (24,576) | lr=1e-3 | Steps=25 | Episodic Reset")
    print("="*80 + "\n")

    for short_name, full_ds in ood_splits:
        sp_info = splits[full_ds]
        tok_batches_full = sp_info["tok_batches"]
        gt_full = sp_info["gt_np"]

        sliced_batches, idxs_sub = slice_batches_to_500(tok_batches_full, target_n=TARGET_N)
        gt_sub = gt_full[idxs_sub]

        print(f"--> Running {short_name} (N={len(idxs_sub)})...", flush=True)
        srcc_by_step, plcc_by_step, dt = run_gc_tta_on_split(
            model=model,
            tok_batches=sliced_batches,
            idxs_sub=idxs_sub,
            gt_sub=gt_sub,
            ds_name=short_name,
            device=device,
        )

        zs_srcc = srcc_by_step[0]
        zs_plcc = plcc_by_step[0]
        final_srcc = srcc_by_step[MAX_STEP]
        final_plcc = plcc_by_step[MAX_STEP]
        delta_srcc = final_srcc - zs_srcc
        delta_plcc = final_plcc - zs_plcc
        sign = "+" if delta_srcc >= 0 else ""

        print(f"    [RESULT] ZS={zs_srcc:.4f} -> Step25={final_srcc:.4f} ({sign}{delta_srcc:.4f}) | PLCC {zs_plcc:.4f} -> {final_plcc:.4f} | {dt:.1f}s")
        print(f"    Trajectory: s0={srcc_by_step[0]:.4f} | s1={srcc_by_step[1]:.4f} | s5={srcc_by_step[5]:.4f} | s10={srcc_by_step[10]:.4f} | s15={srcc_by_step[15]:.4f} | s20={srcc_by_step[20]:.4f} | s25={srcc_by_step[25]:.4f}\n")

        summary_rows.append({
            "dataset": short_name,
            "N": len(idxs_sub),
            "lr": LR,
            "steps": MAX_STEP,
            "zs_srcc": zs_srcc,
            "zs_plcc": zs_plcc,
            "s1_srcc": srcc_by_step[1],
            "s5_srcc": srcc_by_step[5],
            "s10_srcc": srcc_by_step[10],
            "s15_srcc": srcc_by_step[15],
            "s20_srcc": srcc_by_step[20],
            "final_srcc": final_srcc,
            "final_plcc": final_plcc,
            "delta_srcc": delta_srcc,
            "delta_plcc": delta_plcc,
            "runtime_s": dt,
        })

        for s in EVAL_STEPS:
            traj_rows.append({
                "dataset": short_name,
                "step": s,
                "srcc": srcc_by_step[s],
                "plcc": plcc_by_step[s],
            })

    pd.DataFrame(summary_rows).to_csv(SUMMARY_CSV, index=False)
    pd.DataFrame(traj_rows).to_csv(TRAJ_CSV, index=False)
    print(f"[DONE] Fast GC TTA finished in {time.time() - t0:.1f}s. Saved to:\n  {SUMMARY_CSV}\n  {TRAJ_CSV}")


if __name__ == "__main__":
    main()
