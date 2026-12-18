#!/usr/bin/env python3
"""
10K Q-Former Text-Path Ablation: Direct 4-Aspect Concatenation vs. Prefixed 4-Aspect Concatenation
==================================================================================================
Trains on N = 10,000 `EvalMI-Train` examples (`seed = 42`, `Qwen3-VL-8B` Non-CoT 4-aspect descriptions)
and evaluates `y_text` (`regressor_text`) and `y_MM` (`regressor_mm`) on N = 800 examples of:
  1. `AGHI-QA (800)`
  2. `AGIQA-20K (800)`
  3. `Q-Eval (800)`
  4. `EvalMI-HeldOut (800)`

Compares 3 text formatting variants (`max_length = 256` so all 4 aspects fit completely):
  - `1_Direct_Concat`        : "{tech} {aes} {nat} {def}"
  - `2A_Prefixed_DescType`   : "Technical Description: {tech} Aesthetics Description: {aes} Naturalness Description: {nat} Generated Defects Description: {def}"
  - `2B_Prefixed_AspectName` : "Technical Quality: {tech} Aesthetics: {aes} Naturalness: {nat} Generated Defects: {def}"

Runs TWO controlled experiments on the 10K dataset (5 Epochs each):
  - Experiment A (Pure Text-Path Q-Former Training): Trains `Qformer.bert` + `text_proj` + `regressor_text`
    directly on the 10K descriptions (`MSE + 0.25 * PairwiseRank`) to isolate pure `y_text` accuracy.
  - Experiment B (Full Joint Dual-Branch Q-Former Training): Trains Multimodal (`image + prompt`) +
    Text Path (`4-aspect desc`) + Layer-10 `SAE-50` heads jointly on the 10K set, evaluating both
    `y_text` and `y_MM` at every epoch 1..5 across all 800-sample datasets.
"""

import os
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

sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/scratch")
import run_nocot_full32k_10epochs_qeval_and_ablations as base

N_TRAIN_10K = 10000
N_VAL_800 = 800
EPOCHS_EXP = 5
BATCH_SIZE_10K = 64
LR_10K = 1e-4
MAX_DESC_LEN = 256


def format_4aspect_df(df, mode):
    t = df["Technical Quality"].fillna("").astype(str).str.strip()
    a = df["Aesthetics"].fillna("").astype(str).str.strip()
    n = df["Naturalness"].fillna("").astype(str).str.strip()
    d = df["Generated Defects"].fillna("").astype(str).str.strip()

    if mode == "1_Direct_Concat":
        return (t + " " + a + " " + n + " " + d).str.strip().tolist()
    elif mode == "2A_Prefixed_DescType":
        return (
            "Technical Description: " + t + " "
            + "Aesthetics Description: " + a + " "
            + "Naturalness Description: " + n + " "
            + "Generated Defects Description: " + d
        ).str.strip().tolist()
    elif mode == "2B_Prefixed_AspectName":
        return (
            "Technical Quality: " + t + " "
            + "Aesthetics: " + a + " "
            + "Naturalness: " + n + " "
            + "Generated Defects: " + d
        ).str.strip().tolist()
    else:
        raise ValueError(f"Unknown mode: {mode}")


def load_evalmi_nocot_4cols_df(csv_path):
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()
    df["image_name"] = df["image_name"].astype(str).str.strip()
    df = df.drop_duplicates(subset=["image_name"]).reset_index(drop=True)
    for col in base.ASPECT_COLS:
        df[col] = df[col].fillna("").astype(str)
    return df


def pretokenize_texts_fixed(tokenizer, texts, max_len=MAX_DESC_LEN, chunk_size=4096):
    N = len(texts)
    ids_out = torch.empty((N, max_len), dtype=torch.int32)
    mask_out = torch.empty((N, max_len), dtype=torch.uint8)
    for s0 in range(0, N, chunk_size):
        s1 = min(s0 + chunk_size, N)
        tok = tokenizer(
            texts[s0:s1], return_tensors="pt", padding="max_length", truncation=True, max_length=max_len
        )
        ids_out[s0:s1] = tok.input_ids.to(torch.int32)
        mask_out[s0:s1] = tok.attention_mask.to(torch.uint8)
    return ids_out, mask_out


@torch.no_grad()
def eval_ytext_and_ymm_on_800(model, d_sp, desc_ids_800, desc_mask_800, p_ids_800, p_mask_800, device, eval_mm=True):
    model.eval()
    N = len(d_sp["gt"])
    gt_np = d_sp["gt"].numpy()

    preds_txt = torch.zeros(N, dtype=torch.float32)
    for i0 in range(0, N, 128):
        i1 = min(i0 + 128, N)
        dm = desc_mask_800[i0:i1]
        max_d = max(int(dm.sum(dim=1).max().item()), 4)
        d_ids_b = desc_ids_800[i0:i1, :max_d].to(device, dtype=torch.long, non_blocking=True)
        d_msk_b = dm[:, :max_d].to(device, dtype=torch.long, non_blocking=True)

        t_out = model.model.Qformer.bert(d_ids_b, attention_mask=d_msk_b, return_dict=True)
        t_cls = t_out.last_hidden_state[:, 0, :].float()
        t_proj = model.model.text_proj(t_cls).float()
        pt = model.regressor_text(t_proj).squeeze(-1)
        preds_txt[i0:i1] = pt.cpu()

    txt_s, txt_p = base.compute_srcc_plcc(preds_txt.numpy(), gt_np)

    mm_s, mm_p = 0.0, 0.0
    ens_s, ens_p = 0.0, 0.0
    if eval_mm:
        preds_mm = torch.zeros(N, dtype=torch.float32)
        img_ordered = d_sp["_img_emb_ordered"]
        for i0 in range(0, N, 64):
            i1 = min(i0 + 64, N)
            B = i1 - i0
            img_emb = img_ordered[i0:i1].to(device, dtype=torch.float32, non_blocking=True)
            pm = p_mask_800[i0:i1]
            max_p = max(int(pm.sum(dim=1).max().item()), 4)
            p_ids_b = p_ids_800[i0:i1, :max_p].to(device, dtype=torch.long, non_blocking=True)
            p_msk_b = pm[:, :max_p].to(device, dtype=torch.long, non_blocking=True)
            q_atts = torch.ones((B, 32), dtype=torch.long, device=device)
            mm_mask = torch.cat([q_atts, p_msk_b], dim=1)

            out = model.forward_cached_batch(
                img_emb, p_ids_b, mm_mask, need_l10=False, need_itc=False
            )
            preds_mm[i0:i1] = out["pred_mm"].float().cpu()

        mm_s, mm_p = base.compute_srcc_plcc(preds_mm.numpy(), gt_np)
        ens_50_50 = 0.75 * preds_mm.numpy() + 0.25 * preds_txt.numpy()
        ens_s, ens_p = base.compute_srcc_plcc(ens_50_50, gt_np)

    return {
        "ytext_srcc": round(txt_s, 4),
        "ytext_plcc": round(txt_p, 4),
        "ymm_srcc": round(mm_s, 4),
        "ymm_plcc": round(mm_p, 4),
        "blend25_srcc": round(ens_s, 4),
        "blend25_plcc": round(ens_p, 4),
    }


def run_exp_a_pure_text_path_10k(
    base_state,
    model,
    mode_name,
    d_ids_tr10k,
    d_mask_tr10k,
    gt_tr10k,
    eval_packs,
    device,
    epochs=EPOCHS_EXP,
):
    print("\n" + "-" * 115, flush=True)
    print(f"  [EXP A: Pure Text-Path Training on 10K] Variant = {mode_name}", flush=True)
    print("-" * 115, flush=True)

    base.set_seed(base.SEED)
    model.load_state_dict({k: v.to(device) for k, v in base_state.items()})

    for p in model.parameters():
        p.requires_grad = False
    for p in model.model.Qformer.bert.parameters():
        p.requires_grad = True
    for p in model.model.text_proj.parameters():
        p.requires_grad = True
    for p in model.regressor_text.parameters():
        p.requires_grad = True

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=LR_10K, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    mse_fn = nn.MSELoss()
    rank_fn = base.PairwiseRankingLoss(margin=0.05)
    scaler = torch.cuda.amp.GradScaler()

    N_tr = len(gt_tr10k)
    rows = []

    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        perm = torch.randperm(N_tr)
        tot_loss = 0.0
        steps = 0

        for i0 in range(0, N_tr, BATCH_SIZE_10K):
            b_idx = perm[i0 : i0 + BATCH_SIZE_10K]
            gt = gt_tr10k[b_idx].to(device, non_blocking=True)
            dm = d_mask_tr10k[b_idx]
            max_d = max(int(dm.sum(dim=1).max().item()), 4)
            d_ids_b = d_ids_tr10k[b_idx, :max_d].to(device, dtype=torch.long, non_blocking=True)
            d_msk_b = dm[:, :max_d].to(device, dtype=torch.long, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                t_out = model.model.Qformer.bert(d_ids_b, attention_mask=d_msk_b, return_dict=True)
                t_cls = t_out.last_hidden_state[:, 0, :].float()
                with torch.amp.autocast("cuda", enabled=False):
                    t_proj = model.model.text_proj(t_cls).float()
                    pred_txt = model.regressor_text(t_proj).squeeze(-1)
                    loss = mse_fn(pred_txt, gt) + 0.25 * rank_fn(pred_txt, gt)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            tot_loss += loss.item()
            steps += 1

        scheduler.step()
        ep_row = {
            "experiment": "ExpA_Pure_TextPath_10K",
            "variant": mode_name,
            "epoch": ep,
            "train_loss": round(tot_loss / steps, 5),
            "sec": round(time.time() - t0, 1),
        }
        for ds_name, pack in eval_packs.items():
            m = eval_ytext_and_ymm_on_800(
                model,
                pack["d_sp"],
                pack["d_ids"][mode_name],
                pack["d_mask"][mode_name],
                pack["p_ids"],
                pack["p_mask"],
                device,
                eval_mm=False,
            )
            ep_row[f"{ds_name}_ytext_srcc"] = m["ytext_srcc"]
            ep_row[f"{ds_name}_ytext_plcc"] = m["ytext_plcc"]

        rows.append(ep_row)
        print(
            f"  [ExpA | {mode_name:<22} | Ep {ep}/5] Loss={ep_row['train_loss']:.4f} | "
            f"EvalMI-800 y_txt={ep_row['EvalMI-Val (800)_ytext_srcc']:.4f}/{ep_row['EvalMI-Val (800)_ytext_plcc']:.4f} | "
            f"AGHI-800 y_txt={ep_row['AGHI-QA (800)_ytext_srcc']:.4f}/{ep_row['AGHI-QA (800)_ytext_plcc']:.4f} | "
            f"A20K-800 y_txt={ep_row['AGIQA-20K (800)_ytext_srcc']:.4f}/{ep_row['AGIQA-20K (800)_ytext_plcc']:.4f} | "
            f"QEval-800 y_txt={ep_row['Q-Eval (800)_ytext_srcc']:.4f}/{ep_row['Q-Eval (800)_ytext_plcc']:.4f} "
            f"[{ep_row['sec']:.1f}s]",
            flush=True,
        )

    return rows


def run_exp_b_joint_dual_branch_10k(
    base_state,
    model,
    mode_name,
    img_embs_10k_fp16,
    p_ids_tr10k,
    p_mask_tr10k,
    d_ids_tr10k,
    d_mask_tr10k,
    tgt_embs_tr10k,
    gt_tr10k,
    eval_packs,
    device,
    epochs=EPOCHS_EXP,
):
    print("\n" + "-" * 115, flush=True)
    print(f"  [EXP B: Joint Dual-Branch Q-Former Training on 10K] Variant = {mode_name}", flush=True)
    print("-" * 115, flush=True)

    base.set_seed(base.SEED)
    model.load_state_dict({k: v.to(device) for k, v in base_state.items()})

    for p in model.model.parameters():
        p.requires_grad = False
    model.model.query_tokens.requires_grad = True
    for p in model.model.Qformer.parameters():
        p.requires_grad = True
    for p in model.model.text_proj.parameters():
        p.requires_grad = True
    for p in model.regressor_mm.parameters():
        p.requires_grad = True
    for p in model.regressor_text.parameters():
        p.requires_grad = True
    for p in model.desc_heads_l10.parameters():
        p.requires_grad = True

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=LR_10K)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    mse_fn = nn.MSELoss()
    rank_fn = base.PairwiseRankingLoss(margin=0.05)
    cos_fn = nn.CosineEmbeddingLoss()
    scaler = torch.cuda.amp.GradScaler()

    N_tr = len(gt_tr10k)
    rows = []

    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        perm = torch.randperm(N_tr)
        tot_loss = 0.0
        steps = 0

        for i0 in range(0, N_tr, BATCH_SIZE_10K):
            b_idx = perm[i0 : i0 + BATCH_SIZE_10K]
            B = b_idx.size(0)
            img_emb = img_embs_10k_fp16[b_idx].to(device, dtype=torch.float32, non_blocking=True)
            gt = gt_tr10k[b_idx].to(device, non_blocking=True)
            tgt_embs = tgt_embs_tr10k[b_idx].to(device, non_blocking=True)

            pm = p_mask_tr10k[b_idx]
            max_p = max(int(pm.sum(dim=1).max().item()), 4)
            p_ids_b = p_ids_tr10k[b_idx, :max_p].to(device, dtype=torch.long, non_blocking=True)
            p_msk_b = pm[:, :max_p].to(device, dtype=torch.long, non_blocking=True)
            q_atts = torch.ones((B, 32), dtype=torch.long, device=device)
            mm_mask = torch.cat([q_atts, p_msk_b], dim=1)

            dm = d_mask_tr10k[b_idx]
            max_d = max(int(dm.sum(dim=1).max().item()), 4)
            d_ids_b = d_ids_tr10k[b_idx, :max_d].to(device, dtype=torch.long, non_blocking=True)
            d_msk_b = dm[:, :max_d].to(device, dtype=torch.long, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out = model.forward_cached_batch(
                    img_emb,
                    p_ids_b,
                    mm_mask,
                    desc_ids=d_ids_b,
                    desc_mask=d_msk_b,
                    need_l10=True,
                    need_itc=False,
                )
                with torch.amp.autocast("cuda", enabled=False):
                    loss_mse = mse_fn(out["pred_mm"].float(), gt) + mse_fn(out["pred_text"].float(), gt)
                    loss_rank = 0.25 * rank_fn(out["pred_mm"].float(), gt) + 0.25 * rank_fn(out["pred_text"].float(), gt)
                    pred_flat = out["pred_embs_l10"].float().reshape(-1, base.EVA_CLIP_DIM)
                    tgt_flat = tgt_embs.float().reshape(-1, base.EVA_CLIP_DIM)
                    ones = torch.ones(pred_flat.size(0), device=device)
                    loss_aux = cos_fn(pred_flat, tgt_flat, ones)
                    loss = loss_mse + loss_rank + base.LAMBDA_AUX * loss_aux

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            tot_loss += loss.item()
            steps += 1

        scheduler.step()
        ep_row = {
            "experiment": "ExpB_Joint_DualBranch_10K",
            "variant": mode_name,
            "epoch": ep,
            "train_loss": round(tot_loss / steps, 5),
            "sec": round(time.time() - t0, 1),
        }
        for ds_name, pack in eval_packs.items():
            m = eval_ytext_and_ymm_on_800(
                model,
                pack["d_sp"],
                pack["d_ids"][mode_name],
                pack["d_mask"][mode_name],
                pack["p_ids"],
                pack["p_mask"],
                device,
                eval_mm=True,
            )
            ep_row[f"{ds_name}_ytext_srcc"] = m["ytext_srcc"]
            ep_row[f"{ds_name}_ytext_plcc"] = m["ytext_plcc"]
            ep_row[f"{ds_name}_ymm_srcc"] = m["ymm_srcc"]
            ep_row[f"{ds_name}_ymm_plcc"] = m["ymm_plcc"]
            ep_row[f"{ds_name}_blend25_srcc"] = m["blend25_srcc"]

        rows.append(ep_row)
        print(
            f"  [ExpB | {mode_name:<22} | Ep {ep}/5] "
            f"AGHI y_txt={ep_row['AGHI-QA (800)_ytext_srcc']:.4f} (y_mm={ep_row['AGHI-QA (800)_ymm_srcc']:.4f}, b25={ep_row['AGHI-QA (800)_blend25_srcc']:.4f}) | "
            f"A20K y_txt={ep_row['AGIQA-20K (800)_ytext_srcc']:.4f} (y_mm={ep_row['AGIQA-20K (800)_ymm_srcc']:.4f}, b25={ep_row['AGIQA-20K (800)_blend25_srcc']:.4f}) | "
            f"QEval y_txt={ep_row['Q-Eval (800)_ytext_srcc']:.4f} (y_mm={ep_row['Q-Eval (800)_ymm_srcc']:.4f}, b25={ep_row['Q-Eval (800)_blend25_srcc']:.4f}) | "
            f"EvalMI y_txt={ep_row['EvalMI-Val (800)_ytext_srcc']:.4f} (y_mm={ep_row['EvalMI-Val (800)_ymm_srcc']:.4f}) "
            f"[{ep_row['sec']:.1f}s]",
            flush=True,
        )

    return rows


def main():
    t_start = time.time()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("=" * 120, flush=True)
    print(f"10K Q-FORMER TEXT-PATH ABLATION: DIRECT 4-ASPECT vs. PREFIXED 4-ASPECT | {device}", flush=True)
    print("=" * 120, flush=True)

    nocot_evalmi_emb = torch.load(base.NOCOT_EVALMI_EMB_PT, map_location="cpu", weights_only=False)
    nocot_cross_emb = torch.load(base.NOCOT_CROSS_EMB_PT, map_location="cpu", weights_only=False)
    df_nc_4cols = load_evalmi_nocot_4cols_df(base.NOCOT_EVALMI_CSV)

    df_train_full = pd.read_csv(f"{base.EVALMI_SPLIT_DIR}/evalmi_train_full_gen_responses_PT1.csv")
    df_train_full.columns = df_train_full.columns.str.strip()
    df_train_full = df_train_full.dropna(subset=["gt_score"]).reset_index(drop=True)
    df_train_full["image_name"] = df_train_full["image_name"].astype(str).str.strip()
    df_train_full = df_train_full[df_train_full["image_name"].isin(nocot_evalmi_emb)].reset_index(drop=True)
    df_train_full["prompt"] = df_train_full["prompt"].fillna("").astype(str)

    # Merge 4 aspect columns into df_train_full
    df_train_full = df_train_full.merge(
        df_nc_4cols[["image_name"] + list(base.ASPECT_COLS)], on="image_name", how="left"
    )
    for col in base.ASPECT_COLS:
        df_train_full[col] = df_train_full[col].fillna("").astype(str)

    base.set_seed(base.SEED)
    model = base.Layer10TappedQFormer(device=device, tap_layer=base.TAP_LAYER, keep_vit=False).to(device)
    base_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    img_embs_train32k_fp16 = base.get_or_extract_train32k_vit_features(df_train_full, model, device)

    # Deterministic 10,000 train + 800 held-out EvalMI validation split
    perm_all = np.random.RandomState(base.SEED).permutation(len(df_train_full))
    idx_10k = perm_all[:N_TRAIN_10K]
    idx_val800 = perm_all[N_TRAIN_10K : N_TRAIN_10K + N_VAL_800]

    df_10k = df_train_full.iloc[idx_10k].reset_index(drop=True)
    df_val800 = df_train_full.iloc[idx_val800].reset_index(drop=True)

    idx_10k_t = torch.from_numpy(idx_10k).long()
    idx_val800_t = torch.from_numpy(idx_val800).long()

    img_embs_10k_fp16 = img_embs_train32k_fp16[idx_10k_t].clone()
    img_embs_val800_fp32 = img_embs_train32k_fp16[idx_val800_t].float().clone()
    del img_embs_train32k_fp16
    gc.collect()

    gt_tr10k = torch.tensor(df_10k["gt_score"].astype(float).values, dtype=torch.float32)
    tgt_embs_tr10k = torch.stack([nocot_evalmi_emb[nm].float() for nm in df_10k["image_name"].tolist()], dim=0)
    p_ids_tr10k, p_mask_tr10k = pretokenize_texts_fixed(
        model.model.tokenizer, df_10k["prompt"].tolist(), max_len=96
    )

    modes = [
        "1_Direct_Concat",
        "2A_Prefixed_DescType",
        "2B_Prefixed_AspectName",
    ]

    d_ids_10k_map = {}
    d_mask_10k_map = {}
    for m in modes:
        txts_m = format_4aspect_df(df_10k, m)
        d_ids_10k_map[m], d_mask_10k_map[m] = pretokenize_texts_fixed(
            model.model.tokenizer, txts_m, max_len=MAX_DESC_LEN
        )
    print(f"[Tokenized] Prepared 10,000 training examples across {len(modes)} text formatting variants.", flush=True)

    # Prepare 800-example evaluation datasets
    cross_vit_cache = torch.load(base.CROSS_VIT_CACHE_PT, map_location="cpu", weights_only=False)
    aghi_800 = base.build_cross_800_nocot_data_dict(base.AGHI_NOCOT_CSV, cross_vit_cache, nocot_cross_emb)
    a20k_800 = base.build_cross_800_nocot_data_dict(base.A20K_NOCOT_CSV, cross_vit_cache, nocot_cross_emb)
    qeval_800 = base.build_cross_800_nocot_data_dict(base.QEVAL_NOCOT_CSV, cross_vit_cache, nocot_cross_emb)
    del cross_vit_cache
    gc.collect()

    evalmi_val800_dict = {
        "df": df_val800,
        "gt": torch.tensor(df_val800["gt_score"].astype(float).values, dtype=torch.float32),
        "_img_emb_ordered": img_embs_val800_fp32,
    }

    eval_datasets = [
        ("EvalMI-Val (800)", evalmi_val800_dict),
        ("AGHI-QA (800)", aghi_800),
        ("AGIQA-20K (800)", a20k_800),
        ("Q-Eval (800)", qeval_800),
    ]

    eval_packs = {}
    for ds_name, d_sp in eval_datasets:
        df_ds = d_sp["df"]
        p_ids_ds, p_mask_ds = pretokenize_texts_fixed(
            model.model.tokenizer, df_ds["prompt"].fillna("").astype(str).tolist(), max_len=96
        )
        d_ids_ds_map, d_mask_ds_map = {}, {}
        for m in modes:
            txts_ds = format_4aspect_df(df_ds, m)
            d_ids_ds_map[m], d_mask_ds_map[m] = pretokenize_texts_fixed(
                model.model.tokenizer, txts_ds, max_len=MAX_DESC_LEN
            )
        eval_packs[ds_name] = {
            "d_sp": d_sp,
            "p_ids": p_ids_ds,
            "p_mask": p_mask_ds,
            "d_ids": d_ids_ds_map,
            "d_mask": d_mask_ds_map,
        }

    all_rows = []

    # Run Experiment A: Pure Text-Path Training on 10K
    for m in modes:
        rows_a = run_exp_a_pure_text_path_10k(
            base_state,
            model,
            m,
            d_ids_10k_map[m],
            d_mask_10k_map[m],
            gt_tr10k,
            eval_packs,
            device,
            epochs=EPOCHS_EXP,
        )
        all_rows.extend(rows_a)

    # Run Experiment B: Joint Dual-Branch Q-Former Training on 10K
    for m in modes:
        rows_b = run_exp_b_joint_dual_branch_10k(
            base_state,
            model,
            m,
            img_embs_10k_fp16,
            p_ids_tr10k,
            p_mask_tr10k,
            d_ids_10k_map[m],
            d_mask_10k_map[m],
            tgt_embs_tr10k,
            gt_tr10k,
            eval_packs,
            device,
            epochs=EPOCHS_EXP,
        )
        all_rows.extend(rows_b)

    df_out = pd.DataFrame(all_rows)
    out_csv = os.path.join(base.ABL_OUT_DIR, "ablation_10k_qformer_text_path_direct_vs_prefixed.csv")
    df_out.to_csv(out_csv, index=False)

    print("\n" + "=" * 120, flush=True)
    print("  FINAL SUMMARY TABLE: BEST y_text SRCC / PLCC ACROSS 800-SAMPLE DATASETS (10K TRAINING)", flush=True)
    print("=" * 120, flush=True)
    print(df_out.to_string(index=False), flush=True)
    print(f"\n✓ Saved CSV -> {out_csv} in {(time.time()-t_start)/60.0:.2f} min!", flush=True)


if __name__ == "__main__":
    main()
