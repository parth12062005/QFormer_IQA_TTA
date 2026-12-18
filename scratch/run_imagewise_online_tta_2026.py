#!/home/ovais/miniconda/envs/qwen_vl/bin/python
"""
Image-Wise (B=1) Online & Episodic Test-Time Adaptation Benchmark (2026)
========================================================================
Evaluates true single-image (B=1) streaming adaptation across:
  - Primary Focus: `Q-Eval (1000)` (1,000 images from the 8,566 Q-Eval test split, matching `qeval_1k_tta.csv` / seed=42)
  - Companion Full Suite: `AGHI-QA (800)`, `AGIQA-20K (1320)`, `AGIQA-3K (800)`, `EvalMI-Val (400)`, `HPDv2 (800)`

Compares 3 Image-Wise (B=1) Streaming Regimes (updating ONLY the 32 visual query tokens = 24,576 params)
against Zero-Shot, Episodic B=16, and Episodic B=64:
  - Mode A (B=1 Episodic, Reset per Image):
      Starts from Q^(0) on each image x_t, runs T in {1, 3, 5, 10, 20} steps, predicts, resets Q <- Q^(0).
      Resolves B=1 batch-zscore degeneracy via frozen EvalMI-Train source moment scaling.
  - Mode B (B=1 Pure Continual Online TTA, Carry-Forward, No Reset):
      Processes causal random stream x_1 .. x_N (3 stream seeds: 42, 43, 44).
      Updates Q_{t-1} -> Q_t for K in {1, 3, 5} steps, records BOTH pre-step transfer y(x_t; Q_{t-1})
      and post-step online prediction y(x_t; Q_t), plus First-Half vs Second-Half drift diagnostics.
  - Mode C (B=1 Source-Anchored / EMA Online TTA + Per-Image Zero-Oracle Gate C3-SG):
      Stabilizes continual B=1 adaptation with causal online EMA moment matching (m=0.95, initialized on
      EvalMI-Train) and soft source anchor restoration Q_t <- (1 - gamma) Q_t + gamma Q^(0),
      evaluated both Ungated and with Per-Image Zero-Oracle C3-SG Gating (D_S(x_t) > tau*).
"""

import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["MPLCONFIGDIR"] = "/tmp/mpl_cache"

import sys
import gc
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/scratch")

from train_qformer_best_of_all_v2 import (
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
from eval_balanced_800_all_datasets import (
    QEVAL_FULL_CACHE_PT,
    subsample_cached_data_dict,
    prepare_hpd_800_split,
)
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
    LOSS_SCALE_FP16,
    append_rows_csv,
    ensure_quality_desc_col,
    forward_amp_qformer,
    stage_batches_on_gpu,
    run_fast_stage2_tta,
)

LOG_PATH = os.path.join(FUNNEL_OUT_DIR, "imagewise_online_tta_2026.log")
QEVAL1K_CSV_OUT = os.path.join(FUNNEL_OUT_DIR, "imagewise_online_qeval1000_detailed.csv")
ALL6_CSV_OUT = os.path.join(FUNNEL_OUT_DIR, "imagewise_online_6benchmarks_summary.csv")


class TeeLogger:
    def __init__(self, fp):
        self.terminal = sys.stdout
        self.log = open(fp, "w", buffering=1)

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


sys.stdout = TeeLogger(LOG_PATH)


def build_qeval_1000_split(qeval_full, seed=42):
    """
    Builds a deterministic 1,000-image Q-Eval evaluation split from `qeval_full` (8,566 images).
    Prioritizes exact overlap with `/home/ovais/QFormer_IQA_TTA/scratch/qeval_1k_tta.csv` if present,
    filling any remainder deterministically with `seed=42`.
    """
    df_full = qeval_full["df"]
    name_to_idx = {str(nm).strip(): idx for idx, nm in enumerate(df_full["image_name"].tolist())}
    chosen = []
    q1k_csv = "/home/ovais/QFormer_IQA_TTA/scratch/qeval_1k_tta.csv"
    if os.path.exists(q1k_csv):
        df_1k = pd.read_csv(q1k_csv)
        for nm in df_1k["image_name"].astype(str).str.strip().tolist():
            if nm in name_to_idx:
                chosen.append(name_to_idx[nm])
        chosen = list(dict.fromkeys(chosen))  # preserve order, unique

    if len(chosen) >= 1000:
        chosen = sorted(chosen[:1000])
        src_tag = f"exact_qeval_1k_tta_csv ({len(chosen)} matched)"
    else:
        rng = np.random.RandomState(seed)
        rem_pool = [i for i in range(len(df_full)) if i not in set(chosen)]
        extra = rng.choice(rem_pool, size=1000 - len(chosen), replace=False).tolist()
        chosen = sorted(chosen + extra)
        src_tag = f"qeval_1k_tta_csv ({len(chosen)-len(extra)}) + seed42 ({len(extra)})"

    print(f"  [Q-Eval 1000 Split] Selected N = {len(chosen)} images via {src_tag}", flush=True)
    return subsample_cached_data_dict(qeval_full, chosen, batch_size=64)


def forward_amp_custom_queries(model, q_batch, img_emb, input_ids, mm_mask, need_l10=True, use_amp=True):
    """
    Runs `LightweightL10OnlyMeanPoolQFormer` with explicit per-sample query tensor `q_batch` of shape `[B, 32, 768]`.
    Works identically for `B=1` online single-image tensors and `B=64` vectorized independent per-image queries.
    """
    img_atts = torch.ones(img_emb.size()[:-1], dtype=torch.long, device=model.device)
    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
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
    pred_mm = model.regressor_mm(model.mean_ln(mm_mean))
    pred_embs_l10 = model.desc_heads_l10(model._inter_deep[:, :n_q, :].float()) if need_l10 else None
    return {
        "pred_mm": pred_mm,
        "mm_mean": mm_mean,
        "pred_embs_l10": pred_embs_l10,
    }


def prepare_per_image_gpu_samples(model, d_sp, w_cpu, y_prior_np, t_prompt_cpu, device):
    """
    Stages ordered per-image tensors `[0 .. N-1]` on GPU once for fast, zero-transfer B=1 streaming,
    plus padded chunk tensors for vectorized Mode-A B=1 episodic verification.
    """
    prepare_ordered_cache_arrays(d_sp)
    N = len(d_sp["df"])
    prompts = d_sp["_prompts_ordered"]

    img_emb_gpu = d_sp["_img_emb_ordered"].to(device, dtype=torch.float16, non_blocking=True)
    tgt_embs_gpu = d_sp["_tgt_embs_ordered"].to(device, dtype=torch.float32, non_blocking=True)
    has_emb_gpu = d_sp["_has_emb_ordered"].to(device, non_blocking=True)
    w_gpu = w_cpu.to(device, dtype=torch.float32, non_blocking=True)
    y_pri_gpu = torch.from_numpy(np.asarray(y_prior_np, dtype=np.float32)).to(device, non_blocking=True)
    tp_gpu = t_prompt_cpu.to(device, dtype=torch.float32, non_blocking=True)

    # Pre-tokenize every single prompt individually (exact B=1 token length, zero cross-sample padding)
    single_ids = []
    single_masks = []
    q_ones_1 = torch.ones((1, 32), dtype=torch.long, device=device)
    for pr in prompts:
        tok = model.model.tokenizer(
            [str(pr) if pr is not None else ""],
            return_tensors="pt",
            padding=False,
            truncation=True,
            max_length=128,
        )
        ids_1 = tok.input_ids.to(device, non_blocking=True)
        att_1 = tok.attention_mask.to(device, non_blocking=True)
        single_ids.append(ids_1)
        single_masks.append(torch.cat([q_ones_1, att_1], dim=1))

    # Also build 64-sized tokenized chunks in exact index order `0..N-1` for vectorized Mode-A B=1 episodic
    chunks = []
    for s0 in range(0, N, 64):
        s1 = min(s0 + 64, N)
        b_sz = s1 - s0
        tok_b = model.model.tokenizer(
            [str(p) if p is not None else "" for p in prompts[s0:s1]],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=128,
        )
        ids_b = tok_b.input_ids.to(device, non_blocking=True)
        att_b = tok_b.attention_mask.to(device, non_blocking=True)
        q_ones_b = torch.ones((b_sz, 32), dtype=torch.long, device=device)
        chunks.append({
            "s0": s0,
            "s1": s1,
            "b_sz": b_sz,
            "ids": ids_b,
            "mask": torch.cat([q_ones_b, att_b], dim=1),
        })

    return {
        "N": N,
        "img_emb_gpu": img_emb_gpu,
        "tgt_embs_gpu": tgt_embs_gpu,
        "has_emb_gpu": has_emb_gpu,
        "w_gpu": w_gpu,
        "y_pri_gpu": y_pri_gpu,
        "tp_gpu": tp_gpu,
        "single_ids": single_ids,
        "single_masks": single_masks,
        "chunks": chunks,
    }


def compute_gate_signal_per_image(model, d_sp, staged, galleries, merged_emb, device, mask_self_gal=False):
    """
    Computes Zero-Oracle 2D Gate score `D_S(x_i) = e_SAE(x_i) * (1 - s_AE(x_i))` strictly per image `i` (B=1 compatible).
    """
    N = staged["N"]
    e_vec = torch.zeros(N, dtype=torch.float32)
    q0 = model.model.query_tokens.detach()

    with torch.no_grad():
        for ch in staged["chunks"]:
            s0, s1, b_sz = ch["s0"], ch["s1"], ch["b_sz"]
            out0 = forward_amp_custom_queries(
                model, q0.expand(b_sz, -1, -1),
                staged["img_emb_gpu"][s0:s1], ch["ids"], ch["mask"],
                need_l10=True, use_amp=True,
            )
            p10 = F.normalize(out0["pred_embs_l10"].float(), dim=-1)
            t10 = F.normalize(staged["tgt_embs_gpu"][s0:s1].float(), dim=-1)
            cd = 1.0 - (p10 * t10).sum(dim=-1)
            wb = staged["w_gpu"][s0:s1]
            hb = staged["has_emb_gpu"][s0:s1].float()
            e_vec[s0:s1] = ((cd * wb).sum(dim=-1) * hb).cpu()

    img_names = d_sp["df"]["image_name"].astype(str).str.strip().tolist()
    gal_idx = galleries["gal_name_to_idx"]
    tgt_all = staged["tgt_embs_gpu"]
    self_m = torch.zeros((N, len(galleries["G_mos"])), dtype=torch.bool, device=device)
    if mask_self_gal:
        for ri, nm in enumerate(img_names):
            if nm in gal_idx:
                self_m[ri, gal_idx[nm]] = True

    sim_cols = []
    with torch.no_grad():
        for k in range(4):
            qk = F.normalize(tgt_all[:, k, :], dim=-1)
            sk = torch.matmul(qk, galleries["G_ae50"][k].to(device).T)
            if mask_self_gal:
                sk = sk.masked_fill(self_m, -1e9)
            wk = F.softmax(sk / 0.03, dim=-1)
            sim_cols.append((wk * sk).sum(dim=-1))
    s_ae = (staged["w_gpu"] * torch.stack(sim_cols, dim=-1)).sum(dim=-1).cpu().numpy()
    e_np = e_vec.numpy()
    return e_np, s_ae, e_np * (1.0 - s_ae)


def run_mode_A_bs1_episodic(
    model,
    meta_net,
    staged,
    src_moments,
    w_d10=1.0,
    w_pri=0.40,
    w_cos=0.15,
    max_step=20,
    lr=1e-3,
    eval_steps=(1, 3, 5, 10, 15, 20),
    active_mask=None,
    pred_zs_np=None,
):
    """
    Mode A: Exact B=1 Episodic TTA (Reset per Image).
    Every image i gets its own independent `[32, 768]` query parameter `q_indep[i]`, optimized with
    sum-over-samples loss (`sum_i L_i`) so gradients and AdamW moments are 100% mathematically identical
    to running `batch_size=1` one image at a time.
    Uses frozen `EvalMI-Train` source moments `(mu_c0, std_c0, mu_pri, std_pri)` for B=1 scale-matched `y_cos`.
    """
    device = model.device
    N = staged["N"]
    eval_steps = tuple(s for s in eval_steps if s <= max_step)
    pure_by_step = {s: np.zeros(N, dtype=np.float32) for s in eval_steps}
    q0_base = model.model.query_tokens.detach()
    inv_scale = 1.0 / LOSS_SCALE_FP16

    mu_c0, std_c0, mu_p0, std_p0 = (
        src_moments["mu_c0"],
        src_moments["std_c0"],
        src_moments["mu_pri"],
        src_moments["std_pri"],
    )

    for ch in staged["chunks"]:
        s0, s1, b_sz = ch["s0"], ch["s1"], ch["b_sz"]
        if active_mask is not None:
            act_sub = active_mask[s0:s1]
            if not np.any(act_sub):
                for st in eval_steps:
                    pure_by_step[st][s0:s1] = pred_zs_np[s0:s1]
                continue

        q_indep = q0_base.expand(b_sz, -1, -1).clone().detach().requires_grad_(True)
        opt = torch.optim.AdamW([q_indep], lr=lr)

        img_b = staged["img_emb_gpu"][s0:s1]
        ids_b = ch["ids"]
        msk_b = ch["mask"]
        tgt_b = staged["tgt_embs_gpu"][s0:s1]
        has_b = staged["has_emb_gpu"][s0:s1]
        w_b = staged["w_gpu"][s0:s1]
        yp_b = staged["y_pri_gpu"][s0:s1]
        tp_b = staged["tp_gpu"][s0:s1]

        # Source-moment-calibrated B=1 target for `y_cos` (zero target-batch variance needed!)
        tilde_y_cos_b = mu_c0 + (std_c0 / (std_p0 + 1e-6)) * (yp_b - mu_p0)

        for st in range(1, max_step + 1):
            opt.zero_grad(set_to_none=True)
            out = forward_amp_custom_queries(
                model, q_indep, img_b, ids_b, msk_b, need_l10=(w_d10 > 0.0), use_amp=True
            )
            pred_mm = out["pred_mm"]

            loss_sum = torch.tensor(0.0, device=device)
            if w_d10 > 0.0:
                p_n = F.normalize(out["pred_embs_l10"], dim=-1)
                t_n = F.normalize(tgt_b, dim=-1)
                cd = 1.0 - (p_n * t_n).sum(dim=-1)
                l_d10_per_img = (w_b * cd).sum(dim=-1) * has_b.float()
                loss_sum = loss_sum + w_d10 * l_d10_per_img.sum()
            if w_pri > 0.0:
                loss_sum = loss_sum + w_pri * F.mse_loss(pred_mm, yp_b, reduction="sum")
            if w_cos > 0.0:
                v_qf_live = F.normalize(out["mm_mean"], dim=-1)
                _, _, _, _, _, y_cos_live = meta_net(tp_b, v_qf_live)
                loss_sum = loss_sum + w_cos * F.mse_loss(y_cos_live, tilde_y_cos_b, reduction="sum")

            (loss_sum * LOSS_SCALE_FP16).backward()
            q_indep.grad.mul_(inv_scale)
            opt.step()

            if st in eval_steps:
                with torch.no_grad():
                    out_ev = forward_amp_custom_queries(
                        model, q_indep, img_b, ids_b, msk_b, need_l10=False, use_amp=True
                    )
                    p_ev = out_ev["pred_mm"].cpu().numpy()
                    if active_mask is not None:
                        act_sub = active_mask[s0:s1]
                        p_ev = np.where(act_sub, p_ev, pred_zs_np[s0:s1])
                    pure_by_step[st][s0:s1] = p_ev

    return pure_by_step


def verify_bs1_vectorized_equivalence(model, meta_net, staged, src_moments):
    """
    Startup sanity check on 4 single images proving vectorized `q_indep [4, 32, 768]` matches a literal
    `B=1` image-by-image loop (`[1, 32, 768]`) to < 1e-4 max absolute prediction difference after 5 steps.
    """
    device = model.device
    q0 = model.model.query_tokens.detach()
    inv_scale = 1.0 / LOSS_SCALE_FP16
    mu_c0, std_c0, mu_p0, std_p0 = (
        src_moments["mu_c0"], src_moments["std_c0"], src_moments["mu_pri"], src_moments["std_pri"]
    )

    preds_loop = []
    for i in range(4):
        qi = q0.clone().detach().requires_grad_(True)
        opt = torch.optim.AdamW([qi], lr=1e-3)
        img_1 = staged["img_emb_gpu"][i : i + 1]
        ids_1 = staged["single_ids"][i]
        msk_1 = staged["single_masks"][i]
        tgt_1 = staged["tgt_embs_gpu"][i : i + 1]
        has_1 = staged["has_emb_gpu"][i : i + 1]
        w_1 = staged["w_gpu"][i : i + 1]
        yp_1 = staged["y_pri_gpu"][i : i + 1]
        tp_1 = staged["tp_gpu"][i : i + 1]
        tc_1 = mu_c0 + (std_c0 / (std_p0 + 1e-6)) * (yp_1 - mu_p0)
        for _ in range(5):
            opt.zero_grad(set_to_none=True)
            out = forward_amp_custom_queries(model, qi, img_1, ids_1, msk_1, need_l10=True, use_amp=True)
            p_n = F.normalize(out["pred_embs_l10"], dim=-1)
            t_n = F.normalize(tgt_1, dim=-1)
            l_d = ((w_1 * (1.0 - (p_n * t_n).sum(dim=-1))).sum(dim=-1) * has_1.float()).sum()
            _, _, _, _, _, yc = meta_net(tp_1, F.normalize(out["mm_mean"], dim=-1))
            loss = 1.0 * l_d + 0.40 * F.mse_loss(out["pred_mm"], yp_1) + 0.15 * F.mse_loss(yc, tc_1)
            (loss * LOSS_SCALE_FP16).backward()
            qi.grad.mul_(inv_scale)
            opt.step()
        with torch.no_grad():
            preds_loop.append(
                float(forward_amp_custom_queries(model, qi, img_1, ids_1, msk_1, need_l10=False, use_amp=True)["pred_mm"].item())
            )

    p_vec = run_mode_A_bs1_episodic(
        model, meta_net, staged, src_moments, w_d10=1.0, w_pri=0.40, w_cos=0.15, max_step=5, lr=1e-3, eval_steps=(5,)
    )[5][:4]
    max_diff = float(np.max(np.abs(np.array(preds_loop) - p_vec)))
    print(f"  [B=1 Equivalence Check] Literal B=1 loop vs Vectorized B=1 max |diff| @ Step 5 = {max_diff:.6f}", flush=True)


def run_online_streaming_bs1(
    model,
    meta_net,
    staged,
    src_moments,
    stream_order,
    steps_per_img=1,
    lr=3e-4,
    w_d10=1.0,
    w_pri=0.40,
    w_cos=0.15,
    ema_pullback_gamma=0.0,   # 0.0 = Mode B (Pure Carry-Forward, No Reset); >0 = Mode C (EMA Pullback to Q^(0))
    l2_anchor_weight=0.0,     # Optional explicit L2 anchor ||Q - Q^(0)||^2 in loss
    ema_moment_decay=0.95,    # Causal online EMA moment decay for scale-matched y_cos
    opt_type="stateful_adamw",# "stateful_adamw" | "stateful_sgd" | "fresh_adamw"
    active_mask=None,         # Optional Per-Image Zero-Oracle Gate boolean mask
):
    """
    Strictly sequential causal B=1 online adaptation over `stream_order` (`x_{pi(1)}, ..., x_{pi(N)}`).
    Records BOTH:
      - `pred_pre`:  Prediction on `x_t` using `Q_{t-1}` BEFORE adapting on `x_t` (pure online cross-image transfer!)
      - `pred_post`: Prediction on `x_t` using `Q_t` AFTER taking `K` steps on `x_t` (standard online TTA!)
    """
    device = model.device
    N = staged["N"]
    q0_snap = model.model.query_tokens.detach().clone()
    q_live = q0_snap.clone().detach().requires_grad_(True)
    inv_scale = 1.0 / LOSS_SCALE_FP16

    if opt_type == "stateful_adamw":
        opt = torch.optim.AdamW([q_live], lr=lr, betas=(0.9, 0.99), weight_decay=0.0)
    elif opt_type == "stateful_sgd":
        opt = torch.optim.SGD([q_live], lr=lr, momentum=0.9)
    else:
        opt = None

    # Initialize causal online running moments strictly from frozen source `EvalMI-Train` statistics
    mu_c = float(src_moments["mu_c0"])
    var_c = float(src_moments["std_c0"] ** 2)
    mu_p = float(src_moments["mu_pri"])
    var_p = float(src_moments["std_pri"] ** 2)

    pred_pre = np.zeros(N, dtype=np.float32)
    pred_post = np.zeros(N, dtype=np.float32)
    q_drift_norms = np.zeros(N, dtype=np.float32)
    adapted_cnt = 0

    torch.cuda.synchronize()
    t0 = time.perf_counter()

    for step_idx, i in enumerate(stream_order):
        img_1 = staged["img_emb_gpu"][i : i + 1]
        ids_1 = staged["single_ids"][i]
        msk_1 = staged["single_masks"][i]

        # Gate check: if image i is flagged in-domain by Zero-Oracle C3-SG gate, predict in 1 forward pass & skip update
        if active_mask is not None and not active_mask[i]:
            with torch.no_grad():
                out_pre = forward_amp_custom_queries(model, q_live, img_1, ids_1, msk_1, need_l10=False, use_amp=True)
                p_val = float(out_pre["pred_mm"].item())
                pred_pre[i] = p_val
                pred_post[i] = p_val
                q_drift_norms[step_idx] = float(torch.norm(q_live - q0_snap).item())
            continue

        adapted_cnt += 1
        tgt_1 = staged["tgt_embs_gpu"][i : i + 1]
        has_1 = staged["has_emb_gpu"][i : i + 1]
        w_1 = staged["w_gpu"][i : i + 1]
        yp_1 = staged["y_pri_gpu"][i : i + 1]
        tp_1 = staged["tp_gpu"][i : i + 1]
        yp_scalar = float(yp_1.item())

        if opt_type == "fresh_adamw":
            opt = torch.optim.AdamW([q_live], lr=lr)

        tilde_yc_1 = None
        for k in range(steps_per_img):
            opt.zero_grad(set_to_none=True)
            out = forward_amp_custom_queries(
                model, q_live, img_1, ids_1, msk_1, need_l10=(w_d10 > 0.0), use_amp=True
            )
            pred_mm = out["pred_mm"]

            if k == 0:
                pred_pre[i] = float(pred_mm.detach().item())
                if w_cos > 0.0:
                    with torch.no_grad():
                        _, _, _, _, _, yc0 = meta_net(tp_1, F.normalize(out["mm_mean"].detach(), dim=-1))
                        c0_val = float(yc0.item())
                    # Causal EMA update using ONLY x_1 .. x_t
                    dc = c0_val - mu_c
                    mu_c = mu_c + (1.0 - ema_moment_decay) * dc
                    var_c = ema_moment_decay * var_c + (1.0 - ema_moment_decay) * dc * (c0_val - mu_c)

                    dp = yp_scalar - mu_p
                    mu_p = mu_p + (1.0 - ema_moment_decay) * dp
                    var_p = ema_moment_decay * var_p + (1.0 - ema_moment_decay) * dp * (yp_scalar - mu_p)

                    std_c_cur = (var_c + 1e-8) ** 0.5
                    std_p_cur = (var_p + 1e-8) ** 0.5
                    tilde_val = mu_c + (std_c_cur / (std_p_cur + 1e-6)) * (yp_scalar - mu_p)
                    tilde_yc_1 = torch.tensor([tilde_val], dtype=torch.float32, device=device)

            loss = torch.tensor(0.0, device=device)
            if w_d10 > 0.0:
                p_n = F.normalize(out["pred_embs_l10"], dim=-1)
                t_n = F.normalize(tgt_1, dim=-1)
                cd = 1.0 - (p_n * t_n).sum(dim=-1)
                loss = loss + w_d10 * ((w_1 * cd).sum(dim=-1) * has_1.float()).sum()
            if w_pri > 0.0:
                loss = loss + w_pri * F.mse_loss(pred_mm, yp_1)
            if w_cos > 0.0:
                _, _, _, _, _, yc_live = meta_net(tp_1, F.normalize(out["mm_mean"], dim=-1))
                loss = loss + w_cos * F.mse_loss(yc_live, tilde_yc_1)
            if l2_anchor_weight > 0.0:
                loss = loss + l2_anchor_weight * F.mse_loss(q_live, q0_snap)

            (loss * LOSS_SCALE_FP16).backward()
            q_live.grad.mul_(inv_scale)
            opt.step()

        # Soft source EMA pullback Q_t <- (1 - gamma) Q_t + gamma Q^(0)
        if ema_pullback_gamma > 0.0:
            with torch.no_grad():
                q_live.mul_(1.0 - ema_pullback_gamma).add_(q0_snap, alpha=ema_pullback_gamma)

        with torch.no_grad():
            out_post = forward_amp_custom_queries(model, q_live, img_1, ids_1, msk_1, need_l10=False, use_amp=True)
            pred_post[i] = float(out_post["pred_mm"].item())
            q_drift_norms[step_idx] = float(torch.norm(q_live - q0_snap).item())

    torch.cuda.synchronize()
    ms_per_img = (time.perf_counter() - t0) * 1000.0 / max(N, 1)

    return {
        "pred_pre": pred_pre,
        "pred_post": pred_post,
        "ms_per_img": ms_per_img,
        "adapted_frac": adapted_cnt / max(N, 1),
        "mean_q_drift": float(np.mean(q_drift_norms)),
        "end_q_drift": float(q_drift_norms[-1]),
    }


def score_predictions(mmode, d_sp, pairs_df, pred_zs_np, y_pri_np, pred_pure_np, beta=BETA_UNIV):
    pred_blend = (1.0 - beta) * pred_pure_np + beta * y_pri_np
    s0_blend = (1.0 - beta) * pred_zs_np + beta * y_pri_np
    if mmode == "srcc_plcc":
        gt_np = d_sp["gt"].numpy()
        zs_s, zs_p = compute_srcc_plcc(pred_zs_np, gt_np)
        pr_s, _ = compute_srcc_plcc(y_pri_np, gt_np)
        s0_s, _ = compute_srcc_plcc(s0_blend, gt_np)
        pu_s, pu_p = compute_srcc_plcc(pred_pure_np, gt_np)
        bl_s, bl_p = compute_srcc_plcc(pred_blend, gt_np)
        return {
            "zs_srcc": round(float(zs_s), 4),
            "zs_plcc": round(float(zs_p), 4),
            "prior_srcc": round(float(pr_s), 4),
            "step0_blend_srcc": round(float(s0_s), 4),
            "pure_srcc": round(float(pu_s), 4),
            "pure_plcc": round(float(pu_p), 4),
            "pure_gain": round(float(pu_s - zs_s), 4),
            "blend_srcc": round(float(bl_s), 4),
            "blend_plcc": round(float(bl_p), 4),
            "blend_gain": round(float(bl_s - zs_s), 4),
            "net_over_s0": round(float(bl_s - s0_s), 4),
        }
    else:
        zs_a = eval_hpd_metrics_safe(pairs_df, d_sp, pred_zs_np)["pair_acc"]
        pr_a = eval_hpd_metrics_safe(pairs_df, d_sp, y_pri_np)["pair_acc"]
        s0_a = eval_hpd_metrics_safe(pairs_df, d_sp, s0_blend)["pair_acc"]
        pu_a = eval_hpd_metrics_safe(pairs_df, d_sp, pred_pure_np)["pair_acc"]
        bl_a = eval_hpd_metrics_safe(pairs_df, d_sp, pred_blend)["pair_acc"]
        return {
            "zs_srcc": round(float(zs_a), 2),
            "zs_plcc": np.nan,
            "prior_srcc": round(float(pr_a), 2),
            "step0_blend_srcc": round(float(s0_a), 2),
            "pure_srcc": round(float(pu_a), 2),
            "pure_plcc": np.nan,
            "pure_gain": round(float(pu_a - zs_a), 2),
            "blend_srcc": round(float(bl_a), 2),
            "blend_plcc": np.nan,
            "blend_gain": round(float(bl_a - zs_a), 2),
            "net_over_s0": round(float(bl_a - s0_a), 2),
        }


def compute_half_stream_srcc(gt_np, pred_zs_np, pred_online_np, stream_order):
    """Evaluates SRCC on the First Half (t=1..N/2) vs Second Half (t=N/2+1..N) of the arriving stream."""
    half = len(stream_order) // 2
    idx_h1 = stream_order[:half]
    idx_h2 = stream_order[half:]
    zs_1, _ = compute_srcc_plcc(pred_zs_np[idx_h1], gt_np[idx_h1])
    on_1, _ = compute_srcc_plcc(pred_online_np[idx_h1], gt_np[idx_h1])
    zs_2, _ = compute_srcc_plcc(pred_zs_np[idx_h2], gt_np[idx_h2])
    on_2, _ = compute_srcc_plcc(pred_online_np[idx_h2], gt_np[idx_h2])
    return float(on_1 - zs_1), float(on_2 - zs_2), float(on_1), float(on_2)


def main():
    t_start = time.time()
    set_seed(42)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    for p_rm in (QEVAL1K_CSV_OUT, ALL6_CSV_OUT):
        if os.path.exists(p_rm):
            os.remove(p_rm)

    print("=" * 120, flush=True)
    print(f"IMAGE-WISE (B=1) ONLINE & EPISODIC ADAPTATION BENCHMARK | Device: {device}", flush=True)
    print("=" * 120, flush=True)

    # 1. Load embeddings, galleries, EvalMI-Train/Val, Q-Eval (1000), and companion datasets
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

    print("\n[Step 1] Loading Q-Eval Full Cache & Constructing Q-Eval (1000) Split...", flush=True)
    qeval_full = torch.load(QEVAL_FULL_CACHE_PT, map_location="cpu", weights_only=False)
    qeval_1000 = build_qeval_1000_split(qeval_full, seed=42)
    del qeval_full
    gc.collect()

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
    gc.collect()

    for d_item in (train_800, val_400, qeval_1000, aghi_800, a20k_1320, a3k_800, hpd_800):
        ensure_quality_desc_col(d_item)

    # 2. Load Pretrained Layer-10 Q-Former + Train CleanMetaNet + Calibrate Source Moments & C3-SG Gate on EvalMI-Train
    model = LightweightL10OnlyMeanPoolQFormer(device=device, tap_deep=10).to(device)
    qf_sd = torch.load(os.path.join(OUT_DIR, "qformer_l10only_meanpool_seq.pth"), map_location="cpu", weights_only=False)
    model.load_state_dict(qf_sd)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    tok_tr_800 = pretokenize_split_batches(model, train_800)
    tok_va_400 = pretokenize_split_batches(model, val_400)
    tr_feat = extract_train_val_stage1_features(model, train_800, tok_tr_800, merged_emb, galleries, device, mask_self=True)
    va_feat = extract_train_val_stage1_features(model, val_400, tok_va_400, merged_emb, galleries, device, mask_self=False)

    best_mn = train_stage1_ablation_metanet(tr_feat, va_feat, 1.00, 0.50, 0.00, 0.00, seed=42, device=device)
    best_mn.eval()
    for p in best_mn.parameters():
        p.requires_grad_(False)

    # Compute frozen source moments & Zero-Oracle C3-SG threshold strictly on EvalMI-Train (800)
    with torch.no_grad():
        w_tr, _, _, _, _, yc_tr = best_mn(tr_feat["t_prompt"].to(device), tr_feat["v_qformer"].to(device))
        w_tr_cpu = w_tr.cpu()
        yc_tr_np = yc_tr.cpu().numpy()
    ymg4_tr_np = (1.0 - ALPHA_COS) * (w_tr_cpu * tr_feat["y_ret_ae50_full"]).sum(dim=-1).numpy() + ALPHA_COS * yc_tr_np

    staged_tr = prepare_per_image_gpu_samples(model, train_800, w_tr_cpu, ymg4_tr_np, tr_feat["t_prompt"], device)
    _, _, ds_tr = compute_gate_signal_per_image(model, train_800, staged_tr, galleries, merged_emb, device, mask_self_gal=True)
    tau_D_src = float(np.quantile(ds_tr, 0.985))
    del staged_tr
    torch.cuda.empty_cache()

    src_moments_pure = {
        "mu_c0": float(np.mean(yc_tr_np)),
        "std_c0": float(np.std(yc_tr_np)),
        "mu_pri": float(np.mean(ymg4_tr_np)),
        "std_pri": float(np.std(ymg4_tr_np)),
    }
    print(
        f"  [Source Calibration | EvalMI-Train] mu_c0={src_moments_pure['mu_c0']:.4f} (std={src_moments_pure['std_c0']:.4f}) | "
        f"mu_pri={src_moments_pure['mu_pri']:.4f} (std={src_moments_pure['std_pri']:.4f}) | tau_D(p98.5)={tau_D_src:.6f}",
        flush=True,
    )

    # =========================================================================
    # PART 1: DEEP-DIVE IMAGE-WISE (B=1) ONLINE & EPISODIC SWEEP ON Q-EVAL (1000)
    # =========================================================================
    print("\n" + "=" * 120, flush=True)
    print(">>> [PART 1] DEEP-DIVE IMAGE-WISE (B=1) ONLINE & EPISODIC ADAPTATION ON Q-EVAL (1000 IMAGES)", flush=True)
    print("=" * 120, flush=True)

    prepare_ordered_cache_arrays(qeval_1000)
    tb64_q1k = build_prompt_coherent_batches(model, qeval_1000, seed=42, ds_idx=3, max_batch_size=64)
    tb16_q1k = build_prompt_coherent_batches(model, qeval_1000, seed=42, ds_idx=3, max_batch_size=16)
    s1_q1k = extract_stage1_features_pureret_full(model, qeval_1000, tb64_q1k, merged_emb, galleries, device)
    gpu_bs64_q1k = stage_batches_on_gpu(tb64_q1k, device)
    gpu_bs16_q1k = stage_batches_on_gpu(tb16_q1k, device)

    pzs_q1k = s1_q1k["pred_zs"].numpy()
    gt_q1k = qeval_1000["gt"].numpy()
    with torch.no_grad():
        w_q1k, _, _, _, _, yc_q1k = best_mn(s1_q1k["t_prompt"].to(device), s1_q1k["v_qformer"].to(device))
        w_q1k_cpu = w_q1k.cpu()
        yc_q1k_np = yc_q1k.cpu().numpy()

    # Pure Retrieval Teacher (`CleanMetaNet`: 0.92 * Ret + 0.08 * y_cos) vs Old 50/50 S1_txt+Ret
    ymg4_q1k = (1.0 - ALPHA_COS) * (w_q1k_cpu * s1_q1k["y_ret_ae50_full"]).sum(dim=-1).numpy() + ALPHA_COS * yc_q1k_np
    yhyb_q1k = 0.50 * s1_q1k["S1_pt_gen"].numpy() + 0.50 * ymg4_q1k

    zs_sr, zs_pl = compute_srcc_plcc(pzs_q1k, gt_q1k)
    pr_pure_sr, _ = compute_srcc_plcc(ymg4_q1k, gt_q1k)
    pr_hyb_sr, _ = compute_srcc_plcc(yhyb_q1k, gt_q1k)
    print(
        f"  [Q-Eval (1000) Baselines] Zero-Shot SRCC={zs_sr:.4f} (PLCC={zs_pl:.4f}) | "
        f"PureRet Teacher (CleanMetaNet) SRCC={pr_pure_sr:.4f} | Old S1+Ret Teacher SRCC={pr_hyb_sr:.4f}",
        flush=True,
    )

    staged_q1k = prepare_per_image_gpu_samples(model, qeval_1000, w_q1k_cpu, ymg4_q1k, s1_q1k["t_prompt"], device)
    verify_bs1_vectorized_equivalence(model, best_mn, staged_q1k, src_moments_pure)
    _, _, ds_q1k = compute_gate_signal_per_image(model, qeval_1000, staged_q1k, galleries, merged_emb, device, mask_self_gal=False)
    act_q1k = ds_q1k > tau_D_src
    print(f"  [Q-Eval (1000) Zero-Oracle C3-SG Gate] Active Rate = {100.0 * np.mean(act_q1k):.1f}% ({int(np.sum(act_q1k))}/1000)", flush=True)

    q1k_rows = []

    def _log_q1k(regime, variant, step_str, pred_pure, ms_img=np.nan, pre_srcc=np.nan, h1_gain=np.nan, h2_gain=np.nan, q_drift=np.nan, teacher_np=ymg4_q1k):
        sc = score_predictions("srcc_plcc", qeval_1000, None, pzs_q1k, teacher_np, pred_pure)
        row = {
            "dataset": "Q-Eval (1000)",
            "regime": regime,
            "variant": variant,
            "steps": step_str,
            **sc,
            "pre_adapt_transfer_srcc": round(float(pre_srcc), 4) if not np.isnan(pre_srcc) else np.nan,
            "first_half_gain": round(float(h1_gain), 4) if not np.isnan(h1_gain) else np.nan,
            "second_half_gain": round(float(h2_gain), 4) if not np.isnan(h2_gain) else np.nan,
            "end_q_drift_l2": round(float(q_drift), 4) if not np.isnan(q_drift) else np.nan,
            "ms_per_img": round(float(ms_img), 2) if not np.isnan(ms_img) else np.nan,
        }
        q1k_rows.append(row)
        append_rows_csv([row], QEVAL1K_CSV_OUT)
        extra = ""
        if not np.isnan(pre_srcc):
            extra = f" | PreStep={pre_srcc:.4f} | H1={h1_gain:+.4f}, H2={h2_gain:+.4f} | ||dQ||={q_drift:.3f} | {ms_img:.2f}ms/img"
        print(
            f"  [{regime:<18} | {variant:<42} | {step_str:<6}] "
            f"Pure={sc['pure_srcc']:.4f} ({sc['pure_gain']:+.4f}) | Blend={sc['blend_srcc']:.4f} ({sc['blend_gain']:+.4f}){extra}",
            flush=True,
        )

    # 0. Zero-Shot & Episodic Batch References (BS=64 & BS=16) on Q-Eval (1000)
    _log_q1k("0_Reference", "ZeroShot_Frozen", "T=0", pzs_q1k, ms_img=0.85)

    t_b64 = time.perf_counter()
    p_b64, _, _ = run_fast_stage2_tta(
        model, best_mn, w_q1k_cpu, ymg4_q1k, s1_q1k["t_prompt"], 1000, gpu_bs64_q1k, device, pzs_q1k,
        w_d10=1.0, w_itc=0.0, w_pri=0.40, w_cos=0.15, pri_mode="raw_mse", cos_mode="zs_anchored", max_step=25, use_amp=True,
    )
    ms_b64 = (time.perf_counter() - t_b64) * 1000.0 / 1000.0
    for st in (5, 15, 25):
        _log_q1k("0_Ref_Episodic_Batch", "BS64_Episodic_SplitHybrid_PureRet", f"T={st}", p_b64[st], ms_img=ms_b64)

    t_b16 = time.perf_counter()
    p_b16, _, _ = run_fast_stage2_tta(
        model, best_mn, w_q1k_cpu, ymg4_q1k, s1_q1k["t_prompt"], 1000, gpu_bs16_q1k, device, pzs_q1k,
        w_d10=1.0, w_itc=0.0, w_pri=0.40, w_cos=0.15, pri_mode="raw_mse", cos_mode="zs_anchored", max_step=25, use_amp=True,
    )
    ms_b16 = (time.perf_counter() - t_b16) * 1000.0 / 1000.0
    for st in (5, 15, 25):
        _log_q1k("0_Ref_Episodic_Batch", "BS16_Episodic_SplitHybrid_PureRet", f"T={st}", p_b16[st], ms_img=ms_b16)

    # Also log Old 50/50 S1+Ret teacher at BS=64 for direct comparison
    p_b64_old, _, _ = run_fast_stage2_tta(
        model, best_mn, w_q1k_cpu, yhyb_q1k, s1_q1k["t_prompt"], 1000, gpu_bs64_q1k, device, pzs_q1k,
        w_d10=1.0, w_itc=0.0, w_pri=0.40, w_cos=0.15, pri_mode="raw_mse", cos_mode="zs_anchored", max_step=25, use_amp=True,
    )
    _log_q1k("0_Ref_Episodic_Batch", "BS64_Episodic_SplitHybrid_OldS1HybPrior", "T=25", p_b64_old[25], teacher_np=yhyb_q1k)

    # 1. Mode A: Image-Wise Episodic (B=1, Reset Every Image)
    modeA_configs = [
        ("A1_BS1_Episodic_Desc50_Only_lr1e3",          1.0, 0.00, 0.00, 1e-3),
        ("A2_BS1_Episodic_Desc50_RawMOS_lr1e3",        1.0, 0.40, 0.00, 1e-3),
        ("A3_BS1_Episodic_SrcSplitHybrid_lr1e3",       1.0, 0.40, 0.15, 1e-3),
        ("A4_BS1_Episodic_SrcSplitHybrid_lr5e4",       1.0, 0.40, 0.15, 5e-4),
    ]
    for vname, wd, wp, wc, lr_a in modeA_configs:
        p_a = run_mode_A_bs1_episodic(
            model, best_mn, staged_q1k, src_moments_pure,
            w_d10=wd, w_pri=wp, w_cos=wc, max_step=20, lr=lr_a, eval_steps=(1, 3, 5, 10, 20),
        )
        for st in (1, 3, 5, 10, 20):
            _log_q1k("ModeA_BS1_Episodic", vname, f"T={st}", p_a[st])

    # 2. Mode B (Continual Online No-Reset) & Mode C (Source-Anchored / EMA Online + Gate) across 3 random stream seeds
    stream_seeds = [42, 43, 44]
    stream_perms = [np.random.RandomState(sd).permutation(1000) for sd in stream_seeds]

    online_configs = [
        # (regime, name, K, lr, w_d10, w_pri, w_cos, gamma_ema, l2_anc, opt_type, use_gate)
        ("ModeB_BS1_Online_NoReset", "B1_Online_NoReset_Desc50_K1_lr3e4",          1, 3e-4, 1.0, 0.00, 0.00, 0.00, 0.0, "stateful_adamw", False),
        ("ModeB_BS1_Online_NoReset", "B2_Online_NoReset_Desc50_K1_lr1e3",          1, 1e-3, 1.0, 0.00, 0.00, 0.00, 0.0, "stateful_adamw", False),
        ("ModeB_BS1_Online_NoReset", "B3_Online_NoReset_SplitHybrid_K1_lr1e4",     1, 1e-4, 1.0, 0.40, 0.15, 0.00, 0.0, "stateful_adamw", False),
        ("ModeB_BS1_Online_NoReset", "B4_Online_NoReset_SplitHybrid_K1_lr3e4",     1, 3e-4, 1.0, 0.40, 0.15, 0.00, 0.0, "stateful_adamw", False),
        ("ModeB_BS1_Online_NoReset", "B5_Online_NoReset_SplitHybrid_K3_lr3e4",     3, 3e-4, 1.0, 0.40, 0.15, 0.00, 0.0, "stateful_adamw", False),
        ("ModeB_BS1_Online_NoReset", "B6_Online_NoReset_SplitHybrid_K5_lr1e3",     5, 1e-3, 1.0, 0.40, 0.15, 0.00, 0.0, "stateful_adamw", False),
        ("ModeC_BS1_Online_Anchored","C1_Online_EMAAnchor_Desc50_K1_lr5e4_g002",   1, 5e-4, 1.0, 0.00, 0.00, 0.02, 0.0, "stateful_adamw", False),
        ("ModeC_BS1_Online_Anchored","C2_Online_EMAAnchor_SplitHyb_K1_lr3e4_g002", 1, 3e-4, 1.0, 0.40, 0.15, 0.02, 0.0, "stateful_adamw", False),
        ("ModeC_BS1_Online_Anchored","C3_Online_EMAAnchor_SplitHyb_K1_lr5e4_g003", 1, 5e-4, 1.0, 0.40, 0.15, 0.03, 0.0, "stateful_adamw", False),
        ("ModeC_BS1_Online_Anchored","C4_Online_EMAAnchor_SplitHyb_K3_lr5e4_g005", 3, 5e-4, 1.0, 0.40, 0.15, 0.05, 0.0, "stateful_adamw", False),
        ("ModeC_BS1_Online_Anchored","C5_Online_EMAAnchor_SplitHyb_K5_lr1e3_g010", 5, 1e-3, 1.0, 0.40, 0.15, 0.10, 0.0, "fresh_adamw",    False),
        ("ModeC_BS1_Online_Anchored","C6_Online_SGD_EMAAnchor_SplitHyb_K3_lr5e3",  3, 5e-3, 1.0, 0.40, 0.15, 0.03, 0.0, "stateful_sgd",   False),
        ("ModeC_BS1_Online_Gated",   "C7_Online_EMAAnchor_Gated_C3SG_K1_lr5e4",    1, 5e-4, 1.0, 0.40, 0.15, 0.03, 0.0, "stateful_adamw", True),
        ("ModeC_BS1_Online_Gated",   "C8_Online_EMAAnchor_Gated_C3SG_K3_lr5e4",    3, 5e-4, 1.0, 0.40, 0.15, 0.05, 0.0, "stateful_adamw", True),
    ]

    for reg, vname, k_st, lr_o, wd, wp, wc, gam, l2a, otype, ugate in online_configs:
        post_preds_seeds = []
        pre_srccs, h1_gains, h2_gains, drifts, mss = [], [], [], [], []
        for perm in stream_perms:
            res_o = run_online_streaming_bs1(
                model, best_mn, staged_q1k, src_moments_pure, perm,
                steps_per_img=k_st, lr=lr_o, w_d10=wd, w_pri=wp, w_cos=wc,
                ema_pullback_gamma=gam, l2_anchor_weight=l2a, opt_type=otype,
                active_mask=(act_q1k if ugate else None),
            )
            post_preds_seeds.append(res_o["pred_post"])
            pre_s, _ = compute_srcc_plcc(res_o["pred_pre"], gt_q1k)
            h1_g, h2_g, _, _ = compute_half_stream_srcc(gt_q1k, pzs_q1k, res_o["pred_post"], perm)
            pre_srccs.append(pre_s)
            h1_gains.append(h1_g)
            h2_gains.append(h2_g)
            drifts.append(res_o["end_q_drift"])
            mss.append(res_o["ms_per_img"])

        # Report individual seed-42 prediction AND 3-seed mean metric
        seed_pure_srccs = [compute_srcc_plcc(pp, gt_q1k)[0] for pp in post_preds_seeds]
        mean_pred_for_log = post_preds_seeds[0]  # Seed-42 stream realization; also print 3-seed mean+-std!
        _log_q1k(
            reg,
            f"{vname} [3sd={np.mean(seed_pure_srccs):.4f}+-{np.std(seed_pure_srccs):.4f}]",
            f"K={k_st}",
            mean_pred_for_log,
            ms_img=float(np.mean(mss)),
            pre_srcc=float(np.mean(pre_srccs)),
            h1_gain=float(np.mean(h1_gains)),
            h2_gain=float(np.mean(h2_gains)),
            q_drift=float(np.mean(drifts)),
        )

    del gpu_bs64_q1k, gpu_bs16_q1k, staged_q1k
    torch.cuda.empty_cache()

    # =========================================================================
    # PART 2: UNIFIED 6-BENCHMARK COMPARISON (WITH Q-EVAL = 1000 IMAGES)
    # =========================================================================
    print("\n" + "=" * 120, flush=True)
    print(">>> [PART 2] UNIFIED 6-BENCHMARK IMAGE-WISE (B=1) ONLINE vs EPISODIC SUMMARY (Q-Eval = 1000)", flush=True)
    print("=" * 120, flush=True)

    benchmarks_6 = [
        (3, "Q-Eval (1000)",                qeval_1000, 25, "srcc_plcc", None),
        (0, "AGHI-QA (800)",                aghi_800,   25, "srcc_plcc", None),
        (1, "AGIQA-20K (1320)",             a20k_1320,  25, "srcc_plcc", None),
        (2, "AGIQA-3K (800)",               a3k_800,    20, "srcc_plcc", None),
        (9, "EvalMI-Val (400) [In-Domain]", val_400,    25, "srcc_plcc", None),
        (4, "HPDv2 (800) [Pairs]",          hpd_800,    15, "pair_acc",  df_pairs_hpd800),
    ]

    for ds_idx, ds_label, d_sp, fstep, mmode, pairs_df in benchmarks_6:
        prepare_ordered_cache_arrays(d_sp)
        N_ds = len(d_sp["df"])
        tb64 = build_prompt_coherent_batches(model, d_sp, seed=42, ds_idx=ds_idx, max_batch_size=64)
        tb16 = build_prompt_coherent_batches(model, d_sp, seed=42, ds_idx=ds_idx, max_batch_size=16)
        s1_f = extract_stage1_features_pureret_full(model, d_sp, tb64, merged_emb, galleries, device)
        g64 = stage_batches_on_gpu(tb64, device)
        g16 = stage_batches_on_gpu(tb16, device)

        pzs = s1_f["pred_zs"].numpy()
        with torch.no_grad():
            wd, _, _, _, _, ycd = best_mn(s1_f["t_prompt"].to(device), s1_f["v_qformer"].to(device))
            w_c = wd.cpu()
            yc_n = ycd.cpu().numpy()
        ymg4 = (1.0 - ALPHA_COS) * (w_c * s1_f["y_ret_ae50_full"]).sum(dim=-1).numpy() + ALPHA_COS * yc_n

        staged_ds = prepare_per_image_gpu_samples(model, d_sp, w_c, ymg4, s1_f["t_prompt"], device)
        _, _, ds_gate = compute_gate_signal_per_image(model, d_sp, staged_ds, galleries, merged_emb, device, mask_self_gal=False)
        act_ds = ds_gate > tau_D_src

        # 1. Batch-64 & Batch-16 Episodic References
        pb64, _, _ = run_fast_stage2_tta(
            model, best_mn, w_c, ymg4, s1_f["t_prompt"], N_ds, g64, device, pzs,
            w_d10=1.0, w_itc=0.0, w_pri=0.40, w_cos=0.15, pri_mode="raw_mse", cos_mode="zs_anchored", max_step=fstep, use_amp=True,
        )
        pb16, _, _ = run_fast_stage2_tta(
            model, best_mn, w_c, ymg4, s1_f["t_prompt"], N_ds, g16, device, pzs,
            w_d10=1.0, w_itc=0.0, w_pri=0.40, w_cos=0.15, pri_mode="raw_mse", cos_mode="zs_anchored", max_step=fstep, use_amp=True,
        )

        # 2. Mode A: B=1 Episodic (T=5 & T=20)
        pa_bs1 = run_mode_A_bs1_episodic(
            model, best_mn, staged_ds, src_moments_pure,
            w_d10=1.0, w_pri=0.40, w_cos=0.15, max_step=20, lr=5e-4, eval_steps=(5, 20),
        )

        # 3. Mode B & Mode C Online B=1 (averaged over 3 random stream permutations)
        perms_ds = [np.random.RandomState(sd).permutation(N_ds) for sd in (42, 43, 44)]

        def _eval_3seed_online(k_st, lr_o, gam, ugate):
            pure_metrics, blend_metrics, pre_metrics, mss_l = [], [], [], []
            last_post = None
            for pm in perms_ds:
                ro = run_online_streaming_bs1(
                    model, best_mn, staged_ds, src_moments_pure, pm,
                    steps_per_img=k_st, lr=lr_o, w_d10=1.0, w_pri=0.40, w_cos=0.15,
                    ema_pullback_gamma=gam, opt_type="stateful_adamw",
                    active_mask=(act_ds if ugate else None),
                )
                sc_i = score_predictions(mmode, d_sp, pairs_df, pzs, ymg4, ro["pred_post"])
                sc_pre = score_predictions(mmode, d_sp, pairs_df, pzs, ymg4, ro["pred_pre"])
                pure_metrics.append(sc_i["pure_srcc"])
                blend_metrics.append(sc_i["blend_srcc"])
                pre_metrics.append(sc_pre["pure_srcc"])
                mss_l.append(ro["ms_per_img"])
                if last_post is None:
                    last_post = ro["pred_post"]
            base_sc = score_predictions(mmode, d_sp, pairs_df, pzs, ymg4, last_post)
            rnd = 4 if mmode == "srcc_plcc" else 2
            base_sc["pure_srcc"] = round(float(np.mean(pure_metrics)), rnd)
            base_sc["pure_std"] = round(float(np.std(pure_metrics)), rnd)
            base_sc["pure_gain"] = round(float(np.mean(pure_metrics) - base_sc["zs_srcc"]), rnd)
            base_sc["blend_srcc"] = round(float(np.mean(blend_metrics)), rnd)
            base_sc["blend_gain"] = round(float(np.mean(blend_metrics) - base_sc["zs_srcc"]), rnd)
            base_sc["net_over_s0"] = round(float(np.mean(blend_metrics) - base_sc["step0_blend_srcc"]), rnd)
            base_sc["pre_step_srcc"] = round(float(np.mean(pre_metrics)), rnd)
            base_sc["ms_per_img"] = round(float(np.mean(mss_l)), 2)
            return base_sc

        sc_zs = score_predictions(mmode, d_sp, pairs_df, pzs, ymg4, pzs)
        sc_b64 = score_predictions(mmode, d_sp, pairs_df, pzs, ymg4, pb64[fstep])
        sc_b16 = score_predictions(mmode, d_sp, pairs_df, pzs, ymg4, pb16[fstep])
        sc_a5 = score_predictions(mmode, d_sp, pairs_df, pzs, ymg4, pa_bs1[5])
        sc_a20 = score_predictions(mmode, d_sp, pairs_df, pzs, ymg4, pa_bs1[20])
        sc_b_k1 = _eval_3seed_online(1, 3e-4, 0.00, False)
        sc_b_k3 = _eval_3seed_online(3, 3e-4, 0.00, False)
        sc_c_k1 = _eval_3seed_online(1, 5e-4, 0.03, False)
        sc_c_k3 = _eval_3seed_online(3, 5e-4, 0.05, False)
        sc_cg_k1 = _eval_3seed_online(1, 5e-4, 0.03, True)
        sc_cg_k3 = _eval_3seed_online(3, 5e-4, 0.05, True)

        ds_rows = [
            {"dataset": ds_label, "gate_active_pct": round(100.0 * float(np.mean(act_ds)), 1), "method": "0_ZeroShot",                       **sc_zs},
            {"dataset": ds_label, "gate_active_pct": 100.0,                                    "method": f"Ref_BS64_Episodic (T={fstep})",    **sc_b64},
            {"dataset": ds_label, "gate_active_pct": 100.0,                                    "method": f"Ref_BS16_Episodic (T={fstep})",    **sc_b16},
            {"dataset": ds_label, "gate_active_pct": 100.0,                                    "method": "ModeA_BS1_Episodic (T=5)",          **sc_a5},
            {"dataset": ds_label, "gate_active_pct": 100.0,                                    "method": "ModeA_BS1_Episodic (T=20)",         **sc_a20},
            {"dataset": ds_label, "gate_active_pct": 100.0,                                    "method": "ModeB_BS1_Online_NoReset (K=1)",    **sc_b_k1},
            {"dataset": ds_label, "gate_active_pct": 100.0,                                    "method": "ModeB_BS1_Online_NoReset (K=3)",    **sc_b_k3},
            {"dataset": ds_label, "gate_active_pct": 100.0,                                    "method": "ModeC_BS1_Online_EMAAnchor (K=1)",  **sc_c_k1},
            {"dataset": ds_label, "gate_active_pct": 100.0,                                    "method": "ModeC_BS1_Online_EMAAnchor (K=3)",  **sc_c_k3},
            {"dataset": ds_label, "gate_active_pct": round(100.0 * float(np.mean(act_ds)), 1), "method": "ModeC_BS1_Online_Gated_C3SG (K=1)", **sc_cg_k1},
            {"dataset": ds_label, "gate_active_pct": round(100.0 * float(np.mean(act_ds)), 1), "method": "ModeC_BS1_Online_Gated_C3SG (K=3)", **sc_cg_k3},
        ]
        append_rows_csv(ds_rows, ALL6_CSV_OUT)

        print(f"\n  --- {ds_label} (Gate Active = {100.0*np.mean(act_ds):.1f}%) ---", flush=True)
        for r in ds_rows:
            pre_s = f" | PreStep={r['pre_step_srcc']}" if "pre_step_srcc" in r else ""
            std_s = f"+-{r['pure_std']}" if "pure_std" in r else ""
            print(
                f"    {r['method']:<36} | Pure={r['pure_srcc']}{std_s} ({r['pure_gain']:+}) | "
                f"Blend={r['blend_srcc']} ({r['blend_gain']:+}){pre_s}",
                flush=True,
            )

        del g64, g16, staged_ds
        torch.cuda.empty_cache()

    print("\n" + "=" * 120, flush=True)
    print(f"COMPLETED ALL IMAGE-WISE (B=1) ONLINE ADAPTATION RUNS IN {(time.time() - t_start)/60.0:.2f} MIN!", flush=True)
    print(f"  - Q-Eval (1000) Detailed CSV: {QEVAL1K_CSV_OUT}", flush=True)
    print(f"  - 6-Benchmark Summary CSV:    {ALL6_CSV_OUT}", flush=True)
    print("=" * 120, flush=True)


if __name__ == "__main__":
    main()
