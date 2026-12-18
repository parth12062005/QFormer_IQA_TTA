#!/usr/bin/env python3
"""
========================================================================================
TTA Benchmark v2 (audited): External TTA baselines vs. MARQ-TTA on AI-generated IQA
========================================================================================
Supersedes benchmark_external_tta_baselines.py (kept unchanged for reference). See
TTA_Benchmark_Code_Audit_Verdict.md for the bugs fixed here.

Methods (method-first: each method is fully evaluated on every mode x dataset before the next):
  00_Zero_Shot : frozen source model.
  01_TTA_IQA   : Roy et al., ICCV 2023 -- official objective (github.com/subhadeeproy2000/TTA-IQA):
                 L = L_rank + 1.0 * L_GC
                 * L_rank: relative-rank loss on adaptively selected (mild, strong) distortion pairs
                   (blur / Gaussian noise / JPEG, per-sample type selected by the source model),
                   BCE(sigmoid(||f(x_strong)-f(x)|| - ||f(x_mild)-f(x)||), 1).
                 * L_GC  : official GroupContrastiveLoss (tau=0.1) between the B//4 lowest and B//4 highest
                   images ranked by the SOURCE model's predictions.
                 * f = fixed random Linear(768,256)+Sigmoid head on pooled backbone features, re-drawn per
                   batch, never optimised (official `head_on_layer2` behaviour).
  02_LLM_TTA   : Bashir et al. -- TTA-IQA framework with groups from the MLLM score S_I (Eq. 2):
                 S_I = softmax(l_good, l_poor)[good] from Qwen2-VL-7B-Instruct on
                 "<image>The quality of the image is" (precomputed, extract_qwen_llm_tta_scores.py).
                 L = L_rank + 1.0 * L_GC-LLM (median split by S_I, opposite-cluster denominator, tau=0.5; lab
                 reference LLMTTALoss).
  03_SSA       : Adachi et al., ICLR 2025 -- official objective (github.com/kzkadc/regression-tta):
                 symmetric diagonal-Gaussian KL in the source PCA subspace of the feature feeding the final
                 LINEAR regressor layer (128-D), weighted by |w^T v_d| + 1.
  04_MARQ_TTA  : Ours -- 1.00 * L_Desc10 (gate-weighted aspect cosine) + 0.40 * (1 - r(pred_mm, y_prior))
                 + 0.15 * (1 - r(y_cos, y_prior)); y_prior / gate weights / prompt embeddings from
                 agent4_utils.extract_stage1_all_signals (same pipeline as all prior MARQ results); MetaNet
                 frozen but differentiable w.r.t. its normalised Q-Former input.
  (FAC-TTA removed on request.)

Datasets: EvalMI-Val (800, source-domain sanity check), AGIQA-20K (1320), AGHI-QA (800), Q-Eval-Full (8566),
          AGIQA-3K (800), HPDv2-Full (3539 images / 7725 pairs). HPDv3 excluded on request.

Protocol:
  * Parameter modes: query (24,576) | layernorm (67,584) | both (92,160). `--param_mode all` runs all three.
  * Optimiser: Adam, lr=1e-3, wd=0 (official setting of both TTA-IQA and SSA), fresh per batch.
  * Episodic: reset to the pristine checkpoint before and after every batch / dataset / method.
  * Batches: identical prompt-coherent batches (<=64) for every method (pairs of HPDv2 stay together).
  * Steps evaluated: 0,1,2,3,4,5,10,15,20,25 (prediction after s optimiser steps).
  * Reporting: headline = PRE-REGISTERED fixed step T=5 (no test labels used for step choice); the
    test-oracle best step is reported separately and labelled as an upper bound only.
  * Batch-statistic losses (GC, SSA) need B >= 8; PLCC terms need B >= 3 and a non-constant target.
    Disabled components are counted and written to the summary (never silently zero-filled).
========================================================================================
"""
import argparse
import hashlib
import json
import os
import sys
import time

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["MPLCONFIGDIR"] = "/tmp/mpl_cache"

_p = argparse.ArgumentParser()
_p.add_argument("--param_mode", default="all", choices=["both", "query", "layernorm", "all"])
_p.add_argument("--methods", default="00_Zero_Shot,01_TTA_IQA,02_LLM_TTA,03_SSA,04_MARQ_TTA")
_p.add_argument("--datasets", default="")
_p.add_argument("--max_batches", type=int, default=0, help="debug: limit batches per dataset")
_p.add_argument("--tag", default="")
ARGS, _ = _p.parse_known_args()
sys.argv = [sys.argv[0]]

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr

SCRATCH = "/home/ovais/QFormer_IQA_TTA/scratch"
sys.path.insert(0, SCRATCH)
sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files")
torch.set_num_threads(4)

from agent4_utils import (  # noqa: E402
    load_seed42_models, load_shared_embeddings_and_gallery, load_all_datasets,
    extract_stage1_all_signals, forward_cached_batch_fast, set_seed,
)
from train_eval_4aspect_metagate import compute_weighted_aux_cosine_loss  # noqa: E402
import tta_baseline_losses as TL  # noqa: E402

# ------------------------------------------------------------------------------------------
EVAL_STEPS = (0, 1, 2, 3, 4, 5, 10, 15, 20, 25)
FIXED_STEP = 5
LR = 1e-3
MIN_B_BATCHSTAT = 8
AMP_SCALE_MAX = 1024.0
QWEN_SCORES_PT = f"{SCRATCH}/qwen_llm_tta_scores.pt"
SSA_STATS_PT = f"{SCRATCH}/evalmi_source_subspace_ssa_v2.pt"
DIST_DIR = "/home/ovais/QFormer_IQA_TTA/dataset/ttaiqa_distortion_cache"
SIGNAL_CACHE_DIR = f"{SCRATCH}/benchmark_tta_v2_signal_cache"
PARAM_COUNTS = {"query": 24576, "layernorm": 67584, "both": 92160}

# (loader key in agent4_utils.load_all_datasets, display name, distortion cache file, ds_idx)
DATASETS = [
    ("EvalMI-Val (800)", "EvalMI-Val (800)", "EvalMI-Val_800"),
    ("AGIQA-20K (1320)", "AGIQA-20K (1320)", "AGIQA-20K_1320"),
    ("AGHI-QA (800)", "AGHI-QA (800)", "AGHI-QA_800"),
    ("Q-Eval-Full (8566)", "Q-Eval-Full (8566)", "Q-Eval_8566"),
    ("AGIQA-3K (800)", "AGIQA-3K (800)", "AGIQA-3K_800"),
    ("HPDv2-Full (3539)", "HPDv2 (7725 pairs)", "HPDv2_3539"),
]

CONFIG = {
    "version": "v2-audited-2026-11-06", "eval_steps": EVAL_STEPS, "lr": LR, "optim": "Adam(wd=0)",
    "fixed_step": FIXED_STEP, "min_b_batchstat": MIN_B_BATCHSTAT, "batches": "prompt_coherent<=64 seed42",
    "ttaiqa": "rank+1.0*GC(tau=0.1,B//4)", "llmtta": "rank+1.0*LLMGC(tau=0.5,median S_I)",
    "ssa": "official symmetric KL, 128-D penultimate", "marq": "1.0*Desc10+0.40*PLCC_MM+0.15*PLCC_Cos",
}
CONFIG_TAG = hashlib.md5(json.dumps(CONFIG, sort_keys=True).encode()).hexdigest()[:8] + (f"-{ARGS.tag}" if ARGS.tag else "")
SUMMARY_CSV = f"{SCRATCH}/benchmark_tta_v2_summary_{CONFIG_TAG}.csv"
TRAJ_CSV = f"{SCRATCH}/benchmark_tta_v2_trajectory_{CONFIG_TAG}.csv"


# ------------------------------------------------------------------------------------------
# Parameters / episodic reset
# ------------------------------------------------------------------------------------------
def ln_params(model):
    return [p for n, p in model.model.Qformer.named_parameters() if "LayerNorm" in n or "layer_norm" in n]


def set_trainable(model, mode):
    for p in model.parameters():
        p.requires_grad_(False)
    params = []
    if mode in ("query", "both"):
        params.append(model.model.query_tokens)
    if mode in ("layernorm", "both"):
        params.extend(ln_params(model))
    for p in params:
        p.requires_grad_(True)
    n = sum(p.numel() for p in params)
    assert n == PARAM_COUNTS[mode], f"{mode}: {n} trainable params != {PARAM_COUNTS[mode]}"
    return params


def snapshot(model):
    return {"q": model.model.query_tokens.detach().clone(), "ln": [(p, p.detach().clone()) for p in ln_params(model)]}


@torch.no_grad()
def restore(model, snap):
    model.model.query_tokens.copy_(snap["q"])
    for p, s in snap["ln"]:
        p.copy_(s)


def assert_pristine(model, snap):
    assert torch.equal(model.model.query_tokens, snap["q"]) and all(torch.equal(p, s) for p, s in snap["ln"]), "pristine reset failed"


# ------------------------------------------------------------------------------------------
# Data
# ------------------------------------------------------------------------------------------
def prepare_datasets(model, meta_net, device):
    os.makedirs(SIGNAL_CACHE_DIR, exist_ok=True)
    qwen = torch.load(QWEN_SCORES_PT, map_location="cpu", weights_only=False)
    merged_emb, galleries, a3k_emb = load_shared_embeddings_and_gallery(device)
    ds_all = load_all_datasets(device, a3k_emb, include_extended=True)  # asserts zero overlap with EvalMI-Train
    wanted = [d for d in DATASETS if not ARGS.datasets or d[1] in ARGS.datasets.split(",") or d[0] in ARGS.datasets.split(",")]
    out = {}
    for key, disp, dist_name in wanted:
        info = ds_all[key]
        d = info["d_dict"]
        t0 = time.time()
        st = extract_stage1_all_signals(model, meta_net, d, merged_emb, galleries, device,
                                        ds_idx=info["ds_idx"], mask_self=info["mask_self"])
        df = d["df"]
        N = len(df)
        names = df["image_name"].astype(str).str.strip().tolist()
        assert len(set(names)) == N, f"{disp}: duplicate image names"

        # ---- Qwen S_I: hard-fail on missing ----
        miss = [n for n in names if n not in qwen]
        if miss:
            raise KeyError(f"{disp}: {len(miss)} images lack Qwen S_I scores, e.g. {miss[:3]}")
        s_i = torch.tensor([qwen[n] for n in names], dtype=torch.float32)

        # ---- TTA-IQA distortion pairs: hard-fail on missing ----
        dist = torch.load(os.path.join(DIST_DIR, f"{dist_name}.pt"), map_location="cpu", weights_only=False)
        miss = [n for n in names if n not in dist]
        if miss:
            raise KeyError(f"{disp}: {len(miss)} images lack TTA-IQA distortion pairs, e.g. {miss[:3]}")

        # ---- MARQ signals: validate (no silent zeros) ----
        y_prior = torch.from_numpy(np.asarray(st["y_prior_np"], dtype=np.float32))
        w_asp = st["w_cpu"].float()
        t_prompt = st["t_prompt_cpu"].float()
        assert y_prior.shape == (N,) and torch.isfinite(y_prior).all() and y_prior.std() > 1e-4, f"{disp}: bad y_prior"
        assert w_asp.shape == (N, 4) and torch.allclose(w_asp.sum(1), torch.ones(N), atol=1e-3), f"{disp}: bad gate weights"
        assert t_prompt.shape == (N, 768) and (t_prompt.norm(dim=1) > 0.5).all(), f"{disp}: zero prompt embeddings"

        batches = st["tok_pc_seed42"]
        cover = torch.cat([b["idxs"] for b in batches])
        assert len(cover) == N and torch.equal(torch.sort(cover).values, torch.arange(N)), f"{disp}: batches do not partition the dataset"
        n_has = 0
        for bi, b in enumerate(batches):
            ix = b["idxs"]
            b_names = [names[i] for i in ix.tolist()]
            b["s_i"] = s_i[ix]
            b["y_prior"] = y_prior[ix]
            b["w_aspect"] = w_asp[ix]
            b["t_prompt"] = t_prompt[ix]
            b["dist_low"] = torch.stack([dist[n]["low"] for n in b_names])
            b["dist_high"] = torch.stack([dist[n]["high"] for n in b_names])
            b["head_seed"] = 100000 * info["ds_idx"] + bi
            n_has += int(b["has_emb"].bool().sum())
        del dist
        sizes = np.array([len(b["idxs"]) for b in batches])
        entry = {"type": "pairwise" if info["metric_mode"] == "pair_acc" else "scalar", "batches": batches, "N": N,
                 "names": names, "prompts": df["prompt"].fillna("").astype(str).tolist(), "gt": d["gt"].numpy().astype(np.float64),
                 "pred_zs_stage1": st["pred_zs_np"], "pairs_df": info["pairs_df"],
                 "stats": {"n_batches": len(batches), "B_min": int(sizes.min()), "B_max": int(sizes.max()),
                           "n_B_lt8": int((sizes < MIN_B_BATCHSTAT).sum()), "has_emb_frac": n_has / N}}
        if entry["type"] == "pairwise":
            entry["pair_index"] = build_pair_index(entry, batches)
        out[disp] = entry
        print(f"[Data] {disp}: N={N} batches={len(batches)} B[min,max]=[{sizes.min()},{sizes.max()}] "
              f"B<8={entry['stats']['n_B_lt8']} has_emb={n_has}/{N} y_prior_std={y_prior.std():.4f} [{time.time()-t0:.0f}s]", flush=True)
    del ds_all
    return out


def build_pair_index(entry, batches):
    """Maps every HPD pair to row indices; hard-fails on missing keys; drops & reports label ties."""
    dp = entry["pairs_df"].copy()
    dp.columns = dp.columns.str.strip()
    key = {(n, p.strip()): i for i, (n, p) in enumerate(zip(entry["names"], entry["prompts"]))}
    i1 = [key.get((str(r.Image1).strip(), str(r.Prompt).strip())) for r in dp.itertuples()]
    i2 = [key.get((str(r.Image2).strip(), str(r.Prompt).strip())) for r in dp.itertuples()]
    miss = sum(a is None or b is None for a, b in zip(i1, i2))
    if miss:
        raise KeyError(f"HPD: {miss} pairs reference images without predictions")
    l1, l2 = dp["Label1"].to_numpy(float), dp["Label2"].to_numpy(float)
    ties = l1 == l2
    batch_of = np.empty(entry["N"], int)
    for bi, b in enumerate(batches):
        batch_of[b["idxs"].numpy()] = bi
    i1, i2 = np.array(i1), np.array(i2)
    same = float((batch_of[i1] == batch_of[i2])[~ties].mean())
    print(f"[Data] HPD pairs={len(dp)} label_ties_excluded={int(ties.sum())} same_batch_frac={same*100:.1f}%", flush=True)
    return {"i1": i1[~ties], "i2": i2[~ties], "first_better": (l1 < l2)[~ties], "n_ties": int(ties.sum()), "same_batch_frac": same}


def score(entry, pred):
    if entry["type"] == "scalar":
        ok = ~np.isnan(pred)  # all rows in full runs (asserted in run_method); subset only in --max_batches debug
        return {"srcc": float(spearmanr(pred[ok], entry["gt"][ok])[0]), "plcc": float(pearsonr(pred[ok], entry["gt"][ok])[0])}
    pi = entry["pair_index"]
    s1, s2 = pred[pi["i1"]], pred[pi["i2"]]
    ok = ~(np.isnan(s1) | np.isnan(s2))
    s1, s2, fb = s1[ok], s2[ok], pi["first_better"][ok]
    pred_tie = s1 == s2
    correct = ((s1 > s2) == fb) & ~pred_tie
    return {"pair_acc": float(correct.mean() * 100), "pred_ties": int(pred_tie.sum()), "n_pairs": int(len(s1))}


# ------------------------------------------------------------------------------------------
# Episodic TTA engine
# ------------------------------------------------------------------------------------------
def fwd(model, img, ids, mask, need_l10=False):
    """fp16-autocast Q-Former (V100 tensor cores), fp32 heads -- same path as all prior MARQ runs."""
    return forward_cached_batch_fast(model, img, ids, mask, need_l10=need_l10, need_itc=False)


def fwd32(model, img, ids, mask, need_l10=False):
    """Exact fp32 path, used only to recompute a step whose fp16 gradients overflowed."""
    return model.forward_cached_batch(img, ids, mask, need_l10=need_l10)


def compute_loss(method, model, meta_net, b, out, pred_src, ssa_stats, ctx, counters):
    """Returns the scalar TTA loss for the current step (graph attached to the trainable params)."""
    B = out["pred_mm"].shape[0]
    if method in ("01_TTA_IQA", "02_LLM_TTA"):
        head = ctx["head"]
        f_x = head(out["mm_mean"])
        f_lo = head(ctx["fwd"](model, ctx["low"], ctx["ids"], ctx["mask"])["mm_mean"])
        f_hi = head(ctx["fwd"](model, ctx["high"], ctx["ids"], ctx["mask"])["mm_mean"])
        loss = TL.ttaiqa_rank_loss(f_x, f_lo, f_hi)
        if ctx["groups"] is not None:
            g1, g2 = ctx["groups"]
            if method == "01_TTA_IQA":
                loss = loss + 1.0 * TL.official_group_contrastive(f_x[g1], f_x[g2], temperature=0.1)
            else:
                loss = loss + 1.0 * TL.llm_tta_group_contrastive(f_x, g1, g2, temperature=0.5)
        return loss
    if method == "03_SSA":
        z = model.regressor_mm.net[:6](model.mean_ln(out["mm_mean"]))
        return TL.ssa_loss(z, ssa_stats)
    if method == "04_MARQ_TTA":
        loss = out["pred_mm"].sum() * 0.0
        if ctx["has_emb"].any():
            loss = loss + 1.00 * compute_weighted_aux_cosine_loss(out["pred_embs_l10"], ctx["tgt"], ctx["has_emb"], ctx["w_asp"])
        if ctx["plcc_ok"]:
            y_cos = meta_net(ctx["t_prompt"], F.normalize(out["mm_mean"], dim=-1))[-1]
            loss = loss + 0.40 * TL.pearson_loss(out["pred_mm"], ctx["y_prior"]) + 0.15 * TL.pearson_loss(y_cos, ctx["y_prior"])
        return loss
    raise ValueError(method)


def run_method(method, mode, entry, model, meta_net, snap, ssa_stats, device):
    N = entry["N"]
    preds = {s: np.full(N, np.nan, dtype=np.float64) for s in EVAL_STEPS}
    counters = {"gc_disabled": 0, "ssa_skipped": 0, "plcc_disabled": 0, "desc10_disabled": 0, "fp32_fallback_steps": 0}
    params = set_trainable(model, mode) if method != "00_Zero_Shot" else []
    batches = entry["batches"][: ARGS.max_batches] if ARGS.max_batches else entry["batches"]
    for b in batches:
        restore(model, snap)
        ix = b["idxs"].numpy()
        img = b["img_emb"].to(device).float()
        ids, mask = b["input_ids"].to(device), b["mm_mask"].to(device)
        B = len(ix)
        with torch.no_grad():
            pred_src = fwd(model, img, ids, mask)["pred_mm"].float()
        preds[0][ix] = pred_src.cpu().numpy()
        if method == "00_Zero_Shot":
            for s in EVAL_STEPS:
                preds[s][ix] = preds[0][ix]
            continue

        ctx = {"ids": ids, "mask": mask, "fwd": fwd}
        active = True
        if method in ("01_TTA_IQA", "02_LLM_TTA"):
            ctx["head"] = TL.make_ttaiqa_head(768, b["head_seed"], device)
            ctx["low"], ctx["high"] = b["dist_low"].to(device).float(), b["dist_high"].to(device).float()
            if B < MIN_B_BATCHSTAT:
                ctx["groups"] = None
            elif method == "01_TTA_IQA":
                ctx["groups"] = TL.ttaiqa_gc_groups(pred_src)
            else:
                ctx["groups"] = TL.llm_tta_groups(b["s_i"].to(device))
            if ctx["groups"] is None:
                counters["gc_disabled"] += 1
        elif method == "03_SSA":
            if B < MIN_B_BATCHSTAT:
                counters["ssa_skipped"] += 1
                active = False
        elif method == "04_MARQ_TTA":
            ctx["has_emb"] = b["has_emb"].to(device).bool()
            ctx["tgt"], ctx["w_asp"] = b["tgt_embs"].to(device).float(), b["w_aspect"].to(device).float()
            ctx["t_prompt"], ctx["y_prior"] = b["t_prompt"].to(device), b["y_prior"].to(device)
            ctx["plcc_ok"] = B >= 3 and float(b["y_prior"].std()) > 1e-6
            counters["plcc_disabled"] += int(not ctx["plcc_ok"])
            counters["desc10_disabled"] += int(not bool(ctx["has_emb"].any()))
            active = ctx["plcc_ok"] or bool(ctx["has_emb"].any())
        if not active:
            for s in EVAL_STEPS:
                preds[s][ix] = preds[0][ix]
            continue

        opt = torch.optim.Adam(params, lr=LR, weight_decay=0.0)
        need_l10 = method == "04_MARQ_TTA"
        for s in range(1, max(EVAL_STEPS) + 1):
            opt.zero_grad(set_to_none=True)
            out = fwd(model, img, ids, mask, need_l10=need_l10)
            if (s - 1) in EVAL_STEPS and s - 1 > 0:
                preds[s - 1][ix] = out["pred_mm"].detach().float().cpu().numpy()
            loss = compute_loss(method, model, meta_net, b, out, pred_src, ssa_stats, ctx, counters)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"{method}/{mode}: non-finite loss {loss.item()} (B={B})")
            scale = AMP_SCALE_MAX / max(1.0, float(loss.detach().abs()))
            (loss * scale).backward()
            grads_ok = all(p.grad is None or torch.isfinite(p.grad).all() for p in params)
            if not grads_ok:  # fp16 overflow -> recompute this step exactly in fp32
                counters["fp32_fallback_steps"] += 1
                opt.zero_grad(set_to_none=True)
                ctx["fwd"] = fwd32
                out32 = fwd32(model, img, ids, mask, need_l10=need_l10)
                loss = compute_loss(method, model, meta_net, b, out32, pred_src, ssa_stats, ctx, counters)
                ctx["fwd"] = fwd
                loss.backward()
                scale = 1.0
            for p in params:
                if p.grad is not None:
                    p.grad.div_(scale)
            opt.step()
        with torch.no_grad():
            preds[max(EVAL_STEPS)][ix] = fwd(model, img, ids, mask)["pred_mm"].float().cpu().numpy()
        restore(model, snap)
    restore(model, snap)
    assert_pristine(model, snap)
    for s in EVAL_STEPS:
        if ARGS.max_batches:
            break
        assert not np.isnan(preds[s]).any(), f"{method}/{mode}: step {s} has missing predictions"
    return preds, counters


# ------------------------------------------------------------------------------------------
def main():
    device = torch.device("cuda:0")
    set_seed(42)
    model, meta_net = load_seed42_models(device)
    model.eval()
    meta_net.eval()
    for p in meta_net.parameters():
        p.requires_grad_(False)
    snap = snapshot(model)
    ssa_stats = torch.load(SSA_STATS_PT, map_location="cpu", weights_only=False)
    print(f"[Init] config_tag={CONFIG_TAG} SSA K={ssa_stats['K']} ({ssa_stats['K_rule']}) -> {SUMMARY_CSV}", flush=True)

    datasets = prepare_datasets(model, meta_net, device)
    assert_pristine(model, snap)

    summary = pd.read_csv(SUMMARY_CSV).to_dict("records") if os.path.exists(SUMMARY_CSV) else []
    traj = pd.read_csv(TRAJ_CSV).to_dict("records") if os.path.exists(TRAJ_CSV) else []
    done = {(r["method"], r["param_mode"], r["dataset"]) for r in summary if r.get("config_tag") == CONFIG_TAG}
    print(f"[Resume] {len(done)} completed runs for config {CONFIG_TAG}", flush=True)

    modes = ["both", "query", "layernorm"] if ARGS.param_mode == "all" else [ARGS.param_mode]
    for method in ARGS.methods.split(","):
        print("\n" + "=" * 110 + f"\n>>> METHOD: {method}\n" + "=" * 110, flush=True)
        for mode in (modes[:1] if method == "00_Zero_Shot" else modes):
            for disp, entry in datasets.items():
                mode_lbl = "none" if method == "00_Zero_Shot" else mode
                if (method, mode_lbl, disp) in done:
                    print(f"  [Resume] skip {method} | {mode_lbl} | {disp}", flush=True)
                    continue
                restore(model, snap)
                t0 = time.time()
                preds, counters = run_method(method, mode, entry, model, meta_net, snap, ssa_stats, device)
                dt = time.time() - t0
                res = {s: score(entry, preds[s]) for s in EVAL_STEPS}
                metric = "srcc" if entry["type"] == "scalar" else "pair_acc"
                for s in EVAL_STEPS:
                    traj.append({"config_tag": CONFIG_TAG, "dataset": disp, "method": method, "param_mode": mode_lbl, "step": s, **res[s]})
                oracle = max(EVAL_STEPS, key=lambda s: res[s][metric])
                row = {"config_tag": CONFIG_TAG, "dataset": disp, "method": method, "param_mode": mode_lbl,
                       "trainable_params": 0 if method == "00_Zero_Shot" else PARAM_COUNTS[mode], "metric": metric,
                       "zero_shot": res[0][metric], f"fixed_T{FIXED_STEP}": res[FIXED_STEP][metric],
                       f"delta_T{FIXED_STEP}": res[FIXED_STEP][metric] - res[0][metric],
                       "oracle_step_UPPER_BOUND": oracle, "oracle_value_UPPER_BOUND": res[oracle][metric],
                       "runtime_sec": round(dt, 1), **{k: v for k, v in entry["stats"].items()}, **counters}
                if entry["type"] == "scalar":
                    row.update({"zero_shot_plcc": res[0]["plcc"], f"fixed_T{FIXED_STEP}_plcc": res[FIXED_STEP]["plcc"]})
                else:
                    row.update({"n_pairs": res[0]["n_pairs"], "label_ties_excluded": entry["pair_index"]["n_ties"],
                                "same_batch_pair_frac": entry["pair_index"]["same_batch_frac"]})
                summary.append(row)
                if not ARGS.max_batches:
                    pd.DataFrame(summary).to_csv(SUMMARY_CSV, index=False)
                    pd.DataFrame(traj).to_csv(TRAJ_CSV, index=False)
                traj_str = " ".join(f"{s}:{res[s][metric]:.4f}" if metric == "srcc" else f"{s}:{res[s][metric]:.2f}" for s in EVAL_STEPS)
                print(f"  [{mode_lbl:9s}|{method:12s}|{disp:20s}] ZS={res[0][metric]:.4f} T{FIXED_STEP}={res[FIXED_STEP][metric]:.4f} "
                      f"(Δ={res[FIXED_STEP][metric]-res[0][metric]:+.4f}) | oracle(UB) s={oracle} {res[oracle][metric]:.4f} "
                      f"| {counters} [{dt:.0f}s]\n      traj {traj_str}", flush=True)
    print("\n[Done]", flush=True)


if __name__ == "__main__":
    main()
