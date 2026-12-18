#!/usr/bin/env python3
"""
SSA source statistics (v2) -- exact recipe of the official `feature_stats.py` + `utils/pca_basis.py`
(github.com/kzkadc/regression-tta), in the CORRECT feature space.

SSA assumes y = w^T z + b on top of the adapted feature z. Our regressor is
    regressor_mm.net = [Linear(768,512), LayerNorm, GELU, Dropout, Linear(512,128), GELU, Linear(128,1)]
applied to mean_ln(mean-pooled Q-Former queries). We therefore take
    z = net[:6](mean_ln(mm_mean))  in R^128   and   w = net[6].weight  (exactly linear head).

The v1 statistics were computed on L2-normalised 768-D `v_qformer` while the loss received raw mm_mean
(norm ~14.7) -> SSA loss 8.6e4 on SOURCE data. Superseded by this file.

Stats: mean, covariance (ddof=1) -> eigh -> top-K eigenvectors (K: see EXPLAINED_VAR_TARGET below),
       dim_weight = |w @ basis| + 1 (weight_bias=1, weight_exp=1, official defaults).
Source data: EvalMI training split cached in evalmi_cross_metagate_bundle.pt (train_data, 800 images).
"""
import os
import sys

sys.argv = [sys.argv[0]]
sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/scratch")
sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files")

import numpy as np
import torch

from agent4_utils import load_seed42_models, forward_cached_batch_fast

OUT = "/home/ovais/QFormer_IQA_TTA/scratch/evalmi_source_subspace_ssa_v2.pt"
EXPLAINED_VAR_TARGET = 0.999
# The official default `contrib_top_k=100` was set for a 2048-D ResNet-26 feature. Our feature is 128-D and
# extremely low-rank (top eigenvalue 0.535, only 23/128 eigenvalues > 1e-4*max); K=100 would align ~80
# near-zero-variance noise directions, contradicting the paper's "significant subspace". K is therefore the
# number of principal components explaining >= 99.9% of the source variance.


def ssa_feature(model, mm_mean):
    return model.regressor_mm.net[:6](model.mean_ln(mm_mean))


def main():
    dev = torch.device("cuda:0")
    model, _ = load_seed42_models(dev)
    b = torch.load("/home/ovais/QFormer_IQA_TTA/scratch/evalmi_cross_metagate_bundle.pt", map_location="cpu", weights_only=False)
    td = b["train_data"]
    del b
    tok = model.model.tokenizer
    feats, preds_chk = [], []
    with torch.no_grad():
        for cb in td["cached_batches"]:
            t = tok(cb["prompts"], return_tensors="pt", padding=True, truncation=True, max_length=128)
            mm = torch.cat([torch.ones(len(cb["prompts"]), 32, dtype=torch.long), t.attention_mask], 1)
            out = forward_cached_batch_fast(model, cb["img_emb"].to(dev).float(), t.input_ids.to(dev), mm.to(dev), need_l10=False)
            z = ssa_feature(model, out["mm_mean"])
            feats.append(z.float().cpu())
            preds_chk.append((model.regressor_mm.net[6](z).squeeze(-1) - out["pred_mm"]).abs().max().item())
    assert max(preds_chk) < 1e-4, f"feature/head decomposition mismatch: {max(preds_chk)}"
    Z = torch.cat(feats, 0).double()
    N, D = Z.shape
    mean = Z.mean(0)
    Zc = Z - mean
    cov = Zc.T @ Zc / (N - 1)
    eigvals, eigvecs = np.linalg.eigh(cov.numpy())
    order = np.argsort(eigvals)[::-1]
    cum = np.cumsum(eigvals[order]) / eigvals.sum()
    K = int(np.searchsorted(cum, EXPLAINED_VAR_TARGET) + 1)
    idx = order[:K]
    basis = torch.from_numpy(eigvecs[:, idx].copy()).float()
    var = torch.from_numpy(eigvals[idx].copy()).float()
    w = model.regressor_mm.net[6].weight.detach().float().cpu()  # [1, 128]
    dim_weight = (torch.abs(w @ basis).flatten() + 1.0).pow(1.0)
    stats = {
        "mean": mean.float(), "basis": basis, "var": var, "dim_weight": dim_weight,
        "K": K, "D": D, "N_source": N, "K_rule": f"cumulative explained variance >= {EXPLAINED_VAR_TARGET}",
        "feature_space": "regressor_mm.net[:6](mean_ln(mm_mean)) via forward_cached_batch_fast",
        "explained_var_ratio": float(var.sum() / eigvals.sum()),
    }
    torch.save(stats, OUT)
    print(f"[SSA-v2] N={N} D={D} K={K} explained={stats['explained_var_ratio']*100:.3f}% "
          f"var[min,max]=[{var.min():.3e},{var.max():.3e}] dim_weight[min,max]=[{dim_weight.min():.3f},{dim_weight.max():.3f}] -> {OUT}")


if __name__ == "__main__":
    main()
