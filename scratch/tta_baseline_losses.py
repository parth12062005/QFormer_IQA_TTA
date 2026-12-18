#!/usr/bin/env python3
"""
Faithful TTA baseline objectives, kept free of heavy imports so they can be unit-tested
(see test_tta_baseline_losses.py).

References
----------
TTA-IQA  : Roy et al., ICCV 2023. Official code github.com/subhadeeproy2000/TTA-IQA
           (MUSIQ/util.py::GroupContrastiveLoss, MUSIQ/test_time_training.py::adapt).
LLM-TTA  : Bashir et al. (Jakhetiya lab). TTA-IQA framework (group-contrastive + rank loss) with the
           high/low groups formed from the MLLM quality score S_I (Eq. 2) instead of the base model.
           GC follows the lab's reference LLMTTALoss (median split, opposite-cluster denominator).
SSA      : Adachi et al., ICLR 2025, "Test-time Adaptation for Regression by Subspace Alignment".
"""
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------------------------
# TTA-IQA
# --------------------------------------------------------------------------------------------
def make_ttaiqa_head(in_dim: int, seed: int, device) -> nn.Module:
    """
    Official self-supervised head: `head_on_layer2()` = pool -> Linear(C, 256) -> Sigmoid.
    It is created fresh (random init) inside every `adapt()` call and is NOT in the optimizer, so it stays
    a fixed random projection during adaptation. Our pooled backbone feature is the mean-pooled Q-Former
    query output (768-D). Seeded per batch for reproducibility.
    """
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        head = nn.Sequential(nn.Linear(in_dim, 256), nn.Sigmoid())
    head = head.to(device)
    for p in head.parameters():
        p.requires_grad_(False)
    return head


def official_group_contrastive(emb_i: torch.Tensor, emb_j: torch.Tensor, temperature: float = 0.1) -> torch.Tensor:
    """
    Exact port of TTA-IQA `GroupContrastiveLoss.forward(emb_i, emb_j)` (util.py L37-77), for
    len(emb_i) == len(emb_j) == k >= 2.
      positives: mean cosine similarity of an anchor to the OTHER members of its own group
      negatives: cosine similarities to all members of the other group
      loss     = mean_{2k anchors} -log( e^{pos/t} / (e^{pos/t} + sum_neg e^{sim/t}) )
    (Official code divides the within-group sums by (k-1) -> undefined for k=1, hence k>=2 is required.)
    """
    k = emb_i.shape[0]
    if emb_j.shape[0] != k or k < 2:
        raise ValueError(f"official_group_contrastive needs two groups of equal size >= 2 (got {k}, {emb_j.shape[0]})")
    z = torch.cat([F.normalize(emb_i, dim=1), F.normalize(emb_j, dim=1)], dim=0)  # [2k, D]
    sim = z @ z.T                                                                 # cosine similarity
    off_diag = (~torch.eye(k, dtype=torch.bool, device=z.device)).float()
    sim_ij = (sim[:k, :k] * off_diag).sum(dim=1) / (k - 1)
    sim_ji = (sim[k:, k:] * off_diag).sum(dim=1) / (k - 1)
    positives = torch.cat([sim_ij, sim_ji], dim=0)
    neg_mask = torch.zeros(2 * k, 2 * k, device=z.device)
    neg_mask[:k, k:] = 1.0
    neg_mask[k:, :k] = 1.0
    nominator = torch.exp(positives / temperature)
    denominator = (neg_mask * torch.exp(sim / temperature)).sum(dim=1)
    return (-torch.log(nominator / (nominator + denominator))).sum() / (2 * k)


def ttaiqa_gc_groups(pred_src: torch.Tensor) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Official grouping: argsort source predictions; n = B//4 lowest vs n highest. None if n < 2."""
    n = pred_src.shape[0] // 4
    if n < 2:
        return None
    idx = torch.argsort(pred_src.detach())
    return idx[-n:], idx[:n]  # (high, low) -- disjoint because 2n <= B


def ttaiqa_rank_loss(f_actual: torch.Tensor, f_low: torch.Tensor, f_high: torch.Tensor) -> torch.Tensor:
    """
    Official relative-rank loss (test_time_training.py L222-231):
      dist_high = ||f(x_strong) - f(x)||_2,  dist_low = ||f(x_mild) - f(x)||_2
      L = BCE( sigmoid(dist_high - dist_low), 1 )   -> strongly distorted image must lie farther away.
    Implemented with the numerically-stable logits form (identical value).
    """
    dist_high = F.pairwise_distance(f_high, f_actual, p=2)
    dist_low = F.pairwise_distance(f_low, f_actual, p=2)
    return F.binary_cross_entropy_with_logits(dist_high - dist_low, torch.ones_like(dist_high))


# --------------------------------------------------------------------------------------------
# LLM-TTA group contrastive (lab reference LLMTTALoss, vectorised)
# --------------------------------------------------------------------------------------------
def llm_tta_groups(s_i: torch.Tensor) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Median split of the batch by MLLM score S_I: top half -> C1 (high), rest -> C2 (low). None if B < 4."""
    B = s_i.shape[0]
    if B < 4:
        return None
    idx = torch.argsort(s_i.detach(), descending=True)
    return idx[: B // 2], idx[B // 2:]


def llm_tta_group_contrastive(feats: torch.Tensor, c1: torch.Tensor, c2: torch.Tensor, temperature: float = 0.5) -> torch.Tensor:
    """
    For every anchor i and every positive j != i of the same cluster:
        l_ij = -log( exp(cos(i,j)/t) / sum_{k in opposite cluster} exp(cos(i,k)/t) )
    averaged over all (i, j) pairs actually formed (correct for odd batch sizes).
    """
    z1, z2 = F.normalize(feats[c1], dim=1), F.normalize(feats[c2], dim=1)
    terms, count = [], 0
    for za, zb in ((z1, z2), (z2, z1)):
        n = za.shape[0]
        if n < 2 or zb.shape[0] < 1:
            continue
        pos = (za @ za.T) / temperature                         # [n, n]
        log_neg = torch.logsumexp((za @ zb.T) / temperature, dim=1, keepdim=True)
        mask = ~torch.eye(n, dtype=torch.bool, device=feats.device)
        terms.append((log_neg - pos)[mask].sum())
        count += n * (n - 1)
    if count == 0:
        raise ValueError("llm_tta_group_contrastive: no valid (anchor, positive) pair")
    return torch.stack(terms).sum() / count


# --------------------------------------------------------------------------------------------
# SSA
# --------------------------------------------------------------------------------------------
def diagonal_gaussian_kl(m1, v1, m2, v2, eps: float = 1e-8):
    """
    Exact port of the official SSA `utils/loss.py::diagonal_gaussian_kl_loss(..., dim_reduction="none")`:
        KL( N(m1, v1) || N(m2, v2) ) = ( log v2 - log v1 + (v1 + (m2 - m1)^2) / (v2 + eps) - 1 ) / 2
    """
    return (v2.log() - v1.log() + (v1 + (m2 - m1).square()) / (v2 + eps) - 1.0) / 2.0


def ssa_loss(z: torch.Tensor, stats: Dict[str, torch.Tensor], eps: float = 1e-8) -> torch.Tensor:
    """
    Exact port of the official SSA update (tta/tta_engine.py::TTAEngine.update):
        f_pc   = (z - mean) @ basis                 (basis = top-K PCA eigenvectors of source features)
        m, v   = f_pc.mean(0), f_pc.var(0)          (unbiased variance, as torch default)
        kl     = KL(N(m,v) || N(0,var_s)) + KL(N(0,var_s) || N(m,v))      (symmetric)
        loss   = kl @ dim_weight,   dim_weight = |w_reg @ basis| + 1
    `z` must live in the SAME feature space as the statistics (input to the final linear regressor layer).
    """
    mean, basis, var_s, w = (stats[k].to(z.device, z.dtype) for k in ("mean", "basis", "var", "dim_weight"))
    f_pc = (z - mean) @ basis
    m, v = f_pc.mean(dim=0), f_pc.var(dim=0)
    zeros = torch.zeros_like(m)
    kl = diagonal_gaussian_kl(m, v, zeros, var_s, eps) + diagonal_gaussian_kl(zeros, var_s, m, v, eps)
    return kl @ w


# --------------------------------------------------------------------------------------------
# Misc
# --------------------------------------------------------------------------------------------
def pearson_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """1 - Pearson(pred, target). Caller must ensure B >= 3 and a non-constant target."""
    p = pred - pred.mean()
    t = target - target.mean()
    return 1.0 - (p * t).sum() / (torch.sqrt((p ** 2).sum() + eps) * torch.sqrt((t ** 2).sum() + eps))
