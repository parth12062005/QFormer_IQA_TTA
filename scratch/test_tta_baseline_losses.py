#!/usr/bin/env python3
"""Unit tests for tta_baseline_losses.py. Run: python test_tta_baseline_losses.py"""
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import pearsonr
from torch.distributions import Normal, kl_divergence

sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/scratch")
import tta_baseline_losses as L

torch.manual_seed(0)
torch.set_default_dtype(torch.float64)
BATCH_SIZES = [1, 2, 3, 4, 5, 64]


# ---- verbatim official TTA-IQA GroupContrastiveLoss (MUSIQ/util.py L37-77) ----
class OfficialGroupContrastiveLoss(nn.Module):
    def __init__(self, batch_size, temperature=0.5):
        super().__init__()
        self.batch_size = batch_size
        self.register_buffer("temperature", torch.tensor(temperature))
        self.register_buffer("negatives_mask", (~torch.eye(batch_size * 2, batch_size * 2, dtype=bool)).double())
        self.register_buffer("positives_mask", (~torch.eye(batch_size * 1, batch_size * 1, dtype=bool)).double())

    def forward(self, emb_i, emb_j):
        self.negatives_mask[:len(emb_i), :len(emb_j)] = False
        self.negatives_mask[len(emb_i):, len(emb_j):] = False
        z_i = F.normalize(emb_i, dim=1)
        z_j = F.normalize(emb_j, dim=1)
        representations = torch.cat([z_i, z_j], dim=0)
        similarity_matrix = F.cosine_similarity(representations.unsqueeze(1), representations.unsqueeze(0), dim=2)
        pos_similarity_matrix = similarity_matrix[:len(emb_i), :len(emb_j)]
        neg_similarity_matrix = similarity_matrix[len(emb_i):, len(emb_j):]
        pos_similarity_matrix = pos_similarity_matrix * self.positives_mask
        sim_ij = torch.sum(pos_similarity_matrix, dim=1) / (len(neg_similarity_matrix) - 1)
        neg_similarity_matrix = neg_similarity_matrix * self.positives_mask
        sim_ji = torch.sum(neg_similarity_matrix, dim=1) / (len(neg_similarity_matrix) - 1)
        positives = torch.cat([sim_ij, sim_ji], dim=0)
        nominator = torch.exp(positives / self.temperature)
        denominator = self.negatives_mask * torch.exp(similarity_matrix / self.temperature)
        loss_partial = -torch.log(nominator / (nominator + torch.sum(denominator, dim=1)))
        return torch.sum(loss_partial) / (2 * self.batch_size)


# ---- lab reference LLMTTALoss loop (IIScIntern/tta/framework/losses.py L515-591) ----
def reference_llm_tta(features, scores, temperature=0.5):
    B = features.size(0)
    half = B // 2
    sorted_idx = torch.argsort(scores, descending=True)
    z1 = F.normalize(features[sorted_idx[:half]], dim=1)
    z2 = F.normalize(features[sorted_idx[half:]], dim=1)
    n1, n2 = z1.size(0), z2.size(0)
    loss, count = 0.0, 0
    s11, s12 = z1 @ z1.T / temperature, z1 @ z2.T / temperature
    neg1 = torch.exp(s12).sum(1)
    for i in range(n1):
        for j in range(n1):
            if i != j:
                loss += -torch.log(torch.exp(s11[i, j]) / neg1[i]); count += 1
    if n2 >= 2:
        s22, s21 = z2 @ z2.T / temperature, z2 @ z1.T / temperature
        neg2 = torch.exp(s21).sum(1)
        for i in range(n2):
            for j in range(n2):
                if i != j:
                    loss += -torch.log(torch.exp(s22[i, j]) / neg2[i]); count += 1
    return loss / count


def test_official_gc_matches_verbatim():
    for k in [2, 3, 5, 16]:
        a, b = torch.randn(k, 32), torch.randn(k, 32)
        for tau in [0.1, 0.5]:
            ref = OfficialGroupContrastiveLoss(k, tau)(a, b)
            got = L.official_group_contrastive(a, b, tau)
            assert torch.allclose(ref, got, atol=1e-10), (k, tau, ref.item(), got.item())
    try:
        L.official_group_contrastive(torch.randn(1, 8), torch.randn(1, 8))
        raise AssertionError("k=1 must raise")
    except ValueError:
        pass


def test_ttaiqa_groups_small_batches():
    for B in BATCH_SIZES:
        g = L.ttaiqa_gc_groups(torch.randn(B))
        if B < 8:
            assert g is None, B
        else:
            hi, lo = g
            assert len(hi) == len(lo) == B // 4 and len(set(hi.tolist()) & set(lo.tolist())) == 0
            loss = L.official_group_contrastive(torch.randn(B, 16)[hi], torch.randn(B, 16)[lo], 0.1)
            assert torch.isfinite(loss)
    s = torch.arange(16.0)
    hi, lo = L.ttaiqa_gc_groups(s)
    assert set(hi.tolist()) == {12, 13, 14, 15} and set(lo.tolist()) == {0, 1, 2, 3}


def test_rank_loss_matches_official_bce():
    for B in BATCH_SIZES:
        fa, fl, fh = torch.rand(B, 256), torch.rand(B, 256), torch.rand(B, 256)
        dh = nn.PairwiseDistance(p=2)(fh, fa)
        dl = nn.PairwiseDistance(p=2)(fl, fa)
        ref = nn.BCELoss()(torch.sigmoid(dh - dl), torch.ones(B))
        got = L.ttaiqa_rank_loss(fa, fl, fh)
        assert torch.allclose(ref, got, atol=1e-6), (B, ref.item(), got.item())


def test_llm_tta_matches_lab_reference():
    for B in BATCH_SIZES:
        f, s = torch.randn(B, 64), torch.rand(B)
        g = L.llm_tta_groups(s)
        if B < 4:
            assert g is None
            continue
        c1, c2 = g
        assert len(set(c1.tolist()) & set(c2.tolist())) == 0 and len(c1) + len(c2) == B
        got = L.llm_tta_group_contrastive(f, c1, c2, 0.5)
        ref = reference_llm_tta(f, s, 0.5)
        assert torch.allclose(got, ref, atol=1e-9), (B, got.item(), ref.item())


def test_ssa_kl_against_torch_distributions():
    D, K = 12, 5
    z = torch.randn(64, D) * 2 + 0.5
    Q, _ = torch.linalg.qr(torch.randn(D, D))
    stats = {"mean": torch.randn(D) * 0.1, "basis": Q[:, :K], "var": torch.rand(K) + 0.2, "dim_weight": torch.rand(K) + 1}
    got = L.ssa_loss(z, stats, eps=0.0)
    f_pc = (z - stats["mean"]) @ stats["basis"]
    m, v = f_pc.mean(0), f_pc.var(0, unbiased=True)
    pt, ps = Normal(m, v.sqrt()), Normal(torch.zeros(K), stats["var"].sqrt())
    ref = ((kl_divergence(pt, ps) + kl_divergence(ps, pt)) * stats["dim_weight"]).sum()
    assert torch.allclose(got, ref, atol=1e-8), (got.item(), ref.item())
    # perfectly aligned target distribution -> ~0 loss
    zs = torch.randn(20000, K) * stats["var"].sqrt()
    zz = zs @ stats["basis"].T + stats["mean"]
    assert L.ssa_loss(zz, stats, eps=0.0).item() < 1e-2


def test_pearson_loss():
    for B in [3, 5, 64]:
        p, t = torch.randn(B), torch.randn(B)
        assert abs((1 - L.pearson_loss(p, t)).item() - pearsonr(p.numpy(), t.numpy())[0]) < 1e-6


def test_head_is_deterministic_and_frozen():
    h1, h2 = L.make_ttaiqa_head(768, 7, "cpu"), L.make_ttaiqa_head(768, 7, "cpu")
    x = torch.randn(4, 768, dtype=torch.float32)
    h1, h2 = h1.float(), h2.float()
    assert torch.equal(h1(x), h2(x)) and not any(p.requires_grad for p in h1.parameters())


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"All {len(tests)} tests passed.")
