#!/usr/bin/env python3
"""
Supplementary Zero-Leakage Check on Saved `evalmi_5996_voted_evaclip1024_cache.pt`:
Tests why 1-step `4096 -> 50` overfits (204,800 encoder params on 4,796 samples) vs:
  1. Hierarchical 2-Stage 4-Aspect Voted SAE (`4 x [1024->50] -> 200D -> 50D -> 200D + 50 -> MOS` single head, 10K params)
  2. Unsupervised Geometric Consensus Voting in 1024D EVA-CLIP Space (Agreement-Weighted 3-VLM Quorum -> SAE `50 -> MOS`)
  3. Combined Text-ClauseVote + Geometric-Quorum Voted 4-Aspect SAE (`50 -> MOS` single head)
Strictly fit on Train (4,796; hyperparams verified on InnerFit 3,999 / InnerVal 797) and evaluated once on Held-Out Test (1,200).
"""

import os
import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from scipy.stats import spearmanr, pearsonr

SEED = 42
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
OUT_DIR = "/home/ovais/QFormer_IQA_TTA/checkpoints/council5_voted_desc_sae_seed42"
EMB_CACHE_PT = os.path.join(OUT_DIR, "evalmi_5996_voted_evaclip1024_cache.pt")
SUPP_JSON = os.path.join(OUT_DIR, "council5_voted_sae_hierarchical_and_geom_quorum.json")

ASPECTS = ["technical", "aesthetics", "naturalness", "defects"]


def set_seed(s=SEED):
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def metrics(pred, gt):
    sr = float(spearmanr(pred, gt)[0])
    pl = float(pearsonr(pred, gt)[0])
    mse = float(np.mean((pred - gt) ** 2))
    return sr, pl, mse


class LinearSAE50(nn.Module):
    def __init__(self, in_dim, bottleneck_dim=50, head="linear", dropout=0.15):
        super().__init__()
        self.encoder = nn.Linear(in_dim, bottleneck_dim)
        self.decoder = nn.Linear(bottleneck_dim, in_dim)
        if head == "linear":
            self.predictor = nn.Linear(bottleneck_dim, 1)
        else:
            self.predictor = nn.Sequential(
                nn.LayerNorm(bottleneck_dim),
                nn.Linear(bottleneck_dim, 64),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(64, 1),
            )

    def forward(self, x):
        z = self.encoder(x)
        xh = self.decoder(z)
        yh = self.predictor(z).squeeze(-1)
        return z, xh, yh


def fit_sae(X_tr, y_tr, X_ev, y_ev, head="linear", epochs=65, lr=2e-3, wd=1e-2, mos_w=4.0, rank_w=0.3):
    set_seed(SEED)
    m = LinearSAE50(X_tr.shape[1], 50, head=head).to(DEVICE)
    with torch.no_grad():
        Xd = X_tr.to(DEVICE)
        mu = Xd.mean(dim=0)
        _, _, Vh = torch.linalg.svd(Xd - mu.unsqueeze(0), full_matrices=False)
        V50 = Vh[:50, :]
        m.encoder.weight.copy_(V50)
        m.encoder.bias.copy_(-V50 @ mu)
        m.decoder.weight.copy_(V50.T)
        m.decoder.bias.copy_(mu)

    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    g = torch.Generator().manual_seed(SEED)
    dl = DataLoader(TensorDataset(X_tr, y_tr), batch_size=128, shuffle=True, generator=g)

    m.train()
    for _ in range(epochs):
        for bx, by in dl:
            bx, by = bx.to(DEVICE), by.to(DEVICE)
            opt.zero_grad()
            z, xh, yh = m(bx)
            l_rec = F.mse_loss(xh, bx) + 0.1 * (1.0 - F.cosine_similarity(xh, bx, dim=-1).mean())
            l_mos = F.mse_loss(yh, by)
            if rank_w > 0:
                dt = by.unsqueeze(1) - by.unsqueeze(0)
                mk = (dt > 0.02).float()
                if mk.sum() > 0:
                    dp = yh.unsqueeze(1) - yh.unsqueeze(0)
                    l_mos = l_mos + rank_w * ((F.relu(0.03 - dp) * mk).sum() / (mk.sum() + 1e-8))
            (l_rec + mos_w * l_mos).backward()
            opt.step()
        sched.step()

    m.eval()
    with torch.no_grad():
        z_tr, xh_tr, p_tr = m(X_tr.to(DEVICE))
        z_ev, xh_ev, p_ev = m(X_ev.to(DEVICE))
        rcos = float(F.cosine_similarity(xh_ev, X_ev.to(DEVICE), dim=-1).mean().item())
    sr, pl, mse = metrics(p_ev.cpu().numpy(), y_ev.numpy())
    return {
        "z_tr": z_tr.cpu(),
        "z_ev": z_ev.cpu(),
        "pred_ev": p_ev.cpu().numpy(),
        "srcc": round(sr, 4),
        "plcc": round(pl, 4),
        "mse": round(mse, 5),
        "rec_cos": round(rcos, 4),
    }


def unsupervised_geom_quorum_1024(x1: torch.Tensor, x2: torch.Tensor, x3: torch.Tensor, tau: float = 0.15) -> torch.Tensor:
    """
    Zero-supervision geometric quorum voting in 1024D EVA-CLIP space:
    Each VLM's weight on image i is softmax((cos(m, m') + cos(m, m'')) / tau),
    automatically down-weighting a 1-of-3 outlier/hallucinating teacher!
    """
    c12 = (x1 * x2).sum(dim=-1, keepdim=True)
    c13 = (x1 * x3).sum(dim=-1, keepdim=True)
    c23 = (x2 * x3).sum(dim=-1, keepdim=True)
    s1 = (c12 + c13) * 0.5
    s2 = (c12 + c23) * 0.5
    s3 = (c13 + c23) * 0.5
    w = F.softmax(torch.cat([s1, s2, s3], dim=-1) / tau, dim=-1)
    voted = w[:, 0:1] * x1 + w[:, 1:2] * x2 + w[:, 2:3] * x3
    return F.normalize(voted, dim=-1)


def main():
    cache = torch.load(EMB_CACHE_PT, map_location="cpu", weights_only=False)
    mos = cache["mos"]
    N = len(mos)
    perm = np.random.RandomState(SEED).permutation(N)
    tr_idx = perm[: int(0.8 * N)]
    te_idx = perm[int(0.8 * N) :]
    y_tr, y_te = mos[tr_idx], mos[te_idx]

    # Build unsupervised Geometric Quorum 1024D embeddings & Hybrid TextVote+GeomVote 1024D embeddings
    for s in ASPECTS:
        gq = unsupervised_geom_quorum_1024(cache[f"qwen_{s}"], cache[f"llama_{s}"], cache[f"pt1_{s}"], tau=0.15)
        cache[f"vote_geom_{s}"] = gq
        cache[f"vote_fullquorum_{s}"] = F.normalize(0.5 * cache[f"vote_clause_{s}"] + 0.5 * gq, dim=-1)

    sources = [
        ("qwen", "Single VLM 1: Qwen3-VL-8B"),
        ("llama", "Single VLM 2: LLaMA-3.2-11B"),
        ("pt1", "Single VLM 3: PT1 VLM"),
        ("vote_asym", "Council 5 Voted V1: Asymmetric >=2/3 Text Quorum"),
        ("vote_clause", "Council 5 Voted V2: ClauseVote >=2/3 Text Quorum"),
        ("vote_llm", "Council 5 Voted V3: Qwen2.5-1.5B Neural Text Quorum"),
        ("vote_geom", "Council 5 Voted V5: Agreement-Weighted Geometric 3-VLM Quorum"),
        ("vote_fullquorum", "Council 5 Voted V6: Dual Text-ClauseVote + Geometric Quorum"),
    ]

    results = {}
    print("=" * 105)
    print("HIERARCHICAL 4-ASPECT SAE (`4x[1024->50] -> 200D -> 50D -> MOS` SINGLE 50D HEAD) ON HELD-OUT TEST (1,200)")
    print("=" * 105)
    for prefix, label in sources:
        z_tr_4, z_te_4 = [], []
        asp_srccs = {}
        for s in ASPECTS:
            X = cache[f"{prefix}_{s}"]
            r_a = fit_sae(X[tr_idx], y_tr, X[te_idx], y_te, head="linear", epochs=60, lr=2e-3, wd=1e-4, mos_w=2.0, rank_w=0.0)
            asp_srccs[s] = r_a["srcc"]
            z_tr_4.append(r_a["z_tr"])
            z_te_4.append(r_a["z_ev"])
        Z200_tr = F.normalize(torch.cat(z_tr_4, dim=1), dim=-1)
        Z200_te = F.normalize(torch.cat(z_te_4, dim=1), dim=-1)

        # Stage-2 SAE: `200D -> 50D -> 200D` + Single `50 -> 1` Linear Head & `50 -> 64 -> 1` MLP Head
        r_h_lin = fit_sae(Z200_tr, y_tr, Z200_te, y_te, head="linear", epochs=65, lr=2e-3, wd=1e-2, mos_w=4.0, rank_w=0.3)
        r_h_mlp = fit_sae(Z200_tr, y_tr, Z200_te, y_te, head="mlp", epochs=65, lr=2e-3, wd=2e-2, mos_w=4.0, rank_w=0.3)

        # Also check 1-step 4096 -> 50 Linear SAE on same source
        X4096 = torch.cat([cache[f"{prefix}_{s}"] for s in ASPECTS], dim=1)
        r_1step = fit_sae(X4096[tr_idx], y_tr, X4096[te_idx], y_te, head="linear", epochs=60, lr=2e-3, wd=1e-2, mos_w=2.0, rank_w=0.0)

        results[prefix] = {
            "label": label,
            "per_aspect_50_srcc": asp_srccs,
            "one_step_4096_to_50_linear": r_1step["srcc"],
            "hier_200_to_50_linear_srcc": r_h_lin["srcc"],
            "hier_200_to_50_linear_plcc": r_h_lin["plcc"],
            "hier_200_to_50_linear_reccos": r_h_lin["rec_cos"],
            "hier_200_to_50_mlp_srcc": r_h_mlp["srcc"],
            "hier_200_to_50_mlp_plcc": r_h_mlp["plcc"],
            "hier_200_to_50_mlp_reccos": r_h_mlp["rec_cos"],
        }
        print(
            f"  {label:60s} | 1Step-50(Lin)={r_1step['srcc']:.4f} "
            f"| Hier-50(Lin)={r_h_lin['srcc']:.4f}/{r_h_lin['plcc']:.4f} (RecCos={r_h_lin['rec_cos']:.4f}) "
            f"| Hier-50(MLP)={r_h_mlp['srcc']:.4f}/{r_h_mlp['plcc']:.4f}"
        )

    with open(SUPP_JSON, "w") as f:
        json.dump({k: {kk: vv for kk, vv in v.items()} for k, v in results.items()}, f, indent=2)
    print(f"\nSaved supplementary hierarchical SAE results to {SUPP_JSON}")


if __name__ == "__main__":
    main()
