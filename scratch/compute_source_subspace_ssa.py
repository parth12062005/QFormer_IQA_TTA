#!/usr/bin/env python3
"""
Precomputes Source Feature Subspace Statistics for SSA (Subspace Alignment for Regression, ICLR 2025).
Extracts source feature statistics (mean, covariance, eigenvectors, eigenvalues, and output significance weights)
from EvalMI-50K source representations and the locked Q-Former regressor head.
Saves precomputed statistics to: /home/ovais/QFormer_IQA_TTA/scratch/evalmi_source_subspace_ssa.pt
"""

import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/scratch")
from train_eval_metanet_full3k_ae50_softmax import EVALMI_METAGATE_BUNDLE_PT, OUT_DIR

SAVE_PATH = "/home/ovais/QFormer_IQA_TTA/scratch/evalmi_source_subspace_ssa.pt"


class RegressorMM(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(768, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(512, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def main():
    print(f"[SSA-Init] Loading EvalMI source training features from {EVALMI_METAGATE_BUNDLE_PT}...", flush=True)
    b = torch.load(EVALMI_METAGATE_BUNDLE_PT, map_location="cpu", weights_only=False)
    td = b["train_data"]
    Z_s = td["v_qformer"].float()  # [800, 768]
    N_s, D = Z_s.shape
    print(f"[SSA-Init] Loaded Z_s: {N_s} samples, {D} dimensions", flush=True)

    # 1. Source Mean
    mu_s = Z_s.mean(dim=0)  # [768]

    # 2. SVD / PCA on Centered Source Features
    Z_c = Z_s - mu_s
    U, S, Vh = torch.linalg.svd(Z_c, full_matrices=False)
    # Variances / eigenvalues along principal components
    eigenvalues = (S ** 2) / (N_s - 1)  # [768]
    V_s = Vh.T  # [768, 768] columns are eigenvectors

    # 3. Regressor Output Sensitivity (Effective Linear Weight w_eff)
    qf_ckpt = os.path.join(OUT_DIR, "qformer_l10only_meanpool_seq.pth")
    sd = torch.load(qf_ckpt, map_location="cpu", weights_only=False)
    reg = RegressorMM()
    reg_sd = {k.replace("regressor_mm.net.", "net."): v for k, v in sd.items() if k.startswith("regressor_mm.net.")}
    reg.load_state_dict(reg_sd)
    reg.eval()

    Z_in = Z_s.clone().detach().requires_grad_(True)
    pred = reg(Z_in)
    pred.sum().backward()
    w_eff = Z_in.grad.mean(dim=0)  # [768]
    print(f"[SSA-Init] Computed effective regressor gradient: norm={w_eff.norm().item():.4f}", flush=True)

    # 4. Significant Subspace Dimension Weighting (K=32)
    K = 32
    V_s_K = V_s[:, :K]  # [768, K]
    lambda_K = eigenvalues[:K]  # [K]
    alpha_K = 1.0 + torch.abs(V_s_K.T @ w_eff)  # [K]

    stats = {
        "mu_s": mu_s,
        "V_s": V_s_K,
        "lambda_s": lambda_K,
        "alpha": alpha_K,
        "w_eff": w_eff,
        "K": K,
        "explained_var_ratio": (lambda_K.sum() / eigenvalues.sum()).item(),
    }
    torch.save(stats, SAVE_PATH)
    print(f"[SSA-Init] Successfully saved SSA statistics to {SAVE_PATH}!", flush=True)
    print(f"  - K = {K} dimensions")
    print(f"  - Explained Variance Ratio in top {K}: {stats['explained_var_ratio']*100:.2f}%")
    print(f"  - Dimension Weights (alpha) Range: [{alpha_K.min().item():.4f}, {alpha_K.max().item():.4f}]")


if __name__ == "__main__":
    main()
