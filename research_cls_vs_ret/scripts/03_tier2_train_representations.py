#!/usr/bin/env python3
"""
Tier 2: Controlled Representation Learning & Full Exps 1-5 Evaluation
======================================================================
Starting from identical frozen EVA-ViT-g/14 penultimate features (`v_vit_cls_1408`),
trains controlled 128D projection representations with ZERO leakage:
  - `C_cls_head`     : MLP(1408->512->128) trained with 7-class distortion Cross-Entropy
                       strictly on EvalMI-Cat images DISJOINT from Gal3000
  - `C_cls_ft_block` : Lightweight Residual Self-Attention Adapter on ViT+text before CE
                       (tests backbone-level adaptation vs frozen-backbone linear/MLP head)
  - `D_sev_mos`      : MLP(1408->512->128->1) trained with MSE + Pairwise Rank Margin on SupTrain MOS
  - `D_sev_cues`     : MLP(1408->512->128->1) trained jointly on SynArtifact num_cues + MOS
  - `E1_mos_naive`   : Naive MOS contrastive (|dMOS|<0.05 pos, |dMOS|>0.20 neg) + distance-rank
  - `E2_mos_deconf`  : Deconfounded MOS contrastive (prefers different-content positives &
                       same-content hard negatives) + distance-rank (plus eps/margin ablation)
  - `E3_mos_rich`    : Same `E2_mos_deconf` loss on `[v_vit_cls || v_vit_pstd]` (2816D)
  - `F1_joint_shared`: Shared 128D semantic InfoNCE + distortion CE + MOS-Ret
  - `F2_dual_space`  : Explicitly decoupled 128D `z_sem` (semantic/distortion) + 128D `z_qual`
                       (deconfounded perceptual quality) with cross-covariance orthogonality penalty

Evaluates EVERY learned representation across Exps 1-5 and compares head-to-head against
Tier 1 baselines (`v_eva_1024`, `v_vit_cls_1408`, `v_qformer_768`, `baseline_ae50`).
"""

import os
import sys
import json
import time
import copy
import random
import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

warnings.filterwarnings("ignore")

sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/research_cls_vs_ret/scripts")
from importlib import import_module
tier1 = import_module("02_tier1_probes_and_geometry")

DATA_DIR = "/home/ovais/QFormer_IQA_TTA/research_cls_vs_ret/data"
OUT_DIR = "/home/ovais/QFormer_IQA_TTA/research_cls_vs_ret/results"
CKPT_DIR = "/home/ovais/QFormer_IQA_TTA/research_cls_vs_ret/checkpoints"
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(CKPT_DIR, exist_ok=True)

SEED = 42


def set_seed(s=SEED):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


class MLPProjector(nn.Module):
    def __init__(self, in_dim=1408, hid_dim=512, out_dim=128, dropout=0.15):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hid_dim),
            nn.LayerNorm(hid_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hid_dim, out_dim),
        )

    def forward(self, x):
        z = self.net(x)
        return F.normalize(z, dim=-1)


class ResAdapterProjector(nn.Module):
    """Deeper trainable visual block modeling backbone fine-tuning effect on 1408D features."""
    def __init__(self, in_dim=1408, out_dim=128, dropout=0.15):
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, in_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(in_dim, in_dim),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, 512),
            nn.GELU(),
            nn.Linear(512, out_dim),
        )

    def forward(self, x):
        h = F.normalize(x + 0.3 * self.block(x), dim=-1)
        return F.normalize(self.head(h), dim=-1)


class DualSpaceProjector(nn.Module):
    """Decoupled Semantic/Distortion space (128D) + Perceptual-Quality space (128D)."""
    def __init__(self, in_dim=1408, hid_dim=512, out_dim=128, dropout=0.15):
        super().__init__()
        self.sem_enc = MLPProjector(in_dim, hid_dim, out_dim, dropout)
        self.qual_enc = MLPProjector(in_dim, hid_dim, out_dim, dropout)
        self.sem_to_t = nn.Linear(out_dim, 1024, bias=False)

    def forward(self, x):
        return self.sem_enc(x), self.qual_enc(x)


def mos_contrastive_and_rank_loss(z, y, sem_x=None, eps=0.05, margin=0.20, tau=0.10, deconfound=True, lam_rank=1.0):
    """
    Continuous quality-aware contrastive + distance-rank loss.
    When deconfound=True:
      - Positives (|dy| < eps) get weight proportional to exp(-cos_sem / 0.3) so same-quality
        different-content pairs anchor quality invariance.
      - Negatives (|dy| > margin) get weight proportional to exp(+cos_sem / 0.25) so visually
        similar content with degraded quality acts as hard negative.
    """
    B = z.size(0)
    eye = torch.eye(B, dtype=torch.bool, device=z.device)
    dy = torch.abs(y.unsqueeze(1) - y.unsqueeze(0))
    sim_z = torch.matmul(z, z.T) / tau

    pos_mask = (dy <= eps) & (~eye)
    neg_mask = (dy >= margin) & (~eye)

    if deconfound and sem_x is not None:
        sim_sem = torch.matmul(sem_x, sem_x.T).detach()
        w_pos = torch.exp(-sim_sem / 0.30) * pos_mask.float()
        w_neg = torch.exp(sim_sem / 0.25) * neg_mask.float()
    else:
        w_pos = pos_mask.float()
        w_neg = neg_mask.float()

    # For each anchor with >=1 positive and >=1 negative
    valid = (pos_mask.sum(dim=1) > 0) & (neg_mask.sum(dim=1) > 0)
    loss_con = torch.tensor(0.0, device=z.device)
    if valid.any():
        sv = sim_z[valid]
        pm = pos_mask[valid]
        wp = w_pos[valid]
        wp = wp / (wp.sum(dim=1, keepdim=True) + 1e-8)

        # LogSumExp over positives + weighted negatives
        neg_logits = sv.masked_fill(~neg_mask[valid], -1e9)
        pos_and_neg_max = torch.maximum(sv.masked_fill(~pm, -1e9).max(dim=1, keepdim=True)[0], neg_logits.max(dim=1, keepdim=True)[0]).detach()
        exp_neg = (torch.exp(neg_logits - pos_and_neg_max) * w_neg[valid]).sum(dim=1, keepdim=True)
        # Normalize weights on negatives to scale matched with count
        neg_scale = neg_mask[valid].float().sum(dim=1, keepdim=True) / (w_neg[valid].sum(dim=1, keepdim=True) + 1e-8)
        exp_neg = exp_neg * neg_scale

        exp_all = torch.exp(sv - pos_and_neg_max) * pm.float() + exp_neg
        log_prob = (sv - pos_and_neg_max) - torch.log(exp_all + 1e-8)
        loss_con = -(wp * log_prob).sum(dim=1).mean()

    # Continuous distance-to-|dMOS| SmoothL1 / Rank alignment across sampled pairs
    perm = torch.randperm(B, device=z.device)
    d_emb = torch.sqrt(torch.clamp(2.0 - 2.0 * (z * z[perm]).sum(dim=-1), min=1e-6))
    d_y = torch.abs(y - y[perm])
    # Rank order between distances and MOS differences across two shifts
    perm2 = torch.randperm(B, device=z.device)
    d_emb2 = torch.sqrt(torch.clamp(2.0 - 2.0 * (z * z[perm2]).sum(dim=-1), min=1e-6))
    d_y2 = torch.abs(y - y[perm2])
    sign = torch.sign(d_y - d_y2)
    mask_r = (sign != 0).float()
    loss_rank = (F.relu(0.05 - sign * (d_emb - d_emb2)) * mask_r).sum() / (mask_r.sum() + 1e-6)

    return loss_con + lam_rank * loss_rank


def pairwise_rank_loss(preds, targets, margin=0.03):
    dy = targets.unsqueeze(1) - targets.unsqueeze(0)
    dp = preds.unsqueeze(1) - preds.unsqueeze(0)
    sgn = torch.sign(dy)
    m = (sgn != 0).float()
    return (F.relu(margin - sgn * dp) * m).sum() / (m.sum() + 1e-6)


@torch.no_grad()
def encode_model(enc, x, device, batch_size=512, mode="single"):
    enc.eval()
    outs = []
    for i0 in range(0, len(x), batch_size):
        xb = x[i0:i0 + batch_size].to(device)
        if mode == "single":
            outs.append(enc(xb).cpu())
        elif mode == "dual":
            zs, zq = enc(xb)
            outs.append((zs.cpu(), zq.cpu()))
    if mode == "single":
        return torch.cat(outs, dim=0)
    zs = torch.cat([o[0] for o in outs], dim=0)
    zq = torch.cat([o[1] for o in outs], dim=0)
    return zs, zq


def train_variant_C(cat_pack, device, backbone_ft=False):
    """Variant C: Classification-oriented embedding trained strictly on Cat3k images disjoint from Gal3000."""
    set_seed(SEED)
    disj_mask = cat_pack["is_disjoint_gal3k"].numpy()
    role = cat_pack["split_role"].numpy()
    # Train only on disjoint train/val images (never touching Gal3000 or role==2 test!)
    tr_idx = np.where(disj_mask & (role == 0))[0]
    va_idx = np.where(disj_mask & (role == 1))[0]

    X = cat_pack["v_vit_cls"].float()
    y = cat_pack["label_cat"].long()

    enc = ResAdapterProjector(1408, 128).to(device) if backbone_ft else MLPProjector(1408, 512, 128).to(device)
    cls_head = nn.Linear(128, 7).to(device)
    opt = torch.optim.AdamW(list(enc.parameters()) + list(cls_head.parameters()), lr=1e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=80, eta_min=1e-5)

    best_f1, best_sd = -1.0, None
    X_tr, y_tr = X[tr_idx].to(device), y[tr_idx].to(device)
    X_va, y_va = X[va_idx].to(device), y[va_idx].numpy()

    for ep in range(1, 81):
        enc.train(); cls_head.train()
        perm = torch.randperm(len(X_tr), device=device)
        for i0 in range(0, len(X_tr), 128):
            idx = perm[i0:i0 + 128]
            opt.zero_grad()
            z = enc(X_tr[idx])
            logits = cls_head(z) * 10.0  # cosine classifier scaling
            loss = F.cross_entropy(logits, y_tr[idx])
            loss.backward()
            opt.step()
        sched.step()

        enc.eval(); cls_head.eval()
        with torch.no_grad():
            p_va = cls_head(enc(X_va)).argmax(dim=-1).cpu().numpy()
            f1_v = f1_score(y_va, p_va, average="macro")
            if f1_v > best_f1:
                best_f1 = f1_v
                best_sd = copy.deepcopy(enc.state_dict())

    enc.load_state_dict(best_sd)
    print(f"  [Variant {'C_cls_ft' if backbone_ft else 'C_cls_head'}] Val Macro-F1={best_f1:.4f} (disjoint n_tr={len(tr_idx)})", flush=True)
    return enc


def train_variant_D_mos(sup_pack, device):
    """Variant D1: Severity / Quality regression + ordinal rank embedding on EvalMI-SupTrain."""
    set_seed(SEED)
    role = sup_pack["split_role"].numpy()
    tr_idx, va_idx = np.where(role == 0)[0], np.where(role == 1)[0]
    X = sup_pack["v_vit_cls"].float()
    y = sup_pack["gt"].float()

    enc = MLPProjector(1408, 512, 128).to(device)
    reg = nn.Linear(128, 1).to(device)
    opt = torch.optim.AdamW(list(enc.parameters()) + list(reg.parameters()), lr=1e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=60, eta_min=1e-5)

    X_tr, y_tr = X[tr_idx].to(device), y[tr_idx].to(device)
    X_va, y_va = X[va_idx].to(device), y[va_idx].numpy()
    best_srcc, best_sd = -1.0, None

    for ep in range(1, 61):
        enc.train(); reg.train()
        perm = torch.randperm(len(X_tr), device=device)
        for i0 in range(0, len(X_tr), 256):
            idx = perm[i0:i0 + 256]
            opt.zero_grad()
            z = enc(X_tr[idx])
            pred = reg(z).squeeze(-1)
            loss = F.mse_loss(pred, y_tr[idx]) + 0.5 * pairwise_rank_loss(pred, y_tr[idx])
            loss.backward()
            opt.step()
        sched.step()
        enc.eval(); reg.eval()
        with torch.no_grad():
            pv = reg(enc(X_va)).squeeze(-1).cpu().numpy()
            sv = tier1.compute_rank_metrics(pv, y_va)["srcc"]
            if sv > best_srcc:
                best_srcc = sv
                best_sd = copy.deepcopy(enc.state_dict())

    enc.load_state_dict(best_sd)
    print(f"  [Variant D_sev_mos] Val SRCC={best_srcc:.4f}", flush=True)
    return enc


def train_variant_D_cues(syn_pack, device):
    """Variant D2: Artifact-severity embedding trained on SynArtifact num_cues + MOS."""
    set_seed(SEED)
    role = syn_pack["split_role"].numpy()
    tr_idx, va_idx = np.where(role == 0)[0], np.where(role == 1)[0]
    X = syn_pack["v_vit_cls"].float()
    cues = syn_pack["num_cues"].float() / 9.0
    mos = syn_pack["gt"].float()

    enc = MLPProjector(1408, 512, 128).to(device)
    h_cues = nn.Linear(128, 1).to(device)
    h_mos = nn.Linear(128, 1).to(device)
    opt = torch.optim.AdamW(list(enc.parameters()) + list(h_cues.parameters()) + list(h_mos.parameters()), lr=1e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=80, eta_min=1e-5)

    X_tr, c_tr, m_tr = X[tr_idx].to(device), cues[tr_idx].to(device), mos[tr_idx].to(device)
    X_va, c_va = X[va_idx].to(device), cues[va_idx].numpy()
    best_s, best_sd = -1.0, None
    for ep in range(1, 81):
        enc.train(); h_cues.train(); h_mos.train()
        perm = torch.randperm(len(X_tr), device=device)
        for i0 in range(0, len(X_tr), 128):
            idx = perm[i0:i0 + 128]
            opt.zero_grad()
            z = enc(X_tr[idx])
            pc = h_cues(z).squeeze(-1)
            pm = h_mos(z).squeeze(-1)
            loss = (
                F.mse_loss(pc, c_tr[idx]) + 0.5 * pairwise_rank_loss(pc, c_tr[idx])
                + 0.5 * F.mse_loss(pm, m_tr[idx]) + 0.5 * pairwise_rank_loss(pm, m_tr[idx])
            )
            loss.backward()
            opt.step()
        sched.step()
        enc.eval(); h_cues.eval()
        with torch.no_grad():
            sv = tier1.compute_rank_metrics(h_cues(enc(X_va)).squeeze(-1).cpu().numpy(), c_va)["srcc"]
            if sv > best_s:
                best_s = sv
                best_sd = copy.deepcopy(enc.state_dict())
    enc.load_state_dict(best_sd)
    print(f"  [Variant D_sev_cues] SynArtifact Val Cues SRCC={best_s:.4f}", flush=True)
    return enc


def train_variant_E(sup_pack, gal_ref_for_val, device, eps=0.05, margin=0.20, deconfound=True, use_rich=False, name="E"):
    """Variant E: MOS-aware contrastive retrieval embedding on disjoint EvalMI-SupTrain."""
    set_seed(SEED)
    role = sup_pack["split_role"].numpy()
    tr_idx, va_idx = np.where(role == 0)[0], np.where(role == 1)[0]

    X = torch.cat([sup_pack["v_vit_cls"].float(), sup_pack["v_vit_pstd"].float()], dim=-1) if use_rich else sup_pack["v_vit_cls"].float()
    X = F.normalize(X, dim=-1)
    S_sem = F.normalize(sup_pack["v_eva"].float(), dim=-1)  # EVA-CLIP semantic similarity for deconfounding
    y = sup_pack["gt"].float()

    in_dim = X.shape[1]
    enc = MLPProjector(in_dim, 512, 128).to(device)
    opt = torch.optim.AdamW(enc.parameters(), lr=1e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=70, eta_min=1e-5)

    X_tr, S_tr, y_tr = X[tr_idx].to(device), S_sem[tr_idx].to(device), y[tr_idx].to(device)
    X_va, y_va = X[va_idx].to(device), y[va_idx].to(device)

    best_srcc, best_sd = -1.0, None
    for ep in range(1, 71):
        enc.train()
        perm = torch.randperm(len(X_tr), device=device)
        for i0 in range(0, len(X_tr), 256):
            idx = perm[i0:i0 + 256]
            if len(idx) < 32:
                continue
            opt.zero_grad()
            z = enc(X_tr[idx])
            loss = mos_contrastive_and_rank_loss(
                z, y_tr[idx], sem_x=S_tr[idx], eps=eps, margin=margin, tau=0.10, deconfound=deconfound, lam_rank=1.0
            )
            loss.backward()
            opt.step()
        sched.step()

        if ep % 5 == 0 or ep >= 60:
            enc.eval()
            with torch.no_grad():
                # Validate retrieval on EvalMI-SupVal querying EvalMI-SupTrain (zero overlap with Gal3000/test!)
                z_tr = F.normalize(enc(X_tr[:2000]), dim=-1)
                z_va = F.normalize(enc(X_va), dim=-1)
                w = F.softmax(torch.matmul(z_va, z_tr.T) / 0.05, dim=-1)
                y_pred = torch.matmul(w, y_tr[:2000]).cpu().numpy()
                sv = tier1.compute_rank_metrics(y_pred, y_va.cpu().numpy())["srcc"]
                if sv > best_srcc:
                    best_srcc = sv
                    best_sd = copy.deepcopy(enc.state_dict())

    enc.load_state_dict(best_sd)
    print(f"  [Variant {name}] SupVal Retrieval SRCC={best_srcc:.4f} (eps={eps}, margin={margin}, deconf={deconfound})", flush=True)
    return enc


def train_variant_F(sup_pack, cat_pack, device, dual=False):
    """Variant F1 (Shared Joint) and F2 (Decoupled Dual Semantic + Quality Subspaces)."""
    set_seed(SEED)
    role_sup = sup_pack["split_role"].numpy()
    tr_s, va_s = np.where(role_sup == 0)[0], np.where(role_sup == 1)[0]
    X_s = sup_pack["v_vit_cls"].float()
    T_s = sup_pack["t_eva"].float()
    V_eva_s = sup_pack["v_eva"].float()
    y_s = sup_pack["gt"].float()

    # Disjoint distortion category supervision
    disj = cat_pack["is_disjoint_gal3k"].numpy()
    role_c = cat_pack["split_role"].numpy()
    tr_c = np.where(disj & (role_c == 0))[0]
    X_c = cat_pack["v_vit_cls"].float()[tr_c].to(device)
    y_c = cat_pack["label_cat"].long()[tr_c].to(device)

    X_s_tr, T_s_tr, V_s_tr, y_s_tr = X_s[tr_s].to(device), T_s[tr_s].to(device), V_eva_s[tr_s].to(device), y_s[tr_s].to(device)
    X_s_va, y_s_va = X_s[va_s].to(device), y_s[va_s].to(device)

    if not dual:
        enc = MLPProjector(1408, 512, 128).to(device)
        head_t = nn.Linear(128, 1024, bias=False).to(device)
        head_c = nn.Linear(128, 7).to(device)
        opt = torch.optim.AdamW(list(enc.parameters()) + list(head_t.parameters()) + list(head_c.parameters()), lr=1e-3, weight_decay=1e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=70, eta_min=1e-5)
        best_srcc, best_sd = -1.0, None
        for ep in range(1, 71):
            enc.train(); head_t.train(); head_c.train()
            perm = torch.randperm(len(X_s_tr), device=device)
            for i0 in range(0, len(X_s_tr), 256):
                idx = perm[i0:i0 + 256]
                if len(idx) < 32:
                    continue
                opt.zero_grad()
                z = enc(X_s_tr[idx])
                # 1. Semantic InfoNCE to EVA-CLIP text prompt embedding
                zp_t = F.normalize(head_t(z), dim=-1)
                logits_itc = torch.matmul(zp_t, T_s_tr[idx].T) / 0.07
                lbl = torch.arange(len(idx), device=device)
                l_sem = 0.5 * (F.cross_entropy(logits_itc, lbl) + F.cross_entropy(logits_itc.T, lbl))
                # 2. MOS-aware contrastive
                l_qual = mos_contrastive_and_rank_loss(z, y_s_tr[idx], sem_x=V_s_tr[idx], eps=0.05, margin=0.20, deconfound=True)
                # 3. Distortion CE on disjoint Cat3k batch
                ic = torch.randint(0, len(X_c), (128,), device=device)
                l_cls = F.cross_entropy(head_c(enc(X_c[ic])) * 10.0, y_c[ic])

                loss = l_qual + 0.30 * l_sem + 0.30 * l_cls
                loss.backward()
                opt.step()
            sched.step()
            if ep % 5 == 0 or ep >= 60:
                enc.eval()
                with torch.no_grad():
                    z_tr = enc(X_s_tr[:2000])
                    z_va = enc(X_s_va)
                    w = F.softmax(torch.matmul(z_va, z_tr.T) / 0.05, dim=-1)
                    sv = tier1.compute_rank_metrics(torch.matmul(w, y_s_tr[:2000]).cpu().numpy(), y_s_va.cpu().numpy())["srcc"]
                    if sv > best_srcc:
                        best_srcc = sv
                        best_sd = copy.deepcopy(enc.state_dict())
        enc.load_state_dict(best_sd)
        print(f"  [Variant F1_joint_shared] SupVal Retrieval SRCC={best_srcc:.4f}", flush=True)
        return enc
    else:
        enc = DualSpaceProjector(1408, 512, 128).to(device)
        head_c = nn.Linear(128, 7).to(device)
        opt = torch.optim.AdamW(list(enc.parameters()) + list(head_c.parameters()), lr=1e-3, weight_decay=1e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=70, eta_min=1e-5)
        best_srcc, best_sd = -1.0, None
        for ep in range(1, 71):
            enc.train(); head_c.train()
            perm = torch.randperm(len(X_s_tr), device=device)
            for i0 in range(0, len(X_s_tr), 256):
                idx = perm[i0:i0 + 256]
                if len(idx) < 32:
                    continue
                opt.zero_grad()
                z_sem, z_qual = enc(X_s_tr[idx])
                # 1. Semantic subspace -> prompt InfoNCE + distortion CE
                zp_t = F.normalize(enc.sem_to_t(z_sem), dim=-1)
                logits_itc = torch.matmul(zp_t, T_s_tr[idx].T) / 0.07
                lbl = torch.arange(len(idx), device=device)
                l_sem = 0.5 * (F.cross_entropy(logits_itc, lbl) + F.cross_entropy(logits_itc.T, lbl))
                ic = torch.randint(0, len(X_c), (128,), device=device)
                zc_sem, _ = enc(X_c[ic])
                l_cls = F.cross_entropy(head_c(zc_sem) * 10.0, y_c[ic])

                # 2. Quality subspace -> deconfounded MOS contrastive
                l_qual = mos_contrastive_and_rank_loss(z_qual, y_s_tr[idx], sem_x=V_s_tr[idx], eps=0.05, margin=0.20, deconfound=True)

                # 3. Cross-covariance orthogonality penalty between semantic and quality spaces
                zs_c = z_sem - z_sem.mean(dim=0, keepdim=True)
                zq_c = z_qual - z_qual.mean(dim=0, keepdim=True)
                C_cross = torch.matmul(zs_c.T, zq_c) / float(len(idx))
                l_orth = (C_cross ** 2).sum()

                loss = l_qual + 0.50 * l_sem + 0.30 * l_cls + 0.50 * l_orth
                loss.backward()
                opt.step()
            sched.step()
            if ep % 5 == 0 or ep >= 60:
                enc.eval()
                with torch.no_grad():
                    _, zq_tr = enc(X_s_tr[:2000])
                    _, zq_va = enc(X_s_va)
                    w = F.softmax(torch.matmul(zq_va, zq_tr.T) / 0.05, dim=-1)
                    sv = tier1.compute_rank_metrics(torch.matmul(w, y_s_tr[:2000]).cpu().numpy(), y_s_va.cpu().numpy())["srcc"]
                    if sv > best_srcc:
                        best_srcc = sv
                        best_sd = copy.deepcopy(enc.state_dict())
        enc.load_state_dict(best_sd)
        print(f"  [Variant F2_dual_space] SupVal Qual Retrieval SRCC={best_srcc:.4f}", flush=True)
        return enc


def main():
    t0 = time.time()
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Tier 2 Training & Exps 1-5 Evaluation] device={device}", flush=True)

    cat_pack = torch.load(os.path.join(DATA_DIR, "split_evalmi_cat3000.pt"), map_location="cpu", weights_only=False)
    gal_pack = torch.load(os.path.join(DATA_DIR, "split_evalmi_gal3000.pt"), map_location="cpu", weights_only=False)
    sup_pack = torch.load(os.path.join(DATA_DIR, "split_evalmi_sup_train.pt"), map_location="cpu", weights_only=False)
    syn_pack = torch.load(os.path.join(DATA_DIR, "split_synartifact.pt"), map_location="cpu", weights_only=False)
    eval_packed = torch.load(os.path.join(DATA_DIR, "eval_splits_packed.pt"), map_location="cpu", weights_only=False)
    dist_packed = torch.load(os.path.join(DATA_DIR, "ttaiqa_dist_pairs_packed.pt"), map_location="cpu", weights_only=False)

    # 1. Train all Tier 2 models strictly on zero-leakage training splits
    models = {
        "C_cls_head": train_variant_C(cat_pack, device, backbone_ft=False),
        "C_cls_ft": train_variant_C(cat_pack, device, backbone_ft=True),
        "D_sev_mos": train_variant_D_mos(sup_pack, device),
        "D_sev_cues": train_variant_D_cues(syn_pack, device),
        "E1_mos_naive": train_variant_E(sup_pack, None, device, eps=0.05, margin=0.20, deconfound=False, use_rich=False, name="E1_mos_naive"),
        "E2_mos_deconf": train_variant_E(sup_pack, None, device, eps=0.05, margin=0.20, deconfound=True, use_rich=False, name="E2_mos_deconf"),
        "E2_eps03_m25": train_variant_E(sup_pack, None, device, eps=0.03, margin=0.25, deconfound=True, use_rich=False, name="E2_eps03_m25"),
        "E2_eps10_m15": train_variant_E(sup_pack, None, device, eps=0.10, margin=0.15, deconfound=True, use_rich=False, name="E2_eps10_m15"),
        "E3_mos_rich2816": train_variant_E(sup_pack, None, device, eps=0.05, margin=0.20, deconfound=True, use_rich=True, name="E3_mos_rich2816"),
        "F1_joint_shared": train_variant_F(sup_pack, cat_pack, device, dual=False),
        "F2_dual_space": train_variant_F(sup_pack, cat_pack, device, dual=True),
    }

    # Save checkpoints cleanly
    torch.save({k: m.state_dict() for k, m in models.items()}, os.path.join(CKPT_DIR, "tier2_learned_projectors.pt"))

    # Helper to embed any pack across all learned variants + Tier 1 references
    def compute_learned_dict(pack, is_dist_sub=False):
        X1408 = pack["v_vit_cls"].float()
        Xrich = F.normalize(torch.cat([pack["v_vit_cls"].float(), pack["v_vit_pstd"].float()], dim=-1), dim=-1)
        out = {
            "v_eva_1024": F.normalize(pack["v_eva"].float(), dim=-1),
            "v_vit_cls_1408": F.normalize(X1408, dim=-1),
            "v_qformer_768": F.normalize(pack["v_qformer"].float(), dim=-1),
        }
        for name, m in models.items():
            if name == "E3_mos_rich2816":
                out[name] = encode_model(m, Xrich, device, mode="single")
            elif name == "F2_dual_space":
                zs, zq = encode_model(m, X1408, device, mode="dual")
                out["F2_dual_sem"] = zs
                out["F2_dual_qual"] = zq
                out["F2_dual_concat"] = F.normalize(torch.cat([0.3 * zs, 0.7 * zq], dim=-1), dim=-1)
            else:
                out[name] = encode_model(m, X1408, device, mode="single")
        return out

    emb_gal = compute_learned_dict(gal_pack)
    emb_cat = compute_learned_dict(cat_pack)
    emb_sup = compute_learned_dict(sup_pack)
    emb_syn = compute_learned_dict(syn_pack)
    emb_eval = {sp: compute_learned_dict(eval_packed[sp]) for sp in ["evalmi_val_800", "aghi_800", "a20k_1320", "a3k_800", "qeval_500", "hpd_800"]}
    emb_dist = {}
    for sp in ("evalmi_val_800", "aghi_800", "a20k_1320"):
        emb_dist[sp] = {
            "low": compute_learned_dict(dist_packed[sp]["low"], is_dist_sub=True),
            "high": compute_learned_dict(dist_packed[sp]["high"], is_dist_sub=True),
            "valid_idx": dist_packed[sp]["valid_idx"],
            "dist_type": dist_packed[sp]["dist_type"],
        }

    # Save precomputed learned embeddings for Tier 3 integration too
    torch.save({
        "gal": emb_gal,
        "eval": emb_eval,
    }, os.path.join(DATA_DIR, "tier2_learned_eval_embeddings.pt"))

    tier2_reps = [
        "v_eva_1024", "v_vit_cls_1408", "v_qformer_768",
        "C_cls_head", "C_cls_ft", "D_sev_mos", "D_sev_cues",
        "E1_mos_naive", "E2_mos_deconf", "E2_eps03_m25", "E2_eps10_m15", "E3_mos_rich2816",
        "F1_joint_shared", "F2_dual_sem", "F2_dual_qual", "F2_dual_concat",
    ]

    # 2. Evaluate Exps 1-5 on all Tier 2 + baseline embeddings
    print("\n=== [Tier 2 Exp 1 & Exp 2] Probes Across Learned Embeddings ===", flush=True)
    probe_rows = []
    role_cat = cat_pack["split_role"].numpy()
    y_cat = cat_pack["label_cat"].numpy()
    tr_c, va_c, te_c = (role_cat == 0), (role_cat == 1), (role_cat == 2)
    te_c_disj = te_c & cat_pack["is_disjoint_gal3k"].numpy()

    role_syn = syn_pack["split_role"].numpy()
    tr_syn, va_syn = (role_syn == 0), (role_syn == 1)
    y_syn_cues = syn_pack["num_cues"].numpy()
    y_syn_bin = syn_pack["has_artifact"].numpy()

    role_sup = sup_pack["split_role"].numpy()
    tr_s, va_s = (role_sup == 0), (role_sup == 1)
    y_s = sup_pack["gt"].numpy()

    for rep in tier2_reps:
        Xc = emb_cat[rep].numpy()
        clf = LogisticRegression(C=10.0, max_iter=1000, random_state=SEED).fit(Xc[tr_c], y_cat[tr_c])
        p_te = clf.predict(Xc[te_c])
        cat_acc = accuracy_score(y_cat[te_c], p_te)
        cat_f1 = f1_score(y_cat[te_c], p_te, average="macro")
        cat_disj_acc = accuracy_score(y_cat[te_c_disj], clf.predict(Xc[te_c_disj]))

        Xsyn = emb_syn[rep].numpy()
        syn_auc = roc_auc_score(y_syn_bin[va_syn], LogisticRegression(C=1.0, max_iter=1000, random_state=SEED).fit(Xsyn[tr_syn], y_syn_bin[tr_syn]).predict_proba(Xsyn[va_syn])[:, 1])
        cues_srcc = tier1.compute_rank_metrics(Ridge(alpha=1.0, random_state=SEED).fit(Xsyn[tr_syn], y_syn_cues[tr_syn]).predict(Xsyn[va_syn]), y_syn_cues[va_syn])["srcc"]

        # MOS linear probe on SupTrain -> OOD
        Xs = emb_sup[rep].numpy()
        reg_m = Ridge(alpha=1.0, random_state=SEED).fit(Xs[tr_s], y_s[tr_s])
        ev_srccs = {}
        for sp_k in ("evalmi_val_800", "aghi_800", "a20k_1320", "a3k_800", "qeval_500"):
            ev_srccs[sp_k] = round(tier1.compute_rank_metrics(reg_m.predict(emb_eval[sp_k][rep].numpy()), eval_packed[sp_k]["gt"].numpy())["srcc"], 4)

        # Synthetic 3-class blur/noise/jpeg probe
        clf_d = LogisticRegression(C=10.0, max_iter=1000, random_state=SEED).fit(
            emb_dist["evalmi_val_800"]["high"][rep].numpy(), emb_dist["evalmi_val_800"]["dist_type"].numpy()
        )
        synth3_a20k = accuracy_score(emb_dist["a20k_1320"]["dist_type"].numpy(), clf_d.predict(emb_dist["a20k_1320"]["high"][rep].numpy()))

        probe_rows.append({
            "rep": rep,
            "cat7_lp_acc": round(cat_acc, 4),
            "cat7_lp_f1": round(cat_f1, 4),
            "cat7_disjoint_acc": round(cat_disj_acc, 4),
            "syn_art_auc": round(syn_auc, 4),
            "syn_cues_srcc": round(cues_srcc, 4),
            "synth3_a20k_acc": round(synth3_a20k, 4),
            **{f"probe_{k}": v for k, v in ev_srccs.items()},
        })
        print(f"  {rep:<16s} | Cat7Acc={cat_acc:.4f} (Disj={cat_disj_acc:.4f}) | SynCues={cues_srcc:.4f} | Synth3={synth3_a20k:.4f} | Probe AGHI={ev_srccs['aghi_800']:.4f} A20K={ev_srccs['a20k_1320']:.4f} QEval={ev_srccs['qeval_500']:.4f}", flush=True)

    pd.DataFrame(probe_rows).to_csv(os.path.join(OUT_DIR, "tier2_exp1_2_probes.csv"), index=False)

    # 3. Exp 3 Retrieval Audit on Gal3000
    print("\n=== [Tier 2 Exp 3] Reference-Bank Retrieval Audit (Gal3000) ===", flush=True)
    ret_rows = []
    g_mos = gal_pack["gt"].float()
    g_sem = gal_pack["t_eva"].float()

    for sp_k in ["evalmi_val_800", "aghi_800", "a20k_1320", "a3k_800", "qeval_500", "hpd_800"]:
        sp = eval_packed[sp_k]
        q_mos = sp["gt"].float()
        q_sem = sp["t_eva"].float()
        for rep in tier2_reps:
            Q = emb_eval[sp_k][rep]
            G = emb_gal[rep]
            m = tier1.compute_retrieval_metrics(Q, G, g_mos, q_mos, q_sem=q_sem, g_sem=g_sem, tau=0.03)
            r = {"dataset": sp_k, "rep": rep, **m}
            if sp_k == "hpd_800":
                w_sm = F.softmax(torch.matmul(Q, G.T) / 0.03, dim=-1)
                y_sm = torch.matmul(w_sm, g_mos).numpy()
                r["hpd_sm_pair_acc"] = round(tier1.eval_hpd_pair_acc(eval_packed["hpd_pairs_df"], sp["image_name"], sp["prompt"], y_sm), 2)
            ret_rows.append(r)

    df_ret = pd.DataFrame(ret_rows)
    df_ret.to_csv(os.path.join(OUT_DIR, "tier2_exp3_retrieval.csv"), index=False)
    piv = df_ret.pivot(index="rep", columns="dataset", values="sm_srcc").loc[tier2_reps]
    print("\n--- Tier 2 Softmax Retrieval SRCC Summary (tau=0.03 on Gal3000) ---")
    print(piv[["evalmi_val_800", "aghi_800", "a20k_1320", "a3k_800", "qeval_500", "hpd_800"]].to_string(), flush=True)

    # 4. Exp 4 & Exp 5 Geometry + Semantic-vs-Perceptual Disentanglement
    print("\n=== [Tier 2 Exp 4 & Exp 5] Disentanglement & Geometry ===", flush=True)
    geom_rows = []
    rng = np.random.RandomState(SEED)
    for rep in tier2_reps:
        # Ctrl A
        cl_lo, cl_hi, fr_lh, l2_lh = [], [], [], []
        for sp_k in ("evalmi_val_800", "aghi_800", "a20k_1320"):
            vi = emb_dist[sp_k]["valid_idx"]
            Zc = emb_eval[sp_k][rep][vi]
            Zlo = emb_dist[sp_k]["low"][rep]
            Zhi = emb_dist[sp_k]["high"][rep]
            c1, c2 = (Zc * Zlo).sum(dim=-1), (Zc * Zhi).sum(dim=-1)
            cl_lo.append(c1.mean().item()); cl_hi.append(c2.mean().item())
            fr_lh.append((c1 > c2).float().mean().item())
            l2_lh.append(torch.norm(Zlo - Zhi, dim=-1).mean().item())

        # Ctrl B on AGHI-QA
        sp = eval_packed["aghi_800"]
        Z = emb_eval["aghi_800"][rep]
        gts = sp["gt"].numpy()
        prompts = sp["prompt"]
        sim_m = torch.matmul(Z, Z.T).numpy()
        dist_m = np.sqrt(np.clip(2.0 - 2.0 * sim_m, 0.0, 4.0))
        p_grp = {}
        for idx_i, pr in enumerate(prompts):
            p_grp.setdefault(pr.strip(), []).append(idx_i)
        same_p, intr_d, intr_m = [], [], []
        for pr, idxs in p_grp.items():
            if len(idxs) >= 4:
                for a in range(len(idxs)):
                    for b in range(a + 1, len(idxs)):
                        same_p.append(sim_m[idxs[a], idxs[b]])
                        intr_d.append(dist_m[idxs[a], idxs[b]])
                        intr_m.append(abs(gts[idxs[a]] - gts[idxs[b]]))
        cross_sm = []
        for _ in range(5000):
            ia, ib = rng.randint(0, len(gts), size=2)
            if ia != ib and prompts[ia].strip() != prompts[ib].strip() and abs(gts[ia] - gts[ib]) < 0.03:
                cross_sm.append(sim_m[ia, ib])

        # Exp 5 Geometry on EvalMI-Val & AGHI
        Zev = emb_eval["evalmi_val_800"][rep].numpy()
        Zev_c = Zev - Zev.mean(axis=0, keepdims=True)
        s = np.linalg.svd(Zev_c, compute_uv=False)
        p = (s ** 2) / (np.sum(s ** 2) + 1e-12)
        p = p[p > 1e-12]
        eff_rank = float(np.exp(-np.sum(p * np.log(p))))
        sim_ev = np.matmul(Zev, Zev.T)
        aniso = float(sim_ev[~np.eye(len(Zev), dtype=bool)].mean())

        ia = rng.randint(0, len(Zev), size=10000); ib = rng.randint(0, len(Zev), size=10000)
        m_ne = ia != ib; ia, ib = ia[m_ne], ib[m_ne]
        gt_ev = eval_packed["evalmi_val_800"]["gt"].numpy()
        d_ev = np.sqrt(np.clip(2.0 - 2.0 * sim_ev[ia, ib], 0.0, 4.0))
        dmos_srcc_ev = float(tier1.spearmanr(d_ev, np.abs(gt_ev[ia] - gt_ev[ib]))[0])

        geom_rows.append({
            "rep": rep,
            "ctrlA_frac_L_gt_H": round(float(np.mean(fr_lh)), 4),
            "ctrlA_l2_L_H": round(float(np.mean(l2_lh)), 4),
            "ctrlB_aghi_sameP_cos": round(float(np.mean(same_p)), 4),
            "ctrlB_aghi_crossSameMOS_cos": round(float(np.mean(cross_sm)), 4),
            "ctrlB_semantic_gap": round(float(np.mean(same_p) - np.mean(cross_sm)), 4),
            "ctrlB_intraprompt_dMOS_srcc": round(float(tier1.spearmanr(intr_d, intr_m)[0]), 4),
            "aniso_evalmi": round(aniso, 4),
            "eff_rank_evalmi": round(eff_rank, 2),
            "dist_vs_dMOS_srcc_evalmi": round(dmos_srcc_ev, 4),
        })
        print(
            f"  {rep:<16s} | EffRank={eff_rank:>5.1f} Aniso={aniso:.3f} | SemanticGap={geom_rows[-1]['ctrlB_semantic_gap']:+.4f} | "
            f"IntraP_dMOS={geom_rows[-1]['ctrlB_intraprompt_dMOS_srcc']:.4f} | Dist~dMOS(EvalMI)={dmos_srcc_ev:.4f}",
            flush=True,
        )

    pd.DataFrame(geom_rows).to_csv(os.path.join(OUT_DIR, "tier2_exp4_5_geom_disentangle.csv"), index=False)
    print(f"\nTIER 2 COMPLETE in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
