#!/home/ovais/miniconda/envs/qwen_vl/bin/python
"""
Step 1 & Step 2 Controlled Experiment: Layer-9 vs Layer-8 Aspect-Aligned Q-Former (2026)
======================================================================================
Implements and benchmarks Step 1 (Target Standardization + Multi-Objective Alignment Loss)
and Step 2 (Aspect Query Init + Pre-LN Self-Attn + QK-Norm Cross-Attn + Graduated MLPs +
Zero-Init Tanh Bridge + 2-Stage LP-FT with LLRD & EMA) against locked M3_L10_SubspaceGate.

Splits (exact caches from diagnose_l10_sae50_protocol.py & run_prompt_attn128_ood800_2026.py):
  Train-9000 -> ID-ZeroCoT-Val (1000), AGHI-QA (800), AGIQA-20K (800), Q-Eval (800).

Models benchmarked:
  0. M3_L10_SubspaceGate_4x8_SAE50 (locked checkpoint + locked align_head128.pt)
  1. S1_L9_MHA_Std50 (Step 1 standardization & loss upgrade on read-only layer[9])
  2. S2_L9_QKNorm_MLP_TanhBridge_LPFT (Full Step 2 + LP-FT on layer[9])
  3. S2_L8_CrossAttn_LPFT (Full Step 2 + LP-FT control on layer[8], True Visual Cross-Attn)
"""

import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import gc
import math
import time
import copy
import random
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from scipy.stats import spearmanr, pearsonr
from lavis.models import load_model_and_preprocess

# ==============================================================================
# 0. CONFIG & PATHS
# ==============================================================================
SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
QFORMER_DIM = 768
DIM_Z = 50
DIM_ALIGN = 128
TTA_STEPS = (0, 1, 3, 5, 10, 15)

BASE_DIR = "/home/ovais/QFormer_IQA_TTA/checkpoints/master_ablations_2026/l10_base_correction_zerocot"
CACHE_PT = os.path.join(BASE_DIR, "zerocot_evaclip_prompt_cache.pt")

M3_CKPT_PATH = "/home/ovais/QFormer_IQA_TTA/checkpoints/master_ablations_2026/l10_linear_subspace_confgate/M3_L10_SubspaceGate_4x8_SAE50.pt"
LOCKED_ALIGNHEAD128_CKPT = "/home/ovais/QFormer_IQA_TTA/checkpoints/master_ablations_2026/l10_alignhead128_ood800/align_head128.pt"

OUT_DIR = "/home/ovais/QFormer_IQA_TTA/checkpoints/master_ablations_2026/step1_step2_l8_l9_protocol"
os.makedirs(OUT_DIR, exist_ok=True)
SUMMARY_CSV = os.path.join(OUT_DIR, "summary.csv")
TRAJ_CSV = os.path.join(OUT_DIR, "trajectories.csv")
DIAG_CSV = os.path.join(OUT_DIR, "diagnostics.csv")

EVALMI_TRAIN_CSV = "/home/ovais/QFormer_IQA_TTA/Evalmi_new/evalmi_train_full_gen_responses_PT1.csv"
NOCOT_QWEN_CSV = "/home/ovais/QFormer_IQA_TTA/checkpoints/evalmi_train_32k_zero_cot/evalmi_train_32k_prompted_Qwen3-VL-8B.csv"
NOCOT_EVACLIP_32K_PT = "/home/ovais/QFormer_IQA_TTA/checkpoints/linear50_nocot_qwen3vl_attnpool_layer10_seed42/evalmi_32k_nocot_qwen3vl_evaclip1024.pt"

TRAIN10K_VIT_PT = "/home/ovais/QFormer_IQA_TTA/scratch/evalmi_train_10k_seed42_vit_cache.pt"
CROSS3_VIT_PT = "/home/ovais/QFormer_IQA_TTA/scratch/cross3_vit_cache.pt"
NOCOT_CROSS_DIR = "/home/ovais/QFormer_IQA_TTA/checkpoints/cross_dataset_4desc_nocot"

OOD_SPECS = [
    ("AGHI-QA (800)", os.path.join(NOCOT_CROSS_DIR, "AGHI-QA_800_nocot_4desc.csv")),
    ("AGIQA-20K (800)", os.path.join(NOCOT_CROSS_DIR, "A20K_800_nocot_4desc.csv")),
    ("Q-Eval (800)", os.path.join(NOCOT_CROSS_DIR, "Q-Eval_800_nocot_4desc.csv")),
]
EVAL_NAMES = ["ID-ZeroCoT-Val (1000)", "AGHI-QA (800)", "AGIQA-20K (800)", "Q-Eval (800)"]
ASPECT_NAMES = ["Technical", "Aesthetics", "Naturalness", "Defects"]
ASPECT_RUBRICS = [
    "Technical Quality: image sharpness, focus, blur, noise, compression, and rendering clarity",
    "Aesthetics: visual composition, framing, lighting, color harmony, contrast, and appeal",
    "Naturalness: physical plausibility, realistic textures, coherent lighting, and natural anatomy",
    "Generated Defects: AI distortions, warped geometry, malformed hands or faces, and synthetic artifacts",
]


def set_seed(s: int = SEED):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def compute_srcc_plcc(pred, gt) -> Tuple[float, float]:
    p = np.asarray(pred, dtype=np.float64).ravel()
    g = np.asarray(gt, dtype=np.float64).ravel()
    if len(p) < 2 or np.std(p) < 1e-12 or np.std(g) < 1e-12:
        return 0.0, 0.0
    sr, _ = spearmanr(p, g)
    pl, _ = pearsonr(p, g)
    return float(0.0 if np.isnan(sr) else sr), float(0.0 if np.isnan(pl) else pl)


def pairwise_rank_loss(pred: torch.Tensor, gt: torch.Tensor, margin: float = 0.03) -> torch.Tensor:
    diff_g = gt.unsqueeze(1) - gt.unsqueeze(0)
    mask = (diff_g > 0.03).float()
    denom = mask.sum()
    if denom < 1.0:
        return pred.sum() * 0.0
    diff_p = pred.unsqueeze(1) - pred.unsqueeze(0)
    return (F.relu(margin - diff_p) * mask).sum() / (denom + 1e-6)


def mos_loss_fn(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    return F.mse_loss(pred, gt) + 0.50 * pairwise_rank_loss(pred, gt)


# ==============================================================================
# 1. DIAGNOSTIC GEOMETRY METRICS (RankMe, Unbiased CKA, Attn Geometry)
# ==============================================================================
@torch.no_grad()
def rankme(Z: torch.Tensor) -> float:
    Zf = Z.float().to(DEVICE)
    Zf = Zf - Zf.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(Zf)
    p = s / (s.sum() + 1e-12)
    p = p[p > 1e-12]
    return float(torch.exp(-(p * torch.log(p)).sum()).item())


def unbiased_hsic1(K: torch.Tensor, L: torch.Tensor) -> float:
    n = K.size(0)
    if n < 4:
        return 0.0
    K = K.clone()
    L = L.clone()
    K.fill_diagonal_(0.0)
    L.fill_diagonal_(0.0)
    kl = (K * L).sum()
    k1 = K.sum()
    l1 = L.sum()
    k_row = K.sum(dim=1)
    l_row = L.sum(dim=1)
    term = kl + (k1 * l1) / ((n - 1) * (n - 2)) - 2.0 * (k_row * l_row).sum() / (n - 2)
    return float((term / (n * (n - 3))).item())


@torch.no_grad()
def unbiased_linear_cka(X: torch.Tensor, Y: torch.Tensor, batch_size: int = 250) -> float:
    Xf = X.float().to(DEVICE)
    Yf = Y.float().to(DEVICE)
    vals = []
    N = Xf.size(0)
    for i in range(0, N, batch_size):
        xb = Xf[i : i + batch_size]
        yb = Yf[i : i + batch_size]
        if xb.size(0) < 16:
            continue
        K = xb @ xb.T
        L = yb @ yb.T
        hsic_xy = unbiased_hsic1(K, L)
        hsic_xx = unbiased_hsic1(K, K)
        hsic_yy = unbiased_hsic1(L, L)
        denom = np.sqrt(max(hsic_xx, 1e-12) * max(hsic_yy, 1e-12))
        vals.append(hsic_xy / denom)
    return float(np.mean(vals)) if vals else 0.0


# ==============================================================================
# 2. DATA & ZEROCOT TARGETS + PER-DIM STANDARDIZATION
# ==============================================================================
def load_all_splits(bert_tok) -> dict:
    print("\n>>> [STEP 0] LOADING CACHED ZEROCOT SPLITS & EMBEDDINGS", flush=True)
    assert os.path.exists(CACHE_PT), f"Missing cache: {CACHE_PT}"

    df_tr = pd.read_csv(EVALMI_TRAIN_CSV)
    df_tr["image_name"] = df_tr["image_name"].astype(str).str.strip()
    mos_map = dict(zip(df_tr["image_name"], df_tr["gt_score"].astype(float)))
    prompt_map = dict(zip(df_tr["image_name"], df_tr["prompt"].fillna("").astype(str)))

    df_qw = pd.read_csv(NOCOT_QWEN_CSV)
    df_qw.columns = df_qw.columns.str.strip()
    qwen_set = set(df_qw["image_name"].astype(str).str.strip().tolist())

    d_vit = torch.load(TRAIN10K_VIT_PT, map_location="cpu", weights_only=False)
    vit_names = [str(x).strip() for x in d_vit["image_names"]]
    vit_embs = d_vit["img_embs_fp16"]

    ev32 = torch.load(NOCOT_EVACLIP_32K_PT, map_location="cpu", weights_only=False)
    ev_set = {str(nm).strip() for nm in ev32["image_names"]}
    del ev32

    valid = [(i, nm) for i, nm in enumerate(vit_names) if (nm in mos_map) and (nm in qwen_set) and (nm in ev_set)]
    set_seed(SEED)
    perm = np.random.permutation(len(valid))
    tr_sel = [valid[i] for i in perm[:9000]]
    va_sel = [valid[i] for i in perm[9000:]]

    tcache = torch.load(CACHE_PT, map_location="cpu", weights_only=False)
    cross_vit = torch.load(CROSS3_VIT_PT, map_location="cpu", weights_only=False)

    def pretok(prompts_list: List[str], max_len: int = 96):
        tp = bert_tok(prompts_list, return_tensors="pt", padding="max_length", truncation=True, max_length=max_len)
        mm_mask = torch.cat([torch.ones((len(prompts_list), 32), dtype=torch.long), tp.attention_mask], dim=1)
        return tp.input_ids.to(torch.int32), mm_mask.to(torch.uint8)

    tr_ids, tr_msk = pretok([prompt_map[nm] for _, nm in tr_sel])
    va_ids, va_msk = pretok([prompt_map[nm] for _, nm in va_sel])

    splits = {
        "Train-9000": {
            "mos": torch.tensor([mos_map[nm] for _, nm in tr_sel], dtype=torch.float32),
            "vit_fp16": vit_embs[[i for i, _ in tr_sel]].contiguous(),
            "input_ids": tr_ids,
            "mm_mask": tr_msk,
            "x_1024": tcache["Train-9000"]["x_1024"],
            "p_1024": tcache["Train-9000"]["p_1024"],
        },
        "ID-ZeroCoT-Val (1000)": {
            "mos": torch.tensor([mos_map[nm] for _, nm in va_sel], dtype=torch.float32),
            "vit_fp16": vit_embs[[i for i, _ in va_sel]].contiguous(),
            "input_ids": va_ids,
            "mm_mask": va_msk,
            "x_1024": tcache["ID-ZeroCoT-Val (1000)"]["x_1024"],
            "p_1024": tcache["ID-ZeroCoT-Val (1000)"]["p_1024"],
        },
    }
    for dname, cpath in OOD_SPECS:
        dfc = pd.read_csv(cpath)
        dfc.columns = dfc.columns.str.strip()
        dfc["image_name"] = dfc["image_name"].astype(str).str.strip()
        dfc = dfc[dfc["image_name"].isin(cross_vit)].reset_index(drop=True)
        c_nms = dfc["image_name"].tolist()
        c_ids, c_msk = pretok(dfc["prompt"].fillna("").astype(str).tolist())
        splits[dname] = {
            "mos": torch.tensor(dfc["gt_score"].astype(float).values, dtype=torch.float32),
            "vit_fp16": torch.stack([cross_vit[nm].half() for nm in c_nms], dim=0).contiguous(),
            "input_ids": c_ids,
            "mm_mask": c_msk,
            "x_1024": tcache[dname]["x_1024"],
            "p_1024": tcache[dname]["p_1024"],
        }
    del d_vit, cross_vit, tcache
    gc.collect()
    print("  Loaded Train-9000, ID-ZeroCoT-Val (1000), and 3x800 OOD ZeroCoT splits.", flush=True)
    return splits


class ZeroCoTSAE50(nn.Module):
    def __init__(self):
        super().__init__()
        self.encs = nn.ModuleList([nn.Linear(1024, DIM_Z) for _ in range(4)])
        self.decs = nn.ModuleList([nn.Linear(DIM_Z, 1024) for _ in range(4)])
        self.preds = nn.ModuleList([nn.Linear(DIM_Z, 1) for _ in range(4)])
        self.mos_probe = nn.Sequential(nn.Linear(4 * DIM_Z, 64), nn.GELU(), nn.Linear(64, 1))

    @torch.no_grad()
    def encode_split(self, sp: dict) -> torch.Tensor:
        self.eval()
        X = sp["x_1024"].float().to(DEVICE)
        return torch.stack([self.encs[k](X[:, k, :]) for k in range(4)], dim=1).cpu()


def prepare_sae50_and_std_stats(splits: dict) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], dict]:
    """
    Trains ZeroCoTSAE50 (50 epochs, exact match to M3/Phase0) on Train-9000, then computes
    per-aspect std sig_y ([1, 4, 50]) + global pooled mean mu_y ([1, 1, 50]) strictly on Train-9000.
    Note: Subtracting global pooled mu_y while dividing by per-aspect sig_y ([1, 4, 50]) cures
    Defects' 68.3x coordinate skew to exact 1.0x std while preserving non-zero aspect centroids c_a.
    """
    print("\n>>> [STEP 1] PREPARING ZeroCoTSAE50 & PER-DIM STANDARDIZATION (Train-9000 ONLY)", flush=True)
    tr = splits["Train-9000"]
    X_tr = tr["x_1024"].float()
    y_tr = tr["mos"]

    set_seed(SEED)
    c0 = ZeroCoTSAE50().to(DEVICE)
    with torch.no_grad():
        for k in range(4):
            xm = X_tr[:, k, :].mean(dim=0).to(DEVICE)
            _, _, Vh = torch.linalg.svd(X_tr[:, k, :].to(DEVICE) - xm.unsqueeze(0), full_matrices=False)
            Vd = Vh[:DIM_Z, :]
            c0.encs[k].weight.copy_(Vd)
            c0.encs[k].bias.copy_(-Vd @ xm)
            c0.decs[k].weight.copy_(Vd.T)
            c0.decs[k].bias.copy_(xm)

    ld = DataLoader(TensorDataset(torch.arange(len(y_tr))), batch_size=256, shuffle=True, drop_last=True)
    opt0 = torch.optim.AdamW(c0.parameters(), lr=2e-3, weight_decay=1e-4)
    sch0 = torch.optim.lr_scheduler.CosineAnnealingLR(opt0, T_max=50)
    for _ in range(50):
        c0.train()
        for (bi,) in ld:
            xb, yb = X_tr[bi].to(DEVICE), y_tr[bi].to(DEVICE)
            opt0.zero_grad(set_to_none=True)
            zs = [c0.encs[k](xb[:, k, :]) for k in range(4)]
            rec = sum(F.mse_loss(c0.decs[k](zs[k]), xb[:, k, :]) for k in range(4)) / 4.0
            pm = sum(F.mse_loss(c0.preds[k](zs[k]).squeeze(-1), yb) for k in range(4)) / 4.0
            Z4 = torch.stack(zs, dim=1)
            loss = rec + 2.0 * pm + 0.5 * mos_loss_fn(c0.mos_probe(Z4.detach().reshape(len(bi), -1)).squeeze(-1), yb)
            loss.backward()
            opt0.step()
        sch0.step()

    raw_targets = {sp_n: c0.encode_split(sp) for sp_n, sp in splits.items()}
    Z_tr = raw_targets["Train-9000"]  # [9000, 4, 50]

    # Global pooled mean [1, 1, 50] preserves inter-aspect cone separation;
    # per-aspect std [1, 4, 50] equalizes per-coordinate variance (cures Defects 68.3x skew).
    mu_y = Z_tr.reshape(-1, DIM_Z).mean(dim=0, keepdim=True).unsqueeze(0)  # [1, 1, 50]
    sig_y = Z_tr.std(dim=0, keepdim=True) + 1e-6  # [1, 4, 50]

    std_targets = {sp_n: (z - mu_y) / sig_y for sp_n, z in raw_targets.items()}

    Z_tr_std = std_targets["Train-9000"]
    Z_tr_norm = F.normalize(Z_tr_std, dim=-1)
    c_a = F.normalize(Z_tr_std.mean(dim=0), dim=-1)  # [4, 50]
    phis = []
    for k in range(4):
        dists = (Z_tr_norm[:, k, :] - c_a[k : k + 1]).norm(dim=-1)
        phi_k = float(dists.sum().item() / (len(Z_tr_norm) * np.log(len(Z_tr_norm) + 10.0)))
        phis.append(phi_k)
    phi_a = torch.tensor(phis, dtype=torch.float32)

    sims = torch.einsum("nkd,bd->nkb", Z_tr_norm, c_a)
    proto_acc = (sims.argmax(dim=-1) == torch.arange(4).unsqueeze(0)).float().mean().item() * 100.0
    print(f"  Standardized Train-9000 Teacher: Proto-Acc={proto_acc:.2f}% | phi_a={[round(x, 4) for x in phis]}", flush=True)
    print(f"  Defects std ratio after standardization: {Z_tr_std[:, 3, :].std(dim=0).max()/Z_tr_std[:, 3, :].std(dim=0).min():.4f}x", flush=True)

    std_stats = {
        "mu_y": mu_y.to(DEVICE),
        "sig_y": sig_y.to(DEVICE),
        "c_a": c_a.to(DEVICE),
        "phi_a": phi_a.to(DEVICE),
    }
    torch.save({k: v.cpu() for k, v in std_stats.items()}, os.path.join(OUT_DIR, "sae50_c0_stats.pt"))
    del c0
    gc.collect()
    torch.cuda.empty_cache()
    return raw_targets, std_targets, std_stats


# ==============================================================================
# 3. STEP 1 STANDARDIZED MULTI-OBJECTIVE ALIGNMENT LOSS
# ==============================================================================
def compute_dcl_aspect_loss(
    u_hat: torch.Tensor,
    u_tgt: torch.Tensor,
    tau: float = 0.08,
    w_self: float = 2.0,
) -> torch.Tensor:
    """
    Symmetric Decoupled Contrastive Learning (DCL) across aspects in standardized space.
    u_hat, u_tgt: [B, 4, 50] unit-normalized vectors.
    Removes positive pair from denominator and up-weights intra-image cross-aspect negatives by w_self.
    Well-defined even when B=1 (uses the 3 intra-image cross-aspect negatives).
    """
    B = u_hat.size(0)
    U = u_hat.reshape(B * 4, DIM_Z)
    V = u_tgt.reshape(B * 4, DIM_Z)
    sim = (U @ V.T) / tau  # [4B, 4B]

    idx = torch.arange(B * 4, device=U.device)
    img_id = idx // 4
    same_pos = idx.unsqueeze(1) == idx.unsqueeze(0)
    same_img_diff_asp = (img_id.unsqueeze(1) == img_id.unsqueeze(0)) & (~same_pos)

    bias = torch.zeros_like(sim)
    bias = bias.masked_fill(same_pos, -1e4)
    if w_self != 1.0:
        bias = bias + same_img_diff_asp.float() * math.log(w_self)

    pos = sim.diag()
    l_uv = -(pos - torch.logsumexp(sim + bias, dim=-1)).mean()
    l_vu = -(pos - torch.logsumexp(sim.T + bias, dim=-1)).mean()
    return 0.5 * (l_uv + l_vu)


def compute_rnc_intra_loss(
    u_hat: torch.Tensor,
    y: torch.Tensor,
    tau_r: float = 0.15,
) -> torch.Tensor:
    """
    Rank-N-Contrast (RnC) within each aspect, ordered by global gt_score L1 distance.
    u_hat: [B, 4, 50] unit-normalized; y: [B].
    """
    B = u_hat.size(0)
    if B < 3:
        return u_hat.sum() * 0.0
    dy = torch.abs(y.unsqueeze(1) - y.unsqueeze(0))  # [B, B]
    eye = torch.eye(B, device=u_hat.device, dtype=torch.bool)
    # rank_mask[i, j, k] = True iff k != i and dy[i, k] >= dy[i, j]
    rank_mask = (dy.unsqueeze(2) >= dy.unsqueeze(1)) & (~eye.unsqueeze(1))  # [B, B, B]
    valid_pair = ~eye  # [B, B]

    total = u_hat.sum() * 0.0
    for a in range(4):
        ua = u_hat[:, a, :]  # [B, 50]
        sim = (ua @ ua.T) / tau_r  # [B, B]
        # Broadcast sim to [B, 1, B] for denominator over k
        sim_k = sim.unsqueeze(1).expand(B, B, B).masked_fill(~rank_mask, -1e4)
        denom = torch.logsumexp(sim_k, dim=-1)  # [B, B]
        nll = -(sim - denom)
        total = total + nll[valid_pair].mean()
    return total / 4.0


def compute_vicreg_loss(z_hat_std: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """VICReg hinge variance (gamma=1.0) + off-diag covariance on standardized [B, 4, 50]."""
    B = z_hat_std.size(0)
    if B < 2:
        z = z_hat_std.sum() * 0.0
        return z, z
    l_var = z_hat_std.sum() * 0.0
    l_cov = z_hat_std.sum() * 0.0
    for k in range(4):
        zk = z_hat_std[:, k, :]
        std_k = torch.sqrt(zk.var(dim=0, unbiased=False) + 1e-4)
        l_var = l_var + F.relu(1.0 - std_k).mean()
        zk_c = zk - zk.mean(dim=0, keepdim=True)
        cov = (zk_c.T @ zk_c) / max(B - 1, 1)
        off_sq = cov.pow(2).sum() - cov.diagonal().pow(2).sum()
        l_cov = l_cov + off_sq / DIM_Z
    return l_var / 4.0, l_cov / 4.0


def compute_std_align_loss(
    z_hat_std: torch.Tensor,
    z_tgt_std: torch.Tensor,
    std_stats: dict,
    y_gt: Optional[torch.Tensor] = None,
    aux_pred: Optional[torch.Tensor] = None,
    per_sample_only: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Returns (total_loss_scalar, per_sample_core_loss [B]).
    During training: includes RnC + VICReg + 0.10 * L_MOS(aux_probe).
    During TTA: y_gt=None, aux_pred=None (zero leakage!).
      - bs16_adamw (per_sample_only=False): includes DCL_aspect + ProtoNCE + VICReg + Anchor.
      - bs1_adamw  (per_sample_only=True): strictly per-image terms (Anchor + intra-image DCL + ProtoNCE).
    """
    B = z_hat_std.size(0)
    u_hat = F.normalize(z_hat_std, dim=-1)
    u_tgt = F.normalize(z_tgt_std, dim=-1)

    cos_d = (1.0 - (u_hat * u_tgt).sum(dim=-1)).mean(dim=-1)  # [B]
    hub_d = F.smooth_l1_loss(z_hat_std, z_tgt_std, reduction="none", beta=0.20).mean(dim=(1, 2))  # [B]
    l_anchor_ps = cos_d + 0.50 * hub_d  # [B]

    # ProtoNCE per sample
    c_a = std_stats["c_a"]  # [4, 50]
    phi_a = std_stats["phi_a"]  # [4]
    proto_logits = torch.einsum("bkd,cd->bkc", u_hat, c_a) / phi_a.view(1, 1, 4)  # [B, 4, 4]
    proto_labels = torch.arange(4, device=u_hat.device).unsqueeze(0).expand(B, 4)
    l_proto_ps = F.cross_entropy(
        proto_logits.reshape(-1, 4), proto_labels.reshape(-1), reduction="none"
    ).view(B, 4).mean(dim=-1)  # [B]

    if per_sample_only:
        # Strictly independent per-image DCL (4x4 intra-image cross-aspect only)
        sim_b = torch.bmm(u_hat, u_tgt.transpose(1, 2)) / 0.08  # [B, 4, 4]
        eye4 = torch.eye(4, device=u_hat.device, dtype=torch.bool).unsqueeze(0)
        bias4 = torch.zeros_like(sim_b).masked_fill(eye4, -1e4) + (~eye4).float() * math.log(2.0)
        pos_b = sim_b.diagonal(dim1=1, dim2=2)  # [B, 4]
        l_dcl_uv = -(pos_b - torch.logsumexp(sim_b + bias4, dim=-1)).mean(dim=-1)
        l_dcl_vu = -(pos_b - torch.logsumexp(sim_b.transpose(1, 2) + bias4, dim=-1)).mean(dim=-1)
        l_dcl_ps = 0.5 * (l_dcl_uv + l_dcl_vu)
        ps_total = l_anchor_ps + 0.30 * l_dcl_ps + 0.15 * l_proto_ps
        return ps_total.mean(), ps_total

    l_dcl = compute_dcl_aspect_loss(u_hat, u_tgt, tau=0.08, w_self=2.0)
    l_var, l_cov = compute_vicreg_loss(z_hat_std)

    total = l_anchor_ps.mean() + 0.30 * l_dcl + 0.15 * l_proto_ps.mean() + 0.15 * l_var + 0.02 * l_cov
    if y_gt is not None:
        total = total + 0.20 * compute_rnc_intra_loss(u_hat, y_gt, tau_r=0.15)
    if (y_gt is not None) and (aux_pred is not None):
        total = total + 0.10 * mos_loss_fn(aux_pred, y_gt)

    ps_core = l_anchor_ps + 0.15 * l_proto_ps
    return total, ps_core


# ==============================================================================
# 4. MODELS: M3 (LOCKED), S1 (STEP 1), S2_L9 & S2_L8 (STEP 2) + ALIGNHEAD128
# ==============================================================================
class Layer10SubspaceGateQFormer(nn.Module):
    """Exact Locked M3 Architecture."""
    def __init__(self, base_state: dict):
        super().__init__()
        m, _, _ = load_model_and_preprocess("blip2_feature_extractor", "pretrain", is_eval=False, device="cpu")
        del m.visual_encoder, m.ln_vision
        m.Qformer.load_state_dict(base_state["Qformer"])
        m.query_tokens.data.copy_(base_state["query_tokens"])
        self.model = m.to(DEVICE)

        self.regressor_mm = nn.Sequential(nn.Linear(QFORMER_DIM, 256), nn.ReLU(), nn.Linear(256, 1))
        self.down_ln = nn.ModuleList([nn.LayerNorm(QFORMER_DIM) for _ in range(4)])
        self.W_down = nn.ModuleList([nn.Linear(QFORMER_DIM, DIM_Z) for _ in range(4)])
        self.W_up = nn.ModuleList([nn.Linear(DIM_Z, QFORMER_DIM) for _ in range(4)])
        self.up_ln = nn.ModuleList([nn.LayerNorm(QFORMER_DIM) for _ in range(4)])

        self._z_hat_l10 = None
        self._h9_raw = None
        self.model.Qformer.bert.encoder.layer[9].register_forward_hook(self._hook_layer10)

    def _lift_z_to_32(self, z: torch.Tensor) -> torch.Tensor:
        B = z.size(0)
        u4 = torch.stack([self.up_ln[k](self.W_up[k](z[:, k, :])) for k in range(4)], dim=1)
        return u4.unsqueeze(2).expand(B, 4, 8, QFORMER_DIM).reshape(B, 32, QFORMER_DIM)

    def _hook_layer10(self, module, inp, out):
        seq = out[0]
        hq = seq[:, :32, :].float()
        self._h9_raw = hq
        hp = seq[:, 32:, :]
        B = hq.size(0)
        hg = hq.view(B, 4, 8, QFORMER_DIM).mean(dim=2)
        z_hat = torch.stack([self.W_down[k](self.down_ln[k](hg[:, k, :])) for k in range(4)], dim=1)
        self._z_hat_l10 = z_hat
        u_hat = self._lift_z_to_32(z_hat)
        s = 0.50
        hq_gated = ((1.0 - s) * u_hat + s * hq).to(seq.dtype)
        return (torch.cat([hq_gated, hp], dim=1),) + out[1:]

    def forward_pass(self, img_fp16, ids, msk, custom_queries: Optional[torch.Tensor] = None):
        B = img_fp16.size(0)
        att = torch.ones((B, img_fp16.size(1)), dtype=torch.long, device=DEVICE)
        q_in = custom_queries if custom_queries is not None else self.model.query_tokens.expand(B, -1, -1)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            mm_out = self.model.Qformer.bert(
                ids, query_embeds=q_in, attention_mask=msk, encoder_hidden_states=img_fp16, encoder_attention_mask=att, return_dict=True
            )
        h12_seq = mm_out.last_hidden_state[:, :32, :].float()
        h12_mean = h12_seq.mean(dim=1)
        pred_mm = self.regressor_mm(h12_mean).squeeze(-1)
        return pred_mm, self._z_hat_l10, self._h9_raw, h12_seq, None

    def l10_loss_per_sample(self, z_hat: torch.Tensor, z_tgt: torch.Tensor) -> torch.Tensor:
        cos_d = 1.0 - F.cosine_similarity(z_hat, z_tgt, dim=-1)
        hub_d = F.smooth_l1_loss(z_hat, z_tgt, reduction="none", beta=0.10).mean(dim=-1) * 10.0
        return (cos_d + 0.50 * hub_d).mean(dim=-1)


class S1_L9_MHA_Std50(nn.Module):
    """
    Model 1: Read-only tap on 0-indexed layer[9] with M0-style 4-query 8-head MHA (768 -> 50 linear heads),
    trained with Step 1 standardized loss + trainable auxiliary probe.
    """
    def __init__(self, base_state: dict):
        super().__init__()
        m, _, _ = load_model_and_preprocess("blip2_feature_extractor", "pretrain", is_eval=False, device="cpu")
        del m.visual_encoder, m.ln_vision
        m.Qformer.load_state_dict(base_state["Qformer"])
        m.query_tokens.data.copy_(base_state["query_tokens"])
        self.model = m.to(DEVICE)

        self.aspect_queries = nn.Parameter(torch.randn(1, 4, QFORMER_DIM) * 0.02)
        self.mha = nn.MultiheadAttention(embed_dim=QFORMER_DIM, num_heads=8, batch_first=True)
        self.heads = nn.ModuleList([nn.Linear(QFORMER_DIM, DIM_Z) for _ in range(4)])

        self.regressor_mm = nn.Sequential(nn.Linear(QFORMER_DIM, 256), nn.ReLU(), nn.Linear(256, 1))
        self.aux_probe = nn.Sequential(nn.Linear(4 * DIM_Z, 64), nn.GELU(), nn.Linear(64, 1))

        self._h_tap = None
        self.model.Qformer.bert.encoder.layer[9].register_forward_hook(self._hook_tap)
        self.to(DEVICE)

    def _hook_tap(self, module, inp, out):
        self._h_tap = out[0][:, :32, :].float()

    def forward_pass(self, img_fp16, ids, msk, custom_queries: Optional[torch.Tensor] = None):
        B = img_fp16.size(0)
        att = torch.ones((B, img_fp16.size(1)), dtype=torch.long, device=DEVICE)
        q_in = custom_queries if custom_queries is not None else self.model.query_tokens.expand(B, -1, -1)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            mm_out = self.model.Qformer.bert(
                ids, query_embeds=q_in, attention_mask=msk, encoder_hidden_states=img_fp16, encoder_attention_mask=att, return_dict=True
            )
        h_tap = self._h_tap
        q = self.aspect_queries.expand(B, -1, -1)
        attn_out, attn_w = self.mha(query=q, key=h_tap, value=h_tap, need_weights=True, average_attn_weights=True)
        z_hat_std = torch.stack([self.heads[k](attn_out[:, k, :]) for k in range(4)], dim=1)

        h12_seq = mm_out.last_hidden_state[:, :32, :].float()
        pred_mm = self.regressor_mm(h12_seq.mean(dim=1)).squeeze(-1)
        aux_pred = self.aux_probe(z_hat_std.reshape(B, -1)).squeeze(-1)
        return pred_mm, z_hat_std, h_tap, h12_seq, {"attn_w": attn_w, "aux_pred": aux_pred}


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight


class QKNormCrossAttention(nn.Module):
    """8-head Pre-LN QK-Norm Cross-Attention with RMSNorm on Q & K + learnable log-scale."""
    def __init__(self, dim: int = 768, num_heads: int = 8):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.ln_q = nn.LayerNorm(dim)
        self.ln_kv = nn.LayerNorm(dim)
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)

        self.q_rms = RMSNorm(self.head_dim)
        self.k_rms = RMSNorm(self.head_dim)
        self.log_scale = nn.Parameter(torch.full((1, num_heads, 1, 1), math.log(10.0)))

    def forward(self, q_in: torch.Tensor, kv_in: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, Nq, _ = q_in.shape
        Nk = kv_in.size(1)
        qn = self.ln_q(q_in)
        kvn = self.ln_kv(kv_in)

        q = self.q_proj(qn).view(B, Nq, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(kvn).view(B, Nk, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kvn).view(B, Nk, self.num_heads, self.head_dim).transpose(1, 2)

        q = self.q_rms(q)
        k = self.k_rms(k)
        scale = self.log_scale.clamp(min=math.log(1.0), max=math.log(50.0)).exp()
        attn_logits = (q @ k.transpose(-2, -1)) * (scale / self.head_dim)
        attn_probs = F.softmax(attn_logits, dim=-1)  # [B, H, 4, 32]

        out = (attn_probs @ v).transpose(1, 2).contiguous().view(B, Nq, self.dim)
        return self.out_proj(out), attn_probs.mean(dim=1)


class Step2AspectQFormer(nn.Module):
    """
    Full Step 2 Architecture (Model 2 at layer[9], Model 3 at layer[8]):
      - Aspect Query Init: Q_init = Q_text + dQ + W_pool(MeanPool(H_tap))
      - Pre-LN Query Self-Attention (8 heads) -> Pre-LN QK-Norm Cross-Attention (8 heads)
      - 4 Decoupled Graduated MLPs (768 -> 384 -> 128 -> 50, strictly linear terminal)
      - Zero-init tanh Residual Bridge: h12_final = h12_mean + tanh(alpha_bridge) * W_bridge(LN(AttnPool(U_768)))
      - Trainable auxiliary MOS probe on standardized 50D predictions
    """
    def __init__(self, base_state: dict, bert_tok, tap_layer_idx: int):
        super().__init__()
        self.tap_layer_idx = tap_layer_idx
        self.gamma_grad = 0.0  # 0.0 during training; set to 1.0 during TTA

        m, _, _ = load_model_and_preprocess("blip2_feature_extractor", "pretrain", is_eval=False, device="cpu")
        del m.visual_encoder, m.ln_vision
        m.Qformer.load_state_dict(base_state["Qformer"])
        m.query_tokens.data.copy_(base_state["query_tokens"])
        self.model = m

        # Initialize Q_text once from BLIP-2 BERT text encoder embeddings of 4 aspect rubrics
        self.model.eval()
        with torch.no_grad():
            toks = bert_tok(ASPECT_RUBRICS, return_tensors="pt", padding=True, truncation=True, max_length=48)
            txt_out = self.model.Qformer.bert(toks.input_ids, attention_mask=toks.attention_mask, return_dict=True)
            q_txt = F.layer_norm(txt_out.last_hidden_state[:, 0, :], (QFORMER_DIM,)) * 0.25
        self.register_buffer("Q_text", q_txt.unsqueeze(0))  # [1, 4, 768]

        self.dQ = nn.Parameter(torch.randn(1, 4, QFORMER_DIM) * 0.02)
        self.W_pool = nn.Linear(QFORMER_DIM, QFORMER_DIM)

        self.ln_sa = nn.LayerNorm(QFORMER_DIM)
        self.self_attn = nn.MultiheadAttention(embed_dim=QFORMER_DIM, num_heads=8, batch_first=True)
        self.cross_attn = QKNormCrossAttention(dim=QFORMER_DIM, num_heads=8)

        self.mlps = nn.ModuleList([
            nn.Sequential(
                nn.Linear(QFORMER_DIM, 384),
                nn.LayerNorm(384),
                nn.GELU(),
                nn.Linear(384, 128),
                nn.LayerNorm(128),
                nn.GELU(),
                nn.Linear(128, DIM_Z),
            )
            for _ in range(4)
        ])

        self.bridge_attn = nn.Linear(QFORMER_DIM, 1)
        self.bridge_ln = nn.LayerNorm(QFORMER_DIM)
        self.W_bridge = nn.Linear(QFORMER_DIM, QFORMER_DIM)
        nn.init.xavier_uniform_(self.W_bridge.weight)
        nn.init.zeros_(self.W_bridge.bias)
        self.alpha_bridge = nn.Parameter(torch.zeros(1))

        self.regressor_mm = nn.Sequential(nn.Linear(QFORMER_DIM, 256), nn.ReLU(), nn.Linear(256, 1))
        self.aux_probe = nn.Sequential(nn.Linear(4 * DIM_Z, 64), nn.GELU(), nn.Linear(64, 1))

        self._h_tap = None
        self.model.Qformer.bert.encoder.layer[tap_layer_idx].register_forward_hook(self._hook_tap)
        self.to(DEVICE)

    def _hook_tap(self, module, inp, out):
        self._h_tap = out[0][:, :32, :].float()

    def forward_pass(
        self,
        img_fp16: torch.Tensor,
        ids: torch.Tensor,
        msk: torch.Tensor,
        custom_queries: Optional[torch.Tensor] = None,
        zero_bridge: bool = False,
    ):
        B = img_fp16.size(0)
        att = torch.ones((B, img_fp16.size(1)), dtype=torch.long, device=DEVICE)
        q_in = custom_queries if custom_queries is not None else self.model.query_tokens.expand(B, -1, -1)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            mm_out = self.model.Qformer.bert(
                ids, query_embeds=q_in, attention_mask=msk, encoder_hidden_states=img_fp16, encoder_attention_mask=att, return_dict=True
            )

        h_tap_raw = self._h_tap
        if self.gamma_grad == 0.0:
            h_tap = h_tap_raw.detach()
        elif self.gamma_grad == 1.0:
            h_tap = h_tap_raw
        else:
            h_tap = h_tap_raw.detach() + self.gamma_grad * (h_tap_raw - h_tap_raw.detach())

        q_init = self.Q_text + self.dQ + self.W_pool(h_tap.mean(dim=1, keepdim=True))
        q_sa_in = self.ln_sa(q_init)
        sa_out, _ = self.self_attn(q_sa_in, q_sa_in, q_sa_in, need_weights=False)
        q_sa = q_init + sa_out

        ca_delta, attn_w = self.cross_attn(q_sa, h_tap)
        U_768 = q_sa + ca_delta  # [B, 4, 768]

        z_hat_std = torch.stack([self.mlps[k](U_768[:, k, :]) for k in range(4)], dim=1)  # [B, 4, 50]

        h12_seq = mm_out.last_hidden_state[:, :32, :].float()
        h12_mean = h12_seq.mean(dim=1)
        if zero_bridge:
            h12_final = h12_mean
        else:
            bw = F.softmax(self.bridge_attn(U_768).squeeze(-1), dim=-1)
            u_pool = (bw.unsqueeze(-1) * U_768).sum(dim=1)
            h12_final = h12_mean + torch.tanh(self.alpha_bridge) * self.W_bridge(self.bridge_ln(u_pool))

        pred_mm = self.regressor_mm(h12_final).squeeze(-1)
        aux_pred = self.aux_probe(z_hat_std.reshape(B, -1)).squeeze(-1)
        return pred_mm, z_hat_std, h_tap_raw, h12_seq, {"attn_w": attn_w, "aux_pred": aux_pred}


class AlignHead128(nn.Module):
    def __init__(self, dim_v: int = 768, dim_p: int = 1024, hidden_dim: int = 128):
        super().__init__()
        self.proj_v = nn.Sequential(nn.Linear(dim_v, hidden_dim), nn.LayerNorm(hidden_dim))
        self.proj_p = nn.Sequential(nn.Linear(dim_p, hidden_dim), nn.LayerNorm(hidden_dim))
        self.cos_scale = nn.Parameter(torch.tensor(0.80))
        self.cos_bias = nn.Parameter(torch.tensor(0.25))

    def forward(self, h_bar: torch.Tensor, p_1024: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        u_v = F.normalize(self.proj_v(h_bar.float()), dim=-1)
        u_p = F.normalize(self.proj_p(p_1024.float()), dim=-1)
        s_cos = (u_v * u_p).sum(dim=-1)
        y_align = self.cos_scale * s_cos + self.cos_bias
        return s_cos, y_align


# ==============================================================================
# 5. TRAINING ROUTINES (S1 + S2 LP-FT + EMA + ALIGNHEAD128)
# ==============================================================================
@torch.no_grad()
def eval_model_srcc(model, sp: dict, bs: int = 64, zero_bridge: bool = False) -> Tuple[float, float]:
    model.eval()
    ps = []
    for i in range(0, len(sp["mos"]), bs):
        img = sp["vit_fp16"][i : i + bs].to(DEVICE)
        ids = sp["input_ids"][i : i + bs].long().to(DEVICE)
        msk = sp["mm_mask"][i : i + bs].long().to(DEVICE)
        if zero_bridge and hasattr(model, "alpha_bridge"):
            p, *_ = model.forward_pass(img, ids, msk, zero_bridge=True)
        else:
            p, *_ = model.forward_pass(img, ids, msk)
        ps.append(p.cpu())
    return compute_srcc_plcc(torch.cat(ps).numpy(), sp["mos"].numpy())


def train_s1_model(
    model: S1_L9_MHA_Std50,
    Z_tr_std: torch.Tensor,
    std_stats: dict,
    tr_sp: dict,
    va_sp: dict,
    epochs: int = 10,
) -> S1_L9_MHA_Std50:
    print("\n>>> TRAINING [S1_L9_MHA_Std50] (10 Epochs, Read-Only layer[9], Step-1 Loss)", flush=True)
    set_seed(SEED)
    ld = DataLoader(TensorDataset(torch.arange(len(tr_sp["mos"]))), batch_size=32, shuffle=True, drop_last=True)

    qf_params = [model.model.query_tokens] + list(model.model.Qformer.parameters())
    qf_ids = {id(p) for p in qf_params}
    head_params = [p for p in model.parameters() if id(p) not in qf_ids]

    opt = torch.optim.AdamW([{"params": qf_params, "lr": 1e-4}, {"params": head_params, "lr": 3e-4}], weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    best_sr, best_sd = -1.0, None
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        for (bi,) in ld:
            img = tr_sp["vit_fp16"][bi].to(DEVICE, non_blocking=True)
            ids = tr_sp["input_ids"][bi].long().to(DEVICE, non_blocking=True)
            msk = tr_sp["mm_mask"][bi].long().to(DEVICE, non_blocking=True)
            yb = tr_sp["mos"][bi].to(DEVICE, non_blocking=True)
            zb = Z_tr_std[bi].to(DEVICE, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            pred_mm, z_hat_std, _, _, extra = model.forward_pass(img, ids, msk)
            l_align, _ = compute_std_align_loss(
                z_hat_std, zb, std_stats, y_gt=yb, aux_pred=extra["aux_pred"], per_sample_only=False
            )
            loss = mos_loss_fn(pred_mm, yb) + 0.60 * l_align
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sch.step()

        sr, pl = eval_model_srcc(model, va_sp)
        if sr > best_sr:
            best_sr = sr
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep in (1, 2, 5, 8, 10):
            print(f"  [S1_L9_MHA_Std50] Ep {ep:02d}/{epochs} | ID-Val SRCC={sr:.4f} (PLCC={pl:.4f}, Best={best_sr:.4f}) | {time.time()-t0:.0f}s", flush=True)

    model.load_state_dict(best_sd)
    torch.save(best_sd, os.path.join(OUT_DIR, "S1_L9_MHA_Std50.pt"))
    model.eval()
    return model


def build_llrd_param_groups(model: Step2AspectQFormer, head_lr: float = 1e-4, top_layer_lr: float = 3e-5, decay: float = 0.85):
    """Assigns LLRD from Qformer layer 11 down to layer 0 + embeddings/query_tokens; heads get head_lr."""
    groups = []
    assigned = set()

    # 12 Qformer encoder layers (11 down to 0)
    for li in range(11, -1, -1):
        lr_i = top_layer_lr * (decay ** (11 - li))
        ps = [p for p in model.model.Qformer.bert.encoder.layer[li].parameters() if p.requires_grad]
        if ps:
            groups.append({"params": ps, "lr": lr_i})
            assigned.update(id(p) for p in ps)

    # Embeddings + query_tokens + any remaining Qformer params
    lr_emb = top_layer_lr * (decay ** 12)
    emb_ps = [model.model.query_tokens] + list(model.model.Qformer.bert.embeddings.parameters())
    other_qf = [p for p in model.model.parameters() if p.requires_grad and id(p) not in assigned and id(p) not in {id(x) for x in emb_ps}]
    emb_ps = [p for p in emb_ps if p.requires_grad and id(p) not in assigned] + other_qf
    if emb_ps:
        groups.append({"params": emb_ps, "lr": lr_emb})
        assigned.update(id(p) for p in emb_ps)

    # All Tap / MLP / Bridge / Regressor / AuxProbe head params
    head_ps = [p for p in model.parameters() if p.requires_grad and id(p) not in assigned]
    if head_ps:
        groups.append({"params": head_ps, "lr": head_lr})
    return groups


def train_s2_lpft_model(
    name: str,
    model: Step2AspectQFormer,
    Z_tr_std: torch.Tensor,
    std_stats: dict,
    tr_sp: dict,
    va_sp: dict,
    lp_epochs: int = 4,
    ft_epochs: int = 8,
) -> Step2AspectQFormer:
    print(f"\n>>> TRAINING [{name}] (Stage 1B LP {lp_epochs}ep + Stage 2 FT {ft_epochs}ep with LLRD & EMA, gamma_grad=0.0)", flush=True)
    set_seed(SEED)
    ld = DataLoader(TensorDataset(torch.arange(len(tr_sp["mos"]))), batch_size=32, shuffle=True, drop_last=True)

    # ---- Stage 1B: Linear Probing (Freeze Qformer + query_tokens) ----
    model.gamma_grad = 0.0
    for p in model.model.parameters():
        p.requires_grad_(False)
    head_params = [p for p in model.parameters() if p.requires_grad]
    opt_lp = torch.optim.AdamW(head_params, lr=3e-4, weight_decay=1e-4)
    sch_lp = torch.optim.lr_scheduler.CosineAnnealingLR(opt_lp, T_max=lp_epochs, eta_min=3e-5)

    best_lp_sr, best_lp_sd = -1.0, None
    t0 = time.time()
    for ep in range(1, lp_epochs + 1):
        model.train()
        for (bi,) in ld:
            img = tr_sp["vit_fp16"][bi].to(DEVICE, non_blocking=True)
            ids = tr_sp["input_ids"][bi].long().to(DEVICE, non_blocking=True)
            msk = tr_sp["mm_mask"][bi].long().to(DEVICE, non_blocking=True)
            yb = tr_sp["mos"][bi].to(DEVICE, non_blocking=True)
            zb = Z_tr_std[bi].to(DEVICE, non_blocking=True)

            opt_lp.zero_grad(set_to_none=True)
            pred_mm, z_hat_std, _, _, extra = model.forward_pass(img, ids, msk)
            l_align, _ = compute_std_align_loss(
                z_hat_std, zb, std_stats, y_gt=yb, aux_pred=extra["aux_pred"], per_sample_only=False
            )
            loss = mos_loss_fn(pred_mm, yb) + 0.60 * l_align
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head_params, 1.0)
            opt_lp.step()
        sch_lp.step()

        sr, pl = eval_model_srcc(model, va_sp)
        if sr > best_lp_sr:
            best_lp_sr = sr
            best_lp_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(
            f"  [{name} | LP] Ep {ep:02d}/{lp_epochs} | ID-Val SRCC={sr:.4f} (PLCC={pl:.4f}) | "
            f"tanh(alpha)={torch.tanh(model.alpha_bridge).item():+.4f} | {time.time()-t0:.0f}s",
            flush=True,
        )

    model.load_state_dict(best_lp_sd)

    # ---- Stage 2: Full Fine-Tuning with LLRD (0.85) & EMA (0.999) ----
    for p in model.model.parameters():
        p.requires_grad_(True)
    model.gamma_grad = 0.0  # L_std_align does not distort Q-Former weights during training

    param_groups = build_llrd_param_groups(model, head_lr=1e-4, top_layer_lr=3e-5, decay=0.85)
    opt_ft = torch.optim.AdamW(param_groups, weight_decay=1e-4)
    sch_ft = torch.optim.lr_scheduler.CosineAnnealingLR(opt_ft, T_max=ft_epochs, eta_min=1e-6)

    ema_sd = {k: v.detach().clone() for k, v in model.state_dict().items() if torch.is_floating_point(v)}
    ema_step = 0

    best_ft_sr, best_ft_sd, best_tag = best_lp_sr, best_lp_sd, "LP"
    for ep in range(1, ft_epochs + 1):
        model.train()
        for (bi,) in ld:
            img = tr_sp["vit_fp16"][bi].to(DEVICE, non_blocking=True)
            ids = tr_sp["input_ids"][bi].long().to(DEVICE, non_blocking=True)
            msk = tr_sp["mm_mask"][bi].long().to(DEVICE, non_blocking=True)
            yb = tr_sp["mos"][bi].to(DEVICE, non_blocking=True)
            zb = Z_tr_std[bi].to(DEVICE, non_blocking=True)

            opt_ft.zero_grad(set_to_none=True)
            pred_mm, z_hat_std, _, _, extra = model.forward_pass(img, ids, msk)
            l_align, _ = compute_std_align_loss(
                z_hat_std, zb, std_stats, y_gt=yb, aux_pred=extra["aux_pred"], per_sample_only=False
            )
            loss = mos_loss_fn(pred_mm, yb) + 0.60 * l_align
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt_ft.step()

            ema_step += 1
            decay_now = min(0.999, (1.0 + ema_step) / (10.0 + ema_step))
            with torch.no_grad():
                for k, v in model.state_dict().items():
                    if k in ema_sd:
                        ema_sd[k].mul_(decay_now).add_(v.detach(), alpha=1.0 - decay_now)
        sch_ft.step()

        sr_raw, pl_raw = eval_model_srcc(model, va_sp)
        raw_sd_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        # Evaluate EMA weights
        model.load_state_dict(ema_sd, strict=False)
        sr_ema, pl_ema = eval_model_srcc(model, va_sp)
        ema_sd_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        # Restore raw weights to continue training
        model.load_state_dict(raw_sd_cpu)

        if sr_raw >= best_ft_sr or sr_ema >= best_ft_sr:
            if sr_ema >= sr_raw:
                best_ft_sr, best_ft_sd, best_tag = sr_ema, ema_sd_cpu, f"FT-EMA@ep{ep}"
            else:
                best_ft_sr, best_ft_sd, best_tag = sr_raw, raw_sd_cpu, f"FT-Raw@ep{ep}"

        print(
            f"  [{name} | FT] Ep {ep:02d}/{ft_epochs} | Raw={sr_raw:.4f} | EMA={sr_ema:.4f} | "
            f"Best={best_ft_sr:.4f} ({best_tag}) | tanh(alpha)={torch.tanh(model.alpha_bridge).item():+.4f} | {time.time()-t0:.0f}s",
            flush=True,
        )

    model.load_state_dict(best_ft_sd)
    torch.save(best_ft_sd, os.path.join(OUT_DIR, f"{name}.pt"))
    model.eval()
    return model


def train_align_head_for_model(model_name: str, model, tr_sp: dict, va_sp: dict, epochs: int = 40) -> AlignHead128:
    print(f"\n>>> TRAINING AlignHead128 ON FROZEN H12 OF [{model_name}]", flush=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    @torch.no_grad()
    def extract_hbar(sp):
        hs = []
        for i in range(0, len(sp["mos"]), 64):
            _, _, _, h12_seq, _ = model.forward_pass(
                sp["vit_fp16"][i : i + 64].to(DEVICE),
                sp["input_ids"][i : i + 64].long().to(DEVICE),
                sp["mm_mask"][i : i + 64].long().to(DEVICE),
            )
            hs.append(h12_seq.mean(dim=1).cpu())
        return torch.cat(hs, dim=0)

    hbar_tr = extract_hbar(tr_sp)
    hbar_va = extract_hbar(va_sp)

    set_seed(SEED)
    head = AlignHead128().to(DEVICE)
    opt = torch.optim.AdamW(head.parameters(), lr=2e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    ld = DataLoader(TensorDataset(torch.arange(len(tr_sp["mos"]))), batch_size=256, shuffle=True, drop_last=True)

    best_sr, best_sd = -1.0, None
    for ep in range(1, epochs + 1):
        head.train()
        for (bi,) in ld:
            opt.zero_grad(set_to_none=True)
            _, y_al = head(hbar_tr[bi].to(DEVICE), tr_sp["p_1024"][bi].to(DEVICE))
            loss = mos_loss_fn(y_al, tr_sp["mos"][bi].to(DEVICE))
            loss.backward()
            opt.step()
        sch.step()

        head.eval()
        with torch.no_grad():
            _, y_va = head(hbar_va.to(DEVICE), va_sp["p_1024"].to(DEVICE))
            sr_va, _ = compute_srcc_plcc(y_va.cpu().numpy(), va_sp["mos"].numpy())
        if sr_va > best_sr:
            best_sr = sr_va
            best_sd = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}

    head.load_state_dict(best_sd)
    torch.save(best_sd, os.path.join(OUT_DIR, f"align_head128_{model_name}.pt"))
    head.eval()
    print(f"  [{model_name}] AlignHead128 Best ID-Val SRCC = {best_sr:.4f}", flush=True)
    return head


# ==============================================================================
# 6. DIAGNOSTICS SUITE
# ==============================================================================
def run_model_diagnostics(
    model_name: str,
    model,
    splits: dict,
    raw_targets: Dict[str, torch.Tensor],
    std_targets: Dict[str, torch.Tensor],
    std_stats: dict,
) -> Tuple[List[dict], Dict[str, Tuple[float, float]]]:
    print(f"\n>>> DIAGNOSTICS AUDIT FOR [{model_name}]", flush=True)
    model.eval()
    is_m3 = isinstance(model, Layer10SubspaceGateQFormer)
    has_bridge = hasattr(model, "alpha_bridge")

    mu_y = std_stats["mu_y"].cpu()
    sig_y = std_stats["sig_y"].cpu()
    c_a = std_stats["c_a"].cpu()

    diag_rows = []
    zs_scores = {}

    for sp_n in EVAL_NAMES:
        sp = splits[sp_n]
        preds, preds_zb, zhats, htaps, h12s, attns = [], [], [], [], [], []
        with torch.no_grad():
            for i in range(0, len(sp["mos"]), 64):
                img = sp["vit_fp16"][i : i + 64].to(DEVICE)
                ids = sp["input_ids"][i : i + 64].long().to(DEVICE)
                msk = sp["mm_mask"][i : i + 64].long().to(DEVICE)
                p, zh, htap, h12, extra = model.forward_pass(img, ids, msk)
                preds.append(p.cpu())
                zhats.append(zh.cpu())
                htaps.append(htap.cpu())
                h12s.append(h12.cpu())
                if extra is not None and "attn_w" in extra:
                    attns.append(extra["attn_w"].cpu())
                if has_bridge:
                    pz, *_ = model.forward_pass(img, ids, msk, zero_bridge=True)
                    preds_zb.append(pz.cpu())

        pred = torch.cat(preds)
        Z_hat = torch.cat(zhats)
        H_tap = torch.cat(htaps)
        H12 = torch.cat(h12s)
        sr_zs, pl_zs = compute_srcc_plcc(pred.numpy(), sp["mos"].numpy())
        zs_scores[sp_n] = (sr_zs, pl_zs)

        if is_m3:
            Z_hat_std = (Z_hat - mu_y) / sig_y
        else:
            Z_hat_std = Z_hat
        Z_tgt_std = std_targets[sp_n]

        rm_htap_m = rankme(H_tap.mean(dim=1))
        rm_htap_t = rankme(H_tap.reshape(-1, QFORMER_DIM))
        rm_h12_m = rankme(H12.mean(dim=1))

        rm_stu_50 = rankme(Z_hat_std.reshape(-1, DIM_Z))
        rm_tch_50 = rankme(Z_tgt_std.reshape(-1, DIM_Z))
        rm_ratio_50 = rm_stu_50 / max(rm_tch_50, 1e-6)
        cka_std = unbiased_linear_cka(Z_hat_std.reshape(-1, DIM_Z), Z_tgt_std.reshape(-1, DIM_Z))

        zh_n = F.normalize(Z_hat_std, dim=-1)
        yt_n = F.normalize(Z_tgt_std, dim=-1)
        gaps = [(zh_n[:, k, :].mean(0) - yt_n[:, k, :].mean(0)).norm().item() for k in range(4)]
        sims = torch.einsum("nkd,bd->nkb", zh_n, c_a)
        proto_acc = (sims.argmax(dim=-1) == torch.arange(4).unsqueeze(0)).float().mean().item() * 100.0

        # Zeroing probe
        zb_sr, zb_drop, tanh_alpha = np.nan, np.nan, np.nan
        if has_bridge:
            zb_sr, _ = compute_srcc_plcc(torch.cat(preds_zb).numpy(), sp["mos"].numpy())
            zb_drop = sr_zs - zb_sr
            tanh_alpha = float(torch.tanh(model.alpha_bridge).item())

        # Attention geometry
        off_cos_mean, ent_min, top3_max = np.nan, np.nan, np.nan
        if attns:
            attn = torch.cat(attns, dim=0)
            attn_n = F.normalize(attn, dim=-1)
            cos4 = torch.bmm(attn_n, attn_n.transpose(1, 2)).mean(dim=0).numpy()
            off_cos_mean = float(cos4[~np.eye(4, dtype=bool)].mean())
            ent_min = float((-(attn * torch.log(attn + 1e-12)).sum(dim=-1).mean(dim=0)).min().item())
            top3_max = float(torch.topk(attn, k=3, dim=-1).values.sum(dim=-1).mean(dim=0).max().item())

        row = {
            "model": model_name,
            "dataset": sp_n,
            "zs_srcc": round(sr_zs, 4),
            "zs_plcc": round(pl_zs, 4),
            "htap_rankme_mean": round(rm_htap_m, 2),
            "htap_rankme_tok": round(rm_htap_t, 2),
            "h12_rankme_mean": round(rm_h12_m, 2),
            "stu_50d_rankme_std": round(rm_stu_50, 2),
            "tch_50d_rankme_std": round(rm_tch_50, 2),
            "rankme_50d_ratio": round(rm_ratio_50, 3),
            "unbiased_cka_std": round(cka_std, 4),
            "proto_acc_pct": round(proto_acc, 2),
            "gap_tech": round(gaps[0], 4),
            "gap_aes": round(gaps[1], 4),
            "gap_nat": round(gaps[2], 4),
            "gap_def": round(gaps[3], 4),
            "gap_mean": round(float(np.mean(gaps)), 4),
            "zero_probe_srcc": round(zb_sr, 4) if not np.isnan(zb_sr) else np.nan,
            "zero_probe_drop": round(zb_drop, 4) if not np.isnan(zb_drop) else np.nan,
            "tanh_alpha": round(tanh_alpha, 4) if not np.isnan(tanh_alpha) else np.nan,
            "attn_offdiag_cos": round(off_cos_mean, 4) if not np.isnan(off_cos_mean) else np.nan,
            "attn_ent_min": round(ent_min, 4) if not np.isnan(ent_min) else np.nan,
            "attn_top3_max": round(top3_max, 4) if not np.isnan(top3_max) else np.nan,
        }
        diag_rows.append(row)
        zb_str = f" | ZeroProbeDrop={zb_drop:+.4f} (tanh_a={tanh_alpha:+.3f})" if has_bridge else ""
        print(
            f"  [{sp_n:22s}] ZS={sr_zs:.4f} (PLCC={pl_zs:.4f}) | Htap={rm_htap_m:.1f}/{rm_htap_t:.1f} -> H12={rm_h12_m:.1f} | "
            f"50D={rm_stu_50:.1f}/{rm_tch_50:.1f} ({rm_ratio_50:.2f}x) | CKA={cka_std:.4f} | Proto={proto_acc:.1f}% | "
            f"Gap={np.mean(gaps):.3f}{zb_str}",
            flush=True,
        )
    return diag_rows, zs_scores


# ==============================================================================
# 7. ZERO-LEAKAGE TTA EVALUATION ENGINE
# ==============================================================================
def run_tta_for_model(
    model_name: str,
    model,
    align_head: AlignHead128,
    sp: dict,
    Z_raw_sp: torch.Tensor,
    Z_std_sp: torch.Tensor,
    std_stats: dict,
    condition: str,
    tta_mode: str,
) -> Dict[int, Tuple[float, float]]:
    model.eval()
    align_head.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    for p in align_head.parameters():
        p.requires_grad_(False)

    # CRITICAL: Enable gradient flow from Tap back to query_tokens during TTA!
    old_gamma = getattr(model, "gamma_grad", None)
    if old_gamma is not None:
        model.gamma_grad = 1.0

    is_m3 = isinstance(model, Layer10SubspaceGateQFormer)
    N = len(sp["mos"])
    gt_np = sp["mos"].numpy()
    q0 = model.model.query_tokens.detach()
    max_s = max(TTA_STEPS)
    preds = {s: torch.zeros(N) for s in TTA_STEPS}

    Z_target = Z_raw_sp if is_m3 else Z_std_sp

    try:
        if tta_mode == "bs16_adamw":
            bs = 16
            for i in range(0, N, bs):
                B = min(bs, N - i)
                img = sp["vit_fp16"][i : i + B].to(DEVICE)
                ids = sp["input_ids"][i : i + B].long().to(DEVICE)
                msk = sp["mm_mask"][i : i + B].long().to(DEVICE)
                zb = Z_target[i : i + B].to(DEVICE)
                pb = sp["p_1024"][i : i + B].to(DEVICE)

                qs = q0.clone().requires_grad_(True)
                opt = torch.optim.AdamW([qs], lr=8e-4)

                for s in range(max_s + 1):
                    if s in preds:
                        with torch.no_grad():
                            p_mm, *_ = model.forward_pass(img, ids, msk, custom_queries=qs.expand(B, -1, -1))
                            preds[s][i : i + B] = p_mm.cpu()
                    if s == max_s:
                        break

                    opt.zero_grad(set_to_none=True)
                    _, zh, _, h12_seq, _ = model.forward_pass(img, ids, msk, custom_queries=qs.expand(B, -1, -1))
                    s_cos, _ = align_head(h12_seq.mean(dim=1), pb)
                    l_align = 1.0 - s_cos  # [B]
                    l_anc = 0.02 * (qs - q0).pow(2).sum()

                    if is_m3:
                        loss_tap_ps = model.l10_loss_per_sample(zh, zb)
                        loss_tap_total = loss_tap_ps.mean()
                    else:
                        loss_tap_total, loss_tap_ps = compute_std_align_loss(
                            zh, zb, std_stats, y_gt=None, aux_pred=None, per_sample_only=False
                        )

                    if condition == "C1_Pure_Tap_TTA":
                        loss = loss_tap_total + l_anc
                    elif condition == "C2_Pure_AlignHead128_TTA":
                        loss = l_align.mean() + l_anc
                    elif condition == "C3_Integrated_DynBalance_TTA":
                        if is_m3:
                            d_align = l_align.detach()
                            d_tap = loss_tap_ps.detach()
                            w_align = d_align / (d_align + d_tap + 1e-6)
                            w_tap = 1.0 - w_align
                            loss = (2.0 * (w_tap * loss_tap_ps + w_align * l_align)).mean() + l_anc
                        else:
                            # Combine per-sample weighted terms with batch DCL+VICReg scaled by mean w_tap
                            loss_batch_extra = loss_tap_total - loss_tap_ps.mean()
                            d_align = l_align.detach()
                            d_tap = (loss_tap_ps + loss_batch_extra).detach()
                            w_align = d_align / (d_align + d_tap + 1e-6)
                            w_tap = 1.0 - w_align
                            loss = (2.0 * (w_tap * loss_tap_ps + w_align * l_align)).mean() + 2.0 * w_tap.mean() * loss_batch_extra + l_anc
                    else:
                        raise ValueError(f"Unknown condition: {condition}")

                    loss.backward()
                    opt.step()

        elif tta_mode == "bs1_adamw":
            bs = 64  # Vectorized execution of B=1 independent instances
            for i in range(0, N, bs):
                B = min(bs, N - i)
                img = sp["vit_fp16"][i : i + B].to(DEVICE)
                ids = sp["input_ids"][i : i + B].long().to(DEVICE)
                msk = sp["mm_mask"][i : i + B].long().to(DEVICE)
                zb = Z_target[i : i + B].to(DEVICE)
                pb = sp["p_1024"][i : i + B].to(DEVICE)

                q_anc = q0.expand(B, -1, -1).detach()
                Qb = q_anc.clone().requires_grad_(True)
                opt = torch.optim.AdamW([Qb], lr=6e-4, eps=1e-5)

                for s in range(max_s + 1):
                    if s in preds:
                        with torch.no_grad():
                            p_mm, *_ = model.forward_pass(img, ids, msk, custom_queries=Qb)
                            preds[s][i : i + B] = p_mm.cpu()
                    if s == max_s:
                        break

                    opt.zero_grad(set_to_none=True)
                    _, zh, _, h12_seq, _ = model.forward_pass(img, ids, msk, custom_queries=Qb)
                    s_cos, _ = align_head(h12_seq.mean(dim=1), pb)
                    l_align = 1.0 - s_cos  # [B]
                    l_anc = 0.02 * (Qb - q_anc).pow(2).sum(dim=(1, 2))  # [B]

                    if is_m3:
                        loss_tap_ps = model.l10_loss_per_sample(zh, zb)
                    else:
                        _, loss_tap_ps = compute_std_align_loss(
                            zh, zb, std_stats, y_gt=None, aux_pred=None, per_sample_only=True
                        )

                    if condition == "C1_Pure_Tap_TTA":
                        ps_loss = loss_tap_ps + l_anc
                    elif condition == "C2_Pure_AlignHead128_TTA":
                        ps_loss = l_align + l_anc
                    elif condition == "C3_Integrated_DynBalance_TTA":
                        d_align = l_align.detach()
                        d_tap = loss_tap_ps.detach()
                        w_align = d_align / (d_align + d_tap + 1e-6)
                        w_tap = 1.0 - w_align
                        ps_loss = 2.0 * (w_tap * loss_tap_ps + w_align * l_align) + l_anc
                    else:
                        raise ValueError(f"Unknown condition: {condition}")

                    ps_loss.sum().backward()
                    opt.step()
    finally:
        if old_gamma is not None:
            model.gamma_grad = old_gamma

    return {s: compute_srcc_plcc(preds[s].numpy(), gt_np) for s in TTA_STEPS}


def evaluate_all_tta(
    model_name: str,
    model,
    align_head: AlignHead128,
    splits: dict,
    raw_targets: Dict[str, torch.Tensor],
    std_targets: Dict[str, torch.Tensor],
    std_stats: dict,
    zs_scores: Dict[str, Tuple[float, float]],
    summary_rows: List[dict],
    traj_rows: List[dict],
):
    conditions = [
        "C0_ZeroShot",
        "C1_Pure_Tap_TTA",
        "C2_Pure_AlignHead128_TTA",
        "C3_Integrated_DynBalance_TTA",
    ]
    for cond in conditions:
        ood_b16, ood_b1 = [], []
        for sp_n in EVAL_NAMES:
            sp = splits[sp_n]
            sr_zs, pl_zs = zs_scores[sp_n]
            if cond == "C0_ZeroShot":
                tr_b16 = {s: (sr_zs, pl_zs) for s in TTA_STEPS}
                tr_b1a = {s: (sr_zs, pl_zs) for s in TTA_STEPS}
            else:
                tr_b16 = run_tta_for_model(
                    model_name, model, align_head, sp, raw_targets[sp_n], std_targets[sp_n], std_stats, cond, "bs16_adamw"
                )
                tr_b1a = run_tta_for_model(
                    model_name, model, align_head, sp, raw_targets[sp_n], std_targets[sp_n], std_stats, cond, "bs1_adamw"
                )

            for tag, trj in [("bs16_adamw", tr_b16), ("bs1_adamw", tr_b1a)]:
                for s, (sr_s, pl_s) in trj.items():
                    traj_rows.append({
                        "model": model_name,
                        "condition": cond,
                        "dataset": sp_n,
                        "tta_mode": tag,
                        "step": s,
                        "srcc": round(sr_s, 4),
                        "plcc": round(pl_s, 4),
                        "gain": round(sr_s - sr_zs, 4),
                    })

            pos = [1, 3, 5, 10, 15]
            b16_best_s = max(pos, key=lambda s: tr_b16[s][0]) if cond != "C0_ZeroShot" else 0
            b1a_best_s = max(pos, key=lambda s: tr_b1a[s][0]) if cond != "C0_ZeroShot" else 0
            b16_best = tr_b16[b16_best_s][0]
            b1a_best = tr_b1a[b1a_best_s][0]
            if sp_n != "ID-ZeroCoT-Val (1000)":
                ood_b16.append(b16_best)
                ood_b1.append(b1a_best)

            summary_rows.append({
                "model": model_name,
                "condition": cond,
                "dataset": sp_n,
                "zs_srcc": round(sr_zs, 4),
                "zs_plcc": round(pl_zs, 4),
                "bs16_s5_srcc": round(tr_b16[5][0], 4),
                "bs16_s5_plcc": round(tr_b16[5][1], 4),
                "bs16_s5_gain": round(tr_b16[5][0] - sr_zs, 4),
                "bs16_best_step": b16_best_s,
                "bs16_best_srcc": round(b16_best, 4),
                "bs16_best_gain": round(b16_best - sr_zs, 4),
                "bs1_s5_srcc": round(tr_b1a[5][0], 4),
                "bs1_s5_plcc": round(tr_b1a[5][1], 4),
                "bs1_s5_gain": round(tr_b1a[5][0] - sr_zs, 4),
                "bs1_best_step": b1a_best_s,
                "bs1_best_srcc": round(b1a_best, 4),
                "bs1_best_gain": round(b1a_best - sr_zs, 4),
            })
            print(
                f"  [{model_name:32s} | {cond:28s} | {sp_n:22s}] ZS={sr_zs:.4f} | "
                f"BS16@5={tr_b16[5][0]:.4f} ({tr_b16[5][0]-sr_zs:+.4f}, Best@s{b16_best_s}={b16_best:.4f}) | "
                f"BS1@5={tr_b1a[5][0]:.4f} ({tr_b1a[5][0]-sr_zs:+.4f}, Best@s{b1a_best_s}={b1a_best:.4f})",
                flush=True,
            )
        print(f"  >>> [{model_name} | {cond}] OOD3 Mean Peak SRCC: BS16={np.mean(ood_b16):.4f} | BS1={np.mean(ood_b1):.4f}", flush=True)


# ==============================================================================
# 8. MAIN EXECUTION
# ==============================================================================
def main():
    t0 = time.time()
    set_seed(SEED)
    print("=" * 116, flush=True)
    print("  STEP 1 & STEP 2 CONTROLLED PROTOCOL: L9 vs L8 ASPECT-ALIGNED Q-FORMER + LP-FT + TTA", flush=True)
    print("=" * 116, flush=True)

    tmp, _, _ = load_model_and_preprocess("blip2_feature_extractor", "pretrain", is_eval=False, device="cpu")
    del tmp.visual_encoder, tmp.ln_vision
    base_state = {
        "Qformer": {k: v.detach().cpu().clone() for k, v in tmp.Qformer.state_dict().items()},
        "query_tokens": tmp.query_tokens.detach().cpu().clone(),
    }
    bert_tok = tmp.tokenizer
    del tmp
    gc.collect()

    splits = load_all_splits(bert_tok)
    raw_targets, std_targets, std_stats = prepare_sae50_and_std_stats(splits)

    summary_rows = pd.read_csv(SUMMARY_CSV).to_dict("records") if os.path.exists(SUMMARY_CSV) else []
    traj_rows = pd.read_csv(TRAJ_CSV).to_dict("records") if os.path.exists(TRAJ_CSV) else []
    diag_rows = pd.read_csv(DIAG_CSV).to_dict("records") if os.path.exists(DIAG_CSV) else []
    done_models = {r["model"] for r in summary_rows}
    if done_models:
        print(f">>> RESUME MODE: already completed models in CSV: {sorted(done_models)}", flush=True)

    # --------------------------------------------------------------------------
    # Model 0: Locked M3_L10_SubspaceGate_4x8_SAE50 + align_head128.pt
    # --------------------------------------------------------------------------
    m3_name = "M3_L10_SubspaceGate_4x8_SAE50"
    if m3_name not in done_models:
        m3 = Layer10SubspaceGateQFormer(base_state)
        m3.load_state_dict(torch.load(M3_CKPT_PATH, map_location="cpu", weights_only=False))
        m3 = m3.to(DEVICE).eval()
        ah_m3 = AlignHead128().to(DEVICE)
        ah_m3.load_state_dict(torch.load(LOCKED_ALIGNHEAD128_CKPT, map_location="cpu", weights_only=False))
        ah_m3.eval()

        d_rows, zs_m3 = run_model_diagnostics(m3_name, m3, splits, raw_targets, std_targets, std_stats)
        diag_rows.extend(d_rows)
        evaluate_all_tta(m3_name, m3, ah_m3, splits, raw_targets, std_targets, std_stats, zs_m3, summary_rows, traj_rows)
        pd.DataFrame(summary_rows).to_csv(SUMMARY_CSV, index=False)
        pd.DataFrame(traj_rows).to_csv(TRAJ_CSV, index=False)
        pd.DataFrame(diag_rows).to_csv(DIAG_CSV, index=False)
        del m3, ah_m3
        gc.collect()
        torch.cuda.empty_cache()

    # --------------------------------------------------------------------------
    # Model 1: S1_L9_MHA_Std50
    # --------------------------------------------------------------------------
    s1_name = "S1_L9_MHA_Std50"
    if s1_name not in done_models:
        s1 = S1_L9_MHA_Std50(base_state)
        s1_ckpt = os.path.join(OUT_DIR, f"{s1_name}.pt")
        ah_s1_ckpt = os.path.join(OUT_DIR, f"align_head128_{s1_name}.pt")
        if os.path.exists(s1_ckpt):
            print(f"\n>>> LOADING CACHED [{s1_name}] from {s1_ckpt}", flush=True)
            s1.load_state_dict(torch.load(s1_ckpt, map_location="cpu", weights_only=False))
            s1 = s1.to(DEVICE).eval()
        else:
            s1 = train_s1_model(s1, std_targets["Train-9000"], std_stats, splits["Train-9000"], splits["ID-ZeroCoT-Val (1000)"], epochs=10)
        if os.path.exists(ah_s1_ckpt):
            ah_s1 = AlignHead128().to(DEVICE)
            ah_s1.load_state_dict(torch.load(ah_s1_ckpt, map_location="cpu", weights_only=False))
            ah_s1.eval()
        else:
            ah_s1 = train_align_head_for_model(s1_name, s1, splits["Train-9000"], splits["ID-ZeroCoT-Val (1000)"], epochs=40)

        d_rows, zs_s1 = run_model_diagnostics(s1_name, s1, splits, raw_targets, std_targets, std_stats)
        diag_rows.extend(d_rows)
        evaluate_all_tta(s1_name, s1, ah_s1, splits, raw_targets, std_targets, std_stats, zs_s1, summary_rows, traj_rows)
        pd.DataFrame(summary_rows).to_csv(SUMMARY_CSV, index=False)
        pd.DataFrame(traj_rows).to_csv(TRAJ_CSV, index=False)
        pd.DataFrame(diag_rows).to_csv(DIAG_CSV, index=False)
        del s1, ah_s1
        gc.collect()
        torch.cuda.empty_cache()

    # --------------------------------------------------------------------------
    # Model 2: S2_L9_QKNorm_MLP_TanhBridge_LPFT (tap layer[9])
    # --------------------------------------------------------------------------
    s2_l9_name = "S2_L9_QKNorm_MLP_TanhBridge_LPFT"
    if s2_l9_name not in done_models:
        s2_l9 = Step2AspectQFormer(base_state, bert_tok, tap_layer_idx=9)
        s2_l9_ckpt = os.path.join(OUT_DIR, f"{s2_l9_name}.pt")
        ah_s2_l9_ckpt = os.path.join(OUT_DIR, f"align_head128_{s2_l9_name}.pt")
        if os.path.exists(s2_l9_ckpt):
            print(f"\n>>> LOADING CACHED [{s2_l9_name}] from {s2_l9_ckpt}", flush=True)
            s2_l9.load_state_dict(torch.load(s2_l9_ckpt, map_location="cpu", weights_only=False))
            s2_l9 = s2_l9.to(DEVICE).eval()
        else:
            s2_l9 = train_s2_lpft_model(
                s2_l9_name, s2_l9, std_targets["Train-9000"], std_stats, splits["Train-9000"], splits["ID-ZeroCoT-Val (1000)"], lp_epochs=4, ft_epochs=8
            )
        if os.path.exists(ah_s2_l9_ckpt):
            print(f"  Loading cached AlignHead128 from {ah_s2_l9_ckpt}", flush=True)
            ah_s2_l9 = AlignHead128().to(DEVICE)
            ah_s2_l9.load_state_dict(torch.load(ah_s2_l9_ckpt, map_location="cpu", weights_only=False))
            ah_s2_l9.eval()
        else:
            ah_s2_l9 = train_align_head_for_model(s2_l9_name, s2_l9, splits["Train-9000"], splits["ID-ZeroCoT-Val (1000)"], epochs=40)

        d_rows, zs_s2_l9 = run_model_diagnostics(s2_l9_name, s2_l9, splits, raw_targets, std_targets, std_stats)
        diag_rows.extend(d_rows)
        evaluate_all_tta(s2_l9_name, s2_l9, ah_s2_l9, splits, raw_targets, std_targets, std_stats, zs_s2_l9, summary_rows, traj_rows)
        pd.DataFrame(summary_rows).to_csv(SUMMARY_CSV, index=False)
        pd.DataFrame(traj_rows).to_csv(TRAJ_CSV, index=False)
        pd.DataFrame(diag_rows).to_csv(DIAG_CSV, index=False)
        del s2_l9, ah_s2_l9
        gc.collect()
        torch.cuda.empty_cache()

    # --------------------------------------------------------------------------
    # Model 3: S2_L8_CrossAttn_LPFT (control comparison at layer[8])
    # --------------------------------------------------------------------------
    s2_l8_name = "S2_L8_CrossAttn_LPFT"
    if s2_l8_name not in done_models:
        s2_l8 = Step2AspectQFormer(base_state, bert_tok, tap_layer_idx=8)
        s2_l8_ckpt = os.path.join(OUT_DIR, f"{s2_l8_name}.pt")
        ah_s2_l8_ckpt = os.path.join(OUT_DIR, f"align_head128_{s2_l8_name}.pt")
        if os.path.exists(s2_l8_ckpt):
            print(f"\n>>> LOADING CACHED [{s2_l8_name}] from {s2_l8_ckpt}", flush=True)
            s2_l8.load_state_dict(torch.load(s2_l8_ckpt, map_location="cpu", weights_only=False))
            s2_l8 = s2_l8.to(DEVICE).eval()
        else:
            s2_l8 = train_s2_lpft_model(
                s2_l8_name, s2_l8, std_targets["Train-9000"], std_stats, splits["Train-9000"], splits["ID-ZeroCoT-Val (1000)"], lp_epochs=4, ft_epochs=8
            )
        if os.path.exists(ah_s2_l8_ckpt):
            print(f"  Loading cached AlignHead128 from {ah_s2_l8_ckpt}", flush=True)
            ah_s2_l8 = AlignHead128().to(DEVICE)
            ah_s2_l8.load_state_dict(torch.load(ah_s2_l8_ckpt, map_location="cpu", weights_only=False))
            ah_s2_l8.eval()
        else:
            ah_s2_l8 = train_align_head_for_model(s2_l8_name, s2_l8, splits["Train-9000"], splits["ID-ZeroCoT-Val (1000)"], epochs=40)

        d_rows, zs_s2_l8 = run_model_diagnostics(s2_l8_name, s2_l8, splits, raw_targets, std_targets, std_stats)
        diag_rows.extend(d_rows)
        evaluate_all_tta(s2_l8_name, s2_l8, ah_s2_l8, splits, raw_targets, std_targets, std_stats, zs_s2_l8, summary_rows, traj_rows)
        del s2_l8, ah_s2_l8
        gc.collect()
        torch.cuda.empty_cache()

    pd.DataFrame(summary_rows).to_csv(SUMMARY_CSV, index=False)
    pd.DataFrame(traj_rows).to_csv(TRAJ_CSV, index=False)
    pd.DataFrame(diag_rows).to_csv(DIAG_CSV, index=False)
    print(f"\nALL STEP 1 & STEP 2 EXPERIMENTS COMPLETED IN {(time.time()-t0)/60.0:.2f} MIN!", flush=True)
    print(f"Saved: {SUMMARY_CSV}\n       {TRAJ_CSV}\n       {DIAG_CSV}", flush=True)


if __name__ == "__main__":
    main()
