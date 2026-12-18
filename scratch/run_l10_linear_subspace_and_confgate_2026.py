#!/home/ovais/miniconda/envs/qwen_vl/bin/python
"""
Minimal Layer-10 Linear Subspace Targets + Zero-Leakage Confidence Gate (2026)
==============================================================================
Fixes the phrasing-overfitting bottleneck found in `M1`/`M2` while keeping the
architecture 100% simple (Standard 12-Layer Q-Former, Layer-10 Tap ONLY, Zero Retrieval):

  1. Linear SVD-Anchored ZeroCoT Converters (Zero 4.2M-param prompt matrices or MLPs):
     - `C0_SAE50` (`[4, 50]`): Linear SVD-initialized Supervised Autoencoder (`0.3090` OOD3 SRCC,
       `0.1755` on Q-Eval vs `0.085` for non-linear MLPs).
     - `C3_LinearQ32` (`[32, 50]`): Parameter-free orthogonal prompt removal
       `x_clean = (x - x_mean) - <x - x_mean, p_hat> p_hat` + SVD-initialized linear
       `Linear(1024, 50)` encoders/decoders + 128-param `32x4` linear query-mixing matrix `A`
       aligned to `Train-9000` anchor Layer-10 queries `H10_tr`.

  2. Two Clean Layer-10 Subspace-Gated Q-Former Models:
     - `M3_L10_SubspaceGate_4x8_SAE50`:       `gate_4x8` + `C0_SAE50` (`[4, 50]`)
     - `M4_L10_SubspaceGate_32Slot_LinearQ32`: `gate_32`  + `C3_LinearQ32` (`[32, 50]`)

  3. Zero-Leakage Layer-10 Confidence Gate (`g(x)`) for Pure `query_tokens` TTA:
     Calibrated strictly on `Train-9000` (`z_bar_tr`, 75th-pct norm `sigma_tr`, median L10
     cosine `tau_tr`; zero OOD access):
       `g^(t)(x) = clamp(||z_desc(x) - z_bar_tr||_2 / sigma_tr, 0, 1) * I[cos(z_hat_L10^(t)(x), z_desc(x)) < tau_tr]`
     Evaluated side-by-side (Ungated vs Confidence-Gated) across `bs=16` and `bs=1`,
     and merged with `M0`, `M1`, `M2` into a unified master CSV.
"""

import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import gc
import time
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
# CONFIG & PATHS
# ==============================================================================
SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
QFORMER_DIM = 768
DIM_Z = 50
TAP_LAYER = 10
TTA_STEPS = (0, 1, 3, 5, 10, 15)

BASE_DIR = "/home/ovais/QFormer_IQA_TTA/checkpoints/master_ablations_2026/l10_base_correction_zerocot"
OUT_DIR = "/home/ovais/QFormer_IQA_TTA/checkpoints/master_ablations_2026/l10_linear_subspace_confgate"
os.makedirs(OUT_DIR, exist_ok=True)

CACHE_PT = os.path.join(BASE_DIR, "zerocot_evaclip_prompt_cache.pt")
ANCHOR_PT = os.path.join(BASE_DIR, "anchor_l10_queries_train9k.pt")
PREV_CONV_CSV = os.path.join(BASE_DIR, "part1_zerocot_converters.csv")
PREV_MAIN_CSV = os.path.join(BASE_DIR, "part2_l10_base_correction_tta.csv")

CONV_CSV = os.path.join(OUT_DIR, "part1_linear_vs_mlp_converters.csv")
MAIN_CSV = os.path.join(OUT_DIR, "part2_l10_linear_and_confgate_tta.csv")
TRAJ_CSV = os.path.join(OUT_DIR, "part3_l10_linear_and_confgate_trajectories.csv")
UNIFIED_CSV = os.path.join(OUT_DIR, "part4_unified_m0_to_m4_comparison.csv")

EVALMI_TRAIN_CSV = "/home/ovais/QFormer_IQA_TTA/Evalmi_new/evalmi_train_full_gen_responses_PT1.csv"
NOCOT_QWEN_CSV = "/home/ovais/QFormer_IQA_TTA/checkpoints/evalmi_train_32k_zero_cot/evalmi_train_32k_prompted_Qwen3-VL-8B.csv"
NOCOT_EVACLIP_32K_PT = "/home/ovais/QFormer_IQA_TTA/checkpoints/linear50_nocot_qwen3vl_attnpool_layer10_seed42/evalmi_32k_nocot_qwen3vl_evaclip1024.pt"

TRAIN10K_VIT_PT = "/home/ovais/QFormer_IQA_TTA/scratch/evalmi_train_10k_seed42_vit_cache.pt"
EVALMI_VAL800_PT = "/home/ovais/QFormer_IQA_TTA/scratch/evalmi_val_800_metagate_features.pt"
CROSS3_VIT_PT = "/home/ovais/QFormer_IQA_TTA/scratch/cross3_vit_cache.pt"

NOCOT_CROSS_DIR = "/home/ovais/QFormer_IQA_TTA/checkpoints/cross_dataset_4desc_nocot"
OOD_SPECS = [
    ("AGHI-QA (800)", os.path.join(NOCOT_CROSS_DIR, "AGHI-QA_800_nocot_4desc.csv")),
    ("AGIQA-20K (800)", os.path.join(NOCOT_CROSS_DIR, "A20K_800_nocot_4desc.csv")),
    ("Q-Eval (800)", os.path.join(NOCOT_CROSS_DIR, "Q-Eval_800_nocot_4desc.csv")),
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


def sym_infonce(a: torch.Tensor, b: torch.Tensor, temp: float = 0.07) -> torch.Tensor:
    an, bn = F.normalize(a, dim=-1), F.normalize(b, dim=-1)
    logits = (an @ bn.T) / temp
    y = torch.arange(a.size(0), device=a.device)
    return 0.5 * (F.cross_entropy(logits, y) + F.cross_entropy(logits.T, y))


# ==============================================================================
# 1. DATA & CACHED ZEROCOT LOADER
# ==============================================================================
def load_all_splits(bert_tok) -> Tuple[dict, Optional[dict]]:
    print("\n>>> [STEP 1] LOADING CACHED ZEROCOT SPLITS & EMBEDDINGS", flush=True)
    assert os.path.exists(CACHE_PT), f"Missing cached embeddings: {CACHE_PT}"
    assert os.path.exists(ANCHOR_PT), f"Missing cached anchor queries: {ANCHOR_PT}"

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

    val800 = None
    if os.path.exists(EVALMI_VAL800_PT):
        dv8 = torch.load(EVALMI_VAL800_PT, map_location="cpu", weights_only=False)
        if "cached_batches" in dv8:
            ord_i = torch.cat([b["idxs"] for b in dv8["cached_batches"]], dim=0)
            inv = torch.argsort(ord_i)
            v8_vit = torch.cat([b["img_emb"].half() for b in dv8["cached_batches"]], dim=0)[inv].contiguous()
            v8_ids, v8_msk = pretok(dv8["df"]["prompt"].fillna("").astype(str).tolist())
            val800 = {"mos": dv8["gt"].float(), "vit_fp16": v8_vit, "input_ids": v8_ids, "mm_mask": v8_msk}

    del d_vit, cross_vit, tcache
    gc.collect()
    print("  Loaded Train-9000, ID-ZeroCoT-Val (1000), EvalMI-Val (800), and 3x800 OOD ZeroCoT splits.", flush=True)
    return splits, val800


# ==============================================================================
# 2. LINEAR SVD-ANCHORED CONVERTERS (`C0_SAE50` vs `C3_LinearQ32`)
# ==============================================================================
class ZeroCoTSAE50(nn.Module):
    """Exact Linear SVD-Initialized `[4, 50]` SAE Converter (`C0_SAE50`)."""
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


class LinearDesc2Query32(nn.Module):
    """
    Purely Linear SVD-Anchored `4 -> 32` Query Converter (`C3_LinearQ32`):
      1. Parameter-free orthogonal prompt removal:
           `x_clean_k = (x_k - x_mean_k) - <x_k - x_mean_k, p_hat> p_hat`
      2. Linear SVD-initialized `1024 -> 50` encoder & `50 -> 1024` reconstruction regularizer.
      3. 128-parameter `32 x 4` linear query-mixing matrix `A` initialized to the `4x8` block
         identity and aligned to `Train-9000` Layer-10 visual queries `H10_tr`.
    """
    def __init__(self, x_mean: torch.Tensor, p_mean: torch.Tensor):
        super().__init__()
        self.register_buffer("x_mean", x_mean.clone())
        self.register_buffer("p_mean", p_mean.clone())

        A0 = torch.zeros(32, 4)
        for k in range(4):
            A0[8 * k : 8 * (k + 1), k] = 1.0
        self.register_buffer("A0", A0)

        self.encs = nn.ModuleList([nn.Linear(1024, DIM_Z, bias=False) for _ in range(4)])
        self.decs = nn.ModuleList([nn.Linear(DIM_Z, 1024, bias=False) for _ in range(4)])
        self.preds = nn.ModuleList([nn.Linear(DIM_Z, 1) for _ in range(4)])
        self.A = nn.Parameter(A0.clone())  # 128 parameters total

        self.vis_p32 = nn.Linear(QFORMER_DIM, DIM_Z)
        self.mos_probe = nn.Linear(4 * DIM_Z, 1)

    def clean_input(self, x: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        xc = x.float() - self.x_mean.unsqueeze(0)          # [B, 4, 1024]
        pc = p.float() - self.p_mean.unsqueeze(0)          # [B, 1024]
        p_hat = F.normalize(pc, dim=-1, eps=1e-6)          # [B, 1024]
        proj = (xc * p_hat.unsqueeze(1)).sum(dim=-1, keepdim=True) * p_hat.unsqueeze(1)
        return xc - proj                                   # [B, 4, 1024]

    def forward_z4_z32(self, x: torch.Tensor, p: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x_clean = self.clean_input(x, p)
        z4 = torch.stack([self.encs[k](x_clean[:, k, :]) for k in range(4)], dim=1)  # [B, 4, 50]
        z32 = torch.einsum("qk,bkd->bqd", self.A, z4)                                # [B, 32, 50]
        return x_clean, z4, z32

    @torch.no_grad()
    def encode_split(self, sp: dict) -> torch.Tensor:
        self.eval()
        _, _, z32 = self.forward_z4_z32(sp["x_1024"].to(DEVICE), sp["p_1024"].to(DEVICE))
        return z32.cpu()

    @torch.no_grad()
    def predict_mos_from_z32(self, z32: torch.Tensor) -> torch.Tensor:
        B = z32.size(0)
        g4 = z32.view(B, 4, 8, DIM_Z).mean(dim=2).reshape(B, 4 * DIM_Z)
        return self.mos_probe(g4).squeeze(-1)


def train_linear_converters(splits: dict, anchor: dict) -> Dict[str, Dict[str, torch.Tensor]]:
    print("\n>>> [STEP 2] TRAINING LINEAR CONVERTERS (`C0_SAE50` & `C3_LinearQ32`) ON TRAIN-9000", flush=True)
    tr = splits["Train-9000"]
    X_tr = tr["x_1024"].float()
    P_tr = tr["p_1024"].float()
    y_tr = tr["mos"]
    H10_tr = anchor["H10_tr_fp16"]

    x_mean = X_tr.mean(dim=0).to(DEVICE)
    p_mean = P_tr.mean(dim=0).to(DEVICE)
    ld = DataLoader(TensorDataset(torch.arange(len(y_tr))), batch_size=256, shuffle=True, drop_last=True)

    # 1. C0_SAE50 (Exact match to previous run)
    set_seed(SEED)
    c0 = ZeroCoTSAE50().to(DEVICE)
    with torch.no_grad():
        for k in range(4):
            xm = X_tr[:, k, :].mean(dim=0).to(DEVICE)
            _, _, Vh = torch.linalg.svd(X_tr[:, k, :].to(DEVICE) - xm.unsqueeze(0), full_matrices=False)
            Vd = Vh[:DIM_Z, :]
            c0.encs[k].weight.copy_(Vd); c0.encs[k].bias.copy_(-Vd @ xm)
            c0.decs[k].weight.copy_(Vd.T); c0.decs[k].bias.copy_(xm)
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
            loss.backward(); opt0.step()
        sch0.step()

    # 2. C3_LinearQ32 (SVD-initialized, parameter-free prompt-cleaned, 128-param 32x4 query routing)
    set_seed(SEED)
    c3 = LinearDesc2Query32(x_mean, p_mean).to(DEVICE)
    with torch.no_grad():
        xc_all = c3.clean_input(X_tr.to(DEVICE), P_tr.to(DEVICE))
        for k in range(4):
            _, _, Vh = torch.linalg.svd(xc_all[:, k, :], full_matrices=False)
            Vd = Vh[:DIM_Z, :]
            c3.encs[k].weight.copy_(Vd)
            c3.decs[k].weight.copy_(Vd.T)
        del xc_all

    opt3 = torch.optim.AdamW(c3.parameters(), lr=1.8e-3, weight_decay=2e-4)
    sch3 = torch.optim.lr_scheduler.CosineAnnealingLR(opt3, T_max=50)
    for _ in range(50):
        c3.train()
        for (bi,) in ld:
            xb, pb, yb = X_tr[bi].to(DEVICE), P_tr[bi].to(DEVICE), y_tr[bi].to(DEVICE)
            hb32 = H10_tr[bi].float().to(DEVICE)
            opt3.zero_grad(set_to_none=True)

            x_clean, Z4, Z32 = c3.forward_z4_z32(xb, pb)
            V32 = c3.vis_p32(hb32)

            rec = sum(F.mse_loss(c3.decs[k](Z4[:, k, :]), x_clean[:, k, :]) for k in range(4)) / 4.0
            pm = sum(F.mse_loss(c3.preds[k](Z4[:, k, :]).squeeze(-1), yb) for k in range(4)) / 4.0

            g4 = Z32.view(len(bi), 4, 8, DIM_Z).mean(dim=2).reshape(len(bi), 4 * DIM_Z)
            ym = c3.mos_probe(g4).squeeze(-1)

            l_align = (1.0 - F.cosine_similarity(Z32, V32, dim=-1)).mean()
            l_nce = sym_infonce(Z32.mean(dim=1), V32.mean(dim=1))
            l_a_reg = (c3.A - c3.A0).pow(2).mean()

            loss = 1.2 * rec + 2.0 * pm + 0.8 * mos_loss_fn(ym, yb) + 0.45 * l_align + 0.25 * l_nce + 0.20 * l_a_reg
            loss.backward(); opt3.step()
        sch3.step()

    all_convs = {"C0_SAE50": c0, "C3_LinearQ32": c3}
    targets = {k: {} for k in all_convs}
    new_rows = []
    eval_names = ["ID-ZeroCoT-Val (1000)", "AGHI-QA (800)", "AGIQA-20K (800)", "Q-Eval (800)"]

    for cname, cm in all_convs.items():
        targets[cname]["Train-9000"] = cm.encode_split(splits["Train-9000"])
        ood_s = []
        for sp_n in eval_names:
            Z = cm.encode_split(splits[sp_n])
            targets[cname][sp_n] = Z
            with torch.no_grad():
                Zg = Z.to(DEVICE)
                if cname == "C3_LinearQ32":
                    pred = cm.predict_mos_from_z32(Zg).cpu().numpy()
                else:
                    pred = cm.mos_probe(Zg.reshape(len(Z), -1)).squeeze(-1).cpu().numpy()
            sr, pl = compute_srcc_plcc(pred, splits[sp_n]["mos"].numpy())
            if sp_n != "ID-ZeroCoT-Val (1000)":
                ood_s.append(sr)
            new_rows.append({"converter": cname, "shape": f"[{Z.size(1)}, {Z.size(2)}]", "dataset": sp_n, "desc_mos_srcc": round(sr, 4), "desc_mos_plcc": round(pl, 4)})
        print(f"  [{cname:16s}] Standalone ZeroCoT->MOS OOD3 Mean SRCC = {np.mean(ood_s):.4f} (AGHI={ood_s[0]:.4f}, A20K={ood_s[1]:.4f}, QEval={ood_s[2]:.4f})", flush=True)

    df_new = pd.DataFrame(new_rows)
    if os.path.exists(PREV_CONV_CSV):
        df_prev = pd.read_csv(PREV_CONV_CSV)
        df_prev = df_prev[df_prev["converter"].isin(["C1_QIB50", "C2_Desc2Query32"])]
        df_new = pd.concat([df_new[df_new["converter"] == "C0_SAE50"], df_prev, df_new[df_new["converter"] == "C3_LinearQ32"]], ignore_index=True)
    df_new.to_csv(CONV_CSV, index=False)
    return targets


# ==============================================================================
# 3. STANDARD 12-LAYER Q-FORMER + LAYER-10 SUBSPACE GATE
# ==============================================================================
class Layer10SubspaceGateQFormer(nn.Module):
    """
    Exact same standard 12-layer BLIP-2 Q-Former + Layer-10 Subspace Gate as `M1`/`M2`:
      - `mode="gate_4x8"`: Direct `4x8` query slices (`Linear(768, 50)`) + 1-line L10 Subspace Gate.
      - `mode="gate_32"`:  Direct `32`-slot linear tap (`Linear(768, 50)`) + 1-line L10 Subspace Gate.
    """
    def __init__(self, base_state: dict, mode: str = "gate_4x8"):
        super().__init__()
        self.mode = mode
        m, _, _ = load_model_and_preprocess("blip2_feature_extractor", "pretrain", is_eval=False, device="cpu")
        del m.visual_encoder, m.ln_vision
        m.Qformer.load_state_dict(base_state["Qformer"])
        m.query_tokens.data.copy_(base_state["query_tokens"])
        self.model = m.to(DEVICE)

        self.regressor_mm = nn.Sequential(nn.Linear(QFORMER_DIM, 256), nn.ReLU(), nn.Linear(256, 1))

        if mode == "gate_4x8":
            self.down_ln = nn.ModuleList([nn.LayerNorm(QFORMER_DIM) for _ in range(4)])
            self.W_down = nn.ModuleList([nn.Linear(QFORMER_DIM, DIM_Z) for _ in range(4)])
            self.W_up = nn.ModuleList([nn.Linear(DIM_Z, QFORMER_DIM) for _ in range(4)])
            self.up_ln = nn.ModuleList([nn.LayerNorm(QFORMER_DIM) for _ in range(4)])
        elif mode == "gate_32":
            self.down_ln = nn.LayerNorm(QFORMER_DIM)
            self.W_down = nn.Linear(QFORMER_DIM, DIM_Z)
            self.W_up = nn.Linear(DIM_Z, QFORMER_DIM)
            self.up_ln = nn.LayerNorm(QFORMER_DIM)
        else:
            raise ValueError(f"Unknown mode: {mode}")

        self._z_hat_l10 = None
        self._override_z_desc = None
        self.model.Qformer.bert.encoder.layer[TAP_LAYER - 1].register_forward_hook(self._hook_layer10)

    def _lift_z_to_32(self, z: torch.Tensor) -> torch.Tensor:
        B = z.size(0)
        if self.mode == "gate_4x8":
            u4 = torch.stack([self.up_ln[k](self.W_up[k](z[:, k, :])) for k in range(4)], dim=1)
            return u4.unsqueeze(2).expand(B, 4, 8, QFORMER_DIM).reshape(B, 32, QFORMER_DIM)
        return self.up_ln(self.W_up(z))

    def _hook_layer10(self, module, inp, out):
        seq = out[0]
        hq = seq[:, :32, :].float()
        hp = seq[:, 32:, :]
        B = hq.size(0)

        if self._override_z_desc is not None:
            u_desc = self._lift_z_to_32(self._override_z_desc).to(seq.dtype)
            return (torch.cat([u_desc, hp], dim=1),) + out[1:]

        if self.mode == "gate_4x8":
            hg = hq.view(B, 4, 8, QFORMER_DIM).mean(dim=2)
            z_hat = torch.stack([self.W_down[k](self.down_ln[k](hg[:, k, :])) for k in range(4)], dim=1)
        else:
            z_hat = self.W_down(self.down_ln(hq))

        self._z_hat_l10 = z_hat
        u_hat = self._lift_z_to_32(z_hat)

        if self.training:
            s = (torch.rand((B, 1, 1), device=hq.device) > 0.50).float()
        else:
            s = 0.50
        hq_gated = ((1.0 - s) * u_hat + s * hq).to(seq.dtype)
        return (torch.cat([hq_gated, hp], dim=1),) + out[1:]

    def forward_pass(
        self,
        img_fp16: torch.Tensor,
        ids: torch.Tensor,
        msk: torch.Tensor,
        custom_queries: Optional[torch.Tensor] = None,
        override_z: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B = img_fp16.size(0)
        att = torch.ones((B, img_fp16.size(1)), dtype=torch.long, device=DEVICE)
        q_in = custom_queries if custom_queries is not None else self.model.query_tokens.expand(B, -1, -1)
        self._override_z_desc = override_z
        try:
            with torch.amp.autocast("cuda", dtype=torch.float16):
                mm_out = self.model.Qformer.bert(
                    ids, query_embeds=q_in, attention_mask=msk, encoder_hidden_states=img_fp16, encoder_attention_mask=att, return_dict=True
                )
        finally:
            self._override_z_desc = None
        h12_mean = mm_out.last_hidden_state[:, :32, :].float().mean(dim=1)
        pred_mm = self.regressor_mm(h12_mean).squeeze(-1)
        return pred_mm, self._z_hat_l10

    def l10_loss_per_sample(self, z_hat: torch.Tensor, z_tgt: torch.Tensor) -> torch.Tensor:
        cos_d = 1.0 - F.cosine_similarity(z_hat, z_tgt, dim=-1)
        hub_d = F.smooth_l1_loss(z_hat, z_tgt, reduction="none", beta=0.10).mean(dim=-1) * 10.0
        return (cos_d + 0.50 * hub_d).mean(dim=-1)


# ==============================================================================
# 4. TRAINING, SOURCE-ONLY CONFIDENCE GATE CALIBRATION & TTA EVALUATION
# ==============================================================================
@torch.no_grad()
def eval_zs(model: Layer10SubspaceGateQFormer, sp: dict, bs: int = 64) -> Tuple[float, float]:
    model.eval()
    ps = []
    for i in range(0, len(sp["mos"]), bs):
        p, _ = model.forward_pass(
            sp["vit_fp16"][i : i + bs].to(DEVICE),
            sp["input_ids"][i : i + bs].long().to(DEVICE),
            sp["mm_mask"][i : i + bs].long().to(DEVICE),
        )
        ps.append(p.cpu())
    return compute_srcc_plcc(torch.cat(ps).numpy(), sp["mos"].numpy())


def train_model(name: str, model: Layer10SubspaceGateQFormer, Z_tr: torch.Tensor, tr_sp: dict, va_sp: dict, epochs: int = 10):
    print(f"\n>>> TRAINING [{name}] (10 Epochs on Train-9000, Layer-10 Tap ONLY)", flush=True)
    set_seed(SEED)
    model = model.to(DEVICE)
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
            zb = Z_tr[bi].to(DEVICE, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            pred_mm, z_hat = model.forward_pass(img, ids, msk)
            loss = mos_loss_fn(pred_mm, yb) + 0.60 * model.l10_loss_per_sample(z_hat, zb).mean()

            pred_from_z, _ = model.forward_pass(img, ids, msk, override_z=zb)
            loss = loss + 0.30 * mos_loss_fn(pred_from_z, yb)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sch.step()

        sr, _ = eval_zs(model, va_sp)
        if sr > best_sr:
            best_sr = sr
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep in (2, 5, 8, 10):
            print(f"  [{name}] Ep {ep:02d}/{epochs} | ID-Val SRCC={sr:.4f} (Best={best_sr:.4f}) | {time.time()-t0:.0f}s", flush=True)

    model.load_state_dict(best_sd)
    torch.save(best_sd, os.path.join(OUT_DIR, f"{name}.pt"))
    model.eval()
    return model


@torch.no_grad()
def calibrate_source_conf_gate(model: Layer10SubspaceGateQFormer, tr_sp: dict, Z_tr: torch.Tensor, bs: int = 64) -> dict:
    """Computes `z_bar_tr`, `sigma_tr` (75th-pct norm), and `tau_tr` (median L10 cosine) strictly on Train-9000."""
    model.eval()
    cos_all = []
    for i in range(0, len(tr_sp["mos"]), bs):
        _, zh = model.forward_pass(
            tr_sp["vit_fp16"][i : i + bs].to(DEVICE),
            tr_sp["input_ids"][i : i + bs].long().to(DEVICE),
            tr_sp["mm_mask"][i : i + bs].long().to(DEVICE),
        )
        zb = Z_tr[i : i + bs].to(DEVICE)
        cos_all.append(F.cosine_similarity(zh, zb, dim=-1).mean(dim=-1).cpu())
    cos_tr = torch.cat(cos_all, dim=0)

    z_bar_tr = Z_tr.float().mean(dim=0, keepdim=True)  # [1, K, 50]
    spec_tr = (Z_tr.float() - z_bar_tr).flatten(1).norm(dim=1)
    sigma_tr = float(torch.quantile(spec_tr, 0.75).item())
    tau_tr = float(torch.quantile(cos_tr, 0.50).item())
    print(f"  [Source Gate Stats on Train-9000] sigma_tr={sigma_tr:.4f} | tau_tr (median L10 cos)={tau_tr:.4f}", flush=True)
    return {"z_bar_tr": z_bar_tr.to(DEVICE), "sigma_tr": sigma_tr, "tau_tr": tau_tr}


def compute_gate_weight(z_hat: torch.Tensor, z_tgt: torch.Tensor, gate_cfg: dict) -> torch.Tensor:
    """
    Zero-leakage per-sample gate:
      `g(x) = clamp(||z_desc(x) - z_bar_tr||_2 / sigma_tr, 0, 1) * I[cos(z_hat_L10(x), z_desc(x)) < tau_tr]`
    """
    spec = (z_tgt - gate_cfg["z_bar_tr"]).flatten(1).norm(dim=1)
    w_spec = torch.clamp(spec / max(gate_cfg["sigma_tr"], 1e-6), 0.0, 1.0)
    cos_now = F.cosine_similarity(z_hat.detach(), z_tgt, dim=-1).mean(dim=-1)
    agree_mask = (cos_now < gate_cfg["tau_tr"]).float()
    return w_spec * agree_mask


def eval_l10_grad_alignment(model: Layer10SubspaceGateQFormer, sp: dict, Z_sp: torch.Tensor, gate_cfg: dict, bs: int = 32) -> dict:
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    q0 = model.model.query_tokens.detach()
    jac_list, ora_list, cos_list, g0_list, preds = [], [], [], [], []

    for i in range(0, len(sp["mos"]), bs):
        B = min(bs, len(sp["mos"]) - i)
        img = sp["vit_fp16"][i : i + B].to(DEVICE)
        ids = sp["input_ids"][i : i + B].long().to(DEVICE)
        msk = sp["mm_mask"][i : i + B].long().to(DEVICE)
        zb = Z_sp[i : i + B].to(DEVICE)
        yb = sp["mos"][i : i + B].to(DEVICE)

        Qb = q0.expand(B, -1, -1).clone().requires_grad_(True)
        y_mm, z_hat = model.forward_pass(img, ids, msk, custom_queries=Qb)
        l_tap = model.l10_loss_per_sample(z_hat, zb)

        g_y = torch.autograd.grad(y_mm.sum(), Qb, retain_graph=True)[0].reshape(B, -1)
        g_l = torch.autograd.grad(l_tap.sum(), Qb, retain_graph=False)[0].reshape(B, -1)

        dcos = F.cosine_similarity(-g_l, g_y, dim=-1)
        ocos = torch.sign(yb - y_mm.detach()) * dcos
        with torch.no_grad():
            jac_list.append(dcos.abs().cpu())
            ora_list.append(ocos.cpu())
            cos_list.append(F.cosine_similarity(z_hat, zb, dim=-1).mean(dim=-1).cpu())
            g0_list.append(compute_gate_weight(z_hat, zb, gate_cfg).cpu())
            preds.append(y_mm.detach().cpu())

    sr, pl = compute_srcc_plcc(torch.cat(preds).numpy(), sp["mos"].numpy())
    return {
        "zs_srcc": sr,
        "zs_plcc": pl,
        "l10_cos": float(torch.cat(cos_list).mean().item()),
        "mean_gate_g0": float(torch.cat(g0_list).mean().item()),
        "jac_align": float(torch.cat(jac_list).mean().item()),
        "oracle_grad_cos": float(torch.cat(ora_list).mean().item()),
    }


def run_l10_only_tta(
    model: Layer10SubspaceGateQFormer,
    sp: dict,
    Z_sp: torch.Tensor,
    tta_mode: str,
    gate_cfg: Optional[dict] = None,
) -> Dict[int, Tuple[float, float]]:
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    N = len(sp["mos"])
    gt_np = sp["mos"].numpy()
    q0 = model.model.query_tokens.detach()
    max_s = max(TTA_STEPS)
    preds = {s: torch.zeros(N) for s in TTA_STEPS}

    if tta_mode == "bs16_adamw":
        bs = 16
        for i in range(0, N, bs):
            B = min(bs, N - i)
            img = sp["vit_fp16"][i : i + B].to(DEVICE)
            ids = sp["input_ids"][i : i + B].long().to(DEVICE)
            msk = sp["mm_mask"][i : i + B].long().to(DEVICE)
            zb = Z_sp[i : i + B].to(DEVICE)
            qs = q0.clone().requires_grad_(True)
            opt = torch.optim.AdamW([qs], lr=8e-4)
            for s in range(max_s + 1):
                if s in preds:
                    with torch.no_grad():
                        p, _ = model.forward_pass(img, ids, msk, custom_queries=qs.expand(B, -1, -1))
                        preds[s][i : i + B] = p.cpu()
                if s == max_s:
                    break
                opt.zero_grad(set_to_none=True)
                _, zh = model.forward_pass(img, ids, msk, custom_queries=qs.expand(B, -1, -1))
                l_ps = model.l10_loss_per_sample(zh, zb)
                if gate_cfg is None:
                    l_ps.mean().backward()
                    opt.step()
                else:
                    gb = compute_gate_weight(zh, zb, gate_cfg)
                    g_sum = float(gb.sum().item())
                    if g_sum > 1e-6:
                        qs_prev = qs.detach().clone()
                        w_norm = gb / g_sum
                        (w_norm * l_ps).sum().backward()
                        opt.step()
                        g_mean = float(gb.mean().item())
                        with torch.no_grad():
                            qs.copy_(qs_prev + g_mean * (qs - qs_prev))
    else:
        bs = 64
        for i in range(0, N, bs):
            B = min(bs, N - i)
            img = sp["vit_fp16"][i : i + B].to(DEVICE)
            ids = sp["input_ids"][i : i + B].long().to(DEVICE)
            msk = sp["mm_mask"][i : i + B].long().to(DEVICE)
            zb = Z_sp[i : i + B].to(DEVICE)
            q_anc = q0.expand(B, -1, -1).detach()
            Qb = q_anc.clone().requires_grad_(True)
            if tta_mode == "bs1_adamw":
                opt = torch.optim.AdamW([Qb], lr=6e-4, eps=1e-5)

            for s in range(max_s + 1):
                if s in preds:
                    with torch.no_grad():
                        p, _ = model.forward_pass(img, ids, msk, custom_queries=Qb)
                        preds[s][i : i + B] = p.cpu()
                if s == max_s:
                    break

                if tta_mode == "bs1_adamw":
                    opt.zero_grad(set_to_none=True)
                    _, zh = model.forward_pass(img, ids, msk, custom_queries=Qb)
                    loss = (model.l10_loss_per_sample(zh, zb) + 0.02 * (Qb - q_anc).pow(2).sum(dim=(1, 2))).sum()
                    if gate_cfg is None:
                        loss.backward()
                        opt.step()
                    else:
                        gb = compute_gate_weight(zh, zb, gate_cfg)
                        if float(gb.sum().item()) > 1e-6:
                            Qb_prev = Qb.detach().clone()
                            loss.backward()
                            opt.step()
                            with torch.no_grad():
                                Qb.copy_(Qb_prev + gb.view(B, 1, 1) * (Qb - Qb_prev))
                elif tta_mode == "bs1_ngd":
                    if Qb.grad is not None:
                        Qb.grad.zero_()
                    _, zh = model.forward_pass(img, ids, msk, custom_queries=Qb)
                    model.l10_loss_per_sample(zh, zb).sum().backward()
                    with torch.no_grad():
                        gn = Qb.grad.flatten(1).norm(dim=1).view(B, 1, 1).clamp_min(1e-6)
                        step_u = 2.0e-2 * (Qb.grad / gn) + 4e-4 * (Qb - q_anc)
                        if gate_cfg is not None:
                            gb = compute_gate_weight(zh, zb, gate_cfg).view(B, 1, 1)
                            step_u = gb * step_u
                        Qb.sub_(step_u)

    return {s: compute_srcc_plcc(preds[s].numpy(), gt_np) for s in TTA_STEPS}


def main():
    t0 = time.time()
    set_seed(SEED)
    print("=" * 116, flush=True)
    print("  LAYER-10 LINEAR SUBSPACE TARGETS + ZERO-LEAKAGE CONFIDENCE GATE BENCHMARK (ZERO RETRIEVAL)", flush=True)
    print("=" * 116, flush=True)

    tmp, _, _ = load_model_and_preprocess("blip2_feature_extractor", "pretrain", is_eval=False, device="cpu")
    del tmp.visual_encoder, tmp.ln_vision
    base_state = {
        "Qformer": {k: v.detach().cpu().clone() for k, v in tmp.Qformer.state_dict().items()},
        "query_tokens": tmp.query_tokens.detach().cpu().clone(),
    }
    bert_tok = tmp.tokenizer
    del tmp; gc.collect()

    splits, val800 = load_all_splits(bert_tok)
    anchor = torch.load(ANCHOR_PT, map_location="cpu", weights_only=False)
    targets = train_linear_converters(splits, anchor)
    del anchor; gc.collect()

    specs = [
        ("M3_L10_SubspaceGate_4x8_SAE50",         "gate_4x8", "C0_SAE50"),
        ("M4_L10_SubspaceGate_32Slot_LinearQ32",  "gate_32",  "C3_LinearQ32"),
    ]
    eval_names = ["ID-ZeroCoT-Val (1000)", "AGHI-QA (800)", "AGIQA-20K (800)", "Q-Eval (800)"]
    main_rows, traj_rows = [], []

    for mname, mode_str, ckey in specs:
        mod = Layer10SubspaceGateQFormer(base_state, mode=mode_str)
        mod = train_model(mname, mod, targets[ckey]["Train-9000"], splits["Train-9000"], splits["ID-ZeroCoT-Val (1000)"], epochs=10)
        v8_sr, _ = eval_zs(mod, val800) if val800 is not None else (0.0, 0.0)
        gate_cfg = calibrate_source_conf_gate(mod, splits["Train-9000"], targets[ckey]["Train-9000"])

        for sp_n in eval_names:
            sp, Z = splits[sp_n], targets[ckey][sp_n]
            diag = eval_l10_grad_alignment(mod, sp, Z, gate_cfg)

            for gate_label, g_arg in [("ungated", None), ("conf_gated", gate_cfg)]:
                tr_b16 = run_l10_only_tta(mod, sp, Z, "bs16_adamw", gate_cfg=g_arg)
                tr_b1a = run_l10_only_tta(mod, sp, Z, "bs1_adamw", gate_cfg=g_arg)
                tr_b1n = run_l10_only_tta(mod, sp, Z, "bs1_ngd", gate_cfg=g_arg)

                for tag, trj in [("bs16_adamw", tr_b16), ("bs1_adamw", tr_b1a), ("bs1_ngd", tr_b1n)]:
                    for s, (sr_s, pl_s) in trj.items():
                        traj_rows.append({
                            "model": mname,
                            "gate": gate_label,
                            "dataset": sp_n,
                            "tta_mode": tag,
                            "step": s,
                            "srcc": round(sr_s, 4),
                            "plcc": round(pl_s, 4),
                            "gain": round(sr_s - diag["zs_srcc"], 4),
                        })

                pos = [1, 3, 5, 10, 15]
                b16_best = max(pos, key=lambda s: tr_b16[s][0])
                b1a_best = max(pos, key=lambda s: tr_b1a[s][0])
                b1n_best = max(pos, key=lambda s: tr_b1n[s][0])

                row = {
                    "model": f"{mname} [{gate_label}]",
                    "base_model": mname,
                    "gate": gate_label,
                    "converter": ckey,
                    "dataset": sp_n,
                    "evalmi_val800_zs": round(v8_sr, 4),
                    "zs_srcc": round(diag["zs_srcc"], 4),
                    "zs_plcc": round(diag["zs_plcc"], 4),
                    "l10_cos": round(diag["l10_cos"], 4),
                    "mean_gate_g0": round(diag["mean_gate_g0"], 4) if gate_label == "conf_gated" else 1.0,
                    "jac_align": round(diag["jac_align"], 4),
                    "oracle_grad_cos": round(diag["oracle_grad_cos"], 4),
                    "bs16_s5_srcc": round(tr_b16[5][0], 4),
                    "bs16_s5_gain": round(tr_b16[5][0] - diag["zs_srcc"], 4),
                    "bs16_best_srcc": round(tr_b16[b16_best][0], 4),
                    "bs1_adamw_s5_srcc": round(tr_b1a[5][0], 4),
                    "bs1_adamw_s10_srcc": round(tr_b1a[10][0], 4),
                    "bs1_adamw_s5_gain": round(tr_b1a[5][0] - diag["zs_srcc"], 4),
                    "bs1_adamw_best_step": b1a_best,
                    "bs1_adamw_best_srcc": round(tr_b1a[b1a_best][0], 4),
                    "bs1_adamw_best_gain": round(tr_b1a[b1a_best][0] - diag["zs_srcc"], 4),
                    "bs1_ngd_s5_srcc": round(tr_b1n[5][0], 4),
                    "bs1_ngd_s10_srcc": round(tr_b1n[10][0], 4),
                    "bs1_ngd_s5_gain": round(tr_b1n[5][0] - diag["zs_srcc"], 4),
                    "bs1_ngd_s10_gain": round(tr_b1n[10][0] - diag["zs_srcc"], 4),
                    "bs1_ngd_best_step": b1n_best,
                    "bs1_ngd_best_srcc": round(tr_b1n[b1n_best][0], 4),
                    "bs1_ngd_best_plcc": round(tr_b1n[b1n_best][1], 4),
                    "bs1_ngd_best_gain": round(tr_b1n[b1n_best][0] - diag["zs_srcc"], 4),
                }
                main_rows.append(row)
                print(
                    f"  [{mname} ({gate_label:10s}) | {sp_n:20s}] ZS={diag['zs_srcc']:.4f} | g0={row['mean_gate_g0']:.2f} | "
                    f"Jac={diag['jac_align']:.3f} | Ora={diag['oracle_grad_cos']:+.4f} || "
                    f"BS16@5={tr_b16[5][0]:.4f} ({tr_b16[5][0]-diag['zs_srcc']:+.4f}, Best={tr_b16[b16_best][0]:.4f}) | "
                    f"BS1_Adam@5={tr_b1a[5][0]:.4f} ({tr_b1a[5][0]-diag['zs_srcc']:+.4f}, Best={tr_b1a[b1a_best][0]:.4f}) | "
                    f"BS1_NGD@10={tr_b1n[10][0]:.4f} ({tr_b1n[10][0]-diag['zs_srcc']:+.4f}, Best={tr_b1n[b1n_best][0]:.4f})",
                    flush=True,
                )

        pd.DataFrame(main_rows).to_csv(MAIN_CSV, index=False)
        pd.DataFrame(traj_rows).to_csv(TRAJ_CSV, index=False)
        del mod; gc.collect(); torch.cuda.empty_cache()

    # Merge with M0, M1, M2 for side-by-side comparison
    df_m34 = pd.DataFrame(main_rows)
    if os.path.exists(PREV_MAIN_CSV):
        df_m012 = pd.read_csv(PREV_MAIN_CSV)
        df_m012["base_model"] = df_m012["model"]
        df_m012["gate"] = "ungated"
        df_m012["mean_gate_g0"] = 1.0
        df_m012["model"] = df_m012["base_model"] + " [ungated]"
        cols = [c for c in df_m34.columns if c in df_m012.columns]
        pd.concat([df_m012[cols], df_m34[cols]], ignore_index=True).to_csv(UNIFIED_CSV, index=False)
    else:
        df_m34.to_csv(UNIFIED_CSV, index=False)

    print(f"\nCOMPLETED M3 & M4 + CONFIDENCE GATE IN {(time.time()-t0)/60.0:.2f} MIN! Saved to {UNIFIED_CSV}", flush=True)


if __name__ == "__main__":
    main()
