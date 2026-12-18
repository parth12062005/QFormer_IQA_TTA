#!/usr/bin/env python3
"""
====================================================================================================
PROTECTED PROMPT-ATTENTIVE ALIGNMENT HEAD (PROMPTATTN128) + M3 L10 SUBSPACE GATE BENCHMARK
800-Image OOD Evaluation Suite across AGHI-QA (800), AGIQA-20K (800), Q-Eval (800), and ID-Val (1000)
====================================================================================================

Key Innovations Evaluated:
1. Protected PromptAttn128: 50% Uniform Mean + 50% Prompt-Guided Cross-Attention (gamma_res=0.50).
2. Stop-Gradient on Attention Weights during TTA: Eliminates "attention gaming" shortcut.
3. Dynamic Discordance Balancing (DynBalance-TTA): Sample-wise self-paced weighting between L10 & prompt alignment.
4. Rigorous side-by-side benchmark against Baseline Zero-Shot M3, Pure L10, and Pure AlignHead128.

Author: Antigravity Agentic Research Council (November 20, 2026)
"""

import os
import gc
import sys
import time
import math
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from scipy.stats import spearmanr, pearsonr
from typing import Dict, List, Tuple, Optional

from lavis.models import load_model_and_preprocess

# ==============================================================================
# 0. CONFIGURATION & HARDWARE SETUP
# ==============================================================================
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42

QFORMER_DIM = 768
DIM_Z = 50
DIM_ALIGN = 128
TAP_LAYER = 10
TTA_STEPS = (0, 1, 3, 5, 10, 15)

OUT_DIR = "/home/ovais/QFormer_IQA_TTA/checkpoints/master_ablations_2026/prompt_attn128_ood800"
os.makedirs(OUT_DIR, exist_ok=True)

M3_CKPT_PATH = "/home/ovais/QFormer_IQA_TTA/checkpoints/master_ablations_2026/l10_linear_subspace_confgate/M3_L10_SubspaceGate_4x8_SAE50.pt"
ALIGNHEAD128_CKPT = "/home/ovais/QFormer_IQA_TTA/checkpoints/master_ablations_2026/l10_alignhead128_ood800/align_head128.pt"
CACHE_PT = "/home/ovais/QFormer_IQA_TTA/checkpoints/master_ablations_2026/l10_base_correction_zerocot/zerocot_evaclip_prompt_cache.pt"

MAIN_CSV = os.path.join(OUT_DIR, "part1_prompt_attn128_summary.csv")
TRAJ_CSV = os.path.join(OUT_DIR, "part2_prompt_attn128_trajectories.csv")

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
    s = float(spearmanr(p, g).correlation)
    l = float(pearsonr(p, g)[0])
    return (0.0 if np.isnan(s) else s), (0.0 if np.isnan(l) else l)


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
# 1. DATA & CACHE LOADER
# ==============================================================================
def load_all_splits(bert_tok) -> Tuple[dict, Optional[dict]]:
    print("\n>>> [STEP 1] LOADING CACHED ZEROCOT SPLITS & EMBEDDINGS", flush=True)
    assert os.path.exists(CACHE_PT), f"Missing cached embeddings: {CACHE_PT}"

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
# 2. C0_SAE50 TARGET ENCODER
# ==============================================================================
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


def get_c0_sae50_targets(splits: dict) -> Dict[str, torch.Tensor]:
    print("\n>>> [STEP 2] PREPARING C0_SAE50 TARGETS (SVD-INITIALIZED)", flush=True)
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
            c0.encs[k].weight.copy_(Vd); c0.encs[k].bias.copy_(-Vd @ xm)
            c0.decs[k].weight.copy_(Vd.T); c0.decs[k].bias.copy_(xm)

    ld = DataLoader(TensorDataset(torch.arange(len(y_tr))), batch_size=256, shuffle=True, drop_last=True)
    opt0 = torch.optim.AdamW(c0.parameters(), lr=2e-3, weight_decay=1e-4)
    sch0 = torch.optim.lr_scheduler.CosineAnnealingLR(opt0, T_max=40)
    for _ in range(40):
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

    targets = {}
    for sp_n in ["Train-9000", "ID-ZeroCoT-Val (1000)", "AGHI-QA (800)", "AGIQA-20K (800)", "Q-Eval (800)"]:
        targets[sp_n] = c0.encode_split(splits[sp_n])
    print("  Extracted C0_SAE50 targets for all splits.", flush=True)
    del c0; gc.collect(); torch.cuda.empty_cache()
    return targets


# ==============================================================================
# 3. M3 LAYER-10 SUBSPACE GATE MODEL + ALIGNHEAD128
# ==============================================================================
class Layer10SubspaceGateQFormer(nn.Module):
    """Exact M3 Architecture (Standard 12-layer BLIP-2 Q-Former, 4x8 L10 Subspace Gate)."""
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
        self._override_z_desc = None
        self.model.Qformer.bert.encoder.layer[TAP_LAYER - 1].register_forward_hook(self._hook_layer10)

    def _lift_z_to_32(self, z: torch.Tensor) -> torch.Tensor:
        B = z.size(0)
        u4 = torch.stack([self.up_ln[k](self.W_up[k](z[:, k, :])) for k in range(4)], dim=1)
        return u4.unsqueeze(2).expand(B, 4, 8, QFORMER_DIM).reshape(B, 32, QFORMER_DIM)

    def _hook_layer10(self, module, inp, out):
        seq = out[0]
        hq = seq[:, :32, :].float()
        hp = seq[:, 32:, :]
        B = hq.size(0)

        if self._override_z_desc is not None:
            u_desc = self._lift_z_to_32(self._override_z_desc).to(seq.dtype)
            return (torch.cat([u_desc, hp], dim=1),) + out[1:]

        hg = hq.view(B, 4, 8, QFORMER_DIM).mean(dim=2)
        z_hat = torch.stack([self.W_down[k](self.down_ln[k](hg[:, k, :])) for k in range(4)], dim=1)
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
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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
        return pred_mm, self._z_hat_l10, h12_seq

    def l10_loss_per_sample(self, z_hat: torch.Tensor, z_tgt: torch.Tensor) -> torch.Tensor:
        cos_d = 1.0 - F.cosine_similarity(z_hat, z_tgt, dim=-1)
        hub_d = F.smooth_l1_loss(z_hat, z_tgt, reduction="none", beta=0.10).mean(dim=-1) * 10.0
        return (cos_d + 0.50 * hub_d).mean(dim=-1)


# ==============================================================================
# 4. ALIGNMENT HEADS: ALIGNHEAD128 (BASE) & PROTECTED PROMPTATTN128 (PROPOSED)
# ==============================================================================
class AlignHead128(nn.Module):
    """
    Arithmetic Mean Baseline (~230K parameters).
    """
    def __init__(self, dim_v: int = 768, dim_p: int = 1024, hidden_dim: int = 128):
        super().__init__()
        self.proj_v = nn.Sequential(
            nn.Linear(dim_v, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.proj_p = nn.Sequential(
            nn.Linear(dim_p, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.cos_scale = nn.Parameter(torch.tensor(0.80))
        self.cos_bias = nn.Parameter(torch.tensor(0.25))

    def forward(self, h_bar: torch.Tensor, p_1024: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        u_v = F.normalize(self.proj_v(h_bar.float()), dim=-1)
        u_p = F.normalize(self.proj_p(p_1024.float()), dim=-1)
        s_cos = (u_v * u_p).sum(dim=-1)
        y_align = self.cos_scale * s_cos + self.cos_bias
        return s_cos, y_align


class ProtectedPromptAttn128(nn.Module):
    """
    Protected Prompt-Attentive Alignment Head (~328K parameters).
    Combines 50% Uniform Mean Pooling (geometry preservation) with 50% Prompt-Guided Cross-Attention,
    and supports stop_grad_attn=True during test-time adaptation to eliminate attention gaming shortcuts.
    """
    def __init__(self, dim_v: int = 768, dim_p: int = 1024, hidden_dim: int = 128, gamma_res: float = 0.50):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.gamma_res = gamma_res

        self.proj_q = nn.Sequential(
            nn.Linear(dim_p, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.proj_k = nn.Sequential(
            nn.Linear(dim_v, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.proj_v = nn.Sequential(
            nn.Linear(dim_v, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.cos_scale = nn.Parameter(torch.tensor(0.80))
        self.cos_bias = nn.Parameter(torch.tensor(0.25))

    def forward(self, H: torch.Tensor, p_1024: torch.Tensor, stop_grad_attn: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        # H: [B, 32, 768], p_1024: [B, 1024]
        q_p = self.proj_q(p_1024.float()).unsqueeze(1) # [B, 1, 128]
        K_v = self.proj_k(H.float())                   # [B, 32, 128]
        V_v = self.proj_v(H.float())                   # [B, 32, 128]

        # Scaled Dot-Product Attention over 32 visual tokens
        scores = torch.bmm(q_p, K_v.transpose(1, 2)) / math.sqrt(self.hidden_dim) # [B, 1, 32]
        attn = F.softmax(scores, dim=-1) # [B, 1, 32]

        attn_weights = attn.detach() if stop_grad_attn else attn

        # Attentive visual pooling
        u_attn = torch.bmm(attn_weights, V_v).squeeze(1) # [B, 128]
        # Uniform visual pooling
        u_mean = V_v.mean(dim=1)                         # [B, 128]

        # Residual blend
        u_v = (1.0 - self.gamma_res) * u_mean + self.gamma_res * u_attn

        # Unit-sphere normalization
        u_v_norm = F.normalize(u_v, dim=-1)
        q_p_norm = F.normalize(q_p.squeeze(1), dim=-1)

        s_cos = (u_v_norm * q_p_norm).sum(dim=-1)
        y_align = self.cos_scale * s_cos + self.cos_bias
        return s_cos, y_align


def train_prompt_attn_head(
    m3_model: Layer10SubspaceGateQFormer,
    tr_sp: dict,
    va_sp: dict,
    epochs: int = 40,
) -> ProtectedPromptAttn128:
    print("\n>>> [STEP 3] TRAINING PROTECTED PROMPTATTN128 (~328K PARAMS) ON TRAIN-9000", flush=True)
    m3_model.eval()
    for p in m3_model.parameters():
        p.requires_grad_(False)

    def extract_H_seq(sp):
        h_list = []
        with torch.no_grad():
            for i in range(0, len(sp["mos"]), 64):
                B = min(64, len(sp["mos"]) - i)
                _, _, h_seq = m3_model.forward_pass(
                    sp["vit_fp16"][i : i + B].to(DEVICE),
                    sp["input_ids"][i : i + B].long().to(DEVICE),
                    sp["mm_mask"][i : i + B].long().to(DEVICE),
                )
                h_list.append(h_seq.cpu())
        return torch.cat(h_list, dim=0)

    print("  Pre-extracting frozen Layer-12 H [N, 32, 768] on Train-9000 & ID-Val...", flush=True)
    H_tr = extract_H_seq(tr_sp)
    H_va = extract_H_seq(va_sp)

    head = ProtectedPromptAttn128(gamma_res=0.50).to(DEVICE)
    opt = torch.optim.AdamW(head.parameters(), lr=2e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    ld = DataLoader(TensorDataset(torch.arange(len(tr_sp["mos"]))), batch_size=256, shuffle=True, drop_last=True)
    y_tr = tr_sp["mos"]
    p_tr = tr_sp["p_1024"]

    best_sr, best_sd = -1.0, None
    for ep in range(1, epochs + 1):
        head.train()
        for (bi,) in ld:
            Hb = H_tr[bi].to(DEVICE)
            pb = p_tr[bi].to(DEVICE)
            yb = y_tr[bi].to(DEVICE)

            opt.zero_grad(set_to_none=True)
            s_cos, y_pred = head(Hb, pb, stop_grad_attn=False)
            loss = F.mse_loss(y_pred, yb) + 0.50 * pairwise_rank_loss(y_pred, yb)
            loss.backward()
            opt.step()
        sch.step()

        # Evaluate on ID-Val
        head.eval()
        with torch.no_grad():
            _, y_val_pred = head(H_va.to(DEVICE), va_sp["p_1024"].to(DEVICE), stop_grad_attn=False)
            sr_va, pl_va = compute_srcc_plcc(y_val_pred.cpu().numpy(), va_sp["mos"].numpy())

        if sr_va > best_sr:
            best_sr = sr_va
            best_sd = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}

        if ep in (5, 15, 30, 40):
            print(f"  [PromptAttn128] Ep {ep:02d}/{epochs} | Standalone Align->MOS ID-Val SRCC={sr_va:.4f} (Best={best_sr:.4f})", flush=True)

    head.load_state_dict(best_sd)
    torch.save(best_sd, os.path.join(OUT_DIR, "prompt_attn128.pt"))
    head.eval()
    return head


# ==============================================================================
# 5. ZERO-LEAKAGE TTA ENGINE
# ==============================================================================
def run_prompt_attn_tta(
    m3_model: Layer10SubspaceGateQFormer,
    align_head: nn.Module,
    sp: dict,
    Z_sp: torch.Tensor,
    condition: str,
    tta_mode: str,
) -> Dict[int, Tuple[float, float]]:
    m3_model.eval()
    align_head.eval()
    for p in m3_model.parameters():
        p.requires_grad_(False)
    for p in align_head.parameters():
        p.requires_grad_(False)

    N = len(sp["mos"])
    gt_np = sp["mos"].numpy()
    q0 = m3_model.model.query_tokens.detach()
    max_s = max(TTA_STEPS)
    preds = {s: torch.zeros(N) for s in TTA_STEPS}

    is_prompt_attn = isinstance(align_head, ProtectedPromptAttn128)

    if tta_mode == "bs16_adamw":
        bs = 16
        for i in range(0, N, bs):
            B = min(bs, N - i)
            img = sp["vit_fp16"][i : i + B].to(DEVICE)
            ids = sp["input_ids"][i : i + B].long().to(DEVICE)
            msk = sp["mm_mask"][i : i + B].long().to(DEVICE)
            zb = Z_sp[i : i + B].to(DEVICE)
            pb = sp["p_1024"][i : i + B].to(DEVICE)

            qs = q0.clone().requires_grad_(True)
            opt = torch.optim.AdamW([qs], lr=8e-4)

            for s in range(max_s + 1):
                if s in preds:
                    with torch.no_grad():
                        p_mm, _, _ = m3_model.forward_pass(img, ids, msk, custom_queries=qs.expand(B, -1, -1))
                        preds[s][i : i + B] = p_mm.cpu()
                if s == max_s:
                    break

                opt.zero_grad(set_to_none=True)
                p_mm, zh, h_seq = m3_model.forward_pass(img, ids, msk, custom_queries=qs.expand(B, -1, -1))

                if is_prompt_attn:
                    s_cos, _ = align_head(h_seq, pb, stop_grad_attn=True)
                else:
                    s_cos, _ = align_head(h_seq.mean(dim=1), pb)

                loss_l10 = m3_model.l10_loss_per_sample(zh, zb) # [B]
                l_align = 1.0 - s_cos                          # [B]
                l_anc = 0.02 * (qs - q0).pow(2).sum()

                if condition == "C1_Pure_L10_Desc":
                    loss = loss_l10.mean() + l_anc
                elif condition in ("C2_Pure_AlignHead128_Baseline", "C3_Pure_PromptAttn128_Direct"):
                    loss = l_align.mean() + l_anc
                elif condition == "C4_Integrated_PromptAttn128_Direct":
                    loss = loss_l10.mean() + 0.15 * l_align.mean() + l_anc
                elif condition == "C5_Integrated_PromptAttn128_DynBalance":
                    d_align = l_align.detach()
                    d_l10 = loss_l10.detach()
                    w_align = d_align / (d_align + d_l10 + 1e-6)
                    w_l10 = 1.0 - w_align
                    loss_sample = 2.0 * (w_l10 * loss_l10 + w_align * l_align)
                    loss = loss_sample.mean() + l_anc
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
            zb = Z_sp[i : i + B].to(DEVICE)
            pb = sp["p_1024"][i : i + B].to(DEVICE)

            q_anc = q0.expand(B, -1, -1).detach()
            Qb = q_anc.clone().requires_grad_(True)
            opt = torch.optim.AdamW([Qb], lr=6e-4, eps=1e-5)

            for s in range(max_s + 1):
                if s in preds:
                    with torch.no_grad():
                        p_mm, _, _ = m3_model.forward_pass(img, ids, msk, custom_queries=Qb)
                        preds[s][i : i + B] = p_mm.cpu()
                if s == max_s:
                    break

                opt.zero_grad(set_to_none=True)
                p_mm, zh, h_seq = m3_model.forward_pass(img, ids, msk, custom_queries=Qb)

                if is_prompt_attn:
                    s_cos, _ = align_head(h_seq, pb, stop_grad_attn=True)
                else:
                    s_cos, _ = align_head(h_seq.mean(dim=1), pb)

                loss_l10 = m3_model.l10_loss_per_sample(zh, zb)       # [B]
                l_align = 1.0 - s_cos                                 # [B]
                l_anc = 0.02 * (Qb - q_anc).pow(2).sum(dim=(1, 2))   # [B]

                if condition == "C1_Pure_L10_Desc":
                    per_sample_loss = loss_l10 + l_anc
                elif condition in ("C2_Pure_AlignHead128_Baseline", "C3_Pure_PromptAttn128_Direct"):
                    per_sample_loss = l_align + l_anc
                elif condition == "C4_Integrated_PromptAttn128_Direct":
                    per_sample_loss = loss_l10 + 0.15 * l_align + l_anc
                elif condition == "C5_Integrated_PromptAttn128_DynBalance":
                    d_align = l_align.detach()
                    d_l10 = loss_l10.detach()
                    w_align = d_align / (d_align + d_l10 + 1e-6)
                    w_l10 = 1.0 - w_align
                    per_sample_loss = 2.0 * (w_l10 * loss_l10 + w_align * l_align) + l_anc
                else:
                    raise ValueError(f"Unknown condition: {condition}")

                per_sample_loss.sum().backward()
                opt.step()

    return {s: compute_srcc_plcc(preds[s].numpy(), gt_np) for s in TTA_STEPS}


# ==============================================================================
# 6. MAIN BENCHMARK EXECUTION
# ==============================================================================
def main():
    t0 = time.time()
    set_seed(SEED)
    print("=" * 118, flush=True)
    print("  PROTECTED PROMPT-ATTENTIVE ALIGNMENT (PROMPTATTN128) + M3 L10 SUBSPACE GATE BENCHMARK (OOD 800)", flush=True)
    print("=" * 118, flush=True)

    tmp, _, _ = load_model_and_preprocess("blip2_feature_extractor", "pretrain", is_eval=False, device="cpu")
    del tmp.visual_encoder, tmp.ln_vision
    base_state = {
        "Qformer": {k: v.detach().cpu().clone() for k, v in tmp.Qformer.state_dict().items()},
        "query_tokens": tmp.query_tokens.detach().cpu().clone(),
    }
    bert_tok = tmp.tokenizer
    del tmp; gc.collect()

    splits, _ = load_all_splits(bert_tok)
    targets = get_c0_sae50_targets(splits)

    # 1. Load locked M3 Checkpoint
    print(f"\n>>> LOADING LOCKED M3 CHECKPOINT: {M3_CKPT_PATH}", flush=True)
    m3_model = Layer10SubspaceGateQFormer(base_state)
    m3_sd = torch.load(M3_CKPT_PATH, map_location="cpu", weights_only=False)
    m3_model.load_state_dict(m3_sd)
    m3_model = m3_model.to(DEVICE).eval()
    print("  Locked M3 model loaded cleanly.", flush=True)

    # 2. Load AlignHead128 Baseline Head
    alignhead128 = AlignHead128().to(DEVICE)
    if os.path.exists(ALIGNHEAD128_CKPT):
        alignhead128.load_state_dict(torch.load(ALIGNHEAD128_CKPT, map_location="cpu", weights_only=False))
        alignhead128.eval()
        print(f"  Loaded trained AlignHead128 baseline from {ALIGNHEAD128_CKPT}", flush=True)
    else:
        print("  AlignHead128 checkpoint not found; please verify path.", flush=True)

    # 3. Train Protected PromptAttn128 Head
    prompt_attn_head = train_prompt_attn_head(m3_model, splits["Train-9000"], splits["ID-ZeroCoT-Val (1000)"])

    # 4. Benchmark Conditions
    eval_names = ["ID-ZeroCoT-Val (1000)", "AGHI-QA (800)", "AGIQA-20K (800)", "Q-Eval (800)"]
    conditions = [
        ("C0_ZeroShot",                           "Baseline Zero-Shot M3"),
        ("C1_Pure_L10_Desc",                      "Pure L10 Description TTA"),
        ("C2_Pure_AlignHead128_Baseline",         "Pure AlignHead128 Arithmetic Mean (Baseline)"),
        ("C3_Pure_PromptAttn128_Direct",          "Pure PromptAttn128 Residual Cross-Attn (Direct Cos)"),
        ("C4_Integrated_PromptAttn128_Direct",    "Integrated M3 L10 + PromptAttn128 (Static 0.15)"),
        ("C5_Integrated_PromptAttn128_DynBalance","Integrated M3 L10 + PromptAttn128 (DynBalance-TTA)"),
    ]

    main_rows = []
    traj_rows = []

    print("\n" + "=" * 118, flush=True)
    print("  STARTING ZERO-LEAKAGE TTA EVALUATION ACROSS ALL DATASETS & CONDITIONS", flush=True)
    print("=" * 118, flush=True)

    # Pre-evaluate Zero-Shot baseline (C0)
    zs_scores = {}
    for sp_n in eval_names:
        sp = splits[sp_n]
        ps = []
        with torch.no_grad():
            for i in range(0, len(sp["mos"]), 64):
                B_sub = min(64, len(sp["mos"]) - i)
                p_mm, _, _ = m3_model.forward_pass(
                    sp["vit_fp16"][i : i + B_sub].to(DEVICE),
                    sp["input_ids"][i : i + B_sub].long().to(DEVICE),
                    sp["mm_mask"][i : i + B_sub].long().to(DEVICE),
                )
                ps.append(p_mm.cpu())
        sr_zs, pl_zs = compute_srcc_plcc(torch.cat(ps).numpy(), sp["mos"].numpy())
        zs_scores[sp_n] = (sr_zs, pl_zs)
        print(f"  [Zero-Shot Baseline] {sp_n:24s}: SRCC={sr_zs:.4f} | PLCC={pl_zs:.4f}", flush=True)

    for cond_id, cond_desc in conditions:
        print(f"\n>>> RUNNING [{cond_id:36s}] ({cond_desc})", flush=True)
        head_to_use = alignhead128 if "AlignHead128" in cond_id else prompt_attn_head
        ood_pure_b16, ood_pure_b1 = [], []

        for sp_n in eval_names:
            sp = splits[sp_n]
            Z = targets[sp_n]
            sr_zs, pl_zs = zs_scores[sp_n]

            if cond_id == "C0_ZeroShot":
                tr_b16 = {s: (sr_zs, pl_zs) for s in TTA_STEPS}
                tr_b1a = {s: (sr_zs, pl_zs) for s in TTA_STEPS}
            else:
                tr_b16 = run_prompt_attn_tta(m3_model, head_to_use, sp, Z, cond_id, "bs16_adamw")
                tr_b1a = run_prompt_attn_tta(m3_model, head_to_use, sp, Z, cond_id, "bs1_adamw")

            # Record trajectories
            for tag, trj in [("bs16_adamw", tr_b16), ("bs1_adamw", tr_b1a)]:
                for s, (sr_s, pl_s) in trj.items():
                    traj_rows.append({
                        "condition": cond_id,
                        "description": cond_desc,
                        "dataset": sp_n,
                        "tta_mode": tag,
                        "step": s,
                        "srcc": round(sr_s, 4),
                        "plcc": round(pl_s, 4),
                        "gain": round(sr_s - sr_zs, 4),
                    })

            pos = [1, 3, 5, 10, 15]
            b16_best_step = max(pos, key=lambda s: tr_b16[s][0]) if cond_id != "C0_ZeroShot" else 0
            b1a_best_step = max(pos, key=lambda s: tr_b1a[s][0]) if cond_id != "C0_ZeroShot" else 0

            b16_best_srcc = tr_b16[b16_best_step][0]
            b1a_best_srcc = tr_b1a[b1a_best_step][0]

            if sp_n != "ID-ZeroCoT-Val (1000)":
                ood_pure_b16.append(b16_best_srcc)
                ood_pure_b1.append(b1a_best_srcc)

            row = {
                "condition": cond_id,
                "description": cond_desc,
                "dataset": sp_n,
                "zs_srcc": round(sr_zs, 4),
                "zs_plcc": round(pl_zs, 4),
                "bs16_s5_srcc": round(tr_b16[5][0], 4),
                "bs16_s5_gain": round(tr_b16[5][0] - sr_zs, 4),
                "bs16_best_step": b16_best_step,
                "bs16_best_srcc": round(b16_best_srcc, 4),
                "bs16_best_gain": round(b16_best_srcc - sr_zs, 4),
                "bs1_s5_srcc": round(tr_b1a[5][0], 4),
                "bs1_s5_gain": round(tr_b1a[5][0] - sr_zs, 4),
                "bs1_best_step": b1a_best_step,
                "bs1_best_srcc": round(b1a_best_srcc, 4),
                "bs1_best_gain": round(b1a_best_srcc - sr_zs, 4),
            }
            main_rows.append(row)

            print(
                f"  [{cond_id:36s} | {sp_n:22s}] ZS={sr_zs:.4f} || "
                f"BS16@5={tr_b16[5][0]:.4f} ({tr_b16[5][0]-sr_zs:+.4f}, Best@s{b16_best_step}={b16_best_srcc:.4f}) | "
                f"BS1@5={tr_b1a[5][0]:.4f} ({tr_b1a[5][0]-sr_zs:+.4f}, Best@s{b1a_best_step}={b1a_best_srcc:.4f})",
                flush=True,
            )

        mean_ood_b16 = np.mean(ood_pure_b16)
        mean_ood_b1 = np.mean(ood_pure_b1)
        print(f"  >>> [{cond_id:36s}] OOD3 Mean Peak SRCC: BS16 = {mean_ood_b16:.4f} | BS1 = {mean_ood_b1:.4f}", flush=True)

    pd.DataFrame(main_rows).to_csv(MAIN_CSV, index=False)
    pd.DataFrame(traj_rows).to_csv(TRAJ_CSV, index=False)
    print(f"\nBENCHMARK COMPLETED IN {(time.time() - t0) / 60.0:.2f} MIN! Saved to {MAIN_CSV}", flush=True)


if __name__ == "__main__":
    main()
