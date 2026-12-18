#!/home/ovais/miniconda/envs/qwen_vl/bin/python
"""
Minimal Layer-10-Only Base-Query Correction on ZeroCoT (Retrieval-Free TTA, 2026)
=================================================================================
Design Principles (Simple, Standard Q-Former, Layer-10 Tap ONLY, Zero Retrieval):
  1. Standard 12-layer BLIP-2 Q-Former + standard Layer-12 `MeanPool -> Regressor`.
  2. Tap ONLY Layer 10 (`bert.encoder.layer[9]`):
     - Drop the 2.5M-param 8-head MHA side-branch shortcut.
     - Direct linear projection (`768 -> 50`) on either `4x8` query slices (`M1`)
       or all `32` individual queries (`M2`).
     - 1-Line Layer-10 Subspace Gate right inside the Layer-10 forward hook:
         `h_tilde^(10) = (1 - s) * LN_up(W_up(z_hat)) + s * h^(10)`
       with `s ~ Bernoulli(0.5)` per sample during training and `s = 0.5` at eval,
       plus calibrating `LN_up(W_up(z_desc))` through existing Layers 11-12 during
       training so closing `||z_hat - z_desc||` at Layer 10 directly forces OOD MOS
       correction on the 32 base `query_tokens`.
  3. Clean ZeroCoT Converters (Trained strictly on `EvalMI-Train` 9,000 split):
     - `C0`: Standard `ZeroCoT SAE-50` (`[4, 50]`)
     - `C1`: Prompt-cleaned `ZeroCoT Q-IB-50` (`[4, 50]`, no text reconstruction)
     - `C2`: `ZeroCoT Desc2Query-32` (`1-layer Cross-Attention` mapping the 4
             prompt-cleaned ZeroCoT aspects into `[32, 50]` query targets)
  4. Strict Retrieval-Free Pure Layer-10 TTA:
     - Freeze everything except `query_tokens`; adapt for 1..15 steps minimizing
       ONLY the Layer-10 loss (tested under `bs=16` batch-shared and `bs=1` per-image).
"""

import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import gc
import time
import json
import random
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from scipy.stats import spearmanr, pearsonr
import open_clip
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

OUT_DIR = "/home/ovais/QFormer_IQA_TTA/checkpoints/master_ablations_2026/l10_base_correction_zerocot"
os.makedirs(OUT_DIR, exist_ok=True)

CONV_CSV = os.path.join(OUT_DIR, "part1_zerocot_converters.csv")
MAIN_CSV = os.path.join(OUT_DIR, "part2_l10_base_correction_tta.csv")
TRAJ_CSV = os.path.join(OUT_DIR, "part3_l10_tta_trajectories.csv")
CACHE_PT = os.path.join(OUT_DIR, "zerocot_evaclip_prompt_cache.pt")
ANCHOR_PT = os.path.join(OUT_DIR, "anchor_l10_queries_train9k.pt")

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
ASPECT_SPEC = [
    ("technical", "Technical Quality"),
    ("aesthetics", "Aesthetics"),
    ("naturalness", "Naturalness"),
    ("defects", "Generated Defects"),
]
ASPECT_COLS = [c for _, c in ASPECT_SPEC]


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


def orth_shrink_loss(z: torch.Tensor, shrink_w: float = 0.20) -> torch.Tensor:
    zc = z - z.mean(dim=0, keepdim=True)
    cn = F.normalize(zc, dim=0)
    corr = cn.T @ cn
    off = corr - torch.diag(torch.diag(corr))
    return (off ** 2).sum() / max(1, z.size(1)) + shrink_w * z.pow(2).mean()


# ==============================================================================
# 1. DATA & ZEROCOT CACHE LOADER
# ==============================================================================
def encode_clip_batch(clip_model, tok, texts: List[str], bs: int = 512) -> torch.Tensor:
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), bs):
            t = tok([str(x) if x is not None else "" for x in texts[i : i + bs]]).to(DEVICE)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                f = clip_model.encode_text(t)
            out.append(F.normalize(f.float(), dim=-1).cpu())
    return torch.cat(out, dim=0)


def load_all_splits(bert_tok) -> Tuple[dict, Optional[dict]]:
    print("\n>>> [STEP 1] LOADING ZEROCOT SPLITS & CACHED EMBEDDINGS", flush=True)
    df_tr = pd.read_csv(EVALMI_TRAIN_CSV)
    df_tr["image_name"] = df_tr["image_name"].astype(str).str.strip()
    mos_map = dict(zip(df_tr["image_name"], df_tr["gt_score"].astype(float)))
    prompt_map = dict(zip(df_tr["image_name"], df_tr["prompt"].fillna("").astype(str)))

    df_qw = pd.read_csv(NOCOT_QWEN_CSV)
    df_qw.columns = df_qw.columns.str.strip()
    df_qw["image_name"] = df_qw["image_name"].astype(str).str.strip()
    qwen_set = set(df_qw["image_name"].tolist())

    d_vit = torch.load(TRAIN10K_VIT_PT, map_location="cpu", weights_only=False)
    vit_names = [str(x).strip() for x in d_vit["image_names"]]
    vit_embs = d_vit["img_embs_fp16"]

    ev32 = torch.load(NOCOT_EVACLIP_32K_PT, map_location="cpu", weights_only=False)
    ev_idx = {str(nm).strip(): i for i, nm in enumerate(ev32["image_names"])}

    valid = [(i, nm) for i, nm in enumerate(vit_names) if (nm in mos_map) and (nm in qwen_set) and (nm in ev_idx)]
    set_seed(SEED)
    perm = np.random.permutation(len(valid))
    tr_sel = [valid[i] for i in perm[:9000]]
    va_sel = [valid[i] for i in perm[9000:]]

    cross_vit = torch.load(CROSS3_VIT_PT, map_location="cpu", weights_only=False)
    ood_dfs = {}
    for dname, cpath in OOD_SPECS:
        dfc = pd.read_csv(cpath)
        dfc.columns = dfc.columns.str.strip()
        dfc["image_name"] = dfc["image_name"].astype(str).str.strip()
        ood_dfs[dname] = dfc[dfc["image_name"].isin(cross_vit)].reset_index(drop=True)

    if os.path.exists(CACHE_PT):
        tcache = torch.load(CACHE_PT, map_location="cpu", weights_only=False)
    else:
        print("  Encoding ZeroCoT prompts & OOD 4-aspect texts once with EVA01-g-14...", flush=True)
        clip_m, _, _ = open_clip.create_model_and_transforms("EVA01-g-14", pretrained="laion400m_s11b_b41k", device=DEVICE)
        clip_m = clip_m.to(DEVICE).eval()
        clip_tok = open_clip.get_tokenizer("EVA01-g-14")

        def gather_ev(nms):
            idxs = [ev_idx[nm] for nm in nms]
            return F.normalize(torch.stack([ev32[s][idxs] for s, _ in ASPECT_SPEC], dim=1).float(), dim=-1).half()

        tr_nms = [nm for _, nm in tr_sel]
        va_nms = [nm for _, nm in va_sel]
        tcache = {
            "Train-9000": {
                "x_1024": gather_ev(tr_nms),
                "p_1024": encode_clip_batch(clip_m, clip_tok, [prompt_map[nm] for nm in tr_nms]).half(),
            },
            "ID-ZeroCoT-Val (1000)": {
                "x_1024": gather_ev(va_nms),
                "p_1024": encode_clip_batch(clip_m, clip_tok, [prompt_map[nm] for nm in va_nms]).half(),
            },
        }
        for dname, dfc in ood_dfs.items():
            x4 = torch.stack([encode_clip_batch(clip_m, clip_tok, dfc[col].fillna("").astype(str).tolist()) for col in ASPECT_COLS], dim=1)
            p1 = encode_clip_batch(clip_m, clip_tok, dfc["prompt"].fillna("").astype(str).tolist())
            tcache[dname] = {"x_1024": x4.half(), "p_1024": p1.half()}

        torch.save(tcache, CACHE_PT)
        del clip_m
        gc.collect()
        torch.cuda.empty_cache()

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
    for dname, dfc in ood_dfs.items():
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

    del d_vit, cross_vit, ev32
    gc.collect()
    print("  Loaded Train-9000, ID-ZeroCoT-Val (1000), EvalMI-Val (800), and 3x800 OOD ZeroCoT splits.", flush=True)
    return splits, val800


# ==============================================================================
# 2. CLEAN LAYER-10 ANCHOR + 3 ZEROCOT CONVERTERS (`SAE-50`, `QIB-50`, `Desc2Query-32`)
# ==============================================================================
def get_anchor_l10_queries(base_state: dict, tr_sp: dict, va_sp: dict) -> dict:
    if os.path.exists(ANCHOR_PT):
        return torch.load(ANCHOR_PT, map_location="cpu", weights_only=False)

    print("\n>>> [STEP 2A] EXTRACTING PAIRED LAYER-10 QUERY STATES ON TRAIN-9000 (8 EPOCHS)", flush=True)
    set_seed(SEED)
    m, _, _ = load_model_and_preprocess("blip2_feature_extractor", "pretrain", is_eval=False, device="cpu")
    del m.visual_encoder, m.ln_vision
    m.Qformer.load_state_dict(base_state["Qformer"])
    m.query_tokens.data.copy_(base_state["query_tokens"])
    m = m.to(DEVICE)
    reg = nn.Sequential(nn.Linear(QFORMER_DIM, 256), nn.ReLU(), nn.Linear(256, 1)).to(DEVICE)

    h10_box = [None]
    m.Qformer.bert.encoder.layer[TAP_LAYER - 1].register_forward_hook(lambda mod, i, o: h10_box.__setitem__(0, o[0]))

    ld = DataLoader(TensorDataset(torch.arange(len(tr_sp["mos"]))), batch_size=32, shuffle=True, drop_last=True)
    opt = torch.optim.AdamW(
        [{"params": [m.query_tokens] + list(m.Qformer.parameters()), "lr": 1e-4}, {"params": reg.parameters(), "lr": 3e-4}],
        weight_decay=1e-4,
    )
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=8, eta_min=1e-5)

    for _ in range(8):
        m.train(); reg.train()
        for (bi,) in ld:
            img = tr_sp["vit_fp16"][bi].to(DEVICE)
            ids = tr_sp["input_ids"][bi].long().to(DEVICE)
            msk = tr_sp["mm_mask"][bi].long().to(DEVICE)
            yb = tr_sp["mos"][bi].to(DEVICE)
            att = torch.ones((len(bi), img.size(1)), dtype=torch.long, device=DEVICE)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out = m.Qformer.bert(ids, query_embeds=m.query_tokens.expand(len(bi), -1, -1), attention_mask=msk, encoder_hidden_states=img, encoder_attention_mask=att, return_dict=True)
            pred = reg(out.last_hidden_state[:, :32, :].float().mean(dim=1)).squeeze(-1)
            loss = mos_loss_fn(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
        sch.step()

    def dump_h10(sp):
        m.eval(); reg.eval()
        hs, ps = [], []
        with torch.no_grad():
            for i in range(0, len(sp["mos"]), 64):
                img = sp["vit_fp16"][i : i + 64].to(DEVICE)
                ids = sp["input_ids"][i : i + 64].long().to(DEVICE)
                msk = sp["mm_mask"][i : i + 64].long().to(DEVICE)
                att = torch.ones((img.size(0), img.size(1)), dtype=torch.long, device=DEVICE)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    out = m.Qformer.bert(ids, query_embeds=m.query_tokens.expand(img.size(0), -1, -1), attention_mask=msk, encoder_hidden_states=img, encoder_attention_mask=att, return_dict=True)
                hs.append(h10_box[0][:, :32, :].half().cpu())
                ps.append(reg(out.last_hidden_state[:, :32, :].float().mean(dim=1)).squeeze(-1).cpu())
        sr, _ = compute_srcc_plcc(torch.cat(ps).numpy(), sp["mos"].numpy())
        return torch.cat(hs, dim=0), sr

    H10_tr, _ = dump_h10(tr_sp)
    H10_va, sr_va = dump_h10(va_sp)
    print(f"  Anchor Q-Former ID-ZeroCoT-Val SRCC = {sr_va:.4f}", flush=True)
    obj = {"H10_tr_fp16": H10_tr, "H10_va_fp16": H10_va}
    torch.save(obj, ANCHOR_PT)
    del m, reg
    gc.collect(); torch.cuda.empty_cache()
    return obj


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


class PromptCleanQIB50(nn.Module):
    """Prompt-subtracted ZeroCoT `[4, 50]` Query-IB Converter."""
    def __init__(self, x_mean: torch.Tensor, p_mean: torch.Tensor):
        super().__init__()
        self.register_buffer("x_mean", x_mean.clone())
        self.register_buffer("p_mean", p_mean.clone())
        self.p_sub = nn.ModuleList([nn.Linear(1024, 1024, bias=False) for _ in range(4)])
        self.encs = nn.ModuleList([
            nn.Sequential(nn.Linear(1024, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, DIM_Z))
            for _ in range(4)
        ])
        self.skips = nn.ModuleList([nn.Linear(1024, DIM_Z) for _ in range(4)])
        self.vis_p = nn.ModuleList([nn.Linear(QFORMER_DIM, DIM_Z) for _ in range(4)])
        self.mos_probe = nn.Sequential(nn.Linear(4 * DIM_Z, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, x: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        xc = x.float() - self.x_mean.unsqueeze(0)
        pc = p.float() - self.p_mean.unsqueeze(0)
        zs = []
        for k in range(4):
            uk = xc[:, k, :] - 0.35 * self.p_sub[k](pc)
            zs.append(0.6 * self.skips[k](uk) + 0.4 * self.encs[k](uk))
        return torch.stack(zs, dim=1)

    @torch.no_grad()
    def encode_split(self, sp: dict) -> torch.Tensor:
        self.eval()
        return self.forward(sp["x_1024"].to(DEVICE), sp["p_1024"].to(DEVICE)).cpu()


class Desc2Query32(nn.Module):
    """Simple 1-Layer Cross-Attention Mapper: 4 Prompt-Cleaned ZeroCoT Aspects -> `[B, 32, 50]` Query Signal."""
    def __init__(self, x_mean: torch.Tensor, p_mean: torch.Tensor):
        super().__init__()
        hid = 256
        self.register_buffer("x_mean", x_mean.clone())
        self.register_buffer("p_mean", p_mean.clone())
        self.p_sub = nn.ModuleList([nn.Linear(1024, 1024, bias=False) for _ in range(4)])
        self.asp_in = nn.ModuleList([nn.Sequential(nn.Linear(1024, hid), nn.LayerNorm(hid), nn.GELU()) for _ in range(4)])
        self.role_emb = nn.Parameter(torch.randn(1, 4, hid) * 0.02)
        self.q32_slots = nn.Parameter(torch.randn(1, 32, hid) * 0.03)
        self.cross_attn = nn.MultiheadAttention(embed_dim=hid, num_heads=4, dropout=0.1, batch_first=True)
        self.out_ln = nn.LayerNorm(hid)
        self.out_proj = nn.Linear(hid, DIM_Z)

        self.vis_p32 = nn.Linear(QFORMER_DIM, DIM_Z)
        self.mos_probe = nn.Sequential(nn.Linear(DIM_Z, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, x: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        B = x.size(0)
        xc = x.float() - self.x_mean.unsqueeze(0)
        pc = p.float() - self.p_mean.unsqueeze(0)
        toks4 = torch.stack([self.asp_in[k](xc[:, k, :] - 0.35 * self.p_sub[k](pc)) for k in range(4)], dim=1) + self.role_emb
        # Seed each 8-query block with its aspect token + per-query learned basis, then cross-attend across all 4 aspects
        q_seed = toks4.unsqueeze(2).expand(B, 4, 8, -1).reshape(B, 32, -1) + self.q32_slots
        attn_o, _ = self.cross_attn(query=q_seed, key=toks4, value=toks4)
        return self.out_proj(self.out_ln(q_seed + attn_o))  # [B, 32, 50]

    @torch.no_grad()
    def encode_split(self, sp: dict) -> torch.Tensor:
        self.eval()
        return self.forward(sp["x_1024"].to(DEVICE), sp["p_1024"].to(DEVICE)).cpu()


def train_converters(splits: dict, anchor: dict) -> Dict[str, Dict[str, torch.Tensor]]:
    print("\n>>> [STEP 2B] TRAINING ZEROCOT CONVERTERS (`SAE-50`, `QIB-50`, `Desc2Query-32`) ON TRAIN-9000", flush=True)
    tr = splits["Train-9000"]
    X_tr = tr["x_1024"].float()
    P_tr = tr["p_1024"].float()
    y_tr = tr["mos"]
    H10_tr = anchor["H10_tr_fp16"]

    x_mean = X_tr.mean(dim=0).to(DEVICE)
    p_mean = P_tr.mean(dim=0).to(DEVICE)
    ld = DataLoader(TensorDataset(torch.arange(len(y_tr))), batch_size=256, shuffle=True, drop_last=True)

    # 1. C0: SAE-50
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

    # 2. C1: PromptClean QIB-50 ([4, 50])
    set_seed(SEED)
    c1 = PromptCleanQIB50(x_mean, p_mean).to(DEVICE)
    opt1 = torch.optim.AdamW(c1.parameters(), lr=1.5e-3, weight_decay=2e-4)
    sch1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=55)
    for _ in range(55):
        c1.train()
        for (bi,) in ld:
            xb, pb, yb = X_tr[bi].to(DEVICE), P_tr[bi].to(DEVICE), y_tr[bi].to(DEVICE)
            hb4 = H10_tr[bi].float().to(DEVICE).view(len(bi), 4, 8, QFORMER_DIM).mean(dim=2)
            opt1.zero_grad(set_to_none=True)
            Z4 = c1(xb, pb)
            ym = c1.mos_probe(Z4.reshape(len(bi), -1)).squeeze(-1)
            l_nce = sum(0.25 * sym_infonce(Z4[:, k, :], c1.vis_p[k](hb4[:, k, :])) for k in range(4))
            l_reg = sum(0.25 * orth_shrink_loss(Z4[:, k, :]) for k in range(4))
            loss = 2.2 * mos_loss_fn(ym, yb) + 0.65 * l_nce + 0.15 * l_reg
            loss.backward(); opt1.step()
        sch1.step()

    # 3. C2: Desc2Query-32 ([32, 50])
    set_seed(SEED)
    c2 = Desc2Query32(x_mean, p_mean).to(DEVICE)
    opt2 = torch.optim.AdamW(c2.parameters(), lr=1.5e-3, weight_decay=2e-4)
    sch2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=55)
    for _ in range(55):
        c2.train()
        for (bi,) in ld:
            xb, pb, yb = X_tr[bi].to(DEVICE), P_tr[bi].to(DEVICE), y_tr[bi].to(DEVICE)
            hb32 = H10_tr[bi].float().to(DEVICE)
            opt2.zero_grad(set_to_none=True)
            Z32 = c2(xb, pb)
            V32 = c2.vis_p32(hb32)
            ym = c2.mos_probe(Z32.mean(dim=1)).squeeze(-1)
            l_nce = sym_infonce(Z32.mean(dim=1), V32.mean(dim=1)) + sum(
                0.25 * sym_infonce(Z32[:, 8 * k : 8 * (k + 1), :].mean(dim=1), V32[:, 8 * k : 8 * (k + 1), :].mean(dim=1))
                for k in range(4)
            )
            l_align = (1.0 - F.cosine_similarity(Z32, V32, dim=-1)).mean()
            l_reg = orth_shrink_loss(Z32.reshape(-1, DIM_Z))
            loss = 2.2 * mos_loss_fn(ym, yb) + 0.55 * l_nce + 0.35 * l_align + 0.15 * l_reg
            loss.backward(); opt2.step()
        sch2.step()

    all_convs = {"C0_SAE50": c0, "C1_QIB50": c1, "C2_Desc2Query32": c2}
    targets = {k: {} for k in all_convs}
    rows = []
    eval_names = ["ID-ZeroCoT-Val (1000)", "AGHI-QA (800)", "AGIQA-20K (800)", "Q-Eval (800)"]

    for cname, cm in all_convs.items():
        targets[cname]["Train-9000"] = cm.encode_split(splits["Train-9000"])
        ood_s = []
        for sp_n in eval_names:
            Z = cm.encode_split(splits[sp_n])
            targets[cname][sp_n] = Z
            with torch.no_grad():
                Zg = Z.to(DEVICE)
                pred = cm.mos_probe(Zg.mean(dim=1) if Zg.size(1) == 32 else Zg.reshape(len(Z), -1)).squeeze(-1).cpu().numpy()
            sr, pl = compute_srcc_plcc(pred, splits[sp_n]["mos"].numpy())
            if sp_n != "ID-ZeroCoT-Val (1000)":
                ood_s.append(sr)
            rows.append({"converter": cname, "shape": f"[{Z.size(1)}, {Z.size(2)}]", "dataset": sp_n, "desc_mos_srcc": round(sr, 4), "desc_mos_plcc": round(pl, 4)})
        print(f"  [{cname:16s}] Standalone ZeroCoT->MOS OOD3 Mean SRCC = {np.mean(ood_s):.4f} (AGHI={ood_s[0]:.4f}, A20K={ood_s[1]:.4f}, QEval={ood_s[2]:.4f})", flush=True)

    pd.DataFrame(rows).to_csv(CONV_CSV, index=False)
    return targets


# ==============================================================================
# 3. LAYER-10-ONLY Q-FORMER ARCHITECTURES (LEGACY vs SUBSPACE-GATED BASE CORRECTION)
# ==============================================================================
class Layer10BaseCorrectionQFormer(nn.Module):
    """
    Standard 12-Layer Q-Former + Standard Layer-12 `MeanPool -> Regressor`, tapping ONLY Layer 10:
      - `mode="legacy_mha"`: Standard 8-Head MHA side-branch on Layer 10 (no subspace gate).
      - `mode="gate_4x8"`:   Direct `4x8` fixed query slices (`Linear(768, 50)`) + Layer-10 Subspace Gate.
      - `mode="gate_32"`:    Direct `32`-query linear tap (`Linear(768, 50)`) + Layer-10 Subspace Gate.
    """
    def __init__(self, base_state: dict, mode: str = "gate_32"):
        super().__init__()
        self.mode = mode
        m, _, _ = load_model_and_preprocess("blip2_feature_extractor", "pretrain", is_eval=False, device="cpu")
        del m.visual_encoder, m.ln_vision
        m.Qformer.load_state_dict(base_state["Qformer"])
        m.query_tokens.data.copy_(base_state["query_tokens"])
        self.model = m.to(DEVICE)

        self.regressor_mm = nn.Sequential(nn.Linear(QFORMER_DIM, 256), nn.ReLU(), nn.Linear(256, 1))

        if mode == "legacy_mha":
            self.mha_q = nn.Parameter(torch.randn(1, 4, QFORMER_DIM))
            self.mha = nn.MultiheadAttention(embed_dim=QFORMER_DIM, num_heads=8, batch_first=True)
            self.heads4 = nn.ModuleList([nn.Linear(QFORMER_DIM, DIM_Z) for _ in range(4)])
        elif mode == "gate_4x8":
            self.down_ln = nn.ModuleList([nn.LayerNorm(QFORMER_DIM) for _ in range(4)])
            self.W_down = nn.ModuleList([nn.Linear(QFORMER_DIM, DIM_Z) for _ in range(4)])
            self.W_up = nn.ModuleList([nn.Linear(DIM_Z, QFORMER_DIM) for _ in range(4)])
            self.up_ln = nn.ModuleList([nn.LayerNorm(QFORMER_DIM) for _ in range(4)])
        elif mode == "gate_32":
            self.down_ln = nn.LayerNorm(QFORMER_DIM)
            self.W_down = nn.Linear(QFORMER_DIM, DIM_Z)
            self.W_up = nn.Linear(DIM_Z, QFORMER_DIM)
            self.up_ln = nn.LayerNorm(QFORMER_DIM)

        self._z_hat_l10 = None
        self._override_z_desc = None
        self.model.Qformer.bert.encoder.layer[TAP_LAYER - 1].register_forward_hook(self._hook_layer10)

    def _lift_z_to_32(self, z: torch.Tensor) -> torch.Tensor:
        B = z.size(0)
        if self.mode == "gate_4x8":
            u4 = torch.stack([self.up_ln[k](self.W_up[k](z[:, k, :])) for k in range(4)], dim=1)  # [B, 4, 768]
            return u4.unsqueeze(2).expand(B, 4, 8, QFORMER_DIM).reshape(B, 32, QFORMER_DIM)
        else:
            return self.up_ln(self.W_up(z))  # [B, 32, 768]

    def _hook_layer10(self, module, inp, out):
        seq = out[0]
        hq = seq[:, :32, :].float()
        hp = seq[:, 32:, :]
        B = hq.size(0)

        if self._override_z_desc is not None:
            u_desc = self._lift_z_to_32(self._override_z_desc).to(seq.dtype)
            return (torch.cat([u_desc, hp], dim=1),) + out[1:]

        if self.mode == "legacy_mha":
            attn_o, _ = self.mha(query=self.mha_q.expand(B, -1, -1), key=hq, value=hq)
            self._z_hat_l10 = torch.stack([self.heads4[k](attn_o[:, k, :]) for k in range(4)], dim=1)
            return out

        if self.mode == "gate_4x8":
            hg = hq.view(B, 4, 8, QFORMER_DIM).mean(dim=2)
            z_hat = torch.stack([self.W_down[k](self.down_ln[k](hg[:, k, :])) for k in range(4)], dim=1)
        else:
            z_hat = self.W_down(self.down_ln(hq))

        self._z_hat_l10 = z_hat
        u_hat = self._lift_z_to_32(z_hat)

        # 1-Line Layer-10 Subspace Gate:
        # Train: `s ~ Bernoulli(0.5)` per sample (forces Layers 11-12 to read MOS from `u_hat` when `s=0`).
        # Eval:  `s = 0.5` deterministic expectation (matches train mean & injects L10 TTA shift into L11-12).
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
        if self.mode == "legacy_mha":
            return cos_d.mean(dim=-1)
        hub_d = F.smooth_l1_loss(z_hat, z_tgt, reduction="none", beta=0.10).mean(dim=-1) * 10.0
        return (cos_d + 0.50 * hub_d).mean(dim=-1)


# ==============================================================================
# 4. TRAINING & STRICT RETRIEVAL-FREE LAYER-10 TTA EVALUATION
# ==============================================================================
@torch.no_grad()
def eval_zs(model: Layer10BaseCorrectionQFormer, sp: dict, bs: int = 64) -> Tuple[float, float]:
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


def train_model(name: str, model: Layer10BaseCorrectionQFormer, Z_tr: torch.Tensor, tr_sp: dict, va_sp: dict, epochs: int = 10):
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

            # Calibrate `LN_up(W_up(z_desc))` directly through existing Layers 11-12 + `regressor_mm`
            if model.mode != "legacy_mha":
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
    model.eval()
    return model


def eval_l10_grad_alignment(model: Layer10BaseCorrectionQFormer, sp: dict, Z_sp: torch.Tensor, bs: int = 32) -> dict:
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    q0 = model.model.query_tokens.detach()
    jac_list, ora_list, cos_list, preds = [], [], [], []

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
            preds.append(y_mm.detach().cpu())

    sr, pl = compute_srcc_plcc(torch.cat(preds).numpy(), sp["mos"].numpy())
    return {
        "zs_srcc": sr,
        "zs_plcc": pl,
        "l10_cos": float(torch.cat(cos_list).mean().item()),
        "jac_align": float(torch.cat(jac_list).mean().item()),
        "oracle_grad_cos": float(torch.cat(ora_list).mean().item()),
    }


def run_l10_only_tta(model: Layer10BaseCorrectionQFormer, sp: dict, Z_sp: torch.Tensor, tta_mode: str) -> Dict[int, Tuple[float, float]]:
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
            img, ids, msk, zb = sp["vit_fp16"][i:i+B].to(DEVICE), sp["input_ids"][i:i+B].long().to(DEVICE), sp["mm_mask"][i:i+B].long().to(DEVICE), Z_sp[i:i+B].to(DEVICE)
            qs = q0.clone().requires_grad_(True)
            opt = torch.optim.AdamW([qs], lr=8e-4)
            for s in range(max_s + 1):
                if s in preds:
                    with torch.no_grad():
                        p, _ = model.forward_pass(img, ids, msk, custom_queries=qs.expand(B, -1, -1))
                        preds[s][i:i+B] = p.cpu()
                if s == max_s:
                    break
                opt.zero_grad(set_to_none=True)
                _, zh = model.forward_pass(img, ids, msk, custom_queries=qs.expand(B, -1, -1))
                model.l10_loss_per_sample(zh, zb).mean().backward()
                opt.step()
    else:
        bs = 64
        for i in range(0, N, bs):
            B = min(bs, N - i)
            img, ids, msk, zb = sp["vit_fp16"][i:i+B].to(DEVICE), sp["input_ids"][i:i+B].long().to(DEVICE), sp["mm_mask"][i:i+B].long().to(DEVICE), Z_sp[i:i+B].to(DEVICE)
            q_anc = q0.expand(B, -1, -1).detach()
            Qb = q_anc.clone().requires_grad_(True)
            if tta_mode == "bs1_adamw":
                opt = torch.optim.AdamW([Qb], lr=6e-4, eps=1e-5)
            for s in range(max_s + 1):
                if s in preds:
                    with torch.no_grad():
                        p, _ = model.forward_pass(img, ids, msk, custom_queries=Qb)
                        preds[s][i:i+B] = p.cpu()
                if s == max_s:
                    break
                if tta_mode == "bs1_adamw":
                    opt.zero_grad(set_to_none=True)
                    _, zh = model.forward_pass(img, ids, msk, custom_queries=Qb)
                    loss = (model.l10_loss_per_sample(zh, zb) + 0.02 * (Qb - q_anc).pow(2).sum(dim=(1, 2))).sum()
                    loss.backward()
                    opt.step()
                elif tta_mode == "bs1_ngd":
                    if Qb.grad is not None:
                        Qb.grad.zero_()
                    _, zh = model.forward_pass(img, ids, msk, custom_queries=Qb)
                    model.l10_loss_per_sample(zh, zb).sum().backward()
                    with torch.no_grad():
                        gn = Qb.grad.flatten(1).norm(dim=1).view(B, 1, 1).clamp_min(1e-6)
                        Qb.sub_(2.0e-2 * (Qb.grad / gn) + 4e-4 * (Qb - q_anc))

    return {s: compute_srcc_plcc(preds[s].numpy(), gt_np) for s in TTA_STEPS}


def main():
    t0 = time.time()
    set_seed(SEED)
    print("=" * 112, flush=True)
    print("  LAYER-10-ONLY BASE-QUERY CORRECTION BENCHMARK ON ZEROCOT (ZERO RETRIEVAL)", flush=True)
    print("=" * 112, flush=True)

    tmp, _, _ = load_model_and_preprocess("blip2_feature_extractor", "pretrain", is_eval=False, device="cpu")
    del tmp.visual_encoder, tmp.ln_vision
    base_state = {
        "Qformer": {k: v.detach().cpu().clone() for k, v in tmp.Qformer.state_dict().items()},
        "query_tokens": tmp.query_tokens.detach().cpu().clone(),
    }
    bert_tok = tmp.tokenizer
    del tmp; gc.collect()

    splits, val800 = load_all_splits(bert_tok)
    anchor = get_anchor_l10_queries(base_state, splits["Train-9000"], splits["ID-ZeroCoT-Val (1000)"])
    targets = train_converters(splits, anchor)

    specs = [
        ("M0_Legacy_L10_MHA_SAE50",         "legacy_mha", "C0_SAE50"),
        ("M1_L10_SubspaceGate_4x8_QIB50",   "gate_4x8",   "C1_QIB50"),
        ("M2_L10_SubspaceGate_Desc2Query32", "gate_32",    "C2_Desc2Query32"),
    ]
    eval_names = ["ID-ZeroCoT-Val (1000)", "AGHI-QA (800)", "AGIQA-20K (800)", "Q-Eval (800)"]
    main_rows, traj_rows = [], []

    for mname, mode_str, ckey in specs:
        mod = Layer10BaseCorrectionQFormer(base_state, mode=mode_str)
        mod = train_model(mname, mod, targets[ckey]["Train-9000"], splits["Train-9000"], splits["ID-ZeroCoT-Val (1000)"], epochs=10)
        v8_sr, _ = eval_zs(mod, val800) if val800 is not None else (0.0, 0.0)

        for sp_n in eval_names:
            sp, Z = splits[sp_n], targets[ckey][sp_n]
            diag = eval_l10_grad_alignment(mod, sp, Z)
            tr_b16 = run_l10_only_tta(mod, sp, Z, "bs16_adamw")
            tr_b1a = run_l10_only_tta(mod, sp, Z, "bs1_adamw")
            tr_b1n = run_l10_only_tta(mod, sp, Z, "bs1_ngd")

            for tag, trj in [("bs16_adamw", tr_b16), ("bs1_adamw", tr_b1a), ("bs1_ngd", tr_b1n)]:
                for s, (sr_s, pl_s) in trj.items():
                    traj_rows.append({"model": mname, "dataset": sp_n, "tta_mode": tag, "step": s, "srcc": round(sr_s, 4), "plcc": round(pl_s, 4), "gain": round(sr_s - diag["zs_srcc"], 4)})

            pos = [1, 3, 5, 10, 15]
            b16_best = max(pos, key=lambda s: tr_b16[s][0])
            b1a_best = max(pos, key=lambda s: tr_b1a[s][0])
            b1n_best = max(pos, key=lambda s: tr_b1n[s][0])

            row = {
                "model": mname,
                "converter": ckey,
                "dataset": sp_n,
                "evalmi_val800_zs": round(v8_sr, 4),
                "zs_srcc": round(diag["zs_srcc"], 4),
                "zs_plcc": round(diag["zs_plcc"], 4),
                "l10_cos": round(diag["l10_cos"], 4),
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
                f"  [{mname:33s} | {sp_n:20s}] ZS={diag['zs_srcc']:.4f} | Jac={diag['jac_align']:.3f} | Ora={diag['oracle_grad_cos']:+.4f} || "
                f"BS16@5={tr_b16[5][0]:.4f} ({tr_b16[5][0]-diag['zs_srcc']:+.4f}) | "
                f"BS1_Adam@5={tr_b1a[5][0]:.4f} ({tr_b1a[5][0]-diag['zs_srcc']:+.4f}) | "
                f"BS1_NGD@10={tr_b1n[10][0]:.4f} ({tr_b1n[10][0]-diag['zs_srcc']:+.4f}, Best={tr_b1n[b1n_best][0]:.4f})",
                flush=True,
            )

        pd.DataFrame(main_rows).to_csv(MAIN_CSV, index=False)
        pd.DataFrame(traj_rows).to_csv(TRAJ_CSV, index=False)
        del mod; gc.collect(); torch.cuda.empty_cache()

    print(f"\nCOMPLETED ALL 3 MODELS IN {(time.time()-t0)/60.0:.2f} MIN! Saved to {MAIN_CSV}", flush=True)


if __name__ == "__main__":
    main()
