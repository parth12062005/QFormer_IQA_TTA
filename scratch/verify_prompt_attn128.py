#!/usr/bin/env python3
"""
Deep self-check: verify PromptAttn128 across gamma_res in {0.0, 0.5, 1.0} on Train-9000 -> ID-Val (1000).
Checks standalone align-to-MOS SRCC, attention entropy, and potential pitfalls.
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
from typing import Tuple, Optional

from lavis.models import load_model_and_preprocess

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42

def set_seed(s: int = SEED):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)

set_seed()

OUT_DIR = "/home/ovais/QFormer_IQA_TTA/checkpoints/master_ablations_2026/l10_alignhead128_ood800"
M3_CKPT_PATH = "/home/ovais/QFormer_IQA_TTA/checkpoints/master_ablations_2026/l10_linear_subspace_confgate/M3_L10_SubspaceGate_4x8_SAE50.pt"
CACHE_PT = "/home/ovais/QFormer_IQA_TTA/checkpoints/master_ablations_2026/l10_base_correction_zerocot/zerocot_evaclip_prompt_cache.pt"
EVALMI_TRAIN_CSV = "/home/ovais/QFormer_IQA_TTA/Evalmi_new/evalmi_train_full_gen_responses_PT1.csv"
NOCOT_QWEN_CSV = "/home/ovais/QFormer_IQA_TTA/checkpoints/evalmi_train_32k_zero_cot/evalmi_train_32k_prompted_Qwen3-VL-8B.csv"
TRAIN10K_VIT_PT = "/home/ovais/QFormer_IQA_TTA/scratch/evalmi_train_10k_seed42_vit_cache.pt"
EVALMI_VAL800_PT = "/home/ovais/QFormer_IQA_TTA/scratch/evalmi_val_800_metagate_features.pt"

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

# Load locked M3 model
from run_l10_alignhead128_ood800_2026 import Layer10SubspaceGateQFormer, load_all_splits

print("\n>>> LOADING BLIP2 BASE & M3 MODEL...", flush=True)
tmp, _, _ = load_model_and_preprocess("blip2_feature_extractor", "pretrain", is_eval=False, device="cpu")
del tmp.visual_encoder, tmp.ln_vision
base_state = {
    "Qformer": {k: v.detach().cpu().clone() for k, v in tmp.Qformer.state_dict().items()},
    "query_tokens": tmp.query_tokens.detach().cpu().clone(),
}
bert_tok = tmp.tokenizer
del tmp; gc.collect()

splits, _ = load_all_splits(bert_tok)

m3_model = Layer10SubspaceGateQFormer(base_state)
m3_sd = torch.load(M3_CKPT_PATH, map_location="cpu", weights_only=False)
m3_model.load_state_dict(m3_sd)
m3_model = m3_model.to(DEVICE).eval()
for p in m3_model.parameters():
    p.requires_grad_(False)
print("  Locked M3 model loaded.", flush=True)

# Pre-extract full 32 query tokens H: [N, 32, 768]
def extract_H_seq(sp):
    H_list = []
    with torch.no_grad():
        for i in range(0, len(sp["mos"]), 64):
            B = min(64, len(sp["mos"]) - i)
            img = sp["vit_fp16"][i : i + B].to(DEVICE)
            ids = sp["input_ids"][i : i + B].long().to(DEVICE)
            msk = sp["mm_mask"][i : i + B].long().to(DEVICE)
            att = torch.ones((B, img.size(1)), dtype=torch.long, device=DEVICE)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                mm_out = m3_model.model.Qformer.bert(
                    ids, query_embeds=m3_model.model.query_tokens.expand(B, -1, -1),
                    attention_mask=msk, encoder_hidden_states=img, encoder_attention_mask=att, return_dict=True
                )
            H_list.append(mm_out.last_hidden_state[:, :32, :].float().cpu())
    return torch.cat(H_list, dim=0)

print("\n>>> PRE-EXTRACTING FULL 32 QUERIES H [N, 32, 768] FOR TRAIN-9000 & ID-VAL...", flush=True)
t0 = time.time()
H_tr = extract_H_seq(splits["Train-9000"])
H_va = extract_H_seq(splits["ID-ZeroCoT-Val (1000)"])
print(f"  Extracted H_tr {H_tr.shape} and H_va {H_va.shape} in {time.time() - t0:.2f}s", flush=True)

class PromptAttn128(nn.Module):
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

    def forward(self, H: torch.Tensor, p_1024: torch.Tensor, stop_grad_attn: bool = False) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        q_p = self.proj_q(p_1024.float()).unsqueeze(1) # [B, 1, 128]
        K_v = self.proj_k(H.float())                   # [B, 32, 128]
        V_v = self.proj_v(H.float())                   # [B, 32, 128]

        scores = torch.bmm(q_p, K_v.transpose(1, 2)) / math.sqrt(self.hidden_dim) # [B, 1, 32]
        attn = F.softmax(scores, dim=-1) # [B, 1, 32]
        
        attn_weights = attn.detach() if stop_grad_attn else attn
        
        u_attn = torch.bmm(attn_weights, V_v).squeeze(1) # [B, 128]
        u_mean = V_v.mean(dim=1)                         # [B, 128]
        
        u_v = (1.0 - self.gamma_res) * u_mean + self.gamma_res * u_attn
        
        u_v_norm = F.normalize(u_v, dim=-1)
        q_p_norm = F.normalize(q_p.squeeze(1), dim=-1)
        
        s_cos = (u_v_norm * q_p_norm).sum(dim=-1)
        y_align = self.cos_scale * s_cos + self.cos_bias
        return s_cos, y_align, attn.squeeze(1)

# Benchmark 3 variants of gamma_res
gamma_variants = [
    (0.0, "Pure Arithmetic Mean (AlignHead128 Baseline)"),
    (0.5, "Balanced Residual (50% Mean + 50% Prompt-Attn)"),
    (1.0, "Pure Prompt Cross-Attention (100% Attn)"),
]

y_tr = splits["Train-9000"]["mos"]
p_tr = splits["Train-9000"]["p_1024"]
y_va = splits["ID-ZeroCoT-Val (1000)"]["mos"].numpy()
p_va = splits["ID-ZeroCoT-Val (1000)"]["p_1024"]

results = []
for g_val, g_desc in gamma_variants:
    print(f"\n" + "=" * 90, flush=True)
    print(f"  TRAINING VARIANT: gamma_res={g_val:.1f} ({g_desc})", flush=True)
    print("=" * 90, flush=True)
    
    set_seed(42)
    head = PromptAttn128(gamma_res=g_val).to(DEVICE)
    opt = torch.optim.AdamW(head.parameters(), lr=2e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=40, eta_min=1e-5)
    
    ld = DataLoader(TensorDataset(torch.arange(len(y_tr))), batch_size=256, shuffle=True, drop_last=True)
    
    best_sr, best_ep, best_entropy = -1.0, 0, 0.0
    for ep in range(1, 41):
        head.train()
        for (bi,) in ld:
            Hb = H_tr[bi].to(DEVICE)
            pb = p_tr[bi].to(DEVICE)
            yb = y_tr[bi].to(DEVICE)
            
            opt.zero_grad(set_to_none=True)
            s_cos, y_pred, _ = head(Hb, pb)
            loss = F.mse_loss(y_pred, yb) + 0.50 * pairwise_rank_loss(y_pred, yb)
            loss.backward()
            opt.step()
        sch.step()
        
        # Eval on ID-Val
        head.eval()
        with torch.no_grad():
            _, y_va_pred, attn_va = head(H_va.to(DEVICE), p_va.to(DEVICE))
            sr_va, pl_va = compute_srcc_plcc(y_va_pred.cpu().numpy(), y_va)
            entropy = -(attn_va * (attn_va + 1e-8).log()).sum(dim=-1).mean().item()
            
        if sr_va > best_sr:
            best_sr = sr_va
            best_ep = ep
            best_entropy = entropy
            
        if ep in (10, 20, 30, 40):
            print(f"  Ep {ep:02d}/40 | Val SRCC={sr_va:.4f} | PLCC={pl_va:.4f} | Attn Entropy={entropy:.4f} (Max={math.log(32):.4f})", flush=True)
            
    print(f"  >>> BEST for gamma_res={g_val:.1f}: SRCC = {best_sr:.4f} (at Ep {best_ep}, Entropy = {best_entropy:.4f})", flush=True)
    results.append({
        "gamma_res": g_val,
        "desc": g_desc,
        "best_srcc": best_sr,
        "best_ep": best_ep,
        "best_entropy": best_entropy,
    })

print("\n" + "=" * 90, flush=True)
print("  FINAL SELF-CHECK COMPARISON SUMMARY:")
print("=" * 90, flush=True)
for r in results:
    print(f"  gamma_res={r['gamma_res']:.1f} | Best ID-Val SRCC = {r['best_srcc']:.4f} | Attn Entropy = {r['best_entropy']:.4f} ({r['desc']})")
print("=" * 90, flush=True)
