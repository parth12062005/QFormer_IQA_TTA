#!/home/ovais/miniconda/envs/qwen_vl/bin/python
"""
Standalone Prompt-Image Alignment (AlignHead128) on OOD 800 Benchmarks (2026)
=============================================================================
Radical Scaffolding Elimination:
  1. Strips all legacy CleanMetaNet scaffolding:
     - ZERO prototype gallery retrieval (no 3,000 prototype kNN searches).
     - ZERO Teacher S1 dependency (no external LLM/VLM calls at test time).
     - ZERO 384D Hadamard concatenation or 4-aspect gate MLPs.
  2. Standalone `AlignHead128` (~230K parameters):
     - Maps visual mean queries `h_bar` (768D) -> 128D and prompt `p_1024` -> 128D.
     - Calibrated affine score: `y_align = gamma * cos(u_v, u_p) + beta`.
     - Supervised on Train-9000 with MSE + 0.50 * PairwiseRank against ground-truth MOS.
  3. Decoupled Hierarchical Integration with `M3_L10_SubspaceGate_4x8_SAE50`:
     - Layer 10: Intrinsic 4-aspect quality subspaces (`Tech`, `Aes`, `Nat`, `Def`) via `C0_SAE50`.
     - Layer 12: Extrinsic prompt-image semantic alignment via `AlignHead128`.
  4. Standardized Evaluation on 800 Images Across All OOD Benchmarks:
     - `AGHI-QA (800)`
     - `AGIQA-20K (800)`
     - `Q-Eval (800)`
     - `ID-ZeroCoT-Val (1000)`
     Trajectory steps logged: T in {0, 1, 3, 5, 10, 15} for both `bs16_adamw` and `bs1_adamw`.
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
DIM_ALIGN = 128
TAP_LAYER = 10
TTA_STEPS = (0, 1, 3, 5, 10, 15)

OUT_DIR = "/home/ovais/QFormer_IQA_TTA/checkpoints/master_ablations_2026/l10_alignhead128_ood800"
os.makedirs(OUT_DIR, exist_ok=True)

M3_CKPT_PATH = "/home/ovais/QFormer_IQA_TTA/checkpoints/master_ablations_2026/l10_linear_subspace_confgate/M3_L10_SubspaceGate_4x8_SAE50.pt"
CACHE_PT = "/home/ovais/QFormer_IQA_TTA/checkpoints/master_ablations_2026/l10_base_correction_zerocot/zerocot_evaclip_prompt_cache.pt"

MAIN_CSV = os.path.join(OUT_DIR, "part1_alignhead128_summary.csv")
TRAJ_CSV = os.path.join(OUT_DIR, "part2_alignhead128_trajectories.csv")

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


def scale_free_plcc_loss(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Scale-free Pearson correlation loss: 2 * (1 - r(u, v)).

    Has zero mean bias force, zero variance-crushing radial force, and target
    spread invariance.
    """
    if u.size(0) < 3:
        return F.mse_loss(u, v) * 0.0
    u_c = u - u.mean()
    v_c = v - v.mean()
    norm_u = u_c.norm(p=2).clamp_min(1e-6)
    norm_v = v_c.norm(p=2).clamp_min(1e-6)
    r = (u_c * v_c).sum() / (norm_u * norm_v)
    return 2.0 * (1.0 - r.clamp(-1.0, 1.0))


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
        h12_mean = mm_out.last_hidden_state[:, :32, :].float().mean(dim=1)
        pred_mm = self.regressor_mm(h12_mean).squeeze(-1)
        return pred_mm, self._z_hat_l10, h12_mean

    def l10_loss_per_sample(self, z_hat: torch.Tensor, z_tgt: torch.Tensor) -> torch.Tensor:
        cos_d = 1.0 - F.cosine_similarity(z_hat, z_tgt, dim=-1)
        hub_d = F.smooth_l1_loss(z_hat, z_tgt, reduction="none", beta=0.10).mean(dim=-1) * 10.0
        return (cos_d + 0.50 * hub_d).mean(dim=-1)


class AlignHead128(nn.Module):
    """
    Standalone Prompt-Image Alignment Head (~230K parameters total).
    Zero prototype galleries, zero teacher S1, zero Hadamard routing.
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


# ==============================================================================
# 4. TRAIN ALIGNHEAD128 ON TRAIN-9000 & EXTRACT ZERO-LEAKAGE SOURCE STATS
# ==============================================================================
def train_align_head(
    m3_model: Layer10SubspaceGateQFormer,
    tr_sp: dict,
    va_sp: dict,
    epochs: int = 40,
) -> AlignHead128:
    print("\n>>> [STEP 3] TRAINING STANDALONE ALIGNHEAD128 (~230K PARAMS) ON TRAIN-9000", flush=True)
    m3_model.eval()
    for p in m3_model.parameters():
        p.requires_grad_(False)

    # 1. Pre-extract h_bar for Train-9000 and ID-Val to make training lightning-fast
    def extract_hbar(sp):
        h_list = []
        with torch.no_grad():
            for i in range(0, len(sp["mos"]), 64):
                _, _, h_bar = m3_model.forward_pass(
                    sp["vit_fp16"][i : i + 64].to(DEVICE),
                    sp["input_ids"][i : i + 64].long().to(DEVICE),
                    sp["mm_mask"][i : i + 64].long().to(DEVICE),
                )
                h_list.append(h_bar.cpu())
        return torch.cat(h_list, dim=0)

    print("  Pre-extracting frozen Layer-12 h_bar on Train-9000 & ID-Val...", flush=True)
    hbar_tr = extract_hbar(tr_sp)
    hbar_va = extract_hbar(va_sp)

    align_head = AlignHead128().to(DEVICE)
    opt = torch.optim.AdamW(align_head.parameters(), lr=2e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    ld = DataLoader(TensorDataset(torch.arange(len(tr_sp["mos"]))), batch_size=256, shuffle=True, drop_last=True)
    y_tr = tr_sp["mos"]
    p_tr = tr_sp["p_1024"]

    best_sr, best_sd = -1.0, None
    for ep in range(1, epochs + 1):
        align_head.train()
        for (bi,) in ld:
            hb = hbar_tr[bi].to(DEVICE)
            pb = p_tr[bi].to(DEVICE)
            yb = y_tr[bi].to(DEVICE)

            opt.zero_grad(set_to_none=True)
            _, y_align = align_head(hb, pb)
            loss = mos_loss_fn(y_align, yb)
            loss.backward()
            opt.step()
        sch.step()

        # Evaluate on ID-Val
        align_head.eval()
        with torch.no_grad():
            _, y_val_pred = align_head(hbar_va.to(DEVICE), va_sp["p_1024"].to(DEVICE))
            sr_va, pl_va = compute_srcc_plcc(y_val_pred.cpu().numpy(), va_sp["mos"].numpy())

        if sr_va > best_sr:
            best_sr = sr_va
            best_sd = {k: v.detach().cpu().clone() for k, v in align_head.state_dict().items()}

        if ep in (5, 15, 30, 40):
            print(f"  [AlignHead128] Ep {ep:02d}/{epochs} | Standalone Align->MOS ID-Val SRCC={sr_va:.4f} (Best={best_sr:.4f})", flush=True)

    align_head.load_state_dict(best_sd)
    torch.save(best_sd, os.path.join(OUT_DIR, "align_head128.pt"))
    align_head.eval()
    return align_head


@torch.no_grad()
def get_source_conf_gate_cfg(
    m3_model: Layer10SubspaceGateQFormer,
    tr_sp: dict,
    Z_tr: torch.Tensor,
    align_head: AlignHead128,
    bs: int = 64,
) -> dict:
    m3_model.eval()
    cos_l10_all = []
    cos_align_all = []
    for i in range(0, len(tr_sp["mos"]), bs):
        _, zh, hb = m3_model.forward_pass(
            tr_sp["vit_fp16"][i : i + bs].to(DEVICE),
            tr_sp["input_ids"][i : i + bs].long().to(DEVICE),
            tr_sp["mm_mask"][i : i + bs].long().to(DEVICE),
        )
        zb = Z_tr[i : i + bs].to(DEVICE)
        pb = tr_sp["p_1024"][i : i + bs].to(DEVICE)
        s_cos, _ = align_head(hb, pb)
        cos_l10_all.append(F.cosine_similarity(zh, zb, dim=-1).mean(dim=-1).cpu())
        cos_align_all.append(s_cos.cpu())

    cos_l10 = torch.cat(cos_l10_all, dim=0)
    cos_align = torch.cat(cos_align_all, dim=0)

    z_bar_tr = Z_tr.float().mean(dim=0, keepdim=True)
    spec_tr = (Z_tr.float() - z_bar_tr).flatten(1).norm(dim=1)
    sigma_tr = float(torch.quantile(spec_tr, 0.75).item())
    tau_l10 = float(torch.quantile(cos_l10, 0.50).item())
    tau_align = float(torch.quantile(cos_align, 0.50).item())

    print(f"  [Source Confidence Stats on Train-9000] sigma_tr={sigma_tr:.4f} | tau_l10={tau_l10:.4f} | tau_align={tau_align:.4f}", flush=True)
    return {
        "z_bar_tr": z_bar_tr.to(DEVICE),
        "sigma_tr": sigma_tr,
        "tau_l10": tau_l10,
        "tau_align": tau_align,
    }


def compute_gate_weight(zh: torch.Tensor, z_tgt: torch.Tensor, s_align: torch.Tensor, gate_cfg: dict) -> torch.Tensor:
    spec = (z_tgt - gate_cfg["z_bar_tr"]).flatten(1).norm(dim=1)
    w_spec = torch.clamp(spec / max(gate_cfg["sigma_tr"], 1e-6), 0.0, 1.0)
    cos_l10 = F.cosine_similarity(zh.detach(), z_tgt, dim=-1).mean(dim=-1)
    agree_mask = (cos_l10 < gate_cfg["tau_l10"]).float()
    return w_spec * agree_mask


# ==============================================================================
# 5. ZERO-LEAKAGE TTA ENGINE ON 800-IMAGE OOD DATASETS
# ==============================================================================
def run_align_tta_condition(
    m3_model: Layer10SubspaceGateQFormer,
    align_head: AlignHead128,
    sp: dict,
    Z_sp: torch.Tensor,
    condition: str,
    tta_mode: str,
    gate_cfg: Optional[dict] = None,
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

    # Precompute zero-shot consensus anchors for consensus conditions (C3, C5, C6)
    y_cons_all = None
    if "consensus" in condition.lower() or "plcc" in condition.lower():
        with torch.no_grad():
            ps_mm, ps_al = [], []
            for i in range(0, N, 64):
                B_sub = min(64, N - i)
                p_mm, _, h_b = m3_model.forward_pass(
                    sp["vit_fp16"][i : i + B_sub].to(DEVICE),
                    sp["input_ids"][i : i + B_sub].long().to(DEVICE),
                    sp["mm_mask"][i : i + B_sub].long().to(DEVICE),
                )
                _, y_al = align_head(h_b, sp["p_1024"][i : i + B_sub].to(DEVICE))
                ps_mm.append(p_mm.cpu())
                ps_al.append(y_al.cpu())
            y_mm_0 = torch.cat(ps_mm, dim=0)
            y_al_0 = torch.cat(ps_al, dim=0)
            y_cons_all = (0.50 * y_mm_0 + 0.50 * y_al_0).float()

    if tta_mode == "bs16_adamw":
        bs = 16
        for i in range(0, N, bs):
            B = min(bs, N - i)
            img = sp["vit_fp16"][i : i + B].to(DEVICE)
            ids = sp["input_ids"][i : i + B].long().to(DEVICE)
            msk = sp["mm_mask"][i : i + B].long().to(DEVICE)
            zb = Z_sp[i : i + B].to(DEVICE)
            pb = sp["p_1024"][i : i + B].to(DEVICE)
            y_cons = y_cons_all[i : i + B].to(DEVICE) if y_cons_all is not None else None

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
                p_mm, zh, hb = m3_model.forward_pass(img, ids, msk, custom_queries=qs.expand(B, -1, -1))
                s_cos, y_align = align_head(hb, pb)

                # Compute loss based on condition
                loss_l10 = m3_model.l10_loss_per_sample(zh, zb)  # [B]
                l_anc = 0.02 * (qs - q0).pow(2).sum()

                if condition == "C1_Pure_L10_Desc":
                    loss = loss_l10.mean() + l_anc
                elif condition == "C2_Pure_Align_Direct":
                    loss = (1.0 - s_cos).mean() + l_anc
                elif condition == "C3_Pure_Align_Consensus":
                    loss = F.mse_loss(y_align, y_cons) + l_anc
                elif condition == "C4_Integrated_Direct":
                    loss = loss_l10.mean() + 0.15 * (1.0 - s_cos).mean() + l_anc
                elif condition == "C5_Integrated_Consensus":
                    loss = loss_l10.mean() + 0.15 * F.mse_loss(y_align, y_cons) + l_anc
                elif condition == "C6_Integrated_ScaleFree_PLCC":
                    loss = loss_l10.mean() + 0.15 * scale_free_plcc_loss(s_cos, y_cons) + l_anc
                elif condition == "C7_Integrated_ConfGated":
                    gb = compute_gate_weight(zh, zb, s_cos, gate_cfg)
                    g_sum = float(gb.sum().item())
                    if g_sum > 1e-6:
                        loss_sample = loss_l10 + 0.15 * (1.0 - s_cos)
                        w_norm = gb / g_sum
                        loss = (w_norm * loss_sample).sum() + l_anc
                    else:
                        loss = qs.sum() * 0.0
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
            y_cons = y_cons_all[i : i + B].to(DEVICE) if y_cons_all is not None else None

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
                p_mm, zh, hb = m3_model.forward_pass(img, ids, msk, custom_queries=Qb)
                s_cos, y_align = align_head(hb, pb)

                loss_l10 = m3_model.l10_loss_per_sample(zh, zb)  # [B]
                l_anc = 0.02 * (Qb - q_anc).pow(2).sum(dim=(1, 2))  # [B]

                if condition == "C1_Pure_L10_Desc":
                    per_sample_loss = loss_l10 + l_anc
                elif condition == "C2_Pure_Align_Direct":
                    per_sample_loss = (1.0 - s_cos) + l_anc
                elif condition == "C3_Pure_Align_Consensus":
                    per_sample_loss = (y_align - y_cons).pow(2) + l_anc
                elif condition == "C4_Integrated_Direct":
                    per_sample_loss = loss_l10 + 0.15 * (1.0 - s_cos) + l_anc
                elif condition == "C5_Integrated_Consensus":
                    per_sample_loss = loss_l10 + 0.15 * (y_align - y_cons).pow(2) + l_anc
                elif condition == "C6_Integrated_ScaleFree_PLCC":
                    per_sample_loss = loss_l10 + 0.15 * (1.0 - s_cos) + l_anc  # PLCC reduces to direct cosine on B=1
                elif condition == "C7_Integrated_ConfGated":
                    gb = compute_gate_weight(zh, zb, s_cos, gate_cfg)
                    per_sample_loss = gb * (loss_l10 + 0.15 * (1.0 - s_cos)) + l_anc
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
    print("  STANDALONE PROMPT-IMAGE ALIGNMENT (ALIGNHEAD128) + M3 L10 SUBSPACE GATE BENCHMARK (OOD 800)", flush=True)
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

    # 2. Train and attach standalone AlignHead128
    align_head = train_align_head(m3_model, splits["Train-9000"], splits["ID-ZeroCoT-Val (1000)"])
    gate_cfg = get_source_conf_gate_cfg(m3_model, splits["Train-9000"], targets["Train-9000"], align_head)

    # 3. Benchmark all conditions across the 800-image OOD datasets
    eval_names = ["ID-ZeroCoT-Val (1000)", "AGHI-QA (800)", "AGIQA-20K (800)", "Q-Eval (800)"]
    conditions = [
        ("C0_ZeroShot",                    "Baseline Zero-Shot M3"),
        ("C1_Pure_L10_Desc",               "Pure L10 Description TTA"),
        ("C2_Pure_Align_Direct",           "Pure Standalone AlignHead128 (Direct Cos)"),
        ("C3_Pure_Align_Consensus",        "Pure Standalone AlignHead128 (Consensus)"),
        ("C4_Integrated_Direct",           "Integrated M3 + AlignHead128 (Direct Cos)"),
        ("C5_Integrated_Consensus",        "Integrated M3 + AlignHead128 (Consensus MSE)"),
        ("C6_Integrated_ScaleFree_PLCC",   "Integrated M3 + AlignHead128 (Scale-Free PLCC)"),
        ("C7_Integrated_ConfGated",        "Integrated M3 + AlignHead128 (Source ConfGated)"),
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
                p_mm, _, _ = m3_model.forward_pass(
                    sp["vit_fp16"][i : i + 64].to(DEVICE),
                    sp["input_ids"][i : i + 64].long().to(DEVICE),
                    sp["mm_mask"][i : i + 64].long().to(DEVICE),
                )
                ps.append(p_mm.cpu())
        sr_zs, pl_zs = compute_srcc_plcc(torch.cat(ps).numpy(), sp["mos"].numpy())
        zs_scores[sp_n] = (sr_zs, pl_zs)
        print(f"  [Zero-Shot Baseline] {sp_n:24s}: SRCC={sr_zs:.4f} | PLCC={pl_zs:.4f}", flush=True)

    for cond_id, cond_desc in conditions:
        print(f"\n>>> RUNNING [{cond_id:30s}] ({cond_desc})", flush=True)
        ood_pure_b16, ood_pure_b1 = [], []

        for sp_n in eval_names:
            sp = splits[sp_n]
            Z = targets[sp_n]
            sr_zs, pl_zs = zs_scores[sp_n]

            if cond_id == "C0_ZeroShot":
                tr_b16 = {s: (sr_zs, pl_zs) for s in TTA_STEPS}
                tr_b1a = {s: (sr_zs, pl_zs) for s in TTA_STEPS}
            else:
                tr_b16 = run_align_tta_condition(m3_model, align_head, sp, Z, cond_id, "bs16_adamw", gate_cfg)
                tr_b1a = run_align_tta_condition(m3_model, align_head, sp, Z, cond_id, "bs1_adamw", gate_cfg)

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
                f"  [{cond_id:30s} | {sp_n:22s}] ZS={sr_zs:.4f} || "
                f"BS16@5={tr_b16[5][0]:.4f} ({tr_b16[5][0]-sr_zs:+.4f}, Best@s{b16_best_step}={b16_best_srcc:.4f}) | "
                f"BS1@5={tr_b1a[5][0]:.4f} ({tr_b1a[5][0]-sr_zs:+.4f}, Best@s{b1a_best_step}={b1a_best_srcc:.4f})",
                flush=True,
            )

        mean_ood_b16 = np.mean(ood_pure_b16)
        mean_ood_b1 = np.mean(ood_pure_b1)
        print(f"  >>> [{cond_id:30s}] OOD3 Mean Peak SRCC: BS16 = {mean_ood_b16:.4f} | BS1 = {mean_ood_b1:.4f}", flush=True)

    pd.DataFrame(main_rows).to_csv(MAIN_CSV, index=False)
    pd.DataFrame(traj_rows).to_csv(TRAJ_CSV, index=False)
    print(f"\nBENCHMARK COMPLETED IN {(time.time() - t0) / 60.0:.2f} MIN! Saved to {MAIN_CSV}", flush=True)


if __name__ == "__main__":
    main()
