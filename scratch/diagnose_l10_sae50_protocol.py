#!/home/ovais/miniconda/envs/qwen_vl/bin/python
"""
Phase 0 Diagnostic Audit for Layer-10 Aspect-Aligned Q-Former Design
=====================================================================
Checks 4 structural hypotheses on cached Train-9000, ID-ZeroCoT-Val (1000),
and 3x800 OOD splits before writing/training any new architecture:
  1. ZeroCoTSAE50 Target Manifold & Anisotropy (per-dim std ratio, RankMe, PC-MOS corr, frozen AE head SRCC)
  2. M3 (Layer10SubspaceGateQFormer) 768D/50D RankMe, Unbiased CKA, Modality Gap, Proto-Acc, SimKD SRCC
  3. M0 (best_layer10.pth MHA tap) Cross-Attention Collapse (4x4 map cosine, entropy, top-3 mass, RankMe)
  4. BLIP-2 Layer Indexing Check: layer[8] vs layer[9] (self-attn) vs layer[10] (cross-attn) vs layer[11]
"""

import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import gc
import time
import random
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from scipy.stats import spearmanr, pearsonr
from lavis.models import load_model_and_preprocess

SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
QFORMER_DIM = 768
DIM_Z = 50

BASE_DIR = "/home/ovais/QFormer_IQA_TTA/checkpoints/master_ablations_2026/l10_base_correction_zerocot"
CACHE_PT = os.path.join(BASE_DIR, "zerocot_evaclip_prompt_cache.pt")
M3_CKPT = "/home/ovais/QFormer_IQA_TTA/checkpoints/master_ablations_2026/l10_linear_subspace_confgate/M3_L10_SubspaceGate_4x8_SAE50.pt"
M0_CKPT = "/home/ovais/QFormer_IQA_TTA/checkpoints/linear50_nocot_qwen3vl_attnpool_layer10_seed42/best_layer10.pth"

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
ASPECT_NAMES = ["Technical", "Aesthetics", "Naturalness", "Defects"]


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


def rankme(Z: torch.Tensor) -> float:
    """RankMe effective rank: exp(-sum p_k log p_k) over singular values of centered Z (computed fast on GPU)."""
    Zf = Z.float().to(DEVICE)
    Zf = Zf - Zf.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(Zf)
    p = s / (s.sum() + 1e-12)
    p = p[p > 1e-12]
    return float(torch.exp(-(p * torch.log(p)).sum()).item())


def unbiased_hsic1(K: torch.Tensor, L: torch.Tensor) -> float:
    """Song et al. unbiased HSIC_1 estimator with zeroed diagonals."""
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


def unbiased_linear_cka(X: torch.Tensor, Y: torch.Tensor, batch_size: int = 250) -> float:
    """Average unbiased minibatch linear CKA (Song et al. HSIC_1)."""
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


def load_all_splits(bert_tok) -> dict:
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
        },
        "ID-ZeroCoT-Val (1000)": {
            "mos": torch.tensor([mos_map[nm] for _, nm in va_sel], dtype=torch.float32),
            "vit_fp16": vit_embs[[i for i, _ in va_sel]].contiguous(),
            "input_ids": va_ids,
            "mm_mask": va_msk,
            "x_1024": tcache["ID-ZeroCoT-Val (1000)"]["x_1024"],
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
        }
    del d_vit, cross_vit, tcache
    gc.collect()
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


def train_and_audit_sae50(splits: dict) -> Tuple[ZeroCoTSAE50, Dict[str, torch.Tensor]]:
    print("\n" + "=" * 100)
    print("  DIAGNOSTIC 1: ZeroCoTSAE50 TARGET MANIFOLD & ANISOTROPY SPECTRUM")
    print("=" * 100)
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
    c0.eval()

    targets = {sp_n: c0.encode_split(sp) for sp_n, sp in splits.items()}
    Z_tr = targets["Train-9000"]  # [9000, 4, 50]
    Z_flat = Z_tr.reshape(-1, DIM_Z)
    stds_all = Z_flat.std(dim=0)
    sv_all = torch.linalg.svdvals((Z_flat - Z_flat.mean(dim=0, keepdim=True)).to(DEVICE)).cpu()
    print(f"  [Pooled 4x9000 x 50] RankMe = {rankme(Z_flat):.2f} / 50 | sv[0]={sv_all[0]:.2f}, sv[9]={sv_all[9]:.2f}, sv[49]={sv_all[49]:.2f}")
    print(f"  [Pooled Per-Dim Std] max={stds_all.max():.4f}, median={stds_all.median():.4f}, min={stds_all.min():.4f} | "
          f"std_ratio={stds_all.max()/stds_all.min():.2f}x | MSE grad dominance={(stds_all.max()/stds_all.min())**2:.1f}x")

    # Per-aspect variance, RankMe, and PC correlation with MOS
    y_np = y_tr.numpy()
    for k, aname in enumerate(ASPECT_NAMES):
        Zk = Z_tr[:, k, :].to(DEVICE)
        sk = Zk.std(dim=0)
        Zc = Zk - Zk.mean(dim=0, keepdim=True)
        _, S, Vh = torch.linalg.svd(Zc, full_matrices=False)
        PCs = (Zc @ Vh.T).cpu().numpy()
        pc_corrs = np.array([abs(spearmanr(PCs[:, d], y_np).correlation) for d in range(DIM_Z)])
        best_d = int(np.argmax(pc_corrs))
        print(f"  [{aname:11s}] RankMe={rankme(Zk):.2f}/50 | std max/min={sk.max():.4f}/{sk.min():.4f} "
              f"({(sk.max()/sk.min())**2:.1f}x MSE) | |SRCC(PC,MOS)|: top10_mean={pc_corrs[:10].mean():.3f}, "
              f"bot40_mean={pc_corrs[10:].mean():.3f}, max={pc_corrs[best_d]:.3f} @ PC#{best_d}")

    # Cross-aspect centroid cosines & empirical spread phi_a on standardized space
    mu_y = Z_flat.mean(dim=0, keepdim=True)
    sig_y = Z_flat.std(dim=0, keepdim=True) + 1e-6
    Z_std = (Z_tr - mu_y.unsqueeze(0)) / sig_y.unsqueeze(0)
    Z_norm = F.normalize(Z_std, dim=-1)
    centroids = F.normalize(Z_std.mean(dim=0), dim=-1)  # [4, 50]
    c_mat = (centroids @ centroids.T).numpy()
    phis = []
    for k in range(4):
        dists = (Z_norm[:, k, :] - centroids[k : k + 1]).norm(dim=-1)
        phi_k = float(dists.sum().item() / (len(Z_norm) * np.log(len(Z_norm) + 10.0)))
        phis.append(phi_k)
    print(f"  [Standardized Aspect Centroids Cosine Matrix]:\n{np.round(c_mat, 4)}")
    print(f"  [Empirical Concentration phi_a]: {[round(x, 4) for x in phis]}")

    # Nearest centroid accuracy of teacher targets themselves
    sims = torch.einsum("nkd,bd->nkb", Z_norm, centroids)  # [N, 4, 4]
    pred_lbl = sims.argmax(dim=-1)
    true_lbl = torch.arange(4).unsqueeze(0).expand(len(Z_norm), 4)
    print(f"  [Teacher Nearest-Centroid Aspect Acc (Train-9000)]: {(pred_lbl == true_lbl).float().mean().item()*100:.2f}%")

    # Frozen AE head MOS SRCC across splits
    print("  [Frozen AE MOS Head Performance (SimKD Teacher Quality)]:")
    for sp_n, sp in splits.items():
        if sp_n == "Train-9000":
            continue
        Zsp = targets[sp_n].to(DEVICE)
        with torch.no_grad():
            per_asp = [compute_srcc_plcc(c0.preds[k](Zsp[:, k, :]).squeeze(-1).cpu().numpy(), sp["mos"].numpy())[0] for k in range(4)]
            probe_p = c0.mos_probe(Zsp.reshape(len(Zsp), -1)).squeeze(-1).cpu().numpy()
            sr_pr, pl_pr = compute_srcc_plcc(probe_p, sp["mos"].numpy())
        print(f"    {sp_n:22s}: probe SRCC={sr_pr:.4f} (PLCC={pl_pr:.4f}) | per-aspect={[round(x, 4) for x in per_asp]}")

    return c0, targets


class Layer10SubspaceGateQFormer(nn.Module):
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
        self._raw_h9 = None
        self._raw_h10 = None
        self.model.Qformer.bert.encoder.layer[9].register_forward_hook(self._hook_layer10)
        self.model.Qformer.bert.encoder.layer[10].register_forward_hook(self._hook_layer11)

    def _lift_z_to_32(self, z: torch.Tensor) -> torch.Tensor:
        B = z.size(0)
        u4 = torch.stack([self.up_ln[k](self.W_up[k](z[:, k, :])) for k in range(4)], dim=1)
        return u4.unsqueeze(2).expand(B, 4, 8, QFORMER_DIM).reshape(B, 32, QFORMER_DIM)

    def _hook_layer10(self, module, inp, out):
        seq = out[0]
        hq = seq[:, :32, :].float()
        self._raw_h9 = hq.detach()
        hp = seq[:, 32:, :]
        B = hq.size(0)
        hg = hq.view(B, 4, 8, QFORMER_DIM).mean(dim=2)
        z_hat = torch.stack([self.W_down[k](self.down_ln[k](hg[:, k, :])) for k in range(4)], dim=1)
        self._z_hat_l10 = z_hat
        u_hat = self._lift_z_to_32(z_hat)
        hq_gated = (0.50 * u_hat + 0.50 * hq).to(seq.dtype)
        return (torch.cat([hq_gated, hp], dim=1),) + out[1:]

    def _hook_layer11(self, module, inp, out):
        self._raw_h10 = out[0][:, :32, :].float().detach()

    @torch.no_grad()
    def forward_diag(self, img_fp16, ids, msk):
        B = img_fp16.size(0)
        att = torch.ones((B, img_fp16.size(1)), dtype=torch.long, device=DEVICE)
        q_in = self.model.query_tokens.expand(B, -1, -1)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            mm_out = self.model.Qformer.bert(
                ids, query_embeds=q_in, attention_mask=msk, encoder_hidden_states=img_fp16, encoder_attention_mask=att, return_dict=True
            )
        h12 = mm_out.last_hidden_state[:, :32, :].float()
        pred = self.regressor_mm(h12.mean(dim=1)).squeeze(-1)
        return pred, self._z_hat_l10.detach(), self._raw_h9, self._raw_h10, h12


@torch.no_grad()
def extract_pretrained_layers_for_splits(
    base_state: dict,
    splits_subset: Dict[str, dict],
    layers=(8, 9, 10, 11),
    bs: int = 64,
) -> Dict[str, Dict[int, torch.Tensor]]:
    m, _, _ = load_model_and_preprocess("blip2_feature_extractor", "pretrain", is_eval=True, device="cpu")
    del m.visual_encoder, m.ln_vision
    m.Qformer.load_state_dict(base_state["Qformer"])
    m.query_tokens.data.copy_(base_state["query_tokens"])
    m = m.to(DEVICE).eval()

    buf = {}
    hooks = []
    for li in layers:
        def make_hk(idx):
            return lambda mod, inp, out: buf.__setitem__(idx, out[0][:, :32, :].float().cpu())
        hooks.append(m.Qformer.bert.encoder.layer[li].register_forward_hook(make_hk(li)))

    all_out = {}
    for sp_n, sp in splits_subset.items():
        out_dict = {li: [] for li in layers}
        N = len(sp["mos"])
        for i in range(0, N, bs):
            img = sp["vit_fp16"][i : i + bs].to(DEVICE)
            ids = sp["input_ids"][i : i + bs].long().to(DEVICE)
            msk = sp["mm_mask"][i : i + bs].long().to(DEVICE)
            att = torch.ones((img.size(0), img.size(1)), dtype=torch.long, device=DEVICE)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                m.Qformer.bert(ids, query_embeds=m.query_tokens.expand(img.size(0), -1, -1), attention_mask=msk, encoder_hidden_states=img, encoder_attention_mask=att, return_dict=True)
            for li in layers:
                out_dict[li].append(buf[li])
        all_out[sp_n] = {li: torch.cat(out_dict[li], dim=0) for li in layers}

    for h in hooks:
        h.remove()
    del m
    gc.collect(); torch.cuda.empty_cache()
    return all_out


def audit_m3(base_state: dict, c0: ZeroCoTSAE50, splits: dict, targets: Dict[str, torch.Tensor], h_base_val: Dict[int, torch.Tensor]):
    print("\n" + "=" * 100)
    print("  DIAGNOSTIC 2: M3 (Layer10SubspaceGate_4x8_SAE50) COLLAPSE, RANK BLEED & ALIGNMENT AUDIT")
    print("=" * 100)
    m3 = Layer10SubspaceGateQFormer(base_state)
    m3.load_state_dict(torch.load(M3_CKPT, map_location="cpu", weights_only=False))
    m3 = m3.to(DEVICE).eval()

    # Standardization params from Train-9000 teacher targets
    Z_tr_flat = targets["Train-9000"].reshape(-1, DIM_Z)
    mu_y = Z_tr_flat.mean(dim=0, keepdim=True)
    sig_y = Z_tr_flat.std(dim=0, keepdim=True) + 1e-6
    Z_tr_std = (targets["Train-9000"] - mu_y.unsqueeze(0)) / sig_y.unsqueeze(0)
    centroids = F.normalize(Z_tr_std.mean(dim=0), dim=-1)  # [4, 50]

    for sp_n in ["ID-ZeroCoT-Val (1000)", "AGHI-QA (800)", "AGIQA-20K (800)", "Q-Eval (800)"]:
        sp = splits[sp_n]
        preds, zhats, h9s, h12s = [], [], [], []
        for i in range(0, len(sp["mos"]), 64):
            p, zh, h9, _, h12 = m3.forward_diag(
                sp["vit_fp16"][i : i + 64].to(DEVICE),
                sp["input_ids"][i : i + 64].long().to(DEVICE),
                sp["mm_mask"][i : i + 64].long().to(DEVICE),
            )
            preds.append(p.cpu()); zhats.append(zh.cpu()); h9s.append(h9.cpu()); h12s.append(h12.cpu())

        pred = torch.cat(preds)
        Z_hat = torch.cat(zhats)     # [N, 4, 50]
        H9 = torch.cat(h9s)          # [N, 32, 768]
        H12 = torch.cat(h12s)        # [N, 32, 768]
        Z_tgt = targets[sp_n]        # [N, 4, 50]

        sr_zs, pl_zs = compute_srcc_plcc(pred.numpy(), sp["mos"].numpy())

        # 768D RankMe (mean-pooled & token-flattened)
        rm_h9_mean = rankme(H9.mean(dim=1))
        rm_h9_tok = rankme(H9.reshape(-1, QFORMER_DIM))
        rm_h12_mean = rankme(H12.mean(dim=1))
        base_str = ""
        if sp_n == "ID-ZeroCoT-Val (1000)":
            base_str = f" | Pretrained BLIP2 H9 RankMe(mean/tok)={rankme(h_base_val[9].mean(1)):.1f}/{rankme(h_base_val[9].reshape(-1,768)):.1f}"

        # 50D RankMe (pooled across 4 aspects, raw and standardized)
        rm_zh_raw = rankme(Z_hat.reshape(-1, DIM_Z))
        rm_yt_raw = rankme(Z_tgt.reshape(-1, DIM_Z))
        Z_hat_std = (Z_hat - mu_y.unsqueeze(0)) / sig_y.unsqueeze(0)
        Z_tgt_std = (Z_tgt - mu_y.unsqueeze(0)) / sig_y.unsqueeze(0)
        rm_zh_std = rankme(Z_hat_std.reshape(-1, DIM_Z))
        rm_yt_std = rankme(Z_tgt_std.reshape(-1, DIM_Z))

        # CKA
        cka_raw = unbiased_linear_cka(Z_hat.reshape(-1, DIM_Z), Z_tgt.reshape(-1, DIM_Z))
        cka_std = unbiased_linear_cka(Z_hat_std.reshape(-1, DIM_Z), Z_tgt_std.reshape(-1, DIM_Z))

        # Modality gap on S^49 (standardized) + Nearest-Prototype Acc
        zh_n = F.normalize(Z_hat_std, dim=-1)
        yt_n = F.normalize(Z_tgt_std, dim=-1)
        gaps = [(zh_n[:, k, :].mean(0) - yt_n[:, k, :].mean(0)).norm().item() for k in range(4)]
        sims = torch.einsum("nkd,bd->nkb", zh_n, centroids)
        proto_acc = (sims.argmax(dim=-1) == torch.arange(4).unsqueeze(0)).float().mean().item() * 100.0

        # SimKD MOS SRCC from M3's z_hat through frozen c0 heads
        with torch.no_grad():
            Zh_g = Z_hat.float().to(DEVICE)
            simkd_asp = [compute_srcc_plcc(c0.preds[k](Zh_g[:, k, :]).squeeze(-1).cpu().numpy(), sp["mos"].numpy())[0] for k in range(4)]
            simkd_probe = compute_srcc_plcc(c0.mos_probe(Zh_g.reshape(len(Zh_g), -1)).squeeze(-1).cpu().numpy(), sp["mos"].numpy())[0]

        print(f"  [{sp_n:22s}] ZS_SRCC={sr_zs:.4f} (PLCC={pl_zs:.4f})")
        print(f"    768D RankMe: H9(mean/tok)={rm_h9_mean:.1f}/{rm_h9_tok:.1f}, H12(mean)={rm_h12_mean:.1f}{base_str}")
        print(f"    50D RankMe (raw): student={rm_zh_raw:.2f} vs teacher={rm_yt_raw:.2f} (ratio={rm_zh_raw/rm_yt_raw:.2f})")
        print(f"    50D RankMe (std): student={rm_zh_std:.2f} vs teacher={rm_yt_std:.2f} (ratio={rm_zh_std/rm_yt_std:.2f})")
        print(f"    Unbiased CKA (raw/std)={cka_raw:.4f}/{cka_std:.4f} | Proto-Acc={proto_acc:.2f}% | Gaps={[round(x,3) for x in gaps]}")
        print(f"    M3 z_hat -> Frozen AE Head SRCC: probe={simkd_probe:.4f} | aspects={[round(x,4) for x in simkd_asp]}")

    del m3; gc.collect(); torch.cuda.empty_cache()


def audit_m0_mha(base_state: dict, sp_val: dict, z_val_tgt: torch.Tensor):
    print("\n" + "=" * 100)
    print("  DIAGNOSTIC 3: M0 (best_layer10.pth SharedAttentionDescriptionHeads) QUERY COLLAPSE CHECK")
    print("=" * 100)
    if not os.path.exists(M0_CKPT):
        print(f"  Missing M0 checkpoint: {M0_CKPT}")
        return
    ck = torch.load(M0_CKPT, map_location="cpu", weights_only=False)
    m, _, _ = load_model_and_preprocess("blip2_feature_extractor", "pretrain", is_eval=True, device="cpu")
    del m.visual_encoder, m.ln_vision
    m.Qformer.load_state_dict(ck["qformer.Qformer"])
    m.query_tokens.data.copy_(ck["query_tokens"])
    m = m.to(DEVICE).eval()

    reg = nn.Sequential(nn.Linear(QFORMER_DIM, 256), nn.ReLU(), nn.Linear(256, 1)).to(DEVICE)
    reg_sd = {k.replace("net.", ""): v.float() for k, v in ck["regressor_mm"].items()}
    reg.load_state_dict(reg_sd)
    reg = reg.float().eval()

    # Load SharedAttentionDescriptionHeads dynamically matching checkpoint shapes
    dsd = ck["desc_heads"]
    out_dim = dsd["head_technical.weight"].shape[0]
    queries = dsd["queries"].float().to(DEVICE)
    mha = nn.MultiheadAttention(embed_dim=QFORMER_DIM, num_heads=8, batch_first=True).to(DEVICE)
    mha_sd = {k.replace("mha.", ""): v.float() for k, v in dsd.items() if k.startswith("mha.")}
    mha.load_state_dict(mha_sd)
    mha = mha.float().eval()

    heads = nn.ModuleList([
        nn.Linear(QFORMER_DIM, out_dim).float().to(DEVICE) for _ in range(4)
    ])
    for h, nm in zip(heads, ["technical", "aesthetics", "naturalness", "defects"]):
        h.weight.data.copy_(dsd[f"head_{nm}.weight"].float().to(DEVICE))
        h.bias.data.copy_(dsd[f"head_{nm}.bias"].float().to(DEVICE))
    heads.eval()

    h9_box = [None]
    hk = m.Qformer.bert.encoder.layer[9].register_forward_hook(lambda mod, i, o: h9_box.__setitem__(0, o[0][:, :32, :].float()))

    attn_all, h9_all, z_all, p_all = [], [], [], []
    with torch.no_grad():
        for i in range(0, len(sp_val["mos"]), 64):
            img = sp_val["vit_fp16"][i : i + 64].to(DEVICE)
            ids = sp_val["input_ids"][i : i + 64].long().to(DEVICE)
            msk = sp_val["mm_mask"][i : i + 64].long().to(DEVICE)
            att = torch.ones((img.size(0), img.size(1)), dtype=torch.long, device=DEVICE)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out = m.Qformer.bert(ids, query_embeds=m.query_tokens.expand(img.size(0), -1, -1), attention_mask=msk, encoder_hidden_states=img, encoder_attention_mask=att, return_dict=True)
            h12_m = out.last_hidden_state[:, :32, :].float().mean(dim=1)
            p_all.append(reg(h12_m).squeeze(-1).cpu())
            h9 = h9_box[0].float()
            h9_all.append(h9.cpu())
            q = queries.expand(h9.size(0), -1, -1).float()
            attn_out, attn_w = mha(query=q, key=h9, value=h9, need_weights=True, average_attn_weights=True)
            attn_all.append(attn_w.cpu())  # [B, 4, 32]
            z4 = torch.stack([heads[k](attn_out[:, k, :]) for k in range(4)], dim=1)
            z_all.append(z4.cpu())

    hk.remove()
    attn = torch.cat(attn_all, dim=0)  # [N, 4, 32]
    H9 = torch.cat(h9_all, dim=0)
    Z0 = torch.cat(z_all, dim=0)
    sr, pl = compute_srcc_plcc(torch.cat(p_all).numpy(), sp_val["mos"].numpy())

    attn_n = F.normalize(attn, dim=-1)
    cos_4x4 = torch.bmm(attn_n, attn_n.transpose(1, 2)).mean(dim=0).numpy()
    off_diag = cos_4x4[~np.eye(4, dtype=bool)]
    ent = -(attn * torch.log(attn + 1e-12)).sum(dim=-1).mean(dim=0).numpy()  # [4]
    top3 = torch.topk(attn, k=3, dim=-1).values.sum(dim=-1).mean(dim=0).numpy()

    print(f"  [M0 ID-ZeroCoT-Val (1000)] ZS SRCC={sr:.4f} (PLCC={pl:.4f}) | out_dim={out_dim}")
    print(f"  [M0 768D RankMe] H9(mean/tok)={rankme(H9.mean(1)):.1f}/{rankme(H9.reshape(-1,768)):.1f}")
    print(f"  [M0 {out_dim}D RankMe] student Z0={rankme(Z0.reshape(-1, out_dim)):.2f}")
    print(f"  [M0 4x4 Query Attention Cosine Matrix] (off-diag mean={off_diag.mean():.4f}, max={off_diag.max():.4f}):\n{np.round(cos_4x4, 4)}")
    print(f"  [M0 Attention Entropy per Query] (max=ln(32)=3.466): {np.round(ent, 4)}")
    print(f"  [M0 Top-3 Token Mass per Query]: {np.round(top3, 4)}")
    del m, reg, mha, heads; gc.collect(); torch.cuda.empty_cache()


def audit_layer_indexing(
    h_base_all: Dict[str, Dict[int, torch.Tensor]],
    splits: dict,
    targets: Dict[str, torch.Tensor],
):
    print("\n" + "=" * 100)
    print("  DIAGNOSTIC 4: BLIP-2 LAYER INDEX PROBE (FROZEN PRETRAINED WEIGHTS: index 8, 9, 10, 11)")
    print("  Reminder: In 0-indexed BLIP-2, even indices (8, 10) have Visual Cross-Attn; odd (9, 11) are Self-Attn ONLY")
    print("=" * 100)
    h_tr = h_base_all["Train-9000"]
    y_tr = splits["Train-9000"]["mos"].to(DEVICE)
    z_tr_flat = targets["Train-9000"].reshape(len(targets["Train-9000"]), -1).to(DEVICE)

    # Fit closed-form Ridge regression (alpha = 20.0) per layer on Train-9000
    ridge_models = {}
    for li in sorted(h_tr.keys()):
        Xtr = h_tr[li].mean(dim=1).to(DEVICE)  # [9000, 768]
        xm = Xtr.mean(dim=0, keepdim=True)
        Xc_tr = Xtr - xm
        A = Xc_tr.T @ Xc_tr + 20.0 * torch.eye(QFORMER_DIM, device=DEVICE)

        ym = y_tr.mean()
        w_mos = torch.linalg.solve(A, Xc_tr.T @ (y_tr - ym))

        zm = z_tr_flat.mean(dim=0, keepdim=True)
        W_z = torch.linalg.solve(A, Xc_tr.T @ (z_tr_flat - zm))
        ridge_models[li] = (xm, ym, w_mos, zm, W_z)

    # Evaluate ID-Val across all 4 layers (8, 9, 10, 11)
    print("  --- ID-ZeroCoT-Val (1000): All 4 Layers (8, 9, 10, 11) ---")
    eval_specs = [
        ("ID-ZeroCoT-Val (1000)", sorted(h_tr.keys())),
        ("AGHI-QA (800)", [9, 10]),
        ("AGIQA-20K (800)", [9, 10]),
        ("Q-Eval (800)", [9, 10]),
    ]
    for sp_n, layer_list in eval_specs:
        if sp_n != "ID-ZeroCoT-Val (1000)":
            print(f"  --- {sp_n}: Layer[9] (SELF-ATTN ONLY) vs Layer[10] (CROSS-ATTN) ---")
        sp_ev = splits[sp_n]
        y_ev = sp_ev["mos"].numpy()
        z_ev_flat = targets[sp_n].reshape(len(targets[sp_n]), -1)
        h_ev = h_base_all[sp_n]
        for li in layer_list:
            xm, ym, w_mos, zm, W_z = ridge_models[li]
            Xev = h_ev[li].mean(dim=1).to(DEVICE)
            Xc_ev = Xev - xm
            pred_mos = (Xc_ev @ w_mos + ym).cpu().numpy()
            sr_mos, pl_mos = compute_srcc_plcc(pred_mos, y_ev)
            pred_z = (Xc_ev @ W_z + zm).cpu()
            cka_z = unbiased_linear_cka(pred_z.reshape(-1, DIM_Z), z_ev_flat.reshape(-1, DIM_Z))
            tag = "CROSS-ATTN" if li % 2 == 0 else "SELF-ATTN ONLY"
            print(f"    [Layer idx={li:2d} ({tag:14s})] RankMe(mean/tok)={rankme(h_ev[li].mean(1)):.1f}/{rankme(h_ev[li].reshape(-1,768)):.1f} | "
                  f"Ridge->MOS SRCC={sr_mos:.4f} (PLCC={pl_mos:.4f}) | Ridge->SAE50 CKA={cka_z:.4f}")


def main():
    t0 = time.time()
    set_seed(SEED)
    tmp, _, _ = load_model_and_preprocess("blip2_feature_extractor", "pretrain", is_eval=False, device="cpu")
    del tmp.visual_encoder, tmp.ln_vision
    base_state = {
        "Qformer": {k: v.detach().cpu().clone() for k, v in tmp.Qformer.state_dict().items()},
        "query_tokens": tmp.query_tokens.detach().cpu().clone(),
    }
    bert_tok = tmp.tokenizer
    del tmp; gc.collect()

    splits = load_all_splits(bert_tok)
    c0, targets = train_and_audit_sae50(splits)

    h_base_all = extract_pretrained_layers_for_splits(
        base_state,
        {k: splits[k] for k in ["Train-9000", "ID-ZeroCoT-Val (1000)", "AGHI-QA (800)", "AGIQA-20K (800)", "Q-Eval (800)"]},
        layers=(8, 9, 10, 11),
    )

    audit_m3(base_state, c0, splits, targets, h_base_all["ID-ZeroCoT-Val (1000)"])
    audit_m0_mha(base_state, splits["ID-ZeroCoT-Val (1000)"], targets["ID-ZeroCoT-Val (1000)"])
    audit_layer_indexing(h_base_all, splits, targets)

    print(f"\nPhase 0 Diagnostic Audit finished in {time.time()-t0:.1f}s.")


if __name__ == "__main__":
    main()
