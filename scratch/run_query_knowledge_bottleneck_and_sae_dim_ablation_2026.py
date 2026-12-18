#!/home/ovais/miniconda/envs/qwen_vl/bin/python
"""
Principled Query-Coupled Aspect Bottlenecks & SAE Middle-Dimension Ablation (2026)
==================================================================================
Addresses the suboptimality of query-blind `SAE-50` (`1024 -> 50 -> 1024 + 50 -> 1 MOS`) by:

  Part A (`partA_sae_dimension_sweep.csv`):
    Controlled `SupervisedLinearAE` middle-dimension sweep across 9 bottleneck dimensions:
      `d in {8, 16, 32, 50, 64, 128, 256, 512, 1024}` (+ original `SAE-50` reference).
    Evaluates standalone `d -> 1` OOD MOS SRCC, cone isotropy (mean pairwise cosine),
    `EvalMI-Val`-calibrated Full-3,000 Gallery Softmax Retrieval + `CleanMetaNet` (`Stage 1`),
    and `Query_Only` Episodic TTA (`Pure Desc-d` & `Split-Hybrid`, `Stage 2`).

  Part B (`partB_query_aware_methods_comparison.csv`):
    Replaces query-blind text self-reconstruction with 5 principled Query-Aware Bottlenecks
    trained strictly on `EvalMI-Train` (`12,800+` text-MOS samples + `~4,300` paired Q-Former
    visual-query samples; zero test/OOD data touched):
      1. `M1_SAE_Plus` (`Centered-Whitened Nonlinear Rank-SAE`):
           Pre-centers & L2-normalizes 1024D EVA-CLIP inputs (breaking the 0.95 bias cone),
           2-layer Residual MLP + `BatchNorm1d(d, affine=False)` spherical whitening +
           Reconstruction + MOS MSE + Pairwise Ranking + VICReg covariance decorrelation.
      2. `M2_Q_IB` (`Query-Predictive Cross-Modal Information Bottleneck / Deep CCA-VICReg`):
           Drops noisy text self-reconstruction completely; co-trains `g_k(x_1024) -> R^d` with
           visual query readout `f_k(H_QF^(10)) -> R^d` via Symmetric InfoNCE + Cosine Alignment +
           VICReg Variance-Covariance Whitening + MOS MSE & Pairwise Ranking.
      3. `M3_Q_Slot` (`Conditionally Disentangled 4x8 Query-Slot Subspace Bottleneck`):
           Jointly trains all 4 aspect encoders with Basis-Invariant Conditional Cross-Covariance
           Disentanglement `||(Z_k^{perp y})^T (Z_{k'}^{perp y})||_F^2` (forcing non-MOS artifact
           subspaces to be independent across Tech/Aes/Nat/Def) + Dedicated 8-Query Bank Routing
           over Q-Former's 32 visual queries (`[0:8], [8:16], [16:24], [24:32]`).
      4. `M4_Q_Res` (`Blindspot / Residual-Guided Query Bottleneck`):
           Augments `Q-IB` with explicit supervision on Q-Former's zero-shot signed error residual
           `r_i = y_i - y_QF^(0)` (error-magnitude weighted MSE + Pairwise Rank), dedicating axes
           specifically to visual blindspots missed by zero-shot Q-Former.
      5. `M5_Q_Hybrid` (`Unified Query-IB + Conditional Slot Disentanglement + Blindspot Residual`):
           Combines `Q-IB` + `Q-Slot` conditional disentanglement + `Q-Res` blindspot supervision,
           and sweeps middle dimensions `d in {16, 32, 50, 64, 128, 256}` on the winning paradigm!

  Part C (`partC_end_to_end_joint_qformer_verification.csv`):
    End-to-End Joint `Stage 0 + Stage 1 + Stage 2` verification (`LP-FT` warm-head + 12-epoch
    joint `L10OnlyMeanPoolQFormer` training on cached `EvalMI-Train` ViT features) comparing:
      - `Joint SAE-50 (Controlled)`
      - `Joint Best-SAE-d*`
      - `Joint Best-Query-Aware-d*`
    across `EvalMI-Val (400)`, `AGHI-QA (800)`, `AGIQA-20K (1320)`, `Q-Eval (1000)`, AND `HPDv2 (7,725 pairs)`.
"""

import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import sys
import gc
import time
import copy
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from lavis.models import load_model_and_preprocess

sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/scratch")

from train_qformer_best_of_all_v2 import (
    PairwiseRankingLoss,
    compute_srcc_plcc,
    EMBEDDINGS_PT,
    CROSS_EMBEDDINGS_PT,
    CKPT_PATH,
    OUT_DIR,
)
from train_qformer_mar_unified import (
    IQARegressor,
    TextRegressor,
    SharedAttentionDescriptionHeads,
    QFORMER_DIM,
)
from train_eval_4aspect_metagate import compute_weighted_aux_cosine_loss
from train_eval_metanet_full3k_ae50_softmax import (
    GALLERY_CACHE_PT,
    EVALMI_METAGATE_BUNDLE_PT,
    HPD_FEATURES_CACHE_PT,
    set_seed,
)
from eval_hpd_benchmark import HPD_CSV
from eval_balanced_800_all_datasets import QEVAL_FULL_CACHE_PT, EVALMI_VAL800_CACHE_PT
from run_pipeline_a_sequential_l10only_meanpool import pretokenize_split_batches
from run_full_test_5seed_prompt_coherent_tta import (
    LightweightL10OnlyMeanPoolQFormer,
    prepare_ordered_cache_arrays,
    build_prompt_coherent_batches,
    extract_stage1_features_pureret_full,
    eval_hpd_metrics_safe,
)
from run_5seed_loo_and_single_loss_ablations import (
    extract_train_val_stage1_features,
    train_stage1_ablation_metanet,
)
from run_fast_funnel_ablations_2026 import (
    FUNNEL_OUT_DIR,
    ALPHA_COS,
    BETA_UNIV,
    LOSS_SCALE_FP16,
    append_rows_csv,
    ensure_quality_desc_col,
    stage_batches_on_gpu,
    run_fast_stage2_tta,
)
from run_imagewise_online_tta_2026 import build_qeval_1000_split

QB_OUT_DIR = os.path.join(FUNNEL_OUT_DIR, "query_bottleneck_and_sae_dim")
os.makedirs(QB_OUT_DIR, exist_ok=True)
LOG_PATH = os.path.join(QB_OUT_DIR, "query_bottleneck_and_sae_dim_2026.log")

PA_CSV = os.path.join(QB_OUT_DIR, "partA_sae_dimension_sweep.csv")
PB_CSV = os.path.join(QB_OUT_DIR, "partB_query_aware_methods_comparison.csv")
PC_CSV = os.path.join(QB_OUT_DIR, "partC_end_to_end_joint_qformer_verification.csv")

RAW1024_EVALMI_PT = "/home/ovais/xaigd_work/evalmi_10_samples/evalmi_20k_4desc_evaclip_embeddings.pt"
RAW1024_CROSS_PT = "/home/ovais/QFormer_IQA_TTA/checkpoints/cross_dataset_4desc/cross_datasets_4desc_evaclip1024.pt"
TRAIN10K_VIT_CACHE_PT = "/home/ovais/QFormer_IQA_TTA/scratch/evalmi_train_10k_seed42_vit_cache.pt"
EVALMI_TRAIN_CSV = "/home/ovais/QFormer_IQA_TTA/Evalmi_new/evalmi_train_full_gen_responses_PT1_clean.csv"
EVALMI_VAL_CSV = "/home/ovais/QFormer_IQA_TTA/Evalmi_new/evalmi_val_full_gen_responses_PT1.csv"
EVALMI_TEST_CSV = "/home/ovais/QFormer_IQA_TTA/Evalmi_new/evalmi_test_full_gen_responses_PT1.csv"


class TeeLogger:
    def __init__(self, fp):
        self.terminal = sys.stdout
        self.log = open(fp, "w", buffering=1)

    def write(self, msg):
        self.terminal.write(msg)
        self.log.write(msg)

    def flush(self):
        self.terminal.flush()
        self.log.flush()

    def isatty(self):
        return False

    def __getattr__(self, name):
        return getattr(self.terminal, name)


sys.stdout = TeeLogger(LOG_PATH)


# =============================================================================
# 1. LOSS PRIMITIVES & BOTTLENECK ARCHITECTURES
# =============================================================================
def fast_pairwise_rank_loss(pred, gt, margin=0.05):
    """Vectorized O(B^2) pairwise ranking hinge loss."""
    diff_gt = gt.unsqueeze(1) - gt.unsqueeze(0)
    mask = diff_gt > 0.02
    if not mask.any():
        return pred.sum() * 0.0
    diff_pred = pred.unsqueeze(1) - pred.unsqueeze(0)
    return F.relu(margin - diff_pred)[mask].mean()


def soft_dir_orth_and_shrink_loss(z):
    """
    Relevance-Weighted Spectral Regularizer (NO noise-variance inflation!):
      1. Decorrelates column-normalized directions (`off_diag(corr(z)) -> 0`) so axes stay non-redundant,
         WITHOUT forcing ungroundable text-syntax axes up to unit variance `1.0`!
      2. Applies mild nuclear/L2 spectral shrinkage `0.05 * E[z^2]` so ungroundable, non-MOS axes naturally
         shrink toward `0` instead of polluting gallery/TTA cosine similarity!
    """
    B, d = z.shape
    if B < 4:
        return z.sum() * 0.0
    zc = z - z.mean(dim=0, keepdim=True)
    zn_col = zc / torch.sqrt(zc.var(dim=0, unbiased=False, keepdim=True) + 1e-4)
    corr = (zn_col.T @ zn_col) / float(B - 1)
    off_diag = corr - torch.diag(torch.diag(corr))
    orth_loss = (off_diag.pow(2).sum()) / float(d)
    shrink_loss = z.pow(2).mean()
    return orth_loss + 0.25 * shrink_loss


def sym_infonce_loss(z_norm, v_norm, temp=0.07):
    """Symmetric cross-modal InfoNCE aligning text bottleneck `z` with visual query readout `v`."""
    B = z_norm.size(0)
    logits = torch.matmul(z_norm, v_norm.T) / temp
    labels = torch.arange(B, device=z_norm.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))


def conditional_cross_aspect_orth_loss(z_4d, y):
    """
    Basis-Invariant Conditional Cross-Aspect Independence Given MOS (`Z_k^{perp y} perp Z_{k'}^{perp y}`):
      1. Projects out centered MOS `y` from each aspect batch matrix `Z_k [B, d]` so all 4 aspects remain
         100% free to correlate with true quality `y`.
      2. Minimizes squared Frobenius norm of normalized cross-covariance across all 6 aspect pairs `(k, k')`
         so the `(d - 1)` semantic distortion subspaces are non-redundant across Tech/Aes/Nat/Def!
    """
    B, _, d = z_4d.shape
    if B < 8:
        return z_4d.sum() * 0.0
    yc = (y - y.mean()).unsqueeze(1)  # [B, 1]
    ynorm2 = (yc.pow(2).sum() + 1e-6)

    z_perp_list = []
    for k in range(4):
        zk = z_4d[:, k, :]
        zk_c = zk - zk.mean(dim=0, keepdim=True)
        # Orthogonalize against y_c in sample space R^B
        proj_y = yc @ ((yc.T @ zk_c) / ynorm2)
        zk_p = zk_c - proj_y
        zk_p = zk_p / (zk_p.std(dim=0, keepdim=True) + 1e-4)
        z_perp_list.append(zk_p)

    pen = 0.0
    for k1 in range(4):
        for k2 in range(k1 + 1, 4):
            cc = (z_perp_list[k1].T @ z_perp_list[k2]) / float(B - 1)  # [d, d]
            pen = pen + (cc.pow(2).sum() / float(d))
    return pen / 6.0


class SlotPartitionedDescriptionHeads(nn.Module):
    """
    Dedicated 4x8 Query-Slot Visual Readout:
      Aspect `k` primarily reads from its dedicated 8-query slice `[8*k : 8*(k+1)]` of Q-Former's 32 tokens,
      plus a small `0.15` global residual attention path across all 32 tokens.
    """

    def __init__(self, in_dim=768, out_dim=50):
        super().__init__()
        self.aspect_queries = nn.Parameter(torch.randn(4, 1, in_dim) * 0.02)
        self.slot_mhas = nn.ModuleList([
            nn.MultiheadAttention(embed_dim=in_dim, num_heads=8, batch_first=True) for _ in range(4)
        ])
        self.global_mha = nn.MultiheadAttention(embed_dim=in_dim, num_heads=8, batch_first=True)
        self.heads = nn.ModuleList([nn.Linear(in_dim, out_dim) for _ in range(4)])

    def forward(self, x):
        # x: [B, 32, 768]
        B = x.size(0)
        outs = []
        q_all = self.aspect_queries.squeeze(1).unsqueeze(0).expand(B, -1, -1)  # [B, 4, 768]
        g_ctx, _ = self.global_mha(q_all, x, x)
        for k in range(4):
            x_slot = x[:, 8 * k : 8 * (k + 1), :]  # Dedicated 8-query bank!
            qk = self.aspect_queries[k].unsqueeze(0).expand(B, -1, -1)  # [B, 1, 768]
            s_ctx, _ = self.slot_mhas[k](qk, x_slot, x_slot)
            h_k = 0.85 * s_ctx.squeeze(1) + 0.15 * g_ctx[:, k, :]
            outs.append(self.heads[k](h_k))
        return torch.stack(outs, dim=1)  # [B, 4, out_dim]


class MultiAspectBottleneckEncoder(nn.Module):
    """
    Unified `1024 -> d` 4-aspect text bottleneck supporting both:
      - `linear_sae`: exact `Linear(1024, d)` per aspect on unit-normalized 1024D EVA-CLIP (Part A `SAE` family)
      - `spectral_centered`: pre-centered unit-normalized input `xc = norm(x) - mu_train` ->
        `Linear(1024, d, bias=False) + 0.15 * DropoutMLP(1024->256->d)` with relevance-weighted singular spectrum
        (Part B `SAE+`, `Q-IB`, `Q-Slot`, `Q-Res`, `Q-Hybrid`).
    """

    def __init__(self, d, mode="spectral_centered", x_means=None):
        super().__init__()
        self.d = d
        self.mode = mode
        if x_means is not None:
            self.register_buffer("x_means", x_means.clone().float())  # [4, 1024]
        else:
            self.register_buffer("x_means", torch.zeros(4, 1024))

        if mode == "linear_sae":
            self.encs = nn.ModuleList([nn.Linear(1024, d) for _ in range(4)])
            self.decs = nn.ModuleList([nn.Linear(d, 1024) for _ in range(4)])
            self.mos_heads = nn.ModuleList([nn.Linear(d, 1) for _ in range(4)])
        else:
            self.lin_skip = nn.ModuleList([nn.Linear(1024, d, bias=False) for _ in range(4)])
            self.mlp = nn.ModuleList([
                nn.Sequential(
                    nn.Dropout(0.20),
                    nn.Linear(1024, 256),
                    nn.LayerNorm(256),
                    nn.GELU(),
                    nn.Dropout(0.15),
                    nn.Linear(256, d, bias=False),
                )
                for _ in range(4)
            ])
            for m in self.mlp:
                nn.init.zeros_(m[-1].weight)
            self.decs = nn.ModuleList([nn.Linear(d, 1024, bias=False) for _ in range(4)])
            self.mos_heads = nn.ModuleList([nn.Linear(d, 1) for _ in range(4)])
            self.res_heads = nn.ModuleList([nn.Linear(d, 1) for _ in range(4)])

    def preprocess_k(self, x_k, k):
        xu = F.normalize(x_k, dim=-1)
        if self.mode == "linear_sae":
            return xu
        return xu - self.x_means[k].unsqueeze(0)

    def encode_aspect(self, x_k, k):
        xp = self.preprocess_k(x_k, k)
        if self.mode == "linear_sae":
            return self.encs[k](xp)
        return self.lin_skip[k](xp) + 0.15 * self.mlp[k](xp)

    def encode_all4(self, x_4):
        # x_4: [B, 4, 1024] -> [B, 4, d]
        return torch.stack([self.encode_aspect(x_4[:, k, :], k) for k in range(4)], dim=1)


def init_bottleneck_svd(enc_model, X_tr_4, device):
    """Initializes encoder weights with exact top-d SVD directions on `EvalMI-Train` for fast, deterministic convergence."""
    d = enc_model.d
    with torch.no_grad():
        for k in range(4):
            Xk = F.normalize(X_tr_4[:, k, :].to(device), dim=-1)
            if enc_model.mode == "linear_sae":
                xm = Xk.mean(dim=0)
                Xc = Xk - xm.unsqueeze(0)
                _, _, Vh = torch.linalg.svd(Xc, full_matrices=False)
                Vd = Vh[:d, :]
                enc_model.encs[k].weight.copy_(Vd)
                enc_model.encs[k].bias.copy_(-Vd @ xm)
                enc_model.decs[k].weight.copy_(Vd.T)
                enc_model.decs[k].bias.copy_(xm)
            else:
                Xp = Xk - enc_model.x_means[k].unsqueeze(0)
                _, _, Vh = torch.linalg.svd(Xp, full_matrices=False)
                Vd = Vh[:d, :]
                enc_model.lin_skip[k].weight.copy_(Vd)
                enc_model.decs[k].weight.copy_(Vd.T)


def train_sae_dim_variant(d, X_tr_4, y_tr, device, epochs=55, lr=2e-3, seed=42):
    """Exact `SupervisedLinearAE` (`1024 -> d -> 1024 + d -> 1 MOS`) for Part A dimension ablation."""
    set_seed(seed)
    enc = MultiAspectBottleneckEncoder(d=d, mode="linear_sae").to(device)
    init_bottleneck_svd(enc, X_tr_4, device)

    opt = torch.optim.AdamW(enc.parameters(), lr=lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)

    N = X_tr_4.size(0)
    Xg = X_tr_4.to(device)
    yg = y_tr.to(device)
    gen = torch.Generator(device=device).manual_seed(seed)

    enc.train()
    for _ in range(epochs):
        perm = torch.randperm(N, generator=gen, device=device)
        for i0 in range(0, N, 256):
            idx = perm[i0 : i0 + 256]
            bx, by = Xg[idx], yg[idx]
            opt.zero_grad(set_to_none=True)
            loss = 0.0
            for k in range(4):
                xk = bx[:, k, :]
                zk = enc.encode_aspect(xk, k)
                xh = enc.decs[k](zk)
                mh = enc.mos_heads[k](zk).squeeze(-1)
                l_rec = F.mse_loss(xh, xk) + 0.1 * (1.0 - F.cosine_similarity(xh, xk, dim=-1)).mean()
                l_mos = F.mse_loss(mh, by)
                loss = loss + l_rec + 2.0 * l_mos
            loss.backward()
            opt.step()
        sch.step()

    enc.eval()
    return enc


def train_query_aware_bottleneck(
    method_tag,
    d,
    X_txt_4,
    y_txt,
    paired_dict,
    device,
    epochs=50,
    lr=1.5e-3,
    seed=42,
):
    """
    Trains the 5 Part-B Relevance-Weighted Query-Aware Bottleneck architectures strictly on `EvalMI-Train`:
      - `sae_plus`: Centered Spectral Rank-SAE (centered reconstruction + Rank-MOS + Spectral Shrinkage)
      - `q_ib`:     Cross-Modal Query InfoNCE + Cosine + Spectral Shrinkage + Rank-MOS (NO text reconstruction!)
      - `q_slot`:   `q_ib` + Conditional Cross-Aspect Independence + 4x8 Slot-Partitioned Query Readout
      - `q_res`:    `q_ib` + Zero-Shot Blindspot Residual Supervision (`r_i = y_i - y_QF^(0)`)
      - `q_hybrid`: Unified `q_ib` + Conditional Cross-Aspect Disentanglement + Blindspot Residual Supervision
    Returns `(enc_model, co_trained_vis_head)`.
    """
    set_seed(seed)
    x_means = F.normalize(X_txt_4, dim=-1).mean(dim=0).to(device)
    enc = MultiAspectBottleneckEncoder(d=d, mode="spectral_centered", x_means=x_means).to(device)
    init_bottleneck_svd(enc, X_txt_4, device)

    use_slot_head = (method_tag == "q_slot")
    vis_head = (
        SlotPartitionedDescriptionHeads(QFORMER_DIM, d).to(device)
        if use_slot_head
        else SharedAttentionDescriptionHeads(QFORMER_DIM, d).to(device)
    )

    params = list(enc.parameters()) + (list(vis_head.parameters()) if method_tag != "sae_plus" else [])
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=2e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)

    X_all = X_txt_4.to(device)
    y_all = y_txt.to(device)
    N_all = X_all.size(0)

    Xp = paired_dict["X_1024"].to(device)
    yp = paired_dict["gt"].to(device)
    Hp10 = paired_dict["H_l10_fp16"].to(device)
    res_p = paired_dict["zs_residual"].to(device)  # y_gt - y_zs_qformer
    res_w = (1.0 + 2.5 * res_p.abs() / (res_p.abs().mean() + 1e-6)).detach()
    N_p = Xp.size(0)

    gen = torch.Generator(device=device).manual_seed(seed)
    steps_per_ep = max(1, N_all // 384)

    enc.train()
    vis_head.train()
    for _ in range(epochs):
        perm_all = torch.randperm(N_all, generator=gen, device=device)
        perm_p = torch.randperm(N_p, generator=gen, device=device)
        for st in range(steps_per_ep):
            ia = perm_all[(st * 384) % N_all : ((st * 384) % N_all) + 384]
            ip = perm_p[(st * 192) % N_p : ((st * 192) % N_p) + 192]
            if ia.numel() < 32 or ip.numel() < 32:
                continue

            opt.zero_grad(set_to_none=True)

            # 1. Full EvalMI-Train Text-MOS Batch (`12,832` samples): Relevance-Weighted MOS + Rank + Spectral Shrinkage
            bx_a, by_a = X_all[ia], y_all[ia]
            z_a = enc.encode_all4(bx_a)  # [Ba, 4, d]

            loss_mos_a = 0.0
            loss_reg_a = 0.0
            loss_rec_a = 0.0
            for k in range(4):
                zk = z_a[:, k, :]
                mh = enc.mos_heads[k](zk).squeeze(-1)
                loss_mos_a = loss_mos_a + F.mse_loss(mh, by_a) + 0.50 * fast_pairwise_rank_loss(mh, by_a)
                loss_reg_a = loss_reg_a + soft_dir_orth_and_shrink_loss(zk)
                if method_tag == "sae_plus":
                    xkp = enc.preprocess_k(bx_a[:, k, :], k)
                    xh = enc.decs[k](zk)
                    loss_rec_a = loss_rec_a + F.mse_loss(xh, xkp) + 0.15 * (1.0 - F.cosine_similarity(xh, xkp, dim=-1)).mean()

            loss_total = 2.0 * (loss_mos_a / 4.0) + 0.12 * (loss_reg_a / 4.0)
            if method_tag == "sae_plus":
                loss_total = loss_total + 1.0 * (loss_rec_a / 4.0)

            if method_tag in ("q_slot", "q_hybrid"):
                loss_total = loss_total + 0.25 * conditional_cross_aspect_orth_loss(z_a, by_a)

            # 2. Paired Visual-Query Batch (`4,508` EvalMI-Train samples): Cross-Modal Query Coupling & Blindspot Residual
            if method_tag != "sae_plus":
                bx_p, by_p, bh_p, br_p, bw_p = Xp[ip], yp[ip], Hp10[ip].float(), res_p[ip], res_w[ip]
                z_p = enc.encode_all4(bx_p)
                v_p = vis_head(bh_p)
                z_pn = F.normalize(z_p, dim=-1)
                v_pn = F.normalize(v_p, dim=-1)

                loss_q_align = 0.0
                loss_res = 0.0
                for k in range(4):
                    loss_q_align = loss_q_align + (
                        (1.0 - (z_pn[:, k, :] * v_pn[:, k, :]).sum(dim=-1)).mean()
                        + 0.25 * sym_infonce_loss(z_pn[:, k, :], v_pn[:, k, :], temp=0.08)
                    )
                    if method_tag in ("q_res", "q_hybrid"):
                        rh = enc.res_heads[k](z_p[:, k, :]).squeeze(-1)
                        loss_res = loss_res + (
                            (bw_p * (rh - br_p).pow(2)).mean() + 0.35 * fast_pairwise_rank_loss(rh, br_p, margin=0.03)
                        )

                loss_total = loss_total + 1.0 * (loss_q_align / 4.0)
                if method_tag in ("q_res", "q_hybrid"):
                    loss_total = loss_total + 1.10 * (loss_res / 4.0)

            loss_total.backward()
            opt.step()
        sch.step()

    enc.eval()
    vis_head.eval()
    return enc, vis_head


# =============================================================================
# 2. DATA PREPARATION & STAGE-1 / STAGE-2 EVALUATION HARNESS
# =============================================================================
def build_clean_evalmi_1024_splits(qf_main, emb1024_evalmi, train_800, val_400, val_800, device):
    """
    Constructs TWO strictly leak-free `EvalMI-Train` sets:
      1. `D_txt` (`~12,800+` pure EvalMI-Train samples with `[4, 1024]` EVA-CLIP embeddings & `gt_score`)
      2. `D_paired` (`~4,400+` pure EvalMI-Train samples that ALSO have cached ViT features -> Layer-10 `[32,768]`
         tokens + zero-shot `pred_zs` + signed blindspot residual `y_gt - y_zs_cal`).
    Explicitly excludes every image in `EvalMI-Val` and `EvalMI-Test`!
    """
    df_tr = pd.read_csv(EVALMI_TRAIN_CSV)
    df_va = pd.read_csv(EVALMI_VAL_CSV)
    df_te = pd.read_csv(EVALMI_TEST_CSV)
    for d_ in (df_tr, df_va, df_te):
        d_.columns = d_.columns.str.strip()

    forbidden = (
        set(df_va["image_name"].astype(str).str.strip())
        | set(df_te["image_name"].astype(str).str.strip())
        | set(val_400["df"]["image_name"].astype(str).str.strip())
        | set(val_800["df"]["image_name"].astype(str).str.strip())
    )

    tr_gt_map = {}
    tr_prompt_map = {}
    for _, r in df_tr.iterrows():
        nm = str(r["image_name"]).strip()
        if nm not in forbidden and pd.notna(r["gt_score"]):
            tr_gt_map[nm] = float(r["gt_score"])
            tr_prompt_map[nm] = "" if pd.isna(r["prompt"]) else str(r["prompt"])

    txt_names, txt_x, txt_y = [], [], []
    for nm, gt_v in tr_gt_map.items():
        if nm in emb1024_evalmi:
            t = emb1024_evalmi[nm].float()
            if t.shape == (4, 1024) and torch.isfinite(t).all():
                txt_names.append(nm)
                txt_x.append(t)
                txt_y.append(gt_v)

    X_txt_4 = torch.stack(txt_x, dim=0).contiguous()
    y_txt = torch.tensor(txt_y, dtype=torch.float32)

    # Combine cached ViT image embeddings from `evalmi_train_10k_seed42_vit_cache.pt` + `train_800`
    c10k = torch.load(TRAIN10K_VIT_CACHE_PT, map_location="cpu", weights_only=False)
    vit_map = {}
    for i, nm in enumerate(c10k["image_names"]):
        s = str(nm).strip()
        if s in tr_gt_map and s in emb1024_evalmi:
            vit_map[s] = c10k["img_embs_fp16"][i]
    del c10k

    prepare_ordered_cache_arrays(train_800)
    t8_names = train_800["df"]["image_name"].astype(str).str.strip().tolist()
    for i, s in enumerate(t8_names):
        if s not in forbidden and s in emb1024_evalmi and s not in vit_map:
            vit_map[s] = train_800["_img_emb_ordered"][i].half()
            tr_gt_map[s] = float(train_800["gt"][i].item())
            tr_prompt_map[s] = str(train_800["_prompts_ordered"][i])

    p_names = sorted(vit_map.keys())
    Np = len(p_names)
    H_l10_fp16 = torch.empty((Np, 32, 768), dtype=torch.float16)
    zs_preds = torch.empty(Np, dtype=torch.float32)
    X_p = torch.stack([emb1024_evalmi[s].float() for s in p_names], dim=0)
    y_p = torch.tensor([tr_gt_map[s] for s in p_names], dtype=torch.float32)

    qf_main.eval()
    q0 = qf_main.model.query_tokens.detach()
    with torch.no_grad():
        for s0 in range(0, Np, 128):
            s1 = min(s0 + 128, Np)
            B = s1 - s0
            ib = torch.stack([vit_map[p_names[j]] for j in range(s0, s1)], dim=0).to(device)
            prs = [tr_prompt_map[p_names[j]] for j in range(s0, s1)]
            tok = qf_main.model.tokenizer(prs, return_tensors="pt", padding=True, truncation=True, max_length=128).to(device)
            mm_mask = torch.cat([torch.ones((B, 32), dtype=torch.long, device=device), tok.attention_mask], dim=1)
            ia = torch.ones(ib.size()[:-1], dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=True):
                mo = qf_main.model.Qformer.bert(
                    tok.input_ids, query_embeds=q0.expand(B, -1, -1), attention_mask=mm_mask,
                    encoder_hidden_states=ib, encoder_attention_mask=ia, return_dict=True,
                )
            H_l10_fp16[s0:s1] = qf_main._inter_deep[:, :32, :].half().cpu()
            mm_m = mo.last_hidden_state[:, :32, :].float().mean(dim=1)
            zs_preds[s0:s1] = qf_main.regressor_mm(qf_main.mean_ln(mm_m)).view(-1).cpu()

    # Calibrate zero-shot predictions on paired train set to compute exact signed blindspot residual
    zp_np, yp_np = zs_preds.numpy(), y_p.numpy()
    a_c = float(np.cov(zp_np, yp_np)[0, 1] / (np.var(zp_np) + 1e-12))
    b_c = float(np.mean(yp_np) - a_c * np.mean(zp_np))
    zs_res = y_p - (a_c * zs_preds + b_c)

    print(
        f"  [Clean EvalMI-Train 1024D Splits] D_txt = {len(txt_names):,} text-MOS samples | "
        f"D_paired = {Np:,} visual-query + text-MOS samples (0 val/test overlap).",
        flush=True,
    )
    return txt_names, X_txt_4, y_txt, {
        "names": p_names,
        "X_1024": X_p,
        "gt": y_p,
        "H_l10_fp16": H_l10_fp16,
        "zs_residual": zs_res,
    }


@torch.no_grad()
def project_split_1024_to_d(enc_fn, X_1024_cpu, device, batch_size=1024):
    """Applies `enc_fn(x_batch) -> [B, 4, d]` in fast GPU batches."""
    N = X_1024_cpu.size(0)
    outs = []
    for i0 in range(0, N, batch_size):
        xb = X_1024_cpu[i0 : i0 + batch_size].to(device)
        outs.append(enc_fn(xb).float().cpu())
    return torch.cat(outs, dim=0)


def fit_linear_mos_probe_srcc(Z_tr_4, y_tr_np, Z_ev_4, y_ev_np):
    """Fits N-scaled ridge `4*d -> 1` linear MOS probe strictly on `EvalMI-Train` L2-normalized embeddings and evaluates OOD SRCC."""
    Xtr = F.normalize(Z_tr_4, dim=-1).reshape(len(Z_tr_4), -1).numpy().astype(np.float64)
    Xev = F.normalize(Z_ev_4, dim=-1).reshape(len(Z_ev_4), -1).numpy().astype(np.float64)
    D = Xtr.shape[1]
    Xtr_a = np.concatenate([Xtr, np.ones((len(Xtr), 1))], axis=1)
    Xev_a = np.concatenate([Xev, np.ones((len(Xev), 1))], axis=1)
    alpha = 0.02 * float(len(Xtr))
    reg = alpha * np.eye(D + 1, dtype=np.float64)
    reg[-1, -1] = 0.0
    wb = np.linalg.solve(Xtr_a.T @ Xtr_a + reg, Xtr_a.T @ y_tr_np.astype(np.float64))
    sr, _ = compute_srcc_plcc(Xev_a @ wb, y_ev_np)
    return float(sr)


@torch.no_grad()
def compute_cone_pairwise_cos(Z_4):
    """Mean off-diagonal pairwise cosine similarity `E_{i!=j}[cos(z_{i,k}, z_{j,k})]` (~0.00 = isotropic sphere, ~0.95 = collapsed cone)."""
    sub = F.normalize(Z_4[:512].float(), dim=-1)  # [M, 4, d]
    M = sub.size(0)
    vals = []
    for k in range(4):
        S = sub[:, k, :] @ sub[:, k, :].T
        vals.append(float((S.sum().item() - M) / max(1, M * (M - 1))))
    return float(np.mean(vals))


@torch.no_grad()
def retrieve_gallery_with_val_calibrated_tau(
    Z_gal_4, G_mos_gpu, gal_name_to_idx, split_Z_dict, split_names_dict, val_gt_np, device
):
    """
    Selects softmax retrieval temperature `tau_g` strictly on `EvalMI-Val (400)` (`zero` OOD labels touched!)
    and computes `[N, 4]` retrieved MOS priors across all splits (with exact LOO self-masking on `train_800`).
    """
    G_norm = F.normalize(Z_gal_4.to(device), dim=-1)  # [3000, 4, d]
    Z_va = F.normalize(split_Z_dict["val_400"].to(device), dim=-1)  # [400, 4, d]

    tau_grid = (0.015, 0.025, 0.03, 0.05, 0.08, 0.12, 0.18, 0.25, 0.35)
    best_tau, best_va_sr = 0.03, -2.0
    sims_va = [Z_va[:, k, :] @ G_norm[:, k, :].T for k in range(4)]
    for tg in tau_grid:
        preds_4 = torch.stack([F.softmax(sims_va[k] / tg, dim=-1) @ G_mos_gpu for k in range(4)], dim=-1)
        sr_va, _ = compute_srcc_plcc(preds_4.mean(dim=-1).cpu().numpy(), val_gt_np)
        if sr_va > best_va_sr:
            best_va_sr = sr_va
            best_tau = tg

    ret_out = {}
    for sp_key, Z_sp in split_Z_dict.items():
        Zq = F.normalize(Z_sp.to(device), dim=-1)
        N_s = Zq.size(0)
        mask_self = (sp_key == "train_800")
        self_m = None
        if mask_self:
            self_m = torch.zeros((N_s, len(G_mos_gpu)), dtype=torch.bool, device=device)
            for ri, nm in enumerate(split_names_dict[sp_key]):
                if nm in gal_name_to_idx:
                    self_m[ri, gal_name_to_idx[nm]] = True

        r_cols = []
        for k in range(4):
            sm = Zq[:, k, :] @ G_norm[:, k, :].T
            if self_m is not None:
                sm = sm.masked_fill(self_m, -1e9)
            wk = F.softmax(sm / best_tau, dim=-1)
            r_cols.append((wk @ G_mos_gpu).cpu())
        ret_out[sp_key] = torch.stack(r_cols, dim=-1)  # [N_s, 4]

    return best_tau, ret_out


def train_vis_head_on_frozen_l10(H_l10_fp16, Z_tgt_4, device, d, use_slot=False, epochs=28, lr=8e-4, seed=42):
    """Trains `d`-dim Layer-10 visual readout on frozen `EvalMI-Train` Q-Former Layer-10 tokens (~2.5s)."""
    set_seed(seed)
    head = (
        SlotPartitionedDescriptionHeads(QFORMER_DIM, d).to(device)
        if use_slot
        else SharedAttentionDescriptionHeads(QFORMER_DIM, d).to(device)
    )
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    Hg = H_l10_fp16.to(device)
    Tg = F.normalize(Z_tgt_4.to(device), dim=-1)
    N = Hg.size(0)
    gen = torch.Generator(device=device).manual_seed(seed)

    head.train()
    for _ in range(epochs):
        perm = torch.randperm(N, generator=gen, device=device)
        for i0 in range(0, N, 256):
            idx = perm[i0 : i0 + 256]
            opt.zero_grad(set_to_none=True)
            pred = F.normalize(head(Hg[idx].float()), dim=-1)
            loss = (1.0 - (pred * Tg[idx]).sum(dim=-1)).mean()
            loss.backward()
            opt.step()
        sch.step()

    head.eval()
    for p in head.parameters():
        p.requires_grad_(False)
    return head


@torch.no_grad()
def compute_centered_query_cos(vis_head, H_val_l10_gpu, Z_val_4, Z_tr_mean_4, device):
    """
    Measures TRUE zero-shot visual groundability: centered cosine similarity between predicted `[4, d]` from
    `EvalMI-Val` Layer-10 visual tokens and target `[4, d]` after subtracting training mean `Z_tr_mean_4`
    (immune to narrow-cone bias inflation!).
    """
    p_n = F.normalize(vis_head(H_val_l10_gpu.float()), dim=-1)
    t_n = F.normalize(Z_val_4.to(device).float(), dim=-1)
    m_n = Z_tr_mean_4.to(device).unsqueeze(0)  # [1, 4, d]
    pc = F.normalize(p_n - m_n, dim=-1)
    tc = F.normalize(t_n - m_n, dim=-1)
    return float((pc * tc).sum(dim=-1).mean().item())


# =============================================================================
# 3. PART C: END-TO-END JOINT STAGE-0 + STAGE-1 + STAGE-2 Q-FORMER VERIFICATION
# =============================================================================
class CustomDimL10QFormer(nn.Module):
    """Exact `LightweightL10OnlyMeanPoolQFormer` generalized to any bottleneck dimension `d` & head class."""

    def __init__(self, device, out_dim=50, use_slot=False, tap_deep=10):
        super().__init__()
        model, _, _ = load_model_and_preprocess(
            name="blip2_feature_extractor", model_type="pretrain", is_eval=False, device="cpu"
        )
        if hasattr(model, "visual_encoder"):
            del model.visual_encoder
        if hasattr(model, "ln_vision"):
            del model.ln_vision
        self.model = model.to(device)
        self.device = device
        self.out_dim = out_dim
        self.tap_deep = tap_deep
        self._inter_deep = None
        self.model.Qformer.bert.encoder.layer[tap_deep - 1].register_forward_hook(self._hook_deep)

        text_dim = getattr(self.model.text_proj, "out_features", 256)
        self.mean_ln = nn.LayerNorm(QFORMER_DIM).to(device)
        self.regressor_mm = IQARegressor(input_dim=QFORMER_DIM, hidden_dim=512, dropout=0.1).to(device)
        self.regressor_text = TextRegressor(text_dim, 128).to(device)
        self.desc_heads_l10 = (
            SlotPartitionedDescriptionHeads(QFORMER_DIM, out_dim).to(device)
            if use_slot
            else SharedAttentionDescriptionHeads(QFORMER_DIM, out_dim).to(device)
        )

    def _hook_deep(self, module, inp, out):
        self._inter_deep = out[0]

    def init_backbone_from_v2(self, ckpt_path):
        """Identical warm-start used by `run_pipeline_a_sequential_l10only_meanpool.py` (backbone + regressors only)."""
        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        self.model.Qformer.load_state_dict(ckpt["qformer.Qformer"])
        with torch.no_grad():
            self.model.query_tokens.copy_(ckpt["query_tokens"].to(self.device))
        self.model.text_proj.load_state_dict(ckpt["text_proj"])
        self.regressor_text.load_state_dict(ckpt["regressor_text"])
        if "pooler" in ckpt:
            with torch.no_grad():
                self.mean_ln.weight.copy_(ckpt["pooler"]["token_ln.weight"].to(self.device))
                self.mean_ln.bias.copy_(ckpt["pooler"]["token_ln.bias"].to(self.device))
        if "regressor_mm" in ckpt:
            reg_sd = ckpt["regressor_mm"]
            with torch.no_grad():
                w0 = reg_sd["net.0.weight"].to(self.device)
                self.regressor_mm.net[0].weight.copy_(w0[:, :768] + w0[:, 768:])
                self.regressor_mm.net[0].bias.copy_(reg_sd["net.0.bias"].to(self.device))
                for k in ("net.1.weight", "net.1.bias", "net.4.weight", "net.4.bias", "net.6.weight", "net.6.bias"):
                    dict(self.regressor_mm.named_parameters())[k].copy_(reg_sd[k].to(self.device))

    def encode_text_batch(self, texts, batch_size=128):
        tcls_list, tfeat_list, pred_list = [], [], []
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                b_txt = [str(x) if x is not None else "" for x in texts[i : i + batch_size]]
                tok = self.model.tokenizer(
                    b_txt, return_tensors="pt", padding=True, truncation=True, max_length=256
                ).to(self.device)
                out = self.model.Qformer.bert(tok.input_ids, attention_mask=tok.attention_mask, return_dict=True)
                cls_h = out.last_hidden_state[:, 0, :].float()
                tcls = F.normalize(cls_h, dim=-1)
                tproj_raw = self.model.text_proj(cls_h).float()
                tfeat = F.normalize(tproj_raw, dim=-1)
                pt = self.regressor_text(tproj_raw)
                tcls_list.append(tcls)
                tfeat_list.append(tfeat)
                pred_list.append(pt)
        return torch.cat(tcls_list, dim=0), torch.cat(tfeat_list, dim=0), torch.cat(pred_list, dim=0)

    def forward_cached_batch(self, img_emb, input_ids, mm_mask, desc_ids=None, desc_mask=None, need_l10=True, need_itc=False):
        B = img_emb.size(0)
        img_atts = torch.ones(img_emb.size()[:-1], dtype=torch.long, device=self.device)
        query_tokens = self.model.query_tokens.expand(B, -1, -1)
        mm_out = self.model.Qformer.bert(
            input_ids, query_embeds=query_tokens, attention_mask=mm_mask,
            encoder_hidden_states=img_emb, encoder_attention_mask=img_atts, return_dict=True,
        )
        n_q = query_tokens.size(1)
        mm_q = mm_out.last_hidden_state[:, :n_q, :].float()
        mm_mean = mm_q.mean(dim=1)
        pred_mm = self.regressor_mm(self.mean_ln(mm_mean))
        mm_proj = self.model.text_proj(mm_mean).float() if need_itc else None
        pred_embs_l10 = self.desc_heads_l10(self._inter_deep[:, :n_q, :].float()) if need_l10 else None
        pred_text = None
        if desc_ids is not None:
            t_out = self.model.Qformer.bert(desc_ids, attention_mask=desc_mask, return_dict=True)
            pred_text = self.regressor_text(self.model.text_proj(t_out.last_hidden_state[:, 0, :]).float())
        return {
            "pred_mm": pred_mm,
            "pred_text": pred_text,
            "mm_mean": mm_mean,
            "mm_proj": mm_proj,
            "pred_embs_l10": pred_embs_l10,
        }


def train_end_to_end_joint_qformer(
    out_dim,
    use_slot,
    tok_tr_800,
    Z_tr800_ordered,
    tok_va_800,
    val800_gt_np,
    paired_H_init,
    Z_paired_4,
    device,
    epochs=12,
    lr=2e-5,
    seed=42,
):
    """
    Controlled LP-FT Joint Stage-0 Q-Former Training (`run_pipeline_a_sequential_l10only_meanpool.py` exact setup):
      1. Warm-fits `desc_heads_l10` for 20 epochs (~1.5s) on frozen Layer-10 tokens so all `d` variants start
         with cleanly aligned heads (zero unfair advantage for `d=50`!).
      2. Unfreezes all Q-Former parameters (`query_tokens`, 12 BERT layers, `mean_ln`, `regressor_mm`, `desc_heads_l10`)
         and trains jointly for 12 epochs with `L_MSE + 0.50 L_Rank + 0.50 L_Aux_L10`, selecting best `Val-800` checkpoint.
    """
    set_seed(seed)
    qf = CustomDimL10QFormer(device=device, out_dim=out_dim, use_slot=use_slot, tap_deep=10).to(device)
    qf.init_backbone_from_v2(CKPT_PATH)

    # Step 1: Head LP warm-fit (~1.5s)
    warm_h = train_vis_head_on_frozen_l10(paired_H_init, Z_paired_4, device, out_dim, use_slot=use_slot, epochs=20, seed=seed)
    qf.desc_heads_l10.load_state_dict(warm_h.state_dict())

    # Step 2: Full joint Stage-0 Q-Former fine-tuning
    for p in qf.parameters():
        p.requires_grad_(True)

    opt = torch.optim.AdamW(
        [
            {"params": list(qf.model.Qformer.parameters()) + [qf.model.query_tokens] + list(qf.model.text_proj.parameters()), "lr": lr},
            {"params": list(qf.mean_ln.parameters()) + list(qf.regressor_mm.parameters()) + list(qf.regressor_text.parameters()) + list(qf.desc_heads_l10.parameters()), "lr": lr * 3.0},
        ],
        weight_decay=1e-2,
    )
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-6)
    rank_fn = PairwiseRankingLoss(margin=0.05)

    best_sr = -1.0
    best_sd = None
    Z_tr800_gpu = F.normalize(Z_tr800_ordered.to(device), dim=-1)

    for ep in range(1, epochs + 1):
        qf.train()
        perm = np.random.RandomState(seed + ep).permutation(len(tok_tr_800))
        for bi in perm:
            b = tok_tr_800[bi]
            id_g = b["idxs"].to(device)
            img_emb = b["img_emb"].to(device, dtype=torch.float32, non_blocking=True)
            input_ids = b["input_ids"].to(device, non_blocking=True)
            mm_mask = b["mm_mask"].to(device, non_blocking=True)
            desc_ids = b["desc_ids"].to(device, non_blocking=True)
            desc_mask = b["desc_mask"].to(device, non_blocking=True)
            gt = b["gt"].to(device, non_blocking=True)
            tgt_d = Z_tr800_gpu[id_g]  # [B, 4, out_dim]

            opt.zero_grad(set_to_none=True)
            out = qf.forward_cached_batch(img_emb, input_ids, mm_mask, desc_ids=desc_ids, desc_mask=desc_mask, need_l10=True)
            l_mse = F.mse_loss(out["pred_mm"], gt) + 0.50 * F.mse_loss(out["pred_text"], gt)
            l_rnk = rank_fn(out["pred_mm"], gt) + 0.25 * rank_fn(out["pred_text"], gt)
            p_n = F.normalize(out["pred_embs_l10"], dim=-1)
            l_aux = (1.0 - (p_n * tgt_d).sum(dim=-1)).mean()
            loss = l_mse + 0.50 * l_rnk + 0.50 * l_aux
            loss.backward()
            torch.nn.utils.clip_grad_norm_(qf.parameters(), max_norm=1.0)
            opt.step()
        sch.step()

        qf.eval()
        p_va = torch.zeros(len(val800_gt_np), dtype=torch.float32)
        with torch.no_grad():
            for b in tok_va_800:
                out_v = qf.forward_cached_batch(
                    b["img_emb"].to(device, dtype=torch.float32),
                    b["input_ids"].to(device),
                    b["mm_mask"].to(device),
                    need_l10=False,
                )
                p_va[b["idxs"]] = out_v["pred_mm"].cpu()
        sr_v, _ = compute_srcc_plcc(p_va.numpy(), val800_gt_np)
        if sr_v > best_sr:
            best_sr = sr_v
            best_sd = {k: v.cpu().clone() for k, v in qf.state_dict().items()}

    qf.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
    qf.eval()
    return qf, float(best_sr)


# =============================================================================
# 4. MAIN EXECUTION PIPELINE (PARTS A, B, AND C)
# =============================================================================
def main():
    t0_all = time.time()
    set_seed(42)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    for p_rm in (PA_CSV, PB_CSV, PC_CSV):
        if os.path.exists(p_rm):
            os.remove(p_rm)

    print("=" * 126, flush=True)
    print(f"QUERY-COUPLED ASPECT BOTTLENECKS & SAE MIDDLE-DIMENSION ABLATION (2026) | Device: {device}", flush=True)
    print(f"Output Dir: {QB_OUT_DIR}", flush=True)
    print("=" * 126, flush=True)

    # 1. Load raw 1024D EVA-CLIP embeddings (strictly unit-normalized across EvalMI & OOD!), reference SAE-50, and galleries
    emb1024_ev = {
        k: F.normalize(v.float(), dim=-1)
        for k, v in torch.load(RAW1024_EVALMI_PT, map_location="cpu", weights_only=False).items()
    }
    emb1024_cr = {
        k: F.normalize(v.float(), dim=-1)
        for k, v in torch.load(RAW1024_CROSS_PT, map_location="cpu", weights_only=False).items()
    }
    merged_1024 = {**emb1024_ev, **emb1024_cr}

    emb50_ev = torch.load(EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    emb50_cr = torch.load(CROSS_EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    merged_50_ref = {**emb50_ev, **emb50_cr}

    galleries = torch.load(GALLERY_CACHE_PT, map_location="cpu", weights_only=False)
    G_mos_gpu = galleries["G_mos"].to(device)
    gal_name_to_idx = galleries["gal_name_to_idx"]
    gal_names_ordered = [None] * len(gal_name_to_idx)
    for nm, idx in gal_name_to_idx.items():
        gal_names_ordered[idx] = nm
    X_gal_1024 = torch.stack([merged_1024[nm].float() for nm in gal_names_ordered], dim=0)  # [3000, 4, 1024]

    bundle = torch.load(EVALMI_METAGATE_BUNDLE_PT, map_location="cpu", weights_only=False)
    train_800 = bundle["train_data"]
    val_400 = bundle["val_data"]
    aghi_800 = bundle["aghi_data"]
    a20k_1320 = bundle["a20k_data"]
    val_800 = torch.load(EVALMI_VAL800_CACHE_PT, map_location="cpu", weights_only=False)
    qeval_1000 = build_qeval_1000_split(
        torch.load(QEVAL_FULL_CACHE_PT, map_location="cpu", weights_only=False), seed=42
    )
    gc.collect()

    for d_it in (train_800, val_400, val_800, aghi_800, a20k_1320, qeval_1000):
        ensure_quality_desc_col(d_it)

    # Load base MARQ Q-Former (`qformer_l10only_meanpool_seq.pth`)
    qf_main = LightweightL10OnlyMeanPoolQFormer(device=device, tap_deep=10).to(device)
    qf_main.load_state_dict(
        torch.load(os.path.join(OUT_DIR, "qformer_l10only_meanpool_seq.pth"), map_location="cpu", weights_only=False)
    )
    qf_main.eval()

    # Build leak-free EvalMI-Train 1024D text-MOS (`12,800+`) and paired visual-query (`~4,400+`) datasets
    txt_names, X_txt_4, y_txt, paired_dict = build_clean_evalmi_1024_splits(
        qf_main, emb1024_ev, train_800, val_400, val_800, device
    )

    # Pre-stage base Q-Former features & GPU batches for `train_800`, `val_400`, `AGHI-QA`, `AGIQA-20K`, `Q-Eval`
    tok_tr_800 = pretokenize_split_batches(qf_main, train_800)
    tok_va_400 = pretokenize_split_batches(qf_main, val_400)
    tok_va_800 = pretokenize_split_batches(qf_main, val_800)

    tr_base_feat = extract_train_val_stage1_features(qf_main, train_800, tok_tr_800, merged_50_ref, galleries, device, mask_self=True)
    va_base_feat = extract_train_val_stage1_features(qf_main, val_400, tok_va_400, merged_50_ref, galleries, device, mask_self=False)

    eval_defs = [
        ("val_400",    9, "EvalMI-Val (400)", val_400,    15),
        ("aghi_800",   0, "AGHI-QA (800)",    aghi_800,   15),
        ("a20k_1320",  1, "AGIQA-20K (1320)", a20k_1320,  15),
        ("qeval_1000", 3, "Q-Eval (1000)",    qeval_1000, 15),
    ]

    split_names_dict = {}
    split_X1024_dict = {}
    gpu_bs64 = {}
    base_s1 = {}

    for sp_key, ds_idx, ds_name, d_sp, _ in [("train_800", 8, "Train-800", train_800, 15)] + eval_defs:
        prepare_ordered_cache_arrays(d_sp)
        nms = d_sp["df"]["image_name"].astype(str).str.strip().tolist()
        split_names_dict[sp_key] = nms
        split_X1024_dict[sp_key] = torch.stack([merged_1024[s].float() for s in nms], dim=0)
        if sp_key != "train_800":
            tb64 = build_prompt_coherent_batches(qf_main, d_sp, seed=42, ds_idx=ds_idx, max_batch_size=64)
            sf = extract_stage1_features_pureret_full(qf_main, d_sp, tb64, merged_50_ref, galleries, device)
            gpu_bs64[sp_key] = stage_batches_on_gpu(tb64, device)
            base_s1[sp_key] = {
                "ds_name": ds_name,
                "N": len(nms),
                "gt_np": d_sp["gt"].numpy(),
                "pred_zs": sf["pred_zs"].numpy(),
                "s1_pt_gen": sf["S1_pt_gen"].numpy(),
                "t_prompt": sf["t_prompt"],
                "v_qformer": sf["v_qformer"],
            }

    # Extract frozen `EvalMI-Val (400)` Layer-10 visual tokens once for zero-shot centered visual groundability metric
    H_val400_l10_gpu = torch.empty((len(val_400["df"]), 32, 768), dtype=torch.float16, device=device)
    with torch.no_grad():
        q0_m = qf_main.model.query_tokens.detach()
        for gb in gpu_bs64["val_400"]:
            ib = gb["img_emb_gpu"]
            B = ib.size(0)
            ia = torch.ones(ib.size()[:-1], dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=True):
                _ = qf_main.model.Qformer.bert(
                    gb["input_ids_gpu"], query_embeds=q0_m.expand(B, -1, -1), attention_mask=gb["mm_mask_gpu"],
                    encoder_hidden_states=ib, encoder_attention_mask=ia, return_dict=True,
                )
            H_val400_l10_gpu[gb["idxs"].to(device)] = qf_main._inter_deep[:, :32, :].half()

    def evaluate_bottleneck_representation(
        variant_name, family_tag, d, enc_fn, pre_vis_head, use_slot_head, target_csv,
        precomputed_Z=None, custom_y_tr_np=None
    ):
        """
        Evaluates a `1024 -> d` bottleneck across ALL stages:
          1. Intrinsic geometry: cone pairwise cosine, centered Layer-10 visual predictability, `4d -> 1` linear MOS SRCC
          2. Stage-1: Val-calibrated Full-3,000 gallery softmax retrieval + fresh `CleanMetaNet` (`y_mg4`)
          3. Stage-2: `Query_Only` Episodic TTA (`Pure Desc-d` & `Split-Hybrid` Pure / Blend)
        """
        if precomputed_Z is not None:
            Z_tr_txt, Z_paired, Z_gal, split_Z = precomputed_Z
        else:
            Z_tr_txt = project_split_1024_to_d(enc_fn, X_txt_4, device)
            Z_paired = project_split_1024_to_d(enc_fn, paired_dict["X_1024"], device)
            Z_gal = project_split_1024_to_d(enc_fn, X_gal_1024, device)
            split_Z = {k: project_split_1024_to_d(enc_fn, x_c, device) for k, x_c in split_X1024_dict.items()}

        cone_cos = compute_cone_pairwise_cos(Z_tr_txt)
        Z_tr_mean_4 = F.normalize(Z_tr_txt, dim=-1).mean(dim=0)  # [4, d]

        # Stage-1: Val-calibrated Full-3,000 gallery retrieval + CleanMetaNet
        best_tau, ret_by_split = retrieve_gallery_with_val_calibrated_tau(
            Z_gal, G_mos_gpu, gal_name_to_idx, split_Z, split_names_dict, base_s1["val_400"]["gt_np"], device
        )
        tr_f = dict(tr_base_feat)
        va_f = dict(va_base_feat)
        tr_f["y_ret_ae50_full"] = ret_by_split["train_800"]
        va_f["y_ret_ae50_full"] = ret_by_split["val_400"]
        mn = train_stage1_ablation_metanet(tr_f, va_f, 1.00, 0.50, 0.35, 0.06, seed=42, device=device)
        mn.eval()
        for p in mn.parameters():
            p.requires_grad_(False)

        # Stage-2: Attach/train `d`-dim Layer-10 head on Q-Former tokens
        vis_h = (
            pre_vis_head
            if pre_vis_head is not None
            else train_vis_head_on_frozen_l10(paired_dict["H_l10_fp16"], Z_paired, device, d, use_slot=use_slot_head, epochs=28, seed=42)
        )
        # Fine-tune co-trained head purely for cosine prediction for 12 epochs so `Q-IB/Q-Slot/Q-Res` heads are sharp
        if pre_vis_head is not None and family_tag != "SAE_Saved":
            vis_h = copy.deepcopy(pre_vis_head).to(device)
            opt_vh = torch.optim.AdamW(vis_h.parameters(), lr=4e-4, weight_decay=1e-4)
            Hg, Tg = paired_dict["H_l10_fp16"].to(device), F.normalize(Z_paired.to(device), dim=-1)
            gen_vh = torch.Generator(device=device).manual_seed(42)
            vis_h.train()
            for _ in range(12):
                pm = torch.randperm(len(Hg), generator=gen_vh, device=device)
                for i0 in range(0, len(Hg), 256):
                    idb = pm[i0 : i0 + 256]
                    opt_vh.zero_grad(set_to_none=True)
                    ((1.0 - (F.normalize(vis_h(Hg[idb].float()), dim=-1) * Tg[idb]).sum(dim=-1)).mean()).backward()
                    opt_vh.step()
            vis_h.eval()
            for p in vis_h.parameters():
                p.requires_grad_(False)

        cent_q_cos = compute_centered_query_cos(vis_h, H_val400_l10_gpu, split_Z["val_400"], Z_tr_mean_4, device)

        orig_head = qf_main.desc_heads_l10
        qf_main.desc_heads_l10 = vis_h

        summary_ood = {}
        y_tr_np = custom_y_tr_np if custom_y_tr_np is not None else y_txt.numpy()

        for sp_key, _, ds_name, _, fstep in eval_defs:
            bs = base_s1[sp_key]
            gb_l = gpu_bs64[sp_key]
            gt_np = bs["gt_np"]
            zs_sr, _ = compute_srcc_plcc(bs["pred_zs"], gt_np)

            lin_probe_sr = fit_linear_mos_probe_srcc(Z_tr_txt, y_tr_np, split_Z[sp_key], gt_np)

            ret4 = ret_by_split[sp_key]
            ret_mean_sr, _ = compute_srcc_plcc(ret4.mean(dim=-1).numpy(), gt_np)
            with torch.no_grad():
                wd, _, _, _, _, ycd = mn(bs["t_prompt"].to(device), bs["v_qformer"].to(device))
                w_c = wd.cpu()
                yc_n = ycd.cpu().numpy()
            ymg4 = (1.0 - ALPHA_COS) * (w_c * ret4).sum(dim=-1).numpy() + ALPHA_COS * yc_n
            yprior = 0.50 * bs["s1_pt_gen"] + 0.50 * ymg4
            mg4_sr, _ = compute_srcc_plcc(ymg4, gt_np)
            pri_sr, _ = compute_srcc_plcc(yprior, gt_np)

            tgt_gpu = split_Z[sp_key].to(device, dtype=torch.float32)

            p_desc, _, _ = run_fast_stage2_tta(
                qf_main, mn, w_c, yprior, bs["t_prompt"], bs["N"], gb_l, device, bs["pred_zs"],
                w_d10=1.0, w_itc=0.0, w_pri=0.0, w_cos=0.0, max_step=fstep, override_tgt_gpu=tgt_gpu, use_amp=True,
            )
            p_hyb, _, _ = run_fast_stage2_tta(
                qf_main, mn, w_c, yprior, bs["t_prompt"], bs["N"], gb_l, device, bs["pred_zs"],
                w_d10=1.0, w_itc=0.0, w_pri=0.40, w_cos=0.15, pri_mode="raw_mse", cos_mode="zs_anchored",
                max_step=fstep, override_tgt_gpu=tgt_gpu, use_amp=True,
            )

            d_s10, _ = compute_srcc_plcc(p_desc[10], gt_np)
            d_s15, _ = compute_srcc_plcc(p_desc[fstep], gt_np)
            d_peak = max(compute_srcc_plcc(p_desc[s], gt_np)[0] for s in (1, 5, 10, fstep))

            hyb_pure, hyb_p_pl = compute_srcc_plcc(p_hyb[fstep], gt_np)
            beta_use = 0.0 if sp_key == "val_400" else BETA_UNIV
            hyb_blend, hyb_b_pl = compute_srcc_plcc((1.0 - beta_use) * p_hyb[fstep] + beta_use * yprior, gt_np)

            row = {
                "variant": variant_name,
                "family": family_tag,
                "dim": d,
                "tau_g_val": best_tau,
                "cone_pairwise_cos": round(cone_cos, 4),
                "centered_query_cos_val": round(cent_q_cos, 4),
                "dataset": ds_name,
                "zs_srcc": round(float(zs_sr), 4),
                "standalone_4d_mos_srcc": round(lin_probe_sr, 4),
                "stage1_gal_mean_srcc": round(float(ret_mean_sr), 4),
                "stage1_ymg4_srcc": round(float(mg4_sr), 4),
                "stage1_yprior_srcc": round(float(pri_sr), 4),
                "pure_desc_s10_srcc": round(float(d_s10), 4),
                "pure_desc_s15_srcc": round(float(d_s15), 4),
                "pure_desc_s15_gain": round(float(d_s15 - zs_sr), 4),
                "pure_desc_peak_srcc": round(float(d_peak), 4),
                "split_hybrid_pure_srcc": round(float(hyb_pure), 4),
                "split_hybrid_pure_plcc": round(float(hyb_p_pl), 4),
                "split_hybrid_pure_gain": round(float(hyb_pure - zs_sr), 4),
                "split_hybrid_blend_srcc": round(float(hyb_blend), 4),
                "split_hybrid_blend_plcc": round(float(hyb_b_pl), 4),
            }
            append_rows_csv([row], target_csv)
            summary_ood[sp_key] = row

        qf_main.desc_heads_l10 = orig_head

        ood_keys = ("aghi_800", "a20k_1320", "qeval_1000")
        mean_gal = np.mean([summary_ood[k]["stage1_gal_mean_srcc"] for k in ood_keys])
        mean_mg4 = np.mean([summary_ood[k]["stage1_ymg4_srcc"] for k in ood_keys])
        mean_pri = np.mean([summary_ood[k]["stage1_yprior_srcc"] for k in ood_keys])
        mean_d15 = np.mean([summary_ood[k]["pure_desc_s15_srcc"] for k in ood_keys])
        mean_hyb_p = np.mean([summary_ood[k]["split_hybrid_pure_srcc"] for k in ood_keys])
        mean_hyb_b = np.mean([summary_ood[k]["split_hybrid_blend_srcc"] for k in ood_keys])
        print(
            f"  [{variant_name:<34} | d={d:<4} | tau={best_tau:<5}] "
            f"Cone={cone_cos:+.3f} | CentQCos={cent_q_cos:.3f} | "
            f"OOD3 -> Gal={mean_gal:.4f} | MG4={mean_mg4:.4f} | Pri={mean_pri:.4f} | "
            f"PureDesc={mean_d15:.4f} | HybPure={mean_hyb_p:.4f} | HybBlend={mean_hyb_b:.4f} "
            f"[AGHI={summary_ood['aghi_800']['split_hybrid_blend_srcc']:.4f}, "
            f"A20K={summary_ood['a20k_1320']['split_hybrid_blend_srcc']:.4f}, "
            f"QEval={summary_ood['qeval_1000']['split_hybrid_blend_srcc']:.4f}]",
            flush=True,
        )
        return {
            "mean_gal": float(mean_gal),
            "mean_mg4": float(mean_mg4),
            "mean_pri": float(mean_pri),
            "mean_d15": float(mean_d15),
            "mean_hyb_pure": float(mean_hyb_p),
            "mean_hyb_blend": float(mean_hyb_b),
            "composite_score": float(0.35 * mean_gal + 0.35 * mean_d15 + 0.30 * mean_hyb_b),
            "best_tau": best_tau,
            "Z_paired": Z_paired,
            "Z_gal": Z_gal,
            "split_Z": split_Z,
        }

    # =========================================================================
    # PART A: CONTROLLED `SAE` MIDDLE-DIMENSION ABLATION (d in {8..1024})
    # =========================================================================
    print("\n" + "=" * 126, flush=True)
    print(">>> [PART A] CONTROLLED `SupervisedLinearAE` MIDDLE-DIMENSION SWEEP: d in {8, 16, 32, 50, 64, 128, 256, 512, 1024}", flush=True)
    print("=" * 126, flush=True)

    # First evaluate saved `SAE-50 Reference` (`linear50`) for exact anchor parity
    idx_50_txt = [i for i, nm in enumerate(txt_names) if nm in merged_50_ref]
    if len(idx_50_txt) > 100 and all(nm in merged_50_ref for nm in gal_names_ordered) and all(
        all(s in merged_50_ref for s in nms) for nms in split_names_dict.values()
    ):
        Z50_tr_txt = torch.stack([merged_50_ref[txt_names[i]].float() for i in idx_50_txt], dim=0)
        y50_tr_np = y_txt[idx_50_txt].numpy()
        Z50_paired_sub = torch.stack([merged_50_ref[s].float() for s in paired_dict["names"] if s in merged_50_ref], dim=0)
        Z50_gal = torch.stack([merged_50_ref[nm].float() for nm in gal_names_ordered], dim=0)
        Z50_splits = {k: torch.stack([merged_50_ref[s].float() for s in nms], dim=0) for k, nms in split_names_dict.items()}
        evaluate_bottleneck_representation(
            "00_Saved_SAE50_Reference", "SAE_Saved", 50, None, qf_main.desc_heads_l10, False, PA_CSV,
            precomputed_Z=(Z50_tr_txt, Z50_paired_sub, Z50_gal, Z50_splits),
            custom_y_tr_np=y50_tr_np,
        )

    sae_dims = (8, 16, 32, 50, 64, 128, 256, 512, 1024)
    sae_results = {}
    sae_encoders = {}

    for d_sae in sae_dims:
        if d_sae == 1024:
            # Raw uncompressed 1024D EVA-CLIP embeddings
            res_d = evaluate_bottleneck_representation(
                "SAE_d1024_RawEVACLIP", "LinearSAE", 1024, lambda xb: xb, None, False, PA_CSV
            )
            sae_encoders[1024] = lambda xb: xb
        else:
            enc_sae = train_sae_dim_variant(d_sae, X_txt_4, y_txt, device, epochs=55, lr=2e-3, seed=42)
            res_d = evaluate_bottleneck_representation(
                f"SAE_d{d_sae:03d}_LinearAE", "LinearSAE", d_sae, enc_sae.encode_all4, None, False, PA_CSV
            )
            sae_encoders[d_sae] = enc_sae
        sae_results[d_sae] = res_d

    best_sae_d = max((d for d in sae_dims if d != 50), key=lambda d: sae_results[d]["composite_score"])
    print(f"\n  --> [PART A WINNER (d != 50)] Best SAE Middle Dimension: d* = {best_sae_d} (Composite OOD={sae_results[best_sae_d]['composite_score']:.4f} vs d=50 {sae_results[50]['composite_score']:.4f})", flush=True)

    # =========================================================================
    # PART B: QUERY-COUPLED BOTTLENECK METHODS AT d=50 + DIMENSION SWEEP ON WINNER
    # =========================================================================
    print("\n" + "=" * 126, flush=True)
    print(">>> [PART B] QUERY-AWARE BOTTLENECK METHODS (`SAE+`, `Q-IB`, `Q-Slot`, `Q-Res`, `Q-Hybrid`) vs `LinearSAE`", flush=True)
    print("=" * 126, flush=True)

    # Copy `SAE_d050_LinearAE` rows into Part B CSV as the controlled d=50 baseline
    df_pa = pd.read_csv(PA_CSV)
    append_rows_csv(df_pa[df_pa["variant"] == "SAE_d050_LinearAE"].to_dict("records"), PB_CSV)

    qb_specs = [
        ("M1_SAE_Plus_d050",  "sae_plus", False),
        ("M2_Q_IB_d050",      "q_ib",     False),
        ("M3_Q_Slot_d050",    "q_slot",   True),
        ("M4_Q_Res_d050",     "q_res",    False),
        ("M5_Q_Hybrid_d050",  "q_hybrid", False),
    ]
    qb_results = {}
    qb_models = {}

    for vname, mtag, is_slot in qb_specs:
        enc_m, vhead_m = train_query_aware_bottleneck(
            mtag, 50, X_txt_4, y_txt, paired_dict, device, epochs=60, lr=1.5e-3, seed=42
        )
        r_m = evaluate_bottleneck_representation(
            vname, mtag, 50, enc_m.encode_all4, (None if mtag == "sae_plus" else vhead_m), is_slot, PB_CSV
        )
        qb_results[mtag] = r_m
        qb_models[(mtag, 50)] = (enc_m, is_slot, r_m)

    best_qb_tag = max(qb_results.keys(), key=lambda k: qb_results[k]["composite_score"])
    best_qb_is_slot = (best_qb_tag == "q_slot")
    print(f"\n  --> [PART B WINNING PARADIGM @ d=50] `{best_qb_tag}` (Composite OOD={qb_results[best_qb_tag]['composite_score']:.4f} vs LinearSAE-50 {sae_results[50]['composite_score']:.4f})", flush=True)

    print(f"\n  [PART B.2] Sweeping Middle Dimension d in {{16, 32, 64, 128, 256}} on Winning Query-Aware Method `{best_qb_tag}`...", flush=True)
    for d_qb in (16, 32, 64, 128, 256):
        enc_qd, vh_qd = train_query_aware_bottleneck(
            best_qb_tag, d_qb, X_txt_4, y_txt, paired_dict, device, epochs=60, lr=1.5e-3, seed=42
        )
        r_qd = evaluate_bottleneck_representation(
            f"BestQB_{best_qb_tag}_d{d_qb:03d}", best_qb_tag, d_qb, enc_qd.encode_all4,
            (None if best_qb_tag == "sae_plus" else vh_qd), best_qb_is_slot, PB_CSV
        )
        qb_models[(best_qb_tag, d_qb)] = (enc_qd, best_qb_is_slot, r_qd)

    best_qb_d = max((16, 32, 50, 64, 128, 256), key=lambda d_: qb_models[(best_qb_tag, d_)][2]["composite_score"])
    print(f"\n  --> [OVERALL BEST QUERY-AWARE BOTTLENECK] `{best_qb_tag}` @ d* = {best_qb_d} (Composite OOD={qb_models[(best_qb_tag, best_qb_d)][2]['composite_score']:.4f})", flush=True)

    # =========================================================================
    # PART C: END-TO-END JOINT LAYER-10 Q-FORMER TRAINING + FULL OOD + HPDv2
    # =========================================================================
    print("\n" + "=" * 126, flush=True)
    print(">>> [PART C] END-TO-END JOINT STAGE-0 + STAGE-1 + STAGE-2 Q-FORMER RETRAINING ON WINNERS (+ HPDv2 7,725 PAIRS)", flush=True)
    print("=" * 126, flush=True)

    # Load HPDv2 cached features (`3,539` images / `7,725` preference pairs) & map raw 1024D embeddings
    hpd_data = torch.load(HPD_FEATURES_CACHE_PT, map_location="cpu", weights_only=False)
    ensure_quality_desc_col(hpd_data)
    prepare_ordered_cache_arrays(hpd_data)
    hpd_names = hpd_data["df"]["image_name"].astype(str).str.strip().tolist()
    base_map_1024 = {os.path.basename(k): v for k, v in merged_1024.items()}
    hpd_x_list = []
    hpd_matched = 0
    for s in hpd_names:
        v1024 = merged_1024.get(s, base_map_1024.get(os.path.basename(s), None))
        if v1024 is not None:
            hpd_x_list.append(v1024.float())
            hpd_matched += 1
        else:
            hpd_x_list.append(torch.zeros(4, 1024, dtype=torch.float32))
    X_hpd_1024 = torch.stack(hpd_x_list, dim=0)
    print(f"  [HPDv2 1024D Coverage] Matched {hpd_matched}/{len(hpd_names)} cached HPDv2 images.", flush=True)
    df_hpd_pairs = pd.read_csv(HPD_CSV)
    df_hpd_pairs.columns = df_hpd_pairs.columns.str.strip()
    tb64_hpd = build_prompt_coherent_batches(qf_main, hpd_data, seed=42, ds_idx=4, max_batch_size=64)
    gpu_bs64_hpd = stage_batches_on_gpu(tb64_hpd, device)

    joint_candidates = [
        ("1_Joint_LinearSAE_d050 (Baseline)", 50, False, sae_encoders[50].encode_all4),
        (f"2_Joint_LinearSAE_d{best_sae_d:03d} (Best SAE Dim)", best_sae_d, False,
         (sae_encoders[best_sae_d] if best_sae_d == 1024 else sae_encoders[best_sae_d].encode_all4)),
        (f"3_Joint_{best_qb_tag}_d{best_qb_d:03d} (Best Query-Aware)", best_qb_d, best_qb_is_slot,
         qb_models[(best_qb_tag, best_qb_d)][0].encode_all4),
    ]
    # If best_qb_d != 50, also run Joint Query-Aware at d=50 so d=50 vs d=50 is 100% controlled!
    if best_qb_d != 50:
        joint_candidates.insert(
            2,
            (f"2b_Joint_{best_qb_tag}_d050 (Same Dim=50)", 50, best_qb_is_slot, qb_models[(best_qb_tag, 50)][0].encode_all4),
        )

    for j_label, j_d, j_slot, j_enc_fn in joint_candidates:
        t_j0 = time.time()
        Z_paired_j = project_split_1024_to_d(j_enc_fn, paired_dict["X_1024"], device)
        Z_gal_j = project_split_1024_to_d(j_enc_fn, X_gal_1024, device)
        split_Z_j = {k: project_split_1024_to_d(j_enc_fn, xc, device) for k, xc in split_X1024_dict.items()}
        split_Z_j["hpd"] = project_split_1024_to_d(j_enc_fn, X_hpd_1024, device)
        split_names_j = {**split_names_dict, "hpd": hpd_names}

        qf_j, best_v800 = train_end_to_end_joint_qformer(
            j_d, j_slot, tok_tr_800, split_Z_j["train_800"], tok_va_800, val_800["gt"].numpy(),
            paired_dict["H_l10_fp16"], Z_paired_j, device, epochs=12, lr=2e-5, seed=42,
        )

        # Extract fresh Stage-1 Q-Former features from jointly trained `qf_j`
        tr_jf = extract_train_val_stage1_features(qf_j, train_800, tok_tr_800, merged_50_ref, galleries, device, mask_self=True)
        va_jf = extract_train_val_stage1_features(qf_j, val_400, tok_va_400, merged_50_ref, galleries, device, mask_self=False)
        tau_j, ret_j = retrieve_gallery_with_val_calibrated_tau(
            Z_gal_j, G_mos_gpu, gal_name_to_idx, split_Z_j, split_names_j, base_s1["val_400"]["gt_np"], device
        )
        tr_jf["y_ret_ae50_full"] = ret_j["train_800"]
        va_jf["y_ret_ae50_full"] = ret_j["val_400"]
        mn_j = train_stage1_ablation_metanet(tr_jf, va_jf, 1.00, 0.50, 0.35, 0.06, seed=42, device=device)
        mn_j.eval()
        for p in mn_j.parameters():
            p.requires_grad_(False)

        print(f"\n  >>> [{j_label}] Joint Stage-0 Trained in {time.time()-t_j0:.1f}s (Val800 ZS={best_v800:.4f}, Val tau_g={tau_j})", flush=True)

        # Evaluate across the 4 MOS datasets (`max_step = 20`)
        for sp_key, ds_idx, ds_name, d_sp, _ in eval_defs:
            tb_j = build_prompt_coherent_batches(qf_j, d_sp, seed=42, ds_idx=ds_idx, max_batch_size=64)
            sf_j = extract_stage1_features_pureret_full(qf_j, d_sp, tb_j, merged_50_ref, galleries, device)
            gt_np = d_sp["gt"].numpy()
            pzs_j = sf_j["pred_zs"].numpy()
            s1_j = sf_j["S1_pt_gen"].numpy()
            zs_sr, zs_pl = compute_srcc_plcc(pzs_j, gt_np)
            gal_sr, _ = compute_srcc_plcc(ret_j[sp_key].mean(dim=-1).numpy(), gt_np)

            with torch.no_grad():
                wd, _, _, _, _, ycd = mn_j(sf_j["t_prompt"].to(device), sf_j["v_qformer"].to(device))
                w_c = wd.cpu()
                yc_n = ycd.cpu().numpy()
            ymg4_j = (1.0 - ALPHA_COS) * (w_c * ret_j[sp_key]).sum(dim=-1).numpy() + ALPHA_COS * yc_n
            ypri_j = 0.50 * s1_j + 0.50 * ymg4_j
            mg4_sr, _ = compute_srcc_plcc(ymg4_j, gt_np)
            pri_sr, _ = compute_srcc_plcc(ypri_j, gt_np)

            tgt_g = split_Z_j[sp_key].to(device, dtype=torch.float32)
            gb_j = gpu_bs64[sp_key]

            p_d20, _, _ = run_fast_stage2_tta(
                qf_j, mn_j, w_c, ypri_j, sf_j["t_prompt"], len(gt_np), gb_j, device, pzs_j,
                w_d10=1.0, w_itc=0.0, w_pri=0.0, w_cos=0.0, max_step=20, override_tgt_gpu=tgt_g, use_amp=True,
            )
            p_h20, _, _ = run_fast_stage2_tta(
                qf_j, mn_j, w_c, ypri_j, sf_j["t_prompt"], len(gt_np), gb_j, device, pzs_j,
                w_d10=1.0, w_itc=0.0, w_pri=0.40, w_cos=0.15, pri_mode="raw_mse", cos_mode="zs_anchored",
                max_step=20, override_tgt_gpu=tgt_g, use_amp=True,
            )

            dsr, _ = compute_srcc_plcc(p_d20[20], gt_np)
            h_pure, h_ppl = compute_srcc_plcc(p_h20[20], gt_np)
            b_u = 0.0 if sp_key == "val_400" else BETA_UNIV
            h_bl, h_bpl = compute_srcc_plcc((1.0 - b_u) * p_h20[20] + b_u * ypri_j, gt_np)

            rc = {
                "joint_model": j_label,
                "dim": j_d,
                "tau_g": tau_j,
                "dataset": ds_name,
                "metric": "SRCC",
                "zs": round(float(zs_sr), 4),
                "stage1_gal_mean": round(float(gal_sr), 4),
                "stage1_ymg4": round(float(mg4_sr), 4),
                "stage1_yprior": round(float(pri_sr), 4),
                "pure_desc_s20": round(float(dsr), 4),
                "pure_desc_gain": round(float(dsr - zs_sr), 4),
                "split_hybrid_pure": round(float(h_pure), 4),
                "split_hybrid_pure_plcc": round(float(h_ppl), 4),
                "split_hybrid_blend": round(float(h_bl), 4),
                "split_hybrid_blend_plcc": round(float(h_bpl), 4),
                "total_gain_vs_zs": round(float(h_bl - zs_sr), 4),
            }
            append_rows_csv([rc], PC_CSV)
            print(
                f"    [{ds_name:<16}] ZS={rc['zs']:.4f} | Gal={rc['stage1_gal_mean']:.4f} | Pri={rc['stage1_yprior']:.4f} | "
                f"PureDesc@20={rc['pure_desc_s20']:.4f} ({rc['pure_desc_gain']:+.4f}) | "
                f"HybPure={rc['split_hybrid_pure']:.4f} | HybBlend={rc['split_hybrid_blend']:.4f} ({rc['total_gain_vs_zs']:+.4f})",
                flush=True,
            )

        # Also evaluate HPDv2 (`7,725` pairwise human preference comparisons!)
        sf_hpd = extract_stage1_features_pureret_full(qf_j, hpd_data, tb64_hpd, merged_50_ref, galleries, device)
        pzs_hpd = sf_hpd["pred_zs"].numpy()
        s1_hpd = sf_hpd["S1_pt_gen"].numpy()
        with torch.no_grad():
            wd_h, _, _, _, _, ycd_h = mn_j(sf_hpd["t_prompt"].to(device), sf_hpd["v_qformer"].to(device))
            wc_h = wd_h.cpu()
            yc_h = ycd_h.cpu().numpy()
        ymg4_hpd = (1.0 - ALPHA_COS) * (wc_h * ret_j["hpd"]).sum(dim=-1).numpy() + ALPHA_COS * yc_h
        ypri_hpd = 0.50 * s1_hpd + 0.50 * ymg4_hpd
        tgt_hpd_g = split_Z_j["hpd"].to(device, dtype=torch.float32)

        p_d_hpd, _, _ = run_fast_stage2_tta(
            qf_j, mn_j, wc_h, ypri_hpd, sf_hpd["t_prompt"], len(pzs_hpd), gpu_bs64_hpd, device, pzs_hpd,
            w_d10=1.0, w_itc=0.0, w_pri=0.0, w_cos=0.0, max_step=15, override_tgt_gpu=tgt_hpd_g, use_amp=True,
        )
        p_h_hpd, _, _ = run_fast_stage2_tta(
            qf_j, mn_j, wc_h, ypri_hpd, sf_hpd["t_prompt"], len(pzs_hpd), gpu_bs64_hpd, device, pzs_hpd,
            w_d10=1.0, w_itc=0.0, w_pri=0.40, w_cos=0.15, pri_mode="raw_mse", cos_mode="zs_anchored",
            max_step=15, override_tgt_gpu=tgt_hpd_g, use_amp=True,
        )

        def _hpd_acc(scores_arr):
            return float(eval_hpd_metrics_safe(df_hpd_pairs, hpd_data, scores_arr)["pair_acc"])

        h_zs = _hpd_acc(pzs_hpd)
        h_gal = _hpd_acc(ret_j["hpd"].mean(dim=-1).numpy())
        h_s1 = _hpd_acc(ymg4_hpd)
        h_pri = _hpd_acc(ypri_hpd)
        h_pd = _hpd_acc(p_d_hpd[15])
        h_hp = _hpd_acc(p_h_hpd[15])
        h_hb = _hpd_acc((1.0 - BETA_UNIV) * p_h_hpd[15] + BETA_UNIV * ypri_hpd)
        rc_h = {
            "joint_model": j_label, "dim": j_d, "tau_g": tau_j, "dataset": "HPDv2 (7725 pairs)", "metric": "PairAcc%",
            "zs": round(h_zs, 2), "stage1_gal_mean": round(h_gal, 2), "stage1_ymg4": round(h_s1, 2),
            "stage1_yprior": round(h_pri, 2), "pure_desc_s20": round(h_pd, 2),
            "pure_desc_gain": round(h_pd - h_zs, 2), "split_hybrid_pure": round(h_hp, 2),
            "split_hybrid_pure_plcc": np.nan, "split_hybrid_blend": round(h_hb, 2),
            "split_hybrid_blend_plcc": np.nan, "total_gain_vs_zs": round(h_hb - h_zs, 2),
        }
        append_rows_csv([rc_h], PC_CSV)
        print(
            f"    [HPDv2 (7725)    ] ZS={h_zs:.2f}% | Gal={h_gal:.2f}% | Pri={h_pri:.2f}% | "
            f"PureDesc@15={h_pd:.2f}% ({h_pd-h_zs:+.2f}%) | HybPure={h_hp:.2f}% | HybBlend={h_hb:.2f}% ({h_hb-h_zs:+.2f}%)",
            flush=True,
        )

        del qf_j
        torch.cuda.empty_cache()

    print("\n" + "=" * 126, flush=True)
    print(f"COMPLETED ALL PARTS (A, B, C) IN {(time.time() - t0_all)/60.0:.2f} MIN!", flush=True)
    print("=" * 126, flush=True)


if __name__ == "__main__":
    main()
