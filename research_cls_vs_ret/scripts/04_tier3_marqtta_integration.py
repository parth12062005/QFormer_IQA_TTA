#!/home/ovais/miniconda/envs/qwen_vl/bin/python
"""
Tier 3: MARQ-TTA Integration & Projection-Space Alignment Experiments
======================================================================
Integrates Tier 1 & Tier 2 embeddings into the EXACT locked MARQ-TTA pipeline
(`reproduce_locked_5dataset_trajectory_table.py`, zero changes to Stage-0 Q-Former,
Stage-1 CleanMetaNet, Stage-2 hyperparameters, or zero-leakage protocol):

Part A (Section 5 — Retrieval Embedding Replacement & Top-K / Softmax Ablation):
  Variants tested across all 5 unseen benchmarks (AGHI-QA, AGIQA-20K, AGIQA-3K, Q-Eval-Sub, HPDv2):
    - Baseline_AE50      : Locked MARQ-TTA retrieval (y_ret_ae50_full)
    - VarA_EVACLIP_1024  : Original EVA01-g-14 1024D projection retrieval
    - VarB_ViT_Penult1408: Penultimate ViT-g/14 [CLS] 1408D retrieval
    - VarC_Cls_Head      : 7-Class Distortion Classification 128D retrieval
    - VarD_Sev_MOS       : Regression/Ordinal MOS-trained 128D retrieval
    - VarE1_MOS_Naive    : Unstratified MOS contrastive 128D retrieval
    - VarE2_MOS_Deconf   : Content-deconfounded MOS contrastive 128D retrieval
    - VarE3_MOS_Rich2816 : Deconfounded MOS contrastive on [CLS || PatchStd] 2816D
    - VarF1_Joint_Shared : Shared semantic + distortion + MOS 128D retrieval
    - VarF2_Dual_Qual    : Decoupled Quality subspace (z_qual) retrieval
    - VarF2_Dual_Concat  : Weighted Dual-Space [0.3 z_sem, 0.7 z_qual] retrieval
    - Hybrid_AE50_Plus_VarE2 / Hybrid_AE50_Plus_F2Qual : 0.50 AE50 + 0.50 Visual Retrieval

  Also benchmarks Top-5 Uniform vs. Top-5 Softmax vs. Full-3K Softmax (tau=0.03)
  as requested in Section 5.2!

Part B (Section 6 — Projection-Space Alignment Investigation):
  Trains clean Stage-1 CleanMetaNet variants on EvalMI-Train-800 strictly to test:
    - Align_Shared_Base      : Baseline CleanMetaNet (t_prompt, v_qformer -> 128D -> W, y_cos)
    - Align_Distortion_Cls   : Adding C_cls_head representation to MetaNet routing
    - Align_MOS_Quality      : Routing + aligning via F2_dual_qual representation
    - Align_DualSpace_Decoupled : Semantic/Distortion subspace (z_sem) drives gating weights W,
                                  while Perceptual-Quality subspace (z_qual) drives retrieval + anchor!
"""

import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["MPLCONFIGDIR"] = "/tmp/mpl_cache"

import sys
import copy
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr, pearsonr, kendalltau

sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/scratch")
from train_qformer_best_of_all_v2 import (
    PairwiseRankingLoss,
    compute_srcc_plcc,
    EMBEDDINGS_PT,
    CROSS_EMBEDDINGS_PT,
    OUT_DIR as LOCKED_CKPT_DIR,
)
from train_eval_4aspect_metagate import (
    load_per_aspect_desc_df,
    compute_weighted_aux_cosine_loss,
)
from train_eval_metanet_full3k_ae50_softmax import (
    GALLERY_CACHE_PT,
    EVALMI_METAGATE_BUNDLE_PT,
    HPD_FEATURES_CACHE_PT,
    SEED,
    set_seed,
)
from eval_balanced_800_all_datasets import prepare_hpd_800_split
from eval_hpd_benchmark import HPD_CSV, evaluate_pairs
from run_finalized_evaclip_3loss_metanet_2loss_tta_best_of_all_v2 import attach_full3000_ae50_softmax_clean
from ablation_clean_384d_unshared_metanet import CleanMetaNet
from ablation_mos_calibrated_cosine_hadamard import mos_weighted_barlow_twins_loss
from run_pipeline_a_sequential_l10only_meanpool import (
    L10OnlyMeanPoolQFormer,
    pretokenize_split_batches,
    EVAL_STEPS,
)
from run_a3k_and_pku_800_marq_tta import build_data_dict

RES_DATA_DIR = "/home/ovais/QFormer_IQA_TTA/research_cls_vs_ret/data"
RES_OUT_DIR = "/home/ovais/QFormer_IQA_TTA/research_cls_vs_ret/results"
ALPHA_COS = 0.08
BETA_UNIV = 0.25


def compute_metrics_all(preds, gts):
    p = np.asarray(preds, dtype=np.float64)
    g = np.asarray(gts, dtype=np.float64)
    srcc, plcc = compute_srcc_plcc(p, g)
    krcc = float(kendalltau(p, g)[0])
    krcc = 0.0 if np.isnan(krcc) else krcc
    mae = float(np.mean(np.abs(p - g)))
    return round(srcc, 4), round(plcc, 4), round(krcc, 4), round(mae, 4)


def compute_ret_vector(Q, G, g_mos, mode="full_softmax", topk=5, tau=0.03, q_names=None, g_names=None):
    sim = torch.matmul(Q, G.T)  # [N, M]
    if q_names is not None and g_names is not None:
        g_map = {}
        for j, gn in enumerate(g_names):
            g_map.setdefault(str(gn), []).append(j)
        for i, qn in enumerate(q_names):
            for j in g_map.get(str(qn), ()):
                sim[i, j] = -1e4
    if mode == "full_softmax":
        w = F.softmax(sim / tau, dim=-1)
        return torch.matmul(w, g_mos)
    elif mode == "topk_softmax":
        vals, idxs = torch.topk(sim, k=topk, dim=-1)
        w = F.softmax(vals / tau, dim=-1)
        return (w * g_mos[idxs]).sum(dim=-1)
    elif mode == "topk_mean":
        _, idxs = torch.topk(sim, k=topk, dim=-1)
        return g_mos[idxs].mean(dim=-1)
    raise ValueError(mode)


def eval_hpd_pair_acc(df_pairs_hpd800, hpd_800, scores_np):
    df_hpd = hpd_800["df"]
    score_map = {
        (str(r["image_name"]), str(r["prompt"])): float(sc)
        for (_, r), sc in zip(df_hpd.iterrows(), scores_np)
    }
    return evaluate_pairs(df_pairs_hpd800, score_map)["pair_acc"]


def run_locked_tta_with_custom_ret(
    model, meta_net, d_dict, tok_batches, y_ret_4_override, device, final_step, lr=1e-3, prior_weight_s1=0.50
):
    """Runs the EXACT locked Stage-2 4-loss Query_Only episodic TTA loop with `y_ret_4_override`."""
    for p in meta_net.parameters():
        p.requires_grad_(False)
    meta_net.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    model.model.query_tokens.requires_grad_(True)

    tta_params = [model.model.query_tokens]
    q_snap = model.model.query_tokens.detach().clone()

    s1_np = d_dict["S1_pt_gen"].numpy()
    with torch.no_grad():
        w_dev, _, _, _, _, y_cos_dev = meta_net(d_dict["t_prompt"].to(device), d_dict["v_qformer"].to(device))
        w_cpu = w_dev.cpu()
        y_cos_np = y_cos_dev.cpu().numpy()

    y_ret_gated_np = (w_cpu * y_ret_4_override.cpu()).sum(dim=-1).numpy()
    y_mg4_np = (1.0 - ALPHA_COS) * y_ret_gated_np + ALPHA_COS * y_cos_np
    y_prior_np = prior_weight_s1 * s1_np + (1.0 - prior_weight_s1) * y_mg4_np

    t_prompt_all = d_dict["t_prompt"]
    y_inloop_t = torch.from_numpy(y_prior_np).float()
    pure_final_chunks = []

    for b in tok_batches:
        idxs_cpu = b["idxs"]
        img_emb = b["img_emb"].to(device, dtype=torch.float32, non_blocking=True)
        input_ids = b["input_ids"].to(device, non_blocking=True)
        mm_mask = b["mm_mask"].to(device, non_blocking=True)
        tgt_embs = b["tgt_embs"].to(device, dtype=torch.float32, non_blocking=True)
        has_emb = b["has_emb"].to(device, non_blocking=True)
        text_feat_fixed = b["text_feat_fixed"].to(device, non_blocking=True)

        w_b = w_cpu[idxs_cpu].to(device, non_blocking=True)
        y_inloop = y_inloop_t[idxs_cpu].to(device, non_blocking=True)
        tp_b = t_prompt_all[idxs_cpu].to(device, non_blocking=True)

        optimizer = torch.optim.AdamW(tta_params, lr=lr)
        for s in range(1, final_step + 1):
            optimizer.zero_grad()
            out = model.forward_cached_batch(img_emb, input_ids, mm_mask, need_l10=True, need_itc=True)
            loss_d10 = compute_weighted_aux_cosine_loss(out["pred_embs_l10"], tgt_embs, has_emb, w_b)
            mm_norm = F.normalize(out["mm_proj"], dim=-1)
            loss_itc = (1.0 - (mm_norm * text_feat_fixed).sum(dim=-1)).mean()
            loss_pri = F.mse_loss(out["pred_mm"], y_inloop.detach())
            v_qf_live = F.normalize(out["mm_mean"], dim=-1)
            _, _, _, _, _, y_cos_live = meta_net(tp_b, v_qf_live)
            loss_cos = F.mse_loss(y_cos_live, y_inloop.detach())

            loss = 1.00 * loss_d10 + 0.20 * loss_itc + 0.40 * loss_pri + 0.15 * loss_cos
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            out_end = model.forward_cached_batch(img_emb, input_ids, mm_mask, need_l10=False, need_itc=False)
            pure_final_chunks.append(out_end["pred_mm"].cpu())
            model.model.query_tokens.copy_(q_snap)

    pure_final_np = torch.cat(pure_final_chunks).numpy()
    return pure_final_np, y_ret_gated_np, y_mg4_np, y_prior_np


class DualSpaceMetaNet(nn.Module):
    """
    Section 6 Investigation: Tests separating semantic/distortion space (driving aspect gates W)
    vs perceptual-quality space (driving cosine quality signal & retrieval anchoring).
    """
    def __init__(self, extra_dim=0, hidden_dim=128, dropout=0.15, temp=0.65):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.temp = temp
        self.prompt_proj = nn.Sequential(
            nn.Linear(768, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(), nn.Dropout(dropout)
        )
        self.img_proj = nn.Sequential(
            nn.Linear(768, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(), nn.Dropout(dropout)
        )
        self.cos_scale = nn.Parameter(torch.tensor(0.80))
        self.cos_bias = nn.Parameter(torch.tensor(0.25))
        gate_in = hidden_dim * 3 + extra_dim
        self.gate_mlp = nn.Sequential(
            nn.Linear(gate_in, 48), nn.LayerNorm(48), nn.GELU(), nn.Dropout(dropout), nn.Linear(48, 4)
        )
        nn.init.normal_(self.gate_mlp[-1].weight, std=0.01)
        nn.init.zeros_(self.gate_mlp[-1].bias)

    def forward(self, t_prompt, v_qformer, z_extra=None):
        hp = self.prompt_proj(t_prompt)
        hv = self.img_proj(v_qformer)
        hp_u, hv_u = F.normalize(hp, dim=-1), F.normalize(hv, dim=-1)
        s_cos = (hp_u * hv_u).sum(dim=-1)
        y_cos = self.cos_scale * s_cos + self.cos_bias
        hp_n, hv_n = hp_u * np.sqrt(self.hidden_dim), hv_u * np.sqrt(self.hidden_dim)
        feats = [hp_n, hv_n, hp_n * hv_n]
        if z_extra is not None:
            feats.append(z_extra)
        logits = self.gate_mlp(torch.cat(feats, dim=-1)) / self.temp
        w = F.softmax(logits, dim=-1)
        return w, logits, hp, hv, s_cos, y_cos


def train_projection_alignment_metanet(train_data, val_data, gal_data, tier2_ckpts, device, mode="base"):
    """
    Trains Stage-1 MetaNet under 4 projection-space configurations strictly on EvalMI-Train (800) / Val (400):
      - `base`       : Standard 384D Q-Former gate + AE50 targets
      - `dist_cls`   : Adds frozen C_cls_head (128D) distortion features into MetaNet gate
      - `qual_space` : Adds F2_dual_qual (128D) perceptual features into MetaNet + quality retrieval
      - `dual_space` : Semantic/distortion subspace (F2_dual_sem, 128D) gates aspects W, while
                       Perceptual-Quality subspace (F2_dual_qual, 128D) provides retrieval prior
    """
    set_seed(SEED)
    # Extract 1408D ViT CLS for train/val from cached batches
    sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/research_cls_vs_ret/scripts")
    from importlib import import_module
    t2 = import_module("03_tier2_train_representations")

    def _get_vit_cls(d_sp):
        N = len(d_sp["df"])
        v = torch.zeros((N, 1408), dtype=torch.float32)
        for b in d_sp["cached_batches"]:
            v[b["idxs"]] = F.normalize(b["img_emb"][:, 0, :].float(), dim=-1)
        return v

    vit_tr = _get_vit_cls(train_data).to(device)
    vit_va = _get_vit_cls(val_data).to(device)

    f2_enc = t2.DualSpaceProjector(1408, 512, 128).to(device)
    f2_enc.load_state_dict(tier2_ckpts["F2_dual_space"])
    f2_enc.eval()
    c_enc = t2.MLPProjector(1408, 512, 128).to(device)
    c_enc.load_state_dict(tier2_ckpts["C_cls_head"])
    c_enc.eval()

    with torch.no_grad():
        z_cls_tr, z_cls_va = c_enc(vit_tr), c_enc(vit_va)
        zs_tr, zq_tr = f2_enc(vit_tr)
        zs_va, zq_va = f2_enc(vit_va)

    extra_dim = 0 if mode == "base" else 128
    mnet = DualSpaceMetaNet(extra_dim=extra_dim, hidden_dim=128, dropout=0.15, temp=0.65).to(device)
    opt = torch.optim.AdamW(mnet.parameters(), lr=1.5e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=60, eta_min=1e-5)
    rank_fn = PairwiseRankingLoss(margin=0.025)

    tp_tr, vq_tr = train_data["t_prompt"].to(device), train_data["v_qformer"].to(device)
    tp_va, vq_va = val_data["t_prompt"].to(device), val_data["v_qformer"].to(device)
    gt_tr, gt_va = train_data["gt"].to(device), val_data["gt"].numpy()
    y_asp_tr = train_data["y_ret_ae50_full"].to(device)
    y_asp_va = val_data["y_ret_ae50_full"].to(device)

    if mode in ("qual_space", "dual_space"):
        G_qual = gal_data["F2_dual_qual"].to(device)
        G_mos = gal_data["G_mos"].to(device)
        g_names = gal_data.get("G_names")
        tr_names = train_data["df"]["image_name"].astype(str).tolist()
        va_names = val_data["df"]["image_name"].astype(str).tolist()
        with torch.no_grad():
            y_ret_q_tr = compute_ret_vector(zq_tr, G_qual, G_mos, "full_softmax", tau=0.03, q_names=tr_names, g_names=g_names)
            y_ret_q_va = compute_ret_vector(zq_va, G_qual, G_mos, "full_softmax", tau=0.03, q_names=va_names, g_names=g_names)
        y_asp_tr = 0.5 * y_asp_tr + 0.5 * y_ret_q_tr.unsqueeze(-1).expand(-1, 4)
        y_asp_va = 0.5 * y_asp_va + 0.5 * y_ret_q_va.unsqueeze(-1).expand(-1, 4)

    extra_tr = None if mode == "base" else (z_cls_tr if mode == "dist_cls" else (zq_tr if mode == "qual_space" else zs_tr))
    extra_va = None if mode == "base" else (z_cls_va if mode == "dist_cls" else (zq_va if mode == "qual_space" else zs_va))

    abs_err = torch.abs(y_asp_tr - gt_tr.unsqueeze(-1))
    oracle_p = F.softmax(-(abs_err - abs_err.mean(dim=0, keepdim=True)) / 0.02, dim=-1)

    best_s, best_sd = -1.0, None
    for ep in range(1, 61):
        mnet.train()
        perm = torch.randperm(len(gt_tr), device=device)
        for i0 in range(0, len(gt_tr), 128):
            idx = perm[i0:i0 + 128]
            opt.zero_grad()
            ex = extra_tr[idx] if extra_tr is not None else None
            w, logits, hp, hv, _, y_cos = mnet(tp_tr[idx], vq_tr[idx], ex)
            y_m = 0.92 * (w * y_asp_tr[idx]).sum(dim=-1) + 0.08 * y_cos
            loss = (
                F.mse_loss(y_m, gt_tr[idx])
                + 0.50 * rank_fn(y_m, gt_tr[idx])
                + 0.35 * F.kl_div(F.log_softmax(logits, dim=-1), oracle_p[idx], reduction="batchmean")
                + 0.06 * mos_weighted_barlow_twins_loss(hp, hv, gt_tr[idx], lambda_off=0.02)
            )
            loss.backward()
            opt.step()
        sched.step()
        mnet.eval()
        with torch.no_grad():
            wv, _, _, _, _, ycv = mnet(tp_va, vq_va, extra_va)
            ymv = (0.92 * (wv * y_asp_va).sum(dim=-1) + 0.08 * ycv).cpu().numpy()
            sv, _ = compute_srcc_plcc(ymv, gt_va)
            if sv > best_s:
                best_s = sv
                best_sd = copy.deepcopy(mnet.state_dict())

    mnet.load_state_dict(best_sd)
    return mnet, c_enc, f2_enc


def main():
    t0 = time.time()
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Tier 3 MARQ-TTA Integration] device={device}", flush=True)

    # 1. Load Locked Checkpoints & Embeddings
    emb_evalmi = torch.load(EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    emb_cross = torch.load(CROSS_EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    a3k_dir = "/home/ovais/QFormer_IQA_TTA/dataset/a3k_800"
    a3k_emb = torch.load(os.path.join(a3k_dir, "a3k_800_ae50_embeddings.pt"), map_location="cpu", weights_only=False)
    merged_emb = {**emb_evalmi, **emb_cross, **a3k_emb}
    galleries = torch.load(GALLERY_CACHE_PT, map_location=device, weights_only=False)

    bundle = torch.load(EVALMI_METAGATE_BUNDLE_PT, map_location="cpu", weights_only=False)
    aghi_800 = bundle["aghi_data"]
    a20k_1320 = bundle["a20k_data"]
    qeval_500 = bundle["qeval_data"]

    df_a3k_pt1 = pd.read_csv(os.path.join(a3k_dir, "a3k_800_PT1_normalized.csv"))
    df_a3k_pt1["gen_answer"] = df_a3k_pt1["pt1_gen_answer"]
    df_a3k_pt1 = load_per_aspect_desc_df(df_a3k_pt1, "/home/ovais/QFormer_IQA_TTA/checkpoints/cross_dataset_4desc/A3K_800_4desc.csv")
    a3k_800 = build_data_dict(df_a3k_pt1, os.path.join(a3k_dir, "images"), os.path.join(a3k_dir, "a3k_800_vit_cache.pt"), a3k_emb, device)

    hpd_full = torch.load(HPD_FEATURES_CACHE_PT, map_location="cpu", weights_only=False)
    df_pairs_full = pd.read_csv(HPD_CSV)
    df_pairs_full.columns = df_pairs_full.columns.str.strip()
    hpd_800, df_pairs_hpd800 = prepare_hpd_800_split(hpd_full, df_pairs_full, seed=SEED)

    splits = [
        ("AGHI-QA (800)", "aghi_800", aghi_800, 25, "srcc"),
        ("AGIQA-20K (1320)", "a20k_1320", a20k_1320, 25, "srcc"),
        ("AGIQA-3K (800)", "a3k_800", a3k_800, 20, "srcc"),
        ("Q-Eval-Sub (500)", "qeval_500", qeval_500, 25, "srcc"),
        ("HPDv2 (800)", "hpd_800", hpd_800, 15, "pair_acc"),
    ]

    qf_model = L10OnlyMeanPoolQFormer(device=device, tap_deep=10).to(device)
    qf_model.load_state_dict(torch.load(os.path.join(LOCKED_CKPT_DIR, "qformer_l10only_meanpool_seq.pth"), map_location=device, weights_only=False))
    qf_model.eval()

    meta_net = CleanMetaNet(use_shared=False, use_cos_in_gate=False, hidden_dim=128, dropout=0.15, temp=0.65).to(device)
    meta_net.load_state_dict(torch.load(os.path.join(LOCKED_CKPT_DIR, "metanet_clean_pureret_with_ycos_384d.pth"), map_location=device, weights_only=False))
    meta_net.eval()

    # Load precomputed Tier 2 learned retrieval embeddings
    t2_emb = torch.load(os.path.join(RES_DATA_DIR, "tier2_learned_eval_embeddings.pt"), map_location="cpu", weights_only=False)
    gal_pack = torch.load(os.path.join(RES_DATA_DIR, "split_evalmi_gal3000.pt"), map_location="cpu", weights_only=False)
    G_mos = gal_pack["gt"].float().to(device)
    gal_data = {**t2_emb["gal"], "G_mos": G_mos, "G_names": [str(x) for x in gal_pack["image_name"]]}

    # Pre-tokenize and extract baseline Stage 1 features for all 5 splits
    tok_cache = {}
    for _, sp_key, d_sp, _, _ in splits:
        tok_batches = pretokenize_split_batches(qf_model, d_sp)
        prompts_all = d_sp["df"]["prompt"].fillna("").astype(str).tolist()
        gen_all = d_sp["df"]["gen_answer"].fillna("").astype(str).tolist()
        qdesc_all = d_sp["df"]["quality_desc"].fillna("").astype(str).tolist()
        t_prompt_cls, _, _ = qf_model.encode_text_batch(prompts_all)
        _, _, pt_gen = qf_model.encode_text_batch(gen_all)
        _, tfeat_qdesc, _ = qf_model.encode_text_batch(qdesc_all)

        N = len(d_sp["df"])
        pred_zs = torch.zeros(N, dtype=torch.float32)
        v_qformer = torch.zeros((N, 768), dtype=torch.float32)
        with torch.no_grad():
            for b in tok_batches:
                idxs = b["idxs"]
                # Stage batch tensors directly on GPU (~6 GB total across 5 splits; 32 GB V100) for exact FP32 speed
                b["img_emb"] = b["img_emb"].to(device, dtype=torch.float32)
                b["input_ids"] = b["input_ids"].to(device)
                b["mm_mask"] = b["mm_mask"].to(device)
                b["tgt_embs"] = b["tgt_embs"].to(device, dtype=torch.float32)
                b["has_emb"] = b["has_emb"].to(device)
                out = qf_model.forward_cached_batch(
                    b["img_emb"],
                    b["input_ids"],
                    b["mm_mask"],
                    need_l10=False, need_itc=False
                )
                pred_zs[idxs] = out["pred_mm"].cpu()
                v_qformer[idxs] = F.normalize(out["mm_mean"], dim=-1).cpu()
                b["pred_zs"] = out["pred_mm"].cpu()
                b["text_feat_fixed"] = tfeat_qdesc[idxs]

        d_sp["pred_zs"] = pred_zs
        d_sp["v_qformer"] = v_qformer
        d_sp["t_prompt"] = t_prompt_cls.cpu()
        d_sp["S1_pt_gen"] = pt_gen.cpu()
        attach_full3000_ae50_softmax_clean(d_sp, merged_emb, galleries, device, tau_g=0.03, mask_self=False)
        tok_cache[sp_key] = tok_batches

    # =========================================================================
    # PART A: MARQ-TTA Retrieval Variants Comparison
    # =========================================================================
    print("\n=== [Part A] MARQ-TTA Controlled Retrieval Variants Across 5 Benchmarks ===", flush=True)
    variants = [
        ("Baseline_AE50", None, "full_softmax", 0, 0.0),
        ("VarA_EVACLIP_1024", "v_eva_1024", "full_softmax", 0, 0.0),
        ("VarB_ViT_Penult1408", "v_vit_cls_1408", "full_softmax", 0, 0.0),
        ("VarC_Cls_Head", "C_cls_head", "full_softmax", 0, 0.0),
        ("VarD_Sev_MOS", "D_sev_mos", "full_softmax", 0, 0.0),
        ("VarE1_MOS_Naive", "E1_mos_naive", "full_softmax", 0, 0.0),
        ("VarE2_MOS_Deconf", "E2_eps03_m25", "full_softmax", 0, 0.0),
        ("VarE3_MOS_Rich2816", "E3_mos_rich2816", "full_softmax", 0, 0.0),
        ("VarF1_Joint_Shared", "F1_joint_shared", "full_softmax", 0, 0.0),
        ("VarF2_Dual_Qual", "F2_dual_qual", "full_softmax", 0, 0.0),
        # Hybrid AE-50 + Visual Retrieval
        ("Hybrid_AE50_plus_E2", "E2_eps03_m25", "full_softmax", 0, 0.5),
        ("Hybrid_AE50_plus_F2Qual", "F2_dual_qual", "full_softmax", 0, 0.5),
        # Top-5 Softmax & Top-5 Mean Ablations on Best Visual Retrieval
        ("VarE2_Top5_Softmax", "E2_eps03_m25", "topk_softmax", 5, 0.0),
        ("VarE2_Top5_Mean", "E2_eps03_m25", "topk_mean", 5, 0.0),
    ]

    part_a_rows = []
    for var_name, emb_key, ret_mode, topk, ae50_w in variants:
        print(f"\n--- Running `{var_name}` ---", flush=True)
        for ds_label, sp_key, d_sp, final_step, metric_mode in splits:
            if emb_key is None:
                y_ret_4 = d_sp["y_ret_ae50_full"].clone()
            else:
                Q = t2_emb["eval"][sp_key][emb_key].to(device)
                G = t2_emb["gal"][emb_key].to(device)
                y_ret_1d = compute_ret_vector(Q, G, G_mos, mode=ret_mode, topk=topk, tau=0.03).cpu()
                y_vis_4 = y_ret_1d.unsqueeze(-1).expand(-1, 4)
                if ae50_w > 0.0:
                    y_ret_4 = ae50_w * d_sp["y_ret_ae50_full"].cpu() + (1.0 - ae50_w) * y_vis_4
                else:
                    y_ret_4 = y_vis_4

            pure_final, y_mg4, y_prior, = None, None, None
            pure_final, y_ret_gated, y_mg4, y_prior = run_locked_tta_with_custom_ret(
                qf_model, meta_net, d_sp, tok_cache[sp_key], y_ret_4, device, final_step=final_step, lr=1e-3
            )
            zs_np = d_sp["pred_zs"].numpy()
            gt_np = d_sp["gt"].numpy()
            s00_np = (1.0 - BETA_UNIV) * zs_np + BETA_UNIV * y_prior
            fin_np = (1.0 - BETA_UNIV) * pure_final + BETA_UNIV * y_prior

            if metric_mode == "srcc":
                zs_s, zs_p, zs_k, zs_m = compute_metrics_all(zs_np, gt_np)
                ret_s, _, _, ret_m = compute_metrics_all(y_ret_gated, gt_np)
                pri_s, _, _, _ = compute_metrics_all(y_prior, gt_np)
                s0_s, s0_p, _, _ = compute_metrics_all(s00_np, gt_np)
                pur_s, pur_p, _, _ = compute_metrics_all(pure_final, gt_np)
                fin_s, fin_p, fin_k, fin_m = compute_metrics_all(fin_np, gt_np)
                row = {
                    "variant": var_name, "dataset": ds_label, "step": final_step,
                    "ret_srcc": ret_s, "ret_mae": ret_m, "prior_srcc": pri_s,
                    "zs_srcc": zs_s, "zs_plcc": zs_p,
                    "step0_srcc": s0_s, "step0_plcc": s0_p,
                    "pure_tta_srcc": pur_s, "pure_tta_plcc": pur_p,
                    "final_srcc": fin_s, "final_plcc": fin_p, "final_krcc": fin_k, "final_mae": fin_m,
                    "delta_vs_zs": round(fin_s - zs_s, 4),
                    "delta_pure_vs_zs": round(pur_s - zs_s, 4),
                    "hpd_pair_acc": np.nan,
                }
                print(f"  {ds_label:<18s} | Ret={ret_s:.4f} Prior={pri_s:.4f} | ZS={zs_s:.4f} -> Pure={pur_s:.4f} -> Final={fin_s:.4f}/{fin_p:.4f} (dZS={row['delta_vs_zs']:+.4f})", flush=True)
            else:
                zs_acc = round(eval_hpd_pair_acc(df_pairs_hpd800, d_sp, zs_np), 2)
                ret_acc = round(eval_hpd_pair_acc(df_pairs_hpd800, d_sp, y_ret_gated), 2)
                pri_acc = round(eval_hpd_pair_acc(df_pairs_hpd800, d_sp, y_prior), 2)
                s0_acc = round(eval_hpd_pair_acc(df_pairs_hpd800, d_sp, s00_np), 2)
                pur_acc = round(eval_hpd_pair_acc(df_pairs_hpd800, d_sp, pure_final), 2)
                fin_acc = round(eval_hpd_pair_acc(df_pairs_hpd800, d_sp, fin_np), 2)
                fin_s, fin_p, fin_k, fin_m = compute_metrics_all(fin_np, gt_np)
                row = {
                    "variant": var_name, "dataset": ds_label, "step": final_step,
                    "ret_srcc": ret_acc, "ret_mae": np.nan, "prior_srcc": pri_acc,
                    "zs_srcc": zs_acc, "zs_plcc": np.nan,
                    "step0_srcc": s0_acc, "step0_plcc": np.nan,
                    "pure_tta_srcc": pur_acc, "pure_tta_plcc": np.nan,
                    "final_srcc": fin_s, "final_plcc": fin_p, "final_krcc": fin_k, "final_mae": fin_m,
                    "delta_vs_zs": round(fin_acc - zs_acc, 2),
                    "delta_pure_vs_zs": round(pur_acc - zs_acc, 2),
                    "hpd_pair_acc": fin_acc,
                }
                print(f"  {ds_label:<18s} | RetAcc={ret_acc:.2f}% PriorAcc={pri_acc:.2f}% | ZS={zs_acc:.2f}% -> Pure={pur_acc:.2f}% -> Final={fin_acc:.2f}% ({row['delta_vs_zs']:+.2f}%)", flush=True)
            part_a_rows.append(row)
        pd.DataFrame(part_a_rows).to_csv(os.path.join(RES_OUT_DIR, "tier3_partA_marqtta_retrieval.csv"), index=False)

    df_a = pd.DataFrame(part_a_rows)
    df_a.to_csv(os.path.join(RES_OUT_DIR, "tier3_partA_marqtta_retrieval.csv"), index=False)

    # =========================================================================
    # PART B: Projection-Space Alignment Investigation (Section 6)
    # =========================================================================
    print("\n=== [Part B] Projection-Space Alignment Investigation ===", flush=True)
    # Refresh train_data (800) and val_data (400) with Seq Q-Former features cleanly
    train_data = bundle["train_data"]
    val_data = bundle["val_data"]
    for sp_tr in (train_data, val_data):
        tok_tr = pretokenize_split_batches(qf_model, sp_tr)
        tcls_tr, _, _ = qf_model.encode_text_batch(sp_tr["df"]["prompt"].fillna("").astype(str).tolist())
        _, _, ptg_tr = qf_model.encode_text_batch(sp_tr["df"]["gen_answer"].fillna("").astype(str).tolist())
        N_s = len(sp_tr["df"])
        vq_s = torch.zeros((N_s, 768), dtype=torch.float32)
        with torch.no_grad():
            for b in tok_tr:
                out = qf_model.forward_cached_batch(
                    b["img_emb"].to(device, dtype=torch.float32), b["input_ids"].to(device), b["mm_mask"].to(device),
                    need_l10=False, need_itc=False
                )
                vq_s[b["idxs"]] = F.normalize(out["mm_mean"], dim=-1).cpu()
        sp_tr["t_prompt"] = tcls_tr.cpu()
        sp_tr["v_qformer"] = vq_s
        sp_tr["S1_pt_gen"] = ptg_tr.cpu()
        attach_full3000_ae50_softmax_clean(sp_tr, merged_emb, galleries, device, tau_g=0.03, mask_self=(sp_tr is train_data))

    tier2_ckpts = torch.load(
        "/home/ovais/QFormer_IQA_TTA/research_cls_vs_ret/checkpoints/tier2_learned_projectors.pt",
        map_location="cpu", weights_only=False
    )

    part_b_rows = []
    for align_mode in ("base", "dist_cls", "qual_space", "dual_space"):
        mnet, c_enc, f2_enc = train_projection_alignment_metanet(train_data, val_data, gal_data, tier2_ckpts, device, mode=align_mode)
        mnet.eval()
        print(f"\n--- Alignment Mode: `{align_mode}` ---", flush=True)
        for ds_label, sp_key, d_sp, final_step, metric_mode in splits:
            if align_mode == "base":
                z_ex = None
                y_ret_4 = d_sp["y_ret_ae50_full"].cpu()
            elif align_mode == "dist_cls":
                z_ex = t2_emb["eval"][sp_key]["C_cls_head"].to(device)
                y_ret_4 = d_sp["y_ret_ae50_full"].cpu()
            elif align_mode in ("qual_space", "dual_space"):
                z_q = t2_emb["eval"][sp_key]["F2_dual_qual"].to(device)
                z_ex = z_q if align_mode == "qual_space" else t2_emb["eval"][sp_key]["F2_dual_sem"].to(device)
                y_ret_q = compute_ret_vector(z_q, gal_data["F2_dual_qual"].to(device), G_mos, "full_softmax", tau=0.03).cpu()
                y_ret_4 = 0.5 * d_sp["y_ret_ae50_full"].cpu() + 0.5 * y_ret_q.unsqueeze(-1).expand(-1, 4)

            # Evaluate Stage 1 prior & run Stage 2 TTA using `mnet` wrapped to match 2-arg call or fixed extra
            class _WrappedMN(nn.Module):
                def __init__(self, mn, ex):
                    super().__init__()
                    self.mn = mn; self.ex = ex
                def forward(self, tp, vq):
                    return self.mn(tp, vq, self.ex)

            # During live Stage 2 TTA, extra visual embedding stays fixed from frozen ViT; `tp, vq_live` updates
            w_mn = _WrappedMN(mnet, z_ex)
            # Inside batch loop pass sliced z_ex cleanly: run quick custom loop mirroring run_locked_tta_with_custom_ret
            for p in qf_model.parameters():
                p.requires_grad_(False)
            qf_model.model.query_tokens.requires_grad_(True)
            q_snap = qf_model.model.query_tokens.detach().clone()

            with torch.no_grad():
                w_dev, _, _, _, _, y_cos_dev = mnet(d_sp["t_prompt"].to(device), d_sp["v_qformer"].to(device), z_ex)
                w_cpu = w_dev.cpu()
                y_cos_np = y_cos_dev.cpu().numpy()
            y_mg4 = (1.0 - ALPHA_COS) * (w_cpu * y_ret_4).sum(dim=-1).numpy() + ALPHA_COS * y_cos_np
            y_prior = 0.50 * d_sp["S1_pt_gen"].numpy() + 0.50 * y_mg4

            pure_chunks = []
            for b in tok_cache[sp_key]:
                idxs = b["idxs"]
                img_emb = b["img_emb"].to(device, dtype=torch.float32)
                input_ids = b["input_ids"].to(device)
                mm_mask = b["mm_mask"].to(device)
                tgt_embs = b["tgt_embs"].to(device, dtype=torch.float32)
                has_emb = b["has_emb"].to(device)
                tf_fix = b["text_feat_fixed"].to(device)
                w_b = w_cpu[idxs].to(device)
                y_in = torch.from_numpy(y_prior).float()[idxs].to(device)
                tp_b = d_sp["t_prompt"][idxs].to(device)
                ex_b = z_ex[idxs] if z_ex is not None else None

                opt_q = torch.optim.AdamW([qf_model.model.query_tokens], lr=1e-3)
                for _ in range(final_step):
                    opt_q.zero_grad()
                    out = qf_model.forward_cached_batch(img_emb, input_ids, mm_mask, need_l10=True, need_itc=True)
                    ld10 = compute_weighted_aux_cosine_loss(out["pred_embs_l10"], tgt_embs, has_emb, w_b)
                    litc = (1.0 - (F.normalize(out["mm_proj"], dim=-1) * tf_fix).sum(dim=-1)).mean()
                    lpri = F.mse_loss(out["pred_mm"], y_in.detach())
                    v_live = F.normalize(out["mm_mean"], dim=-1)
                    _, _, _, _, _, ycl = mnet(tp_b, v_live, ex_b)
                    lcos = F.mse_loss(ycl, y_in.detach())
                    loss = 1.00 * ld10 + 0.20 * litc + 0.40 * lpri + 0.15 * lcos
                    loss.backward()
                    opt_q.step()
                with torch.no_grad():
                    pure_chunks.append(qf_model.forward_cached_batch(img_emb, input_ids, mm_mask, need_l10=False, need_itc=False)["pred_mm"].cpu())
                    qf_model.model.query_tokens.copy_(q_snap)

            pure_np = torch.cat(pure_chunks).numpy()
            fin_np = (1.0 - BETA_UNIV) * pure_np + BETA_UNIV * y_prior
            gt_np = d_sp["gt"].numpy()
            zs_np = d_sp["pred_zs"].numpy()
            if metric_mode == "srcc":
                zs_s, _, _, _ = compute_metrics_all(zs_np, gt_np)
                pur_s, _, _, _ = compute_metrics_all(pure_np, gt_np)
                fin_s, fin_p, fin_k, fin_m = compute_metrics_all(fin_np, gt_np)
                mg4_s, _, _, _ = compute_metrics_all(y_mg4, gt_np)
                part_b_rows.append({
                    "align_mode": align_mode, "dataset": ds_label, "mg4_srcc": mg4_s,
                    "pure_tta_srcc": pur_s, "final_srcc": fin_s, "final_plcc": fin_p, "final_krcc": fin_k, "final_mae": fin_m,
                    "delta_vs_zs": round(fin_s - zs_s, 4), "hpd_pair_acc": np.nan,
                })
                print(f"  {ds_label:<18s} | MG4={mg4_s:.4f} | Pure={pur_s:.4f} | Final={fin_s:.4f}/{fin_p:.4f} (dZS={fin_s-zs_s:+.4f})", flush=True)
            else:
                zs_acc = round(eval_hpd_pair_acc(df_pairs_hpd800, d_sp, zs_np), 2)
                pur_acc = round(eval_hpd_pair_acc(df_pairs_hpd800, d_sp, pure_np), 2)
                fin_acc = round(eval_hpd_pair_acc(df_pairs_hpd800, d_sp, fin_np), 2)
                mg4_acc = round(eval_hpd_pair_acc(df_pairs_hpd800, d_sp, y_mg4), 2)
                part_b_rows.append({
                    "align_mode": align_mode, "dataset": ds_label, "mg4_srcc": mg4_acc,
                    "pure_tta_srcc": pur_acc, "final_srcc": np.nan, "final_plcc": np.nan, "final_krcc": np.nan, "final_mae": np.nan,
                    "delta_vs_zs": round(fin_acc - zs_acc, 2), "hpd_pair_acc": fin_acc,
                })
                print(f"  {ds_label:<18s} | MG4Acc={mg4_acc:.2f}% | Pure={pur_acc:.2f}% | Final={fin_acc:.2f}% ({fin_acc-zs_acc:+.2f}%)", flush=True)
        pd.DataFrame(part_b_rows).to_csv(os.path.join(RES_OUT_DIR, "tier3_partB_projection_alignment.csv"), index=False)

    pd.DataFrame(part_b_rows).to_csv(os.path.join(RES_OUT_DIR, "tier3_partB_projection_alignment.csv"), index=False)
    print(f"\nTIER 3 COMPLETE in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
