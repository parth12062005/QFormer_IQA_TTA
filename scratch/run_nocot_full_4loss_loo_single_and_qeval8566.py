#!/home/ovais/miniconda/envs/qwen_vl/bin/python
"""
100% Non-CoT End-to-End Ablation Suite (`Non-CoT Layer-10 Q-Former + Non-CoT Qwen3-VL-8B Descriptions + Non-CoT SAE-50`)
+ Parallel Zero-Shot Benchmark on Full `Q-Eval-Full (8,566)` Test Set
========================================================================================================================
Deliverables:
  1. Zero-Shot Benchmark on `Q-Eval-Full (8,566)` (plus `EvalMI-Val (800)`, `AGHI-QA (800)`, `AGIQA-20K (1,320)`,
     `AGIQA-20K (800)`, `Q-Eval (800)`):
     - CoT Layer-10 Q-Former (`linear50_attnpool_layer10_seed42/best_layer10.pth`)
     - Non-CoT Layer-10 Q-Former (`linear50_nocot_qwen3vl_attnpool_layer10_seed42/best_layer10.pth`)

  2. Stage-1 `CleanMetaNet` 4-Loss LOO & One-Loss-Only Ablation (9 Variants on Non-CoT Representations):
     L_Stage1 = w_mse * L_MSE + w_rank * L_Rank + w_kl * L_KL + w_mbt * L_MOS_BT
       00_Stage1_Full_4Loss     : (1.00, 0.50, 0.35, 0.06)
       01_Stage1_LOO_NoMSE      : (0.00, 0.50, 0.35, 0.06)
       02_Stage1_LOO_NoRank     : (1.00, 0.00, 0.35, 0.06)
       03_Stage1_LOO_NoKL       : (1.00, 0.50, 0.00, 0.06)
       04_Stage1_LOO_NoMOSBT    : (1.00, 0.50, 0.35, 0.00)
       05_Stage1_Only_MSE       : (1.00, 0.00, 0.00, 0.00)
       06_Stage1_Only_Rank      : (0.00, 0.50, 0.00, 0.00)
       07_Stage1_Only_KL        : (0.00, 0.00, 0.35, 0.00)
       08_Stage1_Only_MOSBT     : (0.00, 0.00, 0.00, 0.06)

  3. Stage-2 `Query_Only` Episodic TTA Ablation (10 Variants across `AGHI-QA (800)`, `AGIQA-20K (800)`, `Q-Eval (800)`):
     L_TTA(Q) = w_d10 * L_Desc50(Q; w_i) + w_itc * L_ITC(Q) + w_pri * L_PriorMSE(Q) + w_cos * L_Cos128(Q)
       00_Full_4Loss            : (1.00, 0.20, 0.40, 0.15)  [All 4 Losses]
       01_LOO_NoDesc50          : (0.00, 0.20, 0.40, 0.15)  [Leave-One-Out: w/o Desc50]
       02_LOO_NoITC             : (1.00, 0.00, 0.40, 0.15)  [Leave-One-Out: w/o ITC]
       03_LOO_NoPriorMSE        : (1.00, 0.20, 0.00, 0.15)  [Leave-One-Out: w/o PriorMSE]
       04_LOO_NoCos128          : (1.00, 0.20, 0.40, 0.00)  [Leave-One-Out: w/o Cos128]
       05_Only_Desc50           : (1.00, 0.00, 0.00, 0.00)  [One-Loss-Only: Desc50]
       06_Only_ITC              : (0.00, 0.20, 0.00, 0.00)  [One-Loss-Only: ITC]
       07_Only_PriorMSE         : (0.00, 0.00, 0.40, 0.00)  [One-Loss-Only: PriorMSE]
       08_Only_Cos128           : (0.00, 0.00, 0.00, 0.15)  [One-Loss-Only: Cos128]
       09_Desc50_Plus_Cos128    : (1.00, 0.00, 0.00, 0.15)  [Requested Pair: Desc50 + Cos128]
"""

import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import sys
import json
import time
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr, pearsonr
from lavis.models import load_model_and_preprocess

sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/scratch")
from train_qformer_best_of_all_v2 import PairwiseRankingLoss
from train_eval_4aspect_metagate import (
    ASPECT_COLS,
    compute_weighted_aux_cosine_loss,
)
from ablation_mos_calibrated_cosine_hadamard import mos_weighted_barlow_twins_loss
from ablation_clean_384d_unshared_metanet import CleanMetaNet

# ==============================================================================
# PATHS & CONSTANTS
# ==============================================================================
SEED = 42
ALPHA_COS = 0.08
BETA_UNIV = 0.25
REPORT_STEPS = (0, 1, 5, 10, 15, 20, 25)
EVA_CLIP_DIM = 50
QFORMER_DIM = 768

COT_L10_CKPT = "/home/ovais/QFormer_IQA_TTA/checkpoints/linear50_attnpool_layer10_seed42/best_layer10.pth"
NOCOT_DIR = "/home/ovais/QFormer_IQA_TTA/checkpoints/linear50_nocot_qwen3vl_attnpool_layer10_seed42"
NOCOT_L10_CKPT = f"{NOCOT_DIR}/best_layer10.pth"
NOCOT_EVALMI_EMB_PT = f"{NOCOT_DIR}/evalmi_32k_nocot_qwen3vl_linear50_embeddings.pt"
NOCOT_EVALMI_CSV = "/home/ovais/QFormer_IQA_TTA/checkpoints/evalmi_train_32k_zero_cot/evalmi_train_32k_prompted_Qwen3-VL-8B.csv"

NOCOT_CROSS_DIR = "/home/ovais/QFormer_IQA_TTA/checkpoints/cross_dataset_4desc_nocot"
NOCOT_CROSS_EMB_PT = f"{NOCOT_CROSS_DIR}/cross_datasets_800each_nocot_linear50.pt"
AGHI_NOCOT_CSV = f"{NOCOT_CROSS_DIR}/AGHI-QA_800_nocot_4desc.csv"
A20K_NOCOT_CSV = f"{NOCOT_CROSS_DIR}/A20K_800_nocot_4desc.csv"
QEVAL_NOCOT_CSV = f"{NOCOT_CROSS_DIR}/Q-Eval_800_nocot_4desc.csv"

GALLERY_CACHE_PT = "/home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/galleries_4aspect_3000.pt"
EVALMI_METAGATE_BUNDLE_PT = "/home/ovais/QFormer_IQA_TTA/scratch/evalmi_cross_metagate_bundle.pt"
CROSS_VIT_CACHE_PT = "/home/ovais/QFormer_IQA_TTA/scratch/cross3_vit_cache.pt"
QEVAL_FULL_CACHE_PT = "/home/ovais/QFormer_IQA_TTA/scratch/qeval_full_8566_metagate_features.pt"
EVALMI_VAL800_CACHE_PT = "/home/ovais/QFormer_IQA_TTA/scratch/evalmi_val_800_metagate_features.pt"

ABL_OUT_DIR = f"{NOCOT_DIR}/ablation_nocot_4loss_loo_single"
os.makedirs(ABL_OUT_DIR, exist_ok=True)

STAGE1_VARIANTS = [
    ("00_Stage1_Full_4Loss",   1.00, 0.50, 0.35, 0.06),
    ("01_Stage1_LOO_NoMSE",    0.00, 0.50, 0.35, 0.06),
    ("02_Stage1_LOO_NoRank",   1.00, 0.00, 0.35, 0.06),
    ("03_Stage1_LOO_NoKL",     1.00, 0.50, 0.00, 0.06),
    ("04_Stage1_LOO_NoMOSBT",  1.00, 0.50, 0.35, 0.00),
    ("05_Stage1_Only_MSE",     1.00, 0.00, 0.00, 0.00),
    ("06_Stage1_Only_Rank",    0.00, 0.50, 0.00, 0.00),
    ("07_Stage1_Only_KL",      0.00, 0.00, 0.35, 0.00),
    ("08_Stage1_Only_MOSBT",   0.00, 0.00, 0.00, 0.06),
]

STAGE2_VARIANTS = [
    ("00_Full_4Loss",         1.00, 0.20, 0.40, 0.15),
    ("01_LOO_NoDesc50",       0.00, 0.20, 0.40, 0.15),
    ("02_LOO_NoITC",          1.00, 0.00, 0.40, 0.15),
    ("03_LOO_NoPriorMSE",     1.00, 0.20, 0.00, 0.15),
    ("04_LOO_NoCos128",       1.00, 0.20, 0.40, 0.00),
    ("05_Only_Desc50",        1.00, 0.00, 0.00, 0.00),
    ("06_Only_ITC",           0.00, 0.20, 0.00, 0.00),
    ("07_Only_PriorMSE",      0.00, 0.00, 0.40, 0.00),
    ("08_Only_Cos128",        0.00, 0.00, 0.00, 0.15),
    ("09_Desc50_Plus_Cos128", 1.00, 0.00, 0.00, 0.15),
]


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_srcc_plcc(preds, gts):
    preds = np.asarray(preds, dtype=np.float64)
    gts = np.asarray(gts, dtype=np.float64)
    if len(preds) < 2 or np.std(preds) < 1e-12 or np.std(gts) < 1e-12:
        return 0.0, 0.0
    srcc, _ = spearmanr(preds, gts)
    plcc, _ = pearsonr(preds, gts)
    return float(0.0 if np.isnan(srcc) else srcc), float(0.0 if np.isnan(plcc) else plcc)


# ==============================================================================
# LAYER-10 TAPPED Q-FORMER WRAPPER (Matches `qformer_4desc_layer10.py` + Cached Batch API)
# ==============================================================================
class Regressor(nn.Module):
    def __init__(self, in_dim, hid_dim, out_dim=1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hid_dim), nn.ReLU(), nn.Linear(hid_dim, out_dim))

    def forward(self, x):
        return self.net(x)


class SharedAttentionDescriptionHeads(nn.Module):
    def __init__(self, in_dim=QFORMER_DIM, out_dim=EVA_CLIP_DIM, num_heads=8):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(1, 4, in_dim))
        self.mha = nn.MultiheadAttention(embed_dim=in_dim, num_heads=num_heads, batch_first=True)
        self.head_technical = nn.Linear(in_dim, out_dim)
        self.head_aesthetics = nn.Linear(in_dim, out_dim)
        self.head_naturalness = nn.Linear(in_dim, out_dim)
        self.head_defects = nn.Linear(in_dim, out_dim)

    def forward(self, x):
        q = self.queries.expand(x.size(0), -1, -1)
        attn_out, _ = self.mha(query=q, key=x, value=x)
        return torch.stack(
            [
                self.head_technical(attn_out[:, 0, :]),
                self.head_aesthetics(attn_out[:, 1, :]),
                self.head_naturalness(attn_out[:, 2, :]),
                self.head_defects(attn_out[:, 3, :]),
            ],
            dim=1,
        )


class LightweightLayer10TappedQFormer(nn.Module):
    """
    Wraps `best_layer10.pth` (`qformer_4desc_layer10.py` architecture) without the heavy ViT-g/14
    visual encoder in VRAM, exposing the exact `encode_text_batch` and `forward_cached_batch`
    interface required by Stage-1 `CleanMetaNet` and Stage-2 `Query_Only` Episodic TTA.
    """

    def __init__(self, device, tap_layer=10):
        super().__init__()
        model, _, _ = load_model_and_preprocess(
            name="blip2_feature_extractor",
            model_type="pretrain",
            is_eval=True,
            device="cpu",
        )
        if hasattr(model, "visual_encoder"):
            del model.visual_encoder
        if hasattr(model, "ln_vision"):
            del model.ln_vision
        self.model = model.to(device)
        self.device = device
        self.tap_layer = tap_layer
        self._inter_deep = None
        self.model.Qformer.bert.encoder.layer[tap_layer - 1].register_forward_hook(self._hook_deep)

        text_dim = getattr(self.model.text_proj, "out_features", 256)
        self.regressor_mm = Regressor(QFORMER_DIM, 256, 1).to(device)
        self.regressor_text = Regressor(text_dim, 128, 1).to(device)
        self.desc_heads_l10 = SharedAttentionDescriptionHeads(QFORMER_DIM, EVA_CLIP_DIM, num_heads=8).to(device)

    def _hook_deep(self, module, inp, out):
        self._inter_deep = out[0]

    def load_layer10_ckpt(self, ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        self.model.Qformer.load_state_dict(ckpt["qformer.Qformer"])
        with torch.no_grad():
            self.model.query_tokens.copy_(ckpt["query_tokens"].to(self.device))
        self.model.text_proj.load_state_dict(ckpt["text_proj"])
        self.regressor_mm.load_state_dict(ckpt["regressor_mm"])
        self.regressor_text.load_state_dict(ckpt["regressor_text"])
        self.desc_heads_l10.load_state_dict(ckpt["desc_heads"])
        self.eval()

    @torch.no_grad()
    def encode_text_batch(self, texts, batch_size=256):
        tcls_list, tfeat_list, pred_list = [], [], []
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
            pt = self.regressor_text(tproj_raw).squeeze(-1)
            tcls_list.append(tcls)
            tfeat_list.append(tfeat)
            pred_list.append(pt)
        return torch.cat(tcls_list, dim=0), torch.cat(tfeat_list, dim=0), torch.cat(pred_list, dim=0)

    def forward_cached_batch(self, img_emb, input_ids, mm_mask, need_l10=True, need_itc=False):
        B = img_emb.size(0)
        img_atts = torch.ones(img_emb.size()[:-1], dtype=torch.long, device=self.device)
        query_tokens = self.model.query_tokens.expand(B, -1, -1)

        mm_out = self.model.Qformer.bert(
            input_ids,
            query_embeds=query_tokens,
            attention_mask=mm_mask,
            encoder_hidden_states=img_emb,
            encoder_attention_mask=img_atts,
            return_dict=True,
        )
        n_q = query_tokens.size(1)
        mm_q = mm_out.last_hidden_state[:, :n_q, :].float()
        mm_mean = mm_q.mean(dim=1)
        pred_mm = self.regressor_mm(mm_mean).squeeze(-1)

        mm_proj = self.model.text_proj(mm_mean).float() if need_itc else None
        pred_embs_l10 = None
        if need_l10:
            inter_q10 = self._inter_deep[:, :n_q, :].float()
            pred_embs_l10 = self.desc_heads_l10(inter_q10)

        return {
            "pred_mm": pred_mm,
            "mm_mean": mm_mean,
            "mm_proj": mm_proj,
            "pred_embs_l10": pred_embs_l10,
        }


# ==============================================================================
# PART 0: ZERO-SHOT BENCHMARK ON FULL Q-EVAL (8,566) & ALL TEST CACHES
# ==============================================================================
@torch.no_grad()
def evaluate_cached_bundle_zeroshot(model, d_dict, device):
    model.eval()
    N = len(d_dict["df"])
    preds = torch.zeros(N, dtype=torch.float32)
    for b in d_dict["cached_batches"]:
        idxs = b["idxs"]
        img_emb = b["img_emb"].to(device, dtype=torch.float32, non_blocking=True)
        prompts = [str(p) if p is not None else "" for p in b["prompts"]]
        tok_p = model.model.tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=128).to(device)
        B = len(prompts)
        q_atts = torch.ones((B, 32), dtype=torch.long, device=device)
        mm_mask = torch.cat([q_atts, tok_p.attention_mask], dim=1)
        out = model.forward_cached_batch(img_emb, tok_p.input_ids, mm_mask, need_l10=False, need_itc=False)
        preds[idxs] = out["pred_mm"].cpu()
    gt_np = d_dict["gt"].numpy()
    srcc, plcc = compute_srcc_plcc(preds.numpy(), gt_np)
    return srcc, plcc, preds.numpy()


def run_part0_zeroshot_qeval8566_and_all(model_cot, model_nocot, bundle, cross_vit_cache, device):
    print("\n" + "=" * 105, flush=True)
    print("  PART 0: ZERO-SHOT BENCHMARK ON FULL Q-EVAL (8,566) & ALL CROSS-EVALSPLITS (CoT vs Non-CoT Layer-10)", flush=True)
    print("=" * 105, flush=True)

    zs_rows = []

    # 1. Q-Eval-Full (8,566) from QEVAL_FULL_CACHE_PT
    if os.path.exists(QEVAL_FULL_CACHE_PT):
        t0 = time.time()
        qeval_full = torch.load(QEVAL_FULL_CACHE_PT, map_location="cpu", weights_only=False)
        cot_s, cot_p, _ = evaluate_cached_bundle_zeroshot(model_cot, qeval_full, device)
        nc_s, nc_p, _ = evaluate_cached_bundle_zeroshot(model_nocot, qeval_full, device)
        zs_rows.append({
            "dataset": f"Q-Eval-Full ({len(qeval_full['df'])})",
            "n_images": len(qeval_full["df"]),
            "cot_l10_zs_srcc": round(cot_s, 4),
            "cot_l10_zs_plcc": round(cot_p, 4),
            "nocot_l10_zs_srcc": round(nc_s, 4),
            "nocot_l10_zs_plcc": round(nc_p, 4),
            "delta_srcc": round(nc_s - cot_s, 4),
            "delta_plcc": round(nc_p - cot_p, 4),
        })
        print(
            f"  [Q-Eval-Full ({len(qeval_full['df'])})] CoT L10 ZS = {cot_s:.4f} / {cot_p:.4f} | "
            f"Non-CoT L10 ZS = {nc_s:.4f} / {nc_p:.4f} | Delta = {nc_s - cot_s:+.4f} / {nc_p - cot_p:+.4f} [{time.time()-t0:.1f}s]",
            flush=True,
        )
        del qeval_full

    # 2. EvalMI-Val (800) if cached
    if os.path.exists(EVALMI_VAL800_CACHE_PT):
        evalmi_v800 = torch.load(EVALMI_VAL800_CACHE_PT, map_location="cpu", weights_only=False)
        cot_s, cot_p, _ = evaluate_cached_bundle_zeroshot(model_cot, evalmi_v800, device)
        nc_s, nc_p, _ = evaluate_cached_bundle_zeroshot(model_nocot, evalmi_v800, device)
        zs_rows.append({
            "dataset": f"EvalMI-Val ({len(evalmi_v800['df'])})",
            "n_images": len(evalmi_v800["df"]),
            "cot_l10_zs_srcc": round(cot_s, 4),
            "cot_l10_zs_plcc": round(cot_p, 4),
            "nocot_l10_zs_srcc": round(nc_s, 4),
            "nocot_l10_zs_plcc": round(nc_p, 4),
            "delta_srcc": round(nc_s - cot_s, 4),
            "delta_plcc": round(nc_p - cot_p, 4),
        })
        print(
            f"  [EvalMI-Val ({len(evalmi_v800['df'])})]  CoT L10 ZS = {cot_s:.4f} / {cot_p:.4f} | "
            f"Non-CoT L10 ZS = {nc_s:.4f} / {nc_p:.4f} | Delta = {nc_s - cot_s:+.4f} / {nc_p - cot_p:+.4f}",
            flush=True,
        )
        del evalmi_v800

    # 3. AGIQA-20K Full (1,320) from bundle
    a20k_1320 = bundle["a20k_data"]
    cot_s, cot_p, _ = evaluate_cached_bundle_zeroshot(model_cot, a20k_1320, device)
    nc_s, nc_p, _ = evaluate_cached_bundle_zeroshot(model_nocot, a20k_1320, device)
    zs_rows.append({
        "dataset": f"AGIQA-20K-Full ({len(a20k_1320['df'])})",
        "n_images": len(a20k_1320["df"]),
        "cot_l10_zs_srcc": round(cot_s, 4),
        "cot_l10_zs_plcc": round(cot_p, 4),
        "nocot_l10_zs_srcc": round(nc_s, 4),
        "nocot_l10_zs_plcc": round(nc_p, 4),
        "delta_srcc": round(nc_s - cot_s, 4),
        "delta_plcc": round(nc_p - cot_p, 4),
    })
    print(
        f"  [AGIQA-20K-Full (1320)] CoT L10 ZS = {cot_s:.4f} / {cot_p:.4f} | "
        f"Non-CoT L10 ZS = {nc_s:.4f} / {nc_p:.4f} | Delta = {nc_s - cot_s:+.4f} / {nc_p - cot_p:+.4f}",
        flush=True,
    )

    df_zs = pd.DataFrame(zs_rows)
    df_zs.to_csv(os.path.join(ABL_OUT_DIR, "part0_zeroshot_qeval8566_and_full_benchmarks.csv"), index=False)
    return df_zs


# ==============================================================================
# BUILD NON-COT 3,000-PROTOTYPE GALLERY & STAGE-1 / STAGE-2 DATASET DICTS
# ==============================================================================
def build_nocot_3000_gallery(gal_base, nocot_evalmi_emb, device):
    """
    Rebuilds the 4 x 3,000 aspect galleries `G_ae50` using the Non-CoT Qwen3-VL-8B SAE-50 embeddings.
    """
    gal_name_to_idx = gal_base["gal_name_to_idx"]
    G_mos = gal_base["G_mos"].to(device)
    M = len(G_mos)
    idx_to_name = [None] * M
    for nm, idx in gal_name_to_idx.items():
        idx_to_name[idx] = nm

    G_ae50_raw = torch.zeros((M, 4, 50), dtype=torch.float32, device=device)
    found = 0
    for idx, nm in enumerate(idx_to_name):
        if nm in nocot_evalmi_emb:
            G_ae50_raw[idx] = nocot_evalmi_emb[nm].float().to(device)
            found += 1
    print(f"\n[Non-CoT 3K Gallery] Matched {found}/{M} gallery prototypes in Non-CoT EvalMI 32K SAE-50 embeddings.", flush=True)
    assert found == M, f"Expected all {M} gallery prototypes in Non-CoT embeddings, found {found}"

    G_ae50 = {}
    for k in range(4):
        G_ae50[k] = F.normalize(G_ae50_raw[:, k, :], dim=-1)

    return {
        "G_ae50": G_ae50,
        "G_mos": G_mos,
        "gal_name_to_idx": gal_name_to_idx,
    }


def attach_nocot_descriptions_to_evalmi_train(d_train, nocot_evalmi_csv_path, nocot_evalmi_emb):
    """
    Replaces the CoT descriptions and CoT AE-50 embeddings in `EvalMI-MetaTrain (800)` with 100%
    Non-CoT `Qwen3-VL-8B` descriptions and Non-CoT SAE-50 `[4, 50]` embeddings.
    """
    df_nc = pd.read_csv(nocot_evalmi_csv_path)
    df_nc.columns = df_nc.columns.str.strip()
    df_nc["image_name"] = df_nc["image_name"].astype(str).str.strip()
    df_nc = df_nc.drop_duplicates(subset=["image_name"]).reset_index(drop=True)

    maps = {col: dict(zip(df_nc["image_name"], df_nc[col].fillna("").astype(str))) for col in ASPECT_COLS}

    df = d_train["df"].copy().reset_index(drop=True)
    df["image_name"] = df["image_name"].astype(str).str.strip()
    for col in ASPECT_COLS:
        df[col] = df["image_name"].map(lambda x: maps[col].get(x, ""))
    df["quality_desc"] = (
        df["Technical Quality"] + " " +
        df["Aesthetics"] + " " +
        df["Naturalness"] + " " +
        df["Generated Defects"]
    ).str.strip()
    # Use the 4-line Non-CoT description as holistic text input as well (100% Non-CoT!)
    df["gen_answer"] = df["quality_desc"]

    # Unpack ordered ViT embeddings from cached_batches
    N = len(df)
    order_idxs = torch.cat([b["idxs"] for b in d_train["cached_batches"]], dim=0)
    inv_perm = torch.argsort(order_idxs)
    img_emb_ordered = torch.cat([b["img_emb"] for b in d_train["cached_batches"]], dim=0)[inv_perm]

    tgt_embs_ordered = torch.zeros((N, 4, 50), dtype=torch.float32)
    has_emb_ordered = torch.ones(N, dtype=torch.bool)
    for i, nm in enumerate(df["image_name"].tolist()):
        tgt_embs_ordered[i] = nocot_evalmi_emb[nm].float()

    prompts_ordered = df["prompt"].fillna("").astype(str).tolist()
    return {
        "df": df,
        "gt": torch.tensor(df["gt_score"].astype(float).values, dtype=torch.float32),
        "_img_emb_ordered": img_emb_ordered,
        "_tgt_embs_ordered": tgt_embs_ordered,
        "_has_emb_ordered": has_emb_ordered,
        "_prompts_ordered": prompts_ordered,
    }


def split_ordered_data_dict(d_ordered, indices):
    idx_t = torch.tensor(indices, dtype=torch.long)
    df_sub = d_ordered["df"].iloc[indices].reset_index(drop=True)
    prompts_sub = [d_ordered["_prompts_ordered"][i] for i in indices]

    # Build prompt groups
    prompt_to_idxs = {}
    prompt_order = []
    for i, p_raw in enumerate(prompts_sub):
        p_key = str(p_raw).strip()
        if p_key not in prompt_to_idxs:
            prompt_to_idxs[p_key] = []
            prompt_order.append(p_key)
        prompt_to_idxs[p_key].append(i)

    return {
        "df": df_sub,
        "gt": d_ordered["gt"][idx_t].clone(),
        "_img_emb_ordered": d_ordered["_img_emb_ordered"][idx_t].clone(),
        "_tgt_embs_ordered": d_ordered["_tgt_embs_ordered"][idx_t].clone(),
        "_has_emb_ordered": d_ordered["_has_emb_ordered"][idx_t].clone(),
        "_prompts_ordered": prompts_sub,
        "_prompt_groups": [prompt_to_idxs[pk] for pk in prompt_order],
        "_ordered_ready": True,
    }


def build_cross_800_nocot_data_dict(csv_path, cross_vit_cache, nocot_cross_emb):
    """
    Builds an ordered data dict for an 800-sample Non-CoT cross-dataset (`AGHI-QA`, `A20K`, `Q-Eval`).
    """
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()
    df["image_name"] = df["image_name"].astype(str).str.strip()
    if "prompt" not in df.columns:
        df["prompt"] = ""
    df["prompt"] = df["prompt"].fillna("").astype(str)
    for col in ASPECT_COLS:
        df[col] = df[col].fillna("").astype(str)
    df["quality_desc"] = (
        df["Technical Quality"] + " " +
        df["Aesthetics"] + " " +
        df["Naturalness"] + " " +
        df["Generated Defects"]
    ).str.strip()
    # 100% Non-CoT holistic text score uses the Non-CoT 4-aspect description
    df["gen_answer"] = df["quality_desc"]

    N = len(df)
    names = df["image_name"].tolist()
    prompts_ordered = df["prompt"].tolist()

    img_emb_ordered = torch.stack([cross_vit_cache[nm].float() for nm in names], dim=0)
    tgt_embs_ordered = torch.stack([nocot_cross_emb[nm].float() for nm in names], dim=0)
    has_emb_ordered = torch.ones(N, dtype=torch.bool)

    prompt_to_idxs = {}
    prompt_order = []
    for i, p_raw in enumerate(prompts_ordered):
        p_key = str(p_raw).strip()
        if p_key not in prompt_to_idxs:
            prompt_to_idxs[p_key] = []
            prompt_order.append(p_key)
        prompt_to_idxs[p_key].append(i)

    return {
        "df": df,
        "gt": torch.tensor(df["gt_score"].astype(float).values, dtype=torch.float32),
        "_img_emb_ordered": img_emb_ordered,
        "_tgt_embs_ordered": tgt_embs_ordered,
        "_has_emb_ordered": has_emb_ordered,
        "_prompts_ordered": prompts_ordered,
        "_prompt_groups": [prompt_to_idxs[pk] for pk in prompt_order],
        "_ordered_ready": True,
    }


def build_prompt_coherent_batches(model, d_dict, seed=42, ds_idx=0, max_batch_size=64):
    groups = d_dict["_prompt_groups"]
    M = len(groups)
    if seed == 42:
        group_order = list(range(M))
    else:
        group_order = np.random.RandomState(seed * 100 + ds_idx).permutation(M).tolist()

    batch_index_lists = []
    cur_idxs = []
    for gi in group_order:
        g_idxs = groups[gi]
        if len(g_idxs) > max_batch_size:
            if cur_idxs:
                batch_index_lists.append(cur_idxs)
                cur_idxs = []
            for s0 in range(0, len(g_idxs), max_batch_size):
                batch_index_lists.append(g_idxs[s0 : s0 + max_batch_size])
        else:
            if cur_idxs and (len(cur_idxs) + len(g_idxs) > max_batch_size):
                batch_index_lists.append(cur_idxs)
                cur_idxs = list(g_idxs)
            else:
                cur_idxs.extend(g_idxs)
    if cur_idxs:
        batch_index_lists.append(cur_idxs)

    img_emb_ordered = d_dict["_img_emb_ordered"]
    tgt_embs_ordered = d_dict["_tgt_embs_ordered"]
    has_emb_ordered = d_dict["_has_emb_ordered"]
    prompts_ordered = d_dict["_prompts_ordered"]

    tok_batches = []
    for idxs_list in batch_index_lists:
        idxs = torch.tensor(idxs_list, dtype=torch.long)
        prompts = [prompts_ordered[i] for i in idxs_list]
        tok_p = model.model.tokenizer(
            prompts, return_tensors="pt", padding=True, truncation=True, max_length=128
        )
        B = len(prompts)
        q_atts = torch.ones((B, 32), dtype=torch.long)
        mm_mask = torch.cat([q_atts, tok_p.attention_mask], dim=1)
        tok_batches.append({
            "idxs": idxs,
            "img_emb": img_emb_ordered[idxs],
            "input_ids": tok_p.input_ids,
            "mm_mask": mm_mask,
            "tgt_embs": tgt_embs_ordered[idxs],
            "has_emb": has_emb_ordered[idxs],
            "text_feat_fixed": None,
        })
    return tok_batches


@torch.no_grad()
def extract_stage1_features_nocot(model, d_dict, tok_batches, galleries, device, mask_self=False):
    model.eval()
    df = d_dict["df"]
    N = len(df)

    prompts_all = df["prompt"].fillna("").astype(str).tolist()
    gen_all = df["gen_answer"].fillna("").astype(str).tolist()
    qdesc_all = df["quality_desc"].fillna("").astype(str).tolist()

    t_prompt_cls, _, _ = model.encode_text_batch(prompts_all)
    _, _, pt_gen = model.encode_text_batch(gen_all)
    _, tfeat_qdesc, _ = model.encode_text_batch(qdesc_all)

    pred_zs = torch.zeros(N, dtype=torch.float32)
    v_qformer = torch.zeros((N, 768), dtype=torch.float32)
    tfeat_qdesc_cpu = tfeat_qdesc.cpu()

    for b in tok_batches:
        idxs = b["idxs"]
        img_emb = b["img_emb"].to(device, dtype=torch.float32, non_blocking=True)
        input_ids = b["input_ids"].to(device, non_blocking=True)
        mm_mask = b["mm_mask"].to(device, non_blocking=True)
        out = model.forward_cached_batch(img_emb, input_ids, mm_mask, need_l10=False, need_itc=False)
        pred_zs[idxs] = out["pred_mm"].cpu()
        v_qformer[idxs] = F.normalize(out["mm_mean"], dim=-1).cpu()
        b["text_feat_fixed"] = tfeat_qdesc_cpu[idxs]

    img_names = df["image_name"].astype(str).str.strip().tolist()
    G_mos = galleries["G_mos"].to(device)
    gal_name_to_idx = galleries["gal_name_to_idx"]
    self_mask = torch.zeros((N, len(G_mos)), dtype=torch.bool, device=device)
    if mask_self:
        for row_i, nm in enumerate(img_names):
            if nm in gal_name_to_idx:
                self_mask[row_i, gal_name_to_idx[nm]] = True

    tgt_ae50 = d_dict["_tgt_embs_ordered"].float().to(device)
    ret_list = []
    for k in range(4):
        q_k = F.normalize(tgt_ae50[:, k, :], dim=-1)
        sim_a = torch.matmul(q_k, galleries["G_ae50"][k].to(device).T)
        if mask_self:
            sim_a = sim_a.masked_fill(self_mask, -1e9)
        w_full = F.softmax(sim_a / 0.03, dim=-1)
        ret_list.append(torch.matmul(w_full, G_mos).cpu())

    return {
        "t_prompt": t_prompt_cls.cpu(),
        "v_qformer": v_qformer,
        "S1_pt_gen": pt_gen.cpu(),
        "pred_zs": pred_zs,
        "y_ret_ae50_full": torch.stack(ret_list, dim=-1),
        "gt": d_dict["gt"].clone(),
    }


def train_stage1_ablation_metanet(tr_feat, va_feat, w_mse, w_rank, w_kl, w_mbt, seed, device, epochs=60, lr=1.5e-3):
    set_seed(seed)
    meta_net = CleanMetaNet(use_shared=False, use_cos_in_gate=False, hidden_dim=128, dropout=0.15, temp=0.65).to(device)
    optimizer = torch.optim.AdamW(meta_net.parameters(), lr=lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    rank_loss_fn = PairwiseRankingLoss(margin=0.025)

    N_tr = len(tr_feat["gt"])
    tp_tr = tr_feat["t_prompt"].to(device)
    vq_tr = tr_feat["v_qformer"].to(device)
    yr_tr = tr_feat["y_ret_ae50_full"].to(device)
    gt_tr = tr_feat["gt"].to(device)

    tp_va = va_feat["t_prompt"].to(device)
    vq_va = va_feat["v_qformer"].to(device)
    yr_va = va_feat["y_ret_ae50_full"].to(device)
    gt_va_np = va_feat["gt"].numpy()

    abs_err_tr = torch.abs(yr_tr - gt_tr.unsqueeze(-1))
    abs_err_centered = abs_err_tr - abs_err_tr.mean(dim=0, keepdim=True)
    oracle_prob_tr = F.softmax(-abs_err_centered / 0.02, dim=-1)

    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    best_val_srcc = -2.0
    best_state = None
    for _ in range(1, epochs + 1):
        meta_net.train()
        perm = torch.randperm(N_tr, generator=gen, device=device)
        for i0 in range(0, N_tr, 128):
            idx = perm[i0 : i0 + 128]
            optimizer.zero_grad()
            w_asp, logits, hp, hv, _, y_cos = meta_net(tp_tr[idx], vq_tr[idx])
            y_ret_pure = torch.sum(w_asp * yr_tr[idx], dim=-1)
            y_meta = (1.0 - ALPHA_COS) * y_ret_pure + ALPHA_COS * y_cos

            loss = torch.tensor(0.0, device=device)
            if w_mse > 0.0:
                loss = loss + w_mse * F.mse_loss(y_meta, gt_tr[idx])
            if w_rank > 0.0:
                loss = loss + w_rank * rank_loss_fn(y_meta, gt_tr[idx])
            if w_kl > 0.0:
                loss = loss + w_kl * F.kl_div(F.log_softmax(logits, dim=-1), oracle_prob_tr[idx], reduction="batchmean")
            if w_mbt > 0.0:
                loss = loss + w_mbt * mos_weighted_barlow_twins_loss(hp, hv, gt_tr[idx], lambda_off=0.02)

            loss.backward()
            optimizer.step()

        scheduler.step()
        meta_net.eval()
        with torch.no_grad():
            w_va, _, _, _, _, y_cos_va = meta_net(tp_va, vq_va)
            y_meta_va = (1.0 - ALPHA_COS) * torch.sum(w_va * yr_va, dim=-1) + ALPHA_COS * y_cos_va
            srcc_va, _ = compute_srcc_plcc(y_meta_va.cpu().numpy(), gt_va_np)
            if np.isnan(srcc_va):
                srcc_va = -1.0
            if srcc_va > best_val_srcc:
                best_val_srcc = float(srcc_va)
                best_state = {k: v.cpu().clone() for k, v in meta_net.state_dict().items()}

    meta_net.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    meta_net.eval()
    return meta_net


def run_stage2_loss_variant_tta(
    model,
    meta_net,
    w_cpu,
    y_prior_np,
    t_prompt_all,
    N,
    tok_batches,
    w_d10,
    w_itc,
    w_pri,
    w_cos,
    device,
    max_step=25,
    lr=1e-3,
):
    eval_steps_sub = tuple(s for s in (1, 5, 10, 15, 20, 25) if s <= max_step)
    need_l10 = w_d10 > 0.0
    need_itc = w_itc > 0.0

    for p in meta_net.parameters():
        p.requires_grad_(False)
    meta_net.eval()

    for p in model.parameters():
        p.requires_grad_(False)
    model.model.query_tokens.requires_grad_(True)
    model.eval()

    tta_params = [model.model.query_tokens]
    q_snap = model.model.query_tokens.detach().clone()

    pure_by_step = {s: torch.zeros(N, dtype=torch.float32) for s in eval_steps_sub}
    y_inloop_t = torch.from_numpy(y_prior_np).float()

    for b in tok_batches:
        idxs_cpu = b["idxs"]
        img_emb = b["img_emb"].to(device, dtype=torch.float32, non_blocking=True)
        input_ids = b["input_ids"].to(device, non_blocking=True)
        mm_mask = b["mm_mask"].to(device, non_blocking=True)
        tgt_embs = b["tgt_embs"].to(device, non_blocking=True) if need_l10 else None
        has_emb = b["has_emb"].to(device, non_blocking=True) if need_l10 else None
        text_feat_fixed = b["text_feat_fixed"].to(device, non_blocking=True) if need_itc else None

        w_b = w_cpu[idxs_cpu].to(device, non_blocking=True) if need_l10 else None
        y_inloop = y_inloop_t[idxs_cpu].to(device, non_blocking=True) if (w_pri > 0.0 or w_cos > 0.0) else None
        tp_b = t_prompt_all[idxs_cpu].to(device, non_blocking=True) if w_cos > 0.0 else None

        optimizer = torch.optim.AdamW(tta_params, lr=lr)
        for s in range(1, max_step + 1):
            optimizer.zero_grad()
            out = model.forward_cached_batch(
                img_emb, input_ids, mm_mask, need_l10=need_l10, need_itc=need_itc
            )
            pred_mm = out["pred_mm"]

            if (s - 1) in eval_steps_sub:
                pure_by_step[s - 1][idxs_cpu] = pred_mm.detach().cpu()

            loss = 0.0
            if w_d10 > 0.0:
                loss = loss + w_d10 * compute_weighted_aux_cosine_loss(out["pred_embs_l10"], tgt_embs, has_emb, w_b)
            if w_itc > 0.0:
                mm_norm = F.normalize(out["mm_proj"], dim=-1)
                loss = loss + w_itc * (1.0 - (mm_norm * text_feat_fixed).sum(dim=-1)).mean()
            if w_pri > 0.0:
                loss = loss + w_pri * F.mse_loss(pred_mm, y_inloop.detach())
            if w_cos > 0.0:
                v_qf_live = F.normalize(out["mm_mean"], dim=-1)
                _, _, _, _, _, y_cos_live = meta_net(tp_b, v_qf_live)
                loss = loss + w_cos * F.mse_loss(y_cos_live, y_inloop.detach())

            loss.backward()
            optimizer.step()

        with torch.no_grad():
            out_end = model.forward_cached_batch(
                img_emb, input_ids, mm_mask, need_l10=False, need_itc=False
            )
            pure_by_step[max_step][idxs_cpu] = out_end["pred_mm"].cpu()
            model.model.query_tokens.copy_(q_snap)

        assert torch.equal(model.model.query_tokens, q_snap), "Episodic reset failed!"

    return {s: pure_by_step[s].numpy() for s in eval_steps_sub}


def main():
    t0 = time.time()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("=" * 105, flush=True)
    print(f"Non-CoT Layer-10 Q-Former + Non-CoT Desc 4-Loss / LOO / Single-Loss / Desc50+Cos128 Ablation | {device}", flush=True)
    print("=" * 105, flush=True)

    # 1. Load models & caches
    model_nocot = LightweightLayer10TappedQFormer(device=device, tap_layer=10).to(device)
    model_nocot.load_layer10_ckpt(NOCOT_L10_CKPT)

    bundle = torch.load(EVALMI_METAGATE_BUNDLE_PT, map_location="cpu", weights_only=False)
    cross_vit_cache = torch.load(CROSS_VIT_CACHE_PT, map_location="cpu", weights_only=False)

    # Run Part 0: Zero-Shot on Q-Eval-Full (8,566) & Full Benchmarks
    p0_csv = os.path.join(ABL_OUT_DIR, "part0_zeroshot_qeval8566_and_full_benchmarks.csv")
    if os.path.exists(p0_csv):
        df_zs_part0 = pd.read_csv(p0_csv)
        print(f"✓ Loaded cached Part 0 Zero-Shot results from {p0_csv}:", flush=True)
        print(df_zs_part0.to_string(index=False), flush=True)
    else:
        model_cot = LightweightLayer10TappedQFormer(device=device, tap_layer=10).to(device)
        model_cot.load_layer10_ckpt(COT_L10_CKPT)
        df_zs_part0 = run_part0_zeroshot_qeval8566_and_all(model_cot, model_nocot, bundle, cross_vit_cache, device)
        del model_cot
        torch.cuda.empty_cache()

    # 3. Build 100% Non-CoT 3,000-Prototype Gallery & Non-CoT Splits
    nocot_evalmi_emb = torch.load(NOCOT_EVALMI_EMB_PT, map_location="cpu", weights_only=False)
    nocot_cross_emb = torch.load(NOCOT_CROSS_EMB_PT, map_location="cpu", weights_only=False)
    gal_base = torch.load(GALLERY_CACHE_PT, map_location="cpu", weights_only=False)
    galleries_nocot = build_nocot_3000_gallery(gal_base, nocot_evalmi_emb, device)

    # Attach 100% Non-CoT EvalMI descriptions & embeddings to `bundle["train_data"]` (800 EvalMI images)
    # Split 640 Train / 160 Val (with Leave-One-Out self-masking against the 3K gallery)
    evalmi_800_nocot = attach_nocot_descriptions_to_evalmi_train(
        bundle["train_data"], NOCOT_EVALMI_CSV, nocot_evalmi_emb
    )
    set_seed(SEED)
    perm_800 = np.random.RandomState(SEED).permutation(len(evalmi_800_nocot["df"])).tolist()
    train_640 = split_ordered_data_dict(evalmi_800_nocot, perm_800[:640])
    val_160 = split_ordered_data_dict(evalmi_800_nocot, perm_800[640:])

    # Build the 3 Non-CoT Cross-Eval 800-sample datasets
    aghi_800 = build_cross_800_nocot_data_dict(AGHI_NOCOT_CSV, cross_vit_cache, nocot_cross_emb)
    a20k_800 = build_cross_800_nocot_data_dict(A20K_NOCOT_CSV, cross_vit_cache, nocot_cross_emb)
    qeval_800 = build_cross_800_nocot_data_dict(QEVAL_NOCOT_CSV, cross_vit_cache, nocot_cross_emb)

    eval_benchmarks = [
        (0, "AGHI-QA (800)", aghi_800, 5, 25),
        (1, "AGIQA-20K (800)", a20k_800, 5, 25),
        (2, "Q-Eval (800)", qeval_800, 5, 25),
    ]

    # Extract Stage-1 features on Train (640), Val (160), and the 3 Cross-Eval (800 each) splits
    tok_tr = build_prompt_coherent_batches(model_nocot, train_640, seed=SEED, ds_idx=99, max_batch_size=64)
    tok_va = build_prompt_coherent_batches(model_nocot, val_160, seed=SEED, ds_idx=98, max_batch_size=64)
    tr_feat = extract_stage1_features_nocot(model_nocot, train_640, tok_tr, galleries_nocot, device, mask_self=True)
    va_feat = extract_stage1_features_nocot(model_nocot, val_160, tok_va, galleries_nocot, device, mask_self=True)

    bench_tok_batches = {}
    bench_feats = {}
    for ds_idx, ds_label, d_sp, _, _ in eval_benchmarks:
        tb = build_prompt_coherent_batches(model_nocot, d_sp, seed=SEED, ds_idx=ds_idx, max_batch_size=64)
        bench_tok_batches[ds_label] = tb
        bench_feats[ds_label] = extract_stage1_features_nocot(model_nocot, d_sp, tb, galleries_nocot, device, mask_self=False)

    # ==============================================================================================
    # PART 1: STAGE-1 CleanMetaNet 4-LOSS LOO & ONE-LOSS-ONLY ABLATION (9 Variants)
    # ==============================================================================================
    print("\n" + "=" * 105, flush=True)
    print("  PART 1: STAGE-1 CleanMetaNet 4-LOSS LOO & ONE-LOSS-ONLY ABLATION (Non-CoT Q-Former + Non-CoT Desc)", flush=True)
    print("=" * 105, flush=True)

    s1_rows = []
    full_metanet = None

    for v_name, wm, wr, wk, wb in STAGE1_VARIANTS:
        mn_abl = train_stage1_ablation_metanet(tr_feat, va_feat, wm, wr, wk, wb, seed=SEED, device=device)
        if v_name == "00_Stage1_Full_4Loss":
            full_metanet = mn_abl
            torch.save(mn_abl.state_dict(), os.path.join(ABL_OUT_DIR, "metanet_nocot_full_4loss.pth"))

        for _, ds_label, d_sp, _, _ in eval_benchmarks:
            bf = bench_feats[ds_label]
            gt_np = d_sp["gt"].numpy()
            zs_s, zs_p = compute_srcc_plcc(bf["pred_zs"].numpy(), gt_np)
            with torch.no_grad():
                w_d, _, _, _, _, yc_d = mn_abl(bf["t_prompt"].to(device), bf["v_qformer"].to(device))
            y_mg4 = (1.0 - ALPHA_COS) * (w_d.cpu() * bf["y_ret_ae50_full"]).sum(dim=-1).numpy() + ALPHA_COS * yc_d.cpu().numpy()
            y_pri = 0.50 * bf["S1_pt_gen"].numpy() + 0.50 * y_mg4
            y_s0 = (1.0 - BETA_UNIV) * bf["pred_zs"].numpy() + BETA_UNIV * y_pri

            mg4_s, mg4_p = compute_srcc_plcc(y_mg4, gt_np)
            pri_s, pri_p = compute_srcc_plcc(y_pri, gt_np)
            s0_s, s0_p = compute_srcc_plcc(y_s0, gt_np)
            s1_rows.append({
                "dataset": ds_label,
                "variant": v_name,
                "w_mse": wm, "w_rank": wr, "w_kl": wk, "w_mbt": wb,
                "zs_srcc": round(zs_s, 4), "zs_plcc": round(zs_p, 4),
                "mg4_srcc": round(mg4_s, 4), "mg4_plcc": round(mg4_p, 4),
                "prior_srcc": round(pri_s, 4), "prior_plcc": round(pri_p, 4),
                "step0_srcc": round(s0_s, 4), "step0_plcc": round(s0_p, 4),
                "step0_gain_srcc": round(s0_s - zs_s, 4),
            })

    df_s1 = pd.DataFrame(s1_rows)
    df_s1.to_csv(os.path.join(ABL_OUT_DIR, "stage1_nocot_metanet_loo_and_single_ablation.csv"), index=False)
    print(df_s1.to_string(index=False), flush=True)

    # ==============================================================================================
    # PART 2: STAGE-2 Query_Only EPISODIC TTA 10-VARIANT ABLATION
    #   Includes All 4 Losses, 4 LOO Variants, 4 Single-Loss Variants, and `09_Desc50_Plus_Cos128`
    # ==============================================================================================
    print("\n" + "=" * 105, flush=True)
    print("  PART 2: STAGE-2 Query_Only EPISODIC TTA 10-VARIANT ABLATION (All 4, LOO, Single-Loss, Desc50+Cos128)", flush=True)
    print("=" * 105, flush=True)

    s2_rows = []
    for ds_idx, ds_label, d_sp, _, max_step in eval_benchmarks:
        N_ds = len(d_sp["df"])
        gt_np = d_sp["gt"].numpy()
        tb = bench_tok_batches[ds_label]
        bf = bench_feats[ds_label]

        pred_zs_np = bf["pred_zs"].numpy()
        s1_np = bf["S1_pt_gen"].numpy()
        y_ret_4 = bf["y_ret_ae50_full"]
        t_prompt_all = bf["t_prompt"]
        v_qformer_all = bf["v_qformer"]

        with torch.no_grad():
            w_dev, _, _, _, _, yc_dev = full_metanet(t_prompt_all.to(device), v_qformer_all.to(device))
            w_cpu = w_dev.cpu()
            y_cos_np = yc_dev.cpu().numpy()

        y_mg4_np = (1.0 - ALPHA_COS) * (w_cpu * y_ret_4).sum(dim=-1).numpy() + ALPHA_COS * y_cos_np
        y_prior_np = 0.50 * s1_np + 0.50 * y_mg4_np
        y_s0_np = (1.0 - BETA_UNIV) * pred_zs_np + BETA_UNIV * y_prior_np

        zs_s, zs_p = compute_srcc_plcc(pred_zs_np, gt_np)
        s0_s, s0_p = compute_srcc_plcc(y_s0_np, gt_np)

        print(f"\n>>> Dataset: {ds_label} (N={N_ds}) | Zero-Shot = {zs_s:.4f}/{zs_p:.4f} | Step-0 Blend = {s0_s:.4f}/{s0_p:.4f} ({s0_s-zs_s:+.4f})", flush=True)

        for v_name, wd10, witc, wpri, wcos in STAGE2_VARIANTS:
            t_v = time.time()
            pure_by_step = run_stage2_loss_variant_tta(
                model=model_nocot,
                meta_net=full_metanet,
                w_cpu=w_cpu,
                y_prior_np=y_prior_np,
                t_prompt_all=t_prompt_all,
                N=N_ds,
                tok_batches=tb,
                w_d10=wd10,
                w_itc=witc,
                w_pri=wpri,
                w_cos=wcos,
                device=device,
                max_step=max_step,
                lr=1e-3,
            )

            rec = {
                "dataset": ds_label,
                "variant": v_name,
                "w_d10": wd10, "w_itc": witc, "w_pri": wpri, "w_cos": wcos,
                "zs_srcc": round(zs_s, 4), "zs_plcc": round(zs_p, 4),
                "step0_srcc": round(s0_s, 4), "step0_plcc": round(s0_p, 4),
            }

            best_pure_s, best_pure_p, best_pure_st = -1.0, -1.0, 0
            best_blend_s, best_blend_p, best_blend_st = -1.0, -1.0, 0

            for st in (1, 5, 10, 15, 20, 25):
                p_pure = pure_by_step[st]
                p_blend = (1.0 - BETA_UNIV) * p_pure + BETA_UNIV * y_prior_np
                ps, pp = compute_srcc_plcc(p_pure, gt_np)
                bs_val, bp_val = compute_srcc_plcc(p_blend, gt_np)

                rec[f"pure_s{st}_srcc"] = round(ps, 4)
                rec[f"pure_s{st}_plcc"] = round(pp, 4)
                rec[f"blend_s{st}_srcc"] = round(bs_val, 4)
                rec[f"blend_s{st}_plcc"] = round(bp_val, 4)

                if ps > best_pure_s:
                    best_pure_s, best_pure_p, best_pure_st = ps, pp, st
                if bs_val > best_blend_s:
                    best_blend_s, best_blend_p, best_blend_st = bs_val, bp_val, st

            rec["pure_s5_gain_srcc"] = round(rec["pure_s5_srcc"] - zs_s, 4)
            rec["pure_s25_gain_srcc"] = round(rec["pure_s25_srcc"] - zs_s, 4)
            rec["pure_best_step"] = best_pure_st
            rec["pure_best_srcc"] = round(best_pure_s, 4)
            rec["pure_best_plcc"] = round(best_pure_p, 4)
            rec["pure_best_gain_srcc"] = round(best_pure_s - zs_s, 4)

            rec["blend_s5_gain_srcc"] = round(rec["blend_s5_srcc"] - zs_s, 4)
            rec["blend_s25_gain_srcc"] = round(rec["blend_s25_srcc"] - zs_s, 4)
            rec["blend_best_step"] = best_blend_st
            rec["blend_best_srcc"] = round(best_blend_s, 4)
            rec["blend_best_plcc"] = round(best_blend_p, 4)
            rec["blend_best_gain_srcc"] = round(best_blend_s - zs_s, 4)

            s2_rows.append(rec)
            print(
                f"  [{v_name:<22}] "
                f"Pure@5={rec['pure_s5_srcc']:.4f}/{rec['pure_s5_plcc']:.4f} ({rec['pure_s5_gain_srcc']:+.4f}) | "
                f"Pure@25={rec['pure_s25_srcc']:.4f}/{rec['pure_s25_plcc']:.4f} ({rec['pure_s25_gain_srcc']:+.4f}) | "
                f"Blend@5={rec['blend_s5_srcc']:.4f}/{rec['blend_s5_plcc']:.4f} ({rec['blend_s5_gain_srcc']:+.4f}) | "
                f"Blend@25={rec['blend_s25_srcc']:.4f}/{rec['blend_s25_plcc']:.4f} ({rec['blend_s25_gain_srcc']:+.4f}) "
                f"[{time.time()-t_v:.1f}s]",
                flush=True,
            )

    df_s2 = pd.DataFrame(s2_rows)
    df_s2.to_csv(os.path.join(ABL_OUT_DIR, "stage2_nocot_tta_10variants_ablation.csv"), index=False)

    summary_json = {
        "part0_zeroshot_qeval8566_and_full": df_zs_part0.to_dict("records"),
        "part1_stage1_metanet_9variants": df_s1.to_dict("records"),
        "part2_stage2_tta_10variants": df_s2.to_dict("records"),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    json_path = os.path.join(ABL_OUT_DIR, "nocot_full_ablation_and_qeval8566_results.json")
    with open(json_path, "w") as f:
        json.dump(summary_json, f, indent=2)

    print("\n" + "=" * 105, flush=True)
    print(f"✓ COMPLETED ALL NON-COT ABLATIONS & Q-EVAL (8,566) ZERO-SHOT IN {(time.time()-t0)/60.0:.2f} MIN!", flush=True)
    print(f"✓ Saved JSON -> {json_path}", flush=True)
    print("=" * 105, flush=True)


if __name__ == "__main__":
    main()
