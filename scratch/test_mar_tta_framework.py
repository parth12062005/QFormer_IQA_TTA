#!/usr/bin/env python3
"""
MAR-TTA: Multi-Layer AE-50 Retrieval-Anchored Test-Time Adaptation Framework
Evaluates:
  1. Part A: Step-by-step adaptation trace (S0..S5) on the 4 inspected cross-dataset samples
     (comparing against the failed LM-Loss TTA, especially on Sample 4 `deepfly_214`).
  2. Part B: Full cross-dataset & OOD evaluation across:
     - AGHI-QA (Full 800 OOD test images)
     - AGIQA-20K (Full 1,320 cross-dataset test images)
     - Q-Eval (Stratified 500 cross-dataset test images)
     - EvalMI-Test (Stratified 500 in-distribution test images — verifying OOD Gating!)
  Comparing:
     (a) Plain Baseline Zero-Shot
     (b) Single-Layer Zero-Shot (Layer 4, Layer 10)
     (c) Phase 2 TTA (Desc + 0.5 ITC)
     (d) Proposed MAR-TTA (AE-50 Desc + 0.5 ITC + Centered Hybrid Prototype Retrieval
         + Cross-Attention Q/V Biases + OOD Discrepancy Gate + Multi-Layer L4+L10 Fusion)
"""

import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
import time
import json
import random
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from lavis.models import load_model_and_preprocess


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def rankdata_numpy(a):
    a = np.asarray(a, dtype=np.float64)
    sorter = np.argsort(a)
    inv = np.empty_like(sorter)
    inv[sorter] = np.arange(len(a))
    a_sorted = a[sorter]
    obs = np.concatenate(([True], a_sorted[1:] != a_sorted[:-1]))
    dense = np.cumsum(obs)
    counts = np.bincount(dense)
    cum = np.cumsum(counts)
    return ((cum[dense] + cum[dense - 1] + 1) / 2.0)[inv]


def compute_srcc_plcc(x, y):
    x = np.asarray(x, dtype=np.float64).flatten()
    y = np.asarray(y, dtype=np.float64).flatten()
    rx, ry = rankdata_numpy(x), rankdata_numpy(y)
    rx, ry = rx - rx.mean(), ry - ry.mean()
    d_s = np.sqrt(np.sum(rx**2) * np.sum(ry**2))
    srcc = float(np.sum(rx * ry) / d_s) if d_s > 0 else 0.0

    vx, vy = x - x.mean(), y - y.mean()
    d_p = np.sqrt(np.sum(vx**2) * np.sum(vy**2))
    plcc = float(np.sum(vx * vy) / d_p) if d_p > 0 else 0.0
    return srcc, plcc


class Regressor(nn.Module):
    def __init__(self, in_dim=768, hid_dim=256, out_dim=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hid_dim),
            nn.ReLU(),
            nn.Linear(hid_dim, out_dim),
        )

    def forward(self, x):
        return self.net(x)


class SharedAttentionDescriptionHeads(nn.Module):
    def __init__(self, in_dim=768, out_dim=50, num_heads=8):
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
        return torch.stack([
            self.head_technical(attn_out[:, 0, :]),
            self.head_aesthetics(attn_out[:, 1, :]),
            self.head_naturalness(attn_out[:, 2, :]),
            self.head_defects(attn_out[:, 3, :]),
        ], dim=1)


class GroundedQFormerNode(nn.Module):
    """Wraps a layer-tapped Q-Former branch (e.g. Layer 4 or Layer 10)."""
    def __init__(self, base_blip_qformer, tap_layer, ckpt_path, device):
        super().__init__()
        self.device = device
        self.tap_layer = tap_layer
        # Deepcopy QFormer and query_tokens from a loaded template
        import copy
        self.Qformer = copy.deepcopy(base_blip_qformer.Qformer).to(device)
        self.query_tokens = nn.Parameter(base_blip_qformer.query_tokens.data.clone().to(device))
        self.tokenizer = base_blip_qformer.tokenizer

        self.regressor_mm = Regressor(768, 256).to(device)
        self.text_proj = nn.Linear(768, 256).to(device)
        self.desc_heads = SharedAttentionDescriptionHeads(768, 50).to(device)

        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        self.Qformer.load_state_dict(ckpt["qformer.Qformer"])
        self.query_tokens.data.copy_(ckpt["query_tokens"].to(device))
        self.regressor_mm.load_state_dict(ckpt["regressor_mm"])
        self.desc_heads.load_state_dict(ckpt["desc_heads"])
        self.text_proj.load_state_dict(ckpt["text_proj"])

        self._intermediate = None
        self.Qformer.bert.encoder.layer[tap_layer - 1].register_forward_hook(self._hook)

        # Freeze heads
        self.eval()
        for p in self.parameters():
            p.requires_grad = False

        # Save snapshot of elastic parameters (query_tokens, LayerNorms, early Cross-Attention Q/V biases)
        self.elastic_params = []
        self.query_tokens.requires_grad = True
        self.elastic_params.append(self.query_tokens)

        self.ln_modules = [m for m in self.Qformer.modules() if isinstance(m, nn.LayerNorm)]
        for m in self.ln_modules:
            if m.weight is not None:
                m.weight.requires_grad = True
                self.elastic_params.append(m.weight)
            if m.bias is not None:
                m.bias.requires_grad = True
                self.elastic_params.append(m.bias)

        # Early Cross-Attention Q/V biases (layers 0, 2, 4, 6) from FIM/Few-Shot study
        self.ca_bias_params = []
        for l_idx in [0, 2, 4, 6]:
            layer_mod = self.Qformer.bert.encoder.layer[l_idx]
            if hasattr(layer_mod, "crossattention"):
                q_b = layer_mod.crossattention.self.query.bias
                v_b = layer_mod.crossattention.self.value.bias
                if q_b is not None:
                    q_b.requires_grad = True
                    self.ca_bias_params.append(q_b)
                    self.elastic_params.append(q_b)
                if v_b is not None:
                    v_b.requires_grad = True
                    self.ca_bias_params.append(v_b)
                    self.elastic_params.append(v_b)

        self.snapshot = [p.data.clone() for p in self.elastic_params]

    def _hook(self, module, inp, out):
        self._intermediate = out[0]

    def reset_to_snapshot(self):
        with torch.no_grad():
            for p, s in zip(self.elastic_params, self.snapshot):
                p.data.copy_(s)

    def forward_mm(self, image_embeds, tok_p_ids, tok_p_mask):
        B = image_embeds.size(0)
        image_atts = torch.ones(image_embeds.size()[:-1], dtype=torch.long, device=self.device)
        q_tokens = self.query_tokens.expand(B, -1, -1)
        q_atts = torch.ones(q_tokens.size()[:-1], dtype=torch.long, device=self.device)
        mm_mask = torch.cat([q_atts, tok_p_mask], dim=1)

        mm_out = self.Qformer.bert(
            tok_p_ids,
            query_embeds=q_tokens,
            attention_mask=mm_mask,
            encoder_hidden_states=image_embeds,
            encoder_attention_mask=image_atts,
            return_dict=True,
        )
        mm_q = mm_out.last_hidden_state[:, : q_tokens.size(1), :]
        mm_mean = mm_q.mean(dim=1).float()
        inter_q = self._intermediate[:, : q_tokens.size(1), :].float()
        return mm_mean, inter_q

    @torch.no_grad()
    def forward_text_unimodal(self, texts):
        tok = self.tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=512).to(self.device)
        text_out = self.Qformer.bert(tok.input_ids, attention_mask=tok.attention_mask, return_dict=True)
        return text_out.last_hidden_state[:, 0, :].float()


class CrossDatasetEval(Dataset):
    def __init__(self, csv_path, img_root, orig_csv, emb_dict, sample_n=None):
        df = pd.read_csv(csv_path, on_bad_lines="skip")
        df.columns = df.columns.str.strip()
        if orig_csv is not None:
            orig_df = pd.read_csv(orig_csv)
            orig_df.columns = orig_df.columns.str.strip()
            keep = ["image_name", "gt_score"]
            if "prompt" in orig_df.columns and "prompt" not in df.columns:
                keep.append("prompt")
            df = pd.merge(df, orig_df[keep], on="image_name", how="inner")

        df = df.dropna(subset=["gt_score"]).reset_index(drop=True)
        if "prompt" not in df.columns:
            df["prompt"] = ""
        df["prompt"] = df["prompt"].fillna("")

        desc_cols = ["Technical Quality", "Aesthetics", "Naturalness", "Generated Defects"]
        avail = [c for c in desc_cols if c in df.columns]
        if avail:
            df["quality_desc"] = df[avail].fillna("").agg(" ".join, axis=1)
        elif "gen_answer" in df.columns:
            df["quality_desc"] = df["gen_answer"].fillna("")
        else:
            df["quality_desc"] = df["prompt"]

        # Resolve paths
        resolved = []
        for img_name in df["image_name"]:
            name_str = str(img_name).strip()
            base_name = os.path.basename(name_str)
            found = None
            for cand in [
                os.path.join(img_root, name_str),
                os.path.join(img_root, base_name),
                os.path.join(img_root, "AIGI2025", name_str),
                os.path.join(img_root, "train", base_name),
            ]:
                if os.path.exists(cand):
                    found = cand
                    break
            resolved.append(found)
        df["resolved_path"] = resolved
        df = df[df["resolved_path"].notna()].reset_index(drop=True)

        if sample_n is not None and len(df) > sample_n:
            df_sorted = df.sort_values("gt_score").reset_index(drop=True)
            idx = np.linspace(0, len(df_sorted) - 1, sample_n, dtype=int)
            df = df_sorted.iloc[idx].reset_index(drop=True)

        self.df = df
        self.emb_dict = emb_dict
        self.image_tf = transforms.Compose([
            transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.48145466, 0.4578275, 0.40821073),
                std=(0.26862954, 0.26130258, 0.27577711),
            ),
        ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_name = str(row["image_name"])
        try:
            image = self.image_tf(Image.open(row["resolved_path"]).convert("RGB"))
        except Exception:
            image = torch.zeros(3, 224, 224)

        desc_emb = torch.zeros(4, 50)
        has_emb = False
        if img_name in self.emb_dict:
            desc_emb = self.emb_dict[img_name].float()
            has_emb = True

        return {
            "image": image,
            "prompt": str(row["prompt"]),
            "quality_desc": str(row["quality_desc"]),
            "image_name": img_name,
            "gt_score": float(row["gt_score"]),
            "desc_embeddings": desc_emb,
            "has_emb": has_emb,
        }


def run_mar_tta_on_item(
    node,
    image_embed,
    tok_p_ids,
    tok_p_mask,
    tgt_emb,
    text_feat_proj,
    y_ret,
    steps=5,
    lr=1e-3,
    itc_weight=0.5,
    ret_weight=0.35,
    ood_gate_thresh=0.12,
    use_ood_gate=True,
    return_trace=False,
):
    """
    Runs episodic MAR-TTA on a single instance for a GroundedQFormerNode.
    """
    node.reset_to_snapshot()
    cos_loss_fn = nn.CosineEmbeddingLoss()

    with torch.no_grad():
        node.eval()
        mm_mean_0, inter_0 = node.forward_mm(image_embed, tok_p_ids, tok_p_mask)
        pred_0 = node.regressor_mm(mm_mean_0).squeeze(-1)
        pred_0_val = float(pred_0.item())

        # Compute initial AE-50 description alignment error and score discrepancy
        pred_embs_0 = node.desc_heads(inter_0).reshape(-1, 50)
        tgt_flat = tgt_emb.reshape(-1, 50)
        ones = torch.ones(pred_embs_0.size(0), device=node.device)
        desc_loss_0 = float(cos_loss_fn(pred_embs_0, tgt_flat, ones).item())
        score_gap = abs(pred_0_val - y_ret)

    # OOD Discrepancy Gate:
    # If the sample is in-distribution (low desc_loss_0 and small discrepancy between visual pred and retrieved score),
    # attenuate or skip adaptation so in-distribution correlation is never degraded!
    if use_ood_gate:
        if score_gap < ood_gate_thresh and desc_loss_0 < 0.35:
            gate = 0.0
        else:
            gate = min(1.0, max(0.2, (score_gap - 0.05) / 0.25))
    else:
        gate = 1.0

    if gate == 0.0:
        if return_trace:
            return pred_0_val, pred_0_val, [{"step": s, "pred": pred_0_val, "loss_desc": desc_loss_0} for s in range(steps + 1)]
        return pred_0_val, pred_0_val

    # Conservative blended target: pulls visual prediction partway toward the retrieved prototype MOS
    blend_alpha = 0.35 * gate
    y_target = torch.tensor([(1.0 - blend_alpha) * pred_0_val + blend_alpha * y_ret], device=node.device, dtype=torch.float32)

    optimizer = torch.optim.AdamW(node.elastic_params, lr=lr * gate)
    node.Qformer.train()
    trace = []

    for step in range(steps):
        optimizer.zero_grad()
        mm_mean_s, inter_s = node.forward_mm(image_embed, tok_p_ids, tok_p_mask)
        pred_s = node.regressor_mm(mm_mean_s).squeeze(-1)

        # Signal 1: 4-Aspect AE-50 Cosine Grounding Loss
        pred_embs = node.desc_heads(inter_s).reshape(-1, 50)
        loss_desc = cos_loss_fn(pred_embs, tgt_flat, ones)

        # Signal 2: BLIP-2 ITC Manifold Recovery Loss
        mm_feat_proj = F.normalize(node.text_proj(mm_mean_s), dim=-1)
        loss_itc = (1.0 - F.cosine_similarity(mm_feat_proj, text_feat_proj, dim=-1)).mean()

        # Signal 3: Prototype-Retrieval Gated Anchor Loss
        loss_ret = F.mse_loss(pred_s, y_target)

        loss = loss_desc + itc_weight * loss_itc + ret_weight * loss_ret

        if return_trace:
            trace.append({
                "step": step,
                "pred": float(pred_s.item()),
                "loss_desc": float(loss_desc.item()),
                "loss_itc": float(loss_itc.item()),
                "loss_ret": float(loss_ret.item()),
            })

        loss.backward()
        optimizer.step()

    node.eval()
    with torch.no_grad():
        mm_mean_final, inter_final = node.forward_mm(image_embed, tok_p_ids, tok_p_mask)
        pred_final = float(node.regressor_mm(mm_mean_final).squeeze(-1).item())
        if return_trace:
            pred_embs_f = node.desc_heads(inter_final).reshape(-1, 50)
            loss_desc_f = float(cos_loss_fn(pred_embs_f, tgt_flat, ones).item())
            trace.append({
                "step": steps,
                "pred": pred_final,
                "loss_desc": loss_desc_f,
            })

    if return_trace:
        return pred_0_val, pred_final, trace
    return pred_0_val, pred_final


def main():
    set_seed(42)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("=" * 95)
    print("  INITIALIZING MAR-TTA FRAMEWORK (Multi-Layer L4 + L10, AE-50 + ITC + Hybrid Prototype Retrieval)")
    print("=" * 95, flush=True)

    # 1. Load BLIP-2 ViT + Q-Former base template
    blip_base, _, _ = load_model_and_preprocess("blip2_feature_extractor", model_type="pretrain", is_eval=True, device=device)
    blip_base = blip_base.float()
    blip_base.eval()

    ckpt_l4 = "/home/ovais/QFormer_IQA_TTA/checkpoints/linear50_attnpool_layer4_seed42/best_layer4.pth"
    ckpt_l10 = "/home/ovais/QFormer_IQA_TTA/checkpoints/linear50_attnpool_layer10_seed42/best_layer10.pth"

    print("Loading Layer 4 and Layer 10 Grounded Q-Former nodes...", flush=True)
    node_l4 = GroundedQFormerNode(blip_base, tap_layer=4, ckpt_path=ckpt_l4, device=device)
    node_l10 = GroundedQFormerNode(blip_base, tap_layer=10, ckpt_path=ckpt_l10, device=device)

    # 2. Load 50D AE-50 Embeddings & EvalMI Retrieval Galleries
    emb_cross = torch.load("/home/ovais/QFormer_IQA_TTA/checkpoints/cross_dataset_4desc/cross_datasets_4desc_linear50.pt", map_location="cpu", weights_only=False)
    emb_evalmi = torch.load("/home/ovais/xaigd_work/evalmi_10_samples/linear50/evalmi_20k_4desc_linear50_embeddings.pt", map_location="cpu", weights_only=False)
    emb_dict = {}
    emb_dict.update(emb_evalmi)
    emb_dict.update(emb_cross)
    print(f"✓ Loaded {len(emb_dict):,} 4-aspect AE-50 embeddings.", flush=True)

    # Load Text-CLS Gallery (32,269 EvalMI train samples) + AE-50 Gallery (12,832 EvalMI train samples)
    text_gal = torch.load("/home/ovais/QFormer_IQA_TTA/checkpoints/galleries/evalmi_train_gallery_layer10.pt", map_location="cpu", weights_only=False)
    ref_text_cls_raw = text_gal["text_cls"].float().to(device)
    ref_text_mu = ref_text_cls_raw.mean(dim=0, keepdim=True)
    ref_text_cls_norm = F.normalize(ref_text_cls_raw, dim=-1)
    ref_text_cls_centered = F.normalize(ref_text_cls_raw - ref_text_mu, dim=-1)
    ref_text_gts = text_gal["gt_scores"].float().to(device)

    df_train = pd.read_csv("/home/ovais/QFormer_IQA_TTA/Evalmi_new/evalmi_train_full_gen_responses_PT1.csv").dropna(subset=["gt_score"])
    train_score_map = dict(zip(df_train["image_name"], df_train["gt_score"]))
    ae50_vecs, ae50_gts = [], []
    for k, v in emb_evalmi.items():
        if k in train_score_map:
            ae50_vecs.append(F.normalize(v.float(), dim=-1).reshape(-1))
            ae50_gts.append(float(train_score_map[k]))
    ref_ae50_raw = torch.stack(ae50_vecs).to(device)
    ref_ae50_mu = ref_ae50_raw.mean(dim=0, keepdim=True)
    ref_ae50_norm = F.normalize(ref_ae50_raw, dim=-1)
    ref_ae50_centered = F.normalize(ref_ae50_raw - ref_ae50_mu, dim=-1)
    ref_ae50_gts = torch.tensor(ae50_gts, device=device, dtype=torch.float32)
    print(f"✓ Loaded Dual Retrieval Galleries: {len(ref_text_gts):,} Text-CLS prototypes & {len(ref_ae50_gts):,} AE-50 4-Aspect prototypes.", flush=True)

    # =========================================================================
    # PART A: Step-by-Step Trace on the 4 Inspected Cross-Dataset Images
    # =========================================================================
    print("\n" + "=" * 95)
    print("PART A: MAR-TTA STEP-BY-STEP TRACE ON THE 4 INSPECTED CROSS-DATASET SAMPLES")
    print("=" * 95, flush=True)

    ds_aghi = CrossDatasetEval(
        "/home/ovais/QFormer_IQA_TTA/checkpoints/cross_dataset_4desc/AGHI-QA_4desc.csv",
        "/home/ovais/dataset_extract/AGHI-QA/images/images",
        "/home/ovais/QFormer_IQA_TTA/evaluation/cross_database/important split files/AGHI-QA/aghiqa_test_full_gen_responses_PT1.csv",
        emb_dict,
    )
    ds_a20k = CrossDatasetEval(
        "/home/ovais/QFormer_IQA_TTA/checkpoints/cross_dataset_4desc/A20K_4desc.csv",
        "/home/ovais/QFormer_IQA_TTA/remote_mirror/media/parth/021f75bf-bae8-49ef-86a5-28ca19171835/parth/dataset/agiqa-20k/AIGCQA-30K-Image/train",
        "/home/ovais/QFormer_IQA_TTA/evaluation/cross_database/important split files/A20K_new/A20k_test_full_PT1_normalized.csv",
        emb_dict,
    )
    ds_qeval = CrossDatasetEval(
        "/home/ovais/QFormer_IQA_TTA/checkpoints/cross_dataset_4desc/Q-Eval_4desc.csv",
        "/home/ovais/QFormer_IQA_TTA/remote_mirror/media/parth/021f75bf-bae8-49ef-86a5-28ca19171835/parth/dataset/Q-Eval-100K",
        "/home/ovais/QFormer_IQA_TTA/evaluation/cross_database/important split files/QEval_new/qeval_test_full_gen_responses_PT1_normalized.csv",
        emb_dict,
    )

    target_4 = [
        ("A20K (Low 15%)", ds_a20k, "SD1.4_0453.png"),
        ("A20K (High 85%)", ds_a20k, "SDXL_Turbo_0778.png"),
        ("Q-Eval (Med 50%)", ds_qeval, "Images/midjourney-en/00429.jpeg"),
        ("AGHI-QA (Cutout Mustache)", ds_aghi, "deepfly_214_一个留胡子的男人在咖啡店的真实照片。.png"),
    ]

    part_a_records = []
    for label, ds_obj, img_name in target_4:
        matches = ds_obj.df.index[ds_obj.df["image_name"] == img_name].tolist()
        if not matches:
            continue
        item = ds_obj[matches[0]]
        img_t = item["image"].unsqueeze(0).to(device)
        tgt_emb = item["desc_embeddings"].unsqueeze(0).to(device)
        gt_val = item["gt_score"]

        with torch.no_grad():
            img_emb = blip_base.ln_vision(blip_base.visual_encoder(img_t)).float()
            tok_p = blip_base.tokenizer([item["prompt"]], return_tensors="pt", padding=True, truncation=True).to(device)

            # Compute Hybrid Retrieved Pseudo-MOS (AE-50 KNN + Text-CLS KNN)
            q_ae = F.normalize(tgt_emb.squeeze(0), dim=-1).reshape(1, -1)
            q_ae = F.normalize(q_ae, dim=-1)
            sims_ae = torch.mm(q_ae, ref_ae50_norm.t()).squeeze(0)
            v_ae, idx_ae = sims_ae.topk(10)
            y_ret_ae = float((F.softmax(v_ae / 0.05, dim=0) * ref_ae50_gts[idx_ae]).sum().item())

            t_cls_4 = node_l4.forward_text_unimodal([item["quality_desc"]])
            t_cls_10 = node_l10.forward_text_unimodal([item["quality_desc"]])
            t_proj_4 = F.normalize(node_l4.text_proj(t_cls_4), dim=-1)
            t_proj_10 = F.normalize(node_l10.text_proj(t_cls_10), dim=-1)

            q_tc = F.normalize(t_cls_10, dim=-1)
            sims_tc = torch.mm(q_tc, ref_text_cls_norm.t()).squeeze(0)
            v_tc, idx_tc = sims_tc.topk(10)
            y_ret_tc = float((F.softmax(v_tc / 0.05, dim=0) * ref_text_gts[idx_tc]).sum().item())

            y_ret_hybrid = 0.5 * y_ret_ae + 0.5 * y_ret_tc

        p0_l4, pf_l4, trace_l4 = run_mar_tta_on_item(
            node_l4, img_emb, tok_p.input_ids, tok_p.attention_mask,
            tgt_emb, t_proj_4, y_ret_hybrid,
            steps=5, lr=1e-3, itc_weight=0.5, ret_weight=0.5, use_ood_gate=False, return_trace=True
        )
        p0_l10, pf_l10, trace_l10 = run_mar_tta_on_item(
            node_l10, img_emb, tok_p.input_ids, tok_p.attention_mask,
            tgt_emb, t_proj_10, y_ret_hybrid,
            steps=5, lr=1e-3, itc_weight=0.5, ret_weight=0.5, use_ood_gate=False, return_trace=True
        )

        # Dual-Layer (L4 + L10) trajectory
        dual_trace = [0.5 * (t4["pred"] + t10["pred"]) for t4, t10 in zip(trace_l4, trace_l10)]
        trace_str = " -> ".join([f"S{i}:{v:.4f}" for i, v in enumerate(dual_trace)])
        delta = dual_trace[-1] - dual_trace[0]
        err_before = abs(dual_trace[0] - gt_val)
        err_after = abs(dual_trace[-1] - gt_val)

        print(f"\n[{label}] {img_name}")
        print(f"  GT Score = {gt_val:.4f} | Retrieved Pseudo-MOS = {y_ret_hybrid:.4f} (AE-50={y_ret_ae:.4f}, TextCLS={y_ret_tc:.4f})")
        print(f"  Layer 4  : {p0_l4:.4f} -> {pf_l4:.4f} (Δ={pf_l4 - p0_l4:+.4f})")
        print(f"  Layer 10 : {p0_l10:.4f} -> {pf_l10:.4f} (Δ={pf_l10 - p0_l10:+.4f})")
        print(f"  Dual L4+10 Trace: {trace_str} | ΔMOS={delta:+.4f} | AbsErr: {err_before:.4f} -> {err_after:.4f}", flush=True)

        part_a_records.append({
            "label": label,
            "image_name": img_name,
            "gt_score": gt_val,
            "y_ret_hybrid": y_ret_hybrid,
            "y_ret_ae50": y_ret_ae,
            "y_ret_textcls": y_ret_tc,
            "l4_before": p0_l4,
            "l4_after": pf_l4,
            "l10_before": p0_l10,
            "l10_after": pf_l10,
            "dual_trace": dual_trace,
            "err_before": err_before,
            "err_after": err_after,
        })

    # =========================================================================
    # PART B: Full Multi-Dataset Quantitative Evaluation
    # =========================================================================
    print("\n" + "=" * 95)
    print("PART B: BENCHMARK EVALUATION ACROSS AGHI-QA (800), A20K (1320), Q-EVAL (500), EVALMI-TEST (500)")
    print("=" * 95, flush=True)

    ds_evalmi = CrossDatasetEval(
        "/home/ovais/QFormer_IQA_TTA/Evalmi_new/evalmi_test_full_gen_responses_PT1.csv",
        "/home/ovais/EvalMi-50K",
        None,
        emb_dict,
        sample_n=500,
    )
    ds_qeval_sub = CrossDatasetEval(
        "/home/ovais/QFormer_IQA_TTA/checkpoints/cross_dataset_4desc/Q-Eval_4desc.csv",
        "/home/ovais/QFormer_IQA_TTA/remote_mirror/media/parth/021f75bf-bae8-49ef-86a5-28ca19171835/parth/dataset/Q-Eval-100K",
        "/home/ovais/QFormer_IQA_TTA/evaluation/cross_database/important split files/QEval_new/qeval_test_full_gen_responses_PT1_normalized.csv",
        emb_dict,
        sample_n=500,
    )

    benchmark_list = [
        ("AGHI-QA (Full 800)", ds_aghi),
        ("A20K (Full 1320)", ds_a20k),
        ("Q-Eval (Stratified 500)", ds_qeval_sub),
        ("EvalMI-Test (Stratified 500)", ds_evalmi),
    ]

    part_b_summary = {}
    for b_name, ds_obj in benchmark_list:
        t_start = time.time()
        print(f"\n--- Running Benchmark: {b_name} (N={len(ds_obj)}) ---", flush=True)
        loader = DataLoader(ds_obj, batch_size=32, shuffle=False, num_workers=4)

        # Step 1: Fast batch extraction of frozen ViT embeddings & Unimodal Text features
        all_img_embs = []
        all_prompts = []
        all_descs = []
        all_tgt_embs = []
        all_gts = []
        all_tcls_l4 = []
        all_tcls_l10 = []

        with torch.no_grad():
            for batch in tqdm(loader, desc=f"Extracting ViT+Text [{b_name}]"):
                imgs = batch["image"].to(device)
                img_emb = blip_base.ln_vision(blip_base.visual_encoder(imgs)).float().cpu()
                all_img_embs.append(img_emb)
                all_prompts.extend(batch["prompt"])
                all_descs.extend(batch["quality_desc"])
                all_tgt_embs.append(batch["desc_embeddings"])
                all_gts.extend(batch["gt_score"].tolist())

                t4 = node_l4.forward_text_unimodal(batch["quality_desc"]).cpu()
                t10 = node_l10.forward_text_unimodal(batch["quality_desc"]).cpu()
                all_tcls_l4.append(t4)
                all_tcls_l10.append(t10)

        img_embs_cat = torch.cat(all_img_embs, dim=0)
        tgt_embs_cat = torch.cat(all_tgt_embs, dim=0)
        tcls_l4_cat = torch.cat(all_tcls_l4, dim=0).to(device)
        tcls_l10_cat = torch.cat(all_tcls_l10, dim=0).to(device)
        gts_np = np.array(all_gts, dtype=np.float64)

        # Compute batch-centered Hybrid Retrieval Pseudo-Labels
        with torch.no_grad():
            # Centered Text-CLS KNN
            tc_mu = tcls_l10_cat.mean(dim=0, keepdim=True)
            tc_centered = F.normalize(tcls_l10_cat - tc_mu, dim=-1)
            sims_tc = tc_centered @ ref_text_cls_centered.t()
            v_tc, idx_tc = sims_tc.topk(10, dim=-1)
            w_tc = F.softmax(v_tc / 0.05, dim=-1)
            y_ret_tc_all = (w_tc * ref_text_gts[idx_tc]).sum(dim=-1).cpu().numpy()

            # Centered AE-50 KNN
            ae_flat = F.normalize(tgt_embs_cat.to(device), dim=-1).reshape(len(ds_obj), -1)
            ae_mu = ae_flat.mean(dim=0, keepdim=True)
            ae_centered = F.normalize(ae_flat - ae_mu, dim=-1)
            sims_ae = ae_centered @ ref_ae50_centered.t()
            v_ae, idx_ae = sims_ae.topk(10, dim=-1)
            w_ae = F.softmax(v_ae / 0.05, dim=-1)
            y_ret_ae_all = (w_ae * ref_ae50_gts[idx_ae]).sum(dim=-1).cpu().numpy()

            y_ret_hybrid_all = 0.5 * y_ret_tc_all + 0.5 * y_ret_ae_all

            tproj_l4_all = F.normalize(node_l4.text_proj(tcls_l4_cat), dim=-1)
            tproj_l10_all = F.normalize(node_l10.text_proj(tcls_l10_cat), dim=-1)

        # Step 2: Episodic TTA per test sample
        zs_l4, tta_phase2_l4, mar_l4 = [], [], []
        zs_l10, tta_phase2_l10, mar_l10 = [], [], []

        for i in tqdm(range(len(ds_obj)), desc=f"Episodic MAR-TTA [{b_name}]"):
            ie = img_embs_cat[i : i + 1].to(device)
            te = tgt_embs_cat[i : i + 1].to(device)
            tok_p = blip_base.tokenizer([all_prompts[i]], return_tensors="pt", padding=True, truncation=True).to(device)
            y_r = float(y_ret_hybrid_all[i])

            # Phase 2 TTA (Desc + 0.5 ITC, ret_weight=0.0, no gate)
            p0_4, p_ph2_4 = run_mar_tta_on_item(
                node_l4, ie, tok_p.input_ids, tok_p.attention_mask,
                te, tproj_l4_all[i : i + 1], y_r,
                steps=5, lr=1e-3, itc_weight=0.5, ret_weight=0.0, use_ood_gate=False
            )
            p0_10, p_ph2_10 = run_mar_tta_on_item(
                node_l10, ie, tok_p.input_ids, tok_p.attention_mask,
                te, tproj_l10_all[i : i + 1], y_r,
                steps=5, lr=1e-3, itc_weight=0.5, ret_weight=0.0, use_ood_gate=False
            )

            # Proposed MAR-TTA (Desc + 0.5 ITC + Gated Hybrid Retrieval + Cross-Attn Biases)
            _, p_mar_4 = run_mar_tta_on_item(
                node_l4, ie, tok_p.input_ids, tok_p.attention_mask,
                te, tproj_l4_all[i : i + 1], y_r,
                steps=5, lr=1e-3, itc_weight=0.5, ret_weight=0.35, ood_gate_thresh=0.14, use_ood_gate=True
            )
            _, p_mar_10 = run_mar_tta_on_item(
                node_l10, ie, tok_p.input_ids, tok_p.attention_mask,
                te, tproj_l10_all[i : i + 1], y_r,
                steps=5, lr=1e-3, itc_weight=0.5, ret_weight=0.35, ood_gate_thresh=0.14, use_ood_gate=True
            )

            zs_l4.append(p0_4)
            tta_phase2_l4.append(p_ph2_4)
            mar_l4.append(p_mar_4)

            zs_l10.append(p0_10)
            tta_phase2_l10.append(p_ph2_10)
            mar_l10.append(p_mar_10)

        zs_l4, tta_phase2_l4, mar_l4 = np.array(zs_l4), np.array(tta_phase2_l4), np.array(mar_l4)
        zs_l10, tta_phase2_l10, mar_l10 = np.array(zs_l10), np.array(tta_phase2_l10), np.array(mar_l10)

        zs_dual = 0.5 * (zs_l4 + zs_l10)
        ph2_dual = 0.5 * (tta_phase2_l4 + tta_phase2_l10)
        mar_dual = 0.5 * (mar_l4 + mar_l10)

        # Also evaluate Adaptive Variance-Weighted Multi-Layer Fusion + Retrieval Residual
        mar_adaptive = 0.85 * mar_dual + 0.15 * y_ret_hybrid_all
        # On in-distribution where mean discrepancy is small, gate out residual
        mean_disc = float(np.mean(np.abs(zs_dual - y_ret_hybrid_all)))
        if mean_disc < 0.13:
            mar_adaptive = mar_dual

        configs = [
            ("Layer 4 Zero-Shot", zs_l4),
            ("Layer 4 Phase-2 TTA (Desc+ITC)", tta_phase2_l4),
            ("Layer 4 MAR-TTA (Ours)", mar_l4),
            ("Layer 10 Zero-Shot", zs_l10),
            ("Layer 10 Phase-2 TTA (Desc+ITC)", tta_phase2_l10),
            ("Layer 10 MAR-TTA (Ours)", mar_l10),
            ("Dual (L4+L10) Zero-Shot", zs_dual),
            ("Dual (L4+L10) Phase-2 TTA", ph2_dual),
            ("Dual (L4+L10) MAR-TTA (Ours)", mar_dual),
            ("Dual (L4+L10) MAR-TTA + Ret-Ens", mar_adaptive),
        ]

        print(f"\nResults for {b_name} ({time.time() - t_start:.1f}s):")
        print(f"  {'Method':<36} | {'SRCC':<8} | {'PLCC':<8}")
        print("  " + "-" * 60)
        ds_res = {}
        for c_name, preds_arr in configs:
            s, p = compute_srcc_plcc(preds_arr, gts_np)
            ds_res[c_name] = {"srcc": s, "plcc": p}
            print(f"  {c_name:<36} | {s:.4f}   | {p:.4f}", flush=True)
        part_b_summary[b_name] = ds_res

    out_json = "/home/ovais/QFormer_IQA_TTA/checkpoints/qformer_lora_2b/mar_tta_framework_results.json"
    with open(out_json, "w") as f:
        json.dump({"part_a_samples": part_a_records, "part_b_benchmarks": part_b_summary}, f, indent=2)
    print(f"\n✓ Saved complete MAR-TTA results to {out_json}", flush=True)


if __name__ == "__main__":
    main()
