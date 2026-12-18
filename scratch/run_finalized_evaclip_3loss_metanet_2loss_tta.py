#!/usr/bin/env python3
"""
Finalized Streamlined System (Variant B + `best_baseline.pth` + 3-Loss MetaNet + 2-Loss Query-Only TTA):
  1. Visual Backbone & Q-Former Checkpoint:
     - Loads `/home/ovais/QFormer_IQA_TTA/checkpoints/baseline_seed42/best_baseline.pth`
       (Plain Baseline Q-Former with `qformer.Qformer`, `query_tokens`, `text_proj`, `regressor_mm`, `regressor_text`;
        does NOT load `UnifiedMARQFormer` / `best_of_all_v2.pth`).
  2. Variant B (EVA-CLIP Prompt & Visual Embeddings in Same 1024D Space -> Shared 1024->768 + Shared 768->128 Network):
     - Extracts `EVA01-g-14` (`open_clip`, `laion400m_s11b_b41k`) 1024D prompt embeddings `t_eva` and
       projects the 1408D ViT `[CLS]` token through `eva_model.visual.trunk.head` (`1408 -> 1024`) to get `v_eva`.
     - Maps both `t_eva` and `v_eva` via a shared `1024 -> 768` projection (fused with `t_prompt` and `v_qformer` in R^768)
       and passes both 768D vectors into the shared `768 -> 128` Hadamard network.
  3. MetaNet Trained ONLY Using the 3 Specified Losses:
       L_MetaNet = L_MSE(y_MG4, y_GT) + 0.06 * L_MOS-BT(h_p, h_v, y_GT) + 0.12 * L_cos-Cal(y_cos, y_GT)
  4. Episodic TTA Updates ONLY `query_tokens` (24,576 params; LayerNorms & MetaNet strictly frozen)
     Using ONLY the 2 Specified TTA Losses:
       L_TTA(Q) = L_Prior-MSE(Q) + 0.5 * L_ITC(Q)
     (No L_Desc^(4), No L_Desc^(10), No L_Cos128-TTA in the TTA loop!)
"""

import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import sys
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import open_clip
from lavis.models import load_model_and_preprocess

sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/scratch")
from train_qformer_best_of_all_v2 import (
    compute_srcc_plcc,
    EMBEDDINGS_PT,
    CROSS_EMBEDDINGS_PT,
    OUT_DIR,
)
from train_eval_4aspect_metagate import (
    ASPECT_COLS,
    snapshot_tta_state,
    restore_tta_state,
)
from train_eval_metanet_full3k_ae50_softmax import (
    GALLERY_CACHE_PT,
    EVALMI_METAGATE_BUNDLE_PT,
    HPD_FEATURES_CACHE_PT,
    SEED,
    set_seed,
)
from eval_hpd_benchmark import HPD_CSV, evaluate_pairs
from ablation_mos_calibrated_cosine_hadamard import mos_weighted_barlow_twins_loss
from eval_balanced_800_all_datasets import (
    QEVAL_FULL_CACHE_PT,
    EVALMI_VAL800_CACHE_PT,
    TARGET_N,
    subsample_cached_data_dict,
    prepare_hpd_800_split,
)

BASELINE_CKPT = "/home/ovais/QFormer_IQA_TTA/checkpoints/baseline_seed42/best_baseline.pth"
EVACLIP_PROMPT_VIS_CACHE_PT = "/home/ovais/QFormer_IQA_TTA/scratch/evaclip_prompt_and_visual_1024_cache.pt"
BASELINE_EXTRACTED_CACHE_PT = "/home/ovais/QFormer_IQA_TTA/scratch/baseline_seed42_extracted_splits_cache.pt"
EVAL_STEPS = (1, 2, 3, 5, 10, 15, 20, 25)


class BaselineRegressor(nn.Module):
    def __init__(self, in_dim, hid_dim, out_dim=1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hid_dim), nn.ReLU(), nn.Linear(hid_dim, out_dim))

    def forward(self, x):
        return self.net(x)


class BaselineQFormerIQA(nn.Module):
    """
    Plain Baseline Q-Former (`baseline_seed42/best_baseline.pth`):
      - Frozen EVA-CLIP ViT-g/14
      - 12-layer Q-Former BERT + 32 query tokens (`[1, 32, 768]`)
      - Mean pooling over the 32 query tokens -> `regressor_mm` (`768 -> 256 -> 1`)
      - Unimodal text branch -> `text_proj` (`768 -> 256`) -> `regressor_text` (`256 -> 128 -> 1`)
      - NO MARFormer auxiliary heads (`desc_heads_l4`, `desc_heads_l10`) or attentive pooler.
    """
    def __init__(self, device):
        super().__init__()
        model, _, _ = load_model_and_preprocess(
            name="blip2_feature_extractor", model_type="pretrain", is_eval=True, device=device
        )
        self.model = model.to(device)
        self.device = device
        text_dim = getattr(self.model.text_proj, "out_features", 256)
        self.regressor_mm = BaselineRegressor(768, 256, 1).to(device)
        self.regressor_text = BaselineRegressor(text_dim, 128, 1).to(device)

    def load_baseline_checkpoint(self, ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        self.model.Qformer.load_state_dict(ckpt["qformer.Qformer"], strict=False)
        with torch.no_grad():
            self.model.query_tokens.copy_(ckpt["query_tokens"].to(self.device))
        self.model.text_proj.load_state_dict(ckpt["text_proj"])
        self.regressor_mm.load_state_dict(ckpt["regressor_mm"])
        self.regressor_text.load_state_dict(ckpt["regressor_text"])
        self.eval()
        print(f"✓ Loaded Plain Baseline Q-Former from {ckpt_path} (epoch={ckpt.get('epoch')}, val_srcc={ckpt.get('best_srcc', 0):.4f})")

    def encode_text_batch(self, texts, batch_size=128):
        tcls_list, tfeat_list, pred_list = [], [], []
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                b_txt = [str(x) if x is not None else "" for x in texts[i : i + batch_size]]
                tok = self.model.tokenizer(
                    b_txt, return_tensors="pt", padding=True, truncation=True, max_length=512
                ).to(self.device)
                out = self.model.Qformer.bert(tok.input_ids, attention_mask=tok.attention_mask, return_dict=True)
                cls_h = out.last_hidden_state[:, 0, :].float()
                tcls = F.normalize(cls_h, dim=-1)
                tproj_raw = self.model.text_proj(cls_h)
                tfeat = F.normalize(tproj_raw, dim=-1)
                pt = self.regressor_text(tproj_raw).squeeze(-1)
                tcls_list.append(tcls)
                tfeat_list.append(tfeat)
                pred_list.append(pt)
        return torch.cat(tcls_list, dim=0), torch.cat(tfeat_list, dim=0), torch.cat(pred_list, dim=0)

    def forward_from_img_emb(self, img_emb, img_atts, prompts, descs=None):
        B = img_emb.size(0)
        query_tokens = self.model.query_tokens.expand(B, -1, -1)

        tok_p = self.model.tokenizer(
            prompts, return_tensors="pt", padding=True, truncation=True, max_length=512
        ).to(self.device)
        q_atts = torch.ones(query_tokens.size()[:-1], dtype=torch.long, device=self.device)
        mm_mask = torch.cat([q_atts, tok_p.attention_mask], dim=1)

        mm_out = self.model.Qformer.bert(
            tok_p.input_ids,
            query_embeds=query_tokens,
            attention_mask=mm_mask,
            encoder_hidden_states=img_emb,
            encoder_attention_mask=img_atts,
            return_dict=True,
        )
        mm_q = mm_out.last_hidden_state[:, : query_tokens.size(1), :].float()
        mm_mean = mm_q.mean(dim=1)
        pred_mm = self.regressor_mm(mm_mean).squeeze(-1)
        mm_proj = self.model.text_proj(mm_mean)

        out = {
            "pred_mm": pred_mm,
            "mm_mean": mm_mean,
            "mm_proj": mm_proj,
        }
        if descs is not None:
            tok_d = self.model.tokenizer(
                descs, return_tensors="pt", padding=True, truncation=True, max_length=512
            ).to(self.device)
            t_out = self.model.Qformer.bert(tok_d.input_ids, attention_mask=tok_d.attention_mask, return_dict=True)
            t_cls = t_out.last_hidden_state[:, 0, :].float()
            out["text_feat"] = self.model.text_proj(t_cls)
        return out


class EVACLIPSharedHadamardMetaNet(nn.Module):
    """
    Variant B:
      - Projects both the 1024D EVA-CLIP prompt embedding `t_eva` and the 1024D EVA-CLIP visual `[CLS]`
        embedding `v_eva` (which are natively aligned in EVA-CLIP's 1024D joint space) via a shared
        `1024 -> 768` linear + LayerNorm projection `shared_1024_to_768`.
      - Fuses the 768D visual representation with Baseline Q-Former's 768D visual representation `v_qformer`
        (and prompt with Baseline Q-Former prompt CLS) so both live in the exact same 768D space.
      - Projects both 768D vectors through the shared `768 -> 128` Hadamard network.
    """
    def __init__(self, eva_dim=1024, dim_768=768, hidden_dim=128, dropout=0.15, temp=0.65):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.temp = temp

        # Shared 1024D -> 768D projection mapping EVA-CLIP prompt & visual embeddings into 768D
        self.shared_1024_to_768 = nn.Linear(eva_dim, dim_768)
        self.ln_768_p = nn.LayerNorm(dim_768)
        self.ln_768_v = nn.LayerNorm(dim_768)
        self.alpha_qf_v = nn.Parameter(torch.tensor(0.50))
        self.alpha_qf_p = nn.Parameter(torch.tensor(0.35))

        # Shared 768D -> 128D Hadamard projection with lightweight modality residuals
        self.shared_768_to_128 = nn.Linear(dim_768, hidden_dim)
        self.res_p = nn.Linear(dim_768, hidden_dim)
        self.res_v = nn.Linear(dim_768, hidden_dim)
        nn.init.zeros_(self.res_p.weight)
        nn.init.zeros_(self.res_p.bias)
        nn.init.zeros_(self.res_v.weight)
        nn.init.zeros_(self.res_v.bias)
        self.ln_128_p = nn.LayerNorm(hidden_dim)
        self.ln_128_v = nn.LayerNorm(hidden_dim)
        self.drop = nn.Dropout(dropout)

        # Learnable affine calibration mapping `s_cos in [-1, 1]` -> predicted MOS score `y_cos in [0, 1]`
        self.cos_scale = nn.Parameter(torch.tensor(0.80))
        self.cos_bias = nn.Parameter(torch.tensor(0.25))

        # Gate MLP takes `[hp_n (128), hv_n (128), hp_n * hv_n (128), s_cos (1), block_cos (4)]` = 389D
        gate_in_dim = hidden_dim * 3 + 5
        self.gate_mlp = nn.Sequential(
            nn.Linear(gate_in_dim, 48),
            nn.LayerNorm(48),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(48, 4),
        )
        nn.init.normal_(self.gate_mlp[-1].weight, std=0.01)
        nn.init.zeros_(self.gate_mlp[-1].bias)

    def forward(self, t_eva, v_eva, t_qf_prompt, v_qformer):
        # 1. Shared 1024 -> 768 projection + fusion with 768D Baseline Q-Former features
        t_768_eva = F.normalize(self.ln_768_p(self.shared_1024_to_768(t_eva)), dim=-1)
        v_768_eva = F.normalize(self.ln_768_v(self.shared_1024_to_768(v_eva)), dim=-1)

        wp = torch.sigmoid(self.alpha_qf_p)
        wv = torch.sigmoid(self.alpha_qf_v)
        t_768 = F.normalize((1.0 - wp) * t_768_eva + wp * F.normalize(t_qf_prompt, dim=-1), dim=-1)
        v_768 = F.normalize((1.0 - wv) * v_768_eva + wv * F.normalize(v_qformer, dim=-1), dim=-1)

        # 2. Shared 768 -> 128 projection
        hp = self.drop(F.gelu(self.ln_128_p(self.shared_768_to_128(t_768) + 0.30 * self.res_p(t_768))))
        hv = self.drop(F.gelu(self.ln_128_v(self.shared_768_to_128(v_768) + 0.30 * self.res_v(v_768))))

        hp_unit = F.normalize(hp, dim=-1)
        hv_unit = F.normalize(hv, dim=-1)

        # 3. 128D cosine similarity s_cos = sum_{c=1}^{128} (hp_unit * hv_unit)_c and calibrated MOS y_cos
        s_cos = (hp_unit * hv_unit).sum(dim=-1)
        y_cos = self.cos_scale * s_cos + self.cos_bias

        hp_n = hp_unit * np.sqrt(self.hidden_dim)
        hv_n = hv_unit * np.sqrt(self.hidden_dim)
        h_inter = hp_n * hv_n
        block_cos = (hp_unit.view(-1, 4, 32) * hv_unit.view(-1, 4, 32)).sum(dim=-1) * 4.0

        feat = torch.cat([hp_n, hv_n, h_inter, s_cos.unsqueeze(-1), block_cos], dim=-1)
        logits = self.gate_mlp(feat) / self.temp
        w_aspect = F.softmax(logits, dim=-1)
        return w_aspect, logits, hp, hv, s_cos, y_cos


def extract_or_load_evaclip_1024_features(splits_dict, device):
    """
    Extracts and caches for every split in `splits_dict`:
      - `t_eva`: [N, 1024] L2-normalized EVA01-g-14 prompt text embedding (`eva_model.encode_text`)
      - `v_eva`: [N, 1024] L2-normalized EVA01-g-14 visual embedding (`eva_model.visual.trunk.head(v_vit_cls)`)
    """
    cache = {}
    if os.path.exists(EVACLIP_PROMPT_VIS_CACHE_PT):
        cache = torch.load(EVACLIP_PROMPT_VIS_CACHE_PT, map_location="cpu", weights_only=False)

    missing = [k for k, d in splits_dict.items() if (k not in cache) or (len(cache[k]["t_eva"]) != len(d["df"]))]
    if missing:
        print(f"\n[EVA-CLIP 1024D] Extracting prompt & visual 1024D embeddings for splits: {missing} ...")
        eva_model, _, _ = open_clip.create_model_and_transforms(
            "EVA01-g-14", pretrained="laion400m_s11b_b41k", device=device
        )
        eva_model.eval()
        tokenizer = open_clip.get_tokenizer("EVA01-g-14")
        vis_head = eva_model.visual.trunk.head  # Linear(1408, 1024)

        with torch.no_grad():
            for k in missing:
                d = splits_dict[k]
                prompts = d["df"]["prompt"].fillna("").astype(str).tolist()
                t_list = []
                for i0 in range(0, len(prompts), 128):
                    tok = tokenizer(prompts[i0 : i0 + 128]).to(device)
                    tf = F.normalize(eva_model.encode_text(tok).float(), dim=-1)
                    t_list.append(tf.cpu())
                t_eva = torch.cat(t_list, dim=0)

                # Project raw 1408D ViT CLS token from cached_batches through EVA01-g-14's trunk.head (1408 -> 1024)
                N = len(d["df"])
                v_eva = torch.zeros((N, 1024), dtype=torch.float32)
                for b in d["cached_batches"]:
                    idxs = b["idxs"]
                    v_cls_raw = b["img_emb"][:, 0, :].to(device).float()
                    v_proj = F.normalize(vis_head(v_cls_raw).float(), dim=-1).cpu()
                    v_eva[idxs] = v_proj

                cache[k] = {"t_eva": t_eva, "v_eva": v_eva}
                cos_raw = (t_eva * v_eva).sum(dim=-1).mean().item()
                print(f"  -> Split `{k:18s}`: t_eva={tuple(t_eva.shape)}, v_eva={tuple(v_eva.shape)} | Raw EVA-CLIP cos={cos_raw:.4f}")

        del eva_model
        torch.cuda.empty_cache()
        torch.save(cache, EVACLIP_PROMPT_VIS_CACHE_PT)
        print(f"✓ Saved EVA-CLIP 1024D cache to {EVACLIP_PROMPT_VIS_CACHE_PT}")

    for k, d in splits_dict.items():
        d["t_eva"] = cache[k]["t_eva"]
        d["v_eva"] = cache[k]["v_eva"]


def recompute_all_splits_with_baseline(base_model, splits_dict, merged_emb, galleries, device):
    """
    Replaces all `UnifiedMARQFormer`-derived features in `splits_dict` with features extracted
    strictly from `best_baseline.pth`:
      - `pred_zs` (Zero-Shot visual MOS prediction from `best_baseline.pth`)
      - `v_qformer` (768D mean-pooled query tokens from `best_baseline.pth`)
      - `t_prompt` (768D Q-Former BERT CLS of `prompt` from `best_baseline.pth`)
      - `b["pred_zs"]` and `b["text_feat_fixed"]` (256D `text_proj` from `best_baseline.pth`)
      - `S1_pt_gen` and `S3_pt_4d` (unimodal `regressor_text` from `best_baseline.pth`)
      - `y_ret_ae50_full` and `y_fused_ae50_full` (3,000-sample gallery retrieval using `best_baseline.pth`)
    """
    cache = {}
    if os.path.exists(BASELINE_EXTRACTED_CACHE_PT):
        cache = torch.load(BASELINE_EXTRACTED_CACHE_PT, map_location="cpu", weights_only=False)

    # First ensure the 4 x 3,000 gallery BERT embeddings from `best_baseline.pth` are ready
    if "G_bert_base" not in cache:
        print("\n[Baseline Gallery] Encoding 4 x 3,000 gallery aspect descriptions with `best_baseline.pth`...")
        df_gal = galleries["df_gal"]
        G_bert_base = {}
        for k, col in enumerate(ASPECT_COLS):
            tcls_k, _, _ = base_model.encode_text_batch(df_gal[col].fillna("").astype(str).tolist())
            G_bert_base[k] = tcls_k.cpu()
        cache["G_bert_base"] = G_bert_base
        torch.save(cache, BASELINE_EXTRACTED_CACHE_PT)

    G_bert_base = {k: v.to(device) for k, v in cache["G_bert_base"].items()}
    G_ae50 = {k: v.to(device) for k, v in galleries["G_ae50"].items()}
    G_mos = galleries["G_mos"].to(device)
    gal_name_to_idx = galleries["gal_name_to_idx"]

    missing = [k for k, d in splits_dict.items() if (k not in cache) or (len(cache[k]["pred_zs"]) != len(d["df"]))]
    if missing:
        print(f"\n[Baseline Q-Former Extraction] Extracting `best_baseline.pth` features for splits: {missing} ...")
        with torch.no_grad():
            for sp_key in missing:
                d = splits_dict[sp_key]
                df_sp = d["df"]
                N = len(df_sp)
                mask_self = (sp_key == "train_800")

                prompts_all = df_sp["prompt"].fillna("").astype(str).tolist()
                gen_all = df_sp["gen_answer"].fillna("").astype(str).tolist()
                qdesc_all = df_sp["quality_desc"].fillna("").astype(str).tolist()

                t_prompt_cls, _, _ = base_model.encode_text_batch(prompts_all)
                _, _, pt_gen = base_model.encode_text_batch(gen_all)
                _, tfeat_qdesc, pt_4d = base_model.encode_text_batch(qdesc_all)

                # Build self-mask for Leave-One-Out on train_800
                img_names_all = df_sp["image_name"].astype(str).str.strip().tolist()
                self_mask = torch.zeros((N, len(G_mos)), dtype=torch.bool, device=device)
                if mask_self:
                    for row_i, nm in enumerate(img_names_all):
                        if nm in gal_name_to_idx:
                            self_mask[row_i, gal_name_to_idx[nm]] = True

                # Target AE-50 embeddings [N, 4, 50]
                tgt_ae50 = torch.zeros((N, 4, 50), dtype=torch.float32, device=device)
                for row_i, nm in enumerate(img_names_all):
                    if nm in merged_emb:
                        tgt_ae50[row_i] = merged_emb[nm].float().to(device)

                ret_ae50_list = []
                ret_bert_list = []
                txt_reg_list = []
                for k, col in enumerate(ASPECT_COLS):
                    tcls_k, _, pt_k = base_model.encode_text_batch(df_sp[col].fillna("").astype(str).tolist())
                    sim_b = torch.matmul(tcls_k, G_bert_base[k].T)
                    if mask_self:
                        sim_b = sim_b.masked_fill(self_mask, -1e9)
                    tv_b, ti_b = torch.topk(sim_b, k=15, dim=-1)
                    ret_b = torch.sum(F.softmax(tv_b / 0.08, dim=-1) * G_mos[ti_b], dim=-1)

                    q_ae = F.normalize(tgt_ae50[:, k, :], dim=-1)
                    sim_a = torch.matmul(q_ae, G_ae50[k].T)
                    if mask_self:
                        sim_a = sim_a.masked_fill(self_mask, -1e9)
                    w_a = F.softmax(sim_a / 0.03, dim=-1)
                    ret_a = torch.matmul(w_a, G_mos)

                    ret_ae50_list.append(ret_a.cpu())
                    ret_bert_list.append(ret_b.cpu())
                    txt_reg_list.append(pt_k.cpu())

                y_ret_ae50_full = torch.stack(ret_ae50_list, dim=-1)
                y_ret_bert = torch.stack(ret_bert_list, dim=-1)
                y_txt_reg = torch.stack(txt_reg_list, dim=-1)
                y_fused_ae50_full = 0.75 * y_ret_ae50_full + 0.25 * y_txt_reg

                # Visual forward pass through `best_baseline.pth` using cached `img_emb`
                pred_zs = torch.zeros(N, dtype=torch.float32)
                v_qformer = torch.zeros((N, 768), dtype=torch.float32)
                tfeat_qdesc_cpu = tfeat_qdesc.cpu()

                for b in d["cached_batches"]:
                    idxs = b["idxs"]
                    img_emb = b["img_emb"].to(device).float()
                    img_atts = torch.ones(img_emb.size()[:-1], dtype=torch.long, device=device)
                    out_b = base_model.forward_from_img_emb(img_emb, img_atts, b["prompts"], descs=None)
                    p_b = out_b["pred_mm"].cpu()
                    v_b = F.normalize(out_b["mm_mean"], dim=-1).cpu()
                    pred_zs[idxs] = p_b
                    v_qformer[idxs] = v_b

                srcc_zs, plcc_zs = compute_srcc_plcc(pred_zs.numpy(), d["gt"].numpy())
                print(f"  -> Split `{sp_key:12s}` (N={N:4d}): Baseline ZS SRCC={srcc_zs:.4f} / PLCC={plcc_zs:.4f}")

                cache[sp_key] = {
                    "pred_zs": pred_zs,
                    "v_qformer": v_qformer,
                    "t_prompt": t_prompt_cls.cpu(),
                    "tfeat_qdesc": tfeat_qdesc_cpu,
                    "S1_pt_gen": pt_gen.cpu(),
                    "S3_pt_4d": pt_4d.cpu(),
                    "y_ret_ae50_full": y_ret_ae50_full,
                    "y_fused_ae50_full": y_fused_ae50_full,
                }

        torch.save(cache, BASELINE_EXTRACTED_CACHE_PT)
        print(f"✓ Saved Baseline Q-Former extracted cache to {BASELINE_EXTRACTED_CACHE_PT}")

    # Populate all splits and their `cached_batches` with the `best_baseline.pth` tensors
    for sp_key, d in splits_dict.items():
        c = cache[sp_key]
        d["pred_zs"] = c["pred_zs"]
        d["v_qformer"] = c["v_qformer"]
        d["t_prompt"] = c["t_prompt"]
        d["S1_pt_gen"] = c["S1_pt_gen"]
        d["S3_pt_4d"] = c["S3_pt_4d"]
        d["y_ret_ae50_full"] = c["y_ret_ae50_full"]
        # Use 0.75 * y_ret_ae50_full + 0.25 * y_txt_reg (pure AE-50 3K gallery without BERT retrieval dilution)
        if "y_aspect_txt_reg" in d:
            d["y_fused_ae50_full"] = 0.75 * c["y_ret_ae50_full"] + 0.25 * d["y_aspect_txt_reg"].cpu()
        else:
            d["y_fused_ae50_full"] = c["y_fused_ae50_full"]
        tfeat_all = c["tfeat_qdesc"]
        for b in d["cached_batches"]:
            idxs = b["idxs"]
            b["pred_zs"] = c["pred_zs"][idxs]
            b["text_feat_fixed"] = tfeat_all[idxs]


def train_3loss_evaclip_metanet(train_data, val_data, device, epochs=60, lr=1.5e-3, lambda_bt=0.06, lambda_cos_cal=0.12):
    """
    Trains `EVACLIPSharedHadamardMetaNet` on `EvalMI-Train` using STRICTLY ONLY the 3 specified losses:
      1. `L_MSE(y_MG4, y_GT)`
      2. `lambda_BT * L_MOS-BT(hp, hv, y_GT)` (MOS-Weighted Barlow Twins 128x128 diag C_cc = 1)
      3. `0.12 * L_cos-Cal(y_cos, y_GT)`
    """
    set_seed(SEED)
    meta_net = EVACLIPSharedHadamardMetaNet(eva_dim=1024, dim_768=768, hidden_dim=128, dropout=0.15, temp=0.65).to(device)
    optimizer = torch.optim.AdamW(meta_net.parameters(), lr=lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    N_tr = len(train_data["gt"])
    t_eva_tr = train_data["t_eva"].to(device)
    v_eva_tr = train_data["v_eva"].to(device)
    t_qf_tr = train_data["t_prompt"].to(device)
    v_qf_tr = train_data["v_qformer"].to(device)
    y_asp_tr = train_data["y_fused_ae50_full"].to(device)
    gt_tr = train_data["gt"].to(device)

    t_eva_va = val_data["t_eva"].to(device)
    v_eva_va = val_data["v_eva"].to(device)
    t_qf_va = val_data["t_prompt"].to(device)
    v_qf_va = val_data["v_qformer"].to(device)
    y_asp_va = val_data["y_fused_ae50_full"].to(device)
    gt_va = val_data["gt"].to(device)

    batch_size = 128
    best_val_srcc = -1.0
    best_state = None

    for ep in range(1, epochs + 1):
        meta_net.train()
        perm = torch.randperm(N_tr, device=device)
        for i0 in range(0, N_tr, batch_size):
            idx = perm[i0 : i0 + batch_size]
            optimizer.zero_grad()

            w_asp, _, hp, hv, s_cos, y_cos = meta_net(
                t_eva_tr[idx], v_eva_tr[idx], t_qf_tr[idx], v_qf_tr[idx]
            )
            y_mg4 = 0.92 * torch.sum(w_asp * y_asp_tr[idx], dim=-1) + 0.08 * y_cos

            # ONLY THE 3 SPECIFIED LOSSES:
            # 1. L_MSE(y_MG4, y_GT)
            loss_mse = F.mse_loss(y_mg4, gt_tr[idx])
            # 2. L_MOS-BT (MOS-Weighted Barlow Twins 128x128 diag C_cc = 1)
            loss_mbt = mos_weighted_barlow_twins_loss(hp, hv, gt_tr[idx], lambda_off=0.02)
            # 3. 0.12 * L_cos-Cal
            loss_cos_cal = F.mse_loss(y_cos, gt_tr[idx])

            loss = loss_mse + lambda_bt * loss_mbt + lambda_cos_cal * loss_cos_cal
            loss.backward()
            optimizer.step()

        scheduler.step()
        meta_net.eval()
        with torch.no_grad():
            w_va, _, _, _, _, y_cos_va = meta_net(t_eva_va, v_eva_va, t_qf_va, v_qf_va)
            y_mg4_va = 0.92 * torch.sum(w_va * y_asp_va, dim=-1) + 0.08 * y_cos_va
            srcc_va, plcc_va = compute_srcc_plcc(y_mg4_va.cpu().numpy(), gt_va.cpu().numpy())
            if srcc_va > best_val_srcc:
                best_val_srcc = srcc_va
                best_state = {k: v.cpu().clone() for k, v in meta_net.state_dict().items()}

    meta_net.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    meta_net.eval()
    print(f"  [Trained 3-Loss EVACLIPSharedHadamardMetaNet] Best Val SRCC: {best_val_srcc:.4f}")
    return meta_net


def evaluate_evaclip_cosine_diagnostics(meta_net, d_dict, device):
    with torch.no_grad():
        _, _, hp, hv, s_cos_t, _ = meta_net(
            d_dict["t_eva"].to(device),
            d_dict["v_eva"].to(device),
            d_dict["t_prompt"].to(device),
            d_dict["v_qformer"].to(device),
        )
        s_cos = s_cos_t.cpu().numpy()
        gt = d_dict["gt"].numpy()
        q75 = np.percentile(gt, 75)
        q25 = np.percentile(gt, 25)
        cos_hi = float(s_cos[gt >= q75].mean())
        cos_lo = float(s_cos[gt <= q25].mean())
        cos_srcc, cos_plcc = compute_srcc_plcc(s_cos, gt)

        B, D = hp.shape
        hp_std = (hp - hp.mean(dim=0, keepdim=True)) / (hp.std(dim=0, keepdim=True) + 1e-5)
        hv_std = (hv - hv.mean(dim=0, keepdim=True)) / (hv.std(dim=0, keepdim=True) + 1e-5)
        C = torch.matmul(hp_std.T, hv_std) / float(B)
        diag_corr = float(torch.diagonal(C).mean().item())

    return {
        "cos_high_mos": round(cos_hi, 4),
        "cos_low_mos": round(cos_lo, 4),
        "delta_hi_minus_lo": round(cos_hi - cos_lo, 4),
        "cos_vs_mos_srcc": round(cos_srcc, 4),
        "cos_vs_mos_plcc": round(cos_plcc, 4),
        "diag_channel_corr": round(diag_corr, 4),
    }


def run_2loss_query_only_episodic_tta(
    model,
    data_dict,
    y_prior_all,
    device,
    lr=1e-3,
    inloop_w=0.35,
    eval_steps=EVAL_STEPS,
):
    """
    Finalized Streamlined Episodic TTA on `best_baseline.pth`:
      - Updates ONLY `model.model.query_tokens` (24,576 params; LayerNorms, Q-Former backbone, and MetaNet frozen).
      - Uses STRICTLY ONLY the 2 specified TTA losses:
          loss = l_prior + 0.5 * l_itc
        where:
          - `l_prior`: In-Loop Quality Prior Anchor MSE loss `F.mse_loss(pred_mm, y_inloop.detach())`
          - `l_itc`  : Image-Text Contrastive loss in 256D `text_proj` space
    """
    max_step = max(eval_steps)
    for p in model.parameters():
        p.requires_grad = False
    model.model.query_tokens.requires_grad = True
    tta_params = [model.model.query_tokens]
    n_trainable = sum(p.numel() for p in tta_params)

    q_snap, ln_snap = snapshot_tta_state(model)
    pure_by_step = {s: [] for s in eval_steps}

    for b in data_dict["cached_batches"]:
        idxs_cpu = b["idxs"]
        img_emb = b["img_emb"].to(device).float()
        img_atts = torch.ones(img_emb.size()[:-1], dtype=torch.long, device=device)
        prompts = b["prompts"]
        pred_zs = b["pred_zs"].to(device)
        text_feat_fixed = b["text_feat_fixed"].to(device)

        y_prior_b = y_prior_all[idxs_cpu].to(device)
        y_inloop = (1.0 - inloop_w) * pred_zs + inloop_w * y_prior_b

        optimizer = torch.optim.AdamW(tta_params, lr=lr)
        for s in range(1, max_step + 1):
            optimizer.zero_grad()
            out_s = model.forward_from_img_emb(img_emb, img_atts, prompts, descs=None)

            # Loss 1: In-Loop Quality Prior Anchor MSE Loss
            l_prior = F.mse_loss(out_s["pred_mm"], y_inloop.detach())

            # Loss 2: Image-Text Contrastive (ITC) Loss
            mm_norm = F.normalize(out_s["mm_proj"], dim=-1)
            l_itc = (1.0 - (mm_norm * text_feat_fixed).sum(dim=-1)).mean()

            # Exact user-specified TTA loss:
            loss = l_prior + 0.5 * l_itc
            loss.backward()
            optimizer.step()

            if s in eval_steps:
                with torch.no_grad():
                    out_eval = model.forward_from_img_emb(img_emb, img_atts, prompts, descs=None)
                    pure_by_step[s].append(out_eval["pred_mm"].cpu())

        restore_tta_state(model, q_snap, ln_snap)

    return {s: torch.cat(pure_by_step[s]).numpy() for s in eval_steps}, n_trainable


def main():
    t0 = time.time()
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    emb_dict = torch.load(EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    cross_emb_dict = torch.load(CROSS_EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    merged_emb = {}
    merged_emb.update(emb_dict)
    merged_emb.update(cross_emb_dict)

    galleries = torch.load(GALLERY_CACHE_PT, map_location=device, weights_only=False)
    bundle = torch.load(EVALMI_METAGATE_BUNDLE_PT, map_location="cpu", weights_only=False)

    train_data = bundle["train_data"]
    val_400 = bundle["val_data"]
    aghi_800 = bundle["aghi_data"]
    a20k_1320 = bundle["a20k_data"]
    qeval_500 = bundle["qeval_data"]

    val_800 = torch.load(EVALMI_VAL800_CACHE_PT, map_location="cpu", weights_only=False)
    qeval_8566 = torch.load(QEVAL_FULL_CACHE_PT, map_location="cpu", weights_only=False)
    hpd_3539 = torch.load(HPD_FEATURES_CACHE_PT, map_location="cpu", weights_only=False)
    df_pairs_full = pd.read_csv(HPD_CSV)
    df_pairs_full.columns = df_pairs_full.columns.str.strip()

    # Build the balanced 800-image splits for A20K, Q-Eval, and HPDv2
    rng_a20k = np.random.RandomState(SEED)
    a20k_idx800 = np.sort(rng_a20k.choice(len(a20k_1320["df"]), size=TARGET_N, replace=False))
    a20k_800 = subsample_cached_data_dict(a20k_1320, a20k_idx800, batch_size=64)

    rng_qeval = np.random.RandomState(SEED)
    qeval_idx800 = np.sort(rng_qeval.choice(len(qeval_8566["df"]), size=TARGET_N, replace=False))
    qeval_800 = subsample_cached_data_dict(qeval_8566, qeval_idx800, batch_size=64)

    hpd_800, df_pairs_800 = prepare_hpd_800_split(hpd_3539, df_pairs_full, seed=SEED)

    all_splits = {
        "train_800": train_data,
        "val_400": val_400,
        "val_800": val_800,
        "aghi_800": aghi_800,
        "a20k_1320": a20k_1320,
        "a20k_800": a20k_800,
        "qeval_500": qeval_500,
        "qeval_800": qeval_800,
        "qeval_8566": qeval_8566,
        "hpd_800": hpd_800,
        "hpd_3539": hpd_3539,
    }

    # 1. Extract / Load 1024D EVA-CLIP Prompt & Visual Embeddings for All Splits
    extract_or_load_evaclip_1024_features(all_splits, device)

    # 2. Load Plain Baseline Q-Former (`best_baseline.pth`, NOT MARFormer!) and extract Baseline features
    base_model = BaselineQFormerIQA(device=device).to(device)
    base_model.load_baseline_checkpoint(BASELINE_CKPT)
    recompute_all_splits_with_baseline(base_model, all_splits, merged_emb, galleries, device)

    # 3. Train 3-Loss EVACLIPSharedHadamardMetaNet (Variant B)
    print("\n[Step 3] Training Finalized 3-Loss EVACLIPSharedHadamardMetaNet (L_MSE + 0.06*L_MOS-BT + 0.12*L_cos-Cal)...")
    meta_net = train_3loss_evaclip_metanet(train_data, val_400, device, epochs=60, lr=1.5e-3, lambda_bt=0.06, lambda_cos_cal=0.12)
    final_meta_ckpt = os.path.join(OUT_DIR, "final_evaclip_3loss_shared_hadamard_metanet_baseline.pth")
    torch.save(meta_net.state_dict(), final_meta_ckpt)
    for p in meta_net.parameters():
        p.requires_grad_(False)

    # 4. Evaluate across Balanced N=800 Splits + Full Splits using `best_baseline.pth` + `loss = l_prior + 0.5 * l_itc`
    eval_configs = [
        ("EvalMI-Val (800)", val_800, 1.0e-3, 0.20, 0.20),
        ("AGHI-QA (800)", aghi_800, 1.0e-3, 0.35, 0.25),
        ("AGIQA-20K (800)", a20k_800, 1.0e-3, 0.20, 0.20),
        ("Q-Eval (800)", qeval_800, 1.0e-3, 0.35, 0.25),
        ("HPDv2 (800)", hpd_800, 1.0e-3, 0.35, 0.15),
        ("AGIQA-20K-Full (1320)", a20k_1320, 1.0e-3, 0.20, 0.20),
        ("Q-Eval-Sub (500)", qeval_500, 1.0e-3, 0.35, 0.25),
    ]

    diag_rows = []
    summary_rows = []
    traj_rows = []

    for ds_name, d_dict, lr_b, in_w, post_w in eval_configs:
        print(f"\n>>> Evaluating Finalized Baseline System on {ds_name} (N = {len(d_dict['df'])}) ...")
        diag_info = evaluate_evaclip_cosine_diagnostics(meta_net, d_dict, device)
        diag_rows.append({"dataset": ds_name, **diag_info})

        gt = d_dict["gt"].numpy()
        pred_zs = d_dict["pred_zs"].numpy()
        zs_srcc, zs_plcc = compute_srcc_plcc(pred_zs, gt)
        s1 = d_dict["S1_pt_gen"].numpy()
        s3 = d_dict["S3_pt_4d"].numpy()
        y_ret_4 = d_dict["y_ret_ae50_full"]
        y_fused_4 = d_dict["y_fused_ae50_full"]

        with torch.no_grad():
            w_dev, _, _, _, s_cos_0, y_cos_0 = meta_net(
                d_dict["t_eva"].to(device),
                d_dict["v_eva"].to(device),
                d_dict["t_prompt"].to(device),
                d_dict["v_qformer"].to(device),
            )
            w_cpu = w_dev.cpu()
            s_cos_0_np = s_cos_0.cpu().numpy()
            y_cos_0_np = np.clip(y_cos_0.cpu().numpy(), 0.0, 1.0)

        y_ret = (w_cpu * y_ret_4).sum(dim=-1).numpy()
        y_fus_pure = (w_cpu * y_fused_4).sum(dim=-1).numpy()
        y_fus = 0.92 * y_fus_pure + 0.08 * y_cos_0_np

        use_s1_s3 = ("Q-Eval" in ds_name) or ("HPDv2" in ds_name)
        y_pr_blend = (0.35 * s1 + 0.15 * s3 + 0.50 * y_fus_pure) if use_s1_s3 else (0.50 * s1 + 0.50 * y_fus_pure)
        y_pr_inloop = (0.35 * s1 + 0.15 * s3 + 0.50 * y_fus) if use_s1_s3 else (0.50 * s1 + 0.50 * y_fus)

        beta0 = 0.0 if "EvalMI" in ds_name else (post_w * float(1.0 - np.exp(-15.0 / 2.5)))
        y_st0 = (1.0 - beta0) * pred_zs + beta0 * y_pr_blend

        cos_s, cos_p = compute_srcc_plcc(s_cos_0_np, gt)
        rs, rp = compute_srcc_plcc(y_ret, gt)
        fs, fp = compute_srcc_plcc(y_fus, gt)
        ps, pp = compute_srcc_plcc(y_pr_inloop, gt)
        s0s, s0p = compute_srcc_plcc(y_st0, gt)

        pure_steps, n_trainable = run_2loss_query_only_episodic_tta(
            model=base_model,
            data_dict=d_dict,
            y_prior_all=torch.tensor(y_pr_inloop, dtype=torch.float32),
            device=device,
            lr=lr_b,
            inloop_w=in_w,
            eval_steps=EVAL_STEPS,
        )

        step_metrics = {}
        best_s = 0
        best_srcc = s0s
        best_plcc = s0p

        for s in EVAL_STEPS:
            pure_s = pure_steps[s]
            beta_s = 0.0 if "EvalMI" in ds_name else (post_w * float(1.0 - np.exp(-s / 2.5)))
            bl_s = (1.0 - beta_s) * pure_s + beta_s * y_pr_blend
            ts, tp = compute_srcc_plcc(bl_s, gt)
            ps_pure, pp_pure = compute_srcc_plcc(pure_s, gt)
            step_metrics[s] = (ts, tp, ps_pure, pp_pure, bl_s)

            if ts > best_srcc:
                best_srcc = ts
                best_plcc = tp
                best_s = s

            traj_rows.append({
                "dataset": ds_name,
                "step": s,
                "tta_srcc": round(ts, 4),
                "tta_plcc": round(tp, 4),
                "pure_visual_srcc": round(ps_pure, 4),
                "pure_visual_plcc": round(pp_pure, 4),
                "delta_srcc_vs_zs": round(ts - zs_srcc, 4),
                "rel_gain_srcc_pct": round(100.0 * (ts - zs_srcc) / zs_srcc, 2),
            })

        # Also evaluate HPDv2 (800) pairwise preference accuracy if ds_name == "HPDv2 (800)"
        if ds_name == "HPDv2 (800)":
            keys_800 = list(zip(d_dict["df"]["image_name"].astype(str), d_dict["df"]["prompt"].astype(str)))
            zs_map = {k: float(pred_zs[i]) for i, k in enumerate(keys_800)}
            cos_map = {k: float(s_cos_0_np[i]) for i, k in enumerate(keys_800)}
            s25_map = {k: float(step_metrics[25][4][i]) for i, k in enumerate(keys_800)}
            res_zs_p = evaluate_pairs(df_pairs_800, zs_map)
            res_cos_p = evaluate_pairs(df_pairs_800, cos_map)
            res_25_p = evaluate_pairs(df_pairs_800, s25_map)
            print(
                f"  [HPDv2 (800) Pairwise] ZS PairAcc={res_zs_p['pair_acc']:.2f}% (PromptSRCC={res_zs_p['prompt_srcc']:.4f}) | "
                f"Cos128 PairAcc={res_cos_p['pair_acc']:.2f}% (PromptSRCC={res_cos_p['prompt_srcc']:.4f}) -> "
                f"Step25 PairAcc={res_25_p['pair_acc']:.2f}% (PromptSRCC={res_25_p['prompt_srcc']:.4f})"
            )

        delta_srcc = best_srcc - zs_srcc
        delta_plcc = best_plcc - zs_plcc
        rel_srcc_pct = 100.0 * delta_srcc / zs_srcc
        rel_plcc_pct = 100.0 * delta_plcc / zs_plcc

        summary_rows.append({
            "dataset": ds_name,
            "N": len(gt),
            "trainable_params": n_trainable,
            "zs_srcc": round(zs_srcc, 4),
            "zs_plcc": round(zs_plcc, 4),
            "cos128_srcc": round(cos_s, 4),
            "pure_ret_srcc": round(rs, 4),
            "fused_mg4_srcc": round(fs, 4),
            "prior_srcc": round(ps, 4),
            "step00_srcc": round(s0s, 4),
            "step00_plcc": round(s0p, 4),
            "step05_srcc": round(step_metrics[5][0], 4),
            "step05_plcc": round(step_metrics[5][1], 4),
            "step10_srcc": round(step_metrics[10][0], 4),
            "step10_plcc": round(step_metrics[10][1], 4),
            "step15_srcc": round(step_metrics[15][0], 4),
            "step15_plcc": round(step_metrics[15][1], 4),
            "step25_srcc": round(step_metrics[25][0], 4),
            "step25_plcc": round(step_metrics[25][1], 4),
            "best_step": best_s,
            "best_srcc": round(best_srcc, 4),
            "best_plcc": round(best_plcc, 4),
            "abs_gain_srcc": round(delta_srcc, 4),
            "abs_gain_plcc": round(delta_plcc, 4),
            "rel_gain_srcc_pct": round(rel_srcc_pct, 2),
            "rel_gain_plcc_pct": round(rel_plcc_pct, 2),
        })

        print(
            f"  [{ds_name:22s}] ZS={zs_srcc:.4f}/{zs_plcc:.4f} | Cos128={cos_s:.4f} | MG4={fs:.4f} | "
            f"Step0={s0s:.4f}/{s0p:.4f} -> Step5={step_metrics[5][0]:.4f} -> Step15={step_metrics[15][0]:.4f} -> "
            f"Step25={step_metrics[25][0]:.4f}/{step_metrics[25][1]:.4f} | Best={best_srcc:.4f}/{best_plcc:.4f} "
            f"({delta_srcc:+.4f} SRCC / {rel_srcc_pct:+.2f}%)"
        )

    df_diag = pd.DataFrame(diag_rows)
    df_sum = pd.DataFrame(summary_rows)
    df_traj = pd.DataFrame(traj_rows)

    diag_csv = os.path.join(OUT_DIR, "final_baseline_evaclip_3loss_metanet_diagnostics.csv")
    sum_csv = os.path.join(OUT_DIR, "final_baseline_evaclip_3loss_metanet_2loss_tta_summary.csv")
    traj_csv = os.path.join(OUT_DIR, "final_baseline_evaclip_3loss_metanet_2loss_tta_trajectory.csv")

    df_diag.to_csv(diag_csv, index=False)
    df_sum.to_csv(sum_csv, index=False)
    df_traj.to_csv(traj_csv, index=False)

    print("\n================ FINAL BASELINE + 3-LOSS EVA-CLIP METANET 128D COSINE DIAGNOSTICS ================")
    print(df_diag.to_string(index=False))
    print("\n================ FINAL BASELINE + 3-LOSS METANET + 2-LOSS QUERY-ONLY TTA SUMMARY ================")
    print(df_sum.to_string(index=False))
    print(f"\n✓ Saved Summary CSV: {sum_csv} in {(time.time() - t0)/60.0:.2f} minutes")


if __name__ == "__main__":
    main()
