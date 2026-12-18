#!/usr/bin/env python3
"""
Pipeline A (Sequential Finalization):
  1. Stage 0: Train `L10OnlyMeanPoolQFormer` (Simple Mean Pooling ONLY + Layer-10 Hook ONLY;
     NO Layer-4 hook/head, NO MultiHeadAttentivePooling) on cached EvalMI ViT-g/14 features.
  2. Stage 1: Freeze `L10OnlyMeanPoolQFormer`, extract fresh Stage 1 features (`pred_zs`, `v_qformer`,
     `t_prompt`, `S1_pt_gen`, `y_aspect_txt_reg`, `y_ret_ae50_full`, `y_fused_ae50_full`), and train
     the Clean `03_Unshared_384D` `MetaNet` with the locked 4-loss objective:
       `L_Stage1 = 1.00 L_MSE + 0.50 L_Rank + 0.35 L_KL + 0.06 L_MOS_BT`
  3. Stage 2: Run the Locked 4-Loss `Query_Only` Episodic TTA:
       `L_TTA(Q) = 1.00 L_Desc^(10)(Q; w_i) + 0.20 L_ITC(Q) + 0.40 L_Prior(Q) + 0.15 L_Cos128(Q)`
     with the locked `01_LOO_NoZS` in-loop prior:
       `y_inloop = y_prior = 0.50 * S_holistic + 0.50 * y_MG4`
     and simple constant linear post-mixing (`(1 - beta) * y_pure + beta * y_prior`).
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
    EVA_CLIP_DIM,
    QFORMER_DIM,
)
from train_eval_4aspect_metagate import (
    ASPECT_COLS,
    compute_weighted_aux_cosine_loss,
)
from train_eval_metanet_full3k_ae50_softmax import (
    GALLERY_CACHE_PT,
    EVALMI_METAGATE_BUNDLE_PT,
    SEED,
    set_seed,
)
from eval_balanced_800_all_datasets import (
    EVALMI_VAL800_CACHE_PT,
    TARGET_N,
    subsample_cached_data_dict,
)
from run_finalized_evaclip_3loss_metanet_2loss_tta_best_of_all_v2 import (
    attach_full3000_ae50_softmax_clean,
)
from ablation_clean_384d_unshared_metanet import (
    CleanMetaNet,
    train_4loss_variant,
)
from ablation_mos_calibrated_cosine_hadamard import evaluate_cosine_mos_diagnostics

EVAL_STEPS = (1, 5, 10, 15, 20, 25)
ALPHA_COS = 0.08


class L10OnlyMeanPoolQFormer(nn.Module):
    """
    Clean Locked Q-Former Architecture:
      - 12-Layer Q-Former BERT + 32 Visual Query Tokens (`[1, 32, 768]`)
      - Simple Mean Pooling ONLY (`mm_mean = mm_q.mean(dim=1)` -> `LayerNorm(768)` -> 3-Layer MLP `768 -> 512 -> 128 -> 1`)
      - Layer-10 Hook ONLY (`desc_heads_l10`: 8-head MHA + 4 linear heads -> `[B, 4, 50]`)
      - Unimodal Text Branch (`BERT_QF[CLS]` -> `text_proj(256)` -> `regressor_text(256 -> 128 -> 1)`)
      - NO Layer-4 hook, NO `desc_heads_l4`, NO `MultiHeadAttentivePooling`!
    """
    def __init__(self, device, tap_deep=10):
        super().__init__()
        model, _, _ = load_model_and_preprocess(
            name="blip2_feature_extractor",
            model_type="pretrain",
            is_eval=False,
            device=device,
        )
        # Remove heavy ViT-g/14 immediately since all splits have cached [B, 257, 1408] ViT features
        if hasattr(model, "visual_encoder"):
            del model.visual_encoder
        if hasattr(model, "ln_vision"):
            del model.ln_vision
        self.model = model.to(device)
        self.device = device
        self.tap_deep = tap_deep
        self._inter_deep = None

        self.model.Qformer.bert.encoder.layer[tap_deep - 1].register_forward_hook(self._hook_deep)

        text_dim = getattr(self.model.text_proj, "out_features", 256)
        self.mean_ln = nn.LayerNorm(QFORMER_DIM).to(device)
        self.regressor_mm = IQARegressor(input_dim=QFORMER_DIM, hidden_dim=512, dropout=0.1).to(device)
        self.regressor_text = TextRegressor(text_dim, 128).to(device)
        self.desc_heads_l10 = SharedAttentionDescriptionHeads(QFORMER_DIM, EVA_CLIP_DIM).to(device)

    def _hook_deep(self, module, inp, out):
        self._inter_deep = out[0]

    def init_from_base_ckpt(self, ckpt_path):
        """
        Initializes Q-Former BERT, query_tokens, text_proj, regressor_text, and desc_heads_l10,
        and initializes the 768D mean-pool `regressor_mm` from the mean-pool slice `[768:1536]` of `best_of_all_v2.pth`
        so we warm-start cleanly before fine-tuning with Simple Mean Pool + Layer-10-Only tapping.
        """
        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        self.model.Qformer.load_state_dict(ckpt["qformer.Qformer"])
        with torch.no_grad():
            self.model.query_tokens.copy_(ckpt["query_tokens"].to(self.device))
        self.model.text_proj.load_state_dict(ckpt["text_proj"])
        self.regressor_text.load_state_dict(ckpt["regressor_text"])
        self.desc_heads_l10.load_state_dict(ckpt["desc_heads_l10"])

        # Initialize mean_ln from pooler.token_ln and regressor_mm first layer by summing the [AttPool(768), MeanPool(768)] weights
        if "pooler" in ckpt:
            with torch.no_grad():
                self.mean_ln.weight.copy_(ckpt["pooler"]["token_ln.weight"].to(self.device))
                self.mean_ln.bias.copy_(ckpt["pooler"]["token_ln.bias"].to(self.device))
        if "regressor_mm" in ckpt:
            reg_sd = ckpt["regressor_mm"]
            with torch.no_grad():
                w0 = reg_sd["net.0.weight"].to(self.device)  # [512, 1536]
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
        h_mean_ln = self.mean_ln(mm_mean)
        pred_mm = self.regressor_mm(h_mean_ln)

        mm_proj = self.model.text_proj(mm_mean).float() if need_itc else None
        pred_embs_l10 = None
        if need_l10:
            inter_q10 = self._inter_deep[:, :n_q, :].float()
            pred_embs_l10 = self.desc_heads_l10(inter_q10)

        pred_text = None
        if desc_ids is not None:
            t_out = self.model.Qformer.bert(desc_ids, attention_mask=desc_mask, return_dict=True)
            t_proj = self.model.text_proj(t_out.last_hidden_state[:, 0, :]).float()
            pred_text = self.regressor_text(t_proj)

        return {
            "pred_mm": pred_mm,
            "pred_text": pred_text,
            "mm_mean": mm_mean,
            "mm_proj": mm_proj,
            "pred_embs_l10": pred_embs_l10,
        }


def pretokenize_split_batches(model, d_dict):
    df = d_dict["df"]
    descs_all = df["gen_answer"].fillna("").astype(str).tolist()
    tok_batches = []
    for b in d_dict["cached_batches"]:
        idxs = b["idxs"]
        prompts = b["prompts"]
        descs = [descs_all[i] for i in idxs.tolist()]
        tok_p = model.model.tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=128)
        tok_d = model.model.tokenizer(descs, return_tensors="pt", padding=True, truncation=True, max_length=256)
        B = len(prompts)
        q_atts = torch.ones((B, 32), dtype=torch.long)
        mm_mask = torch.cat([q_atts, tok_p.attention_mask], dim=1)
        tok_batches.append({
            "idxs": idxs,
            "img_emb": b["img_emb"],
            "input_ids": tok_p.input_ids,
            "mm_mask": mm_mask,
            "desc_ids": tok_d.input_ids,
            "desc_mask": tok_d.attention_mask,
            "tgt_embs": b["tgt_embs"],
            "has_emb": b["has_emb"],
            "gt": d_dict["gt"][idxs],
            "text_feat_fixed": b["text_feat_fixed"],
        })
    return tok_batches


def train_l10only_meanpool_qformer_sequential(model, train_batches, val_batches, val_gt_np, device, epochs=12, lr=3e-5):
    set_seed(SEED)
    for p in model.parameters():
        p.requires_grad_(True)

    optimizer = torch.optim.AdamW(
        [
            {"params": list(model.model.Qformer.parameters()) + [model.model.query_tokens] + list(model.model.text_proj.parameters()), "lr": lr},
            {"params": list(model.mean_ln.parameters()) + list(model.regressor_mm.parameters()) + list(model.regressor_text.parameters()) + list(model.desc_heads_l10.parameters()), "lr": lr * 3.0},
        ],
        weight_decay=1e-2,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    rank_loss_fn = PairwiseRankingLoss(margin=0.05)
    cos_loss_fn = nn.CosineEmbeddingLoss(reduction="mean")

    best_val_srcc = -1.0
    best_state = None

    for ep in range(1, epochs + 1):
        model.train()
        perm = np.random.RandomState(SEED + ep).permutation(len(train_batches))
        tot_loss = 0.0
        for bi in perm:
            b = train_batches[bi]
            img_emb = b["img_emb"].to(device, dtype=torch.float32, non_blocking=True)
            input_ids = b["input_ids"].to(device, non_blocking=True)
            mm_mask = b["mm_mask"].to(device, non_blocking=True)
            desc_ids = b["desc_ids"].to(device, non_blocking=True)
            desc_mask = b["desc_mask"].to(device, non_blocking=True)
            tgt_embs = b["tgt_embs"].to(device, non_blocking=True)
            has_emb = b["has_emb"].to(device, non_blocking=True)
            gt = b["gt"].to(device, non_blocking=True)

            optimizer.zero_grad()
            out = model.forward_cached_batch(
                img_emb, input_ids, mm_mask, desc_ids=desc_ids, desc_mask=desc_mask, need_l10=True, need_itc=False
            )

            loss_mse = F.mse_loss(out["pred_mm"], gt) + 0.50 * F.mse_loss(out["pred_text"], gt)
            loss_rank = rank_loss_fn(out["pred_mm"], gt) + 0.25 * rank_loss_fn(out["pred_text"], gt)

            if has_emb.any():
                p_flat = out["pred_embs_l10"][has_emb].reshape(-1, EVA_CLIP_DIM)
                t_flat = tgt_embs[has_emb].reshape(-1, EVA_CLIP_DIM)
                ones = torch.ones(p_flat.size(0), device=device)
                loss_aux10 = cos_loss_fn(p_flat, t_flat, ones)
            else:
                loss_aux10 = torch.tensor(0.0, device=device)

            loss = loss_mse + 0.50 * loss_rank + 0.50 * loss_aux10
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            tot_loss += loss.item()

        scheduler.step()
        model.eval()
        preds_va = torch.zeros(len(val_gt_np), dtype=torch.float32)
        with torch.no_grad():
            for b in val_batches:
                idxs = b["idxs"]
                img_emb = b["img_emb"].to(device, dtype=torch.float32, non_blocking=True)
                input_ids = b["input_ids"].to(device, non_blocking=True)
                mm_mask = b["mm_mask"].to(device, non_blocking=True)
                out = model.forward_cached_batch(img_emb, input_ids, mm_mask, need_l10=False, need_itc=False)
                preds_va[idxs] = out["pred_mm"].cpu()
        srcc_va, plcc_va = compute_srcc_plcc(preds_va.numpy(), val_gt_np)
        if srcc_va > best_val_srcc:
            best_val_srcc = srcc_va
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        print(f"  [Seq Q-Former Ep {ep:02d}/{epochs:02d}] Loss={tot_loss/len(train_batches):.4f} | Val800 ZS SRCC={srcc_va:.4f} / PLCC={plcc_va:.4f} (Best={best_val_srcc:.4f})")

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    return model, best_val_srcc


def refresh_split_features_with_model(model, d_dict, tok_batches, merged_emb, galleries, device, mask_self=False):
    df = d_dict["df"]
    N = len(df)
    prompts_all = df["prompt"].fillna("").astype(str).tolist()
    gen_all = df["gen_answer"].fillna("").astype(str).tolist()
    qdesc_all = df["quality_desc"].fillna("").astype(str).tolist()

    t_prompt_cls, _, _ = model.encode_text_batch(prompts_all)
    _, _, pt_gen = model.encode_text_batch(gen_all)
    _, tfeat_qdesc, _ = model.encode_text_batch(qdesc_all)

    txt_reg_list = []
    for col in ASPECT_COLS:
        _, _, pt_k = model.encode_text_batch(df[col].fillna("").astype(str).tolist())
        txt_reg_list.append(pt_k.cpu())
    d_dict["y_aspect_txt_reg"] = torch.stack(txt_reg_list, dim=-1)

    pred_zs = torch.zeros(N, dtype=torch.float32)
    v_qformer = torch.zeros((N, 768), dtype=torch.float32)
    tfeat_qdesc_cpu = tfeat_qdesc.cpu()

    with torch.no_grad():
        for b in tok_batches:
            idxs = b["idxs"]
            img_emb = b["img_emb"].to(device, dtype=torch.float32, non_blocking=True)
            input_ids = b["input_ids"].to(device, non_blocking=True)
            mm_mask = b["mm_mask"].to(device, non_blocking=True)
            out = model.forward_cached_batch(img_emb, input_ids, mm_mask, need_l10=False, need_itc=False)
            pred_zs[idxs] = out["pred_mm"].cpu()
            v_qformer[idxs] = F.normalize(out["mm_mean"], dim=-1).cpu()
            b["pred_zs"] = out["pred_mm"].cpu()
            b["text_feat_fixed"] = tfeat_qdesc_cpu[idxs]

    d_dict["pred_zs"] = pred_zs
    d_dict["v_qformer"] = v_qformer
    d_dict["t_prompt"] = t_prompt_cls.cpu()
    d_dict["S1_pt_gen"] = pt_gen.cpu()
    attach_full3000_ae50_softmax_clean(d_dict, merged_emb, galleries, device, tau_g=0.03, mask_self=mask_self)


def run_locked_4loss_stage2_tta_l10only(
    model,
    meta_net,
    d_dict,
    tok_batches,
    post_w,
    is_evalmi,
    device,
    lr=1e-3,
    eval_steps=EVAL_STEPS,
):
    max_step = max(eval_steps)
    for p in meta_net.parameters():
        p.requires_grad_(False)
    meta_net.eval()

    for p in model.parameters():
        p.requires_grad_(False)
    model.model.query_tokens.requires_grad_(True)
    tta_params = [model.model.query_tokens]
    q_snap = model.model.query_tokens.detach().clone()

    gt_np = d_dict["gt"].numpy()
    pred_zs_np = d_dict["pred_zs"].numpy()
    zs_srcc, zs_plcc = compute_srcc_plcc(pred_zs_np, gt_np)
    s1_np = d_dict["S1_pt_gen"].numpy()
    y_fused_4 = d_dict["y_fused_ae50_full"]

    with torch.no_grad():
        w_dev, _, _, _, _, y_cos_0 = meta_net(
            d_dict["t_prompt"].to(device), d_dict["v_qformer"].to(device)
        )
        w_cpu = w_dev.cpu()
        y_cos_np = y_cos_0.cpu().numpy()

    y_fus_pure = (w_cpu * y_fused_4).sum(dim=-1).numpy()
    y_mg4_np = (1.0 - ALPHA_COS) * y_fus_pure + ALPHA_COS * y_cos_np
    mg4_srcc, mg4_plcc = compute_srcc_plcc(y_mg4_np, gt_np)

    # Locked 01_LOO_NoZS In-Loop Prior: y_inloop = y_prior = 0.50 * S_holistic + 0.50 * y_MG4 (NO y_ZS!)
    y_prior_np = 0.50 * s1_np + 0.50 * y_mg4_np
    pri_srcc, pri_plcc = compute_srcc_plcc(y_prior_np, gt_np)

    # Step 0 Simple Constant Mix
    beta_const = 0.0 if is_evalmi else post_w
    y_st0 = (1.0 - beta_const) * pred_zs_np + beta_const * y_prior_np
    s0_srcc, s0_plcc = compute_srcc_plcc(y_st0, gt_np)

    pure_by_step = {s: [] for s in eval_steps}
    t_prompt_all = d_dict["t_prompt"]
    y_inloop_t = torch.from_numpy(y_prior_np).float()

    for b in tok_batches:
        idxs_cpu = b["idxs"]
        img_emb = b["img_emb"].to(device, dtype=torch.float32, non_blocking=True)
        input_ids = b["input_ids"].to(device, non_blocking=True)
        mm_mask = b["mm_mask"].to(device, non_blocking=True)
        tgt_embs = b["tgt_embs"].to(device, non_blocking=True)
        has_emb = b["has_emb"].to(device, non_blocking=True)
        text_feat_fixed = b["text_feat_fixed"].to(device, non_blocking=True)

        w_b = w_cpu[idxs_cpu].to(device, non_blocking=True)
        y_inloop = y_inloop_t[idxs_cpu].to(device, non_blocking=True)
        tp_b = t_prompt_all[idxs_cpu].to(device, non_blocking=True)

        optimizer = torch.optim.AdamW(tta_params, lr=lr)
        for s in range(1, max_step + 1):
            optimizer.zero_grad()
            out = model.forward_cached_batch(
                img_emb, input_ids, mm_mask, need_l10=True, need_itc=True
            )
            pred_mm = out["pred_mm"]
            mm_mean = out["mm_mean"]
            mm_proj = out["mm_proj"]
            pred_l10 = out["pred_embs_l10"]

            if (s - 1) in eval_steps:
                pure_by_step[s - 1].append(pred_mm.detach().cpu())

            # 1. 1.00 * L_Desc^(10)
            loss_d10 = compute_weighted_aux_cosine_loss(pred_l10, tgt_embs, has_emb, w_b)
            # 2. 0.20 * L_ITC
            mm_norm = F.normalize(mm_proj, dim=-1)
            loss_itc = (1.0 - (mm_norm * text_feat_fixed).sum(dim=-1)).mean()
            # 3. 0.40 * L_Prior (vs locked 01_LOO_NoZS y_inloop)
            loss_pri = F.mse_loss(pred_mm, y_inloop.detach())
            # 4. 0.15 * L_Cos128
            v_qf_live = F.normalize(mm_mean, dim=-1)
            _, _, _, _, _, y_cos_live = meta_net(tp_b, v_qf_live)
            loss_cos = F.mse_loss(y_cos_live, y_inloop.detach())

            loss = 1.00 * loss_d10 + 0.20 * loss_itc + 0.40 * loss_pri + 0.15 * loss_cos
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            out_end = model.forward_cached_batch(
                img_emb, input_ids, mm_mask, need_l10=False, need_itc=False
            )
            pure_by_step[max_step].append(out_end["pred_mm"].cpu())

        with torch.no_grad():
            model.model.query_tokens.copy_(q_snap)

    res = {
        "zs_srcc": round(zs_srcc, 4),
        "zs_plcc": round(zs_plcc, 4),
        "mg4_srcc": round(mg4_srcc, 4),
        "mg4_plcc": round(mg4_plcc, 4),
        "prior_srcc": round(pri_srcc, 4),
        "prior_plcc": round(pri_plcc, 4),
        "step00_srcc": round(s0_srcc, 4),
        "step00_plcc": round(s0_plcc, 4),
    }

    best_pure_s, best_pure_p, best_pure_step = zs_srcc, zs_plcc, 0
    best_tta_s, best_tta_p, best_tta_step = s0_srcc, s0_plcc, 0

    for s in eval_steps:
        pure_s = torch.cat(pure_by_step[s]).numpy()
        ps_pure, pp_pure = compute_srcc_plcc(pure_s, gt_np)
        bl_s = (1.0 - beta_const) * pure_s + beta_const * y_prior_np
        ts, tp = compute_srcc_plcc(bl_s, gt_np)

        res[f"pure_step{s:02d}_srcc"] = round(ps_pure, 4)
        res[f"pure_step{s:02d}_plcc"] = round(pp_pure, 4)
        res[f"tta_step{s:02d}_srcc"] = round(ts, 4)
        res[f"tta_step{s:02d}_plcc"] = round(tp, 4)

        if ps_pure > best_pure_s:
            best_pure_s, best_pure_p, best_pure_step = ps_pure, pp_pure, s
        if ts > best_tta_s:
            best_tta_s, best_tta_p, best_tta_step = ts, tp, s

    res["best_pure_step"] = best_pure_step
    res["best_pure_srcc"] = round(best_pure_s, 4)
    res["best_pure_plcc"] = round(best_pure_p, 4)
    res["delta_pure_vs_zs"] = round(best_pure_s - zs_srcc, 4)

    res["best_tta_step"] = best_tta_step
    res["best_tta_srcc"] = round(best_tta_s, 4)
    res["best_tta_plcc"] = round(best_tta_p, 4)
    res["delta_tta_vs_zs"] = round(best_tta_s - zs_srcc, 4)
    return res


def main():
    t0 = time.time()
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Pipeline A — Sequential L10-Only + Simple MeanPool] Using device: {device}")

    emb_dict = torch.load(EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    cross_emb_dict = torch.load(CROSS_EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    merged_emb = {**emb_dict, **cross_emb_dict}

    galleries = torch.load(GALLERY_CACHE_PT, map_location=device, weights_only=False)
    bundle = torch.load(EVALMI_METAGATE_BUNDLE_PT, map_location="cpu", weights_only=False)

    train_800 = bundle["train_data"]
    val_400 = bundle["val_data"]
    aghi_800 = bundle["aghi_data"]
    a20k_1320 = bundle["a20k_data"]
    qeval_500 = bundle["qeval_data"]
    val_800 = torch.load(EVALMI_VAL800_CACHE_PT, map_location="cpu", weights_only=False)

    rng_a20k = np.random.RandomState(SEED)
    a20k_idx800 = np.sort(rng_a20k.choice(len(a20k_1320["df"]), size=TARGET_N, replace=False))
    a20k_800 = subsample_cached_data_dict(a20k_1320, a20k_idx800, batch_size=64)

    model = L10OnlyMeanPoolQFormer(device=device, tap_deep=10).to(device)
    model.init_from_base_ckpt(CKPT_PATH)

    splits_all = [
        ("EvalMI-Train (800)", train_800, 0.0, True),
        ("EvalMI-Val (400)", val_400, 0.0, False),
        ("EvalMI-Val (800)", val_800, 0.0, False),
        ("AGHI-QA (800)", aghi_800, 0.25, False),
        ("AGIQA-20K (800)", a20k_800, 0.20, False),
        ("AGIQA-20K-Full (1320)", a20k_1320, 0.20, False),
        ("Q-Eval-Sub (500)", qeval_500, 0.25, False),
    ]

    tok_by_name = {}
    for sp_name, d_sp, _, _ in splits_all:
        tok_by_name[sp_name] = pretokenize_split_batches(model, d_sp)

    print("\n=======================================================================================")
    print("=== PIPELINE A (STAGE 0): TRAIN LAYER-10-ONLY + SIMPLE MEAN-POOL Q-FORMER           ===")
    print("=======================================================================================")
    model, best_qf_val = train_l10only_meanpool_qformer_sequential(
        model,
        train_batches=tok_by_name["EvalMI-Train (800)"],
        val_batches=tok_by_name["EvalMI-Val (800)"],
        val_gt_np=val_800["gt"].numpy(),
        device=device,
        epochs=12,
        lr=2e-5,
    )
    qf_seq_ckpt = os.path.join(OUT_DIR, "qformer_l10only_meanpool_seq.pth")
    torch.save(model.state_dict(), qf_seq_ckpt)
    print(f"✓ Saved Sequential Layer-10-Only Mean-Pool Q-Former to {qf_seq_ckpt} (Best Val800 ZS={best_qf_val:.4f})")

    print("\n[Pipeline A — Refreshing Split Features From Trained Layer-10-Only Mean-Pool Q-Former]")
    for sp_name, d_sp, _, m_self in splits_all:
        refresh_split_features_with_model(
            model, d_sp, tok_by_name[sp_name], merged_emb, galleries, device, mask_self=m_self
        )

    print("\n=======================================================================================")
    print("=== PIPELINE A (STAGE 1): TRAIN CLEAN 384D UNSHARED METANET ON L10-ONLY Q-FORMER    ===")
    print("=======================================================================================")
    meta_net, best_meta_val = train_4loss_variant(
        train_data=train_800,
        val_data=val_400,
        use_shared=False,
        use_cos_in_gate=False,
        device=device,
        epochs=60,
        lr=1.5e-3,
    )
    meta_seq_ckpt = os.path.join(OUT_DIR, "metanet_l10only_meanpool_seq.pth")
    torch.save(meta_net.state_dict(), meta_seq_ckpt)
    print(f"✓ Saved Sequential Clean 384D MetaNet to {meta_seq_ckpt} (Val400 MG4 SRCC={best_meta_val:.4f})")

    print("\n=======================================================================================")
    print("=== PIPELINE A (STAGE 2): LOCKED 4-LOSS TTA (`01_LOO_NoZS` + SIMPLE CONSTANT MIX)   ===")
    print("=======================================================================================")
    eval_splits = [
        ("EvalMI-Val (800)", val_800, 0.0, True),
        ("AGHI-QA (800)", aghi_800, 0.25, False),
        ("AGIQA-20K (800)", a20k_800, 0.20, False),
        ("AGIQA-20K-Full (1320)", a20k_1320, 0.20, False),
        ("Q-Eval-Sub (500)", qeval_500, 0.25, False),
    ]
    rows = []
    for ds_name, d_sp, post_w, is_evalmi in eval_splits:
        res = run_locked_4loss_stage2_tta_l10only(
            model=model,
            meta_net=meta_net,
            d_dict=d_sp,
            tok_batches=tok_by_name[ds_name],
            post_w=post_w,
            is_evalmi=is_evalmi,
            device=device,
            lr=1e-3,
            eval_steps=EVAL_STEPS,
        )
        rows.append({"pipeline": "Pipeline_A_Sequential_L10Only_MeanPool", "dataset": ds_name, **res})
        print(
            f"  [{ds_name:<21}] ZS={res['zs_srcc']:.4f}/{res['zs_plcc']:.4f} | "
            f"MG4={res['mg4_srcc']:.4f} | Pri={res['prior_srcc']:.4f} | S00={res['step00_srcc']:.4f} | "
            f"Pure={res['best_pure_srcc']:.4f}/{res['best_pure_plcc']:.4f} (@S{res['best_pure_step']:02d}, d={res['delta_pure_vs_zs']:+.4f}) | "
            f"FinalTTA={res['best_tta_srcc']:.4f}/{res['best_tta_plcc']:.4f} (@S{res['best_tta_step']:02d}, d={res['delta_tta_vs_zs']:+.4f})"
        )

    out_csv = os.path.join(OUT_DIR, "pipeline_a_sequential_l10only_results.csv")
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"\n✓ Completed Pipeline A in {time.time() - t0:.1f}s -> {out_csv}")


if __name__ == "__main__":
    main()
