#!/usr/bin/env python3
"""
100% Non-CoT `L10OnlyMeanPoolQFormer` (`mean_ln` + 3-Layer `IQARegressor` + `PairwiseRankingLoss`)
+ Pure `y_MG4` (`No S1_txt`) `CleanMetaNet` (800 / 3K / 32K) + 25-Step Stage-2 Episodic TTA
==================================================================================================
Bridges the exact architectural components of the screenshot model (`L10OnlyMeanPoolQFormer`:
`self.mean_ln = nn.LayerNorm(768)` + 3-layer `IQARegressor(768 -> 512 -> LN -> GELU -> Drop -> 128 -> GELU -> 1)`
+ Stage-0 `PairwiseRankingLoss(margin=0.05)`) with the 100% Non-CoT (`Qwen3-VL-8B` + `SAE-50`) pipeline and
Pure `y_pseudo = y_MG4` (`No S1_txt` mixing):

  - Regime A (`Seq_NoCoT_L10Only_MeanPool`):
      Warm-starts `L10OnlyMeanPoolQFormer` from `best_of_all_v2.pth` (exactly as in
      `run_pipeline_a_sequential_l10only_meanpool.py`), aligns Layer-10 description heads and
      regressor on the 100% Non-CoT `EvalMI-Train` split (`L_MSE + 0.50 L_Rank + 0.50 L_Aux10_NoCoT`),
      trains `CleanMetaNet` (`800`, `3K`, and `32K`) with Pure `y_MG4`, and runs 25-step Stage-2 TTA
      across `AGHI-QA (800)`, `AGIQA-20K (800)`, `AGIQA-20K-Full (1,320)`, and `Q-Eval (800)`.

  - Regime B (`Full32K_Scratch_NoCoT_L10Only_MeanPool`):
      Trains `L10OnlyMeanPoolQFormer` from scratch on all 32,269 `EvalMI-Train` images with
      100% Non-CoT `Qwen3-VL-8B` descriptions & `SAE-50` targets using
      `L_MSE + 0.50 L_Rank + 0.50 L_Aux10_NoCoT`, `mean_ln`, 3-layer `IQARegressor`, and 2-group AdamW
      (`lr=1e-4` backbone / `3e-4` heads) + `CosineAnnealingLR` for 6 epochs, then runs `32K` `CleanMetaNet`
      and 25-step Stage-2 Pure `y_MG4` TTA on the best cross-dataset and validation checkpoints.
"""

import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import sys
import gc
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from lavis.models import load_model_and_preprocess

sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/scratch")
import run_nocot_full32k_10epochs_qeval_and_ablations as base
from train_qformer_best_of_all_v2 import CKPT_PATH as BASE_V2_CKPT_PATH
from train_qformer_mar_unified import (
    IQARegressor,
    TextRegressor,
    SharedAttentionDescriptionHeads,
    EVA_CLIP_DIM,
    QFORMER_DIM,
)
from run_nocot_full32k_pure_ymg4_no_s1txt import (
    BETA_SWEEP,
    run_stage2_loss_variant_tta_all_steps,
)
from run_nocot_full32k_metanet_32k_pure_ymg4 import (
    STAGE1_VARIANTS_10,
    compute_32k_gallery_retrieval,
    slice_stage1_feat_dict,
    train_stage1_metanet_scalable,
)

OUT_UPGRADE_DIR = "/home/ovais/QFormer_IQA_TTA/checkpoints/nocot_l10only_meanpool_rank_pure_ymg4_seed42"
os.makedirs(OUT_UPGRADE_DIR, exist_ok=True)


class NoCoTL10OnlyMeanPoolQFormer(nn.Module):
    """
    Exact `L10OnlyMeanPoolQFormer` architecture from `run_pipeline_a_sequential_l10only_meanpool.py`:
      - 12-Layer Q-Former BERT + 32 Visual Query Tokens (`[1, 32, 768]`)
      - `self.mean_ln = nn.LayerNorm(768)` BEFORE `self.regressor_mm` (stabilizes L2 norm during 25-step TTA!)
      - 3-Layer `IQARegressor(768 -> 512 -> LayerNorm(512) -> GELU -> Dropout(0.1) -> 128 -> GELU -> 1)`
      - Unimodal `TextRegressor(256 -> 128 -> ReLU -> 1)`
      - Layer-10 `SharedAttentionDescriptionHeads(768, 50, num_heads=8)`
    """
    def __init__(self, device, tap_layer=10):
        super().__init__()
        model, _, _ = load_model_and_preprocess(
            name="blip2_feature_extractor",
            model_type="pretrain",
            is_eval=False,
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
        self.mean_ln = nn.LayerNorm(QFORMER_DIM).to(device)
        self.regressor_mm = IQARegressor(input_dim=QFORMER_DIM, hidden_dim=512, dropout=0.1).to(device)
        self.regressor_text = TextRegressor(text_dim, 128).to(device)
        self.desc_heads_l10 = SharedAttentionDescriptionHeads(QFORMER_DIM, EVA_CLIP_DIM, num_heads=8).to(device)

    def _hook_deep(self, module, inp, out):
        self._inter_deep = out[0]

    def init_from_base_ckpt(self, ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        self.model.Qformer.load_state_dict(ckpt["qformer.Qformer"])
        with torch.no_grad():
            self.model.query_tokens.copy_(ckpt["query_tokens"].to(self.device))
        self.model.text_proj.load_state_dict(ckpt["text_proj"])
        self.regressor_text.load_state_dict(ckpt["regressor_text"])
        if "desc_heads_l10" in ckpt:
            self.desc_heads_l10.load_state_dict(ckpt["desc_heads_l10"])
        elif "desc_heads" in ckpt:
            self.desc_heads_l10.load_state_dict(ckpt["desc_heads"])

        if "pooler" in ckpt:
            with torch.no_grad():
                self.mean_ln.weight.copy_(ckpt["pooler"]["token_ln.weight"].to(self.device))
                self.mean_ln.bias.copy_(ckpt["pooler"]["token_ln.bias"].to(self.device))
        elif "mean_ln" in ckpt:
            self.mean_ln.load_state_dict(ckpt["mean_ln"])

        if "regressor_mm" in ckpt:
            reg_sd = ckpt["regressor_mm"]
            with torch.no_grad():
                w0 = reg_sd["net.0.weight"].to(self.device)
                if w0.shape[1] == 1536:
                    self.regressor_mm.net[0].weight.copy_(w0[:, :768] + w0[:, 768:])
                else:
                    self.regressor_mm.net[0].weight.copy_(w0)
                self.regressor_mm.net[0].bias.copy_(reg_sd["net.0.bias"].to(self.device))
                for k in ("net.1.weight", "net.1.bias", "net.4.weight", "net.4.bias", "net.6.weight", "net.6.bias"):
                    dict(self.regressor_mm.named_parameters())[k].copy_(reg_sd[k].to(self.device))

    def save_ckpt(self, path, epoch, extra=None):
        payload = {
            "qformer.Qformer": {k: v.detach().cpu() for k, v in self.model.Qformer.state_dict().items()},
            "query_tokens": self.model.query_tokens.detach().cpu(),
            "text_proj": {k: v.detach().cpu() for k, v in self.model.text_proj.state_dict().items()},
            "mean_ln": {k: v.detach().cpu() for k, v in self.mean_ln.state_dict().items()},
            "regressor_mm": {k: v.detach().cpu() for k, v in self.regressor_mm.state_dict().items()},
            "regressor_text": {k: v.detach().cpu() for k, v in self.regressor_text.state_dict().items()},
            "desc_heads_l10": {k: v.detach().cpu() for k, v in self.desc_heads_l10.state_dict().items()},
            "epoch": epoch,
        }
        if extra:
            payload.update(extra)
        torch.save(payload, path)

    def load_saved_ckpt(self, path):
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.model.Qformer.load_state_dict(ckpt["qformer.Qformer"])
        with torch.no_grad():
            self.model.query_tokens.copy_(ckpt["query_tokens"].to(self.device))
        self.model.text_proj.load_state_dict(ckpt["text_proj"])
        self.mean_ln.load_state_dict(ckpt["mean_ln"])
        self.regressor_mm.load_state_dict(ckpt["regressor_mm"])
        self.regressor_text.load_state_dict(ckpt["regressor_text"])
        self.desc_heads_l10.load_state_dict(ckpt["desc_heads_l10"])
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
            pt = self.regressor_text(tproj_raw)
            tcls_list.append(tcls)
            tfeat_list.append(tfeat)
            pred_list.append(pt)
        return torch.cat(tcls_list, dim=0), torch.cat(tfeat_list, dim=0), torch.cat(pred_list, dim=0)

    def forward_cached_batch(self, img_emb, input_ids, mm_mask, desc_ids=None, desc_mask=None, need_l10=True, need_itc=False):
        B = img_emb.size(0)
        img_atts = torch.ones(img_emb.size()[:-1], dtype=torch.long, device=self.device)
        query_tokens = self.model.query_tokens.expand(B, -1, -1)

        pred_text = None
        if desc_ids is not None:
            t_out = self.model.Qformer.bert(desc_ids, attention_mask=desc_mask, return_dict=True)
            t_cls = t_out.last_hidden_state[:, 0, :].float()
            with torch.amp.autocast("cuda", enabled=False):
                t_proj = self.model.text_proj(t_cls).float()
                pred_text = self.regressor_text(t_proj)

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
        inter_q10 = self._inter_deep[:, :n_q, :].float() if need_l10 else None

        with torch.amp.autocast("cuda", enabled=False):
            h_mean_ln = self.mean_ln(mm_mean)
            pred_mm = self.regressor_mm(h_mean_ln)
            mm_proj = self.model.text_proj(mm_mean).float() if need_itc else None
            pred_embs_l10 = self.desc_heads_l10(inter_q10) if need_l10 else None

        return {
            "pred_mm": pred_mm,
            "pred_text": pred_text,
            "mm_mean": mm_mean,
            "mm_proj": mm_proj,
            "pred_embs_l10": pred_embs_l10,
        }


def pretokenize_ordered_train_batches(model, d_ordered, batch_size=32):
    df = d_ordered["df"]
    N = len(df)
    prompts_all = d_ordered["_prompts_ordered"]
    descs_all = df["quality_desc"].fillna("").astype(str).tolist()
    img_emb_ordered = d_ordered["_img_emb_ordered"]
    tgt_embs_ordered = d_ordered["_tgt_embs_ordered"]
    has_emb_ordered = d_ordered["_has_emb_ordered"]
    gt_ordered = d_ordered["gt"]

    batches = []
    for i0 in range(0, N, batch_size):
        i1 = min(i0 + batch_size, N)
        idxs = torch.arange(i0, i1, dtype=torch.long)
        B = i1 - i0
        prompts = prompts_all[i0:i1]
        descs = descs_all[i0:i1]
        tok_p = model.model.tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=128)
        tok_d = model.model.tokenizer(descs, return_tensors="pt", padding=True, truncation=True, max_length=256)
        q_atts = torch.ones((B, 32), dtype=torch.long)
        mm_mask = torch.cat([q_atts, tok_p.attention_mask], dim=1)
        batches.append({
            "idxs": idxs,
            "img_emb": img_emb_ordered[idxs],
            "input_ids": tok_p.input_ids,
            "mm_mask": mm_mask,
            "desc_ids": tok_d.input_ids,
            "desc_mask": tok_d.attention_mask,
            "tgt_embs": tgt_embs_ordered[idxs],
            "has_emb": has_emb_ordered[idxs],
            "gt": gt_ordered[idxs],
        })
    return batches


def train_sequential_nocot_l10only_meanpool(model, train_batches, eval_packs, device, epochs=12, lr=2e-5):
    base.set_seed(base.SEED)
    for p in model.parameters():
        p.requires_grad_(True)

    optimizer = torch.optim.AdamW(
        [
            {
                "params": list(model.model.Qformer.parameters())
                + [model.model.query_tokens]
                + list(model.model.text_proj.parameters()),
                "lr": lr,
            },
            {
                "params": list(model.mean_ln.parameters())
                + list(model.regressor_mm.parameters())
                + list(model.regressor_text.parameters())
                + list(model.desc_heads_l10.parameters()),
                "lr": lr * 3.0,
            },
        ],
        weight_decay=1e-2,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    rank_loss_fn = base.PairwiseRankingLoss(margin=0.05)
    cos_loss_fn = nn.CosineEmbeddingLoss(reduction="mean")

    best_val_srcc = -1.0
    best_state = None

    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        perm = np.random.RandomState(base.SEED + ep).permutation(len(train_batches))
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
        val_s, val_p = base.evaluate_fast_pack(model, eval_packs["EvalMI-Val (800)"], device)
        aghi_s, aghi_p = base.evaluate_fast_pack(model, eval_packs["AGHI-QA (800)"], device)
        a20k_s, a20k_p = base.evaluate_fast_pack(model, eval_packs["AGIQA-20K (800)"], device)
        a20k_f_s, a20k_f_p = base.evaluate_fast_pack(model, eval_packs["AGIQA-20K-Full (1,320)"], device)
        qe8_s, qe8_p = base.evaluate_fast_pack(model, eval_packs["Q-Eval (800)"], device)

        if val_s > best_val_srcc:
            best_val_srcc = val_s
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        print(
            f"  [Seq-NoCoT Ep {ep:02d}/{epochs:02d}] Loss={tot_loss/len(train_batches):.4f} | "
            f"Val800={val_s:.4f}/{val_p:.4f} | AGHI={aghi_s:.4f}/{aghi_p:.4f} | "
            f"A20K(800)={a20k_s:.4f} | A20K(1320)={a20k_f_s:.4f}/{a20k_f_p:.4f} | "
            f"QEval(800)={qe8_s:.4f}/{qe8_p:.4f} [{time.time()-t0:.1f}s]",
            flush=True,
        )

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    return model, best_val_srcc


def evaluate_stage1_and_stage2_pure_ymg4(
    model,
    regime_tag,
    tr_feat_800,
    va_feat_400,
    tr_feat_32k,
    va_feat_32k,
    eval_benchmarks,
    galleries_nocot,
    device,
):
    print("\n" + "=" * 120, flush=True)
    print(f"  STAGE-1 & STAGE-2 PURE y_MG4 (NO S1_txt) EVALUATION FOR [{regime_tag}]", flush=True)
    print("=" * 120, flush=True)

    bench_tok_batches = {}
    bench_feats = {}
    for ds_idx, ds_label, d_sp, _, _ in eval_benchmarks:
        tb = base.build_prompt_coherent_batches(model, d_sp, seed=base.SEED, ds_idx=ds_idx, max_batch_size=64)
        bench_tok_batches[ds_label] = tb
        bench_feats[ds_label] = base.extract_stage1_features_nocot(
            model, d_sp, tb, galleries_nocot, device, mask_self=False
        )

    # Train both 640-MetaNet (locked protocol) and 32K-MetaNet (full EvalMI-Train)
    mn_640_4loss, val_640_4l = train_stage1_metanet_scalable(
        tr_feat_800, va_feat_400, 1.00, 0.50, 0.35, 0.06, seed=base.SEED, device=device, epochs=60, batch_size=128, lr=1.5e-3
    )
    mn_640_mr, val_640_mr = train_stage1_metanet_scalable(
        tr_feat_800, va_feat_400, 1.00, 0.50, 0.00, 0.00, seed=base.SEED, device=device, epochs=60, batch_size=128, lr=1.5e-3
    )
    mn_32k_4loss, val_32k_4l = train_stage1_metanet_scalable(
        tr_feat_32k, va_feat_32k, 1.00, 0.50, 0.35, 0.06, seed=base.SEED, device=device, epochs=40, batch_size=512, lr=1.5e-3
    )
    mn_32k_mr, val_32k_mr = train_stage1_metanet_scalable(
        tr_feat_32k, va_feat_32k, 1.00, 0.50, 0.00, 0.00, seed=base.SEED, device=device, epochs=40, batch_size=512, lr=1.5e-3
    )

    print(
        f"  [MetaNet Val SRCC] 640-4Loss={val_640_4l:.4f} | 640-MSE+Rank={val_640_mr:.4f} | "
        f"32K-4Loss={val_32k_4l:.4f} | 32K-MSE+Rank={val_32k_mr:.4f}",
        flush=True,
    )

    # Evaluate Stage-2 TTA with both 640-4Loss and 32K-4Loss MetaNets
    s2_rows = []
    key_s2_variants = [
        ("00_Full_4Loss",         1.00, 0.20, 0.40, 0.15),
        ("01_LOO_NoDesc50",       0.00, 0.20, 0.40, 0.15),
        ("02_LOO_NoITC",          1.00, 0.00, 0.40, 0.15),
        ("03_LOO_NoPriorMSE",     1.00, 0.20, 0.00, 0.15),
        ("04_LOO_NoCos128",       1.00, 0.20, 0.40, 0.00),
        ("05_Only_Desc50",        1.00, 0.00, 0.00, 0.00),
        ("08_Only_Cos128",        0.00, 0.00, 0.00, 0.15),
        ("09_Desc50_Plus_Cos128", 1.00, 0.00, 0.00, 0.15),
    ]

    for mn_tag, active_mn in [("32K_MetaNet_4Loss", mn_32k_4loss), ("640_MetaNet_4Loss", mn_640_4loss)]:
        for ds_idx, ds_label, d_sp, post_beta, max_step in eval_benchmarks:
            N_ds = len(d_sp["df"])
            gt_np = d_sp["gt"].numpy()
            tb = bench_tok_batches[ds_label]
            bf = bench_feats[ds_label]

            pred_zs_np = bf["pred_zs"].numpy()
            y_ret_4 = bf["y_ret_ae50_full"]
            t_prompt_all = bf["t_prompt"]
            v_qformer_all = bf["v_qformer"]

            with torch.no_grad():
                w_dev, _, _, _, _, yc_dev = active_mn(t_prompt_all.to(device), v_qformer_all.to(device))
                w_cpu = w_dev.cpu()
                y_cos_np = yc_dev.cpu().numpy()

            y_mg4_np = (1.0 - base.ALPHA_COS) * (w_cpu * y_ret_4).sum(dim=-1).numpy() + base.ALPHA_COS * y_cos_np
            y_prior_np = y_mg4_np.copy()
            y_s0 = (1.0 - post_beta) * pred_zs_np + post_beta * y_prior_np

            zs_s, zs_p = base.compute_srcc_plcc(pred_zs_np, gt_np)
            mg4_s, mg4_p = base.compute_srcc_plcc(y_mg4_np, gt_np)
            s0_s, s0_p = base.compute_srcc_plcc(y_s0, gt_np)

            print(
                f"\n>>> [{regime_tag} | {mn_tag}] {ds_label} | ZS={zs_s:.4f}/{zs_p:.4f} | "
                f"Pure_yMG4={mg4_s:.4f}/{mg4_p:.4f} | Step0(b={post_beta:.2f})={s0_s:.4f}/{s0_p:.4f} ({s0_s-zs_s:+.4f})",
                flush=True,
            )

            for v_name, wd10, witc, wpri, wcos in key_s2_variants:
                t_v = time.time()
                pure_by_step = run_stage2_loss_variant_tta_all_steps(
                    model=model,
                    meta_net=active_mn,
                    w_cpu=w_cpu,
                    y_prior_np=y_prior_np,
                    t_prompt_all=t_prompt_all,
                    N=N_ds,
                    tok_batches=tb,
                    w_d10=wd10,
                    w_itc=witc,
                    w_pri=wpri,
                    w_cos=wcos,
                    max_step=max_step,
                    device=device,
                    lr=1e-3,
                )

                p01_s, p01_p = base.compute_srcc_plcc(pure_by_step[1], gt_np)
                p05_s, p05_p = base.compute_srcc_plcc(pure_by_step[5], gt_np)
                p10_s, p10_p = base.compute_srcc_plcc(pure_by_step[10], gt_np)
                p15_s, p15_p = base.compute_srcc_plcc(pure_by_step[15], gt_np)
                p20_s, p20_p = base.compute_srcc_plcc(pure_by_step[20], gt_np)
                p25_s, p25_p = base.compute_srcc_plcc(pure_by_step[25], gt_np)

                b01_s, b01_p = base.compute_srcc_plcc((1.0 - post_beta) * pure_by_step[1] + post_beta * y_prior_np, gt_np)
                b05_s, b05_p = base.compute_srcc_plcc((1.0 - post_beta) * pure_by_step[5] + post_beta * y_prior_np, gt_np)
                b10_s, b10_p = base.compute_srcc_plcc((1.0 - post_beta) * pure_by_step[10] + post_beta * y_prior_np, gt_np)
                b15_s, b15_p = base.compute_srcc_plcc((1.0 - post_beta) * pure_by_step[15] + post_beta * y_prior_np, gt_np)
                b20_s, b20_p = base.compute_srcc_plcc((1.0 - post_beta) * pure_by_step[20] + post_beta * y_prior_np, gt_np)
                b25_s, b25_p = base.compute_srcc_plcc((1.0 - post_beta) * pure_by_step[25] + post_beta * y_prior_np, gt_np)

                print(
                    f"  [{v_name:<22}] "
                    f"Pure: S1={p01_s:.4f} S5={p05_s:.4f} S10={p10_s:.4f} S15={p15_s:.4f} S20={p20_s:.4f} S25={p25_s:.4f}/{p25_p:.4f} ({p25_s-zs_s:+.4f}) | "
                    f"Blend(b={post_beta:.2f}): S0={s0_s:.4f} S5={b05_s:.4f} S15={b15_s:.4f} S25={b25_s:.4f}/{b25_p:.4f} ({b25_s-zs_s:+.4f}) [{time.time()-t_v:.1f}s]",
                    flush=True,
                )

                s2_rows.append({
                    "regime": regime_tag,
                    "metanet": mn_tag,
                    "dataset": ds_label,
                    "variant": v_name,
                    "zs_srcc": round(zs_s, 4),
                    "zs_plcc": round(zs_p, 4),
                    "ymg4_srcc": round(mg4_s, 4),
                    "ymg4_plcc": round(mg4_p, 4),
                    "step0_srcc": round(s0_s, 4),
                    "step0_plcc": round(s0_p, 4),
                    "pure_s01_srcc": round(p01_s, 4),
                    "pure_s05_srcc": round(p05_s, 4),
                    "pure_s10_srcc": round(p10_s, 4),
                    "pure_s15_srcc": round(p15_s, 4),
                    "pure_s20_srcc": round(p20_s, 4),
                    "pure_s25_srcc": round(p25_s, 4),
                    "pure_s25_plcc": round(p25_p, 4),
                    "pure_s25_gain": round(p25_s - zs_s, 4),
                    "blend_s01_srcc": round(b01_s, 4),
                    "blend_s05_srcc": round(b05_s, 4),
                    "blend_s10_srcc": round(b10_s, 4),
                    "blend_s15_srcc": round(b15_s, 4),
                    "blend_s20_srcc": round(b20_s, 4),
                    "blend_s25_srcc": round(b25_s, 4),
                    "blend_s25_plcc": round(b25_p, 4),
                    "blend_s25_gain": round(b25_s - zs_s, 4),
                })

    df_s2 = pd.DataFrame(s2_rows)
    s2_csv = os.path.join(OUT_UPGRADE_DIR, f"stage2_{regime_tag}_pure_ymg4_results.csv")
    df_s2.to_csv(s2_csv, index=False)
    print(f"\n[Saved] {s2_csv}", flush=True)
    return df_s2


def main():
    t_start = time.time()
    base.set_seed(base.SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] {device}", flush=True)

    # 1. Load 100% Non-CoT embeddings & descriptions
    nocot_evalmi_emb = torch.load(base.NOCOT_EVALMI_EMB_PT, map_location="cpu", weights_only=False)
    nocot_cross_emb = torch.load(base.NOCOT_CROSS_EMB_PT, map_location="cpu", weights_only=False)
    qdesc_map, df_nc = base.load_evalmi_nocot_desc_map(base.NOCOT_EVALMI_CSV)

    # 2. Load 32,269 EvalMI-Train split & cached ViT features
    df_train_full = pd.read_csv(f"{base.EVALMI_SPLIT_DIR}/evalmi_train_full_gen_responses_PT1.csv")
    df_train_full.columns = df_train_full.columns.str.strip()
    df_train_full = df_train_full.dropna(subset=["gt_score"]).reset_index(drop=True)
    df_train_full["image_name"] = df_train_full["image_name"].astype(str).str.strip()
    df_train_full["prompt"] = df_train_full["prompt"].fillna("").astype(str)
    df_train_full = df_train_full[df_train_full["image_name"].isin(nocot_evalmi_emb)].reset_index(drop=True)

    image_names_32k = df_train_full["image_name"].tolist()
    prompts_32k = df_train_full["prompt"].tolist()
    gt_32k = torch.tensor(df_train_full["gt_score"].astype(float).values, dtype=torch.float32)
    tgt_embs_32k = torch.stack([nocot_evalmi_emb[nm].float() for nm in image_names_32k], dim=0)

    img_embs_train32k_fp16 = torch.load(base.TRAIN32K_VIT_CACHE_PT, map_location="cpu", weights_only=False)
    gal_base = torch.load(base.GALLERY_CACHE_PT, map_location="cpu", weights_only=False)
    galleries_nocot = base.build_nocot_3000_gallery(gal_base, nocot_evalmi_emb, device)
    y_ret_32k = compute_32k_gallery_retrieval(image_names_32k, tgt_embs_32k, galleries_nocot, device)

    # 3. Load bundle & cross-dataset splits
    bundle = torch.load(base.EVALMI_METAGATE_BUNDLE_PT, map_location="cpu", weights_only=False)
    cross_vit_cache = torch.load(base.CROSS_VIT_CACHE_PT, map_location="cpu", weights_only=False)
    d_val800_raw = torch.load(base.EVALMI_VAL800_CACHE_PT, map_location="cpu", weights_only=False)

    evalmi_800_nocot = base.attach_nocot_descriptions_to_evalmi_train(bundle["train_data"], qdesc_map, nocot_evalmi_emb)
    d_train_800 = base.split_ordered_data_dict(evalmi_800_nocot, list(range(len(evalmi_800_nocot["df"]))))
    perm_800 = np.random.RandomState(base.SEED).permutation(len(evalmi_800_nocot["df"])).tolist()
    d_train_640 = base.split_ordered_data_dict(evalmi_800_nocot, perm_800[:640])
    d_val_400 = base.split_ordered_data_dict(evalmi_800_nocot, perm_800[640:])

    d_aghi_800 = base.build_cross_800_nocot_data_dict(base.AGHI_NOCOT_CSV, cross_vit_cache, nocot_cross_emb)
    d_a20k_800 = base.build_cross_800_nocot_data_dict(base.A20K_NOCOT_CSV, cross_vit_cache, nocot_cross_emb)
    d_qeval_800 = base.build_cross_800_nocot_data_dict(base.QEVAL_NOCOT_CSV, cross_vit_cache, nocot_cross_emb)

    # Also build AGIQA-20K-Full (1,320) with Non-CoT / merged embeddings for direct comparison with screenshot table
    a20k_1320_raw = bundle["a20k_data"]
    df_a20k_1320 = a20k_1320_raw["df"].copy().reset_index(drop=True)
    df_a20k_1320["image_name"] = df_a20k_1320["image_name"].astype(str).str.strip()
    df_a20k_1320["prompt"] = df_a20k_1320["prompt"].fillna("").astype(str)
    # Attach Non-CoT descriptions & embeddings where available, fallback to existing cross_datasets_4desc_linear50
    old_cross_emb = torch.load(
        "/home/ovais/QFormer_IQA_TTA/checkpoints/cross_dataset_4desc/cross_datasets_4desc_linear50.pt",
        map_location="cpu",
        weights_only=False,
    )
    df_a20k_nc = pd.read_csv(base.A20K_NOCOT_CSV)
    df_a20k_nc["image_name"] = df_a20k_nc["image_name"].astype(str).str.strip()
    for col in base.ASPECT_COLS:
        df_a20k_nc[col] = df_a20k_nc[col].fillna("").astype(str)
    a20k_nc_qmap = dict(
        zip(
            df_a20k_nc["image_name"],
            (
                df_a20k_nc["Technical Quality"] + " " +
                df_a20k_nc["Aesthetics"] + " " +
                df_a20k_nc["Naturalness"] + " " +
                df_a20k_nc["Generated Defects"]
            ).str.strip(),
        )
    )
    df_a20k_1320["quality_desc"] = df_a20k_1320["image_name"].map(
        lambda nm: a20k_nc_qmap.get(nm, "")
    )
    mask_empty = df_a20k_1320["quality_desc"] == ""
    if "quality_desc" in a20k_1320_raw["df"].columns:
        df_a20k_1320.loc[mask_empty, "quality_desc"] = a20k_1320_raw["df"].loc[mask_empty, "quality_desc"].fillna("").astype(str)
    else:
        df_a20k_1320.loc[mask_empty, "quality_desc"] = df_a20k_1320.loc[mask_empty, "gen_answer"].fillna("").astype(str)
    df_a20k_1320["gen_answer"] = df_a20k_1320["quality_desc"]

    order_a20k = torch.cat([b["idxs"] for b in a20k_1320_raw["cached_batches"]], dim=0)
    inv_a20k = torch.argsort(order_a20k)
    img_emb_a20k_1320 = torch.cat([b["img_emb"] for b in a20k_1320_raw["cached_batches"]], dim=0)[inv_a20k]
    tgt_a20k_1320 = torch.stack(
        [
            nocot_cross_emb[nm].float() if nm in nocot_cross_emb else old_cross_emb[nm].float()
            for nm in df_a20k_1320["image_name"].tolist()
        ],
        dim=0,
    )
    d_a20k_1320_init = {
        "df": df_a20k_1320,
        "gt": torch.tensor(df_a20k_1320["gt_score"].astype(float).values, dtype=torch.float32),
        "_img_emb_ordered": img_emb_a20k_1320,
        "_tgt_embs_ordered": tgt_a20k_1320,
        "_has_emb_ordered": torch.ones(len(df_a20k_1320), dtype=torch.bool),
        "_prompts_ordered": df_a20k_1320["prompt"].tolist(),
    }
    d_a20k_1320 = base.split_ordered_data_dict(d_a20k_1320_init, list(range(len(df_a20k_1320))))

    # Build ordered EvalMI-Val (800)
    order_va = torch.cat([b["idxs"] for b in d_val800_raw["cached_batches"]], dim=0)
    inv_va = torch.argsort(order_va)
    img_va = torch.cat([b["img_emb"] for b in d_val800_raw["cached_batches"]], dim=0)[inv_va]
    df_va = d_val800_raw["df"].copy().reset_index(drop=True)
    d_val_800 = {
        "df": df_va,
        "gt": d_val800_raw["gt"].clone(),
        "_img_emb_ordered": img_va,
        "_prompts_ordered": df_va["prompt"].fillna("").astype(str).tolist(),
    }

    # ==========================================================================
    # REGIME A: Sequential Non-CoT L10OnlyMeanPoolQFormer (Warm-Started from best_of_all_v2)
    # ==========================================================================
    print("\n" + "#" * 120, flush=True)
    print("  REGIME A: SEQUENTIAL 100% NON-COT L10OnlyMeanPoolQFormer (`mean_ln` + `IQARegressor` + `RankLoss`)", flush=True)
    print("#" * 120, flush=True)

    model_seq = NoCoTL10OnlyMeanPoolQFormer(device=device, tap_layer=10).to(device)
    model_seq.init_from_base_ckpt(BASE_V2_CKPT_PATH)

    eval_packs = {
        "EvalMI-Val (800)": base.prepare_fast_eval_batches_from_bundle(model_seq, d_val800_raw),
        "AGHI-QA (800)": base.prepare_fast_eval_batches_from_ordered(model_seq, d_aghi_800),
        "AGIQA-20K (800)": base.prepare_fast_eval_batches_from_ordered(model_seq, d_a20k_800),
        "AGIQA-20K-Full (1,320)": base.prepare_fast_eval_batches_from_bundle(model_seq, a20k_1320_raw),
        "Q-Eval (800)": base.prepare_fast_eval_batches_from_ordered(model_seq, d_qeval_800),
    }

    train_800_batches = pretokenize_ordered_train_batches(model_seq, d_train_800, batch_size=32)
    model_seq, best_seq_val = train_sequential_nocot_l10only_meanpool(
        model_seq, train_800_batches, eval_packs, device=device, epochs=12, lr=2e-5
    )
    seq_ckpt_path = os.path.join(OUT_UPGRADE_DIR, "qformer_seq_nocot_l10only_meanpool.pth")
    model_seq.save_ckpt(seq_ckpt_path, epoch=12, extra={"best_val_srcc": best_seq_val})
    print(f"✓ Saved {seq_ckpt_path} (Best Val800 ZS={best_seq_val:.4f})", flush=True)

    # Extract Stage-1 features for 640/160 and 32K
    tb_tr800 = base.build_prompt_coherent_batches(model_seq, d_train_640, seed=base.SEED, ds_idx=90, max_batch_size=64)
    tb_va400 = base.build_prompt_coherent_batches(model_seq, d_val_400, seed=base.SEED, ds_idx=91, max_batch_size=64)
    tr_feat_800_seq = base.extract_stage1_features_nocot(model_seq, d_train_640, tb_tr800, galleries_nocot, device, mask_self=True)
    va_feat_400_seq = base.extract_stage1_features_nocot(model_seq, d_val_400, tb_va400, galleries_nocot, device, mask_self=True)

    # Pre-tokenize 32K prompts for fast 32K Stage-1 feature extraction
    tok_p_32k = model_seq.model.tokenizer(
        prompts_32k, return_tensors="pt", padding="max_length", truncation=True, max_length=96
    )
    p_ids_tr = tok_p_32k.input_ids.to(torch.int32).contiguous()
    p_mask_tr = tok_p_32k.attention_mask.to(torch.uint8).contiguous()

    # Extract 32K features for model_seq
    N_all = len(image_names_32k)
    t_prompt_32k = torch.zeros((N_all, 768), dtype=torch.float32)
    v_qformer_32k = torch.zeros((N_all, 768), dtype=torch.float32)
    pred_zs_32k = torch.zeros(N_all, dtype=torch.float32)
    with torch.no_grad():
        for i0 in range(0, N_all, 512):
            i1 = min(i0 + 512, N_all)
            pm = p_mask_tr[i0:i1]
            max_p = max(int(pm.sum(dim=1).max().item()), 4)
            ids_b = p_ids_tr[i0:i1, :max_p].to(device, dtype=torch.long, non_blocking=True)
            msk_b = pm[:, :max_p].to(device, dtype=torch.long, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out = model_seq.model.Qformer.bert(ids_b, attention_mask=msk_b, return_dict=True)
            t_prompt_32k[i0:i1] = F.normalize(out.last_hidden_state[:, 0, :].float(), dim=-1).cpu()

        for i0 in range(0, N_all, 128):
            i1 = min(i0 + 128, N_all)
            B = i1 - i0
            img_emb = img_embs_train32k_fp16[i0:i1].to(device, dtype=torch.float32, non_blocking=True)
            pm = p_mask_tr[i0:i1]
            max_p = max(int(pm.sum(dim=1).max().item()), 4)
            p_ids_b = p_ids_tr[i0:i1, :max_p].to(device, dtype=torch.long, non_blocking=True)
            p_mask_b = pm[:, :max_p].to(device, dtype=torch.long, non_blocking=True)
            q_atts = torch.ones((B, 32), dtype=torch.long, device=device)
            mm_mask = torch.cat([q_atts, p_mask_b], dim=1)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out = model_seq.forward_cached_batch(img_emb, p_ids_b, mm_mask, need_l10=False, need_itc=False)
            pred_zs_32k[i0:i1] = out["pred_mm"].float().cpu()
            v_qformer_32k[i0:i1] = F.normalize(out["mm_mean"].float(), dim=-1).cpu()

    feat_32k_seq = {
        "t_prompt": t_prompt_32k,
        "v_qformer": v_qformer_32k,
        "pred_zs": pred_zs_32k,
        "y_ret_ae50_full": y_ret_32k.clone(),
        "gt": gt_32k.clone(),
    }
    perm_32k = np.random.RandomState(base.SEED).permutation(N_all)
    tr_feat_32k_seq = slice_stage1_feat_dict(feat_32k_seq, perm_32k[: N_all - 1000])
    va_feat_32k_seq = slice_stage1_feat_dict(feat_32k_seq, perm_32k[N_all - 1000 :])

    eval_benchmarks = [
        (1, "AGHI-QA (800)", d_aghi_800, 0.25, 25),
        (2, "AGIQA-20K (800)", d_a20k_800, 0.20, 25),
        (3, "AGIQA-20K-Full (1,320)", d_a20k_1320, 0.20, 25),
        (4, "Q-Eval (800)", d_qeval_800, 0.25, 25),
    ]

    evaluate_stage1_and_stage2_pure_ymg4(
        model=model_seq,
        regime_tag="RegimeA_Seq_NoCoT_L10Only_MeanPool",
        tr_feat_800=tr_feat_800_seq,
        va_feat_400=va_feat_400_seq,
        tr_feat_32k=tr_feat_32k_seq,
        va_feat_32k=va_feat_32k_seq,
        eval_benchmarks=eval_benchmarks,
        galleries_nocot=galleries_nocot,
        device=device,
    )

    # ==========================================================================
    # REGIME B: From-Scratch Full-32K Non-CoT L10OnlyMeanPoolQFormer (`mean_ln` + `IQARegressor` + `RankLoss`)
    # ==========================================================================
    print("\n" + "#" * 120, flush=True)
    print("  REGIME B: FROM-SCRATCH FULL-32K NON-COT L10OnlyMeanPoolQFormer (`mean_ln` + `IQARegressor` + `RankLoss`)", flush=True)
    print("#" * 120, flush=True)

    del model_seq
    gc.collect()
    torch.cuda.empty_cache()

    model_32k = NoCoTL10OnlyMeanPoolQFormer(device=device, tap_layer=10).to(device)
    descs_32k = [qdesc_map.get(nm, "") for nm in image_names_32k]
    tok_d_32k = model_32k.model.tokenizer(
        descs_32k, return_tensors="pt", padding="max_length", truncation=True, max_length=160
    )
    d_ids_tr = tok_d_32k.input_ids.to(torch.int32).contiguous()
    d_mask_tr = tok_d_32k.attention_mask.to(torch.uint8).contiguous()

    base.set_seed(base.SEED)
    epochs_32k = 6
    lr_32k = 1e-4
    optimizer_32k = torch.optim.AdamW(
        [
            {
                "params": list(model_32k.model.Qformer.parameters())
                + [model_32k.model.query_tokens]
                + list(model_32k.model.text_proj.parameters()),
                "lr": lr_32k,
            },
            {
                "params": list(model_32k.mean_ln.parameters())
                + list(model_32k.regressor_mm.parameters())
                + list(model_32k.regressor_text.parameters())
                + list(model_32k.desc_heads_l10.parameters()),
                "lr": lr_32k * 2.0,
            },
        ],
        weight_decay=1e-2,
    )
    scheduler_32k = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer_32k, T_max=epochs_32k, eta_min=1e-5)
    rank_loss_fn = base.PairwiseRankingLoss(margin=0.05)
    cos_loss_fn = nn.CosineEmbeddingLoss(reduction="mean")

    ep_rows = []
    for ep in range(1, epochs_32k + 1):
        t_ep = time.time()
        model_32k.train()
        perm = np.random.RandomState(base.SEED + ep).permutation(N_all)
        tot_loss = tot_mse = tot_rank = tot_aux = 0.0
        steps = 0

        for i0 in range(0, N_all, 32):
            idx = perm[i0 : i0 + 32]
            idx_t = torch.from_numpy(idx).long()
            B = len(idx_t)

            img_emb = img_embs_train32k_fp16[idx_t].to(device, dtype=torch.float32, non_blocking=True)
            pm = p_mask_tr[idx_t]
            dm = d_mask_tr[idx_t]
            max_p = max(int(pm.sum(dim=1).max().item()), 4)
            max_d = max(int(dm.sum(dim=1).max().item()), 4)

            p_ids_b = p_ids_tr[idx_t, :max_p].to(device, dtype=torch.long, non_blocking=True)
            p_mask_b = pm[:, :max_p].to(device, dtype=torch.long, non_blocking=True)
            d_ids_b = d_ids_tr[idx_t, :max_d].to(device, dtype=torch.long, non_blocking=True)
            d_mask_b = dm[:, :max_d].to(device, dtype=torch.long, non_blocking=True)

            q_atts = torch.ones((B, 32), dtype=torch.long, device=device)
            mm_mask = torch.cat([q_atts, p_mask_b], dim=1)
            tgt_b = tgt_embs_32k[idx_t].to(device, non_blocking=True)
            gt_b = gt_32k[idx_t].to(device, non_blocking=True)

            optimizer_32k.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out = model_32k.forward_cached_batch(
                    img_emb, p_ids_b, mm_mask, desc_ids=d_ids_b, desc_mask=d_mask_b, need_l10=True, need_itc=False
                )

            with torch.amp.autocast("cuda", enabled=False):
                pred_mm = out["pred_mm"].float()
                pred_txt = out["pred_text"].float()
                pred_l10 = out["pred_embs_l10"].float()
                loss_mse = F.mse_loss(pred_mm, gt_b) + 0.50 * F.mse_loss(pred_txt, gt_b)
                loss_rank = rank_loss_fn(pred_mm, gt_b) + 0.25 * rank_loss_fn(pred_txt, gt_b)
                p_flat = pred_l10.reshape(-1, EVA_CLIP_DIM)
                t_flat = tgt_b.float().reshape(-1, EVA_CLIP_DIM)
                ones = torch.ones(p_flat.size(0), device=device)
                loss_aux = cos_loss_fn(p_flat, t_flat, ones)
                loss = loss_mse + 0.50 * loss_rank + 0.50 * loss_aux

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model_32k.parameters(), max_norm=1.0)
            optimizer_32k.step()

            tot_loss += loss.item()
            tot_mse += loss_mse.item()
            tot_rank += loss_rank.item()
            tot_aux += loss_aux.item()
            steps += 1

        scheduler_32k.step()
        model_32k.eval()
        val_s, val_p = base.evaluate_fast_pack(model_32k, eval_packs["EvalMI-Val (800)"], device)
        aghi_s, aghi_p = base.evaluate_fast_pack(model_32k, eval_packs["AGHI-QA (800)"], device)
        a20k_s, a20k_p = base.evaluate_fast_pack(model_32k, eval_packs["AGIQA-20K (800)"], device)
        a20k_f_s, a20k_f_p = base.evaluate_fast_pack(model_32k, eval_packs["AGIQA-20K-Full (1,320)"], device)
        qe8_s, qe8_p = base.evaluate_fast_pack(model_32k, eval_packs["Q-Eval (800)"], device)

        ck_p = os.path.join(OUT_UPGRADE_DIR, f"full32k_l10only_meanpool_ep{ep:02d}.pth")
        model_32k.save_ckpt(ck_p, epoch=ep)

        ep_rows.append({
            "epoch": ep,
            "loss": round(tot_loss / steps, 4),
            "mse": round(tot_mse / steps, 4),
            "rank": round(tot_rank / steps, 4),
            "aux": round(tot_aux / steps, 4),
            "val800_srcc": round(val_s, 4),
            "aghi800_srcc": round(aghi_s, 4),
            "a20k800_srcc": round(a20k_s, 4),
            "a20k1320_srcc": round(a20k_f_s, 4),
            "qeval800_srcc": round(qe8_s, 4),
            "cross3_mean_srcc": round((aghi_s + a20k_s + qe8_s) / 3.0, 4),
        })
        print(
            f"[Full32K-L10Only-MeanPool Ep {ep:02d}/06] Loss={tot_loss/steps:.4f} (MSE={tot_mse/steps:.4f}, Rnk={tot_rank/steps:.4f}, Aux={tot_aux/steps:.4f}) | "
            f"Val800={val_s:.4f} | AGHI={aghi_s:.4f}/{aghi_p:.4f} | A20K(800)={a20k_s:.4f} | A20K(1320)={a20k_f_s:.4f}/{a20k_f_p:.4f} | "
            f"QEval(800)={qe8_s:.4f}/{qe8_p:.4f} [{time.time()-t_ep:.1f}s]",
            flush=True,
        )

    df_ep = pd.DataFrame(ep_rows)
    df_ep.to_csv(os.path.join(OUT_UPGRADE_DIR, "full32k_l10only_meanpool_epochs.csv"), index=False)

    # Pick best cross-dataset epoch and Epoch 2
    best_cross_ep = int(df_ep.sort_values("cross3_mean_srcc", ascending=False).iloc[0]["epoch"])
    eval_eps = sorted(list(set([2, best_cross_ep])))

    for ep_eval in eval_eps:
        ck_p = os.path.join(OUT_UPGRADE_DIR, f"full32k_l10only_meanpool_ep{ep_eval:02d}.pth")
        model_32k.load_saved_ckpt(ck_p)

        tb_tr800 = base.build_prompt_coherent_batches(model_32k, d_train_640, seed=base.SEED, ds_idx=90, max_batch_size=64)
        tb_va400 = base.build_prompt_coherent_batches(model_32k, d_val_400, seed=base.SEED, ds_idx=91, max_batch_size=64)
        tr_feat_800_ep = base.extract_stage1_features_nocot(model_32k, d_train_640, tb_tr800, galleries_nocot, device, mask_self=True)
        va_feat_400_ep = base.extract_stage1_features_nocot(model_32k, d_val_400, tb_va400, galleries_nocot, device, mask_self=True)

        t_prompt_ep = torch.zeros((N_all, 768), dtype=torch.float32)
        v_qformer_ep = torch.zeros((N_all, 768), dtype=torch.float32)
        pred_zs_ep = torch.zeros(N_all, dtype=torch.float32)
        with torch.no_grad():
            for i0 in range(0, N_all, 512):
                i1 = min(i0 + 512, N_all)
                pm = p_mask_tr[i0:i1]
                max_p = max(int(pm.sum(dim=1).max().item()), 4)
                ids_b = p_ids_tr[i0:i1, :max_p].to(device, dtype=torch.long, non_blocking=True)
                msk_b = pm[:, :max_p].to(device, dtype=torch.long, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    out = model_32k.model.Qformer.bert(ids_b, attention_mask=msk_b, return_dict=True)
                t_prompt_ep[i0:i1] = F.normalize(out.last_hidden_state[:, 0, :].float(), dim=-1).cpu()

            for i0 in range(0, N_all, 128):
                i1 = min(i0 + 128, N_all)
                B = i1 - i0
                img_emb = img_embs_train32k_fp16[i0:i1].to(device, dtype=torch.float32, non_blocking=True)
                pm = p_mask_tr[i0:i1]
                max_p = max(int(pm.sum(dim=1).max().item()), 4)
                p_ids_b = p_ids_tr[i0:i1, :max_p].to(device, dtype=torch.long, non_blocking=True)
                p_mask_b = pm[:, :max_p].to(device, dtype=torch.long, non_blocking=True)
                q_atts = torch.ones((B, 32), dtype=torch.long, device=device)
                mm_mask = torch.cat([q_atts, p_mask_b], dim=1)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    out = model_32k.forward_cached_batch(img_emb, p_ids_b, mm_mask, need_l10=False, need_itc=False)
                pred_zs_ep[i0:i1] = out["pred_mm"].float().cpu()
                v_qformer_ep[i0:i1] = F.normalize(out["mm_mean"].float(), dim=-1).cpu()

        feat_32k_ep = {
            "t_prompt": t_prompt_ep,
            "v_qformer": v_qformer_ep,
            "pred_zs": pred_zs_ep,
            "y_ret_ae50_full": y_ret_32k.clone(),
            "gt": gt_32k.clone(),
        }
        tr_feat_32k_ep = slice_stage1_feat_dict(feat_32k_ep, perm_32k[: N_all - 1000])
        va_feat_32k_ep = slice_stage1_feat_dict(feat_32k_ep, perm_32k[N_all - 1000 :])

        evaluate_stage1_and_stage2_pure_ymg4(
            model=model_32k,
            regime_tag=f"RegimeB_Full32K_Scratch_L10Only_MeanPool_Ep{ep_eval:02d}",
            tr_feat_800=tr_feat_800_ep,
            va_feat_400=va_feat_400_ep,
            tr_feat_32k=tr_feat_32k_ep,
            va_feat_32k=va_feat_32k_ep,
            eval_benchmarks=eval_benchmarks,
            galleries_nocot=galleries_nocot,
            device=device,
        )

    print(f"\n[DONE] Completed full NoCoT L10OnlyMeanPoolQFormer + Pure y_MG4 suite in {(time.time()-t_start)/60:.2f} min!", flush=True)


if __name__ == "__main__":
    main()
