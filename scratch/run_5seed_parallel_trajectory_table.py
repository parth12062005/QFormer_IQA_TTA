#!/home/ovais/miniconda/envs/qwen_vl/bin/python
"""
5-Seed Parallel End-to-End MARQ-TTA Trajectory Benchmark (Protocol A)
Runs seeds [42, 43, 44, 45, 46] CONCURRENTLY in 5 parallel GPU worker processes on 32 GB V100 VRAM.

Per Seed s in [42, 43, 44, 45, 46]:
  1. Stage 0 (L10OnlyMeanPoolQFormer):
     - Loads BLIP-2 on CPU and strips ViT-g/14 BEFORE moving Q-Former to CUDA (eliminates 4GB transient ViT spike).
     - Warm-starts from `best_of_all_v2.pth` and fine-tunes for 12 epochs (`lr=2e-5`) on `EvalMI-Train (800)`
       with seed `s` controlling `set_seed(s)`, `RandomState(s + ep)` batch permutation, and `Dropout(0.1)`.
  2. Stage 1 (CleanMetaNet):
     - Extracts fresh Stage-1 features + 3,000-prototype AE-50 softmax retrieval (`tau_g = 0.03`, LOO on EvalMI-Train).
     - Trains `CleanMetaNet(use_shared=False, use_cos_in_gate=False)` (`feat_384` ONLY) for 60 epochs (`lr=1.5e-3`)
       with seed `s` controlling weight initialization, `torch.randperm`, and `Dropout(0.15)` on:
         `y_meta = 0.92 * sum_{k=1}^4 w_{i,k} * y_{i,k}^{ret} + 0.08 * y_cos`
         `L_Stage1 = 1.00 * L_MSE + 0.50 * L_Rank + 0.35 * L_KL + 0.06 * L_MOS_BT`
  3. Stage 2 (25-Step 4-Loss Query_Only Episodic TTA, Universal Constant beta = 0.25):
     - Evaluates all 5 datasets:
         * AGHI-QA (800)       -> SRCC / PLCC @25
         * AGIQA-20K (1320)    -> SRCC / PLCC @25
         * AGIQA-3K (800)      -> SRCC / PLCC @20
         * Q-Eval-Sub (500)    -> SRCC / PLCC @25
         * HPDv2 (800)         -> PairAcc (%) @15
     - For `s == 42`: keeps canonical test-stream order & HPD-800 split so Seed 42 matches the locked table.
     - For `s != 42`: permutes arriving test-image stream `pi_s ~ Perm(N)` across `BS = 64` episodic batches
       (scatter-writing predictions back to exact image index `idxs_cpu`) and samples HPD-800 by prompt with `seed=s`.

Outputs (saved non-destructively without touching locked root checkpoints):
  - checkpoints/best_of_all_v2_seed42/multi_seed_5run/seed_{s}_trajectory.csv
  - checkpoints/best_of_all_v2_seed42/multi_seed_5run/all_5seeds_raw_trajectories.csv
  - checkpoints/best_of_all_v2_seed42/multi_seed_5run/summary_5seeds_mean_std_trajectory_table.csv
"""

import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["MPLCONFIGDIR"] = "/tmp/mpl_cache"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"

import copy
import gc
import sys
import time
import traceback
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.multiprocessing as mp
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
    load_per_aspect_desc_df,
    compute_weighted_aux_cosine_loss,
)
from train_eval_metanet_full3k_ae50_softmax import (
    GALLERY_CACHE_PT,
    EVALMI_METAGATE_BUNDLE_PT,
    HPD_FEATURES_CACHE_PT,
    set_seed,
)
from eval_balanced_800_all_datasets import (
    EVALMI_VAL800_CACHE_PT,
    prepare_hpd_800_split,
)
from eval_hpd_benchmark import HPD_CSV, evaluate_pairs
from run_finalized_evaclip_3loss_metanet_2loss_tta_best_of_all_v2 import (
    attach_full3000_ae50_softmax_clean,
)
from ablation_mos_calibrated_cosine_hadamard import mos_weighted_barlow_twins_loss
from ablation_clean_384d_unshared_metanet import CleanMetaNet
from run_pipeline_a_sequential_l10only_meanpool import (
    pretokenize_split_batches,
    EVAL_STEPS,
)
from run_a3k_and_pku_800_marq_tta import build_data_dict

SEEDS = [42, 43, 44, 45, 46]
ALPHA_COS = 0.08
BETA_UNIV = 0.25
REPORT_STEPS = (0, 1, 5, 10, 15, 20, 25)
MULTI_OUT_DIR = os.path.join(OUT_DIR, "multi_seed_5run")


class LightweightL10OnlyMeanPoolQFormer(nn.Module):
    """
    Identical architecture & state_dict layout to `L10OnlyMeanPoolQFormer`, except BLIP-2 is
    instantiated on CPU and `visual_encoder` + `ln_vision` (~4 GB ViT-g/14) are deleted BEFORE
    moving Q-Former BERT to CUDA so 5 workers fit comfortably in 32 GB VRAM simultaneously.
    """
    def __init__(self, device, tap_deep=10):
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
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.model.Qformer.load_state_dict(ckpt["qformer.Qformer"])
        with torch.no_grad():
            self.model.query_tokens.copy_(ckpt["query_tokens"].to(self.device))
        self.model.text_proj.load_state_dict(ckpt["text_proj"])
        self.regressor_text.load_state_dict(ckpt["regressor_text"])
        self.desc_heads_l10.load_state_dict(ckpt["desc_heads_l10"])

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


def pretokenize_permuted_stream_batches(model, d_dict, perm=None, batch_size=64):
    """
    If `perm is None` (used on `seed == 42` and training/val splits), uses exact `pretokenize_split_batches`.
    If `perm is not None` (`seed != 42` test streams), reorders the N arriving test images by `perm`
    into fresh `BS = 64` episodic TTA batches while keeping exact original global indices `idxs`.
    """
    if perm is None:
        return pretokenize_split_batches(model, d_dict)

    df = d_dict["df"]
    N = len(df)
    descs_all = df["gen_answer"].fillna("").astype(str).tolist()

    order_idxs = torch.cat([b["idxs"] for b in d_dict["cached_batches"]], dim=0)
    inv_perm = torch.argsort(order_idxs)
    img_emb_ordered = torch.cat([b["img_emb"] for b in d_dict["cached_batches"]], dim=0)[inv_perm]
    tgt_embs_ordered = torch.cat([b["tgt_embs"] for b in d_dict["cached_batches"]], dim=0)[inv_perm]
    has_emb_ordered = torch.cat([b["has_emb"] for b in d_dict["cached_batches"]], dim=0)[inv_perm]

    prompts_ordered = [None] * N
    for b in d_dict["cached_batches"]:
        for loc_i, glob_i in enumerate(b["idxs"].tolist()):
            prompts_ordered[glob_i] = b["prompts"][loc_i]

    tok_batches = []
    for start in range(0, N, batch_size):
        end = min(start + batch_size, N)
        idxs = torch.tensor(perm[start:end], dtype=torch.long)
        prompts = [prompts_ordered[i] for i in idxs.tolist()]
        descs = [descs_all[i] for i in idxs.tolist()]
        tok_p = model.model.tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=128)
        tok_d = model.model.tokenizer(descs, return_tensors="pt", padding=True, truncation=True, max_length=256)
        B = len(prompts)
        q_atts = torch.ones((B, 32), dtype=torch.long)
        mm_mask = torch.cat([q_atts, tok_p.attention_mask], dim=1)
        tok_batches.append({
            "idxs": idxs,
            "img_emb": img_emb_ordered[idxs],
            "input_ids": tok_p.input_ids,
            "mm_mask": mm_mask,
            "desc_ids": tok_d.input_ids,
            "desc_mask": tok_d.attention_mask,
            "tgt_embs": tgt_embs_ordered[idxs],
            "has_emb": has_emb_ordered[idxs],
            "gt": d_dict["gt"][idxs],
            "text_feat_fixed": None,
        })
    return tok_batches


def train_stage0_qformer_seeded(model, train_batches, val_batches, val_gt_np, device, seed, log_fn, epochs=12, lr=2e-5):
    set_seed(seed)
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
        perm = np.random.RandomState(seed + ep).permutation(len(train_batches))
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
        if ep in (1, 6, 12):
            log_fn(f"[Seed {seed} | Stage-0 Ep {ep:02d}/{epochs:02d}] Loss={tot_loss/len(train_batches):.4f} | Val800 ZS={srcc_va:.4f}/{plcc_va:.4f} (Best={best_val_srcc:.4f})")

    optimizer.zero_grad(set_to_none=True)
    model._inter_deep = None
    del optimizer, scheduler, out, loss, loss_mse, loss_rank, loss_aux10
    gc.collect()
    torch.cuda.empty_cache()

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    return model, best_val_srcc


@torch.no_grad()
def extract_stage1_features_pureret(model, d_dict, tok_batches, merged_emb, galleries, device, mask_self=False):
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
        b["pred_zs"] = out["pred_mm"].cpu()
        b["text_feat_fixed"] = tfeat_qdesc_cpu[idxs]

    d_dict["pred_zs"] = pred_zs
    d_dict["v_qformer"] = v_qformer
    d_dict["t_prompt"] = t_prompt_cls.cpu()
    d_dict["S1_pt_gen"] = pt_gen.cpu()
    attach_full3000_ae50_softmax_clean(d_dict, merged_emb, galleries, device, tau_g=0.03, mask_self=mask_self)


def train_stage1_metanet_seeded(train_data, val_data, device, seed, epochs=60, lr=1.5e-3):
    set_seed(seed)
    meta_net = CleanMetaNet(use_shared=False, use_cos_in_gate=False, hidden_dim=128, dropout=0.15, temp=0.65).to(device)
    optimizer = torch.optim.AdamW(meta_net.parameters(), lr=lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    rank_loss_fn = PairwiseRankingLoss(margin=0.025)

    N_tr = len(train_data["gt"])
    t_prompt_tr = train_data["t_prompt"].to(device)
    v_qf_tr = train_data["v_qformer"].to(device)
    y_ret_tr = train_data["y_ret_ae50_full"].to(device)
    gt_tr = train_data["gt"].to(device)

    t_prompt_va = val_data["t_prompt"].to(device)
    v_qf_va = val_data["v_qformer"].to(device)
    y_ret_va = val_data["y_ret_ae50_full"].to(device)
    gt_va = val_data["gt"].to(device)

    abs_err_tr = torch.abs(y_ret_tr - gt_tr.unsqueeze(-1))
    abs_err_centered = abs_err_tr - abs_err_tr.mean(dim=0, keepdim=True)
    oracle_prob_tr = F.softmax(-abs_err_centered / 0.02, dim=-1)

    batch_size = 128
    best_val_srcc = -1.0
    best_state = None

    for ep in range(1, epochs + 1):
        meta_net.train()
        perm = torch.randperm(N_tr, device=device)
        for i0 in range(0, N_tr, batch_size):
            idx = perm[i0 : i0 + batch_size]
            optimizer.zero_grad()

            w_asp, logits, hp, hv, s_cos, y_cos = meta_net(t_prompt_tr[idx], v_qf_tr[idx])
            y_ret_pure = torch.sum(w_asp * y_ret_tr[idx], dim=-1)
            y_meta = (1.0 - ALPHA_COS) * y_ret_pure + ALPHA_COS * y_cos

            loss_mse = F.mse_loss(y_meta, gt_tr[idx])
            loss_rank = rank_loss_fn(y_meta, gt_tr[idx])
            loss_kl = F.kl_div(F.log_softmax(logits, dim=-1), oracle_prob_tr[idx], reduction="batchmean")
            loss_mbt = mos_weighted_barlow_twins_loss(hp, hv, gt_tr[idx], lambda_off=0.02)

            loss = 1.00 * loss_mse + 0.50 * loss_rank + 0.35 * loss_kl + 0.06 * loss_mbt
            loss.backward()
            optimizer.step()

        scheduler.step()
        meta_net.eval()
        with torch.no_grad():
            w_va, _, _, _, _, y_cos_va = meta_net(t_prompt_va, v_qf_va)
            y_ret_va_pure = torch.sum(w_va * y_ret_va, dim=-1)
            y_meta_va = (1.0 - ALPHA_COS) * y_ret_va_pure + ALPHA_COS * y_cos_va
            srcc_va, _ = compute_srcc_plcc(y_meta_va.cpu().numpy(), gt_va.cpu().numpy())
            if srcc_va > best_val_srcc:
                best_val_srcc = srcc_va
                best_state = {k: v.cpu().clone() for k, v in meta_net.state_dict().items()}

    del optimizer, scheduler
    meta_net.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    meta_net.eval()
    return meta_net, best_val_srcc


def run_strict_4loss_episodic_tta_scatter(model, meta_net, d_dict, tok_batches, device, lr=1e-3):
    """
    Stage-2 25-Step 4-Loss Query_Only Episodic TTA with exact index scatter-write (`pure_by_step[st][idxs_cpu]`)
    so permuted test-stream arrival orders (`perm`) align 100% accurately with `y_prior_np` and `gt_np`.
    """
    max_step = max(EVAL_STEPS)
    N = len(d_dict["df"])

    for p in meta_net.parameters():
        p.requires_grad_(False)
    meta_net.eval()

    for p in model.parameters():
        p.requires_grad_(False)
    model.model.query_tokens.requires_grad_(True)
    model.eval()

    n_trainable_model = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_trainable_meta = sum(p.numel() for p in meta_net.parameters() if p.requires_grad)
    assert n_trainable_model == 24576, f"Expected 24576 trainable query params, got {n_trainable_model}"
    assert n_trainable_meta == 0, f"Expected 0 trainable MetaNet params, got {n_trainable_meta}"

    all_idxs = torch.cat([b["idxs"] for b in tok_batches], dim=0).tolist()
    assert len(all_idxs) == N and set(all_idxs) == set(range(N)), "Test stream batches must form a bijection on 0..N-1!"

    tta_params = [model.model.query_tokens]
    q_snap = model.model.query_tokens.detach().clone()

    s1_np = d_dict["S1_pt_gen"].numpy()
    y_ret_4 = d_dict["y_ret_ae50_full"]

    with torch.no_grad():
        w_dev, _, _, _, _, y_cos_dev = meta_net(
            d_dict["t_prompt"].to(device), d_dict["v_qformer"].to(device)
        )
        w_cpu = w_dev.cpu()
        y_cos_np = y_cos_dev.cpu().numpy()

    y_ret_gated_np = (w_cpu * y_ret_4).sum(dim=-1).numpy()
    y_mg4_np = (1.0 - ALPHA_COS) * y_ret_gated_np + ALPHA_COS * y_cos_np
    y_prior_np = 0.50 * s1_np + 0.50 * y_mg4_np

    pure_by_step = {st: torch.zeros(N, dtype=torch.float32) for st in EVAL_STEPS}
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

            if (s - 1) in EVAL_STEPS:
                pure_by_step[s - 1][idxs_cpu] = pred_mm.detach().cpu()

            loss_d10 = compute_weighted_aux_cosine_loss(pred_l10, tgt_embs, has_emb, w_b)
            mm_norm = F.normalize(mm_proj, dim=-1)
            loss_itc = (1.0 - (mm_norm * text_feat_fixed).sum(dim=-1)).mean()
            loss_pri = F.mse_loss(pred_mm, y_inloop.detach())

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
            pure_by_step[max_step][idxs_cpu] = out_end["pred_mm"].cpu()
            model.model.query_tokens.copy_(q_snap)

        assert torch.equal(model.model.query_tokens, q_snap), "Episodic reset failed!"
        optimizer.zero_grad(set_to_none=True)
        model._inter_deep = None

    torch.cuda.empty_cache()
    pure_np_by_step = {st: pure_by_step[st].numpy() for st in EVAL_STEPS}
    return pure_np_by_step, y_mg4_np, y_prior_np


def eval_hpd_pair_acc(df_pairs_hpd800, hpd_800, scores_np):
    df_hpd = hpd_800["df"]
    score_map = {
        (str(r["image_name"]), str(r["prompt"])): float(sc)
        for (_, r), sc in zip(df_hpd.iterrows(), scores_np)
    }
    return evaluate_pairs(df_pairs_hpd800, score_map)["pair_acc"]


def parse_existing_pretty_csv(seed_csv_path, keep_datasets=None):
    """Loads already-completed rows from `seed_{s}_trajectory.csv` into `(raw_rows, pretty_rows)`."""
    df_p = pd.read_csv(seed_csv_path)
    if keep_datasets is not None:
        df_p = df_p[df_p["dataset"].isin(keep_datasets)].reset_index(drop=True)
    raw_rows, pretty_rows = [], []
    for _, r in df_p.iterrows():
        pretty_rows.append(dict(r))
        seed = int(r["seed"])
        ds_label = str(r["dataset"])
        fstep = int(r["final_step"])
        if str(r["metric"]) == "SRCC/PLCC":
            def sp(val):
                a, b = str(val).split(" ")[0].split("/")
                return float(a), float(b)
            zs1, zs2 = sp(r["zero_shot"])
            st_m1, st_m2 = {}, {}
            for st in REPORT_STEPS:
                st_m1[st], st_m2[st] = sp(r[f"step_{st}"])
            fn1, fn2 = sp(r["final_tta"])
            raw_rows.append({
                "seed": seed,
                "dataset": ds_label,
                "metric_mode": "srcc_plcc",
                "final_step": fstep,
                "zs_m1": zs1, "zs_m2": zs2,
                **{f"step_{st}_m1": st_m1[st] for st in REPORT_STEPS},
                **{f"step_{st}_m2": st_m2[st] for st in REPORT_STEPS},
                "final_m1": fn1, "final_m2": fn2,
                "gain_m1": fn1 - zs1, "gain_m2": fn2 - zs2,
            })
        else:
            def pc(val):
                return float(str(val).split(" ")[0].replace("%", ""))
            zs_a = pc(r["zero_shot"])
            st_a = {st: pc(r[f"step_{st}"]) for st in REPORT_STEPS}
            fn_a = pc(r["final_tta"])
            raw_rows.append({
                "seed": seed,
                "dataset": ds_label,
                "metric_mode": "pair_acc",
                "final_step": fstep,
                "zs_m1": zs_a, "zs_m2": np.nan,
                **{f"step_{st}_m1": st_a[st] for st in REPORT_STEPS},
                **{f"step_{st}_m2": np.nan for st in REPORT_STEPS},
                "final_m1": fn_a, "final_m2": np.nan,
                "gain_m1": fn_a - zs_a, "gain_m2": np.nan,
            })
    return raw_rows, pretty_rows


def run_phase1_train_worker(seed, result_queue):
    """
    Phase 1 Worker (runs alone on V100, peak 16.74 GB / 31.75 GB, exits cleanly to free 100% of Stage-0 VRAM):
    Trains Stage-0 Q-Former (12 ep) + Stage-1 CleanMetaNet (60 ep) for `seed` and saves checkpoints.
    """
    log_path = os.path.join(MULTI_OUT_DIR, f"seed_{seed}.log")
    log_f = open(log_path, "a", buffering=1)

    def log_fn(msg):
        ts = time.strftime("%H:%M:%S")
        line = f"[{ts}] {msg}"
        log_f.write(line + "\n")
        print(line, flush=True)

    try:
        t0 = time.time()
        torch.cuda.init()
        torch.cuda.set_device(0)
        device = torch.device("cuda:0")
        _ = torch.empty(1, device=device)
        torch.cuda.reset_peak_memory_stats(0)
        set_seed(seed)
        log_fn(f"[Seed {seed} | Phase 1] Training Stage-0 Q-Former + Stage-1 CleanMetaNet on {device}")

        emb_evalmi = torch.load(EMBEDDINGS_PT, map_location="cpu", weights_only=False)
        emb_cross = torch.load(CROSS_EMBEDDINGS_PT, map_location="cpu", weights_only=False)
        merged_emb = {**emb_evalmi, **emb_cross}
        galleries = torch.load(GALLERY_CACHE_PT, map_location=device, weights_only=False)

        bundle = torch.load(EVALMI_METAGATE_BUNDLE_PT, map_location="cpu", weights_only=False)
        train_800 = bundle["train_data"]
        val_400 = bundle["val_data"]
        val_800 = torch.load(EVALMI_VAL800_CACHE_PT, map_location="cpu", weights_only=False)

        model = LightweightL10OnlyMeanPoolQFormer(device=device, tap_deep=10).to(device)
        model.init_from_base_ckpt(CKPT_PATH)

        tok_train = pretokenize_split_batches(model, train_800)
        tok_val400 = pretokenize_split_batches(model, val_400)
        tok_val800 = pretokenize_split_batches(model, val_800)

        t_s0 = time.time()
        model, best_qf_val = train_stage0_qformer_seeded(
            model,
            train_batches=tok_train,
            val_batches=tok_val800,
            val_gt_np=val_800["gt"].numpy(),
            device=device,
            seed=seed,
            log_fn=log_fn,
            epochs=12,
            lr=2e-5,
        )
        peak_s0_gb = torch.cuda.max_memory_allocated(0) / (1024 ** 3)
        log_fn(f"[Seed {seed} | Phase 1] Stage-0 done in {time.time()-t_s0:.1f}s | Best Val800 ZS={best_qf_val:.4f} | Peak={peak_s0_gb:.2f} GB")

        t_s1 = time.time()
        extract_stage1_features_pureret(model, train_800, tok_train, merged_emb, galleries, device, mask_self=True)
        extract_stage1_features_pureret(model, val_400, tok_val400, merged_emb, galleries, device, mask_self=False)

        meta_net, best_meta_val = train_stage1_metanet_seeded(
            train_800, val_400, device=device, seed=seed, epochs=60, lr=1.5e-3
        )
        log_fn(f"[Seed {seed} | Phase 1] Stage-1 CleanMetaNet done in {time.time()-t_s1:.1f}s | Best Val400 MG4={best_meta_val:.4f}")

        torch.save(model.state_dict(), os.path.join(MULTI_OUT_DIR, f"qformer_seed_{seed}.pth"))
        torch.save(meta_net.state_dict(), os.path.join(MULTI_OUT_DIR, f"metanet_seed_{seed}.pth"))
        log_fn(f"✓ [Seed {seed} | Phase 1] Saved Stage-0 & Stage-1 checkpoints in {time.time()-t0:.1f}s")
        log_f.close()
        result_queue.put(("ok", seed, None))
    except Exception as e:
        tb = traceback.format_exc()
        log_fn(f"✗ [Seed {seed} | Phase 1] FAILED: {e}\n{tb}")
        log_f.close()
        result_queue.put(("err", seed, tb))


def run_phase2_tta_worker(rank, seed, datasets_to_run, prior_raw, prior_pretty, gpu_sem, io_sem, result_queue):
    """
    Phase 2 Parallel Stage-2 TTA Worker (`3` concurrent workers on 31.75 GiB V100, ~7.8 GB/worker -> ~23.4 GB total).
    Evaluates on the exact fixed 5 benchmark test splits (`HPDv2 (800)` = locked `seed=42` 1,691-pair split)
    with per-seed trained checkpoints (`qformer_seed_{s}.pth`, `metanet_seed_{s}.pth`) and test-stream permutation `pi_s`.
    """
    log_path = os.path.join(MULTI_OUT_DIR, f"seed_{seed}.log")
    log_f = open(log_path, "a", buffering=1)

    def log_fn(msg):
        ts = time.strftime("%H:%M:%S")
        line = f"[{ts}] {msg}"
        log_f.write(line + "\n")
        print(line, flush=True)

    gpu_sem.acquire()
    try:
        t0 = time.time()
        torch.cuda.init()
        torch.cuda.set_device(0)
        device = torch.device("cuda:0")
        _ = torch.empty(1, device=device)
        torch.cuda.reset_peak_memory_stats(0)
        set_seed(seed)
        log_fn(f"[Seed {seed} | Phase 2] Worker #{rank} acquired GPU slot on {device} for {datasets_to_run}")

        with io_sem:
            emb_evalmi = torch.load(EMBEDDINGS_PT, map_location="cpu", weights_only=False)
            emb_cross = torch.load(CROSS_EMBEDDINGS_PT, map_location="cpu", weights_only=False)
            a3k_dir = "/home/ovais/QFormer_IQA_TTA/dataset/a3k_800"
            a3k_emb = torch.load(os.path.join(a3k_dir, "a3k_800_ae50_embeddings.pt"), map_location="cpu", weights_only=False)
            merged_emb = {**emb_evalmi, **emb_cross, **a3k_emb}
            galleries = torch.load(GALLERY_CACHE_PT, map_location=device, weights_only=False)

            bundle = torch.load(EVALMI_METAGATE_BUNDLE_PT, map_location="cpu", weights_only=False)
            train_800 = bundle["train_data"]
            aghi_800 = bundle["aghi_data"]
            a20k_1320 = bundle["a20k_data"]
            qeval_500 = bundle["qeval_data"]

            a3k_800 = None
            if "AGIQA-3K (800)" in datasets_to_run:
                df_a3k_pt1 = pd.read_csv(os.path.join(a3k_dir, "a3k_800_PT1_normalized.csv"))
                df_a3k_pt1["gen_answer"] = df_a3k_pt1["pt1_gen_answer"]
                df_a3k_pt1 = load_per_aspect_desc_df(
                    df_a3k_pt1, "/home/ovais/QFormer_IQA_TTA/checkpoints/cross_dataset_4desc/A3K_800_4desc.csv"
                )
                a3k_800 = build_data_dict(
                    df_a3k_pt1,
                    os.path.join(a3k_dir, "images"),
                    os.path.join(a3k_dir, "a3k_800_vit_cache.pt"),
                    a3k_emb,
                    device,
                )

            hpd_800, df_pairs_hpd800 = None, None
            if "HPDv2 (800) (PairAcc)" in datasets_to_run:
                hpd_full = torch.load(HPD_FEATURES_CACHE_PT, map_location="cpu", weights_only=False)
                df_pairs_full = pd.read_csv(HPD_CSV)
                df_pairs_full.columns = df_pairs_full.columns.str.strip()
                # Fixed benchmark test split (`seed=42` -> 800 images, 1,691 preference pairs across ALL seeds!)
                hpd_800, df_pairs_hpd800 = prepare_hpd_800_split(hpd_full, df_pairs_full, seed=42)

        train_imgs = set(train_800["df"]["image_name"].astype(str).tolist())
        all_eval_splits = [
            (0, "AGHI-QA (800)", aghi_800, 25, "srcc_plcc"),
            (1, "AGIQA-20K (1320)", a20k_1320, 25, "srcc_plcc"),
            (2, "AGIQA-3K (800)", a3k_800, 20, "srcc_plcc"),
            (3, "Q-Eval-Sub (500)", qeval_500, 25, "srcc_plcc"),
            (4, "HPDv2 (800) (PairAcc)", hpd_800, 15, "pair_acc"),
        ]

        model = LightweightL10OnlyMeanPoolQFormer(device=device, tap_deep=10).to(device)
        model.load_state_dict(torch.load(os.path.join(MULTI_OUT_DIR, f"qformer_seed_{seed}.pth"), map_location=device, weights_only=False))
        model.eval()

        meta_net = CleanMetaNet(use_shared=False, use_cos_in_gate=False, hidden_dim=128, dropout=0.15, temp=0.65).to(device)
        meta_net.load_state_dict(torch.load(os.path.join(MULTI_OUT_DIR, f"metanet_seed_{seed}.pth"), map_location=device, weights_only=False))
        meta_net.eval()

        raw_rows = list(prior_raw)
        pretty_rows = list(prior_pretty)

        for ds_idx, ds_label, d_sp, final_step, metric_mode in all_eval_splits:
            if ds_label not in datasets_to_run:
                continue
            overlap = len(train_imgs.intersection(set(d_sp["df"]["image_name"].astype(str).tolist())))
            assert overlap == 0, f"[Seed {seed}] Leakage on {ds_label}: {overlap}"

            t_ds = time.time()
            N_ds = len(d_sp["df"])
            perm_stream = None if seed == 42 else np.random.RandomState(seed * 100 + ds_idx).permutation(N_ds)

            tok_sp = pretokenize_permuted_stream_batches(model, d_sp, perm=perm_stream, batch_size=64)
            extract_stage1_features_pureret(model, d_sp, tok_sp, merged_emb, galleries, device, mask_self=False)
            pure_by_step, y_mg4_np, y_prior_np = run_strict_4loss_episodic_tta_scatter(
                model, meta_net, d_sp, tok_sp, device, lr=1e-3
            )

            pred_zs_np = d_sp["pred_zs"].numpy()
            gt_np = d_sp["gt"].numpy()

            if metric_mode == "srcc_plcc":
                zs_s, zs_p = compute_srcc_plcc(pred_zs_np, gt_np)
                step_s, step_p = {}, {}
                for st in REPORT_STEPS:
                    p_pure = pred_zs_np if st == 0 else pure_by_step[st]
                    p_tta = (1.0 - BETA_UNIV) * p_pure + BETA_UNIV * y_prior_np
                    sv, pv = compute_srcc_plcc(p_tta, gt_np)
                    step_s[st] = float(sv)
                    step_p[st] = float(pv)

                fin_s, fin_p = step_s[final_step], step_p[final_step]
                gain_s, gain_p = fin_s - float(zs_s), fin_p - float(zs_p)

                log_fn(
                    f"[Seed {seed} | {ds_label:<21}] ZS={zs_s:.4f}/{zs_p:.4f} | "
                    f"S0={step_s[0]:.4f}/{step_p[0]:.4f} | S10={step_s[10]:.4f}/{step_p[10]:.4f} | "
                    f"Final(@{final_step})={fin_s:.4f}/{fin_p:.4f} | Gain={gain_s:+.4f}/{gain_p:+.4f} [{time.time()-t_ds:.1f}s]"
                )

                raw_rows.append({
                    "seed": seed,
                    "dataset": ds_label,
                    "metric_mode": metric_mode,
                    "final_step": final_step,
                    "zs_m1": float(zs_s), "zs_m2": float(zs_p),
                    **{f"step_{st}_m1": step_s[st] for st in REPORT_STEPS},
                    **{f"step_{st}_m2": step_p[st] for st in REPORT_STEPS},
                    "final_m1": fin_s, "final_m2": fin_p,
                    "gain_m1": gain_s, "gain_m2": gain_p,
                })
                pretty_rows.append({
                    "seed": seed,
                    "dataset": ds_label,
                    "metric": "SRCC/PLCC",
                    "final_step": final_step,
                    "zero_shot": f"{zs_s:.4f}/{zs_p:.4f}",
                    **{f"step_{st}": f"{step_s[st]:.4f}/{step_p[st]:.4f}" for st in REPORT_STEPS},
                    "final_tta": f"{fin_s:.4f}/{fin_p:.4f} (@{final_step})",
                    "gain_vs_zs": f"{gain_s:+.4f}/{gain_p:+.4f}",
                })
            else:
                zs_acc = float(eval_hpd_pair_acc(df_pairs_hpd800, hpd_800, pred_zs_np))
                step_acc = {}
                for st in REPORT_STEPS:
                    p_pure = pred_zs_np if st == 0 else pure_by_step[st]
                    p_tta = (1.0 - BETA_UNIV) * p_pure + BETA_UNIV * y_prior_np
                    step_acc[st] = float(eval_hpd_pair_acc(df_pairs_hpd800, hpd_800, p_tta))

                fin_acc = step_acc[final_step]
                gain_acc = fin_acc - zs_acc

                log_fn(
                    f"[Seed {seed} | {ds_label:<21}] ZS={zs_acc:.2f}% | "
                    f"S0={step_acc[0]:.2f}% | S10={step_acc[10]:.2f}% | "
                    f"Final(@{final_step})={fin_acc:.2f}% | Gain={gain_acc:+.2f}% [{time.time()-t_ds:.1f}s]"
                )

                raw_rows.append({
                    "seed": seed,
                    "dataset": ds_label,
                    "metric_mode": metric_mode,
                    "final_step": final_step,
                    "zs_m1": zs_acc, "zs_m2": np.nan,
                    **{f"step_{st}_m1": step_acc[st] for st in REPORT_STEPS},
                    **{f"step_{st}_m2": np.nan for st in REPORT_STEPS},
                    "final_m1": fin_acc, "final_m2": np.nan,
                    "gain_m1": gain_acc, "gain_m2": np.nan,
                })
                pretty_rows.append({
                    "seed": seed,
                    "dataset": ds_label,
                    "metric": "PairAcc(%)",
                    "final_step": final_step,
                    "zero_shot": f"{zs_acc:.2f}%",
                    **{f"step_{st}": f"{step_acc[st]:.2f}%" for st in REPORT_STEPS},
                    "final_tta": f"{fin_acc:.2f}% (@{final_step})",
                    "gain_vs_zs": f"{gain_acc:+.2f}%",
                })

        ds_order_idx = {
            "AGHI-QA (800)": 0,
            "AGIQA-20K (1320)": 1,
            "AGIQA-3K (800)": 2,
            "Q-Eval-Sub (500)": 3,
            "HPDv2 (800) (PairAcc)": 4,
        }
        pretty_rows.sort(key=lambda r: ds_order_idx[r["dataset"]])
        raw_rows.sort(key=lambda r: ds_order_idx[r["dataset"]])

        seed_csv = os.path.join(MULTI_OUT_DIR, f"seed_{seed}_trajectory.csv")
        pd.DataFrame(pretty_rows).to_csv(seed_csv, index=False)
        peak_all_gb = torch.cuda.max_memory_allocated(0) / (1024 ** 3)
        log_fn(f"✓ [Seed {seed} | Phase 2] Completed in {time.time()-t0:.1f}s (Worker Peak VRAM={peak_all_gb:.2f} GB) -> {seed_csv}")
        log_f.close()
        result_queue.put(("ok", seed, raw_rows))

    except Exception as e:
        tb = traceback.format_exc()
        log_fn(f"✗ [Seed {seed} | Phase 2] FAILED: {e}\n{tb}")
        log_f.close()
        result_queue.put(("err", seed, tb))
    finally:
        try:
            del model, meta_net, galleries
        except Exception:
            pass
        gc.collect()
        if torch.cuda.is_initialized():
            torch.cuda.empty_cache()
        gpu_sem.release()


def fmt_mean_std_pair(m1_arr, m2_arr, signed=False):
    mu1, sd1 = float(np.mean(m1_arr)), float(np.std(m1_arr, ddof=0))
    mu2, sd2 = float(np.mean(m2_arr)), float(np.std(m2_arr, ddof=0))
    if signed:
        return f"{mu1:+.4f}±{sd1:.4f} / {mu2:+.4f}±{sd2:.4f}"
    return f"{mu1:.4f}±{sd1:.4f} / {mu2:.4f}±{sd2:.4f}"


def fmt_mean_std_pct(arr, signed=False):
    mu, sd = float(np.mean(arr)), float(np.std(arr, ddof=0))
    if signed:
        return f"{mu:+.2f}±{sd:.2f}%"
    return f"{mu:.2f}±{sd:.2f}%"


def main():
    os.makedirs(MULTI_OUT_DIR, exist_ok=True)
    mp.set_start_method("spawn", force=True)
    t0 = time.time()

    all_ds_names = [
        "AGHI-QA (800)",
        "AGIQA-20K (1320)",
        "AGIQA-3K (800)",
        "Q-Eval-Sub (500)",
        "HPDv2 (800) (PairAcc)",
    ]

    print("=" * 130, flush=True)
    print(f"Two-Phase 5-Seed MARQ-TTA Runner on 32 GB V100 | Seeds: {SEEDS}", flush=True)
    print(f"  Phase 1: Sequential Stage-0 + Stage-1 Checkpoints (16.7 GB peak -> 0 overlap with Stage-2)", flush=True)
    print(f"  Phase 2: 3-Way Parallel Stage-2 TTA Workers (~23.4 GB / 31.75 GB VRAM)", flush=True)
    print("=" * 130, flush=True)

    # Phase 1: Ensure all 5 seeds have trained Stage-0 + Stage-1 checkpoints
    for seed in SEEDS:
        qf_p = os.path.join(MULTI_OUT_DIR, f"qformer_seed_{seed}.pth")
        mn_p = os.path.join(MULTI_OUT_DIR, f"metanet_seed_{seed}.pth")
        if os.path.exists(qf_p) and os.path.exists(mn_p):
            print(f"✓ [Phase 1] Reusing existing Stage-0 & Stage-1 checkpoints for Seed {seed}", flush=True)
            continue
        q1 = mp.Queue()
        p1 = mp.Process(target=run_phase1_train_worker, args=(seed, q1))
        p1.start()
        status, _, tb = q1.get()
        p1.join()
        if status != "ok":
            print(f"\n[Phase 1 ERROR on Seed {seed}]:\n{tb}", flush=True)
            sys.exit(1)

    # Phase 2: Parallel Stage-2 TTA Evaluation (`2` concurrent GPU workers, max ~25.0 GB / 31.75 GB on A20K)
    all_raw = []
    phase2_jobs = []
    for seed in SEEDS:
        seed_csv = os.path.join(MULTI_OUT_DIR, f"seed_{seed}_trajectory.csv")
        if os.path.exists(seed_csv):
            r_done, _ = parse_existing_pretty_csv(seed_csv)
            if len(r_done) == 5:
                print(f"✓ [Phase 2] Reusing completed 5-dataset trajectory for Seed {seed} ({seed_csv})", flush=True)
                all_raw.extend(r_done)
                continue
        phase2_jobs.append((seed, all_ds_names, [], []))

    result_queue = mp.Queue()
    gpu_sem = mp.Semaphore(2)   # 2 parallel Stage-2 workers (2 x 12.5 GB = 25.0 GB / 31.75 GB on A20K)
    io_sem = mp.Semaphore(2)
    procs = []
    for rank, (seed, ds_to_run, pr_raw, pr_pretty) in enumerate(phase2_jobs):
        if rank > 0:
            time.sleep(1.5)
        p = mp.Process(
            target=run_phase2_tta_worker,
            args=(rank, seed, ds_to_run, pr_raw, pr_pretty, gpu_sem, io_sem, result_queue),
        )
        p.start()
        procs.append((seed, p))

    errors = []
    for _ in range(len(phase2_jobs)):
        status, seed, payload = result_queue.get()
        if status == "ok":
            all_raw.extend(payload)
        else:
            errors.append((seed, payload))

    for _, p in procs:
        p.join()

    if errors:
        for seed, tb in errors:
            print(f"\n[ERROR on Seed {seed}]:\n{tb}", flush=True)
        sys.exit(1)

    df_raw = pd.DataFrame(all_raw).sort_values(["dataset", "seed"]).reset_index(drop=True)
    raw_csv = os.path.join(MULTI_OUT_DIR, "all_5seeds_raw_trajectories.csv")
    df_raw.to_csv(raw_csv, index=False)

    dataset_order = [
        "AGHI-QA (800)",
        "AGIQA-20K (1320)",
        "AGIQA-3K (800)",
        "Q-Eval-Sub (500)",
        "HPDv2 (800) (PairAcc)",
    ]

    summary_rows = []
    print("\n" + "=" * 155, flush=True)
    print(f"5-SEED MEAN ± STD TRAJECTORY SUMMARY (Seeds = {SEEDS}, Universal Constant beta = {BETA_UNIV:.2f})", flush=True)
    print("=" * 155, flush=True)

    for ds_label in dataset_order:
        sub = df_raw[df_raw["dataset"] == ds_label].sort_values("seed")
        mode = sub["metric_mode"].iloc[0]
        fstep = int(sub["final_step"].iloc[0])

        if mode == "srcc_plcc":
            row = {
                "dataset": ds_label,
                "metric": "SRCC / PLCC (Mean±Std)",
                "seeds": str(SEEDS),
                "final_step": fstep,
                "zero_shot": fmt_mean_std_pair(sub["zs_m1"], sub["zs_m2"]),
                "step_0": fmt_mean_std_pair(sub["step_0_m1"], sub["step_0_m2"]),
                "step_1": fmt_mean_std_pair(sub["step_1_m1"], sub["step_1_m2"]),
                "step_5": fmt_mean_std_pair(sub["step_5_m1"], sub["step_5_m2"]),
                "step_10": fmt_mean_std_pair(sub["step_10_m1"], sub["step_10_m2"]),
                "step_15": fmt_mean_std_pair(sub["step_15_m1"], sub["step_15_m2"]),
                "step_20": fmt_mean_std_pair(sub["step_20_m1"], sub["step_20_m2"]),
                "step_25": fmt_mean_std_pair(sub["step_25_m1"], sub["step_25_m2"]),
                "final_tta": f"{fmt_mean_std_pair(sub['final_m1'], sub['final_m2'])} (@{fstep})",
                "gain_vs_zs": fmt_mean_std_pair(sub["gain_m1"], sub["gain_m2"], signed=True),
            }
        else:
            row = {
                "dataset": ds_label,
                "metric": "PairAcc % (Mean±Std)",
                "seeds": str(SEEDS),
                "final_step": fstep,
                "zero_shot": fmt_mean_std_pct(sub["zs_m1"]),
                "step_0": fmt_mean_std_pct(sub["step_0_m1"]),
                "step_1": fmt_mean_std_pct(sub["step_1_m1"]),
                "step_5": fmt_mean_std_pct(sub["step_5_m1"]),
                "step_10": fmt_mean_std_pct(sub["step_10_m1"]),
                "step_15": fmt_mean_std_pct(sub["step_15_m1"]),
                "step_20": fmt_mean_std_pct(sub["step_20_m1"]),
                "step_25": fmt_mean_std_pct(sub["step_25_m1"]),
                "final_tta": f"{fmt_mean_std_pct(sub['final_m1'])} (@{fstep})",
                "gain_vs_zs": fmt_mean_std_pct(sub["gain_m1"], signed=True),
            }
        summary_rows.append(row)
        print(
            f"{ds_label:<22} | ZS: {row['zero_shot']:<29} | S0: {row['step_0']:<29} | "
            f"Final: {row['final_tta']:<35} | Gain: {row['gain_vs_zs']}",
            flush=True,
        )

    sum_csv = os.path.join(MULTI_OUT_DIR, "summary_5seeds_mean_std_trajectory_table.csv")
    pd.DataFrame(summary_rows).to_csv(sum_csv, index=False)
    print("=" * 155, flush=True)
    print(f"✓ ALL 5 SEEDS COMPLETED IN PARALLEL in {time.time() - t0:.1f}s!", flush=True)
    print(f"  - Raw 5-seed CSV     : {raw_csv}", flush=True)
    print(f"  - Mean±Std Table CSV : {sum_csv}", flush=True)


if __name__ == "__main__":
    main()
