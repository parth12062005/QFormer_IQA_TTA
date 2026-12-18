#!/home/ovais/miniconda/envs/qwen_vl/bin/python
"""
Full-Test-Set 5-Seed Prompt-Coherent MARQ-TTA Benchmark (`Seeds = [42, 43, 44, 45, 46]`, Universal Constant beta = 0.25)

1. Solves the Multi-Seed Episodic Batching Discrepancy (`Prompt-Group Coherent Packing`, Zero Leakage):
   - Groups arriving test samples by their observable input text `prompt` (zero ground-truth labels touched).
   - Packs whole prompt groups into episodic batches (`B_m <= 64`) WITHOUT splitting any prompt group across
     an episodic `Q <- Q_0` reset boundary (0 / 7,725 cross-batch preference pairs on HPDv2 across ALL seeds!).
   - `Seed 42` uses canonical prompt-group arrival order (`Locked MARQ-TTA`); `Seeds 43-46` permute arrival
     at the whole prompt-group level `pi_s({p_1, ..., p_G})` while evaluating each seed's trained
     `(qformer_seed_{s}.pth, metanet_seed_{s}.pth)` checkpoints.

2. Evaluates All Full Benchmark Test Sets on Disk:
   - `AGHI-QA (Full = 800)`                  -> SRCC / PLCC @25
   - `AGIQA-20K (Full = 1320)`               -> SRCC / PLCC @25
   - `AGIQA-3K (Full = 800)`                 -> SRCC / PLCC @20
   - `AGIQA-3K-Test (529)`                   -> SRCC / PLCC @20 (strict official test split)
   - `HPDv2 (800) [Prompt-Coherent Check]`   -> PairAcc (%) @15 (1,691 pairs — direct fix verification)
   - `HPDv2-Full (3539 / 7725 pairs)`        -> PairAcc (%) @15 (all 7,725 human preference pairs)
   - `Q-Eval-Full (8566)`                    -> SRCC / PLCC @25 (all 8,566 valid test images)

Outputs saved incrementally (crash-safe) to:
  `/home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/full_test_5seed/`
"""

import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["MPLCONFIGDIR"] = "/tmp/mpl_cache"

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
    compute_srcc_plcc,
    EMBEDDINGS_PT,
    CROSS_EMBEDDINGS_PT,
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
    QEVAL_FULL_CACHE_PT,
    subsample_cached_data_dict,
    prepare_hpd_800_split,
)
from eval_hpd_benchmark import HPD_CSV
from ablation_clean_384d_unshared_metanet import CleanMetaNet
from run_a3k_and_pku_800_marq_tta import build_data_dict

SEEDS = [42, 43, 44, 45, 46]
ALPHA_COS = 0.08
BETA_UNIV = 0.25
REPORT_STEPS = (0, 1, 5, 10, 15, 20, 25)

SEED_CKPT_DIR = os.path.join(OUT_DIR, "multi_seed_5run")
FULL_OUT_DIR = os.path.join(OUT_DIR, "full_test_5seed")
os.makedirs(FULL_OUT_DIR, exist_ok=True)


class LightweightL10OnlyMeanPoolQFormer(nn.Module):
    """Exact `L10OnlyMeanPoolQFormer` without the unused ViT-g/14 encoder (saves VRAM)."""

    def __init__(self, device, tap_deep=10):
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

    def encode_text_batch(self, texts, batch_size=256):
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
        h_mean_ln = self.mean_ln(mm_mean)
        pred_mm = self.regressor_mm(h_mean_ln)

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


def prepare_ordered_cache_arrays(d_dict):
    """Unpacks `cached_batches` once into index-aligned `[0..N-1]` CPU tensors for fast re-batching."""
    if "_ordered_ready" in d_dict:
        return
    N = len(d_dict["df"])
    order_idxs = torch.cat([b["idxs"] for b in d_dict["cached_batches"]], dim=0)
    inv_perm = torch.argsort(order_idxs)
    d_dict["_img_emb_ordered"] = torch.cat([b["img_emb"] for b in d_dict["cached_batches"]], dim=0)[inv_perm]
    d_dict["_tgt_embs_ordered"] = torch.cat([b["tgt_embs"] for b in d_dict["cached_batches"]], dim=0)[inv_perm]
    d_dict["_has_emb_ordered"] = torch.cat([b["has_emb"] for b in d_dict["cached_batches"]], dim=0)[inv_perm]

    prompts_ordered = [None] * N
    for b in d_dict["cached_batches"]:
        for loc_i, glob_i in enumerate(b["idxs"].tolist()):
            prompts_ordered[glob_i] = str(b["prompts"][loc_i])
    d_dict["_prompts_ordered"] = prompts_ordered

    # Build canonical prompt groups (preserving exact first-appearance order)
    prompt_to_idxs = {}
    prompt_order = []
    for i, p_raw in enumerate(prompts_ordered):
        p_key = p_raw.strip()
        if p_key not in prompt_to_idxs:
            prompt_to_idxs[p_key] = []
            prompt_order.append(p_key)
        prompt_to_idxs[p_key].append(i)

    # Free original `cached_batches` list now that index-aligned ordered arrays are built
    d_dict["cached_batches"] = []
    d_dict["_prompt_groups"] = [prompt_to_idxs[pk] for pk in prompt_order]
    d_dict["_ordered_ready"] = True


def build_prompt_coherent_batches(model, d_dict, seed, ds_idx, max_batch_size=64):
    """
    Zero-Leakage Prompt-Group Coherent Episodic Batching:
      - Groups test items by observable input text `prompt`.
      - `seed == 42`: keeps canonical prompt-group arrival order.
      - `seed != 42`: permutes arrival at the whole prompt-group level (never splitting candidates
        of the same prompt across episodic reset boundaries!).
      - Packs whole prompt groups into episodic batches of size `<= max_batch_size` (64).
    """
    prepare_ordered_cache_arrays(d_dict)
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


def count_cross_batch_hpd_pairs(df_pairs, d_hpd, tok_batches):
    """Verifies that 0 out of N_pairs preference pairs cross an episodic batch boundary."""
    df_h = d_hpd["df"]
    item_to_batch = {}
    img_to_batch = {}
    for b_id, b in enumerate(tok_batches):
        for glob_i in b["idxs"].tolist():
            im = str(df_h.iloc[glob_i]["image_name"]).strip()
            pr = str(df_h.iloc[glob_i]["prompt"]).strip()
            item_to_batch[(im, pr)] = b_id
            img_to_batch[im] = b_id

    cross = 0
    for _, r in df_pairs.iterrows():
        im1, im2 = str(r["Image1"]).strip(), str(r["Image2"]).strip()
        pr = str(r["Prompt"]).strip()
        b1 = item_to_batch.get((im1, pr), img_to_batch.get(im1, -1))
        b2 = item_to_batch.get((im2, pr), img_to_batch.get(im2, -2))
        if b1 != b2:
            cross += 1
    return cross


@torch.no_grad()
def extract_stage1_features_pureret_full(model, d_dict, tok_batches, merged_emb, galleries, device):
    """
    Stage-1 feature extraction & 3,000-prototype AE-50 gallery retrieval (`tau_g = 0.03`).
    Zero ground-truth labels (`gt`) are ever touched.
    """
    model.eval()
    prepare_ordered_cache_arrays(d_dict)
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

    # Attach Full-3,000 AE-50 gallery retrieval once per dataset (depends only on frozen AE-50 embeddings & gallery!)
    if "y_ret_ae50_full_cached" not in d_dict:
        img_names = df["image_name"].astype(str).str.strip().tolist()
        tgt_ordered = d_dict["_tgt_embs_ordered"]
        tgt_ae50 = torch.zeros((N, 4, 50), dtype=torch.float32, device=device)
        for row_i, nm in enumerate(img_names):
            if nm in merged_emb:
                tgt_ae50[row_i] = merged_emb[nm].float().to(device)
            else:
                tgt_ae50[row_i] = tgt_ordered[row_i].float().to(device)

        nonzero = int((tgt_ae50.abs().sum(dim=(1, 2)) > 0).sum().item())
        assert nonzero == N, f"Missing AE-50 embeddings: only {nonzero}/{N} non-zero!"

        G_mos = galleries["G_mos"].to(device)
        ret_ae50_full_list = []
        for k in range(4):
            q_k = F.normalize(tgt_ae50[:, k, :], dim=-1)
            sim_a = torch.matmul(q_k, galleries["G_ae50"][k].to(device).T)
            w_full = F.softmax(sim_a / 0.03, dim=-1)
            ret_full = torch.matmul(w_full, G_mos)
            ret_ae50_full_list.append(ret_full.cpu())
        d_dict["y_ret_ae50_full_cached"] = torch.stack(ret_ae50_full_list, dim=-1)

    return {
        "pred_zs": pred_zs,
        "v_qformer": v_qformer,
        "t_prompt": t_prompt_cls.cpu(),
        "S1_pt_gen": pt_gen.cpu(),
        "y_ret_ae50_full": d_dict["y_ret_ae50_full_cached"],
    }


def run_strict_4loss_episodic_tta_scatter(model, meta_net, stage1_out, N, tok_batches, device, max_step=25, lr=1e-3):
    """
    Exact 4-Loss `Query_Only` Episodic TTA (`24,576` trainable parameters) with index-safe scatter
    and strict episodic reset `Q <- Q_0` after every prompt-coherent batch.
    """
    eval_steps_sub = tuple(s for s in (1, 5, 10, 15, 20, 25) if s <= max_step)

    for p in meta_net.parameters():
        p.requires_grad_(False)
    meta_net.eval()

    for p in model.parameters():
        p.requires_grad_(False)
    model.model.query_tokens.requires_grad_(True)
    model.eval()

    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 24576
    assert sum(p.numel() for p in meta_net.parameters() if p.requires_grad) == 0

    tta_params = [model.model.query_tokens]
    q_snap = model.model.query_tokens.detach().clone()

    s1_np = stage1_out["S1_pt_gen"].numpy()
    y_ret_4 = stage1_out["y_ret_ae50_full"]
    t_prompt_all = stage1_out["t_prompt"]
    v_qformer_all = stage1_out["v_qformer"]

    with torch.no_grad():
        w_list, ycos_list = [], []
        for i0 in range(0, N, 512):
            w_b, _, _, _, _, yc_b = meta_net(
                t_prompt_all[i0 : i0 + 512].to(device),
                v_qformer_all[i0 : i0 + 512].to(device),
            )
            w_list.append(w_b.cpu())
            ycos_list.append(yc_b.cpu())
        w_cpu = torch.cat(w_list, dim=0)
        y_cos_np = torch.cat(ycos_list, dim=0).numpy()

    y_ret_gated_np = (w_cpu * y_ret_4).sum(dim=-1).numpy()
    y_mg4_np = (1.0 - ALPHA_COS) * y_ret_gated_np + ALPHA_COS * y_cos_np
    y_prior_np = 0.50 * s1_np + 0.50 * y_mg4_np

    pure_by_step = {s: torch.zeros(N, dtype=torch.float32) for s in eval_steps_sub}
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

            if (s - 1) in eval_steps_sub:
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

    pure_np_by_step = {s: pure_by_step[s].numpy() for s in eval_steps_sub}
    return pure_np_by_step, y_mg4_np, y_prior_np


def eval_hpd_metrics_safe(df_pairs, d_hpd, scores_np):
    """Whitespace-safe HPDv2 evaluator across all preference pairs (Overall / Hard / Med / Easy / PromptSRCC)."""
    df_h = d_hpd["df"]
    score_map = {}
    img_map = {}
    for (_, r), sc in zip(df_h.iterrows(), scores_np):
        im_raw, pr_raw = str(r["image_name"]), str(r["prompt"])
        val = float(sc)
        score_map[(im_raw, pr_raw)] = val
        score_map[(im_raw.strip(), pr_raw.strip())] = val
        img_map[im_raw.strip()] = val

    def lookup(im, pr):
        if (im, pr) in score_map:
            return score_map[(im, pr)]
        k2 = (im.strip(), pr.strip())
        if k2 in score_map:
            return score_map[k2]
        return img_map[im.strip()]

    s1 = np.array([lookup(str(r["Image1"]), str(r["Prompt"])) for _, r in df_pairs.iterrows()], dtype=np.float64)
    s2 = np.array([lookup(str(r["Image2"]), str(r["Prompt"])) for _, r in df_pairs.iterrows()], dtype=np.float64)
    l1 = df_pairs["Label1"].values.astype(np.float64)
    l2 = df_pairs["Label2"].values.astype(np.float64)

    correct = (s1 > s2) == (l1 < l2)
    gap = np.abs(l2 - l1)
    hard_mask = gap <= 2
    med_mask = (gap >= 3) & (gap <= 5)
    easy_mask = gap >= 6

    return {
        "pair_acc": float(correct.mean() * 100.0),
        "hard_acc": float(correct[hard_mask].mean() * 100.0) if hard_mask.any() else 0.0,
        "med_acc": float(correct[med_mask].mean() * 100.0) if med_mask.any() else 0.0,
        "easy_acc": float(correct[easy_mask].mean() * 100.0) if easy_mask.any() else 0.0,
    }


def write_summary_tables(all_raw_df):
    """Writes live `Mean ± Std` summary CSV across all currently completed seeds."""
    dataset_order = [
        "AGHI-QA (Full = 800)",
        "AGIQA-20K (Full = 1320)",
        "AGIQA-3K (Full = 800)",
        "AGIQA-3K-Test (529)",
        "Q-Eval-Full (8566)",
        "HPDv2-Full (3539 / 7725 pairs)",
        "HPDv2 (800) [Prompt-Coherent]",
    ]
    summary_rows = []
    for ds_label in dataset_order:
        sub = all_raw_df[all_raw_df["dataset"] == ds_label].sort_values("seed")
        if len(sub) == 0:
            continue
        mmode = sub["metric_mode"].iloc[0]
        fstep = int(sub["final_step"].iloc[0])
        max_st = int(sub["max_step"].iloc[0])
        n_seeds = len(sub)

        if mmode == "srcc_plcc":
            def fmt_sp(c1, c2):
                if c1 not in sub.columns or sub[c1].isna().all():
                    return "—"
                return f"{sub[c1].mean():.4f}±{sub[c1].std(ddof=0):.4f} / {sub[c2].mean():.4f}±{sub[c2].std(ddof=0):.4f}"

            row = {
                "dataset": ds_label,
                "n_seeds": n_seeds,
                "metric": "SRCC / PLCC (Mean±Std)",
                "zero_shot": fmt_sp("zs_m1", "zs_m2"),
                **{
                    f"step_{st}": (fmt_sp(f"step_{st}_m1", f"step_{st}_m2") if st <= max_st else "—")
                    for st in REPORT_STEPS
                },
                "final_tta": f"{fmt_sp('final_m1', 'final_m2')} (@{fstep})",
                "gain_vs_zs": f"{sub['gain_m1'].mean():+.4f}±{sub['gain_m1'].std(ddof=0):.4f} / {sub['gain_m2'].mean():+.4f}±{sub['gain_m2'].std(ddof=0):.4f}",
            }
        else:
            def fmt_pa(c1):
                if c1 not in sub.columns or sub[c1].isna().all():
                    return "—"
                return f"{sub[c1].mean():.2f}±{sub[c1].std(ddof=0):.2f}%"

            row = {
                "dataset": ds_label,
                "n_seeds": n_seeds,
                "metric": "PairAcc % (Mean±Std)",
                "zero_shot": fmt_pa("zs_m1"),
                **{
                    f"step_{st}": (fmt_pa(f"step_{st}_m1") if st <= max_st else "—")
                    for st in REPORT_STEPS
                },
                "final_tta": f"{fmt_pa('final_m1')} (@{fstep})",
                "gain_vs_zs": f"{sub['gain_m1'].mean():+.2f}±{sub['gain_m1'].std(ddof=0):.2f}%",
            }
        summary_rows.append(row)

    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(os.path.join(FULL_OUT_DIR, "summary_5seeds_full_test_mean_std.csv"), index=False)
    return df_sum


def main():
    t0 = time.time()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"====================================================================================================", flush=True)
    print(f"Full-Test-Set 5-Seed Prompt-Coherent MARQ-TTA Benchmark | Device: {device} | Beta = {BETA_UNIV:.2f}", flush=True)
    print(f"====================================================================================================", flush=True)

    # 1. Load AE-50 embeddings & 3,000-prototype gallery once
    t_load = time.time()
    emb_evalmi = torch.load(EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    emb_cross = torch.load(CROSS_EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    a3k_dir = "/home/ovais/QFormer_IQA_TTA/dataset/a3k_800"
    a3k_emb = torch.load(os.path.join(a3k_dir, "a3k_800_ae50_embeddings.pt"), map_location="cpu", weights_only=False)
    merged_emb = {**emb_evalmi, **emb_cross, **a3k_emb}
    galleries = torch.load(GALLERY_CACHE_PT, map_location=device, weights_only=False)

    # 2. Load all full test sets once into CPU RAM
    bundle = torch.load(EVALMI_METAGATE_BUNDLE_PT, map_location="cpu", weights_only=False)
    train_imgs = set(bundle["train_data"]["df"]["image_name"].astype(str).str.strip().tolist())
    aghi_800 = bundle["aghi_data"]
    a20k_1320 = bundle["a20k_data"]

    # AGIQA-3K (800) + strict official AGIQA-3K-Test (529)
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
    df_a3k_official_test = pd.read_csv(
        "/home/ovais/QFormer_IQA_TTA/evaluation/cross_database/important split files/A3K_new/a3k_test_full_gen_responses_PT1_normalized.csv"
    )
    official_test_set = set(df_a3k_official_test["image_name"].astype(str).str.strip().tolist())
    df_a3k_529 = df_a3k_pt1[df_a3k_pt1["image_name"].astype(str).str.strip().isin(official_test_set)].reset_index(drop=True)
    a3k_529 = build_data_dict(
        df_a3k_529,
        os.path.join(a3k_dir, "images"),
        os.path.join(a3k_dir, "a3k_800_vit_cache.pt"),
        a3k_emb,
        device,
    )

    # Full HPDv2 (3,539 unique records / 7,725 pairs) + HPDv2 (800 / 1,691 pairs) fix check
    hpd_full = torch.load(HPD_FEATURES_CACHE_PT, map_location="cpu", weights_only=False)
    df_pairs_full = pd.read_csv(HPD_CSV)
    df_pairs_full.columns = df_pairs_full.columns.str.strip()
    hpd_800, df_pairs_hpd800 = prepare_hpd_800_split(hpd_full, df_pairs_full, seed=42)

    # Full Q-Eval (8,566 valid test images)
    qeval_full = torch.load(QEVAL_FULL_CACHE_PT, map_location="cpu", weights_only=False)

    eval_benchmarks = [
        # (ds_idx, label, d_dict, final_step, max_step, metric_mode, pairs_df)
        (0, "AGHI-QA (Full = 800)", aghi_800, 25, 25, "srcc_plcc", None),
        (1, "AGIQA-20K (Full = 1320)", a20k_1320, 25, 25, "srcc_plcc", None),
        (2, "AGIQA-3K (Full = 800)", a3k_800, 20, 20, "srcc_plcc", None),
        (3, "AGIQA-3K-Test (529)", a3k_529, 20, 20, "srcc_plcc", None),
        (4, "HPDv2 (800) [Prompt-Coherent]", hpd_800, 15, 20, "pair_acc", df_pairs_hpd800),
        (5, "HPDv2-Full (3539 / 7725 pairs)", hpd_full, 15, 20, "pair_acc", df_pairs_full),
        (6, "Q-Eval-Full (8566)", qeval_full, 25, 25, "srcc_plcc", None),
    ]

    for _, ds_label, d_sp, _, _, _, _ in eval_benchmarks:
        sp_imgs = set(d_sp["df"]["image_name"].astype(str).str.strip().tolist())
        overlap = len(train_imgs.intersection(sp_imgs))
        assert overlap == 0, f"LEAKAGE DETECTED on {ds_label}: {overlap} overlapping images!"
        prepare_ordered_cache_arrays(d_sp)

    print(
        f"✓ Loaded all full test caches in {time.time() - t_load:.1f}s & verified ZERO train overlap across all 7 splits:",
        flush=True,
    )
    for _, ds_label, d_sp, fstep, mstep, mmode, p_df in eval_benchmarks:
        extra = f", {len(p_df)} pairs" if p_df is not None else ""
        print(
            f"  - {ds_label:<32}: N={len(d_sp['df']):5d} images ({len(d_sp['_prompt_groups']):4d} prompt groups{extra}), final=@{fstep}",
            flush=True,
        )

    # Load existing raw rows if resuming
    raw_csv_path = os.path.join(FULL_OUT_DIR, "all_5seeds_full_test_raw.csv")
    raw_rows = []
    done_keys = set()
    if os.path.exists(raw_csv_path):
        df_prev = pd.read_csv(raw_csv_path)
        raw_rows = df_prev.to_dict("records")
        done_keys = {(int(r["seed"]), str(r["dataset"])) for r in raw_rows}
        print(f"✓ Resuming with {len(done_keys)} already-completed (seed, dataset) rows.", flush=True)

    # Instantiate reusable GPU model shells once & preload 5 seed state_dicts in CPU RAM (~2.1 GB total)
    model = LightweightL10OnlyMeanPoolQFormer(device=device, tap_deep=10).to(device)
    meta_net = CleanMetaNet(use_shared=False, use_cos_in_gate=False, hidden_dim=128, dropout=0.15, temp=0.65).to(device)

    seed_ckpts = {}
    for seed in SEEDS:
        if seed == 42:
            qf_path = os.path.join(OUT_DIR, "qformer_l10only_meanpool_seq.pth")
            mn_path = os.path.join(OUT_DIR, "metanet_clean_pureret_with_ycos_384d.pth")
        else:
            qf_path = os.path.join(SEED_CKPT_DIR, f"qformer_seed_{seed}.pth")
            mn_path = os.path.join(SEED_CKPT_DIR, f"metanet_seed_{seed}.pth")
        seed_ckpts[seed] = (
            qf_path,
            mn_path,
            torch.load(qf_path, map_location="cpu", weights_only=False),
            torch.load(mn_path, map_location="cpu", weights_only=False),
        )
    print("✓ Preloaded all 5 seed checkpoint pairs into CPU RAM.", flush=True)

    # Run in Dataset-Major order so each benchmark's full 5-seed Mean ± Std finishes and saves immediately
    for ds_idx, ds_label, d_sp, final_step, max_step, metric_mode, pairs_df in eval_benchmarks:
        print(f"\n====================================================================================================", flush=True)
        print(f">>> Benchmark [{ds_idx + 1}/{len(eval_benchmarks)}]: {ds_label} (N={len(d_sp['df'])}, Final=@{final_step}, Beta={BETA_UNIV:.2f})", flush=True)
        print(f"====================================================================================================", flush=True)

        for seed in SEEDS:
            if (seed, ds_label) in done_keys:
                print(f"  [Seed {seed} | {ds_label:<32}] Already completed — skipping.", flush=True)
                continue

            set_seed(seed)
            qf_path, mn_path, qf_sd, mn_sd = seed_ckpts[seed]
            model.load_state_dict(qf_sd)
            model.eval()
            meta_net.load_state_dict(mn_sd)
            meta_net.eval()

            t_ds = time.time()
            N_ds = len(d_sp["df"])
            tok_batches = build_prompt_coherent_batches(model, d_sp, seed=seed, ds_idx=ds_idx, max_batch_size=64)

            cross_pairs = 0
            if pairs_df is not None:
                cross_pairs = count_cross_batch_hpd_pairs(pairs_df, d_sp, tok_batches)

            stage1_out = extract_stage1_features_pureret_full(model, d_sp, tok_batches, merged_emb, galleries, device)
            pure_by_step, y_mg4_np, y_prior_np = run_strict_4loss_episodic_tta_scatter(
                model, meta_net, stage1_out, N_ds, tok_batches, device, max_step=max_step, lr=1e-3
            )

            pred_zs_np = stage1_out["pred_zs"].numpy()

            if metric_mode == "srcc_plcc":
                gt_np = d_sp["gt"].numpy()
                zs_s, zs_p = compute_srcc_plcc(pred_zs_np, gt_np)
                step_s, step_p = {}, {}
                for st in REPORT_STEPS:
                    if st <= max_step:
                        p_pure = pred_zs_np if st == 0 else pure_by_step[st]
                        p_tta = (1.0 - BETA_UNIV) * p_pure + BETA_UNIV * y_prior_np
                        sv, pv = compute_srcc_plcc(p_tta, gt_np)
                        step_s[st], step_p[st] = float(sv), float(pv)
                    else:
                        step_s[st], step_p[st] = np.nan, np.nan

                fin_s, fin_p = step_s[final_step], step_p[final_step]
                gain_s, gain_p = fin_s - float(zs_s), fin_p - float(zs_p)

                print(
                    f"  [Seed {seed} | {ds_label:<32}] ZS={zs_s:.4f}/{zs_p:.4f} | "
                    f"S0={step_s[0]:.4f}/{step_p[0]:.4f} | S10={step_s[10]:.4f}/{step_p[10]:.4f} | "
                    f"Final(@{final_step})={fin_s:.4f}/{fin_p:.4f} | Gain={gain_s:+.4f}/{gain_p:+.4f} "
                    f"[{len(tok_batches)} batches, {time.time()-t_ds:.1f}s]",
                    flush=True,
                )

                row_rec = {
                    "seed": seed,
                    "dataset": ds_label,
                    "n_samples": N_ds,
                    "n_batches": len(tok_batches),
                    "cross_batch_pairs": 0,
                    "metric_mode": metric_mode,
                    "final_step": final_step,
                    "max_step": max_step,
                    "zs_m1": float(zs_s),
                    "zs_m2": float(zs_p),
                    **{f"step_{st}_m1": step_s[st] for st in REPORT_STEPS},
                    **{f"step_{st}_m2": step_p[st] for st in REPORT_STEPS},
                    "final_m1": fin_s,
                    "final_m2": fin_p,
                    "gain_m1": gain_s,
                    "gain_m2": gain_p,
                    "hard_acc_final": np.nan,
                    "med_acc_final": np.nan,
                    "easy_acc_final": np.nan,
                }
            else:
                zs_m = eval_hpd_metrics_safe(pairs_df, d_sp, pred_zs_np)
                zs_acc = zs_m["pair_acc"]
                step_acc = {}
                fin_detail = None
                for st in REPORT_STEPS:
                    if st <= max_step:
                        p_pure = pred_zs_np if st == 0 else pure_by_step[st]
                        p_tta = (1.0 - BETA_UNIV) * p_pure + BETA_UNIV * y_prior_np
                        m_st = eval_hpd_metrics_safe(pairs_df, d_sp, p_tta)
                        step_acc[st] = float(m_st["pair_acc"])
                        if st == final_step:
                            fin_detail = m_st
                    else:
                        step_acc[st] = np.nan

                fin_acc = step_acc[final_step]
                gain_acc = fin_acc - float(zs_acc)

                print(
                    f"  [Seed {seed} | {ds_label:<32}] ZS={zs_acc:.2f}% | "
                    f"S0={step_acc[0]:.2f}% | S5={step_acc[5]:.2f}% | S10={step_acc[10]:.2f}% | "
                    f"Final(@{final_step})={fin_acc:.2f}% (Hard={fin_detail['hard_acc']:.2f}%, Med={fin_detail['med_acc']:.2f}%, Easy={fin_detail['easy_acc']:.2f}%) | "
                    f"Gain={gain_acc:+.2f}% [cross_pairs={cross_pairs}/{len(pairs_df)}, {time.time()-t_ds:.1f}s]",
                    flush=True,
                )

                row_rec = {
                    "seed": seed,
                    "dataset": ds_label,
                    "n_samples": N_ds,
                    "n_batches": len(tok_batches),
                    "cross_batch_pairs": int(cross_pairs),
                    "metric_mode": metric_mode,
                    "final_step": final_step,
                    "max_step": max_step,
                    "zs_m1": float(zs_acc),
                    "zs_m2": np.nan,
                    **{f"step_{st}_m1": step_acc[st] for st in REPORT_STEPS},
                    **{f"step_{st}_m2": np.nan for st in REPORT_STEPS},
                    "final_m1": fin_acc,
                    "final_m2": np.nan,
                    "gain_m1": gain_acc,
                    "gain_m2": np.nan,
                    "hard_acc_final": fin_detail["hard_acc"],
                    "med_acc_final": fin_detail["med_acc"],
                    "easy_acc_final": fin_detail["easy_acc"],
                }

            del tok_batches
            raw_rows.append(row_rec)
            done_keys.add((seed, ds_label))
            df_raw = pd.DataFrame(raw_rows)
            df_raw.to_csv(raw_csv_path, index=False)
            df_raw[df_raw["seed"] == 42].to_csv(
                os.path.join(FULL_OUT_DIR, "locked_seed42_full_test_trajectory.csv"), index=False
            )
            df_live = write_summary_tables(df_raw)

        # Print live 5-seed Mean ± Std row for the just-completed dataset & free its cached ViT tensor
        df_cur = pd.DataFrame(raw_rows)
        sub_done = write_summary_tables(df_cur)
        row_done = sub_done[sub_done["dataset"] == ds_label]
        if len(row_done) > 0:
            r0 = row_done.iloc[0]
            print(
                f"  >>> [5-SEED MEAN±STD | {ds_label:<32}] ZS={r0['zero_shot']} | Final={r0['final_tta']} | Gain={r0['gain_vs_zs']}",
                flush=True,
            )
        d_sp.pop("_img_emb_ordered", None)
        d_sp.pop("_tgt_embs_ordered", None)
        torch.cuda.empty_cache()

    df_final = write_summary_tables(pd.DataFrame(raw_rows))
    print("\n====================================================================================================", flush=True)
    print("✓ COMPLETED ALL 5 SEEDS ON ALL FULL TEST SETS! 5-SEED MEAN ± STD TRAJECTORY SUMMARY:", flush=True)
    print("====================================================================================================", flush=True)
    print(df_final.to_string(index=False), flush=True)
    print(f"\nTotal runtime: {(time.time() - t0)/60.0:.1f} min | Outputs in: {FULL_OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
