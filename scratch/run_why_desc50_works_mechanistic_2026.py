#!/home/ovais/miniconda/envs/qwen_vl/bin/python
"""
Mechanistic & Causal Investigation: Why Layer-10 4-Aspect SAE-50 Alignment (`Desc50`) Works At All (2026)
=========================================================================================================
Answers both the fundamental causal paradox of `Desc50` (how aligning intermediate Layer-10 tokens to 4 VLM
aspect vectors improves a completely frozen Layer-12 scalar MOS regressor with zero scalar loss & beta=0)
AND the decoupled post-hoc hypothesis (how much 4-aspect knowledge already exists inside the 32 queries of a
NON-`Desc50` scalar-trained Q-Former when the 4 aspect queries + linear heads are trained separately post-hoc).

Six Comprehensive Probes (100% GPU-batched, ~4 min total on V100 FP16):
  - Probe 0 (`probe0_posthoc_non_desc50_qformer.csv`):
      Freezes already-trained NON-`Desc50` Q-Formers (`baseline_seed42`, `baseline_seed123`, plus raw BLIP-2)
      and trains ONLY the 4-aspect heads (`AttnPool` 4-query MHA + 4 linears at L4, L8, L10, L12, and `SimpleLinear`
      at L10) separately on ~8,324 `EvalMI-Train` SAE-50 samples. Evaluates emergent aspect decoding accuracy,
      Pure `Desc50`-Only TTA, and Full `Split-Hybrid` MARQ-TTA against Jointly-Trained `Desc50` Q-Formers.
  - Probe 1 (`probe1_oracle_gradient_alignment.csv`):
      First-principles Taylor proof: computes exact cosine similarity in 24,576-D query space between
      `grad_Q L_Desc50` and the true human-MOS oracle gradient `grad_Q 0.5*(y_mm - y_GT)^2` (offline diagnostic)
      across Joint L10, Post-Hoc Non-Desc50 L10/L12, Shuffled-Image, Aspect-Permuted, and Random Gaussian.
  - Probe 2 (`probe2_subspace_decomposition.csv`):
      Orthogonal decomposition of SAE-50 space into the `1D` source MOS-regression axis (`t_parallel`) vs. the
      `49D` MOS-orthogonal distortion-type subspace (`t_perp`) vs. `Full 50D`, plus `Raw-1024D` comparison.
  - Probe 3 (`probe3_causal_target_ladder.csv`):
      7-rung causal target ladder on Pure `Desc50`-Only (`beta=0, w_pri=0, w_cos=0`) at BOTH `BS=64` and `BS=1`:
      Off-Manifold Gaussian -> Source Centroid -> Target Centroid -> Cross-Image Shuffled -> Aspect-Permuted ->
      Paired Uniform (0.25) -> Paired MetaNet-Weighted (`w_ik`).
  - Probe 4 (`probe4_attention_and_geometry.csv`):
      Internal Q-Former mechanics before vs. after Pure `Desc50`: cross-attention mass on `ViT [CLS]` vs.
      spatial patches (`1..256`), spatial attention entropy, and 32-query singular-value effective rank.
  - Probe 5 (`probe5_discrepancy_and_aspects.csv`):
      Where `Desc50` helps most: Step-0 Layer-10 discrepancy tertiles (Low / Mid / High) + Single-Aspect
      (`Tech`, `Aes`, `Nat`, `Def`) Pure `Desc50` breakdown across datasets.
"""

import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["MPLCONFIGDIR"] = "/tmp/mpl_cache"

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

from train_qformer_best_of_all_v2 import (
    compute_srcc_plcc,
    EMBEDDINGS_PT,
    CROSS_EMBEDDINGS_PT,
    OUT_DIR,
)
from train_qformer_mar_unified import (
    SharedAttentionDescriptionHeads,
    EVA_CLIP_DIM,
    QFORMER_DIM,
)
from train_eval_4aspect_metagate import compute_weighted_aux_cosine_loss
from train_eval_metanet_full3k_ae50_softmax import (
    GALLERY_CACHE_PT,
    EVALMI_METAGATE_BUNDLE_PT,
    set_seed,
)
from eval_balanced_800_all_datasets import QEVAL_FULL_CACHE_PT
from run_pipeline_a_sequential_l10only_meanpool import pretokenize_split_batches
from run_full_test_5seed_prompt_coherent_tta import (
    LightweightL10OnlyMeanPoolQFormer,
    prepare_ordered_cache_arrays,
    build_prompt_coherent_batches,
    extract_stage1_features_pureret_full,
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

MECH_OUT_DIR = os.path.join(FUNNEL_OUT_DIR, "why_desc50_works")
os.makedirs(MECH_OUT_DIR, exist_ok=True)
LOG_PATH = os.path.join(MECH_OUT_DIR, "why_desc50_works_2026.log")

P0_CSV = os.path.join(MECH_OUT_DIR, "probe0_posthoc_non_desc50_qformer.csv")
P1_CSV = os.path.join(MECH_OUT_DIR, "probe1_oracle_gradient_alignment.csv")
P1B_CSV = os.path.join(MECH_OUT_DIR, "probe1b_scalefree_plcc_gradient_alignment.csv")
P2_CSV = os.path.join(MECH_OUT_DIR, "probe2_subspace_decomposition.csv")
P3_CSV = os.path.join(MECH_OUT_DIR, "probe3_causal_target_ladder.csv")
P4_CSV = os.path.join(MECH_OUT_DIR, "probe4_attention_and_geometry.csv")
P5_CSV = os.path.join(MECH_OUT_DIR, "probe5_discrepancy_and_aspects.csv")

TRAIN10K_VIT_CACHE_PT = "/home/ovais/QFormer_IQA_TTA/scratch/evalmi_train_10k_seed42_vit_cache.pt"
EVALMI_TRAIN_CSV = "/home/ovais/QFormer_IQA_TTA/Evalmi_new/evalmi_train_full_gen_responses_PT1_clean.csv"
BASELINE_S42_CKPT = "/home/ovais/QFormer_IQA_TTA/checkpoints/baseline_seed42/best_baseline.pth"
BASELINE_S123_CKPT = "/home/ovais/QFormer_IQA_TTA/checkpoints/baseline_seed123/best_baseline.pth"
COT_JOINT_L10_CKPT = "/home/ovais/QFormer_IQA_TTA/checkpoints/linear50_attnpool_layer10_seed42/best_layer10.pth"
RAW1024_L10_CKPT = "/home/ovais/QFormer_IQA_TTA/checkpoints/raw1024_attnpool_layer10_seed42/best_layer10.pth"
RAW1024_EVALMI_EMB_PT = "/home/ovais/xaigd_work/evalmi_10_samples/evalmi_20k_4desc_evaclip_embeddings.pt"


class TeeLogger:
    def __init__(self, fp):
        self.terminal = sys.stdout
        self.log = open(fp, "a", buffering=1)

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


class SimpleRegressor(nn.Module):
    """Exact 2-layer Regressor(768, 256, 1) used in `qformer_baseline.py` and `qformer_4desc_layer10.py`."""

    def __init__(self, in_dim=768, hid_dim=256, out_dim=1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hid_dim), nn.ReLU(), nn.Linear(hid_dim, out_dim))

    def forward(self, x):
        return self.net(x)


class SimpleLinearDescriptionHeads(nn.Module):
    """Mean-pool + 4 Linear heads (NO 4 learnable aspect queries / NO cross-attention)."""

    def __init__(self, in_dim=768, out_dim=50):
        super().__init__()
        self.head_technical = nn.Linear(in_dim, out_dim)
        self.head_aesthetics = nn.Linear(in_dim, out_dim)
        self.head_naturalness = nn.Linear(in_dim, out_dim)
        self.head_defects = nn.Linear(in_dim, out_dim)

    def forward(self, x):
        m = x.mean(dim=1)
        return torch.stack(
            [
                self.head_technical(m),
                self.head_aesthetics(m),
                self.head_naturalness(m),
                self.head_defects(m),
            ],
            dim=1,
        )


class MultiHookPlainQFormer(nn.Module):
    """
    Loads `baseline_seed42/best_baseline.pth` (NON-Desc50 Q-Former), `COT_JOINT_L10_CKPT` (same-arch Joint Desc50),
    or raw pretrained BLIP-2, while registering forward hooks at Layers {4, 8, 10, 12} simultaneously!
    Compatible with `forward_amp_qformer` & `run_fast_stage2_tta` by switching `active_tap_layer` & `desc_heads_l10`.
    """

    def __init__(self, device, out_dim=50):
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

        self.regressor_mm = SimpleRegressor(768, 256, 1).to(device)
        self.regressor_text = SimpleRegressor(256, 128, 1).to(device)
        self.desc_heads_l10 = SharedAttentionDescriptionHeads(QFORMER_DIM, out_dim).to(device)

        self.hook_outputs = {}
        self.active_tap_layer = 10
        self._inter_deep = None

        for L in (4, 8, 10, 12):
            self.model.Qformer.bert.encoder.layer[L - 1].register_forward_hook(self._make_hook(L))

    def _make_hook(self, layer_num):
        def _fn(module, inp, out):
            self.hook_outputs[layer_num] = out[0]
            if layer_num == self.active_tap_layer:
                self._inter_deep = out[0]

        return _fn

    def load_baseline_or_joint_ckpt(self, ckpt_path, has_desc_heads=False):
        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        self.model.Qformer.load_state_dict(ckpt["qformer.Qformer"])
        with torch.no_grad():
            self.model.query_tokens.copy_(ckpt["query_tokens"].to(self.device))
        if "text_proj" in ckpt:
            self.model.text_proj.load_state_dict(ckpt["text_proj"])
        self.regressor_mm.load_state_dict(ckpt["regressor_mm"])
        if "regressor_text" in ckpt:
            self.regressor_text.load_state_dict(ckpt["regressor_text"])
        if has_desc_heads and "desc_heads" in ckpt:
            self.desc_heads_l10.load_state_dict(ckpt["desc_heads"])
        self.eval()


def build_train_8324_cached_inputs(tokenizer, emb_evalmi):
    """
    Aligns `evalmi_train_10k_seed42_vit_cache.pt` with `evalmi_train_full_gen_responses_PT1_clean.csv`
    and `EMBEDDINGS_PT` (`evalmi_20k_4desc_linear50_embeddings.pt`) to obtain ~8,324 clean training pairs
    `(img_emb_fp16, prompt, gt_score, sae50_target [4, 50])` in <3 seconds with zero raw image I/O.
    """
    cache_10k = torch.load(TRAIN10K_VIT_CACHE_PT, map_location="cpu", weights_only=False)
    names_10k = [str(x).strip() for x in cache_10k["image_names"]]
    embs_10k = cache_10k["img_embs_fp16"]

    df_tr = pd.read_csv(EVALMI_TRAIN_CSV)
    df_tr.columns = df_tr.columns.str.strip()
    df_tr["image_name"] = df_tr["image_name"].astype(str).str.strip()
    prompt_map = dict(zip(df_tr["image_name"], df_tr["prompt"].fillna("").astype(str)))
    gt_map = dict(zip(df_tr["image_name"], df_tr["gt_score"].astype(float)))

    valid_idx, prompts, gts, tgts = [], [], [], []
    for i, nm in enumerate(names_10k):
        if nm in emb_evalmi and nm in gt_map:
            t50 = emb_evalmi[nm].float()
            if t50.shape == (4, 50) and torch.isfinite(t50).all():
                valid_idx.append(i)
                prompts.append(prompt_map.get(nm, ""))
                gts.append(gt_map[nm])
                tgts.append(t50)

    idx_t = torch.tensor(valid_idx, dtype=torch.long)
    img_fp16 = embs_10k[idx_t].contiguous()
    tgt_50 = torch.stack(tgts, dim=0).contiguous()
    gt_t = torch.tensor(gts, dtype=torch.float32)

    batches = []
    M = len(valid_idx)
    for s0 in range(0, M, 128):
        s1 = min(s0 + 128, M)
        b_sz = s1 - s0
        tok = tokenizer(
            prompts[s0:s1], return_tensors="pt", padding=True, truncation=True, max_length=128
        )
        q_ones = torch.ones((b_sz, 32), dtype=torch.long)
        batches.append({
            "s0": s0,
            "s1": s1,
            "img_fp16": img_fp16[s0:s1],
            "ids": tok.input_ids,
            "mask": torch.cat([q_ones, tok.attention_mask], dim=1),
        })

    print(f"  [EvalMI-Train SAE-50 Split] Matched N = {M:,} cached training images with [4, 50] SAE-50 targets.", flush=True)
    return {
        "N": M,
        "names": [names_10k[i] for i in valid_idx],
        "gt": gt_t,
        "tgt_50": tgt_50,
        "batches": batches,
    }


@torch.no_grad()
def extract_frozen_multilayer_tokens(plain_qf, tr_data, layers=(4, 8, 10, 12)):
    """Extracts `[N, 32, 768]` tokens at `layers` + `[N, 768]` final mean-pooled visual features in one pass (~4s)."""
    device = plain_qf.device
    plain_qf.eval()
    N = tr_data["N"]
    tok_store = {L: torch.empty((N, 32, 768), dtype=torch.float16) for L in layers}
    mm_mean_12 = torch.empty((N, 768), dtype=torch.float32)
    q0 = plain_qf.model.query_tokens.detach()

    for b in tr_data["batches"]:
        s0, s1 = b["s0"], b["s1"]
        img_b = b["img_fp16"].to(device, non_blocking=True)
        ids_b = b["ids"].to(device, non_blocking=True)
        msk_b = b["mask"].to(device, non_blocking=True)
        img_atts = torch.ones(img_b.size()[:-1], dtype=torch.long, device=device)
        B = img_b.size(0)

        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=True):
            mm_out = plain_qf.model.Qformer.bert(
                ids_b,
                query_embeds=q0.expand(B, -1, -1),
                attention_mask=msk_b,
                encoder_hidden_states=img_b,
                encoder_attention_mask=img_atts,
                return_dict=True,
            )
        for L in layers:
            tok_store[L][s0:s1] = plain_qf.hook_outputs[L][:, :32, :].half().cpu()
        mm_mean_12[s0:s1] = mm_out.last_hidden_state[:, :32, :].float().mean(dim=1).cpu()

    return tok_store, mm_mean_12


def train_posthoc_desc_head(tokens_fp16, targets_50, device, head_type="attnpool", epochs=25, lr=8e-4, seed=42):
    """
    Trains ONLY the 4-aspect head (`SharedAttentionDescriptionHeads` or `SimpleLinearDescriptionHeads`)
    post-hoc on frozen `[N, 32, 768]` Q-Former tokens using exact cosine distance loss (~2.5s for 25 epochs).
    """
    set_seed(seed)
    head = (
        SharedAttentionDescriptionHeads(QFORMER_DIM, EVA_CLIP_DIM).to(device)
        if head_type == "attnpool"
        else SimpleLinearDescriptionHeads(QFORMER_DIM, EVA_CLIP_DIM).to(device)
    )
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    N = tokens_fp16.size(0)
    x_gpu = tokens_fp16.to(device)
    t_gpu = F.normalize(targets_50.to(device), dim=-1)
    gen = torch.Generator(device=device).manual_seed(seed)

    head.train()
    for _ in range(epochs):
        perm = torch.randperm(N, generator=gen, device=device)
        for i0 in range(0, N, 256):
            idx = perm[i0 : i0 + 256]
            opt.zero_grad(set_to_none=True)
            pred = F.normalize(head(x_gpu[idx].float()), dim=-1)
            loss = (1.0 - (pred * t_gpu[idx]).sum(dim=-1)).mean()
            loss.backward()
            opt.step()
        sch.step()

    head.eval()
    for p in head.parameters():
        p.requires_grad_(False)
    return head


def fit_sae50_linear_mos_axes(tgt_50_train, gt_train):
    """
    Fits ridge-regularized linear MOS predictors `y_hat = z_k @ w_k + b_k` on `EvalMI-Train` L2-normalized
    `SAE-50` embeddings for each of the 4 aspects `k in {0,1,2,3}` (zero test labels touched!).
    Returns unit MOS directions `u_hat [4, 50]`, weights `w_mos [4, 50]`, biases `b_mos [4]`, and train SRCCs.
    """
    y = gt_train.numpy().astype(np.float64)
    u_hats, w_list, b_list, tr_srccs = [], [], [], []
    for k in range(4):
        Z = F.normalize(tgt_50_train[:, k, :].float(), dim=-1).numpy().astype(np.float64)
        Z_aug = np.concatenate([Z, np.ones((len(Z), 1), dtype=np.float64)], axis=1)
        reg = 1e-2 * np.eye(51, dtype=np.float64)
        reg[-1, -1] = 0.0
        wb = np.linalg.solve(Z_aug.T @ Z_aug + reg, Z_aug.T @ y)
        wk, bk = wb[:50], float(wb[50])
        sr_k, _ = compute_srcc_plcc(Z @ wk + bk, y)
        uk = wk / (np.linalg.norm(wk) + 1e-12)
        u_hats.append(uk.astype(np.float32))
        w_list.append(wk.astype(np.float32))
        b_list.append(bk)
        tr_srccs.append(float(sr_k))
    return (
        torch.tensor(np.stack(u_hats, axis=0), dtype=torch.float32),
        torch.tensor(np.stack(w_list, axis=0), dtype=torch.float32),
        torch.tensor(b_list, dtype=torch.float32),
        tr_srccs,
    )


@torch.no_grad()
def eval_aspect_decoding_quality(model, gpu_batches, N, gt_np, w_mos_cpu, b_mos_cpu):
    """
    Evaluates zero-shot predicted aspect embeddings `pred_embs_l10` against ground-truth VLM `SAE-50` targets:
      - Per-aspect & mean cosine similarity `cos(z_hat_k, t_k)`
      - Decoded Aspect-MOS SRCC when projecting `z_hat_k` onto the frozen source `50 -> 1` MOS axes `(w_mos, b_mos)`.
    """
    device = model.device
    w_mos = w_mos_cpu.to(device)
    b_mos = b_mos_cpu.to(device)

    cos_mat = torch.zeros((N, 4), dtype=torch.float32)
    has_vec = torch.zeros(N, dtype=torch.bool)
    dec_mos = torch.zeros(N, dtype=torch.float32)
    zs_mm = torch.zeros(N, dtype=torch.float32)

    q0 = model.model.query_tokens.detach()
    for gb in gpu_batches:
        id_c = gb["idxs"]
        img_b = gb["img_emb_gpu"]
        B = img_b.size(0)
        img_atts = torch.ones(img_b.size()[:-1], dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=True):
            mm_out = model.model.Qformer.bert(
                gb["input_ids_gpu"],
                query_embeds=q0.expand(B, -1, -1),
                attention_mask=gb["mm_mask_gpu"],
                encoder_hidden_states=img_b,
                encoder_attention_mask=img_atts,
                return_dict=True,
            )
        mm_q = mm_out.last_hidden_state[:, :32, :].float()
        mm_mean = mm_q.mean(dim=1)
        if hasattr(model, "mean_ln"):
            p_mm = model.regressor_mm(model.mean_ln(mm_mean)).view(-1)
        else:
            p_mm = model.regressor_mm(mm_mean).view(-1)
        zs_mm[id_c] = p_mm.cpu()

        inter = model._inter_deep[:, :32, :].float()
        p_emb = F.normalize(model.desc_heads_l10(inter), dim=-1)
        t_emb = F.normalize(gb["tgt_embs_gpu"].float(), dim=-1)
        cos_mat[id_c] = (p_emb * t_emb).sum(dim=-1).cpu()
        has_vec[id_c] = gb["has_emb_gpu"].bool().cpu()

        # Project predicted 4x50 embeddings onto frozen EvalMI-Train 50->1 MOS linear readouts
        mos_4 = (p_emb * w_mos.unsqueeze(0)).sum(dim=-1) + b_mos.unsqueeze(0)
        dec_mos[id_c] = mos_4.mean(dim=-1).cpu()

    vm = has_vec.numpy()
    c_np = cos_mat.numpy()[vm]
    zs_sr, zs_pl = compute_srcc_plcc(zs_mm.numpy(), gt_np)
    dec_sr, _ = compute_srcc_plcc(dec_mos.numpy(), gt_np)
    return {
        "zs_mm_srcc": float(zs_sr),
        "zs_mm_plcc": float(zs_pl),
        "decoded_aspect_mos_srcc": float(dec_sr),
        "cos_tech": float(np.mean(c_np[:, 0])),
        "cos_aes": float(np.mean(c_np[:, 1])),
        "cos_nat": float(np.mean(c_np[:, 2])),
        "cos_def": float(np.mean(c_np[:, 3])),
        "cos_mean4": float(np.mean(c_np)),
        "zs_preds": zs_mm.numpy(),
        "per_sample_cos": cos_mat.numpy(),
    }


def compute_oracle_gradient_alignment(model, gpu_batches, gt_cpu, w_cpu, src_calib_ab, mode="paired", rng_seed=42):
    """
    Offline first-principles diagnostic (NEVER updates weights with GT):
    Computes exact cosine similarity in `24,576`-D query space (`[32, 768]`) between:
      - `g_GT`   = d/dQ [ 0.5 * (a * pred_mm + b - y_GT)^2 ]  (true human-MOS descent direction)
      - `g_cand` = d/dQ [ L_Desc50(pred_embs_l10, target_mode) ]
    Evaluates BOTH batch-level shared-query gradients (`BS=64`) AND per-image gradients (`BS=1`, `q_indep [B,32,768]`).
    `src_calib_ab` is fitted strictly on `EvalMI-Train` (`a * pred_mm_tr + b ~= gt_tr`) so residual sign matches MOS scale.
    """
    device = model.device
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    q0 = model.model.query_tokens.detach()
    a_cal, b_cal = src_calib_ab
    rng = np.random.RandomState(rng_seed)

    batch_cos_list = []
    img_cos_list = []

    for gb in gpu_batches:
        id_c = gb["idxs"]
        img_b = gb["img_emb_gpu"].float()
        ids_b = gb["input_ids_gpu"]
        msk_b = gb["mm_mask_gpu"]
        tgt_b = gb["tgt_embs_gpu"].float()
        has_b = gb["has_emb_gpu"].float()
        w_b = w_cpu[id_c].to(device)
        gt_b = gt_cpu[id_c].to(device)
        B = img_b.size(0)
        if B < 2:
            continue

        if mode == "shuffled_img":
            perm = torch.from_numpy(rng.permutation(B)).to(device)
            tgt_use = tgt_b[perm]
            w_use = w_b[perm]
        elif mode == "permuted_aspects":
            # Right image, wrong aspect slots: [Aes, Nat, Def, Tech]
            tgt_use = tgt_b[:, [1, 2, 3, 0], :]
            w_use = w_b[:, [1, 2, 3, 0]]
        elif mode == "random_gaussian":
            gen = torch.Generator(device=device).manual_seed(rng_seed + int(id_c[0].item()))
            tgt_use = F.normalize(
                torch.randn(tgt_b.shape, dtype=tgt_b.dtype, device=tgt_b.device, generator=gen), dim=-1
            )
            w_use = w_b
        else:
            tgt_use = tgt_b
            w_use = w_b

        img_atts = torch.ones(img_b.size()[:-1], dtype=torch.long, device=device)

        # 1. Per-image independent query tensor `q_ind` `[B, 32, 768]` -> gives BOTH per-image & batch-summed gradients!
        q_gt = q0.expand(B, -1, -1).clone().detach().requires_grad_(True)
        mm_out_gt = model.model.Qformer.bert(
            ids_b, query_embeds=q_gt, attention_mask=msk_b,
            encoder_hidden_states=img_b, encoder_attention_mask=img_atts, return_dict=True,
        )
        mm_mean_gt = mm_out_gt.last_hidden_state[:, :32, :].float().mean(dim=1)
        p_mm = (model.regressor_mm(model.mean_ln(mm_mean_gt)) if hasattr(model, "mean_ln") else model.regressor_mm(mm_mean_gt)).view(-1)
        p_cal = a_cal * p_mm + b_cal
        loss_gt_sum = 0.5 * ((p_cal - gt_b) ** 2).sum()
        loss_gt_sum.backward()
        g_gt_per_img = q_gt.grad.detach().reshape(B, -1)  # [B, 24576]

        q_dc = q0.expand(B, -1, -1).clone().detach().requires_grad_(True)
        _ = model.model.Qformer.bert(
            ids_b, query_embeds=q_dc, attention_mask=msk_b,
            encoder_hidden_states=img_b, encoder_attention_mask=img_atts, return_dict=True,
        )
        p_l10 = F.normalize(model.desc_heads_l10(model._inter_deep[:, :32, :].float()), dim=-1)
        t_n = F.normalize(tgt_use, dim=-1)
        cd = 1.0 - (p_l10 * t_n).sum(dim=-1)
        loss_dc_sum = ((w_use * cd).sum(dim=-1) * has_b).sum()
        loss_dc_sum.backward()
        g_dc_per_img = q_dc.grad.detach().reshape(B, -1)  # [B, 24576]

        # Per-image cosine similarity in 24,576-D space
        valid_i = (g_gt_per_img.norm(dim=-1) > 1e-9) & (g_dc_per_img.norm(dim=-1) > 1e-9) & (has_b > 0.5)
        if valid_i.any():
            c_img = (
                F.normalize(g_gt_per_img[valid_i], dim=-1) * F.normalize(g_dc_per_img[valid_i], dim=-1)
            ).sum(dim=-1)
            img_cos_list.extend(c_img.cpu().tolist())

        # Batch-mean gradient cosine similarity in 24,576-D space
        g_gt_batch = g_gt_per_img.mean(dim=0)
        g_dc_batch = g_dc_per_img.mean(dim=0)
        if g_gt_batch.norm() > 1e-9 and g_dc_batch.norm() > 1e-9:
            c_bat = float((F.normalize(g_gt_batch, dim=0) * F.normalize(g_dc_batch, dim=0)).sum().item())
            batch_cos_list.append(c_bat)

    b_arr = np.array(batch_cos_list, dtype=np.float64)
    i_arr = np.array(img_cos_list, dtype=np.float64)
    return {
        "batch_grad_cos_mean": float(np.mean(b_arr)),
        "batch_grad_cos_se": float(np.std(b_arr) / max(1.0, np.sqrt(len(b_arr)))),
        "batch_pos_frac_pct": float(100.0 * np.mean(b_arr > 0.0)),
        "per_img_grad_cos_mean": float(np.mean(i_arr)),
        "per_img_pos_frac_pct": float(100.0 * np.mean(i_arr > 0.0)),
    }


def compute_scalefree_plcc_gradient_alignment(model, gpu_batches, gt_cpu, w_cpu, mode="paired", rng_seed=42):
    """
    Scale- & shift-invariant oracle gradient diagnostic:
    Computes exact cosine similarity in `24,576`-D query space between `grad_Q L_Desc50` and
    `grad_Q [ 1 - PLCC(pred_mm_B, y_GT_B) ]` (immune to cross-dataset MOS mean/variance shifts!).
    """
    device = model.device
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    q0 = model.model.query_tokens.detach()
    rng = np.random.RandomState(rng_seed)

    batch_cos_list = []
    img_cos_list = []

    for gb in gpu_batches:
        id_c = gb["idxs"]
        img_b = gb["img_emb_gpu"].float()
        ids_b = gb["input_ids_gpu"]
        msk_b = gb["mm_mask_gpu"]
        tgt_b = gb["tgt_embs_gpu"].float()
        has_b = gb["has_emb_gpu"].float()
        w_b = w_cpu[id_c].to(device)
        gt_b = gt_cpu[id_c].to(device)
        B = img_b.size(0)
        if B < 4:
            continue

        if mode == "shuffled_img":
            perm = torch.from_numpy(rng.permutation(B)).to(device)
            tgt_use, w_use = tgt_b[perm], w_b[perm]
        elif mode == "permuted_aspects":
            tgt_use, w_use = tgt_b[:, [1, 2, 3, 0], :], w_b[:, [1, 2, 3, 0]]
        elif mode == "random_gaussian":
            gen = torch.Generator(device=device).manual_seed(rng_seed + int(id_c[0].item()))
            tgt_use = F.normalize(torch.randn(tgt_b.shape, dtype=tgt_b.dtype, device=tgt_b.device, generator=gen), dim=-1)
            w_use = w_b
        else:
            tgt_use, w_use = tgt_b, w_b

        img_atts = torch.ones(img_b.size()[:-1], dtype=torch.long, device=device)

        q_gt = q0.expand(B, -1, -1).clone().detach().requires_grad_(True)
        mm_out_gt = model.model.Qformer.bert(
            ids_b, query_embeds=q_gt, attention_mask=msk_b,
            encoder_hidden_states=img_b, encoder_attention_mask=img_atts, return_dict=True,
        )
        mm_mean_gt = mm_out_gt.last_hidden_state[:, :32, :].float().mean(dim=1)
        p_mm = (model.regressor_mm(model.mean_ln(mm_mean_gt)) if hasattr(model, "mean_ln") else model.regressor_mm(mm_mean_gt)).view(-1)
        pc = p_mm - p_mm.mean()
        yc = gt_b - gt_b.mean()
        plcc_b = (pc * yc).sum() / (pc.norm() * yc.norm() + 1e-8)
        loss_plcc = 1.0 - plcc_b
        loss_plcc.backward()
        g_gt_per_img = q_gt.grad.detach().reshape(B, -1)

        q_dc = q0.expand(B, -1, -1).clone().detach().requires_grad_(True)
        _ = model.model.Qformer.bert(
            ids_b, query_embeds=q_dc, attention_mask=msk_b,
            encoder_hidden_states=img_b, encoder_attention_mask=img_atts, return_dict=True,
        )
        p_l10 = F.normalize(model.desc_heads_l10(model._inter_deep[:, :32, :].float()), dim=-1)
        t_n = F.normalize(tgt_use, dim=-1)
        cd = 1.0 - (p_l10 * t_n).sum(dim=-1)
        loss_dc_sum = ((w_use * cd).sum(dim=-1) * has_b).sum()
        loss_dc_sum.backward()
        g_dc_per_img = q_dc.grad.detach().reshape(B, -1)

        valid_i = (g_gt_per_img.norm(dim=-1) > 1e-9) & (g_dc_per_img.norm(dim=-1) > 1e-9) & (has_b > 0.5)
        if valid_i.any():
            c_img = (F.normalize(g_gt_per_img[valid_i], dim=-1) * F.normalize(g_dc_per_img[valid_i], dim=-1)).sum(dim=-1)
            img_cos_list.extend(c_img.cpu().tolist())

        g_gt_batch = g_gt_per_img.sum(dim=0)
        g_dc_batch = g_dc_per_img.mean(dim=0)
        if g_gt_batch.norm() > 1e-9 and g_dc_batch.norm() > 1e-9:
            c_bat = float((F.normalize(g_gt_batch, dim=0) * F.normalize(g_dc_batch, dim=0)).sum().item())
            batch_cos_list.append(c_bat)

    b_arr = np.array(batch_cos_list, dtype=np.float64)
    i_arr = np.array(img_cos_list, dtype=np.float64)
    return {
        "plcc_batch_grad_cos_mean": float(np.mean(b_arr)),
        "plcc_batch_grad_cos_se": float(np.std(b_arr) / max(1.0, np.sqrt(len(b_arr)))),
        "plcc_batch_pos_frac_pct": float(100.0 * np.mean(b_arr > 0.0)),
        "plcc_per_img_grad_cos_mean": float(np.mean(i_arr)),
        "plcc_per_img_pos_frac_pct": float(100.0 * np.mean(i_arr > 0.0)),
    }


def run_pure_desc50_bs1_vectorized(model, gpu_batches, N, w_cpu, override_tgt_gpu=None, max_step=10, lr=1e-3, eval_steps=(5, 10)):
    """Exact B=1 per-image episodic Pure `Desc50`-Only (`w_pri=0, w_cos=0, beta=0`) via independent `[B,32,768]` queries."""
    device = model.device
    eval_steps = tuple(s for s in eval_steps if s <= max_step)
    out_preds = {s: np.zeros(N, dtype=np.float32) for s in eval_steps}
    q0 = model.model.query_tokens.detach()
    inv_scale = 1.0 / LOSS_SCALE_FP16

    for gb in gpu_batches:
        id_c = gb["idxs"]
        id_g = id_c.to(device)
        img_b = gb["img_emb_gpu"]
        ids_b = gb["input_ids_gpu"]
        msk_b = gb["mm_mask_gpu"]
        tgt_b = override_tgt_gpu[id_g] if override_tgt_gpu is not None else gb["tgt_embs_gpu"]
        has_b = gb["has_emb_gpu"].float()
        w_b = w_cpu[id_c].to(device)
        B = img_b.size(0)
        img_atts = torch.ones(img_b.size()[:-1], dtype=torch.long, device=device)

        qi = q0.expand(B, -1, -1).clone().detach().requires_grad_(True)
        opt = torch.optim.AdamW([qi], lr=lr)

        for st in range(1, max_step + 1):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=True):
                _ = model.model.Qformer.bert(
                    ids_b, query_embeds=qi, attention_mask=msk_b,
                    encoder_hidden_states=img_b, encoder_attention_mask=img_atts, return_dict=True,
                )
            p_l10 = F.normalize(model.desc_heads_l10(model._inter_deep[:, :32, :].float()), dim=-1)
            t_n = F.normalize(tgt_b.float(), dim=-1)
            cd = 1.0 - (p_l10 * t_n).sum(dim=-1)
            loss_sum = ((w_b * cd).sum(dim=-1) * has_b).sum()
            (loss_sum * LOSS_SCALE_FP16).backward()
            qi.grad.mul_(inv_scale)
            opt.step()

            if st in eval_steps:
                with torch.no_grad():
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=True):
                        mm_ev = model.model.Qformer.bert(
                            ids_b, query_embeds=qi, attention_mask=msk_b,
                            encoder_hidden_states=img_b, encoder_attention_mask=img_atts, return_dict=True,
                        )
                    mm_m = mm_ev.last_hidden_state[:, :32, :].float().mean(dim=1)
                    pm = (model.regressor_mm(model.mean_ln(mm_m)) if hasattr(model, "mean_ln") else model.regressor_mm(mm_m)).view(-1)
                    out_preds[st][id_c.numpy()] = pm.cpu().numpy()
    return out_preds


def run_subspace_1d_proj_tta(model, gpu_batches, N, w_cpu, u_hat_gpu, max_step=25, lr=1e-3):
    """
    Tests aligning ONLY the continuous 1D MOS-projection coordinates `(z_hat_k . u_k)` to `(t_k . u_k)`
    (pure scalar severity inside SAE-50, completely ignoring all 49 orthogonal distortion-type dimensions).
    """
    device = model.device
    q_param = model.model.query_tokens
    q_snap = q_param.detach().clone()
    for p in model.parameters():
        p.requires_grad_(False)
    q_param.requires_grad_(True)

    preds_end = np.zeros(N, dtype=np.float32)
    inv_scale = 1.0 / LOSS_SCALE_FP16

    for gb in gpu_batches:
        id_c = gb["idxs"]
        img_b = gb["img_emb_gpu"]
        ids_b = gb["input_ids_gpu"]
        msk_b = gb["mm_mask_gpu"]
        tgt_b = F.normalize(gb["tgt_embs_gpu"].float(), dim=-1)
        has_b = gb["has_emb_gpu"].float()
        w_b = w_cpu[id_c].to(device)
        B = img_b.size(0)
        img_atts = torch.ones(img_b.size()[:-1], dtype=torch.long, device=device)

        # 1D projection coordinates `[B, 4]`
        tgt_1d = (tgt_b * u_hat_gpu.unsqueeze(0)).sum(dim=-1).detach()
        opt = torch.optim.AdamW([q_param], lr=lr)

        for _ in range(max_step):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=True):
                _ = model.model.Qformer.bert(
                    ids_b, query_embeds=q_param.expand(B, -1, -1), attention_mask=msk_b,
                    encoder_hidden_states=img_b, encoder_attention_mask=img_atts, return_dict=True,
                )
            p_l10 = F.normalize(model.desc_heads_l10(model._inter_deep[:, :32, :].float()), dim=-1)
            pred_1d = (p_l10 * u_hat_gpu.unsqueeze(0)).sum(dim=-1)
            l_1d = (((pred_1d - tgt_1d) ** 2 * w_b).sum(dim=-1) * has_b).mean()
            (l_1d * LOSS_SCALE_FP16).backward()
            q_param.grad.mul_(inv_scale)
            opt.step()

        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=True):
                mm_ev = model.model.Qformer.bert(
                    ids_b, query_embeds=q_param.expand(B, -1, -1), attention_mask=msk_b,
                    encoder_hidden_states=img_b, encoder_attention_mask=img_atts, return_dict=True,
                )
            mm_m = mm_ev.last_hidden_state[:, :32, :].float().mean(dim=1)
            preds_end[id_c.numpy()] = model.regressor_mm(model.mean_ln(mm_m)).view(-1).cpu().numpy()
            q_param.copy_(q_snap)

    return preds_end


def measure_internal_attention_and_rank(model, gpu_batches, w_cpu, src_h12_mean_gpu, max_step=20, lr=1e-3):
    """
    Probe 4: Measures exact physical changes inside Q-Former before (Step 0) vs. after (Step T) Pure `Desc50` TTA:
      1. Cross-attention mass on `ViT [CLS]` (`patch 0`) vs. `Spatial Patches` (`1..256`) across cross-attn layers.
      2. Spatial patch attention entropy `H(p_{1..256})` (in nats, max = ln(256) = 5.545) & Top-16 patch mass.
      3. 32-Query Effective Rank `exp(H(singular_values))` at Layer 10 and Layer 12.
      4. Cosine alignment of Layer-12 mean visual representation to the `EvalMI-Train` source centroid.
    """
    device = model.device
    q_param = model.model.query_tokens
    q_snap = q_param.detach().clone()
    for p in model.parameters():
        p.requires_grad_(False)
    q_param.requires_grad_(True)
    inv_scale = 1.0 / LOSS_SCALE_FP16

    stats = {k: [] for k in (
        "cls_mass_s0", "cls_mass_sT",
        "cls_deep_s0", "cls_deep_sT",
        "spatial_ent_s0", "spatial_ent_sT",
        "top16_patch_s0", "top16_patch_sT",
        "eff_rank_l10_s0", "eff_rank_l10_sT",
        "eff_rank_l12_s0", "eff_rank_l12_sT",
        "src_cos_h12_s0", "src_cos_h12_sT",
    )}

    def _extract_step_geom(img_b, ids_b, msk_b):
        B = img_b.size(0)
        img_atts = torch.ones(img_b.size()[:-1], dtype=torch.long, device=device)
        mm_out = model.model.Qformer.bert(
            ids_b,
            query_embeds=q_param.expand(B, -1, -1),
            attention_mask=msk_b,
            encoder_hidden_states=img_b.float(),
            encoder_attention_mask=img_atts,
            output_attentions=True,
            return_dict=True,
        )
        h10 = model._inter_deep[:, :32, :].float()
        h12 = mm_out.last_hidden_state[:, :32, :].float()

        # Effective rank of centered `[32, 768]` query tokens per sample
        def _eff_rank(H):
            Hc = H - H.mean(dim=1, keepdim=True)
            sv = torch.linalg.svdvals(Hc)  # [B, 32]
            p_sv = sv / (sv.sum(dim=-1, keepdim=True) + 1e-12)
            ent = -(p_sv * torch.log(p_sv + 1e-12)).sum(dim=-1)
            return torch.exp(ent)

        er10 = _eff_rank(h10)
        er12 = _eff_rank(h12)
        h12_m = F.normalize(h12.mean(dim=1), dim=-1)
        src_cos = (h12_m * src_h12_mean_gpu).sum(dim=-1)

        # Cross-attentions: filter ONLY true 4D `[B, 12, L_seq, 257]` cross-attn tensors (LAVIS odd layers store KV tuples!)
        c_attns = [
            ca for ca in getattr(mm_out, "cross_attentions", ())
            if isinstance(ca, torch.Tensor) and ca.ndim == 4 and ca.size(-1) == 257
        ]
        if len(c_attns) > 0:
            ca_stack = torch.stack([ca[:, :, :32, :].float() for ca in c_attns], dim=0)  # [L_ca, B, H, 32, 257]
            cls_all = ca_stack[..., 0].mean(dim=(0, 2, 3))          # [B] mean across all cross-attn layers
            cls_deep = ca_stack[-2:, ..., 0].mean(dim=(0, 2, 3))    # [B] deep cross-attn layers (L8, L10)

            sp_p = ca_stack[-2:, ..., 1:].mean(dim=(0, 2, 3))       # [B, 256] spatial distribution
            sp_norm = sp_p / (sp_p.sum(dim=-1, keepdim=True) + 1e-12)
            sp_ent = -(sp_norm * torch.log(sp_norm + 1e-12)).sum(dim=-1)
            top16 = torch.topk(sp_norm, k=16, dim=-1).values.sum(dim=-1)
        else:
            cls_all = torch.zeros(B, device=device)
            cls_deep = torch.zeros(B, device=device)
            sp_ent = torch.zeros(B, device=device)
            top16 = torch.zeros(B, device=device)

        return cls_all, cls_deep, sp_ent, top16, er10, er12, src_cos

    for gb in gpu_batches:
        id_c = gb["idxs"]
        img_b = gb["img_emb_gpu"]
        ids_b = gb["input_ids_gpu"]
        msk_b = gb["mm_mask_gpu"]
        tgt_b = gb["tgt_embs_gpu"]
        has_b = gb["has_emb_gpu"]
        w_b = w_cpu[id_c].to(device)
        B = img_b.size(0)
        img_atts = torch.ones(img_b.size()[:-1], dtype=torch.long, device=device)

        with torch.no_grad():
            ca0, cd0, se0, t16_0, r10_0, r12_0, sc0 = _extract_step_geom(img_b, ids_b, msk_b)

        opt = torch.optim.AdamW([q_param], lr=lr)
        for _ in range(max_step):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=True):
                _ = model.model.Qformer.bert(
                    ids_b, query_embeds=q_param.expand(B, -1, -1), attention_mask=msk_b,
                    encoder_hidden_states=img_b, encoder_attention_mask=img_atts, return_dict=True,
                )
            p_l10 = model.desc_heads_l10(model._inter_deep[:, :32, :].float())
            loss = compute_weighted_aux_cosine_loss(p_l10, tgt_b, has_b, w_b)
            (loss * LOSS_SCALE_FP16).backward()
            q_param.grad.mul_(inv_scale)
            opt.step()

        with torch.no_grad():
            caT, cdT, seT, t16_T, r10_T, r12_T, scT = _extract_step_geom(img_b, ids_b, msk_b)
            q_param.copy_(q_snap)

        for key, ten in (
            ("cls_mass_s0", ca0), ("cls_mass_sT", caT),
            ("cls_deep_s0", cd0), ("cls_deep_sT", cdT),
            ("spatial_ent_s0", se0), ("spatial_ent_sT", seT),
            ("top16_patch_s0", t16_0), ("top16_patch_sT", t16_T),
            ("eff_rank_l10_s0", r10_0), ("eff_rank_l10_sT", r10_T),
            ("eff_rank_l12_s0", r12_0), ("eff_rank_l12_sT", r12_T),
            ("src_cos_h12_s0", sc0), ("src_cos_h12_sT", scT),
        ):
            stats[key].extend(ten.cpu().tolist())

    return {k: float(np.mean(v)) for k, v in stats.items()}


def fit_ols_1d(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    vx = np.var(x)
    if vx < 1e-12:
        return 1.0, 0.0
    a = float(np.mean((x - np.mean(x)) * (y - np.mean(y))) / vx)
    b = float(np.mean(y) - a * np.mean(x))
    return a, b


def main():
    t0_all = time.time()
    set_seed(42)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    p0_done = os.path.exists(P0_CSV) and len(pd.read_csv(P0_CSV)) >= 36
    p1_done = os.path.exists(P1_CSV) and len(pd.read_csv(P1_CSV)) >= 28
    p2_done = os.path.exists(P2_CSV) and len(pd.read_csv(P2_CSV)) >= 21
    p3_done = os.path.exists(P3_CSV) and len(pd.read_csv(P3_CSV)) >= 28
    for p_rm in (P1B_CSV, P4_CSV, P5_CSV):
        if os.path.exists(p_rm):
            os.remove(p_rm)
    if not p0_done and os.path.exists(P0_CSV):
        os.remove(P0_CSV)
    if not p1_done and os.path.exists(P1_CSV):
        os.remove(P1_CSV)
    if not p2_done and os.path.exists(P2_CSV):
        os.remove(P2_CSV)
    if not p3_done and os.path.exists(P3_CSV):
        os.remove(P3_CSV)

    print("=" * 124, flush=True)
    print(f"MECHANISTIC & CAUSAL STUDY: WHY LAYER-10 4-ASPECT SAE-50 ALIGNMENT (`Desc50`) WORKS | Device: {device}", flush=True)
    print(f"Output Dir: {MECH_OUT_DIR}", flush=True)
    print("=" * 124, flush=True)

    # 1. Load shared embeddings, galleries, EvalMI-Train/Val, AGHI-QA, AGIQA-20K, and Q-Eval (1000)
    emb_evalmi = torch.load(EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    emb_cross = torch.load(CROSS_EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    merged_emb = {**emb_evalmi, **emb_cross}
    galleries = torch.load(GALLERY_CACHE_PT, map_location=device, weights_only=False)

    bundle = torch.load(EVALMI_METAGATE_BUNDLE_PT, map_location="cpu", weights_only=False)
    train_800 = bundle["train_data"]
    val_400 = bundle["val_data"]
    aghi_800 = bundle["aghi_data"]
    a20k_1320 = bundle["a20k_data"]

    qeval_full = torch.load(QEVAL_FULL_CACHE_PT, map_location="cpu", weights_only=False)
    qeval_1000 = build_qeval_1000_split(qeval_full, seed=42)
    del qeval_full
    gc.collect()

    for d_it in (train_800, val_400, aghi_800, a20k_1320, qeval_1000):
        ensure_quality_desc_col(d_it)

    # Load primary Joint Layer-10 MeanLN Q-Former + CleanMetaNet
    qf_main = LightweightL10OnlyMeanPoolQFormer(device=device, tap_deep=10).to(device)
    qf_main.load_state_dict(
        torch.load(os.path.join(OUT_DIR, "qformer_l10only_meanpool_seq.pth"), map_location="cpu", weights_only=False)
    )
    qf_main.eval()

    tok_tr_800 = pretokenize_split_batches(qf_main, train_800)
    tok_va_400 = pretokenize_split_batches(qf_main, val_400)
    tr_feat = extract_train_val_stage1_features(qf_main, train_800, tok_tr_800, merged_emb, galleries, device, mask_self=True)
    va_feat = extract_train_val_stage1_features(qf_main, val_400, tok_va_400, merged_emb, galleries, device, mask_self=False)
    best_mn = train_stage1_ablation_metanet(tr_feat, va_feat, 1.00, 0.50, 0.00, 0.00, seed=42, device=device)
    best_mn.eval()
    for p in best_mn.parameters():
        p.requires_grad_(False)

    # Stage the 4 evaluation benchmarks on GPU (`BS=64` prompt-coherent batches)
    eval_sets = [
        (9, "EvalMI-Val (400)",  val_400,   20),
        (0, "AGHI-QA (800)",     aghi_800,  20),
        (1, "AGIQA-20K (1320)",  a20k_1320, 20),
        (3, "Q-Eval (1000)",     qeval_1000,20),
    ]
    gpu_bs64 = {}
    s1_info = {}
    for ds_idx, ds_name, d_sp, _ in eval_sets:
        prepare_ordered_cache_arrays(d_sp)
        tb64 = build_prompt_coherent_batches(qf_main, d_sp, seed=42, ds_idx=ds_idx, max_batch_size=64)
        sf = extract_stage1_features_pureret_full(qf_main, d_sp, tb64, merged_emb, galleries, device)
        with torch.no_grad():
            wd, _, _, _, _, ycd = best_mn(sf["t_prompt"].to(device), sf["v_qformer"].to(device))
            w_c = wd.cpu()
            yc_n = ycd.cpu().numpy()
        ymg4 = (1.0 - ALPHA_COS) * (w_c * sf["y_ret_ae50_full"]).sum(dim=-1).numpy() + ALPHA_COS * yc_n
        gpu_bs64[ds_name] = stage_batches_on_gpu(tb64, device)
        s1_info[ds_name] = {
            "N": len(d_sp["df"]),
            "gt_t": d_sp["gt"],
            "gt_np": d_sp["gt"].numpy(),
            "pred_zs_main": sf["pred_zs"].numpy(),
            "t_prompt": sf["t_prompt"],
            "w_cpu": w_c,
            "w_unif": torch.full_like(w_c, 0.25),
            "ymg4": ymg4,
            "tgt_ordered": d_sp["_tgt_embs_ordered"],
        }

    # Build 8,324 EvalMI-Train SAE-50 dataset & fit 1D linear MOS directions `u_hat [4, 50]`
    tr_8324 = build_train_8324_cached_inputs(qf_main.model.tokenizer, emb_evalmi)
    u_hat_cpu, w_mos_cpu, b_mos_cpu, tr_sae_srccs = fit_sae50_linear_mos_axes(tr_8324["tgt_50"], tr_8324["gt"])
    print(
        f"  [SAE-50 1D MOS Axes | EvalMI-Train] Aspect Linear MOS SRCCs: "
        f"Tech={tr_sae_srccs[0]:.4f}, Aes={tr_sae_srccs[1]:.4f}, Nat={tr_sae_srccs[2]:.4f}, Def={tr_sae_srccs[3]:.4f}",
        flush=True,
    )

    # Source centroid of SAE-50 targets `[4, 50]` & source Layer-12 visual centroid `[768]`
    src_t50_centroid = F.normalize(F.normalize(tr_8324["tgt_50"], dim=-1).mean(dim=0), dim=-1)  # [4, 50]
    src_h12_mean_gpu = F.normalize(tr_feat["v_qformer"].mean(dim=0, keepdim=True), dim=-1).to(device)
    cal_main = fit_ols_1d(tr_feat["pred_zs"].numpy(), train_800["gt"].numpy())

    # =========================================================================
    # PROBE 0: NON-DESC50 Q-FORMER + POST-HOC TRAINED 4-ASPECT HEADS vs JOINT
    # =========================================================================
    print("\n" + "=" * 124, flush=True)
    print(">>> [PROBE 0] POST-HOC 4-ASPECT HEADS ON FROZEN NON-DESC50 Q-FORMER (`baseline_seed42/123` & Raw BLIP-2) vs JOINT", flush=True)
    print("=" * 124, flush=True)

    plain_qf = MultiHookPlainQFormer(device=device, out_dim=50).to(device)
    joint_same = MultiHookPlainQFormer(device=device, out_dim=50).to(device)
    joint_same.load_baseline_or_joint_ckpt(COT_JOINT_L10_CKPT, has_desc_heads=True)

    if p0_done:
        print("  [PROBE 0 CACHE HIT] `probe0_posthoc_non_desc50_qformer.csv` already has 36/36 rows! Fast-fitting L10/L12 PostHoc heads (~5s) for Probe 1...", flush=True)
        plain_qf.load_baseline_or_joint_ckpt(BASELINE_S42_CKPT, has_desc_heads=False)
        b42_toks, b42_mm12 = extract_frozen_multilayer_tokens(plain_qf, tr_8324, layers=(10, 12))
        with torch.no_grad():
            b42_tr_preds = plain_qf.regressor_mm(b42_mm12.to(device)).view(-1).cpu().numpy()
        cal_b42 = fit_ols_1d(b42_tr_preds, tr_8324["gt"].numpy())
        posthoc_heads_s42 = {
            10: train_posthoc_desc_head(b42_toks[10], tr_8324["tgt_50"], device, "attnpool", epochs=25, seed=42),
            12: train_posthoc_desc_head(b42_toks[12], tr_8324["tgt_50"], device, "attnpool", epochs=25, seed=42),
        }
        del b42_toks, b42_mm12
    else:
        # 0A. Raw Untrained BLIP-2 Pretrained Q-Former (never trained on IQA MOS!) + Post-Hoc Regressor + Post-Hoc L10 Head
        print("  [0A] Extracting frozen tokens from Raw Pretrained BLIP-2 Q-Former (zero IQA training)...", flush=True)
        raw_toks, raw_mm12 = extract_frozen_multilayer_tokens(plain_qf, tr_8324, layers=(10,))
        set_seed(42)
        reg_raw = SimpleRegressor(768, 256, 1).to(device)
        opt_r = torch.optim.AdamW(reg_raw.parameters(), lr=1e-3, weight_decay=1e-4)
        xm_g, yg_g = raw_mm12.to(device), tr_8324["gt"].to(device)
        for _ in range(30):
            perm = torch.randperm(len(yg_g), device=device)
            for i0 in range(0, len(yg_g), 256):
                idb = perm[i0 : i0 + 256]
                opt_r.zero_grad(set_to_none=True)
                F.mse_loss(reg_raw(xm_g[idb]).view(-1), yg_g[idb]).backward()
                opt_r.step()
        plain_qf.regressor_mm.load_state_dict(reg_raw.state_dict())
        plain_qf.active_tap_layer = 10
        plain_qf.desc_heads_l10 = train_posthoc_desc_head(raw_toks[10], tr_8324["tgt_50"], device, "attnpool", epochs=25)
        del raw_toks, raw_mm12, xm_g, yg_g

        def _evaluate_backbone_suite(tag, qf_obj, tap_L):
            if hasattr(qf_obj, "active_tap_layer"):
                qf_obj.active_tap_layer = tap_L
            for _, ds_name, _, fstep in eval_sets:
                inf = s1_info[ds_name]
                gb_l = gpu_bs64[ds_name]
                dec = eval_aspect_decoding_quality(qf_obj, gb_l, inf["N"], inf["gt_np"], w_mos_cpu, b_mos_cpu)
                pzs_cur = dec["zs_preds"]

                p_d50, _, _ = run_fast_stage2_tta(
                    qf_obj, best_mn, inf["w_cpu"], inf["ymg4"], inf["t_prompt"], inf["N"], gb_l, device, pzs_cur,
                    w_d10=1.0, w_itc=0.0, w_pri=0.0, w_cos=0.0, max_step=fstep, lr=1e-3, use_amp=True,
                )
                p_hyb, _, _ = run_fast_stage2_tta(
                    qf_obj, best_mn, inf["w_cpu"], inf["ymg4"], inf["t_prompt"], inf["N"], gb_l, device, pzs_cur,
                    w_d10=1.0, w_itc=0.0, w_pri=0.40, w_cos=0.15, pri_mode="raw_mse", cos_mode="zs_anchored",
                    max_step=fstep, lr=1e-3, use_amp=True,
                )

                gt_np = inf["gt_np"]
                d50_s5, _ = compute_srcc_plcc(p_d50[5], gt_np)
                d50_s10, _ = compute_srcc_plcc(p_d50[10], gt_np)
                d50_s20, d50_p20 = compute_srcc_plcc(p_d50[fstep], gt_np)
                best_d50 = max(
                    compute_srcc_plcc(p_d50[s], gt_np)[0] for s in (1, 5, 10, 15, fstep)
                )
                hyb_pure, _ = compute_srcc_plcc(p_hyb[fstep], gt_np)
                hyb_blend, _ = compute_srcc_plcc((1.0 - BETA_UNIV) * p_hyb[fstep] + BETA_UNIV * inf["ymg4"], gt_np)

                row = {
                    "backbone_variant": tag,
                    "tap_layer": tap_L,
                    "dataset": ds_name,
                    "zs_srcc": round(dec["zs_mm_srcc"], 4),
                    "zs_plcc": round(dec["zs_mm_plcc"], 4),
                    "aspect_cos_mean4": round(dec["cos_mean4"], 4),
                    "cos_tech": round(dec["cos_tech"], 4),
                    "cos_aes": round(dec["cos_aes"], 4),
                    "cos_nat": round(dec["cos_nat"], 4),
                    "cos_def": round(dec["cos_def"], 4),
                    "decoded_aspect_mos_srcc": round(dec["decoded_aspect_mos_srcc"], 4),
                    "pure_desc50_s5_srcc": round(float(d50_s5), 4),
                    "pure_desc50_s10_srcc": round(float(d50_s10), 4),
                    "pure_desc50_s20_srcc": round(float(d50_s20), 4),
                    "pure_desc50_s20_plcc": round(float(d50_p20), 4),
                    "pure_desc50_s20_gain": round(float(d50_s20 - dec["zs_mm_srcc"]), 4),
                    "pure_desc50_peak_srcc": round(float(best_d50), 4),
                    "pure_desc50_peak_gain": round(float(best_d50 - dec["zs_mm_srcc"]), 4),
                    "split_hybrid_pure_srcc": round(float(hyb_pure), 4),
                    "split_hybrid_pure_gain": round(float(hyb_pure - dec["zs_mm_srcc"]), 4),
                    "split_hybrid_blend_srcc": round(float(hyb_blend), 4),
                }
                append_rows_csv([row], P0_CSV)
                print(
                    f"  [{tag:<38} | L{tap_L:<2} | {ds_name:<16}] "
                    f"ZS={row['zs_srcc']:.4f} | AspCos={row['aspect_cos_mean4']:.4f} (DecMOS={row['decoded_aspect_mos_srcc']:.4f}) | "
                    f"Desc50@20={row['pure_desc50_s20_srcc']:.4f} ({row['pure_desc50_s20_gain']:+.4f}, Peak={row['pure_desc50_peak_gain']:+.4f}) | "
                    f"HybPure={row['split_hybrid_pure_srcc']:.4f} ({row['split_hybrid_pure_gain']:+.4f})",
                    flush=True,
                )

        _evaluate_backbone_suite("0_RawBLIP2_Frozen + PostHoc_L10", plain_qf, 10)

        print("\n  [0B] Loading Non-Desc50 `baseline_seed42/best_baseline.pth` & training Post-Hoc Heads at L4, L8, L10, L12...", flush=True)
        plain_qf.load_baseline_or_joint_ckpt(BASELINE_S42_CKPT, has_desc_heads=False)
        b42_toks, b42_mm12 = extract_frozen_multilayer_tokens(plain_qf, tr_8324, layers=(4, 8, 10, 12))
        with torch.no_grad():
            b42_tr_preds = plain_qf.regressor_mm(b42_mm12.to(device)).view(-1).cpu().numpy()
        cal_b42 = fit_ols_1d(b42_tr_preds, tr_8324["gt"].numpy())

        posthoc_heads_s42 = {}
        for L in (4, 8, 10, 12):
            h_L = train_posthoc_desc_head(b42_toks[L], tr_8324["tgt_50"], device, "attnpool", epochs=25, seed=42)
            posthoc_heads_s42[L] = h_L
            plain_qf.desc_heads_l10 = h_L
            _evaluate_backbone_suite(f"1_NonDesc50_Seed42 + PostHoc_L{L}_Attn", plain_qf, L)

        h_l10_sl = train_posthoc_desc_head(b42_toks[10], tr_8324["tgt_50"], device, "simplelinear", epochs=25, seed=42)
        plain_qf.desc_heads_l10 = h_l10_sl
        _evaluate_backbone_suite("2_NonDesc50_Seed42 + PostHoc_L10_NoQueryLinear", plain_qf, 10)
        del b42_toks, b42_mm12

        if os.path.exists(BASELINE_S123_CKPT):
            print("\n  [0C] Loading Non-Desc50 `baseline_seed123/best_baseline.pth` + Post-Hoc L10 Head...", flush=True)
            plain_qf.load_baseline_or_joint_ckpt(BASELINE_S123_CKPT, has_desc_heads=False)
            b123_toks, _ = extract_frozen_multilayer_tokens(plain_qf, tr_8324, layers=(10,))
            plain_qf.desc_heads_l10 = train_posthoc_desc_head(b123_toks[10], tr_8324["tgt_50"], device, "attnpool", epochs=25, seed=123)
            _evaluate_backbone_suite("3_NonDesc50_Seed123 + PostHoc_L10_Attn", plain_qf, 10)
            del b123_toks

        print("\n  [0D] Evaluating Jointly-Trained `Desc50` Q-Formers (`COT_L10_SameArch` & `Upgraded_L10_MeanLN`)...", flush=True)
        _evaluate_backbone_suite("4_JointDesc50_Seed42_SameArch (`best_layer10`)", joint_same, 10)
        _evaluate_backbone_suite("5_JointDesc50_Seed42_MeanLN_Rank (`MARQ`)", qf_main, 10)
        plain_qf.load_baseline_or_joint_ckpt(BASELINE_S42_CKPT, has_desc_heads=False)

    # =========================================================================
    # PROBE 1 & 1B: FIRST-PRINCIPLES ORACLE & SCALE-FREE PLCC GRADIENT ALIGNMENT
    # =========================================================================
    print("\n" + "=" * 124, flush=True)
    print(">>> [PROBE 1 & 1B] ORACLE HUMAN-MOS & SCALE-FREE PLCC GRADIENT INNER PRODUCT IN 24,576-D QUERY SPACE", flush=True)
    print("=" * 124, flush=True)

    if not p1_done:
        _, js_mm12 = extract_frozen_multilayer_tokens(joint_same, tr_8324, layers=(10,))
        with torch.no_grad():
            js_tr_preds = joint_same.regressor_mm(js_mm12.to(device)).view(-1).cpu().numpy()
        cal_js = fit_ols_1d(js_tr_preds, tr_8324["gt"].numpy())
        del js_mm12

        for _, ds_name, _, _ in eval_sets:
            inf = s1_info[ds_name]
            gb_l = gpu_bs64[ds_name]

            plain_qf.active_tap_layer = 10
            plain_qf.desc_heads_l10 = posthoc_heads_s42[10]
            g_post_l10 = compute_oracle_gradient_alignment(plain_qf, gb_l, inf["gt_t"], inf["w_cpu"], cal_b42, mode="paired")

            plain_qf.active_tap_layer = 12
            plain_qf.desc_heads_l10 = posthoc_heads_s42[12]
            g_post_l12 = compute_oracle_gradient_alignment(plain_qf, gb_l, inf["gt_t"], inf["w_cpu"], cal_b42, mode="paired")

            g_joint_same = compute_oracle_gradient_alignment(joint_same, gb_l, inf["gt_t"], inf["w_cpu"], cal_js, mode="paired")
            g_joint_main = compute_oracle_gradient_alignment(qf_main, gb_l, inf["gt_t"], inf["w_cpu"], cal_main, mode="paired")
            g_shuf = compute_oracle_gradient_alignment(qf_main, gb_l, inf["gt_t"], inf["w_cpu"], cal_main, mode="shuffled_img")
            g_perm = compute_oracle_gradient_alignment(qf_main, gb_l, inf["gt_t"], inf["w_cpu"], cal_main, mode="permuted_aspects")
            g_rand = compute_oracle_gradient_alignment(qf_main, gb_l, inf["gt_t"], inf["w_cpu"], cal_main, mode="random_gaussian")

            for cond_name, gdict in (
                ("1_Joint_MARQ_L10 (Paired)",         g_joint_main),
                ("2_Joint_SameArch_L10 (Paired)",     g_joint_same),
                ("3_NonDesc50 + PostHoc_L10 (Paired)",g_post_l10),
                ("4_NonDesc50 + PostHoc_L12 (Paired)",g_post_l12),
                ("5_Joint_MARQ_L10 (Shuffled_Img)",   g_shuf),
                ("6_Joint_MARQ_L10 (Permuted_Aspect)",g_perm),
                ("7_Joint_MARQ_L10 (Random_Gaussian)",g_rand),
            ):
                r1 = {"dataset": ds_name, "condition": cond_name, **{k: round(v, 5) for k, v in gdict.items()}}
                append_rows_csv([r1], P1_CSV)
                print(
                    f"  [{ds_name:<16} | {cond_name:<35}] "
                    f"BatchGradCos={r1['batch_grad_cos_mean']:+.4f}+-{r1['batch_grad_cos_se']:.4f} "
                    f"(Pos={r1['batch_pos_frac_pct']:.1f}%) | ImgGradCos={r1['per_img_grad_cos_mean']:+.4f} "
                    f"(Pos={r1['per_img_pos_frac_pct']:.1f}%)",
                    flush=True,
                )
    else:
        print("  [PROBE 1 CACHE HIT] `probe1_oracle_gradient_alignment.csv` already has 28/28 rows!", flush=True)

    # Probe 1B: Scale-free PLCC gradient alignment (eliminates cross-dataset MOS mean/scale offset!)
    for _, ds_name, _, _ in eval_sets:
        inf = s1_info[ds_name]
        gb_l = gpu_bs64[ds_name]

        plain_qf.active_tap_layer = 10
        plain_qf.desc_heads_l10 = posthoc_heads_s42[10]
        gp_post_l10 = compute_scalefree_plcc_gradient_alignment(plain_qf, gb_l, inf["gt_t"], inf["w_cpu"], mode="paired")

        plain_qf.active_tap_layer = 12
        plain_qf.desc_heads_l10 = posthoc_heads_s42[12]
        gp_post_l12 = compute_scalefree_plcc_gradient_alignment(plain_qf, gb_l, inf["gt_t"], inf["w_cpu"], mode="paired")

        gp_joint_same = compute_scalefree_plcc_gradient_alignment(joint_same, gb_l, inf["gt_t"], inf["w_cpu"], mode="paired")
        gp_joint_main = compute_scalefree_plcc_gradient_alignment(qf_main, gb_l, inf["gt_t"], inf["w_cpu"], mode="paired")
        gp_shuf = compute_scalefree_plcc_gradient_alignment(qf_main, gb_l, inf["gt_t"], inf["w_cpu"], mode="shuffled_img")
        gp_perm = compute_scalefree_plcc_gradient_alignment(qf_main, gb_l, inf["gt_t"], inf["w_cpu"], mode="permuted_aspects")
        gp_rand = compute_scalefree_plcc_gradient_alignment(qf_main, gb_l, inf["gt_t"], inf["w_cpu"], mode="random_gaussian")

        for cond_name, gdict in (
            ("1_Joint_MARQ_L10 (Paired)",         gp_joint_main),
            ("2_Joint_SameArch_L10 (Paired)",     gp_joint_same),
            ("3_NonDesc50 + PostHoc_L10 (Paired)",gp_post_l10),
            ("4_NonDesc50 + PostHoc_L12 (Paired)",gp_post_l12),
            ("5_Joint_MARQ_L10 (Shuffled_Img)",   gp_shuf),
            ("6_Joint_MARQ_L10 (Permuted_Aspect)",gp_perm),
            ("7_Joint_MARQ_L10 (Random_Gaussian)",gp_rand),
        ):
            r1b = {"dataset": ds_name, "condition": cond_name, **{k: round(v, 5) for k, v in gdict.items()}}
            append_rows_csv([r1b], P1B_CSV)
            print(
                f"  [PLCC-Grad | {ds_name:<16} | {cond_name:<35}] "
                f"BatchCos={r1b['plcc_batch_grad_cos_mean']:+.4f}+-{r1b['plcc_batch_grad_cos_se']:.4f} "
                f"(Pos={r1b['plcc_batch_pos_frac_pct']:.1f}%) | ImgCos={r1b['plcc_per_img_grad_cos_mean']:+.4f} "
                f"(Pos={r1b['plcc_per_img_pos_frac_pct']:.1f}%)",
                flush=True,
            )

    del plain_qf, joint_same
    torch.cuda.empty_cache()

    if p2_done:
        print("\n  [PROBE 2 CACHE HIT] `probe2_subspace_decomposition.csv` already complete!", flush=True)
    else:
        print("\n" + "=" * 124, flush=True)
        print(">>> [PROBE 2] SAE-50 ORTHOGONAL DECOMPOSITION: `1D MOS Axis` vs `49D Distortion Semantics` vs `Full 50D` (& Raw 1024D)", flush=True)
        print("=" * 124, flush=True)

        u_hat_gpu = u_hat_cpu.to(device)
        for _, ds_name, _, fstep in eval_sets:
            inf = s1_info[ds_name]
            gb_l = gpu_bs64[ds_name]
            N_ds = inf["N"]
            gt_np = inf["gt_np"]
            zs_sr, _ = compute_srcc_plcc(inf["pred_zs_main"], gt_np)

            t_full = F.normalize(inf["tgt_ordered"].to(device, dtype=torch.float32), dim=-1)
            proj_coef = (t_full * u_hat_gpu.unsqueeze(0)).sum(dim=-1, keepdim=True)
            t_par = proj_coef * u_hat_gpu.unsqueeze(0)
            t_perp = F.normalize(t_full - t_par, dim=-1)
            t_sign1d = F.normalize(t_par, dim=-1)

            p_1d_cont = run_subspace_1d_proj_tta(qf_main, gb_l, N_ds, inf["w_cpu"], u_hat_gpu, max_step=fstep, lr=1e-3)
            p_1d_sign, _, _ = run_fast_stage2_tta(
                qf_main, best_mn, inf["w_cpu"], inf["ymg4"], inf["t_prompt"], N_ds, gb_l, device, inf["pred_zs_main"],
                w_d10=1.0, w_itc=0.0, w_pri=0.0, w_cos=0.0, max_step=fstep, override_tgt_gpu=t_sign1d, use_amp=True,
            )
            p_49d, _, _ = run_fast_stage2_tta(
                qf_main, best_mn, inf["w_cpu"], inf["ymg4"], inf["t_prompt"], N_ds, gb_l, device, inf["pred_zs_main"],
                w_d10=1.0, w_itc=0.0, w_pri=0.0, w_cos=0.0, max_step=fstep, override_tgt_gpu=t_perp, use_amp=True,
            )
            p_50d, _, _ = run_fast_stage2_tta(
                qf_main, best_mn, inf["w_cpu"], inf["ymg4"], inf["t_prompt"], N_ds, gb_l, device, inf["pred_zs_main"],
                w_d10=1.0, w_itc=0.0, w_pri=0.0, w_cos=0.0, max_step=fstep, use_amp=True,
            )

            for sub_label, p_arr in (
                ("0_ZeroShot",                          inf["pred_zs_main"]),
                ("1_1D_BinarySign_MOS_Axis_Only",       p_1d_sign[fstep]),
                ("2_1D_Continuous_MOS_Axis_Only",       p_1d_cont),
                ("3_49D_MOS_Orthogonal_Semantics_Only", p_49d[fstep]),
                ("4_Full_50D_SAE50 (1D + 49D Synergy)", p_50d[fstep]),
            ):
                sr, pl = compute_srcc_plcc(p_arr, gt_np)
                r2 = {
                    "dataset": ds_name,
                    "subspace": sub_label,
                    "pure_srcc": round(float(sr), 4),
                    "pure_plcc": round(float(pl), 4),
                    "gain_vs_zs": round(float(sr - zs_sr), 4),
                }
                append_rows_csv([r2], P2_CSV)

    if p3_done:
        print("  [PROBE 3 CACHE HIT] `probe3_causal_target_ladder.csv` already has 28/28 rows!", flush=True)
    else:
        print("\n" + "=" * 124, flush=True)
        print(">>> [PROBE 3] 7-RUNG CAUSAL TARGET LADDER ON PURE `Desc50`-ONLY (`beta=0, w_pri=0, w_cos=0`) AT `BS=64` & `BS=1`", flush=True)
        print("=" * 124, flush=True)
        rng_p3 = np.random.RandomState(2026)
        for _, ds_name, _, fstep in eval_sets:
            inf = s1_info[ds_name]
            gb_l = gpu_bs64[ds_name]
            N_ds = inf["N"]
            gt_np = inf["gt_np"]
            zs_sr, _ = compute_srcc_plcc(inf["pred_zs_main"], gt_np)
            t_true = F.normalize(inf["tgt_ordered"].to(device, dtype=torch.float32), dim=-1)
            gen_g = torch.Generator(device=device).manual_seed(2026)
            t_gauss = F.normalize(torch.randn(t_true.shape, dtype=t_true.dtype, device=t_true.device, generator=gen_g), dim=-1)
            t_src_c = src_t50_centroid.to(device).unsqueeze(0).expand(N_ds, -1, -1).contiguous()
            t_tgt_c = F.normalize(t_true.mean(dim=0, keepdim=True), dim=-1).expand(N_ds, -1, -1).contiguous()
            perm_img = torch.from_numpy(rng_p3.permutation(N_ds))
            t_shuf = t_true[perm_img.to(device)]
            t_perm_asp = t_true[:, [1, 2, 3, 0], :].contiguous()
            rungs = [
                ("R1_OffManifold_Gaussian",       t_gauss,    inf["w_unif"]),
                ("R2_Source_EvalMI_Centroid",     t_src_c,    inf["w_unif"]),
                ("R3_Target_Domain_Centroid",     t_tgt_c,    inf["w_unif"]),
                ("R4_Shuffled_CrossImage",        t_shuf,     inf["w_cpu"][perm_img]),
                ("R5_Permuted_AspectSlots",       t_perm_asp, inf["w_unif"]),
                ("R6_Paired_UniformWeights",      t_true,     inf["w_unif"]),
                ("R7_Paired_MetaNetWeighted",     t_true,     inf["w_cpu"]),
            ]
            for rname, t_ov, w_ov in rungs:
                p64, _, _ = run_fast_stage2_tta(
                    qf_main, best_mn, w_ov, inf["ymg4"], inf["t_prompt"], N_ds, gb_l, device, inf["pred_zs_main"],
                    w_d10=1.0, w_itc=0.0, w_pri=0.0, w_cos=0.0, max_step=fstep, override_tgt_gpu=t_ov, use_amp=True,
                )
                p1 = run_pure_desc50_bs1_vectorized(
                    qf_main, gb_l, N_ds, w_ov, override_tgt_gpu=t_ov, max_step=10, lr=1e-3, eval_steps=(5, 10)
                )
                s64, _ = compute_srcc_plcc(p64[fstep], gt_np)
                s1_5, _ = compute_srcc_plcc(p1[5], gt_np)
                s1_10, _ = compute_srcc_plcc(p1[10], gt_np)
                append_rows_csv([{
                    "dataset": ds_name, "rung": rname, "zs_srcc": round(float(zs_sr), 4),
                    "bs64_s20_srcc": round(float(s64), 4), "bs64_s20_gain": round(float(s64 - zs_sr), 4),
                    "bs1_s5_srcc": round(float(s1_5), 4), "bs1_s5_gain": round(float(s1_5 - zs_sr), 4),
                    "bs1_s10_srcc": round(float(s1_10), 4), "bs1_s10_gain": round(float(s1_10 - zs_sr), 4),
                }], P3_CSV)

    # =========================================================================
    # PROBE 4: INTERNAL CROSS-ATTENTION RE-LOCALIZATION & 32-QUERY EFFECTIVE RANK
    # =========================================================================
    print("\n" + "=" * 124, flush=True)
    print(">>> [PROBE 4] INTERNAL Q-FORMER CROSS-ATTENTION (`[CLS]` vs SPATIAL PATCHES) & 32-QUERY EFFECTIVE RANK", flush=True)
    print("=" * 124, flush=True)

    for _, ds_name, _, fstep in eval_sets:
        inf = s1_info[ds_name]
        st_geom = measure_internal_attention_and_rank(
            qf_main, gpu_bs64[ds_name], inf["w_cpu"], src_h12_mean_gpu, max_step=fstep, lr=1e-3
        )
        r4 = {
            "dataset": ds_name,
            **{k: round(v, 5) for k, v in st_geom.items()},
            "delta_cls_deep_pct": round(100.0 * (st_geom["cls_deep_sT"] - st_geom["cls_deep_s0"]) / max(st_geom["cls_deep_s0"], 1e-8), 2),
            "delta_eff_rank_l12": round(st_geom["eff_rank_l12_sT"] - st_geom["eff_rank_l12_s0"], 3),
            "delta_src_cos_h12": round(st_geom["src_cos_h12_sT"] - st_geom["src_cos_h12_s0"], 5),
        }
        append_rows_csv([r4], P4_CSV)
        print(
            f"  [{ds_name:<16}] Deep[CLS]Attn: {r4['cls_deep_s0']:.4f} -> {r4['cls_deep_sT']:.4f} ({r4['delta_cls_deep_pct']:+.1f}%) | "
            f"Top16Patch: {r4['top16_patch_s0']:.4f} -> {r4['top16_patch_sT']:.4f} | "
            f"EffRank(L12): {r4['eff_rank_l12_s0']:.2f} -> {r4['eff_rank_l12_sT']:.2f} ({r4['delta_eff_rank_l12']:+.2f}) | "
            f"SrcCos(H12): {r4['src_cos_h12_s0']:.4f} -> {r4['src_cos_h12_sT']:.4f}",
            flush=True,
        )

    # =========================================================================
    # PROBE 5: STRATIFIED STEP-0 DISCREPANCY TERTILES & SINGLE-ASPECT DESC50 BREAKDOWN
    # =========================================================================
    print("\n" + "=" * 124, flush=True)
    print(">>> [PROBE 5] STRATIFIED DISCREPANCY TERTILES (WHERE `Desc50` HELPS MOST) & SINGLE-ASPECT BREAKDOWN", flush=True)
    print("=" * 124, flush=True)

    aspect_names = ["Tech_Only", "Aes_Only", "Nat_Only", "Def_Only"]
    for _, ds_name, _, fstep in eval_sets:
        inf = s1_info[ds_name]
        gb_l = gpu_bs64[ds_name]
        N_ds = inf["N"]
        gt_np = inf["gt_np"]
        pzs_np = inf["pred_zs_main"]
        zs_sr, _ = compute_srcc_plcc(pzs_np, gt_np)

        dec_main = eval_aspect_decoding_quality(qf_main, gb_l, N_ds, gt_np, w_mos_cpu, b_mos_cpu)
        e0_per_img = ((1.0 - dec_main["per_sample_cos"]) * inf["w_cpu"].numpy()).sum(axis=-1)

        p_all4, _, _ = run_fast_stage2_tta(
            qf_main, best_mn, inf["w_cpu"], inf["ymg4"], inf["t_prompt"], N_ds, gb_l, device, pzs_np,
            w_d10=1.0, w_itc=0.0, w_pri=0.0, w_cos=0.0, max_step=fstep, use_amp=True,
        )
        pT_np = p_all4[fstep]

        # Source-calibrated MAE before vs after Pure Desc50 across Low / Mid / High Step-0 Discrepancy Tertiles
        a_m, b_m = cal_main
        err0 = np.abs((a_m * pzs_np + b_m) - gt_np)
        errT = np.abs((a_m * pT_np + b_m) - gt_np)
        q33, q67 = np.quantile(e0_per_img, [1.0 / 3.0, 2.0 / 3.0])

        for t_label, msk in (
            ("Tertile1_Low_Discrepancy (Aligned)",  e0_per_img <= q33),
            ("Tertile2_Mid_Discrepancy",            (e0_per_img > q33) & (e0_per_img <= q67)),
            ("Tertile3_High_Discrepancy (Blindspot)",e0_per_img > q67),
        ):
            s0_t, _ = compute_srcc_plcc(pzs_np[msk], gt_np[msk])
            sT_t, _ = compute_srcc_plcc(pT_np[msk], gt_np[msk])
            mae_delta = float(np.mean(errT[msk] - err0[msk]))
            impr_pct = float(100.0 * np.mean(errT[msk] < err0[msk]))
            r5 = {
                "dataset": ds_name,
                "slice_or_aspect": t_label,
                "zs_srcc": round(float(s0_t), 4),
                "pure_desc50_srcc": round(float(sT_t), 4),
                "srcc_gain": round(float(sT_t - s0_t), 4),
                "mae_change": round(mae_delta, 5),
                "samples_improved_pct": round(impr_pct, 1),
            }
            append_rows_csv([r5], P5_CSV)
            print(
                f"  [{ds_name:<16} | {t_label:<38}] SRCC: {r5['zs_srcc']:.4f} -> {r5['pure_desc50_srcc']:.4f} "
                f"({r5['srcc_gain']:+.4f}) | dMAE={r5['mae_change']:+.5f} (Improved={r5['samples_improved_pct']:.1f}%)",
                flush=True,
            )

        # Single-Aspect Pure `Desc50`-Only Breakdown
        for k_idx, aname in enumerate(aspect_names):
            w_one = torch.zeros((N_ds, 4), dtype=torch.float32)
            w_one[:, k_idx] = 1.0
            p_one, _, _ = run_fast_stage2_tta(
                qf_main, best_mn, w_one, inf["ymg4"], inf["t_prompt"], N_ds, gb_l, device, pzs_np,
                w_d10=1.0, w_itc=0.0, w_pri=0.0, w_cos=0.0, max_step=fstep, use_amp=True,
            )
            sk, _ = compute_srcc_plcc(p_one[fstep], gt_np)
            r5a = {
                "dataset": ds_name,
                "slice_or_aspect": f"SingleAspect_{aname}",
                "zs_srcc": round(float(zs_sr), 4),
                "pure_desc50_srcc": round(float(sk), 4),
                "srcc_gain": round(float(sk - zs_sr), 4),
                "mae_change": np.nan,
                "samples_improved_pct": np.nan,
            }
            append_rows_csv([r5a], P5_CSV)
            print(f"  [{ds_name:<16} | SingleAspect_{aname:<24}] Pure Desc50 SRCC={r5a['pure_desc50_srcc']:.4f} ({r5a['srcc_gain']:+.4f})", flush=True)

    print("\n" + "=" * 124, flush=True)
    print(f"COMPLETED ALL 6 MECHANISTIC PROBES OF `Desc50` IN {(time.time() - t0_all)/60.0:.2f} MIN!", flush=True)
    print("=" * 124, flush=True)


if __name__ == "__main__":
    main()
