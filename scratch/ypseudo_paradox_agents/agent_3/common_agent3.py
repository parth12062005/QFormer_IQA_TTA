#!/home/ovais/miniconda/envs/qwen_vl/bin/python
"""
Shared read-only loader and utilities for Agent 3 (`Cross-Attention Re-Steering & Internal Q-Former Architect`).
Strictly reads existing checkpoints/caches without modifying any workspace files outside `agent_3/`.
"""

import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/scratch")

from train_qformer_best_of_all_v2 import (
    compute_srcc_plcc,
    EMBEDDINGS_PT,
    CROSS_EMBEDDINGS_PT,
    OUT_DIR,
)
from train_eval_4aspect_metagate import compute_weighted_aux_cosine_loss
from train_eval_metanet_full3k_ae50_softmax import (
    GALLERY_CACHE_PT,
    EVALMI_METAGATE_BUNDLE_PT,
    SEED,
    set_seed,
)
from eval_balanced_800_all_datasets import (
    EVALMI_VAL800_CACHE_PT,
    QEVAL_FULL_CACHE_PT,
    TARGET_N,
    subsample_cached_data_dict,
)
from ablation_clean_384d_unshared_metanet import CleanMetaNet
from run_pipeline_a_sequential_l10only_meanpool import pretokenize_split_batches
from run_clean_constant_beta_pureret_no_ycos_384d_tta import extract_stage1_features_pureret
from run_full_test_5seed_prompt_coherent_tta import LightweightL10OnlyMeanPoolQFormer

AGENT3_DIR = "/home/ovais/QFormer_IQA_TTA/scratch/ypseudo_paradox_agents/agent_3"
os.makedirs(AGENT3_DIR, exist_ok=True)

ALPHA_COS = 0.08
BETA_UNIV = 0.25
EVAL_STEPS = (0, 1, 5, 10, 15, 20, 25)


def load_locked_models_and_splits(device, include_val800=False, include_qeval500=True):
    """
    Loads the exact locked Stage-0 `LightweightL10OnlyMeanPoolQFormer` (`qformer_l10only_meanpool_seq.pth`),
    locked Stage-1 `CleanMetaNet` (`metanet_clean_pureret_with_ycos_384d.pth`), and pretokenized splits
    with Stage-1 `y_prior` computed identically to `run_clean_constant_beta_pureret_with_ycos_384d_tta.py`.
    """
    set_seed(SEED)

    emb_dict = torch.load(EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    cross_emb_dict = torch.load(CROSS_EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    merged_emb = {**emb_dict, **cross_emb_dict}

    galleries = torch.load(GALLERY_CACHE_PT, map_location=device, weights_only=False)
    bundle = torch.load(EVALMI_METAGATE_BUNDLE_PT, map_location="cpu", weights_only=False)

    aghi_800 = bundle["aghi_data"]
    a20k_1320 = bundle["a20k_data"]
    qeval_500 = bundle["qeval_data"]

    qeval_full = torch.load(QEVAL_FULL_CACHE_PT, map_location="cpu", weights_only=False)
    rng_qeval = np.random.RandomState(SEED)
    qeval_idx800 = np.sort(rng_qeval.choice(len(qeval_full["df"]), size=TARGET_N, replace=False))
    qeval_800 = subsample_cached_data_dict(qeval_full, qeval_idx800, batch_size=64)

    splits_spec = [
        ("AGHI-QA (800)", aghi_800, False),
        ("AGIQA-20K (1320)", a20k_1320, False),
        ("Q-Eval (800)", qeval_800, False),
    ]
    if include_qeval500:
        splits_spec.append(("Q-Eval-Sub (500)", qeval_500, False))
    if include_val800:
        val_800 = torch.load(EVALMI_VAL800_CACHE_PT, map_location="cpu", weights_only=False)
        splits_spec.append(("EvalMI-Val (800)", val_800, True))

    # Load locked Stage-0 Q-Former (< 1.5 GB VRAM since ViT-g/14 is deleted before .to(device))
    qf_ckpt = os.path.join(OUT_DIR, "qformer_l10only_meanpool_seq.pth")
    model = LightweightL10OnlyMeanPoolQFormer(device=device, tap_deep=10).to(device)
    model.load_state_dict(torch.load(qf_ckpt, map_location=device, weights_only=False))
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    # Load locked Stage-1 CleanMetaNet
    meta_ckpt = os.path.join(OUT_DIR, "metanet_clean_pureret_with_ycos_384d.pth")
    meta_net = CleanMetaNet(
        use_shared=False, use_cos_in_gate=False, hidden_dim=128, dropout=0.15, temp=0.65
    ).to(device)
    meta_net.load_state_dict(torch.load(meta_ckpt, map_location=device, weights_only=False))
    meta_net.eval()
    for p in meta_net.parameters():
        p.requires_grad_(False)

    prepared_splits = {}
    for sp_name, d_sp, mask_self in splits_spec:
        tok_batches = pretokenize_split_batches(model, d_sp)
        extract_stage1_features_pureret(
            model, d_sp, tok_batches, merged_emb, galleries, device, mask_self=mask_self
        )
        with torch.no_grad():
            w_dev, _, _, _, s_cos_dev, y_cos_dev = meta_net(
                d_sp["t_prompt"].to(device), d_sp["v_qformer"].to(device)
            )
            w_cpu = w_dev.cpu()
            y_cos_np = y_cos_dev.cpu().numpy()
            s_cos_np = s_cos_dev.cpu().numpy()

        s1_np = d_sp["S1_pt_gen"].numpy()
        y_ret_4 = d_sp["y_ret_ae50_full"]  # [N, 4]
        y_ret_gated_np = (w_cpu * y_ret_4).sum(dim=-1).numpy()
        y_mg4_np = (1.0 - ALPHA_COS) * y_ret_gated_np + ALPHA_COS * y_cos_np
        y_prior_np = 0.50 * s1_np + 0.50 * y_mg4_np
        gt_np = d_sp["gt"].numpy()
        zs_np = d_sp["pred_zs"].numpy()

        # Verify order alignment of cached_batches concatenation vs index scatter
        cat_idxs = torch.cat([b["idxs"] for b in tok_batches], dim=0).numpy()

        prepared_splits[sp_name] = {
            "d_dict": d_sp,
            "tok_batches": tok_batches,
            "w_cpu": w_cpu,
            "s1_np": s1_np,
            "y_ret_4_np": y_ret_4.numpy(),
            "y_ret_gated_np": y_ret_gated_np,
            "y_cos_np": y_cos_np,
            "s_cos_np": s_cos_np,
            "y_mg4_np": y_mg4_np,
            "y_prior_np": y_prior_np,
            "gt_np": gt_np,
            "zs_np": zs_np,
            "cat_idxs": cat_idxs,
            "N": len(gt_np),
        }

    return model, meta_net, prepared_splits
