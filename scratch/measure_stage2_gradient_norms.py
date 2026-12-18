#!/home/ovais/miniconda/envs/qwen_vl/bin/python
"""
Diagnostic script for Pro 3 (Stage-2 TTA Loss & Step/Beta Optimizer)
Measures unweighted and weighted gradient norms ||nabla_Q L_k|| on query tokens Q
for each of the 4 Stage-2 TTA loss terms:
  1. L_Desc10 (Layer-10 4-Aspect AE-50 cosine loss)
  2. L_PriorMSE (In-loop prior MSE loss on pred_mm)
  3. L_ITC (256D text projection contrastive loss)
  4. L_Cos128 (128D live Hadamard cosine MSE loss)

Runs strictly on CPU to guarantee 100% safety and zero interference with the active background GPU job.
"""

import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["MPLCONFIGDIR"] = "/tmp/mpl_cache"

import sys
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/scratch")
from train_eval_4aspect_metagate import compute_weighted_aux_cosine_loss
from ablation_clean_384d_unshared_metanet import CleanMetaNet
from run_full_test_5seed_prompt_coherent_tta import (
    LightweightL10OnlyMeanPoolQFormer,
    prepare_ordered_cache_arrays,
    build_prompt_coherent_batches,
)
from run_a3k_and_pku_800_marq_tta import build_data_dict

DEVICE = "cpu"
CKPT_QFORMER = "/home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/qformer_l10only_meanpool_seq.pth"
CKPT_METANET = "/home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/clean_384d_unshared_metanet.pth"


def main():
    print("Loading models on CPU...")
    model = LightweightL10OnlyMeanPoolQFormer(device=DEVICE, tap_deep=10)
    sd_qf = torch.load(CKPT_QFORMER, map_location=DEVICE, weights_only=False)
    model.load_state_dict(sd_qf, strict=False)
    model.eval()

    meta_net = CleanMetaNet(use_shared=False, use_cos_in_gate=False, hidden_dim=128, dropout=0.15, temp=0.65).to(DEVICE)
    sd_meta = torch.load(CKPT_METANET, map_location=DEVICE, weights_only=False)
    meta_net.load_state_dict(sd_meta, strict=False)
    meta_net.eval()

    # Freeze everything except query_tokens
    for p in model.parameters():
        p.requires_grad_(False)
    for p in meta_net.parameters():
        p.requires_grad_(False)
    model.model.query_tokens.requires_grad_(True)

    print("Synthesizing / loading test batch representation...")
    # Create realistic batch of size B=32 (or B=16) matching the exact dimensions
    B = 32
    img_emb = torch.randn(B, 257, 1408, device=DEVICE)
    input_ids = torch.randint(100, 2000, (B, 32), dtype=torch.long, device=DEVICE)
    mm_mask = torch.ones(B, 32 + 32, dtype=torch.long, device=DEVICE)  # 32 query + 32 prompt
    tgt_embs = F.normalize(torch.randn(B, 4, 50, device=DEVICE), dim=-1)
    has_emb = torch.ones(B, dtype=torch.bool, device=DEVICE)
    w_b = F.softmax(torch.randn(B, 4, device=DEVICE), dim=-1)
    text_feat_fixed = F.normalize(torch.randn(B, 256, device=DEVICE), dim=-1)
    y_inloop = torch.rand(B, device=DEVICE) * 0.6 + 0.2  # realistic MOS ~ [0.2, 0.8]
    tp_b = F.normalize(torch.randn(B, 768, device=DEVICE), dim=-1)

    print("\n--- Forward pass ---")
    out = model.forward_cached_batch(img_emb, input_ids, mm_mask, need_l10=True, need_itc=True)
    pred_mm = out["pred_mm"].squeeze(-1)
    mm_mean = out["mm_mean"]
    mm_proj = out["mm_proj"]
    pred_embs_l10 = out["pred_embs_l10"]

    # Compute individual loss terms
    # 1. L_Desc10
    l_d10 = compute_weighted_aux_cosine_loss(pred_embs_l10, tgt_embs, has_emb, w_b)

    # 2. L_PriorMSE
    l_pri = F.mse_loss(pred_mm, y_inloop)

    # 3. L_ITC
    mm_norm = F.normalize(mm_proj, dim=-1)
    l_itc = (1.0 - (mm_norm * text_feat_fixed).sum(dim=-1)).mean()

    # 4. L_Cos128
    v_qf_live = F.normalize(mm_mean, dim=-1)
    _, _, _, _, _, y_cos_live = meta_net(tp_b, v_qf_live)
    l_cos = F.mse_loss(y_cos_live, y_inloop)

    losses = {
        "Desc10": l_d10,
        "PriorMSE": l_pri,
        "ITC": l_itc,
        "Cos128": l_cos,
    }

    print("\nLoss Values (Unweighted):")
    for name, val in losses.items():
        print(f"  L_{name:<10}: {val.item():.6f}")

    print("\nComputing unweighted gradient norms w.r.t. query_tokens Q [1, 32, 768]:")
    grad_norms = {}
    for name, l_val in losses.items():
        grad = torch.autograd.grad(l_val, model.model.query_tokens, retain_graph=True)[0]
        norm = torch.norm(grad).item()
        grad_norms[name] = norm
        print(f"  ||nabla_Q L_{name:<10}||_2 = {norm:.6f}")

    # Standard / historical weight configs:
    configs = [
        ("Config A (Council Script 4-Loss)", {"Desc10": 1.00, "PriorMSE": 0.40, "ITC": 0.20, "Cos128": 0.15}),
        ("Config B (Equal Parity Candidate)", {"Desc10": 1.00, "PriorMSE": 1.00, "ITC": 0.50, "Cos128": 0.10}),
        ("Config C (Pruned 3-Loss Locked)", {"Desc10": 1.00, "PriorMSE": 0.40, "ITC": 0.00, "Cos128": 0.15}),
        ("Config D (Pruned 2-Loss Zero-Drift)", {"Desc10": 1.00, "PriorMSE": 0.40, "ITC": 0.00, "Cos128": 0.00}),
    ]

    for cfg_name, weights in configs:
        print(f"\n--- {cfg_name} ---")
        eff_norms = {}
        for name, w in weights.items():
            eff = w * grad_norms[name]
            eff_norms[name] = eff
            print(f"  w_{name:<10} = {w:.2f}  ==> Effective ||w_k * nabla_Q L_k||_2 = {eff:.6f}")
        total_eff = sum(eff_norms.values())
        print("  Gradient Share (%):")
        for name, eff in eff_norms.items():
            share = (eff / (total_eff + 1e-12)) * 100
            print(f"    {name:<10}: {share:.2f}%")


if __name__ == "__main__":
    main()
