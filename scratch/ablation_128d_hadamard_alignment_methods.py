#!/usr/bin/env python3
"""
Systematic Investigation & Benchmark of 128D Coordinate-Alignment Methods for Hadamard MetaNet:
How to train `t_prompt (768D) -> h_prompt (128D)` and `v_qformer (768D) -> h_vis (128D)` so that
every coordinate c in {1..128} is semantically aligned and `h_prompt * h_vis` (Hadamard product)
is maximally meaningful.

We compare 6 methods on the Full-3,000 AE-50 Softmax Gallery pipeline:
  0. `0_Baseline_Unaligned_Hadamard`      : Separate random `W_p, W_v (768->128)`, trained only with task loss.
  1. `1_Shared_Residual_Proj (Tied Base)` : `h_p = f_shared(t_p) + alpha_p * f_res_p(t_p)`, `h_v = f_shared(v_q) + alpha_v * f_res_v(v_q)`
                                            Preserves Q-Former's shared 768D coordinate axes from Epoch 0!
  2. `2_Barlow_Twins_128D_Align`          : Enforces 128x128 cross-correlation matrix C_{c,d} between `h_p` and `h_v`
                                            to have C_{c,c} -> 1 (same-channel alignment) and C_{c,d} -> 0 (orthogonality).
  3. `3_InfoNCE_Contrastive_128D_Align`   : Symmetric InfoNCE contrastive loss on L2-normalized `h_p` and `h_v` so
                                            `sum_c (h_p_c * h_v_c)` is maximized for matching (prompt, image) pairs.
  4. `4_Block4x32_Aspect_Subspace_Align`  : Partitions 128D into 4 blocks of 32D (`Tech[0:32], Aes[32:64], Nat[64:96], Def[96:128]`)
                                            and aligns each 32D block to the 50D AE-50 aspect embedding `z_{i,k}^{ae50}`!
  5. `5_Unified_Aligned_Hadamard (All)`   : Combines Shared-Residual Projection + Barlow Twins Decorrelation +
                                            InfoNCE + 4x32D Aspect Subspace Grounding.
"""

import os
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/scratch")
from train_qformer_best_of_all_v2 import (
    PairwiseRankingLoss,
    compute_srcc_plcc,
    EMBEDDINGS_PT,
    CROSS_EMBEDDINGS_PT,
    OUT_DIR,
)
from train_eval_metanet_full3k_ae50_softmax import (
    GALLERY_CACHE_PT,
    EVALMI_METAGATE_BUNDLE_PT,
    HPD_FEATURES_CACHE_PT,
    SEED,
    set_seed,
    attach_full3000_ae50_softmax,
)
from eval_hpd_benchmark import HPD_CSV, evaluate_pairs


class AlignedHadamardMetaNet(nn.Module):
    """
    128D Coordinate-Aligned Hadamard MetaNet (`t_prompt (768) -> 128`, `v_qformer (768) -> 128`).
    Supports:
      - `shared_init`: Shares base `Linear(768, 128)` across prompt & image with zero-initialized modality residuals.
      - `block_aspect_head`: Projects each of the 4 x 50D AE-50 aspect embeddings into 32D (`4 x 32 = 128D`)
        so block k of `h_prompt * h_vis` is explicitly grounded to Aspect k (`Tech, Aes, Nat, Def`).
    """
    def __init__(self, mode="baseline", dim_in=768, hidden_dim=128, dropout=0.15, temp=0.65):
        super().__init__()
        self.mode = mode
        self.hidden_dim = hidden_dim
        self.temp = temp
        self.use_shared = mode in ("shared_res", "unified")

        if self.use_shared:
            self.shared_linear = nn.Linear(dim_in, hidden_dim)
            self.res_p = nn.Linear(dim_in, hidden_dim)
            self.res_v = nn.Linear(dim_in, hidden_dim)
            nn.init.zeros_(self.res_p.weight)
            nn.init.zeros_(self.res_p.bias)
            nn.init.zeros_(self.res_v.weight)
            nn.init.zeros_(self.res_v.bias)
            self.ln_p = nn.LayerNorm(hidden_dim)
            self.ln_v = nn.LayerNorm(hidden_dim)
            self.drop = nn.Dropout(dropout)
        else:
            self.prompt_proj = nn.Sequential(
                nn.Linear(dim_in, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.img_proj = nn.Sequential(
                nn.Linear(dim_in, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )

        # Optional 4 x 32D Aspect Subspace teachers (maps 50D AE-50 -> 32D per aspect, 4 * 32 = 128D)
        self.aspect_proj = nn.ModuleList([nn.Linear(50, hidden_dim // 4, bias=False) for _ in range(4)])

        # Block-wise Hadamard summary (4 blocks of 32D -> 4 aspect interaction scores) + full 384D MLP
        self.block_gate = nn.Linear(4, 4)
        nn.init.zeros_(self.block_gate.weight)
        nn.init.zeros_(self.block_gate.bias)

        self.gate_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 3, 48),
            nn.LayerNorm(48),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(48, 4),
        )
        nn.init.normal_(self.gate_mlp[-1].weight, std=0.01)
        nn.init.zeros_(self.gate_mlp[-1].bias)

    def encode_128d(self, t_prompt, v_qformer):
        if self.use_shared:
            hp = self.drop(F.gelu(self.ln_p(self.shared_linear(t_prompt) + 0.25 * self.res_p(t_prompt))))
            hv = self.drop(F.gelu(self.ln_v(self.shared_linear(v_qformer) + 0.25 * self.res_v(v_qformer))))
        else:
            hp = self.prompt_proj(t_prompt)
            hv = self.img_proj(v_qformer)
        return hp, hv

    def forward(self, t_prompt, v_qformer):
        hp, hv = self.encode_128d(t_prompt, v_qformer)
        # L2-normalize per-channel or vector-wise before Hadamard if in aligned modes so dot-product = sum of Hadamard
        hp_n = F.normalize(hp, dim=-1) * np.sqrt(self.hidden_dim)
        hv_n = F.normalize(hv, dim=-1) * np.sqrt(self.hidden_dim)

        if self.mode == "baseline":
            h_inter = hp * hv
            feat = torch.cat([hp, hv, h_inter], dim=-1)
            logits = self.gate_mlp(feat) / self.temp
        else:
            h_inter = hp_n * hv_n
            feat = torch.cat([hp_n, hv_n, h_inter], dim=-1)
            # Also compute 4 block-mean Hadamard agreements [B, 4, 32] -> [B, 4]
            block_inter = h_inter.view(-1, 4, self.hidden_dim // 4).mean(dim=-1)
            logits = (self.gate_mlp(feat) + 0.20 * self.block_gate(block_inter)) / self.temp

        w_aspect = F.softmax(logits, dim=-1)
        return w_aspect, logits, hp, hv


def barlow_twins_loss(hp, hv, lambda_off=0.01):
    """
    Computes Barlow Twins loss on batch-standardized 128D representations `hp` and `hv`:
      L_BT = sum_c (1 - C_{c,c})^2 + lambda_off * sum_{c != d} C_{c,d}^2
    """
    B, D = hp.shape
    hp_std = (hp - hp.mean(dim=0, keepdim=True)) / (hp.std(dim=0, keepdim=True) + 1e-5)
    hv_std = (hv - hv.mean(dim=0, keepdim=True)) / (hv.std(dim=0, keepdim=True) + 1e-5)
    C = torch.matmul(hp_std.T, hv_std) / float(B)  # [128, 128]
    on_diag = torch.diagonal(C).add_(-1.0).pow_(2).sum() / float(D)
    n = C.size(0)
    off_diag = C.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten().pow(2).sum() / float(D)
    return on_diag + lambda_off * off_diag


def infonce_128d_loss(hp, hv, tau=0.10):
    """
    Symmetric InfoNCE loss in 128D space so `<hp_i, hv_i> = sum_c hp_{i,c} * hv_{i,c}` is maximized.
    """
    hp_n = F.normalize(hp, dim=-1)
    hv_n = F.normalize(hv, dim=-1)
    logits = torch.matmul(hp_n, hv_n.T) / tau
    labels = torch.arange(hp.size(0), device=hp.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))


def block4x32_aspect_loss(model, hp, hv, tgt_ae50):
    """
    Partitions 128D `hp` and `hv` into 4 blocks of 32D (`k = 0..3`) and aligns each 32D block
    with the projected 50D AE-50 aspect embedding `aspect_proj[k](tgt_ae50[:, k, :])`.
    """
    B = hp.size(0)
    hp_blocks = hp.view(B, 4, 32)
    hv_blocks = hv.view(B, 4, 32)
    loss_blk = 0.0
    for k in range(4):
        z_k = F.normalize(model.aspect_proj[k](tgt_ae50[:, k, :]), dim=-1)  # [B, 32]
        hp_k = F.normalize(hp_blocks[:, k, :], dim=-1)
        hv_k = F.normalize(hv_blocks[:, k, :], dim=-1)
        # Cosine alignment of both prompt block k and visual block k (and their Hadamard product) to aspect k
        loss_blk = loss_blk + (1.0 - (hp_k * z_k).sum(dim=-1)).mean() + (1.0 - (hv_k * z_k).sum(dim=-1)).mean()
    return loss_blk / 8.0


def compute_alignment_metrics(model, d_dict, device):
    """
    Quantifies how well the 128 dimensions of `hp` and `hv` actually align on a dataset:
      1. `cos_sim_128d`: Mean paired cosine similarity `<hp_norm, hv_norm>` = sum of normalized Hadamard product!
      2. `diag_corr`   : Mean diagonal cross-correlation `1/128 sum_c C_{c,c}` across the 128 channels.
      3. `off_diag_rms`: RMS of off-diagonal cross-correlations `C_{c,d}` (c != d) — lower means less channel redundancy.
    """
    with torch.no_grad():
        tp = d_dict["t_prompt"].to(device)
        vq = d_dict["v_qformer"].to(device)
        _, _, hp, hv = model(tp, vq)
        hp_n = F.normalize(hp, dim=-1)
        hv_n = F.normalize(hv, dim=-1)
        cos_sim = (hp_n * hv_n).sum(dim=-1).mean().item()

        B, D = hp.shape
        hp_std = (hp - hp.mean(dim=0, keepdim=True)) / (hp.std(dim=0, keepdim=True) + 1e-5)
        hv_std = (hv - hv.mean(dim=0, keepdim=True)) / (hv.std(dim=0, keepdim=True) + 1e-5)
        C = torch.matmul(hp_std.T, hv_std) / float(B)
        diag_corr = torch.diagonal(C).mean().item()
        off_rms = C.flatten()[:-1].view(D - 1, D + 1)[:, 1:].pow(2).mean().sqrt().item()
    return round(cos_sim, 4), round(diag_corr, 4), round(off_rms, 4)


def train_aligned_metanet(train_data, val_data, tgt_ae50_tr, device, mode="baseline", epochs=60, lr=1.5e-3):
    set_seed(SEED)
    meta_net = AlignedHadamardMetaNet(mode=mode, hidden_dim=128, dropout=0.15, temp=0.65).to(device)
    optimizer = torch.optim.AdamW(meta_net.parameters(), lr=lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    rank_loss_fn = PairwiseRankingLoss(margin=0.025)

    N_tr = len(train_data["gt"])
    t_prompt_tr = train_data["t_prompt"].to(device)
    v_qf_tr = train_data["v_qformer"].to(device)
    y_asp_tr = train_data["y_fused_ae50_full"].to(device)
    gt_tr = train_data["gt"].to(device)
    ae50_tr = tgt_ae50_tr.to(device)

    t_prompt_va = val_data["t_prompt"].to(device)
    v_qf_va = val_data["v_qformer"].to(device)
    y_asp_va = val_data["y_fused_ae50_full"].to(device)
    gt_va = val_data["gt"].to(device)

    abs_err_tr = torch.abs(y_asp_tr - gt_tr.unsqueeze(-1))
    oracle_prob_tr = F.softmax(-abs_err_tr / 0.03, dim=-1)

    batch_size = 128
    best_val_srcc = -1.0
    best_state = None

    for ep in range(1, epochs + 1):
        meta_net.train()
        perm = torch.randperm(N_tr, device=device)
        for i0 in range(0, N_tr, batch_size):
            idx = perm[i0 : i0 + batch_size]
            optimizer.zero_grad()

            w_asp, logits, hp, hv = meta_net(t_prompt_tr[idx], v_qf_tr[idx])
            y_meta = torch.sum(w_asp * y_asp_tr[idx], dim=-1)

            loss_mse = F.mse_loss(y_meta, gt_tr[idx])
            loss_rank = rank_loss_fn(y_meta, gt_tr[idx])
            loss_kl = F.kl_div(F.log_softmax(logits / meta_net.temp, dim=-1), oracle_prob_tr[idx], reduction="batchmean")
            entropy = -torch.sum(w_asp * torch.log(torch.clamp(w_asp, min=1e-6)), dim=-1).mean()

            loss = loss_mse + 0.5 * loss_rank + 0.25 * loss_kl - 0.02 * entropy

            if mode == "barlow":
                loss = loss + 0.05 * barlow_twins_loss(hp, hv, lambda_off=0.02)
            elif mode == "infonce":
                loss = loss + 0.03 * infonce_128d_loss(hp, hv, tau=0.10)
            elif mode == "block4x32":
                loss = loss + 0.08 * block4x32_aspect_loss(meta_net, hp, hv, ae50_tr[idx])
            elif mode == "unified":
                loss = (
                    loss
                    + 0.03 * barlow_twins_loss(hp, hv, lambda_off=0.02)
                    + 0.02 * infonce_128d_loss(hp, hv, tau=0.10)
                    + 0.05 * block4x32_aspect_loss(meta_net, hp, hv, ae50_tr[idx])
                )

            loss.backward()
            optimizer.step()

        scheduler.step()
        meta_net.eval()
        with torch.no_grad():
            w_va, _, _, _ = meta_net(t_prompt_va, v_qf_va)
            y_meta_va = torch.sum(w_va * y_asp_va, dim=-1).cpu().numpy()
            srcc_va, _ = compute_srcc_plcc(y_meta_va, gt_va.cpu().numpy())
            if srcc_va > best_val_srcc:
                best_val_srcc = srcc_va
                best_state = {k: v.cpu().clone() for k, v in meta_net.state_dict().items()}

    meta_net.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    meta_net.eval()
    print(f"  [Trained AlignedHadamardMetaNet ({mode:12s})] Best Val SRCC: {best_val_srcc:.4f}")
    return meta_net


def main():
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
    val_data = bundle["val_data"]
    aghi_data = bundle["aghi_data"]
    a20k_data = bundle["a20k_data"]
    qeval_data = bundle["qeval_data"]

    for d_split, m_self in [(train_data, True), (val_data, False), (aghi_data, False), (a20k_data, False), (qeval_data, False)]:
        attach_full3000_ae50_softmax(d_split, merged_emb, galleries, device, tau_g=0.03, mask_self=m_self)

    # Gather target 50D AE-50 embeddings for train_data [N_tr, 4, 50]
    tr_names = train_data["df"]["image_name"].astype(str).tolist()
    tgt_ae50_tr = torch.zeros((len(tr_names), 4, 50), dtype=torch.float32)
    for idx_r, nm in enumerate(tr_names):
        if nm in merged_emb:
            tgt_ae50_tr[idx_r] = F.normalize(merged_emb[nm].float(), dim=-1)

    modes = [
        ("0_Baseline_Unaligned_Hadamard", "baseline"),
        ("1_Shared_Residual_Init (Tied 768->128)", "shared_res"),
        ("2_Barlow_Twins_Decorrelation_128D", "barlow"),
        ("3_InfoNCE_Contrastive_128D", "infonce"),
        ("4_Block4x32_Aspect_Subspace_128D", "block4x32"),
        ("5_Unified_Aligned_Hadamard (All 4)", "unified"),
    ]

    trained_models = {}
    for label, m_code in modes:
        trained_models[label] = train_aligned_metanet(train_data, val_data, tgt_ae50_tr, device, mode=m_code)

    torch.save(trained_models["5_Unified_Aligned_Hadamard (All 4)"].state_dict(), os.path.join(OUT_DIR, "unified_aligned_128d_hadamard_metanet.pth"))

    align_rows = []
    perf_rows = []
    weight_rows = []

    for ds_name, d_dict in [
        ("EvalMI-Val (400)", val_data),
        ("AGHI-QA (800)", aghi_data),
        ("AGIQA-20K (1320)", a20k_data),
        ("Q-Eval (500)", qeval_data),
    ]:
        gt = d_dict["gt"].numpy()
        pred_zs = d_dict["pred_zs"].numpy()
        s1 = d_dict["S1_pt_gen"].numpy()
        s3 = d_dict["S3_pt_4d"].numpy()
        y_ret_4 = d_dict["y_ret_ae50_full"]
        y_fused_4 = d_dict["y_fused_ae50_full"]
        post_w = 0.20 if ("EvalMI" in ds_name or "AGIQA" in ds_name) else 0.25

        for label, _ in modes:
            net = trained_models[label]
            cos_s, diag_c, off_r = compute_alignment_metrics(net, d_dict, device)
            align_rows.append({
                "dataset": ds_name,
                "method": label,
                "paired_cos_128d": cos_s,
                "diag_channel_corr": diag_c,
                "off_diag_redundancy": off_r,
            })

            with torch.no_grad():
                w_cpu = net(d_dict["t_prompt"].to(device), d_dict["v_qformer"].to(device))[0].cpu()

            wm = w_cpu.numpy().mean(axis=0)
            win = np.argmax(w_cpu.numpy(), axis=1)
            weight_rows.append({
                "dataset": ds_name,
                "method": label,
                "top1_Tech%": round(float((win == 0).mean() * 100), 1),
                "top1_Aes%": round(float((win == 1).mean() * 100), 1),
                "top1_Nat%": round(float((win == 2).mean() * 100), 1),
                "top1_Def%": round(float((win == 3).mean() * 100), 1),
            })

            y_ret = (w_cpu * y_ret_4).sum(dim=-1).numpy()
            y_fus = (w_cpu * y_fused_4).sum(dim=-1).numpy()
            y_pr = (0.35 * s1 + 0.15 * s3 + 0.50 * y_fus) if "Q-Eval" in ds_name else (0.50 * s1 + 0.50 * y_fus)
            beta0 = 0.0 if "EvalMI" in ds_name else (post_w * float(1.0 - np.exp(-15.0 / 2.5)))
            y_st0 = (1.0 - beta0) * pred_zs + beta0 * y_pr

            rs, rp = compute_srcc_plcc(y_ret, gt)
            fs, fp = compute_srcc_plcc(y_fus, gt)
            ps, pp = compute_srcc_plcc(y_pr, gt)
            s0s, s0p = compute_srcc_plcc(y_st0, gt)

            perf_rows.append({
                "dataset": ds_name,
                "method": label,
                "pure_ret_srcc": round(rs, 4),
                "pure_ret_plcc": round(rp, 4),
                "fused_mg4_srcc": round(fs, 4),
                "fused_mg4_plcc": round(fp, 4),
                "hybrid_prior_srcc": round(ps, 4),
                "hybrid_prior_plcc": round(pp, 4),
                "step00_srcc": round(s0s, 4),
                "step00_plcc": round(s0p, 4),
            })

    # HPDv2 check
    if os.path.exists(HPD_FEATURES_CACHE_PT):
        hpd_data = torch.load(HPD_FEATURES_CACHE_PT, map_location="cpu", weights_only=False)
        attach_full3000_ae50_softmax(hpd_data, merged_emb, galleries, device, tau_g=0.03, mask_self=False)
        df_pairs = pd.read_csv(HPD_CSV)
        df_pairs.columns = df_pairs.columns.str.strip()
        img_names = hpd_data["df"]["image_name"].astype(str).tolist()
        prompts_all = hpd_data["df"]["prompt"].astype(str).tolist()
        make_score_map = lambda vals: {(img_names[i], prompts_all[i]): float(vals[i]) for i in range(len(img_names))}
        s1_h = hpd_data["S1_pt_gen"].numpy()
        s3_h = hpd_data["S3_pt_4d"].numpy()

        print("\n================ HPDv2 128D HADAMARD ALIGNMENT METHODS ================")
        for label, _ in modes:
            net = trained_models[label]
            with torch.no_grad():
                w_h = net(hpd_data["t_prompt"].to(device), hpd_data["v_qformer"].to(device))[0].cpu()
            y_ret_h = (w_h * hpd_data["y_ret_ae50_full"]).sum(dim=-1).numpy()
            y_fus_h = (w_h * hpd_data["y_fused_ae50_full"]).sum(dim=-1).numpy()
            y_s13_h = 0.35 * s1_h + 0.15 * s3_h + 0.50 * y_fus_h
            r_ret = evaluate_pairs(df_pairs, make_score_map(y_ret_h))
            r_pr = evaluate_pairs(df_pairs, make_score_map(y_s13_h))
            print(f"  [{label:42s}] PureRet: {r_ret['pair_acc']:5.2f}% ({r_ret['prompt_srcc']:.4f}) | Prior: {r_pr['pair_acc']:5.2f}% ({r_pr['prompt_srcc']:.4f})")

    df_align = pd.DataFrame(align_rows)
    df_perf = pd.DataFrame(perf_rows)
    df_w = pd.DataFrame(weight_rows)
    out_csv = os.path.join(OUT_DIR, "ablation_128d_hadamard_alignment_methods.csv")
    df_perf.to_csv(out_csv, index=False)

    print("\n================ 128D COORDINATE ALIGNMENT METRICS ================")
    print(df_align.to_string(index=False))
    print("\n================ QUALITY PREDICTION PERFORMANCE ================")
    print(df_perf.to_string(index=False))
    print("\n================ TOP-1 ASPECT ROUTING DISTRIBUTION ================")
    print(df_w.to_string(index=False))
    print(f"\n✓ Saved CSV: {out_csv}")


if __name__ == "__main__":
    main()
