#!/home/ovais/miniconda/envs/qwen_vl/bin/python
"""
4-Quartile MOS Classification Head + TENT (Test-Time Entropy Minimization) Benchmark:
  Step 1: Partitions EvalMI-Train (N=2,994) into 4 equal-frequency MOS quartiles:
            - Class 0: 0 - 25th percentile
            - Class 1: 25 - 50th percentile
            - Class 2: 50 - 75th percentile
            - Class 3: 75 - 100th percentile (Top 25%)
          Trains a 4-class classification head `QuartileClassifierHead(768 -> 256 -> 4)` on frozen
          Q-Former Layer-12 `mean_ln(mm_mean)` features.
  Step 2: Evaluates TENT (Wang et al., ICLR 2021) across N = 800 per dataset:
            1. AGIQA-3K (800) [PT1 + Llama-11B]
            2. AGHI-QA (800)
            3. Q-Eval (800)
            4. HPDv2 (800)
          Comparing:
            - T1_Pure_TENT_QueryOnly      : Conditional Entropy Minimization H(p_i), Query-Only
            - T2_Pure_TENT_LayerNorm      : Classic TENT H(p_i) on Q-Former LayerNorms
            - T3_TENT_IM_QueryOnly        : H(p_i) - 1.0 * H(p_bar) (Anti-Collapse InfoMax), Query-Only
            - T4_TENT_IM_LayerNorm        : H(p_i) - 1.0 * H(p_bar), LayerNorm-Only
            - T5_MARQ_Plus_TENT_IM        : 4-Loss MARQ-TTA + 0.15 * L_TENT-IM (Query-Only)
"""

import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import sys
import time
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
from train_eval_4aspect_metagate import load_per_aspect_desc_df
from train_eval_metanet_full3k_ae50_softmax import (
    GALLERY_CACHE_PT,
    EVALMI_METAGATE_BUNDLE_PT,
    HPD_FEATURES_CACHE_PT,
    SEED,
    set_seed,
)
from eval_hpd_benchmark import HPD_CSV, evaluate_pairs
from eval_balanced_800_all_datasets import (
    QEVAL_FULL_CACHE_PT,
    subsample_cached_data_dict,
    prepare_hpd_800_split,
)
from ablation_clean_384d_unshared_metanet import CleanMetaNet
from run_pipeline_a_sequential_l10only_meanpool import (
    L10OnlyMeanPoolQFormer,
    pretokenize_split_batches,
    compute_weighted_aux_cosine_loss,
)
from run_clean_constant_beta_pureret_no_ycos_384d_tta import extract_stage1_features_pureret
from run_clean_constant_beta_pureret_with_ycos_384d_tta import ALPHA_COS
from run_a3k_and_pku_800_marq_tta import build_data_dict

TENT_METHODS = (
    "T1_Pure_TENT_QueryOnly",
    "T2_Pure_TENT_LayerNorm",
    "T3_TENT_IM_QueryOnly",
    "T4_TENT_IM_LayerNorm",
    "T5_MARQ_Plus_TENT_IM",
)


class QuartileClassifierHead(nn.Module):
    def __init__(self, in_dim=768, hidden_dim=256, num_classes=4, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x):
        return self.net(x)


@torch.no_grad()
def extract_h_mean_ln(model, tok_batches, N, device):
    feats = torch.zeros((N, 768), dtype=torch.float32)
    for b in tok_batches:
        idxs = b["idxs"]
        img_emb = b["img_emb"].to(device, dtype=torch.float32, non_blocking=True)
        input_ids = b["input_ids"].to(device, non_blocking=True)
        mm_mask = b["mm_mask"].to(device, non_blocking=True)
        out = model.forward_cached_batch(img_emb, input_ids, mm_mask, need_l10=False, need_itc=False)
        h_ln = model.mean_ln(out["mm_mean"]).cpu()
        feats[idxs] = h_ln
    return feats


def mos_to_quartile_labels(gt_np, q25, q50, q75):
    labels = np.zeros(len(gt_np), dtype=np.int64)
    labels[(gt_np > q25) & (gt_np <= q50)] = 1
    labels[(gt_np > q50) & (gt_np <= q75)] = 2
    labels[gt_np > q75] = 3
    return labels


def train_quartile_classifier(model, train_data, val_data, device, epochs=60, lr=1e-3):
    set_seed(SEED)
    tok_tr = pretokenize_split_batches(model, train_data)
    tok_va = pretokenize_split_batches(model, val_data)

    X_tr = extract_h_mean_ln(model, tok_tr, len(train_data["gt"]), device).to(device)
    X_va = extract_h_mean_ln(model, tok_va, len(val_data["gt"]), device).to(device)

    gt_tr_np = train_data["gt"].numpy()
    gt_va_np = val_data["gt"].numpy()

    q25, q50, q75 = np.percentile(gt_tr_np, [25, 50, 75])
    y_tr_cls = torch.from_numpy(mos_to_quartile_labels(gt_tr_np, q25, q50, q75)).long().to(device)
    y_va_cls = torch.from_numpy(mos_to_quartile_labels(gt_va_np, q25, q50, q75)).long().to(device)

    centroids = torch.tensor(
        [float(gt_tr_np[y_tr_cls.cpu().numpy() == c].mean()) for c in range(4)],
        dtype=torch.float32,
        device=device,
    )
    print(
        f"   EvalMI-Train MOS Quartiles: Q25={q25:.4f}, Q50={q50:.4f}, Q75={q75:.4f} | "
        f"Bin Centroids={np.round(centroids.cpu().numpy(), 4)}",
        flush=True,
    )

    cls_head = QuartileClassifierHead(in_dim=768, hidden_dim=256, num_classes=4, dropout=0.1).to(device)
    opt = torch.optim.AdamW(cls_head.parameters(), lr=lr, weight_decay=1e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    ce_fn = nn.CrossEntropyLoss()

    best_score = -1e9
    best_state = None
    best_stats = {}
    N_tr = len(gt_tr_np)
    bs = 128

    for ep in range(1, epochs + 1):
        cls_head.train()
        perm = torch.randperm(N_tr, device=device)
        for i0 in range(0, N_tr, bs):
            idx = perm[i0 : i0 + bs]
            opt.zero_grad()
            logits = cls_head(X_tr[idx])
            loss = ce_fn(logits, y_tr_cls[idx])
            loss.backward()
            opt.step()
        sch.step()

        cls_head.eval()
        with torch.no_grad():
            logits_va = cls_head(X_va)
            probs_va = F.softmax(logits_va, dim=-1)
            acc_va = float((logits_va.argmax(dim=-1) == y_va_cls).float().mean().item() * 100.0)
            exp_mos_va = (probs_va * centroids.unsqueeze(0)).sum(dim=-1).cpu().numpy()
            srcc_va, plcc_va = compute_srcc_plcc(exp_mos_va, gt_va_np)
            score = srcc_va + 0.01 * acc_va
            if score > best_score:
                best_score = score
                best_state = {k: v.cpu().clone() for k, v in cls_head.state_dict().items()}
                best_stats = {"acc": acc_va, "srcc": srcc_va, "plcc": plcc_va, "ep": ep}

    cls_head.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    cls_head.eval()
    for p in cls_head.parameters():
        p.requires_grad_(False)

    print(
        f"  ✓ Trained 4-Quartile Classifier (Best Ep {best_stats['ep']}): "
        f"Val 4-Class Acc = {best_stats['acc']:.2f}% | Expected-Quartile SRCC/PLCC = {best_stats['srcc']:.4f}/{best_stats['plcc']:.4f}",
        flush=True,
    )
    return cls_head, centroids, (q25, q50, q75)


def compute_tent_loss(logits, im_weight=0.0):
    probs = F.softmax(logits, dim=-1)
    eps = 1e-8
    ent_sample = -(probs * torch.log(probs + eps)).sum(dim=-1).mean()
    if im_weight > 0.0:
        mean_probs = probs.mean(dim=0)
        ent_batch = -(mean_probs * torch.log(mean_probs + eps)).sum()
        return ent_sample - im_weight * ent_batch
    return ent_sample


def run_tent_25step_tta(model, cls_head, centroids, meta_net, d_dict, tok_batches, w_cpu, y_prior_np, device, method_name, lr=1e-3):
    max_step = 25
    for p in meta_net.parameters():
        p.requires_grad_(False)
    meta_net.eval()
    for p in cls_head.parameters():
        p.requires_grad_(False)
    cls_head.eval()

    for p in model.parameters():
        p.requires_grad_(False)

    use_ln = "LayerNorm" in method_name
    tta_params = []
    if use_ln:
        for m in model.model.Qformer.modules():
            if isinstance(m, nn.LayerNorm):
                for p in m.parameters():
                    p.requires_grad_(True)
                    tta_params.append(p)
        for p in model.mean_ln.parameters():
            p.requires_grad_(True)
            tta_params.append(p)
    else:
        model.model.query_tokens.requires_grad_(True)
        tta_params.append(model.model.query_tokens)

    model.eval()
    q_snap = model.model.query_tokens.detach().clone()
    ln_snap = {name: p.detach().clone() for name, p in model.named_parameters() if p.requires_grad}

    pure_by_step = {s: [] for s in range(1, max_step + 1)}
    cls_by_step = {s: [] for s in range(1, max_step + 1)}
    t_prompt_all = d_dict["t_prompt"]
    y_inloop_t = torch.from_numpy(y_prior_np).float()

    need_marq = (method_name == "T5_MARQ_Plus_TENT_IM")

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
                img_emb, input_ids, mm_mask, need_l10=need_marq, need_itc=need_marq
            )
            pred_mm = out["pred_mm"]
            mm_mean = out["mm_mean"]
            h_mean_ln = model.mean_ln(mm_mean)
            logits_cls = cls_head(h_mean_ln)
            probs_cls = F.softmax(logits_cls, dim=-1)
            pred_cls_mos = (probs_cls * centroids.unsqueeze(0)).sum(dim=-1)

            if (s - 1) >= 1:
                pure_by_step[s - 1].append(pred_mm.detach().cpu())
                cls_by_step[s - 1].append(pred_cls_mos.detach().cpu())

            if method_name in ("T1_Pure_TENT_QueryOnly", "T2_Pure_TENT_LayerNorm"):
                loss = compute_tent_loss(logits_cls, im_weight=0.0)
            elif method_name in ("T3_TENT_IM_QueryOnly", "T4_TENT_IM_LayerNorm"):
                loss = compute_tent_loss(logits_cls, im_weight=1.0)
            elif method_name == "T5_MARQ_Plus_TENT_IM":
                mm_proj = out["mm_proj"]
                pred_l10 = out["pred_embs_l10"]
                loss_d10 = compute_weighted_aux_cosine_loss(pred_l10, tgt_embs, has_emb, w_b)
                mm_norm = F.normalize(mm_proj, dim=-1)
                loss_itc = (1.0 - (mm_norm * text_feat_fixed).sum(dim=-1)).mean()
                loss_pri = F.mse_loss(pred_mm, y_inloop.detach())
                v_qf_live = F.normalize(mm_mean, dim=-1)
                _, _, _, _, _, y_cos_live = meta_net(tp_b, v_qf_live)
                loss_cos = F.mse_loss(y_cos_live, y_inloop.detach())
                loss_tent = compute_tent_loss(logits_cls, im_weight=1.0)
                loss = (
                    1.00 * loss_d10
                    + 0.20 * loss_itc
                    + 0.40 * loss_pri
                    + 0.15 * loss_cos
                    + 0.15 * loss_tent
                )

            loss.backward()
            optimizer.step()

        with torch.no_grad():
            out_end = model.forward_cached_batch(
                img_emb, input_ids, mm_mask, need_l10=False, need_itc=False
            )
            h_ln_end = model.mean_ln(out_end["mm_mean"])
            probs_end = F.softmax(cls_head(h_ln_end), dim=-1)
            pred_cls_end = (probs_end * centroids.unsqueeze(0)).sum(dim=-1)

            pure_by_step[max_step].append(out_end["pred_mm"].cpu())
            cls_by_step[max_step].append(pred_cls_end.cpu())

            model.model.query_tokens.copy_(q_snap)
            for name, p in model.named_parameters():
                if name in ln_snap:
                    p.copy_(ln_snap[name])

    pure_np = {s: torch.cat(pure_by_step[s]).numpy() for s in range(1, max_step + 1)}
    cls_np = {s: torch.cat(cls_by_step[s]).numpy() for s in range(1, max_step + 1)}
    return pure_np, cls_np


def main():
    t0 = time.time()
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}", flush=True)

    # Load Q-Former on CPU first, strip heavy ViT, then move to GPU to save 4GB VRAM!
    qf_seq_ckpt = os.path.join(OUT_DIR, "qformer_l10only_meanpool_seq.pth")
    model = L10OnlyMeanPoolQFormer(device="cpu", tap_deep=10).to(device)
    model.device = device
    model.load_state_dict(torch.load(qf_seq_ckpt, map_location=device, weights_only=False))
    model.eval()

    meta_ckpt = os.path.join(OUT_DIR, "metanet_clean_pureret_with_ycos_384d.pth")
    meta_net = CleanMetaNet(use_shared=False, use_cos_in_gate=False, hidden_dim=128, dropout=0.15, temp=0.65).to(device)
    meta_net.load_state_dict(torch.load(meta_ckpt, map_location=device, weights_only=False))
    meta_net.eval()

    bundle = torch.load(EVALMI_METAGATE_BUNDLE_PT, map_location="cpu", weights_only=False)
    train_data = bundle["train_data"]
    val_400 = bundle["val_data"]
    d_aghi = bundle["aghi_data"]

    print("\n[Step 1] Training 4-Quartile MOS Classification Head on EvalMI-Train...", flush=True)
    cls_head, centroids, (q25, q50, q75) = train_quartile_classifier(
        model, train_data, val_400, device, epochs=60, lr=1e-3
    )

    # Load remaining OOD splits
    a3k_dir = "/home/ovais/QFormer_IQA_TTA/dataset/a3k_800"
    a3k_pt1_csv = os.path.join(a3k_dir, "a3k_800_PT1_normalized.csv")
    a3k_4desc_csv = "/home/ovais/QFormer_IQA_TTA/checkpoints/cross_dataset_4desc/A3K_800_4desc.csv"
    df_a3k = pd.read_csv(a3k_pt1_csv)
    df_a3k["gen_answer"] = df_a3k["pt1_gen_answer"]
    df_a3k = load_per_aspect_desc_df(df_a3k, a3k_4desc_csv)
    a3k_emb = torch.load(os.path.join(a3k_dir, "a3k_800_ae50_embeddings.pt"), map_location="cpu", weights_only=False)
    d_a3k = build_data_dict(df_a3k, os.path.join(a3k_dir, "images"), os.path.join(a3k_dir, "a3k_800_vit_cache.pt"), a3k_emb, device)

    qeval_full = torch.load(QEVAL_FULL_CACHE_PT, map_location="cpu", weights_only=False)
    rng_qe = np.random.default_rng(SEED)
    qe_idx = np.sort(rng_qe.choice(len(qeval_full["df"]), size=800, replace=False))
    d_qeval = subsample_cached_data_dict(qeval_full, qe_idx, batch_size=64)

    hpd_full = torch.load(HPD_FEATURES_CACHE_PT, map_location="cpu", weights_only=False)
    df_pairs_full = pd.read_csv(HPD_CSV)
    df_pairs_full.columns = df_pairs_full.columns.str.strip()
    d_hpd, df_pairs_hpd800 = prepare_hpd_800_split(hpd_full, df_pairs_full, seed=SEED)

    emb_evalmi = torch.load(EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    emb_cross = torch.load(CROSS_EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    merged_emb = {**emb_evalmi, **emb_cross, **a3k_emb}
    galleries = torch.load(GALLERY_CACHE_PT, map_location=device, weights_only=False)

    datasets = [
        ("AGIQA-3K (800)", d_a3k),
        ("AGHI-QA (800)", d_aghi),
        ("Q-Eval (800)", d_qeval),
        ("HPDv2 (800)", d_hpd),
    ]

    print("\n================ 4-QUARTILE CLASSIFIER + TENT BENCHMARK (N=800, 25 STEPS, LR=1e-3) ================", flush=True)
    rows = []
    for ds_name, d_sp in datasets:
        tok_sp = pretokenize_split_batches(model, d_sp)
        extract_stage1_features_pureret(model, d_sp, tok_sp, merged_emb, galleries, device, mask_self=False)

        s1_np = d_sp["S1_pt_gen"].numpy()
        y_ret_4 = d_sp["y_ret_ae50_full"]
        with torch.no_grad():
            w_dev, _, _, _, _, y_cos_dev = meta_net(
                d_sp["t_prompt"].to(device), d_sp["v_qformer"].to(device)
            )
            w_cpu = w_dev.cpu()
            y_cos_np = y_cos_dev.cpu().numpy()

            X_sp = extract_h_mean_ln(model, tok_sp, len(d_sp["gt"]), device).to(device)
            probs_zs = F.softmax(cls_head(X_sp), dim=-1)
            cls_zs_np = (probs_zs * centroids.unsqueeze(0)).sum(dim=-1).cpu().numpy()

        y_ret_gated_np = (w_cpu * y_ret_4).sum(dim=-1).numpy()
        y_mg4_np = (1.0 - ALPHA_COS) * y_ret_gated_np + ALPHA_COS * y_cos_np
        y_pri_np = 0.50 * s1_np + 0.50 * y_mg4_np

        gt_np = d_sp["gt"].numpy()
        zs_np = d_sp["pred_zs"].numpy()
        zs_s, zs_p = compute_srcc_plcc(zs_np, gt_np)
        cls_zs_s, cls_zs_p = compute_srcc_plcc(cls_zs_np, gt_np)
        pri_s, pri_p = compute_srcc_plcc(y_pri_np, gt_np)

        if ds_name == "HPDv2 (800)":
            img_names_800 = d_sp["df"]["image_name"].astype(str).tolist()
            prompts_800 = d_sp["df"]["prompt"].astype(str).tolist()
            make_map_800 = lambda vals: {(img_names_800[i], prompts_800[i]): float(vals[i]) for i in range(len(img_names_800))}
            hp_zs = evaluate_pairs(df_pairs_hpd800, make_map_800(zs_np))
            print(
                f"\n==================== {ds_name} | RegZS: {zs_s:.4f}/{zs_p:.4f} (Pair={hp_zs['pair_acc']:.2f}%) | "
                f"4BinZS: {cls_zs_s:.4f}/{cls_zs_p:.4f} | Prior: {pri_s:.4f}/{pri_p:.4f} ====================",
                flush=True,
            )
        else:
            print(
                f"\n==================== {ds_name} | RegZS: {zs_s:.4f}/{zs_p:.4f} | "
                f"4BinZS: {cls_zs_s:.4f}/{cls_zs_p:.4f} | Prior: {pri_s:.4f}/{pri_p:.4f} ====================",
                flush=True,
            )

        for m_name in TENT_METHODS:
            t_m = time.time()
            pure_dict, cls_dict = run_tent_25step_tta(
                model, cls_head, centroids, meta_net, d_sp, tok_sp, w_cpu, y_pri_np, device, method_name=m_name, lr=1e-3
            )

            best_pure_s, best_pure_p, best_pure_st = zs_s, zs_p, 0
            best_tta_s, best_tta_p, best_tta_st = -1e9, -1e9, 0
            for st in range(1, 26):
                p_pure = pure_dict[st]
                p_tta = 0.75 * p_pure + 0.25 * y_pri_np
                ps, pp = compute_srcc_plcc(p_pure, gt_np)
                ts, tp = compute_srcc_plcc(p_tta, gt_np)
                cs, cp = compute_srcc_plcc(cls_dict[st], gt_np)
                if ps > best_pure_s:
                    best_pure_s, best_pure_p, best_pure_st = ps, pp, st
                if ts > best_tta_s:
                    best_tta_s, best_tta_p, best_tta_st = ts, tp, st

                rows.append({
                    "dataset": ds_name,
                    "method": m_name,
                    "step": st,
                    "zs_srcc": zs_s,
                    "zs_plcc": zs_p,
                    "pure_srcc": ps,
                    "pure_plcc": pp,
                    "cls4_srcc": cs,
                    "cls4_plcc": cp,
                    "blended_srcc": ts,
                    "blended_plcc": tp,
                })

            p5_s, p5_p = compute_srcc_plcc(pure_dict[5], gt_np)
            p10_s, p10_p = compute_srcc_plcc(pure_dict[10], gt_np)
            p15_s, p15_p = compute_srcc_plcc(pure_dict[15], gt_np)
            p25_s, p25_p = compute_srcc_plcc(pure_dict[25], gt_np)

            b15 = 0.75 * pure_dict[15] + 0.25 * y_pri_np
            b25 = 0.75 * pure_dict[25] + 0.25 * y_pri_np
            b15_s, b15_p = compute_srcc_plcc(b15, gt_np)
            b25_s, b25_p = compute_srcc_plcc(b25, gt_np)

            extra_str = ""
            if ds_name == "HPDv2 (800)":
                hp_p15 = evaluate_pairs(df_pairs_hpd800, make_map_800(pure_dict[15]))
                hp_b15 = evaluate_pairs(df_pairs_hpd800, make_map_800(b15))
                hp_b25 = evaluate_pairs(df_pairs_hpd800, make_map_800(b25))
                extra_str = f" | @S15 Pair(Pure/Blend)={hp_p15['pair_acc']:.2f}%/{hp_b15['pair_acc']:.2f}% | @S25 Pair={hp_b25['pair_acc']:.2f}%"

            print(
                f"  {m_name:<26} ({time.time()-t_m:4.1f}s) | "
                f"Pure @S05:{p5_s:.4f} @S10:{p10_s:.4f} @S15:{p15_s:.4f}/{p15_p:.4f} @S25:{p25_s:.4f}/{p25_p:.4f} (PeakPure={best_pure_s:.4f}@S{best_pure_st:02d}) | "
                f"Blend @S15:{b15_s:.4f}/{b15_p:.4f} @S25:{b25_s:.4f}/{b25_p:.4f}{extra_str}",
                flush=True,
            )

    out_csv = os.path.join(OUT_DIR, "quartile_tent_tta_800_results.csv")
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"\n✓ Finished 4-Quartile TENT benchmark in {time.time() - t0:.1f}s -> {out_csv}", flush=True)


if __name__ == "__main__":
    main()
