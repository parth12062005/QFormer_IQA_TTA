#!/home/ovais/miniconda/envs/qwen_vl/bin/python
"""
Experiment 1A — Pure `L_Prior-MSE` Only Across Batch Sizes `BS in {1, 2, 4, 8, 16, 32, 64, N}`
and Extended Steps `s in {0, 1, 3, 5, 10, 15, 25, 50, 100}` (`Query_Only` = 24,576 params, `beta = 0`).

Investigates why adapting shared query tokens `Q in R^{1 x 32 x 768}` on `(y_MM(Q) - y_pseudo)^2`
improves Pure `y_MM` (`beta = 0`) even when `SRCC(y_pseudo) < SRCC(y_MM^(0))`:
  - Tracks exact MSE(y_MM, y_pseudo), orthogonal Between-Batch Mean MSE vs Within-Batch Residual MSE,
    SRCC/PLCC(y_MM, y_pseudo), SRCC/PLCC/MSE(y_MM, GT), Within-Batch SRCC(y_MM, GT), and ||Q^(s) - Q_0||_F.
  - Evaluates `AGIQA-20K-Full (1320)` (both Canonical Generator-Sorted and Shuffled i.i.d. arrival orders
    on the exact same Seed-42 weights!), `Q-Eval (800)` (Canonical & Shuffled), `Q-Eval-Sub (500)`,
    `AGHI-QA (800)`, and `HPDv2 (800)`.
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
import torch.nn.functional as F
from scipy.stats import spearmanr

sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/scratch")
from train_qformer_best_of_all_v2 import (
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
)
from eval_balanced_800_all_datasets import (
    QEVAL_FULL_CACHE_PT,
    TARGET_N,
    subsample_cached_data_dict,
    prepare_hpd_800_split,
)
from eval_hpd_benchmark import HPD_CSV, evaluate_pairs
from ablation_clean_384d_unshared_metanet import CleanMetaNet
from run_pipeline_a_sequential_l10only_meanpool import pretokenize_split_batches
from run_clean_constant_beta_pureret_no_ycos_384d_tta import extract_stage1_features_pureret
from run_clean_constant_beta_pureret_with_ycos_384d_tta import ALPHA_COS
from run_full_test_5seed_prompt_coherent_tta import LightweightL10OnlyMeanPoolQFormer

AGENT_DIR = "/home/ovais/QFormer_IQA_TTA/scratch/ypseudo_paradox_agents/agent_1"
os.makedirs(AGENT_DIR, exist_ok=True)

PREP_CACHE_PT = os.path.join(AGENT_DIR, "stage1_prepared_cache.pt")
TRAJ_CSV = os.path.join(AGENT_DIR, "exp1a_prior_mse_bs_trajectory.csv")
SUM_CSV = os.path.join(AGENT_DIR, "exp1a_prior_mse_bs_summary.csv")

EVAL_STEPS = (0, 1, 3, 5, 10, 15, 25, 50, 100)
BATCH_SIZES = (1, 2, 4, 8, 16, 32, 64, -1)  # -1 denotes full-dataset single shared query (BS = N)


def forward_q_only_pred(model, q_batch, img_emb, input_ids, mm_mask):
    """Fast forward through Q-Former + mean_ln + regressor_mm without unused L10/ITC projections."""
    img_atts = torch.ones(img_emb.size()[:-1], dtype=torch.long, device=model.device)
    mm_out = model.model.Qformer.bert(
        input_ids,
        query_embeds=q_batch,
        attention_mask=mm_mask,
        encoder_hidden_states=img_emb,
        encoder_attention_mask=img_atts,
        return_dict=True,
    )
    n_q = q_batch.size(1)
    mm_q = mm_out.last_hidden_state[:, :n_q, :].float()
    mm_mean = mm_q.mean(dim=1)
    h_mean_ln = model.mean_ln(mm_mean)
    pred_mm = model.regressor_mm(h_mean_ln)
    return pred_mm


def build_stage1_prepared_splits(model, meta_net, device):
    if os.path.exists(PREP_CACHE_PT):
        print(f"Loading cached Stage-1 prepared splits from {PREP_CACHE_PT}...", flush=True)
        return torch.load(PREP_CACHE_PT, map_location="cpu", weights_only=False)

    print("Extracting Stage-1 `y_pseudo` and ordered ViT/prompt arrays...", flush=True)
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
    del qeval_full

    hpd_full = torch.load(HPD_FEATURES_CACHE_PT, map_location="cpu", weights_only=False)
    df_pairs_full = pd.read_csv(HPD_CSV)
    df_pairs_full.columns = df_pairs_full.columns.str.strip()
    hpd_800, df_pairs_hpd800 = prepare_hpd_800_split(hpd_full, df_pairs_full, seed=SEED)
    del hpd_full

    raw_splits = [
        ("AGIQA-20K (1320)", a20k_1320, None),
        ("Q-Eval (800)", qeval_800, None),
        ("Q-Eval-Sub (500)", qeval_500, None),
        ("AGHI-QA (800)", aghi_800, None),
        ("HPDv2 (800)", hpd_800, df_pairs_hpd800),
    ]

    prepared = {}
    for ds_name, d_sp, pairs_df in raw_splits:
        tok_b = pretokenize_split_batches(model, d_sp)
        extract_stage1_features_pureret(
            model, d_sp, tok_b, merged_emb, galleries, device, mask_self=False
        )
        with torch.no_grad():
            w_dev, _, _, _, _, y_cos_dev = meta_net(
                d_sp["t_prompt"].to(device), d_sp["v_qformer"].to(device)
            )
            w_cpu = w_dev.cpu()
            y_cos_np = y_cos_dev.cpu().numpy()

        s1_np = d_sp["S1_pt_gen"].numpy()
        y_ret_4 = d_sp["y_ret_ae50_full"]
        y_ret_gated_np = (w_cpu * y_ret_4).sum(dim=-1).numpy()
        y_mg4_np = (1.0 - ALPHA_COS) * y_ret_gated_np + ALPHA_COS * y_cos_np
        y_pseudo_np = (0.50 * s1_np + 0.50 * y_mg4_np).astype(np.float32)

        N = len(d_sp["df"])
        order_idxs = torch.cat([b["idxs"] for b in d_sp["cached_batches"]], dim=0)
        inv_perm = torch.argsort(order_idxs)
        img_emb_ord = torch.cat([b["img_emb"] for b in d_sp["cached_batches"]], dim=0)[inv_perm]
        tgt_embs_ord = torch.cat([b["tgt_embs"] for b in d_sp["cached_batches"]], dim=0)[inv_perm]
        has_emb_ord = torch.cat([b["has_emb"] for b in d_sp["cached_batches"]], dim=0)[inv_perm]

        prompts_ord = [None] * N
        for b in d_sp["cached_batches"]:
            for loc_i, glob_i in enumerate(b["idxs"].tolist()):
                prompts_ord[glob_i] = str(b["prompts"][loc_i])

        tok_all = model.model.tokenizer(
            prompts_ord, return_tensors="pt", padding=True, truncation=True, max_length=128
        )
        q_atts = torch.ones((N, 32), dtype=torch.long)
        mm_mask_ord = torch.cat([q_atts, tok_all.attention_mask], dim=1)

        # Re-verify pred_zs with uniform split-level padding so Step 0 is 100% exact
        pred_zs_ord = torch.zeros(N, dtype=torch.float32)
        with torch.no_grad():
            q0 = model.model.query_tokens.detach()
            for i0 in range(0, N, 64):
                i1 = min(N, i0 + 64)
                qb = q0.expand(i1 - i0, -1, -1)
                pb = forward_q_only_pred(
                    model,
                    qb,
                    img_emb_ord[i0:i1].to(device, dtype=torch.float32),
                    tok_all.input_ids[i0:i1].to(device),
                    mm_mask_ord[i0:i1].to(device),
                )
                pred_zs_ord[i0:i1] = pb.cpu()

        max_diff = float(torch.max(torch.abs(pred_zs_ord - d_sp["pred_zs"])).item())
        print(f"  [{ds_name}] N={N}, max |pred_zs_uniform_pad - pred_zs_batch_pad| = {max_diff:.2e}", flush=True)

        prepared[ds_name] = {
            "N": N,
            "image_names": d_sp["df"]["image_name"].astype(str).tolist(),
            "prompts": prompts_ord,
            "gt_np": d_sp["gt"].numpy().astype(np.float32),
            "pred_zs_np": pred_zs_ord.numpy().astype(np.float32),
            "y_pseudo_np": y_pseudo_np,
            "y_mg4_np": y_mg4_np.astype(np.float32),
            "s1_np": s1_np.astype(np.float32),
            "y_cos_np": y_cos_np.astype(np.float32),
            "w_cpu": w_cpu,
            "t_prompt": d_sp["t_prompt"],
            "v_qformer": d_sp["v_qformer"],
            "img_emb": img_emb_ord,
            "input_ids": tok_all.input_ids,
            "mm_mask": mm_mask_ord,
            "tgt_embs": tgt_embs_ord,
            "has_emb": has_emb_ord,
            "pairs_df": pairs_df,
        }

    torch.save(prepared, PREP_CACHE_PT)
    print(f"Saved Stage-1 prepared splits to {PREP_CACHE_PT}", flush=True)
    return prepared


def run_prior_mse_for_bs(model, sp, order_perm, bs_raw, device, max_step=100, lr=1e-3):
    """
    Runs Pure `L_Prior-MSE = MSE(y_MM(Q), y_pseudo)` (`beta = 0`, `Query_Only` = 24,576 params)
    for episodic batch size `bs` across steps `0..max_step` under arrival permutation `order_perm`.
    """
    N = sp["N"]
    eff_bs = N if bs_raw == -1 else int(bs_raw)

    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    q_snap = model.model.query_tokens.detach().clone()  # [1, 32, 768]

    img_emb_all = sp["img_emb"][order_perm]
    input_ids_all = sp["input_ids"][order_perm]
    mm_mask_all = sp["mm_mask"][order_perm]
    y_pseudo_ord = torch.from_numpy(sp["y_pseudo_np"][order_perm]).float()

    preds_ord_by_step = {s: np.zeros(N, dtype=np.float32) for s in EVAL_STEPS if s > 0}
    preds_ord_by_step[0] = sp["pred_zs_np"][order_perm].copy()
    q_norms_by_step = {s: [] for s in EVAL_STEPS if s > 0}
    q_norms_by_step[0] = [0.0]

    episode_slices = [(i0, min(N, i0 + eff_bs)) for i0 in range(0, N, eff_bs)]

    if bs_raw == -1:
        # Single shared query tensor across all N images via exact gradient accumulation
        q_global = q_snap.clone().detach().requires_grad_(True)
        opt = torch.optim.AdamW([q_global], lr=lr)
        for s in range(1, max_step + 1):
            opt.zero_grad()
            for c0 in range(0, N, 64):
                c1 = min(N, c0 + 64)
                qb = q_global.expand(c1 - c0, -1, -1)
                pred_c = forward_q_only_pred(
                    model,
                    qb,
                    img_emb_all[c0:c1].to(device, dtype=torch.float32, non_blocking=True),
                    input_ids_all[c0:c1].to(device, non_blocking=True),
                    mm_mask_all[c0:c1].to(device, non_blocking=True),
                )
                yc = y_pseudo_ord[c0:c1].to(device, non_blocking=True)
                loss_c = F.mse_loss(pred_c, yc, reduction="sum") / float(N)
                loss_c.backward()
            opt.step()

            if s in EVAL_STEPS:
                with torch.no_grad():
                    dq = float(torch.norm(q_global.detach() - q_snap).item())
                    q_norms_by_step[s].append(dq)
                    for c0 in range(0, N, 64):
                        c1 = min(N, c0 + 64)
                        qb = q_global.detach().expand(c1 - c0, -1, -1)
                        pred_c = forward_q_only_pred(
                            model,
                            qb,
                            img_emb_all[c0:c1].to(device, dtype=torch.float32, non_blocking=True),
                            input_ids_all[c0:c1].to(device, non_blocking=True),
                            mm_mask_all[c0:c1].to(device, non_blocking=True),
                        )
                        preds_ord_by_step[s][c0:c1] = pred_c.cpu().numpy()
    else:
        # Partition into full episodes of size eff_bs + optional remainder episode
        n_full_eps = N // eff_bs
        pack_k = max(1, 64 // eff_bs)

        ep_idx = 0
        while ep_idx < n_full_eps:
            K = min(pack_k, n_full_eps - ep_idx)
            idx_start = ep_idx * eff_bs
            idx_end = (ep_idx + K) * eff_bs
            B_tot = idx_end - idx_start

            img_b = img_emb_all[idx_start:idx_end].to(device, dtype=torch.float32, non_blocking=True)
            ids_b = input_ids_all[idx_start:idx_end].to(device, non_blocking=True)
            msk_b = mm_mask_all[idx_start:idx_end].to(device, non_blocking=True)
            yp_b = y_pseudo_ord[idx_start:idx_end].to(device, non_blocking=True)

            q_groups = q_snap.expand(K, -1, -1).clone().detach().requires_grad_(True)
            opt = torch.optim.AdamW([q_groups], lr=lr)

            for s in range(1, max_step + 1):
                opt.zero_grad()
                q_batch = q_groups.unsqueeze(1).expand(K, eff_bs, 32, 768).reshape(B_tot, 32, 768)
                pred_b = forward_q_only_pred(model, q_batch, img_b, ids_b, msk_b)

                if (s - 1) in EVAL_STEPS and (s - 1) > 0:
                    preds_ord_by_step[s - 1][idx_start:idx_end] = pred_b.detach().cpu().numpy()

                loss_sum_eps = F.mse_loss(pred_b, yp_b) * float(K)
                loss_sum_eps.backward()
                opt.step()

                if s in EVAL_STEPS:
                    dqs = torch.norm((q_groups.detach() - q_snap).reshape(K, -1), dim=-1).cpu().tolist()
                    q_norms_by_step[s].extend(dqs)

            with torch.no_grad():
                q_batch = q_groups.detach().unsqueeze(1).expand(K, eff_bs, 32, 768).reshape(B_tot, 32, 768)
                pred_end = forward_q_only_pred(model, q_batch, img_b, ids_b, msk_b)
                preds_ord_by_step[max_step][idx_start:idx_end] = pred_end.cpu().numpy()

            ep_idx += K

        # Remainder episode if N % eff_bs != 0
        rem = N % eff_bs
        if rem > 0:
            idx_start = n_full_eps * eff_bs
            idx_end = N
            img_b = img_emb_all[idx_start:idx_end].to(device, dtype=torch.float32, non_blocking=True)
            ids_b = input_ids_all[idx_start:idx_end].to(device, non_blocking=True)
            msk_b = mm_mask_all[idx_start:idx_end].to(device, non_blocking=True)
            yp_b = y_pseudo_ord[idx_start:idx_end].to(device, non_blocking=True)

            q_rem = q_snap.clone().detach().requires_grad_(True)
            opt = torch.optim.AdamW([q_rem], lr=lr)
            for s in range(1, max_step + 1):
                opt.zero_grad()
                q_batch = q_rem.expand(rem, -1, -1)
                pred_b = forward_q_only_pred(model, q_batch, img_b, ids_b, msk_b)
                if (s - 1) in EVAL_STEPS and (s - 1) > 0:
                    preds_ord_by_step[s - 1][idx_start:idx_end] = pred_b.detach().cpu().numpy()
                loss = F.mse_loss(pred_b, yp_b)
                loss.backward()
                opt.step()
                if s in EVAL_STEPS:
                    q_norms_by_step[s].append(float(torch.norm(q_rem.detach() - q_snap).item()))
            with torch.no_grad():
                pred_end = forward_q_only_pred(model, q_rem.detach().expand(rem, -1, -1), img_b, ids_b, msk_b)
                preds_ord_by_step[max_step][idx_start:idx_end] = pred_end.cpu().numpy()

    # Restore original [0..N-1] index alignment AND compute within/between-episode decomposition
    inv_ord = np.argsort(order_perm)
    yp_ord_np = sp["y_pseudo_np"][order_perm]
    gt_ord_np = sp["gt_np"][order_perm]
    gt_np = sp["gt_np"]
    yp_np = sp["y_pseudo_np"]

    zs_srcc, zs_plcc = compute_srcc_plcc(sp["pred_zs_np"], gt_np)
    yp_srcc, yp_plcc = compute_srcc_plcc(yp_np, gt_np)
    yp_vs_zs_srcc, yp_vs_zs_plcc = compute_srcc_plcc(sp["pred_zs_np"], yp_np)

    rows = []
    for s in EVAL_STEPS:
        p_ord = preds_ord_by_step[s]
        p_orig = p_ord[inv_ord]

        mse_yp = float(np.mean((p_orig - yp_np) ** 2))
        mse_gt = float(np.mean((p_orig - gt_np) ** 2))
        bias_gt = float(np.mean(p_orig - gt_np))
        bias_yp = float(np.mean(p_orig - yp_np))

        # Orthogonal decomposition of MSE(p, y_pseudo) across episodes
        between_sq = 0.0
        within_sq = 0.0
        wb_srccs = []
        for e0, e1 in episode_slices:
            pe = p_ord[e0:e1]
            ye = yp_ord_np[e0:e1]
            ge = gt_ord_np[e0:e1]
            m_p = float(np.mean(pe))
            m_y = float(np.mean(ye))
            between_sq += (e1 - e0) * ((m_p - m_y) ** 2)
            within_sq += float(np.sum(((pe - m_p) - (ye - m_y)) ** 2))
            if (e1 - e0) >= 8 and np.std(pe) > 1e-8 and np.std(ge) > 1e-8:
                r_s, _ = spearmanr(pe, ge)
                if not np.isnan(r_s):
                    wb_srccs.append(float(r_s))

        between_mse_yp = between_sq / float(N)
        within_mse_yp = within_sq / float(N)
        wb_srcc_gt = float(np.mean(wb_srccs)) if wb_srccs else np.nan

        srcc_yp, plcc_yp = compute_srcc_plcc(p_orig, yp_np)
        srcc_gt, plcc_gt = compute_srcc_plcc(p_orig, gt_np)

        hpd_pair_acc = np.nan
        if sp["pairs_df"] is not None:
            sc_map = dict(zip(sp["image_names"], p_orig.tolist()))
            m_hpd = evaluate_pairs(sp["pairs_df"], sc_map)
            hpd_pair_acc = float(m_hpd["overall_acc"])

        rows.append({
            "batch_size": N if bs_raw == -1 else int(bs_raw),
            "bs_label": f"BS={N}(All)" if bs_raw == -1 else f"BS={int(bs_raw)}",
            "step": int(s),
            "zs_srcc": float(zs_srcc),
            "zs_plcc": float(zs_plcc),
            "ypseudo_srcc": float(yp_srcc),
            "ypseudo_plcc": float(yp_plcc),
            "zs_vs_ypseudo_srcc": float(yp_vs_zs_srcc),
            "mse_vs_ypseudo": mse_yp,
            "between_batch_mse_ypseudo": between_mse_yp,
            "within_batch_mse_ypseudo": within_mse_yp,
            "srcc_vs_ypseudo": float(srcc_yp),
            "plcc_vs_ypseudo": float(plcc_yp),
            "srcc_vs_gt": float(srcc_gt),
            "plcc_vs_gt": float(plcc_gt),
            "delta_srcc_vs_zs": float(srcc_gt - zs_srcc),
            "delta_plcc_vs_zs": float(plcc_gt - zs_plcc),
            "delta_srcc_vs_ypseudo": float(srcc_gt - yp_srcc),
            "within_batch_srcc_vs_gt": wb_srcc_gt,
            "mse_vs_gt": mse_gt,
            "mean_bias_vs_gt": bias_gt,
            "mean_bias_vs_ypseudo": bias_yp,
            "q_delta_frob": float(np.mean(q_norms_by_step[s])),
            "hpd_pair_acc": hpd_pair_acc,
        })
    return rows


def main():
    t0 = time.time()
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Exp 1A] Device: {device}", flush=True)

    qf_ckpt = os.path.join(OUT_DIR, "qformer_l10only_meanpool_seq.pth")
    mn_ckpt = os.path.join(OUT_DIR, "metanet_clean_pureret_with_ycos_384d.pth")

    model = LightweightL10OnlyMeanPoolQFormer(device=device, tap_deep=10).to(device)
    model.load_state_dict(torch.load(qf_ckpt, map_location=device, weights_only=False))
    model.eval()

    meta_net = CleanMetaNet(use_shared=False, use_cos_in_gate=False, hidden_dim=128, dropout=0.15, temp=0.65).to(device)
    meta_net.load_state_dict(torch.load(mn_ckpt, map_location=device, weights_only=False))
    meta_net.eval()

    vram_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if torch.cuda.is_available() else 0.0
    print(f"[Exp 1A] Model loaded cleanly. Peak VRAM so far: {vram_mb:.1f} MB", flush=True)

    prepared = build_stage1_prepared_splits(model, meta_net, device)

    # Experiment configurations: test canonical & shuffled i.i.d. orders
    configs = [
        ("AGIQA-20K (1320) [Shuffled-IID]", "AGIQA-20K (1320)", "shuffled"),
        ("AGIQA-20K (1320) [Canonical-GenSorted]", "AGIQA-20K (1320)", "canonical"),
        ("Q-Eval (800) [Canonical]", "Q-Eval (800)", "canonical"),
        ("Q-Eval (800) [Shuffled-IID]", "Q-Eval (800)", "shuffled"),
        ("Q-Eval-Sub (500) [Canonical]", "Q-Eval-Sub (500)", "canonical"),
        ("AGHI-QA (800) [Canonical]", "AGHI-QA (800)", "canonical"),
        ("HPDv2 (800) [Shuffled-IID]", "HPDv2 (800)", "shuffled"),
    ]

    all_traj_rows = []
    summary_rows = []

    for cfg_label, ds_key, ord_mode in configs:
        sp = prepared[ds_key]
        N = sp["N"]
        if ord_mode == "canonical":
            perm = np.arange(N, dtype=np.int64)
        else:
            perm = np.random.RandomState(42).permutation(N).astype(np.int64)

        print(f"\n==================== {cfg_label} (N={N}) ====================", flush=True)
        for bs_raw in BATCH_SIZES:
            # Note: at BS=1 and BS=N, arrival order has zero mathematical effect; skip duplicate BS=1/BS=N on 2nd order
            t_bs = time.time()
            bs_rows = run_prior_mse_for_bs(model, sp, perm, bs_raw, device, max_step=100, lr=1e-3)
            for r in bs_rows:
                r_full = {"config": cfg_label, "dataset": ds_key, "order_mode": ord_mode, **r}
                all_traj_rows.append(r_full)

            df_bs = pd.DataFrame(bs_rows)
            r0 = df_bs[df_bs["step"] == 0].iloc[0]
            r5 = df_bs[df_bs["step"] == 5].iloc[0]
            r15 = df_bs[df_bs["step"] == 15].iloc[0]
            r25 = df_bs[df_bs["step"] == 25].iloc[0]
            r100 = df_bs[df_bs["step"] == 100].iloc[0]
            df_pos = df_bs[df_bs["step"] > 0]
            best_idx = df_pos["srcc_vs_gt"].idxmax()
            r_best = df_bs.loc[best_idx]

            summary_rows.append({
                "config": cfg_label,
                "dataset": ds_key,
                "order_mode": ord_mode,
                "batch_size": int(r0["batch_size"]),
                "bs_label": r0["bs_label"],
                "zs_srcc": r0["zs_srcc"],
                "zs_plcc": r0["zs_plcc"],
                "ypseudo_srcc": r0["ypseudo_srcc"],
                "ypseudo_plcc": r0["ypseudo_plcc"],
                "mse_yp_s0": r0["mse_vs_ypseudo"],
                "mse_yp_s25": r25["mse_vs_ypseudo"],
                "mse_yp_s100": r100["mse_vs_ypseudo"],
                "within_mse_yp_s100": r100["within_batch_mse_ypseudo"],
                "between_mse_yp_s100": r100["between_batch_mse_ypseudo"],
                "srcc_yp_s0": r0["srcc_vs_ypseudo"],
                "srcc_yp_s25": r25["srcc_vs_ypseudo"],
                "srcc_yp_s100": r100["srcc_vs_ypseudo"],
                "srcc_gt_s5": r5["srcc_vs_gt"],
                "srcc_gt_s15": r15["srcc_vs_gt"],
                "srcc_gt_s25": r25["srcc_vs_gt"],
                "plcc_gt_s25": r25["plcc_vs_gt"],
                "srcc_gt_s100": r100["srcc_vs_gt"],
                "plcc_gt_s100": r100["plcc_vs_gt"],
                "best_srcc_gt": r_best["srcc_vs_gt"],
                "best_plcc_gt": r_best["plcc_vs_gt"],
                "best_step": int(r_best["step"]),
                "delta_s25_vs_zs": r25["delta_srcc_vs_zs"],
                "delta_s100_vs_zs": r100["delta_srcc_vs_zs"],
                "delta_best_vs_zs": float(r_best["srcc_vs_gt"] - r0["zs_srcc"]),
            })

            print(
                f"  {r0['bs_label']:<12} | MSE_yp: {r0['mse_vs_ypseudo']:.4f}->{r25['mse_vs_ypseudo']:.4f}->{r100['mse_vs_ypseudo']:.5f} "
                f"(within@100={r100['within_batch_mse_ypseudo']:.5f}) | "
                f"SRCC(y,yp): {r0['srcc_vs_ypseudo']:.4f}->{r25['srcc_vs_ypseudo']:.4f}->{r100['srcc_vs_ypseudo']:.4f} | "
                f"SRCC(y,GT) [ZS={r0['zs_srcc']:.4f}, yp={r0['ypseudo_srcc']:.4f}]: "
                f"S5={r5['srcc_vs_gt']:.4f}, S15={r15['srcc_vs_gt']:.4f}, S25={r25['srcc_vs_gt']:.4f} (PLCC={r25['plcc_vs_gt']:.4f}), "
                f"S100={r100['srcc_vs_gt']:.4f} [{time.time() - t_bs:.1f}s]",
                flush=True,
            )

        # Crash-safe incremental save after every split config
        pd.DataFrame(all_traj_rows).to_csv(TRAJ_CSV, index=False)
        pd.DataFrame(summary_rows).to_csv(SUM_CSV, index=False)

    peak_vram = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if torch.cuda.is_available() else 0.0
    print(f"\n[Exp 1A] Completed in {time.time() - t0:.1f}s (Peak VRAM: {peak_vram:.1f} MB).", flush=True)
    print(f"  Trajectory CSV: {TRAJ_CSV}", flush=True)
    print(f"  Summary CSV   : {SUM_CSV}", flush=True)


if __name__ == "__main__":
    main()
