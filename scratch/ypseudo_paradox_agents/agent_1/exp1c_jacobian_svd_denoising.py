#!/home/ovais/miniconda/envs/qwen_vl/bin/python
"""
Experiment 1C — Jacobian SVD, Effective Degrees of Freedom & Low-Rank Spectral Denoising Analysis.

Computes exact per-batch Jacobians J = d y_MM(theta_0; I_i) / d theta on `BS = 64` batches across:
  - `AGIQA-20K (1320)` (Shuffled-IID and Canonical-GenSorted)
  - `Q-Eval (800)` (Canonical)
  - `Q-Eval-Sub (500)` (Canonical)
  - `AGHI-QA (800)` (Canonical)

Analyses performed:
  1. Spectral comparison of `J_Query` (`64 x 24,576`, `Query_Only`), `J_LN` (`64 x 66,048`, `LN_Only`),
     and `J_MLP` (`64 x 461,569`, `MLP_IQA_Only`): singular value decay, Shannon Effective Rank `r_eff`,
     Participation Ratio `r_PR`, and cumulative spectral energy `sum_{j<=k} sigma_j^2 / sum_j sigma_j^2`.
  2. Exact projection of True Domain Residual `r_GT = y_GT - y_MM^(0)` vs Teacher Noise
     `eps = y_pseudo - y_GT` onto left singular vectors `u_1, ..., u_B`, quantifying per-mode and
     cumulative SNR amplification `G_SNR(k) = E_GT(k) / E_noise(k)`.
  3. Dataset-wide Truncated SVD Projection `y_proj^(k) = y_MM^(0) + U_{1:k} U_{1:k}^T (y_pseudo - y_MM^(0))`
     for `k in {0, 1, 2, 3, 5, 8, 12, 16, 24, 32, 48, 64}` AND NTK Gradient-Flow Spectral Filter
     `y_NTK(tau) = y_MM^(0) + U diag(1 - exp(-tau * sigma_j^2 / sigma_1^2)) U^T r_pseudo`, bridging
     `k = 0` (`y_MM^(0)`), `k ~ 3-8` (`BS=64 Query_Only` peak), and `k = 64` (`y_pseudo` collapse!).
  4. Semantic / physical interpretation of top singular modes `u_1, u_2, u_3` (alignment with constant
     batch shift `1/sqrt(B)`, linear score slope `y_MM^(0)`, visual `v_qformer` PC1, prompt `t_prompt` PC1,
     and aspect gate weights `w_k`).
"""

import os
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import sys
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
torch.set_num_threads(4)

sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/scratch")
sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/scratch/ypseudo_paradox_agents/agent_1")
from train_qformer_best_of_all_v2 import compute_srcc_plcc, OUT_DIR
from train_eval_metanet_full3k_ae50_softmax import SEED, set_seed
from ablation_clean_384d_unshared_metanet import CleanMetaNet
from run_full_test_5seed_prompt_coherent_tta import LightweightL10OnlyMeanPoolQFormer
from exp1a_prior_mse_bs_and_steps import (
    AGENT_DIR,
    forward_q_only_pred,
    build_stage1_prepared_splits,
)

SPEC_SUMMARY_CSV = os.path.join(AGENT_DIR, "exp1c_jacobian_spectrum_summary.csv")
SPEC_MODES_CSV = os.path.join(AGENT_DIR, "exp1c_jacobian_per_mode_snr.csv")
RANK_K_CSV = os.path.join(AGENT_DIR, "exp1c_rank_k_and_ntk_projection.csv")
SEMANTICS_CSV = os.path.join(AGENT_DIR, "exp1c_singular_mode_semantics.csv")

RANK_KS = (0, 1, 2, 3, 4, 5, 8, 12, 16, 24, 32, 48, 64)
NTK_TAUS = (0.0, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 100.0, 1000.0)


def compute_batch_query_jacobian(model, img_b, ids_b, msk_b):
    """
    Computes exact `[B, 24576]` Jacobian J_{i,:} = d y_MM(Q_0; I_i) / d vec(Q)
    in ONE forward + backward pass by giving each sample i its own leaf copy of Q_0.
    """
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()

    B = img_b.size(0)
    q_ind = model.model.query_tokens.detach().expand(B, -1, -1).clone().requires_grad_(True)
    pred = forward_q_only_pred(model, q_ind, img_b, ids_b, msk_b)
    pred.sum().backward()
    J = q_ind.grad.detach().reshape(B, -1).float()  # [B, 24576]
    return J, pred.detach().float()


def compute_batch_mlp_jacobian(model, img_b, ids_b, msk_b):
    """Computes exact `[B, 461569]` Jacobian w.r.t. `mean_ln` + `regressor_mm` parameters."""
    for p in model.parameters():
        p.requires_grad_(False)
    for p in model.mean_ln.parameters():
        p.requires_grad_(True)
    for p in model.regressor_mm.parameters():
        p.requires_grad_(True)
    model.eval()
    mlp_params = [p for p in list(model.mean_ln.parameters()) + list(model.regressor_mm.parameters())]

    B = img_b.size(0)
    with torch.no_grad():
        img_atts = torch.ones(img_b.size()[:-1], dtype=torch.long, device=model.device)
        q_batch = model.model.query_tokens.expand(B, -1, -1)
        mm_out = model.model.Qformer.bert(
            ids_b,
            query_embeds=q_batch,
            attention_mask=msk_b,
            encoder_hidden_states=img_b,
            encoder_attention_mask=img_atts,
            return_dict=True,
        )
        mm_mean_fixed = mm_out.last_hidden_state[:, :32, :].float().mean(dim=1).detach()

    pred = model.regressor_mm(model.mean_ln(mm_mean_fixed))
    rows = []
    for i in range(B):
        grads = torch.autograd.grad(pred[i], mlp_params, retain_graph=(i < B - 1))
        rows.append(torch.cat([g.reshape(-1) for g in grads], dim=0))
    J_mlp = torch.stack(rows, dim=0).float()  # [B, 461569]
    for p in mlp_params:
        p.requires_grad_(False)
    return J_mlp


def compute_batch_ln_jacobian(model, img_b, ids_b, msk_b):
    """Computes exact `[B, 66048]` Jacobian w.r.t. Q-Former BERT LayerNorm parameters on a batch."""
    for p in model.parameters():
        p.requires_grad_(False)
    ln_params = []
    for m in model.model.Qformer.bert.modules():
        if isinstance(m, nn.LayerNorm):
            for p in m.parameters():
                p.requires_grad_(True)
                ln_params.append(p)
    model.eval()

    B = img_b.size(0)
    q_batch = model.model.query_tokens.detach().expand(B, -1, -1)
    pred = forward_q_only_pred(model, q_batch, img_b, ids_b, msk_b)
    rows = []
    for i in range(B):
        grads = torch.autograd.grad(pred[i], ln_params, retain_graph=(i < B - 1))
        rows.append(torch.cat([g.reshape(-1) for g in grads], dim=0))
    J_ln = torch.stack(rows, dim=0).float()
    for p in ln_params:
        p.requires_grad_(False)
    return J_ln


def svd_left_via_gram(J_tensor):
    """Fast exact left singular vectors U and singular values S of [B, P] (B <= P) via B x B Gram matrix."""
    Jd = J_tensor.double()
    G = Jd @ Jd.T  # [B, B]
    evals, evecs = torch.linalg.eigh(G)
    # Sort descending
    evals = torch.clamp(evals.flip(0), min=0.0)
    U = evecs.flip(1)
    S = torch.sqrt(evals)
    return U.cpu().numpy(), S.cpu().numpy()


def spectral_stats_from_sv(s_np):
    """Computes Shannon Effective Rank, Participation Ratio, and cumulative energy fractions from singular values."""
    lam = (s_np.astype(np.float64)) ** 2
    tot = float(np.sum(lam)) + 1e-18
    p = lam / tot
    p_pos = p[p > 1e-18]
    r_eff = float(np.exp(-np.sum(p_pos * np.log(p_pos))))
    r_pr = float((tot ** 2) / (np.sum(lam ** 2) + 1e-18))
    cum = np.cumsum(p)
    def e_at(k):
        idx = min(len(cum), k) - 1
        return float(cum[idx]) if idx >= 0 else 0.0
    return {
        "sigma_1": float(s_np[0]),
        "sigma_2": float(s_np[1]) if len(s_np) > 1 else 0.0,
        "sigma_5": float(s_np[4]) if len(s_np) > 4 else 0.0,
        "sigma_10": float(s_np[9]) if len(s_np) > 9 else 0.0,
        "sigma_32": float(s_np[31]) if len(s_np) > 31 else 0.0,
        "sigma_min": float(s_np[-1]),
        "cond_ratio_s1_s64": float(s_np[0] / (s_np[-1] + 1e-12)),
        "shannon_eff_rank": r_eff,
        "participation_ratio": r_pr,
        "energy_top1": e_at(1),
        "energy_top2": e_at(2),
        "energy_top3": e_at(3),
        "energy_top5": e_at(5),
        "energy_top10": e_at(10),
        "energy_top20": e_at(20),
        "energy_top32": e_at(32),
    }


def unit_abs_corr(u, x):
    x = np.asarray(x, dtype=np.float64)
    nx = np.linalg.norm(x)
    nu = np.linalg.norm(u)
    if nx < 1e-12 or nu < 1e-12:
        return 0.0
    return float(abs(np.dot(u, x)) / (nu * nx))


def pc1_direction(X_np):
    Xc = X_np.astype(np.float64) - np.mean(X_np, axis=0, keepdims=True)
    u, _, _ = np.linalg.svd(Xc, full_matrices=False)
    return u[:, 0]


def main():
    t0 = time.time()
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Exp 1C] Device: {device}", flush=True)

    qf_ckpt = os.path.join(OUT_DIR, "qformer_l10only_meanpool_seq.pth")
    mn_ckpt = os.path.join(OUT_DIR, "metanet_clean_pureret_with_ycos_384d.pth")

    model = LightweightL10OnlyMeanPoolQFormer(device=device, tap_deep=10).to(device)
    model.load_state_dict(torch.load(qf_ckpt, map_location=device, weights_only=False))
    model.eval()

    meta_net = CleanMetaNet(use_shared=False, use_cos_in_gate=False, hidden_dim=128, dropout=0.15, temp=0.65).to(device)
    meta_net.load_state_dict(torch.load(mn_ckpt, map_location=device, weights_only=False))
    meta_net.eval()

    prepared = build_stage1_prepared_splits(model, meta_net, device)

    # Sanity check 1-pass per-sample Jacobian vs single-sample autograd.grad on 2 images
    sp0 = prepared["AGIQA-20K (1320)"]
    J_test, pred_test = compute_batch_query_jacobian(
        model,
        sp0["img_emb"][:4].to(device, dtype=torch.float32),
        sp0["input_ids"][:4].to(device),
        sp0["mm_mask"][:4].to(device),
    )
    model.model.query_tokens.requires_grad_(True)
    p_single = forward_q_only_pred(
        model,
        model.model.query_tokens.expand(1, -1, -1),
        sp0["img_emb"][:1].to(device, dtype=torch.float32),
        sp0["input_ids"][:1].to(device),
        sp0["mm_mask"][:1].to(device),
    )
    g_single = torch.autograd.grad(p_single[0], model.model.query_tokens)[0].reshape(-1)
    model.model.query_tokens.requires_grad_(False)
    jac_err = float(torch.max(torch.abs(J_test[0] - g_single)).item())
    print(f"[Exp 1C] Verified 1-pass batched Jacobian exactness: max |J_batched[0] - J_single| = {jac_err:.2e}", flush=True)
    assert jac_err < 1e-5, f"Jacobian mismatch: {jac_err}"

    configs = [
        ("AGIQA-20K (1320) [Shuffled-IID]", "AGIQA-20K (1320)", "shuffled"),
        ("AGIQA-20K (1320) [Canonical-GenSorted]", "AGIQA-20K (1320)", "canonical"),
        ("Q-Eval (800) [Canonical]", "Q-Eval (800)", "canonical"),
        ("AGHI-QA (800) [Canonical]", "AGHI-QA (800)", "canonical"),
    ]

    spec_summary_rows = []
    per_mode_rows = []
    rank_k_rows = []
    sem_rows = []

    for cfg_label, ds_key, ord_mode in configs:
        sp = prepared[ds_key]
        N = sp["N"]
        perm = np.arange(N, dtype=np.int64) if ord_mode == "canonical" else np.random.RandomState(42).permutation(N).astype(np.int64)
        inv_perm = np.argsort(perm)

        img_all = sp["img_emb"][perm]
        ids_all = sp["input_ids"][perm]
        msk_all = sp["mm_mask"][perm]
        y_zs_ord = sp["pred_zs_np"][perm].astype(np.float64)
        y_ps_ord = sp["y_pseudo_np"][perm].astype(np.float64)
        y_gt_ord = sp["gt_np"][perm].astype(np.float64)
        v_qf_ord = sp["v_qformer"][perm].numpy()
        t_pr_ord = sp["t_prompt"][perm].numpy()
        w_ord = sp["w_cpu"][perm].numpy()

        # Storage for dataset-wide projections across all episodes
        proj_q_by_k = {k: np.zeros(N, dtype=np.float64) for k in RANK_KS}
        proj_ntk_by_tau = {tau: np.zeros(N, dtype=np.float64) for tau in NTK_TAUS}

        full_batch_stats_q = []
        mode_accum = {j: {"sig2": [], "c_gt2": [], "c_ps2": [], "c_err2": [], "c_gt_cent2": [], "c_err_cent2": []} for j in range(64)}
        tot_r_gt2 = []
        tot_r_ps2 = []
        tot_r_err2 = []
        tot_r_gt_cent2 = []
        tot_r_err_cent2 = []

        episodes = [(i0, min(N, i0 + 64)) for i0 in range(0, N, 64)]

        for b_idx, (i0, i1) in enumerate(episodes):
            B = i1 - i0
            img_b = img_all[i0:i1].to(device, dtype=torch.float32)
            ids_b = ids_all[i0:i1].to(device)
            msk_b = msk_all[i0:i1].to(device)

            J_q, _ = compute_batch_query_jacobian(model, img_b, ids_b, msk_b)
            # Exact SVD via B x B Gram matrix G = J J^T in float64 (0.05ms vs full 64x24576 SVD)
            U, S = svd_left_via_gram(J_q)

            r_ps = y_ps_ord[i0:i1] - y_zs_ord[i0:i1]
            r_gt = y_gt_ord[i0:i1] - y_zs_ord[i0:i1]
            r_err = y_ps_ord[i0:i1] - y_gt_ord[i0:i1]  # r_ps - r_gt

            # Rank-k projections
            coeffs_ps = U.T @ r_ps  # [B]
            for k in RANK_KS:
                keff = min(k, B)
                if keff == 0:
                    proj_q_by_k[k][i0:i1] = y_zs_ord[i0:i1]
                else:
                    proj_q_by_k[k][i0:i1] = y_zs_ord[i0:i1] + U[:, :keff] @ coeffs_ps[:keff]

            # NTK gradient-flow spectral filter normalized by largest eigenvalue sigma_1^2
            lam_norm = (S ** 2) / ((S[0] ** 2) + 1e-18)
            for tau in NTK_TAUS:
                filt = 1.0 - np.exp(-tau * lam_norm)
                proj_ntk_by_tau[tau][i0:i1] = y_zs_ord[i0:i1] + U @ (filt * coeffs_ps)

            if B == 64:
                st_q = spectral_stats_from_sv(S)
                full_batch_stats_q.append(st_q)

                c_gt = U.T @ r_gt
                c_err = U.T @ r_err
                r_gt_cent = r_gt - np.mean(r_gt)
                r_err_cent = r_err - np.mean(r_err)
                c_gt_cent = U.T @ r_gt_cent
                c_err_cent = U.T @ r_err_cent

                tot_r_gt2.append(float(np.sum(r_gt ** 2)))
                tot_r_ps2.append(float(np.sum(r_ps ** 2)))
                tot_r_err2.append(float(np.sum(r_err ** 2)))
                tot_r_gt_cent2.append(float(np.sum(r_gt_cent ** 2)))
                tot_r_err_cent2.append(float(np.sum(r_err_cent ** 2)))

                for j in range(64):
                    mode_accum[j]["sig2"].append(float(S[j] ** 2))
                    mode_accum[j]["c_gt2"].append(float(c_gt[j] ** 2))
                    mode_accum[j]["c_ps2"].append(float(coeffs_ps[j] ** 2))
                    mode_accum[j]["c_err2"].append(float(c_err[j] ** 2))
                    mode_accum[j]["c_gt_cent2"].append(float(c_gt_cent[j] ** 2))
                    mode_accum[j]["c_err_cent2"].append(float(c_err_cent[j] ** 2))

                # Semantic alignment of u_1, u_2, u_3
                ones_u = np.ones(B, dtype=np.float64) / np.sqrt(B)
                zs_c = y_zs_ord[i0:i1] - np.mean(y_zs_ord[i0:i1])
                v_pc1 = pc1_direction(v_qf_ord[i0:i1])
                t_pc1 = pc1_direction(t_pr_ord[i0:i1])
                for m_rank in (0, 1, 2, 3, 4):
                    um = U[:, m_rank]
                    sem_rows.append({
                        "config": cfg_label,
                        "batch_idx": b_idx,
                        "mode_rank": m_rank + 1,
                        "sigma": float(S[m_rank]),
                        "energy_frac": float((S[m_rank] ** 2) / (np.sum(S ** 2) + 1e-18)),
                        "align_const_mean_shift": unit_abs_corr(um, ones_u),
                        "align_zs_score_slope": unit_abs_corr(um, zs_c),
                        "align_visual_pc1": unit_abs_corr(um, v_pc1),
                        "align_prompt_pc1": unit_abs_corr(um, t_pc1),
                        "align_gate_tech": unit_abs_corr(um, w_ord[i0:i1, 0] - np.mean(w_ord[i0:i1, 0])),
                        "align_gate_aes": unit_abs_corr(um, w_ord[i0:i1, 1] - np.mean(w_ord[i0:i1, 1])),
                        "align_gate_nat": unit_abs_corr(um, w_ord[i0:i1, 2] - np.mean(w_ord[i0:i1, 2])),
                        "align_gate_def": unit_abs_corr(um, w_ord[i0:i1, 3] - np.mean(w_ord[i0:i1, 3])),
                    })

            # On Batch 0 of size 64, also compute J_MLP and J_LN for direct parameter-space comparison!
            if b_idx == 0 and B == 64:
                J_ln = compute_batch_ln_jacobian(model, img_b, ids_b, msk_b)
                _, S_ln = svd_left_via_gram(J_ln)
                st_ln = spectral_stats_from_sv(S_ln)

                J_mlp = compute_batch_mlp_jacobian(model, img_b, ids_b, msk_b)
                _, S_mlp = svd_left_via_gram(J_mlp)
                st_mlp = spectral_stats_from_sv(S_mlp)

                spec_summary_rows.append({"config": cfg_label, "param_group": "Batch0_Query_Only (24,576)", **st_q})
                spec_summary_rows.append({"config": cfg_label, "param_group": "Batch0_LN_Only (66,048)", **st_ln})
                spec_summary_rows.append({"config": cfg_label, "param_group": "Batch0_MLP_IQA_Only (461,569)", **st_mlp})

        # Aggregate mean spectral stats of Query_Only across all BS=64 batches
        df_bq = pd.DataFrame(full_batch_stats_q)
        mean_bq = {col: float(df_bq[col].mean()) for col in df_bq.columns}
        spec_summary_rows.append({"config": cfg_label, "param_group": f"AllBatchesMean_Query_Only (M={len(df_bq)})", **mean_bq})

        # Cumulative signal vs noise energy across modes j = 1..64
        sum_gt2 = float(np.sum(tot_r_gt2)) + 1e-18
        sum_ps2 = float(np.sum(tot_r_ps2)) + 1e-18
        sum_err2 = float(np.sum(tot_r_err2)) + 1e-18
        sum_gt_c2 = float(np.sum(tot_r_gt_cent2)) + 1e-18
        sum_err_c2 = float(np.sum(tot_r_err_cent2)) + 1e-18
        sum_sig2_all = sum(float(np.sum(mode_accum[j]["sig2"])) for j in range(64)) + 1e-18

        cum_sig2 = 0.0
        cum_gt2 = 0.0
        cum_ps2 = 0.0
        cum_err2 = 0.0
        cum_gt_c2 = 0.0
        cum_err_c2 = 0.0
        for j in range(64):
            ms2 = float(np.sum(mode_accum[j]["sig2"]))
            mgt2 = float(np.sum(mode_accum[j]["c_gt2"]))
            mps2 = float(np.sum(mode_accum[j]["c_ps2"]))
            merr2 = float(np.sum(mode_accum[j]["c_err2"]))
            mgtc2 = float(np.sum(mode_accum[j]["c_gt_cent2"]))
            merrc2 = float(np.sum(mode_accum[j]["c_err_cent2"]))

            cum_sig2 += ms2
            cum_gt2 += mgt2
            cum_ps2 += mps2
            cum_err2 += merr2
            cum_gt_c2 += mgtc2
            cum_err_c2 += merrc2

            f_gt = cum_gt2 / sum_gt2
            f_err = cum_err2 / sum_err2
            f_gtc = cum_gt_c2 / sum_gt_c2
            f_errc = cum_err_c2 / sum_err_c2

            per_mode_rows.append({
                "config": cfg_label,
                "mode_k": j + 1,
                "mode_jac_energy_frac": ms2 / sum_sig2_all,
                "cum_jac_energy_frac": cum_sig2 / sum_sig2_all,
                "cum_r_gt_energy_frac": f_gt,
                "cum_r_pseudo_energy_frac": cum_ps2 / sum_ps2,
                "cum_noise_eps_energy_frac": f_err,
                "snr_gain_total": f_gt / (f_err + 1e-12),
                "cum_centered_r_gt_frac": f_gtc,
                "cum_centered_noise_frac": f_errc,
                "snr_gain_centered": f_gtc / (f_errc + 1e-12),
            })

        # Evaluate dataset-wide SRCC/PLCC/MSE for Rank-k Projections and NTK Filters
        gt_orig = sp["gt_np"]
        yp_orig = sp["y_pseudo_np"]
        zs_srcc, zs_plcc = compute_srcc_plcc(sp["pred_zs_np"], gt_orig)
        yp_srcc, yp_plcc = compute_srcc_plcc(yp_orig, gt_orig)

        print(f"\n==================== [Exp 1C | Jacobian SVD] {cfg_label} ====================", flush=True)
        print(
            f"  EffRank(Query_Only) = {mean_bq['shannon_eff_rank']:.2f} (PR={mean_bq['participation_ratio']:.2f}, "
            f"Top1={100*mean_bq['energy_top1']:.1f}%, Top3={100*mean_bq['energy_top3']:.1f}%, Top5={100*mean_bq['energy_top5']:.1f}%)",
            flush=True,
        )

        for k in RANK_KS:
            p_orig = proj_q_by_k[k][inv_perm].astype(np.float32)
            s_gt, p_gt = compute_srcc_plcc(p_orig, gt_orig)
            s_yp, p_yp = compute_srcc_plcc(p_orig, yp_orig)
            mse_gt = float(np.mean((p_orig - gt_orig) ** 2))
            mse_yp = float(np.mean((p_orig - yp_orig) ** 2))
            rank_k_rows.append({
                "config": cfg_label,
                "filter_type": "Truncated_SVD_Rank_k",
                "param": float(k),
                "zs_srcc": float(zs_srcc),
                "ypseudo_srcc": float(yp_srcc),
                "srcc_vs_gt": float(s_gt),
                "plcc_vs_gt": float(p_gt),
                "delta_srcc_vs_zs": float(s_gt - zs_srcc),
                "delta_plcc_vs_zs": float(p_gt - zs_plcc),
                "srcc_vs_ypseudo": float(s_yp),
                "mse_vs_gt": mse_gt,
                "mse_vs_ypseudo": mse_yp,
            })
            if k in (0, 1, 2, 3, 5, 8, 16, 32, 64):
                print(
                    f"  [TruncSVD k={k:2d}] MSE_yp={mse_yp:.5f} | SRCC(y,yp)={s_yp:.4f} | "
                    f"SRCC(y,GT)={s_gt:.4f} ({s_gt - zs_srcc:+.4f}) | PLCC(y,GT)={p_gt:.4f} ({p_gt - zs_plcc:+.4f})",
                    flush=True,
                )

        for tau in NTK_TAUS:
            p_orig = proj_ntk_by_tau[tau][inv_perm].astype(np.float32)
            s_gt, p_gt = compute_srcc_plcc(p_orig, gt_orig)
            s_yp, p_yp = compute_srcc_plcc(p_orig, yp_orig)
            mse_gt = float(np.mean((p_orig - gt_orig) ** 2))
            mse_yp = float(np.mean((p_orig - yp_orig) ** 2))
            rank_k_rows.append({
                "config": cfg_label,
                "filter_type": "NTK_GradientFlow_Tau",
                "param": float(tau),
                "zs_srcc": float(zs_srcc),
                "ypseudo_srcc": float(yp_srcc),
                "srcc_vs_gt": float(s_gt),
                "plcc_vs_gt": float(p_gt),
                "delta_srcc_vs_zs": float(s_gt - zs_srcc),
                "delta_plcc_vs_zs": float(p_gt - zs_plcc),
                "srcc_vs_ypseudo": float(s_yp),
                "mse_vs_gt": mse_gt,
                "mse_vs_ypseudo": mse_yp,
            })

        pd.DataFrame(spec_summary_rows).to_csv(SPEC_SUMMARY_CSV, index=False)
        pd.DataFrame(per_mode_rows).to_csv(SPEC_MODES_CSV, index=False)
        pd.DataFrame(rank_k_rows).to_csv(RANK_K_CSV, index=False)
        pd.DataFrame(sem_rows).to_csv(SEMANTICS_CSV, index=False)

    peak_vram = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if torch.cuda.is_available() else 0.0
    print(f"\n[Exp 1C] Completed in {time.time() - t0:.1f}s (Peak VRAM: {peak_vram:.1f} MB).", flush=True)
    print(f"  Spectrum Summary : {SPEC_SUMMARY_CSV}", flush=True)
    print(f"  Per-Mode SNR     : {SPEC_MODES_CSV}", flush=True)
    print(f"  Rank-k / NTK CSV : {RANK_K_CSV}", flush=True)
    print(f"  Mode Semantics   : {SEMANTICS_CSV}", flush=True)


if __name__ == "__main__":
    main()
