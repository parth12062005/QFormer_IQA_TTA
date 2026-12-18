#!/home/ovais/miniconda/envs/qwen_vl/bin/python
"""
Experiment 4A (Fast-Track, <1.6 GiB VRAM Safe) — Direct Inner Product with the True Ground-Truth Oracle Gradient
nabla_Q L_GT-Oracle & Exact Jacobian-Projected Teacher-Noise / Multi-Loss Trust-Region Geometry in R^24576.

Runs on the 5 key splits:
  1. `EvalMI-Val (800)` [in-distribution negative control, mask_self=True]
  2. `AGIQA-20K (1320)`
  3. `Q-Eval (800)`
  4. `AGHI-QA (800)`
  5. `HPDv2 (800)` [continuous GT Oracle + exact human-preference pairwise hinge Oracle]

Tracks the 2 primary trajectories (`07_Only_PriorMSE` and `00_Full_4Loss`, plus `RandomBS64_Only_PriorMSE` on `AGIQA-20K`)
at `PROBE_STEPS = (0, 5, 10, 20)` with `max_step = 20`, saving CSVs incrementally after EVERY trajectory!
"""

import os
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["MPLCONFIGDIR"] = "/tmp/mpl_cache"

import sys
import time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

torch.set_num_threads(4)

sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/scratch/ypseudo_paradox_agents/agent_4")
from agent4_utils import (
    AGENT4_DIR,
    BETA_UNIV,
    AMP_GRAD_SCALE,
    PairwiseRankingLoss,
    compute_srcc_plcc,
    compute_weighted_aux_cosine_loss,
    set_seed,
    load_seed42_models,
    load_shared_embeddings_and_gallery,
    load_all_datasets,
    build_batches_by_mode,
    extract_stage1_all_signals,
    choose_adaptive_micro_bs,
    forward_cached_batch_fast,
)

PROBE_STEPS = (0, 5, 10, 15, 20)


def grad_cos(g1, g2):
    n1 = torch.norm(g1)
    n2 = torch.norm(g2)
    if float(n1) < 1e-12 or float(n2) < 1e-12:
        return np.nan
    return float(torch.dot(g1, g2) / (n1 * n2))


def build_within_batch_hpd_pairs(df_pairs, d_hpd, idxs_cpu):
    if df_pairs is None:
        return None
    df_h = d_hpd["df"]
    glob_to_loc = {int(g_i): loc_i for loc_i, g_i in enumerate(idxs_cpu.tolist())}
    im_pr_to_loc = {}
    im_to_loc = {}
    for g_i, loc_i in glob_to_loc.items():
        im = str(df_h.iloc[g_i]["image_name"]).strip()
        pr = str(df_h.iloc[g_i]["prompt"]).strip()
        im_pr_to_loc[(im, pr)] = loc_i
        im_to_loc[im] = loc_i

    l1_idx, l2_idx, signs = [], [], []
    for _, r in df_pairs.iterrows():
        im1, im2 = str(r["Image1"]).strip(), str(r["Image2"]).strip()
        pr = str(r["Prompt"]).strip()
        loc1 = im_pr_to_loc.get((im1, pr), im_to_loc.get(im1, -1))
        loc2 = im_pr_to_loc.get((im2, pr), im_to_loc.get(im2, -1))
        if loc1 >= 0 and loc2 >= 0 and loc1 != loc2:
            lb1, lb2 = float(r["Label1"]), float(r["Label2"])
            if lb1 != lb2:
                sgn = 1.0 if lb1 < lb2 else -1.0
                l1_idx.append(loc1)
                l2_idx.append(loc2)
                signs.append(sgn)
    if not l1_idx:
        return None
    return (
        torch.tensor(l1_idx, dtype=torch.long),
        torch.tensor(l2_idx, dtype=torch.long),
        torch.tensor(signs, dtype=torch.float32),
    )


def run_gradient_audit_trajectory(
    ds_name,
    traj_name,
    model,
    meta_net,
    d_dict,
    s1,
    tok_batches,
    step_weights,
    device,
    pairs_df=None,
    fast_pair_fn=None,
    lr=1e-3,
    micro_bs=16,
):
    w_d10_step, w_itc_step, w_pri_step, w_cos_step = step_weights
    max_step = max(PROBE_STEPS)
    rank_loss_fn = PairwiseRankingLoss(margin=0.025)

    for p in meta_net.parameters():
        p.requires_grad_(False)
    meta_net.eval()

    for p in model.parameters():
        p.requires_grad_(False)
    model.model.query_tokens.requires_grad_(True)
    model.eval()

    q_param = model.model.query_tokens
    q_snap = q_param.detach().clone()

    N = s1["N"]
    gt_t = s1["gt_t"]
    gt_np = s1["gt_np"]
    y_prior_np = s1["y_prior_np"]
    y_inloop_t = torch.from_numpy(y_prior_np).float()
    w_cpu = s1["w_cpu"]
    t_prompt_all = s1["t_prompt_cpu"]

    pure_preds = {s: torch.zeros(N, dtype=torch.float32) for s in PROBE_STEPS}
    batch_records = []

    need_l10_nonprobe = w_d10_step > 0.0
    need_itc_nonprobe = w_itc_step > 0.0

    for b_id, b in enumerate(tok_batches):
        idxs_cpu = b["idxs"]
        B = len(idxs_cpu)
        img_emb_all = b["img_emb"]
        input_ids_all = b["input_ids"]
        mm_mask_all = b["mm_mask"]
        tgt_embs_all = b["tgt_embs"]
        has_emb_all = b["has_emb"]
        v_tot = float(has_emb_all.bool().sum().item())
        text_feat_all = b["text_feat_fixed"]

        w_b_all = w_cpu[idxs_cpu]
        y_inloop_all = y_inloop_t[idxs_cpu]
        gt_b_all = gt_t[idxs_cpu]
        tp_b_all = t_prompt_all[idxs_cpu]

        hpd_loc_pairs = build_within_batch_hpd_pairs(pairs_df, d_dict, idxs_cpu)
        if hpd_loc_pairs is not None:
            hpd_i1, hpd_i2, hpd_sgn = [t.to(device) for t in hpd_loc_pairs]

        optimizer = torch.optim.AdamW([q_param], lr=lr)

        for s in range(0, max_step + 1):
            is_probe = s in PROBE_STEPS
            optimizer.zero_grad()

            if is_probe:
                gt_b_dev = gt_b_all.to(device, non_blocking=True)
                yi_b_dev = y_inloop_all.to(device, non_blocking=True)

                g_d10 = torch.zeros(24576, dtype=torch.float32, device=device)
                g_itc = torch.zeros(24576, dtype=torch.float32, device=device)
                g_pri = torch.zeros(24576, dtype=torch.float32, device=device)
                g_cos = torch.zeros(24576, dtype=torch.float32, device=device)
                g_gt_mse = torch.zeros(24576, dtype=torch.float32, device=device)
                g_gt_rank = torch.zeros(24576, dtype=torch.float32, device=device)
                g_hpd_pair = torch.zeros(24576, dtype=torch.float32, device=device) if hpd_loc_pairs is not None else None
                l_d10_sum = 0.0

                if B <= micro_bs:
                    out_m = forward_cached_batch_fast(
                        model,
                        img_emb_all.to(device, dtype=torch.float32, non_blocking=True),
                        input_ids_all.to(device, non_blocking=True),
                        mm_mask_all.to(device, non_blocking=True),
                        need_l10=True,
                        need_itc=True,
                    )
                    pm_m = out_m["pred_mm"]
                    pred_mm_det = pm_m.detach()
                    pure_preds[s][idxs_cpu] = pred_mm_det.cpu()

                    z_var = pred_mm_det.clone().requires_grad_(True)
                    l_gt_mse_val = F.mse_loss(z_var, gt_b_dev)
                    c_gt_mse = torch.autograd.grad(l_gt_mse_val, z_var, retain_graph=True)[0].detach()
                    l_pri_val = F.mse_loss(z_var, yi_b_dev)
                    c_pri = torch.autograd.grad(l_pri_val, z_var, retain_graph=True)[0].detach()
                    if B >= 2:
                        l_rnk_val = rank_loss_fn(z_var, gt_b_dev)
                        c_gt_rank = (
                            torch.autograd.grad(l_rnk_val, z_var, retain_graph=True)[0].detach()
                            if l_rnk_val.requires_grad
                            else torch.zeros_like(c_gt_mse)
                        )
                    else:
                        c_gt_rank = torch.zeros_like(c_gt_mse)

                    c_hpd = None
                    if hpd_loc_pairs is not None:
                        diff_p = z_var[hpd_i1] - z_var[hpd_i2]
                        l_hpd_val = F.relu(0.025 - hpd_sgn * diff_p).mean()
                        c_hpd = (
                            torch.autograd.grad(l_hpd_val, z_var, retain_graph=False)[0].detach()
                            if l_hpd_val.requires_grad
                            else torch.zeros_like(c_gt_mse)
                        )

                    he_m = has_emb_all.to(device, non_blocking=True)
                    if v_tot > 0.0:
                        l_d10_m = compute_weighted_aux_cosine_loss(
                            out_m["pred_embs_l10"],
                            tgt_embs_all.to(device, non_blocking=True),
                            he_m,
                            w_b_all.to(device, non_blocking=True),
                        )
                        l_d10_sum = float(l_d10_m.item())
                        g_d10 = (
                            torch.autograd.grad(AMP_GRAD_SCALE * l_d10_m, q_param, retain_graph=True)[0]
                            .detach()
                            .float()
                            .flatten()
                            / AMP_GRAD_SCALE
                        )

                    tf_m = text_feat_all.to(device, non_blocking=True)
                    mm_norm_m = F.normalize(out_m["mm_proj"], dim=-1)
                    l_itc_m = (1.0 - (mm_norm_m * tf_m).sum(dim=-1)).mean()
                    g_itc = (
                        torch.autograd.grad(AMP_GRAD_SCALE * l_itc_m, q_param, retain_graph=True)[0]
                        .detach()
                        .float()
                        .flatten()
                        / AMP_GRAD_SCALE
                    )

                    tp_m = tp_b_all.to(device, non_blocking=True)
                    v_qf_m = F.normalize(out_m["mm_mean"], dim=-1)
                    _, _, _, _, _, y_cos_m = meta_net(tp_m, v_qf_m)
                    l_cos_m = F.mse_loss(y_cos_m, yi_b_dev)
                    g_cos = (
                        torch.autograd.grad(AMP_GRAD_SCALE * l_cos_m, q_param, retain_graph=True)[0]
                        .detach()
                        .float()
                        .flatten()
                        / AMP_GRAD_SCALE
                    )

                    need_rnk = bool(c_gt_rank.abs().sum() > 0)
                    need_hpd = bool(c_hpd is not None and c_hpd.abs().sum() > 0)
                    g_pri = (
                        torch.autograd.grad((pm_m * (AMP_GRAD_SCALE * c_pri)).sum(), q_param, retain_graph=True)[0]
                        .detach()
                        .float()
                        .flatten()
                        / AMP_GRAD_SCALE
                    )
                    g_gt_mse = (
                        torch.autograd.grad(
                            (pm_m * (AMP_GRAD_SCALE * c_gt_mse)).sum(),
                            q_param,
                            retain_graph=(need_rnk or need_hpd),
                        )[0]
                        .detach()
                        .float()
                        .flatten()
                        / AMP_GRAD_SCALE
                    )
                    if need_rnk:
                        g_gt_rank = (
                            torch.autograd.grad(
                                (pm_m * (AMP_GRAD_SCALE * c_gt_rank)).sum(), q_param, retain_graph=need_hpd
                            )[0]
                            .detach()
                            .float()
                            .flatten()
                            / AMP_GRAD_SCALE
                        )
                    if need_hpd:
                        g_hpd_pair = (
                            torch.autograd.grad(
                                (pm_m * (AMP_GRAD_SCALE * c_hpd)).sum(), q_param, retain_graph=False
                            )[0]
                            .detach()
                            .float()
                            .flatten()
                            / AMP_GRAD_SCALE
                        )
                else:
                    pred_mm_det = torch.zeros(B, dtype=torch.float32, device=device)
                    with torch.no_grad():
                        for m0 in range(0, B, micro_bs):
                            m1 = min(m0 + micro_bs, B)
                            out_ng = forward_cached_batch_fast(
                                model,
                                img_emb_all[m0:m1].to(device, dtype=torch.float32, non_blocking=True),
                                input_ids_all[m0:m1].to(device, non_blocking=True),
                                mm_mask_all[m0:m1].to(device, non_blocking=True),
                                need_l10=False,
                                need_itc=False,
                            )
                            pred_mm_det[m0:m1] = out_ng["pred_mm"]

                    pure_preds[s][idxs_cpu] = pred_mm_det.cpu()
                    z_var = pred_mm_det.clone().requires_grad_(True)
                    l_gt_mse_val = F.mse_loss(z_var, gt_b_dev)
                    c_gt_mse = torch.autograd.grad(l_gt_mse_val, z_var, retain_graph=True)[0].detach()
                    l_pri_val = F.mse_loss(z_var, yi_b_dev)
                    c_pri = torch.autograd.grad(l_pri_val, z_var, retain_graph=True)[0].detach()
                    if B >= 2:
                        l_rnk_val = rank_loss_fn(z_var, gt_b_dev)
                        c_gt_rank = (
                            torch.autograd.grad(l_rnk_val, z_var, retain_graph=True)[0].detach()
                            if l_rnk_val.requires_grad
                            else torch.zeros_like(c_gt_mse)
                        )
                    else:
                        c_gt_rank = torch.zeros_like(c_gt_mse)

                    c_hpd = None
                    if hpd_loc_pairs is not None:
                        diff_p = z_var[hpd_i1] - z_var[hpd_i2]
                        l_hpd_val = F.relu(0.025 - hpd_sgn * diff_p).mean()
                        c_hpd = (
                            torch.autograd.grad(l_hpd_val, z_var, retain_graph=False)[0].detach()
                            if l_hpd_val.requires_grad
                            else torch.zeros_like(c_gt_mse)
                        )

                    for m0 in range(0, B, micro_bs):
                        m1 = min(m0 + micro_bs, B)
                        scale_b = float(m1 - m0) / float(B)
                        out_m = forward_cached_batch_fast(
                            model,
                            img_emb_all[m0:m1].to(device, dtype=torch.float32, non_blocking=True),
                            input_ids_all[m0:m1].to(device, non_blocking=True),
                            mm_mask_all[m0:m1].to(device, non_blocking=True),
                            need_l10=True,
                            need_itc=True,
                        )
                        pm_m = out_m["pred_mm"]

                        he_m = has_emb_all[m0:m1].to(device, non_blocking=True)
                        v_m = float(he_m.bool().sum().item())
                        if v_m > 0.0 and v_tot > 0.0:
                            l_d10_m = (v_m / v_tot) * compute_weighted_aux_cosine_loss(
                                out_m["pred_embs_l10"],
                                tgt_embs_all[m0:m1].to(device, non_blocking=True),
                                he_m,
                                w_b_all[m0:m1].to(device, non_blocking=True),
                            )
                            l_d10_sum += float(l_d10_m.item())
                            g_d10 += (
                                torch.autograd.grad(AMP_GRAD_SCALE * l_d10_m, q_param, retain_graph=True)[0]
                                .detach()
                                .float()
                                .flatten()
                                / AMP_GRAD_SCALE
                            )

                        tf_m = text_feat_all[m0:m1].to(device, non_blocking=True)
                        mm_norm_m = F.normalize(out_m["mm_proj"], dim=-1)
                        l_itc_m = scale_b * (1.0 - (mm_norm_m * tf_m).sum(dim=-1)).mean()
                        g_itc += (
                            torch.autograd.grad(AMP_GRAD_SCALE * l_itc_m, q_param, retain_graph=True)[0]
                            .detach()
                            .float()
                            .flatten()
                            / AMP_GRAD_SCALE
                        )

                        yi_m = yi_b_dev[m0:m1]
                        tp_m = tp_b_all[m0:m1].to(device, non_blocking=True)
                        v_qf_m = F.normalize(out_m["mm_mean"], dim=-1)
                        _, _, _, _, _, y_cos_m = meta_net(tp_m, v_qf_m)
                        l_cos_m = scale_b * F.mse_loss(y_cos_m, yi_m)
                        g_cos += (
                            torch.autograd.grad(AMP_GRAD_SCALE * l_cos_m, q_param, retain_graph=True)[0]
                            .detach()
                            .float()
                            .flatten()
                            / AMP_GRAD_SCALE
                        )

                        need_rnk = bool(c_gt_rank[m0:m1].abs().sum() > 0)
                        need_hpd = bool(c_hpd is not None and c_hpd[m0:m1].abs().sum() > 0)
                        g_pri += (
                            torch.autograd.grad(
                                (pm_m * (AMP_GRAD_SCALE * c_pri[m0:m1])).sum(), q_param, retain_graph=True
                            )[0]
                            .detach()
                            .float()
                            .flatten()
                            / AMP_GRAD_SCALE
                        )
                        g_gt_mse += (
                            torch.autograd.grad(
                                (pm_m * (AMP_GRAD_SCALE * c_gt_mse[m0:m1])).sum(),
                                q_param,
                                retain_graph=(need_rnk or need_hpd),
                            )[0]
                            .detach()
                            .float()
                            .flatten()
                            / AMP_GRAD_SCALE
                        )
                        if need_rnk:
                            g_gt_rank += (
                                torch.autograd.grad(
                                    (pm_m * (AMP_GRAD_SCALE * c_gt_rank[m0:m1])).sum(),
                                    q_param,
                                    retain_graph=need_hpd,
                                )[0]
                                .detach()
                                .float()
                                .flatten()
                                / AMP_GRAD_SCALE
                            )
                        if need_hpd:
                            g_hpd_pair += (
                                torch.autograd.grad(
                                    (pm_m * (AMP_GRAD_SCALE * c_hpd[m0:m1])).sum(), q_param, retain_graph=False
                                )[0]
                                .detach()
                                .float()
                                .flatten()
                                / AMP_GRAD_SCALE
                            )

                g_gt_oracle = g_gt_mse + 0.5 * g_gt_rank
                g_full4 = 1.00 * g_d10 + 0.20 * g_itc + 0.40 * g_pri + 0.15 * g_cos
                g_nodesc10 = 0.20 * g_itc + 0.40 * g_pri + 0.15 * g_cos
                g_noprior = 1.00 * g_d10 + 0.20 * g_itc + 0.15 * g_cos

                u_eps = g_gt_mse
                u_eta = g_gt_mse - g_pri
                eps_b = (pred_mm_det - gt_b_dev)
                eta_b = (yi_b_dev - gt_b_dev)
                scalar_eps_rms = float(torch.sqrt(torch.mean(eps_b ** 2)))
                scalar_eta_rms = float(torch.sqrt(torch.mean(eta_b ** 2)))
                jac_eps_norm = float(torch.norm(u_eps))
                jac_eta_norm = float(torch.norm(u_eta))

                batch_records.append({
                    "dataset": ds_name,
                    "trajectory": traj_name,
                    "step": s,
                    "batch_id": b_id,
                    "batch_size": B,
                    "cos_Prior_vs_GTOracle": grad_cos(g_pri, g_gt_oracle),
                    "cos_Desc10_vs_GTOracle": grad_cos(g_d10, g_gt_oracle),
                    "cos_ITC_vs_GTOracle": grad_cos(g_itc, g_gt_oracle),
                    "cos_Cos128_vs_GTOracle": grad_cos(g_cos, g_gt_oracle),
                    "cos_Full4_vs_GTOracle": grad_cos(g_full4, g_gt_oracle),
                    "cos_NoDesc10_vs_GTOracle": grad_cos(g_nodesc10, g_gt_oracle),
                    "cos_NoPrior_vs_GTOracle": grad_cos(g_noprior, g_gt_oracle),
                    "cos_Prior_vs_GTMSE": grad_cos(g_pri, g_gt_mse),
                    "cos_Desc10_vs_GTMSE": grad_cos(g_d10, g_gt_mse),
                    "cos_ITC_vs_GTMSE": grad_cos(g_itc, g_gt_mse),
                    "cos_Cos128_vs_GTMSE": grad_cos(g_cos, g_gt_mse),
                    "cos_Full4_vs_GTMSE": grad_cos(g_full4, g_gt_mse),
                    "cos_Prior_vs_GTRank": grad_cos(g_pri, g_gt_rank),
                    "cos_Desc10_vs_GTRank": grad_cos(g_d10, g_gt_rank),
                    "cos_ITC_vs_GTRank": grad_cos(g_itc, g_gt_rank),
                    "cos_Cos128_vs_GTRank": grad_cos(g_cos, g_gt_rank),
                    "cos_Full4_vs_GTRank": grad_cos(g_full4, g_gt_rank),
                    "cos_Prior_vs_GTHPDPair": grad_cos(g_pri, g_hpd_pair) if g_hpd_pair is not None else np.nan,
                    "cos_Desc10_vs_GTHPDPair": grad_cos(g_d10, g_hpd_pair) if g_hpd_pair is not None else np.nan,
                    "cos_Full4_vs_GTHPDPair": grad_cos(g_full4, g_hpd_pair) if g_hpd_pair is not None else np.nan,
                    "cos_Prior_vs_Desc10": grad_cos(g_pri, g_d10),
                    "cos_Prior_vs_ITC": grad_cos(g_pri, g_itc),
                    "cos_Prior_vs_Cos128": grad_cos(g_pri, g_cos),
                    "cos_Desc10_step_vs_HarmfulTeacherNoise": grad_cos(-g_d10, u_eta),
                    "cos_JacEps_vs_JacEta": grad_cos(u_eps, u_eta),
                    "norm_g_GTOracle": float(torch.norm(g_gt_oracle)),
                    "norm_g_GTMSE": jac_eps_norm,
                    "norm_g_GTRank": float(torch.norm(g_gt_rank)),
                    "norm_g_Prior_unw": float(torch.norm(g_pri)),
                    "norm_g_Desc10_unw": float(torch.norm(g_d10)),
                    "norm_g_ITC_unw": float(torch.norm(g_itc)),
                    "norm_g_Cos128_unw": float(torch.norm(g_cos)),
                    "norm_g_Full4": float(torch.norm(g_full4)),
                    "norm_JacEta_TeacherNoise": jac_eta_norm,
                    "scalar_ratio_eta_over_eps": float(scalar_eta_rms / (scalar_eps_rms + 1e-12)),
                    "jacobian_ratio_Jeta_over_Jeps": float(jac_eta_norm / (jac_eps_norm + 1e-12)),
                    "jacobian_noise_suppression_factor": float(
                        (jac_eta_norm / (jac_eps_norm + 1e-12)) / ((scalar_eta_rms / (scalar_eps_rms + 1e-12)) + 1e-12)
                    ),
                    "loss_PriorMSE": float(l_pri_val.item()),
                    "loss_GTMSE": float(l_gt_mse_val.item()),
                    "loss_Desc10": l_d10_sum,
                })

                if s < max_step:
                    g_step = w_d10_step * g_d10 + w_itc_step * g_itc + w_pri_step * g_pri + w_cos_step * g_cos
                    q_param.grad = g_step.view_as(q_param).clone()
                    optimizer.step()
            else:
                for m0 in range(0, B, micro_bs):
                    m1 = min(m0 + micro_bs, B)
                    scale_b = float(m1 - m0) / float(B)
                    out_m = forward_cached_batch_fast(
                        model,
                        img_emb_all[m0:m1].to(device, dtype=torch.float32, non_blocking=True),
                        input_ids_all[m0:m1].to(device, non_blocking=True),
                        mm_mask_all[m0:m1].to(device, non_blocking=True),
                        need_l10=need_l10_nonprobe,
                        need_itc=need_itc_nonprobe,
                    )
                    loss_m = torch.tensor(0.0, device=device)
                    if need_l10_nonprobe and v_tot > 0.0:
                        he_m = has_emb_all[m0:m1].to(device, non_blocking=True)
                        v_m = float(he_m.bool().sum().item())
                        if v_m > 0.0:
                            loss_m = loss_m + w_d10_step * (v_m / v_tot) * compute_weighted_aux_cosine_loss(
                                out_m["pred_embs_l10"],
                                tgt_embs_all[m0:m1].to(device, non_blocking=True),
                                he_m,
                                w_b_all[m0:m1].to(device, non_blocking=True),
                            )
                    if need_itc_nonprobe:
                        tf_m = text_feat_all[m0:m1].to(device, non_blocking=True)
                        mm_norm_m = F.normalize(out_m["mm_proj"], dim=-1)
                        loss_m = loss_m + w_itc_step * scale_b * (1.0 - (mm_norm_m * tf_m).sum(dim=-1)).mean()
                    if w_pri_step > 0.0:
                        yi_m = y_inloop_all[m0:m1].to(device, non_blocking=True)
                        loss_m = loss_m + w_pri_step * scale_b * F.mse_loss(out_m["pred_mm"], yi_m)
                    if w_cos_step > 0.0:
                        yi_m = y_inloop_all[m0:m1].to(device, non_blocking=True)
                        tp_m = tp_b_all[m0:m1].to(device, non_blocking=True)
                        v_qf_m = F.normalize(out_m["mm_mean"], dim=-1)
                        _, _, _, _, _, y_cos_m = meta_net(tp_m, v_qf_m)
                        loss_m = loss_m + w_cos_step * scale_b * F.mse_loss(y_cos_m, yi_m)
                    (AMP_GRAD_SCALE * loss_m).backward()
                if q_param.grad is not None:
                    q_param.grad.mul_(1.0 / AMP_GRAD_SCALE)
                optimizer.step()

        with torch.no_grad():
            q_param.copy_(q_snap)
        assert torch.equal(q_param, q_snap), "Episodic reset failed!"

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    df_b = pd.DataFrame(batch_records)
    summary_rows = []
    metric_cols = [c for c in df_b.columns if c not in ("dataset", "trajectory", "step", "batch_id", "batch_size")]

    for s in PROBE_STEPS:
        sub = df_b[df_b["step"] == s]
        weights_b = sub["batch_size"].values.astype(np.float64)
        p_np = pure_preds[s].numpy()
        b_np = (1.0 - BETA_UNIV) * p_np + BETA_UNIV * y_prior_np
        p_srcc, p_plcc = compute_srcc_plcc(p_np, gt_np)
        b_srcc, b_plcc = compute_srcc_plcc(b_np, gt_np)
        p_pair = fast_pair_fn(p_np) if fast_pair_fn is not None else np.nan
        b_pair = fast_pair_fn(b_np) if fast_pair_fn is not None else np.nan
        p_mse = float(np.mean((p_np - gt_np) ** 2))

        rec = {
            "dataset": ds_name,
            "trajectory": traj_name,
            "step": s,
            "n_batches": len(sub),
            "pure_srcc": float(p_srcc),
            "pure_plcc": float(p_plcc),
            "pure_pair_acc": float(p_pair) if not np.isnan(p_pair) else np.nan,
            "pure_mse_gt": p_mse,
            "blend_srcc": float(b_srcc),
            "blend_plcc": float(b_plcc),
            "blend_pair_acc": float(b_pair) if not np.isnan(b_pair) else np.nan,
            "pct_batches_Prior_pos_GTOracle": float((sub["cos_Prior_vs_GTOracle"] > 0).mean() * 100.0),
            "pct_batches_Full4_pos_GTOracle": float((sub["cos_Full4_vs_GTOracle"] > 0).mean() * 100.0),
        }
        for mc in metric_cols:
            vals = sub[mc].values.astype(np.float64)
            valid = ~np.isnan(vals)
            rec[mc] = float(np.average(vals[valid], weights=weights_b[valid])) if valid.any() else np.nan
        summary_rows.append(rec)

    return summary_rows, batch_records


def main():
    t0 = time.time()
    set_seed(42)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[Agent 4 | Exp 4A Fast-Track] Running True-GT Oracle Gradient Alignment Audit in R^24576 on {device}", flush=True)

    model, meta_net = load_seed42_models(device)
    merged_emb, galleries, a3k_emb = load_shared_embeddings_and_gallery(device)
    datasets = load_all_datasets(device, a3k_emb, include_extended=False)

    key_5_splits = [
        "EvalMI-Val (800)",
        "AGIQA-20K (1320)",
        "Q-Eval (800)",
        "AGHI-QA (800)",
        "HPDv2 (800)",
    ]

    all_summary_rows = []
    all_batch_rows = []
    sum_csv = os.path.join(AGENT4_DIR, "exp4a_oracle_gradient_cosines_summary.csv")
    bat_csv = os.path.join(AGENT4_DIR, "exp4a_oracle_gradient_per_batch.csv")

    for ds_name in key_5_splits:
        t_ds = time.time()
        info = datasets[ds_name]
        s1 = extract_stage1_all_signals(
            model,
            meta_net,
            info["d_dict"],
            merged_emb,
            galleries,
            device,
            ds_idx=info["ds_idx"],
            mask_self=info["mask_self"],
        )

        trajectories = [
            ("PromptCoherent_Traj_Only_PriorMSE", s1["tok_pc_seed42"], (0.00, 0.00, 0.40, 0.00)),
            ("PromptCoherent_Traj_Full_4Loss", s1["tok_pc_seed42"], (1.00, 0.20, 0.40, 0.15)),
        ]
        if ds_name == "AGIQA-20K (1320)":
            tok_rand = build_batches_by_mode(
                model, info["d_dict"], mode="random", seed=42, ds_idx=info["ds_idx"], batch_size=64
            )
            trajectories.append(("RandomBS64_Traj_Only_PriorMSE", tok_rand, (0.00, 0.00, 0.40, 0.00)))

        print(f"\n=== [{ds_name}] Running {len(trajectories)} Oracle-Gradient Trajectories ===", flush=True)
        for traj_name, tok_b, w_step in trajectories:
            m_bs = choose_adaptive_micro_bs(device)
            sum_r, bat_r = run_gradient_audit_trajectory(
                ds_name,
                traj_name,
                model,
                meta_net,
                info["d_dict"],
                s1,
                tok_b,
                w_step,
                device,
                pairs_df=info["pairs_df"],
                fast_pair_fn=info["fast_pair_fn"],
                lr=1e-3,
                micro_bs=m_bs,
            )
            all_summary_rows.extend(sum_r)
            all_batch_rows.extend(bat_r)

            pd.DataFrame(all_summary_rows).to_csv(sum_csv, index=False)
            pd.DataFrame(all_batch_rows).to_csv(bat_csv, index=False)

            r0 = sum_r[0]
            r20 = sum_r[-1]
            print(
                f"  [{traj_name}] "
                f"s=0: cos(Prior,Orc)={r0['cos_Prior_vs_GTOracle']:+.4f}, cos(Desc10,Orc)={r0['cos_Desc10_vs_GTOracle']:+.4f}, "
                f"cos(Full4,Orc)={r0['cos_Full4_vs_GTOracle']:+.4f}, J_suppress={r0['jacobian_noise_suppression_factor']:.3f} "
                f"--> s=20: cos(Prior,Orc)={r20['cos_Prior_vs_GTOracle']:+.4f}, cos(Desc10,Orc)={r20['cos_Desc10_vs_GTOracle']:+.4f}, "
                f"cos(Full4,Orc)={r20['cos_Full4_vs_GTOracle']:+.4f}, cos(-Desc10,+Jeta)={r20['cos_Desc10_step_vs_HarmfulTeacherNoise']:+.4f} "
                f"| PureSRCC: {r0['pure_srcc']:.4f}->{r20['pure_srcc']:.4f}",
                flush=True,
            )
        print(f"  ✓ Saved {ds_name} incrementally in {time.time() - t_ds:.1f}s.", flush=True)

    print(f"\n✓ Exp 4A Fast-Track Complete in {time.time() - t0:.1f}s -> {sum_csv}", flush=True)


if __name__ == "__main__":
    main()
