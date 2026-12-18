#!/home/ovais/miniconda/envs/qwen_vl/bin/python
"""
Full-Test-Set 5-Seed (`Seeds = [42, 43, 44, 45, 46]`) Leave-One-Out (LOO) & One-Loss-Only
Stage-2 Episodic TTA Ablation Study (`Prompt-Coherent Batching`, Universal beta = 0.25 + Pure beta = 0.00)

Covers All Whole Test Sets (Excluding PKU):
  1. `AGHI-QA (Full = 800)`                  -> Reused from `stage2_tta_5seeds_raw.csv` (already full 800)
  2. `AGIQA-20K (Full = 1320)`               -> Reused from `stage2_tta_5seeds_raw.csv` (already full 1,320)
  3. `AGIQA-3K (Full = 800)`                 -> Reused from `stage2_tta_5seeds_raw.csv` (full 800 benchmark)
  4. `AGIQA-3K-Test (529)`                   -> Newly evaluated across 5 seeds x 9 variants (strict official test split)
  5. `HPDv2-Full (3539 / 7725 pairs)`        -> Newly evaluated across 5 seeds x 9 variants (all 7,725 pairs)
  6. `Q-Eval-Full (8566)`                    -> Newly evaluated across 5 seeds x 9 variants (all 8,566 valid test images)

Outputs saved incrementally (crash-safe & resumable) to:
  `/home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/ablation_5seed_loo_single/`
    - `full_test_stage2_tta_5seeds_raw.csv`
    - `full_test_step20_uniform_summary.csv`
    - `full_test_step15_uniform_summary.csv`
    - `full_test_step20_loo_and_single_loss_ablation.tex`
"""

import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["MPLCONFIGDIR"] = "/tmp/mpl_cache"

import gc
import sys
import time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/scratch")
from train_qformer_best_of_all_v2 import (
    compute_srcc_plcc,
    EMBEDDINGS_PT,
    CROSS_EMBEDDINGS_PT,
    OUT_DIR,
)
from train_eval_4aspect_metagate import (
    load_per_aspect_desc_df,
)
from train_eval_metanet_full3k_ae50_softmax import (
    GALLERY_CACHE_PT,
    EVALMI_METAGATE_BUNDLE_PT,
    HPD_FEATURES_CACHE_PT,
    set_seed,
)
from eval_balanced_800_all_datasets import QEVAL_FULL_CACHE_PT
from eval_hpd_benchmark import HPD_CSV
from ablation_clean_384d_unshared_metanet import CleanMetaNet
from run_a3k_and_pku_800_marq_tta import build_data_dict
from run_full_test_5seed_prompt_coherent_tta import (
    LightweightL10OnlyMeanPoolQFormer,
    prepare_ordered_cache_arrays,
    build_prompt_coherent_batches,
    extract_stage1_features_pureret_full,
    eval_hpd_metrics_safe,
)
from run_5seed_loo_and_single_loss_ablations import (
    STAGE2_VARIANTS,
    run_stage2_loss_variant_tta,
)

SEEDS = [42, 43, 44, 45, 46]
ALPHA_COS = 0.08
BETA_UNIV = 0.25
REPORT_STEPS = (0, 1, 5, 10, 15, 20, 25)

SEED_CKPT_DIR = os.path.join(OUT_DIR, "multi_seed_5run")
ABL_OUT_DIR = os.path.join(OUT_DIR, "ablation_5seed_loo_single")
os.makedirs(ABL_OUT_DIR, exist_ok=True)

PREV_RAW_CSV = os.path.join(ABL_OUT_DIR, "stage2_tta_5seeds_raw.csv")
FULL_RAW_CSV = os.path.join(ABL_OUT_DIR, "full_test_stage2_tta_5seeds_raw.csv")
SUM_S20_CSV = os.path.join(ABL_OUT_DIR, "full_test_step20_uniform_summary.csv")
SUM_S15_CSV = os.path.join(ABL_OUT_DIR, "full_test_step15_uniform_summary.csv")
TEX_S20_PATH = os.path.join(ABL_OUT_DIR, "full_test_step20_loo_and_single_loss_ablation.tex")

FULL_DATASET_ORDER = [
    "AGHI-QA (Full = 800)",
    "AGIQA-20K (Full = 1320)",
    "AGIQA-3K-Test (529)",
    "AGIQA-3K (Full = 800)",
    "Q-Eval-Full (8566)",
    "HPDv2-Full (3539 / 7725 pairs)",
]

VAR_DISPLAY_ORDER = [
    "00_Full_4Loss",
    "01_LOO_NoDesc10",
    "03_LOO_NoPriorMSE",
    "02_LOO_NoITC",
    "04_LOO_NoCos128",
    "05_Only_Desc10",
    "07_Only_PriorMSE",
    "06_Only_ITC",
    "08_Only_Cos128",
]


def build_fast_hpd_pair_indexer(df_pairs, d_hpd):
    """Pre-resolves 7,725 pair indices into O(1) NumPy arrays and verifies exact parity with eval_hpd_metrics_safe."""
    df_h = d_hpd["df"]
    score_idx = {}
    img_idx = {}
    for i, (_, r) in enumerate(df_h.iterrows()):
        im_raw, pr_raw = str(r["image_name"]), str(r["prompt"])
        score_idx[(im_raw, pr_raw)] = i
        score_idx[(im_raw.strip(), pr_raw.strip())] = i
        img_idx[im_raw.strip()] = i

    def lookup_idx(im, pr):
        if (im, pr) in score_idx:
            return score_idx[(im, pr)]
        k2 = (im.strip(), pr.strip())
        if k2 in score_idx:
            return score_idx[k2]
        return img_idx[im.strip()]

    idx1 = np.array([lookup_idx(str(r["Image1"]), str(r["Prompt"])) for _, r in df_pairs.iterrows()], dtype=np.int64)
    idx2 = np.array([lookup_idx(str(r["Image2"]), str(r["Prompt"])) for _, r in df_pairs.iterrows()], dtype=np.int64)
    l1 = df_pairs["Label1"].values.astype(np.float64)
    l2 = df_pairs["Label2"].values.astype(np.float64)
    target_gt = l1 < l2

    def fast_pair_acc(scores_np):
        s_arr = np.asarray(scores_np, dtype=np.float64)
        return float(((s_arr[idx1] > s_arr[idx2]) == target_gt).mean() * 100.0)

    return fast_pair_acc


def write_step_uniform_summary(df_raw, step_k, out_csv):
    c1, c2 = f"step_{step_k}_m1", f"step_{step_k}_m2"
    rows = []
    for ds in FULL_DATASET_ORDER:
        sub_ds = df_raw[df_raw["dataset"] == ds]
        if len(sub_ds) == 0:
            continue
        mmode = sub_ds["metric_mode"].iloc[0]
        full_df = sub_ds[sub_ds["variant"] == "00_Full_4Loss"].sort_values("seed").reset_index(drop=True)
        if len(full_df) == 0:
            continue

        for v in [x[0] for x in STAGE2_VARIANTS]:
            sub = sub_ds[sub_ds["variant"] == v].sort_values("seed").reset_index(drop=True)
            if len(sub) == 0 or len(sub) != len(full_df):
                continue

            g1 = sub[c1] - sub["zs_m1"]
            d1 = sub[c1] - full_df[c1]

            if mmode == "srcc_plcc":
                g2 = sub[c2] - sub["zs_m2"]
                d2 = sub[c2] - full_df[c2]
                rows.append({
                    "dataset": ds,
                    "variant": v,
                    "weights": f"({sub['w_d10'].iloc[0]:.2f}, {sub['w_itc'].iloc[0]:.2f}, {sub['w_pri'].iloc[0]:.2f}, {sub['w_cos'].iloc[0]:.2f})",
                    "n_seeds": len(sub),
                    "eval_step": step_k,
                    "zero_shot": f"{sub['zs_m1'].mean():.4f}±{sub['zs_m1'].std(ddof=0):.4f} / {sub['zs_m2'].mean():.4f}±{sub['zs_m2'].std(ddof=0):.4f}",
                    "step_0_blend": f"{sub['step0_m1'].mean():.4f}±{sub['step0_m1'].std(ddof=0):.4f} / {sub['step0_m2'].mean():.4f}±{sub['step0_m2'].std(ddof=0):.4f}",
                    f"step_{step_k}_final_beta025": f"{sub[c1].mean():.4f}±{sub[c1].std(ddof=0):.4f} / {sub[c2].mean():.4f}±{sub[c2].std(ddof=0):.4f}",
                    f"gain_vs_zs_at{step_k}": f"{g1.mean():+.4f}±{g1.std(ddof=0):.4f} / {g2.mean():+.4f}±{g2.std(ddof=0):.4f}",
                    f"delta_vs_full_at{step_k}": f"{d1.mean():+.4f}±{d1.std(ddof=0):.4f} / {d2.mean():+.4f}±{d2.std(ddof=0):.4f}",
                    "m1_mean": float(sub[c1].mean()),
                    "m1_std": float(sub[c1].std(ddof=0)),
                    "m2_mean": float(sub[c2].mean()),
                    "m2_std": float(sub[c2].std(ddof=0)),
                })
            else:
                p_col = f"pure_step_{step_k}_m1"
                pure_str = (
                    f"{sub[p_col].mean():.2f}±{sub[p_col].std(ddof=0):.2f}%"
                    if p_col in sub.columns and sub[p_col].notna().all()
                    else ""
                )
                rows.append({
                    "dataset": ds,
                    "variant": v,
                    "weights": f"({sub['w_d10'].iloc[0]:.2f}, {sub['w_itc'].iloc[0]:.2f}, {sub['w_pri'].iloc[0]:.2f}, {sub['w_cos'].iloc[0]:.2f})",
                    "n_seeds": len(sub),
                    "eval_step": step_k,
                    "zero_shot": f"{sub['zs_m1'].mean():.2f}±{sub['zs_m1'].std(ddof=0):.2f}%",
                    "step_0_blend": f"{sub['step0_m1'].mean():.2f}±{sub['step0_m1'].std(ddof=0):.2f}%",
                    f"step_{step_k}_final_beta025": f"{sub[c1].mean():.2f}±{sub[c1].std(ddof=0):.2f}%",
                    f"gain_vs_zs_at{step_k}": f"{g1.mean():+.2f}±{g1.std(ddof=0):.2f}%",
                    f"delta_vs_full_at{step_k}": f"{d1.mean():+.2f}±{d1.std(ddof=0):.2f}%",
                    "pure_visual_at_step": pure_str,
                    "m1_mean": float(sub[c1].mean()),
                    "m1_std": float(sub[c1].std(ddof=0)),
                    "m2_mean": np.nan,
                    "m2_std": np.nan,
                })
    out_df = pd.DataFrame(rows)
    out_df.to_csv(out_csv, index=False)
    return out_df


def tex_fmt_cell(s, bold_val=False):
    """Formats `0.5760±0.0028 / 0.5891±0.0027` or `77.04±0.13%` cleanly for LaTeX."""
    s = str(s).replace("±", r"{\pm}").replace("%", r"\%")
    if "/" in s:
        p1, p2 = [x.strip() for x in s.split("/")]
        if bold_val:
            return rf"$\mathbf{{{p1}}}$ / $\mathbf{{{p2}}}$"
        return rf"${p1}$ / ${p2}$"
    else:
        if bold_val:
            return rf"$\mathbf{{{s}}}$"
        return rf"${s}$"


def write_full_test_step20_tex(df_s20, out_tex_path):
    lines = [
        r"\documentclass[10pt,a4paper]{article}",
        r"\usepackage[margin=0.65in]{geometry}",
        r"\usepackage{amsmath,amssymb,amsfonts}",
        r"\usepackage{booktabs}",
        r"\usepackage{array}",
        r"\usepackage{graphicx}",
        r"\usepackage{float}",
        r"\usepackage{hyperref}",
        r"",
        r"\hypersetup{colorlinks=true,linkcolor=blue,citecolor=blue,urlcolor=blue}",
        r"",
        r"\title{\large\textbf{Full-Test-Set Stage-2 Episodic TTA: 5-Seed LOO \& One-Loss-Only Ablations at Step 20}}",
        r"\author{}",
        r"\date{}",
        r"",
        r"\begin{document}",
        r"\maketitle",
        r"\vspace{-2.5em}",
        r"",
        r"% ============================================================",
        r"\section{Stage-2 TTA Losses}",
        r"",
        r"Only the 32 Q-Former visual query tokens $\mathbf{Q} \in \mathbb{R}^{32 \times 768}$ are updated for $T = 20$ steps per prompt-coherent batch (episodic reset $\mathbf{Q} \leftarrow \mathbf{Q}_0$), with final readout $\hat{y}_{\text{TTA}}^{(20)} = 0.75\,\hat{y}_{\text{MM}}^{(20)} + 0.25\,y_{\text{prior}}$ using the frozen \texttt{CleanMetaNet}-weighted prior $y_{\text{prior}}$:",
        r"\begin{equation*}",
        r"\mathcal{L}_{\text{TTA}} = \underbrace{1.00\,\mathcal{L}_{\text{Desc}}^{(10)} + 0.40\,\mathcal{L}_{\text{PriorMSE}}}_{\text{Main Losses}} \;+\; \underbrace{0.20\,\mathcal{L}_{\text{ITC}} + 0.15\,\mathcal{L}_{\text{cos128}}}_{\text{Auxiliary Regularizers}}",
        r"\end{equation*}",
        r"",
        r"\begin{itemize}\setlength\itemsep{2pt}",
        r"    \item \textbf{[Main 1] $\mathcal{L}_{\text{Desc}}^{(10)}$ ($w_{\text{d10}} = 1.00$):} \texttt{CleanMetaNet}-weighted cosine distance aligning Q-Former Layer-10 predicted 4-aspect vectors $\hat{\mathbf{e}}_{i,k}$ to target 50D AE-50 VLM description embeddings $\mathbf{e}_{i,k}$ to prevent semantic drift.",
        r"    \item \textbf{[Main 2] $\mathcal{L}_{\text{PriorMSE}}$ ($w_{\text{pri}} = 0.40$):} Mean-squared error $\big(\hat{y}_{\text{MM},i} - \operatorname{sg}(y_{\text{prior},i})\big)^2$ calibrating the live Q-Former scalar regression head directly toward the frozen \texttt{CleanMetaNet} pseudo-label prior.",
        r"    \item \textbf{[Aux 1] $\mathcal{L}_{\text{ITC}}$ ($w_{\text{itc}} = 0.20$):} BLIP-2 256D cosine alignment between projected multimodal query features $\mathbf{p}_{\text{MM},i}$ and frozen holistic VLM description \texttt{[CLS]} features $\mathbf{p}_{\text{text},i}$ to anchor the cross-modal manifold.",
        r"    \item \textbf{[Aux 2] $\mathcal{L}_{\text{cos128}}$ ($w_{\text{cos}} = 0.15$):} Mean-squared error $\big(\hat{y}_{\text{live},i}^{\cos} - \operatorname{sg}(y_{\text{prior},i})\big)^2$ aligning the live 128D prompt--visual affine cosine score inside frozen \texttt{CleanMetaNet} toward the pseudo-label prior.",
        r"\end{itemize}",
        r"",
        r"% ============================================================",
        r"\section{Full-Test-Set Breakdown at Step 20 (5-Seed Mean ${\pm}$ Std)}",
        r"",
        r"All tables report $\text{Mean}{\pm}\text{Std}$ ($\text{ddof}=0$) across 5 seeds ($\{42, 43, 44, 45, 46\}$) on the complete benchmark test sets evaluated uniformly at Step~20 ($\beta = 0.25$).",
        r"",
    ]

    for ds in FULL_DATASET_ORDER:
        sub = df_s20[df_s20["dataset"] == ds]
        if len(sub) < 9:
            continue
        is_pair = "%" in str(sub["zero_shot"].iloc[0])
        zs_tex = tex_fmt_cell(sub["zero_shot"].iloc[0])
        s0_tex = tex_fmt_cell(sub["step_0_blend"].iloc[0])
        m_lbl = "PairAcc" if is_pair else "SRCC / PLCC"
        c_hdr = "Step 20 Final (PairAcc \\%)" if is_pair else "Step 20 Final (SRCC / PLCC)"

        lines.append(rf"\subsection{{{ds}}}")
        lines.append(r"\vspace{-0.4em}")
        lines.append(
            rf"\noindent{{\small \textbf{{Zero-Shot ({m_lbl}):}} {zs_tex} \quad$\mid$\quad \textbf{{Step 0 ($\beta=0.25$):}} {s0_tex}}}"
        )
        lines.append(r"\vspace{-0.4em}")
        lines.append(r"\begin{table}[H]")
        lines.append(r"\centering")
        if is_pair:
            lines.append(r"\small")
            lines.append(r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lccc@{}}")
        else:
            lines.append(r"\resizebox{\textwidth}{!}{%")
            lines.append(r"\begin{tabular}{@{}lccc@{}}")
        lines.append(r"\toprule")
        lines.append(
            rf"\textbf{{Variant}} & \textbf{{{c_hdr}}} & \textbf{{Gain vs.\ Zero-Shot (@20)}} & \textbf{{$\Delta$ vs.\ \texttt{{Full\_4Loss}} (@20)}} \\"
        )
        lines.append(r"\midrule")

        for idx_v, v_code in enumerate(VAR_DISPLAY_ORDER):
            r = sub[sub["variant"] == v_code].iloc[0]
            short_v = v_code[3:].replace("_", r"\_")
            is_full = v_code == "00_Full_4Loss"
            v_tex = rf"\textbf{{\texttt{{{short_v}}}}}" if is_full else rf"\texttt{{{short_v}}}"
            f_tex = tex_fmt_cell(r["step_20_final_beta025"], bold_val=is_full)
            g_tex = tex_fmt_cell(r["gain_vs_zs_at20"], bold_val=False)
            d_tex = tex_fmt_cell(r["delta_vs_full_at20"], bold_val=False)
            lines.append(f"{v_tex:<28} & {f_tex} & {g_tex} & {d_tex} \\\\")
            if idx_v in (0, 4):
                lines.append(r"\midrule")

        lines.append(r"\bottomrule")
        if is_pair:
            lines.append(r"\end{tabular*}")
        else:
            lines.append(r"\end{tabular}%")
            lines.append(r"}")
        lines.append(r"\end{table}")
        lines.append(r"")

    lines.append(r"\end{document}")
    with open(out_tex_path, "w") as f:
        f.write("\n".join(lines) + "\n")


def main():
    t0 = time.time()
    assert torch.cuda.is_available(), "CUDA GPU is required!"
    device = torch.device("cuda:0")
    print("====================================================================================================", flush=True)
    print(f"Full-Test-Set 5-Seed LOO & One-Loss-Only Stage-2 TTA Ablation | Device: {device} ({torch.cuda.get_device_name(0)})", flush=True)
    print("====================================================================================================", flush=True)

    # 1. Seed or resume `full_test_stage2_tta_5seeds_raw.csv`
    rows = []
    done = set()
    if os.path.exists(FULL_RAW_CSV):
        df_prev = pd.read_csv(FULL_RAW_CSV)
        rows = df_prev.to_dict("records")
        done = {(int(r["seed"]), str(r["dataset"]), str(r["variant"])) for r in rows}
        print(f"✓ Resuming from {FULL_RAW_CSV} with {len(done)} completed rows.", flush=True)
    else:
        assert os.path.exists(PREV_RAW_CSV), f"Missing {PREV_RAW_CSV}"
        df_base = pd.read_csv(PREV_RAW_CSV)
        rename_map = {
            "AGHI-QA (800)": "AGHI-QA (Full = 800)",
            "AGIQA-20K (1320)": "AGIQA-20K (Full = 1320)",
            "AGIQA-3K (800)": "AGIQA-3K (Full = 800)",
        }
        df_reused = df_base[df_base["dataset"].isin(rename_map.keys())].copy()
        df_reused["dataset"] = df_reused["dataset"].map(rename_map)
        assert len(df_reused) == 135, f"Expected 135 reused full-test rows, got {len(df_reused)}"
        rows = df_reused.to_dict("records")
        done = {(int(r["seed"]), str(r["dataset"]), str(r["variant"])) for r in rows}
        pd.DataFrame(rows).to_csv(FULL_RAW_CSV, index=False)
        print(f"✓ Seeded {len(rows)} already-completed full-test rows (AGHI-QA 800, AGIQA-20K 1320, AGIQA-3K 800) -> {FULL_RAW_CSV}", flush=True)

    # 2. Load shared embeddings, 3K gallery, train image set (for zero-leakage assertion), and 5-seed checkpoints
    emb_evalmi = torch.load(EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    emb_cross = torch.load(CROSS_EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    a3k_dir = "/home/ovais/QFormer_IQA_TTA/dataset/a3k_800"
    a3k_emb = torch.load(os.path.join(a3k_dir, "a3k_800_ae50_embeddings.pt"), map_location="cpu", weights_only=False)
    merged_emb = {**emb_evalmi, **emb_cross, **a3k_emb}
    galleries = torch.load(GALLERY_CACHE_PT, map_location=device, weights_only=False)

    bundle = torch.load(EVALMI_METAGATE_BUNDLE_PT, map_location="cpu", weights_only=False)
    train_imgs = set(bundle["train_data"]["df"]["image_name"].astype(str).str.strip().tolist())
    del bundle
    gc.collect()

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
            torch.load(qf_path, map_location="cpu", weights_only=False),
            torch.load(mn_path, map_location="cpu", weights_only=False),
        )

    # 3. Lazy dataset loaders (loads one full dataset at a time and frees RAM right after!)
    def load_a3k_test_529():
        df_a3k_pt1 = pd.read_csv(os.path.join(a3k_dir, "a3k_800_PT1_normalized.csv"))
        df_a3k_pt1["gen_answer"] = df_a3k_pt1["pt1_gen_answer"]
        df_a3k_pt1 = load_per_aspect_desc_df(
            df_a3k_pt1, "/home/ovais/QFormer_IQA_TTA/checkpoints/cross_dataset_4desc/A3K_800_4desc.csv"
        )
        df_a3k_official_test = pd.read_csv(
            "/home/ovais/QFormer_IQA_TTA/evaluation/cross_database/important split files/A3K_new/a3k_test_full_gen_responses_PT1_normalized.csv"
        )
        official_test_set = set(df_a3k_official_test["image_name"].astype(str).str.strip().tolist())
        df_a3k_529 = df_a3k_pt1[df_a3k_pt1["image_name"].astype(str).str.strip().isin(official_test_set)].reset_index(drop=True)
        d_sp = build_data_dict(
            df_a3k_529,
            os.path.join(a3k_dir, "images"),
            os.path.join(a3k_dir, "a3k_800_vit_cache.pt"),
            a3k_emb,
            device,
        )
        return d_sp, None

    def load_hpd_full():
        d_sp = torch.load(HPD_FEATURES_CACHE_PT, map_location="cpu", weights_only=False)
        df_p = pd.read_csv(HPD_CSV)
        df_p.columns = df_p.columns.str.strip()
        return d_sp, df_p

    def load_qeval_full():
        d_sp = torch.load(QEVAL_FULL_CACHE_PT, map_location="cpu", weights_only=False)
        return d_sp, None

    jobs = [
        (3, "AGIQA-3K-Test (529)", load_a3k_test_529, 20, 20, "srcc_plcc"),
        (5, "HPDv2-Full (3539 / 7725 pairs)", load_hpd_full, 15, 20, "pair_acc"),
        (6, "Q-Eval-Full (8566)", load_qeval_full, 25, 25, "srcc_plcc"),
    ]

    for ds_idx, ds_label, loader_fn, final_step, max_step, mmode in jobs:
        needed = [
            (seed, v[0])
            for seed in SEEDS
            for v in STAGE2_VARIANTS
            if (seed, ds_label, v[0]) not in done
        ]
        if not needed:
            print(f"\n✓ [{ds_label}] All 45 (5 seeds x 9 variants) runs already completed — skipping.", flush=True)
            continue

        t_ds = time.time()
        d_sp, pairs_df = loader_fn()
        sp_imgs = set(d_sp["df"]["image_name"].astype(str).str.strip().tolist())
        overlap = len(train_imgs.intersection(sp_imgs))
        assert overlap == 0, f"LEAKAGE DETECTED on {ds_label}: {overlap} overlapping images!"
        prepare_ordered_cache_arrays(d_sp)
        N_ds = len(d_sp["df"])

        fast_hpd_fn = build_fast_hpd_pair_indexer(pairs_df, d_sp) if mmode == "pair_acc" else None

        print(f"\n====================================================================================================", flush=True)
        print(
            f">>> Running Full-Test Stage-2 Ablation on {ds_label} "
            f"(N={N_ds}, Final=@{final_step}, MaxStep={max_step}, Pending={len(needed)}/45)",
            flush=True,
        )
        print(f"====================================================================================================", flush=True)

        for seed in SEEDS:
            pending_vars = [v for v in STAGE2_VARIANTS if (seed, ds_label, v[0]) not in done]
            if not pending_vars:
                print(f"  [Seed {seed} | {ds_label}] All 9 variants already completed — skipping.", flush=True)
                continue

            set_seed(seed)
            qf_sd, mn_sd = seed_ckpts[seed]
            model.load_state_dict(qf_sd)
            model.eval()
            meta_net.load_state_dict(mn_sd)
            meta_net.eval()

            tok_batches = build_prompt_coherent_batches(model, d_sp, seed=seed, ds_idx=ds_idx, max_batch_size=64)
            stage1_out = extract_stage1_features_pureret_full(model, d_sp, tok_batches, merged_emb, galleries, device)

            pred_zs_np = stage1_out["pred_zs"].numpy()
            s1_np = stage1_out["S1_pt_gen"].numpy()
            y_ret_4 = stage1_out["y_ret_ae50_full"]
            t_prompt_all = stage1_out["t_prompt"]
            v_qformer_all = stage1_out["v_qformer"]

            with torch.no_grad():
                w_dev, _, _, _, _, yc_dev = meta_net(t_prompt_all.to(device), v_qformer_all.to(device))
                w_cpu = w_dev.cpu()
                y_cos_np = yc_dev.cpu().numpy()

            y_mg4_np = (1.0 - ALPHA_COS) * (w_cpu * y_ret_4).sum(dim=-1).numpy() + ALPHA_COS * y_cos_np
            y_prior_np = 0.50 * s1_np + 0.50 * y_mg4_np
            y_s0_np = (1.0 - BETA_UNIV) * pred_zs_np + BETA_UNIV * y_prior_np

            if mmode == "pair_acc":
                zs_safe = eval_hpd_metrics_safe(pairs_df, d_sp, pred_zs_np)["pair_acc"]
                zs_fast = fast_hpd_fn(pred_zs_np)
                assert abs(zs_safe - zs_fast) < 1e-10, f"Fast HPD mismatch: {zs_safe} vs {zs_fast}"

            for v_name, wd10, witc, wpri, wcos in pending_vars:
                t_v = time.time()
                pure_by_step = run_stage2_loss_variant_tta(
                    model=model,
                    meta_net=meta_net,
                    w_cpu=w_cpu,
                    y_prior_np=y_prior_np,
                    t_prompt_all=t_prompt_all,
                    N=N_ds,
                    tok_batches=tok_batches,
                    w_d10=wd10,
                    w_itc=witc,
                    w_pri=wpri,
                    w_cos=wcos,
                    device=device,
                    max_step=max_step,
                    lr=1e-3,
                )

                pure_fin_np = pure_by_step[final_step]
                tta_fin_np = (1.0 - BETA_UNIV) * pure_fin_np + BETA_UNIV * y_prior_np

                if mmode == "srcc_plcc":
                    gt_np = d_sp["gt"].numpy()
                    zs_s, zs_p = compute_srcc_plcc(pred_zs_np, gt_np)
                    s0_s, s0_p = compute_srcc_plcc(y_s0_np, gt_np)
                    pf_s, pf_p = compute_srcc_plcc(pure_fin_np, gt_np)
                    fn_s, fn_p = compute_srcc_plcc(tta_fin_np, gt_np)

                    step_cols = {}
                    for st in REPORT_STEPS:
                        if st == 0:
                            step_cols["step_0_m1"], step_cols["step_0_m2"] = float(s0_s), float(s0_p)
                        elif st <= max_step:
                            p_st = (1.0 - BETA_UNIV) * pure_by_step[st] + BETA_UNIV * y_prior_np
                            sv, pv = compute_srcc_plcc(p_st, gt_np)
                            step_cols[f"step_{st}_m1"], step_cols[f"step_{st}_m2"] = float(sv), float(pv)
                            if st in (15, 20):
                                psv, ppv = compute_srcc_plcc(pure_by_step[st], gt_np)
                                step_cols[f"pure_step_{st}_m1"], step_cols[f"pure_step_{st}_m2"] = float(psv), float(ppv)
                        else:
                            step_cols[f"step_{st}_m1"], step_cols[f"step_{st}_m2"] = np.nan, np.nan

                    print(
                        f"  [Seed {seed} | {ds_label:<30} | {v_name:<18}] "
                        f"Final@15={step_cols['step_15_m1']:.4f}/{step_cols['step_15_m2']:.4f} | "
                        f"Final@20={step_cols['step_20_m1']:.4f}/{step_cols['step_20_m2']:.4f} "
                        f"({step_cols['step_20_m1']-zs_s:+.4f} vs ZS) [{time.time()-t_v:.1f}s]",
                        flush=True,
                    )
                    rec = {
                        "seed": seed, "dataset": ds_label, "variant": v_name,
                        "w_d10": wd10, "w_itc": witc, "w_pri": wpri, "w_cos": wcos,
                        "metric_mode": mmode, "final_step": final_step,
                        "zs_m1": float(zs_s), "zs_m2": float(zs_p),
                        "step0_m1": float(s0_s), "step0_m2": float(s0_p),
                        "pure_final_m1": float(pf_s), "pure_final_m2": float(pf_p),
                        "pure_gain_m1": float(pf_s - zs_s), "pure_gain_m2": float(pf_p - zs_p),
                        "final_m1": float(fn_s), "final_m2": float(fn_p),
                        "gain_m1": float(fn_s - zs_s), "gain_m2": float(fn_p - zs_p),
                        **step_cols,
                    }
                else:
                    zs_a = fast_hpd_fn(pred_zs_np)
                    s0_a = fast_hpd_fn(y_s0_np)
                    pf_a = fast_hpd_fn(pure_fin_np)
                    fn_a = fast_hpd_fn(tta_fin_np)

                    step_cols = {}
                    for st in REPORT_STEPS:
                        if st == 0:
                            step_cols["step_0_m1"], step_cols["step_0_m2"] = float(s0_a), np.nan
                        elif st <= max_step:
                            p_st = (1.0 - BETA_UNIV) * pure_by_step[st] + BETA_UNIV * y_prior_np
                            sa = fast_hpd_fn(p_st)
                            step_cols[f"step_{st}_m1"], step_cols[f"step_{st}_m2"] = float(sa), np.nan
                            if st in (15, 20):
                                step_cols[f"pure_step_{st}_m1"] = float(fast_hpd_fn(pure_by_step[st]))
                                step_cols[f"pure_step_{st}_m2"] = np.nan
                        else:
                            step_cols[f"step_{st}_m1"], step_cols[f"step_{st}_m2"] = np.nan, np.nan

                    print(
                        f"  [Seed {seed} | {ds_label:<30} | {v_name:<18}] "
                        f"Pure@20={step_cols['pure_step_20_m1']:.2f}% | "
                        f"Final@15={step_cols['step_15_m1']:.2f}% | Final@20={step_cols['step_20_m1']:.2f}% "
                        f"({step_cols['step_20_m1']-zs_a:+.2f}% vs ZS) [{time.time()-t_v:.1f}s]",
                        flush=True,
                    )
                    rec = {
                        "seed": seed, "dataset": ds_label, "variant": v_name,
                        "w_d10": wd10, "w_itc": witc, "w_pri": wpri, "w_cos": wcos,
                        "metric_mode": mmode, "final_step": final_step,
                        "zs_m1": float(zs_a), "zs_m2": np.nan,
                        "step0_m1": float(s0_a), "step0_m2": np.nan,
                        "pure_final_m1": float(pf_a), "pure_final_m2": np.nan,
                        "pure_gain_m1": float(pf_a - zs_a), "pure_gain_m2": np.nan,
                        "final_m1": float(fn_a), "final_m2": np.nan,
                        "gain_m1": float(fn_a - zs_a), "gain_m2": np.nan,
                        **step_cols,
                    }

                rows.append(rec)
                done.add((seed, ds_label, v_name))
                df_cur = pd.DataFrame(rows)
                df_cur.to_csv(FULL_RAW_CSV, index=False)

            # Update summary CSVs after every completed seed!
            df_cur = pd.DataFrame(rows)
            write_step_uniform_summary(df_cur, 20, SUM_S20_CSV)
            write_step_uniform_summary(df_cur, 15, SUM_S15_CSV)

        print(f"✓ Completed {ds_label} in {(time.time() - t_ds)/60.0:.2f} min.", flush=True)
        del d_sp, pairs_df
        gc.collect()
        torch.cuda.empty_cache()

    df_final = pd.DataFrame(rows)
    assert len(df_final) == 270, f"Expected 270 total rows (6 datasets x 5 seeds x 9 variants), got {len(df_final)}"
    df_s20 = write_step_uniform_summary(df_final, 20, SUM_S20_CSV)
    df_s15 = write_step_uniform_summary(df_final, 15, SUM_S15_CSV)
    write_full_test_step20_tex(df_s20, TEX_S20_PATH)

    print("\n====================================================================================================", flush=True)
    print(f"ALL 270 FULL-TEST-SET 5-SEED ABLATION RUNS COMPLETE IN {(time.time() - t0)/60.0:.2f} MIN!", flush=True)
    print(f"  - Raw CSV     : {FULL_RAW_CSV}", flush=True)
    print(f"  - Step 20 CSV : {SUM_S20_CSV}", flush=True)
    print(f"  - Step 15 CSV : {SUM_S15_CSV}", flush=True)
    print(f"  - Step 20 TeX : {TEX_S20_PATH}", flush=True)
    print("====================================================================================================", flush=True)


if __name__ == "__main__":
    main()
