#!/bin/python3
"""
Step 4: Generate Publication-Quality Figures & Quantitative Summary Tables
for "Classification vs. Retrieval Embeddings for MARQ-TTA".
Reads CSVs from `results/` and precomputed embeddings from `data/` to produce:
  1. `fig1_cls_vs_ret_tradeoff.png`   : Classification Accuracy/F1 vs. OOD MOS Retrieval SRCC + EffRank (Neural Collapse vs. Metric Learning)
  2. `fig2_tier1_2_probes_and_ret.png`: Frozen vs. Learned Linear Probes & Gal3000 Retrieval SRCC across A-F Variants
  3. `fig3_geometry_and_disentangle.png`: Control A Distortion Sensitivity, Control B Semantic Dominance Gap, Effective Rank vs Dist~dMOS
  4. `fig4_tier3_marqtta_benchmarks.png`: Locked MARQ-TTA Part A (Retrieval Variants) & Part B (Projection Alignment) across 5 Benchmarks
  5. `fig5_neighborhood_pca_and_ex.png` : 2D PCA Manifold Visualization (Cat3000 Distortion vs. MOS) + Top-5 Retrieved Neighbor Quality Comparison
"""

import os
import sys
os.environ["MPLCONFIGDIR"] = "/tmp/mpl_cache"

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES_DIR = "/home/ovais/QFormer_IQA_TTA/research_cls_vs_ret/results"
DATA_DIR = "/home/ovais/QFormer_IQA_TTA/research_cls_vs_ret/data"
FIG_DIR = "/home/ovais/QFormer_IQA_TTA/research_cls_vs_ret/figures"
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
    "figure.dpi": 180,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def make_fig1_tradeoff(df_t2_p, df_t2_r, df_t2_g):
    # Compute mean OOD retrieval SRCC across (AGHI, A20K, A3K, QEval)
    ood_ds = ["aghi_800", "a20k_1320", "a3k_800", "qeval_500"]
    ret_piv = df_t2_r[df_t2_r["dataset"].isin(ood_ds)].pivot(index="rep", columns="dataset", values="sm_srcc")
    ret_piv["mean_ood_ret"] = ret_piv.mean(axis=1)

    m = df_t2_p.set_index("rep").join(ret_piv[["mean_ood_ret"]], how="inner").join(df_t2_g.set_index("rep")[["eff_rank_evalmi", "ctrlB_semantic_gap"]], how="inner")
    m = m.reset_index()

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2))

    # Left: Disjoint 7-Class Distortion Acc vs Mean OOD MOS Retrieval SRCC
    ax = axes[0]
    cat_colors = {
        "v_eva_1024": "#7f8c8d", "v_vit_cls_1408": "#95a5a6", "v_qformer_768": "#8e44ad",
        "C_cls_head": "#e74c3c", "C_cls_ft": "#c0392b",
        "D_sev_mos": "#e67e22", "D_sev_cues": "#f39c12",
        "E1_mos_naive": "#2980b9", "E2_mos_deconf": "#1f618d", "E2_eps03_m25": "#1abc9c",
        "E2_eps10_m15": "#3498db", "E3_mos_rich2816": "#16a085",
        "F1_joint_shared": "#d35400", "F2_dual_sem": "#e84393", "F2_dual_qual": "#27ae60", "F2_dual_concat": "#2ecc71"
    }
    offsets_l = {
        "F2_dual_qual": (0.004, -0.024),
        "E3_mos_rich2816": (-0.018, 0.032),
        "E2_eps03_m25": (-0.008, 0.015),
        "E2_mos_deconf": (-0.025, -0.035),
        "E2_eps10_m15": (0.006, -0.022),
        "E1_mos_naive": (0.008, 0.018),
        "v_qformer_768": (-0.008, 0.024),
        "D_sev_mos": (-0.028, 0.008),
        "F2_dual_concat": (0.007, 0.005),
        "F1_joint_shared": (0.007, -0.022),
        "D_sev_cues": (0.005, 0.008),
        "C_cls_head": (0.005, 0.008),
        "C_cls_ft": (-0.024, -0.028),
        "v_eva_1024": (-0.020, 0.018),
        "v_vit_cls_1408": (0.006, -0.018),
        "F2_dual_sem": (0.006, 0.006),
    }
    for _, r in m.iterrows():
        c = cat_colors.get(r["rep"], "#34495e")
        sz = 70 + 18 * np.sqrt(max(r["eff_rank_evalmi"], 1.0))
        x0, y0 = r["cat7_disjoint_acc"], r["mean_ood_ret"]
        ax.scatter(x0, y0, s=sz, color=c, alpha=0.88, edgecolors="black", linewidths=0.7)
        dx, dy = offsets_l.get(r["rep"], (0.004, 0.008))
        ax.annotate(
            r["rep"], xy=(x0, y0), xytext=(x0 + dx, y0 + dy), fontsize=7.3,
            arrowprops=dict(arrowstyle="-", color="#7f8c8d", lw=0.55)
        )
    ax.set_xlim(0.388, 0.576)
    ax.set_ylim(0.12, 0.675)
    ax.set_xlabel("7-Class Distortion Classification Accuracy (Disjoint EvalMI-Cat Test)")
    ax.set_ylabel("Mean OOD MOS Retrieval SRCC (AGHI, A20K, A3K, QEval)")
    ax.set_title("Classification vs. Quality Retrieval Trade-off (Size ~ √EffRank)")
    ax.grid(True, linestyle="--", alpha=0.35)

    # Right: Effective Rank vs Dist~dMOS SRCC colored by Semantic Dominance Gap
    ax = axes[1]
    dist_map = df_t2_g.set_index("rep")["dist_vs_dMOS_srcc_evalmi"]
    sc = ax.scatter(
        m["eff_rank_evalmi"], dist_map.loc[m["rep"]],
        c=m["ctrlB_semantic_gap"], cmap="coolwarm", s=110, edgecolors="black", linewidths=0.7
    )
    offsets_r = {
        "v_qformer_768": (1.15, 0.012),
        "E3_mos_rich2816": (0.72, 0.042),
        "E2_eps10_m15": (1.28, 0.088),
        "E1_mos_naive": (1.50, 0.022),
        "E2_mos_deconf": (0.72, -0.068),
        "F2_dual_qual": (0.72, -0.118),
        "E2_eps03_m25": (1.42, -0.070),
        "F2_dual_concat": (1.30, 0.036),
        "F1_joint_shared": (1.40, -0.025),
        "D_sev_mos": (1.16, 0.008),
        "D_sev_cues": (1.12, 0.010),
        "C_cls_head": (1.12, 0.012),
        "C_cls_ft": (1.12, 0.012),
        "F2_dual_sem": (1.12, 0.012),
        "v_eva_1024": (0.58, 0.025),
        "v_vit_cls_1408": (0.45, 0.045),
    }
    for _, r in m.iterrows():
        x0 = r["eff_rank_evalmi"]
        d_srcc = dist_map.loc[r["rep"]]
        xf, dy = offsets_r.get(r["rep"], (1.06, 0.01))
        ax.annotate(
            r["rep"], xy=(x0, d_srcc), xytext=(x0 * xf, d_srcc + dy), fontsize=7.2,
            arrowprops=dict(arrowstyle="-", color="#7f8c8d", lw=0.55)
        )
    ax.set_xscale("log")
    ax.set_xlim(2.5, 290)
    ax.set_ylim(-0.08, 0.78)
    ax.set_xlabel("Effective Rank on EvalMI-Val (log scale)")
    ax.set_ylabel("Global Distance vs. |ΔMOS| SRCC")
    ax.set_title("Manifold Geometry: Rank Compression vs. Quality Ordering")
    ax.grid(True, linestyle="--", alpha=0.35)
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label("Semantic Dominance Gap (SameP − CrossSameMOS)")

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig1_cls_vs_ret_tradeoff.png"), bbox_inches="tight")
    plt.close(fig)


def make_fig2_probes_and_ret(df_t2_p, df_t2_r):
    reps_order = [
        "v_eva_1024", "v_vit_cls_1408", "v_qformer_768",
        "C_cls_head", "C_cls_ft", "D_sev_mos", "D_sev_cues",
        "E1_mos_naive", "E2_eps03_m25", "E3_mos_rich2816",
        "F1_joint_shared", "F2_dual_sem", "F2_dual_qual", "F2_dual_concat"
    ]
    short_names = [
        "EVA-1024", "ViT-1408", "QFormer-768",
        "C:ClsHead", "C:ClsFT", "D:SevMOS", "D:SevCues",
        "E1:Naive", "E2:Deconf", "E3:Rich",
        "F1:Joint", "F2:Sem", "F2:Qual", "F2:Dual"
    ]
    ds_cols = ["aghi_800", "a20k_1320", "a3k_800", "qeval_500"]
    ds_labels = ["AGHI-QA (OOD Human)", "AGIQA-20K", "AGIQA-3K", "Q-Eval-Sub"]
    colors = ["#2c3e50", "#2980b9", "#27ae60", "#e67e22"]

    piv_r = df_t2_r[df_t2_r["dataset"].isin(ds_cols)].pivot(index="rep", columns="dataset", values="sm_srcc").loc[reps_order]
    p_sub = df_t2_p.set_index("rep").loc[reps_order]

    fig, axes = plt.subplots(2, 1, figsize=(13.5, 8.6), sharex=True)
    x = np.arange(len(reps_order))
    w = 0.19

    # Top: Linear Probe MOS SRCC
    probe_cols = ["probe_aghi_800", "probe_a20k_1320", "probe_a3k_800", "probe_qeval_500"]
    for i, (col, lbl, clr) in enumerate(zip(probe_cols, ds_labels, colors)):
        axes[0].bar(x + (i - 1.5) * w, p_sub[col].values, width=w, label=lbl, color=clr, alpha=0.9)
    axes[0].set_ylabel("Ridge Probe MOS SRCC")
    axes[0].set_title("Linear Probe Perceptual-Quality Generalization Across Representations")
    axes[0].set_ylim(0, 0.92)
    axes[0].legend(ncol=4, frameon=False, loc="upper right")
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)

    # Bottom: Softmax Retrieval SRCC (Gal3000)
    for i, (col, lbl, clr) in enumerate(zip(ds_cols, ds_labels, colors)):
        axes[1].bar(x + (i - 1.5) * w, piv_r[col].values, width=w, label=lbl, color=clr, alpha=0.9)
    axes[1].set_ylabel("Gal3000 Softmax Retrieval SRCC")
    axes[1].set_title("Reference-Bank Retrieval Quality (τ = 0.03, EvalMI-Gal3000)")
    axes[1].set_ylim(0, 0.92)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(short_names, rotation=28, ha="right")
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig2_tier1_2_probes_and_ret.png"), bbox_inches="tight")
    plt.close(fig)


def make_fig3_geometry_and_controls(df_t2_g):
    reps_order = [
        "v_eva_1024", "v_vit_cls_1408", "v_qformer_768",
        "C_cls_head", "C_cls_ft", "D_sev_mos",
        "E2_eps03_m25", "E3_mos_rich2816",
        "F1_joint_shared", "F2_dual_sem", "F2_dual_qual", "F2_dual_concat"
    ]
    short_names = [
        "EVA-1024", "ViT-1408", "QFormer",
        "C:Head", "C:FT", "D:MOS",
        "E2:Deconf", "E3:Rich",
        "F1:Joint", "F2:Sem", "F2:Qual", "F2:Dual"
    ]
    g = df_t2_g.set_index("rep").loc[reps_order]

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6))
    x = np.arange(len(reps_order))

    # Panel A: Control A L2 separation (Clean->Low vs Clean->High Synthetic Distortions)
    axes[0].bar(x, g["ctrlA_l2_L_H"].values, color="#3498db", edgecolor="black", linewidth=0.5)
    axes[0].set_title("Ctrl A: L2 Gap (Low vs. High Synth Distortion)")
    axes[0].set_ylabel("Mean Pairwise L2 Gap")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short_names, rotation=40, ha="right")
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)

    # Panel B: Control B Semantic Dominance Gap (SamePrompt - CrossPrompt SameMOS)
    clrs_b = ["#e74c3c" if v > 0.15 else ("#27ae60" if v < 0.05 else "#f39c12") for v in g["ctrlB_semantic_gap"].values]
    axes[1].bar(x, g["ctrlB_semantic_gap"].values, color=clrs_b, edgecolor="black", linewidth=0.5)
    axes[1].axhline(0.0, color="black", linewidth=0.8)
    axes[1].set_title("Ctrl B: Semantic Hijacking Gap on AGHI-QA")
    axes[1].set_ylabel("cos(SamePrompt) − cos(CrossPrompt, SameMOS)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(short_names, rotation=40, ha="right")
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)

    # Panel C: Intra-Prompt ΔMOS Sensitivity vs Global Anisotropy
    w = 0.38
    axes[2].bar(x - w / 2, g["ctrlB_intraprompt_dMOS_srcc"].values, width=w, label="Intra-Prompt |Δd| vs |ΔMOS|", color="#1abc9c")
    axes[2].bar(x + w / 2, g["aniso_evalmi"].values, width=w, label="Anisotropy (Mean Cos)", color="#9b59b6", alpha=0.75)
    axes[2].set_title("Fine Quality Sensitivity vs. Cone Anisotropy")
    axes[2].set_ylabel("Score")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(short_names, rotation=40, ha="right")
    axes[2].legend(frameon=False, loc="upper right")
    axes[2].grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig3_geometry_and_disentangle.png"), bbox_inches="tight")
    plt.close(fig)


def make_fig4_tier3_benchmarks():
    p_a = os.path.join(RES_DIR, "tier3_partA_marqtta_retrieval.csv")
    p_b = os.path.join(RES_DIR, "tier3_partB_projection_alignment.csv")
    if not (os.path.exists(p_a) and os.path.exists(p_b)):
        print("[Warn] Tier 3 CSVs missing; skipping fig4.")
        return

    df_a = pd.read_csv(p_a)
    df_b = pd.read_csv(p_b)

    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.4), gridspec_kw={"width_ratios": [1.55, 1.0]})

    # Left: Part A MARQ-TTA Delta vs Zero-Shot across Regression Benchmarks + Retrieval Comparison
    reg_ds = ["AGHI-QA (800)", "AGIQA-20K (1320)", "AGIQA-3K (800)", "Q-Eval-Sub (500)"]
    vars_show = [
        "Baseline_AE50", "VarA_EVACLIP_1024", "VarB_ViT_Penult1408",
        "VarC_Cls_Head", "VarD_Sev_MOS", "VarE2_MOS_Deconf",
        "VarF1_Joint_Shared", "VarF2_Dual_Qual",
        "Hybrid_AE50_plus_E2", "Hybrid_AE50_plus_F2Qual"
    ]
    vars_lbl = [
        "Base AE50", "VarA:EVA", "VarB:ViT", "VarC:Cls",
        "VarD:Sev", "VarE2:Deconf", "VarF1:Joint", "VarF2:Qual",
        "Hyb AE50+E2", "Hyb AE50+F2Q"
    ]
    sub_a = df_a[(df_a["dataset"].isin(reg_ds)) & (df_a["variant"].isin(vars_show))]
    piv_a = sub_a.pivot(index="variant", columns="dataset", values="final_srcc").loc[vars_show]
    zs_vals = sub_a.groupby("dataset")["zs_srcc"].first()

    # Plot Delta over Zero-Shot
    delta_mat = piv_a - zs_vals[reg_ds]
    x = np.arange(len(vars_show))
    w = 0.19
    colors = ["#2c3e50", "#2980b9", "#27ae60", "#e67e22"]
    for i, (ds, clr) in enumerate(zip(reg_ds, colors)):
        axes[0].bar(x + (i - 1.5) * w, delta_mat[ds].values, width=w, label=ds.replace(" (800)", "").replace(" (1320)", "").replace(" (500)", ""), color=clr)
    axes[0].axhline(0.0, color="black", linewidth=0.9)
    axes[0].set_ylabel("MARQ-TTA Final SRCC Gain over Zero-Shot (ΔSRCC)")
    axes[0].set_title("Part A: Retrieval Variant Impact on Full MARQ-TTA Adaptation")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(vars_lbl, rotation=30, ha="right")
    axes[0].legend(ncol=4, frameon=False, loc="upper right")
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)

    # Right: Part B Projection-Space Alignment (Mean ΔSRCC & Benchmark Gains)
    modes_show = ["base", "dist_cls", "qual_space", "dual_space"]
    modes_lbl = ["Base\n(384D Shared)", "Dist-Cls\n(+C_cls_head)", "Qual-Space\n(+F2_qual)", "Dual-Space\n(Sem->W, Qual->Ret)"]
    sub_b = df_b[df_b["dataset"].isin(reg_ds)]
    piv_b = sub_b.pivot(index="align_mode", columns="dataset", values="delta_vs_zs").loc[modes_show]
    xb = np.arange(len(modes_show))
    wb = 0.19
    for i, (ds, clr) in enumerate(zip(reg_ds, colors)):
        axes[1].bar(xb + (i - 1.5) * wb, piv_b[ds].values, width=wb, label=ds.split(" (")[0], color=clr)
    axes[1].axhline(0.0, color="black", linewidth=0.9)
    axes[1].set_ylabel("MARQ-TTA ΔSRCC over Zero-Shot")
    axes[1].set_title("Part B: Single vs. Dual-Space Projection Alignment")
    axes[1].set_xticks(xb)
    axes[1].set_xticklabels(modes_lbl)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig4_tier3_marqtta_benchmarks.png"), bbox_inches="tight")
    plt.close(fig)


def make_fig5_pca_and_neighbors():
    cat_pack = torch.load(os.path.join(DATA_DIR, "split_evalmi_cat3000.pt"), map_location="cpu", weights_only=False)
    t2_emb_path = os.path.join(DATA_DIR, "tier2_learned_eval_embeddings.pt")
    ckpt_path = "/home/ovais/QFormer_IQA_TTA/research_cls_vs_ret/checkpoints/tier2_learned_projectors.pt"
    if not (os.path.exists(t2_emb_path) and os.path.exists(ckpt_path)):
        print("[Warn] Tier 2 checkpoints missing; skipping fig5.")
        return

    # Project EvalMI-Cat3000 disjoint test set (600) through trained C_cls_head and E2_eps03_m25
    sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/research_cls_vs_ret/scripts")
    from importlib import import_module
    t2 = import_module("03_tier2_train_representations")
    ckpts = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    test_mask = (cat_pack["split_role"] == 2)
    vit_cat = F.normalize(cat_pack["v_vit_cls"][test_mask].float(), dim=-1)
    y_cat = cat_pack["label_cat"][test_mask].numpy()
    mos_cat = cat_pack["gt"][test_mask].numpy()
    cat_names = cat_pack["cat_names"]

    c_enc = t2.MLPProjector(1408, 512, 128)
    c_enc.load_state_dict(ckpts["C_cls_head"])
    c_enc.eval()

    e2_enc = t2.MLPProjector(1408, 512, 128)
    e2_enc.load_state_dict(ckpts["E2_eps03_m25"])
    e2_enc.eval()

    with torch.no_grad():
        z_c = c_enc(vit_cat).numpy()
        z_e = e2_enc(vit_cat).numpy()

    pca_vit = PCA(n_components=2, random_state=42).fit_transform(vit_cat.numpy())
    pca_c = PCA(n_components=2, random_state=42).fit_transform(z_c)
    pca_e = PCA(n_components=2, random_state=42).fit_transform(z_e)

    fig, axes = plt.subplots(2, 3, figsize=(14.5, 8.2))
    panels = [("Frozen ViT-g/14 (1408D)", pca_vit), ("Classification (C_cls_head)", pca_c), ("MOS-Deconf Retrieval (E2_eps03_m25)", pca_e)]

    cmap_cat = plt.get_cmap("tab10")
    for j, (title, pts) in enumerate(panels):
        ax_top = axes[0, j]
        for cid, cname in enumerate(cat_names):
            m = (y_cat == cid)
            ax_top.scatter(pts[m, 0], pts[m, 1], s=14, alpha=0.75, color=cmap_cat(cid), label=cname if j == 0 else None)
        ax_top.set_title(f"{title}\nColored by Distortion Category")
        ax_top.set_xticks([]); ax_top.set_yticks([])

        ax_bot = axes[1, j]
        sc = ax_bot.scatter(pts[:, 0], pts[:, 1], c=mos_cat, cmap="viridis", s=14, alpha=0.82)
        ax_bot.set_title(f"Colored by Ground-Truth MOS")
        ax_bot.set_xticks([]); ax_bot.set_yticks([])
        if j == 2:
            fig.colorbar(sc, ax=ax_bot, fraction=0.046, pad=0.04, label="MOS")

    axes[0, 0].legend(loc="upper right", fontsize=6.5, frameon=True, markerscale=1.3, ncol=2)
    fig.suptitle("Supplementary 2D PCA Geometry (EvalMI-Cat Test, N=600): Category Clustering vs. Continuous MOS Manifold", fontsize=12, y=1.01)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig5_neighborhood_pca_and_ex.png"), bbox_inches="tight")
    plt.close(fig)


def main():
    df_t2_p = pd.read_csv(os.path.join(RES_DIR, "tier2_exp1_2_probes.csv"))
    df_t2_r = pd.read_csv(os.path.join(RES_DIR, "tier2_exp3_retrieval.csv"))
    df_t2_g = pd.read_csv(os.path.join(RES_DIR, "tier2_exp4_5_geom_disentangle.csv"))

    make_fig1_tradeoff(df_t2_p, df_t2_r, df_t2_g)
    make_fig2_probes_and_ret(df_t2_p, df_t2_r)
    make_fig3_geometry_and_controls(df_t2_g)
    make_fig4_tier3_benchmarks()
    make_fig5_pca_and_neighbors()
    print("Generated all figures in", FIG_DIR)


if __name__ == "__main__":
    main()
