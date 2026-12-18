#!/home/ovais/miniconda/envs/qwen_vl/bin/python
"""
Builds formalized_ypseudo_tta_theory_ablations_and_debate.tex.
All numeric tables are generated directly from the CSVs in this folder (no hand-copied numbers).
Prose / theorems are handwritten below.  Re-run after any CSV changes.
"""
import os
import numpy as np
import pandas as pd

D = "/home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files"
OUT = os.path.join(D, "formalized_ypseudo_tta_theory_ablations_and_debate.tex")


def esc(s):
    s = str(s)
    for a, b in [("\\", "\\textbackslash{}"), ("&", "\\&"), ("%", "\\%"), ("#", "\\#"), ("_", "\\_"),
                 ("$", "\\$"), ("{", "\\{"), ("}", "\\}")]:
        s = s.replace(a, b)
    return s


def fmt(v, nd=4):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "--"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        return f"{v:.{nd}f}"
    return esc(v)


def table(df, caption, label, colspec=None, long=False, size="\\small", nd=4, header=None):
    cols = list(df.columns)
    hdr = header if header is not None else [(str(c) if ("$" in str(c) or "\\" in str(c)) else esc(c)) for c in cols]
    cs = colspec or ("l" + "r" * (len(cols) - 1))
    if long:
        # chunked regular tables (longtable.sty is not available offline)
        chunks = [df.iloc[i:i + 38] for i in range(0, len(df), 38)] or [df]
        out = []
        for ci, ch in enumerate(chunks):
            cap = caption if ci == 0 else caption + " (continued)"
            lab = label if ci == 0 else label + "-c%d" % ci
            out.append(table(ch, cap, lab, colspec=colspec, long=False, size=size, nd=nd, header=header))
        return "\n".join(out)
    lines = []
    if False:
        pass
    else:
        lines.append("\\begin{table}[htbp]\\centering")
        lines.append(size)
        lines.append("\\caption{%s}\\label{%s}" % (caption, label))
        lines.append("\\resizebox{\\linewidth}{!}{%")
        lines.append("\\begin{tabular}{%s}" % cs)
        lines.append("\\toprule")
        lines.append(" & ".join(hdr) + " \\\\")
        lines.append("\\midrule")
        for _, r in df.iterrows():
            lines.append(" & ".join(fmt(r[c], nd) for c in cols) + " \\\\")
        lines.append("\\bottomrule")
        lines.append("\\end{tabular}}")
        lines.append("\\end{table}")
    return "\n".join(lines)


def short_ds(s):
    return (str(s).replace(" (Full = 800)", "").replace(" (Full = 1320)", "").replace("(1320)", "")
            .replace("(800)", "").replace(" (3539 / 7725 pairs)", "").replace(" (8566)", "").strip())


# ----------------------------------------------------------------------------- tables
T = {}

# Locked 5-seed leave-one-out (full test)
m = pd.read_csv(f"{D}/master_existing_ablations_audit.csv")
lk = m[m.source_study == "Locked_5Seed_FullTest_PromptCoherent"].copy()
lk["ds"] = lk.dataset.map(short_ds)
for metric, lab, cap in [("blend_final_m1_mean", "tab:locked_blend",
                          "Locked 5-seed full-test results (step 20), \\emph{blended} readout $\\beta=0.25$. SRCC for IQA sets; PairAcc for HPDv2."),
                         ("pure_final_m1_mean", "tab:locked_pure",
                          "Locked 5-seed full-test results (step 20), \\emph{pure} $\\hat y_{\\mathrm{MM}}$ (no blend).")]:
    pv = lk.pivot_table(index="variant", columns="ds", values=metric, aggfunc="first")
    zs = lk.groupby("ds")["zs_m1_mean"].first()
    pv.loc["ZS (no TTA)"] = zs
    pv = pv.reset_index().rename(columns={"variant": "Variant"})
    order = ["ZS (no TTA)"] + [v for v in pv.Variant if v != "ZS (no TTA)"]
    pv = pv.set_index("Variant").loc[order].reset_index()
    T[lab] = table(pv, cap, lab, size="\\small")

# Dynamic MetaNet
dyn = pd.read_csv(f"{D}/exp_dynamic_metanet_per_step_summary.csv")
dd = dyn.copy()
dd["dataset"] = dd.dataset.str.replace(r"\(\d+\)", "", regex=True).str.strip()
dd["variant"] = dd.variant.str.split("_").str[0]
dd["loss_mode"] = dd.loss_mode.str.replace("_4Loss", "").str.replace("_PriorMSE", "-Prior")
dd = dd[["dataset", "loss_mode", "variant", "pure_s20_srcc", "pure_s25_srcc", "blend_live_yps_s25_srcc",
         "blend_static_yp0_s25_srcc", "delta_live_ypseudo_s25_vs_s0", "gate_w_l1_drift_s25"]]
dd.columns = ["Split", "Loss", "Var", "Pure@20", "Pure@25", "BlendLive@25", "BlendStatic@25",
              "$\\Delta$LiveYP", "Gate $L_1$"]
T["tab:dyn"] = table(dd, "Dynamic per-step \\texttt{CleanMetaNet} recalculation (V0 static; V1 live detached both; V2 live $y_i$ only; "
                     "V3 live $w_i$ only; V4 live differentiable; V5 EMA-smoothed live).", "tab:dyn",
                     colspec="lllrrrrrr", long=True, nd=4)
# Dynamic: V0 vs best other variant per (split, loss)
rows = []
for (ds, lm), g in dyn.groupby(["dataset", "loss_mode"], sort=False):
    v0 = g[g.variant.str.startswith("V0")]
    ot = g[~g.variant.str.startswith("V0")]
    if len(v0) == 0 or len(ot) == 0:
        continue
    v0p = float(v0.pure_s25_srcc.iloc[0])
    rows.append({"Split": ds.replace("(", "").replace(")", ""), "Loss": lm.replace("_", "-"), "V0 Pure@25": v0p,
                 "max$_{V1..V5}$ Pure@25": float(ot.pure_s25_srcc.max()),
                 "min$_{V1..V5}$ Pure@25": float(ot.pure_s25_srcc.min()),
                 "max $|\\Delta|$ vs V0": float((ot.pure_s25_srcc - v0p).abs().max()),
                 "mean $\\Delta$LiveYP(V1)": float(ot[ot.variant.str.startswith("V1")].delta_live_ypseudo_s25_vs_s0.mean())
                 if (ot.variant.str.startswith("V1")).any() else np.nan})
dyn_sum = pd.DataFrame(rows)
T["tab:dynsum"] = table(dyn_sum, "Dynamic-MetaNet effect size: spread of live variants V1--V5 around the static baseline V0 (Pure SRCC @ step 25).",
                        "tab:dynsum", colspec="llrrrrr")
DYN_MAX = float(dyn_sum["max $|\\Delta|$ vs V0"].max()) if len(dyn_sum) else float("nan")
DYN_SPLITS = ", ".join(sorted(set(dyn_sum.Split))) if len(dyn_sum) else ""

# Exp 2B counterfactuals
e2b = pd.read_csv(f"{D}/exp2b_counterfactual_summary.csv")
sel = e2b[(e2b.loss_mode == "Only_L_Prior_MSE") & (e2b.batch_mode == "PromptCoherent")]
pv = sel.pivot_table(index="counterfactual", columns="dataset", values="pure_s20_srcc", aggfunc="first")
pv.loc["ZS (no TTA)"] = sel.groupby("dataset")["zs_srcc"].first()
pv = pv.reset_index()
T["tab:e2b"] = table(pv, "Exp 2B: counterfactual teachers $y_{\\mathrm{cf}}$ (Only-PriorMSE, prompt-coherent, Pure SRCC @ step 20).",
                     "tab:e2b", colspec="lrrr")

# Exp 4C
e4c = pd.read_csv(f"{D}/exp4c_ypseudo_decomposition_audit.csv")
s4 = e4c[(e4c.step == 20) & (e4c.variant == "07_Only_PriorMSE") & (e4c.batch_regime == "PromptCoherent_BS64")]
pv = s4.pivot_table(index="inloop_target", columns="dataset", values="pure_srcc", aggfunc="first").reset_index()
tg = s4.pivot_table(index="inloop_target", columns="dataset", values="target_srcc", aggfunc="first").reset_index()
pv2 = pv.merge(tg, on="inloop_target", suffixes=(" Pure@20", " target SRCC"))
pv2.columns = [esc(c.replace(" (1320)", "").replace(" (800)", "")) if c != "inloop_target" else "In-loop target" for c in pv2.columns]
T["tab:e4c"] = table(pv2, "Exp 4C: decomposition of $y_{\\mathrm{pseudo}}$ used as the in-loop TTA target (Only-PriorMSE, prompt-coherent, step 20).",
                     "tab:e4c", size="\\small", header=[str(c) for c in pv2.columns])

# Exp 1A
e1a = pd.read_csv(f"{D}/exp1a_prior_mse_bs_summary.csv")[["config", "zs_srcc", "ypseudo_srcc", "srcc_gt_s15", "srcc_gt_s25", "best_srcc_gt", "best_step"]]
e1a.columns = ["Config", "ZS", "Teacher", "GT@15", "GT@25", "Best", "Best step"]
T["tab:e1a"] = table(e1a, "Exp 1A: Prior-MSE TTA vs.\\ batch size / ordering (SRCC vs.\\ GT).", "tab:e1a", colspec="lrrrrrr")

# Exp 1B
e1b = pd.read_csv(f"{D}/exp1b_unfreeze_hierarchy_summary.csv")[["dataset", "variant", "n_trainable_params", "srcc_gt_s25", "best_srcc_gt", "delta_s25_vs_zs"]]
e1b["dataset"] = e1b.dataset.str.replace(r"\(\d+\)", "", regex=True).str.strip()
e1b.columns = ["Dataset", "Trainable set", "\\#params", "GT@25", "Best", "$\\Delta$@25 vs ZS"]
T["tab:e1b"] = table(e1b, "Exp 1B: unfreezing hierarchy (which parameters should TTA adapt?).", "tab:e1b", colspec="llrrrr", long=True)

# Exp 1C rank-k
e1c = pd.read_csv(f"{D}/exp1c_rank_k_and_ntk_projection.csv")
ft = e1c.filter_type.unique().tolist()
keep = e1c[e1c.filter_type == "Truncated_SVD_Rank_k"].copy()
keep["config"] = keep.config.str.replace(r"\(\d+\)", "", regex=True).str.strip()
ks = [0.0, 4.0, 8.0, 12.0, 16.0, 24.0, 32.0, 48.0, 64.0]
keep = keep[keep.param.isin(ks)]
pv = keep.pivot_table(index="param", columns="config", values="srcc_vs_gt", aggfunc="first").reset_index()
pv["param"] = pv["param"].astype(int)
pv.columns = ["$k$"] + [esc(c) for c in pv.columns[1:]]
T["tab:e1c"] = table(pv, "Exp 1C: SRCC vs.\\ GT after projecting the one-shot update onto the top-$k$ right-singular modes of the Step-0 Jacobian.",
                     "tab:e1c", colspec="r" + "r" * (len(pv.columns) - 1), size="\\small", header=[str(c) for c in pv.columns])

# Exp 2A
e2a = pd.read_csv(f"{D}/exp2a_oracle_static_ceiling_vs_tta.csv")
cols = ["dataset", "zs_srcc", "s1_holistic_srcc", "mg4_srcc", "ypseudo_srcc", "grand_static_oracle_srcc",
        "only_prior_pure_best_srcc", "full4_pure_best_srcc", "full4_b025_best_srcc"]
e2a = e2a[cols].copy()
e2a["dataset"] = e2a.dataset.str.replace(r"\(\d+\)", "", regex=True).str.strip()
e2a.columns = ["Dataset", "ZS", "$S_{\\mathrm{hol}}$", "$y_{MG4}$", "$y_{\\mathrm{pseudo}}$", "Static oracle",
               "Prior-only best", "Full4 pure best", "Full4+$\\beta$ best"]
T["tab:e2a"] = table(e2a, "Exp 2A: static oracle blending ceiling versus TTA.", "tab:e2a", colspec="lrrrrrrrr")

# Exp 2C
e2c = pd.read_csv(f"{D}/exp2c_error_orthogonality_summary.csv")
c2 = e2c[["dataset", "zs_srcc", "ypseudo_srcc", "pred_corr_spearman", "threshold_rXY_times_rhoX_srcc",
          "excess_info_rhoY_minus_rXY_rhoX_srcc", "std_ratio_ypseudo_over_mm", "theo_optimal_alpha_zscore"]].copy()
c2["dataset"] = c2.dataset.str.replace(r"\(\d+\)", "", regex=True).str.strip()
c2.columns = ["Dataset", "$\\rho_X$ (student)", "$\\rho_Y$ (teacher)", "$r_{XY}$", "$r_{XY}\\rho_X$",
              "$\\rho_Y-r_{XY}\\rho_X$", "$\\sigma_{ps}/\\sigma_{MM}$", "$\\alpha^\\star_z$"]
T["tab:e2c"] = table(c2, "Exp 2C: weak-to-strong orthogonality test (Proposition~\\ref{prop:wts}); excess $>0$ $\\Rightarrow$ the teacher carries information the student lacks.",
                     "tab:e2c", colspec="lrrrrrrr")

# Exp 3A
e3a = pd.read_csv(f"{D}/exp3a_pre_vs_post_cross_attn_summary.csv")
e3a = e3a[["Dataset", "Loss_Mode", "Adapter", "Trainable_Params", "ZS_yMM_SRCC", "Pure_yMM_Step20_SRCC", "Pure_yMM_Step25_SRCC", "Delta_Pure25_vs_ZS"]].copy()
e3a["Dataset"] = e3a.Dataset.str.replace(r"\(\d+\)", "", regex=True).str.strip()
e3a["Loss_Mode"] = e3a.Loss_Mode.str.replace("Only_L_Prior_MSE", "Prior").str.replace("Full_4Loss", "Full4")
e3a.columns = ["Dataset", "Loss", "Adapter", "\\#par", "ZS", "Pure@20", "Pure@25", "$\\Delta$@25"]
T["tab:e3a"] = table(e3a, "Exp 3A: pre-QFormer (query) vs.\\ post-QFormer (readout) adapters.", "tab:e3a", colspec="lllrrrrr", long=True)

# Exp 3B probe
e3b = pd.read_csv(f"{D}/exp3b_linear_probe_info_gain.csv")
e3b = e3b[["Dataset", "Loss_Mode", "ZS_MLP_SRCC", "Teacher_yPrior_SRCC", "H0_Raw_KFold_SRCC", "H20_Raw_KFold_SRCC",
           "HLN0_BatchGroup_SRCC", "Concat_HLN0_plus_Delta_BatchGroup_SRCC"]].copy()
e3b["Dataset"] = e3b.Dataset.str.replace(r"\(\d+\)", "", regex=True).str.strip()
e3b["Loss_Mode"] = e3b.Loss_Mode.str.replace("Only_L_Prior_MSE", "Prior").str.replace("Full_4Loss", "Full4")
e3b.columns = ["Dataset", "Loss", "ZS MLP", "Teacher", "Probe $h^{(0)}$ (KFold)", "Probe $h^{(20)}$ (KFold)",
               "Probe LN$(h^{(0)})$ (group)", "Probe $[h^{(0)},\\Delta h]$ (group)"]
T["tab:e3b"] = table(e3b, "Exp 3B: ridge linear probes of GT MOS on frozen Q-Former pooled features vs.\\ the scalar \\texttt{MLP\\_IQA} head "
                     "(probes use ground-truth labels and are diagnostic only, not deployable).", "tab:e3b",
                     colspec="llrrrrrr", size="\\small")

# Exp 4A at step 0
e4a = pd.read_csv(f"{D}/exp4a_oracle_gradient_cosines_summary.csv")
a0 = e4a[e4a.step == 0][["dataset", "trajectory", "cos_Prior_vs_GTOracle", "cos_Desc10_vs_GTOracle", "cos_ITC_vs_GTOracle",
                          "cos_Cos128_vs_GTOracle", "cos_Prior_vs_Desc10", "loss_Desc10"]].copy()
a0["dataset"] = a0.dataset.str.replace(r"\(\d+\)", "", regex=True).str.strip()
a0["trajectory"] = a0.trajectory.str.replace("_Traj", "").str.replace("_", "-")
a0.columns = ["Dataset", "Traj.", "cos(Prior,GT)", "cos(Desc10,GT)", "cos(ITC,GT)", "cos(Cos128,GT)", "cos(Prior,Desc10)", "$\\mathcal{L}_{\\mathrm{Desc}}^{(10)}(Q_0)$"]
T["tab:e4a"] = table(a0, "Exp 4A: Step-0 oracle gradient cosines (cosine of each loss gradient wrt.\\ $Q$ with the ground-truth-MOS gradient) "
                     "and the Step-0 Layer-10 AE-50 residual used as an OOD certificate.", "tab:e4a", colspec="llrrrrrr", size="\\small")

# Exp 4B
e4b = pd.read_csv(f"{D}/exp4b_batching_interaction_summary.csv")
b4 = e4b[e4b.step == 20][["dataset", "batch_regime", "variant", "uniq_prompt_ratio", "pure_srcc", "blend_srcc"]].copy()
b4["dataset"] = b4.dataset.str.replace(r"\(\d+\)", "", regex=True).str.strip()
b4.columns = ["Dataset", "Batch regime", "Loss", "uniq. prompt ratio", "Pure@20", "Blend@20"]
T["tab:e4b"] = table(b4, "Exp 4B: batching regime $\\times$ loss interaction (step 20).", "tab:e4b", colspec="lllrrr", long=True)

# Step 1
s1 = pd.read_csv(f"{D}/step1_branch_error_correlations.csv")
s1 = s1[["dataset", "corr_err_S1_vs_MG4", "corr_err_S1_vs_Ret", "corr_epsMM_vs_etaPseudo", "var_err_S1", "var_err_MG4",
         "var_err_Pseudo_50_50", "variance_reduction_vs_avg_components_pct"]].copy()
s1.columns = ["Dataset", "corr($e_{S1},e_{MG4}$)", "corr($e_{S1},e_{Ret}$)", "corr($\\varepsilon_{MM},\\eta_{ps}$)",
              "Var $e_{S1}$", "Var $e_{MG4}$", "Var $e_{ps}$", "Var-reduction \\%"]
T["tab:step1"] = table(s1, "Step 1: teacher-branch error correlations and variance reduction of the 50/50 pseudo-label.", "tab:step1", colspec="lrrrrrrr", size="\\small")

# ----------------------------------------------------------------------------- document
PRE = r"""
\documentclass[11pt,a4paper]{article}
\usepackage[margin=2.2cm]{geometry}
\usepackage{amsmath,amssymb,amsthm,mathtools}
\usepackage{booktabs,array,multirow,graphicx,enumitem}
\usepackage{xcolor}
\usepackage[colorlinks=true,linkcolor=blue!50!black,urlcolor=blue!50!black,citecolor=blue!50!black]{hyperref}
\setlength{\parskip}{0.4em}\setlength{\parindent}{0pt}
\newtheorem{definition}{Definition}
\newtheorem{lemma}{Lemma}
\newtheorem{proposition}{Proposition}
\newtheorem{theorem}{Theorem}
\newtheorem{corollary}{Corollary}
\theoremstyle{remark}\newtheorem{remark}{Remark}
\newcommand{\E}{\mathbb{E}}
\newcommand{\R}{\mathbb{R}}
\newcommand{\Var}{\mathrm{Var}}
\newcommand{\Cov}{\mathrm{Cov}}
\newcommand{\ymm}{\hat y_{\mathrm{MM}}}
\newcommand{\yps}{y_{\mathrm{pseudo}}}
\newcommand{\sg}{\mathrm{sg}}
\newcommand{\status}[1]{\textcolor{red!60!black}{\textbf{[#1]}}}
\title{Weak-to-Strong Pseudo-Label Teaching for Episodic Query-Only\\Test-Time Adaptation of a Q-Former IQA Model:\\
Formal Theory, Complete Ablations, and a Three-Agent Debate}
\author{QFormer\_IQA\_TTA research log (auto-generated from experiment CSVs)}
\date{\today}
\begin{document}
\maketitle
\begin{abstract}
We formalize a test-time adaptation (TTA) scheme in which a Q-Former no-reference image-quality model $\ymm$ (the \emph{student},
trained on EvalMI-50K) adapts only its 32 shared query tokens $Q\in\R^{32\times 768}$ (24{,}576 parameters, episodic reset) toward a
frozen, label-free \emph{pseudo-label teacher} $\yps$ built from VLM-description retrieval and a learned meta-gate (\texttt{CleanMetaNet}).
We give (i) an exact moment--rank decomposition of the teaching loss, (ii) a derivative criterion for when a weaker, noisier teacher can still improve the student,
(iii) the complete empirical ablation record (Exps.~1A--4C, Step~1, locked 5-seed leave-one-out, and the new dynamic per-step \texttt{CleanMetaNet} study),
and (iv) a structured record of a three-agent, three-round debate that proposed, attacked, and re-formulated improvements,
ending in a consensus design (\emph{SpecOMD-v2}).
\textbf{Status discipline:} every number in the tables is read from a CSV produced by an executed experiment.
Everything in Sections~\ref{sec:debate}--\ref{sec:v2} is a \emph{proposal or hypothesis that has not yet been executed};
predicted gains are never presented as results.
\end{abstract}
\tableofcontents
\newpage
"""

SEC_SETUP = r"""
\section{Problem Setting and Notation}\label{sec:setup}
\paragraph{Student.} A frozen EVA-CLIP ViT-g/14 feeds a 12-layer BLIP-2 Q-Former with 32 learnable queries.
For image $i$ with prompt $p_i$, the mean-pooled last-layer query representation passes through a LayerNorm and a scalar head \texttt{MLP\_IQA},
giving $\ymm(Q;i)\in\R$ (a predicted MOS). A Layer-10 tap feeds attentive heads that predict four aspect embeddings (Technical, Aesthetics,
Naturalness, Defects) in a 50-D supervised linear-autoencoder space (AE-50).
\paragraph{Teacher (label-free).} With four aspect retrieval scores $y^{\mathrm{ret}}_k$ from a 3{,}000-sample EvalMI gallery, gate weights
$w\in\Delta^3$ from \texttt{CleanMetaNet}, a 128-D prompt--visual cosine score $y_{\cos}$, and a holistic retrieval score $S_{\mathrm{hol}}$:
\begin{align}
y_{MG4} &= 0.92\sum_{k=1}^4 w_k\,y^{\mathrm{ret}}_k + 0.08\,y_{\cos},\qquad
\yps = 0.50\,S_{\mathrm{hol}} + 0.50\,y_{MG4}. \label{eq:teacher}
\end{align}
\paragraph{TTA protocol.} For each episode (batch $b$ of size $B\le 64$), set $Q^{(0)}=Q_0$, run $S$ AdamW steps ($\mathrm{lr}=10^{-3}$, typically $S=20$)
on $Q$ only, read out $\ymm(Q^{(S)})$, and reset to $Q_0$. The locked ``4-loss'' objective is
\begin{equation}
\mathcal{L}_{\mathrm{Full4}}=1.00\,\mathcal{L}^{(10)}_{\mathrm{Desc}}+0.20\,\mathcal{L}_{\mathrm{ITC}}+0.40\,\mathcal{L}_{\text{Prior-MSE}}+0.15\,\mathcal{L}_{\cos128},
\qquad \mathcal{L}_{\text{Prior-MSE}}=\dfrac1B\sum_i(\ymm(Q;i)-\yps(i))^2 .
\end{equation}
The post-hoc blended prediction is $\hat y_{\mathrm{blend}}=(1-\beta)\ymm(Q^{(S)})+\beta\,\yps$ with $\beta=0.25$ (and $\beta=0$ on the in-distribution EvalMI split).
Datasets: EvalMI-Val (800; in-distribution), AGIQA-3K (800), AGIQA-20K (1320; generator-sorted, hence a Simpson's-paradox hazard),
HPDv2 (pairwise accuracy), AGHI-QA (800; human-centric OOD), Q-Eval (800 / full 8566).
Metrics: SRCC/PLCC against MOS; pairwise accuracy for HPDv2.
"""

SEC_THEORY = r"""
\section{Formal Theory}\label{sec:theory}
\subsection{Exact moment--rank decomposition of the teaching loss}
For a batch of size $B$ write student predictions $x\in\R^B$ and teacher targets $t\in\R^B$ with batch means $\mu_x,\mu_t$,
standard deviations $\sigma_x,\sigma_t$ (population), and Pearson correlation $r=r(x,t)$.
\begin{lemma}[Moment decomposition]\label{lem:moment}
$\displaystyle \frac1B\|x-t\|^2=(\mu_x-\mu_t)^2+(\sigma_x-\sigma_t)^2+2\sigma_x\sigma_t\,(1-r).$
\end{lemma}
\begin{proof}
Write $x=\mu_x\mathbf 1+\sigma_x z_x$, $t=\mu_t\mathbf 1+\sigma_t z_t$ with $z$ centred, unit-variance ($\dfrac1B\|z\|^2=1$, $\dfrac1B\mathbf 1^\top z=0$, $\dfrac1B z_x^\top z_t=r$).
Then $\dfrac1B\|x-t\|^2=(\mu_x-\mu_t)^2+\dfrac1B\|\sigma_xz_x-\sigma_tz_t\|^2=(\mu_x-\mu_t)^2+\sigma_x^2+\sigma_t^2-2\sigma_x\sigma_t r$,
and $\sigma_x^2+\sigma_t^2-2\sigma_x\sigma_t r=(\sigma_x-\sigma_t)^2+2\sigma_x\sigma_t(1-r)$. \qedhere
\end{proof}
\begin{corollary}[Why plain Prior-MSE hurts]\label{cor:termII}
Prior-MSE contains three forces: a \emph{batch-offset} force (Term~I), a \emph{spread-matching} force (Term~II), and the genuine \emph{rank} force $2\sigma_x\sigma_t(1-r)$.
If the teacher's spread is compressed, $\kappa=\sigma_t/\sigma_x^{(0)}<1$, Term~II drives the student's batch spread toward $\kappa\sigma_x^{(0)}$,
shrinking the dynamic range regardless of rank quality. Empirically $\kappa\in[0.603,0.674]$ on all OOD sets (Exp~2C, column $\sigma_{ps}/\sigma_{MM}$ in Table~\ref{tab:e2c}).
Deleting Term~II (Exp~2B counterfactual C4, Table~\ref{tab:e2b}) is decisive on generator-sorted AGIQA-20K (Pure SRCC@20 $0.781$ vs.\ $0.730$ for the real $\yps$ and $0.761$ zero-shot),
\emph{but not uniformly}: on AGHI-QA ($0.563$ vs.\ $0.577$) and Q-Eval ($0.407$ vs.\ $0.414$) the real teacher beats C4, i.e.\ the batch-offset term carries useful signal when batches are prompt-coherent.
This asymmetry is the motivation for gating the offset term by within-batch prompt coherence rather than deleting it outright.
\end{corollary}
\begin{remark}[Batch-offset hazard]
On generator-sorted AGIQA-20K, batches are nearly homogeneous in generator, so Term~I encodes a generator offset that the teacher estimates poorly
(teacher between-batch error is large); this is the empirical basis for the prompt-coherent versus random batching study (Exp~4B).
\end{remark}

\subsection{When can a weaker teacher improve a stronger student?}
Let $X=\ymm$ (student) and $Y=\yps$ (teacher), both $z$-scored, $g$ the (unobserved) ground truth, $\rho_X=r(X,g)$, $\rho_Y=r(Y,g)$, $r_{XY}=r(X,Y)$.
\begin{proposition}[Weak-to-strong criterion]\label{prop:wts}
For $\alpha\ge0$ the blend $X+\alpha Y$ has ground-truth correlation $\rho(\alpha)=(\rho_X+\alpha\rho_Y)/\sqrt{1+2\alpha r_{XY}+\alpha^2}$.
Then $\rho'(0)=\rho_Y-r_{XY}\rho_X$, so a small blend strictly improves on the student iff $\rho_Y>r_{XY}\rho_X$.
The maximiser is $\alpha^\star=\dfrac{\rho_Y-r_{XY}\rho_X}{\rho_X-r_{XY}\rho_Y}$ whenever $\rho_X>r_{XY}\rho_Y$.
\end{proposition}
\begin{proof}
Differentiate: $\rho'(\alpha)=\dfrac{\rho_Y(1+2\alpha r+\alpha^2)-(\rho_X+\alpha\rho_Y)(r+\alpha)}{(1+2\alpha r+\alpha^2)^{3/2}}$.
Expanding the numerator, the $\alpha^2\rho_Y$ terms cancel and it equals $(\rho_Y-r\rho_X)+\alpha\,(r\rho_Y-\rho_X)$.
At $\alpha=0$ this is $\rho_Y-r\rho_X$. Setting it to zero gives $\alpha^\star=(\rho_Y-r\rho_X)/(\rho_X-r\rho_Y)$. \qedhere
\end{proof}
The ``excess information'' column $\rho_Y-r_{XY}\rho_X$ in Table~\ref{tab:e2c} is exactly $\rho'(0)$; it is positive on all five OOD rows of that table. (EvalMI-Val is not part of the Exp~2C table, so the criterion is \emph{not} verified there by these CSVs.)
Proposition~\ref{prop:wts} concerns the \emph{static blend}. For \emph{gradient teaching} an analogous statement holds at the level of the Jacobian:
descent on $\|\ymm-Y\|^2$ moves $Q$ along $J^\top(Y-\ymm)$, which improves ground-truth correlation only to the extent that the component of $(Y-\ymm)$ lying in the column space of the
Step-0 Jacobian $J_0\in\R^{B\times 24576}$ is correlated with $(g-\ymm)$ rather than with teacher noise (Exp~1C, Table~\ref{tab:e1c}).

\subsection{Why only query tokens?}
Exp~1B (Table~\ref{tab:e1b}) shows that the 24{,}576-parameter query set is the only trainable set that never degrades below zero-shot on all three OOD splits;
adapting the scalar head (462K params) or the full Q-Former overfits the noisy teacher, consistent with the teacher error being partially shared with the student (Step~1, Table~\ref{tab:step1}).
Exp~3A (Table~\ref{tab:e3a}) shows post-Q-Former readout adapters, which sit outside the span supervised by $\mathcal{L}^{(10)}_{\mathrm{Desc}}$, are the unsafe direction.
"""

SEC_EXPERIMENTS = r"""
\section{Experimental Record}\label{sec:exp}
All tables below are generated from the CSVs in the project folder by \texttt{build\_formalized\_tex.py}.
\subsection{Step 1: teacher construction}
%%tab:step1%%
\subsection{Exp 1: optimisation geometry}
\paragraph{1A.} Batch size and ordering for Prior-MSE TTA. %%tab:e1a%%
\paragraph{1B.} Which parameters to adapt. %%tab:e1b%%
\paragraph{1C.} Jacobian-subspace projection (SVD rank $k$). %%tab:e1c%%
\subsection{Exp 2: the teacher as a weak-to-strong signal}
\paragraph{2A.} Static blending ceiling vs.\ TTA. %%tab:e2a%%
\paragraph{2B.} Counterfactual teachers (what part of $\yps$ is carrying the gain?). %%tab:e2b%%
\paragraph{2C.} Error orthogonality. %%tab:e2c%%
\subsection{Exp 3: where in the network should adaptation act?}
\paragraph{3A.} Pre- vs.\ post-Q-Former adapters. %%tab:e3a%%
\paragraph{3B.} Linear-probe information gain. %%tab:e3b%%
\subsection{Exp 4: gradient and target audits}
\paragraph{4A.} Oracle gradient cosines. %%tab:e4a%%
\paragraph{4B.} Batching interaction. %%tab:e4b%%
\paragraph{4C.} Decomposing the in-loop teacher. %%tab:e4c%%
\subsection{Locked 5-seed leave-one-out ablation}
%%tab:locked_blend%%
%%tab:locked_pure%%
"""

SEC_DYN = r"""
\section{Dynamic per-step \texttt{CleanMetaNet} Recalculation}\label{sec:dyn}
\paragraph{Question.} In the locked protocol the gate weights $w^{(0)}$ and prior $\yps^{(0)}$ are frozen at Step~0. As $Q$ updates,
the visual representation $v_{qf}^{(s)}=\mathrm{norm}(\mathrm{mean}(Q^{(s)}))$ changes, so one can recompute $w^{(s)}=w(v^{(s)}_{qf})$, $y_{\cos}^{(s)}$, and
$\yps^{(s)}$ every step (equation~\eqref{eq:teacher} with live inputs). Variants: V0 static; V1 live (detached) for both $w$ and $y_i$; V2 live $y_i$ only;
V3 live $w_i$ only; V4 live and differentiable through $Q$; V5 EMA-smoothed live.
\paragraph{Result (all 7 splits $\times$ both loss modes complete; single seed).}
Under the locked Full-4Loss objective, every live variant V1--V5 stays within $|\Delta|\le0.0011$ Pure SRCC@25 of the static V0 on every split --- the same order as the 5-seed standard deviation of the locked study (about $10^{-3}$ on AGIQA-3K), so no effect is distinguishable from noise.
Under Prior-only loss the picture is mixed and small: live recalculation \emph{hurts} AGIQA-20K (prompt-coherent: $-0.0115$ to $-0.0141$; random batches: $-0.0003$ to $-0.0012$), is slightly negative on EvalMI-Val and AGIQA-3K ($-0.0010$ to $-0.0024$), and slightly positive on AGHI-QA ($+0.0016$ to $+0.0028$) and Q-Eval ($+0.0020$ to $+0.0026$).
These last gains are single-seed and of the size of seed noise; they should not be read as a real improvement without repetition.
The live teacher's own SRCC against ground truth drifts in both directions (e.g.\ $-0.030$ on prompt-coherent AGIQA-20K under Prior-only, $+0.012$ on Q-Eval under Full4), consistent with, but not proof of, a student--teacher confirmation loop.
The effect is structurally small because \texttt{CleanMetaNet}'s prior head consumes the four retrieval scores $y^{\mathrm{ret}}_k$, which depend only on VLM text and the static gallery, and the gate weights barely move (the Defects weight $w_{\mathrm{def}}$ stays in $[0.2425,0.2456]$ at both step 0 and step 25 on every split).
\emph{Conclusion: live recalculation gives no reliable benefit; the static Step-0 teacher (V0) is simpler and equally good.}
%%tab:dynsum%%
%%tab:dyn%%
"""

SEC_DEBATE = r"""
\section{Three-Agent Debate}\label{sec:debate}
Three agents with distinct priors read all reports and CSVs and ran three rounds: \textbf{R1} propose, \textbf{R2} critique the other two,
\textbf{R3} concede, re-formulate, and write final critiques. Full texts are in the project folder
(\texttt{DEBATE\_R\{1,2,3\}\_AGENT\{1,2,3\}\_*.md}). Agent~1 = spectral/optimisation theorist, Agent~2 = cross-attention/representation architect,
Agent~3 = calibration/ranking/game-theoretic skeptic.
\status{All proposals below are unexecuted. Predicted gains in the agents' documents are hypotheses, not measurements.}

\subsection{Round 1: proposals}
\begin{table}[htbp]\centering\small
\caption{Round-1 proposals (five per agent; abbreviated).}\label{tab:r1}
\begin{tabular}{@{}p{1.1cm}p{4.2cm}p{9.6cm}@{}}\toprule
ID & Name & Core idea\\\midrule
D1-P1 & $\mathcal{L}_{OMD}$ & Decompose MSE per Lemma~\ref{lem:moment}; delete the spread term, rank-weight the correlation term, gate offset by within-batch prompt coherence.\\
D1-P2 & SpecProx-Q & Rotation-equivariant momentum plus $Q_0$-centred proximal shrinkage (weight decay toward $Q_0$, not 0).\\
D1-P3 & Proj-L10 & Zero-label OOD gate from the Step-0 Layer-10 residual; project the semantic gradient off the task gradient.\\
D1-P4 & DMA-Pack & Asymmetric pairwise rescue kernel; deterministic stratified packing of singleton prompts.\\
D1-P5 & SpecNTK-JS & Variance-matched James--Stein readout; one-step closed-form Jacobian solve.\\\midrule
D2-P1 & $SO(12)\times\Delta^{31}$ & Post-Q-Former Cayley rotation plus simplex slot pooling (+98 parameters).\\
D2-P2 & $4\times8$ aspect bank & Retrain Q-Former with block-partitioned aspect queries and skip-gated readout.\\
D2-P3 & [CLS]-sink / entropy floor & Penalise ViT-[CLS] cross-attention mass; impose a Layer-10 spatial entropy floor.\\
D2-P4 & Live visual gallery kNN & Query the EvalMI gallery with live adapted visual embeddings each step.\\
D2-P5 & $\mathcal{L}_{\text{Tether}}$ & Replace ITC by a stop-gradient tether to the Step-0 projected feature; moment-decoupled prior.\\\midrule
D3-P1 & Calib-TriPrior & Quantile-calibrate $y_{\cos128}$, fuse with retrieval, scale-invariant correlation loss.\\
D3-P2 & Surgical-Prior & Delete Term~II; Huber offset gated by prompt coherence.\\
D3-P3 & AsymRescue-Rank & Doubly gated pairwise margin loss with outlier cutoff.\\
D3-P4 & Minimax-Cert & OOD certificate $\mathcal{D}_0=\mathcal{L}^{(10)}_{\mathrm{Desc}}(Q_0)$ as gate; variance-decompressed readout.\\
D3-P5 & Anti-Simpson & Prompt-coherent vs.\ style-stratified packing switched by prompt repetition rate.\\\bottomrule
\end{tabular}\end{table}

\subsection{Round 2: cross-critique verdicts}
\begin{table}[htbp]\centering\small
\caption{Round-2 consensus verdicts, with the decisive evidence cited by the critics.}\label{tab:r2}
\begin{tabular}{@{}p{1.3cm}p{2.0cm}p{12.5cm}@{}}\toprule
ID & Verdict & Decisive evidence / required fix\\\midrule
D1-P1 & Modify & Keep Term-II deletion (Exp~2B C4). Fix the offset target so inter-batch offset has no step cliff between repeated-prompt and singleton batches.\\
D1-P2 & Modify & Per-token (not global scalar) preconditioning; rank-12 truncation drops AGHI-QA (Exp~1C), so do not truncate below $k\approx32$.\\
D1-P3 & Modify & Projecting the semantic gradient fully orthogonal to the task gradient removes its noise-braking role where task--oracle cosine is negative (Exp~4A, AGIQA-20K).\\
D1-P4 & Modify & Unconditional Gaussian margin kernel suppresses the very ``overconfident blind-spot'' pairs that need rescue (Exp~3C); use relative-margin dominance.\\
D1-P5 & Modify / Reject & Keep a variance-restored readout; reject the one-step frozen-Jacobian solve (Exp~1C: monotone degradation on AGIQA-20K).\\\midrule
D2-P1 & \textbf{Reject} & Parameters lie outside the span supervised by $\mathcal{L}^{(10)}_{\mathrm{Desc}}$; post-QF adapters crash (Exp~3A); 55 of 66 Cayley modes have zero first-order Step-0 effect.\\
D2-P2 & Reject & Requires Stage-1 retraining; violates the frozen-checkpoint protocol.\\
D2-P3 & Reject/Modify & Layer-10 spatial entropy \emph{decreases} during successful adaptation (Exp~3B per-layer attention), so an entropy floor has the wrong sign; thresholds mis-scaled.\\
D2-P4 & \textbf{Reject} & Gallery retrieval is weak OOD (SRCC 0.25--0.46) and live updating degrades the teacher (Sec.~\ref{sec:dyn}).\\
D2-P5 & Modify & Salvage $\mathcal{L}_{\text{Tether}}$ (zero gradient at $Q_0$); fix unscaled MSE term and inverted gradient projection.\\\midrule
D3-P1 & Reject/Modify & Using $y_{\cos128}$ as an in-loop \emph{target} fails (Exp~4C T4); only its scale-free \emph{head} use survives.\\
D3-P2 & Modify & Equivalent to D1-P1; anchor to $Q_0$ when reducing $\lambda_{\mathrm{Desc}}$.\\
D3-P3 & Keep (minor fix) & Fix a unit mismatch between the correlation and ranking terms.\\
D3-P4 & Modify & Arithmetic slip on AGIQA-3K gate; replace discrete step truncation by a smooth gate.\\
D3-P5 & Keep (minor fix) & Replace binary switch and seed-sensitive $K$-means by deterministic SVD strided slicing.\\\bottomrule
\end{tabular}\end{table}
\paragraph{Unanimous points after Round 2.} (i) delete $\mathcal{L}_{\mathrm{ITC}}$ ($w_{\mathrm{itc}}=0$): its Step-0 gradient has negative cosine with the oracle on AGHI-QA and HPDv2 (Table~\ref{tab:e4a});
(ii) delete the spread-matching Term~II; (iii) gate adaptation by the Step-0 Layer-10 residual $\mathcal{D}_0$, which separates in-distribution (EvalMI-Val $\approx0.026$) from all OOD splits ($\ge0.09$).

\subsection{Round 3: Tiered consensus}
\begin{table}[htbp]\centering\small
\caption{Round-3 consensus tiers.}\label{tab:r3}
\begin{tabular}{@{}p{2.2cm}p{13.6cm}@{}}\toprule
Tier & Mechanisms\\\midrule
\textbf{Tier 1 (core)} & Centred, Huber-robust moment-decoupled loss (no Term~II); $\mathcal{L}_{\text{Tether}}$ replacing ITC; $\mathcal{D}_0$ innovation gate; norm-balanced gradient coupling; $Q_0$-proximal token-floor optimiser; hybrid prompt-group plus residual-style packing; variance-restored readout with prompt-tie shield; \emph{static} Step-0 teacher.\\
\textbf{Tier 2 (optional ablation)} & Per-token RMS vs.\ dampened AdamW; one-sided [CLS]-sink hinge on layers 2/4.\\
\textbf{Tier 3 (rejected)} & Post-QF rotation/simplex readout (D2-P1); $4\times8$ retraining (D2-P2); Layer-10 entropy floor (D2-P3); live visual-gallery kNN and live MetaNet (D2-P4, V1--V5); one-step NTK solve (D1-P5b); fully-orthogonal projection ($\kappa_{\mathrm{proj}}=1$); per-batch Blom quantiles; $y_{\cos128}$ as an in-loop target.\\\bottomrule
\end{tabular}\end{table}
"""

SEC_V2 = r"""
\section{Consensus Design: SpecOMD-v2 (Proposed, Not Yet Run)}\label{sec:v2}
\status{This section specifies a method. No result for it exists yet; Section~\ref{sec:blueprint} gives the ablation that would test it.}
\paragraph{Notation.} Batch $b$ with student predictions $\hat y_i(Q)$, detached Step-0 batch moments $(\mu_{b,0},\sigma_{b,0})$, teacher $y^\star_i$ with batch moments $(\mu^\star_b,\sigma^\star_b)$,
$z^\star_i=(y^\star_i-\mu^\star_b)/(\sigma^\star_b+\epsilon)$, $z_{i}(Q)=(\hat y_i(Q)-\mu_b(Q))/(\sigma_b(Q)+\epsilon)$, and running (EMA, $\alpha=0.2$) Step-0 moments $\bar\mu_{0},\bar\mu^\star$.
$\gamma_b\in[0,1]$ is the within-batch repeated-prompt fraction.
\begin{enumerate}[leftmargin=1.5em]
\item \textbf{Teacher (frozen at Step 0).} $y^\star=0.75\,\yps+0.25\,\tilde y_{\cos}$ with $\tilde y_{\cos}$ the source-affine map of $y_{\cos128}$ onto $\yps$'s EvalMI-Val moments.
\item \textbf{Gate.} $\nu_b=\mathrm{clip}\big((\bar{\mathcal D}_0-\tau_{ID})/(\tau_{OOD}-\tau_{ID}),0,1\big)$ with $\mathcal{D}_0=\mathcal{L}^{(10)}_{\mathrm{Desc}}(Q_0;b)$, $\tau_{ID}=0.038$, $\tau_{OOD}=0.075$; if $\nu_b=0$ return $\hat y(Q_0)$.
\item \textbf{Centred offset target.} $\tilde\mu^{\mathrm{tar}}_b=\mu_{b,0}+\gamma_b\big[(\mu^\star_b-\bar\mu^\star)-(\mu_{b,0}-\bar\mu_0)\big]$.
\item \textbf{Moment-decoupled Huber loss.}
$\mathcal{L}_{\mathrm{OMD}}=2\,\ell_{\delta_\mu}(\mu_b(Q)-\tilde\mu^{\mathrm{tar}}_b)+(\sigma_b(Q)-\sigma_{b,0})^2+2\sigma_{b,0}^2\,\dfrac1B\sum_i\ell_{\delta_z}(z_i(Q)-z^\star_i)$, with $\delta_\mu=0.06,\ \delta_z=1.35$.
\item \textbf{Rescue hinge.} $W_{ij}=\sigma\!\big(\dfrac{|\Delta z^\star_{ij}|-0.65}{0.20}\big)\sigma\!\big(\dfrac{|\Delta z^\star_{ij}|-1.10|\Delta z^{(0)}_{ij}|}{0.25}\big)(1+2\,\mathbb I[p_i\simeq p_j])$ and
$\mathcal{L}_{\mathrm{DMA}}=\sigma_{b,0}^2\,\dfrac{\sum_{i<j}W_{ij}\max(0,\min(1.5,|\Delta z^\star_{ij}|)-\mathrm{sgn}(\Delta z^\star_{ij})(z_i-z_j))^2}{\sum W_{ij}+\epsilon}$.
\item \textbf{Task / semantic split.} $\mathcal{L}_{\mathrm{task}}=\mathcal{L}_{\mathrm{OMD}}+0.35\,\mathcal{L}_{\mathrm{DMA}}$;
$\mathcal{L}_{\mathrm{sem}}=\mathcal{L}^{(10)}_{\mathrm{Desc}}+0.15\,\dfrac1B\sum_i\big(1-\cos(v_i(Q),\sg[v_i(Q_0)])\big)$ (the second term is $\mathcal{L}_{\text{Tether}}$; its gradient vanishes at $Q_0$).
\item \textbf{Norm-balanced coupling.} $g=g_{\mathrm{task}}+\rho\,\dfrac{\max(\|g_{\mathrm{task}}\|,\,0.25\|g^{(0)}_{\mathrm{task}}\|)}{\|g_{\mathrm{sem}}\|+\epsilon}\,g_{\mathrm{sem}}$, $\rho=0.55$.
\item \textbf{Proximal token-floor update.} With Adam moments $\hat m,\hat v$ and $\tilde v_{u,d}=\max(\hat v_{u,d},0.10\cdot\overline{\hat v}_{u,\cdot})$:
$Q^{(s+1)}=Q_0+\dfrac{1}{1+\nu_b\eta\lambda}\big((Q^{(s)}-Q_0)-\nu_b\eta\,\hat m/(\sqrt{\tilde v}+\epsilon)\big)$, $\eta=10^{-3},\ \lambda=0.05$.
\item \textbf{Readout.} Variance-restored teacher $\tilde y^{\mathrm{read}}=\bar\mu_{MM}+\dfrac{\bar\sigma_{MM}}{\bar\sigma^\star}(y^\star-\bar\mu^\star)$,
$\hat y_{\mathrm{final}}=(1-\beta_b)\hat y(Q^{(S)})+\beta_b\tilde y^{\mathrm{read}}$, $\beta_b=\nu_b\,\psi_{\mathrm{pair}}(b)\,\mathrm{clip}\!\big(\dfrac{1-r_{b,0}}{1.10+(1-r_{b,0})},0,0.30\big)$, where $\psi_{\mathrm{pair}}$ shields tied same-prompt pairs.
\end{enumerate}

\subsection{Formal guarantees}
\begin{theorem}[Zero in-distribution risk]\label{thm:id}
If $\bar{\mathcal D}_0\le\tau_{ID}$ then $\nu_b=0$, the algorithm returns $\hat y(Q_0)$ and performs no backward pass; hence on such batches SpecOMD-v2 equals the zero-shot student exactly.
\end{theorem}
\begin{proof} Immediate from step 2. \qedhere\end{proof}
\begin{theorem}[Task descent under norm-balanced coupling]\label{thm:nash}
Let $c=\max(\|g_{\mathrm{task}}\|,0.25\|g^{(0)}_{\mathrm{task}}\|)$ and $\theta$ the angle between $g_{\mathrm{task}}$ and $g_{\mathrm{sem}}$. Then
$\langle g,g_{\mathrm{task}}\rangle=\|g_{\mathrm{task}}\|^2+\rho c\|g_{\mathrm{task}}\|\cos\theta\ \ge\ \|g_{\mathrm{task}}\|\big(\|g_{\mathrm{task}}\|-\rho c\big)$.
In particular, whenever $\|g_{\mathrm{task}}\|\ge0.25\|g^{(0)}_{\mathrm{task}}\|$ (so $c=\|g_{\mathrm{task}}\|$), $\langle g,g_{\mathrm{task}}\rangle\ge(1-\rho)\|g_{\mathrm{task}}\|^2>0$ for every angle $\theta$.
\end{theorem}
\begin{proof} Expand the inner product and use $\cos\theta\ge-1$. \qedhere\end{proof}
\begin{remark}[Correction to the debate record]
The agents stated the bound as $(1-\rho)\|g_{\mathrm{task}}\|$ (dimensionally inconsistent) and without the $c=\|g_{\mathrm{task}}\|$ condition.
When $\|g_{\mathrm{task}}\|$ falls below the floor, $\rho c$ can exceed $\|g_{\mathrm{task}}\|$ and the guarantee lapses; the bound above is the correct one.
\end{remark}
\begin{proposition}[Offset-target neutrality]\label{prop:offset}
If the EMAs $\bar\mu_0,\bar\mu^\star$ equal the stationary means of $\mu_{b,0}$ and $\mu^\star_b$, then $\E_b[\tilde\mu^{\mathrm{tar}}_b]=\E_b[\mu_{b,0}]$ for every $\gamma_b\in[0,1]$,
so mixing repeated-prompt batches ($\gamma_b>0$) and singleton batches ($\gamma_b=0$) introduces no systematic offset step.
\end{proposition}
\begin{proof} $\E[(\mu^\star_b-\bar\mu^\star)-(\mu_{b,0}-\bar\mu_0)]=0$ under stationarity, so the bracket vanishes in expectation for any $\gamma_b$ independent of the centred terms. \qedhere\end{proof}
\begin{remark}
Proposition~\ref{prop:offset} is an in-expectation statement under an idealised stationarity assumption; per-batch offsets are still noisy, and on strongly non-stationary streams the EMAs lag.
\end{remark}
\paragraph{Known weaknesses recorded by the critics.}
(a) The method introduces many constants (0.75/0.25, 0.038/0.075, 0.06, 1.35, 0.65/0.20, 1.10/0.25, 0.35, 0.55, 0.25, 0.10, 0.05, 0.30); several were chosen by inspecting the same splits we evaluate on (e.g.\ $\tau_{ID},\tau_{OOD}$ are read from Exp~4A on EvalMI-Val and the OOD sets),
so any gain measured on those splits is optimistically biased unless thresholds are fixed on a disjoint development split.
(b) The $\mathcal{D}_0$ gate is a single-source certificate calibrated on one in-distribution dataset. (c) The theorem on offsets depends on EMA stationarity.
"""

SEC_BLUEPRINT = r"""
\section{Ablation Blueprint for SpecOMD-v2}\label{sec:blueprint}
Cumulative rows, evaluated on EvalMI-Val, AGIQA-3K, AGIQA-20K (generator-sorted), HPDv2-Full, AGHI-QA, Q-Eval-Full, with 5 seeds and thresholds fixed on a held-out development split:
\begin{center}\small\begin{tabular}{@{}cl@{}}\toprule
Row & Configuration\\\midrule
R0 & Zero-shot student $Q_0$\\
R1 & Locked baseline: Full4 loss + $\beta=0.25$ (EvalMI $\beta=0$)\\
R2 & + centred Huber moment-decoupled loss + $\mathcal{D}_0$ gate\\
R3 & + $\mathcal{L}_{\text{Tether}}$ ($w_{\mathrm{itc}}=0$) + norm-balanced coupling\\
R4 & + source-affine tri-prior + relative-dominance rescue hinge\\
R5 & + token-floor proximal $Q_0$ optimiser\\
R6 & + causal-window prompt-residual packing + variance-restored readout\\\bottomrule
\end{tabular}\end{center}
Single-factor ablations on top of R6: remove each Tier-1 mechanism; add each Tier-2 mechanism; vary $W\in\{64,256,N\}$.
Negative controls: re-enable each Tier-3 mechanism.

\section{Conclusions and Open Items}
\begin{itemize}[leftmargin=1.5em]
\item \textbf{Established (executed, in CSVs):} query-only adaptation is the safe parameter set; Prior-MSE contains a harmful spread-matching term (Corollary~\ref{cor:termII}, Table~\ref{tab:e2b});
the teacher carries excess information on OOD but not on EvalMI-Val (Table~\ref{tab:e2c}); post-Q-Former adapters are unsafe (Table~\ref{tab:e3a}); live per-step \texttt{CleanMetaNet} recalculation gives no reliable benefit (Sec.~\ref{sec:dyn}).
\item \textbf{Proposed, untested:} SpecOMD-v2 and its predicted improvements. The debate agents' numeric forecasts should be treated as hypotheses.
\item \textbf{Methodological caveat:} several diagnostics (Exp~3B probes, oracle cosines) use ground-truth labels and are explanatory only; thresholds in SpecOMD-v2 were motivated by the evaluation splits.
\end{itemize}

\appendix
\section{File Manifest}
All source material lives in \texttt{/home/ovais/QFormer\_IQA\_TTA/ypseudo\_teaching\_ymm\_all\_files/}:
\texttt{AGENT\_\{1..4\}\_REPORT.md}, \texttt{MASTER\_UNIFIED\_EXPLANATION.md}, \texttt{DEBATE\_R\{1,2,3\}\_AGENT\{1,2,3\}\_*.md},
\texttt{exp*.csv}, \texttt{step1\_*.csv}, \texttt{master\_existing\_ablations\_audit.csv}, \texttt{exp\_dynamic\_metanet\_per\_step\_\{summary,trajectory\}.csv},
\texttt{eval\_dynamic\_live\_metanet\_per\_step\_tta.py}, and this document's generator \texttt{build\_formalized\_tex.py}.
\end{document}
"""

doc = PRE + SEC_SETUP + SEC_THEORY + SEC_EXPERIMENTS + SEC_DYN + SEC_DEBATE + SEC_V2 + SEC_BLUEPRINT
doc = doc.replace("%%DYNSPLITS%%", esc(DYN_SPLITS)).replace("%%DYNMAX%%", f"{DYN_MAX:.4f}")
for k, v in T.items():
    doc = doc.replace(f"%%{k}%%", "\n" + v + "\n")
assert "%%tab" not in doc, [l for l in doc.splitlines() if "%%tab" in l]
with open(OUT, "w") as f:
    f.write(doc)
print("wrote", OUT, len(doc))
