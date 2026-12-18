# ROUND 3 DEFINITIVE SYNTHESIS & FINAL CROSS-CRITIQUE — DEBATER 1
## Spectral NTK, Optimization & Batch-Geometry Theorist (`SpecOMD-v2`)

**Author**: Debater 1 (Spectral NTK, Optimization & Batch-Geometry Theorist)  
**Target System**: Frozen Stage-1 `LightweightL10OnlyMeanPoolQFormer` (`best_of_all_v2_seed42`) + Frozen `CleanMetaNet` (`Stage-1` Prior), Zero-Retrain Episodic `Query_Only` Adaptation ($\mathbf{Q} \in \mathbb{R}^{1 \times 32 \times 768}$, $P = 24,576$ adapted floats, episodic reset $\mathbf{Q} \leftarrow \mathbf{Q}_0$, strictly zero GT / zero domain-oracle leakage).  
**Inputs Audited**: `DEBATE_R2_AGENT1_CRITIQUES.md`, `DEBATE_R2_AGENT2_CRITIQUES.md`, `DEBATE_R2_AGENT3_CRITIQUES.md`, and all 38 workspace CSV tables (including `exp_dynamic_metanet_per_step_summary.csv` rows `1–31`).

---

## PART I — Point-by-Point Concessions & Mathematical Rebuttals to Debater 2 and Debater 3

Scientific rigor requires adopting every empirically and algebraically proven critique while refuting claims that contradict subspace calculus or CSV measurements. Below we separate **four formal concessions** (all corrected cleanly in Part II) from **four mathematical rebuttals**.

### 1.1 Four Formal Concessions Where Debater 2 and Debater 3 Proved Genuine Flaws

1. **Concession 1 — `Proj-L10` (`D1-P3` Eq. 8) Lexicographic Stackelberg Flaw & `L_ITC` Late-Step Spring (Conceded to Both D2 & D3)**:
   - **What D2 (`Section 2, D1-P3 Flaw 1`) and D3 (`Section 2.3, Theorem 1`) Proved**: Projecting $\mathbf{g}_{\text{sem}}$ onto $\mathbf{g}_{\text{omd}}^\perp$ grants the noisy prior gradient $\mathbf{g}_{\text{omd}} = \mathbf{g}_{\text{true}} + \mathbf{g}_{\boldsymbol{\eta}}$ 100% lexicographic Stackelberg priority. In `exp4a_oracle_gradient_cosines_summary.csv`, `cos_JacEps_vs_JacEta` is **`0.9948` (`AGIQA-20K`, row 12), `0.9488` (`HPDv2`, row 47), `0.9251` (`AGHI-QA`, row 37), and `0.7797` (`Q-Eval`, row 27)**, while `cos_Prior_vs_GTOracle` on `AGIQA-20K` is **`-0.0478` (`PromptCoherent` row 12, `57.1%` negative batches)** and **`-0.1143 -> -0.1734` (`RandomBS64` rows 22, 24, `95.2%` negative batches)**. Deleting the component of $\mathbf{g}_{\text{sem}}$ antiparallel to $\mathbf{g}_{\text{omd}}$ strips $\mathcal{L}_{\text{Desc}}^{(10)}$'s noise-cancelling brake (`cos_Desc10_step_vs_HarmfulTeacherNoise = +0.0495 -> +0.0913` in `exp4a` rows 17–20, meaning $-\mathbf{g}_{\text{sem}}$ directly opposes $-\mathbf{g}_{\boldsymbol{\eta}}$!). Furthermore, scaling $\|\mathbf{g}_{\text{sem}}^\perp\|$ purely by $\|\mathbf{g}_{\text{omd}}\|$ causes semantic anchoring to vanish if $\|\mathbf{g}_{\text{omd}}\|$ shrinks.
   - **Concession on `L_Tether` (`D2-P5` Eq. 215)**: D2 rightly noted that `02_LOO_NoITC` (`w_itc = 0` in vacuum) drops `AGIQA-3K` (`0.8419 -> 0.8401`, Pure `0.8308 -> 0.8286`) and `AGIQA-20K` (`0.7748 -> 0.7725`, `master_existing_ablations_audit.csv` rows 4, 22) because `L_ITC` flips positive at Steps 15–20 (`+0.0865 -> +0.1251`, `exp4a` rows 15–16). Replacing `L_ITC` with D2's **Self-Visual Trajectory Tether** $\mathcal{L}_{\text{Tether}}(\mathbf{Q}) = \frac{1}{B}\sum_{i=1}^B \big(1 - \cos(\mathbf{v}_i(\mathbf{Q}), \text{sg}[\mathbf{v}_i(\mathbf{Q}_0)])\big)$ gives **exact zero gradient at Step 0** ($\nabla_{\mathbf{Q}}\mathcal{L}_{\text{Tether}}|_{\mathbf{Q}_0} \equiv \mathbf{0}$, eliminating `L_ITC`'s `-0.244` Step-0 prompt-collision bias on `AGHI-QA`/`HPDv2`!) while restoring a smooth quadratic manifold spring at Steps 10–20.
   - **Concession on Causal EMA $\mathcal{D}_0$ Gate (`D3` Flaw 3.2)**: `HPDv2`'s mean Step-0 `loss_Desc10 = 0.0939` (`exp4a` row 47) sits only `0.0059` above our R1 $\tau_{\text{OOD}} = 0.088$, causing half of `HPDv2` episodes to dip below `1.0`. Moving the gate to a **causal EMA $\bar{\mathcal{D}}_{0,\text{ema}}$** over $[\tau_{\text{ID}}, \tau_{\text{OOD}}] = [0.038, 0.075]$ keeps `EvalMI-Val` (`0.0260`) at exact `0.000` (`46%` safety margin) while saturating uniformly at `1.000` on `AGIQA-3K` (`~0.080`), `HPDv2` (`0.0939`), `Q-Eval` (`0.1820`), `AGHI-QA` (`0.1904`), and `AGIQA-20K` (`0.2378`).
   - **Exact Upgrade in `SpecOMD-v2`**: Replace asymmetric `Proj-L10` with **Lipschitz-Floored Symmetric Norm-Balanced Nash Coupling** (Eq. 9), eliminating the `26.2x` `L_Desc10` stiffness clamp (`AGHI-QA`/`Q-Eval`) while preserving `55%` antiparallel noise braking (`AGIQA-20K`/`HPDv2`).

2. **Concession 2 — `SpecProx-Q` (`D1-P2`): Modes $k \in [16, 48]$ on `AGHI-QA` & 1-Scalar `v_glob` Starvation (Conceded to Both D2 & D3)**:
   - **What D2 (`exp1c_rank_k_and_ntk_projection.csv` rows 77–83) and D3 (`Section 2.2`) Proved**: Hard SVD truncation at $k=12$ crashes `AGHI-QA` to **`0.4909` (`-0.0344` below ZS `0.5253`, row 78)** whereas smooth full-spectrum `NTK_GradientFlow_Tau` reaches `0.5746` (`row 90`) and live Q-Former reaches `0.5851`, proving fine-grained anatomical defects require modes $k \in [16, 48]$ plus nonlinear Jacobian rotation $\mathbf{J}(\mathbf{Q}^{(s)}) \ne \mathbf{J}_0$. Furthermore, our R1 code (`line 153`) collapsed Eq. (4)'s 32 token RMS accumulators to a single global scalar `v_glob`, starving heterogeneous BERT embedding channels over $S=20$ steps.
   - **Exact Upgrade in `SpecOMD-v2`**: Retain exact $\mathbf{Q}_0$-centered proximal contraction (`wd -> Q_0`, never `0`), and replace 1-scalar `v_glob` with **Token-Floor Dampened Preconditioning** $\tilde{v}_{u,d}^{(s)} = \max\big(\hat{v}_{u,d}^{(s)},\, 0.10\,\bar{v}_u^{(s)}\big)$ at standard `lr = 1e-3` (Eq. 10–11). Every BERT channel adapts at full speed (keeping modes $16..48$ mobile on `AGHI-QA`), while tail-coordinate noise amplification is strictly bounded by $\le \frac{1}{\sqrt{0.10}} = 3.16\times$ (vs. `AdamW`'s $10^8\times$).

3. **Concession 3 — `DMA-Pack` (`D1-P4` Eq. 9) Blindspot Suppression & `D1-P1` Inter-Batch Offset Step-Cliff (Conceded to Both D3 & D2)**:
   - **Blindspot Bug (`D3` Section 2.4 Flaw 4.1)**: Our unconditional Gaussian $\exp(-(\Delta z_{ij,\text{MM}}^{(0)})^2 / 0.605)$ suppressed pairwise gradients by **`86.5%–97.6%`** whenever $|\Delta z_{ij,\text{MM}}^{(0)}| \in [1.1, 1.5]$ — accidentally silencing rescues on `ZS_Overconfident_Blindspot` pairs (`exp3c_blindspot_and_defect_subsets.csv` rows 3, 9, 15, where Student assigns `+0.39..+0.55σ` to deformed limbs and Teacher assigns `-0.54..-0.76σ`!). Also, `L_OMD` lacked a Huber cap against `>1.35σ` catastrophic outliers (`0.00%` rescued in `exp2c`), and `loss_rank_cos` (`0.25 * (1 - r(y_cos, z_ps))`) degraded `0.7514`-SRCC `y_cos_128D` toward `0.6675`-SRCC `y_pseudo` (`step1` rows 19 vs. 21).
   - **Inter-Batch Offset Cliff & Streaming Causal Window (`D2` Section 2 Flaw 1 & `D3` Flaw 1.2/1.3/4.3)**: Packing `multi_idx` episodes ($\gamma_b \approx 1$) separately from `single_idx` episodes ($\gamma_b = 0$) under raw `target_mu = gamma_b * mu_ps + (1 - gamma_b) * mu_0` creates an inter-batch mean jump $\gamma_b(\bar{\mu}_{\text{ps}} - \bar{\mu}_0)$ (`+0.0958` on `HPDv2` row 23/28, `+0.0768` on `AGIQA-3K` row 9/14, `-0.3156` on `AGIQA-20K` row 16/21 in `step1`!), while `c_0 = 0.72` triggers spuriously on boilerplate quality tags and `[t_prompt, v_qformer]` PC1 confounds topic with style.
   - **Exact Upgrades in `SpecOMD-v2`**: (i) Fuse source-calibrated `y_cos_128D` *into* static $y_{i,\text{ps}}^{\star}$ (Eq. 1) and drop `loss_rank_cos`; (ii) center teacher offset onto the student's causal EMA mean $\tilde{\mu}_b^{\text{tar}}$ (`zero` inter-batch cliff across `multi_idx` and `single_idx`!) with Huber cap $\delta_\mu = 0.06$ and `cos > 0.95` prompt gate (Eq. 4–5); (iii) Huberize `L_OMD` standardized residuals at $\delta_z = 1.35$ (Eq. 5) and replace the unconditional Gaussian in `DMA` with **Relative Teacher-Margin Dominance + One-Sided Hinge** (Eq. 6–7); (iv) stratify *all* singletons on **prompt-residualized visual PC1** inside a **causal streaming window $W = 256$** (Module 1).

4. **Concession 4 — Formal Retirement of `SpecNTK-1Step` (`D1-P5b`) & Fix of Unit-Z Kurtosis Indicator (`D1-P5a` Eq. 12)**:
   - **`SpecNTK-1Step` Retired**: Both D2 (`exp1c` row 90: `AGHI-QA` caps at `0.5746` vs. `0.5851` live) and D3 (`exp1c` rows 38–47: frozen $\mathbf{J}_0$ cannot re-steer cross-attention [`exp3a` rows 28–29] AND requires $B=64$ VJP backward passes = **`3.2x` slower** than $S=20$ scalar-loss backward passes!) are completely right. `D1-P5b` is formally retired.
   - **`D1-P5a` Fixed**: D3 rightly proved that after global batch z-scoring, $\mathbb{E}|Z_1 - Z_2| = 2/\sqrt{\pi} \approx 1.128$, making $\mathbb{I}[\overline{|\Delta z_{\text{MM}}|} > \overline{|\Delta z_{\text{ps}}|}] $ a discontinuous kurtosis test, and per-batch $\sigma_b^{(S)}$ rescaling adds $\pm 9\%\text{--}13\%$ scale jitter on `B=32/40` remainder batches. Replaced in Eq. (12)–(14) with **causal EMA scale matching**, **continuous intra-prompt variance ratio**, and a **closed-form `EvalMI-Val` source-calibrated Gauss-Markov weight $\beta_b^{\star}$** (zero `0.40` magic constant!).

---

### 1.2 Four Mathematical & Empirical Rebuttals Where D2 or D3 Were Mistaken

1. **Rebuttal 1 — Refuting Debater 2's Claim That `exp3b_linear_probe_info_gain.csv` Justifies Post-Q-Former Readout Adaptation (`D2-P1` `SO(12) + Δ^31`)**:
   - In `DEBATE_R2_AGENT2_CRITIQUES.md` (Section 1 & lines 178–183), D2 cites the supervised GT linear-probe gap on $\mathbf{h}_{\text{LN}}^{(12)} \in \mathbb{R}^{768}$ (`0.8336` vs. `0.7609` on `AGIQA-20K`, `0.7664` vs. `0.5253` on `AGHI-QA`) to insist on keeping `+98` post-Q-Former `SO(12) + Δ^31` readout parameters.
   - **Refutation (Unanimous `D1 + D3` Proof)**: A supervised probe fits **true human MOS $y_{\text{GT}}$** (`5-fold CV`). At test time, $y_{\text{GT}}$ is unobserved; post-Q-Former parameters see **zero gradient from $\mathcal{L}_{\text{Desc}}^{(10)}$, $\mathcal{L}_{\text{Tether}}$, or $\mathcal{L}_{\text{XAttn}}$** ($\nabla_{\mathbf{M},\boldsymbol{\alpha}}\mathcal{L}_{\text{Sem}} \equiv \mathbf{0}$, `D3 Theorem 2`) and have `55` zero-Jacobian Cayley gauge modes + `11` unconstrained PCA regression directions + `31` simplex DoF (`D1 R2 Section 2.1`) that regress fixed Step-0 features directly onto noisy $y_{\text{pseudo}}$ (`0.3336` SRCC on `Q-Eval`!), **reproducing `exp3a`'s `-0.2316` (`AGIQA-20K` row 26) and `-0.0506` (`Q-Eval` row 40) crashes** while making readout coordinates batch-dependent ($\mathbf{U}_{12}(b_1) \ne \mathbf{U}_{12}(b_2)$). Freezing `MLP_IQA(mean_pool)` is the indispensable architectural filter (`Exp 2B C6b`) that rejects feature-orthogonal VLM hallucinations!

2. **Rebuttal 2 — Refuting Debater 2's Claim That Live Visual-AE50 $\to \mathcal{G}_{\text{AE50}}$ kNN (`D2-P4`) "Cannot Echo-Chamber" (`D2` R2 line 115)**:
   - D2 claims that because $\mathcal{G}_{\text{AE50}}$ (`3,000` `EvalMI` embeddings + GT MOS) is frozen, querying it with live $\hat{\mathbf{z}}^{(10)}(\mathbf{Q}^{(s)})$ cannot echo-chamber.
   - **Refutation**: Echo-chambering does **not** require mutating dictionary keys — it occurs whenever **query selection $F(\mathbf{Q}^{(s)}) = y_{\text{v-ret}}(\hat{\mathbf{z}}^{(10)}(\mathbf{Q}^{(s)}); \mathcal{G})$ shares the student's visual blindspot**! When $\mathbf{Q}_0$ misses extra fingers on `AGHI-QA` (`loss_Desc10 = 0.1904`), $\hat{\mathbf{z}}^{(10)}(\mathbf{Q}_0)$ retrieves clean `EvalMI` portraits ($F(\mathbf{Q}_0) \approx \hat{y}_0$), driving $\text{corr}(\varepsilon_{\text{MM}}, \varepsilon_{\text{teacher}}^{(s)}) \to 1$. Worse, even *clean* VLM AE-50 gallery kNN has **`0.2468` SRCC on `Q-Eval`** and **`0.2730` on `AGHI-QA`** (`step1` rows 32, 39) and crashes `AGIQA-20K` TTA by **`-0.1014` (`0.7609 -> 0.6595`, `exp4c` row 55)**, while live `CleanMetaNet` updates (`exp_dynamic_metanet` rows 28–31) degraded `live_ypseudo` by **`-0.0299` on `AGIQA-20K`**.

3. **Rebuttal 3 — Refuting Debater 2's Rejection of Calibrated `y_cos_128D` (`D2` R2 lines 106–111)**:
   - D2 claimed `3_y_cos_128D` is *"Q-Former's own Step-0 prompt-alignment cosine — collinear with the student's Step-0 subspace"*, citing `exp4c` `T4_Only_y_cos_128D`'s `-0.0304` `Q-Eval` crash.
   - **Refutation via `step1_calibration_mse_vs_srcc_audit.csv` Column `corr_residual_with_epsMM`**:
     1) `3_y_cos_128D` is `CleanMetaNet`'s **VLM-description-to-image `128D` projection cosine** (`proj_img_128 · proj_txt_128`), NOT prompt cosine!
     2) Inspecting `step1` column `corr_residual_with_epsMM` proves `3_y_cos_128D` actually has **LOWER error correlation with `y_MM_ZeroShot` than `5_y_pseudo_Prior_50_50` on EVERY major OOD dataset**:
        - `AGIQA-20K` (`rows 19 vs 21`): `corr_residual_with_epsMM = 0.5724` (vs. `0.7056` for `y_pseudo`!) with **`+0.0838` higher SRCC (`0.7514` vs. `0.6675`)**!
        - `AGHI-QA` (`rows 33 vs 35`): `corr_residual_with_epsMM = 0.6084` (vs. `0.9272` for `y_pseudo`!).
        - `Q-Eval (800)` (`rows 40 vs 42`): `corr_residual_with_epsMM = 0.7119` (vs. `0.8988` for `y_pseudo`!) with **`+0.0365` higher SRCC (`0.3700` vs. `0.3336`)**!
     3) `T4_Only_y_cos_128D` failed in `exp4c` *only* because `exp4c` ran **raw MSE** against a `2.73x` scale-inflated branch (`pred_std = 0.236–0.343`, `mean_bias = +0.203..+0.300 / -0.353`)! However, D2 *is* right that on `AGIQA-3K` (`0.7694` vs. `0.7781`, PLCC `0.6066` vs. `0.8089`), `AGHI-QA` (`0.5227` vs. `0.5445`), and `HPDv2-Full` (`0.5134` vs. `0.5493`), `y_cos_128D` trails `Locked_y_pseudo` marginally — so blending **`75%` `Locked_y_pseudo` + `25%` source-affine-calibrated `y_cos_128D`** captures the exact Pareto optimum between both agents!

4. **Rebuttal 4 — Correcting D2's `EvalMI-Val` Gate Number (`D2` R2 line 148)**:
   - D2 wrote `EvalMI-Val = 0.0382` and `AGIQA-20K = 0.1045`. In `exp4a_oracle_gradient_cosines_summary.csv` (`rows 2, 12`), actual Step-0 `loss_Desc10` is **`0.0260` on `EvalMI-Val`** and **`0.2378` on `AGIQA-20K`**. Thus $[\tau_{\text{ID}}, \tau_{\text{OOD}}] = [0.038, 0.075]$ provides a wide, exact zero-false-positive separator.

---

## PART II — Re-Given v2.0 Unified Mathematical Formulation (`SpecOMD-v2`)

**Design Guarantee**: `0` Stage-1 retraining, `0` extra adapted parameters beyond $\mathbf{Q} \in \mathbb{R}^{32 \times 768}$ (`24,576` floats), `0` offline test-pool lookahead required (`W = 256` causal streaming window), and **every calibration/gate constant grounded in `EvalMI-Val` source statistics or standard robust statistics** ($\delta_z = 1.35$, 95%-Gaussian Huber point).

### 2.1 Module 0: Source-Calibrated Monotone Static Tri-Prior ($y_{i,\text{ps}}^{\star}$)
Using **frozen source-domain `EvalMI-Val` moments** (`step1` rows 5 & 7: $\mu_{\text{ps}}^{\text{src}} = 0.5148, \sigma_{\text{ps}}^{\text{src}} = 0.0736$; $\mu_{\text{cos}}^{\text{src}} = 0.6077, \sigma_{\text{cos}}^{\text{src}} = 0.3433$), map $y_{i,\text{cos,128D}}$ onto $y_{i,\text{pseudo}}$'s exact physical scale (`100%` $B=1$-causal, strictly monotone, preserving cross-batch generator offsets without Blom Gaussian tail distortion or noisy `y_ret_AE50` inflation) and lock at Step 0 (`V0_Static_Step0`):
$$\tilde{y}_{i,\text{cos}}^{\text{src}} = \mu_{\text{ps}}^{\text{src}} + \frac{\sigma_{\text{ps}}^{\text{src}}}{\sigma_{\text{cos}}^{\text{src}}}\big(y_{i,\text{cos,128D}} - \mu_{\text{cos}}^{\text{src}}\big), \qquad y_{i,\text{ps}}^{\star} = 0.75\,y_{i,\text{pseudo}} + 0.25\,\tilde{y}_{i,\text{cos}}^{\text{src}}. \tag{1}$$

### 2.2 Module 1: Causal Window Hybrid Prompt-Coherent & Prompt-Residualized Style Packing
Within a bounded causal FIFO window of $W = 4B = 256$ test samples (supporting $W = N$ pool evaluation identically):
1. Cluster exact/near-duplicate prompts ($\cos(\hat{\mathbf{t}}_i, \hat{\mathbf{t}}_j) > 0.95$) into multi-sample groups $\mathcal{I}_{\text{multi}}$; place all remaining samples in $\mathcal{I}_{\text{single}}$ (**no binary `0.15`/`0.85` dataset switch**, stratifying `Q-Eval`'s `75.4%` singletons alongside `AGIQA-20K`!).
2. For $i \in \mathcal{I}_{\text{single}}$, strip prompt semantics from Step-0 mean-pooled Q-Former features $\mathbf{v}_{i,0} \in \mathbb{R}^{768}$ (`D3-P5`):
   $$\tilde{\mathbf{v}}_i = \text{normalize}\!\Big(\mathbf{v}_{i,0} - \big(\mathbf{v}_{i,0}^\top \hat{\mathbf{t}}_i\big)\hat{\mathbf{t}}_i\Big), \tag{2}$$
   sort $\mathcal{I}_{\text{single}}$ deterministically along the top singular vector $\mathbf{w}_1 = \text{SVD}_1(\tilde{\mathbf{V}}_{\text{single}})$, interleave via strided quantiles $b_m = \{\pi(m + k M_{\text{single}})\}$ (`D1-P4`), and slice $\mathcal{I}_{\text{multi}} \mathbin{\Vert} \mathcal{I}_{\text{single}}^{\text{strat}}$ into episodes $b$ of size $B \le 64$.

### 2.3 Module 2: Causal EMA Step-0 Layer-10 Innovation Gate ($\nu_b$)
Evaluate Step-0 Layer-10 AE-50 residual $\mathcal{D}_{b,0} = \mathcal{L}_{\text{Desc}}^{(10)}(\mathbf{Q}_0; b)$ and update causal EMA $\bar{\mathcal{D}}_{0,\text{ema}} \leftarrow (1 - \alpha_{\text{ema}})\bar{\mathcal{D}}_{0,\text{ema}} + \alpha_{\text{ema}}\mathcal{D}_{b,0}$ ($\alpha_{\text{ema}} = 0.20$, initialized to $\mathcal{D}_{1,0}$):
$$\nu_b = \text{clip}\!\left(\frac{\bar{\mathcal{D}}_{0,\text{ema}} - \tau_{\text{ID}}}{\tau_{\text{OOD}} - \tau_{\text{ID}}},\; 0,\; 1\right), \qquad \tau_{\text{ID}} = 0.038,\quad \tau_{\text{OOD}} = 0.075. \tag{3}$$
If $\nu_b = 0$ (`EvalMI-Val`: `0.0260 < 0.038`), **immediately return $\hat{\mathbf{y}}_b(\mathbf{Q}_0)$** (`0` backward passes, exact ID preservation!).

### 2.4 Module 3: Centered-Huber Moment-Decoupled + Relative-Dominance Objective & Tethered Semantics
Update causal Step-0 student/teacher running moments $(\bar{\mu}_{0,\text{ema}}, \bar{\sigma}_{0,\text{ema}}, \bar{\mu}_{\text{ps},\text{ema}}^{\star}, \bar{\sigma}_{\text{ps},\text{ema}}^{\star})$ with $\alpha_{\text{ema}} = 0.20$. Let $\gamma_b = 1 - \frac{|\mathcal{U}_{0.95}(b)| - 1}{B - 1} \in [0, 1]$ be the within-batch prompt repetition fraction, $\mu_{b,0}, \sigma_{b,0}$ the detached Step-0 batch student moments, and $z_{i,\text{ps}}^{\star} = (y_{i,\text{ps}}^{\star} - \mu_{b,\text{ps}}^{\star})/(\sigma_{b,\text{ps}}^{\star} + \epsilon)$.

1. **Zero-Cliff Student-Centered Batch Offset Target**:
   $$\tilde{\mu}_b^{\text{tar}} = \mu_{b,0} + \gamma_b\Big[\big(\mu_{b,\text{ps}}^{\star} - \bar{\mu}_{\text{ps},\text{ema}}^{\star}\big) - \big(\mu_{b,0} - \bar{\mu}_{0,\text{ema}}\big)\Big]. \tag{4}$$
   *Invariance*: $\mathbb{E}_b[\tilde{\mu}_b^{\text{tar}}] = \bar{\mu}_{0,\text{ema}}$ identically for both $\gamma_b = 1$ (`multi_idx`) and $\gamma_b = 0$ (`single_idx`), **mathematically abolishing inter-batch step cliffs** while transferring prompt-level quality offsets!

2. **Outlier-Shielded Variance-Locked Huber-OMD Loss ($\delta_\mu = 0.06, \delta_z = 1.35$)**:
   With live $\mu_b(\mathbf{Q}), \sigma_b(\mathbf{Q})$ and $z_{i,\text{MM}}(\mathbf{Q}) = (\hat{y}_i(\mathbf{Q}) - \mu_b(\mathbf{Q}))/(\sigma_b(\mathbf{Q}) + \epsilon)$:
   $$\mathcal{L}_{\text{OMD-v2}}(\mathbf{Q}) = 2\,\ell_{\delta_\mu}\!\big(\mu_b(\mathbf{Q}) - \tilde{\mu}_b^{\text{tar}}\big) + \big(\sigma_b(\mathbf{Q}) - \sigma_{b,0}\big)^2 + 2\,\sigma_{b,0}^2 \cdot \frac{1}{B}\sum_{i=1}^B \ell_{\delta_z}\!\big(z_{i,\text{MM}}(\mathbf{Q}) - z_{i,\text{ps}}^{\star}\big). \tag{5}$$
   *(Inside $|z_{i,\text{MM}} - z_{i,\text{ps}}^{\star}| \le 1.35$, the third term equals $2\sigma_{b,0}^2(1 - r_b)$ identically while bounding `>1.35σ` catastrophic teacher outliers!)*

3. **Relative-Dominance One-Sided Hinge Rescue ($\mathcal{L}_{\text{DMA-v2}}$, Preserving Blindspot Rescues)**:
   $$W_{ij}^{\text{dom}} = \sigma\!\left(\frac{|\Delta z_{ij,\text{ps}}^{\star}| - 0.65}{0.20}\right)\cdot \sigma\!\left(\frac{|\Delta z_{ij,\text{ps}}^{\star}| - 1.10\,|\Delta z_{ij,\text{MM}}^{(0)}|}{0.25}\right)\cdot\big(1 + 2\,\mathbb{I}[p_i \overset{0.95}{=} p_j]\big), \tag{6}$$
   $$\mathcal{L}_{\text{DMA-v2}}(\mathbf{Q}) = \sigma_{b,0}^2 \frac{\sum_{i<j} W_{ij}^{\text{dom}} \, \max\!\Big(0,\; \min(1.5, |\Delta z_{ij,\text{ps}}^{\star}|) - \text{sign}(\Delta z_{ij,\text{ps}}^{\star})\big(z_{i,\text{MM}}(\mathbf{Q}) - z_{j,\text{MM}}(\mathbf{Q})\big)\Big)^2}{\sum_{i<j} W_{ij}^{\text{dom}} + \epsilon}. \tag{7}$$

4. **Task & Zero-Step-0-Bias Tethered Semantic Objectives (`w_itc = 0`)**:
   $$\mathcal{L}_{\text{Task-v2}}(\mathbf{Q}) = \mathcal{L}_{\text{OMD-v2}}(\mathbf{Q}) + 0.35\,\mathcal{L}_{\text{DMA-v2}}(\mathbf{Q}), \qquad \mathcal{L}_{\text{Sem-v2}}(\mathbf{Q}) = \mathcal{L}_{\text{Desc}}^{(10)}(\mathbf{Q}) + 0.15\,\frac{1}{B}\sum_{i=1}^B \Big(1 - \cos\big(\mathbf{v}_i(\mathbf{Q}),\, \text{sg}[\mathbf{v}_i(\mathbf{Q}_0)]\big)\Big). \tag{8}$$

### 2.5 Module 4: Lipschitz-Floored Nash Gradient Coupling & `SpecProx-Q v2` ($S = 20$ Steps)
Compute $\mathbf{g}_{\text{task}}^{(s)} = \nabla_{\mathbf{Q}}\mathcal{L}_{\text{Task-v2}}(\mathbf{Q}^{(s)})$ and $\mathbf{g}_{\text{sem}}^{(s)} = \nabla_{\mathbf{Q}}\mathcal{L}_{\text{Sem-v2}}(\mathbf{Q}^{(s)})$. Couple via **Symmetric Norm-Balanced Nash Bargaining** ($\rho_{\text{sem}} = 0.55$, floored at $0.25\|\mathbf{g}_{\text{task}}^{(0)}\|_F$ so semantic anchoring never vanishes near student-teacher agreement while natural step-decay prevents unit-sphere chattering!):
$$\mathbf{g}_{\text{coupled}}^{(s)} = \mathbf{g}_{\text{task}}^{(s)} + \rho_{\text{sem}} \frac{\max\!\big(\|\mathbf{g}_{\text{task}}^{(s)}\|_F,\, 0.25\|\mathbf{g}_{\text{task}}^{(0)}\|_F\big)}{\|\mathbf{g}_{\text{sem}}^{(s)}\|_F + \epsilon}\,\mathbf{g}_{\text{sem}}^{(s)}. \tag{9}$$
Update each query token $u \in \{1..32\}$, channel $d \in \{1..768\}$ with **Token-Floor Dampened Preconditioning** ($\eta_0 = 10^{-3}, \beta_1 = 0.9, \beta_2 = 0.99, \tau_{\text{floor}} = 0.10, \lambda_{Q_0} = 0.05$):
$$\tilde{v}_{u,d}^{(s)} = \max\!\left(\hat{v}_{u,d}^{(s)},\; \tau_{\text{floor}}\cdot\frac{1}{768}\sum_{d'=1}^{768}\hat{v}_{u,d'}^{(s)}\right), \tag{10}$$
$$\mathbf{Q}_{u,d}^{(s+1)} = \mathbf{Q}_{0,u,d} + \frac{1}{1 + \nu_b\eta_0\lambda_{Q_0}}\!\left(\big(\mathbf{Q}_{u,d}^{(s)} - \mathbf{Q}_{0,u,d}\big) - \nu_b\eta_0 \frac{\hat{m}_{u,d}^{(s)}}{\sqrt{\tilde{v}_{u,d}^{(s)}} + \epsilon}\right). \tag{11}$$

### 2.6 Module 5: Source-Precision-Calibrated Causal EMA Readout (`JS-Cert v2`)
Update adapted student EMA moments $(\bar{\mu}_{\text{MM},\text{ema}}^{(S)}, \bar{\sigma}_{\text{MM},\text{ema}}^{(S)})$ and variance-align $y_{i,\text{ps}}^{\star}$ without per-batch tail jitter:
$$\tilde{y}_{i,\text{ps}}^{\text{read}} = \bar{\mu}_{\text{MM},\text{ema}}^{(S)} + \frac{\bar{\sigma}_{\text{MM},\text{ema}}^{(S)}}{\bar{\sigma}_{\text{ps},\text{ema}}^{\star}}\big(y_{i,\text{ps}}^{\star} - \bar{\mu}_{\text{ps},\text{ema}}^{\star}\big). \tag{12}$$
Using the **exact source-domain teacher/student error-variance ratio measured on `EvalMI-Val`** (`step1` rows 2 & 7: $\tau_{\text{src}}^2 = \text{MSE}_{\text{src}}(y_{\text{ps}}) / \text{MSE}_{\text{src}}(\hat{y}_{\text{MM}}) = 0.005924 / 0.002825 = \mathbf{2.10} \implies \tau_{\text{src}}^2 - 1 = 1.10$, **zero target tuning!**) and continuous scale-free intra-prompt variance ratio $\eta_{\text{wp}}(\mathbf{u}) = \frac{\text{mean}_{(i,j)\in\mathcal{P}_{0.95}}(u_i - u_j)^2}{2\,\text{Var}_b(\mathbf{u}) + \epsilon}$ plus teacher tie fraction $\pi_{\text{tie}}(b)$:
$$\psi_{\text{pair}}(b) = 1 - 0.70\,\gamma_b \cdot \max\!\left(\pi_{\text{tie}}(b),\; \sigma\!\left(\frac{\eta_{\text{wp}}(\hat{\mathbf{y}}_b^{(S)}) - \eta_{\text{wp}}(\mathbf{y}_{b,\text{ps}}^{\star})}{0.10}\right)\right), \tag{13}$$
$$\beta_b^{\star} = \nu_b \cdot \psi_{\text{pair}}(b) \cdot \text{clip}\!\left(\frac{1 - r_{b,0}}{1.10 + (1 - r_{b,0})},\; 0,\; 0.30\right), \qquad \hat{y}_{i,\text{final}} = (1 - \beta_b^{\star})\,\hat{y}_{i,\text{MM}}(\mathbf{Q}^{(S)}) + \beta_b^{\star}\,\tilde{y}_{i,\text{ps}}^{\text{read}}. \tag{14}$$

### 2.7 Self-Contained Reference Implementation (`SpecOMD-v2`)
```python
def specomd_v2_adapt_episode(model, batch, ema_state, S=20, lr=1e-3, lam_q0=0.05, rho_sem=0.55):
    # Module 0: Source-anchored monotone static Tri-Prior (EvalMI-Val checkpoint constants)
    y_cos_cal = 0.5148 + (0.0736 / 0.3433) * (batch.y_cos_128d_det - 0.6077)
    y_ps_star = (0.75 * batch.y_pseudo_det + 0.25 * y_cos_cal).detach()

    # Step-0 forward pass & causal EMA updates (alpha_ema = 0.20)
    with torch.no_grad():
        out0 = model.forward_step0(batch)  # y_mm_0, v_mm_0 (256D norm), l_desc10_0
    ema_state.update_step0(out0.y_mm_0, y_ps_star, float(out0.l_desc10_0))

    # Module 2: Zero-GT Layer-10 Semantic Innovation Gate
    nu_b = max(0.0, min(1.0, (ema_state.d0_ema - 0.038) / (0.075 - 0.038)))
    if nu_b <= 1e-6 or batch.B < 2:
        return out0.y_mm_0, out0.y_mm_0  # Exact 0.8784-0.8788 ID preservation, 0 backward passes!

    # Precompute detached Step-0 batch quantities & Relative-Dominance weights W_dom
    mu_0, sig_0 = out0.y_mm_0.mean(), out0.y_mm_0.std(unbiased=False).clamp_min(1e-6)
    mu_ps, sig_ps = y_ps_star.mean(), y_ps_star.std(unbiased=False).clamp_min(1e-6)
    z_mm_0, z_ps = (out0.y_mm_0 - mu_0) / sig_0, (y_ps_star - mu_ps) / sig_ps
    gamma_b = batch.prompt_repeat_fraction_cos095()
    target_mu = mu_0 + gamma_b * ((mu_ps - ema_state.mu_ps_ema) - (mu_0 - ema_state.mu_0_ema))
    W_dom, sign_ps, margin_ps = build_relative_dominance_pairs(z_mm_0, z_ps, batch.same_prompt_mask)

    # Module 3 & 4: 20-step Nash-coupled Token-Floor Proximal-Q0 optimization
    q = model.query_tokens  # [1, 32, 768]
    q0 = q.detach().clone()
    m_buf, v_buf = torch.zeros_like(q, dtype=torch.float32), torch.zeros_like(q, dtype=torch.float32)
    g_task0_norm = None

    for s in range(1, S + 1):
        y_mm, v_mm, l_desc10 = model.forward_live(batch)
        mu_q = y_mm.mean()
        sig_q = (y_mm - mu_q).pow(2).mean().add(1e-12).sqrt()
        z_q = (y_mm - mu_q) / sig_q

        l_omd = (2.0 * F.huber_loss(mu_q, target_mu, delta=0.06)
                 + (sig_q - sig_0).pow(2)
                 + 2.0 * (sig_0 ** 2) * F.huber_loss(z_q, z_ps, delta=1.35))
        dz_q = z_q.unsqueeze(1) - z_q.unsqueeze(0)
        hinge = F.relu(margin_ps - sign_ps * dz_q).pow(2)
        l_dma = (sig_0 ** 2) * (W_dom * hinge).sum() / W_dom.sum().clamp_min(1e-6)
        l_task = l_omd + 0.35 * l_dma
        l_sem = l_desc10 + 0.15 * (1.0 - (v_mm * out0.v_mm_0).sum(dim=-1)).mean()

        g_task = torch.autograd.grad(l_task, q, retain_graph=True)[0].float()
        g_sem = torch.autograd.grad(l_sem, q, retain_graph=False)[0].float()
        nt = g_task.norm()
        if g_task0_norm is None:
            g_task0_norm = nt.item()
        g_coupled = g_task + (rho_sem * max(nt.item(), 0.25 * g_task0_norm) / (g_sem.norm().item() + 1e-12)) * g_sem

        with torch.no_grad():
            m_buf.mul_(0.9).add_(g_coupled, alpha=0.1)
            v_buf.mul_(0.99).addcmul_(g_coupled, g_coupled, value=0.01)
            m_hat = m_buf / (1.0 - 0.9 ** s)
            v_hat = v_buf / (1.0 - 0.99 ** s)
            v_tilde = torch.maximum(v_hat, 0.10 * v_hat.mean(dim=-1, keepdim=True))
            eff_lr = nu_b * lr
            dq = ((q.float() - q0.float()) - eff_lr * m_hat / (v_tilde.sqrt() + 1e-8)) / (1.0 + eff_lr * lam_q0)
            q.copy_((q0.float() + dq).to(q.dtype))

    with torch.no_grad():
        y_tta = model.forward_step0(batch).y_mm_0
    ema_state.update_post_tta(y_tta)
    y_ps_read = ema_state.mu_tta_ema + (ema_state.sig_tta_ema / ema_state.sig_ps_ema) * (y_ps_star - ema_state.mu_ps_ema)
    r_b0 = float((z_mm_0 * z_ps).mean().clamp(-0.99, 0.99).item())
    psi_pair = compute_continuous_intra_prompt_shield(y_tta, y_ps_star, gamma_b, batch.same_prompt_mask)
    beta_star = nu_b * psi_pair * min(0.30, max(0.0, (1.0 - r_b0) / (1.10 + (1.0 - r_b0))))
    y_final = (1.0 - beta_star) * y_tta + beta_star * y_ps_read
    q.copy_(q0)  # Exact episodic reset
    return y_tta, y_final
```

---

## PART III — Final Audit of D2's & D3's Revised R2 Trajectories & Master Council Blueprint

### 3.1 Remaining Traps Audited in Debater 2's & Debater 3's Round-2 Salvage Proposals

To ensure **zero subtle regressions** enter the final LaTeX manuscript or benchmark suite, we flag five lingering failure modes in D2's (`DEBATE_R2_AGENT2_CRITIQUES.md` §4) and D3's (`DEBATE_R2_AGENT3_CRITIQUES.md` §4–5) Round-2 synthesis plans:

1. **Trap D2-R2.1 — D2's Persistence on `SO(12) + Δ^31` (`D2-P1`) & Live Visual-AE50 Gallery Co-Evolution (`D2-P4`)**:
   In `DEBATE_R2_AGENT2_CRITIQUES.md` lines 181–183, D2 still bundles `D2-P1` and `D2-P4` into the unified framework. Both are **rejected `2-to-1` (`D1 + D3`)** on hard mathematical and CSV grounds (`D2-P1` bypasses $\mathcal{L}_{\text{Desc}}^{(10)}$ and $\mathcal{L}_{\text{Tether}}$ identically, causing `-0.2316` post-QF overfitting; `D2-P4` routes OOD-blind visual queries through a `0.247`-SRCC kNN bottleneck causing `-0.1014` TTA collapse in `exp4c` row 55 and `-0.0299` live drift in `exp_dynamic_metanet` row 29). **Must be excluded from the core consensus architecture.**
2. **Trap D2-R2.2 — D2's Un-Normalized $\lambda_{\text{Desc}}^{(10)} \ge 1.0$ With PCGrad (`D2` R2 line 125, 168)**:
   PCGrad only modifies gradients when $\langle \mathbf{g}_{\text{Prior}}, \mathbf{g}_{\text{Desc10}}\rangle < 0$. On `AGHI-QA` (`exp4a` rows 42–45) and `Q-Eval` (`rows 32–35`), `cos_Prior_vs_Desc10` is **slightly positive (`+0.006` to `+0.059`)** for the first 15 steps while $\|\mathbf{g}_{\text{Desc10}}\|_2$ (`0.0215`) is **`6.5x–15x` larger** than $\|\mathbf{g}_{\text{Prior}}\|_2$ (`0.0033`)! Thus un-normalized PCGrad performs **zero projection** on Steps 0–15, letting `L_Desc10` dominate the optimizer's RMS accumulator and recreating `Full_4Loss`'s `-0.0218` `AGHI-QA` clamp! **Explicit norm-balancing (`Eq. 9`) is strictly required at all cosine signs.**
3. **Trap D3-R2.1 — D3's Pool-Quantile `Calib-TriPrior` (`D3` R2 line 231, 247) Inflates `y_ret_AE50` Noise (`12x–70x`) & Violates Streaming Causality**:
   Standardizing raw `2_y_ret_AE50_Gated` (`pred_std = 0.0143–0.0364`, `0.2468` SRCC on `Q-Eval`, `step1` rows 4, 39) up to student variance amplifies kNN quantization noise variance by up to $70\times$ while discarding `CleanMetaNet`'s `4_y_MG4`, and Blom $\Phi^{-1}$ over pool $\mathcal{E}$ requires full-dataset lookahead $N$ and warps bimodal `AGHI-QA` tails. **Module 0 (`0.75 y_pseudo + 0.25 y_cos_src_cal` via `EvalMI-Val` checkpoint moments)** achieves D3's exact goal with `0` lookahead, `0` noise blowup, and strict monotonicity.
4. **Trap D3-R2.2 — D3's Pure Unit-Sphere Sum $\frac{\mathbf{g}_{\text{prior}}}{\|\mathbf{g}_{\text{prior}}\|} + \rho_{\text{sem}}\frac{\mathbf{g}_{\text{sem}}}{\|\mathbf{g}_{\text{sem}}\|}$ (`D3` R2 line 85) Causes Non-Convergent Limit-Cycle Chattering**:
   Normalizing $\mathbf{g}_{\text{prior}}$ to unit norm `1.0` at every step prevents gradient norm decay as residuals approach zero, causing late-step oscillation around stationary points when paired with constant-LR `AdamW(eps=1e-4)`. Keeping $\mathbf{g}_{\text{task}}^{(s)}$ at its natural Huber-bounded physical scale and matching $\mathbf{g}_{\text{sem}}^{(s)}$ via Eq. (9) preserves exact `1 : 0.55` norm balance **and** smooth asymptotic convergence.
5. **Trap D3-R2.3 — Full-Pool Readout Standardization (`D3` R2 line 235, 253)**:
   Using full-test-set $(\mu_{\mathcal{E}}, \sigma_{\mathcal{E}})$ in post-TTA blending violates online causal evaluation; **causal EMA moments** ($\bar{\mu}_{\text{MM},\text{ema}}^{(S)}, \bar{\sigma}_{\text{MM},\text{ema}}^{(S)}$ in Eq. 12) eliminate both lookahead leakage and `B=32/40` tail-batch variance jitter.

---

### 3.2 Ranked Master Council Synthesis Table (For the 4th LaTeX Formalization Agent)

| Rank | Consensus Component (`SpecOMD-v2`) | Originating Agents | Council Status | Core Bottleneck Solved (CSV Grounding) | Expected Standalone / Marginal Lift |
| :---: | :--- | :---: | :---: | :--- | :--- |
| **1** | **Centered-Huber Moment-Decoupled Loss (`L_OMD-v2`, Eq. 4–5)** | `D1-P1` + `D3-P2` + `D2` Centering Fix | **3/3 Unanimous** | Deletes $\kappa \approx 0.63$ Term-II crush (`exp2b C4`: `A20K 0.7300 -> 0.7818`) + eliminates `multi`/`single` inter-batch offset cliff (`step1`). | `+0.045–0.052` Pure on `A20K` (vs. `Only_PriorMSE`); `+0.010+` across OOD. |
| **2** | **Lipschitz-Floored Nash Coupling + `L_Tether` (`w_itc = 0`, Eq. 8–9)** | `D1-P3` + `D3` Nash Fix + `D2-P5 L_Tether` | **3/3 Unanimous** | Removes `26.2x` `L_Desc10` clamp (`AGHI +0.022`, `Q-Eval-Full +0.024`) & `-0.244` `L_ITC` bias (`exp4a`) while keeping `55%` noise shield & Step-15+ manifold tether. | Resolves `Full_4Loss` vs. `Only_PriorMSE` Pareto trade-off on all 6 sets. |
| **3** | **Causal EMA Layer-10 Innovation Gate (`\nu_b`, Eq. 3)** | `D1-P3` + `D3-P4` + `D2-P5` | **3/3 Unanimous** | Separates ID `EvalMI-Val` (`0.0260 < 0.038 -> \nu_b = 0`) from all OOD (`0.080–0.238 > 0.075 -> \nu_b = 1.0`, `exp4a` rows 2, 12, 27, 37, 47). | Eliminates `-0.0086` ID TTA drop (`0.8702 -> 0.8788` exact) & saves 100% ID compute. |
| **4** | **Relative-Dominance Hinge Rescue + Source-Affine Tri-Prior (`Eq. 1, 6–7`)** | `D3-P1/P3` + `D1-P4` Smooth Fix | **D1 + D3 Consensus** | Unlocks `0.7514`-SRCC `y_cos_128D` (`step1` row 19) without `2.7x` MSE crash (`exp4c` row 199); rescues `ZS_Overconfident_Blindspots` (`exp3c`) while shielding `RISK` & `>1.35σ` swaps (`exp2c`). | `+0.008–0.015` SRCC on `A20K`, `Q-Eval`, `AGHI-QA`; `+0.6%–1.1%` `HPDv2` PairAcc. |
| **5** | **Token-Floor Proximal-$\mathbf{Q}_0$ Optimizer (`SpecProx-Q v2`, Eq. 10–11)** | `D1-P2` + `D2/D3` Channel Fix | **3/3 Unanimous** | Replaces origin `wd -> 0` with $\mathbf{Q}_0$ proximal anchor + `0.10` token RMS floor (`\le 3.16x` tail amplification), preserving `AGHI-QA` modes `16..48` (`exp1c` row 78) and killing 100-step collapse (`exp1a`). | Eliminates Step 20–100 turnover (`+0.004–0.008` stability gain on `Q-Eval`/`A20K`). |
| **6** | **Causal Hybrid Prompt + Residual-Style Packing (`W=256`, Eq. 2) & Source-Precision Readout (`Eq. 12–14`)** | `D1-P4/P5a` + `D3-P4/P5` + `D2` Hybrid Window | **3/3 Unanimous** | Strips prompt topic (`Eq. 2`) to break generator Simpson's paradox on `A20K` & `Q-Eval`'s `75.4%` singletons; closed-form $\tau_{\text{src}}^2 = 2.10$ EMA readout fixes $\kappa$ blend compression & `HPDv2` ties. | `+0.006–0.014` Blend SRCC across OOD while holding `HPDv2` PairAcc `>= 80.2%`. |
| **—** | *Optional Secondary Ablation Only*: One-Sided Blindspot `L2/L4` `[CLS]`-Sink Hinge (`Fixed D2-P3`) | `D2-P3` (with `D1` `L10`-deletion fix) | *Optional Ablation* | Tests whether explicit `L2/L4` `[CLS]` hinge ($\tau_{\text{cls}}=0.14$) adds marginal value beyond `SpecOMD-v2` (*never* include `L10` entropy floor). | Test in `Ablation A7` (`\pm 0.002` expected). |
| **—** | *Formally Rejected*: `SpecNTK-1Step` (`D1-P5b`), `SO(12)+Δ^31` (`D2-P1`), `4x8 Retrain` (`D2-P2`), `L10 H_min=1.50` (`D2-P3`), `Live kNN` (`D2-P4`) | — | **Rejected** | Proven harmful or out-of-scope (`exp1c` rows 38–47, `exp3a` rows 13/26/40, `exp3b` rows 7/19/31, `exp4c` row 55, `exp_dynamic_metanet` row 29). | Exclude from `SpecOMD-v2`. |

---

### 3.3 Consensus Theorem & Clean 7-Row Ablation Blueprint for the LaTeX Paper

#### Theorem (Minimax Moment-Decoupled & Nash-Tethered Query Adaptation — Formal Statement for LaTeX Agent)
*Let $\hat{\mathbf{y}}_b(\mathbf{Q}) \in \mathbb{R}^B$ be the episodic Q-Former student and $\mathbf{y}_{b,\text{ps}}^{\star} \in \mathbb{R}^B$ the static Step-0 calibrated prior with spread compression $\kappa_b = \sigma_{b,\text{ps}}^{\star}/\sigma_{b,0} < 1$, global offset bias $\Delta\bar{\mu} = \bar{\mu}_{\text{ps}}^{\star} - \bar{\mu}_0 \ne 0$, and student-teacher error correlation $\rho_{\varepsilon\eta} < 1$. Then:*
1. **(Zero ID Risk)**: *Whenever source-to-target Layer-10 AE-50 divergence satisfies $\bar{\mathcal{D}}_{0,\text{ema}} \le \tau_{\text{ID}}$, `SpecOMD-v2` satisfies $\mathbf{Q}^{(S)} \equiv \mathbf{Q}_0$ and $\hat{\mathbf{y}}_{\text{final}} \equiv \hat{\mathbf{y}}(\mathbf{Q}_0)$ with zero backward evaluations.*
2. **(Elimination of Cross-Batch Scale & Offset Distortion)**: *For any stream mixing repeated-prompt episodes ($\gamma_b > 0$) and singleton episodes ($\gamma_b = 0$), $\mathcal{L}_{\text{OMD-v2}}$ preserves $\mathbb{E}_b[\tilde{\mu}_b^{\text{tar}}] = \bar{\mu}_{0,\text{ema}}$ and $\sigma_b(\mathbf{Q}) = \sigma_{b,0} + \mathcal{O}(\eta_0)$, eliminating both Murphy Term-II variance collapse and inter-batch step discontinuities.*
3. **(Simultaneous Anti-Swamping & Noise Braking)**: *Under Nash coupling (Eq. 9) with $\rho_{\text{sem}} \in (0, 1)$, task descent satisfies $\langle -\mathbf{g}_{\text{coupled}}, -\hat{\mathbf{g}}_{\text{task}}\rangle \ge (1 - \rho_{\text{sem}})\|\mathbf{g}_{\text{task}}\|_F > 0$ for all gradient angles $\theta \in [0, \pi]$ (abolishing stiffness clamping), while antiparallel teacher-noise excursions ($\cos\theta < 0$) are attenuated by factor $(1 + \rho_{\text{sem}}\cos\theta) \in [1-\rho_{\text{sem}}, 1)$ and bounded asymptotically for all $S \ge 1$ inside the $\mathbf{Q}_0$-ball $\|\mathbf{Q}^{(S)} - \mathbf{Q}_0\|_F \le \frac{\sqrt{P/\tau_{\text{floor}}}}{\lambda_{Q_0}}$.*

#### Clean Cumulative Ablation Table Blueprint (6 Benchmarks: `EvalMI-Val`, `A3K`, `A20K-GenSorted`, `HPDv2-Full`, `AGHI-QA`, `Q-Eval-Full`)
- **Row 0**: `Zero-Shot Student (Q_0)` (`0.8788` | `0.8293` | `0.7609` | `77.41% / 0.6808` | `0.5253` | `0.3546`)
- **Row 1**: `Current Baseline Full_4Loss + β=0.25` (`0.8640 [Pure 0.8702]` | `0.8419` | `0.7785` | `77.04% [Pure 77.51%]` | `0.5850 [Pure 0.5633]` | `0.3847 [Pure 0.3739]`)
- **Row 2 (`+Module 2 & 3a`)**: `Centered Huber-OMD + Causal D_0 Gate` *(isolates Term-I/II surgery + exact `0.8788` ID lock)*
- **Row 3 (`+Module 4a`)**: `+ L_Tether (w_itc=0) + Nash Gradient Coupling (ρ=0.55)` *(resolves `Full_4Loss` vs. `Only_PriorMSE` gap on `AGHI-QA` & `Q-Eval-Full` while protecting `A20K`)*
- **Row 4 (`+Module 0 & 3b`)**: `+ Source-Affine Tri-Prior (0.25 y_cos) + Relative-Dominance Hinge (L_DMA-v2)` *(unlocks `y_cos_128D` & blindspot rescues while shielding `HPDv2` `RISK` pairs)*
- **Row 5 (`+Module 4b`)**: `+ Token-Floor Proximal-Q0 Optimizer (SpecProx-Q v2)` *(verifies 20-step & 100-step stability)*
- **Row 6 (`Full SpecOMD-v2`)**: `+ Causal Window Prompt-Residualized Packing (W=256) + Source-Precision Readout (β*)` *(full Pareto-dominant system across Pure & Final Readout metrics; also report $W=64$ strict stream vs. $W=256$ buffered vs. $W=N$ pool).*
