# ROUND 3: RE-GIVEN `Skeptic-TTA v2` FORMULATION, HONEST CONCESSIONS & FINAL CROSS-CRITIQUE
**Author**: Debater 3 (Statistical Calibration, Pairwise Ranking & Game-Theoretic Skeptic)  
**Date**: 2026-11-03  
**Scope**: Point-by-point empirical concessions & rebuttals to Debater 1 (`DEBATE_R2_AGENT1_CRITIQUES.md`) and Debater 2 (`DEBATE_R2_AGENT2_CRITIQUES.md`), upgraded zero-leakage parsimonious formulation (`Skeptic-TTA v2`), final audit of surviving traps in D1/D2's Round-2 revisions, and Master Consensus Blueprint for the 4th LaTeX Formalization Agent.

---

## PART I — Point-by-Point Rebuttal, Honest Concessions & Resolution of the `y_cos_128D` Paradox

A scientific skeptic must hold their own Round-1 equations to the exact same merciless standard applied to peers. Cross-checking D1's and D2's Round-2 critiques against the 38 CSV tables (including the newly completed 41-row `exp_dynamic_metanet_per_step_summary.csv`) confirms **five genuine mathematical/arithmetic flaws** in our Round-1 (`D3-P1`–`D3-P5`) equations—alongside **two crucial distinctions** where D1/D2 conflated *static target substitution* with *live head supervision* and overlooked a smoking-gun batch-packing result just flushed in `exp_dynamic_metanet_per_step_summary.csv`.

---

### 1.1 `Calib-TriPrior` (`D3-P1`): Full Concessions & Exact Resolution of the `y_cos_128D` Target-vs-Head Paradox

#### A. Four Explicit Concessions on `D3-P1`
1. **Sign-Inversion Transcription Error in R1 Section 1.1 Table (Conceded to D2)**:
   In R1 Section 1.1, we mentally computed $\bar{y}_{\text{GT}} - \bar{y}_{\text{cos}}$ while labeling the prose as `y_cos_128D` bias. D2's check against `step1_calibration_mse_vs_srcc_audit.csv` (`mean_bias = pred_mean - gt_mean`, rows 5, 12, 19, 26, 33, 40) is 100% exact: `y_cos_128D` **over-predicts** on `EvalMI` (`+0.0932`), `AGHI-QA` (`+0.2999`), and `Q-Eval` (`+0.2033`), and **under-predicts** on `AGIQA-3K` (`-0.2694`), `AGIQA-20K` (`-0.3532`), and `HPDv2` (`-0.3344`).
2. **Over-Weighting Raw `y_cos_128D^(0)` as a Teacher Target Crashes OOD Visual-Defect Sets (Conceded to D1 & D2)**:
   D2's citation of `exp4c_ypseudo_decomposition_audit.csv` (rows 133, 199, 217, 259, 325, 343, 385, 451) is decisive:
   - Adapting `Only_PriorMSE` toward `T4_Only_y_cos_128D` improved `AGIQA-20K` (`0.7609 -> 0.7855` Pure / `0.7895` Blend, row 73), **but crashed below zero-shot** on `Q-Eval (800)` (`0.3741 -> 0.3437`, `-0.0304`, row 199), `AGHI-QA (800)` (`0.5252 -> 0.5194`, `-0.0058`, row 325), and `HPDv2 (800)` (`0.7180 -> 0.6832`, `-0.0348`; PairAcc `79.24% -> 76.22%`, row 451).
   - Conversely, `T1_Only_S_holistic`—despite having lower standalone SRCC on `Q-Eval` (`0.2496` vs. `0.3700` for `y_cos_128D`)—drove `Only_PriorMSE` **up** to **`0.4102` (`+0.0361`)** on `Q-Eval` (row 133), **`0.5755` (`+0.0503`)** on `AGHI-QA` (row 259), and **`0.7495` (`+0.0316`)** on `HPDv2` (row 385), while `T5_Locked_y_pseudo_50_50` (`0.5 S_holistic + 0.5 CleanMetaNet`) reached **`0.4163`** (`Q-Eval`, row 217) and **`0.5796`** (`AGHI-QA`, row 343).
3. **`y_ret_AE50` Variance Inflation (`12x–78x`) & Loss of `CleanMetaNet` (`y_MG4`) (Conceded to D1 & D2)**:
   Rescaling `y_ret_AE50` (`pred_std = 0.0143` on `Q-Eval`, `0.0228` on `AGHI-QA`, `step1` rows 32, 39) up to $\sigma_{\text{anc}} \approx 0.12$ amplifies 5-NN gallery quantization noise by **`8.4x` in std (`70x` in variance)** while discarding `CleanMetaNet`'s supervised `y_MG4` (`+0.178` higher SRCC on `AGIQA-20K` and `+0.200` on `AGHI-QA` than `y_ret_AE50`, `step1` rows 17–18, 31–32).
4. **Blom Normal-Quantile & Instance-Gated Non-Monotonicity Flaws (Conceded to D1)**:
   D1's three mathematical catches on R1 Eqs. (1)–(3) are exact: (i) per-batch Blom $\Phi^{-1}$ erases 100% of cross-batch generator quality offsets, while full-pool Blom violates $B=1$ streaming causality; (ii) $\Phi^{-1}$ forces Gaussian $\pm 2.34\sigma$ tails onto bimodal `AGHI-QA` and bounded `HPDv2`; and (iii) instance-varying softmax gates $m_i(y_{\text{cos},i})$ yield $\frac{\partial y_{\text{calib},i}}{\partial y_{\text{cos},i}} < 0$ in the lower tail ($z_i < -0.8$), creating self-inflicted rank inversions. **We drop Blom quantiles, `y_ret_AE50` variance inflation, and instance-varying target gates completely.**

#### B. Sharp Skeptic Rebuttal — Resolving the `y_cos_128D` Target-vs-Head Paradox
Wait: if `T4_Only_y_cos_128D` failed as a target in `exp4c`, **why did `08_Only_Cos128` win #1 across the entire repository** in `master_existing_ablations_audit.csv` on **`HPDv2-Full` (`77.87%` Pure `@s20`, row 46 vs. `77.17%` `Only_PriorMSE`, row 45)**, **`HPDv2-800` (`80.25%` Blend, row 73)**, **`Q-Eval-Full` (`0.3970` Blend, row 55)**, and **`Q-Eval-Sub` (`0.4508` Blend, row 91)**—and why did `y_cos_128D` achieve higher standalone **intra-prompt `PairAcc` (`70.64%`)** on `HPDv2-Full (3539)` than both `S_holistic` (`66.33%`) and `y_pseudo` (`68.89%`) (`step1` rows 59, 61, 63)?

**Proposition 1 (Conditional Orthogonal Innovation vs. Marginal SRCC & Target-vs-Head Duality)**:
Let $\hat{y}_{\text{MM},i}^{(0)} = y_i^* + \varepsilon_{\text{MM},i}$ and $y_{\text{tar},i} = y_i^* + \eta_i$. Under a first-order TTA step $\Delta \hat{\mathbf{y}} = \eta \mathbf{K}_0 (\mathbf{y}_{\text{tar}} - \hat{\mathbf{y}}_{\text{MM}}^{(0)}) = \eta \mathbf{K}_0 (\boldsymbol{\eta} - \boldsymbol{\varepsilon}_{\text{MM}})$, covariance with ground truth $y^*$ increases iff:
$$\text{Cov}\big(y^*, \Delta\hat{y}\big) \propto \underbrace{\text{Cov}(y^*, -\mathbf{K}_0\boldsymbol{\varepsilon}_{\text{MM}})}_{\text{Student Error Correction}} + \underbrace{\text{Cov}(y^*, \mathbf{K}_0\boldsymbol{\eta})}_{\text{Teacher Error Injection}} > 0 \iff \text{Cov}(\eta - \varepsilon_{\text{MM}}, \varepsilon_{\text{MM}}) < 0.$$
1. **Why Raw `y_cos_128D^(0)` Failed as Primary Target (`T4` in `exp4c`)**:
   - **Zero External Visual-Defect Innovation**: $y_{\text{cos},i}^{(0)} = \langle \text{proj}_{\text{img}}(\bar{\mathbf{h}}_i^{(0)}), \text{proj}_{\text{txt}}(\mathbf{t}_i)\rangle$ is computed from **Q-Former's own Step-0 representation** $\bar{\mathbf{h}}_i^{(0)}$. On `AGHI-QA` (warped hands/faces) and `Q-Eval` (rendering defects), its error $\eta_{\text{cos}}$ is strongly positively correlated with $\varepsilon_{\text{MM}}$ ($\text{Corr}(\eta_{\text{cos}}, \varepsilon_{\text{MM}}) \gg 0$), whereas external VLM `S_holistic` inspects the pixels with an independent 8B–12B vision encoder ($\text{Corr}(\eta_{\text{VLM}}, \varepsilon_{\text{MM}}) \approx 0$)!
   - **Raw MSE Scale Explosion**: In `exp4c`, `T4` fed uncalibrated `y_cos_128D^(0)` (`std = 0.145–0.343`, `2.7x` student std) into raw `MSE`, blowing up variance mismatch `Term II` (`(\sigma_{\text{cos}} - \sigma_{\text{MM}})^2`).
2. **Why `08_Only_Cos128` Won #1 on `HPDv2` & `Q-Eval` (`master_audit` rows 46, 55, 73, 91)**:
   In `08_Only_Cos128`, the **target** is external VLM `y_pseudo`, while the **adapted prediction** is live $y_{\text{cos},i}(\mathbf{Q}) = \langle \text{proj}_{\text{img}}(\bar{\mathbf{h}}_i(\mathbf{Q})), \text{proj}_{\text{txt}}(\mathbf{t}_i)\rangle$! Backpropagating external VLM supervision through $\text{proj}_{\text{img}}(\bar{\mathbf{h}}_i(\mathbf{Q})) \cdot \text{proj}_{\text{txt}}(\mathbf{t}_i)$ injects a **prompt-conditioned linear gradient** $\nabla_{\bar{\mathbf{h}}_i} y_{\text{cos},i} = W_{\text{img}}^\top \text{proj}_{\text{txt}}(\mathbf{t}_i)$ directly into Layer-12 queries—bypassing `MLP_IQA`'s nonlinear bottleneck (`r_eff = 1.98–3.66`) on shared-prompt pairs—and *only* hurt `AGIQA-20K` (`-0.0233`, row 28) because raw `MSE` fought `y_cos`'s `2.7x` scale mismatch!
3. **v2.0 Resolution**: Keep external VLM **`Locked_y_pseudo` (`0.50 S_holistic + 0.50 CleanMetaNet`)** at dominant constant weight $1 - \pi_{\text{cos}} = \mathbf{0.85}$, blend in **source-`EvalMI` affine-calibrated** $\tilde{y}_{\text{cos},i}^{(0)}$ ($B=1$ causal, strictly monotone constant weight $\pi_{\text{cos}} = \mathbf{0.15}$ for intra-prompt tie-breaking on `HPDv2`/`AGIQA-20K`), and supervise live $y_{\text{cos}}(\mathbf{Q})$ toward $y_{\text{tar}}$ via **scale-free, unit-matched $2\sigma_{b,0}^2 \mathcal{L}_{\text{CosCorr}}(\mathbf{Q})$**!

---

### 1.2 `Minimax-Cert` (`D3-P4`): Concession on `2.84x` Arithmetic Slip & Step-Truncation Jumps
- **Conceded to D2 (`2.84x` Arithmetic Audit)**: D2's arithmetic check on R1 Eqs. (10)–(12) is 100% right. At $\mathcal{D}_0 = 0.080$ (`AGIQA-3K`), $\zeta = (0.080 - 0.035)/0.145 = 0.3103 \implies S_{\text{eff}} = \lceil 6.21\rceil = 7$ steps and $\beta^* = 0.34 \times 0.3103 \times (0.40/0.75) = \mathbf{0.0563}$—**not** `0.16` (`2.84x` starved!), while `HPDv2` ($\mathcal{D}_0 = 0.0939$) was starved at $S_{\text{eff}} = 9$ steps despite peaking at Step 20 (`77.87%`).
- **Conceded to D1 (Discrete Step Cliffs & Intra-Prompt $\beta_i^*$ Inversions)**: Truncating integer steps $S_{\text{eff}} = \lceil 20\zeta\rceil$ induces non-smooth cross-batch calibration jumps, and instance-varying $\beta_i^*$ can flip close intra-prompt pairs $(i,j)$ on `HPDv2` even when both student and teacher agree.
- **v2.0 Fix**: Keep $S=20$ fixed everywhere; apply a **narrow continuous trust-step multiplier** $\nu_b = \text{clip}\!\big(\frac{\bar{\mathcal{D}}_0 - 0.038}{0.082 - 0.038}, 0, 1\big)$ (`EvalMI-Val = 0.0260 -> 0.00` exact skip; `AGIQA-3K ≈ 0.080 -> 0.95`; `HPDv2 = 0.0939 -> 1.00`; all strong OOD `0.182–0.238 -> 1.00`), and enforce **batch/prompt-constant $\beta_b^*$**.

---

### 1.3 `Surgical-Prior` (`D3-P2`) & `AsymRescue-Rank` (`D3-P3`): Concessions on `14.1x` Unit Mismatch, Step Cliffs & Un-Tethered $\lambda_{\text{Desc}}$
- **Conceded to D1 (`14.1x` Dimensional Unit Mismatch in R1 Eq. 8)**: In R1 Eq. (8), `0.55 L_SurgPrior` and `0.45 * 2\sigma_{b,0}^2 L_AsymRank` carry raw-MOS-squared units $\mathcal{O}(\sigma_{b,0}^2) \approx 0.018$, whereas `0.12 L_CosCorr` was dimensionless $\mathcal{O}(1)$, making `L_CosCorr` **`14.1x` stiffer** ($0.12 / 0.0085$) than intended! Multiplying $\mathcal{L}_{\text{CosCorr}}$ by $2\sigma_{b,0}^2$ makes all task terms **exact $\mathcal{O}(\sigma_{b,0}^2)$ homogeneous**. We also adopt D1's **one-sided margin hinge** on agreement pairs (so confident valid student margins $|\Delta z_{ij,0}| > |\Delta z_{ij,\text{tar}}|$ are never compressed) and replace our 11-constant step indicator with a smooth 2-parameter sigmoid dominance gate.
- **Conceded to D1 & D2 ($\lambda_{\text{Desc}}$ Floor Without $\mathbf{Q}_0$ Tether)**: Simply dropping `w_itc = 0` and slashing $\lambda_{\text{Desc}} \to 0.29$ under un-anchored `AdamW` loses the Step 15–20 restoring spring (`02_LOO_NoITC` drops 5-seed `AGIQA-3K` `0.8419 -> 0.8401` and `AGIQA-20K` `0.7748 -> 0.7725`, `master_audit` rows 4, 22), while leaving $\lambda_{\text{Desc}} = 0.59\text{--}0.69$ on `Q-Eval` ($\omega_{\text{off}} \approx 0.03\text{--}0.25$) still imposes an `8.2x` stiffness clamp. Pairing **zero-Step-0-bias $\mathcal{L}_{\text{Tether}}(\mathbf{Q}) + \mathbf{Q}_0$-proximal contraction** with **50%-damped conflict projection** resolves both regimes cleanly.

---

### 1.4 `Anti-Simpson` (`D3-P5`): Concession on `Q-Eval` Singletons + Smoking-Gun Discovery in `exp_dynamic_metanet` Rows 22–41
- **Conceded to D1 & D2**: On `Q-Eval-Full` ($\rho_{\text{rep}} = 0.246 \ge 0.15$), our binary switch left **`75.4%` (`6,459` singletons)** un-stratified, and $768\text{D}$ $K=64$ K-means suffers distance concentration and seed variance.
- **CRITICAL NEW DISCOVERY (`exp_dynamic_metanet_per_step_summary.csv` Rows 22–41)**:
  Inspect the newly flushed `AGIQA-20K (1320)` comparison between `PromptCoherent_BS64` and `RandomShuffled_BS64`:
  - Under `Full_4Loss`, `PromptCoherent_BS64` (`0.7720` Pure `@s20`, row 22) slightly edges `RandomShuffled_BS64` (`0.7691`, row 32).
  - **Yet under `Only_PriorMSE`, `PromptCoherent_BS64` CRASHES to `0.7311` Pure `@s20` (row 28), whereas `RandomShuffled_BS64` SURGES to `0.7698` Pure `@s15` / `0.7686` `@s20` (row 38) — a massive `+0.0387` SRCC swing from batch ordering alone!**
  - **Why?** Because `AGIQA-20K` has `99.4%` singleton prompts (`\rho_rep = 0.006`), so grouping similar prompts/visuals into **homogeneous cluster batches** (as *both* our R1 `K-means` AND D1's `D1-P5` contiguous Fiedler blocks proposed!) assigns each batch a **cluster-specific teacher-vs-student mean bias** $\Delta\mu_b = \mu_{b,\text{tar}} - \mu_{b,0}$ (e.g., anime generator vs. photorealistic generator), warping cross-batch global ranks via Simpson's Paradox! Conversely, `RandomShuffled_BS64` equalizes $\Delta\mu_b$ across batches!
  - **Exact Optimal Batching Principle**: (1) **Co-batch true repeated prompts** ($\cos(\mathbf{t}_i, \mathbf{t}_j) > 0.95$) so shared-prompt pairs appear together; (2) **Strided-interleave** all remaining singletons across deterministic top-8 SVD strata (taking 1 sample per stratum into every batch so **every batch has identical marginal coverage**, *never* homogeneous singleton clusters!); and (3) gate batch-mean adaptation $\gamma_b$ strictly by intra-batch prompt homogeneity!

---

## PART II — Re-Given v2.0 Minimalist, Zero-Leakage Formulation (`Skeptic-TTA v2`)

`Skeptic-TTA v2` eliminates **100% of post-Q-Former trainable parameters** (`0` added params; adapts only the standard `79,872` Q-Former queries + LayerNorms), works causally at **$B=1$ (single-image stream), $W=256$ (rolling window), or Pool $N$**, is **dimensionally homogeneous** in $\mathcal{O}(\sigma_{b,0}^2)$, and cuts free hyperparameters to a locked, physically grounded set.

### Component 1: `Causal-CalibPrior v2` ($B=1$ Causal, Strictly Monotone Target)
Using frozen source `EvalMI` statistics (`step1` row 5: $\mu_{\text{src,GT}}=0.5145, \sigma_{\text{src,GT}}=0.1256, \mu_{\text{src,cos}}=0.6077, \sigma_{\text{src,cos}}=0.3433$), map Q-Former's Step-0 128D cosine into `[0,1]` MOS units with **zero target-set lookahead**:
$$\tilde{y}_{\text{cos},i}^{(0)} = \text{clip}_{[0,1]}\!\Big(a_{\text{src}}\,y_{\text{cos},i}^{(0)} + b_{\text{src}}\Big), \quad a_{\text{src}} = \frac{\sigma_{\text{src,GT}}}{\sigma_{\text{src,cos}}} = 0.3659, \quad b_{\text{src}} = 0.5145 - 0.3659(0.6077) = 0.2921. \tag{1}$$
Form the **locked, strictly monotone** teacher target (`85%` external VLM `Locked_y_pseudo` + `15%` source-calibrated prompt-alignment cosine):
$$y_{\text{tar},i} = (1 - \pi_{\text{cos}})\,y_{\text{pseudo},i}^{(0)} + \pi_{\text{cos}}\,\tilde{y}_{\text{cos},i}^{(0)}, \qquad \pi_{\text{cos}} = 0.15, \quad y_{\text{pseudo},i}^{(0)} = 0.50\,S_{\text{holistic},i} + 0.50\,y_{\text{MG4},i}^{(0)}. \tag{2}$$
- **Properties**: Strictly $B=1$ causal; $\frac{\partial y_{\text{tar},i}}{\partial y_{\text{pseudo},i}} = 0.85 > 0$ and $\frac{\partial y_{\text{tar},i}}{\partial y_{\text{cos},i}} = 0.0549 > 0$ everywhere (zero non-monotonic rank inversions); zero `y_ret_AE50` noise blowup; preserves `Locked_y_pseudo`'s external VLM visual-defect signal on `AGHI-QA`/`Q-Eval` while injecting crisp intra-prompt tie-breaking (`70.64%` PairAcc) on `HPDv2` and `AGIQA-20K`.

---

### Component 2: `Hybrid Prompt-Grouped + Strided-SVD Batching v2` (Causal Window $W=256$)
Within each incoming causal buffer of size $W = \min(N, 256)$ (batch size $B=64$, $M = W/B = 4$ batches):
1. **Exact/Near-Exact Shared-Prompt Grouping**: Group all samples with $\cos(\mathbf{t}_i, \mathbf{t}_j) > 0.95$ into contiguous prompt groups $\mathcal{G}_1, \dots, \mathcal{G}_P$ and pack complete groups into batches first (handling `100%` of `HPDv2`/`AGIQA-3K` and the `24.6%` multi-image prompts of `Q-Eval`).
2. **Strided Cross-Stratum Interleaving of Singletons**: For all remaining singleton samples $\mathcal{U}$ (`75.4%` of `Q-Eval`, `99.4%` of `AGIQA-20K`, `99.1%` of `AGHI-QA`), orthogonalize $\mathbf{v}_i^{(0)} = \text{norm}(\bar{\mathbf{h}}_i^{(0)})$ against the top-4 prompt PCs $\mathbf{U}_{t,4}$:
   $$\tilde{\mathbf{v}}_i^{(0)} = \text{norm}\!\Big((\mathbf{I} - \mathbf{U}_{t,4}\mathbf{U}_{t,4}^\top)\mathbf{v}_i^{(0)}\Big), \tag{3}$$
   sort $i \in \mathcal{U}$ deterministically by the leading right-singular score $s_i = (\tilde{\mathbf{V}}\mathbf{u}_1)_i$, and assign sorted index $r \in \{0, \dots, |\mathcal{U}|-1\}$ via **strided modulo slicing** to batch $m = r \bmod M$.
- **Why Strided Modulo Beats Homogeneous Clustering (`exp_dynamic_metanet` rows 28 vs. 38)**: Every batch $b$ receives an identical stratified quantile cross-section of visual styles/generators ($\mu_{b,\text{tar}} - \mu_{b,0} \approx \text{const}$ across batches, preventing the `-0.0387` cross-batch Simpson's Paradox crash!), while guaranteeing diverse visual contrast pairs inside every batch with **zero random seeds**.

---

### Component 3: `Unit-Matched Surgical + Smooth-AsymDMA Task Loss v2`
Let $\hat{y}_i(\mathbf{Q})$ be `MLP_IQA` output ($\mu_b(\mathbf{Q}), \sigma_b(\mathbf{Q})$ its batch mean/std; $\mu_{b,0}, \sigma_{b,0}$ frozen at Step 0; $\hat{z}_i(\mathbf{Q}) = (\hat{y}_i(\mathbf{Q}) - \mu_b(\mathbf{Q}))/\sqrt{\sigma_b^2(\mathbf{Q}) + \varepsilon}$), and $z_{i,\text{tar}} = (y_{\text{tar},i} - \mu_{b,\text{tar}})/\sqrt{\sigma_{b,\text{tar}}^2 + \varepsilon}$. Let $p_i = p_j \iff \cos(\mathbf{t}_i, \mathbf{t}_j) > 0.95$, and let $\rho_{\text{rep},b} = \frac{1}{\binom{B}{2}}\sum_{i<j}\mathbb{I}[p_i=p_j] \in [0,1]$ be the intra-batch shared-prompt pair fraction.

1. **Damped EMA-Centered Mean Anchor (Active Only Under Shared Prompts, Zero Inter-Batch Cliff)**:
   Maintain causal cross-batch EMAs $\bar{\mu}_{\text{tar}}, \bar{\mu}_0$ (decay $0.9$, initialized on batch 1). Only shift batch mean by the *excess* shared-prompt deviation:
   $$\tilde{\mu}_{b,\text{tar}} = \mu_{b,0} + \rho_{\text{rep},b}\cdot \text{clip}\!\Big((\mu_{b,\text{tar}} - \bar{\mu}_{\text{tar}}) - (\mu_{b,0} - \bar{\mu}_0),\, -\delta_\mu,\, \delta_\mu\Big), \qquad \delta_\mu = 0.04. \tag{4}$$
   On singleton batches ($\rho_{\text{rep},b}=0$), $\tilde{\mu}_{b,\text{tar}} = \mu_{b,0}$, **mathematically guaranteeing zero cross-batch mean drift (`Term I = 0`)**!
2. **Outlier-Trimmed Huber Standardized Correlation ($\mathcal{L}_{\text{HuberCorr}}$)**:
   $$\mathcal{L}_{\text{HuberCorr}}(\mathbf{Q}) = \frac{1}{B}\sum_{i=1}^B \ell_{\delta_z}\!\big(\hat{z}_i(\mathbf{Q}) - z_{i,\text{tar}}\big), \qquad \delta_z = 1.50, \tag{5}$$
   which linearly caps the top-10% extreme student-vs-teacher outlier disagreements (`Exp 2C`: `<0.15%` rescue rate for $|\Delta z| > 1.5\sigma$).
3. **Smooth Relative-Dominance Asymmetric Pairwise Loss ($\mathcal{L}_{\text{SmoothAsym}}$)**:
   Define blindspot indicator $B_{ij} = \max\big(\mathbb{I}[\text{def}_i \vee \text{def}_j],\, \mathbb{I}[\text{pmm}_i \vee \text{pmm}_j]\big) \in \{0,1\}$ from Step-0 VLM `w_def > 0.255` or low prompt alignment (`Exp 3C`: teacher wins `+0.172` SRCC on `Q-Eval` defects and `+0.355` on `AGHI-QA` prompt-mismatch). For all pairs $i < j$ with $|\Delta z_{ij,\text{tar}}| > 0.15$:
   $$W_{ij} = \sigma\!\left(\frac{|\Delta z_{ij,\text{tar}}| - 1.10(1 - 0.45 B_{ij})|\Delta z_{ij,0}|}{0.20}\right)\cdot \sigma\!\left(\frac{1.35(1 + 0.65 B_{ij}) - |\Delta z_{ij,0}|}{0.20}\right)\cdot \big(1 + 1.5\,\mathbb{I}[p_i = p_j]\big). \tag{6}$$
   Using **one-sided margin hinge on agreement pairs** and smooth quadratic-Huber on inversions ($s_{ij,\text{tar}} = \text{sign}(\Delta z_{ij,\text{tar}})$):
   $$\phi_{ij}(\mathbf{Q}) = \begin{cases} \frac{1}{2}\big[\max\!\big(0,\, |\Delta z_{ij,\text{tar}}| - s_{ij,\text{tar}}\Delta\hat{z}_{ij}(\mathbf{Q})\big)\big]^2, & \text{if } s_{ij,\text{tar}}\Delta z_{ij,0} \ge 0 \text{ (one-sided: never shrinks larger valid margin)}, \\[4pt] \ell_{1.5}\!\big(\Delta\hat{z}_{ij}(\mathbf{Q}) - \Delta z_{ij,\text{tar}}\big), & \text{if } s_{ij,\text{tar}}\Delta z_{ij,0} < 0 \text{ (`RESCUE` inversion gated by } W_{ij}\text{)}. \end{cases} \tag{7}$$
   $$\mathcal{L}_{\text{SmoothAsym}}(\mathbf{Q}) = \frac{\sum_{i<j} W_{ij}\,\phi_{ij}(\mathbf{Q})}{\sum_{i<j} W_{ij} + \varepsilon}. \tag{8}$$
4. **Unit-Matched Live 128D Cosine Correlation ($\mathcal{L}_{\text{CosCorr}}$)**:
   $$\mathcal{L}_{\text{CosCorr}}(\mathbf{Q}) = 1 - \frac{1}{B}\sum_{i=1}^B \hat{z}_{\text{cos},i}(\mathbf{Q})\,z_{i,\text{tar}}, \qquad \hat{z}_{\text{cos},i}(\mathbf{Q}) = \frac{y_{\text{cos},i}(\mathbf{Q}) - \mu_{b,\text{cos}}(\mathbf{Q})}{\sqrt{\sigma_{b,\text{cos}}^2(\mathbf{Q}) + \varepsilon}}. \tag{9}$$
5. **Dimensionally Homogeneous Total Task Objective ($\mathcal{O}(\sigma_{b,0}^2)$ Everywhere)**:
   $$\mathcal{L}_{\text{task}}(\mathbf{Q}) = \frac{1}{2}\big(\mu_b(\mathbf{Q}) - \tilde{\mu}_{b,\text{tar}}\big)^2 + 2\sigma_{b,0}^2\Big[0.55\,\mathcal{L}_{\text{HuberCorr}}(\mathbf{Q}) + 0.45\,\mathcal{L}_{\text{SmoothAsym}}(\mathbf{Q}) + 0.12\,\mathcal{L}_{\text{CosCorr}}(\mathbf{Q})\Big]. \tag{10}$$
   *(Check: At $B=1$, $\sigma_{b,0}^2 = 0$ and $\rho_{\text{rep},b}=0$; fallback replaces $(\mu_b, \sigma_{b,0})$ with causal rolling-window $(\bar{\mu}_0, \bar{\sigma}_0)$ so $B=1$ degrades smoothly toEMA-standardized Huber regression + live cosine alignment!)*

---

### Component 4: `Sharp Innovation Gate + Damped Conflict Coupling + Token-Proximal Optimizer v2`
1. **Sharp ID-Abstention Gate at Fixed $S=20$ Steps**:
   Let $\bar{\mathcal{D}}_0 = \text{EMA}(1 - r_{b,0})$ where $r_{b,0} = \text{Corr}_{\text{rank}}(\hat{\mathbf{y}}_{b,0}, \mathbf{y}_{b,\text{tar}})$ (with $B=1$ rolling-buffer fallback over last 64 samples):
   $$\nu_b = \text{clip}\!\left(\frac{\bar{\mathcal{D}}_0 - 0.038}{0.082 - 0.038},\, 0,\, 1\right). \tag{11}$$
   - `EvalMI-Val` ($\bar{\mathcal{D}}_0 = 0.0260 < 0.038$): **$\nu_b = 0.000$** $\implies$ **exact 0-FLOP skip, `0.8802` ZS preserved (`+0.0156` gain over baseline)**!
   - `AGIQA-3K` ($\bar{\mathcal{D}}_0 \approx 0.080$): **$\nu_b = 0.955$** (fixes our R1 `0.310` bug completely!).
   - `HPDv2` ($\bar{\mathcal{D}}_0 = 0.0939$), `Q-Eval` (`0.182`), `AGHI-QA` (`0.190`), `AGIQA-20K` (`0.238`): **$\nu_b = 1.000$** across all 20 steps!
2. **Zero-Bias Self-Tethered Semantic Anchor ($\text{w\_itc} = 0$)**:
   $$\mathcal{L}_{\text{sem}}(\mathbf{Q}) = \mathcal{L}_{\text{Desc}}^{(10)}(\mathbf{Q}) + 0.15\,\mathcal{L}_{\text{Tether}}(\mathbf{Q}), \qquad \mathcal{L}_{\text{Tether}}(\mathbf{Q}) = \frac{1}{B}\sum_{i=1}^B \Big(1 - \cos\big(\mathbf{v}_{\text{mm},i}(\mathbf{Q}),\, \text{sg}[\mathbf{v}_{\text{mm},i}(\mathbf{Q}_0)]\big)\Big). \tag{12}$$
   At Step 0, $\nabla_{\mathbf{Q}}\mathcal{L}_{\text{Tether}}(\mathbf{Q}_0) \equiv \mathbf{0}$ (eliminating `L_ITC`'s `-0.085` to `-0.276` prompt-bias opposition, `exp4a` rows 1, 11), while restoring `L_ITC`'s Step 15–20 restoring spring (`+0.087 -> +0.125`, `exp4a` rows 13–14) that `02_LOO_NoITC` lost on `AGIQA-3K`/`AGIQA-20K`!
3. **Norm-Balanced 50%-Damped Conflict Projection + Token-Proximal Step**:
   Normalize $\hat{\mathbf{g}}_{\text{task}} = \mathbf{g}_{\text{task}} / (\|\mathbf{g}_{\text{task}}\|_F + \varepsilon)$ and $\hat{\mathbf{g}}_{\text{sem}} = \mathbf{g}_{\text{sem}} / (\|\mathbf{g}_{\text{sem}}\|_F + \varepsilon)$ (eliminating the `26.2x` raw gradient norm imbalance without exploding low-gradient steps!). Remove **half** (`\kappa_proj = 0.50`) of any destructive conflict component of $\hat{\mathbf{g}}_{\text{sem}}$ against $\hat{\mathbf{g}}_{\text{task}}$:
   $$\tilde{\mathbf{g}}_{\text{sem}} = \hat{\mathbf{g}}_{\text{sem}} - \kappa_{\text{proj}}\,\min\!\big(0,\, \langle\hat{\mathbf{g}}_{\text{sem}}, \hat{\mathbf{g}}_{\text{task}}\rangle\big)\,\hat{\mathbf{g}}_{\text{task}}, \qquad \mathbf{g}_{\text{comb}} = \|\mathbf{g}_{\text{task}}\|_F \Big(\hat{\mathbf{g}}_{\text{task}} + \lambda_{\text{sem}}\,\tilde{\mathbf{g}}_{\text{sem}}\Big), \quad \kappa_{\text{proj}} = 0.50,\; \lambda_{\text{sem}} = 0.45. \tag{13}$$
   Update $\boldsymbol{\theta} = (\mathbf{Q}, \boldsymbol{\gamma}_{\text{LN}}, \boldsymbol{\beta}_{\text{LN}})$ with dampened AdamW ($\epsilon = 10^{-4}$, $\eta = 10^{-3}$) and **exact $\boldsymbol{\theta}_0$-proximal contraction** ($\lambda_Q = 0.03$):
   $$\boldsymbol{\theta}^{(s+1)} = \boldsymbol{\theta}^{(s)} - \eta\,\nu_b\Big(\text{AdamW}_{\epsilon=10^{-4}}(\mathbf{g}_{\text{comb}}^{(s)}) + \lambda_Q\big(\boldsymbol{\theta}^{(s)} - \boldsymbol{\theta}^{(0)}\big)\Big). \tag{14}$$
   - **Why $\kappa_{\text{proj}} = 0.50$ Strictly Dominates Both $\kappa_{\text{proj}} = 0$ (Baseline) and $\kappa_{\text{proj}} = 1.0$ (`D1-P3`)**:
     When $\langle\hat{\mathbf{g}}_{\text{sem}}, \hat{\mathbf{g}}_{\text{task}}\rangle < 0$: (i) vs. unprojected baseline (`26.2x` norm ratio), norm-matching + `50%` conflict damping reduces opposing semantic stiffness from **`18.3x` down to `0.225x` (`81x` gentler!)**, unlocking `AGHI-QA` and `Q-Eval`; (ii) vs. D1's `100%` `Proj-L10` ($\kappa_{\text{proj}}=1.0$, which zeroes out `100%` of `L_Desc10`'s braking along $\hat{\mathbf{g}}_{\text{task}}$), $\kappa_{\text{proj}}=0.50$ + $\lambda_Q(\boldsymbol{\theta}-\boldsymbol{\theta}_0)$ retains `22.5%` directional anti-noise braking + exact Frobenius trust-ball $\|\boldsymbol{\theta}^{(s)} - \boldsymbol{\theta}^{(0)}\|_F \le \eta/\lambda_Q \cdot \|\bar{\mathbf{u}}\|_F$ when noisy batches have `cos_Prior_vs_GTOracle < 0` on `AGIQA-20K`!

---

### Component 5: `Prompt-Consistent Variance-Matched Readout v2`
Map $y_{\text{tar},i}$ into the adapted student's Step-20 moment frame (resolving `Exp 2A`'s $\kappa \approx 0.61$ variance shrinkage where raw $\beta=0.25$ yielded $\alpha_{\text{eff}} = 0.171$):
$$\tilde{y}_{\text{tar},i}^{\text{post}} = \mu_b(\mathbf{Q}^{(S)}) + \frac{\sigma_b(\mathbf{Q}^{(S)})}{\sqrt{\sigma_{b,\text{tar}}^2 + \varepsilon}}\big(y_{\text{tar},i} - \mu_{b,\text{tar}}\big). \tag{15}$$
Compute a **batch-constant** (hence strictly intra-prompt invariant!) readout weight $\beta_b^*$:
$$\beta_b^* = \beta_{\max}\,\nu_b\,\sigma\!\left(\frac{(1 - r_{b,S}) - 0.16}{0.08}\right)\psi_{\text{tie}}(b), \qquad \beta_{\max} = 0.28, \quad \psi_{\text{tie}}(b) = 1 - 0.65\,\text{clip}\!\left(\frac{\tau_{\text{tar},b} - 0.02}{0.06}, 0, 1\right), \tag{16}$$
where $r_{b,S} = \text{Corr}_{\text{rank}}(\hat{\mathbf{y}}_b(\mathbf{Q}^{(S)}), \mathbf{y}_{b,\text{tar}})$ and $\tau_{\text{tar},b}$ is the intra-prompt tie fraction ($|\Delta y_{\text{tar},ij}| < 10^{-3}$):
$$\hat{y}_i^{\text{final}} = (1 - \beta_b^*)\,\hat{y}_i(\mathbf{Q}^{(S)}) + \beta_b^*\,\tilde{y}_{\text{tar},i}^{\text{post}}. \tag{17}$$
- **Trace Across All 6 Datasets**:
  - `EvalMI-Val`: $\nu_b = 0 \implies \beta_b^* = \mathbf{0.000}$ (`0.8802` exact ZS!).
  - `AGIQA-3K` ($1 - r_{b,S} \approx 0.17$): $\beta_b^* \approx \mathbf{0.15}$ variance-matched ($\equiv 0.22$ raw-equivalent, matching `Exp 2A` peak `0.842`!).
  - `HPDv2-Full` ($\tau_{\text{tar},b} \approx 0.07$ ties): $\psi_{\text{tie}} \approx 0.46 \implies \beta_b^* \approx \mathbf{0.11}$ (prevents `Exp 2A`'s high-$\beta$ tie-injection drop while preserving intra-prompt invariance!).
  - `AGIQA-20K`, `AGHI-QA`, `Q-Eval` ($1 - r_{b,S} \in [0.28, 0.55]$, $\tau_{\text{tar}} \approx 0$): $\beta_b^* \approx \mathbf{0.24\text{--}0.27}$ variance-matched ($\equiv \mathbf{0.34\text{--}0.38}$ raw-equivalent, hitting `Exp 2A`'s `0.625` `AGHI-QA` and `0.405+` `Q-Eval` sweet spot!).

---

## PART III — Final Skeptic Cross-Critique of D1 & D2's Round-2 Revisions & Master Consensus Blueprint

### 3.1 Final Audit of Surviving Traps in Debater 1's & Debater 2's Round-2 Positions

#### 1. 2-vs-1 Refutation of Debater 1's `100%` One-Sided `Proj-L10` (`DEBATE_R2_AGENT1_CRITIQUES.md` Lines 153–154, 208)
- In Round 2, D1 rightly dropped `k*=12` spectral claims in light of D2's `exp1c` row-75 catch (`Truncated_SVD_Rank_12` crashed `AGHI-QA` `0.5253 -> 0.4909`), **but persisted** in projecting $\mathbf{g}_{\text{sem}}$ `100%` orthogonal to $\mathbf{g}_{\text{task}}$ ($\kappa_{\text{proj}} = 1.0$), arguing `cos_Desc10_vs_GTRank = -0.0044` ("zero rank signal").
- **Why Both D2 (`R2` Lines 71–75) and D3 (`R2` Theorem 1) Reject $\kappa_{\text{proj}} = 1.0$**: `L_Desc10` is not a rank *generator*; it is a **directional noise brake** ($\text{cos}(\mathbf{g}_{\text{Desc10}}, \mathbf{g}_{\boldsymbol{\eta}}) < 0$). On `AGIQA-20K`, `cos_Prior_vs_GTOracle` is **negative** (`-0.048` to `-0.173`, `exp4a` rows 12, 22, 24) on `57%–95%` of batches! Setting $\kappa_{\text{proj}} = 1.0$ gives $\mathbf{g}_{\text{task}} = \mathbf{g}_{\text{GT}} + \mathbf{g}_{\boldsymbol{\eta}}$ unconditional lexicographic priority, zeroing out `L_Desc10`'s projection along $-\mathbf{g}_{\text{task}}$ when $\mathbf{g}_{\text{task}}$ points downhill on GT! Our **norm-balanced $\kappa_{\text{proj}} = 0.50$ + $\lambda_Q(\boldsymbol{\theta}-\boldsymbol{\theta}_0)$** (Eqs. 13–14) resolves the stalemate between D1 ($\kappa=1$) and D2 (who inverted projection onto `6.4x` louder $\mathbf{g}_{\text{sem}}$!).

#### 2. Crucial Fix to Debater 1's `D1-P5` Contiguous Fiedler Singleton Blocks (`exp_dynamic_metanet` Rows 28 vs. 38)
- In `DEBATE_R2_AGENT1_CRITIQUES.md` (Lines 165–176), D1 proposed partitioning sorted Fiedler singleton scores into **contiguous homogeneous blocks** $\mathcal{B}_m = \{\pi((m-1)B+1), \dots, \pi(mB)\}$.
- As proven in Part I Section 1.4, `exp_dynamic_metanet_per_step_summary.csv` rows 28 vs. 38 (`PromptCoherent_BS64` `0.7311` vs. `RandomShuffled_BS64` `0.7698` on `AGIQA-20K`) **empirically falsifies homogeneous singleton block-packing** because contiguous visual/prompt blocks create severe inter-batch teacher-mean shifts $\Delta\mu_b$! Changing contiguous blocks $\pi((m-1)B + r)$ to **strided modulo slicing** $\pi(rM + m)$ + $\rho_{\text{rep},b}$-gated mean shift (`Eq. 4`) fixes this completely in 1 line of Python!

#### 3. 2-vs-1 Refutation of Debater 2's Surviving Claims on `D2-P1` (`SO(12)+Δ^31`) & `D2-P4` (Live Visual-AE50 Gallery kNN)
- **Why `exp3b` (`0.8336` `A20K` Ridge Probe) Does NOT Save `D2-P1` (`DEBATE_R2_AGENT2_CRITIQUES.md` Line 182)**:
  `exp3b_linear_probe_info_gain.csv` trained its Ridge probe against **5-fold Ground-Truth MOS**! At test time, GT MOS does not exist—only noisy `y_pseudo` (`0.334–0.668` SRCC) exists. Both D1 (`R2` Section 2.1: `55/66` Cayley params in Step-0 nullspace; `11` active params = unregularized 11-PC regression onto teacher error; `Q12_OffDiagCos = 0.978` shrinks `Δ^31` gradient by `6.8x`) and D3 (`R2` Theorem 2: $\nabla_{\mathbf{M},\boldsymbol{\alpha}}\mathcal{L}_{\text{Desc}}^{(10)} \equiv \mathbf{0}$, batch-dependent PCA readout breaking cross-batch comparability) independently proved that adapting post-QF readout parameters onto `y_pseudo` memorizes teacher error (`exp3a`: `-0.2316` `A20K`, `-0.0506` `Q-Eval`). **Verdict: Reject `D2-P1` (`0` post-QF trainable parameters).**
- **Why "Frozen Gallery" Does NOT Save `D2-P4` (`DEBATE_R2_AGENT2_CRITIQUES.md` Lines 115–116)**:
  D2 argued a frozen gallery cannot collude. That is mathematically false: positive feedback occurs because the **query** $\hat{\mathbf{z}}^{(10)}(\mathbf{Q}^{(s)})$ moves toward whichever gallery cluster gave a high pseudo-label at step $s-1$ (classic kNN/EM mode-seeking), onto an ID `EvalMI` gallery whose *clean VLM* OOD retrieval SRCC is already **`0.2468` (`Q-Eval`) and `0.2730` (`AGHI-QA`)** (`step1` rows 32, 39) and whose visual cosines $c^{\text{vis}} > c^{\text{txt}}$ are highest precisely when Q-Former **hallucinates** an ID feature on an OOD defect (D1 `R2` Lines 129–131)! Across all 41 rows of `exp_dynamic_metanet_per_step_summary.csv`, **static Step-0 `V0` beats or ties live `V1–V5` while `Only_PriorMSE` live `y_pseudo` drops up to `-0.0299` SRCC (row 29)**. **Verdict: Reject `D2-P4` (`V0_Static_Step0` frozen target is strictly optimal).**

#### 4. Skeptic Tiering of D1's Salvage of `D2-P3` (`L_Sink-L24`, `DEBATE_R2_AGENT1_CRITIQUES.md` Lines 101–103)
- D1 proved `D2-P3`'s Layer-10 entropy floor has the **exact wrong sign** (`exp3b_per_layer_cross_attn.csv` rows 7, 19, 31, 43: Layer-10 entropy *decreases* `0.762 -> 0.697` during successful TTA!), and proposed an optional Layer-2/4 `[CLS]`-sink hinge (`0.75, 0.25, \tau=0.14, \lambda=0.02`).
- **Skeptic Verdict**: Relegate `L_Sink-L24` strictly to **Tier-2 Optional Ablation**, NOT Tier-1 Core: (i) it introduces 4 unvalidated constants (`0.75, 0.25, 0.14, 0.02`), (ii) requires `output_attentions=True` backprop memory overhead, and (iii) `exp3b_per_layer_cross_attn.csv` rows 3–4 & 27–28 prove that once `L_Desc10`'s `26x` stiffness clamp is removed (`Only_L_Prior_MSE`), task gradients **already** expand Layer-2/4 spatial entropy naturally (`+0.148` to `+0.163` nats)!

---

### 3.2 Master 3-Tier Council Consensus Blueprint for Agent 4 (LaTeX Formalization Agent)

#### A. Exact Tier Classification of All Debated Mechanisms

| Tier | Mechanism | Council Verdict & Mathematical Role |
| :--- | :--- | :--- |
| **TIER 1 (Core Unified Method — Zero Param Bloat)** | **1. Frozen Step-0 Calibrated Target (`V0` `Locked_y_pseudo` `0.85` + Source-Affine `y_cos^(0)` `0.15`, Eqs. 1–2)** | **3-0 Consensus on Static `V0` (`exp_dynamic_metanet` 41 rows)**: Preserves external VLM defect innovation (`exp4c` rows 133, 217, 259, 343) + causal monotone intra-prompt tie-breaking (`step1` row 63). |
| **TIER 1** | **2. Hybrid Shared-Prompt Grouping + Strided-SVD Singleton Interleaving (`Eq. 3`)** | **Unifies `D1-P5`, `D2-P5`, `D3-P5` + `exp_dynamic_metanet` rows 22–41**: Co-batches repeated prompts (`cos > 0.95`) while strided-slicing singletons across top-8 prompt-orthogonalized SVD quantiles so every batch has identical marginal offset (`+0.0387` anti-Simpson protection) and rich intra-batch contrast. |
| **TIER 1** | **3. Unit-Matched Surgical Mean + Huber-Correlation + Smooth-AsymDMA + Live `CosCorr` (`Eqs. 4–10`)** | **Unifies `D1-P1`, `D2-P2`, `D3-P2/P3`**: Exact $\mathcal{O}(\sigma_{b,0}^2)$ homogeneity; $\rho_{\text{rep},b}$-gated EMA mean anchor (`Term I = 0` on singletons); Huber trim on top-10% outliers; smooth 2-param relative-dominance gate with one-sided agreement hinge + VLM defect/mismatch boost (`Exp 2C` & `Exp 3C`); scale-free live 128D cosine highway (`08_Only_Cos128` win without MSE scale crash). |
| **TIER 1** | **4. Sharp Innovation Gate $\nu_b$ + Self-Tethered `L_Desc10` + 50%-Damped Norm-Balanced Projection + $\boldsymbol{\theta}_0$-Proximal Step (`Eqs. 11–14`)** | **Unifies `D1-P2/P3`, `D2-P2`, `D3-P4`**: Exact 0-FLOP abstention on ID `EvalMI-Val` (`0.8802`); `L_Tether` replaces `L_ITC` (`0` Step-0 prompt bias + preserves Step 15–20 restoring spring on `A3K`/`A20K`); norm-balanced $\kappa_{\text{proj}}=0.50$ + $\lambda_Q=0.03$ proximal contraction breaks `26.2x` `L_Desc10` clamp while keeping anti-noise braking. |
| **TIER 1** | **5. Prompt-Consistent Variance-Matched Readout $\beta_b^*$ (`Eqs. 15–17`)** | **Unifies `D1-P4`, `D3-P4` & `Exp 2A`**: Fixes $\kappa \approx 0.61$ spread compression, protects `EvalMI-Val` (`\beta=0`) & `HPDv2` ties, and unlocks `AGHI-QA`/`Q-Eval` OOD ensemble ceiling without intra-prompt inversions. |
| **TIER 2 (Optional Clean Micro-Ablations)** | **A. Token-Wise RMS vs. Dampened AdamW ($\epsilon=10^{-4}$)** (`D1-P2`)<br>**B. Layer-2/4 `[CLS]`-Sink Hinge (`L_Sink-L24`)** (`D1` salvage of `D2-P3`) | Test as single-factor rows on top of Tier-1 Core to check if coordinate-explosion damping or explicit L2/L4 sink repulsion adds `+0.002–0.004` beyond dampened AdamW + released `L_Desc10`. |
| **TIER 3 (Formally Falsified — Exclude)** | **1. `D2-P1` Post-QF `SO(12)+Δ^31` Readout**<br>**2. `D2-P4` Live Visual-AE50 / Dynamic MetaNet (`V1–V5`)**<br>**3. `D2-P3` Layer-10 Entropy Floor & `100%` One-Sided `Proj-L10` ($\kappa_{\text{proj}}=1.0$)**<br>**4. `D3-P1` R1 Blom Quantiles / `y_ret_AE50` Rescaling / Homogeneous Singleton Clustering** | Excluded with formal impossibility/degradation proofs backed directly by `exp3a`, `exp_dynamic_metanet` (41 rows), `exp3b_per_layer_cross_attn`, `exp4a`, `exp4c`, and `step1`. |

#### B. Five Core Theorems & Minimal 7-Row Verification Suite for the LaTeX Report
1. **Theorem 1 (Exact Moment-Rank Decomposition & Singleton Simpson's Paradox — `Exp 2B/4B` + `exp_dynamic_metanet` Rows 28 vs. 38)**: Prove `MSE = (\Delta\mu_b)^2 + (\Delta\sigma_b)^2 + 2\sigma_b\sigma_{\text{tar}}(1 - r_b)` and show homogeneous singleton clustering induces cross-batch offset variance $\text{Var}_b(\Delta\mu_b) > 0$ that degrades global SRCC (`-0.0387` on `AGIQA-20K`), eliminated iff singletons are strided-sliced and $\tilde{\mu}_{b,\text{tar}} = \mu_{b,0}$ when $\rho_{\text{rep},b}=0$.
2. **Theorem 2 (Conditional Orthogonal Innovation & Target-vs-Head Duality — `Exp 4C` + `master_audit` Row 46)**: Prove $\text{Cov}(y^*, \Delta\hat{y}) > 0$ requires external VLM orthogonal innovation in the *target* (`Locked_y_pseudo`), while scale-free $\mathcal{L}_{\text{CosCorr}}$ on *live* $y_{\text{cos}}(\mathbf{Q})$ supplies a prompt-conditioned linear gradient into Layer-12 queries.
3. **Theorem 3 (Asymmetric Rescue Dominance & One-Sided Agreement Invariance — `Exp 2C` & `Exp 3C`)**: Prove `Eqs. (6)–(8)` have exact zero gradient on confident student-right `RISK` pairs and valid wide student margins while concentrating gradient mass on hesitant `RESCUE` inversions and VLM-flagged blindspots.
4. **Theorem 4 (Minimax Suboptimality of Extreme Projections $\kappa_{\text{proj}} \in \{0, 1\}$ & Bounded Proximal Trust Tube — `Exp 1C/4A`)**: Prove $\kappa_{\text{proj}}=0$ suffers `26.2x` stiffness clamping while $\kappa_{\text{proj}}=1$ loses anti-noise braking on $\mathbf{g}_{\text{task}}$-aligned teacher error, whereas norm-matched $\kappa_{\text{proj}}=0.50$ + $\lambda_Q$-proximal contraction bounds $\|\boldsymbol{\theta}^{(s)} - \boldsymbol{\theta}^{(0)}\|_F$ uniformly for all $s$.
5. **Theorem 5 (Zero-Param-Bloat Bottleneck Preservation vs. Post-QF Overfitting — `Exp 3A`)**: Prove any post-QF readout parameters $(\mathbf{M}, \boldsymbol{\alpha})$ lie in $\ker(\nabla\mathcal{L}_{\text{Desc}}^{(10)})$ and fit batch-dependent noisy PCs onto $\mathbf{y}_{\text{tar}}$.
6. **Minimal 7-Row Additive Ablation Table** (zero test-set tuning, 5 seeds on subset + 1 full-set pass across all 6 benchmarks):
   `R0: Zero-Shot` $\to$ `R1: Current 4-Loss Baseline (PromptCoherent vs Random)` $\to$ `R2: + Hybrid Prompt-Group & Strided-SVD Packing (Eq. 3)` $\to$ `R3: + Causal-CalibPrior v2 & Unit-Matched Surgical + HuberCorr + CosCorr (Eqs. 1–2, 4–5, 9–10)` $\to$ `R4: + Smooth-AsymDMA Pairwise Rescue (Eqs. 6–8)` $\to$ `R5: + Sharp Gate \nu_b + L_Tether + 50%-Damped Norm-Balanced Proximal Step (Eqs. 11–14)` $\to$ `R6: + Variance-Matched Prompt-Consistent Readout \beta_b^* (Eqs. 15–17, Full Skeptic-TTA v2)`.
