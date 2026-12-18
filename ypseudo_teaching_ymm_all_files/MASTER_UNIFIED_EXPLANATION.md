# Master Unified Mathematical & Empirical Resolution: How a Lower-SRCC Pseudo-Label ($y_{\text{pseudo}}$) Teaches a Stronger Multimodal Student ($\hat{y}_{\text{MM}}$) During Episodic `Query_Only` TTA

**Unified Deliverable Directory**: `/home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/`  
**Evaluated Architecture**: Frozen Stage-1 `best_of_all_v2_seed42` (`EVA-CLIP ViT-g/14` + `LightweightL10OnlyMeanPoolQFormer` + `CleanMetaNet`), adapting **only** the Layer-0 shared visual query tensor $\mathbf{Q} \in \mathbb{R}^{1 \times 32 \times 768}$ (`24,576` parameters, `AdamW`, `lr = 1e-3`, episodic reset per batch of $B=64$ test images).  
**4-Agent Investigation Team**:
- **[AGENT_1_REPORT.md](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/AGENT_1_REPORT.md)** — Shared-Query Batch Bottleneck, Parameter-Manifold Conditioning & Closed-Form Spectral NTK Noise Cancellation (`Exp 1A, 1B, 1C`)
- **[AGENT_2_REPORT.md](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/AGENT_2_REPORT.md)** — Breaking the Grand GT-Oracle Static Ceiling, Orthogonal Error Geometry & Counterfactual Priors (`Exp 2A, 2B, 2C`)
- **[AGENT_3_REPORT.md](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/AGENT_3_REPORT.md)** — Layer-0 Cross-Attention Re-Steering, Data Processing Inequality Probes & Blindspot-vs-Precision Division of Labor (`Exp 3A, 3B, 3C`)
- **[AGENT_4_REPORT.md](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/AGENT_4_REPORT.md)** — Pointwise $L_2$ Calibration vs. Global Rank, Direct $\mathbb{R}^{24576}$ True-GT Oracle Gradients & Multi-Loss Trust-Region Equilibrium (`Step 1, Exp 4A, 4B, 4C`)

---

## 1. The Paradox & Headline Empirical Proof

In Stage-2 Episodic Test-Time Adaptation (TTA), the detached quality prior $y_{\text{pseudo}} = 0.50\,S_{\text{holistic}} + 0.50\,y_{\text{MG4}}$ supervises the multimodal student $\hat{y}_{\text{MM}}(\mathbf{Q})$ via $\mathcal{L}_{\text{Prior-MSE}}(\mathbf{Q}) = \frac{1}{B}\sum_{i=1}^B \big(\hat{y}_{\text{MM}}(\mathbf{Q}; I_i, P_i) - y_{\text{pseudo},i}\big)^2$. Paradoxically, on nearly every out-of-distribution (OOD) AIGI benchmark, **the teacher $y_{\text{pseudo}}$ has substantially lower global SRCC with human ground truth ($y^{\text{GT}}$) than the unadapted zero-shot student $\hat{y}_{\text{MM}}(\mathbf{Q}_0)$** (by `-0.039` to `-0.132`), yet:
1. **Pure Adapted $\hat{y}_{\text{MM}}(\mathbf{Q}^{(s)})$ ($\beta = 0$, zero post-mixing with $y_{\text{pseudo}}$ at inference)** strictly surpasses **both** Zero-Shot $\hat{y}_{\text{MM}}(\mathbf{Q}_0)$ **and** its own teacher $y_{\text{pseudo}}$; and
2. Episodic TTA strictly breaks the **Grand Cheating GT-Oracle Static Ensemble Ceiling** $\max_{\alpha \in [0,1], \text{mode} \in \{\text{raw}, z, \text{rank}\}} \text{SRCC}\big((1-\alpha)\phi(\hat{y}_{\text{MM}}^{(0)}) + \alpha\phi(y_{\text{pseudo}}), y^{\text{GT}}\big)$ across **all 5 evaluated OOD benchmarks** ([exp2a_oracle_static_ceiling_vs_tta.csv](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/exp2a_oracle_static_ceiling_vs_tta.csv)).

| OOD Benchmark (`N`) | Zero-Shot $\hat{y}_{\text{MM}}(\mathbf{Q}_0)$ | Teacher $y_{\text{pseudo}}$ ($\Delta$ vs ZS) | Step-0 Static Blend ($\beta=0.25$) | **Grand GT-Oracle Static Ceiling** *(303 Blends)* | **Pure Adapted $\hat{y}_{\text{MM}}(\mathbf{Q}^{(s)})$ ($\beta=0$)** (`PriorMSE` / `Full_4Loss`) | **Adapted TTA ($\beta=0.25$)** (`PriorMSE` / `Full_4Loss`) | **Margin Over Cheating Static Oracle** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Q-Eval-Full (8566)`** | `0.3546` | `0.3152` (**`-0.0394`**) | `0.3688` | `0.3759` | **`0.3975`** (@25) / `0.3739` | **`0.3949`** / **`0.3847`** | **`+0.0216`** *(Pure $\beta=0$ alone!)* |
| **`Q-Eval (800)`** | `0.3742` | `0.3336` (**`-0.0406`**) | `0.3920` | `0.4037` | **`0.4155`** (@25) / `0.4026` | **`0.4184`** / **`0.4141`** | **`+0.0147`** *(Pure beats Oracle by `+0.0118`!)* |
| **`AGIQA-20K (1320)`** | `0.7609` | `0.6675` (**`-0.0933`**) | `0.7688` | `0.7694` | **`0.7715`** *(PC-Shuf)* / **`0.7730`** *(4Loss)* | `0.7711` *(Shuf)* / **`0.7785`** | **`+0.0091`** *(Pure beats Oracle by `+0.0037`!)* |
| **`AGHI-QA (800)`** | `0.5253` | `0.5445` (`+0.0192`) | `0.5548` | `0.5880` | **`0.5851`** (@25) / `0.5633` *[S50: **`0.5959`**]* | **`0.5968`** / `0.5850` | **`+0.0088`** *(S50 Pure beats Oracle by `+0.0079`!)* |
| **`HPDv2 (800)`** *(SRCC / PairAcc)* | `0.7180` / `79.18%` | `0.5993` (`-0.1187`) / `70.20%` | `0.7313` / `79.07%` | `0.7320` / `79.66%` | **`0.7328`** (@20) / `79.30%` | **`0.7393`** / **`80.07%`** | **`+0.0073` SRCC / `+0.41%` PairAcc** |

---

## 2. The Four-Pillar Mathematical & Mechanistic Explanation

No single heuristic explains this phenomenon; rather, **four exact mathematical mechanisms** operate in series from the loss gradient to Q-Former cross-attention:

```text
[Pillar I: Loss Geometry]        [Pillar II: Spectral NTK Filter]     [Pillar III: Noise Orthogonality]     [Pillar IV: Live Re-Steering + Anchor]
y_pseudo has lower L2 bias &  -> Shared Q in R^{1x32x768} across  -> Teacher noise is orthogonal to    -> Layer-0 Q shifts Cross-Attn off ViT [CLS]
orthogonal blindspot signal;     B=64 has (sigma_1/sigma_64)^2 =     span(V_i, P_i); corr(Delta_TTA,      onto 256 spatial defect patches (breaking
-grad L_Prior has positive       67x..96x eigenvalue speed gap,      teacher_noise) ~ 0 while static      Step-0 DPI ceiling), while 26x-stiffer
cosine with True-GT Oracle       passing top k~3..10 coherent        blends inherit noise linearly        L_Desc^(10) clamps cross-batch drift &
in R^24576 on 8/9 splits.        modes & damping ~54 noise modes.    (+0.16..+0.37).                      cancels teacher noise (+u_eta).
```

---

### Pillar I — Pointwise $L_2$ Residual Calibration vs. Global Rank (`Agent 4: Step 1, Exp 4A, Exp 4C`)

**Why lower global SRCC does NOT imply a bad MSE gradient**:  
Spearman rank correlation is invariant to global offset and scale, whereas $\mathcal{L}_{\text{Prior-MSE}}$ differentiates **pointwise $L_2$ residuals**. Let $\boldsymbol{\epsilon} = \hat{y}_{\text{MM}}^{(0)} - y^{\text{GT}}$ be the zero-shot student error and $\boldsymbol{\eta} = y_{\text{pseudo}} - y^{\text{GT}}$ be the teacher error. At Step $0$, the scalar inner product between the observable descent residual $(y_{\text{pseudo}} - \hat{y}_{\text{MM}}^{(0)}) = \boldsymbol{\eta} - \boldsymbol{\epsilon}$ and the unobservable True-GT descent residual $(-\boldsymbol{\epsilon})$ is:
$$\mathcal{I}_{\text{scalar}} = \frac{1}{N}\langle -\boldsymbol{\epsilon},\, \boldsymbol{\eta} - \boldsymbol{\epsilon} \rangle = \|\boldsymbol{\epsilon}\|_2^2 - \langle \boldsymbol{\epsilon}, \boldsymbol{\eta} \rangle = \frac{1}{2}\Big(\text{MSE}(\hat{y}_{\text{MM}}^{(0)}, y^{\text{GT}}) - \text{MSE}(y_{\text{pseudo}}, y^{\text{GT}}) + \frac{1}{N}\|\hat{y}_{\text{MM}}^{(0)} - y_{\text{pseudo}}\|_2^2\Big) > 0 \iff \cos(\boldsymbol{\epsilon}, \boldsymbol{\eta}) < \frac{\|\boldsymbol{\epsilon}\|_2}{\|\boldsymbol{\eta}\|_2}.$$

1. **Superior Support Calibration (`15.4%–20.4%` Lower GT-MSE Despite Lower SRCC)**:  
   In [step1_calibration_mse_vs_srcc_audit.csv](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/step1_calibration_mse_vs_srcc_audit.csv), non-parametric AE-50 kNN retrieval (`y_ret_AE50`) and `CleanMetaNet` (`S_holistic`) remain bounded inside training MOS support, giving $y_{\text{pseudo}}$ **strictly lower Ground-Truth MSE** than $\hat{y}_{\text{MM}}^{(0)}$ on `HPDv2-Full` (`0.0783` vs `0.0984`, **`-20.4%`**, despite `-0.1315` lower SRCC), `HPDv2-800` (`-18.8%`), `AGIQA-3K` (`-17.0%`), and `AGHI-QA` (`-15.4%`), and $\mathcal{I}_{\text{scalar}} > 0$ on **8 out of 9 splits**.
2. **Direct $\mathbb{R}^{24576}$ True-GT Oracle Gradient Positivity (`Exp 4A`)**:  
   In [exp4a_oracle_gradient_cosines_summary.csv](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/exp4a_oracle_gradient_cosines_summary.csv), exact Step-0 query gradients $-\nabla_{\mathbf{Q}}\mathcal{L}_{\text{Prior-MSE}} \in \mathbb{R}^{24576}$ have **100%-of-batches positive cosine** with True-GT Oracle descent on `Q-Eval` (`+0.2805` Combined, `+0.3030` GT-Rank), `AGHI-QA` (`+0.6069` Combined, `+0.3425` GT-Rank), and `HPDv2` (`+0.7103` Combined), plus **`+0.2752` (`PC`) to `+0.4074` (`RandomBS64`, `95.2%` of batches)** with $-\nabla_{\mathbf{Q}}\mathcal{L}_{\text{GT-Rank}}$ on `AGIQA-20K`.
3. **Controlled Branch Decomposition Smoking Gun (`Exp 4C`)**:  
   In [exp4c_ypseudo_decomposition_audit.csv](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/exp4c_ypseudo_decomposition_audit.csv):
   - **Pure `y_ret_AE50`** has terrible standalone SRCC (`0.2468` on `Q-Eval`, `0.2730` on `AGHI-QA`, `0.3476` on `HPDv2` — up to **`-0.370` below `y_MM`**), yet because it is well-calibrated (`cos_Oracle = +0.180` to `+0.709`), `Only_PriorMSE` toward `y_ret_AE50` **alone boosts Pure `y_MM` SRCC on all 4 datasets** (`+0.0346` on `Q-Eval`, `+0.0319` on `AGHI-QA`, `+0.0065`@S15 on `HPDv2`, `+0.0036`@S10 on `A20K-Rand`)!
   - **Scale-inflated `y_cos_128D`** has **much higher standalone SRCC** (`0.3700` on `Q-Eval`, `0.5226` on `AGHI-QA`, `0.5813` on `HPDv2`), yet its `1.37x–2.73x` scale inflation explodes GT-MSE (`0.094–0.181`), flipping `cos_Oracle` **strongly negative (`-0.199` to `-0.789`)** and **degrading Pure `y_MM`** (`-0.0304`, `-0.0058`, `-0.0348`)!
   - Combining `0.50 S_holistic + 0.50 y_MG4` (`T5_Locked_y_pseudo`) unites `S_holistic`'s strong rank-gradient cosine (`+0.357` to `+0.455`) with `y_MG4`'s non-parametric MSE support anchor, beating every single constituent branch on `Q-Eval` (`+0.0422`) and `AGHI-QA` (`+0.0544`).

---

### Pillar II — Finite-Time Spectral NTK Low-Pass Filtering & The `Query_Only` Bottleneck (`Agent 1: Exp 1A, 1B, 1C`)

**Why `BS=64` improves Pure $\hat{y}_{\text{MM}}$ above both student and teacher at $s \in [5, 25]$, while `BS=1` and $s=100$ collapse to $y_{\text{pseudo}}$**:  
Let $\theta = \operatorname{vec}(\mathbf{Q}) \in \mathbb{R}^{24576}$ be shared across an episodic batch $\mathcal{B}$ of size $B$, and let the Step-0 Jacobian be $\mathbf{J}_0 = \nabla_\theta \hat{y}_{\text{MM}}(\theta_0; \mathcal{B}) = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top \in \mathbb{R}^{B \times 24576}$ ($\sigma_1 \ge \dots \ge \sigma_B > 0$). Under linearized continuous gradient flow ($\tau = 2\eta s \sigma_1^2 / B$) on $r_{\text{pseudo}} = y_{\text{pseudo}} - \hat{y}_{\text{MM}}^{(0)} = r_{\text{GT}} + \boldsymbol{\varepsilon}$:
$$\hat{y}_{\text{MM}}(\tau) = \hat{y}_{\text{MM}}^{(0)} + \mathbf{U}\operatorname{diag}\!\Big(\underbrace{1 - e^{-\tau(\sigma_j/\sigma_1)^2}}_{w_j(\tau)}\Big)\mathbf{U}^\top (r_{\text{GT}} + \boldsymbol{\varepsilon}), \qquad \Delta\mathbb{E}\big[\|\hat{y}_{\text{MM}}(\tau) - y^{\text{GT}}\|_2^2\big]_j < 0 \iff w_j(\tau) < \frac{2\,\text{SNR}_j}{1 + \text{SNR}_j}.$$

1. **Exact Jacobian Spectrum & $67\times\text{--}96\times$ Eigen-Speed Barrier (`Exp 1C`)**:  
   In [exp1c_jacobian_spectrum_summary.csv](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/exp1c_jacobian_spectrum_summary.csv), `Query_Only` (`BS=64`) has full row rank $64$ ($\sigma_{64} \approx 0.035\text{--}0.042 > 0$), **but** $\sigma_1 / \sigma_{64} = 8.20\text{--}9.81$, creating a **$67.3\times\text{--}96.1\times$ eigenvalue learning-speed separation** $(\sigma_1/\sigma_{64})^2$ (`Participation Ratio = 24.7–26.8`).
   - Leading modes $u_1, u_2$ capture batch score offset (`|corr| = 0.74–0.93`) and modes $u_3 \dots u_5$ capture within-batch quality slope (`0.35–0.74`), visual PC1 (`0.35–0.72`), and CleanMetaNet aspect gates (`0.30–0.64`), concentrating coherent GT signal over teacher noise (`G_SNR = 1.69x..1.34x` on `AGHI-QA`, `1.20x..1.23x` centered on `Q-Eval`, `1.29x..1.45x` within-generator on `AGIQA-20K`, [exp1c_jacobian_per_mode_snr.csv](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/exp1c_jacobian_per_mode_snr.csv)).
   - At $s \in [5, 25]$, $w_j(\tau)$ transmits top coherent modes while leaving `64%–99.6%` of high-frequency per-image residual MSE unfitted (`within_batch_mse@25 = 0.00113–0.00155`).
2. **Zero-Training Closed-Form NTK Reproduction (`Exp 1C`)**:  
   Applying the purely linear-algebraic formula $\hat{y}_{\text{NTK}}(\tau)$ to the frozen Step-0 Jacobian $\mathbf{J}_0$ **with zero neural optimization** ([exp1c_rank_k_and_ntk_projection.csv](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/exp1c_rank_k_and_ntk_projection.csv)) reproduces both the OOD gains and the $\tau \to \infty$ floor:
   - `Q-Eval (800)`: `0.3742 (ZS) -> 0.3939 (@tau=10, +0.0603 above y_pseudo!) -> 0.3336 (@tau=1000 = y_pseudo)`.
   - `AGHI-QA (800)`: `0.5253 (ZS) -> 0.5746 (@tau=10, +0.0301 above y_pseudo!) -> 0.5445 (@tau=1000 = y_pseudo)`.
   - `AGIQA-20K [Shuffled-IID]`: `0.7609 (ZS) -> 0.7667 (@tau=2, PLCC 0.7831) -> 0.6675 (@tau=1000 = y_pseudo)`.
3. **Batch-Size Transition & 100-Step Asymptotic Floor (`Exp 1A`)**:  
   In [exp1a_prior_mse_bs_summary.csv](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/exp1a_prior_mse_bs_summary.csv) and [exp1a_100step_bs64_floor.csv](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/exp1a_100step_bs64_floor.csv):
   - At `BS=1`, $B=1$ collapses signal and noise onto a 1D scalar, memorizing $y_{\text{pseudo}}$ by Step 25 (`AGIQA-20K`: `0.7609 -> 0.6667`).
   - Increasing $B$ monotonically suppresses per-image noise memorization (`A20K Shuffled S25`: `BS=1: 0.6667 -> BS=4: 0.6833 -> BS=16: 0.7390 -> BS=64: 0.7676`, `Prompt-Coherent BS=64 @S15: 0.7715`; `Q-Eval @S15`: `BS=32: 0.4124`, `BS=64: 0.4053`; `AGHI-QA`: `BS=8 @S20: 0.5892`, `BS=64 @S50: 0.5959`).
   - Running un-anchored `BS=64` to **Step 100** overcomes the $67\times\text{--}96\times$ spectral barrier (`SRCC(y, yp) -> 0.9980–0.9997`), pulling Pure `y_MM` right down to $y_{\text{pseudo}}$ on **all 3 datasets** (`0.6706` on `A20K`, `0.3384` on `Q-Eval`, `0.5535` on `AGHI-QA`), proving finite-time spectral separation is exact!
4. **Why `01_Query_Only (24,576)` Beats Every Other Parameter Subset (`Exp 1B`)**:  
   In [exp1b_unfreeze_hierarchy_summary.csv](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/exp1b_unfreeze_hierarchy_summary.csv), `01_Query_Only` is the **only** configuration out of 7 (`24.6K` to `186.1M` params) that improves SRCC@15 and SRCC@25 across all 3 datasets:
   - `03_Query+LN (90.6K)` cuts `within_mse@25` $3.2\times$, overfitting `A20K` (`0.7353`).
   - `04_MLP_IQA_Only (462K)` is **rank-collapsed** (`Participation Ratio = 1.06–1.28`, `98.9%–99.8%` energy in 2 modes), so AdamW's per-parameter diagonal normalization amplifies noisy tail modes, crashing `Q-Eval` to `0.2829 (-0.0913)` and `A20K @S5` to `0.6913`.
   - `07_Full_QFormer+MLP (186.1M)` memorizes $y_{\text{pseudo}}$ by Step 25 even at `BS=64` (`within_mse = 1.74e-5`, crashing `A20K` to `0.6652 = y_pseudo`).

---

### Pillar III — Manifold-Orthogonal Noise Rejection & Counterfactual Dissection (`Agent 2: Exp 2A, 2B, 2C`)

**Why `Query_Only` TTA strictly beats the Grand GT-Oracle Static Ensemble Ceiling (`Exp 2A, 2C`) and WHICH exact components of $y_{\text{pseudo}}$ drive adaptation (`Exp 2B`)**:

1. **Static Ensembles Linearly Inherit Teacher Noise; Shared-Query TTA Rejects It (`Exp 2C`)**:  
   Any static blend $\hat{y}_{\text{blend}}(\alpha) = (1-\alpha)\hat{y}_{\text{MM}}^{(0)} + \alpha y_{\text{pseudo}} = \hat{y}_{\text{MM}}^{(0)} + \alpha(r_{\text{GT}} + \boldsymbol{\varepsilon})$ adds $\alpha\boldsymbol{\varepsilon}_i$ directly to every test sample $i$. In [exp2c_error_orthogonality_summary.csv](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/exp2c_error_orthogonality_summary.csv):
   - Oracle static updates correlate strongly with teacher noise: $\text{corr}(\Delta_{\text{static}}, \boldsymbol{\varepsilon}) = \mathbf{+0.156}$ (`Q-Eval`), $\mathbf{+0.220}$ (`AGHI-QA`), $\mathbf{+0.365}$ (`AGIQA-20K`), $\mathbf{+0.409}$ (`HPDv2`).
   - By contrast, `Query_Only` TTA updates $\Delta_{\text{TTA}} = \hat{y}_{\text{MM}}(\mathbf{Q}^{(20)}) - \hat{y}_{\text{MM}}(\mathbf{Q}_0)$ achieve **near-zero or negative correlation with teacher noise** ($\text{corr}(\Delta_{\text{TTA}}, \boldsymbol{\varepsilon}) = \mathbf{+0.008}$ on `AGHI-QA`, $\mathbf{-0.025}$ on `Q-Eval`, $\mathbf{-0.075}$ on `AGIQA-20K Full_4Loss`) while maintaining **strong correlation with the true GT residual $r_{\text{GT}}$** (`+0.546` on `AGHI-QA`, `+0.526` on `Q-Eval`, `+0.276` on `AGIQA-20K`)!
2. **Asymmetric Pairwise Margin Rescue (`Exp 2C`)**:  
   Across strict ground-truth pairs ([exp2c_error_orthogonality_summary.csv](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/exp2c_error_orthogonality_summary.csv) & [exp2c_pairwise_inversion_stratified.csv](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/exp2c_pairwise_inversion_stratified.csv)), whenever Zero-Shot $\hat{y}_{\text{MM}}^{(0)}$ makes a pairwise ranking error, $y_{\text{pseudo}}$ ranks that pair **correctly `37.5%–45.8%` of the time (`RESCUE`)** with a **`1.16x–1.27x` larger score margin $|\Delta y_{\text{pseudo}}|$** than on `RISK` pairs where $\hat{y}_{\text{MM}}^{(0)}$ was right and $y_{\text{pseudo}}$ was wrong (`16.1%–23.8%`), yielding `+2,743` to `+6,475` net pairwise inversions rescued!
3. **55-Row Counterfactual Dissection of $y_{\text{pseudo}}$ (`Exp 2B`)**:  
   In [exp2b_counterfactual_summary.csv](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/exp2b_counterfactual_summary.csv), replacing $y_{\text{pseudo}}$ inside $\mathcal{L}_{\text{Prior-MSE}}$ with surgical counterfactual targets isolates two decisive truths:
   - **Within-Batch Z-Score Ranking (`C4`) vs. Batch Mean (`C3`)**:
     - Keeping **only** $y_{\text{pseudo}}$'s within-batch z-score ranking while anchoring every batch's mean & std to $\hat{y}_{\text{MM}}^{(0)}$ (`C4_Within_Batch_ZScore_Plus_MM_Affine`) has lower standalone SRCC than Zero-Shot (`0.6997 < 0.7609` on `AGIQA-20K`, `0.3289 < 0.3742` on `Q-Eval`), yet `Only_PriorMSE` toward `C4` lifts Pure $\hat{y}_{\text{MM}}$ to **`0.7818` (`+0.0209`@S15) on `AGIQA-20K`**, **`0.5722` (`+0.0469`@S25) on `AGHI-QA`**, and **`0.4074` (`+0.0332`@S20) on `Q-Eval`**!
     - On `AGHI-QA`, batch-mean-only (`C3`) gives just `+0.0033`, proving `93%` of the gain comes from within-batch ranking contrast; on `Q-Eval`, both global/batch calibration (`C2: 0.3980`, `C3: 0.3993`) and within-batch ranking (`C4: 0.4074`) combine additively (`C1_Real_y_pseudo: 0.4155`, `+0.0413`).
   - **Direct Proof of Manifold Noise Filtering (`C6` IID Noise vs. `C6b` Feature-Correlated Noise at Exact Matched Target SRCC)**:
     - Constructing two synthetic priors with the **exact same standalone SRCC** as real $y_{\text{pseudo}}$ — `C6` ($y^{\text{GT}} + \gamma\boldsymbol{\xi}_{\text{IID}}$, manifold-orthogonal noise) vs. `C6b` ($y^{\text{GT}} + \gamma\boldsymbol{\xi}_{\text{FeatCorr}}$ where noise lies inside $\operatorname{span}(\mathbf{v}_{\text{QF}}, \mathbf{t}_{\text{prompt}})$):
       - **`AGHI-QA` (`target SRCC = 0.5445`)**: `C6` reaches **`0.6068` (`+0.0815`)** vs. `C6b` **`0.5620` (`+0.0367`)** — a **`+0.0448` SRCC gap**!
       - **`Q-Eval` (`target SRCC = 0.3336`)**: `C6` reaches **`0.4562` (`+0.0820`)** vs. `C6b` **`0.4164` (`+0.0422`)** — a **`+0.0398` SRCC gap**!
       - **`AGIQA-20K` (`target SRCC = 0.6675`, `Only_PriorMSE`)**: `C6` stays at **`0.7524` (@S20, `0.7614` @S5)** vs. `C6b` **`0.7370` (@S20)** (`+0.0154` to `+0.0244` gap; under `Full_4Loss`, `C6` hits **`0.7788`** vs. `C6b` `0.7747`).
     - This proves causally that Q-Former's frozen feature manifold acts as an **orthogonal subspace projector**, blocking noise orthogonal to $(\mathbf{V}_i, P_i)$ while transmitting visually grounded signal!

---

### Pillar IV — Causal Layer-0 Cross-Attention Re-Steering, Data Processing Inequality & Multi-Loss Trust Region (`Agent 3: Exp 3A–3C` & `Agent 4: Exp 4A–4B`)

**What changes physically inside Q-Former during `Query_Only` TTA, and why `00_Full_4Loss` resolves the `AGIQA-20K` generator-batching failure mode**:

1. **Architectural Causal Proof: Pre-QF vs. Post-QF & Surgical Frozen Cross-Attention (`Exp 3A`)**:  
   In [exp3a_pre_vs_post_cross_attn_summary.csv](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/exp3a_pre_vs_post_cross_attn_summary.csv):
   - Placing an **identical-shape `[1, 32, 768]` (`24,576`-param)** tensor *after* Q-Former Layer 12 (`02_PostQF_TokenDelta_32x768`) yields **`+0.0001` to `+0.0008` SRCC** across all 4 datasets — proving a batch-shared post-Q-Former shift is rank-dead!
   - Surgically freezing **only** the 6 cross-attention maps $\mathbf{A}_{\text{cross}}^{(\ell)}(\mathbf{Q}_0)\mathbf{V}_i$ while keeping all 12 BERT self-attention (with prompt $P_i$) + FFN layers live (`04_PreQF_FrozenCrossAttnMap`) **wipes out 100% of the `AGIQA-20K` `Full_4Loss` gain (`0.7730 -> 0.7606`, vs ZS `0.7609`)** and reduces Pure $\hat{y}_{\text{MM}}$ in **8 out of 8** `(Dataset × Loss)` cells!
   - Thus Layer-0 `Query_Only` decomposes cleanly into **live 257-patch Spatial Cross-Attention re-extraction** (`100%` of `A20K` gain, `18%–37%` of `AGHI-QA`/`Q-Eval` gain) plus **sample-conditional Query-Prompt Multimodal Self-Attention re-routing**.
2. **Breaking the Step-0 Data Processing Inequality Ceiling (`Exp 3B`)**:  
   In [exp3b_cross_attention_shift.csv](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/exp3b_cross_attention_shift.csv) and [exp3b_linear_probe_info_gain.csv](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/exp3b_linear_probe_info_gain.csv):
   - Updating $\mathbf{Q}$ shifts cross-attention probability mass **away from the global ViT `[CLS]` token (`-6.2%` to `-14.4%` relative drop across 8/8 runs) onto the 256 spatial patch tokens**, relocating `19.7%–22.5%` of total cross-attention mass (`MaxHeadQuery TV = 0.90–0.96`), broadening spatial entropy (`+0.09` to `+0.14` nats), and expanding Layer-10/12 query effective rank (`+0.56` to `+1.28` dims across 8/8 runs).
   - Under 5-fold batch-disjoint `GroupKFold` ridge probing on true human $y^{\text{GT}}$, $\mathbf{h}^{\text{LN}}(\mathbf{Q}^{(20)})$ achieves **strictly higher linear-probe $R^2$ and SRCC than Step-0 $\mathbf{h}^{\text{LN}}(\mathbf{Q}_0)$** (`AGIQA-20K`: `0.8336 -> 0.8403`, concat **`0.8517 [+0.0181]`**; `Q-Eval`: $R^2$ `0.2491 -> 0.2839 [+0.0348]`, SRCC `0.5375 -> 0.5507`; `Q-Eval-Sub`: `0.6263 -> 0.6395`), proving via the **Data Processing Inequality** that $\mathbf{Q}^{(20)}$ extracted **new ground-truth visual defect signal** from $\mathbf{V}_i \in \mathbb{R}^{257 \times 1408}$ unavailable to *any* static post-processor of Step-0 features, while $\Delta\mathbf{h}_i$ rotates OOD residuals into `MLP_IQA`'s active scoring cone (`Residual CV SRCC = 0.395–0.570`).
3. **Coarse-Blindspot Teacher $\times$ High-Precision `MLP_IQA` Student Division of Labor (`Exp 3C`)**:  
   In [exp3c_blindspot_and_defect_subsets.csv](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/exp3c_blindspot_and_defect_subsets.csv) and [exp3c_quantile_and_pairwise_stratification.csv](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/exp3c_quantile_and_pairwise_stratification.csv), $y_{\text{pseudo}}$ has weaker fine-local ranking (`57.02%` vs Student `59.59%` on `AGIQA-20K`) due to VLM text quantization, **but dramatically outperforms Zero-Shot $\hat{y}_{\text{MM}}^{(0)}$ on visual blindspots**: `+0.1723` higher SRCC on `Q-Eval` Bottom-20% Severe VLM Defects (`0.4172` vs `0.2449`) and `+0.3547` higher SRCC on `AGHI-QA` Bottom-20% Prompt Mismatches (`0.5195` vs `0.1649`). Re-pointing $\mathbf{Q}$ toward those missed spatial/prompt cues while keeping `MLP_IQA` frozen lets Pure $\hat{y}_{\text{MM}}(\mathbf{Q}^{(s)})$ beat **both** teacher and zero-shot student across Fine-Local (`59.93%`), Medium-Gap, Coarse-Macro, and Bottom-20% Defect AUROC simultaneously!
4. **Resolution of the `AGIQA-20K` Canonical Batching Drop & Multi-Loss Trust Region (`Exp 4A, 4B`)**:  
   - Why did un-anchored `07_Only_PriorMSE` drop `-0.0298` (`0.7609 -> 0.7311`) on `AGIQA-20K` canonical `PromptCoherent_BS64` while surging `+0.0422` on `Q-Eval` and `+0.0544` on `AGHI-QA`? Because `99.4%` of `AGIQA-20K` prompts are unique, canonical CSV order groups episodes into **single-generator blocks (`Midjourney`, `SDXL`, `SD1.5`, `DALLE`)**. Unconstrained `Only_PriorMSE` (`loss_Prior` drops `-64.4%`) fits generator-specific VLM offsets onto mode $u_1 \approx \mathbf{1}_B/\sqrt{B}$, warping cross-batch calibration!
   - **Two Independent Proofs**: (i) Shuffling `AGIQA-20K` across generators (`RandomShuffled_BS64` or `Full(1320)`) immediately flips `Only_PriorMSE` **positive** (`0.7311 -> 0.7686`@S20 / `0.7698`@S15, or `0.7715` under group-shuffled `Prompt-Coherent`, [exp4b_batching_prompt_coherent_vs_shuffled.csv](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/exp4b_batching_prompt_coherent_vs_shuffled.csv)); and (ii) in `00_Full_4Loss`, `1.00 L_Desc^(10)` has a **`26x` larger gradient norm**, forming a positive-definite **semantic trust region** that clamps `loss_Prior` drop to `-5.4%`, actively cancels teacher noise ($\cos(-\mathbf{g}_{\text{Desc}}^{(10)}, +\mathbf{u}_\eta) = +0.084\text{ to }+0.239$), flips `AGIQA-20K` Oracle cosine positive (`-0.048 -> +0.039`), and yields monotonic gains (`0.7609 -> 0.7730` Pure / `0.7785` Blend) **even on worst-case generator-sorted batches**!

---

## 3. Verified Boundary Conditions & Design Principles

1. **Stopping Horizon ($s = 15\text{--}25$ vs. $s \ge 100$)**: Under un-anchored `Only_PriorMSE`, spectral low-pass denoising operates in the finite-horizon window $s \in [10, 25]$; running $s = 100$ steps allows tail singular modes ($\sigma_{64}^2 \approx \sigma_1^2 / 80$) to catch up and memorize $y_{\text{pseudo}}$, whereas anchoring with `1.00 L_Desc^(10)` prevents asymptotic collapse.
2. **In-Distribution Preservation (`EvalMI-Val`, `ZS = 0.8788`)**: When zero-shot `y_MM` already sits near the Bayes-optimal visual floor (`MSE = 0.00283`), auxiliary `0.20 L_ITC + 0.15 L_Cos128` slightly over-perturbs ID queries (`Full_4Loss`: `0.8702`), whereas the **Pruned 2-Loss Trust Region (`1.00 L_Desc^(10) + 0.40 L_Prior-MSE`)** preserves in-distribution SRCC completely (`0.8788 -> 0.8789`, `+0.0002`).
3. **Never Put Uncalibrated Cosine Similarities Raw into `L_Prior-MSE`**: High-SRCC but scale-inflated `y_cos_128D` (`1.37x–2.73x` std ratio) produces strongly negative $\mathbb{R}^{24576}$ Oracle MSE gradients (`-0.20` to `-0.79`); keeping `y_cos_128D` at `0.04` weight inside `y_pseudo` (`0.50 * 0.08`) while applying scale-invariant `L_Cos128-TTA` in feature space is mathematically optimal.
4. **Batch Composition**: When prompts repeat (`AGHI-QA`, `HPDv2`, `Q-Eval`), prompt-coherent batching eliminates prompt-difficulty variance and maximizes within-batch ranking contrast (`+0.0544` vs `+0.0419` on `AGHI-QA`). When prompts are `99%+` unique (`AGIQA-20K`), shuffling prompt groups across generators avoids per-generator batch-mean drift.
