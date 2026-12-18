# ROUND 2 SKEPTIC'S CRITIQUE — DEBATER 3 (STATISTICAL CALIBRATION, PAIRWISE RANKING & GAME-THEORETIC ROBUSTNESS)

**Author**: Debater 3 (Statistical Calibration, Pairwise Margin Asymmetry & Game-Theoretic Skeptic)  
**Target Documents Audited**:
- **Debater 1 (`D1`, Spectral NTK, Optimization & Batch-Geometry Theorist)**: `DEBATE_R1_AGENT1_PROPOSALS.md` (`P1: L_OMD`, `P2: SpecProx-Q`, `P3: Proj-L10`, `P4: DMA-Pack`, `P5: SpecNTK-JS`)
- **Debater 2 (`D2`, Cross-Attention & Representation Architect)**: `DEBATE_R1_AGENT2_PROPOSALS.md` (`P1: SO(12)+Δ^31`, `P2: 4x8 Block-Aspect Skip QF`, `P3: Disagreement-Gated [CLS]-Sink & H_min=1.50`, `P4: Live Visual-AE50 kNN Bridge`, `P5: L_Tether + L_Prior-Dec + Query PCGrad`)
- **Empirical Ground Truth**: All 37+ audit CSVs in `/home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/`, including the live per-step confirmation-loop audit `exp_dynamic_metanet_per_step_summary.csv` (rows 1–31).

---

## 1. Executive Skeptic's Meta-Audit: Convergence Axioms vs. Hidden Failure Modes

### 1.1 Three Unanimous Council Convergences (Adopt Immediately as Stage-2 Axioms)
Across three independent derivations, all three debaters converged on three foundational structural fixes. These require **zero** further debate:
1. **Eliminate `L_ITC` (`w_itc = 0.0`)**: `L_ITC` pulls distinct images sharing a prompt toward an identical `t_prompt_cls` anchor, producing negative GT-Oracle gradient cosines (`-0.2439` on `AGHI-QA` [`exp4a_oracle_gradient_cosines_summary.csv` row 46], `-0.2287` on `HPDv2` [row 52], `-0.0507` on `EvalMI-Val` [row 11]).
2. **Eliminate Term-II Spread Compression (`(\sigma_b - \sigma_{b,\text{ps}})^2 \to 0`)**: Because `CleanMetaNet` shrinks spread across every benchmark ($\kappa = \sigma_{\text{ps}}/\sigma_{\text{MM}}^{(0)} \in [0.6029, 0.6744]$ in `exp2c_error_orthogonality_summary.csv` rows 2–6), matching batch variance to $\sigma_{b,\text{ps}}$ injects toxic anti-scaling gradients (`cos_Prior_vs_GTOracle_MSE = -0.354` to `-0.740` in `exp4a` rows 2, 12, 27, 37).
3. **Zero-GT ID vs. OOD Gating via Step-0 Layer-10 AE-50 Residual $\mathcal{L}_{\text{Desc}}^{(10)}(\mathbf{Q}_0)$**: Step-0 visual-to-VLM AE-50 cosine residual cleanly separates ID `EvalMI-Val` (`0.0260`, `exp4a` row 2) from every OOD dataset (`0.0939` `HPDv2` [row 47], `0.1820` `Q-Eval` [row 27], `0.1904` `AGHI-QA` [row 37], `0.2378` `AGIQA-20K` [row 12]).

### 1.2 Degrees-of-Freedom, Post-Hoc Threshold Tuning & Numerical Sanity Audit
Before dissecting individual equations, a statistical skeptic must count **added per-batch trainable parameters**, **unvalidated Stage-2 magic constants**, and **order-of-magnitude calibration errors** against the actual CSV numbers:

| Framework | Extra Adapted Params / Batch | Stage-1 Retrain Required? | New Stage-2 Hyperparameters / Thresholds | Critical Statistical / Game-Theoretic Red Flags Found |
| :--- | :--- | :--- | :--- | :--- |
| **Debater 1 (`SpecOMD-ProjQ`)** | `0` (`24,576` `Q` only) | **No** | **16 constants**: $\eta_\sigma=1.0$, $w_{\text{cos}}=0.25$, $c_0=0.72$, $c_1=0.92$, $\text{lr}=1.2\text{e-}3$, $\lambda_{q0}=0.08$, $\tau_{\text{ID}}=0.042$, $\tau_{\text{OOD}}=0.088$, $\rho_{\text{sem}}=0.75$, $\tau_{\text{ps}}=0.75$, $\sigma_{\text{hes}}=0.55$, $\alpha_{\text{same}}=2.0$, $\lambda_{\text{DMA}}=0.35$, $0.40, 0.75, \beta_{\max}=0.30$ | 1) **Stackelberg bug (`D1-P3`)**: projecting $\mathbf{g}_{\text{sem}} \perp \mathbf{g}_{\text{omd}}$ deletes the exact antiparallel noise brake protecting `A20K` (`0.730 -> 0.773`).<br>2) **Blindspot suppression (`D1-P4`)**: unconditional $\exp(-\Delta z_{\text{MM}}^2 / 0.605)$ zeroes out `86.5%` of `ZS_Overconfident_Blindspot` rescues.<br>3) **Falsified `SpecNTK-1Step` (`D1-P5b`)**: degrades `A20K` (`0.7609 -> 0.7318`, `exp1c` rows 38–47) and is `3.2x` *slower*, not faster.<br>4) **Unit-z-score kurtosis bug (`D1-P5a`)**: $\mathbb{I}[\overline{|\Delta z_{\text{MM}}|} > \overline{|\Delta z_{\text{ps}}|}]$ compares kurtosis around $\frac{2}{\sqrt{\pi}} = 1.128$, not sharpness. |
| **Debater 2 (`Subspace-CoTTA`)** | **`+98` post-QF readout params** (`66` $\mathfrak{so}(12)$ + `32` $\boldsymbol{\alpha}$) | **Yes for `P2`** (`+645K` params) | **24 constants**: $\text{lr}_Q=3\text{e-}4$, $\lambda_\alpha=0.05$, $r=12$, $\lambda_{\text{rot}}=0.10$, $\text{lr}_{\text{rot}}=1\text{e-}3$; `P3` (`0.50, 0.25, 0.22, 0.20, 0.08, 0.25, 1.50, 0.02, 0.25, 0.50`); `P4` (`15, 0.04, 0.30, 0.10, 0.40, 0.65`); `P5` (`0.50, 0.25, 0.05, 0.19, 0.04, 0.30`) | 1) **Smoking-gun `8.5x` numerical bug (`D2-P3` & `D2-P5`)**: sets `EvalMI` $\tau_{\text{ID}}=0.22, \mu_{\text{ID}}=0.19$, whereas actual `EvalMI` `d_AE50^(0) = 0.0260` (`exp4a` row 2) and `HPDv2=0.094, Q-Eval=0.182, AGHI=0.190` — turning `D2-P5` **100% OFF ($\eta_{\mathcal{B}}=0.000\text{--}0.003$) on 3 of 4 OOD sets!**<br>2) **Post-QF semantic bypass (`D2-P1`)**: $\nabla_{\mathbf{M},\boldsymbol{\alpha}}\mathcal{L}_{\text{Desc}}^{(10)} \equiv \mathbf{0}$, reproducing `exp3a` `-0.2316` SRCC crash.<br>3) **Self-confirmation loop (`D2-P4`)**: live kNN target degrades `-0.0299` SRCC (`exp_dynamic_metanet` row 29). |

---

## 2. Rigorous Mathematical & Empirical Critique of Debater 1 (`D1-P1` through `D1-P5`)

### 2.1 Audit of `D1-P1`: Orthogonalized Moment-Decoupled Prior (`L_OMD`) — **Verdict: `MODIFY WITH FIX`**
Debater 1 (`DEBATE_R1_AGENT1_PROPOSALS.md`, Eq. 2–3, lines 56–106) replaces raw MSE with prompt-coherence-gated batch-mean shift (`Term I`) plus variance-scaled Pearson correlation $2\sigma_{b,0}^2(1 - r(\mathbf{z}_{b,\text{MM}}, \mathbf{z}_{b,\text{ps}}))$ (`Term III`) and cosine-branch correlation $1 - r(\mathbf{z}_{b,\text{cos}}, \mathbf{z}_{b,\text{ps}})$.

1. **Flaw 1.1 — Supervising Both `z_mm` and `z_cos` Against Uncalibrated `z_ps` Degrades a `0.7514`-SRCC Signal Toward a `0.6675`-SRCC Target**:
   In `D1-P1` (`lines 96, 103`), the target `y_ps` is locked to `CleanMetaNet`'s `y_pseudo` (`T5_Locked_y_pseudo_50_50`), where Stage-1 MSE training crushed `y_cos_128D` to `w_cos ≈ 0.04` because of its `1.62x–2.73x` scale inflation. Inspect `step1_calibration_mse_vs_srcc_audit.csv` and `exp4c_ypseudo_decomposition_audit.csv`:
   - On `AGIQA-20K`, standalone `y_cos_128D` achieves **`0.7514` SRCC** (`step1` row 19), whereas `y_pseudo` achieves only **`0.6675` SRCC** (`step1` row 21, **`-0.0839` worse**!). In `exp4c` rows 73 & 91, adapting `Only_PriorMSE` toward `T4_Only_y_cos_128D` reaches **`0.7855` Pure / `0.7895` Blend**, whereas adapting toward `T5_Locked_y_pseudo_50_50` crashes to **`0.7311` Pure**!
   - On `Q-Eval (800)`, `y_cos_128D` achieves **`0.3700` SRCC** (`step1` row 40) vs. `y_pseudo = 0.3336` (`step1` row 42, **`-0.0364` worse**).
   - Consequently, `loss_cos = 1.0 - (z_cos * z_ps).mean()` (`line 104`) actively **forces the higher-SRCC `y_cos_128D` head (`0.7514`) to degrade toward noisy `y_pseudo` (`0.6675`)**, while leaving `z_mm` blind to `y_cos_128D`'s superior ranking!
2. **Flaw 1.2 — Cross-Batch Offset Steps in `Term I` (`line 92`)**:
   `D1-P1` sets $\mu_b^{\text{tar}} = \gamma_b \mu_{b,\text{ps}} + (1 - \gamma_b)\mu_{b,0}$ using **raw, uncalibrated $\mu_{b,\text{ps}}$**. In `step1` rows 16 & 21, 30 & 35, and 37 & 42, `pred_mean` of `y_MM` vs. `y_pseudo` exhibits systematic global offset bias (`AGHI-QA`: `0.5704` vs `0.5249` [`-0.0455`]; `Q-Eval`: `0.5751` vs `0.5354` [`-0.0397`]; `AGIQA-3K`: `0.3730` vs `0.4498` [`+0.0768`]). On mixed-prompt datasets like `Q-Eval` (`uniq_prompt_ratio = 0.754`), $\gamma_b$ fluctuates across batches: batches with repeated prompts get pulled down by `-0.040` toward $\mu_{b,\text{ps}}$, while singleton batches stay anchored at $\mu_{b,0}$. Stitching those batches together introduces **artificial cross-batch step offsets** that degrade global dataset-level SRCC and PLCC! Moreover, quadratic $(\mu_b(\mathbf{Q}) - \mu_b^{\text{tar}})^2$ lacks Huber protection against extreme batch-mean outliers.
3. **Flaw 1.3 — Spurious Triggering of $\gamma_b^{\text{sem}}$ (`c_0 = 0.72`, Eq. 3)**:
   AIGI prompts routinely share boilerplate quality prefixes (*"masterpiece, 8k, photorealistic..."*), yielding off-diagonal BERT `t_prompt_cls` cosine $> 0.72$ on semantically unrelated scenes and falsely turning on `Term I` when prompts are unique.
4. **Exact Mathematical Fix**:
   - Replace raw `y_ps` with **source-quantile-calibrated `Calib-TriPrior`** ($y_{i,\text{ps}}^{\star}$, which maps `S_holistic`, `y_ret_AE50`, and `y_cos_128D` onto a common variance-matched scale before convex fusion).
   - Affine-align $\mu_{b,\text{ps}}$ to the Step-0 pool mean/std $(\mu_{0,\text{pool}}, \sigma_{0,\text{pool}})$, wrap `Term I` in a **Huber loss** $\ell_{\delta_\mu}(\mu_b(\mathbf{Q}) - \mu_b^{\text{tar}})$, and restrict $\gamma_b$ to exact/near-duplicate prompts ($\cos > 0.95$).

---

### 2.2 Audit of `D1-P2`: Spectral-Proximal Query Optimizer (`SpecProx-Q`) — **Verdict: `MODIFY WITH FIX`**
Debater 1 (`Eq. 4–6`, lines 111–164) diagnoses coordinate-wise `AdamW` noise amplification in small singular modes and origin-pull weight decay, proposing global-RMS preconditioning (`v_glob`, line 153) with $\mathbf{Q}_0$-centered shrinkage $\lambda_Q(\mathbf{Q} - \mathbf{Q}_0)$.

1. **What Is Mathematically Sound (`KEEP`)**:
   Replacing standard `AdamW` decay (`-η λ Q -> 0`) with **exact $\mathbf{Q}_0$-centered proximal anchoring** $-\eta\lambda_Q(\mathbf{Q} - \mathbf{Q}_0)$ is strictly necessary; decaying pretrained query tokens toward the zero vector corrupts pretrained cross-attention keys/queries over multi-step trajectories.
2. **Flaw 2.1 — Equation-vs-Code Contradiction & Step-Size Starvation Under 1-Scalar Global RMS**:
   Equation (4) (`line 125`) specifies **32 token-wise** preconditioners $v_{\text{tok},u}^{(s)}$, yet the reference implementation (`line 153`) collapses all `24,576` coordinates to **a single scalar** `mean_sq = g.pow(2).mean()`. In a 12-layer BERT Q-Former, gradient magnitudes vary by $>10\times$ across query tokens and across the 768 embedding channels feeding `LayerNorm` and multi-head projections. Dividing every coordinate by a single global RMS reduces `SpecProx-Q` to normalized SGD with momentum, risking **severe under-adaptation within $S=20$ steps** unless $\text{lr}$ is aggressively retuned (`1.2e-3` has zero empirical validation).
3. **Flaw 2.2 — Static Linear NTK Proposition Violated by Nonlinear Cross-Attention & RMS Rescaling**:
   Proposition 2 (`lines 130–141`) derives $\lambda_Q = \frac{2\sigma_{12}^2}{B} \approx 0.08$ under two false assumptions:
   - First, it assumes static Jacobian $\hat{\mathbf{y}}_b(\mathbf{Q}) \approx \hat{\mathbf{y}}_{b,0} + \mathbf{J}_0\Delta\mathbf{q}$. Yet `exp3a_pre_vs_post_cross_attn_summary.csv` rows 28–29 prove that freezing Step-0 cross-attention maps **wipes out 100% of TTA gain on `AGIQA-20K` (`0.7730 -> 0.7606`, `-0.0002` below ZS!)** — proving the entire OOD signal comes from **nonlinear softmax cross-attention re-steering** ($\mathbf{J}(\mathbf{Q}^{(s)}) \neq \mathbf{J}_0$)!
   - Second, once the data gradient is divided by $\sqrt{\hat{v}_{\text{glob}}^{(s)}}$ (`line 156`) while proximal decay `(q_param - q0)` (`line 157`) is **not** scaled by $\sqrt{\hat{v}_{\text{glob}}^{(s)}}$, the stationary point is no longer $(\mathbf{J}_0^\top \mathbf{J}_0 + \frac{B}{2}\lambda_Q \mathbf{I})^{-1}\mathbf{J}_0^\top\mathbf{r}_0$, because the effective ridge penalty scales dynamically with $\|\mathbf{G}^{(s)}\|_F$!
4. **Exact Mathematical Fix**:
   Retain **$\mathbf{Q}_0$-centered proximal weight decay** (`q.sub_(q - q0, alpha=lr * lam_q0)`), but replace global-scalar RMS with **dampened AdamW** ($\epsilon_{\text{damp}} = 10^{-4}$ or per-token floor $\tilde{v}_{u,d}^{(s)} = \max(\hat{v}_{u,d}^{(s)},\, 0.1\,\bar{v}_u^{(s)})$). This caps tail noise amplification at $\le \sqrt{10}\approx 3.16\times$ (eliminating the $10^8\times$ `1e-8` blowup) while preserving fast 20-step convergence across heterogeneous query channels.

---

### 2.3 Audit of `D1-P3`: Innovation-Gated Asymmetric PCGrad (`Proj-L10`) — **Verdict: `MODIFY WITH FIX` (CRITICAL GAME-THEORETIC FLAW IN EQ. 8)**
Debater 1 (`Eq. 7–8`, lines 168–225) gates adaptation via $\nu_b = \text{clip}((\mathcal{L}_{b,0}^{\text{Desc}(10)} - 0.042)/(0.088 - 0.042), 0, 1)$, sets `w_itc = 0`, and whenever $\langle \mathbf{g}_{\text{sem}}, \mathbf{g}_{\text{omd}}\rangle < 0$, **projects $\mathbf{g}_{\text{sem}}$ onto $\mathbf{g}_{\text{omd}}^\perp$** (`Eq. 8`), declaring $\mathbf{g}_{\text{omd}}$ the 100% lexicographic **Stackelberg leader**.

1. **Theorem 1 (Game-Theoretic Proof That Lexicographic `Proj-L10` Deletes `L_Desc10`'s Noise Shield)**:
   Decompose the prior gradient into true quality signal plus teacher error:
   $$\mathbf{g}_{\text{omd}} = \mathbf{J}(\mathbf{Q})^\top (\mathbf{r}_{\text{true}} + \boldsymbol{\eta}) = \mathbf{g}_{\text{true}} + \mathbf{g}_{\boldsymbol{\eta}}.$$
   Now inspect the measured gradient geometry in `exp4a_oracle_gradient_cosines_summary.csv`:
   - On `AGIQA-20K` (`PromptCoherent_BS64`, row 12), Step-0 `cos_Prior_vs_GTOracle` is **`-0.0478`** (only **`42.9%`** of batches have positive cosine with GT Oracle!). On `Random_BS64` (rows 22 & 24), `cos_Prior_vs_GTOracle` is **`-0.1143`** at Step 0 (`28.6%` positive batches) and **`-0.1734`** at Step 10 (**only `4.8%` positive batches — `95.2%` of batches point away from GT!**).
   - Across all four OOD datasets (`exp4a` rows 12, 27, 37, 47), `cos_JacEps_vs_JacEta` is **`0.9948` (`AGIQA-20K`), `0.7797` (`Q-Eval`), `0.9251` (`AGHI-QA`), and `0.9488` (`HPDv2`)** — proving that teacher error $\mathbf{g}_{\boldsymbol{\eta}}$ is strongly collinear with $\mathbf{g}_{\text{omd}}$!
   - Why did `Full_4Loss` rescue `AGIQA-20K` from `Only_PriorMSE`'s **`0.7300` crash** up to **`0.7730` (`+0.0430` SRCC)** (`exp4a` row 12 vs `exp4c` row 91)? As Debater 1 themselves cited (`line 31`), $-\mathbf{g}_{\text{sem}}$ has negative cosine (`-0.292` to `-0.170`) with $+\mathbf{u}_{\boldsymbol{\eta}}$ — meaning **$\langle \mathbf{g}_{\text{sem}}, \mathbf{g}_{\text{omd}}\rangle < 0$ occurs precisely when $\mathcal{L}_{\text{Desc}}^{(10)}$ is braking $\mathbf{g}_{\text{omd}}$ from fitting teacher noise $\mathbf{g}_{\boldsymbol{\eta}}$!**
   - Under `D1-P3` Eq. (8):
     $$\mathbf{g}_{\text{proj}} = \mathbf{g}_{\text{omd}} + \rho_{\text{sem}}\frac{\|\mathbf{g}_{\text{omd}}\|_2}{\|\mathbf{g}_{\text{sem}}^\perp\|_2}\left(\mathbf{g}_{\text{sem}} - \frac{\langle \mathbf{g}_{\text{sem}}, \mathbf{g}_{\text{omd}}\rangle}{\|\mathbf{g}_{\text{omd}}\|_2^2}\mathbf{g}_{\text{omd}}\right) \implies \frac{\langle -\mathbf{g}_{\text{proj}}, -\mathbf{g}_{\text{omd}}\rangle}{\|\mathbf{g}_{\text{omd}}\|_2} = \|\mathbf{g}_{\text{omd}}\|_2.$$
     **By projecting $\mathbf{g}_{\text{sem}}$ orthogonal to $\mathbf{g}_{\text{omd}}$, `Proj-L10` deletes 100% of $\mathcal{L}_{\text{Desc}}^{(10)}$'s restoring force along $\text{span}(\mathbf{g}_{\text{omd}})$**, granting noisy $\mathbf{g}_{\text{omd}}$ zero-resistance descent along $\mathbf{g}_{\boldsymbol{\eta}}$ — the exact failure mode that crashed `Only_PriorMSE` to `0.7300` on `AGIQA-20K`!
   - *Symmetry Proof of Ill-Posedness*: Notice that Debater 1 (`D1-P3`) projects $\mathbf{g}_{\text{sem}}$ onto $\mathbf{g}_{\text{omd}}^\perp$ (`Prior` = leader), while Debater 2 (`D2-P5` Eq. 233) projects $\mathbf{g}_{\text{pri}}$ onto $\mathbf{g}_{\text{sem}}^\perp$ (`Desc10` = leader)! In a two-noisy-sensor game where neither sensor is noiseless, giving *either* player 100% lexicographic Stackelberg priority is minimax-suboptimal.
   - Worse still, `scale_sem = rho_sem * ||g_omd|| / ||g_sem_perp||` (`line 222`) enslaves semantic manifold anchoring to `||g_omd||`: if `g_omd` shrinks (e.g., high student-teacher agreement), `L_Desc10` collapses to zero; if an outlier spikes `||g_omd||`, `L_Desc10` spikes arbitrarily!
2. **Flaw 3.2 — Per-Batch $\nu_b$ Threshold $\tau_{\text{OOD}} = 0.088$ Splits `HPDv2` Right Down the Middle**:
   In `exp4a` row 47, `HPDv2` has mean Step-0 `loss_Desc10 = 0.0939` across 13 batches — sitting barely `0.0059` above $\tau_{\text{OOD}} = 0.088$! Roughly half of `HPDv2`'s batches fall below `0.088` ($\nu_b \in [0.4, 0.9]$) while half saturate at `1.0`, inducing **batch-dependent step-size jitter** across pairs of the same benchmark.
3. **Exact Mathematical Fix**:
   - Compute the innovation gate $\nu(\mathcal{E})$ at **dataset-pool / running-EMA level** with $\tau_{\text{ID}} = 0.038, \tau_{\text{OOD}} = 0.075$ (so `EvalMI-Val = 0.0260 -> 0.00` cleanly, while `HPDv2 = 0.0939 -> 1.00` uniformly across all batches).
   - **Reject asymmetric PCGrad** (`Eq. 8`). Cure the `26.2x` gradient norm swamping via **symmetric norm-balanced coupling** (Nash bargaining):
     $$\mathbf{g}_{\text{total}} = \nu(\mathcal{E})\left[\frac{\mathbf{g}_{\text{prior}}}{\|\mathbf{g}_{\text{prior}}\|_2 + \epsilon} + \rho_{\text{sem}} \frac{\mathbf{g}_{\text{sem}}}{\|\mathbf{g}_{\text{sem}}\|_2 + \epsilon}\right], \qquad \rho_{\text{sem}} \in [0.5, 0.7].$$
     This eliminates the `26.2x` `L_Desc10` clamp on `AGHI-QA`/`Q-Eval` *while preserving* `50%–70%` antiparallel braking whenever $\mathbf{g}_{\text{prior}}$ chases teacher noise along $\mathbf{u}_{\boldsymbol{\eta}}$!

---

### 2.4 Audit of `D1-P4`: Disagreement-Margin Asymmetric Pairwise Loss & Stratifier (`DMA-Pack`) — **Verdict: `MODIFY WITH FIX` (FATAL BLINDSPOT-SUPPRESSION BUG IN EQ. 9)**
Debater 1 (`Eq. 9–10`, lines 229–286) proposes pairwise logistic ranking weighted by:
$$W_{ij} = \sigma\!\left(\frac{|\Delta z_{ij,\text{ps}}| - 0.75}{0.15}\right)\cdot \exp\!\left(-\frac{(\Delta z_{ij,\text{MM}}^{(0)})^2}{2(0.55)^2}\right)\cdot (1 + 2\,\mathbb{I}[p_i = p_j]),$$
added *on top of* un-gated `L_OMD` (`line 330`), plus deterministic PC1 quantile packing when `uniq_prompt_ratio > 0.85`.

1. **FATAL FLAW 4.1 — Unconditional Student-Hesitancy Gaussian $\exp(-(\Delta z_{\text{MM}}^{(0)})^2 / 0.605)$ Destroys `ZS_Overconfident_Blindspot` & `Prompt_Mismatch_Risk` Rescues**:
   Check `exp3c_blindspot_and_defect_subsets.csv` — the exact subsets where Teacher `y_pseudo` dominates Zero-Shot `y_MM` most dramatically:
   - Row 7 (`AGHI-QA Prompt_Mismatch_Risk`, $n=160$): ZS SRCC = **`0.1649`** vs. Teacher = **`0.5195` (`+0.3547` gain!)**, with `Signed_Z_Bias_ZS = -0.728` vs. Teacher `-0.190`.
   - Row 18 (`Q-Eval Severe_VLM_Defects`, $n=98$): ZS SRCC = **`0.2449`** vs. Teacher = **`0.4172` (`+0.1723` gain!)**.
   - Rows 3, 9, 15 (`ZS_Overconfident_Blindspot`): Q-Former assigns **overconfident positive z-scores** (`Signed_Z_Bias_ZS = +0.337` to `+0.552`, individual blindspot images at $+0.8\sigma$ to $+1.5\sigma$) to anatomically deformed/defective images where the VLM teacher assigns strongly negative z-scores (`Signed_Z_Bias_Teacher = -0.538` to `-0.757`)!
   - **Plug a canonical blindspot pair into `D1-P4` Eq. (9)**: Suppose image $i$ has extra/deformed limbs that Q-Former misses ($z_{i,\text{MM}}^{(0)} = +1.0, z_{i,\text{ps}} = -0.8$) and image $j$ is a normal portrait ($z_{j,\text{MM}}^{(0)} = -0.1, z_{j,\text{ps}} = +0.5$). Here $|\Delta z_{ij,\text{ps}}| = 1.30$ (`1.18x` teacher margin dominance over $|\Delta z_{ij,\text{MM}}^{(0)}| = 1.10$!). Yet `D1-P4`'s unconditional Gaussian factor evaluates:
     $$\exp\!\left(-\frac{(1.10)^2}{2(0.55)^2}\right) = \exp(-2.0) = \mathbf{0.1353} \quad (\text{and for } |\Delta z_{ij,\text{MM}}^{(0)}| = 1.50,\; \exp(-3.72) = \mathbf{0.0243}!).$$
     **`D1-P4` throws away `86.5%` to `97.6%` of the rescue gradient on the exact `ZS_Overconfident_Blindspot` pairs where Q-Former is confidently wrong!**
2. **Flaw 4.2 — Effective Sample-Size Starvation (~7% Active Pairs) While `L_OMD` Leaks 100% of `RISK` & `Catastrophic` Outliers**:
   For standardized bivariate normal scores $(z_{\text{MM}}^{(0)}, z_{\text{ps}})$ with correlation $r_0 \in [0.56, 0.78]$, the joint event $\{|\Delta z_{\text{ps}}| > 0.75\} \cap \{|\Delta z_{\text{MM}}^{(0)}| < 0.55\}$ has probability **only `0.06–0.09`** (~`120–180` pairs out of `2,016` in $B=64$), giving noisy finite-batch gradients. Even worse, in `SpecOMD-ProjQ` (`line 330`), `L_OMD` runs **in parallel at full weight `1.0` with zero outlier/risk gating**! Thus `Catastrophic (|Δz| > 1.2)` pairs (`0.00%` rescued in `exp2c`!) and `RISK` pairs still corrupt $\mathbf{Q}$ unhindered via `1 - r_mm`!
3. **Flaw 4.3 — PC1 of Concatenated `[t_prompt, v_qformer]` (`line 252`) Confounds Topic With Generator Style**:
   Because text embeddings vary strongly across subject matter (portraits vs. landscapes vs. objects), PC1 of `[t_prompt, v_qformer]` stratifies by **semantic topic** rather than **generator artifact profile**.
4. **Exact Mathematical Fix**:
   - Replace the unconditional $|\Delta z_{\text{MM}}^{(0)}|$ Gaussian cutoff with **relative teacher-margin dominance** $\sigma\!\left(\frac{|\Delta z_{ij,\text{ps}}| - \eta_{\text{dom}}|\Delta z_{ij,\text{MM}}^{(0)}|}{\tau_m}\right)$ ($\eta_{\text{dom}} \approx 1.10$, matching `Exp 2C`'s `1.16x–1.27x` `RESCUE/RISK` ratio *even when $|\Delta z_{\text{MM}}^{(0)}|$ is large on blindspots*!) combined with a **Huber/outlier cap** $|\tilde{z}_i - \tilde{z}_{\text{ps},i}| \le \tau_{\text{out}}$ (`1.35σ`, relaxed when VLM defect gate $w_{i,\text{def}}$ is high) applied **inside `L_OMD` as well**.
   - Stratify singleton batches on **prompt-residualized visual features** $\mathbf{v}_i^\perp = \mathbf{v}_i - \mathbf{P}_{\text{prompt}}\mathbf{v}_i$ (`D3-P5`) to isolate pure generator style without topic confounding.

---

### 2.5 Audit of `D1-P5`: Variance-Restored James-Stein Readout (`P5a`) & `SpecNTK-1Step` (`P5b`) — **Verdict: `MODIFY P5a` / `REJECT P5b`**

1. **EMPIRICAL FALSIFICATION OF `D1-P5b` (`SpecNTK-1Step`, Eq. 13, lines 313–320) — `REJECT`**:
   Debater 1 claims 1-step linearized ridge regression in `B x B` Gram space (`Eq. 13`) achieves *"within `0.0015` SRCC of 20-step `SpecOMD-ProjQ` at `6x` lower latency"* (`line 318`). **Both claims are provably false**:
   - **Direct Empirical Refutation in `exp1c_rank_k_and_ntk_projection.csv` (rows 38–47)**: Exact Step-0 Jacobian NTK gradient flow (`NTK_GradientFlow_Tau`) was **already benchmarked** on `AGIQA-20K [Canonical-GenSorted]`! Starting from ZS `0.7609` (row 38), **every single $\tau > 0$ monotonically degrades SRCC**: `0.7586` ($\tau=0.1$, row 39), `0.7568` ($\tau=0.25$, row 40), `0.7536` ($\tau=0.5$, row 41), `0.7461` ($\tau=1.0$, row 42), `0.7318` ($\tau=5.0$, row 45), down to `0.7068` (row 47)! Even on `Shuffled-IID` (`rows 15–20`), 1-step NTK peaks at `0.7667` vs. `0.7730` for 20-step live Q-Former adaptation — because `Exp 3A` (`rows 28–29`) proved that **frozen Step-0 cross-attention cannot re-steer queries onto OOD defect patches**!
   - **Latency Arithmetic Error (`3.2x` Slower, Not `6x` Faster!)**: Forming $\mathbf{J}_0 = \nabla_{\mathbf{Q}}\hat{\mathbf{y}}_{b,0} \in \mathbb{R}^{64 \times 24576}$ requires **$B = 64$ separate backward / vector-Jacobian passes** through 12 BERT layers (one per output scalar $\hat{y}_{i,0}$), whereas $S = 20$ TTA steps require only **$20$ scalar-loss backward passes**! Thus `SpecNTK-1Step` costs **$64 / 20 = 3.2\times$ MORE backward compute** while sacrificing nonlinear cross-attention steering!
2. **Two Statistical Bugs in `D1-P5a` (Variance-Restored JS Readout, Eq. 11–12, lines 295–311) — `MODIFY WITH FIX`**:
   - **Bug 5.1 — Degenerate Unit-Z-Score Kurtosis Indicator in Eq. (12)**: Look at $\psi_{b,\text{pair}}$ (`line 307`):
     $$\psi_{b,\text{pair}} = 1 - 0.75\,\gamma_b^{\text{exact}}\,\mathbb{I}\!\left[\overline{|\Delta z_{\text{MM}}^{(s)}|}_{\text{same-}p} > \overline{|\Delta z_{\text{ps}}|}_{\text{same-}p}\right].$$
     Look closely: **both** $z_{\text{MM}}^{(s)}$ and $z_{\text{ps}}$ were **already standardized to unit variance ($\sigma = 1$)** across the batch! For any unit-variance Gaussian $Z \sim \mathcal{N}(0,1)$, $\mathbb{E}[|Z_1 - Z_2|] = \frac{2}{\sqrt{\pi}} \approx \mathbf{1.12838}$ identically! Comparing $\overline{|\Delta z_{\text{MM}}^{(s)}|}$ against $\overline{|\Delta z_{\text{ps}}|}$ after unit-variance standardization does **NOT** compare intra-prompt signal sharpness unless prompt-group means differ — on `HPDv2` (`32` pairs/batch), it largely compares **empirical tail kurtosis** around `1.128`, jumping discontinuously between `1.0` and `0.25` on finite-sample noise! Moreover, dividing $(1 - r_{b,0})$ by `0.40` (`line 309`) is visibly post-hoc tuned to $\{0.223, 0.382, 0.437\}$.
   - **Bug 5.2 — Per-Batch Variance Matching (`line 299`) Injects $\pm 9\%\text{--}18\%$ Scale Jitter on Tail Batches**: Rescaling $y_{\text{ps}}$ to batch $(\mu_b^{(S)}, \sigma_b^{(S)})$ per $B=64$ batch (and tail batches of size `40` on `AGIQA-20K` [`1320 mod 64 = 40`] or `32` on `800`-sample sets [`800 mod 64 = 32`]) injects $\text{SE}(\hat{\sigma}_b)/\sigma \approx \frac{1}{\sqrt{2(B-1)}} \in [9\%, 13\%]$ random batch-scale noise across batches!
   - **Fix for `P5a`**: Perform variance/quantile matching at **evaluation-pool / running-EMA level** (`Calib-TriPrior`), replace the discontinuous unit-z indicator with **continuous tie/intra-prompt reliability** (comparing raw intra-prompt Student vs. Teacher separation relative to pool $\sigma$, plus tie-margin protection $|\Delta y_{\text{ps}}| = 0$ on `HPDv2`), and compute $\beta$ via closed-form error-covariance (`Minimax-Cert`) rather than magic constant `0.40`.

---

## 3. Rigorous Mathematical & Empirical Critique of Debater 2 (`D2-P1` through `D2-P5`)

### 3.1 Audit of `D2-P1`: Norm-Preserving $SO(12)$ Readout Rotation + Query-Simplex Attention (`+98` Post-QF Params) — **Verdict: `REJECT`**
Debater 2 (`lines 48–78`) lowers `lr_Q` by `3.3x` (`1e-3 -> 3e-4`, `line 54`) and introduces **98 post-Q-Former parameters per batch** right in front of `MLP_IQA`: 32 query-pooling logits $\boldsymbol{\alpha} \in \mathbb{R}^{32}$ (`Eq. 57`) and 66 skew-symmetric entries $\mathbf{M} \in \mathbb{R}^{12 \times 12}$ parameterizing a Cayley rotation $\mathbf{R}(\mathbf{A}) \in SO(12)$ in the subspace $\mathbf{U}_{12} = [\mathbf{u}_{\text{read}}, \mathbf{V}_{11}]$ spanned by the Step-0 MLP gradient and top-11 batch PCA eigenvectors (`Eq. 65–70`).

#### Theorem 2 (Complete Bypass of Q-Former's Semantic Bottleneck & $\mathbb{S}^{11}$ Directional Overfitting to Teacher Error)
1. **Identically Zero Regularization Gradients on All 98 Post-Q-Former Parameters**:
   Trace the computation graph of `StandaloneLightweightQFormer`:
   - $\mathcal{L}_{\text{Desc}}^{(10)}$ taps intermediate hidden states $\mathbf{H}^{(10)}$ at **BERT Layer 10**.
   - $\mathcal{L}_{\text{XAttn}}$ (`D2-P3`) taps cross-attention maps at **BERT Layers 2, 4, 10**.
   - $\mathcal{L}_{\text{Tether}}$ (`D2-P5`, `Eq. 214`) taps `text_proj` applied to unweighted mean-pooled Layer-12 queries $\bar{\mathbf{h}}_i = \frac{1}{32}\sum_m \mathbf{H}_{i,m}^{(12)}$ **before** $\boldsymbol{\alpha}$-pooling (`Eq. 58`) and **before** `SO(12)` rotation (`Eq. 70`)!
   Therefore, for every batch and every step $s \ge 0$:
   $$\nabla_{\mathbf{M}}\mathcal{L}_{\text{Desc}}^{(10)} \equiv \mathbf{0}, \qquad \nabla_{\mathbf{M}}\mathcal{L}_{\text{XAttn}} \equiv \mathbf{0}, \qquad \nabla_{\mathbf{M}}\mathcal{L}_{\text{Tether}} \equiv \mathbf{0}, \qquad \nabla_{\boldsymbol{\alpha}}\mathcal{L}_{\text{Desc}}^{(10)} \equiv \mathbf{0}!$$
   **100% of the data gradient updating $(\mathbf{M}, \boldsymbol{\alpha})$ comes exclusively from the noisy scalar pseudo-label $y_{\text{pseudo}}$** (`SRCC = 0.3336` on `Q-Eval`, `0.5445` on `AGHI-QA`, `0.6675` on `AGIQA-20K`) with **zero semantic manifold supervision**!
2. **Why $SO(12)$ Euclidean Norm Preservation Does NOT Prevent Rank Overfitting (`Term III`)**:
   Debater 2 claims (`line 74`) that because $\|\mathbf{h}_{i,\text{rot}} - \bar{\boldsymbol{\mu}}_{\text{ln}}^{(0)}\|_2$ is invariant, `SO(12)` *"cannot inflate feature norms to overfit MSE."* That only bounds **norm scaling** (`Term II`), which `L_Prior-Dec` already removed! What governs **rank correlation (`Term III`)** is the **direction** of the readout vector. Linearizing $f_{\text{MLP}}$ around $\bar{\boldsymbol{\mu}}_{\text{ln}}^{(0)}$:
   $$\hat{y}_i(\mathbf{A}) \approx f_{\text{MLP}}(\bar{\boldsymbol{\mu}}_{\text{ln}}^{(0)}) + \|\mathbf{g}_{\text{MLP}}\|_2 \, \langle \mathbf{R}(\mathbf{A})^\top \mathbf{u}_{\text{read}},\, \mathbf{h}_{i,\text{ln}}^{(0)} - \bar{\boldsymbol{\mu}}_{\text{ln}}^{(0)} \rangle.$$
   Because $SO(12)$ acts transitively on the unit sphere $\mathbb{S}^{11} \subset \text{span}(\mathbf{U}_{12})$, varying $\mathbf{A} \in \mathfrak{so}(12)$ rotates the effective linear readout direction $\mathbf{w}_{\text{eff}}(\mathbf{A}) = \mathbf{R}(\mathbf{A})^\top \mathbf{u}_{\text{read}}$ to **any unit vector in the top-11 PCA subspace of the 64-sample batch**! Maximizing sample Pearson correlation on $B=64$ samples over $\mathbb{S}^{11}$ (`11` unconstrained directional degrees of freedom + `31` query-simplex degrees of freedom = `42` effective readout DoF for `64` scalar targets!) is ** textbook Canonical Correlation / OLS overfitting onto the top-11 principal components of batch features** — fitting teacher error $\boldsymbol{\eta}$ directly while starving actual cross-attention adaptation (`lr_Q = 3e-4`)!
3. **Direct Empirical Falsification in `exp3a_pre_vs_post_cross_attn_summary.csv`**:
   Adapting low-rank post-Q-Former subspace parameters directly in front of `MLP_IQA` under `Full_4Loss` was **already tested** (`03_PostQF_LinearRank16_lr1e-3` & `lr5e-3`) and caused **catastrophic rank collapse** across OOD benchmarks because `L_Desc10` cannot regularize post-Q-Former parameters:
   - `AGIQA-20K` (`Full_4Loss, lr=1e-3`, `exp3a` row 26): **`0.7609 -> 0.5293` (`-0.2316` SRCC crash!)**; `lr=5e-3` (row 27): **`0.3397` (`-0.4212` crash!)**.
   - `Q-Eval` (`Full_4Loss, lr=1e-3`, `exp3a` row 40): **`0.3742 -> 0.3236` (`-0.0506` SRCC crash!)**.
   - `AGHI-QA` (`Full_4Loss, lr=5e-3`, `exp3a` row 13): **`0.5253 -> 0.4869` (`-0.0384` SRCC crash!)**.
4. **Cross-Batch Incomparability Violation**:
   Because $\mathbf{U}_{12}$ and $\bar{\boldsymbol{\mu}}_{\text{ln}}^{(0)}$ are fit via PCA **independently on each test batch** (`lines 65, 69`), two identical images placed in different batches are scored by **different rotated readout functions** $f_{\text{MLP}} \circ \mathbf{R}_{b_1} \neq f_{\text{MLP}} \circ \mathbf{R}_{b_2}$, corrupting dataset-wide SRCC/PLCC!

---

### 3.2 Audit of `D2-P2`: Aspect-Partitioned $4\times 8$ Block-Query Q-Former — **Verdict: `REJECT`**
1. **Out-of-Scope Stage-1 Retraining (`+645K` New Readout Weights)**: `D2-P2` (`lines 81–120, 265`) requires retraining Q-Former and a new `3072 -> 208 -> 1` gated-residual head from scratch on `EvalMI-50K`. It cannot be applied zero-retrain to our Stage-1 `best_of_all_v2_seed42` checkpoint.
2. **Psychophysically Flawed Orthogonality Penalty (`Eq. 99`)**: Penalizing $\sum_{k<m}\|\bar{\mathbf{h}}_k^{(12)\top}\bar{\mathbf{h}}_m^{(12)}\|_2^2 \to 0$ forces the embeddings of `Technical Quality`, `Aesthetics`, `Naturalness`, and `Generated Defects` to be **mutually orthogonal** (`cosine = 0`). In real AIGI human perception, sharp high-aesthetic images systematically exhibit higher naturalness and fewer rendering defects; forcing strict orthogonality forces 3 of the 4 query blocks to project out the dominant shared general-quality factor!

---

### 3.3 Audit of `D2-P3`: Disagreement-Gated `[CLS]`-Sink Suppression & Layer-10 Entropy Floor (`H_min = 1.50` Nats) — **Verdict: `REJECT`**

1. **SMOKING-GUN NUMERICAL BUG (`8.5x` Miscalibration of $\tau_{\text{ID}} = 0.22$ Renders $\omega_i \approx 0$ Across Datasets!)**:
   Look at `D2-P3` Eq. (135–138):
   $$d_{i,\text{AE50}}^{(0)} = \frac{1}{4}\sum_{k=1}^4 \left(1 - \cos(\hat{\mathbf{z}}_{i,k}^{(10)}(\mathbf{Q}_0),\, \mathbf{z}_{i,k}^{\text{VLM}})\right), \qquad \text{with claimed ID baseline } \tau_{\text{ID}} = \mathbf{0.22} \text{ (`line 138`)}.$$
   That quantity $d_{i,\text{AE50}}^{(0)}$ is **literally `loss_Desc10` at Step 0**! Compare Debater 2's hardcoded $\tau_{\text{ID}} = 0.22$ against the **actual measured Step-0 `loss_Desc10` values** in `exp4a_oracle_gradient_cosines_summary.csv`:
   - `EvalMI-Val` (`exp4a` row 2): **`0.0260`** (Debater 2 is off by **$8.46\times$**!)
   - `HPDv2` (`exp4a` row 47): **`0.0939 < 0.22`** $\implies \text{clip}((0.0939 - 0.22)/0.20, 0, 1) = \mathbf{0.000}$!
   - `Q-Eval` (`exp4a` row 27): **`0.1820 < 0.22`** $\implies \text{clip}((0.1820 - 0.22)/0.20, 0, 1) = \mathbf{0.000}$!
   - `AGHI-QA` (`exp4a` row 37): **`0.1904 < 0.22`** $\implies \text{clip}((0.1904 - 0.22)/0.20, 0, 1) = \mathbf{0.000}$!
   - `AGIQA-20K` (`exp4a` row 12): **`0.2378`** $\implies \text{clip}((0.2378 - 0.22)/0.20, 0, 1) = \mathbf{0.089}$!
   **On `HPDv2`, `Q-Eval`, and `AGHI-QA`, the mean `d_AE50^(0)` is strictly below `0.22`, making `D2-P3`'s AE50 disagreement gate dead-on-arrival and falsifying D2's predicted entropy shift (`line 152`)!**
2. **Physical Destruction of Localized Defect Detection on Minimalist / Portrait Images (`AGHI-QA`)**:
   Check `exp3b_per_layer_cross_attn.csv` rows 9–14 (`AGHI-QA` human portraits):
   - Layers 0–8 **already** maintain broad spatial entropy (`2.36–2.65` nats, `CLS_Mass = 0.011–0.056`).
   - At **Layer 10** (`row 14`), `CLS_Mass` is **only `0.0246` (`2.46%`)** — meaning **`97.54%` of Layer-10 attention is ALREADY on spatial image patches**, NOT stuck on `[CLS]`! Why is Layer-10 entropy `0.762` nats (`~2.1` effective patches per query)? Because Layer 10 is the **4-aspect diagnostic readout layer** that zooms tightly onto localized anatomical defects (warped fingers, asymmetric pupils, distorted teeth)!
   - On `AGHI-QA` studio/bokeh portraits where the human face/hands occupy `<15` of the `256` ViT patches (`16x16` grid) and `>200` patches are uniform background, `D2-P3` Eq. (148) simultaneously forces:
     1. Mean spatial entropy $H(\tilde{\mathbf{p}}_{i,10}) \ge 1.50$ nats, AND
     2. Query-orthogonality $\|\tilde{\mathbf{P}}_{i,10}\tilde{\mathbf{P}}_{i,10}^\top - \mathbf{I}_{32}\|_F^2 \to 0$ — which mathematically requires **32 queries to attend to 32 mutually disjoint patch subsets**!
     When a portrait only has ~12 foreground defect-relevant patches, forcing 32 disjoint patch distributions **pushes more than half of Q-Former's queries onto blank background patches**, diluting localized defect signal with background noise!
3. **Dead-Code Variable & 10 Unvalidated Thresholds**:
   `D2-P3` defines salient patch prior $\mathbf{q}_{i,\text{sal}}$ with temperature $\tau_{\text{sal}} = 0.25$ in `line 146` and **never uses $\mathbf{q}_{i,\text{sal}}$ anywhere in Eq. (148)**! Meanwhile, it injects **10 arbitrary constants** (`0.50, 0.25, 0.22, 0.20, 0.08, 0.25, 1.50, 0.02, 0.25, 0.50`) with zero source-validation derivation.

---

### 3.4 Audit of `D2-P4`: Self-Bootstrapped Visual-AE50 Gallery kNN Bridge — **Verdict: `REJECT`**
Debater 2 (`lines 162–200`) queries the 3,000-image `EvalMI` gallery at **every TTA step $s$** using live visual predictions $\hat{\mathbf{z}}_{i,k}^{(10)}(\mathbf{Q}^{(s)})$ (`Eq. 176`), injects $y_{i,\text{v-ret}}^{(s)}$ (`weight 0.10–0.40`) into `CleanMetaNet` every step (`Eq. 182`), substitutes source-gallery prototypes into `L_Desc10` when VLM gallery cosine $< 0.65$ (`Eq. 186`), and adds `25%` of $y_{i,\text{v-ret}}^{(S)}$ to the post-TTA blend (`Eq. 190`).

1. **Direct Empirical Falsification #1 — Even Clean VLM AE-50 Gallery kNN Has Dismal OOD SRCC (`0.247–0.463`)**:
   Look at `step1_calibration_mse_vs_srcc_audit.csv` (`2_y_ret_AE50_Gated`) and `exp4c_ypseudo_decomposition_audit.csv` (`T3_Only_y_ret_AE50_Pure`, rows 50–55):
   - Even using **clean VLM text AE-50 embeddings** (zero visual domain shift!), 3K `EvalMI` gallery kNN achieves **`0.2468` SRCC on `Q-Eval`** (`step1` row 39, `-0.1274` below ZS!), **`0.2730` on `AGHI-QA`** (`row 32`, `-0.2523` below ZS!), **`0.3476` on `HPDv2`** (`row 25`), and **`0.4629` on `AGIQA-20K`** (`row 18`), with severe kNN regression-to-the-mean (`pred_std = 0.021–0.056`, **`4x–10x` variance collapse**!).
   - In `exp4c` row 55, adapting Q-Former toward `T3_Only_y_ret_AE50_Pure` **crashes `AGIQA-20K` from `0.7609` down to `0.6595` (`-0.1014` SRCC!)**.
   - At Step 0 on OOD datasets, visual $\hat{\mathbf{z}}_{i,k}^{(10)}(\mathbf{Q}_0)$ has **`0.182–0.238` cosine error** (`7x–9x` worse than ID `0.0260`) *and* suffers from the exact visual blindspots we are trying to cure! Feeding `τ_ret = 0.04` visual kNN scores into `CleanMetaNet.prior_head` (`Eq. 182`, out-of-distribution for `CleanMetaNet`'s training inputs) and mixing `25%` of compressed $y_{\text{v-ret}}^{(S)}$ into `y_final` (`Eq. 190`) injects massive source-gallery bias and rank noise!
2. **Direct Empirical Falsification #2 — Per-Step Target Updating Triggers Self-Confirmation Drift (`exp_dynamic_metanet_per_step_summary.csv`)**:
   Inspect `exp_dynamic_metanet_per_step_summary.csv` (rows 1–31):
   - Under `Full_4Loss` (`rows 2–7, 12–17, 22–27`), live per-step target updating produces **negative target drift** on `EvalMI-Val` (`-0.0057`, row 3) and `AGIQA-20K` (`-0.0040`, row 23) with near-zero end-to-end gain (`+0.00003` to `+0.00018`).
   - Whenever regularizers are relaxed so $\mathbf{Q}^{(s)}$ moves substantially (`Only_PriorMSE`, `rows 8–11, 28–31`), live feedback triggers **severe confirmation-bias collapse**: on `AGIQA-20K` (`row 29`, `V1_Live_Detached_Both`), `live_ypseudo` **drops `-0.0299` SRCC (`0.6675 -> 0.6376`)**, dragging student `pure_s25` down **`-0.0122` SRCC (`0.7321 -> 0.7199`, and `0.7180` in `V4` row 30)**! Updating $y_{\text{v-ret}}^{(s)}$ from $\hat{\mathbf{z}}^{(10)}(\mathbf{Q}^{(s)})$ creates the exact same closed-loop echo chamber: if $\mathbf{Q}^{(s)}$ drifts toward a wrong `EvalMI` cluster at Step 1, $y_{\text{v-ret}}^{(s)}$ shifts toward that cluster's MOS at Step 2, reinforcing the mistake!
3. **Novel-Defect Erasure in `L_Desc-Co` (`Eq. 186`)**:
   Whenever an OOD image contains a novel generator artifact absent from the 3,000 `EvalMI` gallery images, VLM-to-gallery similarity $c_{i,k}^{\text{VLM}}$ drops below `0.65`, so `Eq. (185)` sets $m_{i,k}^{\text{VLM}} < 1$ and **replaces the VLM's novel defect description with `EvalMI` gallery prototype $\bar{\mathbf{g}}_{i,k}^{(0)}$** — erasing OOD defect supervision right when VLM guidance is most irreplaceable!

---

### 3.5 Audit of `D2-P5`: `L_Tether` + `L_Prior-Dec` + $\eta_{\mathcal{B}}$ OOD Gate + Query PCGrad — **Verdict: `MODIFY WITH FIX` (SALVAGE `L_Tether`, FIX `8.5x` GATE SELF-SHUTDOWN)**

1. **What Is Genuinely Valuable (`KEEP` / Salvage for Round 3)**:
   **Self-Visual Trajectory Tether `L_Tether`** (`Eq. 215`: $\frac{1}{B}\sum_{i=1}^B (1 - \mathbf{v}_i(\mathbf{Q})^\top \mathbf{v}_i^{(0)})$) is a clean, parameter-free replacement for `L_ITC`. At $s=0$, $\nabla_{\mathbf{Q}}\mathcal{L}_{\text{Tether}}(\mathbf{Q}_0) \equiv \mathbf{0}$ (zero Step-0 bias, unlike `L_ITC`'s `-0.244` cosine!), and on shared-prompt `HPDv2` pairs it anchors each image to **its own** initial embedding $\mathbf{v}_i^{(0)} \neq \mathbf{v}_j^{(0)}$, preserving intra-prompt visual discrimination!
2. **SMOKING-GUN SELF-FALSIFICATION — Hardcoded $\mu_{\text{ID}} = 0.19, \sigma_{\text{ID}} = 0.04$ (`Eq. 230`) Sets $\eta_{\mathcal{B}} = 0$ on 3 of 4 OOD Benchmarks!**:
   Look at `D2-P5` lines 229–230 & 237:
   $$\eta_{\mathcal{B}} = \text{clip}\!\left(\frac{\bar{d}_{\text{AE50}}^{(0)} - \mu_{\text{ID}}}{3\,\sigma_{\text{ID}}}, 0, 1\right), \quad \mu_{\text{ID}} = \mathbf{0.19},\; \sigma_{\text{ID}} = \mathbf{0.04}, \quad \alpha(\mathcal{B}) = 0.30\,\eta_{\mathcal{B}}.$$
   Substitute the **exact Step-0 `loss_Desc10` ($\equiv \bar{d}_{\text{AE50}}^{(0)}$) values** from `exp4a_oracle_gradient_cosines_summary.csv` into Debater 2's own equation:
   - `EvalMI-Val` (`0.0260`, row 2): $\text{clip}((0.0260 - 0.19)/0.12, 0, 1) = \mathbf{0.0000}$ ($\alpha = 0.000$).
   - **`HPDv2` (`0.0939`, row 47)**: $\text{clip}((0.0939 - 0.19)/0.12, 0, 1) = \mathbf{0.0000}$ ($\alpha = 0.000$) — **100% SHUT OFF!**
   - **`Q-Eval` (`0.1820`, row 27)**: $\text{clip}((0.1820 - 0.19)/0.12, 0, 1) = \mathbf{0.0000}$ ($\alpha = 0.000$) — **100% SHUT OFF!**
   - **`AGHI-QA` (`0.1904`, row 37)**: $\text{clip}((0.1904 - 0.19)/0.12, 0, 1) = \mathbf{0.0033}$ ($\alpha = \mathbf{0.001}$) — **99.7% SHUT OFF!**
   - `AGIQA-20K` (`0.2378`, row 12): $\text{clip}((0.2378 - 0.19)/0.12, 0, 1) = \mathbf{0.3983}$ ($\alpha = 0.119$).
   **Because Debater 2 guessed $\mu_{\text{ID}} = 0.19$ instead of reading `0.0260` from `exp4a` row 2, `D2-P5` literally zeroes out `L_Prior-Dec` AND zeroes out post-TTA blending on `HPDv2`, `Q-Eval`, and `AGHI-QA` — mathematically contradicting every OOD gain claimed in lines 240–242 and Table 263!**
3. **Three Additional Mathematical Flaws in `D2-P5`**:
   - **Unscaled `2(1 - PLCC)` Gradient Blowup (`Eq. 222`)**: Because $\nabla_{\hat{\mathbf{y}}_b}[1 - \text{PLCC}(\hat{\mathbf{y}}_b, \mathbf{y}_b^{\text{ps}})]$ scales inversely with $\sigma_b(\mathbf{Q})$ ($O(1/\sigma_b)$), omitting the variance factor $\sigma_{b,0}^2$ causes prior gradient norms to vary by $>2\times$ across datasets (`\sigma_{MM} = 0.075` on `Q-Eval` vs `0.128` on `AGIQA-3K`) and blow up if batch spread narrows!
   - **Un-Gated Scale-Inflated `L_Cos128` MSE Leak on ID (`Eq. 232`)**: Eq. (232) sets $\mathbf{g}_{\text{pri}} = \nabla_{\mathbf{Q}}(\eta_{\mathcal{B}}\mathcal{L}_{\text{Prior-Dec}} + \lambda_{\text{cos}}\mathcal{L}_{\text{Cos128}})$ — leaving **raw `1.62x–2.73x` scale-inflated `L_Cos128` MSE active even when $\eta_{\mathcal{B}} = 0$ on `EvalMI-Val`** (`cos_Cos128_vs_GTOracle_MSE = -0.4021` in `exp4a` row 6!), which degrades ID `EvalMI-Val`!
   - **Unbalanced PCGrad Preserves the `26.2x` Norm Clamp (`Eq. 233`)**: Without norm-balancing $\mathbf{g}_{\text{pri}}$ (`~0.0037`) against $\mathbf{g}_{\text{sem}}$ (`~0.0970`), `g_sem + g_pri_perp` remains `96%+` dominated by `L_Desc10`, leaving `AGHI-QA` and `Q-Eval` clamped!
4. **Exact Mathematical Fix**:
   Keep `L_Tether` ($\lambda_{\text{teth}} \approx 0.1\text{--}0.2$ inside $\mathbf{g}_{\text{sem}}$), fix the pool-level gate to true `EvalMI` scale ($\tau_{\text{ID}} = 0.038, \tau_{\text{OOD}} = 0.075$), scale Term III by $\sigma_{b,0}^2$ with `Calib-TriPrior` + `AsymRescue` outlier/risk gating, make `L_Cos128` scale-free and $\nu(\mathcal{E})$-gated, and use norm-balanced gradient combination + variance-matched post-TTA fusion.

---

## 4. Constructive Master Verdict Table (`KEEP / MODIFY WITH FIX / REJECT`)

| ID | Proposal Name | Verdict | Concise Justification & Exact Mathematical Fix Condition Required for Round-3 Consensus |
| :--- | :--- | :--- | :--- |
| **`D1-P1`** | `L_OMD` (Moment-Decoupled Prior) | **`MODIFY WITH FIX`** | **Keep** variance-scaled correlation $2\sigma_{b,0}^2(1 - r)$ and dropping Term-II spread compression. **Fix**: (1) Replace raw `y_pseudo` with variance/quantile-calibrated **`Calib-TriPrior`** ($y_{\text{ps}}^{\star}$) so `0.7514`-SRCC `y_cos_128D` enhances `z_mm` instead of being degraded toward `0.6675` `y_pseudo`; (2) affine-align $\mu_{\text{ps}}$ to pool $(\mu_{0,\text{pool}}, \sigma_{0,\text{pool}})$ with Huber cap $\ell_{\delta_\mu}$ and exact/near-exact prompt gate ($\cos > 0.95$) to prevent cross-batch offset steps. |
| **`D1-P2`** | `SpecProx-Q` ($\mathbf{Q}_0$-Proximal Optimizer) | **`MODIFY WITH FIX`** | **Keep** exact $\mathbf{Q}_0$-centered proximal shrinkage $-\eta\lambda_Q(\mathbf{Q} - \mathbf{Q}_0)$ (eliminates origin drift). **Fix**: Replace 1-scalar global RMS (`v_glob`, which starves heterogeneous BERT query channels in 20 steps) with **dampened AdamW** ($\epsilon = 10^{-4}$ or per-token floor $\max(\hat{v}_{u,d}, 0.1\bar{v}_u)$), bounding noise amplification $\le 3.2\times$ without losing fast 20-step cross-attention convergence. |
| **`D1-P3`** | `Proj-L10` (Innovation Gate + Lexicographic PCGrad) | **`MODIFY WITH FIX`** | **Keep** `w_itc = 0` and Step-0 $\mathcal{L}_{0}^{\text{Desc}(10)}$ gating, moved to **pool/EMA level** ($\tau_{\text{ID}}=0.038, \tau_{\text{OOD}}=0.075$) so `HPDv2` (`0.0939`) doesn't jitter batch-to-batch around `0.088`. **Reject Eq. (8) orthogonal projection of $\mathbf{g}_{\text{sem}}$ onto $\mathbf{g}_{\text{omd}}^\perp$** (deletes noise brake when `cos_Prior_vs_GT < 0` on `57%–95%` of `A20K` batches, `exp4a` rows 12, 22, 24). **Fix**: Symmetric **norm-balanced coupling** $\nu(\mathcal{E})[\hat{\mathbf{g}}_{\text{prior}} + \rho_{\text{sem}}\hat{\mathbf{g}}_{\text{sem}}]$ ($\rho_{\text{sem}} \in [0.5, 0.7]$). |
| **`D1-P4`** | `DMA-Pack` (Asymmetric Pairwise + Quantile Pack) | **`MODIFY WITH FIX`** | **Keep** same-prompt pair bonus and deterministic singleton stratification. **Reject unconditional Gaussian $\exp(-(\Delta z_{\text{MM}}^{(0)})^2 / 0.605)$** (destroys `86.5%–97.6%` of `ZS_Overconfident_Blindspot` rescues, `exp3c` rows 3, 7, 9, 15, 18). **Fix**: Gate both pairwise & `L_OMD` residuals by **relative margin dominance** $\sigma((|\Delta z_{\text{ps}}| - 1.10|\Delta z_{\text{MM}}^{(0)}|)/\tau_m)$ + outlier Huber cap (`1.35σ`, relaxed under VLM defect flag $w_{\text{def}}$), and stratify singletons on **prompt-residualized visual features** (`D3-P5`). |
| **`D1-P5a`** | Variance-Restored JS Readout | **`MODIFY WITH FIX`** | **Keep** variance restoration ($\kappa^{-1}$ scaling) before blending. **Fix**: Standardize at **pool/EMA level** (prevents $\pm 9\%\text{--}13\%$ tail-batch scale noise), replace discontinuous unit-z kurtosis indicator $\mathbb{I}[\overline{|\Delta z_{\text{MM}}|} > \overline{|\Delta z_{\text{ps}}|}] $ (`Eq. 12`) and magic `0.40` with **closed-form error-covariance optimal $\beta^\star$** (`Minimax-Cert`) + `HPDv2` tie-margin gate $\mathbb{I}[|\Delta y_{\text{ps}}| > 0]$. |
| **`D1-P5b`** | `SpecNTK-1Step` (Closed-Form 1-Step Linear NTK) | **`REJECT`** | **Empirically falsified** in `exp1c` rows 38–47 (`AGIQA-20K` degrades monotonically `0.7609 -> 0.7318` because frozen Step-0 cross-attention cannot re-steer, `exp3a` rows 28–29) and requires **$B=64$ backward passes (`3.2x` slower than $S=20$ steps)**. |
| **`D2-P1`** | `SO(12) + Δ^31` (`+98` Post-QF Readout Params) | **`REJECT`** | **Mathematically & empirically falsified**: $\nabla_{\mathbf{M},\boldsymbol{\alpha}}\mathcal{L}_{\text{Desc}}^{(10)} \equiv \mathbf{0}$ (100% bypass of Layer-10 semantic bottleneck), $\mathbb{S}^{11}$ readout rotation + `Δ^31` (`42` DoF on $B=64$) memorizes teacher error (`exp3a` rows 13, 26, 40: **`-0.2316` SRCC crash on `A20K`**), and per-batch PCA breaks cross-batch score consistency. |
| **`D2-P2`** | $4\times 8$ Block-Aspect Skip Q-Former | **`REJECT`** | Requires full Stage-1 retraining (`+645K` params; violates zero-retrain Stage-2 scope), and Eq. (99) enforces false inter-aspect orthogonality (`cos = 0`) across naturally correlated human quality dimensions. |
| **`D2-P3`** | `[CLS]`-Sink & Layer-10 `H_min = 1.50` Nats | **`REJECT`** | **8.5× miscalibrated $\tau_{\text{ID}} = 0.22$** vs. actual `0.0260` (`exp4a` row 2); Layer-10 `CLS_Mass` is already `2.46%` (`97.5%` spatial, `exp3b` row 14); forcing `H >= 1.50` + `I_32` patch orthogonality pushes `>50%` of queries onto blank portrait backgrounds (`AGHI-QA`); contains unused variable $\mathbf{q}_{\text{sal}}$ and **10 magic constants**. |
| **`D2-P4`** | Live Visual-AE50 Gallery kNN Bridge | **`REJECT`** | **Empirically falsified**: even clean VLM AE-50 gallery kNN has `0.247–0.463` OOD SRCC (`step1` rows 18, 25, 32, 39; crashes `A20K` to `0.6595` in `exp4c` row 55); live in-loop target updates cause `-0.0299` confirmation-bias degradation (`exp_dynamic_metanet` row 29); `L_Desc-Co` (`Eq. 186`) overwrites novel OOD VLM defects with `EvalMI` prototypes. |
| **`D2-P5`** | `L_Tether` + `L_Prior-Dec` + $\eta_{\mathcal{B}}$ Gate + PCGrad | **`MODIFY WITH FIX`** | **Keep `L_Tether` (`Eq. 215`)** — exact zero Step-0 bias and preserves intra-prompt visual differences on `HPDv2`! **Fix**: Correct `8.5x` broken $\mu_{\text{ID}}=0.19$ (which set $\eta_{\mathcal{B}}=0.000\text{--}0.003$ on `HPDv2`, `Q-Eval`, `AGHI-QA`!), multiply Term III by $\sigma_{b,0}^2$, gate/scale-normalize `L_Cos128` so ID `EvalMI-Val` isn't corrupted, and norm-balance gradients. |

---

## 5. Skeptic's Clean Blueprint for Round-3 Unified Synthesis (Zero Parameter Bloat, Zero Magic-Threshold Leakage)
When we strip away the rejected components (`D1-P5b`, `D2-P1`, `D2-P2`, `D2-P3`, `D2-P4`) and combine the mathematically verified strengths of all three debaters, a remarkably clean, low-DoF architecture emerges for Round 3:
1. **Calibrated Teacher Target (`D3-P1 Calib-TriPrior` fixing `D1-P1`)**: Source-quantile/moment-align `S_holistic`, `y_ret_AE50`, and `y_cos_128D` onto the Student's pool scale so `0.7514`-SRCC `y_cos_128D` is unlocked without `2.7x` MSE scale toxicity.
2. **Batch Construction (`D3-P5` + `D1-P4` Packing)**: Group exact/near-exact shared prompts first; stratify remaining singletons along **prompt-residualized visual PC1** so `Term III` never mixes generator biases (Simpson's Paradox).
3. **In-Loop Objective (`D1-P1` + `D3-P2/P3` + `D2-P5 L_Tether`)**:
   - **Prior Branch**: Huber-capped prompt-coherent mean alignment (`Term I`) + variance-scaled Huber/asymmetric-dominance ranking (`Term III` + relative-margin `AsymRescue` gate that preserves `ZS_Overconfident_Blindspot` rescues while clipping `>1.35σ` outliers and shielding `RISK` pairs) + scale-free `L_Cos128` correlation.
   - **Semantic Branch**: $\mathcal{L}_{\text{Desc}}^{(10)} + \lambda_{\text{teth}}\mathcal{L}_{\text{Tether}}$ (`w_itc = 0`).
   - **Coupling & Optimizer**: Pool-level Step-0 $\mathcal{L}_{0}^{\text{Desc}(10)}$ innovation gate $\nu(\mathcal{E})$ ($\nu=0$ on ID `EvalMI-Val` $\implies$ **exact `0.8784` preservation**; $\nu=1$ on all OOD sets) + **symmetric norm-balanced gradient coupling** (eliminating `26.2x` `L_Desc10` swamping *without* deleting `L_Desc10`'s antiparallel noise shield) + **$\mathbf{Q}_0$-centered proximal dampened AdamW** (`0` extra parameters beyond `24,576` `Q`).
4. **Post-Loop Readout (`D3-P4 Minimax-Cert` + `D1-P5a` Pool Variance Matching)**: Pool-level variance-matched convex combination $\hat{y}_{\text{final}} = (1 - \beta^\star)\hat{y}_{\text{MM}}^{(S)} + \beta^\star \tilde{y}_{\text{ps}}^{\star}$, gated by $\nu(\mathcal{E})$, closed-form error-orthogonality $\beta^\star$, and `HPDv2` tie/intra-prompt sharpness protection.
