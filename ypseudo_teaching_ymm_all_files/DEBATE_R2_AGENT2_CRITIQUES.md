# ROUND 2 CROSS-CRITIQUE — DEBATER 2 (Cross-Attention, Q-Former Representation & Multi-Modal Subspace Architect)

**Author**: Debater 2 (Cross-Attention, Q-Former Representation & Multi-Modal Subspace Architect)  
**Targets Audited**:
- **Debater 1** (`DEBATE_R1_AGENT1_PROPOSALS.md` — Spectral NTK, Optimization & Batch-Geometry Theorist: `D1-P1`..`D1-P5`)
- **Debater 3** (`DEBATE_R1_AGENT3_PROPOSALS.md` — Statistical Calibration, Ranking & Game-Theoretic Skeptic: `D3-P1`..`D3-P5`)  
**Empirical Grounding**: Cross-checked line-by-line against the 37 diagnostic CSV tables in `/home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/` (strictly zero GPU/CUDA execution).

---

## 1. Macro-Architectural Audit: Why Pure Scalar-Output Surgery (`Debater 1` & `Debater 3`) Hits a Hard Representation Ceiling

Before auditing `D1-P1..P5` and `D3-P1..P5` individually, we highlight a **foundational architectural blindspot shared by every single proposal in both documents**:

> **Both Debater 1 and Debater 3 treat the 12-layer Q-Former, its 32 query tokens, its cross-attention heads, its `mean_pool` aggregator, its `MLP_IQA` readout, and its 4-aspect AE-50 heads as a sealed scalar black box $\mathbf{Q} \mapsto \hat{\mathbf{y}}_b(\mathbf{Q}) \in \mathbb{R}^B$. Neither agent modifies a single pooling weight, readout subspace coordinate, cross-attention sink, or Layer-10 visual-to-gallery retrieval link.**

The workspace CSVs prove quantitatively that pure scalar loss surgery on `y_MM` leaves **75%–85% of the Q-Former's extractable OOD quality signal locked behind four internal bottlenecks**:

1. **The `MLP_IQA(mean_pool)` Nullspace Bottleneck (`exp3b_linear_probe_info_gain.csv`, rows 2–9)**:
   - Even at **Step 0 (zero TTA updates)**, frozen Q-Former Layer-12 `mean_ln(h_mean)` $\in \mathbb{R}^{768}$ *already* achieves a 5-fold group-disjoint GT linear-probe SRCC of:
     - **`0.8336` on `AGIQA-20K`** vs. `MLP_IQA` **`0.7609`** (**`+0.0727` SRCC trapped in `MLP_IQA`'s nullspace!** row 4–5),
     - **`0.7664` on `AGHI-QA`** vs. `MLP_IQA` **`0.5253`** (**`+0.2411` SRCC trapped in `MLP_IQA`'s nullspace!** row 2–3),
     - **`0.5375` on `Q-Eval (800)`** (`0.6183` K-fold; `0.6263` on `Q-Eval-Sub`, rows 6–9) vs. `MLP_IQA` **`0.3742`** (**`+0.1633` to `+0.2441` SRCC trapped!**).
   - Moreover, under live `Full_4Loss` TTA on `AGIQA-20K` (row 5), `H20_LiveXAttn` linear-probe SRCC rises to **`0.8403`** and concatenating `[h_LN^(0), Δh_LN^(20)]` reaches **`0.8517`** (`Δh` alone predicts zero-shot GT error residuals at `0.570` SRCC on `AGIQA-20K`, `0.534` on `AGHI-QA`, and `0.448` on `Q-Eval-Sub`). Live cross-attention *already extracts* massive OOD defect signal, yet **forcing `Query_Only` to twist $\mathbf{h}^{(12)}$ into a frozen `MLP_IQA` readout funnel with $r_{\text{eff}}(\mathbf{J}_0) = 1.98\text{–}3.66$ (`exp1c_jacobian_spectrum_summary.csv`, rows 2, 16, 30) wastes >75% of that extracted representation**.
2. **Severe Layer-12 Query Token Collapse (`exp3b_cross_attention_shift.csv`, rows 2–9)**:
   - Under `mean_pool`, off-diagonal pairwise query cosine explodes from `0.253–0.293` at `Q_0` (`EffRank = 28.0–28.4`) and `0.473–0.499` at Layer 10 (`EffRank = 18.7–20.0`) to **`0.9719–0.9785` at Layer 12** (`32` tokens collapse onto virtually a single ray!). Scalar losses on `mean_pool` pass identical gradients to all 32 queries at the pooling boundary and cannot break this symmetry.
3. **The Layer-2 / Layer-4 `ViT [CLS]` Cross-Attention Sink (`exp3b_per_layer_cross_attn.csv`, rows 3–4, 15–16, 27–28)**:
   - At Step 0, Q-Former BERT Layer 2 dumps **`11.0%–12.5%`** and Layer 4 dumps **`17.0%–20.1%`** of total cross-attention onto global token `0` (`ViT [CLS]`), starving localized spatial defect patches `1..256`. Output-space scalar gradients attenuated through 8–10 BERT blocks shave off only `-0.0045` to `-0.0123` of Layer-4 `[CLS]` mass under `Full_4Loss` (`rows 10, 22, 34`), leaving ~90% of the sink intact.
4. **The Open-Loop Layer-10 Visual-AE50 Blindspot (`exp_dynamic_metanet_per_step_summary.csv`, rows 2–31)**:
   - At every TTA step $s$, Q-Former computes Layer-10 visual-grounded 4-aspect predictions $\hat{\mathbf{z}}^{(10)}(\mathbf{Q}^{(s)}) \in \mathbb{R}^{B \times 4 \times 50}$ via `SharedAttentionDescriptionHeads`, yet neither Debater 1 nor Debater 3 ever routes $\hat{\mathbf{z}}^{(10)}(\mathbf{Q}^{(s)})$ to query the **frozen 3,000-prototype ground-truth EvalMI gallery** $\mathcal{G}_{\text{AE50}}$.

---

## 2. Rigorous Critique of Debater 1 (`DEBATE_R1_AGENT1_PROPOSALS.md`)

### `D1-P1`: Orthogonalized Moment-Decoupled Teaching (`L_OMD`)
- **What Holds Up**: Deleting variance-matching Term II ($\sigma_b \to \sigma_{b,\text{ps}}$) and multiplying Pearson correlation distance $(1 - r_b)$ by $2\sigma_{b,0}^2$ (Eq. 2) cleanly preserves gradient scale invariance across datasets and aligns with `exp2b_counterfactual_summary.csv` row 23 (`C4_Within_Batch_ZScore_Plus_MM_Affine` on `AGIQA-20K`: Pure SRCC rises **`0.7609 -> 0.7818` [`+0.0209`]** vs. `0.7300` for raw MSE — a **`+0.0518` swing**).
- **Critical Flaw 1 — Catastrophic Inter-Batch Offset Cliff on Mixed-Repetition Datasets (`Q-Eval`, `HPDv2`)**:
  Look at Eq. (2) when combined with `D1-P4`'s `build_stratified_prompt_coherent_batches`:
  $$\mathcal{L}_{\text{offset}} = \gamma_b \big(\mu_b(\mathbf{Q}) - \mu_{b,\text{ps}}\big)^2 + (1 - \gamma_b)\big(\mu_b(\mathbf{Q}) - \mu_{b,0}\big)^2.$$
  `D1-P4` packs all repeated-prompt samples (`multi_idx`, where $\gamma_b \approx 1$) into the first batches and all unique-prompt samples (`single_idx`, where $\gamma_b = 0$) into the remaining batches. Look at $|\mu_{\text{ps}} - \mu_0|$ in `step1_calibration_mse_vs_srcc_audit.csv`:
  - **`Q-Eval`**: `24.6%` repeated prompts (`multi_idx` batches pulled toward $\mu_{\text{ps}} = 0.5174$) and `75.4%` singletons (`single_idx` batches anchored to $\mu_0 = 0.5315$, or on sub-batches differing by `0.05–0.12` MOS);
  - **`HPDv2 (800)`** (`rows 22, 28`): $\mu_0 = \mathbf{0.3239}$ vs. $\mu_{\text{ps}} = \mathbf{0.4197}$ (**`+0.0958` MOS shift!**);
  - **`AGIQA-3K`** (`rows 8, 14`): $\mu_0 = \mathbf{0.3730}$ vs. $\mu_{\text{ps}} = \mathbf{0.4498}$ (**`+0.0768` MOS shift!**);
  - **`AGIQA-20K`** (`rows 15, 21`): $\mu_0 = \mathbf{0.7521}$ vs. $\mu_{\text{ps}} = \mathbf{0.4365}$ (**`-0.3156` MOS shift!** — if *any* prompt repeats in an `AGIQA-20K` batch so $\gamma_b > 0$, that batch's mean is yanked downward by `-0.316 * \gamma_b` relative to singleton batches!).
  Thus, whenever a test stream mixes repeated prompts and singletons, Eq. (2) creates an **artificial inter-batch step-function cliff $\Delta\mu = \gamma_b(\mu_{\text{ps}} - \mu_0)$ across batches**, corrupting global dataset-wide SRCC and PLCC! Furthermore, un-clamped quadratic $(\mu_b - \mu_{b,\text{ps}})^2$ on `+0.096`-shifted `HPDv2` batches drives `MLP_IQA` Mode-1 saturation (`exp1c_singular_mode_semantics.csv`, `corr_batch_mean_shift = 0.9966`).
- **Critical Flaw 2 — The `loss_rank_cos` (`0.15 * L_rank(y_cos(Q), z_ps)`) Cross-Modal Distortion Trap**:
  In Eq. (2) and code line 106, `D1-P1` forces live `y_cos(Q)` (`cos(W_proj h_MM, W_proj h_prompt_cls)`) to rank-correlate with noisy `z_ps`. First, `y_cos` bypasses `MLP_IQA` entirely. Second, on same-prompt pairs (`HPDv2`, `AGHI-QA`), `h_prompt_cls` is **identical across pairs**, so pushing `cos(W_proj h_MM, W_proj h_prompt_cls)` toward noisy `z_ps` (`0.3336` SRCC on `Q-Eval`, `0.5445` on `AGHI-QA`) warps BLIP-2's 256D `text_proj` alignment manifold rather than teaching `MLP_IQA` visual defects (`exp4c_ypseudo_decomposition_audit.csv` rows 199, 325, 451 confirm `y_cos`-driven alignment degrades `Q-Eval`, `AGHI-QA`, and `HPDv2`).
- **Verdict**: **`MODIFY WITH FIX`** — Drop `0.15 * loss_rank_cos`; replace $\mu_{b,\text{ps}}$ with **student-centered inter-batch innovation** $\tilde{\mu}_{b,\text{ps}} = \mu_{b,0} + \text{clip}\big((\mu_{b,\text{ps}} - \bar{\mu}_{\text{ps}}) - (\mu_{b,0} - \bar{\mu}_0), -\delta, \delta\big)$ ($\delta = 0.05$, using causal running means $\bar{\mu}_{\text{ps}}, \bar{\mu}_0$) with Huber loss so multi-prompt and singleton batches live on the **exact same global MOS scale** $\bar{\mu}_0$!

---

### `D1-P2`: Spectral-Norm Proximal Query Optimizer (`SpecProx-Q`)
- **What Holds Up**: Replacing `AdamW`'s origin-centered decay ($-\eta\lambda\mathbf{Q}$, which pulls toward $\mathbf{0}$ instead of $\mathbf{Q}_0$) with $\mathbf{Q}_0$-anchored proximal contraction is mathematically principled and eliminates late-step drift away from pretrained queries.
- **Critical Flaw 1 — Empirical Falsification of the "$k^* = 12$ Signal Knee" on `AGHI-QA` (`exp1c_rank_k_and_ntk_projection.csv`, rows 74–79)**:
  Debater 1 asserts (Section 2.2) that *"Across all datasets, quality signal concentrates in the top $k^* \in [8, 12]$ Jacobian modes while modes $k > 12$ fit teacher noise,"* and sets heavy Tikhonov shrinkage $\lambda_{\text{Tik}} = 0.15 \|\mathbf{J}_0\|_F^2 / B$ to damp modes $k > 12$.
  **Direct CSV Falsification**: Look at `exp1c_rank_k_and_ntk_projection.csv` on **`AGHI-QA (800)`** (`Zero-Shot SRCC = 0.5253`):
  - `Truncated_SVD_Rank_k` at **$k = 8$**: Pure SRCC = **`0.5000` (`-0.0253` below Zero-Shot!)** (row 74)
  - `Truncated_SVD_Rank_k` at **$k = 12$** (Debater 1's exact $k^*$!): Pure SRCC = **`0.4909` (`-0.0344` CRASH below Zero-Shot!)** (row 75)
  - `Truncated_SVD_Rank_k` at **$k = 16$**: Pure SRCC = **`0.5174` (`-0.0079` below Zero-Shot!)** (row 76)
  - `Truncated_SVD_Rank_k` only turns positive at **$k = 32..64$** (`0.5333 -> 0.5445`, rows 77–79), whereas **nonlinear live Q-Former TTA reaches `0.5851`**!
  *Architectural Reason*: Modes $1..4$ capture coarse global luminance/prompt shift (`Mode-1 corr_batch_mean_shift = 0.997`), whereas fine-grained human anatomical defects (extra fingers, warped faces on `AGHI-QA`) live in **higher-index spatial cross-attention modes ($k \in [16, 48]$) AND step-evolving Jacobian rotations ($\mathbf{J}(\mathbf{Q}^{(s)}) \neq \mathbf{J}_0$)**! Heavy isotropic damping tuned to $k=12$ chokes `AGHI-QA` spatial defect re-extraction.
- **Critical Flaw 2 — Equation-vs-Code Contradiction (`Token-Wise` Eq. 4 vs. `Global Scalar` Line 153)**:
  In Eq. (4), Debater 1 writes token-wise RMS $v_m^{(s)}$ ($m \in \{1..32\}$), but in `SpecProxQueryOptimizer.step` (line 153) implements `mean_sq = g.pow(2).mean()` — a **single scalar over all 24,576 query parameters**! Because query norms vary across aspect groups (`Q10_OffDiagCos = 0.47`), a single scalar RMS starves weaker spatial-defect query tokens of early cross-attention re-steering velocity in $S=20$ steps.
- **Verdict**: **`MODIFY WITH FIX`** — Keep the $\mathbf{Q}_0$-anchored proximal update, fix code to **true per-query-token (or $4\times 8$ per-aspect-block) RMS** $v_m^{(s)}$, and reduce $\lambda_{\text{Tik}}$ by $5\times$ on high-OOD datasets ($\lambda_{\text{Tik}}(\mathcal{D}_0) = \lambda_{\max}(1 - 0.8\,\alpha_{\text{ood}})$) so modes $k \in [16, 48]$ remain mobile on `AGHI-QA` and `Q-Eval`.

---

### `D1-P3`: OOD-Adaptive Layer-10 Normal-Space Gradient Projection (`Proj-L10`)
- **What Holds Up**: Using Step-0 `loss_Desc10` ($\mathcal{D}_0$) as a zero-label OOD gate is empirically well-founded (`exp4a_oracle_gradient_cosines_summary.csv`).
- **Critical Mathematical Flaw 1 — INVERTED Projection Direction Gives Teacher Noise a 100% Free Pass (Eq. 8)**:
  Look closely at Eq. (8) in `DEBATE_R1_AGENT1_PROPOSALS.md`:
  $$\mathbf{g}_{\text{sem}}^{\perp} = \mathbf{g}_{\text{sem}} - \frac{\min(0, \langle \mathbf{g}_{\text{sem}}, \mathbf{g}_{\text{omd}}\rangle)}{\|\mathbf{g}_{\text{omd}}\|_2^2 + \varepsilon}\mathbf{g}_{\text{omd}}, \qquad \mathbf{g}_{\text{proj}} = \mathbf{g}_{\text{omd}} + \alpha_{\text{ood}}\mathbf{g}_{\text{sem}}^{\perp}.$$
  **This projects the cleaner 4-aspect semantic anchor $\mathbf{g}_{\text{sem}}$ orthogonal to the noisy scalar pseudo-label gradient $\mathbf{g}_{\text{omd}}$, leaving 100% of $\mathbf{g}_{\text{omd}}$ untouched!**
  Let $\mathbf{g}_{\text{omd}} = \mathbf{g}_{\text{true}} + \boldsymbol{\eta}_{\text{teacher}}$. By `step1_calibration_mse_vs_srcc_audit.csv`, `y_pseudo` has only `0.3336` SRCC on `Q-Eval`, `0.5445` on `AGHI-QA`, and `0.6675` on `AGIQA-20K` — meaning **45% to 67% of $\mathbf{g}_{\text{omd}}$'s energy is rank noise $\boldsymbol{\eta}_{\text{teacher}}$**! Whenever Layer-10 4-aspect visual-text grounding detects that $\boldsymbol{\eta}_{\text{teacher}}$ is pushing $\mathbf{Q}$ into a hallucinated rank swap ($\langle \mathbf{g}_{\text{sem}}, \boldsymbol{\eta}_{\text{teacher}} \rangle < 0$), Eq. (8) **deletes the component of $\mathbf{g}_{\text{sem}}$ parallel to $-\mathbf{g}_{\text{omd}}$**, mathematically forbidding `L_Desc10` from cancelling teacher noise along $\mathbf{g}_{\text{omd}}$! Look at `exp4c_ypseudo_decomposition_audit.csv` rows 91 vs. 97 (`AGIQA-20K`): `00_Full_4Loss` rescues `07_Only_PriorMSE` from `0.7311 -> 0.7720` (`+0.0409`) *precisely because* `L_Desc10` opposes noisy `L_Prior` components!
- **Critical Empirical Flaw 2 — Deleting `L_ITC` (`w_itc = 0`) Without a Multimodal Tether Hurts `AGIQA-3K` & `AGIQA-20K`**:
  Debater 1 sets `w_itc = 0` unconditionally. Yet in the 5-seed LOO audit (`master_existing_ablations_audit.csv`, rows 4 & 22: `02_LOO_NoITC`), dropping `L_ITC` **degrades `AGIQA-3K` (`0.8419 -> 0.8401`, Pure `0.8308 -> 0.8286`) and degrades `AGIQA-20K` (`0.7748 -> 0.7725`, Pure `0.7686 -> 0.7661`)**! Why? Look at `exp4a_oracle_gradient_cosines_summary.csv` rows 13–14 (`AGIQA-20K`, Steps 15 & 20): while `cos_ITC_vs_GTOracle` is negative at Step 1 (`-0.123`, due to static prompt-mismatch bias), it flips **strongly positive at Steps 15–20 (`+0.0865 -> +0.1251`)**, acting as a vital restoring spring in BLIP-2's `256D text_proj` space once $\mathbf{Q}^{(s)}$ drifts away from $\mathbf{Q}_0$! Deleting `L_ITC` into a vacuum loses this manifold spring; replacing `L_ITC` with our **Step-0 Visual-Multimodal Tether $\mathcal{L}_{\text{Tether}}(\mathbf{Q}) = 1 - \cos(\mathbf{u}_{\text{mm}}(\mathbf{Q}), \text{sg}[\mathbf{u}_{\text{mm}}(\mathbf{Q}_0)])$** (`D2-P5`) has **exact zero gradient at Step 0** ($\nabla_{\mathbf{Q}}\mathcal{L}_{\text{Tether}}|_{\mathbf{Q}_0} = \mathbf{0}$, eliminating the `-0.123` Step-1 conflict!) while preserving 100% of the Step 15–20 restoring spring!
- **Flaw 3 — Unaudited `AGIQA-3K` Thresholds**: `exp4a` only audited 5 datasets (omitting `AGIQA-3K`), and $\tau_{\text{OOD}} = 0.088$ sits right next to `HPDv2 = 0.0939`, throttling individual `HPDv2`/`AGIQA-3K` batches whose sample mean dips below `0.088`.
- **Verdict**: **`MODIFY WITH FIX`** — Replace one-sided `Proj(g_sem ⊥ g_omd)` with **Symmetric / Reliability-Weighted PCGrad** (projecting *both* conflicting gradients onto each other's normal planes weighted by $\alpha_{\text{ood}}$ vs. teacher noise), lower $\tau_{\text{OOD}}$ to `0.080`, and replace `w_itc = 0` with $\lambda_{\text{tether}}\mathcal{L}_{\text{Tether}}(\mathbf{Q})$.

---

### `D1-P4`: Disagreement-Margin Asymmetric Kernel & Stratified-Coherent Batch Packing (`DMA-Pack`)
- **What Holds Up**: The 2-parameter smooth `DMA` kernel ($w_{ij}^{\text{DMA}}$ with $\tau_t = 0.25, \tau_s = 0.50$, Eq. 9) is smooth, differentiable, and captures `Exp 2C`'s hesitant-student `RESCUE` vs. confident-student `RISK` asymmetry far more cleanly than Debater 3's 11-constant step function.
- **Critical Flaws**:
  1. **Offline Full-Corpus SVD Requirement**: `build_stratified_prompt_coherent_batches` runs `np.linalg.svd(F_c)` over the **entire test dataset $M$ upfront** (`1,320` on `AGIQA-20K`, `8,566` on `Q-Eval`), violating causal online/streaming episodic deployment ($B=64$ or bounded buffer $W=256$).
  2. **Triggers the `D1-P1` Inter-Batch Offset Cliff**: Separating all `multi_idx` batches ($\gamma_b \approx 1$) from all `single_idx` batches ($\gamma_b = 0$) induces a global mean discontinuity $|\mu_{\text{ps}} - \mu_0|$ across batches unless `D1-P1`'s offset target is centered on $\bar{\mu}_0$.
- **Verdict**: **`MODIFY WITH FIX`** — Keep the 2-parameter `DMA` kernel; execute hybrid prompt-group + PC1 singleton interleaving over a **causal bounded streaming window $W = 256$** (`4` episodes) and pair with centered offset $\tilde{\mu}_{b,\text{ps}}$ so `multi_idx` and `single_idx` episodes share identical global offset calibration.

---

### `D1-P5`: Variance-Preserving James-Stein Readout & 1-Step Spectral NTK (`SpecNTK-JS` / `SpecNTK-1Step`)
- **What Holds Up**: Decompressing $\hat{\mathbf{y}}_b^{(S)}$ back to $\hat{\sigma}_{b,\text{MM}}^{(0)}$ before blending (`Eq. 11`) directly neutralizes `Query_Only` dynamic-range compression, and gating $\beta_b^*$ by $\alpha_{\text{ood}}(\mathcal{D}_{b,0})$ prevents `EvalMI-Val` Step-0 blend loss (`0.8784 -> 0.8756`, `step1` row 7).
- **Critical Flaw — `SpecNTK-1Step` (Eq. 13) Is Blind to Nonlinear Cross-Attention Re-Extraction**:
  `SpecNTK-1Step` linearizes Q-Former around $\mathbf{Q}_0$ using frozen $\mathbf{J}_0$. Look at `exp1c_rank_k_and_ntk_projection.csv` row 88 (`AGHI-QA`, `NTK_1Step_Ridge_On_Q0` at $\lambda = 0.1$): Pure SRCC caps at **`0.5746`**, trailing nonlinear live Q-Former TTA (**`0.5851`**, `exp2b` row 2) by **`-0.0105`**, AND `exp3b_linear_probe_info_gain.csv` row 5 proves frozen cross-attention (`H20_FrozenXAttn4L = 0.8360`) trails live cross-attention (`H20_LiveXAttn = 0.8403`) because frozen $\mathbf{J}_0$ **cannot shift cross-attention off `ViT [CLS]` onto spatial defect patches** (`TV = 0.22–0.27`, `exp3b_cross_attention_shift.csv`). Also, Eq. (11)'s offset $\gamma_b \mu_{b,\text{ps}} + (1-\gamma_b)\mu_{b,\text{MM}}^{(S)}$ suffers the same mixed-batch cliff as `D1-P1` unless centered.
- **Verdict**: **`MODIFY WITH FIX` for `SpecNTK-JS` Readout** (center offset on $\bar{\mu}_0$) / **`REJECT` `SpecNTK-1Step`** as primary TTA (keep only as a diagnostic fast baseline).

---

## 3. Rigorous Critique of Debater 3 (`DEBATE_R1_AGENT3_PROPOSALS.md`)

### `D3-P1`: Rank-Preserving Tri-Branch Prior Calibration (`Calib-TriPrior`)
- **Critical Audit — Empirically Falsified Across Multiple CSVs (`step1` & `exp4c`)**:
  1. **Fact-Check Error #1 — Verbatim Sign Inversion in Section 1.1**:
     Debater 3 states that `y_cos_128D` has bias `+0.303` (`AGIQA-3K`), `+0.175` (`AGIQA-20K`), `+0.296` (`HPDv2`), `-0.265` (`AGHI-QA`), `-0.207` (`Q-Eval`). Inspecting `step1_calibration_mse_vs_srcc_audit.csv` (`rows 5, 12, 19, 26, 33, 40`, column `mean_bias = pred_mean - gt_mean`), the actual values are **`+0.0932` (`EvalMI`), `-0.2694` (`AGIQA-3K`), `-0.3532` (`AGIQA-20K`), `-0.3344` (`HPDv2`), `+0.2999` (`AGHI-QA`), and `+0.2033` (`Q-Eval`)** — Debater 3 inverted signs and misread columns!
  2. **Fact-Check Error #2 — Direct Empirical Falsification of Dominant `y_cos_128D` Weighting (`exp4c_ypseudo_decomposition_audit.csv`)**:
     `Calib-TriPrior` assigns `y_cos_128D` dominant weight $\pi_{\text{cos},i} = 0.55 - 0.30 d_i \in [0.25, 0.55]$ on the premise that `y_cos_128D` has the highest standalone SRCC. **`exp4c_ypseudo_decomposition_audit.csv` already tested `T4_Only_y_cos_128D` vs. `T1_Only_S_holistic` and `T3_Only_y_ret_AE50_Pure` and FALSIFIES this premise on 3 out of 4 OOD benchmarks**:
     - **`Q-Eval (800)`**: `T4_Only_y_cos_128D` (standalone SRCC `0.3700`) **CRASHES `y_MM` Pure SRCC from `0.3741 -> 0.3437` (`-0.0304`, row 199)** and Blend SRCC `0.3920 -> 0.3674` (`-0.0246`), whereas `T1_Only_S_holistic` (standalone SRCC only `0.2496`!) **BOOSTS Pure SRCC to `0.4102` (`+0.0361`, row 133)** and `T3_Only_y_ret_AE50_Pure` (`0.2468`) **BOOSTS Pure SRCC to `0.4087` (`+0.0346`, row 181)**!
     - **`AGHI-QA (800)`**: `T4_Only_y_cos_128D` (standalone SRCC `0.5226`) **DEGRADES Pure SRCC from `0.5252 -> 0.5194` (`-0.0058`, row 325; `-0.0085` shuffled, row 337)**, whereas `T1_Only_S_holistic` (`0.4672`) **BOOSTS Pure SRCC to `0.5755` (`+0.0503`, row 259)**!
     - **`HPDv2 (800)`**: `T4_Only_y_cos_128D` (`0.5813`) **CRASHES Pure SRCC from `0.7180 -> 0.6832` (`-0.0348`, row 451; `0.6932` under `Full_4Loss`, row 457)**, whereas `T1_Only_S_holistic` (`0.5783`) **BOOSTS Pure SRCC to `0.7495` (`+0.0316`, row 385)**! Moreover, on **`HPDv2-Full (3539)`** (`step1` rows 59 vs. 61), `y_cos_128D` (`SRCC = 0.5134, PLCC = 0.3987`) even loses in standalone SRCC to `S_holistic` (`0.5256, PLCC = 0.5146`) and locked `y_pseudo` (`0.5493`), and also trails locked `y_pseudo` on `AGIQA-3K` (`0.7694` vs. `0.7781`, row 12/14) and `AGHI-QA` (`0.5227` vs. `0.5445`, row 33/35)!
     - **Subspace Explanation (The Marginal-SRCC vs. Conditional-Innovation Paradox)**: `y_cos_128D` is Q-Former's *own* Step-0 prompt-alignment cosine — **collinear with the student's existing Step-0 prompt-semantic subspace** and blind to prompt-orthogonal visual defects (`PLCC = 0.399–0.607`). `S_holistic` and `y_ret_AE50`, though marginally noisier, provide **external VLM defect signal orthogonal to `y_MM(Q_0)`**, driving genuine spatial cross-attention re-extraction (`exp2b` `delta_s20_corr_true_signal = +0.526` on `Q-Eval`, `+0.546` on `AGHI-QA`)!
  3. **Mathematical Flaw #3 — $3.5\times\text{–}8.5\times$ Noise Amplification of `y_ret_AE50` + Unfixed `-0.315` Anchor Bias + Blom Pool Fragility**:
     In `step1_calibration_mse_vs_srcc_audit.csv` (`rows 4, 11, 18, 25, 32, 39`), `y_ret_AE50` has compressed `pred_std = 0.0143–0.0364` and noisy OOD SRCC (`0.2468` on `Q-Eval`, `0.2730` on `AGHI-QA`). Rescaling `y_ret_AE50` to $\sigma_{\text{anc}} \approx 0.11\text{–}0.13$ **inflates its kNN quantization noise variance by $12\times\text{–}70\times$ ($3.5\times\text{–}8.5\times$ in std)** before giving it weight $\pi_{\text{ret},i} = 0.20 + 0.50 d_i \in [0.20, 0.70]$! Meanwhile on `AGIQA-20K` (`rows 17–18`), $\mu_{\text{anc}} = \frac{1}{2}(0.4375 + 0.4368) = \mathbf{0.4371}$ vs. `gt_mean = 0.7517` (**leaving `-0.3146` bias completely unfixed!**), while Gaussian Blom $\Phi^{-1}$ warps left-skewed `AGIQA-20K` and bimodal `HPDv2` marginals and breaks down on streaming episodes $|\mathcal{E}| = 64$.
  4. **Misdiagnosis of `V1–V5` Dynamic MetaNet (`exp_dynamic_metanet_per_step_summary.csv`, rows 2–31)**:
     Debater 3 bans co-evolution claiming `V1–V5` suffered a *"collusive confirmation-bias echo chamber."* Look at the actual CSV numbers (`rows 2–7, 12–17, 22–27`): `ypseudo_l1_drift_s25 = 0.0017–0.0022` and `w_def` moved from `0.2439 -> 0.2444` (`+0.0005`!). It did NOT collude — it **stagnated** because `y_ret_4` inside `CleanMetaNet` stayed frozen to Step-0 external VLM text! Querying Q-Former's live Layer-10 $\hat{\mathbf{z}}^{(10)}(\mathbf{Q}^{(s)})$ against the **100% frozen ground-truth source gallery $\mathcal{G}_{\text{AE50}}$** (`D2-P4`) **cannot echo-chamber** because neither gallery embeddings nor human GT MOS labels ever change!
- **Verdict**: **`REJECT`** — Keep locked `CleanMetaNet` Step-0 `y_pseudo` calibration (preserving its `0.8089` PLCC on `AGIQA-3K` and orthogonal VLM defect innovation on `Q-Eval`/`AGHI-QA`/`HPDv2`), moment-decouple it on the student's scale (`C4`), and upgrade `y_ret_4` via live Layer-10 Visual-AE50 gallery retrieval (`D2-P4`).

---

### `D3-P2`: Scale-Invariant Huberized Offset + Rank-Residual Loss (`Surgical-Prior`)
- **What Holds Up**: Deleting variance-matching Term II and replacing quadratic batch-mean offset with **Huber loss** ($\delta_{\text{off}} = 0.08$) cleanly prevents `MLP_IQA` Mode-1 saturation from large prompt-level shifts.
- **Critical Flaws**:
  1. **Unsafe $\lambda_{\text{Desc}}^{(10)} \to 0.25$ Relaxation Under `w_itc = 0` & Un-Anchored `AdamW`**: In Section 6 (line 185), Debater 3 sets `w_itc = 0`, keeps coordinate-wise `AdamW(lr=1e-3)` with zero $\mathbf{Q}_0$ proximal anchor, AND slashes $\lambda_{\text{Desc}}^{(10)} = 1.0 - 0.75\omega_{\text{off}} \approx \mathbf{0.295}$ on `AGHI-QA` and `HPDv2` ($\omega_{\text{off}} \approx 0.90$)! In `master_existing_ablations_audit.csv`, weakening `L_Desc10` + `L_ITC` drops `HPDv2` PairAcc from `79.22% -> 78.76%` (`07_Only_PriorMSE`, row 72) and `A3K-Test` Pure SRCC to `0.8269` (`01_LOO_NoDesc10`, row 30) due to late-step query over-adaptation.
  2. **Offline Full-Pool Moment Dependency**: $\tilde{\mu}_{b,\text{c}}$ (Section 2.2, line 86) requires full test-pool statistics $\mu_{\mathcal{E}}, \sigma_{\mathcal{E}}$ across all $N$ images before batch 1, violating streaming episodic TTA.
- **Verdict**: **`MODIFY WITH FIX`** — Keep Term-II deletion + Huberized centered offset (using causal EMA moments $\bar{\mu}_{\text{ps}}, \bar{\mu}_0$ for streaming compatibility), **keep $\lambda_{\text{Desc}}^{(10)} \ge 1.0$** (never slash to `0.25`!), and pair with $\mathbf{Q}_0$-proximal anchoring + $\mathcal{L}_{\text{Tether}}$.

---

### `D3-P3`: Uncertainty- & Blindspot-Gated Asymmetric Pairwise Ranking (`AsymRescue-Rank`)
- **What Holds Up**: Grounded in `Exp 2C` (`exp2c_disagreement_taxonomy.csv`) and `Exp 1A` (`>1.2\sigma` outlier concentration of rank swaps).
- **Critical Flaws**:
  1. **11-Constant Discontinuous Over-Parameterization**: Introduces **11 hand-picked magic constants** (`0.35, 0.12, 0.25, 1.10, 0.15, 1.15, 0.20, 0.8, 0.5, 1.5, 4.0, 0.45`) with hard step-function cliffs (`\mathbb{I}[|\Delta\tilde{y}_{ij}| \ge 1.10|\Delta\tilde{x}_{ij}|]`, switching weights abruptly by `6.3x` at `1.10`!) never validated out-of-sample across 6 diverse distributions.
  2. **Non-Zero Push on Already-Satisfied Pairs**: Logistic loss $\log(1 + \exp(-4\,\text{sign}(\Delta\tilde{y})(\hat{z}_i - \hat{z}_j) + 4 m_{ij}))$ with $m_{ij} \le 0.45$ continues pushing pairs even when student margin already exceeds teacher margin, risking query variance inflation unless counter-projected.
- **Verdict**: **`MODIFY WITH FIX`** — Replace the 11-constant step-function stack with Debater 1's **2-parameter smooth `DMA` kernel** ($w_{ij}^{\text{DMA}}$, optionally modulated by bounded defect salience $1 + 0.5\,\text{tanh}(d_i + d_j)$) inside variance-scaled z-score correlation loss.

---

### `D3-P4`: Minimax Step-0 OOD Certificate (`Minimax-Cert`)
- **What Holds Up**: Independently converges with `D1-P3` and `D2-P5` on **Step-0 Layer-10 AE-50 cosine loss $\mathcal{D}_0$** as the exact, zero-label, zero-cost OOD domain certificate (`0.038` on `EvalMI` vs. `0.094–0.160` on OOD)!
- **Critical Mathematical Catch — `2.84x` Arithmetic Error in Debater 3's Own Equation Starves `AGIQA-3K` & `HPDv2` (Section 4.2, lines 149–153)**:
  Look at Debater 3's exact equations in Section 4.2:
  $$\zeta(\mathcal{E}) = \text{clip}\!\left(\frac{\mathcal{D}_0 - 0.035}{0.180 - 0.035},\,0,\,1\right), \quad S_{\text{eff}} = \lceil 20\,\zeta(\mathcal{E})\rceil, \quad \beta_i^* = 0.34\,\zeta(\mathcal{E})\,\sigma\!\left(\frac{D_{\text{ST}} - 0.65}{0.15}\right)(1 - \psi_{\text{tie},i}).$$
  In line 153, Debater 3 claims: *"On `AGIQA-3K` ($\mathcal{D}_0 \approx 0.08$, $D_{\text{ST}} \approx 0.67$): $\beta_i^* \approx 0.16$."*
  **Check the exact arithmetic**:
  $$\zeta = \frac{0.080 - 0.035}{0.145} = \mathbf{0.3103}, \qquad S_{\text{eff}} = \lceil 20 \times 0.3103 \rceil = \mathbf{7\text{ steps}},$$
  $$\beta_i^* = 0.34 \times 0.3103 \times \sigma\!\left(\frac{0.67 - 0.65}{0.15}\right) = 0.34 \times 0.3103 \times 0.5333 = \mathbf{0.0563} \neq 0.16!$$
  Debater 3 made a **`2.84x` arithmetic error**! And on **`HPDv2`** ($\mathcal{D}_0 = 0.0939 \implies \zeta = 0.406$, $\psi_{\text{tie}} \approx 0.30$), $\beta_i^*$ collapses to **`~0.04`**, while `AGIQA-3K` is starved to $\beta_i^* = 0.056$ (forfeiting `+0.011` SRCC blend gain where $\beta \approx 0.22$ gives `0.8419` vs. `0.8308` Pure in `master_existing_ablations_audit.csv` row 1)!
  *Why the linear `[0.035, 0.180]` ramp fails*: `EvalMI-Val` sits tightly at `0.0382`, while moderate OOD datasets (`AGIQA-3K`, `HPDv2 = 0.0939`, `AGIQA-20K = 0.1045`) sit at `0.080–0.105`. Stretching the denominator all the way to `0.180` throttles moderate OOD by `60%–70%`!
- **Verdict**: **`MODIFY WITH FIX`** — Replace the slow `[0.035, 0.180]` ramp with a **sharp ID-protective saturation gate** $\gamma_{\text{OOD}}(\mathcal{D}_0) = \text{clip}\big((\mathcal{D}_0 - 0.042)/0.043, 0, 1\big)$, which evaluates to **`0.00` on `EvalMI-Val` (`0.0382`, 100% ID protection!)** yet reaches **`0.88–1.00` at $\mathcal{D}_0 = 0.080–0.085$** (giving full adaptation steps & blend weight to `AGIQA-3K`, `HPDv2`, `AGIQA-20K`, `AGHI-QA`, and `Q-Eval`), and compute variance decompression per-episode rather than over an offline test pool.

---

### `D3-P5`: Anti-Simpson Prompt-Aware / Style-Stratified Batch Construction (`Anti-Simpson`)
- **Critical Flaw 1 — Binary Dataset Switch $\rho_{\text{rep}} \ge 0.15$ Leaves 75.4% of `Q-Eval` Un-Stratified!**:
  In Section 5.2 (line 169), `D3-P5` uses an all-or-nothing switch: if $\rho_{\text{rep}}(\mathcal{E}) \ge 0.15$, use **pure `PromptCoherent` packing**. On **`Q-Eval-Full` (`8,566` images)**, $\rho_{\text{rep}} = 0.246 \ge 0.15$ (`24.6%` repeated prompts), so `D3-P5` routes the entire dataset to `PromptCoherent` and **performs ZERO style stratification on the remaining `6,459` singleton images (`75.4%` of `Q-Eval`!)**, leaving three-quarters of `Q-Eval` exposed to generator-sorted arrival order!
- **Critical Flaw 2 — Offline $N$-Sample Balanced 64-Cluster K-Means**:
  Running 64-cluster balanced K-means across the entire test corpus $N$ requires seeing all `1,320`–`8,566` test images before adapting batch 1, failing under streaming deployment ($M = 64..256$).
- **Verdict**: **`MODIFY WITH FIX`** — Eliminate the binary $\rho_{\text{rep}} \ge 0.15$ switch; use **hybrid causal window packing** (grouping repeated prompts within a bounded streaming buffer $W = 256$ while deterministically interleaving singletons along the leading ViT-`[CLS]` PC1 projection, paired with centered offset $\tilde{\mu}_{b,\text{ps}}$).

---

## 4. Master Constructive Verdict Table (`D1-P1..P5` & `D3-P1..P5`) & Round-3 Architectural Synthesis

| ID | Proposal Name | Verdict | Core Flaw Exposed by Subspace & CSV Audit | Exact Mathematical / Architectural Fix Required |
| :--- | :--- | :---: | :--- | :--- |
| **`D1-P1`** | `L_OMD` Moment-Decoupled Loss | **MODIFY WITH FIX** | Quadratic $\gamma_b(\mu_b - \mu_{b,\text{ps}})^2$ creates a `0.08–0.32` MOS cliff between `multi_idx` ($\gamma_b \approx 1$) and `single_idx` ($\gamma_b = 0$) batches; `0.15 L_rank(y_cos)` distorts same-prompt `text_proj`. | Drop `loss_rank_cos`; Huberize offset onto **student-centered innovation** $\tilde{\mu}_{b,\text{ps}} = \mu_{b,0} + \text{clip}((\mu_{b,\text{ps}} - \bar{\mu}_{\text{ps}}) - (\mu_{b,0} - \bar{\mu}_0), -\delta, \delta)$ so all batches share global scale $\bar{\mu}_0$. |
| **`D1-P2`** | `SpecProx-Q` Optimizer | **MODIFY WITH FIX** | `Truncated_SVD` at $k^*=12$ crashes `AGHI-QA` to `0.4909` (`-0.0344` vs ZS, `exp1c` row 75); code uses global scalar RMS instead of Eq. 4's token RMS. | Use true **per-query-token (or $4\times 8$ aspect-block) RMS** and OOD-adaptive $\lambda_{\text{Tik}}(\mathcal{D}_0)$ (`5x` lighter on high OOD) to preserve spatial defect modes $k \in [16, 48]$. |
| **`D1-P3`** | `Proj-L10` Normal-Space Proj | **MODIFY WITH FIX** | **Inverted projection**: projecting `g_sem ⊥ g_omd` leaves 100% of noisy `g_omd` (`45–67%` noise) uncancelled; `w_itc=0` loses Step 15–20 restoring spring (`02_LOO_NoITC` hurts `A3K` & `A20K`). | Use **Symmetric / Reliability-Weighted PCGrad** between `g_Prior` and `g_Desc10`; replace `L_ITC` with zero-Step-0-bias **Visual-Multimodal Tether $\mathcal{L}_{\text{Tether}}(\mathbf{Q})$** (`D2-P5`). |
| **`D1-P4`** | `DMA-Pack` Kernel & Packing | **MODIFY WITH FIX** | Smooth `DMA` kernel is excellent, but full-corpus offline SVD violates streaming TTA and triggers `multi_idx`/`single_idx` offset cliff. | Keep 2-param `DMA` kernel; run hybrid prompt + ViT-PC1 singleton interleaving over a **bounded streaming window $W=256$** with centered $\tilde{\mu}_{b,\text{ps}}$. |
| **`D1-P5`** | `SpecNTK-JS` / `1Step` | **MODIFY (`JS`) / REJECT (`1Step`)** | `SpecNTK-1Step` freezes $\mathbf{J}_0$, blocking live cross-attention patch shift (`AGHI-QA` caps at `0.5746` vs `0.5851` live, `exp1c` row 88). | **Keep** `SpecNTK-JS` variance-restored OOD-gated readout (with centered offset); **Reject** frozen-$\mathbf{J}_0$ `1Step` in favor of live Q-Former TTA. |
| **`D3-P1`** | `Calib-TriPrior` | **REJECT** | Sign-inverted bias table; `T4_Only_y_cos_128D` crashes `Q-Eval` (`-0.0304`), `HPDv2` (`-0.0348`), `AGHI-QA` (`-0.0058`) in `exp4c`; $3.5\text{–}8.5\times$ noise blowup on `y_ret_AE50`; `-0.315` `A20K` bias unfixed. | Keep locked `CleanMetaNet` calibration + student-scale moment decoupling (`C4`), and upgrade `y_ret_4` via **Live Layer-10 Visual-AE50 $\to \mathcal{G}_{\text{AE50}}$ Gallery Co-Evolution** (`D2-P4`, zero collusion!). |
| **`D3-P2`** | `Surgical-Prior` | **MODIFY WITH FIX** | Slashing $\lambda_{\text{Desc}}^{(10)} \to 0.25$ with `w_itc=0` and un-anchored `AdamW` causes late-step drift (`HPDv2 -0.46%`); uses offline pool $\mu_{\mathcal{E}}, \sigma_{\mathcal{E}}$. | Keep Term-II deletion + Huber offset ($\delta=0.05..0.08$ via causal EMA moments); **maintain $\lambda_{\text{Desc}}^{(10)} \ge 1.0$** with $\mathbf{Q}_0$-proximal anchor + $\mathcal{L}_{\text{Tether}}$. |
| **`D3-P3`** | `AsymRescue-Rank` | **MODIFY WITH FIX** | 11 unvalidated magic constants + hard step-function jumps (`1.10x` cliff) risk cross-dataset threshold fragility. | Simplify into Debater 1's **2-parameter smooth `DMA` kernel** modulated by smooth defect salience $(1 + 0.5\,\text{tanh}(d_i + d_j))$. |
| **`D3-P4`** | `Minimax-Cert` | **MODIFY WITH FIX** | **`2.84x` arithmetic error**: formula gives $\beta_i^* = 0.056$ ($S_{\text{eff}}=7$) on `AGIQA-3K` (not `0.16`!), starving `AGIQA-3K` & `HPDv2`. | Keep universal $\mathcal{D}_0$ OOD certificate; replace slow `[0.035, 0.180]` ramp with **sharp ID-protective gate** $\text{clip}((\mathcal{D}_0 - 0.042)/0.043, 0, 1)$ (`0.0` on `EvalMI`, `~0.9–1.0` on all OOD). |
| **`D3-P5`** | `Anti-Simpson` Packing | **MODIFY WITH FIX** | Binary $\rho_{\text{rep}} \ge 0.15$ switch leaves **75.4% of `Q-Eval` (`6,459` singletons) un-stratified**; offline K-means needs full test set $N$. | Replace binary switch + offline K-means with **causal streaming window ($W=256$) hybrid packing** (prompt-grouping repeats + ViT-PC1 interleaving singletons). |

### Preview of the Unified Round-3 Breakthrough Architecture
Even after fixing all optimization and calibration bugs above, scalar-output TTA alone remains capped by `MLP_IQA(mean_pool)`'s `+0.07` to `+0.24` nullspace gap. The winning **Round-3 Unified Framework** must fuse:
1. **The Convergent Optimization & Calibration Core** (Centered Huber + `2\sigma_{b,0}^2` `DMA` Teaching + Token-Wise $\mathbf{Q}_0$-Proximal Optimizer + Sharp $\mathcal{D}_0$ OOD Gate + Zero-Bias $\mathcal{L}_{\text{Tether}}$ + Symmetric PCGrad + Variance-Restored Readout + Causal Hybrid Window Packing), **AND**
2. **Debater 2's Internal Subspace & Cross-Attention Unlocks**:
   - **Live Layer-10 Visual-AE50 $\to \mathcal{G}_{\text{AE50}}$ Gallery Co-Evolution (`D2-P4`)**: Closed-loop visual defect retrieval against frozen GT source prototypes (mathematically immune to collusion),
   - **Disagreement-Gated Layer-2/4 `[CLS]`-Sink Suppression (`D2-P3`)**: Directly liberating early cross-attention onto localized spatial patches `1..256`, and
   - **Cayley `SO(12) + \Delta^{31}` Nullspace Subspace Rotation (`D2-P1`, Stage-2 Zero-Retrain) / $4\times 8$ Block-Aspect Skip Q-Former (`D2-P2`, Stage-1)**: Unlocking the `+0.07` to `+0.24` SRCC quality signal already sitting in Q-Former's representation without rank-collapsing `MLP_IQA`!
