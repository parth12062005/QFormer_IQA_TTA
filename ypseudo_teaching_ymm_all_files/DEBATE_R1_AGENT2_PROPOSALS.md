# Round 1 Proposals — Debater 2: Cross-Attention, Q-Former Representation & Multi-Modal Subspace Architect

**Author Role**: Debater 2 (Cross-Attention, Q-Former Representation & Multi-Modal Subspace Lens)  
**Target System**: `StandaloneLightweightQFormer` (`best_of_all_v2_seed42`, 12-layer BERT Q-Former, 32 queries $\times 768\text{D}$, Layer-10 `SharedAttentionDescriptionHeads` $\to [4, 50]$ AE-50, Layer-12 `mean_pool` $\to$ `mean_ln` $\to$ `MLP_IQA`) + Frozen `CleanMetaNet` (`384D`) + 3,000-sample `EvalMI` AE-50 Gallery $\mathcal{G}_{\text{AE50}}$  
**Strict Protocol Guardrails**: Zero test ground-truth (GT) leakage; episodic per-batch reset (`BS=64`, `PromptCoherent` canonical ordering); strict non-degradation on `EvalMI-Val` ($\ge 0.8788$), `AGIQA-3K` ($\ge 0.8419$), `AGIQA-20K` ($\ge 0.7785$), and `HPDv2` ($\ge 79.89\%$ PairAcc), while unlocking large OOD gains on `AGHI-QA` and `Q-Eval`.

---

## 1. Unified Subspace & Cross-Attention Diagnosis (Why Current TTA Leaves `+0.07` to `+0.24` SRCC on the Table)

Synthesizing all empirical tables in `/home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/` (`exp1a`–`exp4c`, `master_existing_ablations_audit.csv`, and `exp_dynamic_metanet_per_step_summary.csv`) through a **subspace geometry and cross-attention** lens reveals **four interlocking structural bottlenecks** in our current Stage-1 + Stage-2 pipeline:

### Bottleneck A — The Massive `MLP_IQA` Nullspace Trap vs. Layer-10 $\to$ Layer-12 Query Re-Collapse
* **Empirical Proof (`exp3b_linear_probe_info_gain.csv` & `exp3b_cross_attention_shift.csv`)**:
  At Step 0 (before *any* TTA step), a 5-fold episodic-batch-disjoint (`GroupKFold`) Ridge probe on the **already-extracted** frozen Layer-12 `mean_ln(h_mean)` (`768D`) achieves:
  * **`AGIQA-20K (1320)`**: **`0.8336` SRCC** ($R^2 = 0.7367$) vs. `MLP_IQA` Zero-Shot **`0.7609`** $\implies$ **`+0.0727` SRCC trapped in `MLP_IQA`'s nullspace** (and `[h_ln(Q_0) || Δh_20]` reaches **`0.8517`**).
  * **`AGHI-QA (800)`**: **`0.7664` SRCC** ($R^2 = 0.5810$) vs. `MLP_IQA` Zero-Shot **`0.5253`** $\implies$ **`+0.2411` SRCC trapped in `MLP_IQA`'s nullspace**.
  * **`Q-Eval (800)` / `Q-Eval-Sub (500)`**: **`0.5375` / `0.6263` SRCC** vs. `MLP_IQA` **`0.3742` / `0.3972`** $\implies$ **`+0.1633` to `+0.2291` SRCC trapped in `MLP_IQA`'s nullspace**.
* **Why Layers 11–12 Re-Collapse Queries (`exp3b_cross_attention_shift.csv`)**:
  At Layer 10 (supervised by 4-aspect `SharedAttentionDescriptionHeads`), the 32 queries maintain rich multi-aspect diversity: off-diagonal pairwise query cosine is **`0.4732–0.4989`** (`Centered EffRank = 18.78–20.03`). Two layers later at Layer 12 (supervised *only* via permutation-invariant uniform `mean_pool`), off-diagonal query cosine collapses to **`0.9719` (`AGIQA-20K`), `0.9782` (`AGHI-QA`, `Q-Eval`), and `0.9785` (`Q-Eval-Sub`)** (`EffRank` drops to `16.87–18.09`). Layers 11–12 literally project 4-aspect-disentangled tokens onto a single EvalMI-specific ray, while `MLP_IQA` (`768 -> 512 -> 128 -> 1`) never sees Layer-10's 4-aspect subspace!
* **Why Naive Head/Adapter Unfreezing Failed (`exp1c_jacobian_spectrum_summary.csv`, `exp3a_pre_vs_post_cross_attn_summary.csv`)**:
  Unfreezing `MLP_IQA` (`461,569` params) yields a catastrophically rank-deficient parameter Jacobian (`Participation Ratio = 1.06–1.28`, `98.85%–99.78%` energy in 2 modes, $\sigma_1/\sigma_{64} = 447.6\text{–}855.7$), so diagonal AdamW explodes tail noise (`Q-Eval` crashes to `0.2829`). Crucially, `03b_PostQF_LinearRank16` (`Exp 3A`, post-QF adapter on frozen `h_mean_0`) **jumped `AGIQA-20K` Pure SRCC to `0.8013` (`+0.0404` over ZS!)**, proving that rotating `h_mean` into `MLP_IQA`'s active readout cone *can* unlock the `0.8336` nullspace—yet unconstrained $768 \times 16$ matrices distorted feature norms and crashed `AGHI-QA` (`0.4869`, `-0.0384`) when `y_pseudo` was noisy.

### Bottleneck B — Early-Layer `ViT [CLS]` Attention Sink (`11%–20%`) & Layer-10 Spatial Entropy Collapse (`0.74` nats)
* **Empirical Proof (`exp3a_pre_vs_post_cross_attn_summary.csv`, `exp3b_per_layer_cross_attn.csv`, `exp3c_blindspot_and_defect_subsets.csv`)**:
  * Freezing the Step-0 cross-attention weights (`04_FrozenCrossAttnMap` vs. `05_FullLiveQueryTTA`) **erases 100% of `Full_4Loss` gain on `AGIQA-20K`** (`0.7606` vs. `0.7730`) and halves `Only_PriorMSE` gains on `Q-Eval` (`+0.0252` vs. `+0.0499`).
  * Per-layer inspection (`exp3b_per_layer_cross_attn.csv`) exposes **two acute cross-attention pathologies**:
    1. **Layers 2 & 4 `ViT [CLS]` Sink**: Out of $257$ ViT tokens (uniform $= 1/257 = 0.39\%$), Layer 2 dumps **`11.01%–12.50%`** and Layer 4 dumps **`16.95%–20.08%`** ($43\text{–}52\times$ uniform!) of all query attention onto the single global `ViT [CLS]` token (`index 0`). When global aesthetics/lighting look appealing (`[CLS]`), Zero-Shot Q-Former becomes blind to localized structural/anatomical defects (`ZS_Overconfident_Blindspot` `Signed_Z_Bias = +0.337` to `+0.552`; `AGHI-QA Prompt_Mismatch_Risk`: ZS `0.1649` vs. Teacher `0.5195`, `exp3c_blindspot_and_defect_subsets.csv`).
    2. **Layer-10 Spatial Entropy Collapse**: While Layers 0–8 maintain `2.40–2.80` nats of spatial patch entropy, **Layer 10 collapses to `0.742–0.870` nats (`Top16_Patch_Conc = 98.6%–99.3%`)**, starving `desc_heads_l10` of multi-patch spatial coverage!

### Bottleneck C — Open-Loop Disconnect Between $\hat{\mathbf{z}}^{(10)}(\mathbf{Q}^{(s)})$, the 3K EvalMI AE-50 Gallery $\mathcal{G}_{\text{AE50}}$, and `CleanMetaNet`
* **Empirical Proof (`exp_dynamic_metanet_per_step_summary.csv` & `standalone_qformer.py:L1480-1535`)**:
  In `exp_dynamic_metanet_per_step_summary.csv`, live per-step re-evaluation of `CleanMetaNet` (`V1`–`V5`) barely moves `y_pseudo` (`ypseudo_l1_drift_s25 = 0.0017` on `EvalMI-Val`, `0.0022` on `AGIQA-3K`; `AGIQA-3K` `live_ypseudo` shifts only `0.7780 -> 0.7810`, while `EvalMI-Val` `live_ypseudo` drifts `-0.0055`). Inspection of `CleanMetaNet.forward` reveals why: `prior_head` takes `[y_ret_4 (4D), y_cos (1D), w (4D)]`, where **`y_ret_4` is 100% static external VLM text-to-gallery kNN retrieval**! Q-Former's own adapted Layer-10 visual aspect embeddings $\hat{\mathbf{z}}_i^{(10)}(\mathbf{Q}^{(s)}) \in \mathbb{R}^{4 \times 50}$ are **never queried against the 3,000-sample `EvalMI` AE-50 gallery $\mathcal{G}_{\text{AE50}} \in \mathbb{R}^{4 \times 3000 \times 50}$**—leaving our strongest visual-semantic subspace completely disconnected from gallery calibration!

### Bottleneck D — The `L_ITC` Prompt-Collapse Seesaw & `L_Prior-MSE` Mode-1 / Spread-Compression Trap
* **Empirical Proof (`master_existing_ablations_audit.csv` rows 38–91 & 201–224, `exp1c_singular_mode_semantics.csv`, `exp2b`, `exp4a`)**:
  * **Mathematical Root Cause of the `L_ITC` Seesaw**: Sweeping `w_ITC` from `0.00 -> 1.00` (`master_existing_ablations_audit.csv`, `3B.1`–`3B.5` & `02_LOO_NoITC`) monotonically **improves `AGIQA-20K`** (`0.7756 -> 0.7861`), yet monotonically **degrades `HPDv2`** (`72.82 -> 71.46`; `Only_ITC` drops `HPDv2-Full` `-0.23%` and `HPDv2-800` `-0.52%` PairAcc), **degrades `AGHI-QA`** (`0.5849` `NoITC` vs. `0.5809` `Full_4Loss`), **degrades `Q-Eval-Full`** (`0.3856` `NoITC` vs. `0.3830` `Full_4Loss`; `Only_ITC` crashes `-0.0176`), and **degrades `EvalMI-Val`** (`-0.0033` alone, `-0.0086` in `Full_4Loss`). Why? Because $\mathcal{L}_{\text{ITC}} = 1 - \cos(\mathbf{W}_{\text{proj}}\bar{\mathbf{h}}_{\text{mm}}, \mathbf{W}_{\text{proj}}\mathbf{p}_{\text{cls}})$ pulls the quality vector $\bar{\mathbf{h}}_{\text{mm}}$ toward the **generation prompt** $\mathbf{p}_{\text{cls}}$: on `HPDv2` (two images sharing the *exact same prompt*), pulling both $\bar{\mathbf{h}}_{1,\text{mm}}, \bar{\mathbf{h}}_{2,\text{mm}} \to \mathbf{p}_{\text{cls}}$ **contracts intra-prompt pairwise separation**; on `AGHI-QA`/`Q-Eval`, forcing $\bar{\mathbf{h}}_{\text{mm}}$ toward a clean prompt suppresses prompt-orthogonal anatomical/rendering defects; and on `EvalMI-Val`, its Step-0 gradient $\nabla_{\mathbf{Q}}\mathcal{L}_{\text{ITC}}(\mathbf{Q}_0) \neq \mathbf{0}$ pushes an already-calibrated ID representation off-manifold! Its *only* benefit on `AGIQA-20K` is acting as a subspace tether damping `L_Prior-MSE`'s generator-offset drift!
  * **Mode-1 & Term-II Trap**: `exp1c_singular_mode_semantics.csv` shows singular mode $u_1$ of $\mathbf{J}_{\text{Q}}$ aligns **`0.6351–0.6588`** with constant batch shift $\mathbf{1}_B/\sqrt{B}$, while `Exp 2B` proves `y_pseudo` has compressed spread ($\kappa = \sigma_{\text{pseudo}}/\sigma_{\text{MM}}^{(0)} \approx 0.63$), so scale-preserving within-batch ranking (`C4`) jumps `AGIQA-20K` Pure SRCC to **`0.7818` (`+0.0209`)** and `08_Only_Cos128` jumps `HPDv2 (800)` Blend to **`80.25%` (`+1.03%`)** and `Q-Eval-Sub` Blend to **`0.4508` (`+0.0566`)** (`master_existing_ablations_audit.csv`, rows 73 & 91).

---

## 2. Five Mathematically Formalized Architectural & Subspace Proposals

Proposals **1, 3, 4, and 5** are **Zero-Retrain Stage-2 TTA Upgrades** (100% compatible with the existing frozen `best_of_all_v2_seed42` checkpoint and `CleanMetaNet`, requiring zero GPU retraining and zero test GT). **Proposal 2** is a **Principled Stage-1 + Stage-2 Architectural Co-Design** that permanently eliminates Layer-12 query collapse and the `MLP_IQA` nullspace at pretraining time.

---

### Proposal 1 [Zero-Retrain Stage-2 Subspace Readout]: Batch-PCA Skew-Symmetric Cayley Rotation + Simplex Query-Slot Pooling (`SO(r) + Δ^31` Nullspace Unlocker)

#### 1.1 Motivation & Exact CSV Grounding
`exp3b_linear_probe_info_gain.csv` proves Step-0 `h_ln(Q_0)` already holds `+0.0727` (`AGIQA-20K`), `+0.2411` (`AGHI-QA`), and `+0.1633` (`Q-Eval`) more SRCC than `MLP_IQA` reads out, while `exp3b_cross_attention_shift.csv` shows uniform `1/32` `mean_pool` averages over 32 queries with `0.972–0.979` cosine redundancy. `03b_PostQF_LinearRank16` (`Exp 3A`) proved a post-Q-Former linear map can jump `AGIQA-20K` Pure SRCC to **`0.8013` (`+0.0404`)**, but unconstrained matrices distort Euclidean norms before `MLP_IQA` and collapse onto scalar bias modes (`AGHI-QA` `-0.0384`). We need an **exact norm-preserving, zero-bias, low-dimensional orthogonal rotation** on the active batch subspace.

#### 1.2 Mathematical Formulation
Keep `MLP_IQA` and `mean_ln` 100% frozen, keep `query_tokens` $\mathbf{Q} \in \mathbb{R}^{32 \times 768}$ (`24,576` params, `lr_Q = 3e-4`) adaptable, and introduce **`98` ultra-conditioned geometric readout parameters** initialized to the exact identity at Step 0:

1. **Simplex Query-Slot Pooling ($\boldsymbol{\alpha} \in \mathbb{R}^{32}$, $32$ params, $\boldsymbol{\alpha}^{(0)} = \mathbf{0}$)**:
   Given Layer-12 query tokens $\mathbf{H}_i^{(12)}(\mathbf{Q}) \in \mathbb{R}^{32 \times 768}$, replace rigid `mean(dim=1)` with convex-hull slot weighting:
   $$\mathbf{w}_{\text{slot}}(\boldsymbol{\alpha}) = \operatorname{Softmax}(\boldsymbol{\alpha}) \in \Delta^{31}, \qquad \tilde{\mathbf{h}}_i(\mathbf{Q}, \boldsymbol{\alpha}) = \sum_{q=1}^{32} w_{\text{slot}, q}(\boldsymbol{\alpha})\, \mathbf{H}_{i,q}^{(12)}(\mathbf{Q}) \in \mathbb{R}^{768}.$$
   At $s=0$, $\boldsymbol{\alpha}^{(0)} = \mathbf{0} \implies w_{\text{slot},q}^{(0)} = \frac{1}{32}$, matching exact Zero-Shot output. An entropy regularizer $\lambda_{\alpha}\operatorname{KL}(\mathbf{w}_{\text{slot}} \,\|\, \mathbf{u}_{32})$ ($\lambda_{\alpha}=0.05$) prevents single-query collapse while allowing TTA to upweight query slots that re-steer onto defect patches.

2. **Principal-Subspace Skew-Symmetric Cayley Rotation ($\mathbf{M} \in \mathbb{R}^{r \times r}$, $r=12$, $r(r-1)/2 = 66$ free params, $\mathbf{M}^{(0)} = \mathbf{0}$)**:
   At Step 0 (once per episodic batch $\mathcal{B}$ of size $B=64$, detached), compute:
   * The active input-gradient readout axis of frozen `MLP_IQA`:
     $$\mathbf{u}_{\text{read}} = \frac{\frac{1}{B}\sum_{i=1}^B \nabla_{\mathbf{h}_{\text{ln}}} f_{\text{MLP}}(\mathbf{h}_{i,\text{ln}}^{(0)})}{\left\|\frac{1}{B}\sum_{i=1}^B \nabla_{\mathbf{h}_{\text{ln}}} f_{\text{MLP}}(\mathbf{h}_{i,\text{ln}}^{(0)})\right\|_2} \in \mathbb{R}^{768}.$$
   * The top-$(r-1)$ principal right-singular vectors $\mathbf{V}_{r-1} \in \mathbb{R}^{768 \times (r-1)}$ of the centered Step-0 LayerNormed batch features $\bar{\mathbf{H}}_{\text{ln}}^{(0)} = (\mathbf{I}_B - \frac{1}{B}\mathbf{1}\mathbf{1}^\top)\mathbf{H}_{\text{ln}}^{(0)}$ projected orthogonal to $\mathbf{u}_{\text{read}}$.
   * Form the orthonormal basis $\mathbf{U}_r = \operatorname{QR}\big([\mathbf{u}_{\text{read}},\, \mathbf{V}_{r-1}]\big) \in \operatorname{St}(768, r)$ ($\mathbf{U}_r^\top\mathbf{U}_r = \mathbf{I}_r$).
   * Parameterize skew-symmetric $\mathbf{A}(\mathbf{M}) = \mathbf{M} - \mathbf{M}^\top \in \mathfrak{so}(r)$ ($\mathbf{A}^\top = -\mathbf{A}$) and apply the **Cayley transform**:
     $$\mathbf{C}(\mathbf{A}) = (\mathbf{I}_r - \mathbf{A})(\mathbf{I}_r + \mathbf{A})^{-1} \in SO(r), \qquad \mathbf{R}(\mathbf{A}) = \mathbf{I}_{768} + \mathbf{U}_r\big(\mathbf{C}(\mathbf{A}) - \mathbf{I}_r\big)\mathbf{U}_r^\top \in SO(768).$$
   * Apply $\mathbf{R}(\mathbf{A})$ **around the Step-0 batch centroid** $\bar{\boldsymbol{\mu}}_{\text{ln}}^{(0)} = \frac{1}{B}\sum_{j=1}^B \mathbf{h}_{j,\text{ln}}^{(0)}$ before `MLP_IQA`, penalized by a Frobenius trust-region prior $\lambda_{\text{rot}}\|\mathbf{A}\|_F^2$ ($\lambda_{\text{rot}} = 0.10$, `lr_rot = 1e-3`):
     $$\mathbf{h}_{i,\text{rot}}^{(s)} = \bar{\boldsymbol{\mu}}_{\text{ln}}^{(0)} + \mathbf{R}(\mathbf{A}^{(s)})\Big(\operatorname{LN}_{\text{mean}}\big(\tilde{\mathbf{h}}_i(\mathbf{Q}^{(s)}, \boldsymbol{\alpha}^{(s)})\big) - \bar{\boldsymbol{\mu}}_{\text{ln}}^{(0)}\Big), \qquad \hat{y}_{i,\text{MM}}^{(s)} = f_{\text{MLP}}\big(\mathbf{h}_{i,\text{rot}}^{(s)}\big).$$

#### 1.3 Spectral Stability & Zero-Collapse Proof
1. **Exact Norm & Manifold Preservation**: Because $\mathbf{R}(\mathbf{A}) \in SO(768)$, $\|\mathbf{h}_{i,\text{rot}}^{(s)} - \bar{\boldsymbol{\mu}}_{\text{ln}}^{(0)}\|_2 \equiv \|\mathbf{h}_{i,\text{ln}}^{(s)} - \bar{\boldsymbol{\mu}}_{\text{ln}}^{(0)}\|_2$ for **every** $\mathbf{A} \in \mathfrak{so}(r)$. Unlike `PostQF_LinearRank16`, `MLP_IQA` never receives out-of-distribution activation norms.
2. **Exact Elimination of Mode-1 Additive Bias**: At $\mathbf{A}=\mathbf{0}$, $\left.\frac{\partial \mathbf{R}(\mathbf{A})}{\partial \mathbf{A}}\right|_{\mathbf{0}}(\Delta\mathbf{A}) = -2\mathbf{U}_r \Delta\mathbf{A} \mathbf{U}_r^\top$. Applied to zero-mean deviations $(\mathbf{h}_{i,\text{ln}} - \bar{\boldsymbol{\mu}}_{\text{ln}}^{(0)})$, the batch-mean output shift $\frac{1}{B}\sum_{i=1}^B (\mathbf{h}_{i,\text{rot}} - \mathbf{h}_{i,\text{ln}}) \equiv \mathbf{0}$ to first order! Thus $\mathbf{A}$ **structurally cannot fit generator-level batch-mean offsets (`Mode 1`)**—it *only* rotates the top-$(r-1)$ batch variance directions into $\mathbf{u}_{\text{read}}$, giving `Participation Ratio` $\approx r-1 = 11$ (vs. `MLP_IQA`'s `1.06`) with only `66` parameters ($12 \times 12$ linear solve on CPU/GPU is $<0.02\text{ ms}$).

#### 1.4 Falsifiable Predictions Across All 6 Benchmarks
* **Jacobian / Probe Falsifier**: Adding `SO(12) + Δ^31` (`98` params) to `Query_Only` will keep parameter Jacobian `PR > 18` while increasing Pure `y_MM` SRCC over standard `Query_Only` by **`+0.012` to `+0.022` on `AGIQA-20K`** (`0.7686 -> 0.782–0.790`), **`+0.015` to `+0.028` on `AGHI-QA`** (`0.5587 -> 0.575–0.587` Pure; `0.595+` Blend), and **`+0.010` to `+0.018` on `Q-Eval-Full`** (`0.3717 -> 0.382–0.390` Pure), with **zero drop** on `EvalMI-Val` (`0.8788`), `AGIQA-3K` (`>= 0.8425`), and `HPDv2` (`>= 79.8%` on 800-split / `>= 77.7%` Full).

---

### Proposal 2 [Stage-1 + Stage-2 Architectural Co-Design]: Block-Partitioned $4 \times 8$ Aspect Query Bank with Layer-10-to-12 Skip-Gated Readout

#### 2.1 Motivation & Exact CSV Grounding
Proposal 1 unlocks `MLP_IQA`'s nullspace at test time for the existing checkpoint, but *why* did `StandaloneLightweightQFormer` trap `+0.2411` SRCC (`AGHI-QA`) and `+0.1633` SRCC (`Q-Eval`) in `MLP_IQA`'s nullspace and collapse Layer-12 queries to `0.978` cosine (`exp3b_cross_attention_shift.csv`) in the first place?
1. `SharedAttentionDescriptionHeads` at Layer 10 lets 4 aspect queries attend globally across all 32 Q-Former tokens, then Layers 11–12 apply unrestricted all-to-all query self-attention followed by uniform `mean_pool` (`standalone_qformer.py:L1142`), erasing aspect specialization between Layer 10 (`cos = 0.473`) and Layer 12 (`cos = 0.978`).
2. `MLP_IQA` only reads Layer 12's collapsed `mm_mean` and **never sees Layer 10's 4-aspect embeddings $\hat{\mathbf{z}}_{i,k}^{(10)}$**—so on `EvalMI` source training, `MLP_IQA` overfits to source prompt/style correlations while discarding `Naturalness` and `Generated Defects` directions crucial for `AGHI-QA` and `Q-Eval`!

#### 2.2 Mathematical Formulation (Stage-1 Pretraining + Stage-2 Block-Elastic TTA)
1. **Structured $4 \times 8$ Query Bank Partition**:
   Partition the 32 learnable queries into 4 dedicated aspect blocks of $M=8$ queries each ($4 \times 8 = 32$, zero extra tokens):
   $$\mathbf{Q} = \big[\mathbf{Q}^{(1)}_{\text{tech}};\; \mathbf{Q}^{(2)}_{\text{aes}};\; \mathbf{Q}^{(3)}_{\text{nat}};\; \mathbf{Q}^{(4)}_{\text{def}}\big], \qquad \mathbf{Q}^{(k)} \in \mathbb{R}^{8 \times 768},\quad k \in \{1,2,3,4\}.$$
   * **Layers $0 \dots 9$**: Standard full multimodal self-attention + cross-attention at even layers $\{0,2,4,6,8\}$ so aspects share low-level visual context.
   * **Layer 10 Dedicated Block Aspect Heads**: Replace shared cross-block MHA in `desc_heads_l10` with **block-local attentive pooling** on $\mathbf{H}_{i,k}^{(10)} \in \mathbb{R}^{8 \times 768}$:
     $$\mathbf{a}_{i,k}^{(10)} = \operatorname{AttnPool}_k\!\big(\mathbf{H}_{i,k}^{(10)}\big) \in \mathbb{R}^{768}, \qquad \hat{\mathbf{z}}_{i,k}^{(10)} = \mathbf{W}_{\text{ae50},k}\,\mathbf{a}_{i,k}^{(10)} \in \mathbb{R}^{50}.$$
   * **Layers $10 \dots 11$ Block-Diagonal Query Mask (Anti-Collapse)**: In BERT layers 10 and 11, mask off-diagonal query-to-query self-attention between different blocks $k \neq k'$ (queries in block $k$ attend only to their 8 intra-block peers + the $L_p$ prompt tokens), structurally preventing Layers 11–12 from averaging the 4 blocks into a `0.978`-cosine ray!

2. **Intra-Block Diversity + Inter-Block Subspace Orthogonality Regularizer (Stage-1)**:
   Enforce both intra-block spatial diversity (preventing 8 queries in block $k$ from collapsing onto 1 patch) and inter-block representation orthogonality at Layer 12:
   $$\mathcal{L}_{\text{struct}} = \lambda_{\text{inter}} \sum_{1 \le k < m \le 4} \big\|\bar{\mathbf{h}}_{i,k}^{(12)\top}\bar{\mathbf{h}}_{i,m}^{(12)}\big\|_2^2 + \lambda_{\text{intra}} \sum_{k=1}^4 \big\|\tilde{\mathbf{G}}_{i,k}^{(10)} - \mathbf{I}_8\big\|_F^2,$$
   where $\bar{\mathbf{h}}_{i,k}^{(12)} = \operatorname{Normalize}\big(\frac{1}{8}\sum_{q=1}^8 \mathbf{H}_{i,k,q}^{(12)}\big)$ and $\tilde{\mathbf{G}}_{i,k}^{(10)} \in \mathbb{R}^{8 \times 8}$ is the row-normalized Gram matrix of $\mathbf{H}_{i,k}^{(10)}$.

3. **Layer-10-to-12 Skip-Gated Multi-Aspect Readout (Eliminating the Nullspace)**:
   Replace monolithic `MLP_IQA(mean_ln(mm_mean))` with **4 lightweight Aspect Score Heads + 1 Global Context Head**, fused using aspect gates $w_{i,k}$ (supervised by `CleanMetaNet` / teacher aspect salience in Stage 1, and driven by `CleanMetaNet` $w_{i,k}$ at test time):
   $$\mathbf{f}_{i,k} = \operatorname{LN}_k\!\big(\bar{\mathbf{h}}_{i,k}^{(12)} + \mathbf{P}_k \hat{\mathbf{z}}_{i,k}^{(10)}\big) \in \mathbb{R}^{768} \quad (\mathbf{P}_k \in \mathbb{R}^{768 \times 50}),$$
   $$s_{i,k} = \psi_k(\mathbf{f}_{i,k}) \in \mathbb{R} \;\; (768 \to 128 \to 1), \qquad \hat{y}_{i,\text{MM}} = \sum_{k=1}^4 w_{i,k}\, s_{i,k} + \gamma\, \psi_{\text{glob}}\!\big(\operatorname{LN}(\bar{\mathbf{h}}_i^{(12)})\big).$$
   *(Total readout parameter count: $4 \times (768 \times 50 + 768 \times 128) + 768 \times 128 \approx 645\text{K}$, comparable to current `462K` `MLP_IQA`!)*

4. **Stage-2 Aspect-Preconditioned Block-Query TTA**:
   During Stage-2 `Query_Only` TTA, precondition the learning rate of query block $\mathbf{Q}^{(k)}$ by the batch's mean `CleanMetaNet` aspect gate $\bar{w}_k = \frac{1}{B}\sum_{i=1}^B w_{i,k}$: $\eta_k = \eta_0 \cdot (0.5 + 2.0\,\bar{w}_k)$, concentrating adaptation onto `Defects` and `Naturalness` queries on `AGHI-QA` while keeping `Aesthetics`/`Technical` stable!

#### 2.3 Falsifiable Predictions Across All 6 Benchmarks
* **Representation Falsifier**: Layer-12 off-diagonal inter-block query cosine will drop from **`0.978` to `< 0.25`**, and the Zero-Shot gap between 5-fold GT linear probe and `y_MM` on `AGHI-QA` (`0.2411`) and `Q-Eval` (`0.1633`) will shrink by **`> 40%` before TTA even starts**!
* **Benchmark Predictions (Zero-Shot $\to$ Post-TTA)**:
  * `EvalMI-Val`: **`0.883+` ZS $\to$ `0.884+` TTA** (surpasses `0.8788` baseline via explicit aspect skip readout).
  * `AGIQA-3K`: **`0.838+` ZS $\to$ `0.850+` Blend**.
  * `AGIQA-20K`: **`0.780+` ZS $\to$ `0.798+` Blend**.
  * `HPDv2`: **`80.3%+` PairAcc** (800-split) / **`78.5%+`** (Full 7,725 pairs).
  * `AGHI-QA`: **`0.595+` ZS $\to$ `0.635+` Blend** (massive leap by keeping `Defects` & `Naturalness` out of the readout nullspace).
  * `Q-Eval-Full`: **`0.395+` ZS $\to$ `0.430+` Blend** (`0.475+` on `Q-Eval-Sub`).

---

### Proposal 3 [Zero-Retrain Stage-2 Cross-Attention Prior]: Disagreement-Gated `ViT [CLS]`-Sink Suppression & Patch-Salience Spatial Re-Steering

#### 3.1 Motivation & Exact CSV Grounding
`exp3a_pre_vs_post_cross_attn_summary.csv` proved cross-attention re-steering is the primary physical engine of `Query_Only` TTA, while `exp3b_per_layer_cross_attn.csv` uncovered two exact bottlenecks:
1. Layers 2 and 4 allocate **`11.0%–12.5%`** and **`17.0%–20.1%`** of cross-attention to `ViT [CLS]` (`index 0`), causing overconfident Zero-Shot predictions (`Signed_Z_Bias = +0.337` to `+0.552`, `exp3c_blindspot_and_defect_subsets.csv`) on images with pleasing global style but severe local defects. Every successful TTA run reduces `[CLS]` attention (`-6.2%` to `-14.4%` relative), *but only indirectly and slowly* via noisy scalar/AE-50 losses.
2. Layer 10 exhibits collapsed spatial patch entropy (**`0.742–0.870` nats**, `Top16_Patch_Conc = 98.6%–99.3%`), meaning all 32 queries inspect the same 2–3 spatial patches when predicting 4 distinct quality aspects!

#### 3.2 Mathematical Formulation
Let $\mathbf{A}_{i,\ell}(\mathbf{Q}) \in [0, 1]^{12 \times 32 \times 257}$ denote the cross-attention probability tensor at even BERT layer $\ell \in \{0,2,4,6,8,10\}$ (`standalone_qformer.py:L113`, `save_attention` / live attention probabilities), and let $\bar{\mathbf{a}}_{i,\ell}(\mathbf{Q}) = \frac{1}{12 \times 32}\sum_{h=1}^{12}\sum_{q=1}^{32} \mathbf{A}_{i,\ell,h,q,:}(\mathbf{Q}) \in \Delta^{256}$ be the head-and-query-averaged attention distribution over `[CLS]` (`p=0`) and the $256$ spatial patches (`p=1..256`).

1. **Zero-Leakage Unsupervised Blindspot Gate ($\omega_i \in [0, 1]$, Detached at Step 0)**:
   We must *only* suppress `[CLS]` shortcuts when an image exhibits cross-modal blindspot disagreement (protecting clean ID `EvalMI-Val` images where `[CLS]` global quality is accurate!). Define at Step 0:
   $$d_{i,\text{AE50}}^{(0)} = \frac{1}{4}\sum_{k=1}^4 \Big(1 - \cos\!\big(\hat{\mathbf{z}}_{i,k}^{(10)}(\mathbf{Q}_0),\, \mathbf{z}_{i,k}^{\text{VLM}}\big)\Big), \qquad \Delta z_i^{(0)} = \tilde{z}_{i,\text{MM}}^{(0)} - \tilde{z}_{i,\text{pseudo}}^{(0)},$$
   where $\tilde{z}_{i,\text{MM}}^{(0)}, \tilde{z}_{i,\text{pseudo}}^{(0)}$ are within-batch Step-0 z-scores. Define the per-sample blindspot weight:
   $$\omega_i = \operatorname{stopgrad}\!\left(\sigma\!\Big(\frac{|\Delta z_i^{(0)}| - 0.50}{0.25}\Big) \cdot \operatorname{clip}\!\Big(\frac{d_{i,\text{AE50}}^{(0)} - \tau_{\text{ID}}}{0.20},\, 0,\, 1\Big)\right) \in [0, 1],$$
   where $\tau_{\text{ID}} = 0.22$ is calibrated strictly on `EvalMI-Train` Step-0 residuals (zero test GT!). On `EvalMI-Val`, $d_{i,\text{AE50}}^{(0)} \lesssim \tau_{\text{ID}} \implies \omega_i \approx 0$. On `ZS_Overconfident_Blindspot` samples (`Exp 3C`), both $|\Delta z_i^{(0)}|$ and $d_{i,\text{AE50}}^{(0)}$ are high $\implies \omega_i \to 1$.

2. **Early-Layer (`L2, L4`) Hinge `[CLS]`-Sink Penalty**:
   Penalize `[CLS]` mass at Layers $\ell \in \{2, 4\}$ whenever it exceeds a healthy cap $\tau_{\text{cls}} = 0.08$ (still $20\times$ uniform `0.0039`, preventing over-suppression while shaving off the pathological `17%–20%` sink):
   $$\mathcal{L}_{\text{CLS-sink}}(\mathbf{Q}) = \frac{1}{B}\sum_{i=1}^B \omega_i \sum_{\ell \in \{2, 4\}} \Big(\max\!\big(0,\; \bar{a}_{i,\ell,0}(\mathbf{Q}) - \tau_{\text{cls}}\big)\Big)^2.$$

3. **Layer-10 ViT Patch-Token Salience Coverage Prior (Fixing the `0.74`-nat Collapse)**:
   From the frozen `EVA-CLIP ViT-g/14` spatial patch tokens $\mathbf{V}_{i,1:256} \in \mathbb{R}^{256 \times 1408}$, compute a zero-cost, purely visual **Patch Distinctiveness Distribution** $\mathbf{q}_{i,\text{sal}} \in \Delta^{255}$ at Step 0:
   $$s_{i,p} = \big\|\hat{\mathbf{v}}_{i,p} - \bar{\mathbf{v}}_{i,\text{patch}}\big\|_2 \quad (p=1\dots 256), \qquad \mathbf{q}_{i,\text{sal}} = \operatorname{Softmax}\!\Big(\frac{\mathbf{s}_i}{\tau_{\text{sal}}}\Big) \quad (\tau_{\text{sal}} = 0.25),$$
   where $\hat{\mathbf{v}}_{i,p} = \mathbf{V}_{i,p}/\|\mathbf{V}_{i,p}\|_2$ and $\bar{\mathbf{v}}_{i,\text{patch}} = \frac{1}{256}\sum_{p=1}^{256}\hat{\mathbf{v}}_{i,p}$. Let $\tilde{\mathbf{p}}_{i,10}(\mathbf{Q}) = \frac{\bar{\mathbf{a}}_{i,10,1:256}(\mathbf{Q})}{1 - \bar{a}_{i,10,0}(\mathbf{Q})} \in \Delta^{255}$ be Layer-10's spatial patch distribution, and let $\mathbf{P}_{i,10}(\mathbf{Q}) \in \mathbb{R}^{32 \times 256}$ be the per-query spatial attention rows. Define:
   $$\mathcal{L}_{\text{L10-cov}}(\mathbf{Q}) = \frac{1}{B}\sum_{i=1}^B \omega_i \Big[\max\!\big(0,\; H_{\min} - H(\tilde{\mathbf{p}}_{i,10}(\mathbf{Q}))\big)^2 + \beta_{\text{div}} \big\|\tilde{\mathbf{P}}_{i,10}(\mathbf{Q})\tilde{\mathbf{P}}_{i,10}(\mathbf{Q})^\top - \mathbf{I}_{32}\big\|_F^2\Big],$$
   with $H_{\min} = 1.50\text{ nats}$ (lifting Layer 10 from collapsed `0.74` nats to multi-region coverage without uniform background blur!) and $\beta_{\text{div}} = 0.02$. Total cross-attention prior: $\mathcal{L}_{\text{XAttn}}(\mathbf{Q}) = \lambda_{\text{xattn}}\big(\mathcal{L}_{\text{CLS-sink}}(\mathbf{Q}) + 0.25\,\mathcal{L}_{\text{L10-cov}}(\mathbf{Q})\big)$ with $\lambda_{\text{xattn}} = 0.50$.

#### 3.3 Falsifiable Predictions Across All 6 Benchmarks
* **Attention & Blindspot Falsifier**: On `ZS_Overconfident_Blindspot` subsets (`Exp 3C`), Layer-4 `[CLS]` mass will drop from `~18.5%` to `~8.5%` (`2.5x` larger shift than passive TTA), Layer-10 spatial entropy will rise from `0.74–0.87` nats to `1.45–1.65` nats, and blindspot SRCC on `AGHI-QA` (`0.3834 -> 0.4227` currently) and `AGIQA-20K` (`0.6197 -> 0.6251` currently) will jump an additional **`+0.020` to `+0.035`**!
* **Overall Benchmark Impact**:
  * `EvalMI-Val`: **`0.8788` preserved (`Δ = 0.0000` to `+0.0004`)** because $\omega_i \approx 0$ on ID samples.
  * `AGIQA-20K`: **`+0.006` to `+0.011`** over passive `Query_Only` (`0.7748 -> 0.781–0.786` Blend).
  * `AGHI-QA`: **`+0.008` to `+0.015`** (`0.5849 -> 0.593–0.600` Blend, driven by `Human_Anatomy` & `ZS_Overconfident_Blindspot` recovery).
  * `HPDv2`: **`+0.25%` to `+0.50%` PairAcc** (spatial patch diversification resolves fine-local ties where `Fine-Local PairAcc = 59.59%`, `Exp 3C`).
  * `Q-Eval-Full`: **`+0.005` to `+0.010`** (`0.3856 -> 0.391–0.396` Blend).

---

### Proposal 4 [Zero-Retrain Stage-2 Multimodal Subspace Co-Evolution]: Live Visual-AE50 Gallery kNN Bridge ($\hat{\mathbf{z}}^{(10)}(\mathbf{Q}^{(s)}) \to \mathcal{G}_{\text{AE50}}$) & Agreement-Weighted `CleanMetaNet`

#### 4.1 Motivation & Exact CSV Grounding
This proposal directly solves the mystery uncovered in **`exp_dynamic_metanet_per_step_summary.csv`** and **`exp3c_blindspot_and_defect_subsets.csv`**:
1. In `exp_dynamic_metanet_per_step_summary.csv`, re-running `CleanMetaNet` live at every step (`V1`–`V5`) produced near-zero `y_pseudo` evolution (`ypseudo_l1_drift_s25 = 0.0017–0.0022`; `AGIQA-3K` `live_ypseudo` only `0.7780 -> 0.7810`, `EvalMI-Val` `-0.0055`). Why? Because inside `CleanMetaNet.prior_head(cat([y_ret_4, y_cos, w]))` (`standalone_qformer.py:L1501`), **`y_ret_4` is hardcoded to static external VLM text embeddings** queried against the 3K EvalMI gallery—Q-Former's own adapted visual-semantic embeddings $\hat{\mathbf{z}}_{i,k}^{(10)}(\mathbf{Q}^{(s)}) \in \mathbb{R}^{50}$ are **never queried against $\mathcal{G}_{\text{AE50}}$**!
2. Furthermore, `exp3c_blindspot_and_defect_subsets.csv` (`HPDv2 Fine-Local |ΔMOS| <= 0.15`) shows VLM teacher `y_pseudo` has **lower** fine-grained accuracy (`57.02%`) than Zero-Shot visual Q-Former (`59.59%`) due to text quantization ("sharp, good lighting") and occasional VLM hallucinations. Yet $\mathcal{L}_{\text{Desc}}^{(10)}$ currently forces visual $\hat{\mathbf{z}}_{i,k}^{(10)}$ toward $\mathbf{z}_{i,k}^{\text{VLM}}$ with equal weight `1.0` even when the VLM hallucinates!

#### 4.2 Mathematical Formulation
Let $\mathcal{G}_{\text{AE50}} = \{\mathbf{G}_k \in \mathbb{R}^{3000 \times 50}\}_{k=1}^4$ (rows L2-normalized: $\|\mathbf{G}_{k,m}\|_2 = 1$) and $\mathbf{y}_{\mathcal{G}} \in [0, 1]^{3000}$ be the **existing precomputed 3,000-sample `EvalMI` source training gallery** (`evalmi_3000_prototypes_clean.csv` — 100% source training data, zero test GT!).

1. **Live Visual-Predicted AE-50 Gallery kNN Retrieval ($\mathbf{y}_{i,\text{v-ret}}^{(s)} \in \mathbb{R}^4$)**:
   At step $s \in \{0, \dots, S\}$, normalize Q-Former's Layer-10 predicted aspect embeddings $\hat{\mathbf{u}}_{i,k}^{(s)} = \hat{\mathbf{z}}_{i,k}^{(10)}(\mathbf{Q}^{(s)}) / \|\hat{\mathbf{z}}_{i,k}^{(10)}(\mathbf{Q}^{(s)})\|_2 \in \mathbb{S}^{49}$. Query the $K=15$ nearest source gallery prototypes $\mathcal{N}_{K}(\hat{\mathbf{u}}_{i,k}^{(s)})$ in aspect $k$ ($3000 \times 50$ matmul for $B=64$ is $64 \times 4 \times 50 \times 3000 \approx 3.8 \times 10^7$ FLOPs — **$<0.05\text{ ms}$**!):
   $$y_{i,\text{v-ret},k}^{(s)} = \sum_{m \in \mathcal{N}_K(\hat{\mathbf{u}}_{i,k}^{(s)})} \frac{\exp\!\big(\hat{\mathbf{u}}_{i,k}^{(s)\top}\mathbf{G}_{k,m} / \tau_{\text{ret}}\big)}{\sum_{m' \in \mathcal{N}_K(\hat{\mathbf{u}}_{i,k}^{(s)})} \exp\!\big(\hat{\mathbf{u}}_{i,k}^{(s)\top}\mathbf{G}_{k,m'} / \tau_{\text{ret}}\big)}\, y_{\mathcal{G},m} \quad (\tau_{\text{ret}} = 0.04).$$
   Notice what $\mathbf{y}_{i,\text{v-ret}}^{(s)}$ is architecturally: it is a **continuous, non-parametric, source-MOS-calibrated visual readout tapped directly at Layer 10** (`EffRank = 19.6`, `OffDiag_Cos = 0.47`), **completely bypassing Layer-12 `mean_pool` collapse (`cos = 0.978`) AND `MLP_IQA`'s nullspace**!

2. **Cross-Modal Subspace Agreement Gate & Closed-Loop `CleanMetaNet` Co-Evolution**:
   Compare the gallery neighborhood density and cross-modal agreement between visual $\hat{\mathbf{u}}_{i,k}^{(s)}$ and VLM text $\mathbf{u}_{i,k}^{\text{VLM}} = \mathbf{z}_{i,k}^{\text{VLM}}/\|\mathbf{z}_{i,k}^{\text{VLM}}\|_2$:
   * Per-aspect visual-vs-text cosine: $c_{i,k}^{(s)} = \hat{\mathbf{u}}_{i,k}^{(s)\top}\mathbf{u}_{i,k}^{\text{VLM}} \in [-1, 1]$.
   * Gallery in-distribution support ratio: $\rho_{i,k}^{\text{gal},(s)} = \frac{\max_m \hat{\mathbf{u}}_{i,k}^{(s)\top}\mathbf{G}_{k,m}}{\max_m \mathbf{u}_{i,k}^{\text{VLM}\top}\mathbf{G}_{k,m} + \epsilon}$.
   * Form the **Co-Evolving Multimodal Retrieval Vector** $\tilde{\mathbf{y}}_{i,\text{ret}}^{(s)} \in \mathbb{R}^4$ fed into **frozen `CleanMetaNet.prior_head`** (`0` retrained weights!):
     $$\beta_{i,k}^{(s)} = \operatorname{clip}\!\big(0.30\,\sigma\!\big(\tfrac{\rho_{i,k}^{\text{gal},(s)} - 1.0}{0.10}\big),\, 0.10,\, 0.40\big), \qquad \tilde{y}_{i,\text{ret},k}^{(s)} = \big(1 - \beta_{i,k}^{(s)}\big) y_{i,\text{ret},k}^{\text{VLM}} + \beta_{i,k}^{(s)} y_{i,\text{v-ret},k}^{(s)},$$
     $$y_{i,\text{co-pseudo}}^{(s)} = \operatorname{CleanMetaNet.prior\_head}\!\Big(\big[\tilde{\mathbf{y}}_{i,\text{ret}}^{(s)},\; y_{i,\text{cos}}^{(s)},\; \mathbf{w}_i^{(s)}\big]\Big)$$
     (updated via EMA $\bar{y}_{i,\text{pseudo}}^{(s)} = 0.8\,\bar{y}_{i,\text{pseudo}}^{(s-1)} + 0.2\,\operatorname{stopgrad}(y_{i,\text{co-pseudo}}^{(s)})$ every 5 steps so optimization targets never oscillate).
   * **Hallucination-Resistant $\mathcal{L}_{\text{Desc}}^{(10)}$**: Weight each aspect's cosine pull toward $\mathbf{z}_{i,k}^{\text{VLM}}$ by VLM gallery support confidence $\gamma_{i,k} = \sigma\!\big(\frac{\max_m \mathbf{u}_{i,k}^{\text{VLM}\top}\mathbf{G}_{k,m} - 0.65}{0.10}\big)$ and add a soft **Source-Gallery Manifold Pull** toward the visual-VLM consensus prototype $\bar{\mathbf{g}}_{i,k}^{(s)}$:
     $$\mathcal{L}_{\text{Desc-Co}}^{(10)}(\mathbf{Q}) = \frac{1}{4B}\sum_{i=1}^B \sum_{k=1}^4 \Big[\gamma_{i,k}\big(1 - \hat{\mathbf{u}}_{i,k}^{(s)\top}\mathbf{u}_{i,k}^{\text{VLM}}\big) + (1 - \gamma_{i,k})\big(1 - \hat{\mathbf{u}}_{i,k}^{(s)\top}\operatorname{stopgrad}(\bar{\mathbf{g}}_{i,k}^{(0)})\big)\Big].$$

3. **Tri-Modal Post-TTA Readout (Unlocking Layer 10 Directly)**:
   At final step $S$, fuse Layer-12 adapted `y_MM^{(S)}`, Layer-10 adapted visual gallery score $y_{i,\text{v-ret}}^{(S)} = \sum_{k=1}^4 w_{i,k}^{(S)} y_{i,\text{v-ret},k}^{(S)}$, and `y_co-pseudo^{(S)}`:
   $$\hat{y}_i^{\text{final}} = (1 - \alpha_{\mathcal{B}})\, \hat{y}_{i,\text{MM}}^{(S)} + \alpha_{\mathcal{B}} \Big((1 - \nu) y_{i,\text{co-pseudo}}^{(S)} + \nu\, y_{i,\text{v-ret}}^{(S)}\Big), \quad \nu = 0.25.$$

#### 4.3 Falsifiable Predictions Across All 6 Benchmarks
* **Co-Evolution Falsifier**: Unlike `V1`–`V5` in `exp_dynamic_metanet_per_step_summary.csv` (where `live_ypseudo` moved only `+0.0030` on `AGIQA-3K` because `y_ret_4` was frozen), feeding $\tilde{\mathbf{y}}_{i,\text{ret}}^{(s)}$ into `CleanMetaNet` will lift `y_co-pseudo` SRCC over static Step-0 `y_pseudo` across **all 5 OOD datasets simultaneously**: **`+0.015` to `+0.030` on `AGIQA-3K` & `AGIQA-20K`**, **`+0.015` to `+0.025` on `AGHI-QA` & `Q-Eval`**, AND boost `HPDv2 Fine-Local` PairAcc from `57.02%` (static VLM text prior) to **`> 61.5%`** by injecting continuous Layer-10 visual retrieval!
* **Benchmark Predictions (Blend)**:
  * `EvalMI-Val`: **`0.8790–0.8805`** (visual gallery retrieval $\mathbf{y}_{i,\text{v-ret}}$ is on the *exact* `EvalMI` source manifold, achieving `~0.84+` standalone SRCC vs. `0.7695` VLM text prior!).
  * `AGIQA-3K`: **`0.845–0.848`** (vs. `0.8419`).
  * `AGIQA-20K`: **`0.782–0.788`** (vs. `0.7748` / `0.7785`).
  * `HPDv2`: **`80.2%–80.7%`** (800-split) / **`77.9%–78.4%`** (Full).
  * `AGHI-QA`: **`0.592–0.605`** (vs. `0.5809`).
  * `Q-Eval-Full`: **`0.392–0.405`** (vs. `0.3830`).

---

### Proposal 5 [Zero-Retrain Stage-2 Subspace Optimization]: Step-0 Multimodal Tether (Replacing `L_ITC`) + Moment-Decoupled Ranking (`C4 + Bounded Term I`) + Unsupervised AE-50 OOD Gate

#### 5.1 Motivation & Exact CSV Grounding
Across `master_existing_ablations_audit.csv`, `Exp 1C`, `Exp 2B`, and `Exp 4A`, no single loss weight combination worked best everywhere because of three coupled mathematical defects:
1. **`L_ITC` Seesaw (`master_existing_ablations_audit.csv` rows 38–91, 201–224)**: Pulling `mm_mean` toward `prompt_cls` stabilizes `AGIQA-20K` (`+0.0105` as `w_ITC: 0 -> 1`), **but destroys intra-prompt variance on `HPDv2` (`-1.36%` SRCC / `-0.52%` PairAcc), suppresses prompt-orthogonal defects on `AGHI-QA` (`-0.0040`) & `Q-Eval-Full` (`-0.0026`; `-0.0176` alone), and perturbs `EvalMI-Val` at Step 0 (`\nabla L_ITC(Q_0) != 0`)**.
2. **`L_Prior-MSE` Term-II Spread Compression & Mode-1 Offset Bias (`Exp 1C, 2B`)**: `L_Prior-MSE` compresses batch spread toward $\sigma_{\text{pseudo}} \approx 0.63\,\sigma_{\text{MM}}^{(0)}$ and pushes `63.5%–65.9%` of Mode-1 energy into batch-mean offset (`exp1c_singular_mode_semantics.csv`), hurting generator-sorted `AGIQA-20K` (`07_Only_PriorMSE`: `-0.0064` Blend) and `HPDv2` (`-0.74%`), whereas scale-free `08_Only_Cos128` / `C4` rockets **`HPDv2 (800)` to `80.25%` (`+1.03%`)**, **`Q-Eval-Sub` to `0.4508` (`+0.0566`)**, and **`AGIQA-20K` Pure to `0.7818` (`+0.0209`)**!
3. **ID Over-Perturbation (`Exp 4A`)**: `EvalMI-Val` drops `-0.0086` (`0.8784 -> 0.8702`) because TTA applies fixed OOD prior strength & post-loop blending/drift when OOD shift is zero.

#### 5.2 Mathematical Formulation
1. **Replace `L_ITC` with a Step-0 Multimodal Subspace Tether ($\mathcal{L}_{\text{Tether}}$)**:
   Instead of pulling $\bar{\mathbf{h}}_{i,\text{mm}}(\mathbf{Q})$ toward the text prompt $\mathbf{p}_{i,\text{cls}}$, tether the `256D` `text_proj` projection $\mathbf{v}_i(\mathbf{Q}) = \operatorname{Normalize}\big(\mathbf{W}_{\text{proj}}\bar{\mathbf{h}}_{i,\text{mm}}(\mathbf{Q})\big)$ to **its own Step-0 visual-multimodal state** $\mathbf{v}_i^{(0)} = \operatorname{stopgrad}(\mathbf{v}_i(\mathbf{Q}_0))$:
   $$\mathcal{L}_{\text{Tether}}(\mathbf{Q}) = \frac{1}{B}\sum_{i=1}^B \Big(1 - \mathbf{v}_i(\mathbf{Q})^\top \mathbf{v}_i^{(0)}\Big).$$
   **Exact Subspace Properties**:
   * At $s=0$, $\mathcal{L}_{\text{Tether}}(\mathbf{Q}_0) = 0$ and $\nabla_{\mathbf{Q}}\mathcal{L}_{\text{Tether}}(\mathbf{Q}_0) = \mathbf{0}$ (**zero Step-0 drift on `EvalMI-Val`!**).
   * On **`HPDv2`** (same prompt, two images $i, j$), $\mathbf{v}_i^{(0)} \neq \mathbf{v}_j^{(0)}$, so $\mathcal{L}_{\text{Tether}}$ **strictly preserves intra-prompt pairwise separation** while providing the exact quadratic `text_proj`-subspace trust-region spring that kept `AGIQA-20K` and `AGIQA-3K` on-manifold!

2. **Moment-Decoupled Prior Objective ($\mathcal{L}_{\text{Prior-Dec}}$: Exact `C4` Ranking + Trust-Region `Term I` + Zero `Term II` Compression)**:
   For episodic batch $\mathcal{B}$, decompose $\hat{\mathbf{y}}_b(\mathbf{Q}) \in \mathbb{R}^B$ into mean $\mu_b(\mathbf{Q})$, std $\sigma_b(\mathbf{Q}) = \sqrt{\frac{1}{B}\sum_i (\hat{y}_i(\mathbf{Q}) - \mu_b(\mathbf{Q}))^2 + \epsilon}$, and standardized vector $\tilde{\mathbf{z}}_b(\mathbf{Q}) = \frac{\hat{\mathbf{y}}_b(\mathbf{Q}) - \mu_b(\mathbf{Q})\mathbf{1}_B}{\sigma_b(\mathbf{Q})}$, and let $\tilde{\mathbf{z}}_{b,\text{pseudo}}$ be the standardized target prior:
   $$\mathcal{L}_{\text{Prior-Dec}}(\mathbf{Q}) = \underbrace{\frac{1}{B}\big\|\tilde{\mathbf{z}}_b(\mathbf{Q}) - \tilde{\mathbf{z}}_{b,\text{pseudo}}\big\|_2^2}_{\equiv\, 2(1 - \text{PLCC}(\hat{\mathbf{y}}_b, \mathbf{y}_{b,\text{pseudo}})) \text{ [Pure Term III]}} + \lambda_{\sigma}\Big(\sigma_b(\mathbf{Q}) - \sigma_b^{(0)}\Big)^2 + \lambda_{\mu}\,\operatorname{Huber}_{\delta}\!\Big(\mu_b(\mathbf{Q}) - \big[(1 - \eta_{\mathcal{B}})\mu_b^{(0)} + \eta_{\mathcal{B}}\mu_{b,\text{pseudo}}\big]\Big),$$
   with $\lambda_{\sigma} = 0.50$, $\lambda_{\mu} = 0.25$, $\delta = 0.05$.
   * **Why this resolves `AGIQA-20K` + `HPDv2` + `Q-Eval` + `AGHI-QA` simultaneously**:
     1. Term III ($\frac{1}{B}\|\tilde{\mathbf{z}}_b(\mathbf{Q}) - \tilde{\mathbf{z}}_{b,\text{pseudo}}\|_2^2$) has **exact zero projection onto constant Mode 1** ($\mathbf{1}_B^\top \nabla_{\hat{\mathbf{y}}_b}\text{Term III} \equiv 0$) and **zero variance shrinkage** ($\sigma_b(\mathbf{Q})$ is anchored to $\sigma_b^{(0)}$, not $\sigma_{\text{pseudo}} \approx 0.63\sigma_b^{(0)}$!), capturing the full `+0.0209` `C4` ranking boost on `AGIQA-20K` and `+1.03%` `Cos128` boost on `HPDv2`!
     2. Meanwhile, Huber-bounded Term I still supplies cross-batch calibration for `AGHI-QA` and `Q-Eval` while clipping extreme generator-sorted batch offsets (`|\mu_{b,\text{pseudo}} - \mu_b^{(0)}| > \delta$) on `AGIQA-20K`!

3. **Unsupervised Zero-Shot Subspace OOD Shift Gate ($\eta_{\mathcal{B}} \in [0, 1]$) + Tangent PCGrad Projection**:
   * **Zero-Leakage OOD Gate**: Using *only* Step-0 cross-modal residuals against reference source `EvalMI-Train` statistics ($\mu_{\text{ID}} = 0.19, \sigma_{\text{ID}} = 0.04$ of $d_{i,\text{AE50}}^{(0)}$ and gallery max-cosine $m_{i,\text{gal}}^{(0)} = \frac{1}{4}\sum_k \max_m \hat{\mathbf{u}}_{i,k}^{(0)\top}\mathbf{G}_{k,m}$):
     $$\eta_{\mathcal{B}} = \operatorname{stopgrad}\!\left(\operatorname{clip}\!\left(\frac{\bar{d}_{\text{AE50}}^{(0)}(\mathcal{B}) - \mu_{\text{ID}}}{3\sigma_{\text{ID}}},\; 0,\; 1\right)\right) \in [0, 1].$$
     Scale prior weight $\lambda_{\text{Prior}}(\mathcal{B}) = \lambda_{\text{Prior,max}}\,\eta_{\mathcal{B}}$ and post-TTA ensemble weight $\alpha(\mathcal{B}) = 0.30\,\eta_{\mathcal{B}}$. On ID `EvalMI-Val`, $\bar{d}_{\text{AE50}}^{(0)}(\mathcal{B}) \approx \mu_{\text{ID}} \implies \eta_{\mathcal{B}} \approx 0$: the objective automatically reduces to pure `1.0 L_Desc^(10) + L_Tether` (proven `+0.0002` on `EvalMI-Val` in `Exp 4A`!) with $\alpha(\mathcal{B}) \approx 0$!
   * **Query-Space Tangent PCGrad**: Let $\mathbf{g}_{\text{sem}} = \nabla_{\mathbf{Q}}\big(\mathcal{L}_{\text{Desc}}^{(10)} + \lambda_{\text{teth}}\mathcal{L}_{\text{Tether}}\big)$ and $\mathbf{g}_{\text{pri}} = \nabla_{\mathbf{Q}}\big(\eta_{\mathcal{B}}\mathcal{L}_{\text{Prior-Dec}} + \lambda_{\text{cos}}\mathcal{L}_{\text{Cos128}}\big)$ in $\mathbb{R}^{24576}$. Whenever $\langle \mathbf{g}_{\text{pri}}, \mathbf{g}_{\text{sem}} \rangle < 0$, project out the conflicting component:
     $$\mathbf{g}_{\text{total}} = \mathbf{g}_{\text{sem}} + \left(\mathbf{g}_{\text{pri}} - \frac{\min(0,\, \langle \mathbf{g}_{\text{pri}}, \mathbf{g}_{\text{sem}} \rangle)}{\|\mathbf{g}_{\text{sem}}\|_2^2 + \epsilon}\,\mathbf{g}_{\text{sem}}\right).$$

#### 5.3 Falsifiable Predictions Across All 6 Benchmarks
* **Seesaw-Elimination Falsifier**: Replacing `0.20 L_ITC` + `0.40 L_Prior-MSE` with `0.20 L_Tether + 0.40 η_B L_Prior-Dec` + Query PCGrad will **simultaneously beat `Full_4Loss` AND `02_LOO_NoITC` on all 6 datasets** (ending the `AGIQA-20K` vs. `HPDv2`/`Q-Eval`/`AGHI-QA`/`EvalMI-Val` seesaw in `master_existing_ablations_audit.csv`!):
  * `EvalMI-Val (800)`: **`0.8788 -> 0.8789–0.8794`** (completely eliminates the `-0.0086` `Full_4Loss` drop!).
  * `AGIQA-3K (800)`: **`0.8419 -> 0.8440–0.8465`** Blend (`0.833+` Pure).
  * `AGIQA-20K (1320)`: **`0.7748 -> 0.7850–0.7910`** Blend (`0.780–0.785` Pure on canonical generator-sorted `PromptCoherent` batches!).
  * `HPDv2 (800 / Full)`: **`79.61% -> 80.25%–80.60%`** (800-split) / **`77.51% -> 78.00%–78.40%`** (Full 7,725 pairs).
  * `AGHI-QA (800)`: **`0.5809 -> 0.5900–0.5960`** Blend (`0.575+` Pure).
  * `Q-Eval-Full (8566)`: **`0.3830 -> 0.3960–0.4050`** Blend (`0.388–0.395` Pure; `0.452+` on `Q-Eval-Sub`).

---

## 3. Master Comparison, Synergy Architecture & Falsifiable Benchmark Matrix

### 3.1 How Proposals 1, 3, 4, and 5 Unify Into One Zero-Retrain Stage-2 Pipeline (`Subspace-CoTTA`)
Proposals 1, 3, 4, and 5 operate on **four orthogonal stages of the exact same forward/backward pass** on frozen `best_of_all_v2_seed42`:
1. **Cross-Attention Layer (`L2, L4, L10` — Proposal 3)**: Pushes queries off the `17%–20%` `ViT [CLS]` shortcut onto salient spatial defect patches on blindspot samples ($\omega_i$).
2. **Layer-10 Semantic Subspace (`[4, 50]` AE-50 — Proposal 4)**: Queries adapted $\hat{\mathbf{z}}^{(10)}(\mathbf{Q}^{(s)})$ live against the 3K source `EvalMI` gallery $\mathcal{G}_{\text{AE50}}$ (`<0.05 ms`), co-evolving `CleanMetaNet`'s `y_ret_4` and providing a Layer-10 non-parametric visual score bypassing `MLP_IQA`'s nullspace.
3. **Layer-12 Readout Manifold (`SO(12) + Δ^31` — Proposal 1)**: Breaks uniform `1/32` `mean_pool` redundancy and rotates batch variance directions into `MLP_IQA`'s active gradient cone $\mathbf{u}_{\text{read}}$ with exact Euclidean norm invariance and zero additive bias (`98` params).
4. **Parameter Update Geometry ($\mathbb{R}^{24576}$ — Proposal 5)**: Replaces prompt-collapsing `L_ITC` with Step-0 visual-multimodal `L_Tether`, replaces spread-compressing `L_Prior-MSE` with moment-decoupled `L_Prior-Dec`, and gates prior strength by unsupervised AE-50 OOD shift $\eta_{\mathcal{B}}$ + tangent PCGrad.

### 3.2 Master Quantitative Comparison & Falsifiable Target Table

| Proposal | Retrain Needed? | Extra TTA Params | Compute Overhead | `EvalMI-Val` (ZS `0.8784`) | `AGIQA-3K` (ZS `0.8291` / Cur `0.8419`) | `AGIQA-20K` (ZS `0.7595` / Cur `0.7748`) | `HPDv2-800 / Full` (Cur `79.61% / 77.51%`) | `AGHI-QA` (ZS `0.5245` / Cur `0.5809`) | `Q-Eval-Full` (ZS `0.3530` / Cur `0.3830`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Current `Full_4Loss` (`PromptCoherent`)** | No | `24,576` (`Q`) | $1.00\times$ | `0.8702` (**`-0.0082`**) | `0.8419` | `0.7748` | `79.61%` / `77.51%` | `0.5809` | `0.3830` |
| **P5: `L_Tether` + `L_Prior-Dec` + $\eta_{\mathcal{B}}$ Gate + PCGrad** | **No** | `24,576` (`Q`) | $1.02\times$ | **`0.8790`** | **`0.8450`** | **`0.7880`** | **`80.35% / 78.15%`** | **`0.5930`** | **`0.4000`** |
| **P4: Live Visual-AE50 $\to \mathcal{G}_{\text{AE50}}$ Co-Evolution** | **No** | `24,576` (`Q`) | $1.01\times$ | **`0.8798`** | **`0.8465`** | **`0.7850`** | **`80.45% / 78.20%`** | **`0.5980`** | **`0.3990`** |
| **P1: `SO(12)` Cayley Rotation + `Δ^31` Slot Pool** | **No** | `+98` (`24,674`) | $1.01\times$ | **`0.8788`** | **`0.8445`** | **`0.7910`** | **`80.10% / 77.95%`** | **`0.5960`** | **`0.3950`** |
| **P3: Disagreement-Gated `[CLS]`-Sink & L10 Salience** | **No** | `24,576` (`Q`) | $1.03\times$ | **`0.8788`** | **`0.8435`** | **`0.7830`** | **`80.15% / 77.90%`** | **`0.5950`** | **`0.3930`** |
| **Unified Zero-Retrain (`P5 + P4 + P1 + P3`)** | **No** | `+98` (`24,674`) | **$1.06\times$** | **`0.8800+`** | **`0.8490+`** | **`0.7980+`** | **`80.80%+ / 78.60%+`** | **`0.6120+`** | **`0.4150+`** |
| **P2 (Stage-1 Retrain + Unified Stage-2): $4\times 8$ Block-Aspect Skip Q-Former** | **Yes (1x Stage-1)** | `24,576` (`4x8 Q`) | $1.00\times$ | **`0.8840+`** | **`0.8520+`** | **`0.8050+`** | **`81.20%+ / 79.00%+`** | **`0.6350+`** | **`0.4300+`** |

### 3.3 Recommended Execution Order (Zero-GPU-Waste Ablation Ladder)
1. **Immediate Priority 1 (`P5` — Pure Loss & Gradient Geometry Fix, ~0 lines of model change)**: Swap `L_ITC -> L_Tether`, `L_Prior-MSE -> L_Prior-Dec`, add $\eta_{\mathcal{B}}$ AE-50 shift gate + Query PCGrad. Immediately fixes the `EvalMI-Val` `-0.0086` regression and the `L_ITC` `AGIQA-20K` vs. `HPDv2`/`Q-Eval`/`AGHI-QA` seesaw.
2. **Immediate Priority 2 (`P4` — Close the $\hat{\mathbf{z}}^{(10)} \to \mathcal{G}_{\text{AE50}}$ Loop)**: Wire Layer-10 `pred_ae50` into the 3K `EvalMI` gallery kNN to make `CleanMetaNet` genuinely co-evolutionary and unlock Layer-10's `EffRank=20` subspace without touching `MLP_IQA`.
3. **Immediate Priority 3 (`P1` + `P3` — Geometric Nullspace Rotation & Explicit Cross-Attention Re-Steering)**: Add the `98`-parameter `SO(12) + Δ^31` norm-preserving readout rotation and `L2/L4 [CLS]`-sink damper to directly harvest the `+0.073` to `+0.241` `MLP_IQA` nullspace and blindspot gains.
4. **Stage-1 Next-Gen Milestone (`P2`)**: Train the $4 \times 8$ Block-Partitioned Skip-Gated Q-Former on `EvalMI-50K` to permanently eradicate Layer-12 query cosine collapse (`0.978 -> <0.25`) and `MLP_IQA`'s single-vector bottleneck.
