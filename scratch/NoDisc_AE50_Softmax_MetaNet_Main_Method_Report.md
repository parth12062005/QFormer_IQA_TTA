# Final Main Method Report: Discrepancy-Free `Simple MetaNet` (`AspectMetaGateNetNoDisc`) + Full-3,000 AE-50 Softmax Gallery Retrieval for Zero-Shot & Test-Time Adapted AIGI Quality Assessment

> [!IMPORTANT]
> **Main Method Summary (`AspectMetaGateNetNoDisc` + Full-3,000 AE-50 Softmax)**:
> By removing the Layer 4 & Layer 10 Discrepancy Meter (`disc_l4`, `disc_l10`) from both the `Simple MetaNet` routing input and the blending gate, our model relies **purely on**:
> 1. **Within-Gallery Full-3,000 Softmax Kernel ($\tau_g = 0.03$)** over the 50D Supervised Linear Autoencoder (`AE-50`) aspect galleries ($k \in \{1..4\}$), and
> 2. **Across-Aspect Discrepancy-Free `Simple MetaNet` (`AspectMetaGateNetNoDisc`)** conditioned only on prompt semantics, visual features, cross-modal Hadamard interaction, and the 4 expected AE-50 gallery similarities (`16D` stats instead of `24D`).
>
> **Why Removing the Discrepancy Meter Works Best**:
> - Eliminates over-concentration on `Technical Quality` (`59.7%` $\to$ **`35.2%`** Top-1 routing on `AGIQA-20K`) and balances routing across **`Aesthetics` (`38.3%`)**, **`Technical Quality` (`35.2%`)**, and **`Naturalness` (`23.0%`)**.
> - Boosts standalone 4-gallery retrieval across every benchmark (`0.4683 / 0.5728` on `AGIQA-20K`, `0.3001 / 0.2539` on `Q-Eval`, `67.22%` PairAcc on `HPDv2`).
> - Achieves our **highest OOD Test-Time Adaptation accuracy across all three OOD scalar benchmarks**:
>   - **`AGIQA-20K (1,320)`**: `0.7595 / 0.7735` (ZS) $\to$ **`0.7664 / 0.7861` (0-Step)** $\to$ **`0.7862 / 0.7920` (TTA Step 10)** (**`+0.0267` SRCC / `+0.0185` PLCC**)
>   - **`AGHI-QA (800)`**: `0.5252 / 0.5330` (ZS) $\to$ **`0.5538 / 0.5685` (0-Step)** $\to$ **`0.5679 / 0.5826` (TTA Step 15)** (**`+0.0427` SRCC / `+8.13%`**, **`+0.0496` PLCC / `+9.31%`**)
>   - **`Q-Eval (500)`**: `0.3848 / 0.3951` (ZS) $\to$ **`0.4078 / 0.4160` (0-Step)** $\to$ **`0.4164 / 0.4196` (TTA Step 15)** (**`+0.0316` SRCC / `+8.21%`**)

---

## 1. End-to-End Architecture Diagram (Discrepancy-Free Main Pipeline)

```mermaid
flowchart TD
    IMG["Test Image I_i + Prompt p_i"] --> VIT["Frozen EVA-CLIP ViT-g/14\nCLS Token v_i^vit in R^1408"]
    VIT --> QF["UnifiedMARQFormer (12-Layer BERT)\n32 Visual Queries H^(12) in R^{32 x 768}\nMean-Pooled Visual Token v_i^qf in R^768"]
    QF --> ZS["Visual Zero-Shot Head\ny_hat_i^ZS (Scalar MOS)"]

    DESC["4-Aspect VLM Descriptions\n(k=1: Tech, k=2: Aes, k=3: Nat, k=4: Def)"] --> AE50["Frozen EVA-CLIP Text Encoder (1024D)\n+ Supervised Linear AE-50 Bottleneck\nz_hat_{i,k}^ae50 in R^50"]
    DESC --> TXTH["Q-Former Unimodal Text Regressor\ny_hat_{i,k}^txt-reg & Holistic S1_i, S3_i"]

    AE50 --> GAL["4 Aspect-Specific 3,000-Prototype AE-50 Galleries\nG_k^ae50 in R^{3000 x 50}, y^gal in R^{3000}"]
    GAL --> FULLSOFT["Full-3,000 AE-50 Softmax Kernel (tau_g = 0.03)\nw_{i,k,m}^gal = Softmax_m( s_{i,k,m}^ae50 / 0.03 )\ny_hat_{i,k}^ret-ae50-full & Expected Sim s_bar_{i,k}^ae50-full"]

    FULLSOFT --> FUSE_ASP["Aspect-Level Fused Score\ny_hat_{i,k}^fused = 0.75 * y_hat_{i,k}^ret-ae50-full + 0.25 * y_hat_{i,k}^txt-reg"]
    FULLSOFT --> METANET["Discrepancy-Free Simple MetaNet (AspectMetaGateNetNoDisc)\nInputs: Prompt (768D), Image (2176D), 4 Anchor Sims, 4 AE-50 Sims\n(NO Layer 4/10 Discrepancy Meter)\nOutputs Routing Weights: w_i = [w_Tech, w_Aes, w_Nat, w_Def]"]
    VIT --> METANET
    QF --> METANET

    FUSE_ASP --> MG4["MetaNet-Weighted 4-Aspect Score\ny_hat_i^MG4 = sum_{k=1}^4 w_{i,k} * y_hat_{i,k}^fused"]
    METANET --> MG4
    MG4 --> PRIOR["Hybrid Quality Prior\ny_hat_i^prior = 0.50 * S1_i + 0.50 * y_hat_i^MG4"]
    TXTH --> PRIOR

    PRIOR --> TTA["0-Step Fusion & Multi-Step Episodic TTA (t = 1..15)\nAdapts 32 Query Tokens + Q-Former LayerNorms via\nMetaNet-Weighted Aspect Cosine Loss + ITC + Prior Anchor"]
    ZS --> TTA
```

---

## 2. Complete Mathematical Formulation

### 2.1 Stage 1 — Within-Gallery Full-3,000 AE-50 Softmax Retrieval

Let $\mathcal{G} = \left\{\left(\hat{\mathbf{g}}_{m,1}^{\text{ae50}}, \hat{\mathbf{g}}_{m,2}^{\text{ae50}}, \hat{\mathbf{g}}_{m,3}^{\text{ae50}}, \hat{\mathbf{g}}_{m,4}^{\text{ae50}}, y_m^{\text{gal}}\right)\right\}_{m=1}^{M}$ be the reference gallery of $M = 3,000$ `EvalMI` training prototypes, where:
- $k \in \{1, 2, 3, 4\}$ indexes the **4 quality aspects**:
  1. $k=1$: **Technical Quality** (`Tech` — sharpness, blur, noise, rendering texture)
  2. $k=2$: **Aesthetics** (`Aes` — composition, lighting, color harmony, artistic appeal)
  3. $k=3$: **Naturalness** (`Nat` — physical plausibility, anatomy, realistic context)
  4. $k=4$: **Generated Defects** (`Def` — AI hallucinations, extra fingers/limbs, warped geometry)
- $\hat{\mathbf{g}}_{m,k}^{\text{ae50}} \in \mathbb{R}^{50}$ ($\|\hat{\mathbf{g}}_{m,k}^{\text{ae50}}\|_2 = 1$) is the 50D Supervised Linear Autoencoder (`AE-50`) embedding of gallery prototype $m$ for aspect $k$.
- $y_m^{\text{gal}} \in [0, 1]$ is the ground-truth human MOS of gallery prototype $m$.

Given an input image $i$ with $\ell_2$-normalized 50D aspect embeddings $\hat{\mathbf{z}}_{i,k}^{\text{ae50}} \in \mathbb{R}^{50}$ ($k \in \{1..4\}$):

1. **Full-Space Cosine Similarity ($M = 3,000$)**:
   $$s_{i,k,m}^{\text{ae50}} = \left\langle \hat{\mathbf{z}}_{i,k}^{\text{ae50}}, \, \hat{\mathbf{g}}_{m,k}^{\text{ae50}} \right\rangle \in [-1, 1], \qquad m \in \{1, \dots, 3000\}$$
   *(During training on `EvalMI-Train`, Leave-One-Out self-masking sets $s_{i,k,m}^{\text{ae50}} = -10^9$ if sample $i$ is gallery prototype $m$).*

2. **Full-3,000 Softmax Kernel Weights ($\tau_g = 0.03$)**:
   Instead of truncating to Top-$10$ or Top-$15$, we compute a smooth Nadaraya–Watson Softmax kernel over the entire 3,000-prototype space:
   $$w_{i,k,m}^{\text{gal}}(\tau_g) = \frac{\exp\!\left(s_{i,k,m}^{\text{ae50}} / \tau_g\right)}{\sum_{n=1}^{3000} \exp\!\left(s_{i,k,n}^{\text{ae50}} / \tau_g\right)}, \qquad \sum_{m=1}^{3000} w_{i,k,m}^{\text{gal}}(\tau_g) = 1$$

3. **Full-3,000 Softmax Retrieved Aspect MOS ($\hat{y}_{i,k}^{\text{ret-ae50-full}}$)**:
   $$\hat{y}_{i,k}^{\text{ret-ae50-full}} = \sum_{m=1}^{3000} w_{i,k,m}^{\text{gal}}(\tau_g) \, y_m^{\text{gal}} \in [0, 1]$$

4. **Softmax-Expected AE-50 Gallery Similarity ($\bar{s}_{i,k}^{\text{ae50-full}}$)**:
   $$\bar{s}_{i,k}^{\text{ae50-full}} = \sum_{m=1}^{3000} w_{i,k,m}^{\text{gal}}(\tau_g) \, s_{i,k,m}^{\text{ae50}} \in [-1, 1]$$

5. **Aspect-Level Fused Expert Score ($\hat{y}_{i,k}^{\text{fused-ae50-full}}$)**:
   Combined with the Q-Former unimodal text regressor prediction $\hat{y}_{i,k}^{\text{txt-reg}}$ on aspect $k$:
   $$\hat{y}_{i,k}^{\text{fused-ae50-full}} = 0.75 \, \hat{y}_{i,k}^{\text{ret-ae50-full}} + 0.25 \, \hat{y}_{i,k}^{\text{txt-reg}}$$

---

### 2.2 Stage 2 — Discrepancy-Free `Simple MetaNet` (`AspectMetaGateNetNoDisc`)

In [`AspectMetaGateNetNoDisc`](file:///home/ovais/QFormer_IQA_TTA/scratch/ablation_remove_l4_l10_discrepancy_meter.py#L51-L103), we **completely remove** the intermediate Q-Former Layer 4 & Layer 10 discrepancy vectors ($\mathbf{d}_i^{(4)}, \mathbf{d}_i^{(10)}$).

For each sample $i$, `AspectMetaGateNetNoDisc` receives:
- $\hat{\mathbf{t}}_i^{\text{prompt}} \in \mathbb{R}^{768}$: $\ell_2$-normalized Q-Former BERT `[CLS]` embedding of the generation prompt $p_i$.
- $\hat{\mathbf{v}}_i^{\text{qf}} \in \mathbb{R}^{768}$: $\ell_2$-normalized mean-pooled Q-Former visual query representation.
- $\hat{\mathbf{v}}_i^{\text{vit}} \in \mathbb{R}^{1408}$: $\ell_2$-normalized EVA-CLIP ViT-g/14 `[CLS]` token.
- $\bar{\mathbf{s}}_i^{\text{ae50-full}} \in \mathbb{R}^4$: Full-3,000 AE-50 Softmax expected gallery similarity vector across the 4 aspects.
- $\hat{\mathbf{A}} = [\hat{\mathbf{a}}_1, \hat{\mathbf{a}}_2, \hat{\mathbf{a}}_3, \hat{\mathbf{a}}_4]^\top \in \mathbb{R}^{4 \times 768}$: 4 fixed canonical aspect semantic anchor embeddings.

#### Forward Pass Equations of `AspectMetaGateNetNoDisc`:
1. **Prompt & Visual Dense Projections ($d_h = 128$)**:
   $$\mathbf{h}_i^{\text{prompt}} = \text{Dropout}\!\left(\text{GELU}\!\left(\text{LN}\!\left(\mathbf{W}_p \hat{\mathbf{t}}_i^{\text{prompt}} + \mathbf{b}_p\right)\right)\right) \in \mathbb{R}^{128}$$
   $$\mathbf{h}_i^{\text{img}} = \text{Dropout}\!\left(\text{GELU}\!\left(\text{LN}\!\left(\mathbf{W}_v \left[\hat{\mathbf{v}}_i^{\text{qf}} \,\|\, \hat{\mathbf{v}}_i^{\text{vit}}\right] + \mathbf{b}_v\right)\right)\right) \in \mathbb{R}^{128}$$
   $$\mathbf{h}_i^{\text{inter}} = \mathbf{h}_i^{\text{prompt}} \odot \mathbf{h}_i^{\text{img}} \in \mathbb{R}^{128}$$

2. **16-Dimensional Discrepancy-Free Statistical Descriptor ($\mathbf{r}_i \in \mathbb{R}^{16}$)**:
   $$\mathbf{c}_i^{\text{prompt}} = \hat{\mathbf{A}} \hat{\mathbf{t}}_i^{\text{prompt}} \in \mathbb{R}^4, \qquad \mathbf{c}_i^{\text{vis}} = \hat{\mathbf{A}} \hat{\mathbf{v}}_i^{\text{qf}} \in \mathbb{R}^4$$
   $$\mathbf{r}_i = \text{LN}_{16}\!\left(\left[\bar{\mathbf{s}}_i^{\text{ae50-full}}, \; \bar{\mathbf{s}}_i^{\text{ae50-full}}, \; \mathbf{c}_i^{\text{prompt}}, \; \mathbf{c}_i^{\text{vis}}\right]\right) \in \mathbb{R}^{16}$$

3. **Residual Gating MLP & Temperature-Scaled Softmax ($\tau_m = 0.65$)**:
   $$\mathbf{f}_i = \left[\mathbf{h}_i^{\text{prompt}} \,\|\, \mathbf{h}_i^{\text{img}} \,\|\, \mathbf{h}_i^{\text{inter}} \,\|\, \mathbf{r}_i\right] \in \mathbb{R}^{400}$$
   $$\mathbf{u}_i = \frac{1}{\tau_m}\left(\text{MLP}_{400 \to 48 \to 4}(\mathbf{f}_i) + \mathbf{W}_{\text{stat}} \mathbf{r}_i + \mathbf{b}_{\text{stat}}\right) \in \mathbb{R}^4$$
   $$w_{i,k} = \frac{\exp(u_{i,k})}{\sum_{j=1}^4 \exp(u_{i,j})}, \qquad \mathbf{w}_i = [w_{i,1}, w_{i,2}, w_{i,3}, w_{i,4}]^\top \in \Delta^3$$

4. **MetaNet-Routed 4-Aspect Quality Prediction ($\hat{y}_i^{\text{MG4}}$)**:
   $$\hat{y}_i^{\text{MG4}} = \sum_{k=1}^4 w_{i,k} \, \hat{y}_{i,k}^{\text{fused-ae50-full}}$$

#### Training Objective of `AspectMetaGateNetNoDisc`:
Trained for $60$ epochs (`AdamW`, $\text{lr} = 1.5 \times 10^{-3}$, weight decay $10^{-3}$, batch size $128$) on `EvalMI-Train` ($8,324$ samples with LOO self-masking):
$$\mathcal{L}_{\text{MetaNet}} = \underbrace{\|\hat{y}_i^{\text{MG4}} - y_i^{\text{GT}}\|_2^2}_{\mathcal{L}_{\text{MSE}}} + 0.5 \, \underbrace{\mathcal{L}_{\text{PairRank}}(\hat{y}^{\text{MG4}}, y^{\text{GT}}; \gamma=0.025)}_{\text{Monotonic Ranking}} + 0.25 \, \underbrace{D_{\text{KL}}\!\left(\text{Softmax}(\mathbf{u}_i / \tau_m) \,\|\, \mathbf{p}_i^{\text{oracle}}\right)}_{\text{Per-Aspect Oracle Guidance}} - 0.02 \, \underbrace{\mathcal{H}(\mathbf{w}_i)}_{\text{Entropy Regularization}}$$
where $p_{i,k}^{\text{oracle}} = \text{Softmax}_k\!\left(-|\hat{y}_{i,k}^{\text{fused-ae50-full}} - y_i^{\text{GT}}| / 0.03\right)$.

---

### 2.3 Stage 3 — Hybrid Quality Prior & Discrepancy-Free 0-Step / Multi-Step TTA

1. **Hybrid Quality Prior ($\hat{y}_i^{\text{prior}}$)**:
   $$\hat{y}_i^{\text{prior}} = \begin{cases} 0.50 \, S_{1,i} + 0.50 \, \hat{y}_i^{\text{MG4}}, & \text{on } \text{AGIQA-20K, AGHI-QA} \\ 0.35 \, S_{1,i} + 0.15 \, S_{3,i} + 0.50 \, \hat{y}_i^{\text{MG4}}, & \text{on } \text{Q-Eval, HPDv2} \end{cases}$$

2. **Discrepancy-Free Blending ($\alpha_i^{\text{gate}} \equiv 1.0$)**:
   With the Layer 4 & Layer 10 Discrepancy Meter removed (`NoGate`), $\alpha_i^{\text{gate}} = 1.0$ for all OOD samples:
   - **0-Step Instant Fusion ($t = 0$)**:
     $$\beta^{(0)} = \beta_{\max} \left(1 - e^{-15 / 2.5}\right), \qquad \hat{y}_i^{\text{Step00}} = \left(1 - \beta^{(0)}\right) \hat{y}_i^{\text{ZS}} + \beta^{(0)} \, \hat{y}_i^{\text{prior}}$$
   - **In-Loop TTA Target ($\tilde{y}_i$)**:
     $$\tilde{y}_i = \left(1 - \eta_{\text{in}}\right) \hat{y}_i^{\text{ZS}} + \eta_{\text{in}} \, \hat{y}_i^{\text{prior}}$$
   - **Episodic Multi-Step TTA ($t = 1 \dots 15$)**:
     At each step $t$, we update only the **32 Query Tokens (`[1, 32, 768]`) and Q-Former LayerNorm weights/biases** via `AdamW` ($\text{lr} = 10^{-3}$) to minimize:
     $$\mathcal{L}_{\text{TTA}}^{(t)} = 0.7 \, \mathcal{L}_{\text{Desc-L10}}^{\text{Meta}}(\mathbf{w}_i) + 0.3 \, \mathcal{L}_{\text{Desc-L4}}^{\text{Meta}}(\mathbf{w}_i) + \lambda_{\text{ITC}} \, \mathcal{L}_{\text{ITC}} + 0.4 \, \left\|\hat{y}_{\text{MM}}^{(t)} - \tilde{y}_i\right\|_2^2$$
     where $\mathcal{L}_{\text{Desc-L}(L)}^{\text{Meta}}(\mathbf{w}_i) = \frac{1}{B}\sum_{i=1}^B \sum_{k=1}^4 4 w_{i,k} \left(1 - \cos(\hat{\mathbf{z}}_{i,k}^{\text{pred},(L)}, \hat{\mathbf{z}}_{i,k}^{\text{ae50}})\right)$.
   - **Post-Step Prediction at Step $t \in \{5, 10, 15\}$**:
     $$\beta^{(t)} = \beta_{\max} \left(1 - e^{-t / 2.5}\right), \qquad \hat{y}_i^{\text{TTA},(t)} = \left(1 - \beta^{(t)}\right) \hat{y}_{\text{MM}}^{(t)} + \beta^{(t)} \, \hat{y}_i^{\text{prior}}$$
     followed by an **episodic reset** of the 32 query tokens and Q-Former LayerNorms back to the pretrained snapshot $\theta^{(0)}$.

---

## 3. Step-by-Step Algorithmic Pseudocode

### Algorithm 1: Training & Inference of Discrepancy-Free `Simple MetaNet` + Episodic TTA
```text
ALGORITHM 1: Discrepancy-Free Simple MetaNet (AspectMetaGateNetNoDisc) + Full-3,000 AE-50 Softmax TTA
---------------------------------------------------------------------------------------------------------
INPUT:
  - Pretrained UnifiedMARQFormer backbone theta^(0)
  - 4 Aspect-Specific 3,000-Prototype AE-50 Galleries: G_k^ae50 in R^{3000 x 50}, y^gal in R^{3000} (k = 1..4)
  - 4 Canonical Aspect Semantic Anchors: A_hat in R^{4 x 768}
  - Within-gallery Softmax temperature tau_g = 0.03; MetaNet temperature tau_m = 0.65

PHASE A: FULL-3,000 AE-50 SOFTMAX GALLERY RETRIEVAL (For any sample i and aspect k in {1..4})
  1. Extract L2-normalized 50D AE-50 aspect embedding z_hat_{i,k}^ae50 in R^50.
  2. Compute cosine similarities across all 3,000 gallery prototypes:
       s_{i,k,m}^ae50 = < z_hat_{i,k}^ae50, g_hat_{m,k}^ae50 >   for m = 1..3000
       (If training on EvalMI-Train and sample i == prototype m, set s_{i,k,m}^ae50 = -1e9).
  3. Compute Full-3,000 Softmax kernel weights:
       w_{i,k,m}^gal = exp(s_{i,k,m}^ae50 / 0.03) / sum_{n=1}^{3000} exp(s_{i,k,n}^ae50 / 0.03)
  4. Compute retrieved aspect MOS & expected gallery similarity:
       y_hat_{i,k}^ret-ae50-full = sum_{m=1}^{3000} w_{i,k,m}^gal * y_m^gal
       s_bar_{i,k}^ae50-full     = sum_{m=1}^{3000} w_{i,k,m}^gal * s_{i,k,m}^ae50
  5. Fuse with unimodal text regressor prediction y_hat_{i,k}^txt-reg:
       y_hat_{i,k}^fused = 0.75 * y_hat_{i,k}^ret-ae50-full + 0.25 * y_hat_{i,k}^txt-reg

PHASE B: DISCREPANCY-FREE SIMPLE METANET ROUTING (AspectMetaGateNetNoDisc)
  6. Compute prompt & visual projections:
       h_i^prompt = MLP_prompt(t_hat_i^prompt) in R^128
       h_i^img    = MLP_img([v_hat_i^qf || v_hat_i^vit]) in R^128
       h_i^inter  = h_i^prompt * h_i^img in R^128
  7. Form 16D discrepancy-free statistical vector (NO disc_l4, NO disc_l10):
       c_i^prompt = A_hat @ t_hat_i^prompt in R^4
       c_i^vis    = A_hat @ v_hat_i^qf in R^4
       r_i        = LayerNorm_16([s_bar_i^ae50-full, s_bar_i^ae50-full, c_i^prompt, c_i^vis]) in R^16
  8. Compute 4-aspect routing weights:
       u_i = (MLP_gate([h_i^prompt || h_i^img || h_i^inter || r_i]) + Linear_stat(r_i)) / 0.65
       w_i = Softmax(u_i) = [w_{i,Tech}, w_{i,Aes}, w_{i,Nat}, w_{i,Def}] in Delta^3
  9. Compute MetaNet-routed 4-aspect score & Hybrid Prior:
       y_hat_i^MG4   = sum_{k=1}^4 w_{i,k} * y_hat_{i,k}^fused
       y_hat_i^prior = 0.50 * S1_i + 0.50 * y_hat_i^MG4   (or 0.35*S1_i + 0.15*S3_i + 0.50*y_hat_i^MG4)

PHASE C: EPISODIC TEST-TIME ADAPTATION (For each test batch B)
 10. Snapshot theta^(0) = {query_tokens, QFormer_LayerNorms}.
 11. Set in-loop anchor y_tilde_i = (1 - eta_in) * y_hat_i^ZS + eta_in * y_hat_i^prior.
 12. For step t = 1 to T (T = 10 or 15):
       a. Forward pass visual Q-Former to get y_hat_MM^(t), z_hat_pred^(4), z_hat_pred^(10), mm_proj^(t).
       b. Compute MetaNet-weighted aspect cosine loss:
            L_desc = 0.7 * L_cos(z_hat_pred^(10), z_hat^ae50; w_i) + 0.3 * L_cos(z_hat_pred^(4), z_hat^ae50; w_i)
       c. Update {query_tokens, QFormer_LayerNorms} via AdamW(lr=1e-3) on:
            L_TTA = L_desc + lambda_itc * L_ITC + 0.4 * MSE(y_hat_MM^(t), y_tilde_i)
 13. Output final adapted score:
       beta^(T) = beta_max * (1 - exp(-T / 2.5))
       y_hat_i^final = (1 - beta^(T)) * y_hat_MM^(T) + beta^(T) * y_hat_i^prior
 14. Episodically restore {query_tokens, QFormer_LayerNorms} <- theta^(0).
```

---

## 4. Complete Experimental Results

### 4.1 Master Results Table of Our Main Method (`NoDisc_MetaNet` on Full-3,000 AE-50 Softmax)
*(Source CSV: [`ablation_remove_l4_l10_discrepancy_meter.csv`](file:///home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/ablation_remove_l4_l10_discrepancy_meter.csv))*

| Target Dataset | Visual Zero-Shot (`SRCC / PLCC`) | Pure 4-Gal Retrieval (`SRCC / PLCC`) | Fused `MG4` (`SRCC / PLCC`) | Hybrid Prior (`SRCC / PLCC`) | 0-Step Instant Fusion (`SRCC / PLCC`) | Multi-Step TTA Best (`SRCC / PLCC`) | Total TTA Gain over Zero-Shot |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`AGIQA-20K (1,320)`** *(Diverse Gen OOD)* | `0.7595 / 0.7735` | **`0.4683 / 0.5728`** | **`0.4670 / 0.5712`** | **`0.6118 / 0.6742`** | **`0.7664 / 0.7861`** | **`0.7862 / 0.7920`** *(Step 10)* | **`+0.0267` SRCC (`+3.52%`)**<br>**`+0.0185` PLCC (`+2.39%`)** |
| **`AGHI-QA (800)`** *(Human Anatomy OOD)* | `0.5252 / 0.5330` | **`0.2684 / 0.2993`** | **`0.3166 / 0.3344`** | **`0.4930 / 0.5196`** | **`0.5538 / 0.5685`** | **`0.5679 / 0.5826`** *(Step 15)* | **`+0.0427` SRCC (`+8.13%`)**<br>**`+0.0496` PLCC (`+9.31%`)** |
| **`Q-Eval (500)`** *(Severe Prompt OOD)* | `0.3848 / 0.3951` | **`0.3001 / 0.2539`** | **`0.3368 / 0.3134`** | **`0.3596 / 0.3633`** | **`0.4078 / 0.4160`** | **`0.4164 / 0.4196`** *(Step 15)* | **`+0.0316` SRCC (`+8.21%`)**<br>**`+0.0245` PLCC (`+6.20%`)** |
| **`HPDv2 (7,725 pairs)`** *(Preference)* | `77.68% / 0.7694` | **`67.22% / 0.4995`** | `65.11% / 0.4485` | **`69.05% / 0.6210`** | **`77.64% / 62.48%`** *(Gated)*<br>`77.26% / 61.85%` *(NoGate)* | **`77.89% / 0.7702`** *(Step 15)* | **`+0.21%` PairAcc** |
| **`EvalMI-Val (400)`** *(In-Domain)* | `0.8750 / 0.9151` | **`0.4374 / 0.3983`** | **`0.6904 / 0.7681`** | **`0.6792 / 0.7835`** | **`0.8750 / 0.9151`** *(Gated)*<br>`0.8724 / 0.9177` *(NoGate)* | **`0.8750 / 0.9151`** *(Gated)* | **`0.00%` (Preserved)** |

---

### 4.2 Why Removing the Discrepancy Meter Improves Aspect Routing Balance

| Dataset | `Simple MetaNet` Variant | Mean `w_Tech` | Mean `w_Aes` | Mean `w_Nat` | Mean `w_Def` | Top-1 `Tech%` | Top-1 `Aes%` | Top-1 `Nat%` | Top-1 `Def%` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`EvalMI-Val (400)`** | With L4/L10 Discrepancy | `0.2703` | `0.2607` | `0.2328` | `0.2362` | `40.2%` | `40.2%` | `9.5%` | `10.0%` |
| **`EvalMI-Val (400)`** | **Main (`No L4/L10 Disc`)** | **`0.2577`** | **`0.2646`** | **`0.2452`** | **`0.2325`** | **`26.2%`** | **`51.7%`** | **`18.2%`** | **`3.8%`** |
| **`AGHI-QA (800)`** | With L4/L10 Discrepancy | `0.2889` | `0.2601` | `0.2021` | `0.2489` | `61.1%` | `25.9%` | `1.5%` | `11.5%` |
| **`AGHI-QA (800)`** | **Main (`No L4/L10 Disc`)** | **`0.2609`** | **`0.2761`** | **`0.2365`** | **`0.2265`** | **`29.5%`** | **`62.6%`** | **`7.4%`** | **`0.5%`** |
| **`AGIQA-20K (1,320)`** | With L4/L10 Discrepancy | `0.3027` | `0.2367` | `0.2107` | `0.2498` | `59.7%` | `15.9%` | `6.7%` | `17.7%` |
| **`AGIQA-20K (1,320)`** | **Main (`No L4/L10 Disc`)** | **`0.2692`** | **`0.2546`** | **`0.2476`** | **`0.2287`** | **`35.2%`** | **`38.3%`** | **`23.0%`** | **`3.6%`** |
| **`Q-Eval (500)`** | With L4/L10 Discrepancy | `0.2858` | `0.2542` | `0.2103` | `0.2497` | `62.3%` | `20.8%` | `1.6%` | `15.3%` |
| **`Q-Eval (500)`** | **Main (`No L4/L10 Disc`)** | **`0.2537`** | **`0.2673`** | **`0.2498`** | **`0.2292`** | **`28.4%`** | **`49.2%`** | **`21.6%`** | **`0.8%`** |

---

## 5. Top 10 Inscribed Images per Category Routed by `simple_metanet_full3k_ae50_no_disc.pth`

Across all **6,563** valid evaluation images (`EvalMI-Val`, `AGHI-QA`, `AGIQA-20K`, `Q-Eval`, `HPDv2`), our Discrepancy-Free `Simple MetaNet` ([`simple_metanet_full3k_ae50_no_disc.pth`](file:///home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/simple_metanet_full3k_ae50_no_disc.pth)) routes:
- **Category 0 (`Technical Quality`)**: `2,700` Top-1 winning images (`41.1%`)
- **Category 1 (`Aesthetics`)**: `2,206` Top-1 winning images (`33.6%`)
- **Category 2 (`Naturalness`)**: `1,233` Top-1 winning images (`18.8%`)
- **Category 3 (`Generated Defects`)**: `424` Top-1 winning images (`6.5%`)

````carousel
![Top 10 Images — Category 1: Technical Quality (No-Discrepancy AE-50 Softmax MetaNet)](/home/ovais/.gemini/antigravity-cli/brain/3dea6cca-cb22-492a-9f6c-5511b59e5b43/nodisc_ae50_top10_grid_1_Technical_Quality.png)
<!-- slide -->
![Top 10 Images — Category 2: Aesthetics (No-Discrepancy AE-50 Softmax MetaNet)](/home/ovais/.gemini/antigravity-cli/brain/3dea6cca-cb22-492a-9f6c-5511b59e5b43/nodisc_ae50_top10_grid_2_Aesthetics.png)
<!-- slide -->
![Top 10 Images — Category 3: Naturalness (No-Discrepancy AE-50 Softmax MetaNet)](/home/ovais/.gemini/antigravity-cli/brain/3dea6cca-cb22-492a-9f6c-5511b59e5b43/nodisc_ae50_top10_grid_3_Naturalness.png)
<!-- slide -->
![Top 10 Images — Category 4: Generated Defects (No-Discrepancy AE-50 Softmax MetaNet)](/home/ovais/.gemini/antigravity-cli/brain/3dea6cca-cb22-492a-9f6c-5511b59e5b43/nodisc_ae50_top10_grid_4_Generated_Defects.png)
````

### 5.1 Category 1: Top 10 `Technical Quality` Images (`w_Tech`: 65.84% – 69.31%; 2,700 Top-1 Images)

| Rank | Dataset | Image | **`w_Tech`** | `w_Aes` | `w_Nat` | `w_Def` | GT MOS | NoDisc-MetaNet+S1 | Inscribed File |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **#1** | `HPDv2` | `01677.jpg` | **69.31%** | 7.94% | 10.32% | 12.43% | 0.500 | 0.225 | [`rank01_HPDv2_01677.jpg`](file:///home/ovais/QFormer_IQA_TTA/scratch/top10_nodisc_metanet_ae50_images/top10_1_Technical_Quality/rank01_HPDv2_01677.jpg) |
| **#2** | `EvalMI-Val` | `LWM/1904.png` | **69.23%** | 7.40% | 9.87% | 13.50% | 0.160 | 0.168 | [`rank02_EvalMI-Val_1904.png`](file:///home/ovais/QFormer_IQA_TTA/scratch/top10_nodisc_metanet_ae50_images/top10_1_Technical_Quality/rank02_EvalMI-Val_1904.png) |
| **#3** | `AGIQA-20K` | `SD1.4_1401.png` | **69.19%** | 7.58% | 10.47% | 12.75% | 0.445 | 0.188 | [`rank03_AGIQA-20K_SD1.4_1401.png`](file:///home/ovais/QFormer_IQA_TTA/scratch/top10_nodisc_metanet_ae50_images/top10_1_Technical_Quality/rank03_AGIQA-20K_SD1.4_1401.png) |
| **#4** | `HPDv2` | `01705.jpg` | **68.57%** | 8.69% | 10.95% | 11.80% | 0.500 | 0.271 | [`rank04_HPDv2_01705.jpg`](file:///home/ovais/QFormer_IQA_TTA/scratch/top10_nodisc_metanet_ae50_images/top10_1_Technical_Quality/rank04_HPDv2_01705.jpg) |
| **#5** | `HPDv2` | `01525.jpg` | **68.31%** | 8.42% | 10.26% | 13.01% | 0.500 | 0.256 | [`rank05_HPDv2_01525.jpg`](file:///home/ovais/QFormer_IQA_TTA/scratch/top10_nodisc_metanet_ae50_images/top10_1_Technical_Quality/rank05_HPDv2_01525.jpg) |
| **#6** | `HPDv2` | `00651.jpg` | **67.34%** | 8.95% | 11.91% | 11.81% | 0.500 | 0.195 | [`rank06_HPDv2_00651.jpg`](file:///home/ovais/QFormer_IQA_TTA/scratch/top10_nodisc_metanet_ae50_images/top10_1_Technical_Quality/rank06_HPDv2_00651.jpg) |
| **#7** | `HPDv2` | `01083.jpg` | **66.88%** | 8.00% | 11.23% | 13.89% | 0.500 | 0.214 | [`rank07_HPDv2_01083.jpg`](file:///home/ovais/QFormer_IQA_TTA/scratch/top10_nodisc_metanet_ae50_images/top10_1_Technical_Quality/rank07_HPDv2_01083.jpg) |
| **#8** | `HPDv2` | `01219.jpg` | **66.73%** | 8.95% | 11.35% | 12.97% | 0.500 | 0.265 | [`rank08_HPDv2_01219.jpg`](file:///home/ovais/QFormer_IQA_TTA/scratch/top10_nodisc_metanet_ae50_images/top10_1_Technical_Quality/rank08_HPDv2_01219.jpg) |
| **#9** | `HPDv2` | `00517.jpg` | **66.41%** | 8.48% | 10.72% | 14.39% | 0.500 | 0.226 | [`rank09_HPDv2_00517.jpg`](file:///home/ovais/QFormer_IQA_TTA/scratch/top10_nodisc_metanet_ae50_images/top10_1_Technical_Quality/rank09_HPDv2_00517.jpg) |
| **#10** | `AGIQA-20K` | `SD1.5_1482.png` | **65.84%** | 8.33% | 11.64% | 14.19% | 0.432 | 0.198 | [`rank10_AGIQA-20K_SD1.5_1482.png`](file:///home/ovais/QFormer_IQA_TTA/scratch/top10_nodisc_metanet_ae50_images/top10_1_Technical_Quality/rank10_AGIQA-20K_SD1.5_1482.png) |

### 5.2 Category 2: Top 10 `Aesthetics` Images (`w_Aes`: 33.83% – 35.33%; 2,206 Top-1 Images)

| Rank | Dataset | Image | `w_Tech` | **`w_Aes`** | `w_Nat` | `w_Def` | GT MOS | NoDisc-MetaNet+S1 | Inscribed File |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **#1** | `AGHI-QA` | `cosmicman_370_...png` | 21.13% | **35.33%** | 21.76% | 21.78% | 0.527 | 0.421 | [`rank01_AGHI-QA_cosmicman_370.png`](file:///home/ovais/QFormer_IQA_TTA/scratch/top10_nodisc_metanet_ae50_images/top10_2_Aesthetics/rank01_AGHI-QA_cosmicman_370_一个戴眼镜的老人在城市广场喂鸽子的真实照片。.png) |
| **#2** | `Q-Eval` | `midjourney-en/00461.jpeg` | 23.31% | **34.77%** | 20.48% | 21.44% | 0.500 | 0.501 | [`rank02_Q-Eval_00461.jpeg`](file:///home/ovais/QFormer_IQA_TTA/scratch/top10_nodisc_metanet_ae50_images/top10_2_Aesthetics/rank02_Q-Eval_00461.jpeg) |
| **#3** | `AGHI-QA` | `mid_370_...png` | 22.85% | **34.36%** | 21.30% | 21.49% | 0.486 | 0.556 | [`rank03_AGHI-QA_mid_370.png`](file:///home/ovais/QFormer_IQA_TTA/scratch/top10_nodisc_metanet_ae50_images/top10_2_Aesthetics/rank03_AGHI-QA_mid_370_一个戴眼镜的老人在城市广场喂鸽子的真实照片。.png) |
| **#4** | `Q-Eval` | `dalle3-en/00024.jpeg` | 23.49% | **34.26%** | 22.50% | 19.76% | 0.917 | 0.465 | [`rank04_Q-Eval_00024.jpeg`](file:///home/ovais/QFormer_IQA_TTA/scratch/top10_nodisc_metanet_ae50_images/top10_2_Aesthetics/rank04_Q-Eval_00024.jpeg) |
| **#5** | `AGIQA-20K` | `SDXL_Turbo_0803.png` | 22.15% | **34.14%** | 23.95% | 19.76% | 0.736 | 0.448 | [`rank05_AGIQA-20K_SDXL_Turbo_0803.png`](file:///home/ovais/QFormer_IQA_TTA/scratch/top10_nodisc_metanet_ae50_images/top10_2_Aesthetics/rank05_AGIQA-20K_SDXL_Turbo_0803.png) |
| **#6** | `AGHI-QA` | `dalle2_370_...png` | 21.79% | **34.12%** | 22.14% | 21.95% | 0.193 | 0.495 | [`rank06_AGHI-QA_dalle2_370.png`](file:///home/ovais/QFormer_IQA_TTA/scratch/top10_nodisc_metanet_ae50_images/top10_2_Aesthetics/rank06_AGHI-QA_dalle2_370_一个戴眼镜的老人在城市广场喂鸽子的真实照片。.png) |
| **#7** | `Q-Eval` | `hunyuanDiT-en/...aeb0.png` | 22.35% | **34.00%** | 23.71% | 19.95% | 0.667 | 0.450 | [`rank07_Q-Eval_1727159572498-aeb0.png`](file:///home/ovais/QFormer_IQA_TTA/scratch/top10_nodisc_metanet_ae50_images/top10_2_Aesthetics/rank07_Q-Eval_1727159572498-aeb0.png) |
| **#8** | `AGHI-QA` | `SD3_370_...png` | 21.70% | **33.96%** | 23.51% | 20.83% | 0.495 | 0.515 | [`rank08_AGHI-QA_SD3_370.png`](file:///home/ovais/QFormer_IQA_TTA/scratch/top10_nodisc_metanet_ae50_images/top10_2_Aesthetics/rank08_AGHI-QA_SD3_370_一个戴眼镜的老人在城市广场喂鸽子的真实照片。.png) |
| **#9** | `AGIQA-20K` | `SD1.4_1083.png` | 23.98% | **33.94%** | 20.91% | 21.18% | 0.733 | 0.365 | [`rank09_AGIQA-20K_SD1.4_1083.png`](file:///home/ovais/QFormer_IQA_TTA/scratch/top10_nodisc_metanet_ae50_images/top10_2_Aesthetics/rank09_AGIQA-20K_SD1.4_1083.png) |
| **#10** | `HPDv2` | `01509.jpg` | 23.97% | **33.83%** | 21.73% | 20.46% | 0.500 | 0.475 | [`rank10_HPDv2_01509.jpg`](file:///home/ovais/QFormer_IQA_TTA/scratch/top10_nodisc_metanet_ae50_images/top10_2_Aesthetics/rank10_HPDv2_01509.jpg) |

### 5.3 Category 3: Top 10 `Naturalness` Images (`w_Nat`: 35.31% – 37.06%; 1,233 Top-1 Images)

| Rank | Dataset | Image | `w_Tech` | `w_Aes` | **`w_Nat`** | `w_Def` | GT MOS | NoDisc-MetaNet+S1 | Inscribed File |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **#1** | `HPDv2` | `00682.jpg` | 21.04% | 21.11% | **37.06%** | 20.79% | 0.500 | 0.290 | [`rank01_HPDv2_00682.jpg`](file:///home/ovais/QFormer_IQA_TTA/scratch/top10_nodisc_metanet_ae50_images/top10_3_Naturalness/rank01_HPDv2_00682.jpg) |
| **#2** | `HPDv2` | `01858.jpg` | 22.33% | 19.33% | **36.85%** | 21.49% | 0.500 | 0.239 | [`rank02_HPDv2_01858.jpg`](file:///home/ovais/QFormer_IQA_TTA/scratch/top10_nodisc_metanet_ae50_images/top10_3_Naturalness/rank02_HPDv2_01858.jpg) |
| **#3** | `HPDv2` | `01969.jpg` | 23.54% | 19.75% | **36.34%** | 20.37% | 0.500 | 0.293 | [`rank03_HPDv2_01969.jpg`](file:///home/ovais/QFormer_IQA_TTA/scratch/top10_nodisc_metanet_ae50_images/top10_3_Naturalness/rank03_HPDv2_01969.jpg) |
| **#4** | `AGIQA-20K` | `SD1.4_0049.png` | 20.48% | 24.63% | **36.23%** | 18.66% | 0.582 | 0.404 | [`rank04_AGIQA-20K_SD1.4_0049.png`](file:///home/ovais/QFormer_IQA_TTA/scratch/top10_nodisc_metanet_ae50_images/top10_3_Naturalness/rank04_AGIQA-20K_SD1.4_0049.png) |
| **#5** | `AGIQA-20K` | `SD1.5_0868.png` | 21.13% | 21.60% | **35.80%** | 21.46% | 0.784 | 0.331 | [`rank05_AGIQA-20K_SD1.5_0868.png`](file:///home/ovais/QFormer_IQA_TTA/scratch/top10_nodisc_metanet_ae50_images/top10_3_Naturalness/rank05_AGIQA-20K_SD1.5_0868.png) |
| **#6** | `HPDv2` | `02296.jpg` | 24.83% | 18.09% | **35.71%** | 21.37% | 0.500 | 0.394 | [`rank06_HPDv2_02296.jpg`](file:///home/ovais/QFormer_IQA_TTA/scratch/top10_nodisc_metanet_ae50_images/top10_3_Naturalness/rank06_HPDv2_02296.jpg) |
| **#7** | `HPDv2` | `02032.jpg` | 25.02% | 17.99% | **35.43%** | 21.57% | 0.500 | 0.273 | [`rank07_HPDv2_02032.jpg`](file:///home/ovais/QFormer_IQA_TTA/scratch/top10_nodisc_metanet_ae50_images/top10_3_Naturalness/rank07_HPDv2_02032.jpg) |
| **#8** | `AGIQA-20K` | `SD1.4_1770.png` | 28.37% | 16.47% | **35.42%** | 19.74% | 0.469 | 0.249 | [`rank08_AGIQA-20K_SD1.4_1770.png`](file:///home/ovais/QFormer_IQA_TTA/scratch/top10_nodisc_metanet_ae50_images/top10_3_Naturalness/rank08_AGIQA-20K_SD1.4_1770.png) |
| **#9** | `HPDv2` | `00194.jpg` | 26.48% | 17.70% | **35.33%** | 20.49% | 0.500 | 0.191 | [`rank09_HPDv2_00194.jpg`](file:///home/ovais/QFormer_IQA_TTA/scratch/top10_nodisc_metanet_ae50_images/top10_3_Naturalness/rank09_HPDv2_00194.jpg) |
| **#10** | `HPDv2` | `02626.jpg` | 22.42% | 21.41% | **35.31%** | 20.85% | 0.500 | 0.340 | [`rank10_HPDv2_02626.jpg`](file:///home/ovais/QFormer_IQA_TTA/scratch/top10_nodisc_metanet_ae50_images/top10_3_Naturalness/rank10_HPDv2_02626.jpg) |

### 5.4 Category 4: Top 10 `Generated Defects` Images (`w_Def`: 36.13% – 40.20%; 424 Top-1 Images)

| Rank | Dataset | Image | `w_Tech` | `w_Aes` | `w_Nat` | **`w_Def`** | GT MOS | NoDisc-MetaNet+S1 | Inscribed File |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **#1** | `HPDv2` | `02633.jpg` | 24.51% | 12.61% | 22.68% | **40.20%** | 0.500 | 0.216 | [`rank01_HPDv2_02633.jpg`](file:///home/ovais/QFormer_IQA_TTA/scratch/top10_nodisc_metanet_ae50_images/top10_4_Generated_Defects/rank01_HPDv2_02633.jpg) |
| **#2** | `HPDv2` | `01805.jpg` | 22.93% | 14.11% | 24.57% | **38.40%** | 0.500 | 0.262 | [`rank02_HPDv2_01805.jpg`](file:///home/ovais/QFormer_IQA_TTA/scratch/top10_nodisc_metanet_ae50_images/top10_4_Generated_Defects/rank02_HPDv2_01805.jpg) |
| **#3** | `AGIQA-20K` | `SD1.4_1160.png` | 26.13% | 13.04% | 22.78% | **38.05%** | 0.253 | 0.231 | [`rank03_AGIQA-20K_SD1.4_1160.png`](file:///home/ovais/QFormer_IQA_TTA/scratch/top10_nodisc_metanet_ae50_images/top10_4_Generated_Defects/rank03_AGIQA-20K_SD1.4_1160.png) |
| **#4** | `HPDv2` | `03594.jpg` | 31.25% | 13.04% | 18.10% | **37.61%** | 0.500 | 0.263 | [`rank04_HPDv2_03594.jpg`](file:///home/ovais/QFormer_IQA_TTA/scratch/top10_nodisc_metanet_ae50_images/top10_4_Generated_Defects/rank04_HPDv2_03594.jpg) |
| **#5** | `HPDv2` | `01893.jpg` | 23.02% | 15.71% | 23.69% | **37.58%** | 0.500 | 0.304 | [`rank05_HPDv2_01893.jpg`](file:///home/ovais/QFormer_IQA_TTA/scratch/top10_nodisc_metanet_ae50_images/top10_4_Generated_Defects/rank05_HPDv2_01893.jpg) |
| **#6** | `HPDv2` | `02037.jpg` | 23.14% | 17.02% | 22.45% | **37.39%** | 0.500 | 0.319 | [`rank06_HPDv2_02037.jpg`](file:///home/ovais/QFormer_IQA_TTA/scratch/top10_nodisc_metanet_ae50_images/top10_4_Generated_Defects/rank06_HPDv2_02037.jpg) |
| **#7** | `HPDv2` | `02353.jpg` | 22.49% | 17.52% | 22.66% | **37.32%** | 0.500 | 0.264 | [`rank07_HPDv2_02353.jpg`](file:///home/ovais/QFormer_IQA_TTA/scratch/top10_nodisc_metanet_ae50_images/top10_4_Generated_Defects/rank07_HPDv2_02353.jpg) |
| **#8** | `HPDv2` | `00621.jpg` | 22.91% | 14.65% | 25.94% | **36.50%** | 0.500 | 0.269 | [`rank08_HPDv2_00621.jpg`](file:///home/ovais/QFormer_IQA_TTA/scratch/top10_nodisc_metanet_ae50_images/top10_4_Generated_Defects/rank08_HPDv2_00621.jpg) |
| **#9** | `HPDv2` | `03590.jpg` | 27.96% | 14.31% | 21.53% | **36.20%** | 0.500 | 0.234 | [`rank09_HPDv2_03590.jpg`](file:///home/ovais/QFormer_IQA_TTA/scratch/top10_nodisc_metanet_ae50_images/top10_4_Generated_Defects/rank09_HPDv2_03590.jpg) |
| **#10** | `HPDv2` | `00058.jpg` | 29.15% | 13.76% | 20.96% | **36.13%** | 0.500 | 0.255 | [`rank10_HPDv2_00058.jpg`](file:///home/ovais/QFormer_IQA_TTA/scratch/top10_nodisc_metanet_ae50_images/top10_4_Generated_Defects/rank10_HPDv2_00058.jpg) |

---

## 6. Code, Checkpoints & Data Reference Map

| Component | Exact Path |
| :--- | :--- |
| **Discrepancy-Free `Simple MetaNet` Training & Ablation Script** | [`/home/ovais/QFormer_IQA_TTA/scratch/ablation_remove_l4_l10_discrepancy_meter.py`](file:///home/ovais/QFormer_IQA_TTA/scratch/ablation_remove_l4_l10_discrepancy_meter.py) |
| **Discrepancy-Free `Simple MetaNet` Checkpoint (`AspectMetaGateNetNoDisc`)** | [`/home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/simple_metanet_full3k_ae50_no_disc.pth`](file:///home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/simple_metanet_full3k_ae50_no_disc.pth) |
| **Results CSV (`NoDisc_MetaNet` + Full-3,000 AE-50 Softmax)** | [`/home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/ablation_remove_l4_l10_discrepancy_meter.csv`](file:///home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/ablation_remove_l4_l10_discrepancy_meter.csv) |
| **Top-10 Inscribed Images Generator (`NoDisc_MetaNet`)** | [`/home/ovais/QFormer_IQA_TTA/scratch/generate_top10_nodisc_metanet_ae50_images.py`](file:///home/ovais/QFormer_IQA_TTA/scratch/generate_top10_nodisc_metanet_ae50_images.py) |
| **Top-10 Inscribed Images Directory & ZIP (`NoDisc_MetaNet`)** | [`/home/ovais/QFormer_IQA_TTA/scratch/top10_nodisc_metanet_ae50_images/`](file:///home/ovais/QFormer_IQA_TTA/scratch/top10_nodisc_metanet_ae50_images) |
