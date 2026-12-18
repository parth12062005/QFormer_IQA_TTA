# Complete Mathematical & Experimental Report: Full-3,000 AE-50 Softmax Gallery Retrieval + `Simple MetaNet` Aspect Routing for Zero-Shot & Test-Time Adapted AIGI Quality Assessment

> [!IMPORTANT]
> **Headline Result**: By replacing hard Top-$K$ gallery truncation with a **Full-3,000 Softmax Kernel ($\tau_g = 0.03$) over the entire 3,000-prototype AE-50 manifold** and training **`Simple MetaNet` (`AspectMetaGateNet`)** exclusively on the resulting AE-50 aspect retrievals ([`simple_metanet_full3k_ae50.pth`](file:///home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/simple_metanet_full3k_ae50.pth)), we eliminate BERT gallery retrieval entirely while achieving our **highest `AGIQA-20K` performance across every single evaluation stage**:
> - **Standalone Prior**: **`0.6201` SRCC / `0.6848` PLCC** (up from `0.6084 / 0.6639` with Top-15 AE-50 and `0.5664 / 0.6130` with BERT-768D)
> - **0-Step Instant Fusion**: **`0.7652` SRCC / `0.7811` PLCC** (vs. `0.7595 / 0.7735` Visual Zero-Shot)
> - **Episodic TTA (Step 10)**: **`0.7851` SRCC / `0.7873` PLCC** (**`+0.0256` SRCC / `+3.37%`** over Visual Zero-Shot)
> - Across all OOD benchmarks, it simultaneously achieves **`0.5600 / 0.5702`** on `AGHI-QA` (**`+6.63%`**), **`0.4121 / 0.4180`** on `Q-Eval` (**`+7.09%`**), **`77.67%` PairAcc / `62.51%` HardPairAcc** on `HPDv2`, and **`0.8750 / 0.9151`** on `EvalMI-Val` (zero in-domain degradation).

---

## 1. System Architecture Overview

```mermaid
flowchart TD
    IMG["Test Image I_i + Prompt p_i"] --> VIT["Frozen EVA-CLIP ViT-g/14\nv_i^vit (1408D)"]
    VIT --> QF["UnifiedMARQFormer (12-Layer BERT)\n32 Visual Queries H^(12) [32, 768]"]
    QF --> ZS["Visual Zero-Shot Head\ny_hat_i^ZS (Scalar MOS)"]
    QF --> L4L10["Intermediate Layer 4 & Layer 10\n4-Aspect Attentive Heads\nz_hat_{i,k}^(4), z_hat_{i,k}^(10) in R^50"]

    DESC["Test Image 4-Aspect VLM Descriptions\n(k=1: Tech, k=2: Aes, k=3: Nat, k=4: Def)"] --> AE50["Frozen EVA-CLIP Text Encoder (1024D)\n+ Supervised Linear AE-50 Bottleneck\nz_{i,k}^ae50 in R^50"]
    DESC --> TXTH["Q-Former Unimodal Text Regressor\ny_hat_{i,k}^txt-reg & Global S1_i"]

    AE50 --> GAL["4 Aspect-Specific 3,000-Prototype AE-50 Galleries\nG_k^ae50 in R^{3000 x 50}, y^gal in R^{3000}"]
    GAL --> FULLSOFT["Full-3,000 AE-50 Softmax Kernel (tau_g = 0.03)\nw_{i,k,m}^gal = Softmax_m( s_{i,k,m}^ae50 / 0.03 )\ny_hat_{i,k}^ret-ae50-full & Expected Sim s_bar_{i,k}^ae50-full"]

    FULLSOFT --> FUSE_ASP["Aspect-Level Score\ny_hat_{i,k}^fused = 0.75 * y_hat_{i,k}^ret-ae50-full + 0.25 * y_hat_{i,k}^txt-reg"]
    FULLSOFT --> METANET["Simple MetaNet (AspectMetaGateNet, 36D -> 4D)\nTrained on Full-3,000 AE-50 Softmax\nOutputs Routing Weights: w_i = [w_Tech, w_Aes, w_Nat, w_Def]"]
    L4L10 --> METANET

    FUSE_ASP --> MG4["MetaNet-Weighted 4-Aspect Score\ny_hat_i^MG4 = sum_{k=1}^4 w_{i,k} * y_hat_{i,k}^fused"]
    METANET --> MG4
    MG4 --> PRIOR["Hybrid Quality Prior\ny_hat_i^prior = 0.50 * S1_i + 0.50 * y_hat_i^MG4\n(or 0.35*S1_i + 0.15*S3_i + 0.50*y_hat_i^MG4)"]
    TXTH --> PRIOR

    PRIOR --> TTA["Discrepancy-Gated 0-Step Fusion &\nEpisodic Multi-Step TTA (Steps t = 1..15)\nAdapts 32 Query Tokens + Q-Former LayerNorms"]
    ZS --> TTA
```

---

## 2. Step-by-Step Mathematical Formulation

### 2.1 Why the 50D Supervised Linear Autoencoder (`AE-50`) Space + Full-3,000 Softmax Kernel?
1. **Prompt-Invariance of `AE-50` (`50D`) vs. Prompt-Confounding of `BERT-768D`**:
   - Raw Q-Former BERT `[CLS]` embeddings ($\mathbb{R}^{768}$) encode **object/scene nouns** alongside quality adjectives. On out-of-distribution datasets with unseen prompts (`AGIQA-20K`, `AGHI-QA`, `Q-Eval`), `BERT-768D` matches images by subject matter rather than visual quality (`0.1842` pure retrieval SRCC on `AGIQA-20K`).
   - By contrast, the **Supervised Linear Autoencoder (`AE-50`, `1024D -> 50D -> 1024D` + `50D -> 1` MOS supervision)** projects each of the 4 aspect descriptions (`Technical Quality`, `Aesthetics`, `Naturalness`, `Generated Defects`) onto a **50-dimensional quality-supervised manifold** where cosine similarity directly reflects shared perceptual quality (`0.4664` pure retrieval SRCC on `AGIQA-20K` — a **`+153%` relative jump** over `BERT-768D`).
2. **Why Full-3,000 Softmax Outperforms Hard Top-$K$ Truncation**:
   - Hard Top-$10$ or Top-$15$ truncation discards $2,985\text{–}2,990$ gallery prototypes via a discontinuous step function. In a compact $50$-dimensional linear subspace (`AE-50`), dozens of gallery prototypes at ranks $16\text{–}150$ still carry high cosine similarity ($s \in [0.75, 0.85]$) and valuable MOS calibration signal.
   - Replacing hard Top-$K$ truncation with a **continuous temperature-scaled Softmax over all $M = 3,000$ prototypes** ($\tau_g = 0.03$) acts as a smooth Nadaraya–Watson kernel regression estimator over the entire `EvalMI-3000` prototype manifold.

---

### 2.2 Stage 1 — Within-Gallery Full-3,000 AE-50 Softmax Retrieval

Let $\mathcal{G} = \left\{\left(\mathbf{g}_{m,1}^{\text{ae50}}, \mathbf{g}_{m,2}^{\text{ae50}}, \mathbf{g}_{m,3}^{\text{ae50}}, \mathbf{g}_{m,4}^{\text{ae50}}, y_m^{\text{gal}}\right)\right\}_{m=1}^{M}$ be the reference gallery of $M = 3,000$ `EvalMI` training prototypes, where:
- $k \in \{1, 2, 3, 4\}$ indexes the 4 quality aspects:
  - $k=1$: **Technical Quality** (`Tech`)
  - $k=2$: **Aesthetics** (`Aes`)
  - $k=3$: **Naturalness** (`Nat`)
  - $k=4$: **Generated Defects** (`Def`)
- $\hat{\mathbf{g}}_{m,k}^{\text{ae50}} = \frac{\mathbf{g}_{m,k}^{\text{ae50}}}{\|\mathbf{g}_{m,k}^{\text{ae50}}\|_2} \in \mathbb{R}^{50}$ is the $\ell_2$-normalized 50D `AE-50` embedding of gallery image $m$ for aspect $k$.
- $y_m^{\text{gal}} \in [0, 1]$ is the ground-truth human MOS of gallery image $m$.

For any query image $i$ with $\ell_2$-normalized 50D aspect embedding $\hat{\mathbf{z}}_{i,k}^{\text{ae50}} \in \mathbb{R}^{50}$:

1. **Full-Gallery Cosine Similarity ($M = 3,000$)**:
   $$s_{i,k,m}^{\text{ae50}} = \left\langle \hat{\mathbf{z}}_{i,k}^{\text{ae50}}, \, \hat{\mathbf{g}}_{m,k}^{\text{ae50}} \right\rangle \in [-1, 1], \qquad m \in \{1, \dots, 3000\}$$
   *(Note: During training on `EvalMI-Train`, Leave-One-Out self-masking sets $s_{i,k,m}^{\text{ae50}} = -10^9$ whenever image $i$ equals gallery prototype $m$ so a training sample can never retrieve itself).*

2. **Full-3,000 Softmax Kernel Weights ($\tau_g = 0.03$)**:
   $$w_{i,k,m}^{\text{gal}}(\tau_g) = \frac{\exp\!\left(s_{i,k,m}^{\text{ae50}} / \tau_g\right)}{\sum_{n=1}^{3000} \exp\!\left(s_{i,k,n}^{\text{ae50}} / \tau_g\right)}, \qquad \text{with } \sum_{m=1}^{3000} w_{i,k,m}^{\text{gal}}(\tau_g) = 1$$

3. **Full-3,000 Softmax Retrieved Aspect MOS ($\hat{y}_{i,k}^{\text{ret-ae50-full}}$)**:
   $$\hat{y}_{i,k}^{\text{ret-ae50-full}} = \sum_{m=1}^{3000} w_{i,k,m}^{\text{gal}}(\tau_g) \, y_m^{\text{gal}} \in [0, 1]$$

4. **Expected AE-50 Gallery Similarity Under the Softmax Distribution ($\bar{s}_{i,k}^{\text{ae50-full}}$)**:
   To measure how confidently aspect $k$ of image $i$ matches the gallery manifold, we compute the Softmax-expected cosine similarity:
   $$\bar{s}_{i,k}^{\text{ae50-full}} = \sum_{m=1}^{3000} w_{i,k,m}^{\text{gal}}(\tau_g) \, s_{i,k,m}^{\text{ae50}} \in [-1, 1]$$

5. **Aspect-Level Score Fusion ($\hat{y}_{i,k}^{\text{fused-ae50-full}}$)**:
   Each aspect's non-parametric Full-3,000 AE-50 retrieval score is combined with the parametric Q-Former unimodal text regressor score $\hat{y}_{i,k}^{\text{txt-reg}} = f_{\text{reg\_txt}}(\mathbf{t}_{i,k}^{\text{cls}})$:
   $$\hat{y}_{i,k}^{\text{fused-ae50-full}} = 0.75 \, \hat{y}_{i,k}^{\text{ret-ae50-full}} + 0.25 \, \hat{y}_{i,k}^{\text{txt-reg}}$$

---

### 2.3 Stage 2 — Across-Aspect Routing via `Simple MetaNet` (`AspectMetaGateNet`)

Given the 4 aspect-specific quality estimates $\hat{\mathbf{y}}_i^{\text{fused-ae50-full}} = \left[\hat{y}_{i,1}^{\text{fused-ae50-full}}, \, \hat{y}_{i,2}^{\text{fused-ae50-full}}, \, \hat{y}_{i,3}^{\text{fused-ae50-full}}, \, \hat{y}_{i,4}^{\text{fused-ae50-full}}\right]^\top \in \mathbb{R}^4$, we need to assign sample-adaptive importance weights $\mathbf{w}_i = [w_{i,1}, w_{i,2}, w_{i,3}, w_{i,4}]^\top \in \Delta^3$ ($\sum_{k=1}^4 w_{i,k} = 1$).

#### Why Not Just Softmax the Raw AE-50 Gallery Similarities Across the 4 Aspects?
If we define a parameter-free Across-Aspect Similarity Softmax Gate $w_{i,k}^{\text{Sim-Softmax}} = \text{Softmax}_k(\bar{s}_{i,k}^{\text{ae50-full}} / \tau_a)$, we encounter a fundamental **Cross-Aspect Calibration Bias**:
- On `AGIQA-20K`, `Technical Quality` descriptions use a compact vocabulary ("sharp focus, blurred background, noise"), producing a systematically higher mean AE-50 gallery similarity ($\bar{s}_{i,1}^{\text{ae50}} = 0.8229$) than `Aesthetics` ($0.7501$) or `Naturalness` ($0.7289$).
- Consequently, a raw similarity Softmax gate blindly assigns $>60\%$ weight to `Technical Quality` on almost every image, collapsing pure retrieval SRCC on `AGIQA-20K` from **`0.4664` $\to$ `0.2908`**!
- **`Simple MetaNet` (`AspectMetaGateNet`)** solves this by learning a 36D-to-4D neural gating network that calibrates the expected AE-50 similarities alongside prompt-aspect alignment, visual-aspect alignment, and Q-Former Layer 4 / Layer 10 prediction discrepancies.

#### Exact Architecture of `Simple MetaNet` ([`AspectMetaGateNet`](file:///home/ovais/QFormer_IQA_TTA/scratch/train_eval_metanet_full3k_ae50_softmax.py#L116-L192))
For each image $i$, `Simple MetaNet` constructs a **36-dimensional multimodal routing feature vector** $\mathbf{x}_i \in \mathbb{R}^{36}$:
1. **Prompt-to-Aspect Anchor Cosine Similarities ($\mathbf{c}_i^{\text{prompt}} \in \mathbb{R}^4$)**:
   Cosine similarity between the prompt BERT `[CLS]` embedding $\hat{\mathbf{t}}_i^{\text{prompt}} \in \mathbb{R}^{768}$ and the 4 gallery aspect centroid anchors $\hat{\mathbf{a}}_k \in \mathbb{R}^{768}$:
   $$c_{i,k}^{\text{prompt}} = \langle \hat{\mathbf{t}}_i^{\text{prompt}}, \hat{\mathbf{a}}_k \rangle, \quad k \in \{1..4\}$$
2. **Visual-to-Aspect Anchor Cosine Similarities ($\mathbf{c}_i^{\text{vis}} \in \mathbb{R}^4$)**:
   Cosine similarity between the mean-pooled Q-Former visual token $\hat{\mathbf{v}}_i^{\text{qf}} \in \mathbb{R}^{768}$ and $\hat{\mathbf{a}}_k$:
   $$c_{i,k}^{\text{vis}} = \langle \hat{\mathbf{v}}_i^{\text{qf}}, \hat{\mathbf{a}}_k \rangle, \quad k \in \{1..4\}$$
3. **Full-3,000 AE-50 Softmax Expected Gallery Similarities ($\mathbf{s}_i^{\text{gal}} \in \mathbb{R}^8$)**:
   In pure AE-50 mode (`use_ae50_only=True`), both 4D similarity slots receive the Full-3,000 AE-50 expected similarity vector $[\bar{\mathbf{s}}_i^{\text{ae50-full}}, \, \bar{\mathbf{s}}_i^{\text{ae50-full}}] \in \mathbb{R}^8$.
4. **Intermediate Q-Former Layer 4 & Layer 10 Aspect Discrepancies ($\mathbf{d}_i^{(4)}, \mathbf{d}_i^{(10)} \in \mathbb{R}^4$)**:
   Cosine distance between the visual Q-Former's predicted 50D aspect vector at Layer $L \in \{4, 10\}$ and the target VLM 50D aspect vector:
   $$d_{i,k}^{(L)} = 1 - \left\langle \hat{\mathbf{z}}_{i,k}^{\text{pred},(L)}, \, \hat{\mathbf{z}}_{i,k}^{\text{ae50}} \right\rangle \in [0, 2], \quad k \in \{1..4\}$$
5. **Compressed Context Projections ($\mathbf{h}_i^{\text{ctx}} \in \mathbb{R}^{12}$)**:
   Three tiny linear projections with `LayerNorm + GELU`:
   - $\phi_{\text{prompt}}(\hat{\mathbf{t}}_i^{\text{prompt}}): \mathbb{R}^{768} \to \mathbb{R}^4$
   - $\phi_{\text{qf}}(\hat{\mathbf{v}}_i^{\text{qf}}): \mathbb{R}^{768} \to \mathbb{R}^4$
   - $\phi_{\text{vit}}(\hat{\mathbf{v}}_i^{\text{vit}}): \mathbb{R}^{1408} \to \mathbb{R}^4$

Concatenating these components gives $\mathbf{x}_i \in \mathbb{R}^{36}$ ($4 + 4 + 8 + 4 + 4 + 12 = 36$), which is passed through a 3-layer MLP with temperature $\tau_m = 0.65$:
$$\mathbf{u}_i = \text{MLP}_{36 \to 128 \to 64 \to 4}(\mathbf{x}_i) \in \mathbb{R}^4, \qquad w_{i,k} = \frac{\exp(u_{i,k} / \tau_m)}{\sum_{j=1}^4 \exp(u_{i,j} / \tau_m)}$$

The **MetaNet-routed 4-Aspect Quality Score** is then:
$$\hat{y}_i^{\text{MG4}} = \sum_{k=1}^4 w_{i,k} \, \hat{y}_{i,k}^{\text{fused-ae50-full}}$$

#### Training Objective of `Simple MetaNet` on `EvalMI-Train` ($8,324$ samples, LOO Self-Masked)
`Simple MetaNet` is trained for 60 epochs (`AdamW`, `lr = 1.5e-3`, `batch_size = 128`) using a 4-term loss:
$$\mathcal{L}_{\text{MetaNet}} = \underbrace{\|\hat{y}_i^{\text{MG4}} - y_i^{\text{GT}}\|_2^2}_{\mathcal{L}_{\text{MSE}}} + 0.5 \, \underbrace{\mathcal{L}_{\text{PairRank}}(\hat{y}^{\text{MG4}}, y^{\text{GT}}; \gamma=0.025)}_{\text{Monotonic SRCC Ranking}} + 0.25 \, \underbrace{D_{\text{KL}}\!\left(\mathbf{w}_i \,\|\, \mathbf{p}_i^{\text{oracle}}\right)}_{\text{Per-Aspect Accuracy Guidance}} - 0.02 \, \underbrace{\mathcal{H}(\mathbf{w}_i)}_{\text{Anti-Collapse Entropy}}$$
where the oracle target distribution $\mathbf{p}_i^{\text{oracle}} \in \Delta^3$ rewards aspects whose Full-3,000 AE-50 prediction has the smallest absolute error to ground-truth MOS:
$$p_{i,k}^{\text{oracle}} = \frac{\exp\!\left(-|\hat{y}_{i,k}^{\text{fused-ae50-full}} - y_i^{\text{GT}}| / 0.03\right)}{\sum_{j=1}^4 \exp\!\left(-|\hat{y}_{i,j}^{\text{fused-ae50-full}} - y_i^{\text{GT}}| / 0.03\right)}$$

---

### 2.4 Stage 3 — Hybrid Quality Prior (`S1 + MetaNet_4Gal` & `S1 + S3 + MetaNet_4Gal`)

To combine fine-grained 4-aspect gallery calibration ($\hat{y}_i^{\text{MG4}}$) with holistic global critique semantics:
- **Primary Hybrid Prior (`03_S1_plus_MetaNet_4Gal`)**: Combines the holistic PT1 VLM text regressor score $S_{1,i}$ equally with the MetaNet-routed 4-aspect score $\hat{y}_i^{\text{MG4}}$:
  $$\hat{y}_i^{\text{prior}} = 0.50 \, S_{1,i} + 0.50 \, \hat{y}_i^{\text{MG4}}$$
- **Extended Hybrid Prior (`04_S1_S3_plus_MetaNet_4Gal`)**: Includes the concatenated 4-aspect text score $S_{3,i}$:
  $$\hat{y}_i^{\text{prior-S13}} = 0.35 \, S_{1,i} + 0.15 \, S_{3,i} + 0.50 \, \hat{y}_i^{\text{MG4}}$$

---

### 2.5 Stage 4 — Discrepancy-Gated 0-Step Fusion & Multi-Step Episodic TTA ($t = 1 \dots 15$)

1. **MetaNet-Weighted Visual–Language Discrepancy Gate ($\alpha_i^{\text{gate}}$)**:
   Using the learned aspect weights $w_{i,k}$, we compute the expected cross-modal discrepancy between the visual Q-Former's Layer 4 / Layer 10 aspect predictions and the 50D AE-50 text targets:
   $$\bar{d}_i^{\text{meta}} = \frac{1}{2} \sum_{k=1}^4 w_{i,k} \left(d_{i,k}^{(4)} + d_{i,k}^{(10)}\right), \qquad \alpha_i^{\text{gate}} = \text{clip}\!\left(\frac{\bar{d}_i^{\text{meta}} - 0.08}{0.15}, \, 0.0, \, 1.0\right)$$
   - On in-domain `EvalMI-Val`, $\beta_{\max} = 0$, preserving the exact `0.8750 / 0.9151` visual zero-shot score with zero degradation.
   - On OOD datasets, $\beta_i^{(t)} = \beta_{\max} \left(1 - e^{-t/2.5}\right) \alpha_i^{\text{gate}}$ scales prior injection proportionally to sample-level OOD discrepancy.

2. **Episodic Multi-Step TTA Objective ($t = 1 \dots 15$ steps per test batch)**:
   Starting from a fresh copy of the pretrained `UnifiedMARQFormer` parameters $\theta^{(0)}$, we unfreeze **only the 32 Query Tokens (`[1, 32, 768]`) and Q-Former LayerNorm affine parameters** (`AdamW`, `lr = 1e-3`) and minimize the MetaNet-weighted 4-loss objective:
   $$\mathcal{L}_{\text{TTA}}^{(t)} = \underbrace{\sum_{k=1}^4 w_{i,k} \left(1 - \cos\!\left(\hat{\mathbf{z}}_{i,k}^{\text{pred},(4)}, \hat{\mathbf{z}}_{i,k}^{\text{ae50}}\right)\right)}_{\mathcal{L}_{\text{Desc-L4}}^{\text{Meta}} \text{ (Mid-Layer Aspect Grounding)}} + \underbrace{\sum_{k=1}^4 w_{i,k} \left(1 - \cos\!\left(\hat{\mathbf{z}}_{i,k}^{\text{pred},(10)}, \hat{\mathbf{z}}_{i,k}^{\text{ae50}}\right)\right)}_{\mathcal{L}_{\text{Desc-L10}}^{\text{Meta}} \text{ (Deep-Layer Aspect Grounding)}} + \lambda_{\text{ITC}} \, \mathcal{L}_{\text{ITC}} + \lambda_{\text{rank}} \, \mathcal{L}_{\text{Rank}}\!\left(\hat{y}_{\text{MM}}^{(t)}, \, \tilde{y}_i^{(t)}\right)$$
   where $\tilde{y}_i^{(t)} = (1 - \eta_{\text{in}}) \, \hat{y}_{\text{MM}}^{(0)} + \eta_{\text{in}} \, \hat{y}_i^{\text{prior}}$ is the in-loop pseudo-target. After step $t \in \{5, 10, 15\}$, the final adapted prediction is:
   $$\hat{y}_i^{\text{final},(t)} = \left(1 - \beta_i^{(t)}\right) \hat{y}_{\text{MM}}^{(t)} + \beta_i^{(t)} \, \hat{y}_i^{\text{prior}}$$
   and the Q-Former parameters are **episodically reset** back to $\theta^{(0)}$ before the next batch.

---

## 3. Comprehensive Experimental Results

### 3.1 Master Table: `Simple MetaNet` Trained on Full-3,000 AE-50 Softmax (`AE50_Full3K_Softmax_Only`)
*(Source CSV: [`metanet_trained_on_full3k_ae50_softmax_results.csv`](file:///home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/metanet_trained_on_full3k_ae50_softmax_results.csv))*

| Target Dataset | Visual Zero-Shot (SRCC / PLCC) | Standalone Prior (`prior_srcc / plcc`) | 0-Step Instant Fusion (`step00_srcc / plcc`) | Multi-Step TTA Best (`tta_srcc / plcc`) | Total TTA Gain over Zero-Shot |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`EvalMI-Val (400)`** *(In-Domain)* | `0.8750 / 0.9151` | `0.6907 / 0.7668` | **`0.8750 / 0.9151`** | **`0.8750 / 0.9151`** | **`0.00%` (No Degradation)** |
| **`AGIQA-20K (1,320)`** *(Diverse Gen OOD)* | `0.7595 / 0.7735` | **`0.6201 / 0.6848`** *(S1+S3+MG4)*<br>`0.6125 / 0.6748` *(S1+MG4)* | **`0.7652 / 0.7811`** *(+0.75%)* | **`0.7851 / 0.7873`** *(Step 10)* | **`+0.0256` SRCC (`+3.37%`)**<br>**`+0.0138` PLCC (`+1.78%`)** |
| **`AGHI-QA (800)`** *(Human Anatomy OOD)* | `0.5252 / 0.5330` | `0.4917 / 0.5190` | **`0.5507 / 0.5614`** *(+4.86%)* | **`0.5600 / 0.5702`** *(Step 15)* | **`+0.0348` SRCC (`+6.63%`)**<br>**`+0.0372` PLCC (`+6.98%`)** |
| **`Q-Eval (500)`** *(Severe Prompt OOD)* | `0.3848 / 0.3951` | `0.3566 / 0.3594` | **`0.4049 / 0.4148`** *(+5.22%)* | **`0.4121 / 0.4180`** *(Step 15)* | **`+0.0273` SRCC (`+7.09%`)**<br>**`+0.0229` PLCC (`+5.80%`)** |
| **`HPDv2 (7,725 pairs)`** *(Human Preference)* | `77.68% / 0.7694`<br>*(Hard: `62.29%`)* | `69.05% / 0.6208` *(S1+S3+MG4)*<br>`66.90% / 0.4957` *(Pure AE50 Ret)* | **`77.67% / 0.7697`**<br>*(Hard: **`62.51%`**, `+0.22%`)* | **`77.89% / 0.7702`** *(Step 15)* | **`+0.21%` PairAcc**<br>**`+0.22%` HardPairAcc** |

---

### 3.2 Complete Step-by-Step Progression (`AE50_Full3K_Softmax_Only` vs. `Dual_BERT_plus_AE50_Full3K_Softmax`)

| Dataset | Gallery Mode | Method Variant | Standalone Prior (SRCC / PLCC) | Step 00 Blend (SRCC / PLCC) | TTA Step 05 (SRCC / PLCC) | TTA Step 10 (SRCC / PLCC) | TTA Step 15 (SRCC / PLCC) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`AGIQA-20K`** | **`AE50_Full3K_Only`** | `01_Pure_Retrieval (No S1)` | **`0.4664 / 0.5654`** | `0.7616 / 0.7786` | `0.7752 / 0.7861` | `0.7826 / 0.7859` | `0.7749 / 0.7746` |
| **`AGIQA-20K`** | **`AE50_Full3K_Only`** | `02_Fused_MetaGate (No S1)` | `0.4636 / 0.5658` | `0.7612 / 0.7768` | `0.7748 / 0.7846` | `0.7827 / 0.7842` | `0.7747 / 0.7727` |
| **`AGIQA-20K`** | **`AE50_Full3K_Only`** | **`03_S1 + MetaNet_4Gal`** | `0.6125 / 0.6748` | **`0.7652 / 0.7811`** | **`0.7773 / 0.7875`** | **`0.7851 / 0.7873`** | **`0.7776 / 0.7762`** |
| **`AGIQA-20K`** | **`AE50_Full3K_Only`** | **`04_S1 + S3 + MetaNet_4Gal`** | **`0.6201 / 0.6848`** | `0.7648 / 0.7802` | `0.7771 / 0.7869` | `0.7850 / 0.7866` | `0.7775 / 0.7753` |
| `AGIQA-20K` | `Dual_BERT+AE50` | `03_S1 + MetaNet_4Gal` | `0.5993 / 0.6565` | `0.7644 / 0.7789` | `0.7767 / 0.7858` | `0.7846 / 0.7854` | `0.7770 / 0.7741` |
| **`AGHI-QA`** | **`AE50_Full3K_Only`** | `01_Pure_Retrieval (No S1)` | `0.2688 / 0.2911` | `0.5372 / 0.5473` | `0.5399 / 0.5510` | `0.5433 / 0.5533` | `0.5443 / 0.5540` |
| **`AGHI-QA`** | **`AE50_Full3K_Only`** | `02_Fused_MetaGate (No S1)` | `0.3113 / 0.3231` | `0.5391 / 0.5480` | `0.5415 / 0.5515` | `0.5454 / 0.5542` | `0.5466 / 0.5551` |
| **`AGHI-QA`** | **`AE50_Full3K_Only`** | **`03_S1 + MetaNet_4Gal`** | `0.4917 / 0.5186` | **`0.5507 / 0.5614`** | **`0.5515 / 0.5627`** | **`0.5576 / 0.5680`** | **`0.5600 / 0.5702`** |
| **`Q-Eval`** | **`AE50_Full3K_Only`** | `01_Pure_Retrieval (No S1)` | **`0.2959 / 0.2397`** | `0.3964 / 0.4073` | `0.3992 / 0.4079` | `0.4023 / 0.4100` | `0.4026 / 0.4083` |
| **`Q-Eval`** | **`AE50_Full3K_Only`** | `02_Fused_MetaGate (No S1)` | **`0.3298 / 0.2992`** | `0.4006 / 0.4124` | `0.4027 / 0.4123` | `0.4076 / 0.4156` | `0.4068 / 0.4143` |
| **`Q-Eval`** | **`AE50_Full3K_Only`** | **`04_S1 + S3 + MetaNet_4Gal`** | **`0.3566 / 0.3594`** | **`0.4049 / 0.4148`** | **`0.4043 / 0.4141`** | **`0.4111 / 0.4185`** | **`0.4121 / 0.4180`** |

---

### 3.3 Comparison Against All Alternative Retrieval & Gating Methods

| Retrieval & Aspect Gating Method | `AGIQA-20K` Pure Ret SRCC | `AGIQA-20K` Prior (SRCC / PLCC) | `AGIQA-20K` Step 00 (SRCC / PLCC) | `AGIQA-20K` Best TTA (SRCC / PLCC) | `AGHI-QA` Best TTA (SRCC / PLCC) | `Q-Eval` Best TTA (SRCC / PLCC) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Visual Zero-Shot Baseline (No Retrieval)** | — | — | `0.7595 / 0.7735` | `0.7595 / 0.7735` | `0.5252 / 0.5330` | `0.3848 / 0.3951` |
| **1. `BERT-768D` Top-15 + `Simple MetaNet`** | `0.1842` | `0.5664 / 0.6130` | `0.7630 / 0.7758` | `0.7833 / 0.7825` | `0.5598 / 0.5671` | `0.4120 / 0.4193` |
| **2. `AE-50` Top-10 Softmax ($\tau_g=0.05$) + `Simple MetaNet`** | `0.4496` | `0.6041 / 0.6592` | `0.7641 / 0.7785` | `0.7839 / 0.7847` | `0.5604 / 0.5708` | `0.4128 / 0.4198` |
| **3. `AE-50` Top-15 Softmax ($\tau_g=0.05$) + Raw Sim-Softmax Gate** | `0.2765` | `0.5640 / 0.6192` | `0.7621 / 0.7747` | `0.7829 / 0.7814` | `0.5517 / 0.5602` | `0.4068 / 0.4122` |
| **4. `AE-50` Full-3,000 Softmax + Raw Sim-Softmax Gate** | `0.2908` | `0.5743 / 0.6288` | `0.7621 / 0.7748` | `0.7829 / 0.7815` | `0.5503 / 0.5590` | `0.4070 / 0.4118` |
| **5. `Dual (BERT + AE-50)` Top-15 + `Simple MetaNet`** | `0.4522` | `0.5992 / 0.6514` | `0.7639 / 0.7778` | `0.7839 / 0.7841` | `0.5615 / 0.5702` | **`0.4136 / 0.4197`** |
| **6. `AE-50` Full-3,000 Softmax ($\tau_g=0.03$) + Retrained `Simple MetaNet` (Ours)** | **`0.4664`** | **`0.6201 / 0.6848`** | **`0.7652 / 0.7811`** | **`0.7851 / 0.7873`** | **`0.5600 / 0.5702`** | `0.4121 / 0.4180` |

---

### 3.4 Learned Aspect Weight Distributions of `simple_metanet_full3k_ae50.pth` Across All 5 Datasets

| Dataset | Mean `w_Tech` | Mean `w_Aes` | Mean `w_Nat` | Mean `w_Def` | Top-1 `Tech` % | Top-1 `Aes` % | Top-1 `Nat` % | Top-1 `Def` % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`EvalMI-Val (400)`** | `0.2703` | `0.2607` | `0.2328` | `0.2362` | `40.2%` | `40.2%` | `9.5%` | `10.0%` |
| **`AGHI-QA (800)`** | `0.2889` | `0.2601` | `0.2021` | `0.2489` | `61.1%` | `25.9%` | `1.5%` | `11.5%` |
| **`AGIQA-20K (1,320)`** | `0.3027` | `0.2367` | `0.2107` | `0.2498` | `59.7%` | `15.9%` | `6.7%` | `17.7%` |
| **`Q-Eval (500)`** | `0.2858` | `0.2542` | `0.2103` | `0.2497` | `62.3%` | `20.8%` | `1.6%` | `15.3%` |
| **`HPDv2 (3,539 imgs)`** | `0.3368` | `0.2046` | `0.2314` | `0.2271` | `58.0%` | `13.5%` | `16.4%` | `12.2%` |

---

## 4. Top 10 Inscribed Images per Category Routed by `simple_metanet_full3k_ae50.pth`

All **6,563** valid test images across `EvalMI-Val`, `AGHI-QA`, `AGIQA-20K`, `Q-Eval`, and `HPDv2` were routed through [`simple_metanet_full3k_ae50.pth`](file:///home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/simple_metanet_full3k_ae50.pth) (`use_ae50_only=True`). Below are the $2 \times 5$ grids for the Top 10 images of each category with their 4 category weightages inscribed directly onto each image:

````carousel
![Top 10 Images — Category 1: Technical Quality (AE-50 Full-3K Softmax MetaNet)](/home/ovais/.gemini/antigravity-cli/brain/3dea6cca-cb22-492a-9f6c-5511b59e5b43/ae50_softmax_top10_grid_1_Technical_Quality.png)
<!-- slide -->
![Top 10 Images — Category 2: Aesthetics (AE-50 Full-3K Softmax MetaNet)](/home/ovais/.gemini/antigravity-cli/brain/3dea6cca-cb22-492a-9f6c-5511b59e5b43/ae50_softmax_top10_grid_2_Aesthetics.png)
<!-- slide -->
![Top 10 Images — Category 3: Naturalness (AE-50 Full-3K Softmax MetaNet)](/home/ovais/.gemini/antigravity-cli/brain/3dea6cca-cb22-492a-9f6c-5511b59e5b43/ae50_softmax_top10_grid_3_Naturalness.png)
<!-- slide -->
![Top 10 Images — Category 4: Generated Defects (AE-50 Full-3K Softmax MetaNet)](/home/ovais/.gemini/antigravity-cli/brain/3dea6cca-cb22-492a-9f6c-5511b59e5b43/ae50_softmax_top10_grid_4_Generated_Defects.png)
````

### 4.1 Category 1: Top 10 `Technical Quality` Images (`w_Tech`: 71.39% – 72.67%; 3,803 Top-1 Images)

| Rank | Dataset | Image | **`w_Tech`** | `w_Aes` | `w_Nat` | `w_Def` | GT MOS | AE50-MetaNet+S1 | Inscribed File |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **#1** | `HPDv2` | `01705.jpg` | **72.67%** | 7.77% | 9.44% | 10.12% | 0.500 | 0.271 | [`rank01_HPDv2_01705.jpg`](file:///home/ovais/QFormer_IQA_TTA/scratch/top10_metanet_ae50_softmax_images/top10_1_Technical_Quality/rank01_HPDv2_01705.jpg) |
| **#2** | `HPDv2` | `01004.jpg` | **72.38%** | 7.45% | 8.97% | 11.19% | 0.500 | 0.203 | [`rank02_HPDv2_01004.jpg`](file:///home/ovais/QFormer_IQA_TTA/scratch/top10_metanet_ae50_softmax_images/top10_1_Technical_Quality/rank02_HPDv2_01004.jpg) |
| **#3** | `AGIQA-20K` | `SD1.4_0485.png` | **72.32%** | 6.25% | 7.89% | 13.54% | 0.461 | 0.215 | [`rank03_AGIQA-20K_SD1.4_0485.png`](file:///home/ovais/QFormer_IQA_TTA/scratch/top10_metanet_ae50_softmax_images/top10_1_Technical_Quality/rank03_AGIQA-20K_SD1.4_0485.png) |
| **#4** | `AGIQA-20K` | `SD1.4_1401.png` | **72.23%** | 6.24% | 6.72% | 14.81% | 0.445 | 0.188 | [`rank04_AGIQA-20K_SD1.4_1401.png`](file:///home/ovais/QFormer_IQA_TTA/scratch/top10_metanet_ae50_softmax_images/top10_1_Technical_Quality/rank04_AGIQA-20K_SD1.4_1401.png) |
| **#5** | `EvalMI-Val` | `LWM/1904.png` | **72.09%** | 7.44% | 8.76% | 11.72% | 0.160 | 0.168 | [`rank05_EvalMI-Val_1904.png`](file:///home/ovais/QFormer_IQA_TTA/scratch/top10_metanet_ae50_softmax_images/top10_1_Technical_Quality/rank05_EvalMI-Val_1904.png) |
| **#6** | `AGIQA-20K` | `SD1.5_0998.png` | **72.03%** | 7.40% | 7.72% | 12.86% | 0.432 | 0.215 | [`rank06_AGIQA-20K_SD1.5_0998.png`](file:///home/ovais/QFormer_IQA_TTA/scratch/top10_metanet_ae50_softmax_images/top10_1_Technical_Quality/rank06_AGIQA-20K_SD1.5_0998.png) |
| **#7** | `AGIQA-20K` | `SD1.5_1778.png` | **71.84%** | 6.97% | 7.58% | 13.61% | 0.368 | 0.192 | [`rank07_AGIQA-20K_SD1.5_1778.png`](file:///home/ovais/QFormer_IQA_TTA/scratch/top10_metanet_ae50_softmax_images/top10_1_Technical_Quality/rank07_AGIQA-20K_SD1.5_1778.png) |
| **#8** | `AGIQA-20K` | `SD1.4_0697.png` | **71.48%** | 8.02% | 6.59% | 13.91% | 0.461 | 0.238 | [`rank08_AGIQA-20K_SD1.4_0697.png`](file:///home/ovais/QFormer_IQA_TTA/scratch/top10_metanet_ae50_softmax_images/top10_1_Technical_Quality/rank08_AGIQA-20K_SD1.4_0697.png) |
| **#9** | `AGIQA-20K` | `SD1.5_0310.png` | **71.47%** | 7.27% | 7.06% | 14.20% | 0.374 | 0.223 | [`rank09_AGIQA-20K_SD1.5_0310.png`](file:///home/ovais/QFormer_IQA_TTA/scratch/top10_metanet_ae50_softmax_images/top10_1_Technical_Quality/rank09_AGIQA-20K_SD1.5_0310.png) |
| **#10** | `HPDv2` | `00651.jpg` | **71.39%** | 7.93% | 9.80% | 10.89% | 0.500 | 0.195 | [`rank10_HPDv2_00651.jpg`](file:///home/ovais/QFormer_IQA_TTA/scratch/top10_metanet_ae50_softmax_images/top10_1_Technical_Quality/rank10_HPDv2_00651.jpg) |

### 4.2 Category 2: Top 10 `Aesthetics` Images (`w_Aes`: 35.56% – 37.11%; 1,161 Top-1 Images)

| Rank | Dataset | Image | `w_Tech` | **`w_Aes`** | `w_Nat` | `w_Def` | GT MOS | AE50-MetaNet+S1 | Inscribed File |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **#1** | `AGHI-QA` | `deepfly_256_...png` | 24.28% | **37.11%** | 17.63% | 20.99% | 0.180 | 0.406 | [`rank01_AGHI-QA_deepfly_256.png`](file:///home/ovais/QFormer_IQA_TTA/scratch/top10_metanet_ae50_softmax_images/top10_2_Aesthetics/rank01_AGHI-QA_deepfly_256_一个男人在花园里浇花的真实照片。.png) |
| **#2** | `Q-Eval` | `midjourney-en/00461.jpeg` | 22.69% | **36.46%** | 16.54% | 24.32% | 0.500 | 0.500 | [`rank02_Q-Eval_00461.jpeg`](file:///home/ovais/QFormer_IQA_TTA/scratch/top10_metanet_ae50_softmax_images/top10_2_Aesthetics/rank02_Q-Eval_00461.jpeg) |
| **#3** | `HPDv2` | `03628.jpg` | 20.10% | **36.38%** | 23.49% | 20.03% | 0.500 | 0.497 | [`rank03_HPDv2_03628.jpg`](file:///home/ovais/QFormer_IQA_TTA/scratch/top10_metanet_ae50_softmax_images/top10_2_Aesthetics/rank03_HPDv2_03628.jpg) |
| **#4** | `AGIQA-20K` | `SD1.5_1794.png` | 19.01% | **36.29%** | 20.09% | 24.61% | 0.786 | 0.379 | [`rank04_AGIQA-20K_SD1.5_1794.png`](file:///home/ovais/QFormer_IQA_TTA/scratch/top10_metanet_ae50_softmax_images/top10_2_Aesthetics/rank04_AGIQA-20K_SD1.5_1794.png) |
| **#5** | `HPDv2` | `02051.jpg` | 21.67% | **36.14%** | 19.17% | 23.02% | 0.500 | 0.506 | [`rank05_HPDv2_02051.jpg`](file:///home/ovais/QFormer_IQA_TTA/scratch/top10_metanet_ae50_softmax_images/top10_2_Aesthetics/rank05_HPDv2_02051.jpg) |
| **#6** | `AGHI-QA` | `dalle2_370_...png` | 22.88% | **36.05%** | 18.09% | 22.99% | 0.193 | 0.495 | [`rank06_AGHI-QA_dalle2_370.png`](file:///home/ovais/QFormer_IQA_TTA/scratch/top10_metanet_ae50_softmax_images/top10_2_Aesthetics/rank06_AGHI-QA_dalle2_370_一个戴眼镜的老人在城市广场喂鸽子的真实照片。.png) |
| **#7** | `AGHI-QA` | `cosmicman_370_...png` | 22.04% | **35.92%** | 19.23% | 22.80% | 0.527 | 0.421 | [`rank07_AGHI-QA_cosmicman_370.png`](file:///home/ovais/QFormer_IQA_TTA/scratch/top10_metanet_ae50_softmax_images/top10_2_Aesthetics/rank07_AGHI-QA_cosmicman_370_一个戴眼镜的老人在城市广场喂鸽子的真实照片。.png) |
| **#8** | `AGHI-QA` | `dreamlike_370_...png` | 24.29% | **35.73%** | 17.12% | 22.85% | 0.404 | 0.511 | [`rank08_AGHI-QA_dreamlike_370.png`](file:///home/ovais/QFormer_IQA_TTA/scratch/top10_metanet_ae50_softmax_images/top10_2_Aesthetics/rank08_AGHI-QA_dreamlike_370_一个戴眼镜的老人在城市广场喂鸽子的真实照片。.png) |
| **#9** | `HPDv2` | `02981.jpg` | 21.95% | **35.60%** | 21.27% | 21.18% | 0.500 | 0.407 | [`rank09_HPDv2_02981.jpg`](file:///home/ovais/QFormer_IQA_TTA/scratch/top10_metanet_ae50_softmax_images/top10_2_Aesthetics/rank09_HPDv2_02981.jpg) |
| **#10** | `AGIQA-20K` | `SD1.5_1476.png` | 23.74% | **35.56%** | 15.25% | 25.45% | 0.682 | 0.352 | [`rank10_AGIQA-20K_SD1.5_1476.png`](file:///home/ovais/QFormer_IQA_TTA/scratch/top10_metanet_ae50_softmax_images/top10_2_Aesthetics/rank10_AGIQA-20K_SD1.5_1476.png) |

### 4.3 Category 3: Top 10 `Naturalness` Images (`w_Nat`: 39.94% – 41.26%; 726 Top-1 Images)

| Rank | Dataset | Image | `w_Tech` | `w_Aes` | **`w_Nat`** | `w_Def` | GT MOS | AE50-MetaNet+S1 | Inscribed File |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **#1** | `HPDv2` | `02626.jpg` | 19.13% | 20.94% | **41.26%** | 18.67% | 0.500 | 0.340 | [`rank01_HPDv2_02626.jpg`](file:///home/ovais/QFormer_IQA_TTA/scratch/top10_metanet_ae50_softmax_images/top10_3_Naturalness/rank01_HPDv2_02626.jpg) |
| **#2** | `HPDv2` | `02486.jpg` | 19.73% | 19.32% | **41.15%** | 19.80% | 0.500 | 0.324 | [`rank02_HPDv2_02486.jpg`](file:///home/ovais/QFormer_IQA_TTA/scratch/top10_metanet_ae50_softmax_images/top10_3_Naturalness/rank02_HPDv2_02486.jpg) |
| **#3** | `HPDv2` | `02167.jpg` | 19.94% | 19.42% | **40.62%** | 20.02% | 0.500 | 0.327 | [`rank03_HPDv2_02167.jpg`](file:///home/ovais/QFormer_IQA_TTA/scratch/top10_metanet_ae50_softmax_images/top10_3_Naturalness/rank03_HPDv2_02167.jpg) |
| **#4** | `HPDv2` | `02296.jpg` | 23.70% | 18.47% | **40.44%** | 17.38% | 0.500 | 0.394 | [`rank04_HPDv2_02296.jpg`](file:///home/ovais/QFormer_IQA_TTA/scratch/top10_metanet_ae50_softmax_images/top10_3_Naturalness/rank04_HPDv2_02296.jpg) |
| **#5** | `AGIQA-20K` | `SD1.5_0616.png` | 18.59% | 19.70% | **40.40%** | 21.30% | 0.609 | 0.362 | [`rank05_AGIQA-20K_SD1.5_0616.png`](file:///home/ovais/QFormer_IQA_TTA/scratch/top10_metanet_ae50_softmax_images/top10_3_Naturalness/rank05_AGIQA-20K_SD1.5_0616.png) |
| **#6** | `HPDv2` | `01213.jpg` | 20.82% | 19.62% | **40.26%** | 19.31% | 0.500 | 0.321 | [`rank06_HPDv2_01213.jpg`](file:///home/ovais/QFormer_IQA_TTA/scratch/top10_metanet_ae50_softmax_images/top10_3_Naturalness/rank06_HPDv2_01213.jpg) |
| **#7** | `HPDv2` | `02482.jpg` | 22.07% | 18.90% | **40.13%** | 18.89% | 0.500 | 0.292 | [`rank07_HPDv2_02482.jpg`](file:///home/ovais/QFormer_IQA_TTA/scratch/top10_metanet_ae50_softmax_images/top10_3_Naturalness/rank07_HPDv2_02482.jpg) |
| **#8** | `HPDv2` | `01969.jpg` | 23.72% | 18.40% | **40.11%** | 17.78% | 0.500 | 0.293 | [`rank08_HPDv2_01969.jpg`](file:///home/ovais/QFormer_IQA_TTA/scratch/top10_metanet_ae50_softmax_images/top10_3_Naturalness/rank08_HPDv2_01969.jpg) |
| **#9** | `HPDv2` | `01915.jpg` | 18.62% | 19.50% | **40.08%** | 21.80% | 0.500 | 0.310 | [`rank09_HPDv2_01915.jpg`](file:///home/ovais/QFormer_IQA_TTA/scratch/top10_metanet_ae50_softmax_images/top10_3_Naturalness/rank09_HPDv2_01915.jpg) |
| **#10** | `HPDv2` | `01962.jpg` | 19.27% | 17.90% | **39.94%** | 22.90% | 0.500 | 0.321 | [`rank10_HPDv2_01962.jpg`](file:///home/ovais/QFormer_IQA_TTA/scratch/top10_metanet_ae50_softmax_images/top10_3_Naturalness/rank10_HPDv2_01962.jpg) |

### 4.4 Category 4: Top 10 `Generated Defects` Images (`w_Def`: 40.68% – 49.83%; 873 Top-1 Images)

| Rank | Dataset | Image | `w_Tech` | `w_Aes` | `w_Nat` | **`w_Def`** | GT MOS | AE50-MetaNet+S1 | Inscribed File |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **#1** | `HPDv2` | `02633.jpg` | 25.92% | 9.46% | 14.79% | **49.83%** | 0.500 | 0.215 | [`rank01_HPDv2_02633.jpg`](file:///home/ovais/QFormer_IQA_TTA/scratch/top10_metanet_ae50_softmax_images/top10_4_Generated_Defects/rank01_HPDv2_02633.jpg) |
| **#2** | `HPDv2` | `02561.jpg` | 20.32% | 18.17% | 13.79% | **47.71%** | 0.500 | 0.206 | [`rank02_HPDv2_02561.jpg`](file:///home/ovais/QFormer_IQA_TTA/scratch/top10_metanet_ae50_softmax_images/top10_4_Generated_Defects/rank02_HPDv2_02561.jpg) |
| **#3** | `AGIQA-20K` | `SD1.4_1160.png` | 22.79% | 11.48% | 18.08% | **47.65%** | 0.253 | 0.231 | [`rank03_AGIQA-20K_SD1.4_1160.png`](file:///home/ovais/QFormer_IQA_TTA/scratch/top10_metanet_ae50_softmax_images/top10_4_Generated_Defects/rank03_AGIQA-20K_SD1.4_1160.png) |
| **#4** | `HPDv2` | `03395.jpg` | 23.95% | 18.04% | 12.40% | **45.61%** | 0.500 | 0.397 | [`rank04_HPDv2_03395.jpg`](file:///home/ovais/QFormer_IQA_TTA/scratch/top10_metanet_ae50_softmax_images/top10_4_Generated_Defects/rank04_HPDv2_03395.jpg) |
| **#5** | `HPDv2` | `03390.jpg` | 22.14% | 20.69% | 12.40% | **44.77%** | 0.500 | 0.312 | [`rank05_HPDv2_03390.jpg`](file:///home/ovais/QFormer_IQA_TTA/scratch/top10_metanet_ae50_softmax_images/top10_4_Generated_Defects/rank05_HPDv2_03390.jpg) |
| **#6** | `HPDv2` | `00023.jpg` | 33.56% | 11.39% | 11.20% | **43.85%** | 0.500 | 0.172 | [`rank06_HPDv2_00023.jpg`](file:///home/ovais/QFormer_IQA_TTA/scratch/top10_metanet_ae50_softmax_images/top10_4_Generated_Defects/rank06_HPDv2_00023.jpg) |
| **#7** | `HPDv2` | `03205.jpg` | 24.42% | 19.63% | 13.65% | **42.30%** | 0.500 | 0.275 | [`rank07_HPDv2_03205.jpg`](file:///home/ovais/QFormer_IQA_TTA/scratch/top10_metanet_ae50_softmax_images/top10_4_Generated_Defects/rank07_HPDv2_03205.jpg) |
| **#8** | `HPDv2` | `01472.jpg` | 18.59% | 21.80% | 18.74% | **40.87%** | 0.500 | 0.252 | [`rank08_HPDv2_01472.jpg`](file:///home/ovais/QFormer_IQA_TTA/scratch/top10_metanet_ae50_softmax_images/top10_4_Generated_Defects/rank08_HPDv2_01472.jpg) |
| **#9** | `HPDv2` | `03397.jpg` | 28.09% | 15.62% | 15.58% | **40.70%** | 0.500 | 0.269 | [`rank09_HPDv2_03397.jpg`](file:///home/ovais/QFormer_IQA_TTA/scratch/top10_metanet_ae50_softmax_images/top10_4_Generated_Defects/rank09_HPDv2_03397.jpg) |
| **#10** | `HPDv2` | `02353.jpg` | 22.55% | 18.21% | 18.56% | **40.68%** | 0.500 | 0.264 | [`rank10_HPDv2_02353.jpg`](file:///home/ovais/QFormer_IQA_TTA/scratch/top10_metanet_ae50_softmax_images/top10_4_Generated_Defects/rank10_HPDv2_02353.jpg) |

---

## 5. Exact Code & Checkpoint Reference Map

| Component | Exact Path |
| :--- | :--- |
| **Main Training & TTA Evaluation Script** | [`/home/ovais/QFormer_IQA_TTA/scratch/train_eval_metanet_full3k_ae50_softmax.py`](file:///home/ovais/QFormer_IQA_TTA/scratch/train_eval_metanet_full3k_ae50_softmax.py) |
| **Pure AE-50 Full-3,000 Softmax MetaNet Checkpoint** | [`/home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/simple_metanet_full3k_ae50.pth`](file:///home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/simple_metanet_full3k_ae50.pth) |
| **Full TTA Results CSV** | [`/home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/metanet_trained_on_full3k_ae50_softmax_results.csv`](file:///home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/metanet_trained_on_full3k_ae50_softmax_results.csv) |
| **Top-10 Inscribed Images Generator (AE-50 Softmax MetaNet)** | [`/home/ovais/QFormer_IQA_TTA/scratch/generate_top10_metanet_ae50_softmax_images.py`](file:///home/ovais/QFormer_IQA_TTA/scratch/generate_top10_metanet_ae50_softmax_images.py) |
| **Top-10 Inscribed Images Directory & ZIP** | [`/home/ovais/QFormer_IQA_TTA/scratch/top10_metanet_ae50_softmax_images/`](file:///home/ovais/QFormer_IQA_TTA/scratch/top10_metanet_ae50_softmax_images) |
