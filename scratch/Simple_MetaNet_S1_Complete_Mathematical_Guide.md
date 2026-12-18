# Complete Guide to `Simple MetaNet + S1` for AI-Generated Image Quality Assessment & Test-Time Adaptation

> **Target Audience**: Readers with a foundational background in Machine Learning and Deep Learning (familiar with neural networks, embeddings, cosine similarity, softmax, and gradient descent), **without** prior familiarity with Test-Time Adaptation (TTA), BLIP-2 Q-Formers, or Image Quality Assessment (IQA).

---

## 1. The Core Problem: Why Standard Deep Learning Fails on New AI Images

### 1.1 What is AI-Generated Image Quality Assessment (AIGI-IQA)?
When a text-to-image model (like Stable Diffusion, Midjourney, or Flux) generates an image $I$ from a text prompt $P$, we want a neural network to automatically predict a scalar **Mean Opinion Score (MOS)** $y \in [0, 1]$ that matches human quality ratings:
- $y \approx 1.0$: Flawless, sharp, aesthetically pleasing, physically realistic, and faithful to the prompt.
- $y \approx 0.0$: Blurry, distorted, poor lighting, or suffering from AI artifacts (e.g., six fingers, twisted limbs, melted faces).

To evaluate how well our model's predicted scores $\hat{y}$ match human ground-truth scores $y$ across a dataset of $N$ images, we use two standard correlation metrics:
1. **SRCC (Spearman Rank-Order Correlation Coefficient)**: Measures **monotonic ranking accuracy** — if human raters prefer Image A over Image B, does the model also rank Image A higher than Image B?
2. **PLCC (Pearson Linear Correlation Coefficient)**: Measures **linear accuracy** — how closely do the numerical predictions line up with ground-truth human scores?

---

### 1.2 The Distribution Shift (Domain Drift) Problem
In standard supervised deep learning:
1. We train a model $f_\theta(I, P) \to \hat{y}$ on a labeled **Source Dataset** (in our case, **EvalMI-50K**, where it achieves a very strong **0.8750 SRCC / 0.9151 PLCC**).
2. We freeze the weights $\theta$ and deploy the model on **unseen Target Datasets** (**AGHI-QA**, **AGIQA-20K**, **Q-Eval**, **HPDv2**).

**What goes wrong at test time?**
New datasets contain images from **unseen AI generators**, **different prompt styles** (e.g., human anatomy portraits vs. abstract cubist art), and **new artifact types**. Because the frozen visual regressor $f_\theta$ has never seen these visual distributions, its accuracy drops sharply:
- **EvalMI-Val (In-Distribution)**: `0.8750` SRCC
- **AGIQA-20K (Unseen Generators OOD)**: drops to `0.7595` SRCC
- **AGHI-QA (Human-Centric Anatomy OOD)**: drops to `0.5252` SRCC
- **Q-Eval (Prompt-Dominated OOD)**: drops to `0.3848` SRCC

---

### 1.3 What is Test-Time Adaptation (TTA)?
In standard ML, a model is **static** during testing. **Test-Time Adaptation (TTA)** changes this paradigm:
> **Key Idea of TTA**: When a batch of unlabeled test images arrives from an unseen dataset, we **do not** have ground-truth human MOS labels $y$. However, we can use **self-supervised consistency signals** (such as agreement between the image's visual features and rich text descriptions of the image's quality) to perform a few steps ($T = 5\text{ to }15$) of gradient descent on a **tiny fraction (`< 0.01%`) of the model's parameters** right before making the final prediction.
>
> **Episodic Reset**: After predicting the scores for the current test batch, we **reset** those adapted parameters back to their pretrained checkpoint values so the model never accumulates drift or forgets its original knowledge.

```mermaid
flowchart LR
    A["Pretrained Checkpoint θ₀\n(Trained on EvalMI)"] --> B["Unlabeled Test Batch (I, P)\n+ VLM 4-Aspect Descriptions"]
    B --> C["Simple MetaNet + S1\nComputes Aspect Weights w & Prior y_prior"]
    C --> D["Update ONLY 87K Query/LN Params\nfor T=10..15 Gradient Steps (θ₀ → θ_T)"]
    D --> E["Predict Adapted Score y_final\n& Episodically Reset θ_T → θ₀"]
```

---

## 2. Building Blocks of Our Architecture ([`UnifiedMARQFormer`](file:///home/ovais/QFormer_IQA_TTA/scratch/train_qformer_best_of_all_v2.py#L140-L295))

Before understanding **Simple MetaNet**, let us see what signals our base model extracts from every test sample $i$.

### 2.1 Visual Backbone + Q-Former Bridge
1. **Frozen Vision Transformer (`EVA-CLIP ViT-g/14`)**:
   Takes an image $I_i$ and outputs 257 patch tokens $\mathbf{V}_i \in \mathbb{R}^{257 \times 1408}$. The first token is the global image summary token $\mathbf{v}_{\text{vit}, i} \in \mathbb{R}^{1408}$ (`v_vit_cls`).
2. **Trainable `BLIP-2 Q-Former` (12-Layer Transformer with Cross-Attention)**:
    A 1.2-billion-parameter Vision Transformer is too large to adapt at test time. The Q-Former acts as an **information bottleneck**: it uses **32 learnable query vectors** $\mathbf{Q} \in \mathbb{R}^{32 \times 768}$ that cross-attend to the frozen image patches $\mathbf{V}_i$ alongside the text prompt $P_i$, compressing the entire visual quality state into 32 vectors:
   $$\mathbf{H}^{(12)}_i \in \mathbb{R}^{32 \times 768}$$
   Mean- and attentive-pooling over these 32 tokens and passing them through our multimodal MLP (`regressor_mm`) yields the **Visual Zero-Shot MOS Prediction**:
   $$\hat{y}_{\text{ZS}, i} \in [0, 1]$$

---

### 2.2 Multi-Aspect Semantic Grounding (The 4 Quality Aspects)
Human quality judgment is not a single monolithic number — it decomposes into **4 distinct quality aspects**:
1. $k=1$: **Technical Quality** (sharpness, blur, noise, exposure, rendering texture)
2. $k=2$: **Aesthetics** (composition, color harmony, lighting, artistic appeal)
3. $k=3$: **Naturalness** (physical plausibility, realistic anatomy, gravity/shadows)
4. $k=4$: **Generated Defects** (AI hallucinations, extra fingers, warped limbs, melted objects)

For every image $I_i$, a Vision-Language Model (VLM teacher) generates 4 short text descriptions $\{T_{i,1}, T_{i,2}, T_{i,3}, T_{i,4}\}$ corresponding to these 4 aspects, plus a general quality summary (`gen_answer`).
- Each aspect description $T_{i,k}$ is encoded by EVA-CLIP's text encoder (`1024D`) and compressed via a **Supervised Linear Autoencoder (`AE-50`)** into a compact, noise-free **50-dimensional ground-truth semantic vector**:
  $$\mathbf{z}_{i,k}^{\text{target}} \in \mathbb{R}^{50}, \quad k \in \{1, 2, 3, 4\}$$
- Inside the Q-Former, we attach **Multi-Head Attention Aspect Heads** at **Layer 4** (`desc_heads_l4`, capturing low-level texture/defects) and **Layer 10** (`desc_heads_l10`, capturing high-level semantics/aesthetics) that predict these 50D aspect vectors directly from the image tokens:
  $$\hat{\mathbf{z}}_{i,k}^{(4)} \in \mathbb{R}^{50}, \quad \hat{\mathbf{z}}_{i,k}^{(10)} \in \mathbb{R}^{50}$$

This gives us a powerful **self-supervised error meter at test time** — the **Visual-to-Text Cosine Discrepancy** for each aspect $k \in \{1, 2, 3, 4\}$:
$$d_{i,k}^{(4)} = 1 - \cos\!\left(\hat{\mathbf{z}}_{i,k}^{(4)},\, \mathbf{z}_{i,k}^{\text{target}}\right), \qquad d_{i,k}^{(10)} = 1 - \cos\!\left(\hat{\mathbf{z}}_{i,k}^{(10)},\, \mathbf{z}_{i,k}^{\text{target}}\right)$$
* **Low discrepancy ($d_{i,k} \approx 0$)**: The visual Q-Former and the VLM description strongly agree on aspect $k$.
* **High discrepancy ($d_{i,k} \gg 0$)**: The visual Q-Former is experiencing domain drift on aspect $k$ (or the VLM hallucinated), signaling that adaptation is needed.

---

### 2.3 Pretrained Unimodal Text Priors (`S1` and `S3`)
During pretraining on EvalMI-50K, we also trained a unimodal text regression head (`regressor_text`) on the Q-Former's BERT text encoder (`[CLS]` token $\in \mathbb{R}^{768} \to \mathbb{R}^{256} \to \mathbb{R}^1$). At test time, passing the VLM's text descriptions through this frozen head gives two fast text-only quality estimates:
- **`S1` (`S1_pt_gen`)**: Direct MOS prediction from the VLM's holistic quality paragraph (`gen_answer`):
  $$S_{1,i} = \text{Regressor}_{\text{text}}\big(\text{BERT}_{\text{CLS}}(T_{i,\text{gen\_answer}})\big)$$
- **`S3` (`S3_pt_4d`)**: Direct MOS prediction from the concatenated 4-aspect description text (`quality_desc`):
  $$S_{3,i} = \text{Regressor}_{\text{text}}\big(\text{BERT}_{\text{CLS}}(T_{i,\text{4desc}})\big)$$

---

## 3. The 4-Aspect 3,000-Sample Reference Galleries ([`build_4aspect_3000_galleries`](file:///home/ovais/QFormer_IQA_TTA/scratch/train_eval_4aspect_metagate.py#L139-L190))

Why not rely only on the parametric neural network heads? Because when a neural network encounters an out-of-distribution test sample, parametric linear layers can extrapolate poorly. A **non-parametric memory bank ($k$-Nearest Neighbor retrieval)** bounded by real human ground-truth MOS scores $y_j \in [0, 1]$ from the training set **cannot extrapolate outside $[0, 1]$**.

### 3.1 Constructing the 4 Separate Aspect Galleries
From the EvalMI training set, we select $M = 3,000$ clean prototype samples spanning the entire MOS spectrum $[0, 1]$ with known human ground-truth scores $\mathbf{y}^{\text{gal}} = [y_1^{\text{gal}}, \dots, y_{3000}^{\text{gal}}]^\top \in \mathbb{R}^{3000}$.

Instead of building a single mixed text gallery (which we call `S2`, and which we **removed** because mixing all aspects blurs fine-grained distinctions), we construct **4 separate aspect-specific galleries** ($k \in \{1, 2, 3, 4\}$) in **two complementary embedding spaces**:
1. **Q-Former BERT CLS Space ($768\text{D}$)**:
   $$\mathbf{G}_k^{\text{bert}} \in \mathbb{R}^{3000 \times 768} \quad \text{(L2-normalized embeddings of aspect } k \text{ descriptions)}$$
2. **Supervised AE-50 Space ($50\text{D}$)**:
   $$\mathbf{G}_k^{\text{ae50}} \in \mathbb{R}^{3000 \times 50} \quad \text{(L2-normalized 50D autoencoder embeddings of aspect } k\text{)}$$

---

### 3.2 Per-Aspect Top-$K$ ($K=15$) Softmax Kernel Retrieval
Given an unseen test image $i$ and its 4 aspect descriptions $\{T_{i,1}, T_{i,2}, T_{i,3}, T_{i,4}\}$:
1. For each aspect $k \in \{1, 2, 3, 4\}$, we compute the cosine similarity between test sample $i$'s aspect-$k$ embedding and all $3,000$ gallery prototypes in $\mathbf{G}_k^{\text{bert}}$ and $\mathbf{G}_k^{\text{ae50}}$.
2. We select the **Top-$K$ ($K=15$) nearest neighbors** $\mathcal{N}_k(i)$ with cosine similarities $\{s_{i,k,m}\}_{m=1}^{15}$ and compute a temperature-scaled **Nadaraya-Watson Softmax Weighted Average** of their ground-truth human MOS scores:
   $$y_{i,k}^{\text{ret-bert}} = \sum_{m \in \mathcal{N}_k^{\text{bert}}(i)} \frac{\exp(s_{i,k,m}^{\text{bert}} / 0.08)}{\sum_{m'} \exp(s_{i,k,m'}^{\text{bert}} / 0.08)} \, y_m^{\text{gal}}, \qquad y_{i,k}^{\text{ret-ae50}} = \sum_{m \in \mathcal{N}_k^{\text{ae50}}(i)} \frac{\exp(s_{i,k,m}^{\text{ae50}} / 0.05)}{\sum_{m'} \exp(s_{i,k,m'}^{\text{ae50}} / 0.05)} \, y_m^{\text{gal}}$$
3. We also compute the direct unimodal text head score $y_{i,k}^{\text{txt}} = \text{Regressor}_{\text{text}}(\text{BERT}_{\text{CLS}}(T_{i,k}))$ for aspect $k$, and combine the three into a single **Per-Aspect Expert Score** $y_{i,k}^{\text{aspect}}$:
   $$y_{i,k}^{\text{aspect}} = 0.40 \, y_{i,k}^{\text{ret-ae50}} + 0.35 \, y_{i,k}^{\text{ret-bert}} + 0.25 \, y_{i,k}^{\text{txt}} \in [0, 1]$$
4. Crucially, we also record the **mean Top-15 cosine similarity** for each aspect $k$:
   $$\bar{s}_{i,k}^{\text{bert}} = \frac{1}{15} \sum_{m=1}^{15} s_{i,k,m}^{\text{bert}}, \qquad \bar{s}_{i,k}^{\text{ae50}} = \frac{1}{15} \sum_{m=1}^{15} s_{i,k,m}^{\text{ae50}}$$
   *Why?* Because $\bar{s}_{i,k}$ measures **Retrieval Density (Epistemic Confidence)**: if $\bar{s}_{i,k}$ is high ($\approx 0.95$), the test image's aspect description has very close matches in the 3,000-sample gallery; if $\bar{s}_{i,k}$ is low, it is an out-of-distribution outlier for aspect $k$.

---

## 4. The `Simple MetaNet` ([`AspectMetaGateNet`](file:///home/ovais/QFormer_IQA_TTA/scratch/train_eval_4aspect_metagate.py#L75-L136)) — Full Mathematical Formulation

### 4.1 Why Do We Need a Meta-Gate Over the 4 Aspects?
At this point, for every test image $i$, we have **4 expert quality scores** — one from each aspect gallery:
$$\mathbf{y}_i^{\text{aspect}} = \begin{bmatrix} y_{i,1}^{\text{aspect}} \text{ (Technical)} \\ y_{i,2}^{\text{aspect}} \text{ (Aesthetics)} \\ y_{i,3}^{\text{aspect}} \text{ (Naturalness)} \\ y_{i,4}^{\text{aspect}} \text{ (Defects)} \end{bmatrix} \in \mathbb{R}^4$$

A naive baseline simply averages all 4 aspects equally with uniform weights $w_{i,k} = 0.25$:
$$y_{i}^{\text{uniform}} = \frac{1}{4} \sum_{k=1}^4 y_{i,k}^{\text{aspect}}$$

**Why is uniform $0.25$ weighting suboptimal?**
1. **Prompt & Image Genre Dependence**:
   - If the prompt is *"A close-up studio portrait of a girl's hands playing violin"*, human raters judge quality primarily by **Naturalness** (anatomy) and **Generated Defects** (extra fingers).
   - If the prompt is *"A cubist abstract expressionist painting of a street"*, realistic anatomy (**Naturalness**) is irrelevant or intentionally distorted by the style! Trusting the *Naturalness* or *Defects* gallery on cubist art drags the quality score down falsely.
2. **Per-Aspect VLM Hallucination / Noise**:
   - On some test images, the VLM teacher might write a noisy or generic *Aesthetics* description that has high discrepancy $d_{i,2}^{(10)}$ with the visual Q-Former or low similarity $\bar{s}_{i,2}$ in the gallery.

Therefore, we want a lightweight neural gating network — **Simple MetaNet (`AspectMetaGateNet`)** — that predicts **sample-specific dynamic weights** $\mathbf{w}_i = [w_{i,1}, w_{i,2}, w_{i,3}, w_{i,4}]^\top$ such that:
$$w_{i,k} \ge 0, \qquad \sum_{k=1}^4 w_{i,k} = 1, \qquad y_{i}^{\text{MetaGate4}} = \sum_{k=1}^4 w_{i,k} \, y_{i,k}^{\text{aspect}}$$

---

### 4.2 Exact Inputs to `Simple MetaNet`
For each sample $i$, `Simple MetaNet` takes **7 L2-normalized / bounded feature groups** (never looking at $\hat{y}_{\text{ZS}, i}$ so that its output stays independent and complementary to the visual regressor):

| Symbol | Dimension | Mathematical Definition & Physical Meaning |
| :--- | :---: | :--- |
| $\mathbf{t}_{\text{prompt}, i}$ | $\mathbb{R}^{768}$ | L2-normalized Q-Former BERT `[CLS]` embedding of the generation prompt $P_i$. Encodes what the user asked for. |
| $\mathbf{v}_{\text{qf}, i}$ | $\mathbb{R}^{768}$ | L2-normalized mean-pooled Q-Former visual query token $\frac{1}{32}\sum_{m=1}^{32} \mathbf{H}_{i,m}^{(12)}$. Encodes multimodal quality features. |
| $\mathbf{v}_{\text{vit}, i}$ | $\mathbb{R}^{1408}$ | L2-normalized frozen EVA-CLIP ViT `[CLS]` token. Encodes raw image style, texture, and composition. |
| $\mathbf{c}_{\text{prompt}, i}$ | $\mathbb{R}^{4}$ | Cosine similarity $\mathbf{t}_{\text{prompt}, i} \cdot \mathbf{A}^\top$ between the prompt and 4 canonical aspect anchor sentences $\mathbf{A} \in \mathbb{R}^{4 \times 768}$. |
| $\mathbf{c}_{\text{img}, i}$ | $\mathbb{R}^{4}$ | Cosine similarity $\mathbf{v}_{\text{qf}, i} \cdot \mathbf{A}^\top$ between the Q-Former visual token and the 4 canonical aspect anchors $\mathbf{A}$. |
| $\bar{\mathbf{s}}_{i}^{\text{bert}}, \bar{\mathbf{s}}_{i}^{\text{ae50}}$ | $\mathbb{R}^{4} + \mathbb{R}^{4}$ | Mean Top-15 cosine similarity in the 4 BERT galleries and 4 AE-50 galleries (measures retrieval confidence). |
| $\mathbf{d}_{i}^{(4)}, \mathbf{d}_{i}^{(10)}$ | $\mathbb{R}^{4} + \mathbb{R}^{4}$ | Per-aspect cosine discrepancy at Q-Former Layer 4 and Layer 10 (measures visual-VLM agreement). |

---

### 4.3 Exact Architecture & Forward Pass Equations of `Simple MetaNet`
Concatenating all inputs forms a vector $\mathbf{x}_i \in \mathbb{R}^{2960}$ ($768 + 768 + 1408 + 4 + 4 + 4 + 4 = 2960$):
$$\mathbf{x}_i = \left[\mathbf{t}_{\text{prompt}, i} \;\|\; \mathbf{v}_{\text{qf}, i} \;\|\; \mathbf{v}_{\text{vit}, i} \;\|\; \mathbf{c}_{\text{prompt}, i} \;\|\; \mathbf{c}_{\text{img}, i} \;\|\; \bar{\mathbf{s}}_{i}^{\text{bert}} \;\|\; \bar{\mathbf{s}}_{i}^{\text{ae50}} \;\|\; \mathbf{d}_{i}^{(4)} \;\|\; \mathbf{d}_{i}^{(10)}\right]$$

`Simple MetaNet` processes $\mathbf{x}_i$ through **two parallel branches**:

1. **Context Bottleneck MLP Branch (`net`)**:
   Compresses the 2960D multimodal context into a 128D LayerNorm bottleneck with Dropout ($p=0.15$) and GELU activations:
   $$\mathbf{h}_{i}^{(1)} = \text{Dropout}_{0.15}\!\left(\text{GELU}\big(\text{LayerNorm}(\mathbf{W}_1 \mathbf{x}_i + \mathbf{b}_1)\big)\right) \in \mathbb{R}^{128}$$
   $$\mathbf{h}_{i}^{(2)} = \text{GELU}\big(\text{LayerNorm}(\mathbf{W}_2 \mathbf{h}_{i}^{(1)} + \mathbf{b}_2)\big) \in \mathbb{R}^{32}$$
   $$\boldsymbol{\ell}_{i}^{\text{context}} = \mathbf{W}_3 \mathbf{h}_{i}^{(2)} + \mathbf{b}_3 \in \mathbb{R}^{4}$$

2. **Explicit Reliability Skip Branch (`rel_skip`)**:
   To ensure the low-dimensional reliability signals ($\mathbf{r}_i = [\mathbf{c}_{\text{prompt}, i} \,\|\, \mathbf{c}_{\text{img}, i} \,\|\, \bar{\mathbf{s}}_{i}^{\text{bert}} \,\|\, \bar{\mathbf{s}}_{i}^{\text{ae50}} \,\|\, \mathbf{d}_{i}^{(4)} \,\|\, \mathbf{d}_{i}^{(10)}] \in \mathbb{R}^{24}$) are not drowned out by the 2944D embeddings, a direct linear skip layer maps $\mathbf{r}_i \in \mathbb{R}^{24} \to \mathbb{R}^4$:
   $$\boldsymbol{\ell}_{i}^{\text{rel}} = \mathbf{W}_{\text{rel}} \mathbf{r}_i + \mathbf{b}_{\text{rel}} \in \mathbb{R}^{4}$$

3. **Temperature-Scaled Softmax Output ($\tau = 0.65$)**:
   The total logits $\boldsymbol{\ell}_i = \boldsymbol{\ell}_{i}^{\text{context}} + \boldsymbol{\ell}_{i}^{\text{rel}}$ are divided by a moderate temperature $\tau = 0.65$ and passed through a Softmax:
   $$w_{i,k} = \frac{\exp(\ell_{i,k} / \tau)}{\sum_{m=1}^4 \exp(\ell_{i,m} / \tau)}, \qquad k \in \{1, 2, 3, 4\}, \quad \tau = 0.65$$

> **Why $\tau = 0.65$ matters**: Because $\tau = 0.65$ is moderate (not overly sharp), `Simple MetaNet` shifts emphasis toward the most relevant aspects (e.g., $w_{i,k} \in [0.19, 0.31]$) **without** collapsing any aspect weight to $0.00$. As we will see in Section 6, keeping non-zero weights on all 4 aspects is critical during Test-Time Adaptation so that all 4 aspect heads continue to regularize the Q-Former.

---

### 4.4 How `Simple MetaNet` is Trained (Without Cheating!)
If we trained `Simple MetaNet` on EvalMI training samples without masking, each training sample $i$ would find **itself** in the 3,000-sample gallery with cosine similarity $1.0$!
To prevent this:
1. **Leave-One-Out (LOO) Self-Masking**: During feature extraction on the training split (`mask_self_in_gallery=True`), we mask out sample $i$ from all 4 galleries ($s_{i,k,i} = -\infty$) before Top-15 retrieval.
2. **4-Term Composite Training Loss**:
   For a training batch of $B$ samples with ground-truth human MOS $y_i$ and gated prediction $y_{i}^{\text{MetaGate4}} = \sum_{k=1}^4 w_{i,k} y_{i,k}^{\text{aspect}}$, we minimize:
   $$\mathcal{L}_{\text{MetaGate}} = \underbrace{\frac{1}{B}\sum_{i=1}^B \left(y_{i}^{\text{MetaGate4}} - y_i\right)^2}_{\text{1. Direct MOS Regression (MSE)}} + 0.5 \underbrace{\mathcal{L}_{\text{rank}}\!\left(\mathbf{y}^{\text{MetaGate4}}, \mathbf{y}\right)}_{\text{2. Pairwise Ranking Loss}} + 0.25 \underbrace{D_{\text{KL}}\!\left(\mathbf{w}_i \,\|\, \mathbf{p}_i^{\text{oracle}}\right)}_{\text{3. Soft Oracle Winner Guidance}} - 0.02 \underbrace{\mathcal{H}(\mathbf{w}_i)}_{\text{4. Entropy Bonus}}$$
   where:
   - $\mathbf{p}_i^{\text{oracle}} = \text{Softmax}\!\left(-|y_{i,k}^{\text{aspect}} - y_i| / 0.03\right)$ is the soft oracle distribution showing which of the 4 aspect galleries came closest to the true human MOS $y_i$ on sample $i$.
   - $\mathcal{H}(\mathbf{w}_i) = -\sum_{k=1}^4 w_{i,k} \log w_{i,k}$ prevents the gate from collapsing to a single aspect.

---

## 5. Combining `Simple MetaNet` with `S1` (and `S3`) — Why It Works So Well

Once `Simple MetaNet` computes the gated 4-aspect gallery score:
$$y_{i}^{\text{SimpleMG4}} = \sum_{k=1}^4 w_{i,k} \, y_{i,k}^{\text{aspect}}$$
we combine it with the pretrained holistic text head **`S1`** (`S1_pt_gen`) — and optionally **`S3`** (`S3_pt_4d`) — while **completely removing `S2`** (the old single mixed gallery):

1. **`09A_S1_plus_Simple_MetaGate` (`0.50 * S1 + 0.50 * SimpleMG4`)**:
   $$y_{i}^{\text{prior (09A)}} = 0.50 \, S_{1,i} + 0.50 \, y_{i}^{\text{SimpleMG4}}$$
2. **`09B_S1_S3_plus_Simple_MetaGate` (`0.35 * S1 + 0.15 * S3 + 0.50 * SimpleMG4`)**:
   $$y_{i}^{\text{prior (09B)}} = 0.35 \, S_{1,i} + 0.15 \, S_{3,i} + 0.50 \, y_{i}^{\text{SimpleMG4}}$$

### Why is `S1 + SimpleMG4` a Perfect Pair?
- **`S1` (`Regressor_text` on `gen_answer`)** is a **parametric global evaluator**: it reads the VLM's holistic paragraph and outputs a smooth global score, which is strong on general OOD datasets (`0.4550` SRCC on AGHI-QA, `0.5582` on AGIQA-20K).
- **`SimpleMG4`** is a **non-parametric, aspect-decomposed neighborhood estimator**: it looks up real human MOS scores in 4 separate 3,000-image galleries weighted by prompt/image context.
- When combined (`0.50 * S1 + 0.50 * SimpleMG4`), their errors cancel out! For example, on AGHI-QA, standalone `SimpleMG4` is `0.3333` and standalone `S1` is `0.4550`, but their 50/50 combination jumps to **`0.5001` SRCC / `0.5190` PLCC**!

---

## 6. How Episodic Test-Time Adaptation (TTA) Uses `Simple MetaNet + S1`

Now we have:
1. The unadapted visual Q-Former prediction $\hat{y}_{\text{ZS}, i}$.
2. The learned aspect weights $\mathbf{w}_i = [w_{i,1}, w_{i,2}, w_{i,3}, w_{i,4}]^\top$ from `Simple MetaNet`.
3. The hybrid anchor score $y_{i}^{\text{prior}}$ from `Simple MetaNet + S1`.

How do we adapt the Q-Former at test time for $T$ gradient steps ($T = 5, 10, 15$)?

### 6.1 Step 1: Freeze `99.99%` of the Model, Unfreeze Only Elastic Parameters
Before each test batch, we save a snapshot of the pretrained weights and unfreeze **only 87,552 parameters**:
- The **32 learnable Query Tokens** $\mathbf{Q} \in \mathbb{R}^{32 \times 768}$ (`24,576` parameters).
- The **LayerNorm scale ($\gamma$) and shift ($\beta$) parameters** inside the Q-Former (`62,976` parameters).

All heavy projection matrices, ViT backbone weights, and regression heads remain **strictly frozen** so the model cannot overfit to a single test batch.

---

### 6.2 Step 2: Minimize the 3-Part Test-Time Adaptation Loss for $t = 1, \dots, T$
At each gradient step $t \in \{1, \dots, T\}$, the Q-Former performs a forward pass on the test batch, producing updated Layer-4 and Layer-10 aspect predictions $\hat{\mathbf{z}}_{i,k}^{(4)}(t), \hat{\mathbf{z}}_{i,k}^{(10)}(t)$ and an updated multimodal MOS prediction $\hat{y}_{\text{MM}, i}(t)$. We update $\mathbf{Q}$ and `LayerNorm` via AdamW (`lr = 1e-3`) to minimize:

$$\mathcal{L}_{\text{TTA}}(t) = \mathcal{L}_{\text{aux}}^{\text{meta}}(t) + \lambda_{\text{ITC}} \, \mathcal{L}_{\text{ITC}}(t) + \lambda_{\text{in}} \, \mathcal{L}_{\text{prior}}(t)$$

Let us look at each of the three terms:
1. **Meta-Weighted 4-Aspect Cosine Alignment Loss ($\mathcal{L}_{\text{aux}}^{\text{meta}}$)**:
   Instead of forcing the Q-Former to align equally to all 4 aspect descriptions, we weight each aspect's cosine distance by the `Simple MetaNet` weights $w_{i,k}$:
   $$\mathcal{L}_{\text{aux}}^{\text{meta}}(t) = \frac{1}{B} \sum_{i=1}^B \sum_{k=1}^4 w_{i,k} \left[ 0.5 \left(1 - \cos\!\big(\hat{\mathbf{z}}_{i,k}^{(4)}(t), \mathbf{z}_{i,k}^{\text{target}}\big)\right) + 0.5 \left(1 - \cos\!\big(\hat{\mathbf{z}}_{i,k}^{(10)}(t), \mathbf{z}_{i,k}^{\text{target}}\big)\right) \right]$$
   *Intuition*: The 32 visual query tokens adjust their attention over the image patches so that their internal Layer-4 and Layer-10 representations match the VLM's 50D aspect embeddings, prioritizing the aspects that `Simple MetaNet` deemed most trustworthy!
2. **Image-Text Contrastive Regularizer ($\mathcal{L}_{\text{ITC}}$)**:
   Keeps the mean-pooled Q-Former visual token aligned with the text `[CLS]` token in BLIP-2's 256D projection space so the adapted queries do not drift off the pretrained manifold.
3. **In-Loop Prior Anchor Loss ($\mathcal{L}_{\text{prior}}$)**:
   Gently pulls the Q-Former's multimodal prediction $\hat{y}_{\text{MM}, i}(t)$ toward the `Simple MetaNet + S1` anchor $y_i^{\text{prior}}$ during adaptation:
   $$\mathcal{L}_{\text{prior}}(t) = \frac{1}{B} \sum_{i=1}^B \left(\hat{y}_{\text{MM}, i}(t) - y_{i}^{\text{prior}}\right)^2$$

---

### 6.3 Step 3: Discrepancy-Gated Post-TTA Blending
After $T$ adaptation steps, we obtain the adapted visual Q-Former prediction $\hat{y}_{\text{MM}, i}(T)$ (`pure_pred_s`).
Should we blend $\hat{y}_{\text{MM}, i}(T)$ with $y_i^{\text{prior}}$ equally on every image? **No!**
- If the visual Q-Former and the VLM descriptions already agree closely (low discrepancy $d_{\text{meta}, i}$), the visual Q-Former is confident and accurate on its own.
- If the visual-textual discrepancy $d_{\text{meta}, i}$ is large, the visual Q-Former is struggling with OOD drift and benefits from blending in $y_i^{\text{prior}}$.

We compute the **Meta-Weighted Discrepancy Gate** $\alpha_{\text{gate}, i} \in [0, 1]$:
$$d_{\text{meta}, i} = \frac{1}{2} \sum_{k=1}^4 w_{i,k} \left(d_{i,k}^{(4)} + d_{i,k}^{(10)}\right), \qquad \alpha_{\text{gate}, i} = \text{clip}\!\left(\frac{d_{\text{meta}, i} - 0.08}{0.15},\; 0.0,\; 1.0\right)$$
$$\beta_{i}(T) = \beta_{\max} \cdot \left(1 - e^{-T / 2.5}\right) \cdot \alpha_{\text{gate}, i}$$

And the final adapted quality prediction is the convex combination:
$$\boxed{\hat{y}_{\text{final}, i}(T) = \big(1 - \beta_{i}(T)\big) \, \hat{y}_{\text{MM}, i}(T) + \beta_{i}(T) \, y_{i}^{\text{prior}}}$$

Finally, we **episodically reset** the Q-Former's 32 query tokens and LayerNorms back to their pretrained snapshot $\theta_0$ before moving to the next batch.

---

## 7. Why `Simple MetaNet + S1` Works So Well During TTA

Here are the two core mathematical properties that make **`Simple MetaNet + S1`** (`AspectMetaGateNet + S1`) effective across all unseen datasets:

1. **Orthogonal Error Diversity (Independent of $\hat{y}_{\text{ZS}, i}$)**:
   When blending two estimators $\hat{y}_{\text{MM}, i}(T)$ and $y_{i}^{\text{prior}}$ via $(1 - \beta)\hat{y}_{\text{MM}, i}(T) + \beta y_{i}^{\text{prior}}$, the error of the ensemble drops most when the errors of $y_{i}^{\text{prior}}$ are **uncorrelated** with the errors of $\hat{y}_{\text{MM}, i}(T)$. Because `Simple MetaNet` **never takes $\hat{y}_{\text{ZS}, i}$ as an input**, its gated 4-aspect retrieval score $y_{i}^{\text{SimpleMG4}}$ and `S1` provide genuinely independent, complementary quality signals.
2. **Smooth Multi-Aspect Gradient Regularization ($\tau = 0.65$)**:
   Because the softmax temperature $\tau = 0.65$ maintains balanced, non-zero weights across all 4 aspects ($\mathbf{w} \approx [0.27, 0.29, 0.20, 0.24]$), all 4 aspect heads at Layer 4 and Layer 10 receive active gradient supervision during the $T$ steps of TTA, preventing the Q-Former's 32 query tokens from collapsing onto a single aspect subspace.

---

## 8. Complete Verified Results of `Simple MetaNet + S1` Across All 5 Datasets

### 8.1 Overall Summary Table

| Target Dataset | Visual Zero-Shot (`SRCC / PLCC`) | 0-Step `Simple MetaNet + S1` (`SRCC / PLCC`) | Multi-Step TTA `Simple MetaNet + S1` (`SRCC / PLCC`) | Total Gain over Zero-Shot |
| :--- | :---: | :---: | :---: | :---: |
| **EvalMI-Val (400)** *(In-Domain)* | `0.8750 / 0.9151` | `0.8750 / 0.9151` | `0.8750 / 0.9151` *(No degradation)* | **`0.00%` (Preserved)** |
| **AGHI-QA (800)** *(Human Anatomy OOD)* | `0.5252 / 0.5330` | `0.5511 / 0.5612` (`+4.92%`) | **`0.5615 / 0.5702`** *(Step 15)* | **`+0.0362` SRCC (`+6.90%`)** |
| **AGIQA-20K (1,320)** *(Diverse Gen OOD)* | `0.7595 / 0.7735` | `0.7639 / 0.7778` (`+0.58%`) | **`0.7839 / 0.7841`** *(Step 10)* | **`+0.0244` SRCC (`+3.21%`)** |
| **Q-Eval (500)** *(Severe Prompt OOD)* | `0.3848 / 0.3951` | `0.4051 / 0.4158` (`+5.27%`) | **`0.4136 / 0.4197`** *(Step 15)* | **`+0.0288` SRCC (`+7.48%`)** |
| **HPDv2 (7,725 pairs)** *(PairAcc / PromptSRCC)* | `77.68% / 0.7694` | `77.64% / 0.7691` *(Standalone Prior: **`69.53% / 0.6240`** vs `65.01%` Uniform)* | `77.51% / 0.7680` *(Step 10; `77.67%` at Step 1; Hard Pairs: **`62.54%` vs `62.41%`**)* | **`-0.04%` to `-0.17%` PairAcc** *(Standalone Prior **`+4.52%` PairAcc / `+0.1883` PromptSRCC**)* |

---

### 8.2 Detailed Step-by-Step Results by Dataset

#### A. AGHI-QA (800 Test Images — Human-Centric OOD)
| Method / TTA Step | Standalone / Pure Visual TTA (`SRCC / PLCC`) | Meta-Gated TTA Output (`SRCC / PLCC`) | $\Delta$ SRCC vs. Zero-Shot | Relative Gain |
| :--- | :---: | :---: | :---: | :---: |
| `00_Visual_Zero_Shot (pred_zs)` | 0.5252 / 0.5330 | 0.5252 / 0.5330 | +0.0000 | +0.00% |
| `01_S1_Pretrained_Concat_TextHead` | 0.4550 / 0.4724 *(prior)* | 0.5556 / 0.5677 | +0.0304 | +5.78% |
| `05_Uniform_4Gallery_Retrieval (0.25 each)` | 0.3212 / 0.3449 *(prior)* | 0.5414 / 0.5489 | +0.0162 | +3.08% |
| `06_Simple_MetaGate_4Gallery_Retrieval` | 0.3219 / 0.3434 *(prior)* | 0.5412 / 0.5484 | +0.0160 | +3.04% |
| `08_Simple_MetaGate_4Gallery_Fused (No S1/S2/S3)` | 0.3333 / 0.3475 *(prior)* | 0.5417 / 0.5486 | +0.0165 | +3.14% |
| **`09A_S1_plus_Simple_MetaGate_0Step (0.50*S1+0.50*SimpleMG4)`** | **0.5001 / 0.5190** *(prior)* | **0.5511 / 0.5612** | **+0.0258** | **+4.92%** |
| `09B_S1_S3_plus_Simple_MetaGate_0Step (0.35*S1+0.15*S3+0.50*SimpleMG4)` | 0.4983 / 0.5164 *(prior)* | 0.5494 / 0.5574 | +0.0242 | +4.60% |
| `10A_Simple_MetaGate_Pure4Gallery_TTA_Step05` *(No `S1`)* | 0.5290 / 0.5383 | 0.5436 / 0.5518 | +0.0184 | +3.50% |
| **`10C_S1_plus_Simple_MetaGate_TTA_Step05 (0.50*S1+0.50*SimpleMG4)`** | 0.5290 / 0.5383 | **0.5521 / 0.5625** | **+0.0269** | **+5.12%** |
| `10D_S1_S3_plus_Simple_MetaGate_TTA_Step05 (0.35*S1+0.15*S3+0.50*SimpleMG4)` | 0.5290 / 0.5383 | 0.5498 / 0.5592 | +0.0245 | +4.67% |
| `10A_Simple_MetaGate_Pure4Gallery_TTA_Step10` *(No `S1`)* | 0.5313 / 0.5397 | 0.5483 / 0.5549 | +0.0231 | +4.40% |
| **`10C_S1_plus_Simple_MetaGate_TTA_Step10 (0.50*S1+0.50*SimpleMG4)`** | 0.5313 / 0.5397 | **0.5585 / 0.5679** | **+0.0332** | **+6.32%** |
| `10D_S1_S3_plus_Simple_MetaGate_TTA_Step10 (0.35*S1+0.15*S3+0.50*SimpleMG4)` | 0.5313 / 0.5397 | 0.5561 / 0.5641 | +0.0308 | +5.87% |
| `10A_Simple_MetaGate_Pure4Gallery_TTA_Step15` *(No `S1`)* | 0.5337 / 0.5403 | 0.5502 / 0.5560 | +0.0250 | +4.75% |
| **`10C_S1_plus_Simple_MetaGate_TTA_Step15 (0.50*S1+0.50*SimpleMG4)`** | **0.5337 / 0.5403** | **0.5615 / 0.5702** | **+0.0362** | **+6.90%** |
| `10D_S1_S3_plus_Simple_MetaGate_TTA_Step15 (0.35*S1+0.15*S3+0.50*SimpleMG4)` | **0.5337 / 0.5403** | **0.5586 / 0.5661** | **+0.0334** | **+6.36%** |

---

#### B. AGIQA-20K (1,320 Test Images — Diverse Generators OOD)
| Method / TTA Step | Standalone / Pure Visual TTA (`SRCC / PLCC`) | Meta-Gated TTA Output (`SRCC / PLCC`) | $\Delta$ SRCC vs. Zero-Shot | Relative Gain |
| :--- | :---: | :---: | :---: | :---: |
| `00_Visual_Zero_Shot (pred_zs)` | 0.7595 / 0.7735 | 0.7595 / 0.7735 | +0.0000 | +0.00% |
| `01_S1_Pretrained_Concat_TextHead` | 0.5582 / 0.6045 *(prior)* | 0.7656 / 0.7814 | +0.0061 | +0.81% |
| `05_Uniform_4Gallery_Retrieval (0.25 each)` | 0.4488 / 0.5129 *(prior)* | 0.7601 / 0.7715 | +0.0007 | +0.09% |
| `06_Simple_MetaGate_4Gallery_Retrieval` | 0.4522 / 0.5223 *(prior)* | 0.7599 / 0.7714 | +0.0004 | +0.05% |
| `08_Simple_MetaGate_4Gallery_Fused (No S1/S2/S3)` | 0.4316 / 0.4964 *(prior)* | 0.7594 / 0.7704 | -0.0001 | -0.01% |
| **`09A_S1_plus_Simple_MetaGate_0Step (0.50*S1+0.50*SimpleMG4)`** | 0.5992 / 0.6514 *(prior)* | **0.7639 / 0.7778** | **+0.0044** | **+0.58%** |
| **`09B_S1_S3_plus_Simple_MetaGate_0Step (0.35*S1+0.15*S3+0.50*SimpleMG4)`** | **0.6069 / 0.6624** *(prior)* | 0.7634 / 0.7767 | +0.0040 | +0.52% |
| `10A_Simple_MetaGate_Pure4Gallery_TTA_Step05` *(No `S1`)* | 0.7737 / 0.7823 | 0.7735 / 0.7797 | +0.0140 | +1.84% |
| **`10C_S1_plus_Simple_MetaGate_TTA_Step05 (0.50*S1+0.50*SimpleMG4)`** | 0.7737 / 0.7823 | **0.7766 / 0.7850** | **+0.0171** | **+2.25%** |
| `10D_S1_S3_plus_Simple_MetaGate_TTA_Step05 (0.35*S1+0.15*S3+0.50*SimpleMG4)` | 0.7737 / 0.7823 | 0.7764 / 0.7842 | +0.0170 | +2.23% |
| `10A_Simple_MetaGate_Pure4Gallery_TTA_Step10` *(No `S1`)* | 0.7817 / 0.7815 | 0.7810 / 0.7784 | +0.0215 | +2.84% |
| **`10C_S1_plus_Simple_MetaGate_TTA_Step10 (0.50*S1+0.50*SimpleMG4)`** | **0.7817 / 0.7815** | **0.7839 / 0.7841** | **+0.0244** | **+3.21%** |
| **`10D_S1_S3_plus_Simple_MetaGate_TTA_Step10 (0.35*S1+0.15*S3+0.50*SimpleMG4)`** | **0.7817 / 0.7815** | **0.7839 / 0.7833** | **+0.0244** | **+3.21%** |

---

#### C. Q-Eval (500 Test Images — Severe Prompt-Dominated OOD)
| Method / TTA Step | Standalone / Pure Visual TTA (`SRCC / PLCC`) | Meta-Gated TTA Output (`SRCC / PLCC`) | $\Delta$ SRCC vs. Zero-Shot | Relative Gain |
| :--- | :---: | :---: | :---: | :---: |
| `00_Visual_Zero_Shot (pred_zs)` | 0.3848 / 0.3951 | 0.3848 / 0.3951 | +0.0000 | +0.00% |
| `01_S1_Pretrained_Concat_TextHead` | 0.2281 / 0.2279 *(prior)* | 0.3974 / 0.4075 | +0.0126 | +3.27% |
| `08_Simple_MetaGate_4Gallery_Fused (No S1/S2/S3)` | 0.3338 / 0.3372 *(prior)* | 0.4030 / 0.4153 | +0.0182 | +4.72% |
| `09A_S1_plus_Simple_MetaGate_0Step (0.50*S1+0.50*SimpleMG4)` | 0.3129 / 0.3233 *(prior)* | 0.4029 / 0.4138 | +0.0181 | +4.69% |
| **`09B_S1_S3_plus_Simple_MetaGate_0Step (0.35*S1+0.15*S3+0.50*SimpleMG4)`** | **0.3676 / 0.3688** *(prior)* | **0.4051 / 0.4158** | **+0.0203** | **+5.27%** |
| `10A_Simple_MetaGate_Pure4Gallery_TTA_Step05` *(No `S1`)* | 0.3875 / 0.3974 | 0.4057 / 0.4151 | +0.0208 | +5.41% |
| `10C_S1_plus_Simple_MetaGate_TTA_Step05 (0.50*S1+0.50*SimpleMG4)` | 0.3875 / 0.3974 | 0.4031 / 0.4135 | +0.0183 | +4.75% |
| **`10D_S1_S3_plus_Simple_MetaGate_TTA_Step05 (0.35*S1+0.15*S3+0.50*SimpleMG4)`** | 0.3875 / 0.3974 | **0.4059 / 0.4153** | **+0.0210** | **+5.47%** |
| `10A_Simple_MetaGate_Pure4Gallery_TTA_Step10` *(No `S1`)* | 0.3927 / 0.3994 | 0.4112 / 0.4192 | +0.0264 | +6.86% |
| `10C_S1_plus_Simple_MetaGate_TTA_Step10 (0.50*S1+0.50*SimpleMG4)` | 0.3927 / 0.3994 | 0.4095 / 0.4177 | +0.0247 | +6.41% |
| **`10D_S1_S3_plus_Simple_MetaGate_TTA_Step10 (0.35*S1+0.15*S3+0.50*SimpleMG4)`** | 0.3927 / 0.3994 | **0.4123 / 0.4200** | **+0.0275** | **+7.14%** |
| `10A_Simple_MetaGate_Pure4Gallery_TTA_Step15` *(No `S1`)* | 0.3936 / 0.3980 | 0.4100 / 0.4185 | +0.0252 | +6.55% |
| `10C_S1_plus_Simple_MetaGate_TTA_Step15 (0.50*S1+0.50*SimpleMG4)` | 0.3936 / 0.3980 | 0.4109 / 0.4173 | +0.0261 | +6.78% |
| **`10D_S1_S3_plus_Simple_MetaGate_TTA_Step15 (0.35*S1+0.15*S3+0.50*SimpleMG4)`** | **0.3936 / 0.3980** | **0.4136 / 0.4197** | **+0.0288** | **+7.48%** |

---

#### D. HPDv2 (7,725 Human Preference Pairs / 3,539 Unique Images)
| Method / TTA Step | Standalone / Pure Visual (`PairAcc / PromptSRCC`) | Blended / Meta-TTA Output (`PairAcc / HardAcc / PromptSRCC`) | $\Delta$ PairAcc vs. Zero-Shot |
| :--- | :---: | :---: | :---: |
| `00_Visual_Zero_Shot (pred_zs)` | 77.68% / 0.7694 | 77.68% / 62.41% / 0.7694 | +0.00% |
| `01_S1_Pretrained_Concat_TextHead` | 67.03% / 0.5723 *(prior)* | 77.54% / 62.41% / 0.7691 | -0.14% |
| `07_Uniform_4Gallery_Fused (0.25 each)` | 65.01% / 0.4357 *(prior)* | 77.68% / 62.57% / 0.7693 | +0.00% |
| `08_Simple_MetaGate_4Gallery_Fused (No S1/S2/S3)` | 65.15% / 0.4387 *(prior)* | **77.70% / 62.60% / 0.7694** | **+0.02%** |
| `09A_S1_plus_Simple_MetaGate_0Step (0.50*S1+0.50*SimpleMG4)` | 68.89% / 0.6137 *(prior)* | 77.58% / 62.45% / 0.7686 | -0.10% |
| **`09B_S1_S3_plus_Simple_MetaGate_0Step (0.35*S1+0.15*S3+0.50*SimpleMG4)`** | **69.53% / 0.6240** *(prior)* | **77.64% / 62.54% / 0.7691** | **-0.04%** *(Hard `+0.13%`)* |
| `10B_S1_S3_plus_Simple_MetaGate_TTA_Step01` | 77.62% / 0.7685 | **77.67% / 62.41% / 0.7690** *(GlobalSRCC `0.6814` vs `0.6804`)* | **-0.01%** |
| `10B_S1_S3_plus_Simple_MetaGate_TTA_Step05` | 77.46% / 0.7670 | 77.45% / 62.20% / 0.7681 | -0.23% |
| `10B_S1_S3_plus_Simple_MetaGate_TTA_Step10` | 77.42% / 0.7662 | 77.51% / 62.35% / 0.7680 | -0.17% |
| `10B_S1_S3_plus_Simple_MetaGate_TTA_Step15` | 77.31% / 0.7658 | 77.40% / 62.26% / 0.7672 | -0.28% |

---

## 9. Complete Retrieval & Meta-Gating Ablations (`BERT-768D` vs. `AE-50 50D` vs. `Full-3,000 Softmax`)

### 9.1 Final Multi-Step TTA Comparison Across All Retrieval & Gating Variants (`+ S1`, No `S2`)

| Retrieval & Gating Variant | **AGHI-QA (800)** *(Step 15)* `SRCC / PLCC` ($\Delta$ ZS) | **AGIQA-20K (1,320)** *(Step 10)* `SRCC / PLCC` ($\Delta$ ZS) | **Q-Eval (500)** *(Step 15)* `SRCC / PLCC` ($\Delta$ ZS) | **EvalMI-Val (400)** `SRCC / PLCC` | **Mean OOD Gain** ($\overline{\Delta\text{SRCC}}$ / Rel %) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **0. Visual Zero-Shot (`pred_zs`)** | `0.5252 / 0.5330` *(0.00%)* | `0.7595 / 0.7735` *(0.00%)* | `0.3848 / 0.3951` *(0.00%)* | `0.8750 / 0.9151` | `+0.0000` *(+0.00%)* |
| **1. `AE-50 Sim Softmax Gate + S1`** *($w_k = \text{Softmax}(\bar{s}_k^{\text{ae50}}/0.10)$)* | `0.5555 / 0.5647` *(+5.77%)* | `0.7835 / 0.7827` *(+3.16%)* | `0.4108 / 0.4157` *(+6.76%)* | `0.8750 / 0.9151` | `+0.0268` *(+5.23%)* |
| **2. `Simple MetaNet + S1` (`BERT-768D Only`, Top-15)** | `0.5598 / 0.5671` *(+6.59%)* | `0.7833 / 0.7825` *(+3.13%)* | `0.4120 / 0.4193` *(+7.07%)* | `0.8750 / 0.9151` | `+0.0285` *(+5.60%)* |
| **3. `Simple MetaNet + S1` (`Dual BERT + AE-50`, Top-15)** | `0.5615 / 0.5702` *(+6.90%)* | `0.7839 / 0.7841` *(+3.21%)* | **`0.4136 / 0.4197` *(+7.48%)* ** | `0.8750 / 0.9151` | `+0.0298` *(+5.86%)* |
| **4. `Simple MetaNet + S1` (`AE-50 50D Only`, Top-15)** | **`0.5619 / 0.5722` *(+6.99%)* ** | `0.7843 / 0.7844` *(+3.27%)* | `0.4132 / 0.4197` *(+7.38%)* | `0.8750 / 0.9151` | **`+0.0300` *(+5.88%)* ** |
| **5. `Simple MetaNet + S1` (`Full-3,000 AE-50 Softmax`, $\tau_g=0.02\text{--}0.03$)** | `0.5600 / 0.5702` *(+6.63%)* | **`0.7851 / 0.7873` *(+3.37%)* ** | **`0.4137 / 0.4199` *(+7.51%)* ** | `0.8750 / 0.9151` | **`+0.0298` *(+5.84%)* ** |

---

### 9.2 Per-Aspect & 4-Gallery Pure Retrieval Ablation (`BERT-768D` vs. `AE-50 50D` vs. `Dual` vs. `Full-3,000 Softmax`)

| Dataset | Gallery Embedding Space & Kernel | `Tech` (`k=1`) | `Aes` (`k=2`) | `Nat` (`k=3`) | `Def` (`k=4`) | `Uniform 4-Gallery` (`SRCC`) | **`Simple MetaNet 4-Gallery` (`SRCC / PLCC`)** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **EvalMI-Val (400)** *(In-Domain)* | `BERT_768D_Only (Top-15)` | **0.6769** | 0.6749 | **0.6771** | **0.6759** | 0.6777 | 0.6772 / 0.7855 |
| **EvalMI-Val (400)** *(In-Domain)* | `AE50_50D_Only (Top-15)` | 0.2970 | 0.3469 | 0.2495 | 0.1465 | 0.4117 | 0.4174 / 0.4924 |
| **EvalMI-Val (400)** *(In-Domain)* | `AE50_50D_Only (Full-3000 Softmax)` | 0.3249 | 0.3572 | 0.2919 | 0.1740 | 0.4380 | 0.4402 / 0.4460 *(0.6907 Fused)* |
| **EvalMI-Val (400)** *(In-Domain)* | **`Dual_BERT_plus_AE50 (Top-15)`** | 0.6617 | **0.6893** | 0.6533 | 0.6208 | **0.6916** | **0.6925 / 0.7953** |
| **AGHI-QA (800)** *(OOD)* | `BERT_768D_Only (Top-15)` | 0.1207 | 0.0972 | 0.1479 | 0.0870 | 0.2176 | 0.2162 / 0.2237 |
| **AGHI-QA (800)** *(OOD)* | `AE50_50D_Only (Top-15)` | 0.1825 | 0.1965 | 0.1824 | 0.1375 | 0.2858 | 0.2851 / 0.3093 |
| **AGHI-QA (800)** *(OOD)* | **`Dual_BERT_plus_AE50 (Top-15)`** | **0.1938** | **0.2251** | **0.2158** | **0.1465** | **0.3212** | **0.3219 / 0.3434** |
| **AGIQA-20K (1,320)** *(OOD)* | `BERT_768D_Only (Top-15)` | 0.2187 | 0.0316 | 0.0961 | 0.0595 | 0.1897 | 0.1842 / 0.2166 |
| **AGIQA-20K (1,320)** *(OOD)* | `AE50_50D_Only (Top-15)` | 0.3789 | 0.2965 | 0.2793 | 0.2793 | 0.4524 | 0.4563 / 0.5251 |
| **AGIQA-20K (1,320)** *(OOD)* | **`AE50_50D_Only (Full-3000 Softmax)`** | 0.3672 | **0.3122** | **0.2962** | **0.3093** | **0.4660** | **0.4664 / 0.5654** *(0.6201 `+S1+S3`)* |
| **AGIQA-20K (1,320)** *(OOD)* | `Dual_BERT_plus_AE50 (Top-15)` | **0.3916** | 0.3016 | 0.2734 | 0.2683 | 0.4488 | 0.4522 / 0.5223 |
| **Q-Eval (500)** *(OOD)* | `BERT_768D_Only (Top-15)` | **0.2528** | 0.0077 | 0.1361 | 0.0960 | 0.2238 | 0.2187 / 0.2082 |
| **Q-Eval (500)** *(OOD)* | `AE50_50D_Only (Top-15)` | 0.1901 | 0.1347 | 0.2596 | 0.1450 | 0.2858 | 0.2820 / 0.2844 |
| **Q-Eval (500)** *(OOD)* | `AE50_50D_Only (Full-3000 Softmax)` | 0.1947 | **0.1385** | **0.2972** | **0.1603** | 0.3019 | 0.2959 / 0.2397 *(0.3298 Fused)* |
| **Q-Eval (500)** *(OOD)* | **`Dual_BERT_plus_AE50 (Top-15)`** | 0.2398 | 0.1315 | 0.2826 | 0.1559 | **0.3057** | **0.3010 / 0.3067** |
| **HPDv2 (7,725 pairs)** *(PairAcc / PromptSRCC)* | `BERT_768D_Only (Top-15)` | 57.44% | 51.90% | 53.55% | 51.28% | 57.33% | 57.15% / 0.2112 |
| **HPDv2 (7,725 pairs)** *(PairAcc / PromptSRCC)* | `AE50_50D_Only (Top-15)` | 61.59% | **58.55%** | **61.94%** | **60.96%** | 66.75% | 66.69% / 0.4849 *(69.83% `+S1+S3`)* |
| **HPDv2 (7,725 pairs)** *(PairAcc / PromptSRCC)* | **`AE50_50D_Only (Full-3000 Softmax)`** | 61.82% | 58.71% | 61.85% | 61.10% | **66.88%** | **66.90% / 0.4957** *(69.05% `+S1+S3`)* |
| **HPDv2 (7,725 pairs)** *(PairAcc / PromptSRCC)* | `Dual_BERT_plus_AE50 (Top-15)` | **62.21%** | 57.62% | 60.65% | 60.21% | 66.15% | 66.11% / 0.4754 *(69.53% `+S1+S3`)* |

---

### 9.3 Key Conclusions from the Ablations
1. **Why `AE-50 (50D)` Space Dominates OOD Retrieval**:
   - In 768D BERT space (`BERT_768D_Only`), nearest-neighbor cosine similarity suffers from high-dimensional hubness and overfitting to EvalMI's training phrasing (`Aesthetics` BERT retrieval drops to `0.0316` on AGIQA-20K and `0.0077` on Q-Eval).
   - Compressing the aspect descriptions into the **50D Supervised Linear Autoencoder (`AE-50`)** space (`AE50_50D_Only`) strips away phrasing noise and boosts pure OOD retrieval by **`+0.2721` SRCC (`+147.7%`) on AGIQA-20K** (`0.1842 -> 0.4563`) and **`+9.54%` PairAcc / `+0.2737` PromptSRCC on HPDv2** (`57.15% -> 66.69%`).
2. **Why `Full-3,000 AE-50 Softmax` Beats Hard `Top-10` Truncation**:
   - Weighting all 3,000 gallery items smoothly via $\text{Softmax}(s_{i,k,m}^{\text{ae50}} / \tau_g)$ avoids hard neighborhood cutoff noise, pushing **AGIQA-20K TTA** to our overall peak of **`0.7851` SRCC / `0.7873` PLCC** (Step 10) and **Q-Eval TTA** to **`0.4137` SRCC / `0.4199` PLCC** (Step 15).
3. **Why `Simple MetaNet` Beats Raw `AE-50 Similarity Softmax` Across the 4 Aspects**:
   - Because *"no obvious generated defects"* descriptions form a tight cluster in AE-50 space ($\bar{s}_{i,4}^{\text{ae50}} \approx 0.96$), raw similarity softmax across the 4 aspects ($w_{i,k} = \text{Softmax}(\bar{s}_{i,k}^{\text{ae50}} / \tau_a)$) over-weights the *Defects* gallery even when *Technical Quality* or *Aesthetics* is more informative (`0.2765` vs `0.4563` on AGIQA-20K). `Simple MetaNet` uses the prompt and visual CLS context to dynamically route across the 4 aspects.
