# PART I: FOUNDATIONS, FORENSIC AUDITS & THE `batch_size = 16` OPTIMIZATION ENGINE (MODULES 1–3)
**Co-Authored by the 3-Agent Strong Gate Council**:
- **Agent 1**: *Code, Oracle-Leakage & Batch-16 Optimization Auditor*
- **Agent 2**: *Domain-Agnostic Dual-Trust Gate & Multi-Signal Theorist*
- **Agent 3**: *Scale-Alignment, Statistical Skeptic & Generalization Verifier*

---

## MODULE 1: Starting from Absolute Zero — What is Q-Former IQA, What is Test-Time Adaptation (TTA), and Why Do We Need a Gate?

### 1.1 The Core Problem: Scoring AI-Generated Images Without Ground-Truth Labels
Suppose a user types a text prompt $p$ — for example, *"a cinematic close-up portrait of an astronaut holding a glass lantern, 8k photorealistic"* — into a text-to-image generator (such as Stable Diffusion XL, Midjourney, Flux, or Playground v2), and the generator produces an image $x$.

**No-Reference Image Quality Assessment (NR-IQA) for AI-Generated Images (AIGI)** asks a deceptively simple question:
> Given **only** the generated image $x$ and the text prompt $p$ (with no reference "ground-truth" photograph), can a neural network predict the **Mean Opinion Score (MOS)** $y \in [0, 1]$ that human raters would assign to $(x, p)$?

Unlike traditional camera photographs (which mainly suffer from sensor noise, motion blur, or JPEG compression), AI-generated images fail along **four distinct perceptual dimensions**:
1. **Technical Quality (`Aspect 0`)**: Pixel-level sharpness, high-frequency rendering noise, aliasing, over-smoothing, or checkerboard artifacts.
2. **Aesthetics (`Aspect 1`)**: Lighting balance, color harmony, depth of field, and artistic composition.
3. **Naturalness (`Aspect 2`)**: Physical plausibility, anatomical realism, gravity, and shadow consistency.
4. **Generated Defects (`Aspect 3`)**: AI-specific hallucinations — six fingers on a hand, melted background faces, fused limbs, or broken text/prompt alignment.

---

### 1.2 Anatomy of Our Model: The BLIP-2 Q-Former Student & Its Auxiliary Teachers
If you have never seen our codebase before, here is the entire architecture from first principles:

```text
                        ┌──────────────────────────────────────────────┐
Input Image x ────────► │ Frozen EVA-CLIP ViT-g/14 Visual Backbone     │
                        │ (Outputs 257 patch tokens × 1408 dims)       │
                        └──────────────────────┬───────────────────────┘
                                               │ Cross-Attention (Layers 0..11)
                        ┌──────────────────────▼───────────────────────┐
Text Prompt p ────────► │ 12-Layer BLIP-2 Q-Former + 32 Visual Queries │
                        │ Q_0 ∈ R^{32 × 768} (Learnable Query Tokens)  │
                        ├──────────────────────┬───────────────────────┤
                        │ Hook @ Layer 4 (L4)  │ Hook @ Layer 10 (L10) │
                        │ Low/Mid-Level Tokens │ High-Level Semantic   │
                        │ h^(4) ∈ R^{32 × 768} │ h^(10) ∈ R^{32 × 768} │
                        └──────────┬───────────┴───────────┬───────────┘
                                   │                       │
                    ┌──────────────▼───────────┐   ┌───────▼──────────────────┐
                    │ 4-Aspect AE-50 Heads     │   │ Mean-Pool h^(12) ∈ R^768 │
                    │ z_pred^(L4), z_pred^(L10)│   │           │              │
                    │ ∈ R^{4 × 50}             │   │   regressor_mm (MLP)     │
                    └──────────────┬───────────┘   │           ▼              │
                                   │               │ Student Score y_mm ∈ [0,1]│
                                   ▼               └──────────────────────────┘
                    Compare vs Target 50D VLM
                    Aspect Embeddings z_tgt ∈ R^{4 × 50}
```

Let's unpack every building block in plain English:

1. **The Frozen Visual Eye (`EVA-CLIP ViT-g/14`)**:
   We pass the image $x$ through a frozen Vision Transformer (`EVA-CLIP ViT-g/14`), which turns the image into $257$ patch vectors of dimension $1408$. We **never** update this giant backbone at test time because it has ~1 billion parameters and would immediately overfit or run out of GPU memory.
2. **The 32 Learnable Visual Query Tokens ($\mathbf{Q} \in \mathbb{R}^{32 \times 768}$)**:
   Inside the 12-layer BLIP-2 **Q-Former**, we maintain **32 learnable query vectors** $\mathbf{Q} = [\mathbf{q}_1, \dots, \mathbf{q}_{32}]^\top \in \mathbb{R}^{32 \times 768}$. Think of these 32 tokens as **32 specialized visual inspectors** (or "soft attention spotlights"). As they pass through Layers $0 \dots 11$ of the Q-Former, they interact with each other and the text prompt $p$ via Self-Attention, and they probe the frozen ViT image patches via Cross-Attention.
3. **The Multimodal Student Head ($y_{\text{mm}}$)**:
   After Layer 12, the 32 query tokens are mean-pooled into a single $768$-dimensional vector and passed into `regressor_mm` (`768 -> 256 -> 128 -> 1`) to output the **Multimodal Student Prediction** $y_{\text{mm}}(x) \in [0, 1]$. Before any test-time adaptation ($t=0$), we call this the **Zero-Shot Prediction** $y_{\text{ZS}}(x) \equiv y_{\text{mm}}^{(0)}(x)$.
4. **Why 50D Autoencoder (`AE-50`) Heads at Layer 4 and Layer 10?**:
   If we only trained the Q-Former to output a single number $y_{\text{mm}}$, its 32 query tokens would collapse into a blurry average and we would have **no self-supervised loss signal at test time** when ground-truth MOS labels are missing!
   Instead, for every image, a Vision-Language Model (VLM) generates short text descriptions of the 4 quality aspects (`Technical Quality`, `Aesthetics`, `Naturalness`, `Generated Defects`). We encode those 4 descriptions with EVA-CLIP Text (`1024D`) and compress each aspect into a dense, well-conditioned **50-dimensional vector** $\mathbf{z}_{\text{tgt},k} \in \mathbb{R}^{50}$ ($k \in \{0,1,2,3\}$) using a **Supervised Linear Autoencoder (`AE-50`)**.
   During pretraining on our source dataset (**EvalMI-50K**), we attach `SharedAttentionDescriptionHeads` at **Q-Former Layer 4 ($L_4$)** and **Layer 10 ($L_{10}$)** so the Q-Former must predict those four 50D aspect vectors $\hat{\mathbf{z}}_k^{(L_4)}(x), \hat{\mathbf{z}}_k^{(L_{10})}(x) \in \mathbb{R}^{50}$ directly from the visual query tokens!
5. **The Auxiliary Teacher Experts Available at Test Time**:
   Alongside the visual student $y_{\text{mm}}(x)$, we also have:
   - **Unimodal VLM Text Regressors ($S_1, S_2, S_3, y_{\text{txt},w}$)**: Lightweight text heads that read the VLM text descriptions directly and predict a quality score.
   - **The 3,000-Prototype EvalMI Source Gallery ($y_{\text{mg4,pure}}, s_{\text{AE}}$)**: A bank of $3,000$ clean training prototypes from `EvalMI-50K` stored in the 50D `AE-50` space. For any test image $x$, we measure its meta-weighted cosine similarity $s_{\text{AE}}(x) \in [0, 1]$ to the nearest source prototypes and compute a prototype-fused score $y_{\text{mg4,pure}}(x)$.
   - **The 128D Hadamard Prompt-Visual Cosine Head ($y_{\cos}$)**: A lightweight cross-modal head (`meta_net`) that projects the prompt embedding and visual Q-Former features into $128\text{D}$ and computes their normalized cosine alignment $y_{\cos}^{(t)}(x) \in [0, 1]$.

---

### 1.3 Why Zero-Shot Fails on Unseen Datasets — and What Test-Time Adaptation (TTA) Does
When our Q-Former is evaluated **in-distribution** on `EvalMI-Val` (images from the same generator distribution it was trained on), its Zero-Shot student $y_{\text{ZS}}$ is already remarkably accurate:
- **`EvalMI-Val` (Held-Out `Split B-600`) Zero-Shot**: $\text{SRCC} = \mathbf{0.8692}$, $\text{PLCC} = \mathbf{0.9112}$.

However, when we deploy this exact same frozen checkpoint onto **unseen target datasets (Out-Of-Distribution / OOD)** with new generators, new human-body defects, or new prompt styles, severe **cross-modal drift** occurs:
- **`AGIQA-20K` (`Split B-600`) Zero-Shot**: drops to $\mathbf{0.7800}$ SRCC.
- **`AGHI-QA` (human-centric AIGI OOD, `Split B-600`) Zero-Shot**: drops to $\mathbf{0.5049}$ SRCC.
- **`Q-Eval` (`Split B-600`) Zero-Shot**: drops to $\mathbf{0.3628}$ SRCC.

**How Episodic Test-Time Adaptation (TTA) Works**:
At test time, we do **not** have ground-truth human MOS scores $y_{\text{GT}}$. However, for each incoming test batch of size $B = 16$, we can measure the **4-Aspect Cosine Discordance** between what the Q-Former's visual tokens predict at Layers 4 & 10 ($\hat{\mathbf{z}}_k^{(L)}$) and the VLM description target embeddings ($\mathbf{z}_{\text{tgt},k}$):
$$d_{L,k}(x_i) = 1 - \cos\!\Bigl(\hat{\mathbf{z}}_k^{(L)}(x_i),\; \mathbf{z}_{\text{tgt},k}(x_i)\Bigr), \qquad L \in \{4, 10\},\; k \in \{0, 1, 2, 3\}.$$
Combined with the Image-Text Contrastive loss $\mathcal{L}_{\text{ITC}}$ and in-loop teacher anchor, we freeze `EVA-CLIP` and `regressor_mm` and update **only the 32 visual query tokens $\mathbf{Q}$ (and LayerNorms)** for $T$ gradient steps (`AdamW, lr = 1e-3`) to minimize $\mathcal{L}_{\text{TTA}} = \mathcal{L}_{\text{Desc}} + 0.15\,\mathcal{L}_{\text{ITC}} + \mathcal{L}_{\text{inloop}}$, predict the adapted score $y_{\text{mm}}^{(T)}(x_i)$, and then **episodically reset** $\mathbf{Q} \leftarrow \mathbf{Q}_0$ before the next batch arrives!

---

### 1.4 The Paradox of Blind TTA: Why Adapting Every Image Destroys Source & Pairwise Performance
At first glance, you might ask: *"Why not just run $T=25$ steps of TTA (plus teacher blending) blindly on 100% of test images?"*

Look at what happens in our audited `batch_size = 16` benchmark (`final_split_b600_table.csv` and `final_hpdv2_table.csv`) when we run **Honest Blind `BS=16` TTA** (`01_B1a`, `02_B1a`, `03_B1b`) without a gate:

| Benchmark (`Split B-600` / `HPDv2`) | `00_B0_ZeroShot` (No TTA) | `02_B1a_HonestBlind_Pure_T25` | `03_B1b_HonestBlind_Blend_T25` | What Went Wrong Under Blind TTA? |
| :--- | :---: | :---: | :---: | :--- |
| **`EvalMI-Val` (In-Dist, `N=600`)** | **0.8692** / 0.9112 | 0.8584 / 0.9090 (`-0.0108`) | 0.8600 / 0.9107 (`-0.0092`) | **Source Forgetting**: VLM descriptions have ~0.74 SRCC vs visual student's 0.87; forcing 25 steps of gradient updates onto already-calibrated source queries injects VLM teacher noise! |
| **`AGHI-QA` (OOD, `N=600`)** | 0.5049 / 0.5157 | 0.5236 / 0.5289 (`+0.0187`) | 0.5438 / 0.5545 (`+0.0389`) | Strong OOD gain when adapted, **but** uncalibrated teacher scales limit gain. |
| **`AGIQA-20K` (OOD, `N=600`)** | 0.7800 / 0.7801 | 0.7946 / 0.7886 (`+0.0146`) | 0.7994 / 0.8006 (`+0.0194`) | Strong OOD gain. |
| **`Q-Eval` (OOD, `N=600`)** | 0.3628 / 0.3569 | 0.3752 / 0.3555 (`+0.0124`) | 0.3922 / 0.3694 (`+0.0294`) | Pure visual TTA at `T=15` (`0.3676`) and `Split A` (`0.3580 -> 0.3379`, `-0.0201`) suffers late-step gradient drift! |
| **`HPDv2` Pairwise (`7,725` pairs)** | **77.68%** (`0` flips) | 77.36% (`-25` net pairs) | 77.14% (**`-42` net pairs**, `p=0.034`) | **Pairwise Destruction**: Breaks `209` Zero-Shot-correct pairs (`167F / 209B`) while wasting `100%` of GPU backward FLOPs! |

---

### 1.5 Side-by-Side 3-Agent Classroom Discussion: Module 1

> **Agent 1 (Code & Batch-16 Optimizer)**:
> "Let's pause and make sure the physical intuition is 100% clear. Why does Blind TTA hurt `EvalMI-Val` by `-0.0108` SRCC (`0.8692 -> 0.8584`) and break `209` human preference pairs on `HPDv2`? Look at the standalone accuracy of the VLM descriptions on `EvalMI-Val`: in our Split-A audit, the unimodal text regressor `S1` has `0.7331` SRCC and the 4-aspect prototype head `y_mg4_pure` has `0.7612` SRCC, whereas our Zero-Shot visual Q-Former `pred_zs` ALREADY has **`0.8979` SRCC** on Split A (`0.8692` on Split B-600)! When an image comes from a distribution the Q-Former already masters, chasing the noisy VLM text embedding for 25 AdamW steps pulls the 32 query tokens *downward* toward a weaker 0.75-SRCC teacher!"
>
> **Agent 2 (Dual-Trust Gate & Multi-Signal Theorist)**:
> "Wait — then why does TTA help at all on `AGHI-QA` (`0.5049 -> 0.5609`) or `Q-Eval` (`0.3628 -> 0.4062`)? Because on unseen OOD generators, the roles reverse! The visual Q-Former's zero-shot mapping drifts (`0.5049` on `AGHI-QA`), while the 4-aspect VLM descriptions and multi-expert teachers retain semantic grounding (`0.5575` standalone teacher SRCC on Split-A `AGHI-QA`). That means a gate CANNOT just ask *'Is the student uncertain?'* (Single-Trust). It must ask a **Dual-Trust** question:
> 1. **Student Epistemic Discordance**: Has the visual Q-Former drifted off its source manifold?
> 2. **Teacher Reliability**: Do our auxiliary teachers actually agree with each other and have prototype support in the 3,000-sample `AE-50` gallery?"
>
> **Agent 3 (Scale-Alignment & Statistical Skeptic)**:
> "Hold on, both of you! Even if you know *which* samples to adapt, look at `HPDv2` in the table above: `03_B1b_HonestBlind_BS16_Blend_T25` actually *improved* global SRCC on `HPDv2` (`0.6804 -> 0.6879`), yet **crashed pairwise preference accuracy from `77.68%` to `77.14%` (`-42` net pairs, McNemar `p = 0.034`)**! Why would global SRCC go up while within-prompt pairwise accuracy goes down? Because every pair in `HPDv2` compares two images generated from the **exact same prompt** $(x_1, p)$ vs $(x_2, p)$, where Zero-Shot visual features already separate subtle rendering quality, whereas text-heavy teachers assign nearly identical prompt-driven scores or inject unaligned scale/mean offsets! If we don't align teacher scales and respect within-prompt structure at `batch_size = 16`, any gate will fail our statistical stress test."

---

## MODULE 2: The Crime Scene — Auditing Our Previous Gating Attempts (`ds_name` Oracle Traps & Fake `B=64` Skipping)

Before building our Council gate, Agent 1 conducted a line-by-line forensic code audit of the four legacy scripts in `/home/ovais/QFormer_IQA_TTA/scratch/`. What we found is a textbook lesson in **subtle machine learning evaluation bugs**.

### 2.1 Crime #1: Dataset-Name (`ds_name`) Oracle Cheating
In a real-world deployment, an NR-IQA system receives a stream of images and prompts $\{(x_i, p_i)\}_{i=1}^B$. Nobody hands the model a string variable telling it *"Hey, this image came from `EvalMI-Val`, so turn off the teacher prior!"* or *"Hey, this image came from `Q-Eval`, so switch to `S1 + S3`!"*

Yet in our forensic audit of the prior scripts, we uncovered **explicit `ds_name` conditional branching**:
1. **`production_gated_marq_tta.py` (`Lines 199–205` and `Lines 222–230`)**:
   ```python
   # FLAWED LEGACY CODE (Oracle Dataset-Name Branching!)
   use_s1_s3 = ("Q-Eval" in ds_name) or ("HPD" in ds_name)
   ...
   if "EvalMI" in ds_name:
       cfg = dict(lr=5e-4, lambda_itc=0.50, inloop_w=0.05, post_w=0.00, cos_w=0.00)  # Hardcoded beta = 0!
   elif "AGHI" in ds_name:
       cfg = dict(lr=1e-3, lambda_itc=0.10, inloop_w=0.35, post_w=0.35, cos_w=0.10)
   elif "Q-Eval" in ds_name:
       cfg = dict(lr=1e-3, lambda_itc=0.15, inloop_w=0.30, post_w=0.40, cos_w=0.08)
   ```
2. **`evaluate_master_gated_benchmarks.py` (`Lines 123–145`)**:
   Hardcoded `beta = 0.00` whenever `"EvalMI" in ds_name`, while setting `beta = 0.25–0.32` on OOD datasets!
3. **`ablation_tau_star_split_eval.py` (`Lines 165–176`)**:
   Tuned a 1D threshold $\tau^* = 0.1025$ on $d_{10,\text{mean}}(x)$ while **still keeping the `ds_name`-specific `beta=0` oracle on `EvalMI-Val` and `use_s1_s3` oracle on `Q-Eval`**! Worse still, on the held-out 200-sample Split B, that hard step-function cutoff $\mathbb{I}[d_{10}(x) > 0.1025]$ created a **discontinuous ranking cliff** right through the middle of OOD datasets, dropping `AGHI-QA` (`0.5622 -> 0.5588`) and `Q-Eval` (`0.3694 -> 0.3688`) *below* Blind TTA!

> **Council Rule #1 (Strict Zero-Oracle Mandate)**:
> Every function in our new framework is verified by an automated Python Abstract Syntax Tree (`AST`) inspector (`verify_ast_zero_ds_name_leakage()` in `final_council_signed_bs16_gate.py:L475–L530`) to contain **zero `ds_name` arguments, attributes, or dataset-identifying strings**. Every image from every dataset must pass through the exact same equation and locked scalar constants.

---

### 2.2 Crime #2: The `batch_size = 64` Whole-Batch Skipping Illusion
In `production_gated_marq_tta.py` (`Line 257`), the legacy gate attempted to save GPU compute at `BATCH_SIZE = 64` using the following check:
```python
# FLAWED LEGACY CODE (Whole-Batch Check Without Tensor Slicing!)
if not np.any(batch_adapt_mask):
    # Skip backward() only if ALL 64 samples in the batch are below threshold!
```
Let's do the elementary probability math to see why `if not np.any(batch_adapt_mask)` at $B = 64$ is a **complete mathematical illusion**!

Suppose a dataset has an individual per-sample skip probability of $p_{\text{skip}} \in (0, 1)$ (i.e., fraction $p_{\text{skip}}$ of images are source-familiar and do not need TTA, while $1 - p_{\text{skip}}$ need adaptation). If samples arrive in batches of size $B$, what is the probability that **all $B$ samples in a batch simultaneously fall in the skip zone** so the whole batch is bypassed?
$$\mathbb{P}(\text{Whole Batch of Size } B \text{ Skipped}) = \bigl(p_{\text{skip}}\bigr)^B.$$
- If $p_{\text{skip}} = 0.7886$ (the exact skip rate on `HPDv2`, where nearly $80\%$ of images are source-familiar!), then:
  - At $B = 1$: $(0.7886)^1 = \mathbf{78.86\%}$ of batches skipped.
  - At $B = 16$: $(0.7886)^{16} \approx \mathbf{2.2\%}$ (or $36.5\%$ when prompt-clustered).
  - At $B = 64$: $(0.7886)^{64} = \mathbf{0.000025\%}$ (`~0%` of batches skipped!). Even with prompt clustering in `HPDv2`, `54 out of 56` batches of size 64 contain at least **one** OOD sample, so `if not np.any(batch_adapt_mask)` runs the full 64-image tensor through 25 steps of Q-Former backpropagation on **96.4% of the dataset**!

---

### 2.3 Lab Micro-Experiment 4: Whole-Batch Skipping vs. Physical Active-Sample Slicing Across Batch Sizes (`B = 1, 4, 8, 16, 32, 64`)
To prove this empirically, we ran **Lab Micro-Experiment 4** (`coursework_lab_pack.txt:L29–L31`) across `EvalMI-Val` ($N = 800$, true per-sample skip rate $= 98.75\%$) and `HPDv2` ($N = 3,539$, true per-sample skip rate $= 78.86\%$):

| Batch Size $B$ | `EvalMI-Val` ($N=800$) Whole-Batch Skip (`not np.any`) | `EvalMI-Val` **Physical Active-Sample Slicing** | `HPDv2` ($N=3,539$) Whole-Batch Skip (`not np.any`) | `HPDv2` **Physical Active-Sample Slicing** |
| :---: | :---: | :---: | :---: | :---: |
| **$B = 1$** | `790 / 800` (**98.8%**) | **98.75%** (`790 / 800` samples) | `2,791 / 3,539` (**78.9%**) | **78.86%** (`2,791 / 3,539` samples) |
| **$B = 4$** | `190 / 200` (**95.0%**) | **98.75%** (`790 / 800` samples) | `596 / 885` (**67.3%**) | **78.86%** (`2,791 / 3,539` samples) |
| **$B = 8$** | `90 / 100` (**90.0%**) | **98.75%** (`790 / 800` samples) | `241 / 443` (**54.4%**) | **78.86%** (`2,791 / 3,539` samples) |
| **$B = 16$ (Ours)** | `41 / 50` (**82.0%**) | **98.75%** (`790 / 800` samples) | `81 / 222` (**36.5%**) | **78.86%** (`2,791 / 3,539` samples) |
| **$B = 32$** | `17 / 25` (**68.0%**) | **98.75%** (`790 / 800` samples) | `16 / 111` (**14.4%**) | **78.86%** (`2,791 / 3,539` samples) |
| **$B = 64$ (Legacy)** | `7 / 13` (**53.8%**) | **98.75%** (`790 / 800` samples) | `2 / 56` (**3.6%!**) | **78.86%** (`2,791 / 3,539` samples) |

**How Our Physical Active-Sample Slicing at `batch_size = 16` Solves This (`run_bs16_strong_gate_benchmark.py:L368–L404`)**:
Instead of asking whether the *entire* batch of 16 images is source-familiar, at Step 0 we compute the gate activation $u_S(x_i)$ for each of the $16$ images in the batch and identify the **active index subset**:
$$\mathcal{A}_b = \bigl\{\, i \in \{1, \dots, 16\} \;:\; u_S(x_i) > 0 \,\bigr\}, \qquad k = |\mathcal{A}_b| \in \{0, 1, \dots, 16\}.$$
- **Case 1 ($k = 0$, e.g., $82.0\%$ of `EvalMI-Val` batches and $36.5\%$ of `HPDv2` batches)**: We skip the entire TTA loop immediately (`0` backward passes).
- **Case 2 ($1 \le k < 16$, partial active batch)**: Before entering the $T$-step AdamW loop, we **physically slice the GPU tensors** down to only the $k$ active samples:
  ```python
  img_act = img_emb[act_idx]        # Shape: [k, 257, 1408] instead of [16, 257, 1408]!
  prompts_act = [prompts[i] for i in act_idx]
  z_tgt_act = z_tgt[act_idx]        # Shape: [k, 4, 50]
  ```
  The $16 - k$ skipped samples are **completely detached from the autograd graph** (`0` backward FLOPs, and their output is guaranteed to be bit-for-bit identical to $y_{\text{ZS}}(x_i)$!). On `HPDv2` at $T=15$, physical active-sample slicing + 15-step budget saves **`87.62%` of total backward FLOPs** compared to 25-step blind TTA!

---

### 2.4 Side-by-Side 3-Agent Classroom Discussion: Module 2

> **Agent 1 (Code & Batch-16 Optimizer)**:
> "Look at the `HPDv2` row in Micro-Experiment 4 as batch size grows from $B=1$ to $B=64$: `78.9% -> 67.3% -> 54.4% -> 36.5% -> 14.4% -> 3.6%`! In the old `B=64` script without tensor slicing, `54 out of 56` batches ran full 64-sample backpropagation even though `78.86%` of the individual images were inside the skip zone! By switching to `batch_size = 16` with **physical active-sample tensor slicing** (`img_emb[act_idx]`), our hardware FLOP savings become **100% invariant to batch size** — we always skip the exact `98.75%` of `EvalMI-Val` images and `79.37%` of `HPDv2` images!"
>
> **Agent 3 (Scale-Alignment & Statistical Skeptic)**:
> "And notice why `batch_size = 16` is the sweet spot for online statistics too! If $B = 1$, you cannot estimate within-batch prompt repetition or batch-level variance. If $B = 64$, a single batch spans too many unrelated prompts on `HPDv2` and wastes memory. At $B = 16$, each chunk is small enough to track local prompt clusters (`~2` prompts $\times$ `8` candidate images on `HPDv2`), yet large enough that Central Limit Theorem (`CLT`) jump guards ($3/\sqrt{16} = 0.75\sigma$) and cumulative online moments converge within the first 1–2 batches!"
>
> **Agent 2 (Dual-Trust Gate & Multi-Signal Theorist)**:
> "Wait — let's also point out a subtle consequence of physical active slicing for `Engine 2` and `Engine 3`. When 14 out of 16 samples in an `EvalMI-Val` batch are sliced out before `loss.backward()`, the remaining $k=2$ borderline samples no longer have their gradients drowned out by 14 confident source samples! That brings us directly to Module 3: how should the 32 query tokens $\mathbf{Q}$ actually be updated across those $k$ active samples?"

---

## MODULE 3: Inside the `batch_size = 16` Optimization Loop — `E1/E2/E3/E4`, `DiffTraj` Polyak-Ruppert Averaging, and Step-0 Bias-Cancelled Live Cosine ($\Delta y_{\cos}$)

### 3.1 The Four `batch_size = 16` Optimization Engines (`E1`, `E2`, `E3`, `E4`)
When $k$ active images $\{x_i\}_{i \in \mathcal{A}_b}$ ($1 \le k \le 16$) enter the Q-Former adaptation loop, how should we parameterize the learnable update $\Delta\mathbf{Q}$ to the 32 visual query tokens $\mathbf{Q}_0 \in \mathbb{R}^{32 \times 768}$?

In `run_bs16_strong_gate_benchmark.py`, we built and benchmarked **four distinct physical GPU engines** at `batch_size = 16`:

1. **`Engine 1` (`e1_blind_shared` — Honest Blind Shared-Query `BS=16`)**:
   - **How it works**: Ignores the gate ($k = 16$ always) and optimizes a **single shared query tensor** $\mathbf{Q} = \mathbf{Q}_0 + \Delta\mathbf{Q}_{\text{batch16}} \in \mathbb{R}^{1 \times 32 \times 768}$ broadcast across all 16 images in the batch.
   - **Weakness**: Suffers source forgetting on `EvalMI-Val` (`0.8692 -> 0.8584` on `Split B-600`) because confident source images are forced to adapt.

2. **`Engine 2` (`e2_active_shared` — Active-Sliced Shared-Query `BS=16`)**:
   - **How it works**: Physically slices out dead-zone samples ($u_S(x_i) = 0$) first, then optimizes a **single shared query update** $\Delta\mathbf{Q}_{\text{act}} \in \mathbb{R}^{1 \times 32 \times 768}$ averaged across the $k$ active OOD samples in the batch.
   - **Strength**: Averaging gradients across $k \le 16$ active OOD images acts as a natural variance reducer ($1/\sqrt{k}$ gradient noise reduction), making `E2` exceptionally stable on noisy caption benchmarks like `Q-Eval`!

3. **`Engine 4` (`e4_active_indep` — Active-Sliced Fully Independent Per-Instance Query `BS=16`)**:
   - **How it works**: Gives each of the $k$ active samples its own completely separate query tensor $\mathbf{Q}_i = \mathbf{Q}_0 + \Delta\mathbf{Q}_i \in \mathbb{R}^{k \times 32 \times 768}$ with **zero gradient sharing** across the batch.
   - **Weakness**: Because each image's 4-aspect VLM description contains single-instance text noise, optimizing $\Delta\mathbf{Q}_i$ with zero batch regularization overfits to description quirks after 15–20 steps (`Split A` Macro SRCC drops to `0.6462` vs `0.6492` for `E3`).

4. **`Engine 3` (`e3_active_hier` — Active-Sliced Hierarchical Layer-4 / Layer-10 Split-Gradient Query `BS=16`)**:
   - **How it works (`run_bs16_strong_gate_benchmark.py:L423–L458`)**: Combines the batch stability of `E2` with the instance flexibility of `E4` by decomposing each active sample's query tokens into a **Shared Batch Anchor** plus a **Gated Instance Residual**:
     $$\mathbf{Q}_i^{(t)} = \mathbf{Q}_0 + \Delta\mathbf{Q}_{\text{batch16}}^{(t)} + \gamma_i\,\Delta\mathbf{Q}_{\text{inst},i}^{(t)}, \qquad \gamma_i = \text{clip}\!\left(\frac{d_{\text{weighted}}(x_i) - 0.05}{0.20},\; 0.15,\; 0.85\right).$$
   - **The Layer-4 vs. Layer-10 Split-Gradient Routing Trick**:
     Inside `Engine 3`'s backward pass, we route the two intermediate layer losses to different parts of the hierarchy:
     - **High-Level Semantic Loss ($\mathcal{L}_{\text{Desc}}^{(L_{10})} + 0.15\,\mathcal{L}_{\text{ITC}}$)** updates the **shared batch query** $\Delta\mathbf{Q}_{\text{batch16}}$ (capturing batch-wide generator/domain shift).
     - **Low/Mid-Level Structural Loss ($\mathcal{L}_{\text{Desc}}^{(L_4)} + \mathcal{L}_{\text{inloop}}$)** updates the **instance residual** $\Delta\mathbf{Q}_{\text{inst},i}$ (capturing image-specific local defects like distorted hands or blur!).

---

### 3.2 Discovery #1 Inside the Loop: Why `DiffTraj` (Polyak-Ruppert Multi-Step Trajectory Averaging) Beats Single-Step `T=25`
During Round 1, Agent 1 discovered a fundamental tension across datasets when looking at the step trajectory $t \in \{1, 3, 5, 10, 15, 20, 25\}$ (`agent1_round1.txt`):
- On **`AGHI-QA` and `AGIQA-20K`**, visual adaptation keeps improving monotonically up to step $t = 20\text{--}25$.
- On **`Q-Eval`**, visual adaptation **peaks around step $t = 10\text{--}15$** (`0.3694` on `Split B-600`) and then **degrades at step $t = 25$** (`0.3645`, losing `-0.0049` SRCC) because late-step gradients overfit to noisy VLM text descriptions!

Remember: under our **Zero-Oracle Mandate**, we are **forbidden** from writing `if "Q-Eval" in ds_name: stop_at_step_15()`. How can a single universal equation capture early/mid-step stability on `Q-Eval` *and* late-step refinement on `AGHI-QA`/`AGIQA-20K`?

**The Solution — Polyak-Ruppert Multi-Step Trajectory Averaging (`DiffTraj`)**:
In stochastic optimization, when gradient updates oscillate around a noisy target manifold, averaging iterates along the trajectory $\bar{\mathbf{Q}} = \sum_{t \in \mathcal{T}} w_t \mathbf{Q}^{(t)}$ cancels zero-mean step-to-step gradient variance while preserving the deterministic drift direction! Since `regressor_mm` is smooth over local query perturbations, we aggregate the multi-step visual readouts directly:
- **Universal $T=15$ Horizon (`C3-SG T=15`, saves `54.82%` scalar FLOPs and `87.62%` `HPDv2` FLOPs)**:
  $$\bar{y}_{\text{traj}}^{(15)}(x_i) = 0.25\,y_{\text{mm}}^{(5)}(x_i) + 0.35\,y_{\text{mm}}^{(10)}(x_i) + 0.40\,y_{\text{mm}}^{(15)}(x_i).$$
- **Full $T=25$ Horizon (`C3-SG T=25`)**:
  $$\bar{y}_{\text{traj}}^{(25)}(x_i) = 0.20\,y_{\text{mm}}^{(10)}(x_i) + 0.30\,y_{\text{mm}}^{(15)}(x_i) + 0.25\,y_{\text{mm}}^{(20)}(x_i) + 0.25\,y_{\text{mm}}^{(25)}(x_i).$$

---

### 3.3 Discovery #2 Inside the Loop: Step-0 Finite-Difference Live Cosine ($\Delta \bar{y}_{\cos}$)
Recall from our Research Context that the 128D Hadamard Prompt-Visual Cosine head $y_{\cos}^{(t)}(x_i)$ suffers from a massive **static affine bias** (`+0.11 to +0.33` shift depending on prompt length and vocabulary). If you blend raw $y_{\cos}^{(15)}(x_i)$ directly into $y_{\text{mm}}(x_i)$, images whose text prompts happen to have high lexical overlap get an unfair boost!

However, write down the signal decomposition of $y_{\cos}^{(t)}(x_i)$ at adaptation step $t$:
$$y_{\cos}^{(t)}(x_i) = q_{\text{true}}(x_i) + b_{\text{static}}(x_i, p_i) + g_{\text{adapt}}^{(t)}(x_i) + \varepsilon_i^{(t)},$$
where $b_{\text{static}}(x_i, p_i)$ is the **time-invariant prompt/domain bias** already present at Step 0 ($t=0$), and $g_{\text{adapt}}^{(t)}(x_i)$ is the **true cross-modal alignment gain** achieved as the 32 Q-Former queries adapt from $t=0 \to t$!
If we subtract the Step-0 baseline $y_{\cos}^{(0)}(x_i)$ from the trajectory-averaged adapted cosine:
$$\Delta \bar{y}_{\cos}(x_i) \triangleq \frac{1}{2}\Bigl(y_{\cos}^{(5)}(x_i) + y_{\cos}^{(15)}(x_i)\Bigr) - y_{\cos}^{(0)}(x_i) = \bar{g}_{\text{adapt}}(x_i) + \bar{\varepsilon}_i - \varepsilon_i^{(0)},$$
then:
1. **Exact Bias Cancellation**: The static prompt/domain bias $b_{\text{static}}(x_i, p_i)$ **cancels out analytically ($b_{\text{static}} - b_{\text{static}} = 0$)** for every single image, without needing batch-mean normalization!
2. **Exact Dead-Zone Continuity**: For any skipped image ($u_S(x_i) = 0$), $y_{\cos}^{(5)} = y_{\cos}^{(15)} = y_{\cos}^{(0)}$, so $\Delta \bar{y}_{\cos}(x_i) = 0$ identically!
3. **Prompt-Novelty Modulation (`C3-SG` Equation)**: Combining Agent 1's $\Delta \bar{y}_{\cos}(x_i)$ with Agent 2's prompt-novelty weight $\rho_{\text{prm}}(x_i) \in [0, 1]$ gives our canonical gated visual trajectory readout (`final_council_signed_bs16_gate.py:L378–L379`):
   $$y_{\text{vis}}(x_i) = y_{\text{ZS}}(x_i) + u_S(x_i)\Biggl[\Bigl(\bar{y}_{\text{traj}}^{(T)}(x_i) - y_{\text{ZS}}(x_i)\Bigr) + \bigl(0.06 + 0.20\,\rho_{\text{prm}}(x_i)\bigr)\,\Delta \bar{y}_{\cos}(x_i)\Biggr].$$

---

### 3.4 Lab Micro-Experiment 2: Real Single-Image Trajectory Traces From Our Held-Out Datasets
Let's trace the exact numbers from **Lab Micro-Experiment 2** (`coursework_lab_pack.txt:L12–L20`) on **four real held-out test images** to watch $u_S(x_i)$, $\bar{y}_{\text{traj}}^{(15)}(x_i)$, and $\Delta \bar{y}_{\cos}(x_i)$ work step by step:

| Real Held-Out Test Image | Ground Truth `GT` | Zero-Shot $y_{\text{ZS}}$ | Step-0 Gate Signals $(E, s_{\text{AE}} \to D_S \to u_S)$ | Visual Trajectory $y_{\text{mm}}^{(t)}$ ($s_5 \to s_{10} \to s_{15} \to s_{25}$) & $\bar{y}_{\text{traj}}^{(15)}$ | Live Cosine Trajectory $y_{\cos}^{(t)}$ ($s_0 \to s_5 \to s_{15}$) & $\Delta \bar{y}_{\cos}$ | What Happened Physically? |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`EvalMI-Val #205`** *(In-Dist Source)* | **0.2851** | **0.2665** *(err 0.0186)* | $E=0.0256, s_{\text{AE}}=0.9417 \to D_S=\mathbf{0.00149} \le 0.0058 \to \mathbf{u_S = 0.0000}$ | $0.2665 \to 0.2665 \to 0.2665 \to 0.2665 \implies \bar{y}_{\text{traj}}^{(15)} = \mathbf{0.2665}$ | $0.1619 \to 0.1619 \to 0.1619 \implies \Delta\bar{y}_{\cos} = \mathbf{+0.0000}$ | **Physically Sliced Out (`0` FLOPs)**! Protects accurate $y_{\text{ZS}}=0.2665$ from raw teacher $y_{\text{mg4}}=0.4551$ (`+0.17` error!). |
| **`AGHI-QA #205`** *(Human OOD)* | **0.5308** | **0.5217** | $E=0.2055, s_{\text{AE}}=0.8008 \to D_S=\mathbf{0.04094} \ge 0.0100 \to \mathbf{u_S = 1.0000}$ | $0.5342 \to 0.5415 \to 0.5431 \to 0.5439 \implies \bar{y}_{\text{traj}}^{(15)} = \mathbf{0.5408}$ | $0.5805 \to 0.6034 \to 0.6234 \implies \Delta\bar{y}_{\cos} = \mathbf{+0.0329}$ | **Full Adaptation**: Both visual trajectory (`+0.0191`) and $\Delta\bar{y}_{\cos}$ (`+0.0329`) move in consensus! |
| **`AGIQA-20K #651`** *(1D-Boundary OOD)* | **0.9065** | **0.6016** *(severe under-pred)* | $E=0.1029, s_{\text{AE}}=0.8872 \to D_S=\mathbf{0.01161} \ge 0.0100 \to \mathbf{u_S = 1.0000}$ | $0.6132 \to 0.6217 \to 0.6263 \to 0.6275 \implies \bar{y}_{\text{traj}}^{(15)} = \mathbf{0.6223}$ | $0.7362 \to 0.7558 \to 0.7781 \implies \Delta\bar{y}_{\cos} = \mathbf{+0.0307}$ | **Rescued from 1D Boundary**: Near old $\tau^*=0.1025$ cliff ($E=0.1029$), our gate gives $u_S=1.0$ and pulls score up toward `GT=0.9065`! |
| **`Q-Eval #513`** *(1D-Boundary OOD)* | **0.6667** | **0.5626** *(under-pred)* | $E=0.1024, s_{\text{AE}}=0.8742 \to D_S=\mathbf{0.01288} \ge 0.0100 \to \mathbf{u_S = 1.0000}$ | $0.5841 \to 0.5829 \to 0.5838 \to 0.5893 \implies \bar{y}_{\text{traj}}^{(15)} = \mathbf{0.5836}$ | $0.6663 \to 0.7034 \to 0.7034 \implies \Delta\bar{y}_{\cos} = \mathbf{+0.0371}$ | **Skipped by Old $\tau^*=0.1025$ Gate ($E=0.10238 < 0.1025$)**! Our 2D gate adapts it ($u_S=1.0$), gaining `+0.0210` visual + `+0.0371` $\Delta\bar{y}_{\cos}$ toward `GT=0.6667`! |

---

### 3.5 Side-by-Side 3-Agent Classroom Discussion: Module 3

> **Agent 1 (Code & Batch-16 Optimizer)**:
> "Look at `Q-Eval #513` in Micro-Experiment 2 above — that single row explains our entire Round 1 & Round 2 breakthrough! For `Q-Eval #513`, Ground Truth is `0.6667`, but Zero-Shot $y_{\text{ZS}}$ under-predicts at `0.5626`. Its 1D energy is $E(x) = 0.10238$, which is `0.00012` **below** the old hard threshold $\tau^* = 0.1025$! So the old 1D gate completely skipped `Q-Eval #513`, leaving it stuck at `0.5626`! Meanwhile, our 2D hyperbolic divergence sees $D_S(x) = 0.10238 \times (1 - 0.8742) = 0.01288 \ge 0.0100$, assigns $u_S = 1.0000$, and watches both $\bar{y}_{\text{traj}}^{(15)}$ (`0.5626 -> 0.5836`) and $\Delta\bar{y}_{\cos}$ (`+0.0371`) climb directly toward `GT = 0.6667`!"
>
> **Agent 2 (Dual-Trust Gate & Multi-Signal Theorist)**:
> "And look at the live cosine column on `Q-Eval #205` (`GT = 0.5000`, $y_{\text{ZS}} = 0.6825$): raw $y_{\cos}^{(0)}$ starts at a whopping **`0.8359`** (`+0.3359` above Ground Truth!) because of static prompt lexical bias! If you blended raw $y_{\cos}^{(15)} = 0.8355$ without bias cancellation, you would push an already over-predicted score (`0.6825`) even higher toward `0.8355`! Instead, Agent 1's Step-0 finite difference computes $\Delta\bar{y}_{\cos} = \frac{1}{2}(0.8364 + 0.8355) - 0.8359 = \mathbf{+0.0000}$, completely neutralizing that `+0.3359` static prompt bias on the spot!"
>
> **Agent 3 (Scale-Alignment & Statistical Skeptic)**:
> "Now look at the rightmost column of `EvalMI-Val #205` (`GT = 0.2851`, $y_{\text{ZS}} = 0.2665$) and `AGIQA-20K #651` (`GT = 0.9065`, $y_{\text{ZS}} = 0.6016$): look at the raw teacher values `y_mg4 = 0.4551` on `EvalMI #205` and `y_mg4 = 0.5056` on `AGIQA-20K #651`! Why is `y_mg4_pure` stuck around `0.45–0.51` whether the true image quality is `0.28` or `0.91`?! Because 3,000-prototype $K$-NN softmax averaging compresses the teacher's standard deviation by **2x to 3x** ($\sigma_T \approx 0.037$ vs $\sigma_{\text{ZS}} \approx 0.124$) and traps its mean near `0.48`! In Part II (Modules 4–6), Agent 2 will show how our 2D hyperbolic gate $D_S(x)$ and clean multi-expert routing work, and in Part III (Modules 7–10), I will prove how **Prompt-Cluster & Shift-Aware Whitened Gram-Schmidt Orthogonalization (`PCHA-GS`)** fixes that exact scale compression and unlocks our final `0.6577` Macro SRCC on `Split B-600`!"
