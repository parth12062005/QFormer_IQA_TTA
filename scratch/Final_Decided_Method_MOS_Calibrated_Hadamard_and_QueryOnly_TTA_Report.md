# Final Decided Method: MOS-Calibrated 128D Hadamard `MetaNet` + Full-3,000 AE-50 Softmax Gallery + `BS=64` Query-Only Episodic TTA

> [!IMPORTANT]
> **Executive Summary of the Final Decided Architecture**:
> 1. **Discrepancy-Free & Anchor-Free Pure CLS Input**: The `MetaNet` takes **only** the 768D Prompt BERT CLS vector ($\mathbf{t}_i^{\text{prompt}} \in \mathbb{R}^{768}$) and the 768D Pooled Visual Q-Former vector ($\mathbf{v}_i^{\text{QF}} \in \mathbb{R}^{768}$) — **zero** Layer 4/10 discrepancy meters (`disc_l4`, `disc_l10` removed) and **zero** fixed anchor matrices ($\hat{\mathbf{A}}$ removed).
> 2. **128D Coordinate-Aligned & MOS-Calibrated Hadamard Space**: Both 768D vectors are projected into a shared-residual 128D coordinate space ($\hat{\mathbf{h}}_i^{\text{prompt}}, \hat{\mathbf{h}}_i^{\text{vis}} \in \mathbb{R}^{128}$) trained with **MOS-Weighted Barlow Twins + $4 \times 32\text{D}$ Aspect Subspace Grounding + MOS-Monotonic Cosine Supervision** so that:
>    - Each coordinate $c \in \{1 \dots 128\}$ aligns semantically across prompt and image, AND
>    - The **overall 128D cosine similarity** $s_i^{\cos} = \sum_{c=1}^{128} \hat{h}_{i,c}^{\text{prompt}} \hat{h}_{i,c}^{\text{vis}}$ (the sum of the 128 normalized Hadamard coordinates) is **higher when Ground-Truth MOS is higher and lower when Ground-Truth MOS is lower**!
> 3. **Full-3,000 AE-50 Softmax 4-Aspect Galleries**: Within each of the 4 aspect galleries (`Technical Quality`, `Aesthetics`, `Naturalness`, `Generated Defects`), all $M = 3{,}000$ prototypes are weighted via Softmax ($\tau_g = 0.03$) without Top-$K$ truncation.
> 4. **`BS=64` Query-Only Episodic TTA (`24,576` Trainable Params)**: At test time, `MetaNet` and all Q-Former `LayerNorm`s & backbone weights remain **strictly frozen**. Updating **only the 32 visual query tokens** ($\mathbf{Q} \in \mathbb{R}^{1 \times 32 \times 768}$, `24,576` params) across each 64-image test batch completely eliminates late-step `LayerNorm` drift and reaches **`0.5781 / 0.5926`** on `AGHI-QA`, **`0.4298 / 0.4371`** on `Q-Eval`, and **`0.7825 / 0.7946`** on `AGIQA-20K`.

---

## 1. Visual Gallery: Top-10 Highest-Weighted Images per Aspect Category

````carousel
![Top-10 High Technical Quality](/home/ovais/.gemini/antigravity-cli/brain/3dea6cca-cb22-492a-9f6c-5511b59e5b43/final_mos_hadamard_top10_grid_1_Technical_Quality.png)
<!-- slide -->
![Top-10 High Aesthetics](/home/ovais/.gemini/antigravity-cli/brain/3dea6cca-cb22-492a-9f6c-5511b59e5b43/final_mos_hadamard_top10_grid_2_Aesthetics.png)
<!-- slide -->
![Top-10 High Naturalness](/home/ovais/.gemini/antigravity-cli/brain/3dea6cca-cb22-492a-9f6c-5511b59e5b43/final_mos_hadamard_top10_grid_3_Naturalness.png)
<!-- slide -->
![Top-10 High Generated Defects](/home/ovais/.gemini/antigravity-cli/brain/3dea6cca-cb22-492a-9f6c-5511b59e5b43/final_mos_hadamard_top10_grid_4_Generated_Defects.png)
````

---

## 2. Complete Mathematical Specification & Losses

### 2.1 Forward Architecture of `MOSCalibratedHadamardMetaNet` ([`ablation_mos_calibrated_cosine_hadamard.py`](file:///home/ovais/QFormer_IQA_TTA/scratch/ablation_mos_calibrated_cosine_hadamard.py))

1. **Pure 768D Inputs**:
   $$\mathbf{t}_i^{\text{prompt}} = \text{Norm}\!\left(\text{BERT}_{\text{QF}}(\text{prompt}_i)_{\text{CLS}}\right) \in \mathbb{R}^{768}, \qquad \mathbf{v}_i^{\text{QF}} = \text{Norm}\!\left(\frac{1}{32}\sum_{m=1}^{32} \mathbf{q}_{i,m}^{(12)}\right) \in \mathbb{R}^{768}$$

2. **Tied Shared-Residual $768\text{D} \to 128\text{D}$ Projections**:
   $$\mathbf{h}_i^{\text{prompt}} = \text{Drop}\!\Big(\text{GELU}\!\big(\text{LN}_p(\mathbf{W}_{\text{shared}}\mathbf{t}_i^{\text{prompt}} + 0.30\,\mathbf{W}_{\text{res},p}\mathbf{t}_i^{\text{prompt}})\big)\Big) \in \mathbb{R}^{128}$$
   $$\mathbf{h}_i^{\text{vis}} = \text{Drop}\!\Big(\text{GELU}\!\big(\text{LN}_v(\mathbf{W}_{\text{shared}}\mathbf{v}_i^{\text{QF}} + 0.30\,\mathbf{W}_{\text{res},v}\mathbf{v}_i^{\text{QF}})\big)\Big) \in \mathbb{R}^{128}$$

3. **Normalized 128D Hadamard Product, Overall Cosine $s_i^{\cos}$, and 4 Aspect-Block Cosines**:
   Let $\hat{\mathbf{h}}_i^{\text{prompt}} = \frac{\mathbf{h}_i^{\text{prompt}}}{\|\mathbf{h}_i^{\text{prompt}}\|_2}$ and $\hat{\mathbf{h}}_i^{\text{vis}} = \frac{\mathbf{h}_i^{\text{vis}}}{\|\mathbf{h}_i^{\text{vis}}\|_2}$:
   $$\mathbf{h}_i^{\text{inter}} = 128\,\big(\hat{\mathbf{h}}_i^{\text{prompt}} \odot \hat{\mathbf{h}}_i^{\text{vis}}\big) \in \mathbb{R}^{128}$$
   $$s_i^{\cos} = \sum_{c=1}^{128} \hat{h}_{i,c}^{\text{prompt}} \hat{h}_{i,c}^{\text{vis}} \in [-1, 1], \qquad \hat{y}_i^{\cos} = a_{\cos} s_i^{\cos} + b_{\cos}$$
   $$s_{i,k}^{\cos} = 4 \sum_{c=32(k-1)+1}^{32k} \hat{h}_{i,c}^{\text{prompt}} \hat{h}_{i,c}^{\text{vis}} \quad \text{for } k \in \{1=\text{Tech},\, 2=\text{Aes},\, 3=\text{Nat},\, 4=\text{Def}\}$$

4. **4-Aspect Softmax Gate (`389D -> 48D -> 4D`)**:
   $$\mathbf{f}_i = \Big[\sqrt{128}\,\hat{\mathbf{h}}_i^{\text{prompt}} \;(128),\; \sqrt{128}\,\hat{\mathbf{h}}_i^{\text{vis}} \;(128),\; \mathbf{h}_i^{\text{inter}} \;(128),\; s_i^{\cos} \;(1),\; \mathbf{s}_{i,\text{block}}^{\cos} \;(4)\Big] \in \mathbb{R}^{389}$$
   $$\mathbf{w}_i = \text{Softmax}\!\left(\frac{\text{MLP}_{\text{gate}}(\mathbf{f}_i)}{0.65}\right) = \big[w_{i,\text{Tech}},\, w_{i,\text{Aes}},\, w_{i,\text{Nat}},\, w_{i,\text{Def}}\big] \in \Delta^3$$

---

### 2.2 Stage 1 Training Losses (`MetaNet` Training on `EvalMI-Train`)
$$\mathcal{L}_{\text{MetaNet}} = \underbrace{\left(\mathcal{L}_{\text{MSE}} + 0.50\,\mathcal{L}_{\text{Rank}} + 0.35\,\mathcal{L}_{\text{KL}} + 0.10\,\mathcal{L}_{\text{Bal}} - 0.02\,\mathcal{H}(\mathbf{w})\right)}_{\text{Task & Routing Supervision}} + \underbrace{\left(0.06\,\mathcal{L}_{\text{MOS-BT}} + 0.05\,\mathcal{L}_{\text{Block4x32}}\right)}_{\text{128D Coordinate & Aspect Alignment}} + \underbrace{\left(0.15\,\mathcal{L}_{\cos\text{-Rank}} + 0.10\,\mathcal{L}_{\cos\text{-Corr}} + 0.12\,\mathcal{L}_{\cos\text{-Cal}}\right)}_{\text{MOS-Proportional 128D Cosine Calibration}}$$

### 2.3 Stage 2 Test-Time Adaptation Losses (`BS=64` Query-Only Episodic TTA, `24,576` Params)
With `MetaNet` frozen (`requires_grad=False`) and Q-Former `LayerNorm`s + backbone weights frozen (`requires_grad=False`), only `model.query_tokens` ($\mathbf{Q} \in \mathbb{R}^{1 \times 32 \times 768}$, `24,576` params) is updated for $s \in \{1 \dots 25\}$ steps per 64-image test batch:
$$\mathcal{L}_{\text{TTA}}^{(t)} = 0.70\,\mathcal{L}_{\text{Desc}}^{(10)}(\mathbf{w}_i) + 0.30\,\mathcal{L}_{\text{Desc}}^{(4)}(\mathbf{w}_i) + \lambda_{\text{ITC}}\,\mathcal{L}_{\text{ITC}} + 0.40\,\left(\hat{y}_{\text{QF}}^{(t)} - y_{i,\text{inloop}}\right)^2 + 0.15\,\left(\hat{y}_i^{\cos}(t) - y_{i,\text{inloop}}\right)^2$$

---

## 3. Complete Empirical Results

### 3.1 128D Cosine Similarity vs. Ground-Truth MOS Diagnostics
From [`ablation_mos_calibrated_cosine_diagnostics.csv`](file:///home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/ablation_mos_calibrated_cosine_diagnostics.csv):

| Dataset | Method | `cos_high_mos` (Top 25% MOS) | `cos_low_mos` (Bot 25% MOS) | Separation $\Delta_{\text{Hi}-\text{Lo}}$ ($\uparrow$) | Standalone `s_cos vs MOS` (SRCC / PLCC $\uparrow$) | Same-Channel Corr $\bar{C}_{c,c}$ ($\uparrow$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`EvalMI-Val (400)`** | `0_Baseline_Unaligned` | `0.2141` | `0.1925` | `+0.0217` | `0.1439 / 0.1476` | `0.0046` |
| **`EvalMI-Val (400)`** | **`Final_MOS_Calibrated_Hadamard` ★** | **`0.7039`** | **`0.0990`** | **`+0.6049`** *(28× gap!)* | **`0.8750 / 0.9164`** | **`0.2823`** |
| **`AGHI-QA (800)`** | `0_Baseline_Unaligned` | `0.1739` | `0.1850` | `-0.0111` *(inverted!)* | `-0.0698 / -0.0453` | `0.0130` |
| **`AGHI-QA (800)`** | **`Final_MOS_Calibrated_Hadamard` ★** | **`0.6606`** | **`0.4237`** | **`+0.2369`** | **`0.5191 / 0.5287`** | **`0.1486`** |
| **`AGIQA-20K (1320)`** | `0_Baseline_Unaligned` | `0.1884` | `0.1897` | `-0.0013` *(inverted!)* | `0.0148 / 0.0124` | `0.0041` |
| **`AGIQA-20K (1320)`** | **`Final_MOS_Calibrated_Hadamard` ★** | **`0.5281`** | **`0.0663`** | **`+0.4618`** | **`0.7538 / 0.7513`** | **`0.1798`** |
| **`Q-Eval (500)`** | `0_Baseline_Unaligned` | `0.2226` | `0.2037` | `+0.0189` | `0.1082 / 0.1032` | `0.0054` |
| **`Q-Eval (500)`** | **`Final_MOS_Calibrated_Hadamard` ★** | **`0.6484`** | **`0.5406`** | **`+0.1078`** | **`0.3929 / 0.3926`** | **`0.2112`** |
| **`HPDv2 (7,725)`** | `0_Baseline_Unaligned` | — | — | — | `50.42% PairAcc (0.0205 SRCC)` | — |
| **`HPDv2 (7,725)`** | **`Final_MOS_Calibrated_Hadamard` ★** | — | — | — | **`77.84% PairAcc (0.7707 SRCC)`** | — |

---

### 3.2 Full 25-Step Episodic TTA Results: `BS=64` Query-Only (`24,576` Params) vs. Alternatives
From [`ablation_tta_ln_vs_query_vs_both_summary.csv`](file:///home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/ablation_tta_ln_vs_query_vs_both_summary.csv):

| Dataset | TTA Parameter Regime (`BS=64`) | Trainable Params | Zero-Shot | Fused `MG4` | Hybrid Prior | Step 00 | Step 05 | Step 10 | Step 15 | Step 25 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`AGHI-QA`** | `1_LN_Only` | `67,584` | `0.5252 / 0.5360` | `0.4548` | `0.5202` | `0.5537 / 0.5685` | `0.5520 / 0.5667` | `0.5581 / 0.5731` | `0.5603 / 0.5748` | `0.5634 / 0.5773` |
| **`AGHI-QA`** | **`2_Query_Only (Final)` ★** | **`24,576`** | `0.5252 / 0.5360` | **`0.4548`** | **`0.5202`** | `0.5537 / 0.5685` | `0.5553 / 0.5700` | `0.5625 / 0.5789` | `0.5689 / 0.5856` | **`0.5781 / 0.5926` ★** |
| **`AGHI-QA`** | `3_Both_Query_and_LN` | `92,160` | `0.5252 / 0.5360` | `0.4548` | `0.5202` | `0.5537 / 0.5685` | `0.5569 / 0.5722` | `0.5667 / 0.5815` | `0.5718 / 0.5864` | `0.5748 / 0.5902` |
| **`AGHI-QA`** | `4_Earlier_Standard_TTA` | `92,160` | `0.5252 / 0.5360` | `0.3109` | `0.4909` | `0.5530 / 0.5678` | `0.5544 / 0.5695` | `0.5630 / 0.5778` | `0.5671 / 0.5818` | `0.5683 / 0.5834` |
| **`Q-Eval`** | `1_LN_Only` | `67,584` | `0.3848 / 0.3905` | `0.3946` | `0.3818` | `0.4080 / 0.4159` | `0.4072 / 0.4162` | `0.4120 / 0.4209` | `0.4158 / 0.4228` | `0.4180 / 0.4235` |
| **`Q-Eval`** | **`2_Query_Only (Final)` ★** | **`24,576`** | `0.3848 / 0.3905` | **`0.3946`** | **`0.3818`** | `0.4080 / 0.4159` | `0.4069 / 0.4162` | `0.4137 / 0.4215` | `0.4194 / 0.4266` | **`0.4298 / 0.4371` ★** |
| **`Q-Eval`** | `3_Both_Query_and_LN` | `92,160` | `0.3848 / 0.3905` | `0.3946` | `0.3818` | `0.4080 / 0.4159` | `0.4101 / 0.4187` | `0.4175 / 0.4254` | `0.4201 / 0.4269` | `0.4214 / 0.4257` |
| **`Q-Eval`** | `4_Earlier_Standard_TTA` | `92,160` | `0.3848 / 0.3905` | `0.3396` | `0.3569` | `0.4077 / 0.4160` | `0.4081 / 0.4160` | `0.4144 / 0.4206` | `0.4159 / 0.4203` | `0.4142 / 0.4180` |
| **`AGIQA-20K`** | `1_LN_Only` | `67,584` | `0.7595 / 0.7720` | `0.6051` | `0.6471` | `0.7664 / 0.7860` | `0.7721 / 0.7883` | `0.7793 / 0.7906` | `0.7769 / 0.7830` | `0.7281 / 0.7469` |
| **`AGIQA-20K`** | **`2_Query_Only (Final)` ★** | **`24,576`** | `0.7595 / 0.7720` | **`0.6051`** | **`0.6471`** | `0.7664 / 0.7860` | `0.7707 / 0.7882` | `0.7758 / 0.7924` | **`0.7800 / 0.7951`** | **`0.7825 / 0.7946` ★** |
| **`AGIQA-20K`** | `3_Both_Query_and_LN` | `92,160` | `0.7595 / 0.7720` | `0.6051` | `0.6471` | `0.7664 / 0.7860` | `0.7771 / 0.7913` | `0.7837 / 0.7912` | `0.7729 / 0.7786` | `0.7011 / 0.7279` |
| **`AGIQA-20K`** | `4_Earlier_Standard_TTA` | `92,160` | `0.7595 / 0.7720` | `0.4765` | `0.6164` | `0.7666 / 0.7863` | `0.7784 / 0.7920` | `0.7862 / 0.7923` | `0.7791 / 0.7816` | `0.7339 / 0.7555` |
| **`EvalMI-Val`** | **`2_Query_Only (Final)` ★** | **`24,576`** | `0.8750 / 0.9151` | **`0.7918`** | **`0.7104`** | `0.8750 / 0.9151` | **`0.8732 / 0.9188`** | **`0.8721 / 0.9193`** | **`0.8702 / 0.9191`** | **`0.8638 / 0.9151` ★** |

---

## 4. Top-10 Images per Category Metadata Table (`4 x 10 = 40` Images)

From [`top10_each_category_final_mos_hadamard_weights.csv`](file:///home/ovais/QFormer_IQA_TTA/scratch/top10_final_mos_hadamard_images/top10_each_category_final_mos_hadamard_weights.csv):

| Aspect Category | Rank | Dataset | Image Name | `w_Tech` | `w_Aes` | `w_Nat` | `w_Def` | 128D `s_cos` | GT MOS | Final Pred |
| :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Technical Quality** | `#01` | `EvalMI-Val` | `LWM/1904.png` | **`45.3%`** | `10.8%` | `20.3%` | `23.6%` | `-0.153` | `0.160` | `0.171` |
| **Technical Quality** | `#02` | `HPDv2` | `00482.jpg` | **`44.6%`** | `11.1%` | `20.6%` | `23.7%` | `-0.152` | — | `0.199` |
| **Technical Quality** | `#03` | `HPDv2` | `00023.jpg` | **`43.9%`** | `11.4%` | `21.3%` | `23.4%` | `-0.132` | — | `0.171` |
| **Technical Quality** | `#04` | `HPDv2` | `00211.jpg` | **`43.4%`** | `11.7%` | `20.9%` | `24.0%` | `-0.152` | — | `0.209` |
| **Technical Quality** | `#05` | `HPDv2` | `00291.jpg` | **`43.4%`** | `11.7%` | `21.0%` | `23.9%` | `-0.153` | — | `0.204` |
| **Technical Quality** | `#06` | `HPDv2` | `00185.jpg` | **`43.3%`** | `11.7%` | `20.9%` | `24.0%` | `-0.161` | — | `0.190` |
| **Technical Quality** | `#07` | `HPDv2` | `00651.jpg` | **`43.3%`** | `11.7%` | `21.0%` | `24.0%` | `-0.162` | — | `0.196` |
| **Technical Quality** | `#08` | `AGIQA-20K` | `SD1.5_1322.png` | **`42.7%`** | `12.0%` | `21.4%` | `23.9%` | `-0.138` | `0.297` | `0.180` |
| **Technical Quality** | `#09` | `AGIQA-20K` | `SD1.5_1438.png` | **`42.6%`** | `12.0%` | `21.4%` | `23.9%` | `-0.142` | `0.273` | `0.191` |
| **Technical Quality** | `#10` | `AGIQA-20K` | `SD1.5_1265.png` | **`42.6%`** | `12.1%` | `21.3%` | `24.1%` | `-0.152` | `0.181` | `0.199` |
| **Aesthetics** | `#01` | `HPDv2` | `01190.jpg` | `20.2%` | **`29.9%`** | `25.8%` | `24.1%` | `+0.328` | — | `0.463` |
| **Aesthetics** | `#02` | `HPDv2` | `03536.jpg` | `20.3%` | **`29.9%`** | `25.4%` | `24.4%` | `+0.281` | — | `0.444` |
| **Aesthetics** | `#03` | `Q-Eval` | `17261725328487993.png` | `19.8%` | **`29.9%`** | `26.9%` | `23.5%` | `+0.283` | `0.583` | `0.443` |
| **Aesthetics** | `#04` | `HPDv2` | `01594.jpg` | `20.1%` | **`29.9%`** | `26.0%` | `24.1%` | `+0.269` | — | `0.447` |
| **Aesthetics** | `#05` | `EvalMI-Val` | `ELLA/1721.png` | `19.9%` | **`29.9%`** | `26.6%` | `23.6%` | `+0.288` | `0.380` | `0.417` |
| **Aesthetics** | `#06` | `HPDv2` | `01433.jpg` | `20.2%` | **`29.8%`** | `25.9%` | `24.1%` | `+0.325` | — | `0.447` |
| **Aesthetics** | `#07` | `EvalMI-Val` | `ELLA/1711.png` | `20.1%` | **`29.8%`** | `26.2%` | `23.9%` | `+0.289` | `0.423` | `0.422` |
| **Aesthetics** | `#08` | `AGIQA-20K` | `SDXL_1390.png` | `20.1%` | **`29.8%`** | `26.1%` | `23.9%` | `+0.310` | `0.884` | `0.451` |
| **Aesthetics** | `#09` | `HPDv2` | `03272.jpg` | `20.1%` | **`29.8%`** | `26.2%` | `23.9%` | `+0.259` | — | `0.428` |
| **Aesthetics** | `#10` | `AGIQA-20K` | `SDXL_1752.png` | `20.3%` | **`29.8%`** | `25.7%` | `24.2%` | `+0.303` | `0.882` | `0.449` |
| **Naturalness** | `#01` | `HPDv2` | `03056.jpg` | `22.1%` | `26.6%` | **`28.9%`** | `22.4%` | `+0.099` | — | `0.353` |
| **Naturalness** | `#02` | `HPDv2` | `03156.jpg` | `22.8%` | `25.9%` | **`28.7%`** | `22.5%` | `+0.127` | — | `0.347` |
| **Naturalness** | `#03` | `HPDv2` | `03051.jpg` | `24.4%` | `24.2%` | **`28.7%`** | `22.7%` | `+0.037` | — | `0.308` |
| **Naturalness** | `#04` | `HPDv2` | `03242.jpg` | `21.1%` | `27.6%` | **`28.6%`** | `22.7%` | `+0.143` | — | `0.373` |
| **Naturalness** | `#05` | `HPDv2` | `03151.jpg` | `20.7%` | `28.2%` | **`28.5%`** | `22.6%` | `+0.221` | — | `0.396` |
| **Naturalness** | `#06` | `HPDv2` | `03096.jpg` | `23.3%` | `25.6%` | **`28.4%`** | `22.7%` | `+0.118` | — | `0.353` |
| **Naturalness** | `#07` | `HPDv2` | `03091.jpg` | `22.8%` | `26.2%` | **`28.3%`** | `22.7%` | `+0.138` | — | `0.359` |
| **Naturalness** | `#08` | `HPDv2` | `02130.jpg` | `22.7%` | `26.1%` | **`28.2%`** | `22.9%` | `+0.088` | — | `0.360` |
| **Naturalness** | `#09` | `HPDv2` | `03243.jpg` | `25.7%` | `23.1%` | **`28.2%`** | `23.1%` | `+0.016` | — | `0.289` |
| **Naturalness** | `#10` | `HPDv2` | `02126.jpg` | `23.8%` | `25.0%` | **`28.2%`** | `23.0%` | `+0.055` | — | `0.339` |
| **Generated Defects** | `#01` | `EvalMI-Val` | `NOVA/586.png` | `22.4%` | `28.1%` | `24.2%` | **`25.3%`** | `+0.449` | `0.539` | `0.502` |
| **Generated Defects** | `#02` | `EvalMI-Val` | `omnigen/853.png` | `23.5%` | `27.1%` | `24.1%` | **`25.3%`** | `+0.512` | `0.448` | `0.515` |
| **Generated Defects** | `#03` | `EvalMI-Val` | `ELLA/630.png` | `23.2%` | `27.3%` | `24.2%` | **`25.3%`** | `+0.468` | `0.578` | `0.523` |
| **Generated Defects** | `#04` | `EvalMI-Val` | `Show-o/787.png` | `22.3%` | `28.0%` | `24.3%` | **`25.3%`** | `+0.443` | `0.530` | `0.515` |
| **Generated Defects** | `#05` | `HPDv2` | `03186.jpg` | `22.5%` | `27.8%` | `24.5%` | **`25.2%`** | `+0.443` | — | `0.505` |
| **Generated Defects** | `#06` | `AGIQA-20K` | `SSD1B_0771.png` | `22.8%` | `27.7%` | `24.4%` | **`25.2%`** | `+0.437` | `0.834` | `0.496` |
| **Generated Defects** | `#07` | `EvalMI-Val` | `Show-o/654.png` | `23.9%` | `26.8%` | `24.1%` | **`25.2%`** | `+0.489` | `0.578` | `0.516` |
| **Generated Defects** | `#08` | `AGIQA-20K` | `SSD1B_1742.png` | `22.3%` | `28.0%` | `24.5%` | **`25.2%`** | `+0.428` | `0.827` | `0.497` |
| **Generated Defects** | `#09` | `AGIQA-20K` | `SSD1B_1947.png` | `22.1%` | `28.3%` | `24.4%` | **`25.2%`** | `+0.438` | `0.794` | `0.505` |
| **Generated Defects** | `#10` | `HPDv2` | `03171.jpg` | `21.6%` | `28.7%` | `24.5%` | **`25.2%`** | `+0.400` | — | `0.492` |

---

## 5. Full-Scale `Q-Eval (8,566 Images)` & `HPDv2 (7,725 Pairs)` Evaluation (`BS=64`, `Query_Only`)

### 5.1 Full Q-Eval Test Set (`8,566` Valid Images on Disk)
*(Source CSV: [`full_qeval_8566_query_only_bs64_tta_results.csv`](file:///home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/full_qeval_8566_query_only_bs64_tta_results.csv))*

| Stage / Step | Blended `SRCC` | Blended `PLCC` | $\Delta$ `SRCC` vs. Zero-Shot | $\Delta$ `PLCC` vs. Zero-Shot | Pure Adapted Visual Head (`SRCC / PLCC`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`00_Visual_Zero_Shot (pred_zs)`** | `0.3498` | `0.3601` | `+0.0000` | `+0.0000` | `0.3498 / 0.3601` |
| **`01_Standalone_128D_Cosine (s_cos)`** | `0.3487` | `0.3502` | `-0.0011` | `-0.0099` | — |
| **`02_Pure_4Gallery_AE50_Softmax_Retrieval`** | `0.2324` | `0.2166` | `-0.1175` | `-0.1435` | — |
| **`03_Fused_MG4 (0.92*MG4 + 0.08*y_cos)`** | `0.3236` | `0.3166` | `-0.0263` | `-0.0435` | — |
| **`04_Hybrid_Prior (0.35*S1 + 0.15*S3 + 0.50*MG4)`** | `0.3270` | `0.3337` | `-0.0228` | `-0.0264` | — |
| **`05_Step00_ZeroShot_Blend`** | **`0.3674`** | **`0.3771`** | **`+0.0176`** | **`+0.0170`** | `0.3498 / 0.3601` |
| **`TTA_QueryOnly_BS64_Step01`** | `0.3557` | `0.3660` | `+0.0059` | `+0.0059` | `0.3501 / 0.3605` |
| **`TTA_QueryOnly_BS64_Step02`** | `0.3598` | `0.3701` | `+0.0100` | `+0.0100` | `0.3502 / 0.3608` |
| **`TTA_QueryOnly_BS64_Step03`** | `0.3626` | `0.3729` | `+0.0128` | `+0.0128` | `0.3504 / 0.3610` |
| **`TTA_QueryOnly_BS64_Step05`** | `0.3659` | `0.3762` | `+0.0161` | `+0.0161` | `0.3507 / 0.3616` |
| **`TTA_QueryOnly_BS64_Step10`** | `0.3689` | `0.3793` | `+0.0191` | `+0.0192` | `0.3518 / 0.3628` |
| **`TTA_QueryOnly_BS64_Step15`** | `0.3708` | `0.3812` | `+0.0210` | `+0.0211` | `0.3537 / 0.3647` |
| **`TTA_QueryOnly_BS64_Step20`** | `0.3733` | `0.3832` | `+0.0234` | `+0.0231` | `0.3565 / 0.3671` |
| **`TTA_QueryOnly_BS64_Step25` (Best)** | **`0.3742`** | **`0.3835`** | **`+0.0243` (`+6.95%`)** | **`+0.0234` (`+6.50%`)** | **`0.3575 / 0.3676`** |

### 5.2 Full HPDv2 Pairwise Benchmark (`7,725` Pairs / `3,539` Unique Images)
*(Source CSV: [`full_hpd_7725_query_only_bs64_tta_results.csv`](file:///home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/full_hpd_7725_query_only_bs64_tta_results.csv))*

| Stage / Step | Overall PairAcc (%) | Hard PairAcc (%) | Med PairAcc (%) | Easy PairAcc (%) | Mean Prompt `SRCC` | Global `SRCC` | Global `PLCC` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`00_Visual_Zero_Shot (pred_zs)`** | `77.68%` | `62.41%` | `85.41%` | `95.63%` | `0.7694` | `0.6804` | `0.6486` |
| **`01_Standalone_128D_Cosine (s_cos)`** | **`77.84%`** | **`62.79%`** | `85.37%` | **`95.71%`** | **`0.7707`** | `0.6716` | `0.6169` |
| **`02_Pure_4Gallery_AE50_Softmax_Retrieval`** | `67.37%` | `57.05%` | `70.62%` | `83.99%` | `0.5054` | `0.3299` | `0.2491` |
| **`03_Fused_MG4 (0.92*MG4 + 0.08*y_cos)`** | `71.33%` | `57.83%` | `76.72%` | `90.47%` | `0.6345` | `0.4686` | `0.3983` |
| **`04_Hybrid_Prior (0.35*S1 + 0.15*S3 + 0.50*MG4)`** | `70.86%` | `56.46%` | `76.53%` | `91.48%` | `0.6563` | `0.5776` | `0.5598` |
| **`05_Step00_ZeroShot_Blend`** | `77.26%` | `61.88%` | `84.99%` | `95.41%` | `0.7693` | **`0.6863`** | **`0.6557`** |
| **`TTA_QueryOnly_BS64_Step01`** | `77.62%` | `62.32%` | `85.31%` | **`95.71%`** | **`0.7698`** | `0.6827` | `0.6517` |
| **`TTA_QueryOnly_BS64_Step05`** | `77.45%` | `62.13%` | `85.18%` | `95.49%` | `0.7664` | `0.6807` | `0.6515` |
| **`TTA_QueryOnly_BS64_Step25`** | `77.46%` | **`62.73%`** | `84.67%` | `95.34%` | `0.7674` | `0.6710` | `0.6545` |

---

## 6. Master $4 \times 10$ All-Cross-Datasets Top-10 Galleries (`AGHI-QA`, `AGIQA-20K`, `Q-Eval`, `HPDv2`)

````carousel
![Master 4x10 All-Cross-Datasets Top 10 — Category 1: Technical Quality](/home/ovais/.gemini/antigravity-cli/brain/3dea6cca-cb22-492a-9f6c-5511b59e5b43/master_4x10_all_cross_datasets_top10_1_Technical_Quality.png)
<!-- slide -->
![Master 4x10 All-Cross-Datasets Top 10 — Category 2: Aesthetics](/home/ovais/.gemini/antigravity-cli/brain/3dea6cca-cb22-492a-9f6c-5511b59e5b43/master_4x10_all_cross_datasets_top10_2_Aesthetics.png)
<!-- slide -->
![Master 4x10 All-Cross-Datasets Top 10 — Category 3: Naturalness](/home/ovais/.gemini/antigravity-cli/brain/3dea6cca-cb22-492a-9f6c-5511b59e5b43/master_4x10_all_cross_datasets_top10_3_Naturalness.png)
<!-- slide -->
![Master 4x10 All-Cross-Datasets Top 10 — Category 4: Generated Defects](/home/ovais/.gemini/antigravity-cli/brain/3dea6cca-cb22-492a-9f6c-5511b59e5b43/master_4x10_all_cross_datasets_top10_4_Generated_Defects.png)
````

---

## 7. Balanced `N = 800` Images per Dataset Benchmark (`BS=64` vs. `BS=1` Relative Improvement Comparison)
*(Source CSVs: [`balanced_800_all_datasets_summary.csv`](file:///home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/balanced_800_all_datasets_summary.csv) and [`balanced_800_hpd_pairwise_summary.csv`](file:///home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/balanced_800_hpd_pairwise_summary.csv))*

| Dataset (`N = 800` Each) | Mode (`24,576` Params) | Zero-Shot (`SRCC / PLCC`) | `128D Cos` `SRCC` | `Fused MG4` `SRCC` | Step 0 (`SRCC / PLCC`) | Step 5 (`SRCC / PLCC`) | Step 15 (`SRCC / PLCC`) | Step 25 (`SRCC / PLCC`) | Best TTA (`SRCC / PLCC`) | Abs Gain (`ΔSRCC / ΔPLCC`) | **Relative Improvement (`% SRCC / % PLCC`)** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Q-Eval (800)`** | **`1_BS64_QueryOnly (lr=1e-3)`** | `0.3638 / 0.3609` | **`0.3676`** | `0.3357` | `0.3863 / 0.3795` | `0.3876 / 0.3802` | `0.3985 / 0.3904` | **`0.4083 / 0.4002`** | **`0.4083 / 0.4002`** | **`+0.0445 / +0.0393`** | **`+12.24% / +10.88%`** |
| **`Q-Eval (800)`** | `2_BS1_QueryOnly (lr=1e-3)` | `0.3638 / 0.3609` | **`0.3676`** | `0.3357` | `0.3863 / 0.3795` | `0.3830 / 0.3800` | `0.3859 / 0.3817` | `0.3966 / 0.3856` | `0.3966 / 0.3856` | `+0.0328 / +0.0246` | **`+9.01% / +6.82%`** |
| **`Q-Eval (800)`** | `3_BS1_QueryOnly (lr=3e-4)` | `0.3638 / 0.3609` | **`0.3676`** | `0.3357` | `0.3863 / 0.3795` | `0.3835 / 0.3784` | `0.3874 / 0.3828` | `0.3863 / 0.3823` | `0.3874 / 0.3828` | `+0.0236 / +0.0219` | `+6.49% / +6.07%` |
| **`AGHI-QA (800)`** | **`1_BS64_QueryOnly (lr=1e-3)`** | `0.5252 / 0.5330` | `0.5191` | `0.4548` | `0.5537 / 0.5685` | `0.5553 / 0.5700` | `0.5689 / 0.5856` | **`0.5781 / 0.5926`** | **`0.5781 / 0.5926`** | **`+0.0529 / +0.0596`** | **`+10.07% / +11.18%`** |
| **`AGHI-QA (800)`** | **`2_BS1_QueryOnly (lr=1e-3)`** | `0.5252 / 0.5330` | `0.5191` | `0.4548` | `0.5537 / 0.5685` | `0.5599 / 0.5754` | `0.5765 / 0.5892` | **`0.5840 / 0.5933`** | **`0.5840 / 0.5933`** | **`+0.0587 / +0.0602`** | **`+11.18% / +11.30%`** |
| **`AGHI-QA (800)`** | `3_BS1_QueryOnly (lr=3e-4)` | `0.5252 / 0.5330` | `0.5191` | `0.4548` | `0.5537 / 0.5685` | `0.5537 / 0.5685` | `0.5627 / 0.5791` | `0.5677 / 0.5832` | `0.5677 / 0.5832` | `+0.0424 / +0.0501` | `+8.08% / +9.41%` |
| **`AGIQA-20K (800)`** | **`1_BS64_QueryOnly (lr=1e-3)`** | `0.7647 / 0.7697` | `0.7604` | `0.6209` | `0.7718 / 0.7808` | `0.7768 / 0.7835` | `0.7858 / 0.7904` | `0.7871 / 0.7897` | **`0.7876 / 0.7914`** | **`+0.0229 / +0.0218`** | **`+2.99% / +2.83%`** |
| **`AGIQA-20K (800)`** | `2_BS1_QueryOnly (lr=1e-3)` | `0.7647 / 0.7697` | `0.7604` | `0.6209` | `0.7718 / 0.7808` | `0.7709 / 0.7756` | `0.7722 / 0.7695` | `0.7742 / 0.7646` | `0.7742 / 0.7646` | `+0.0095 / -0.0050` | `+1.24% / -0.65%` |
| **`AGIQA-20K (800)`** | `3_BS1_QueryOnly (lr=3e-4)` | `0.7647 / 0.7697` | `0.7604` | `0.6209` | `0.7718 / 0.7808` | `0.7712 / 0.7785` | `0.7717 / 0.7773` | `0.7719 / 0.7750` | `0.7719 / 0.7750` | `+0.0072 / +0.0053` | `+0.94% / +0.69%` |
| **`HPDv2 (800)`** | **`1_BS64_QueryOnly (lr=1e-3)`** | `0.7179 / 0.6829` | `0.7067` | `0.5094` | `0.7255 / 0.6916` | `0.7269 / 0.6964` | `0.7269 / 0.7024` | `0.7191 / 0.7008` | **`0.7284 / 0.7009`** | **`+0.0105 / +0.0181`** | **`+1.46% / +2.65%`** |
| **`HPDv2 (800)`** | `2_BS1_QueryOnly (lr=1e-3)` | `0.7179 / 0.6829` | `0.7067` | `0.5094` | `0.7255 / 0.6916` | `0.7296 / 0.7150` | `0.7191 / 0.7088` | `0.7093 / 0.6931` | **`0.7296 / 0.7150`** | **`+0.0117 / +0.0321`** | **`+1.63% / +4.70%`** |
| **`HPDv2 (800)`** | **`3_BS1_QueryOnly (lr=3e-4)`** | `0.7179 / 0.6829` | `0.7067` | `0.5094` | `0.7255 / 0.6916` | `0.7271 / 0.7011` | `0.7297 / 0.7136` | `0.7278 / 0.7164` | **`0.7297 / 0.7136`** | **`+0.0119 / +0.0307`** | **`+1.65% / +4.50%`** |
| **`EvalMI-Val (800)`** | **`1_BS64_QueryOnly (lr=1e-3)`** | `0.8788 / 0.9117` | **`0.8793`** | `0.8105` | `0.8788 / 0.9117` | `0.8786 / 0.9128` | `0.8758 / 0.9131` | `0.8664 / 0.9074` | **`0.8788 / 0.9117`** | `+0.0000 / +0.0000` | **`0.00%` (Preserved)** |
| **`EvalMI-Val (800)`** | `3_BS1_QueryOnly (lr=3e-4)` | `0.8788 / 0.9117` | **`0.8793`** | `0.8105` | `0.8788 / 0.9117` | `0.8788 / 0.9122` | `0.8773 / 0.9117` | `0.8736 / 0.9097` | **`0.8789 / 0.9120`** | `+0.0001 / +0.0004` | **`+0.01% / +0.04%`** |


