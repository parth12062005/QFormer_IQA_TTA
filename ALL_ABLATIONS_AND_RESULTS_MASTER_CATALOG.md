# MARQ-TTA / QFormer_IQA_TTA — Master Catalog of All Ablation Studies & Results

This document catalogs **every ablation experiment** across the repository, preserving exact dataset split sizes and verbatim recorded metrics (`SRCC`, `PLCC`, `KRCC`, `MAE`, and `HPDv2` pairwise preference accuracy `%`). All links point directly to verified repository result files.

## Dataset & Split Size Legend (To Disambiguate Metric Scales)

| Dataset Label | Sample Count / Split | Metric Type | Notes |
| --- | --- | --- | --- |
| `EvalMI-Val` | 400 / 800 / 1,000 / 8,051 imgs | SRCC / PLCC | In-distribution validation slices or full split |
| `EvalMI-Test` | 500 / 10,080 imgs | SRCC / PLCC | Stratified 500 or full 10,080 in-distribution test split |
| `AGHI-QA` | 800 imgs / `Sub300` | SRCC / PLCC | Human-centric OOD test split (800 imgs on disk) |
| `AGIQA-20K (A20K)` | 800 / 1,320 imgs / `Sub300` | SRCC / PLCC | Balanced 800 subset vs full 1,320 test images on disk |
| `AGIQA-3K (A3K)` | 800 / 529 Full / 597 / `Sub300` | SRCC / PLCC | 529 balanced test vs 597 normalized test vs 800 eval split |
| `Q-Eval` | `Sub500` / 800 / 1,000 / `Full (8,566)` / `Sub300` | SRCC / PLCC | Subset sizes strongly affect SRCC (~0.32–0.44) vs Full 8,566 (~0.35–0.38) |
| `HPDv2` | 800 imgs (1,691 pairs) vs Full 3,539 imgs (7,725 pairs) | Pairwise Acc % / SRCC | Pairwise accuracy (%) on prompt-coherent pairs or global SRCC |
| `PKU-AIGIQA-4K` | 800 imgs | SRCC / PLCC | Hard OOD benchmark included in consensus & failure studies |
| `RichHF-18K` | 800 / 1,000 imgs | SRCC / PLCC | Hard low-correlation OOD stress test in retrieval/prior studies |

## Master Directory Index of Ablation Families

| Part | Ablation Family | Primary Scope | Key Verified Source Files |
| --- | --- | --- | --- |
| **Part I** | Phase 1 Foundations, Bottlenecks & Layer Tapping | Few-shot FT, Density×K×Steps, Mask causal test, `raw1024`/`vae50`/`SAE-50`, 6-layer depth (`L2–L12`), Split `L4/L10` | [final_results.md](file:///home/ovais/QFormer_IQA_TTA/IIScIntern/tta/final_results.md), [vae_vs_ae_recon.csv](file:///home/ovais/QFormer_IQA_TTA/checkpoints/eval_results/vae_vs_ae_recon.csv) |
| **Part II** | Representation Engineering (`SAE` Dim, Query-Aware, `Align128`, `Zero-CoT`, `Council-5`, L8/L9) | SAE `16D–256D`, query pooling/MHA, `AlignHead128`, `Zero-CoT` (`nocot`), `Council-5`, L8/L9 protocol, LM-LoRA 2B | [partA_sae_dimension_sweep.csv](file:///home/ovais/QFormer_IQA_TTA/checkpoints/master_ablations_2026/query_bottleneck_and_sae_dim/partA_sae_dimension_sweep.csv), [council5_voted_sae_head_to_head_table.csv](file:///home/ovais/QFormer_IQA_TTA/checkpoints/council5_voted_desc_sae_seed42/council5_voted_sae_head_to_head_table.csv) |
| **Part III** | Stage 1 MetaNet, Router, Retrieval & Gallery Compression | Loss LOO/single, Router arch, Aspect LOO, `3K->32` K-Means, Retrieval-only priors, `BERT vs AE50`, `22-Param` | [ablation_stage1_metanet_loo_wide.csv](file:///home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/ablation_stage1_metanet_loo_wide.csv), [stageA4_gallery_compression_screen.csv](file:///home/ovais/QFormer_IQA_TTA/checkpoints/master_ablations_2026/stageA4_gallery_compression_screen.csv) |
| **Part IV** | Stage 2 TTA Objective, Params, Steps, Batch, `Beta` & Gating | 5-Loss LOO/single, `LN/Query/Both`, `beta 0->1`, `BS 1..64`, Episodic vs Online, Zero-Oracle Gate | [ablation_5loss_tta_contributions_wide.csv](file:///home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/ablation_5loss_tta_contributions_wide.csv), [stageB3_zero_oracle_gate.csv](file:///home/ovais/QFormer_IQA_TTA/checkpoints/master_ablations_2026/stageB3_zero_oracle_gate.csv) |
| **Part V** | Main End-to-End Suites & 5-Seed Statistical Rigor | Pretraining factors (`P00..P3`), 6-benchmark comparison, 5-seed subsets & full splits (`42..2026`) | [stageB1_full6_main_comparison.csv](file:///home/ovais/QFormer_IQA_TTA/checkpoints/master_ablations_2026/stageB1_full6_main_comparison.csv), [summary_5seeds_full_test_mean_std.csv](file:///home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/full_test_5seed/summary_5seeds_full_test_mean_std.csv) |
| **Part VI** | Falsification & Backbone Comparisons | Paired vs Shuffled vs Random Gaussian `Desc50`, Subspace decomp, Baseline vs Upgraded | [stageB2_falsification.csv](file:///home/ovais/QFormer_IQA_TTA/checkpoints/master_ablations_2026/stageB2_falsification.csv), [final_best_of_all_v2_evaclip_3loss_metanet_2loss_tta_summary.csv](file:///home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/final_best_of_all_v2_evaclip_3loss_metanet_2loss_tta_summary.csv) |
| **Part VII** | External Baselines & `PKU-4K`/`HPDv2` Failure Study | `TTA-IQA`, `LLM-TTA`, `SSA`, `Tent+Quartile`, `True-VLM`, Consensus Loss & 5-Seed Unified | [benchmark_tta_v2_summary_1f8b7dcb.csv](file:///home/ovais/QFormer_IQA_TTA/scratch/benchmark_tta_v2_summary_1f8b7dcb.csv), [unified_solution_5seeds_summary.csv](file:///home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/pku_hpd_failure_study/unified_solution_5seeds_summary.csv) |
| **Part VIII** | Classification vs. Retrieval Embeddings (`research_cls_vs_ret/`) | Tier 1 Probes/Geometry, Tier 2 Retrieval/Controlled Sem, Tier 3 MARQ-TTA integration | [tier1_exp1_classification.csv](file:///home/ovais/QFormer_IQA_TTA/research_cls_vs_ret/results/tier1_exp1_classification.csv), [tier3_partA_marqtta_retrieval.csv](file:///home/ovais/QFormer_IQA_TTA/research_cls_vs_ret/results/tier3_partA_marqtta_retrieval.csv) |

---
## Part I — Phase 1 Foundations, Bottlenecks & Layer Tapping (`IIScIntern/` & `checkpoints/`)

### I.1 Few-Shot Cross-DB & Single-Layer Unfreeze Fine-Tuning (`IIScIntern/docs/notes/`)

Sources: [results.md](file:///home/ovais/QFormer_IQA_TTA/IIScIntern/docs/notes/results.md), [layer_ablation_results.md](file:///home/ovais/QFormer_IQA_TTA/IIScIntern/docs/notes/layer_ablation_results.md)

| Dataset | Regressor | 0% ZS SRCC/PLCC | 5% FT SRCC/PLCC | 10% FT SRCC/PLCC | 20% FT SRCC/PLCC |
| --- | --- | --- | --- | --- | --- |
| A20K | Linear (`qf`) | 0.8131 / 0.8062 | 0.8281 / 0.8819 | 0.8445 / 0.8885 | 0.8680 / 0.9058 |
| A20K | MLP (`qf_2`) | 0.8081 / 0.7957 | 0.8392 / 0.8822 | 0.8487 / 0.8904 | 0.8629 / 0.9004 |
| A3K | Linear (`qf`) | 0.8057 / 0.8202 | 0.8511 / 0.8885 | 0.8543 / 0.8964 | 0.8704 / 0.9069 |
| A3K | MLP (`qf_2`) | 0.8261 / 0.8320 | 0.8576 / 0.8993 | 0.8691 / 0.9130 | 0.8802 / 0.9183 |

- **Single-Layer Unfreezing on 20% A20K (15 epochs)** (`layer_ablation_results.md`): Unfreezing **Layer 9** gave best Test SRCC/PLCC (`0.8699 / 0.9117`), followed by **Layer 5** (`0.8687 / 0.9088`), **Layer 8** (`0.8686 / 0.9104`), and **Layer 6** (`0.8680 / 0.9093`); **Layer 0** (`0.8501 / 0.8990`) and **Layer 11** (`0.8614 / 0.9045`) were weaker.
- **Parameter-Change vs Fisher Information Matrix (FIM)**: SGD updates during 20% FT concentrated in early cross-attention `query`/`value` biases (Layers 0, 2, 4, 6), whereas Fisher sensitivity concentrated in deep `output_query.LayerNorm` (Layers 10, 11).

### I.2 Early Semantic Manifold Attraction (Prototype Density × TTA Steps × K)

Source: [semantic_manifold_attraction.md](file:///home/ovais/QFormer_IQA_TTA/IIScIntern/docs/notes/semantic_manifold_attraction.md) (Dual-branch `qformer+cosine` checkpoint)

| Dataset | Config (`Density, Steps, K`) | ZS SRCC / PLCC | TTA SRCC / PLCC | Gain SRCC / PLCC |
| --- | --- | --- | --- | --- |
| AGIQA-3K | Best SRCC (`3000, 7, 5`) | 0.7994 / 0.8036 | 0.8235 / 0.8466 | +0.0241 / +0.0430 |
| AGIQA-3K | Best PLCC (`7000, 7, 7`) | 0.7994 / 0.8036 | 0.8226 / 0.8479 | +0.0232 / +0.0443 |
| A20K | Best SRCC (`5000, 5, 7`) | 0.8025 / 0.7823 | 0.8083 / 0.8016 | +0.0058 / +0.0193 |
| A20K | Best PLCC (`3000, 7, 7`) | 0.8025 / 0.7823 | 0.8068 / 0.8055 | +0.0043 / +0.0232 |
| Q-Eval (1,000) | Desc-Only (`3000, 3, 5`) | 0.3950 / 0.3191 | 0.4120 / 0.3293 | +0.0170 / +0.0102 |
| AGHI-QA (800) | Best SRCC (`5000, 5, 5`) | 0.5778 / 0.5592 | 0.5988 / 0.5828 | +0.0210 / +0.0236 |

### I.3 Zero-Leakage Patch-Masking Causal Validation

Source: [ablation_validation_report.md](file:///home/ovais/QFormer_IQA_TTA/IIScIntern/analysis/ablation_validation_report.md)

- **Mask Leakage Sanity Check**: Swapping pixel content inside masked patch #128 changed output features by **`0.000000`** vs `0.757754` unmasked (**Leakage ratio = `0.0000`**).
- **Synthetic Severity Sweep (Blur `k=1..15` on 14×14 patch)**: `Spearman(severity, |Δ score|) = 0.762` ($p=0.028$); raw `||feat_diff||` had weaker ρ = `0.500`.
- **Distorted vs Clean Patch Control (`k=15` blur on #136 vs clean #50)**: Score delta ratio = **`34.96×`** (`-0.0008` vs `+0.0000`), whereas feature norm ratio was only `1.19×`.

### I.4 Bottleneck Representation (`Raw 1024D` vs `VAE-50` vs `Linear AE-50 / SAE-50`) & Head Architecture

Sources: [vae_vs_ae_recon.csv](file:///home/ovais/QFormer_IQA_TTA/checkpoints/eval_results/vae_vs_ae_recon.csv), [raw1024_benchmark_results.json](file:///home/ovais/QFormer_IQA_TTA/training/pretrain/4desc_variants/raw1024_benchmark_results.json), [vae50_benchmark_results.json](file:///home/ovais/QFormer_IQA_TTA/training/pretrain/4desc_variants/vae50_benchmark_results.json), [simplelinear_benchmark_results.json](file:///home/ovais/QFormer_IQA_TTA/training/pretrain/4desc_variants/simplelinear_benchmark_results.json)

**Reconstruction MSE (`VAE-50` vs `AE-50` on 1024D EVA-CLIP aspects):**

| Category | VAE Recon MSE | AE (Linear50) Recon MSE |
| --- | --- | --- |
| technical | 0.000584 | 0.000221 |
| aesthetics | 0.000548 | 0.000157 |
| naturalness | 0.000645 | 0.000261 |
| defects | 0.000650 | 0.000282 |

- **`Raw1024` vs `Linear50` Layer-10 Multi-Run LOO/TTA Summary** (`checkpoints/raw1024_5x_eval` n=3 vs `checkpoints/linear50_3x_eval` n=3 & `linear50_desc_itc_ret` n=1):
  - `raw1024_5x` (n=3): `A20K` `0.7500±0.0004 -> 0.7548±0.0004 (+0.0048)`, `AGHI-QA` `0.5312 -> 0.5297 (-0.0014)`, `EvalMI` `0.8794 -> 0.8761 (-0.0034)`, `Q-Eval` `0.3237 -> 0.3232 (-0.0005)`.
  - `linear50_3x` (n=3): `A20K` `0.7369 -> 0.7467 (+0.0099)`, `AGHI-QA` `0.5247 -> 0.4957 (-0.0289)`, `EvalMI` `0.8649 -> 0.8584 (-0.0065)`, `Q-Eval` `0.3886 -> 0.4017 (+0.0130)`.
  - `linear50_desc_itc_ret` (n=1): `AGHI-QA` `0.5111 -> 0.5265 (+0.0154)`, `A20K` `0.7317 -> 0.7371 (+0.0054)`, `Q-Eval` `0.3839 -> 0.4133 (+0.0294)`, `EvalMI` `0.8649 -> 0.8234 (-0.0415)`.
- **Aspect Probe Benchmarks**: `raw1024` L4 (`best_srcc=0.8735157061480436`, `Q-Eval=0.13551004893000018`, `A20K=0.002535754285426704`, `AGHI-QA=0.5356559697749528`); `vae50` L4 (`best_srcc=0.854880888140238`, `Q-Eval=0.04731746079244598`, `A20K=-0.026761363805931502`, `AGHI-QA=0.5200644532257082`); `vae50` L6 (`best_srcc=0.852807548590341`, `Q-Eval=0.04493478139934939`, `A20K=-0.025958793474933996`, `AGHI-QA=0.4979800124687695`).
- **`SimpleLinear` (mean pool without MHA, `simplelinear_benchmark_results.json`) EvalMI-Test SRCC**: L2=`0.8787`, L4=`0.8752`, L6=`0.8756`, L8=`0.8700`, L10=`0.8800`, L12=`0.8734`.

### I.5 6-Layer Intermediate Tap Depth × Dual-Loss TTA (`L = 2, 4, 6, 8, 10, 12`, Seeds 42 & 123)

Sources: [final_results.md](file:///home/ovais/QFormer_IQA_TTA/IIScIntern/tta/final_results.md), [seed123_results.md](file:///home/ovais/QFormer_IQA_TTA/IIScIntern/tta/seed123_results.md)

| Layer (Seed 42) | EvalMI-Test (ZS -> TTA) | A20K 1320 (ZS -> TTA) | AGHI-QA 800 (ZS -> TTA) | Q-Eval 500 (ZS -> TTA) |
| --- | --- | --- | --- | --- |
| Plain Baseline (No 4-Desc) | 0.8787 -> 0.8787 (`+0.0000`) | 0.7366 -> 0.7366 (`+0.0000`) | 0.5122 -> 0.5122 (`+0.0000`) | 0.3543 -> 0.3543 (`+0.0000`) |
| L4 (`4desc_attnpool`) | 0.8794 -> — | **0.7577 -> 0.7653** (`+0.0076`) | **0.5604 -> 0.5651** (`+0.0047`) | 0.3821 -> — |
| L6 (`4desc_attnpool`) | 0.8787 -> — | 0.7539 -> 0.7607 (`+0.0068`) | 0.5346 -> 0.5390 (`+0.0044`) | 0.3614 -> 0.3681 (`+0.0067`) |
| L8 (`4desc_attnpool`) | **0.8811 -> 0.8789** | 0.7588 -> 0.7516 (`-0.0072`) | 0.5345 -> 0.5218 | 0.3765 -> — |
| L10 (`4desc_attnpool`) | 0.8649 -> 0.8581 | 0.7437 -> 0.7475 | 0.5123 -> 0.5317 (`+0.0194`) | **0.3895 -> 0.4027** (`+0.0132`) |
| L12 (`4desc_attnpool`) | 0.8734 -> — | 0.7373 -> 0.7489 (`+0.0116`) | 0.5640 -> 0.5567 | 0.3789 -> 0.3784 |

- **Seed 123 Replication (`seed123_results.md`)**: `L4 AGHI`: `0.5602 -> 0.5647`; `L4 A20K`: `0.7577 -> 0.7654`; `L10 Q-Eval`: `0.3895 -> 0.4024`; `L8 EvalMI`: `0.8811 -> 0.8790`.
- **Baseline ITC-Only Control**: Running pure $\mathcal{L}_{\mathrm{ITC}}$ on the plain Q-Former produced **exactly `0.0000` change** across all datasets.

### I.6 Split-Layer vs Inverse-Split-Layer (`L4 + L10`) Zero-Shot & 5-Step TTA

Sources: [split_l4_l10_zero_shot_comparison.csv](file:///home/ovais/QFormer_IQA_TTA/checkpoints/linear50_attnpool_split_l4_l10_seed42/split_l4_l10_zero_shot_comparison.csv), [inverse_split_l4_l10_zero_shot_comparison.csv](file:///home/ovais/QFormer_IQA_TTA/checkpoints/linear50_attnpool_inverse_split_l4_l10_seed42/inverse_split_l4_l10_zero_shot_comparison.csv), [inverse_split_l4_l10_tta_5step_with_retrieval.csv](file:///home/ovais/QFormer_IQA_TTA/checkpoints/linear50_attnpool_inverse_split_l4_l10_seed42/inverse_split_l4_l10_tta_5step_with_retrieval.csv)

| Dataset | Baseline No4Desc | L4 All-4 ZS | L10 All-4 ZS | Split L4(Aes,Nat)+L10(Tech,Def) | InvSplit L4(Tech,Def)+L10(Aes,Nat) |
| --- | --- | --- | --- | --- | --- |
| EvalMI-Val (8,051) | 0.875 | 0.8794 | 0.8778 | 0.8741 | 0.8751 |
| AGHI-QA (800) | 0.5122 | 0.5604 | 0.4932 | 0.5206 | 0.5384 |
| AGIQA-20K (1,320) | 0.7366 | 0.7577 | 0.7538 | 0.7544 | 0.7591 |
| Q-Eval (500) | 0.3543 | 0.3821 | 0.3895 | 0.3633 | 0.3817 |

**5-Step `MSE+ITC+Ret` vs `Cos+ITC+Ret` TTA on Split vs Inverse-Split:**

| Routing | Dataset | ZS SRCC | MSE+ITC+Ret SRCC (Delta) | Cos+ITC+Ret SRCC (Delta) |
| --- | --- | --- | --- | --- |
| Split (L4:Aes,Nat / L10:Tech,Def) | AGHI-QA (800) | 0.5206 | 0.5207 (0.0002) | 0.5314 (0.0108) |
| Split (L4:Aes,Nat / L10:Tech,Def) | AGIQA-20K (1,320) | 0.7544 | 0.7559 (0.0015) | 0.7577 (0.0033) |
| Split (L4:Aes,Nat / L10:Tech,Def) | Q-Eval (500) | 0.3633 | 0.3603 (-0.0031) | 0.3598 (-0.0036) |
| InvSplit (L4:Tech,Def / L10:Aes,Nat) | AGHI-QA (800) | 0.5384 | 0.5398 (0.0014) | 0.5519 (0.0135) |
| InvSplit (L4:Tech,Def / L10:Aes,Nat) | AGIQA-20K (1,320) | 0.7591 | 0.7601 (0.0011) | 0.7609 (0.0018) |
| InvSplit (L4:Tech,Def / L10:Aes,Nat) | Q-Eval (500) | 0.3817 | 0.3811 (-0.0006) | 0.3812 (-0.0005) |


---
## Part II — Representation Engineering (`SAE` Dim, Query-Aware, `Align128`, `Zero-CoT`, `Council-5`, L8/L9, LoRA-2B)

### II.1 Supervised AE (`SAE`) Latent Dimension Sweep (`16D` to `256D`)

Source: [partA_sae_dimension_sweep.csv](file:///home/ovais/QFormer_IQA_TTA/checkpoints/master_ablations_2026/query_bottleneck_and_sae_dim/partA_sae_dimension_sweep.csv)

| Variant | Dim | Cone Cos | Dataset | Standalone 4D | Stage1 Ymg4 | Stage1 Yprior | Pure S15 (Gain) | Split Pure (Gain) | Split Blend |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 00_Saved_SAE50_Reference | 50 | 0.9372 | EvalMI-Val (400) | 0.434 | 0.5525 | 0.696 | 0.8727 (-0.0018) | 0.8717 (-0.0028) | 0.8717 |
| 00_Saved_SAE50_Reference | 50 | 0.9372 | AGHI-QA (800) | 0.2657 | 0.2896 | 0.5046 | 0.5366 (0.0113) | 0.544 (0.0187) | 0.5722 |
| 00_Saved_SAE50_Reference | 50 | 0.9372 | AGIQA-20K (1320) | 0.4729 | 0.4669 | 0.6104 | 0.765 (0.0041) | 0.7647 (0.0038) | 0.7712 |
| 00_Saved_SAE50_Reference | 50 | 0.9372 | Q-Eval (1000) | 0.1783 | 0.1866 | 0.2522 | 0.3414 (0.003) | 0.3424 (0.004) | 0.3541 |
| SAE_d008_LinearAE | 8 | 0.7152 | EvalMI-Val (400) | 0.3104 | 0.4109 | 0.6897 | 0.874 (-0.0005) | 0.874 (-0.0005) | 0.874 |
| SAE_d008_LinearAE | 8 | 0.7152 | AGHI-QA (800) | 0.2698 | 0.2801 | 0.4868 | 0.5267 (0.0013) | 0.529 (0.0037) | 0.5547 |
| SAE_d008_LinearAE | 8 | 0.7152 | AGIQA-20K (1320) | 0.3886 | 0.4231 | 0.5891 | 0.7608 (-0.0) | 0.7603 (-0.0006) | 0.7667 |
| SAE_d008_LinearAE | 8 | 0.7152 | Q-Eval (1000) | 0.2238 | 0.2567 | 0.2504 | 0.3353 (-0.0031) | 0.3352 (-0.0032) | 0.3484 |
| SAE_d016_LinearAE | 16 | 0.6626 | EvalMI-Val (400) | 0.384 | 0.4712 | 0.6983 | 0.8741 (-0.0004) | 0.8741 (-0.0004) | 0.8741 |
| SAE_d016_LinearAE | 16 | 0.6626 | AGHI-QA (800) | 0.2877 | 0.3107 | 0.485 | 0.5279 (0.0026) | 0.53 (0.0047) | 0.5551 |
| SAE_d016_LinearAE | 16 | 0.6626 | AGIQA-20K (1320) | 0.3961 | 0.4025 | 0.5816 | 0.7608 (-0.0) | 0.7605 (-0.0004) | 0.7662 |
| SAE_d016_LinearAE | 16 | 0.6626 | Q-Eval (1000) | 0.2004 | 0.2329 | 0.2395 | 0.337 (-0.0015) | 0.3374 (-0.001) | 0.3485 |
| SAE_d032_LinearAE | 32 | 0.6812 | EvalMI-Val (400) | 0.4228 | 0.517 | 0.6915 | 0.8748 (0.0003) | 0.8747 (0.0001) | 0.8747 |
| SAE_d032_LinearAE | 32 | 0.6812 | AGHI-QA (800) | 0.3049 | 0.3646 | 0.4806 | 0.5276 (0.0023) | 0.5308 (0.0055) | 0.5565 |
| SAE_d032_LinearAE | 32 | 0.6812 | AGIQA-20K (1320) | 0.4337 | 0.4825 | 0.5774 | 0.7602 (-0.0007) | 0.7592 (-0.0017) | 0.7653 |
| SAE_d032_LinearAE | 32 | 0.6812 | Q-Eval (1000) | 0.1712 | 0.2439 | 0.2295 | 0.3347 (-0.0038) | 0.3356 (-0.0029) | 0.3456 |
| SAE_d050_LinearAE | 50 | 0.679 | EvalMI-Val (400) | 0.4632 | 0.5623 | 0.6879 | 0.8757 (0.0011) | 0.8756 (0.0011) | 0.8756 |
| SAE_d050_LinearAE | 50 | 0.679 | AGHI-QA (800) | 0.3206 | 0.3691 | 0.4805 | 0.5275 (0.0022) | 0.5326 (0.0073) | 0.5578 |
| SAE_d050_LinearAE | 50 | 0.679 | AGIQA-20K (1320) | 0.4603 | 0.5172 | 0.5763 | 0.7612 (0.0003) | 0.7599 (-0.001) | 0.7657 |
| SAE_d050_LinearAE | 50 | 0.679 | Q-Eval (1000) | 0.1981 | 0.2533 | 0.2251 | 0.3361 (-0.0024) | 0.3375 (-0.0009) | 0.3467 |
| SAE_d064_LinearAE | 64 | 0.6688 | EvalMI-Val (400) | 0.4497 | 0.7286 | 0.6858 | 0.8722 (-0.0023) | 0.8721 (-0.0024) | 0.8721 |
| SAE_d064_LinearAE | 64 | 0.6688 | AGHI-QA (800) | 0.3335 | 0.456 | 0.4752 | 0.5276 (0.0023) | 0.5328 (0.0075) | 0.5575 |
| SAE_d064_LinearAE | 64 | 0.6688 | AGIQA-20K (1320) | 0.5052 | 0.6825 | 0.572 | 0.7606 (-0.0003) | 0.7594 (-0.0014) | 0.7658 |
| SAE_d064_LinearAE | 64 | 0.6688 | Q-Eval (1000) | 0.2212 | 0.2937 | 0.2175 | 0.3327 (-0.0057) | 0.3336 (-0.0049) | 0.3427 |
| SAE_d128_LinearAE | 128 | 0.7082 | EvalMI-Val (400) | 0.4771 | 0.785 | 0.6857 | 0.8744 (-0.0002) | 0.8739 (-0.0006) | 0.8739 |
| SAE_d128_LinearAE | 128 | 0.7082 | AGHI-QA (800) | 0.2816 | 0.4536 | 0.4735 | 0.5285 (0.0032) | 0.5368 (0.0115) | 0.5603 |
| SAE_d128_LinearAE | 128 | 0.7082 | AGIQA-20K (1320) | 0.4865 | 0.7011 | 0.5698 | 0.7602 (-0.0006) | 0.7588 (-0.0021) | 0.7646 |
| SAE_d128_LinearAE | 128 | 0.7082 | Q-Eval (1000) | 0.1786 | 0.2659 | 0.2147 | 0.3344 (-0.0041) | 0.3344 (-0.004) | 0.3432 |
| SAE_d256_LinearAE | 256 | 0.773 | EvalMI-Val (400) | 0.472 | 0.771 | 0.6843 | 0.8732 (-0.0013) | 0.8724 (-0.0022) | 0.8724 |
| SAE_d256_LinearAE | 256 | 0.773 | AGHI-QA (800) | 0.308 | 0.4469 | 0.4723 | 0.5316 (0.0063) | 0.5488 (0.0235) | 0.571 |
| SAE_d256_LinearAE | 256 | 0.773 | AGIQA-20K (1320) | 0.4927 | 0.7053 | 0.5687 | 0.7596 (-0.0012) | 0.7562 (-0.0047) | 0.7623 |
| SAE_d256_LinearAE | 256 | 0.773 | Q-Eval (1000) | 0.1984 | 0.2697 | 0.2141 | 0.3351 (-0.0034) | 0.3374 (-0.001) | 0.3459 |
| SAE_d512_LinearAE | 512 | 0.8186 | EvalMI-Val (400) | 0.476 | 0.756 | 0.6848 | 0.8743 (-0.0002) | 0.8726 (-0.0019) | 0.8726 |
| SAE_d512_LinearAE | 512 | 0.8186 | AGHI-QA (800) | 0.2722 | 0.4201 | 0.4733 | 0.5332 (0.0079) | 0.5497 (0.0244) | 0.5724 |
| SAE_d512_LinearAE | 512 | 0.8186 | AGIQA-20K (1320) | 0.4848 | 0.6883 | 0.5703 | 0.7611 (0.0003) | 0.7558 (-0.005) | 0.7617 |
| SAE_d512_LinearAE | 512 | 0.8186 | Q-Eval (1000) | 0.1789 | 0.2535 | 0.2147 | 0.3371 (-0.0013) | 0.3411 (0.0026) | 0.3495 |
| SAE_d1024_RawEVACLIP | 1024 | 0.3668 | EvalMI-Val (400) | 0.4669 | 0.7336 | 0.6864 | 0.8731 (-0.0015) | 0.8735 (-0.001) | 0.8735 |
| SAE_d1024_RawEVACLIP | 1024 | 0.3668 | AGHI-QA (800) | 0.323 | 0.444 | 0.4756 | 0.5297 (0.0044) | 0.5337 (0.0084) | 0.5585 |
| SAE_d1024_RawEVACLIP | 1024 | 0.3668 | AGIQA-20K (1320) | 0.4752 | 0.6714 | 0.5715 | 0.7609 (0.0) | 0.7588 (-0.002) | 0.7651 |
| SAE_d1024_RawEVACLIP | 1024 | 0.3668 | Q-Eval (1000) | 0.226 | 0.2999 | 0.2181 | 0.3361 (-0.0024) | 0.3369 (-0.0016) | 0.3462 |

### II.2 Query-Aware Pooling / Attention & End-to-End Joint Q-Former Verification

Sources: [partB_query_aware_methods_comparison.csv](file:///home/ovais/QFormer_IQA_TTA/checkpoints/master_ablations_2026/query_bottleneck_and_sae_dim/partB_query_aware_methods_comparison.csv), [partC_end_to_end_joint_qformer_verification.csv](file:///home/ovais/QFormer_IQA_TTA/checkpoints/master_ablations_2026/query_bottleneck_and_sae_dim/partC_end_to_end_joint_qformer_verification.csv)

| Variant | Family (Dim) | Dataset | Standalone 4D | Ymg4 / Yprior | Pure S15 (Gain) | Split Pure (Gain) | Split Blend |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SAE_d050_LinearAE | LinearSAE (50) | EvalMI-Val (400) | 0.4632 | 0.5623 / 0.6879 | 0.8757 (0.0011) | 0.8756 (0.0011) | 0.8756 |
| SAE_d050_LinearAE | LinearSAE (50) | AGHI-QA (800) | 0.3206 | 0.3691 / 0.4805 | 0.5275 (0.0022) | 0.5326 (0.0073) | 0.5578 |
| SAE_d050_LinearAE | LinearSAE (50) | AGIQA-20K (1320) | 0.4603 | 0.5172 / 0.5763 | 0.7612 (0.0003) | 0.7599 (-0.001) | 0.7657 |
| SAE_d050_LinearAE | LinearSAE (50) | Q-Eval (1000) | 0.1981 | 0.2533 / 0.2251 | 0.3361 (-0.0024) | 0.3375 (-0.0009) | 0.3467 |
| M1_SAE_Plus_d050 | sae_plus (50) | EvalMI-Val (400) | 0.4607 | 0.6565 / 0.6881 | 0.874 (-0.0006) | 0.8738 (-0.0008) | 0.8738 |
| M1_SAE_Plus_d050 | sae_plus (50) | AGHI-QA (800) | 0.3279 | 0.4225 / 0.4782 | 0.5222 (-0.0031) | 0.5246 (-0.0007) | 0.5517 |
| M1_SAE_Plus_d050 | sae_plus (50) | AGIQA-20K (1320) | 0.4657 | 0.5899 / 0.5752 | 0.7592 (-0.0017) | 0.7589 (-0.0019) | 0.7656 |
| M1_SAE_Plus_d050 | sae_plus (50) | Q-Eval (1000) | 0.2177 | 0.295 / 0.2212 | 0.3341 (-0.0044) | 0.3345 (-0.0039) | 0.3434 |
| M2_Q_IB_d050 | q_ib (50) | EvalMI-Val (400) | 0.4997 | 0.5949 / 0.694 | 0.8742 (-0.0003) | 0.874 (-0.0006) | 0.874 |
| M2_Q_IB_d050 | q_ib (50) | AGHI-QA (800) | 0.3162 | 0.3934 / 0.4892 | 0.5262 (0.0009) | 0.527 (0.0017) | 0.5544 |
| M2_Q_IB_d050 | q_ib (50) | AGIQA-20K (1320) | 0.502 | 0.5723 / 0.5947 | 0.7616 (0.0007) | 0.7612 (0.0003) | 0.7687 |
| M2_Q_IB_d050 | q_ib (50) | Q-Eval (1000) | 0.2413 | 0.2992 / 0.2378 | 0.3379 (-0.0006) | 0.339 (0.0006) | 0.3491 |
| M3_Q_Slot_d050 | q_slot (50) | EvalMI-Val (400) | 0.526 | 0.637 / 0.6906 | 0.8745 (-0.0001) | 0.8744 (-0.0002) | 0.8744 |
| M3_Q_Slot_d050 | q_slot (50) | AGHI-QA (800) | 0.3322 | 0.4028 / 0.4825 | 0.5297 (0.0044) | 0.5298 (0.0045) | 0.556 |
| M3_Q_Slot_d050 | q_slot (50) | AGIQA-20K (1320) | 0.4933 | 0.5957 / 0.5826 | 0.7607 (-0.0002) | 0.7604 (-0.0005) | 0.7673 |
| M3_Q_Slot_d050 | q_slot (50) | Q-Eval (1000) | 0.2334 | 0.2945 / 0.227 | 0.3389 (0.0005) | 0.3389 (0.0004) | 0.3488 |
| M4_Q_Res_d050 | q_res (50) | EvalMI-Val (400) | 0.5049 | 0.5978 / 0.6941 | 0.8736 (-0.0009) | 0.8739 (-0.0006) | 0.8739 |
| M4_Q_Res_d050 | q_res (50) | AGHI-QA (800) | 0.3172 | 0.4056 / 0.4889 | 0.5254 (0.0001) | 0.5263 (0.001) | 0.5528 |
| M4_Q_Res_d050 | q_res (50) | AGIQA-20K (1320) | 0.4993 | 0.5711 / 0.5939 | 0.7602 (-0.0007) | 0.7598 (-0.0011) | 0.767 |
| M4_Q_Res_d050 | q_res (50) | Q-Eval (1000) | 0.2453 | 0.3019 / 0.238 | 0.3352 (-0.0032) | 0.3356 (-0.0028) | 0.3466 |
| M5_Q_Hybrid_d050 | q_hybrid (50) | EvalMI-Val (400) | 0.4959 | 0.5922 / 0.6944 | 0.8743 (-0.0002) | 0.8743 (-0.0003) | 0.8743 |
| M5_Q_Hybrid_d050 | q_hybrid (50) | AGHI-QA (800) | 0.3086 | 0.3852 / 0.4882 | 0.524 (-0.0013) | 0.5249 (-0.0004) | 0.5522 |
| M5_Q_Hybrid_d050 | q_hybrid (50) | AGIQA-20K (1320) | 0.5013 | 0.57 / 0.5937 | 0.7606 (-0.0003) | 0.7605 (-0.0004) | 0.7674 |
| M5_Q_Hybrid_d050 | q_hybrid (50) | Q-Eval (1000) | 0.2175 | 0.2801 / 0.2358 | 0.3352 (-0.0033) | 0.3352 (-0.0033) | 0.3454 |
| BestQB_q_ib_d016 | q_ib (16) | EvalMI-Val (400) | 0.4484 | 0.5798 / 0.6913 | 0.8741 (-0.0004) | 0.874 (-0.0005) | 0.874 |
| BestQB_q_ib_d016 | q_ib (16) | AGHI-QA (800) | 0.3098 | 0.4187 / 0.4873 | 0.5283 (0.003) | 0.5289 (0.0036) | 0.5557 |
| BestQB_q_ib_d016 | q_ib (16) | AGIQA-20K (1320) | 0.4583 | 0.5709 / 0.588 | 0.7591 (-0.0018) | 0.7587 (-0.0021) | 0.7662 |
| BestQB_q_ib_d016 | q_ib (16) | Q-Eval (1000) | 0.1949 | 0.2909 / 0.2342 | 0.3366 (-0.0018) | 0.3372 (-0.0013) | 0.3465 |
| BestQB_q_ib_d032 | q_ib (32) | EvalMI-Val (400) | 0.5025 | 0.6401 / 0.6931 | 0.8743 (-0.0002) | 0.8743 (-0.0002) | 0.8743 |
| BestQB_q_ib_d032 | q_ib (32) | AGHI-QA (800) | 0.3157 | 0.4198 / 0.4863 | 0.5284 (0.0031) | 0.5291 (0.0038) | 0.5553 |
| BestQB_q_ib_d032 | q_ib (32) | AGIQA-20K (1320) | 0.5005 | 0.6017 / 0.5878 | 0.7609 (0.0001) | 0.7606 (-0.0002) | 0.7677 |
| BestQB_q_ib_d032 | q_ib (32) | Q-Eval (1000) | 0.2367 | 0.3134 / 0.233 | 0.3383 (-0.0002) | 0.3382 (-0.0002) | 0.3475 |
| BestQB_q_ib_d064 | q_ib (64) | EvalMI-Val (400) | 0.4913 | 0.6057 / 0.6926 | 0.8741 (-0.0004) | 0.8741 (-0.0004) | 0.8741 |
| BestQB_q_ib_d064 | q_ib (64) | AGHI-QA (800) | 0.3418 | 0.4177 / 0.4877 | 0.5298 (0.0045) | 0.5307 (0.0054) | 0.5572 |
| BestQB_q_ib_d064 | q_ib (64) | AGIQA-20K (1320) | 0.4973 | 0.5778 / 0.5879 | 0.7593 (-0.0016) | 0.7588 (-0.002) | 0.7662 |
| BestQB_q_ib_d064 | q_ib (64) | Q-Eval (1000) | 0.2363 | 0.3033 / 0.2333 | 0.3383 (-0.0001) | 0.3384 (-0.0001) | 0.3485 |
| BestQB_q_ib_d128 | q_ib (128) | EvalMI-Val (400) | 0.4998 | 0.5845 / 0.6962 | 0.873 (-0.0015) | 0.8731 (-0.0014) | 0.8731 |
| BestQB_q_ib_d128 | q_ib (128) | AGHI-QA (800) | 0.3244 | 0.3861 / 0.4917 | 0.5269 (0.0016) | 0.5278 (0.0025) | 0.5542 |
| BestQB_q_ib_d128 | q_ib (128) | AGIQA-20K (1320) | 0.5064 | 0.5742 / 0.5974 | 0.761 (0.0001) | 0.7606 (-0.0003) | 0.7678 |
| BestQB_q_ib_d128 | q_ib (128) | Q-Eval (1000) | 0.2298 | 0.3047 / 0.2412 | 0.3366 (-0.0019) | 0.337 (-0.0014) | 0.3476 |
| BestQB_q_ib_d256 | q_ib (256) | EvalMI-Val (400) | 0.5017 | 0.5537 / 0.6998 | 0.8745 (0.0) | 0.8741 (-0.0005) | 0.8741 |
| BestQB_q_ib_d256 | q_ib (256) | AGHI-QA (800) | 0.3199 | 0.3674 / 0.4953 | 0.525 (-0.0003) | 0.5265 (0.0012) | 0.5544 |
| BestQB_q_ib_d256 | q_ib (256) | AGIQA-20K (1320) | 0.5108 | 0.556 / 0.6076 | 0.7606 (-0.0003) | 0.7602 (-0.0007) | 0.7682 |
| BestQB_q_ib_d256 | q_ib (256) | Q-Eval (1000) | 0.2197 | 0.2929 / 0.2485 | 0.3377 (-0.0007) | 0.338 (-0.0004) | 0.3499 |

**End-to-End Joint Q-Former Verification (`partC_end_to_end_joint_qformer_verification.csv`):**

| Joint Model | Dataset (Metric) | ZS | Stage1 Yprior | Pure S20 (Gain) | Split Pure | Split Blend (Total Gain) |
| --- | --- | --- | --- | --- | --- | --- |
| 1_Joint_LinearSAE_d050 (Baseline) | EvalMI-Val (400) (SRCC) | 0.8741 | 0.6824 | 0.8741 (0.0) | 0.8737 | 0.8737 (-0.0004) |
| 1_Joint_LinearSAE_d050 (Baseline) | AGHI-QA (800) (SRCC) | 0.5217 | 0.4694 | 0.5287 (0.007) | 0.5405 | 0.5625 (0.0408) |
| 1_Joint_LinearSAE_d050 (Baseline) | AGIQA-20K (1320) (SRCC) | 0.7555 | 0.5749 | 0.7535 (-0.002) | 0.7506 | 0.7572 (0.0017) |
| 1_Joint_LinearSAE_d050 (Baseline) | Q-Eval (1000) (SRCC) | 0.3326 | 0.2192 | 0.3303 (-0.0023) | 0.3317 | 0.3399 (0.0074) |
| 1_Joint_LinearSAE_d050 (Baseline) | HPDv2 (7725 pairs) (PairAcc%) | 77.61 | 67.83 | 77.45 (-0.16) | 77.54 | 76.75 (-0.85) |
| 2_Joint_LinearSAE_d064 (Best SAE Dim) | EvalMI-Val (400) (SRCC) | 0.8741 | 0.6794 | 0.8724 (-0.0017) | 0.8708 | 0.8708 (-0.0033) |
| 2_Joint_LinearSAE_d064 (Best SAE Dim) | AGHI-QA (800) (SRCC) | 0.5217 | 0.4623 | 0.528 (0.0063) | 0.5426 | 0.5636 (0.0419) |
| 2_Joint_LinearSAE_d064 (Best SAE Dim) | AGIQA-20K (1320) (SRCC) | 0.7555 | 0.5699 | 0.755 (-0.0005) | 0.7522 | 0.7586 (0.003) |
| 2_Joint_LinearSAE_d064 (Best SAE Dim) | Q-Eval (1000) (SRCC) | 0.3326 | 0.2126 | 0.3251 (-0.0075) | 0.3265 | 0.3349 (0.0023) |
| 2_Joint_LinearSAE_d064 (Best SAE Dim) | HPDv2 (7725 pairs) (PairAcc%) | 77.61 | 67.59 | 77.49 (-0.12) | 77.54 | 76.83 (-0.78) |
| 2b_Joint_q_ib_d050 (Same Dim=50) | EvalMI-Val (400) (SRCC) | 0.8741 | 0.6909 | 0.873 (-0.0011) | 0.8733 | 0.8733 (-0.0008) |
| 2b_Joint_q_ib_d050 (Same Dim=50) | AGHI-QA (800) (SRCC) | 0.5217 | 0.4791 | 0.5334 (0.0117) | 0.5365 | 0.5591 (0.0374) |
| 2b_Joint_q_ib_d050 (Same Dim=50) | AGIQA-20K (1320) (SRCC) | 0.7555 | 0.5946 | 0.7539 (-0.0016) | 0.7526 | 0.7608 (0.0053) |
| 2b_Joint_q_ib_d050 (Same Dim=50) | Q-Eval (1000) (SRCC) | 0.3326 | 0.2335 | 0.3311 (-0.0015) | 0.3315 | 0.3414 (0.0088) |
| 2b_Joint_q_ib_d050 (Same Dim=50) | HPDv2 (7725 pairs) (PairAcc%) | 77.61 | 68.56 | 77.58 (-0.03) | 77.57 | 76.76 (-0.84) |
| 3_Joint_q_ib_d064 (Best Query-Aware) | EvalMI-Val (400) (SRCC) | 0.8741 | 0.6859 | 0.8734 (-0.0007) | 0.8731 | 0.8731 (-0.001) |
| 3_Joint_q_ib_d064 (Best Query-Aware) | AGHI-QA (800) (SRCC) | 0.5217 | 0.4745 | 0.5321 (0.0104) | 0.5342 | 0.5576 (0.0359) |
| 3_Joint_q_ib_d064 (Best Query-Aware) | AGIQA-20K (1320) (SRCC) | 0.7555 | 0.5856 | 0.7549 (-0.0006) | 0.7537 | 0.7616 (0.006) |
| 3_Joint_q_ib_d064 (Best Query-Aware) | Q-Eval (1000) (SRCC) | 0.3326 | 0.2258 | 0.3309 (-0.0016) | 0.3319 | 0.3416 (0.009) |
| 3_Joint_q_ib_d064 (Best Query-Aware) | HPDv2 (7725 pairs) (PairAcc%) | 77.61 | 68.39 | 77.71 (0.1) | 77.66 | 76.76 (-0.84) |

### II.3 Standalone `AlignHead128` & `PromptAttn128` OOD-800 Ablations

Sources: [part1_alignhead128_summary.csv](file:///home/ovais/QFormer_IQA_TTA/checkpoints/master_ablations_2026/l10_alignhead128_ood800/part1_alignhead128_summary.csv), [part1_prompt_attn128_summary.csv](file:///home/ovais/QFormer_IQA_TTA/checkpoints/master_ablations_2026/prompt_attn128_ood800/part1_prompt_attn128_summary.csv)

| Condition | Dataset | ZS SRCC | BS16 S5 (Gain) | BS16 Best@Step | BS1 S5 (Gain) | BS1 Best@Step |
| --- | --- | --- | --- | --- | --- | --- |
| C0_ZeroShot | ID-ZeroCoT-Val (1000) | 0.8673 | 0.8673 (0.0) | 0.8673@0 | 0.8673 (0.0) | 0.8673@0 |
| C0_ZeroShot | AGHI-QA (800) | 0.491 | 0.491 (0.0) | 0.491@0 | 0.491 (0.0) | 0.491@0 |
| C0_ZeroShot | AGIQA-20K (800) | 0.737 | 0.737 (0.0) | 0.737@0 | 0.737 (0.0) | 0.737@0 |
| C0_ZeroShot | Q-Eval (800) | 0.3969 | 0.3969 (0.0) | 0.3969@0 | 0.3969 (0.0) | 0.3969@0 |
| C1_Pure_L10_Desc | ID-ZeroCoT-Val (1000) | 0.8673 | 0.8676 (0.0003) | 0.8677@10 | 0.8681 (0.0008) | 0.8681@5 |
| C1_Pure_L10_Desc | AGHI-QA (800) | 0.491 | 0.4911 (0.0001) | 0.4918@15 | 0.4883 (-0.0027) | 0.4903@1 |
| C1_Pure_L10_Desc | AGIQA-20K (800) | 0.737 | 0.7382 (0.0012) | 0.7382@5 | 0.7388 (0.0018) | 0.739@10 |
| C1_Pure_L10_Desc | Q-Eval (800) | 0.3969 | 0.3955 (-0.0013) | 0.3964@1 | 0.393 (-0.0039) | 0.3962@1 |
| C2_Pure_Align_Direct | ID-ZeroCoT-Val (1000) | 0.8673 | 0.8664 (-0.0009) | 0.8671@1 | 0.865 (-0.0023) | 0.8669@1 |
| C2_Pure_Align_Direct | AGHI-QA (800) | 0.491 | 0.4916 (0.0006) | 0.4917@3 | 0.4909 (-0.0001) | 0.4917@3 |
| C2_Pure_Align_Direct | AGIQA-20K (800) | 0.737 | 0.7357 (-0.0012) | 0.7371@1 | 0.7345 (-0.0025) | 0.7366@1 |
| C2_Pure_Align_Direct | Q-Eval (800) | 0.3969 | 0.3985 (0.0017) | 0.4012@15 | 0.4015 (0.0046) | 0.4101@15 |
| C3_Pure_Align_Consensus | ID-ZeroCoT-Val (1000) | 0.8673 | 0.8673 (0.0001) | 0.8673@5 | 0.8657 (-0.0015) | 0.8666@1 |
| C3_Pure_Align_Consensus | AGHI-QA (800) | 0.491 | 0.491 (0.0) | 0.4912@3 | 0.49 (-0.001) | 0.4909@1 |
| C3_Pure_Align_Consensus | AGIQA-20K (800) | 0.737 | 0.7368 (-0.0002) | 0.7373@1 | 0.7368 (-0.0002) | 0.7372@1 |
| C3_Pure_Align_Consensus | Q-Eval (800) | 0.3969 | 0.3969 (0.0001) | 0.397@10 | 0.399 (0.0022) | 0.399@5 |
| C4_Integrated_Direct | ID-ZeroCoT-Val (1000) | 0.8673 | 0.8677 (0.0005) | 0.8677@5 | 0.8678 (0.0005) | 0.868@3 |
| C4_Integrated_Direct | AGHI-QA (800) | 0.491 | 0.4912 (0.0002) | 0.4912@5 | 0.4902 (-0.0008) | 0.491@1 |
| C4_Integrated_Direct | AGIQA-20K (800) | 0.737 | 0.7373 (0.0004) | 0.7376@10 | 0.7405 (0.0035) | 0.7419@10 |
| C4_Integrated_Direct | Q-Eval (800) | 0.3969 | 0.3957 (-0.0012) | 0.3966@1 | 0.3948 (-0.0021) | 0.3962@1 |
| C5_Integrated_Consensus | ID-ZeroCoT-Val (1000) | 0.8673 | 0.8677 (0.0004) | 0.8678@15 | 0.868 (0.0007) | 0.868@5 |
| C5_Integrated_Consensus | AGHI-QA (800) | 0.491 | 0.4908 (-0.0002) | 0.4917@15 | 0.4881 (-0.0029) | 0.4904@1 |
| C5_Integrated_Consensus | AGIQA-20K (800) | 0.737 | 0.7379 (0.001) | 0.7383@15 | 0.7389 (0.0019) | 0.7389@5 |
| C5_Integrated_Consensus | Q-Eval (800) | 0.3969 | 0.3956 (-0.0012) | 0.3968@1 | 0.3929 (-0.004) | 0.3963@1 |
| C6_Integrated_ScaleFree_PLCC | ID-ZeroCoT-Val (1000) | 0.8673 | 0.8671 (-0.0001) | 0.8673@3 | 0.8678 (0.0005) | 0.868@3 |
| C6_Integrated_ScaleFree_PLCC | AGHI-QA (800) | 0.491 | 0.4916 (0.0005) | 0.4921@10 | 0.4902 (-0.0008) | 0.491@1 |
| C6_Integrated_ScaleFree_PLCC | AGIQA-20K (800) | 0.737 | 0.7374 (0.0004) | 0.7374@5 | 0.7405 (0.0035) | 0.7419@10 |
| C6_Integrated_ScaleFree_PLCC | Q-Eval (800) | 0.3969 | 0.3974 (0.0005) | 0.3984@15 | 0.3948 (-0.0021) | 0.3962@1 |
| C7_Integrated_ConfGated | ID-ZeroCoT-Val (1000) | 0.8673 | 0.8678 (0.0005) | 0.8678@5 | 0.8678 (0.0005) | 0.8679@3 |
| C7_Integrated_ConfGated | AGHI-QA (800) | 0.491 | 0.491 (-0.0) | 0.4913@10 | 0.4902 (-0.0008) | 0.4907@1 |
| C7_Integrated_ConfGated | AGIQA-20K (800) | 0.737 | 0.7378 (0.0008) | 0.7378@5 | 0.7399 (0.0029) | 0.7399@5 |
| C7_Integrated_ConfGated | Q-Eval (800) | 0.3969 | 0.3958 (-0.001) | 0.3966@1 | 0.3931 (-0.0037) | 0.396@1 |

**Prompt-Attention 128 (`part1_prompt_attn128_summary.csv`):**

| Condition | Dataset | ZS SRCC | BS16 S5 (Gain) | BS16 Best@Step | BS1 S5 (Gain) | BS1 Best@Step |
| --- | --- | --- | --- | --- | --- | --- |
| C0_ZeroShot | ID-ZeroCoT-Val (1000) | 0.8673 | 0.8673 (0.0) | 0.8673@0 | 0.8673 (0.0) | 0.8673@0 |
| C0_ZeroShot | AGHI-QA (800) | 0.491 | 0.491 (0.0) | 0.491@0 | 0.491 (0.0) | 0.491@0 |
| C0_ZeroShot | AGIQA-20K (800) | 0.737 | 0.737 (0.0) | 0.737@0 | 0.737 (0.0) | 0.737@0 |
| C0_ZeroShot | Q-Eval (800) | 0.3969 | 0.3969 (0.0) | 0.3969@0 | 0.3969 (0.0) | 0.3969@0 |
| C1_Pure_L10_Desc | ID-ZeroCoT-Val (1000) | 0.8673 | 0.8676 (0.0003) | 0.8677@10 | 0.8681 (0.0008) | 0.8681@5 |
| C1_Pure_L10_Desc | AGHI-QA (800) | 0.491 | 0.4911 (0.0001) | 0.4918@15 | 0.4883 (-0.0027) | 0.4903@1 |
| C1_Pure_L10_Desc | AGIQA-20K (800) | 0.737 | 0.7382 (0.0012) | 0.7382@5 | 0.7388 (0.0018) | 0.739@10 |
| C1_Pure_L10_Desc | Q-Eval (800) | 0.3969 | 0.3955 (-0.0013) | 0.3964@1 | 0.393 (-0.0039) | 0.3962@1 |
| C2_Pure_AlignHead128_Baseline | ID-ZeroCoT-Val (1000) | 0.8673 | 0.8664 (-0.0009) | 0.8671@1 | 0.865 (-0.0023) | 0.8669@1 |
| C2_Pure_AlignHead128_Baseline | AGHI-QA (800) | 0.491 | 0.4916 (0.0006) | 0.4917@3 | 0.4909 (-0.0001) | 0.4917@3 |
| C2_Pure_AlignHead128_Baseline | AGIQA-20K (800) | 0.737 | 0.7357 (-0.0012) | 0.7371@1 | 0.7345 (-0.0025) | 0.7366@1 |
| C2_Pure_AlignHead128_Baseline | Q-Eval (800) | 0.3969 | 0.3985 (0.0017) | 0.4012@15 | 0.4015 (0.0046) | 0.4101@15 |
| C3_Pure_PromptAttn128_Direct | ID-ZeroCoT-Val (1000) | 0.8673 | 0.8665 (-0.0008) | 0.8672@1 | 0.8651 (-0.0022) | 0.867@1 |
| C3_Pure_PromptAttn128_Direct | AGHI-QA (800) | 0.491 | 0.4912 (0.0002) | 0.4918@3 | 0.4909 (-0.0001) | 0.4916@3 |
| C3_Pure_PromptAttn128_Direct | AGIQA-20K (800) | 0.737 | 0.7364 (-0.0006) | 0.7369@1 | 0.734 (-0.0029) | 0.7365@1 |
| C3_Pure_PromptAttn128_Direct | Q-Eval (800) | 0.3969 | 0.3971 (0.0003) | 0.4@15 | 0.4025 (0.0056) | 0.4094@15 |
| C4_Integrated_PromptAttn128_Direct | ID-ZeroCoT-Val (1000) | 0.8673 | 0.8677 (0.0004) | 0.8678@10 | 0.8679 (0.0006) | 0.868@3 |
| C4_Integrated_PromptAttn128_Direct | AGHI-QA (800) | 0.491 | 0.4911 (0.0) | 0.4913@10 | 0.4903 (-0.0007) | 0.4909@1 |
| C4_Integrated_PromptAttn128_Direct | AGIQA-20K (800) | 0.737 | 0.7377 (0.0007) | 0.7383@10 | 0.7399 (0.0029) | 0.7408@10 |
| C4_Integrated_PromptAttn128_Direct | Q-Eval (800) | 0.3969 | 0.3966 (-0.0003) | 0.3967@1 | 0.3944 (-0.0024) | 0.396@1 |
| C5_Integrated_PromptAttn128_DynBalance | ID-ZeroCoT-Val (1000) | 0.8673 | 0.8663 (-0.001) | 0.8672@1 | 0.8652 (-0.002) | 0.8671@1 |
| C5_Integrated_PromptAttn128_DynBalance | AGHI-QA (800) | 0.491 | 0.4914 (0.0003) | 0.4916@3 | 0.492 (0.001) | 0.492@5 |
| C5_Integrated_PromptAttn128_DynBalance | AGIQA-20K (800) | 0.737 | 0.7369 (-0.0) | 0.7373@1 | 0.735 (-0.002) | 0.7368@1 |
| C5_Integrated_PromptAttn128_DynBalance | Q-Eval (800) | 0.3969 | 0.3969 (0.0001) | 0.4012@15 | 0.402 (0.0051) | 0.4086@15 |

### II.4 Chain-of-Thought (`CoT`) vs Zero-CoT (`nocot`) & Scale (`8K vs 32K`)

Sources: [cot_vs_nocot_layer10_full_comparison.json](file:///home/ovais/QFormer_IQA_TTA/checkpoints/linear50_nocot_qwen3vl_attnpool_layer10_seed42/cot_vs_nocot_layer10_full_comparison.json), [per_epoch_full32k_1_to_10_qeval8566_and_all.csv](file:///home/ovais/QFormer_IQA_TTA/checkpoints/linear50_nocot_qwen3vl_attnpool_layer10_full32k_seed42/ablation_nocot_4loss_loo_single/per_epoch_full32k_1_to_10_qeval8566_and_all.csv), [stageB4_nocot_transfer.csv](file:///home/ovais/QFormer_IQA_TTA/checkpoints/master_ablations_2026/stageB4_nocot_transfer.csv), [part4_unified_m0_to_m4_comparison.csv](file:///home/ovais/QFormer_IQA_TTA/checkpoints/master_ablations_2026/l10_linear_subspace_confgate/part4_unified_m0_to_m4_comparison.csv)

**SAE-50 Standalone Quality Prediction (`cot` vs `nocot_8172` vs `nocot_full_32k`):**

| Setting | Technical SRCC (Rec) | Aesthetics SRCC (Rec) | Naturalness SRCC (Rec) | Defects SRCC (Rec) | Mean-4 / Ridge-200D |
| --- | --- | --- | --- | --- | --- |
| `CoT (8,172)` | 0.3437 (0.8854) | 0.4101 (0.9267) | 0.3437 (0.868) | 0.3046 (0.8556) | 0.5108 / 0.5087 |
| `No-CoT (same 8,172)` | 0.5331 (0.9127) | 0.4969 (0.9367) | 0.4427 (0.8618) | 0.3182 (0.9535) | 0.6156 / 0.6204 |
| `No-CoT Full (32K)` | 0.596 (0.9153) | 0.4845 (0.9373) | 0.5083 (0.865) | 0.3877 (0.9573) | — |

**8K `CoT` vs `No-CoT` Layer-10 Zero-Shot (`part0`):**

| Dataset | N | CoT L10 ZS SRCC | NoCoT L10 ZS SRCC | Delta SRCC |
| --- | --- | --- | --- | --- |
| Q-Eval-Full (8566) | 8566 | 0.387 | 0.3369 | -0.0501 |
| EvalMI-Val (800) | 800 | 0.8562 | 0.8692 | 0.013 |
| AGIQA-20K-Full (1320) | 1320 | 0.7437 | 0.7509 | 0.0073 |

**Full-32K `No-CoT` Per-Epoch Trajectory (`per_epoch_full32k_1_to_10_qeval8566_and_all.csv`):**

| Epoch | EvalMI-Val (800) | AGHI-QA (800) | AGIQA-20K (800) | AGIQA-20K-Full (1320) | Q-Eval (800) | Q-Eval-Full (8566) |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.866 | 0.5401 | 0.7876 | 0.7762 | 0.3433 | 0.3306 |
| 2 | 0.8752 | 0.548 | 0.7914 | 0.7825 | 0.3932 | 0.3816 |
| 3 | 0.8716 | 0.5638 | 0.7843 | 0.7742 | 0.3827 | 0.3775 |
| 6 | 0.8816 | 0.5432 | 0.7695 | 0.7554 | 0.331 | 0.3306 |
| 10 | 0.8777 | 0.5285 | 0.7764 | 0.7613 | 0.3566 | 0.34 |

- **10K Text-Path Prefix Ablation (`ablation_10k_qformer_text_path_direct_vs_prefixed.csv`, Epoch 5)**: `ExpA_Pure_TextPath_10K/1_Direct_Concat` AGHI `y_text=0.3241`; `ExpA_Pure_TextPath_10K/2A_Prefixed_DescType` AGHI `y_text=0.3265`; `ExpA_Pure_TextPath_10K/2B_Prefixed_AspectName` AGHI `y_text=0.3344`; `ExpB_Joint_DualBranch_10K/1_Direct_Concat` AGHI `y_mm=0.5197` / `y_text=0.3161` / `blend25=0.5214`; `ExpB_Joint_DualBranch_10K/2A_Prefixed_DescType` AGHI `y_mm=0.5321` / `y_text=0.3273` / `blend25=0.5306`; `ExpB_Joint_DualBranch_10K/2B_Prefixed_AspectName` AGHI `y_mm=0.5156` / `y_text=0.3272` / `blend25=0.516`.

**No-CoT Transfer (`stageB4_nocot_transfer.csv`, `full32k_ep02`, 25 steps):**

| Dataset | Config | ZS SRCC | Pure S25 (Gain) | Blend S25 (Gain) |
| --- | --- | --- | --- | --- |
| AGHI-QA (800) | 00_Old_Full4_MetaNet + Full4_RawMSE | 0.548 | 0.5677 (0.0197) | 0.5564 (0.0084) |
| AGHI-QA (800) | 01_Clean_MSERank + Split_Hybrid_NoITC | 0.548 | 0.5528 (0.0048) | 0.5521 (0.0041) |
| AGHI-QA (800) | 02_Clean_MSERank + Dual_ZSAnch_NoITC | 0.548 | 0.5466 (-0.0015) | 0.5469 (-0.0011) |
| AGHI-QA (800) | 03_Clean_MSERank + Desc50_Cos128_ZSAnch | 0.548 | 0.5469 (-0.0011) | 0.5475 (-0.0005) |
| AGIQA-20K (800) | 00_Old_Full4_MetaNet + Full4_RawMSE | 0.7914 | 0.7871 (-0.0043) | 0.7876 (-0.0038) |
| AGIQA-20K (800) | 01_Clean_MSERank + Split_Hybrid_NoITC | 0.7914 | 0.7963 (0.0049) | 0.7915 (0.0001) |
| AGIQA-20K (800) | 02_Clean_MSERank + Dual_ZSAnch_NoITC | 0.7914 | 0.7963 (0.0049) | 0.7913 (-0.0) |
| AGIQA-20K (800) | 03_Clean_MSERank + Desc50_Cos128_ZSAnch | 0.7914 | 0.7965 (0.0052) | 0.7922 (0.0009) |
| Q-Eval (800) | 00_Old_Full4_MetaNet + Full4_RawMSE | 0.3932 | 0.4104 (0.0172) | 0.3989 (0.0057) |
| Q-Eval (800) | 01_Clean_MSERank + Split_Hybrid_NoITC | 0.3932 | 0.3933 (0.0001) | 0.3937 (0.0005) |
| Q-Eval (800) | 02_Clean_MSERank + Dual_ZSAnch_NoITC | 0.3932 | 0.3889 (-0.0043) | 0.3906 (-0.0026) |
| Q-Eval (800) | 03_Clean_MSERank + Desc50_Cos128_ZSAnch | 0.3932 | 0.3888 (-0.0044) | 0.3908 (-0.0023) |

**L10 Zero-CoT Base Correction + ConfGate Unified (`M0..M4`, `part4_unified_m0_to_m4_comparison.csv`):**

| Model | Gate (Converter) | Dataset | ZS SRCC | Jac Align / Oracle Cos | BS16 S5 (Gain) | BS1 AdamW Best@Step | BS1 NGD Best@Step |
| --- | --- | --- | --- | --- | --- | --- | --- |
| M0_Legacy_L10_MHA_SAE50 [ungated] | ungated (C0_SAE50) | ID-ZeroCoT-Val (1000) | 0.8759 | 0.1668 / 0.0055 | 0.8762 (0.0003) | 0.876@1 | 0.876@10 |
| M0_Legacy_L10_MHA_SAE50 [ungated] | ungated (C0_SAE50) | AGHI-QA (800) | 0.4664 | 0.1745 / -0.0216 | 0.4634 (-0.003) | 0.4655@1 | 0.4663@1 |
| M0_Legacy_L10_MHA_SAE50 [ungated] | ungated (C0_SAE50) | AGIQA-20K (800) | 0.7181 | 0.1687 / 0.0819 | 0.7189 (0.0008) | 0.7268@15 | 0.7235@15 |
| M0_Legacy_L10_MHA_SAE50 [ungated] | ungated (C0_SAE50) | Q-Eval (800) | 0.3312 | 0.1825 / -0.0272 | 0.3271 (-0.0041) | 0.3295@1 | 0.3305@1 |
| M1_L10_SubspaceGate_4x8_QIB50 [ungated] | ungated (C1_QIB50) | ID-ZeroCoT-Val (1000) | 0.8627 | 0.2428 / 0.0334 | 0.8627 (-0.0) | 0.8646@10 | 0.8642@15 |
| M1_L10_SubspaceGate_4x8_QIB50 [ungated] | ungated (C1_QIB50) | AGHI-QA (800) | 0.4898 | 0.2261 / 0.0644 | 0.4928 (0.003) | 0.4911@5 | 0.4914@15 |
| M1_L10_SubspaceGate_4x8_QIB50 [ungated] | ungated (C1_QIB50) | AGIQA-20K (800) | 0.7558 | 0.1787 / 0.0501 | 0.7559 (0.0002) | 0.7573@5 | 0.757@15 |
| M1_L10_SubspaceGate_4x8_QIB50 [ungated] | ungated (C1_QIB50) | Q-Eval (800) | 0.3523 | 0.1899 / -0.0017 | 0.3516 (-0.0007) | 0.3521@1 | 0.3522@1 |
| M2_L10_SubspaceGate_Desc2Query32 [ungated] | ungated (C2_Desc2Query32) | ID-ZeroCoT-Val (1000) | 0.8652 | 0.2072 / 0.015 | 0.8655 (0.0003) | 0.8656@3 | 0.8655@10 |
| M2_L10_SubspaceGate_Desc2Query32 [ungated] | ungated (C2_Desc2Query32) | AGHI-QA (800) | 0.4962 | 0.2268 / -0.0121 | 0.496 (-0.0002) | 0.5006@5 | 0.5005@15 |
| M2_L10_SubspaceGate_Desc2Query32 [ungated] | ungated (C2_Desc2Query32) | AGIQA-20K (800) | 0.7483 | 0.202 / 0.0746 | 0.7504 (0.0022) | 0.7538@10 | 0.7526@15 |
| M2_L10_SubspaceGate_Desc2Query32 [ungated] | ungated (C2_Desc2Query32) | Q-Eval (800) | 0.3299 | 0.2021 / -0.0037 | 0.3304 (0.0004) | 0.33@1 | 0.3298@3 |
| M3_L10_SubspaceGate_4x8_SAE50 [ungated] | ungated (C0_SAE50) | ID-ZeroCoT-Val (1000) | 0.8672 | 0.2494 / 0.0214 | 0.8676 (0.0004) | 0.868@5 | 0.8682@10 |
| M3_L10_SubspaceGate_4x8_SAE50 [conf_gated] | conf_gated (C0_SAE50) | ID-ZeroCoT-Val (1000) | 0.8672 | 0.2494 / 0.0214 | 0.8676 (0.0004) | 0.868@5 | 0.868@15 |
| M3_L10_SubspaceGate_4x8_SAE50 [ungated] | ungated (C0_SAE50) | AGHI-QA (800) | 0.4911 | 0.2547 / -0.0508 | 0.491 (-0.0001) | 0.4906@1 | 0.4908@1 |
| M3_L10_SubspaceGate_4x8_SAE50 [conf_gated] | conf_gated (C0_SAE50) | AGHI-QA (800) | 0.4911 | 0.2547 / -0.0508 | 0.4908 (-0.0002) | 0.4905@1 | 0.491@1 |
| M3_L10_SubspaceGate_4x8_SAE50 [ungated] | ungated (C0_SAE50) | AGIQA-20K (800) | 0.737 | 0.1905 / 0.1232 | 0.7378 (0.0008) | 0.7389@5 | 0.739@15 |
| M3_L10_SubspaceGate_4x8_SAE50 [conf_gated] | conf_gated (C0_SAE50) | AGIQA-20K (800) | 0.737 | 0.1905 / 0.1232 | 0.738 (0.001) | 0.7385@5 | 0.7388@15 |
| M3_L10_SubspaceGate_4x8_SAE50 [ungated] | ungated (C0_SAE50) | Q-Eval (800) | 0.3969 | 0.2538 / -0.0098 | 0.3957 (-0.0012) | 0.3963@1 | 0.3966@1 |
| M3_L10_SubspaceGate_4x8_SAE50 [conf_gated] | conf_gated (C0_SAE50) | Q-Eval (800) | 0.3969 | 0.2538 / -0.0098 | 0.3957 (-0.0012) | 0.3965@1 | 0.3968@1 |
| M4_L10_SubspaceGate_32Slot_LinearQ32 [ungated] | ungated (C3_LinearQ32) | ID-ZeroCoT-Val (1000) | 0.8595 | 0.2192 / 0.0249 | 0.8597 (0.0003) | 0.8618@10 | 0.8612@15 |
| M4_L10_SubspaceGate_32Slot_LinearQ32 [conf_gated] | conf_gated (C3_LinearQ32) | ID-ZeroCoT-Val (1000) | 0.8595 | 0.2192 / 0.0249 | 0.8597 (0.0003) | 0.861@10 | 0.8609@15 |
| M4_L10_SubspaceGate_32Slot_LinearQ32 [ungated] | ungated (C3_LinearQ32) | AGHI-QA (800) | 0.4643 | 0.2101 / -0.0015 | 0.4644 (0.0002) | 0.4639@1 | 0.4642@1 |
| M4_L10_SubspaceGate_32Slot_LinearQ32 [conf_gated] | conf_gated (C3_LinearQ32) | AGHI-QA (800) | 0.4643 | 0.2101 / -0.0015 | 0.4647 (0.0005) | 0.464@1 | 0.4644@1 |
| M4_L10_SubspaceGate_32Slot_LinearQ32 [ungated] | ungated (C3_LinearQ32) | AGIQA-20K (800) | 0.7366 | 0.1752 / 0.028 | 0.7368 (0.0002) | 0.7378@10 | 0.7374@15 |
| M4_L10_SubspaceGate_32Slot_LinearQ32 [conf_gated] | conf_gated (C3_LinearQ32) | AGIQA-20K (800) | 0.7366 | 0.1752 / 0.028 | 0.7371 (0.0005) | 0.7376@10 | 0.737@15 |
| M4_L10_SubspaceGate_32Slot_LinearQ32 [ungated] | ungated (C3_LinearQ32) | Q-Eval (800) | 0.3631 | 0.1826 / -0.0071 | 0.3608 (-0.0023) | 0.3629@1 | 0.3632@1 |
| M4_L10_SubspaceGate_32Slot_LinearQ32 [conf_gated] | conf_gated (C3_LinearQ32) | Q-Eval (800) | 0.3631 | 0.1826 / -0.0071 | 0.3617 (-0.0014) | 0.3631@1 | 0.3633@3 |

### II.5 Council-5 Voted Description SAE-50, Step 1/Step 2 L8–L9 Protocol, & Phase 3 Qwen2.5-1.5B LoRA

Sources: [council5_voted_sae_head_to_head_table.csv](file:///home/ovais/QFormer_IQA_TTA/checkpoints/council5_voted_desc_sae_seed42/council5_voted_sae_head_to_head_table.csv), [council5_voted_sae_hierarchical_and_geom_quorum.json](file:///home/ovais/QFormer_IQA_TTA/checkpoints/council5_voted_desc_sae_seed42/council5_voted_sae_hierarchical_and_geom_quorum.json), [summary.csv](file:///home/ovais/QFormer_IQA_TTA/checkpoints/master_ablations_2026/step1_step2_l8_l9_protocol/summary.csv), [mar_tta_framework_results.json](file:///home/ovais/QFormer_IQA_TTA/checkpoints/qformer_lora_2b/mar_tta_framework_results.json), [qeval_full_test_summary.json](file:///home/ovais/QFormer_IQA_TTA/checkpoints/mar_unified_seed42/qeval_full_test_summary.json)

**Council-5 Voted Multi-VLM SAE-50 Head-to-Head (`council5_voted_sae_head_to_head_table.csv`):**

| Source | Tech 50 | Aes 50 | Nat 50 | Def 50 | Holistic 1024->50 | Unified 4096->50 Lin | Unified 4096->50 MLP | Concat 200D |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Single VLM 1: Qwen3-VL-8B-Instruct | 0.3511 | 0.4098 | 0.3458 | 0.3099 | 0.4587 | 0.4717 | 0.4488 | 0.5084 |
| Single VLM 2: LLaMA-3.2-11B-Vision | 0.3657 | 0.3438 | 0.3152 | 0.2636 | 0.404 | 0.4057 | 0.364 | 0.4514 |
| Single VLM 3: PT1 VLM Teacher | 0.526 | 0.5542 | 0.531 | 0.5363 | 0.5572 | 0.5419 | 0.5489 | 0.57 |
| Council 5 Voted V1: Asymmetric >=2/3 Quorum | 0.4242 | 0.4777 | 0.4103 | 0.3401 | 0.4702 | 0.5211 | 0.5132 | 0.5703 |
| Council 5 Voted V2: ClauseVote >=2/3 Quorum | 0.4796 | 0.5437 | 0.4789 | 0.4202 | 0.5163 | 0.5578 | 0.5455 | 0.6033 |
| Council 5 Voted V3: Qwen2.5-1.5B Neural Quorum | 0.3868 | 0.4048 | 0.2906 | 0.3671 | 0.4571 | 0.4608 | 0.4425 | 0.5102 |

- **Hierarchical 200D -> 50D Bottleneck (`council5_voted_sae_hierarchical_and_geom_quorum.json`)**: `Single VLM 1: Qwen3-VL-8B` lin/MLP=`0.5182 / 0.4729` (RecCos `0.9249`); `Single VLM 2: LLaMA-3.2-11B` lin/MLP=`0.4369 / 0.421` (RecCos `0.9365`); `Single VLM 3: PT1 VLM` lin/MLP=`0.569 / 0.5907` (RecCos `0.9736`); `Council 5 Voted V1: Asymmetric >=2/3 Text Quorum` lin/MLP=`0.5445 / 0.5213` (RecCos `0.9301`); `Council 5 Voted V2: ClauseVote >=2/3 Text Quorum` lin/MLP=`0.5906 / 0.556` (RecCos `0.9345`); `Council 5 Voted V3: Qwen2.5-1.5B Neural Text Quorum` lin/MLP=`0.5125 / 0.4439` (RecCos `0.9275`); `Council 5 Voted V5: Agreement-Weighted Geometric 3-VLM Quorum` lin/MLP=`0.6161 / 0.5941` (RecCos `0.9515`); `Council 5 Voted V6: Dual Text-ClauseVote + Geometric Quorum` lin/MLP=`0.619 / 0.5874` (RecCos `0.9489`).

**Step 1 / Step 2 L8–L9 Protocol (`step1_step2_l8_l9_protocol/summary.csv`):**

| Model | Condition | Dataset | ZS SRCC | BS16 S5 (Gain) | BS16 Best@Step | BS1 S5 (Gain) | BS1 Best@Step |
| --- | --- | --- | --- | --- | --- | --- | --- |
| M3_L10_SubspaceGate_4x8_SAE50 | C0_ZeroShot | ID-ZeroCoT-Val (1000) | 0.8669 | 0.8669 (0.0) | 0.8669@0 | 0.8669 (0.0) | 0.8669@0 |
| M3_L10_SubspaceGate_4x8_SAE50 | C0_ZeroShot | AGHI-QA (800) | 0.4912 | 0.4912 (0.0) | 0.4912@0 | 0.4912 (0.0) | 0.4912@0 |
| M3_L10_SubspaceGate_4x8_SAE50 | C0_ZeroShot | AGIQA-20K (800) | 0.7392 | 0.7392 (0.0) | 0.7392@0 | 0.7392 (0.0) | 0.7392@0 |
| M3_L10_SubspaceGate_4x8_SAE50 | C0_ZeroShot | Q-Eval (800) | 0.3971 | 0.3971 (0.0) | 0.3971@0 | 0.3971 (0.0) | 0.3971@0 |
| M3_L10_SubspaceGate_4x8_SAE50 | C1_Pure_Tap_TTA | ID-ZeroCoT-Val (1000) | 0.8669 | 0.8672 (0.0003) | 0.8676@15 | 0.868 (0.001) | 0.868@5 |
| M3_L10_SubspaceGate_4x8_SAE50 | C1_Pure_Tap_TTA | AGHI-QA (800) | 0.4912 | 0.4916 (0.0005) | 0.4926@15 | 0.4891 (-0.0021) | 0.4907@1 |
| M3_L10_SubspaceGate_4x8_SAE50 | C1_Pure_Tap_TTA | AGIQA-20K (800) | 0.7392 | 0.7401 (0.0009) | 0.741@15 | 0.7412 (0.002) | 0.7412@5 |
| M3_L10_SubspaceGate_4x8_SAE50 | C1_Pure_Tap_TTA | Q-Eval (800) | 0.3971 | 0.3966 (-0.0006) | 0.3967@1 | 0.394 (-0.0031) | 0.3964@1 |
| M3_L10_SubspaceGate_4x8_SAE50 | C2_Pure_AlignHead128_TTA | ID-ZeroCoT-Val (1000) | 0.8669 | 0.8659 (-0.001) | 0.8669@1 | 0.8647 (-0.0022) | 0.8667@1 |
| M3_L10_SubspaceGate_4x8_SAE50 | C2_Pure_AlignHead128_TTA | AGHI-QA (800) | 0.4912 | 0.4915 (0.0003) | 0.4915@5 | 0.4907 (-0.0005) | 0.4915@3 |
| M3_L10_SubspaceGate_4x8_SAE50 | C2_Pure_AlignHead128_TTA | AGIQA-20K (800) | 0.7392 | 0.7376 (-0.0016) | 0.7392@1 | 0.737 (-0.0022) | 0.7391@1 |
| M3_L10_SubspaceGate_4x8_SAE50 | C2_Pure_AlignHead128_TTA | Q-Eval (800) | 0.3971 | 0.3986 (0.0015) | 0.4019@15 | 0.4023 (0.0052) | 0.41@15 |
| M3_L10_SubspaceGate_4x8_SAE50 | C3_Integrated_DynBalance_TTA | ID-ZeroCoT-Val (1000) | 0.8669 | 0.866 (-0.0009) | 0.8669@1 | 0.8647 (-0.0023) | 0.8668@1 |
| M3_L10_SubspaceGate_4x8_SAE50 | C3_Integrated_DynBalance_TTA | AGHI-QA (800) | 0.4912 | 0.491 (-0.0002) | 0.4916@3 | 0.4915 (0.0003) | 0.492@3 |
| M3_L10_SubspaceGate_4x8_SAE50 | C3_Integrated_DynBalance_TTA | AGIQA-20K (800) | 0.7392 | 0.7387 (-0.0005) | 0.7395@3 | 0.738 (-0.0012) | 0.7393@1 |
| M3_L10_SubspaceGate_4x8_SAE50 | C3_Integrated_DynBalance_TTA | Q-Eval (800) | 0.3971 | 0.3981 (0.0009) | 0.4017@15 | 0.4019 (0.0047) | 0.4076@15 |
| S1_L9_MHA_Std50 | C0_ZeroShot | ID-ZeroCoT-Val (1000) | 0.8741 | 0.8741 (0.0) | 0.8741@0 | 0.8741 (0.0) | 0.8741@0 |
| S1_L9_MHA_Std50 | C0_ZeroShot | AGHI-QA (800) | 0.4762 | 0.4762 (0.0) | 0.4762@0 | 0.4762 (0.0) | 0.4762@0 |
| S1_L9_MHA_Std50 | C0_ZeroShot | AGIQA-20K (800) | 0.7384 | 0.7384 (0.0) | 0.7384@0 | 0.7384 (0.0) | 0.7384@0 |
| S1_L9_MHA_Std50 | C0_ZeroShot | Q-Eval (800) | 0.3448 | 0.3448 (0.0) | 0.3448@0 | 0.3448 (0.0) | 0.3448@0 |
| S1_L9_MHA_Std50 | C1_Pure_Tap_TTA | ID-ZeroCoT-Val (1000) | 0.8741 | 0.8748 (0.0007) | 0.8748@5 | 0.8743 (0.0002) | 0.8745@3 |
| S1_L9_MHA_Std50 | C1_Pure_Tap_TTA | AGHI-QA (800) | 0.4762 | 0.4772 (0.001) | 0.4776@3 | 0.4734 (-0.0028) | 0.4764@1 |
| S1_L9_MHA_Std50 | C1_Pure_Tap_TTA | AGIQA-20K (800) | 0.7384 | 0.7405 (0.0021) | 0.7425@15 | 0.7408 (0.0025) | 0.7422@15 |
| S1_L9_MHA_Std50 | C1_Pure_Tap_TTA | Q-Eval (800) | 0.3448 | 0.3421 (-0.0028) | 0.3443@1 | 0.3408 (-0.004) | 0.3445@1 |
| S1_L9_MHA_Std50 | C2_Pure_AlignHead128_TTA | ID-ZeroCoT-Val (1000) | 0.8741 | 0.8741 (-0.0) | 0.8743@1 | 0.8735 (-0.0006) | 0.8745@1 |
| S1_L9_MHA_Std50 | C2_Pure_AlignHead128_TTA | AGHI-QA (800) | 0.4762 | 0.4632 (-0.013) | 0.4738@1 | 0.4604 (-0.0158) | 0.4738@1 |
| S1_L9_MHA_Std50 | C2_Pure_AlignHead128_TTA | AGIQA-20K (800) | 0.7384 | 0.7376 (-0.0007) | 0.7382@1 | 0.7366 (-0.0018) | 0.7381@1 |
| S1_L9_MHA_Std50 | C2_Pure_AlignHead128_TTA | Q-Eval (800) | 0.3448 | 0.3366 (-0.0083) | 0.3429@1 | 0.3296 (-0.0152) | 0.3416@1 |
| S1_L9_MHA_Std50 | C3_Integrated_DynBalance_TTA | ID-ZeroCoT-Val (1000) | 0.8741 | 0.8741 (0.0) | 0.8744@3 | 0.8742 (0.0001) | 0.8744@3 |
| S1_L9_MHA_Std50 | C3_Integrated_DynBalance_TTA | AGHI-QA (800) | 0.4762 | 0.4702 (-0.006) | 0.476@1 | 0.4792 (0.003) | 0.4792@5 |
| S1_L9_MHA_Std50 | C3_Integrated_DynBalance_TTA | AGIQA-20K (800) | 0.7384 | 0.7403 (0.002) | 0.7417@15 | 0.7415 (0.0032) | 0.7436@15 |
| S1_L9_MHA_Std50 | C3_Integrated_DynBalance_TTA | Q-Eval (800) | 0.3448 | 0.3394 (-0.0054) | 0.3435@1 | 0.3423 (-0.0026) | 0.3449@1 |
| S2_L9_QKNorm_MLP_TanhBridge_LPFT | C0_ZeroShot | ID-ZeroCoT-Val (1000) | 0.863 | 0.863 (0.0) | 0.863@0 | 0.863 (0.0) | 0.863@0 |
| S2_L9_QKNorm_MLP_TanhBridge_LPFT | C0_ZeroShot | AGHI-QA (800) | 0.4243 | 0.4243 (0.0) | 0.4243@0 | 0.4243 (0.0) | 0.4243@0 |
| S2_L9_QKNorm_MLP_TanhBridge_LPFT | C0_ZeroShot | AGIQA-20K (800) | 0.7074 | 0.7074 (0.0) | 0.7074@0 | 0.7074 (0.0) | 0.7074@0 |
| S2_L9_QKNorm_MLP_TanhBridge_LPFT | C0_ZeroShot | Q-Eval (800) | 0.2892 | 0.2892 (0.0) | 0.2892@0 | 0.2892 (0.0) | 0.2892@0 |
| S2_L9_QKNorm_MLP_TanhBridge_LPFT | C1_Pure_Tap_TTA | ID-ZeroCoT-Val (1000) | 0.863 | 0.8649 (0.0019) | 0.8649@5 | 0.8621 (-0.0008) | 0.8643@1 |
| S2_L9_QKNorm_MLP_TanhBridge_LPFT | C1_Pure_Tap_TTA | AGHI-QA (800) | 0.4243 | 0.4263 (0.002) | 0.4266@3 | 0.3967 (-0.0276) | 0.4201@1 |
| S2_L9_QKNorm_MLP_TanhBridge_LPFT | C1_Pure_Tap_TTA | AGIQA-20K (800) | 0.7074 | 0.7176 (0.0101) | 0.7261@15 | 0.7245 (0.017) | 0.7288@10 |
| S2_L9_QKNorm_MLP_TanhBridge_LPFT | C1_Pure_Tap_TTA | Q-Eval (800) | 0.2892 | 0.2798 (-0.0094) | 0.2877@1 | 0.2819 (-0.0074) | 0.2876@1 |
| S2_L9_QKNorm_MLP_TanhBridge_LPFT | C2_Pure_AlignHead128_TTA | ID-ZeroCoT-Val (1000) | 0.863 | 0.8624 (-0.0006) | 0.8633@1 | 0.8613 (-0.0017) | 0.863@1 |
| S2_L9_QKNorm_MLP_TanhBridge_LPFT | C2_Pure_AlignHead128_TTA | AGHI-QA (800) | 0.4243 | 0.4266 (0.0023) | 0.4266@5 | 0.4215 (-0.0028) | 0.4242@1 |
| S2_L9_QKNorm_MLP_TanhBridge_LPFT | C2_Pure_AlignHead128_TTA | AGIQA-20K (800) | 0.7074 | 0.709 (0.0016) | 0.7113@15 | 0.7067 (-0.0008) | 0.7074@1 |
| S2_L9_QKNorm_MLP_TanhBridge_LPFT | C2_Pure_AlignHead128_TTA | Q-Eval (800) | 0.2892 | 0.2896 (0.0003) | 0.29@3 | 0.2939 (0.0046) | 0.2951@15 |
| S2_L9_QKNorm_MLP_TanhBridge_LPFT | C3_Integrated_DynBalance_TTA | ID-ZeroCoT-Val (1000) | 0.863 | 0.863 (0.0) | 0.8634@3 | 0.8624 (-0.0006) | 0.8643@3 |
| S2_L9_QKNorm_MLP_TanhBridge_LPFT | C3_Integrated_DynBalance_TTA | AGHI-QA (800) | 0.4243 | 0.4278 (0.0036) | 0.4308@15 | 0.3981 (-0.0262) | 0.4206@1 |
| S2_L9_QKNorm_MLP_TanhBridge_LPFT | C3_Integrated_DynBalance_TTA | AGIQA-20K (800) | 0.7074 | 0.7142 (0.0068) | 0.7213@15 | 0.7256 (0.0182) | 0.7306@10 |
| S2_L9_QKNorm_MLP_TanhBridge_LPFT | C3_Integrated_DynBalance_TTA | Q-Eval (800) | 0.2892 | 0.2852 (-0.0041) | 0.2883@1 | 0.2787 (-0.0105) | 0.2872@1 |
| S2_L8_CrossAttn_LPFT | C0_ZeroShot | ID-ZeroCoT-Val (1000) | 0.8583 | 0.8583 (0.0) | 0.8583@0 | 0.8583 (0.0) | 0.8583@0 |
| S2_L8_CrossAttn_LPFT | C0_ZeroShot | AGHI-QA (800) | 0.4654 | 0.4654 (0.0) | 0.4654@0 | 0.4654 (0.0) | 0.4654@0 |
| S2_L8_CrossAttn_LPFT | C0_ZeroShot | AGIQA-20K (800) | 0.7275 | 0.7275 (0.0) | 0.7275@0 | 0.7275 (0.0) | 0.7275@0 |
| S2_L8_CrossAttn_LPFT | C0_ZeroShot | Q-Eval (800) | 0.29 | 0.29 (0.0) | 0.29@0 | 0.29 (0.0) | 0.29@0 |
| S2_L8_CrossAttn_LPFT | C1_Pure_Tap_TTA | ID-ZeroCoT-Val (1000) | 0.8583 | 0.8599 (0.0016) | 0.8599@5 | 0.8581 (-0.0002) | 0.8601@3 |
| S2_L8_CrossAttn_LPFT | C1_Pure_Tap_TTA | AGHI-QA (800) | 0.4654 | 0.4605 (-0.0049) | 0.4643@1 | 0.4528 (-0.0126) | 0.4633@1 |
| S2_L8_CrossAttn_LPFT | C1_Pure_Tap_TTA | AGIQA-20K (800) | 0.7275 | 0.7356 (0.0081) | 0.7436@15 | 0.7434 (0.0159) | 0.7434@5 |
| S2_L8_CrossAttn_LPFT | C1_Pure_Tap_TTA | Q-Eval (800) | 0.29 | 0.2809 (-0.009) | 0.2893@1 | 0.2901 (0.0001) | 0.2918@3 |
| S2_L8_CrossAttn_LPFT | C2_Pure_AlignHead128_TTA | ID-ZeroCoT-Val (1000) | 0.8583 | 0.8563 (-0.002) | 0.8581@1 | 0.8549 (-0.0035) | 0.8575@1 |
| S2_L8_CrossAttn_LPFT | C2_Pure_AlignHead128_TTA | AGHI-QA (800) | 0.4654 | 0.462 (-0.0034) | 0.4646@1 | 0.468 (0.0026) | 0.4746@15 |
| S2_L8_CrossAttn_LPFT | C2_Pure_AlignHead128_TTA | AGIQA-20K (800) | 0.7275 | 0.7261 (-0.0015) | 0.7273@1 | 0.7242 (-0.0033) | 0.7268@1 |
| S2_L8_CrossAttn_LPFT | C2_Pure_AlignHead128_TTA | Q-Eval (800) | 0.29 | 0.2939 (0.0039) | 0.2968@15 | 0.3055 (0.0155) | 0.3249@15 |
| S2_L8_CrossAttn_LPFT | C3_Integrated_DynBalance_TTA | ID-ZeroCoT-Val (1000) | 0.8583 | 0.8587 (0.0004) | 0.8589@3 | 0.8586 (0.0003) | 0.8604@3 |
| S2_L8_CrossAttn_LPFT | C3_Integrated_DynBalance_TTA | AGHI-QA (800) | 0.4654 | 0.4593 (-0.0061) | 0.4644@1 | 0.4521 (-0.0133) | 0.4635@1 |
| S2_L8_CrossAttn_LPFT | C3_Integrated_DynBalance_TTA | AGIQA-20K (800) | 0.7275 | 0.7326 (0.005) | 0.7349@15 | 0.7441 (0.0165) | 0.7446@10 |
| S2_L8_CrossAttn_LPFT | C3_Integrated_DynBalance_TTA | Q-Eval (800) | 0.29 | 0.2834 (-0.0065) | 0.29@1 | 0.2909 (0.0009) | 0.2925@3 |

**Dual-Head Q-Former + Qwen2.5-1.5B LoRA / Dual L4+L10 MAR-TTA (`mar_tta_framework_results.json`):**

| Dataset | Method | SRCC | PLCC |
| --- | --- | --- | --- |
| AGHI-QA (Full 800) | Layer 4 Zero-Shot | 0.5591 | 0.5496 |
| AGHI-QA (Full 800) | Layer 4 Phase-2 TTA (Desc+ITC) | 0.5578 | 0.5530 |
| AGHI-QA (Full 800) | Layer 4 MAR-TTA (Ours) | 0.5605 | 0.5519 |
| AGHI-QA (Full 800) | Layer 10 Zero-Shot | 0.5169 | 0.4983 |
| AGHI-QA (Full 800) | Layer 10 Phase-2 TTA (Desc+ITC) | 0.5352 | 0.5289 |
| AGHI-QA (Full 800) | Layer 10 MAR-TTA (Ours) | 0.5242 | 0.5049 |
| AGHI-QA (Full 800) | Dual (L4+L10) Zero-Shot | 0.5502 | 0.5320 |
| AGHI-QA (Full 800) | Dual (L4+L10) Phase-2 TTA | 0.5575 | 0.5489 |
| AGHI-QA (Full 800) | Dual (L4+L10) MAR-TTA (Ours) | 0.5538 | 0.5363 |
| AGHI-QA (Full 800) | Dual (L4+L10) MAR-TTA + Ret-Ens | 0.5538 | 0.5363 |
| A20K (Full 1320) | Layer 4 Zero-Shot | 0.7552 | 0.7676 |
| A20K (Full 1320) | Layer 4 Phase-2 TTA (Desc+ITC) | 0.7627 | 0.7778 |
| A20K (Full 1320) | Layer 4 MAR-TTA (Ours) | 0.7553 | 0.7697 |
| A20K (Full 1320) | Layer 10 Zero-Shot | 0.7437 | 0.7470 |
| A20K (Full 1320) | Layer 10 Phase-2 TTA (Desc+ITC) | 0.7483 | 0.7597 |
| A20K (Full 1320) | Layer 10 MAR-TTA (Ours) | 0.7451 | 0.7522 |
| A20K (Full 1320) | Dual (L4+L10) Zero-Shot | 0.7587 | 0.7666 |
| A20K (Full 1320) | Dual (L4+L10) Phase-2 TTA | 0.7642 | 0.7776 |
| A20K (Full 1320) | Dual (L4+L10) MAR-TTA (Ours) | 0.7591 | 0.7698 |
| A20K (Full 1320) | Dual (L4+L10) MAR-TTA + Ret-Ens | 0.7591 | 0.7698 |
| Q-Eval (Stratified 500) | Layer 4 Zero-Shot | 0.3837 | 0.4058 |
| Q-Eval (Stratified 500) | Layer 4 Phase-2 TTA (Desc+ITC) | 0.3874 | 0.4093 |
| Q-Eval (Stratified 500) | Layer 4 MAR-TTA (Ours) | 0.3867 | 0.4084 |
| Q-Eval (Stratified 500) | Layer 10 Zero-Shot | 0.4364 | 0.4551 |
| Q-Eval (Stratified 500) | Layer 10 Phase-2 TTA (Desc+ITC) | 0.4529 | 0.4667 |
| Q-Eval (Stratified 500) | Layer 10 MAR-TTA (Ours) | 0.4357 | 0.4560 |
| Q-Eval (Stratified 500) | Dual (L4+L10) Zero-Shot | 0.4237 | 0.4450 |
| Q-Eval (Stratified 500) | Dual (L4+L10) Phase-2 TTA | 0.4353 | 0.4538 |
| Q-Eval (Stratified 500) | Dual (L4+L10) MAR-TTA (Ours) | 0.4251 | 0.4464 |
| Q-Eval (Stratified 500) | Dual (L4+L10) MAR-TTA + Ret-Ens | 0.4251 | 0.4464 |
| EvalMI-Test (Stratified 500) | Layer 4 Zero-Shot | 0.8862 | 0.9130 |
| EvalMI-Test (Stratified 500) | Layer 4 Phase-2 TTA (Desc+ITC) | 0.8841 | 0.9112 |
| EvalMI-Test (Stratified 500) | Layer 4 MAR-TTA (Ours) | 0.8870 | 0.9134 |
| EvalMI-Test (Stratified 500) | Layer 10 Zero-Shot | 0.8832 | 0.9063 |
| EvalMI-Test (Stratified 500) | Layer 10 Phase-2 TTA (Desc+ITC) | 0.8813 | 0.9032 |
| EvalMI-Test (Stratified 500) | Layer 10 MAR-TTA (Ours) | 0.8855 | 0.9068 |
| EvalMI-Test (Stratified 500) | Dual (L4+L10) Zero-Shot | 0.8937 | 0.9182 |
| EvalMI-Test (Stratified 500) | Dual (L4+L10) Phase-2 TTA | 0.8927 | 0.9166 |
| EvalMI-Test (Stratified 500) | Dual (L4+L10) MAR-TTA (Ours) | 0.8954 | 0.9184 |
| EvalMI-Test (Stratified 500) | Dual (L4+L10) MAR-TTA + Ret-Ens | 0.8826 | 0.9100 |

- **Unified MAR Q-Eval Full Test (`qeval_full_test_summary.json`, 8,566 imgs)**: Zero-Shot `0.3474 / 0.3510`, Pure TTA `0.3441 / 0.3477`, MAR-TTA `0.3479 / 0.3515` (`Other`: `0.3453->0.3460`, `Stable Diffusion`: `0.2840->0.2845`, `Midjourney`: `0.2789->0.2799`, `DALL-E`: `0.2789->0.2783`).


---
## Part III — Stage 1 MetaNet, Router, Retrieval & Gallery Compression Ablations

### III.1 MetaNet Loss Ablation (Leave-One-Out & Single-Loss on `800` & `Sub300`)

Sources: [ablation_stage1_metanet_loo_wide.csv](file:///home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/ablation_stage1_metanet_loo_wide.csv), [stageA1_teacher_screen.csv](file:///home/ovais/QFormer_IQA_TTA/checkpoints/master_ablations_2026/stageA1_teacher_screen.csv), [final_4loss_stage1_summary.csv](file:///home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/final_4loss_stage1_summary.csv)

**Wide-Format MetaNet 10-Loss LOO & Single-Loss Standalone `MG4` / `Prior` (`ablation_stage1_metanet_loo_wide.csv`):**

| Block | Experiment | Val800 MG4 | AGHI Prior | A20K Prior | QEval Prior | HPD Prior | Mean OOD MG4 | Mean OOD Prior | Delta OOD Prior |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Block1_Full | 00_Full_10Loss_Unified_MOS | 0.8105 | 0.5202 | 0.6476 | 0.3612 | 0.6261 | 0.4802 | 0.5388 | 0.0 |
| Block1_LOO | LOO_01_w/o_L_MSE (w_mse=0) | 0.8049 | 0.5167 | 0.6433 | 0.3607 | 0.6203 | 0.4675 | 0.5353 | -0.0035 |
| Block1_LOO | LOO_02_w/o_L_Rank (w_rank=0) | 0.8074 | 0.5176 | 0.6451 | 0.3612 | 0.6214 | 0.471 | 0.5363 | -0.0025 |
| Block1_LOO | LOO_03_w/o_L_KL (w_kl=0) | 0.8094 | 0.5184 | 0.6453 | 0.3613 | 0.6209 | 0.4713 | 0.5365 | -0.0023 |
| Block1_LOO | LOO_04_w/o_L_Bal (w_bal=0) | 0.8106 | 0.5202 | 0.6477 | 0.3611 | 0.6261 | 0.4802 | 0.5388 | 0.0 |
| Block1_LOO | LOO_05_w/o_Entropy (w_ent=0) | 0.8106 | 0.5201 | 0.6477 | 0.3609 | 0.626 | 0.4803 | 0.5387 | -0.0001 |
| Block1_LOO | LOO_06_w/o_L_MOS_BT (w_mbt=0) | 0.8114 | 0.5207 | 0.6463 | 0.3635 | 0.6273 | 0.4816 | 0.5394 | 0.0006 |
| Block1_LOO | LOO_07_w/o_L_Blk4x32 (w_blk=0) | 0.8117 | 0.5194 | 0.6488 | 0.3625 | 0.6226 | 0.477 | 0.5383 | -0.0005 |
| Block1_LOO | LOO_08_w/o_L_Cos_Rank (w_cos_rank=0) | 0.81 | 0.5195 | 0.6479 | 0.3608 | 0.627 | 0.4805 | 0.5388 | 0.0 |
| Block1_LOO | LOO_09_w/o_L_Cos_Corr (w_cos_corr=0) | 0.8225 | 0.5274 | 0.6468 | 0.368 | 0.6178 | 0.4797 | 0.54 | 0.0012 |
| Block1_LOO | LOO_10_w/o_L_Cos_Cal (w_cos_cal=0) | 0.8339 | 0.5348 | 0.6672 | 0.3715 | 0.6294 | 0.5059 | 0.5507 | 0.0119 |
| Block1_GroupLOO | LOO_11_w/o_All_3_Cos_Losses | 0.8402 | 0.5456 | 0.6678 | 0.3758 | 0.6148 | 0.4938 | 0.551 | 0.0122 |
| Block1_GroupLOO | LOO_12_w/o_0.08_ycos_Blend (alpha=0) | 0.7205 | 0.4936 | 0.615 | 0.3369 | 0.5923 | 0.3507 | 0.5094 | -0.0294 |
| Block2_Minimal | MIN_01_Only_L_MSE (1 loss) | 0.8162 | 0.5259 | 0.6845 | 0.3424 | 0.5972 | 0.4409 | 0.5375 | -0.0013 |
| Block2_Minimal | MIN_02_2Loss_MSE_plus_CosCal | 0.8106 | 0.5062 | 0.6455 | 0.3354 | 0.6195 | 0.4397 | 0.5266 | -0.0122 |
| Block2_Minimal | MIN_03_3Loss_MSE_BT_CosCal | 0.8142 | 0.5174 | 0.6412 | 0.3557 | 0.6112 | 0.4483 | 0.5314 | -0.0074 |
| Block2_Minimal | MIN_04_4Loss_MSE_KL_BT_CosCal | 0.8103 | 0.5194 | 0.6444 | 0.3614 | 0.611 | 0.4595 | 0.534 | -0.0048 |

**Stage A1 Teacher Screening (`stageA1_teacher_screen.csv`, `Sub300`, 15 steps):**

| Teacher | Prior Mix | Dataset | Standalone y_mg4 | ZS SRCC | Pure S15 (Gain) | Blend S15 (Gain) |
| --- | --- | --- | --- | --- | --- | --- |
| M0_Locked_Full4 | Mix_50S1_50MG4 | EvalMI-Val (Sub300) | 0.8515 | 0.872 | 0.8673 (-0.0047) | 0.8612 (-0.0108) |
| M0_Locked_Full4 | Mix_50S1_50MG4 | AGHI-QA (Sub300) | 0.436 | 0.4686 | 0.4924 (0.0238) | 0.5221 (0.0536) |
| M0_Locked_Full4 | Mix_50S1_50MG4 | Q-Eval (Sub300) | 0.3699 | 0.3557 | 0.3758 (0.02) | 0.3982 (0.0425) |
| M0_Locked_Full4 | Mix_50S1_50MG4 | AGIQA-20K (Sub300) | 0.6396 | 0.7863 | 0.7886 (0.0023) | 0.7892 (0.0029) |
| M0_Locked_Full4 | Pure_100MG4 | EvalMI-Val (Sub300) | 0.8515 | 0.872 | 0.87 (-0.002) | 0.8703 (-0.0017) |
| M0_Locked_Full4 | Pure_100MG4 | AGHI-QA (Sub300) | 0.436 | 0.4686 | 0.486 (0.0174) | 0.49 (0.0215) |
| M0_Locked_Full4 | Pure_100MG4 | Q-Eval (Sub300) | 0.3699 | 0.3557 | 0.3714 (0.0157) | 0.3801 (0.0243) |
| M0_Locked_Full4 | Pure_100MG4 | AGIQA-20K (Sub300) | 0.6396 | 0.7863 | 0.79 (0.0037) | 0.7883 (0.002) |
| M1_LOO_NoMOSBT | Mix_50S1_50MG4 | EvalMI-Val (Sub300) | 0.8557 | 0.872 | 0.8659 (-0.0061) | 0.8597 (-0.0123) |
| M1_LOO_NoMOSBT | Mix_50S1_50MG4 | AGHI-QA (Sub300) | 0.4567 | 0.4686 | 0.5001 (0.0315) | 0.5266 (0.058) |
| M1_LOO_NoMOSBT | Mix_50S1_50MG4 | Q-Eval (Sub300) | 0.369 | 0.3557 | 0.3824 (0.0267) | 0.3993 (0.0436) |
| M1_LOO_NoMOSBT | Mix_50S1_50MG4 | AGIQA-20K (Sub300) | 0.692 | 0.7863 | 0.7908 (0.0045) | 0.7883 (0.0019) |
| M2_Clean_MSERank | Mix_50S1_50MG4 | EvalMI-Val (Sub300) | 0.8645 | 0.872 | 0.8659 (-0.0061) | 0.8596 (-0.0124) |
| M2_Clean_MSERank | Mix_50S1_50MG4 | AGHI-QA (Sub300) | 0.4216 | 0.4686 | 0.5064 (0.0378) | 0.5287 (0.0601) |
| M2_Clean_MSERank | Mix_50S1_50MG4 | Q-Eval (Sub300) | 0.3565 | 0.3557 | 0.39 (0.0343) | 0.4028 (0.0471) |
| M2_Clean_MSERank | Mix_50S1_50MG4 | AGIQA-20K (Sub300) | 0.7409 | 0.7863 | 0.7917 (0.0054) | 0.7893 (0.003) |
| M2_Clean_MSERank | Pure_100MG4 | EvalMI-Val (Sub300) | 0.8645 | 0.872 | 0.8713 (-0.0007) | 0.8714 (-0.0006) |
| M2_Clean_MSERank | Pure_100MG4 | AGHI-QA (Sub300) | 0.4216 | 0.4686 | 0.4801 (0.0116) | 0.4826 (0.014) |
| M2_Clean_MSERank | Pure_100MG4 | Q-Eval (Sub300) | 0.3565 | 0.3557 | 0.38 (0.0242) | 0.3831 (0.0274) |
| M2_Clean_MSERank | Pure_100MG4 | AGIQA-20K (Sub300) | 0.7409 | 0.7863 | 0.7927 (0.0064) | 0.7899 (0.0036) |
| M3_Only_Rank_SrcCal | Mix_50S1_50MG4 | EvalMI-Val (Sub300) | 0.8706 | 0.872 | 0.8711 (-0.0009) | 0.8698 (-0.0022) |
| M3_Only_Rank_SrcCal | Mix_50S1_50MG4 | AGHI-QA (Sub300) | 0.4359 | 0.4686 | 0.4901 (0.0215) | 0.5106 (0.042) |
| M3_Only_Rank_SrcCal | Mix_50S1_50MG4 | Q-Eval (Sub300) | 0.3562 | 0.3557 | 0.3689 (0.0131) | 0.388 (0.0322) |
| M3_Only_Rank_SrcCal | Mix_50S1_50MG4 | AGIQA-20K (Sub300) | 0.7216 | 0.7863 | 0.7893 (0.003) | 0.7912 (0.0048) |

### III.2 Router Architecture, Unshared vs Shared Projection & Uniform `0.25` Baseline

Sources: [ablation_pure_cls_prompt_metanet.csv](file:///home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/ablation_pure_cls_prompt_metanet.csv), [ablation_unshared_vs_shared_768_to_128_metanet.csv](file:///home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/ablation_unshared_vs_shared_768_to_128_metanet.csv), [ablation_uniform025_vs_metanet_pipeline_a_800.csv](file:///home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/ablation_uniform025_vs_metanet_pipeline_a_800.csv), [stageA3_aspect_and_router_screen.csv](file:///home/ovais/QFormer_IQA_TTA/checkpoints/master_ablations_2026/stageA3_aspect_and_router_screen.csv)

**Router Architecture Screen (`stageA3_aspect_and_router_screen.csv`, `Router_Arch` on `Sub300`):**

| Router Variant | Dataset | Standalone y_mg4 | ZS SRCC | Pure S15 (Gain) | Blend S15 (Gain) |
| --- | --- | --- | --- | --- | --- |
| Router_00_Uniform_025 | EvalMI-Val (Sub300) | 0.467 | 0.872 | 0.87 (-0.002) | 0.8679 (-0.0041) |
| Router_00_Uniform_025 | AGHI-QA (Sub300) | 0.2552 | 0.4686 | 0.4881 (0.0195) | 0.5197 (0.0511) |
| Router_00_Uniform_025 | Q-Eval (Sub300) | 0.3158 | 0.3557 | 0.3674 (0.0116) | 0.3939 (0.0381) |
| Router_00_Uniform_025 | AGIQA-20K (Sub300) | 0.4651 | 0.7863 | 0.7886 (0.0022) | 0.7893 (0.003) |
| Router_01_Prompt_Only_128D | EvalMI-Val (Sub300) | 0.8613 | 0.872 | 0.8653 (-0.0067) | 0.8595 (-0.0125) |
| Router_01_Prompt_Only_128D | AGHI-QA (Sub300) | 0.4559 | 0.4686 | 0.5095 (0.0409) | 0.5355 (0.0669) |
| Router_01_Prompt_Only_128D | Q-Eval (Sub300) | 0.367 | 0.3557 | 0.3882 (0.0325) | 0.4035 (0.0477) |
| Router_01_Prompt_Only_128D | AGIQA-20K (Sub300) | 0.6734 | 0.7863 | 0.791 (0.0047) | 0.7874 (0.0011) |
| Router_02_Linear_Concat_256D | EvalMI-Val (Sub300) | 0.865 | 0.872 | 0.8665 (-0.0056) | 0.861 (-0.011) |
| Router_02_Linear_Concat_256D | AGHI-QA (Sub300) | 0.4171 | 0.4686 | 0.5049 (0.0363) | 0.5263 (0.0578) |
| Router_02_Linear_Concat_256D | Q-Eval (Sub300) | 0.3556 | 0.3557 | 0.3887 (0.0329) | 0.4013 (0.0455) |
| Router_02_Linear_Concat_256D | AGIQA-20K (Sub300) | 0.7445 | 0.7863 | 0.7916 (0.0053) | 0.7896 (0.0032) |
| Router_03_Full_Hadamard_384D | EvalMI-Val (Sub300) | 0.867 | 0.872 | 0.865 (-0.007) | 0.8589 (-0.0131) |
| Router_03_Full_Hadamard_384D | AGHI-QA (Sub300) | 0.4225 | 0.4686 | 0.5067 (0.0381) | 0.528 (0.0594) |
| Router_03_Full_Hadamard_384D | Q-Eval (Sub300) | 0.355 | 0.3557 | 0.3897 (0.034) | 0.4021 (0.0464) |
| Router_03_Full_Hadamard_384D | AGIQA-20K (Sub300) | 0.7368 | 0.7863 | 0.7916 (0.0053) | 0.7889 (0.0026) |

**Pure CLS+Prompt MetaNet (`ablation_pure_cls_prompt_metanet.csv`, Step 15):**

| Variant | Dataset | Pure Ret | Fused MG4 | Hybrid Prior | Step0 SRCC | TTA S15 SRCC / PLCC |
| --- | --- | --- | --- | --- | --- | --- |
| 0_NoDisc_MetaNet (With A_hat + AE50_Sim Stats) | EvalMI-Val (400) | 0.4374 | 0.6904 | 0.6792 | 0.875 | 0.875 / 0.9151 |
| 1_PureCLS_ViT1408_plus_Prompt768 (Only CLS) | EvalMI-Val (400) | 0.4326 | 0.6901 | 0.6792 | 0.875 | 0.875 / 0.9151 |
| 2_PureCLS_QFormer768_plus_Prompt768 (Only CLS) | EvalMI-Val (400) | 0.4387 | 0.6898 | 0.6794 | 0.875 | 0.875 / 0.9151 |
| 3_PureCLS_BothVis_plus_Prompt768 (Only CLS) | EvalMI-Val (400) | 0.4309 | 0.6907 | 0.6789 | 0.875 | 0.875 / 0.9151 |
| 0_NoDisc_MetaNet (With A_hat + AE50_Sim Stats) | AGHI-QA (800) | 0.2684 | 0.3166 | 0.493 | 0.5538 | 0.5679 / 0.5826 |
| 1_PureCLS_ViT1408_plus_Prompt768 (Only CLS) | AGHI-QA (800) | 0.269 | 0.3162 | 0.4925 | 0.5538 | 0.5678 / 0.5827 |
| 2_PureCLS_QFormer768_plus_Prompt768 (Only CLS) | AGHI-QA (800) | 0.2717 | 0.3148 | 0.4924 | 0.5534 | 0.5674 / 0.5822 |
| 3_PureCLS_BothVis_plus_Prompt768 (Only CLS) | AGHI-QA (800) | 0.2678 | 0.3132 | 0.4925 | 0.5537 | 0.5678 / 0.5829 |
| 0_NoDisc_MetaNet (With A_hat + AE50_Sim Stats) | AGIQA-20K (1320) | 0.4683 | 0.467 | 0.6118 | 0.7664 | 0.7786 / 0.7809 |
| 1_PureCLS_ViT1408_plus_Prompt768 (Only CLS) | AGIQA-20K (1320) | 0.4565 | 0.4548 | 0.6098 | 0.7664 | 0.7789 / 0.7808 |
| 2_PureCLS_QFormer768_plus_Prompt768 (Only CLS) | AGIQA-20K (1320) | 0.468 | 0.4654 | 0.6124 | 0.7664 | 0.7788 / 0.7813 |
| 3_PureCLS_BothVis_plus_Prompt768 (Only CLS) | AGIQA-20K (1320) | 0.4674 | 0.4637 | 0.613 | 0.7664 | 0.7789 / 0.7811 |
| 0_NoDisc_MetaNet (With A_hat + AE50_Sim Stats) | Q-Eval (500) | 0.3001 | 0.3368 | 0.3596 | 0.4078 | 0.4164 / 0.4196 |
| 1_PureCLS_ViT1408_plus_Prompt768 (Only CLS) | Q-Eval (500) | 0.297 | 0.3335 | 0.3593 | 0.4079 | 0.4161 / 0.4192 |
| 2_PureCLS_QFormer768_plus_Prompt768 (Only CLS) | Q-Eval (500) | 0.3037 | 0.3404 | 0.3596 | 0.408 | 0.4164 / 0.4194 |
| 3_PureCLS_BothVis_plus_Prompt768 (Only CLS) | Q-Eval (500) | 0.2983 | 0.3338 | 0.3597 | 0.4077 | 0.4156 / 0.4195 |

**Uniform `0.25` vs MetaNet Peak Summary (`ablation_uniform025_vs_metanet_pipeline_a_800.csv`):**

| Dataset | Method | ZS SRCC | Prior SRCC | Peak Pure@Step | Peak Blend(b=0.25)@Step |
| --- | --- | --- | --- | --- | --- |
| AGIQA-3K (800) | U1_Uniform025_NoMetaNet_WithS1 | 0.8293 | 0.7405 | 0.8337@s19 | 0.8447@s19 |
| AGIQA-3K (800) | U2_Uniform025_GateOnly_WithS1 | 0.8293 | 0.7771 | 0.8324@s19 | 0.8434@s19 |
| AGIQA-3K (800) | U3_Uniform025_PureAspect_NoS1 | 0.8293 | 0.4095 | 0.8321@s18 | 0.8311@s19 |
| AGIQA-3K (800) | M1_MetaNet_Dynamic_WithS1 | 0.8293 | 0.7781 | 0.8322@s16 | 0.8434@s15 |
| AGIQA-3K (800) | M2_MetaNet_Dynamic_NoS1 | 0.8293 | 0.6755 | 0.8303@s13 | 0.8298@s5 |
| AGIQA-20K (800) | U1_Uniform025_NoMetaNet_WithS1 | 0.767 | 0.6154 | 0.7814@s24 | 0.7855@s22 |
| AGIQA-20K (800) | U2_Uniform025_GateOnly_WithS1 | 0.767 | 0.6697 | 0.776@s25 | 0.7811@s25 |
| AGIQA-20K (800) | U3_Uniform025_PureAspect_NoS1 | 0.767 | 0.482 | 0.7791@s24 | 0.7807@s22 |
| AGIQA-20K (800) | M1_MetaNet_Dynamic_WithS1 | 0.767 | 0.6711 | 0.7758@s25 | 0.7811@s25 |
| AGIQA-20K (800) | M2_MetaNet_Dynamic_NoS1 | 0.767 | 0.6603 | 0.7724@s21 | 0.7759@s20 |
| AGHI-QA (800) | U1_Uniform025_NoMetaNet_WithS1 | 0.5253 | 0.4982 | 0.5491@s25 | 0.5742@s25 |
| AGHI-QA (800) | U2_Uniform025_GateOnly_WithS1 | 0.5253 | 0.5442 | 0.5577@s25 | 0.5807@s25 |
| AGHI-QA (800) | U3_Uniform025_PureAspect_NoS1 | 0.5253 | 0.2671 | 0.5495@s25 | 0.5561@s25 |
| AGHI-QA (800) | M1_MetaNet_Dynamic_WithS1 | 0.5253 | 0.5445 | 0.558@s25 | 0.5807@s25 |
| AGHI-QA (800) | M2_MetaNet_Dynamic_NoS1 | 0.5253 | 0.4731 | 0.5556@s25 | 0.5599@s25 |
| Q-Eval (800) | U1_Uniform025_NoMetaNet_WithS1 | 0.3156 | 0.2582 | 0.3241@s25 | 0.3371@s25 |
| Q-Eval (800) | U2_Uniform025_GateOnly_WithS1 | 0.3156 | 0.2865 | 0.3295@s25 | 0.3399@s25 |
| Q-Eval (800) | U3_Uniform025_PureAspect_NoS1 | 0.3156 | 0.2119 | 0.325@s25 | 0.3342@s25 |
| Q-Eval (800) | M1_MetaNet_Dynamic_WithS1 | 0.3156 | 0.2869 | 0.3291@s25 | 0.3395@s25 |
| Q-Eval (800) | M2_MetaNet_Dynamic_NoS1 | 0.3156 | 0.2952 | 0.3247@s25 | 0.3315@s17 |
| HPDv2 (800) | U1_Uniform025_NoMetaNet_WithS1 | 0.718 | 0.578 | 0.7194@s5 | 0.7309@s0 |
| HPDv2 (800) | U2_Uniform025_GateOnly_WithS1 | 0.718 | 0.5981 | 0.7202@s6 | 0.7314@s1 |
| HPDv2 (800) | U3_Uniform025_PureAspect_NoS1 | 0.718 | 0.3472 | 0.7199@s6 | 0.7162@s1 |
| HPDv2 (800) | M1_MetaNet_Dynamic_WithS1 | 0.718 | 0.5993 | 0.7201@s6 | 0.7314@s1 |
| HPDv2 (800) | M2_MetaNet_Dynamic_NoS1 | 0.718 | 0.4585 | 0.7201@s5 | 0.7174@s3 |
| PKU-AIGIQA-4K (800) | U1_Uniform025_NoMetaNet_WithS1 | 0.6308 | 0.124 | 0.6308@s0 | 0.6297@s0 |
| PKU-AIGIQA-4K (800) | U2_Uniform025_GateOnly_WithS1 | 0.6308 | 0.3729 | 0.6308@s0 | 0.6299@s0 |
| PKU-AIGIQA-4K (800) | U3_Uniform025_PureAspect_NoS1 | 0.6308 | 0.0619 | 0.6308@s0 | 0.6299@s0 |
| PKU-AIGIQA-4K (800) | M1_MetaNet_Dynamic_WithS1 | 0.6308 | 0.3724 | 0.6308@s0 | 0.6298@s0 |
| PKU-AIGIQA-4K (800) | M2_MetaNet_Dynamic_NoS1 | 0.6308 | 0.5686 | 0.6308@s0 | 0.6301@s0 |
| EvalMI-Val (800) | U1_Uniform025_NoMetaNet_WithS1 | 0.8784 | 0.713 | 0.8786@s2 | 0.8787@s1 |
| EvalMI-Val (800) | U2_Uniform025_GateOnly_WithS1 | 0.8784 | 0.7693 | 0.8785@s1 | 0.8787@s0 |
| EvalMI-Val (800) | U3_Uniform025_PureAspect_NoS1 | 0.8784 | 0.4694 | 0.8785@s2 | 0.8787@s1 |
| EvalMI-Val (800) | M1_MetaNet_Dynamic_WithS1 | 0.8784 | 0.7695 | 0.8785@s2 | 0.8786@s0 |
| EvalMI-Val (800) | M2_MetaNet_Dynamic_NoS1 | 0.8784 | 0.8539 | 0.8784@s0 | 0.8787@s2 |

**Shared vs Unshared `768->128` Projection in MetaNet (`ablation_unshared_vs_shared_768_to_128_metanet.csv`):**

| Variant | Dataset | ZS SRCC | Cos128 SRCC | MG4 SRCC | Prior SRCC | Step0 SRCC | HPD Cos / MG4 PairAcc% |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1_Shared_768to128 (Unified_MOS) | EvalMI-Train (800) [Meta-Train] | 0.9954 | 0.9948 | 0.9507 | 0.9833 | 0.9954 |  /  |
| 1_Shared_768to128 (Unified_MOS) | EvalMI-Val (400) | 0.875 | 0.875 | 0.7918 | 0.7104 | 0.875 |  /  |
| 1_Shared_768to128 (Unified_MOS) | EvalMI-Val (800) | 0.8788 | 0.8793 | 0.8105 | 0.7364 | 0.8788 |  /  |
| 1_Shared_768to128 (Unified_MOS) | AGHI-QA (800) | 0.5252 | 0.5191 | 0.4548 | 0.5202 | 0.5537 |  /  |
| 1_Shared_768to128 (Unified_MOS) | AGIQA-20K (800) | 0.7647 | 0.7604 | 0.6209 | 0.6476 | 0.7718 |  /  |
| 1_Shared_768to128 (Unified_MOS) | AGIQA-20K-Full (1320) | 0.7595 | 0.7538 | 0.6051 | 0.6471 | 0.7664 |  /  |
| 1_Shared_768to128 (Unified_MOS) | Q-Eval (800) | 0.3638 | 0.3676 | 0.3357 | 0.3612 | 0.3863 |  /  |
| 1_Shared_768to128 (Unified_MOS) | Q-Eval-Sub (500) | 0.3848 | 0.3929 | 0.3946 | 0.3818 | 0.408 |  /  |
| 1_Shared_768to128 (Unified_MOS) | HPDv2 (800) | 0.7179 | 0.7067 | 0.5094 | 0.6261 | 0.7255 | 79.72 / 71.85 |
| 2_Unshared_768to128 (Unified_MOS) | EvalMI-Train (800) [Meta-Train] | 0.9954 | 0.9948 | 0.952 | 0.9834 | 0.9954 |  /  |
| 2_Unshared_768to128 (Unified_MOS) | EvalMI-Val (400) | 0.875 | 0.875 | 0.7931 | 0.7108 | 0.875 |  /  |
| 2_Unshared_768to128 (Unified_MOS) | EvalMI-Val (800) | 0.8788 | 0.8793 | 0.8123 | 0.7371 | 0.8788 |  /  |
| 2_Unshared_768to128 (Unified_MOS) | AGHI-QA (800) | 0.5252 | 0.5253 | 0.4563 | 0.5209 | 0.5538 |  /  |
| 2_Unshared_768to128 (Unified_MOS) | AGIQA-20K (800) | 0.7647 | 0.7631 | 0.6198 | 0.6481 | 0.7718 |  /  |
| 2_Unshared_768to128 (Unified_MOS) | AGIQA-20K-Full (1320) | 0.7595 | 0.7573 | 0.6039 | 0.6472 | 0.7663 |  /  |
| 2_Unshared_768to128 (Unified_MOS) | Q-Eval (800) | 0.3638 | 0.3677 | 0.3378 | 0.3634 | 0.3863 |  /  |
| 2_Unshared_768to128 (Unified_MOS) | Q-Eval-Sub (500) | 0.3848 | 0.3938 | 0.3964 | 0.3839 | 0.408 |  /  |
| 2_Unshared_768to128 (Unified_MOS) | HPDv2 (800) | 0.7179 | 0.7156 | 0.5098 | 0.6263 | 0.7256 | 79.42 / 71.85 |
| 3_Shared_768to128 (3Loss_Only) | EvalMI-Train (800) [Meta-Train] | 0.9954 | 0.9889 | 0.9463 | 0.9829 | 0.9954 |  /  |
| 3_Shared_768to128 (3Loss_Only) | EvalMI-Val (400) | 0.875 | 0.8721 | 0.7961 | 0.7125 | 0.875 |  /  |
| 3_Shared_768to128 (3Loss_Only) | EvalMI-Val (800) | 0.8788 | 0.8778 | 0.8142 | 0.7382 | 0.8788 |  /  |
| 3_Shared_768to128 (3Loss_Only) | AGHI-QA (800) | 0.5252 | 0.5167 | 0.4253 | 0.5174 | 0.5536 |  /  |
| 3_Shared_768to128 (3Loss_Only) | AGIQA-20K (800) | 0.7647 | 0.7567 | 0.5824 | 0.6412 | 0.7716 |  /  |
| 3_Shared_768to128 (3Loss_Only) | AGIQA-20K-Full (1320) | 0.7595 | 0.7512 | 0.5683 | 0.6399 | 0.766 |  /  |
| 3_Shared_768to128 (3Loss_Only) | Q-Eval (800) | 0.3638 | 0.3692 | 0.3266 | 0.3557 | 0.3861 |  /  |
| 3_Shared_768to128 (3Loss_Only) | Q-Eval-Sub (500) | 0.3848 | 0.3946 | 0.3841 | 0.3778 | 0.4077 |  /  |
| 3_Shared_768to128 (3Loss_Only) | HPDv2 (800) | 0.7179 | 0.695 | 0.4587 | 0.6112 | 0.7258 | 79.83 / 69.96 |
| 4_Unshared_768to128 (3Loss_Only) | EvalMI-Train (800) [Meta-Train] | 0.9954 | 0.9827 | 0.9393 | 0.9824 | 0.9954 |  /  |
| 4_Unshared_768to128 (3Loss_Only) | EvalMI-Val (400) | 0.875 | 0.8644 | 0.7854 | 0.7088 | 0.875 |  /  |
| 4_Unshared_768to128 (3Loss_Only) | EvalMI-Val (800) | 0.8788 | 0.8723 | 0.804 | 0.7347 | 0.8788 |  /  |
| 4_Unshared_768to128 (3Loss_Only) | AGHI-QA (800) | 0.5252 | 0.5181 | 0.371 | 0.5084 | 0.5537 |  /  |
| 4_Unshared_768to128 (3Loss_Only) | AGIQA-20K (800) | 0.7647 | 0.761 | 0.5766 | 0.6398 | 0.7711 |  /  |
| 4_Unshared_768to128 (3Loss_Only) | AGIQA-20K-Full (1320) | 0.7595 | 0.7542 | 0.5627 | 0.6384 | 0.7656 |  /  |
| 4_Unshared_768to128 (3Loss_Only) | Q-Eval (800) | 0.3638 | 0.3577 | 0.3067 | 0.3451 | 0.3854 |  /  |
| 4_Unshared_768to128 (3Loss_Only) | Q-Eval-Sub (500) | 0.3848 | 0.3899 | 0.3695 | 0.3706 | 0.4072 |  /  |
| 4_Unshared_768to128 (3Loss_Only) | HPDv2 (800) | 0.7179 | 0.667 | 0.4762 | 0.6119 | 0.7265 | 79.6 / 70.43 |

### III.3 Aspect Leave-One-Out (`stageA3`) & 22-Param Subspace Cartesian Grid

Sources: [stageA3_aspect_and_router_screen.csv](file:///home/ovais/QFormer_IQA_TTA/checkpoints/master_ablations_2026/stageA3_aspect_and_router_screen.csv), [stage2_step15_cartesian_summary.csv](file:///home/ovais/QFormer_IQA_TTA/checkpoints/locked_22param_upgraded_retrain_seed42/stage2_step15_cartesian_summary.csv)

**Aspect Leave-One-Out (`stageA3`, `Aspect_LOO` on `Sub300`):**

| Variant | Dataset | Standalone y_mg4 | ZS SRCC | Pure S15 (Gain) | Blend S15 (Gain) |
| --- | --- | --- | --- | --- | --- |
| Aspect_00_All_4 | EvalMI-Val (Sub300) | 0.8645 | 0.872 | 0.866 (-0.0061) | 0.8595 (-0.0125) |
| Aspect_00_All_4 | AGHI-QA (Sub300) | 0.4216 | 0.4686 | 0.5063 (0.0377) | 0.5286 (0.06) |
| Aspect_00_All_4 | Q-Eval (Sub300) | 0.3565 | 0.3557 | 0.3893 (0.0336) | 0.4029 (0.0471) |
| Aspect_00_All_4 | AGIQA-20K (Sub300) | 0.7409 | 0.7863 | 0.7917 (0.0054) | 0.7892 (0.0029) |
| Aspect_01_LOO_NoTech | EvalMI-Val (Sub300) | 0.8617 | 0.872 | 0.8654 (-0.0066) | 0.8591 (-0.0129) |
| Aspect_01_LOO_NoTech | AGHI-QA (Sub300) | 0.4389 | 0.4686 | 0.5029 (0.0343) | 0.5296 (0.061) |
| Aspect_01_LOO_NoTech | Q-Eval (Sub300) | 0.3496 | 0.3557 | 0.3882 (0.0324) | 0.4004 (0.0447) |
| Aspect_01_LOO_NoTech | AGIQA-20K (Sub300) | 0.7403 | 0.7863 | 0.7907 (0.0044) | 0.7888 (0.0025) |
| Aspect_02_LOO_NoAes | EvalMI-Val (Sub300) | 0.8609 | 0.872 | 0.8662 (-0.0058) | 0.8606 (-0.0114) |
| Aspect_02_LOO_NoAes | AGHI-QA (Sub300) | 0.4249 | 0.4686 | 0.511 (0.0424) | 0.5343 (0.0658) |
| Aspect_02_LOO_NoAes | Q-Eval (Sub300) | 0.3453 | 0.3557 | 0.3872 (0.0315) | 0.3995 (0.0438) |
| Aspect_02_LOO_NoAes | AGIQA-20K (Sub300) | 0.678 | 0.7863 | 0.7944 (0.0081) | 0.7889 (0.0026) |
| Aspect_03_LOO_NoNat | EvalMI-Val (Sub300) | 0.8643 | 0.872 | 0.8655 (-0.0065) | 0.8602 (-0.0118) |
| Aspect_03_LOO_NoNat | AGHI-QA (Sub300) | 0.4059 | 0.4686 | 0.504 (0.0354) | 0.5252 (0.0566) |
| Aspect_03_LOO_NoNat | Q-Eval (Sub300) | 0.3336 | 0.3557 | 0.3864 (0.0307) | 0.3982 (0.0425) |
| Aspect_03_LOO_NoNat | AGIQA-20K (Sub300) | 0.7318 | 0.7863 | 0.7924 (0.0061) | 0.7896 (0.0033) |
| Aspect_04_LOO_NoDef | EvalMI-Val (Sub300) | 0.8647 | 0.872 | 0.8658 (-0.0062) | 0.8595 (-0.0125) |
| Aspect_04_LOO_NoDef | AGHI-QA (Sub300) | 0.4229 | 0.4686 | 0.5034 (0.0348) | 0.5255 (0.0569) |
| Aspect_04_LOO_NoDef | Q-Eval (Sub300) | 0.3768 | 0.3557 | 0.3892 (0.0334) | 0.4048 (0.049) |
| Aspect_04_LOO_NoDef | AGIQA-20K (Sub300) | 0.7521 | 0.7863 | 0.7918 (0.0055) | 0.7891 (0.0028) |

**22-Param Subspace Step-15 Cartesian Grid (`stage2_step15_cartesian_summary.csv`, selected cross-domain splits):**

| Variant | Dataset (N) | ZS (SRCC/PLCC) | Pure S15 (Gain) | Blend b=0.25 S15 (Gain) |
| --- | --- | --- | --- | --- |
| 00_Baseline_PriorMSE | EvalMI-Val (800) (800) | 0.8749 / 0.9120 | 0.8701 / 0.9040 (-0.0047 / -0.0080) | 0.8685 / 0.9071 (-0.0064 / -0.0049) |
| 13_Comb_MSE+GapRank | EvalMI-Val (800) (800) | 0.8749 / 0.9120 | 0.8702 / 0.9052 (-0.0047 / -0.0068) | 0.8657 / 0.9062 (-0.0092 / -0.0058) |
| 16_Comb_Huber+ListNet | EvalMI-Val (800) (800) | 0.8749 / 0.9120 | 0.8661 / 0.9079 (-0.0088 / -0.0041) | 0.8610 / 0.9076 (-0.0138 / -0.0044) |
| 03_Prior-MQGC | EvalMI-Val (800) (800) | 0.8749 / 0.9120 | 0.8728 / 0.9048 (-0.0021 / -0.0072) | 0.8698 / 0.9060 (-0.0050 / -0.0060) |
| 00_Baseline_PriorMSE | AGHI-QA (Full = 800) (800) | 0.5288 / 0.5328 | 0.5499 / 0.5537 (+0.0211 / +0.0210) | 0.5707 / 0.5804 (+0.0419 / +0.0476) |
| 13_Comb_MSE+GapRank | AGHI-QA (Full = 800) (800) | 0.5288 / 0.5328 | 0.5568 / 0.5611 (+0.0280 / +0.0283) | 0.5744 / 0.5847 (+0.0456 / +0.0519) |
| 16_Comb_Huber+ListNet | AGHI-QA (Full = 800) (800) | 0.5288 / 0.5328 | 0.5521 / 0.5530 (+0.0233 / +0.0202) | 0.5709 / 0.5792 (+0.0421 / +0.0465) |
| 03_Prior-MQGC | AGHI-QA (Full = 800) (800) | 0.5288 / 0.5328 | 0.5520 / 0.5577 (+0.0232 / +0.0249) | 0.5707 / 0.5821 (+0.0419 / +0.0493) |
| 00_Baseline_PriorMSE | AGIQA-20K (Full = 1320) (1320) | 0.7656 / 0.7779 | 0.7627 / 0.7791 (-0.0029 / +0.0012) | 0.7733 / 0.7917 (+0.0078 / +0.0139) |
| 13_Comb_MSE+GapRank | AGIQA-20K (Full = 1320) (1320) | 0.7656 / 0.7779 | 0.7629 / 0.7799 (-0.0027 / +0.0021) | 0.7719 / 0.7909 (+0.0064 / +0.0131) |
| 16_Comb_Huber+ListNet | AGIQA-20K (Full = 1320) (1320) | 0.7656 / 0.7779 | 0.7739 / 0.7938 (+0.0083 / +0.0159) | 0.7780 / 0.7999 (+0.0124 / +0.0220) |
| 03_Prior-MQGC | AGIQA-20K (Full = 1320) (1320) | 0.7656 / 0.7779 | 0.7599 / 0.7744 (-0.0057 / -0.0035) | 0.7710 / 0.7879 (+0.0055 / +0.0100) |
| 00_Baseline_PriorMSE | Q-Eval-Full (8566) (8566) | 0.3532 / 0.3603 | 0.3548 / 0.3643 (+0.0015 / +0.0040) | 0.3701 / 0.3777 (+0.0168 / +0.0174) |
| 13_Comb_MSE+GapRank | Q-Eval-Full (8566) (8566) | 0.3532 / 0.3603 | 0.3624 / 0.3712 (+0.0091 / +0.0109) | 0.3741 / 0.3813 (+0.0209 / +0.0211) |
| 16_Comb_Huber+ListNet | Q-Eval-Full (8566) (8566) | 0.3532 / 0.3603 | 0.3687 / 0.3726 (+0.0154 / +0.0123) | 0.3793 / 0.3816 (+0.0260 / +0.0214) |
| 03_Prior-MQGC | Q-Eval-Full (8566) (8566) | 0.3532 / 0.3603 | 0.3518 / 0.3612 (-0.0014 / +0.0010) | 0.3668 / 0.3745 (+0.0136 / +0.0142) |

### III.4 Gallery Compression (`M=3000 -> M=32 KMeans`, 94×), `BERT vs AE50` & Retrieval-Only Prior (`R1/R2/R3`)

Sources: [stageA4_gallery_compression_screen.csv](file:///home/ovais/QFormer_IQA_TTA/checkpoints/master_ablations_2026/stageA4_gallery_compression_screen.csv), [retrieval_only_prior_tta_800_results.csv](file:///home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/retrieval_only_prior_tta_800_results.csv), [ablation_bert_vs_ae50_per_aspect.csv](file:///home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/ablation_bert_vs_ae50_per_aspect.csv), [ablation_bert_vs_ae50_tta_results.csv](file:///home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/ablation_bert_vs_ae50_tta_results.csv)

**Gallery Compression (`stageA4_gallery_compression_screen.csv`, `Sub300`):**

| Gallery Config | M | FP16 KB | Dataset | Standalone y_mg4 | Pure S15 (Gain) | Blend S15 (Gain) |
| --- | --- | --- | --- | --- | --- | --- |
| G_KMeans_M0032 (12.8 KB) | 32 | 12.6 | EvalMI-Val (Sub300) | 0.8626 | 0.8666 (-0.0054) | 0.8608 (-0.0112) |
| G_KMeans_M0032 (12.8 KB) | 32 | 12.6 | AGHI-QA (Sub300) | 0.398 | 0.5067 (0.0381) | 0.5274 (0.0588) |
| G_KMeans_M0032 (12.8 KB) | 32 | 12.6 | Q-Eval (Sub300) | 0.3446 | 0.3888 (0.0331) | 0.401 (0.0453) |
| G_KMeans_M0032 (12.8 KB) | 32 | 12.6 | AGIQA-20K (Sub300) | 0.7496 | 0.7923 (0.006) | 0.791 (0.0047) |
| G_KMeans_M0100 (40.0 KB) | 100 | 39.3 | EvalMI-Val (Sub300) | 0.8623 | 0.8658 (-0.0062) | 0.8598 (-0.0122) |
| G_KMeans_M0100 (40.0 KB) | 100 | 39.3 | AGHI-QA (Sub300) | 0.403 | 0.5066 (0.038) | 0.5283 (0.0597) |
| G_KMeans_M0100 (40.0 KB) | 100 | 39.3 | Q-Eval (Sub300) | 0.3404 | 0.3877 (0.0319) | 0.4005 (0.0447) |
| G_KMeans_M0100 (40.0 KB) | 100 | 39.3 | AGIQA-20K (Sub300) | 0.7402 | 0.7908 (0.0044) | 0.7875 (0.0012) |
| G_Random_M0100 (Control) | 100 | 39.3 | EvalMI-Val (Sub300) | 0.8617 | 0.8655 (-0.0065) | 0.8609 (-0.0111) |
| G_Random_M0100 (Control) | 100 | 39.3 | AGHI-QA (Sub300) | 0.435 | 0.5075 (0.0389) | 0.5298 (0.0612) |
| G_Random_M0100 (Control) | 100 | 39.3 | Q-Eval (Sub300) | 0.3547 | 0.389 (0.0333) | 0.4021 (0.0463) |
| G_Random_M0100 (Control) | 100 | 39.3 | AGIQA-20K (Sub300) | 0.747 | 0.792 (0.0057) | 0.7892 (0.0029) |
| G_KMeans_M0500 (200 KB) | 490 | 192.4 | EvalMI-Val (Sub300) | 0.8632 | 0.8656 (-0.0064) | 0.8597 (-0.0123) |
| G_KMeans_M0500 (200 KB) | 490 | 192.4 | AGHI-QA (Sub300) | 0.406 | 0.5064 (0.0378) | 0.5284 (0.0598) |
| G_KMeans_M0500 (200 KB) | 490 | 192.4 | Q-Eval (Sub300) | 0.3475 | 0.389 (0.0332) | 0.401 (0.0453) |
| G_KMeans_M0500 (200 KB) | 490 | 192.4 | AGIQA-20K (Sub300) | 0.7517 | 0.7923 (0.006) | 0.7907 (0.0044) |
| G_Full_M3000 (1200 KB) | 3000 | 1177.7 | EvalMI-Val (Sub300) | 0.8645 | 0.8659 (-0.0061) | 0.8596 (-0.0124) |
| G_Full_M3000 (1200 KB) | 3000 | 1177.7 | AGHI-QA (Sub300) | 0.4216 | 0.5065 (0.0379) | 0.5285 (0.0599) |
| G_Full_M3000 (1200 KB) | 3000 | 1177.7 | Q-Eval (Sub300) | 0.3565 | 0.3896 (0.0338) | 0.4027 (0.0469) |
| G_Full_M3000 (1200 KB) | 3000 | 1177.7 | AGIQA-20K (Sub300) | 0.7409 | 0.7917 (0.0054) | 0.7894 (0.0031) |

**`BERT_768D` vs `AE50_50D` vs `Dual` Per-Aspect Retrieval (`ablation_bert_vs_ae50_per_aspect.csv`):**

| Dataset | Gallery Space | Tech | Aes | Nat | Def | Uniform4 | MetaGate4 SRCC/PLCC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| EvalMI-Val (400) | BERT_768D_Only | 0.6769 | 0.6749 | 0.6771 | 0.6759 | 0.6777 | 0.6772 / 0.7855 |
| EvalMI-Val (400) | AE50_50D_Only | 0.297 | 0.3469 | 0.2495 | 0.1465 | 0.4117 | 0.4174 / 0.4924 |
| EvalMI-Val (400) | Dual_BERT_plus_AE50 | 0.6617 | 0.6893 | 0.6533 | 0.6208 | 0.6916 | 0.6925 / 0.7953 |
| AGHI-QA (800) | BERT_768D_Only | 0.1207 | 0.0972 | 0.1479 | 0.087 | 0.2176 | 0.2162 / 0.2237 |
| AGHI-QA (800) | AE50_50D_Only | 0.1825 | 0.1965 | 0.1824 | 0.1375 | 0.2858 | 0.2851 / 0.3093 |
| AGHI-QA (800) | Dual_BERT_plus_AE50 | 0.1938 | 0.2251 | 0.2158 | 0.1465 | 0.3212 | 0.3219 / 0.3434 |
| AGIQA-20K (1320) | BERT_768D_Only | 0.2187 | 0.0316 | 0.0961 | 0.0595 | 0.1897 | 0.1842 / 0.2166 |
| AGIQA-20K (1320) | AE50_50D_Only | 0.3789 | 0.2965 | 0.2793 | 0.2793 | 0.4524 | 0.4563 / 0.5251 |
| AGIQA-20K (1320) | Dual_BERT_plus_AE50 | 0.3916 | 0.3016 | 0.2734 | 0.2683 | 0.4488 | 0.4522 / 0.5223 |
| Q-Eval (500) | BERT_768D_Only | 0.2528 | 0.0077 | 0.1361 | 0.096 | 0.2238 | 0.2187 / 0.2082 |
| Q-Eval (500) | AE50_50D_Only | 0.1901 | 0.1347 | 0.2596 | 0.145 | 0.2858 | 0.282 / 0.2844 |
| Q-Eval (500) | Dual_BERT_plus_AE50 | 0.2398 | 0.1315 | 0.2826 | 0.1559 | 0.3057 | 0.301 / 0.3067 |

**Retrieval-Only Prior vs `Old_Mix50` (`retrieval_only_prior_tta_800_results.csv`, peak step per `(Dataset, Method)`):**

| Dataset | Method | ZS SRCC | Prior SRCC | Best Blend(0.20)@Step | Best Pure@Step |
| --- | --- | --- | --- | --- | --- |
| PKU-AIGIQA-4K (800) | Old_Mix50_S1_MG4 | 0.6308 | 0.3724 | 0.6303@s0 | 0.6308@s0 |
| PKU-AIGIQA-4K (800) | R1_RetOnly_MG4 | 0.6308 | 0.5686 | 0.6301@s0 | 0.6308@s0 |
| PKU-AIGIQA-4K (800) | R2_RetOnly_PureGal | 0.6308 | 0.0631 | 0.6301@s0 | 0.6308@s0 |
| PKU-AIGIQA-4K (800) | R3_RetOnly_MG4_PlusGC | 0.6308 | 0.5686 | 0.6301@s0 | 0.6308@s0 |
| AGIQA-3K (800) | Old_Mix50_S1_MG4 | 0.8293 | 0.7781 | 0.8414@s16 | 0.8322@s16 |
| AGIQA-3K (800) | R1_RetOnly_MG4 | 0.8293 | 0.6755 | 0.83@s5 | 0.8303@s13 |
| AGIQA-3K (800) | R2_RetOnly_PureGal | 0.8293 | 0.4239 | 0.8297@s5 | 0.8301@s6 |
| AGIQA-3K (800) | R3_RetOnly_MG4_PlusGC | 0.8293 | 0.6755 | 0.8294@s0 | 0.8296@s3 |
| AGIQA-20K (800) | Old_Mix50_S1_MG4 | 0.767 | 0.6711 | 0.7804@s25 | 0.7758@s25 |
| AGIQA-20K (800) | R1_RetOnly_MG4 | 0.767 | 0.6603 | 0.7757@s21 | 0.7724@s21 |
| AGIQA-20K (800) | R2_RetOnly_PureGal | 0.767 | 0.4873 | 0.7737@s16 | 0.7705@s18 |
| AGIQA-20K (800) | R3_RetOnly_MG4_PlusGC | 0.767 | 0.6603 | 0.7746@s21 | 0.7732@s22 |
| AGHI-QA (800) | Old_Mix50_S1_MG4 | 0.5253 | 0.5445 | 0.5765@s25 | 0.558@s25 |
| AGHI-QA (800) | R1_RetOnly_MG4 | 0.5253 | 0.4731 | 0.5593@s25 | 0.5556@s25 |
| AGHI-QA (800) | R2_RetOnly_PureGal | 0.5253 | 0.273 | 0.5614@s25 | 0.5566@s25 |
| AGHI-QA (800) | R3_RetOnly_MG4_PlusGC | 0.5253 | 0.4731 | 0.5652@s25 | 0.5626@s25 |
| Q-Eval (800) | Old_Mix50_S1_MG4 | 0.3156 | 0.2869 | 0.3374@s25 | 0.3291@s25 |
| Q-Eval (800) | R1_RetOnly_MG4 | 0.3156 | 0.2952 | 0.33@s17 | 0.3247@s25 |
| Q-Eval (800) | R2_RetOnly_PureGal | 0.3156 | 0.2109 | 0.3309@s17 | 0.323@s17 |
| Q-Eval (800) | R3_RetOnly_MG4_PlusGC | 0.3156 | 0.2952 | 0.3475@s25 | 0.3453@s25 |
| HPDv2 (800) | Old_Mix50_S1_MG4 | 0.718 | 0.5993 | 0.7298@s3 | 0.7201@s6 |
| HPDv2 (800) | R1_RetOnly_MG4 | 0.718 | 0.4585 | 0.7189@s2 | 0.7201@s5 |
| HPDv2 (800) | R2_RetOnly_PureGal | 0.718 | 0.3476 | 0.7183@s2 | 0.7204@s5 |
| HPDv2 (800) | R3_RetOnly_MG4_PlusGC | 0.718 | 0.4585 | 0.719@s1 | 0.7196@s5 |
| RichHF-18K (800) | Old_Mix50_S1_MG4 | 0.2182 | 0.1689 | 0.2352@s18 | 0.2349@s17 |
| RichHF-18K (800) | R1_RetOnly_MG4 | 0.2182 | 0.1972 | 0.2334@s17 | 0.2358@s17 |
| RichHF-18K (800) | R2_RetOnly_PureGal | 0.2182 | 0.0603 | 0.2358@s18 | 0.237@s18 |
| RichHF-18K (800) | R3_RetOnly_MG4_PlusGC | 0.2182 | 0.1972 | 0.2186@s16 | 0.22@s13 |
| EvalMI-Val (800) | Old_Mix50_S1_MG4 | 0.8784 | 0.7695 | 0.8795@s0 | 0.8785@s2 |
| EvalMI-Val (800) | R1_RetOnly_MG4 | 0.8784 | 0.8539 | 0.8786@s0 | 0.8784@s0 |
| EvalMI-Val (800) | R2_RetOnly_PureGal | 0.8784 | 0.4818 | 0.8785@s0 | 0.8784@s0 |
| EvalMI-Val (800) | R3_RetOnly_MG4_PlusGC | 0.8784 | 0.8539 | 0.8786@s0 | 0.8784@s0 |

### III.5 Post-Hoc Sigma Matching & L4-vs-L10 Discrepancy Meter

Sources: [ablation_metanet_sigma_selection_and_top10_sigma_match.csv](file:///home/ovais/QFormer_IQA_TTA/checkpoints/linear50_nocot_qwen3vl_attnpool_layer10_full32k_seed42/ablation_nocot_4loss_loo_single/ablation_metanet_sigma_selection_and_top10_sigma_match.csv), [ablation_remove_l4_l10_discrepancy_meter.csv](file:///home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/ablation_remove_l4_l10_discrepancy_meter.csv)

**Discrepancy Meter Ablation (`ablation_remove_l4_l10_discrepancy_meter.csv`):**

| Setting | Dataset | Fused MG4 | Hybrid Prior | Step0 SRCC | TTA Step05 | TTA Step15 SRCC/PLCC |
| --- | --- | --- | --- | --- | --- | --- |
| 1_Full_With_L4L10_Disc (MetaNet + Gate) | EvalMI-Val (400) | 0.6907 | 0.6791 | 0.875 | 0.875 | 0.875 / 0.9151 |
| 2_Remove_Disc_from_MetaNet_Only (NoDisc_MetaNet + Gate) | EvalMI-Val (400) | 0.6904 | 0.6792 | 0.875 | 0.875 | 0.875 / 0.9151 |
| 3_Remove_Disc_from_Gate_Only (MetaNet + NoGate) | EvalMI-Val (400) | 0.6907 | 0.6791 | 0.8723 | 0.8706 | 0.8479 / 0.9043 |
| 4_Remove_Disc_Everywhere (NoDisc_MetaNet + NoGate) | EvalMI-Val (400) | 0.6904 | 0.6792 | 0.8724 | 0.8707 | 0.848 / 0.9044 |
| 1_Full_With_L4L10_Disc (MetaNet + Gate) | AGHI-QA (800) | 0.3113 | 0.4917 | 0.5507 | 0.5515 | 0.56 / 0.5702 |
| 2_Remove_Disc_from_MetaNet_Only (NoDisc_MetaNet + Gate) | AGHI-QA (800) | 0.3166 | 0.493 | 0.5506 | 0.5514 | 0.5598 / 0.5699 |
| 3_Remove_Disc_from_Gate_Only (MetaNet + NoGate) | AGHI-QA (800) | 0.3113 | 0.4917 | 0.5537 | 0.5548 | 0.5674 / 0.5827 |
| 4_Remove_Disc_Everywhere (NoDisc_MetaNet + NoGate) | AGHI-QA (800) | 0.3166 | 0.493 | 0.5538 | 0.5551 | 0.5679 / 0.5826 |
| 1_Full_With_L4L10_Disc (MetaNet + Gate) | AGIQA-20K (1320) | 0.4636 | 0.6125 | 0.7652 | 0.7773 | 0.7776 / 0.7762 |
| 2_Remove_Disc_from_MetaNet_Only (NoDisc_MetaNet + Gate) | AGIQA-20K (1320) | 0.467 | 0.6118 | 0.7651 | 0.7772 | 0.7768 / 0.7751 |
| 3_Remove_Disc_from_Gate_Only (MetaNet + NoGate) | AGIQA-20K (1320) | 0.4636 | 0.6125 | 0.7664 | 0.7785 | 0.7794 / 0.7817 |
| 4_Remove_Disc_Everywhere (NoDisc_MetaNet + NoGate) | AGIQA-20K (1320) | 0.467 | 0.6118 | 0.7664 | 0.7785 | 0.7786 / 0.7809 |
| 1_Full_With_L4L10_Disc (MetaNet + Gate) | Q-Eval (500) | 0.3298 | 0.3566 | 0.4049 | 0.4043 | 0.4121 / 0.418 |
| 2_Remove_Disc_from_MetaNet_Only (NoDisc_MetaNet + Gate) | Q-Eval (500) | 0.3368 | 0.3596 | 0.4049 | 0.4051 | 0.4131 / 0.4193 |
| 3_Remove_Disc_from_Gate_Only (MetaNet + NoGate) | Q-Eval (500) | 0.3298 | 0.3566 | 0.4074 | 0.4076 | 0.415 / 0.4184 |
| 4_Remove_Disc_Everywhere (NoDisc_MetaNet + NoGate) | Q-Eval (500) | 0.3368 | 0.3596 | 0.4078 | 0.4081 | 0.4164 / 0.4196 |

**Selected Sigma Matching (`32K_4Loss_MetaNet`, `ablation_metanet_sigma_selection_and_top10_sigma_match.csv`):**

| Dataset | Method | ZS SRCC | Pseudo SRCC | Step0 b25 SRCC (Gain) |
| --- | --- | --- | --- | --- |
| AGHI-QA (800) | 01_Equal_4Aspect_Avg   (Full3K) | 0.548 | 0.2492 | 0.5456 (-0.0024) |
| AGHI-QA (800) | 02_MetaNet_Weighted_Avg (Full3K, No y_cos) | 0.548 | 0.3241 | 0.5456 (-0.0024) |
| AGHI-QA (800) | 03_MetaNet_Weighted_Avg (Full3K + 0.08 y_cos) | 0.548 | 0.5353 | 0.5504 (0.0024) |
| AGHI-QA (800) | 07_Part1_Most_Sigma_DSRef + 0.08 y_cos (Full3K) | 0.548 | 0.5361 | 0.5515 (0.0035) |
| AGHI-QA (800) | 11_Part2_InterpB_PureSigmaMatch_t05_MostSigma | 0.548 | 0.4216 | 0.5439 (-0.0041) |
| AGHI-QA (800) | 20_Part2_InterpB_SimPlus4DSigmaCos_WAvg + y_cos | 0.548 | 0.5234 | 0.5494 (0.0014) |
| AGIQA-20K (800) | 01_Equal_4Aspect_Avg   (Full3K) | 0.7914 | 0.5709 | 0.7932 (0.0019) |
| AGIQA-20K (800) | 02_MetaNet_Weighted_Avg (Full3K, No y_cos) | 0.7914 | 0.5637 | 0.7921 (0.0008) |
| AGIQA-20K (800) | 03_MetaNet_Weighted_Avg (Full3K + 0.08 y_cos) | 0.7914 | 0.7253 | 0.79 (-0.0014) |
| AGIQA-20K (800) | 07_Part1_Most_Sigma_DSRef + 0.08 y_cos (Full3K) | 0.7914 | 0.6883 | 0.7888 (-0.0025) |
| AGIQA-20K (800) | 11_Part2_InterpB_PureSigmaMatch_t05_MostSigma | 0.7914 | 0.3738 | 0.7826 (-0.0087) |
| AGIQA-20K (800) | 20_Part2_InterpB_SimPlus4DSigmaCos_WAvg + y_cos | 0.7914 | 0.6494 | 0.7907 (-0.0007) |
| Q-Eval (800) | 01_Equal_4Aspect_Avg   (Full3K) | 0.3932 | 0.1674 | 0.3905 (-0.0026) |
| Q-Eval (800) | 02_MetaNet_Weighted_Avg (Full3K, No y_cos) | 0.3932 | 0.2443 | 0.392 (-0.0011) |
| Q-Eval (800) | 03_MetaNet_Weighted_Avg (Full3K + 0.08 y_cos) | 0.3932 | 0.3418 | 0.3872 (-0.006) |
| Q-Eval (800) | 07_Part1_Most_Sigma_DSRef + 0.08 y_cos (Full3K) | 0.3932 | 0.3438 | 0.3884 (-0.0048) |
| Q-Eval (800) | 11_Part2_InterpB_PureSigmaMatch_t05_MostSigma | 0.3932 | 0.3168 | 0.3997 (0.0066) |
| Q-Eval (800) | 20_Part2_InterpB_SimPlus4DSigmaCos_WAvg + y_cos | 0.3932 | 0.3408 | 0.386 (-0.0072) |
| AGHI-QA (800) | 01_Equal_4Aspect_Avg   (Full3K) | 0.5432 | 0.2492 | 0.5437 (0.0006) |
| AGHI-QA (800) | 02_MetaNet_Weighted_Avg (Full3K, No y_cos) | 0.5432 | 0.3334 | 0.5443 (0.0011) |
| AGHI-QA (800) | 03_MetaNet_Weighted_Avg (Full3K + 0.08 y_cos) | 0.5432 | 0.5406 | 0.547 (0.0038) |
| AGHI-QA (800) | 07_Part1_Most_Sigma_DSRef + 0.08 y_cos (Full3K) | 0.5432 | 0.5263 | 0.5455 (0.0023) |
| AGHI-QA (800) | 11_Part2_InterpB_PureSigmaMatch_t05_MostSigma | 0.5432 | 0.3774 | 0.5347 (-0.0084) |
| AGHI-QA (800) | 20_Part2_InterpB_SimPlus4DSigmaCos_WAvg + y_cos | 0.5432 | 0.5179 | 0.5459 (0.0027) |
| AGIQA-20K (800) | 01_Equal_4Aspect_Avg   (Full3K) | 0.7695 | 0.5709 | 0.7742 (0.0047) |
| AGIQA-20K (800) | 02_MetaNet_Weighted_Avg (Full3K, No y_cos) | 0.7695 | 0.5527 | 0.7725 (0.0029) |
| AGIQA-20K (800) | 03_MetaNet_Weighted_Avg (Full3K + 0.08 y_cos) | 0.7695 | 0.6909 | 0.7711 (0.0016) |
| AGIQA-20K (800) | 07_Part1_Most_Sigma_DSRef + 0.08 y_cos (Full3K) | 0.7695 | 0.6469 | 0.7704 (0.0009) |
| AGIQA-20K (800) | 11_Part2_InterpB_PureSigmaMatch_t05_MostSigma | 0.7695 | 0.3726 | 0.7656 (-0.0039) |
| AGIQA-20K (800) | 20_Part2_InterpB_SimPlus4DSigmaCos_WAvg + y_cos | 0.7695 | 0.599 | 0.7701 (0.0006) |
| Q-Eval (800) | 01_Equal_4Aspect_Avg   (Full3K) | 0.331 | 0.1674 | 0.3332 (0.0022) |
| Q-Eval (800) | 02_MetaNet_Weighted_Avg (Full3K, No y_cos) | 0.331 | 0.2492 | 0.3346 (0.0036) |
| Q-Eval (800) | 03_MetaNet_Weighted_Avg (Full3K + 0.08 y_cos) | 0.331 | 0.3428 | 0.3387 (0.0077) |
| Q-Eval (800) | 07_Part1_Most_Sigma_DSRef + 0.08 y_cos (Full3K) | 0.331 | 0.3393 | 0.3403 (0.0093) |
| Q-Eval (800) | 11_Part2_InterpB_PureSigmaMatch_t05_MostSigma | 0.331 | 0.274 | 0.3356 (0.0046) |
| Q-Eval (800) | 20_Part2_InterpB_SimPlus4DSigmaCos_WAvg + y_cos | 0.331 | 0.3358 | 0.3408 (0.0098) |


---
## Part IV — Stage 2 TTA Objective, Params, Steps, Batch, `Beta` & Gating Ablations

### IV.1 Stage 2 TTA 5-Loss Decomposition, Mechanism & Text-Ensemble Sources

Sources: [ablation_5loss_tta_contributions_wide.csv](file:///home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/ablation_5loss_tta_contributions_wide.csv), [stageA2_loss_screen.csv](file:///home/ovais/QFormer_IQA_TTA/checkpoints/master_ablations_2026/stageA2_loss_screen.csv), [ablation1_mechanism_decomposition.csv](file:///home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/ablation1_mechanism_decomposition.csv), [ablation2_txt_ens_sources.csv](file:///home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/ablation2_txt_ens_sources.csv)

**5-Loss Contribution Sweep (All 33 configs, `ablation_5loss_tta_contributions_wide.csv`):**

| Block | Experiment | EvalMI Pure15 / TTA15 | AGHI Pure15 / TTA15 | A20K Pure15 / TTA15 | QEval Pure15 / TTA15 | HPD Pure15 / TTA15 | Mean OOD Pure / TTA Gain |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Block1_SingleLoss | 1.1_Only_L_Desc_L10 (1,0,0,0,0) | 0.878 / 0.878 | 0.5338 / 0.56 | 0.7697 / 0.7757 | 0.3713 / 0.392 | 0.7201 / 0.7267 | 0.0058 / 0.0207 |
| Block1_SingleLoss | 1.2_Only_L_Desc_L4 (0,1,0,0,0) | 0.8792 / 0.8792 | 0.5323 / 0.5599 | 0.7682 / 0.7743 | 0.3622 / 0.3833 | 0.7198 / 0.7274 | 0.0027 / 0.0183 |
| Block1_SingleLoss | 1.3_Only_L_ITC (0,0,1,0,0) | 0.8755 / 0.8755 | 0.5312 / 0.5592 | 0.7793 / 0.7834 | 0.3538 / 0.3766 | 0.6988 / 0.7091 | -0.0021 / 0.0142 |
| Block1_SingleLoss | 1.4_Only_L_Prior_MSE (0,0,0,1,0) | 0.8787 / 0.8787 | 0.5458 / 0.5692 | 0.7727 / 0.7714 | 0.385 / 0.4007 | 0.7307 / 0.7353 | 0.0156 / 0.0262 |
| Block1_SingleLoss | 1.5_Only_L_Cos128_TTA (0,0,0,0,1) | 0.8691 / 0.8691 | 0.5378 / 0.5673 | 0.7294 / 0.7403 | 0.369 / 0.391 | 0.7209 / 0.7271 | -0.0036 / 0.0135 |
| Block2_Attribution | 2.1_Dual_AE50_Only (0.7,0.3,0,0,0) | 0.8781 / 0.8781 | 0.5346 / 0.5616 | 0.7696 / 0.7754 | 0.368 / 0.3887 | 0.7208 / 0.7273 | 0.0053 / 0.0203 |
| Block2_Attribution | 2.2_2Loss_Prior_ITC (0,0,0.5,1.0,0) | 0.876 / 0.876 | 0.5336 / 0.5612 | 0.7776 / 0.7817 | 0.3558 / 0.3784 | 0.7015 / 0.7112 | -0.0008 / 0.0152 |
| Block2_Attribution | 2.3_Dual_AE50_plus_ITC (0.7,0.3,0.5,0,0) | 0.8758 / 0.8758 | 0.53 / 0.557 | 0.7817 / 0.7857 | 0.3576 / 0.3797 | 0.7042 / 0.7135 | 0.0005 / 0.0161 |
| Block2_Attribution | 2.4_Dual_AE50_plus_Prior (0.7,0.3,0,0.4,0) | 0.8782 / 0.8782 | 0.5363 / 0.5631 | 0.7694 / 0.7753 | 0.3697 / 0.3901 | 0.7228 / 0.7287 | 0.0066 / 0.0214 |
| Block2_Attribution | 2.5_Full_w/o_L_ITC (0.7,0.3,0,0.4,0.15) | 0.8754 / 0.8754 | 0.54 / 0.5664 | 0.77 / 0.7756 | 0.3722 / 0.3934 | 0.7224 / 0.7282 | 0.0083 / 0.023 |
| Block2_Attribution | 2.6_Full_5Loss_ITC0.25 (0.7,0.3,0.25,0.4,0.15) | 0.8761 / 0.8761 | 0.5341 / 0.5611 | 0.7786 / 0.7824 | 0.3616 / 0.3835 | 0.711 / 0.7185 | 0.0034 / 0.0185 |
| Block2_Attribution | 2.7_Full_w/o_L_Desc_L10 (0,0.3,0.25,0.4,0.15) | 0.8759 / 0.8759 | 0.5341 / 0.5608 | 0.7787 / 0.7829 | 0.3565 / 0.3804 | 0.7059 / 0.7148 | 0.0009 / 0.0168 |
| Block2_Attribution | 2.8_Full_w/o_L_Desc_L4 (0.7,0,0.25,0.4,0.15) | 0.8755 / 0.8755 | 0.5343 / 0.5619 | 0.7799 / 0.7843 | 0.364 / 0.3848 | 0.7084 / 0.7163 | 0.0038 / 0.0189 |
| Block2_Attribution | 2.9_Full_w/o_L_Prior (0.7,0.3,0.25,0,0.15) | 0.8758 / 0.8758 | 0.5328 / 0.5601 | 0.7788 / 0.7828 | 0.3611 / 0.3827 | 0.7087 / 0.7166 | 0.0025 / 0.0177 |
| Block2_Attribution | 2.10_Full_w/o_L_Cos128 (0.7,0.3,0.25,0.4,0) | 0.8761 / 0.8761 | 0.5308 / 0.5576 | 0.7787 / 0.7827 | 0.3609 / 0.3822 | 0.7107 / 0.7181 | 0.0024 / 0.0172 |
| Block3A_LayerRatio | 3A.1_L10=1.0_L4=0.0 (1.0,0.0,0,0.4,0.15) | 0.875 / 0.875 | 0.539 / 0.5653 | 0.7702 / 0.7758 | 0.3767 / 0.3957 | 0.7223 / 0.7278 | 0.0092 / 0.0233 |
| Block3A_LayerRatio | 3A.2_L10=0.7_L4=0.3 (0.7,0.3,0,0.4,0.15) | 0.8754 / 0.8754 | 0.54 / 0.5664 | 0.77 / 0.7756 | 0.3722 / 0.3934 | 0.7224 / 0.7282 | 0.0083 / 0.023 |
| Block3A_LayerRatio | 3A.3_L10=0.5_L4=0.5 (0.5,0.5,0,0.4,0.15) | 0.8762 / 0.8762 | 0.5394 / 0.5659 | 0.7698 / 0.7756 | 0.3698 / 0.3909 | 0.7222 / 0.7281 | 0.0074 / 0.0222 |
| Block3A_LayerRatio | 3A.4_L10=0.3_L4=0.7 (0.3,0.7,0,0.4,0.15) | 0.877 / 0.877 | 0.5383 / 0.5649 | 0.7693 / 0.7752 | 0.3685 / 0.3891 | 0.7224 / 0.7279 | 0.0067 / 0.0214 |
| Block3A_LayerRatio | 3A.5_L10=0.0_L4=1.0 (0.0,1.0,0,0.4,0.15) | 0.8775 / 0.8775 | 0.5361 / 0.5632 | 0.7682 / 0.7742 | 0.3661 / 0.3869 | 0.7227 / 0.7282 | 0.0054 / 0.0202 |
| Block3B_ITCSweep | 3B.1_wITC=0.00 (0.7,0.3,0.00,0.4,0.15) | 0.8754 / 0.8754 | 0.54 / 0.5664 | 0.77 / 0.7756 | 0.3722 / 0.3934 | 0.7224 / 0.7282 | 0.0083 / 0.023 |
| Block3B_ITCSweep | 3B.2_wITC=0.10 (0.7,0.3,0.10,0.4,0.15) | 0.8759 / 0.8759 | 0.5368 / 0.5631 | 0.7741 / 0.7789 | 0.3655 / 0.386 | 0.7179 / 0.7245 | 0.0057 / 0.0202 |
| Block3B_ITCSweep | 3B.3_wITC=0.25 (0.7,0.3,0.25,0.4,0.15) | 0.8761 / 0.8761 | 0.5341 / 0.5611 | 0.7786 / 0.7824 | 0.3616 / 0.3835 | 0.711 / 0.7185 | 0.0034 / 0.0185 |
| Block3B_ITCSweep | 3B.4_wITC=0.50 (0.7,0.3,0.50,0.4,0.15) | 0.876 / 0.876 | 0.5323 / 0.5598 | 0.7809 / 0.7853 | 0.3593 / 0.3809 | 0.706 / 0.7146 | 0.0017 / 0.0172 |
| Block3B_ITCSweep | 3B.5_wITC=1.00 (0.7,0.3,1.00,0.4,0.15) | 0.8755 / 0.8755 | 0.5323 / 0.5595 | 0.7827 / 0.7861 | 0.3566 / 0.3794 | 0.7031 / 0.712 | 0.0008 / 0.0163 |
| Block3C_PriorSweep | 3C.1_wPri=0.00 (0.7,0.3,0.00,0.00,0.15) | 0.8749 / 0.8749 | 0.5388 / 0.5654 | 0.7701 / 0.776 | 0.3716 / 0.3925 | 0.7206 / 0.7273 | 0.0074 / 0.0224 |
| Block3C_PriorSweep | 3C.2_wPri=0.20 (0.7,0.3,0.00,0.20,0.15) | 0.8751 / 0.8751 | 0.5395 / 0.566 | 0.7701 / 0.7759 | 0.3719 / 0.393 | 0.7219 / 0.7278 | 0.0079 / 0.0228 |
| Block3C_PriorSweep | 3C.3_wPri=0.40 (0.7,0.3,0.00,0.40,0.15) | 0.8754 / 0.8754 | 0.54 / 0.5664 | 0.77 / 0.7756 | 0.3722 / 0.3934 | 0.7224 / 0.7282 | 0.0083 / 0.023 |
| Block3C_PriorSweep | 3C.4_wPri=0.80 (0.7,0.3,0.00,0.80,0.15) | 0.8758 / 0.8758 | 0.5409 / 0.5668 | 0.7698 / 0.7753 | 0.3731 / 0.3935 | 0.7229 / 0.7278 | 0.0088 / 0.0229 |
| Block3D_Cos128Sweep | 3D.1_wCos=0.00 (0.7,0.3,0.00,0.40,0.00) | 0.8782 / 0.8782 | 0.5363 / 0.5631 | 0.7694 / 0.7753 | 0.3697 / 0.3901 | 0.7228 / 0.7287 | 0.0066 / 0.0214 |
| Block3D_Cos128Sweep | 3D.2_wCos=0.05 (0.7,0.3,0.00,0.40,0.05) | 0.8773 / 0.8773 | 0.5379 / 0.5643 | 0.7696 / 0.7754 | 0.3709 / 0.3913 | 0.7226 / 0.7287 | 0.0073 / 0.022 |
| Block3D_Cos128Sweep | 3D.3_wCos=0.15 (0.7,0.3,0.00,0.40,0.15) | 0.8754 / 0.8754 | 0.54 / 0.5664 | 0.77 / 0.7756 | 0.3722 / 0.3934 | 0.7224 / 0.7282 | 0.0083 / 0.023 |
| Block3D_Cos128Sweep | 3D.4_wCos=0.35 (0.7,0.3,0.00,0.40,0.35) | 0.8735 / 0.8735 | 0.5422 / 0.5685 | 0.7703 / 0.776 | 0.3739 / 0.3932 | 0.7222 / 0.7274 | 0.0092 / 0.0234 |

**Stage A2 Loss Screen (`stageA2_loss_screen.csv`, `Sub300`, 15 steps):**

| BS | S1 Teacher | S2 Loss | Dataset | ZS SRCC | Pure S15 (Gain) | Blend S15 (Gain) |
| --- | --- | --- | --- | --- | --- | --- |
| 64 | M2_Clean_MSERank | L0_Full4_RawMSE_WithITC | EvalMI-Val (Sub300) | 0.872 | 0.862 (-0.01) | 0.8631 (-0.0089) |
| 64 | M2_Clean_MSERank | L0_Full4_RawMSE_WithITC | AGHI-QA (Sub300) | 0.4686 | 0.4912 (0.0226) | 0.5221 (0.0536) |
| 64 | M2_Clean_MSERank | L0_Full4_RawMSE_WithITC | Q-Eval (Sub300) | 0.3557 | 0.3697 (0.014) | 0.391 (0.0353) |
| 64 | M2_Clean_MSERank | L0_Full4_RawMSE_WithITC | AGIQA-20K (Sub300) | 0.7863 | 0.7867 (0.0004) | 0.789 (0.0027) |
| 64 | M2_Clean_MSERank | L1_NoITC_Dual_RawMSE | EvalMI-Val (Sub300) | 0.872 | 0.8616 (-0.0104) | 0.8642 (-0.0078) |
| 64 | M2_Clean_MSERank | L1_NoITC_Dual_RawMSE | AGHI-QA (Sub300) | 0.4686 | 0.4915 (0.0229) | 0.5238 (0.0552) |
| 64 | M2_Clean_MSERank | L1_NoITC_Dual_RawMSE | Q-Eval (Sub300) | 0.3557 | 0.367 (0.0113) | 0.3917 (0.036) |
| 64 | M2_Clean_MSERank | L1_NoITC_Dual_RawMSE | AGIQA-20K (Sub300) | 0.7863 | 0.7866 (0.0003) | 0.7886 (0.0023) |
| 64 | M2_Clean_MSERank | L2_Desc50_Plus_Cos128_RawMSE | EvalMI-Val (Sub300) | 0.872 | 0.8612 (-0.0108) | 0.8643 (-0.0077) |
| 64 | M2_Clean_MSERank | L2_Desc50_Plus_Cos128_RawMSE | AGHI-QA (Sub300) | 0.4686 | 0.4895 (0.0209) | 0.5224 (0.0538) |
| 64 | M2_Clean_MSERank | L2_Desc50_Plus_Cos128_RawMSE | Q-Eval (Sub300) | 0.3557 | 0.3661 (0.0104) | 0.3919 (0.0361) |
| 64 | M2_Clean_MSERank | L2_Desc50_Plus_Cos128_RawMSE | AGIQA-20K (Sub300) | 0.7863 | 0.7864 (0.0001) | 0.7892 (0.0029) |
| 64 | M2_Clean_MSERank | L3_Desc50_Plus_Dual_ZSAnch | EvalMI-Val (Sub300) | 0.872 | 0.866 (-0.006) | 0.8598 (-0.0122) |
| 64 | M2_Clean_MSERank | L3_Desc50_Plus_Dual_ZSAnch | AGHI-QA (Sub300) | 0.4686 | 0.5061 (0.0376) | 0.5277 (0.0591) |
| 64 | M2_Clean_MSERank | L3_Desc50_Plus_Dual_ZSAnch | Q-Eval (Sub300) | 0.3557 | 0.3887 (0.0329) | 0.4021 (0.0463) |
| 64 | M2_Clean_MSERank | L3_Desc50_Plus_Dual_ZSAnch | AGIQA-20K (Sub300) | 0.7863 | 0.7923 (0.0059) | 0.7896 (0.0033) |
| 64 | M2_Clean_MSERank | L4_Split_Hybrid_NoITC | EvalMI-Val (Sub300) | 0.872 | 0.8659 (-0.0061) | 0.8596 (-0.0124) |
| 64 | M2_Clean_MSERank | L4_Split_Hybrid_NoITC | AGHI-QA (Sub300) | 0.4686 | 0.5064 (0.0378) | 0.5287 (0.0601) |
| 64 | M2_Clean_MSERank | L4_Split_Hybrid_NoITC | Q-Eval (Sub300) | 0.3557 | 0.39 (0.0343) | 0.4028 (0.0471) |
| 64 | M2_Clean_MSERank | L4_Split_Hybrid_NoITC | AGIQA-20K (Sub300) | 0.7863 | 0.7917 (0.0054) | 0.7893 (0.003) |
| 64 | M2_Clean_MSERank | L5_Desc50_Plus_Cos128_ZSAnch | EvalMI-Val (Sub300) | 0.872 | 0.8663 (-0.0057) | 0.8599 (-0.0121) |
| 64 | M2_Clean_MSERank | L5_Desc50_Plus_Cos128_ZSAnch | AGHI-QA (Sub300) | 0.4686 | 0.5046 (0.036) | 0.5268 (0.0582) |
| 64 | M2_Clean_MSERank | L5_Desc50_Plus_Cos128_ZSAnch | Q-Eval (Sub300) | 0.3557 | 0.3887 (0.033) | 0.4014 (0.0457) |
| 64 | M2_Clean_MSERank | L5_Desc50_Plus_Cos128_ZSAnch | AGIQA-20K (Sub300) | 0.7863 | 0.792 (0.0057) | 0.7896 (0.0033) |
| 16 | M2_Clean_MSERank | L0_Full4_RawMSE_WithITC | EvalMI-Val (Sub300) | 0.872 | 0.8697 (-0.0023) | 0.8668 (-0.0052) |
| 16 | M2_Clean_MSERank | L0_Full4_RawMSE_WithITC | AGHI-QA (Sub300) | 0.4686 | 0.4884 (0.0198) | 0.5215 (0.053) |
| 16 | M2_Clean_MSERank | L0_Full4_RawMSE_WithITC | Q-Eval (Sub300) | 0.3557 | 0.3633 (0.0075) | 0.3828 (0.0271) |
| 16 | M2_Clean_MSERank | L0_Full4_RawMSE_WithITC | AGIQA-20K (Sub300) | 0.7863 | 0.7766 (-0.0097) | 0.7808 (-0.0055) |
| 16 | M2_Clean_MSERank | L1_NoITC_Dual_RawMSE | EvalMI-Val (Sub300) | 0.872 | 0.8669 (-0.0051) | 0.8636 (-0.0084) |
| 16 | M2_Clean_MSERank | L1_NoITC_Dual_RawMSE | AGHI-QA (Sub300) | 0.4686 | 0.4929 (0.0243) | 0.5248 (0.0563) |
| 16 | M2_Clean_MSERank | L1_NoITC_Dual_RawMSE | Q-Eval (Sub300) | 0.3557 | 0.3632 (0.0075) | 0.3818 (0.0261) |
| 16 | M2_Clean_MSERank | L1_NoITC_Dual_RawMSE | AGIQA-20K (Sub300) | 0.7863 | 0.7747 (-0.0116) | 0.7789 (-0.0074) |
| 16 | M2_Clean_MSERank | L2_Desc50_Plus_Cos128_RawMSE | EvalMI-Val (Sub300) | 0.872 | 0.8667 (-0.0053) | 0.8643 (-0.0077) |
| 16 | M2_Clean_MSERank | L2_Desc50_Plus_Cos128_RawMSE | AGHI-QA (Sub300) | 0.4686 | 0.488 (0.0194) | 0.5227 (0.0541) |
| 16 | M2_Clean_MSERank | L2_Desc50_Plus_Cos128_RawMSE | Q-Eval (Sub300) | 0.3557 | 0.3593 (0.0035) | 0.3785 (0.0227) |
| 16 | M2_Clean_MSERank | L2_Desc50_Plus_Cos128_RawMSE | AGIQA-20K (Sub300) | 0.7863 | 0.7749 (-0.0114) | 0.7794 (-0.0069) |
| 16 | M2_Clean_MSERank | L3_Desc50_Plus_Dual_ZSAnch | EvalMI-Val (Sub300) | 0.872 | 0.8512 (-0.0208) | 0.8457 (-0.0263) |
| 16 | M2_Clean_MSERank | L3_Desc50_Plus_Dual_ZSAnch | AGHI-QA (Sub300) | 0.4686 | 0.4859 (0.0173) | 0.5069 (0.0383) |
| 16 | M2_Clean_MSERank | L3_Desc50_Plus_Dual_ZSAnch | Q-Eval (Sub300) | 0.3557 | 0.395 (0.0393) | 0.4037 (0.0479) |
| 16 | M2_Clean_MSERank | L3_Desc50_Plus_Dual_ZSAnch | AGIQA-20K (Sub300) | 0.7863 | 0.8007 (0.0144) | 0.7962 (0.0099) |
| 16 | M2_Clean_MSERank | L4_Split_Hybrid_NoITC | EvalMI-Val (Sub300) | 0.872 | 0.8519 (-0.0201) | 0.8458 (-0.0262) |
| 16 | M2_Clean_MSERank | L4_Split_Hybrid_NoITC | AGHI-QA (Sub300) | 0.4686 | 0.4934 (0.0249) | 0.5113 (0.0427) |
| 16 | M2_Clean_MSERank | L4_Split_Hybrid_NoITC | Q-Eval (Sub300) | 0.3557 | 0.3947 (0.0389) | 0.4025 (0.0467) |
| 16 | M2_Clean_MSERank | L4_Split_Hybrid_NoITC | AGIQA-20K (Sub300) | 0.7863 | 0.8007 (0.0144) | 0.7957 (0.0094) |
| 16 | M2_Clean_MSERank | L5_Desc50_Plus_Cos128_ZSAnch | EvalMI-Val (Sub300) | 0.872 | 0.8519 (-0.0201) | 0.8462 (-0.0258) |
| 16 | M2_Clean_MSERank | L5_Desc50_Plus_Cos128_ZSAnch | AGHI-QA (Sub300) | 0.4686 | 0.4844 (0.0158) | 0.5064 (0.0378) |
| 16 | M2_Clean_MSERank | L5_Desc50_Plus_Cos128_ZSAnch | Q-Eval (Sub300) | 0.3557 | 0.3936 (0.0379) | 0.4028 (0.0471) |
| 16 | M2_Clean_MSERank | L5_Desc50_Plus_Cos128_ZSAnch | AGIQA-20K (Sub300) | 0.7863 | 0.8009 (0.0146) | 0.7961 (0.0098) |

**Mechanism Decomposition at Step 5 (`ablation1_mechanism_decomposition.csv`) & Gated Text-Ensemble Sources (`ablation2_txt_ens_sources.csv`):**

| Dataset | Method (Step 5) | SRCC | PLCC | Delta SRCC | Rel Gain % |
| --- | --- | --- | --- | --- | --- |
| AGHI-QA (800) | M0_Zero_Shot | 0.5252 | 0.533 | 0.0 | 0.0 |
| AGHI-QA (800) | M1_Pure_LDesc_Only | 0.5273 | 0.5368 | 0.0021 | 0.4 |
| AGHI-QA (800) | M2_Pure_LDesc_Plus_ITC | 0.5308 | 0.5352 | 0.0056 | 1.07 |
| AGHI-QA (800) | M3_NoDesc_InLoop_Reg_Only | 0.5515 | 0.5596 | 0.0262 | 4.99 |
| AGHI-QA (800) | M3_LDesc_Plus_InLoop_Pull (Patched Pure) | 0.5302 | 0.5389 | 0.005 | 0.95 |
| AGHI-QA (800) | M4_ZeroShot_Plus_PostBlend (0 Grad Steps) | 0.5473 | 0.5579 | 0.0221 | 4.21 |
| AGHI-QA (800) | M5_PureGrad_M2_Plus_PostBlend | 0.5526 | 0.5604 | 0.0273 | 5.2 |
| AGHI-QA (800) | M6_Full_Best_of_All_V2 | 0.5526 | 0.5632 | 0.0274 | 5.21 |
| AGIQA-20K (1320) | M0_Zero_Shot | 0.7595 | 0.7735 | 0.0 | 0.0 |
| AGIQA-20K (1320) | M1_Pure_LDesc_Only | 0.7625 | 0.7761 | 0.0031 | 0.4 |
| AGIQA-20K (1320) | M2_Pure_LDesc_Plus_ITC | 0.7733 | 0.7822 | 0.0138 | 1.82 |
| AGIQA-20K (1320) | M3_NoDesc_InLoop_Reg_Only | 0.7738 | 0.786 | 0.0144 | 1.89 |
| AGIQA-20K (1320) | M3_LDesc_Plus_InLoop_Pull (Patched Pure) | 0.7729 | 0.7822 | 0.0135 | 1.77 |
| AGIQA-20K (1320) | M4_ZeroShot_Plus_PostBlend (0 Grad Steps) | 0.7653 | 0.7804 | 0.0058 | 0.77 |
| AGIQA-20K (1320) | M5_PureGrad_M2_Plus_PostBlend | 0.7776 | 0.7874 | 0.0181 | 2.38 |
| AGIQA-20K (1320) | M6_Full_Best_of_All_V2 | 0.7776 | 0.7874 | 0.0181 | 2.38 |
| Q-Eval (500) | M0_Zero_Shot | 0.3848 | 0.3951 | 0.0 | 0.0 |
| Q-Eval (500) | M1_Pure_LDesc_Only | 0.3836 | 0.3939 | -0.0013 | -0.33 |
| Q-Eval (500) | M2_Pure_LDesc_Plus_ITC | 0.3785 | 0.3857 | -0.0063 | -1.65 |
| Q-Eval (500) | M3_NoDesc_InLoop_Reg_Only | 0.4098 | 0.4187 | 0.025 | 6.48 |
| Q-Eval (500) | M3_LDesc_Plus_InLoop_Pull (Patched Pure) | 0.3899 | 0.3994 | 0.005 | 1.31 |
| Q-Eval (500) | M4_ZeroShot_Plus_PostBlend (0 Grad Steps) | 0.4025 | 0.4116 | 0.0177 | 4.6 |
| Q-Eval (500) | M5_PureGrad_M2_Plus_PostBlend | 0.3975 | 0.4039 | 0.0127 | 3.3 |
| Q-Eval (500) | M6_Full_Best_of_All_V2 | 0.4053 | 0.4149 | 0.0205 | 5.32 |

### IV.2 Parameter Update Scope (`LN` vs `Query` vs `Both`) & Sequential vs Joint Pipeline

Sources: [ablation_tta_ln_vs_query_vs_both_summary.csv](file:///home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/ablation_tta_ln_vs_query_vs_both_summary.csv), [pipeline_a_sequential_l10only_results.csv](file:///home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/pipeline_a_sequential_l10only_results.csv), [pipeline_b_joint_l10only_results.csv](file:///home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/pipeline_b_joint_l10only_results.csv)

| Method (Params) | Dataset | ZS SRCC | Step5 SRCC | Step10 SRCC | Step15 SRCC | Step25 SRCC / PLCC |
| --- | --- | --- | --- | --- | --- | --- |
| 1_LN_Only (66,048 params) | EvalMI-Val (400) | 0.875 | 0.8713 | 0.8666 | 0.8577 | 0.8473 / 0.8992 |
| 2_Query_Only (24,576 params) | EvalMI-Val (400) | 0.875 | 0.8732 | 0.8721 | 0.8702 | 0.8638 / 0.9151 |
| 3_Both_Query_and_LN (90,624 params, MOS-Cal) | EvalMI-Val (400) | 0.875 | 0.871 | 0.8605 | 0.8481 | 0.8373 / 0.8873 |
| 4_Earlier_Standard_TTA (90,624 params, Prev) | EvalMI-Val (400) | 0.875 | 0.8707 | 0.8605 | 0.8474 | 0.8342 / 0.887 |
| 1_LN_Only (66,048 params) | AGHI-QA (800) | 0.5252 | 0.552 | 0.5581 | 0.5603 | 0.5634 / 0.5773 |
| 2_Query_Only (24,576 params) | AGHI-QA (800) | 0.5252 | 0.5553 | 0.5625 | 0.5689 | 0.5781 / 0.5926 |
| 3_Both_Query_and_LN (90,624 params, MOS-Cal) | AGHI-QA (800) | 0.5252 | 0.5569 | 0.5667 | 0.5718 | 0.5748 / 0.5902 |
| 4_Earlier_Standard_TTA (90,624 params, Prev) | AGHI-QA (800) | 0.5252 | 0.5544 | 0.563 | 0.5671 | 0.5683 / 0.5834 |
| 1_LN_Only (66,048 params) | AGIQA-20K (1320) | 0.7595 | 0.7721 | 0.7793 | 0.7769 | 0.7281 / 0.7469 |
| 2_Query_Only (24,576 params) | AGIQA-20K (1320) | 0.7595 | 0.7707 | 0.7758 | 0.78 | 0.7825 / 0.7946 |
| 3_Both_Query_and_LN (90,624 params, MOS-Cal) | AGIQA-20K (1320) | 0.7595 | 0.7771 | 0.7837 | 0.7729 | 0.7011 / 0.7279 |
| 4_Earlier_Standard_TTA (90,624 params, Prev) | AGIQA-20K (1320) | 0.7595 | 0.7784 | 0.7862 | 0.7791 | 0.7339 / 0.7555 |
| 1_LN_Only (66,048 params) | Q-Eval (500) | 0.3848 | 0.4072 | 0.412 | 0.4158 | 0.418 / 0.4235 |
| 2_Query_Only (24,576 params) | Q-Eval (500) | 0.3848 | 0.4069 | 0.4137 | 0.4194 | 0.4298 / 0.4371 |
| 3_Both_Query_and_LN (90,624 params, MOS-Cal) | Q-Eval (500) | 0.3848 | 0.4101 | 0.4175 | 0.4201 | 0.4214 / 0.4257 |
| 4_Earlier_Standard_TTA (90,624 params, Prev) | Q-Eval (500) | 0.3848 | 0.4081 | 0.4144 | 0.4159 | 0.4142 / 0.418 |

**Sequential vs Joint `L10-Only` Pipeline (`pipeline_a` vs `pipeline_b`):**

| Pipeline | Dataset | ZS SRCC | Prior SRCC | Best Pure@Step (Delta) | Best TTA@Step (Delta) |
| --- | --- | --- | --- | --- | --- |
| Pipeline_A_Sequential_L10Only_MeanPool | EvalMI-Val (800) | 0.8784 | 0.764 | 0.8784@s1 (0.0001) | 0.8784@s1 (0.0001) |
| Pipeline_A_Sequential_L10Only_MeanPool | AGHI-QA (800) | 0.5253 | 0.555 | 0.5546@s25 (0.0293) | 0.5781@s25 (0.0528) |
| Pipeline_A_Sequential_L10Only_MeanPool | AGIQA-20K (800) | 0.767 | 0.6675 | 0.7767@s25 (0.0097) | 0.7812@s25 (0.0142) |
| Pipeline_A_Sequential_L10Only_MeanPool | AGIQA-20K-Full (1320) | 0.7609 | 0.6679 | 0.7743@s25 (0.0134) | 0.7788@s25 (0.018) |
| Pipeline_A_Sequential_L10Only_MeanPool | Q-Eval-Sub (500) | 0.3972 | 0.3541 | 0.4347@s25 (0.0375) | 0.4418@s25 (0.0445) |
| Pipeline_A_Sequential_L10Only_MeanPool | Q-Eval (800) | 0.3742 | 0.3476 | 0.401@s25 (0.0268) | 0.4127@s25 (0.0386) |
| Pipeline_A_Sequential_L10Only_MeanPool | Q-Eval-Full (8566) | 0.3546 | 0.3277 | 0.3615@s20 (0.0069) | 0.3759@s20 (0.0213) |
| Pipeline_A_Sequential_L10Only_MeanPool | HPDv2 (800) | 0.718 | 0.5989 | 0.7196@s5 (0.0016) | 0.7275@s1 (0.0095) |
| Pipeline_B_Joint_L10Only_MeanPool_Plus_MetaNet | EvalMI-Val (800) | 0.8761 | 0.76 | 0.8761@s0 (0.0) | 0.8761@s0 (0.0) |
| Pipeline_B_Joint_L10Only_MeanPool_Plus_MetaNet | AGHI-QA (800) | 0.5241 | 0.5376 | 0.5603@s25 (0.0362) | 0.5809@s25 (0.0567) |
| Pipeline_B_Joint_L10Only_MeanPool_Plus_MetaNet | AGIQA-20K (800) | 0.7633 | 0.6553 | 0.7678@s15 (0.0044) | 0.7729@s10 (0.0096) |
| Pipeline_B_Joint_L10Only_MeanPool_Plus_MetaNet | AGIQA-20K-Full (1320) | 0.7575 | 0.6539 | 0.7629@s15 (0.0054) | 0.7683@s15 (0.0108) |
| Pipeline_B_Joint_L10Only_MeanPool_Plus_MetaNet | Q-Eval-Sub (500) | 0.3973 | 0.3506 | 0.4082@s25 (0.0108) | 0.4252@s20 (0.0279) |

### IV.3 Prior Blending (`beta` 0.0 -> 1.0), Beta Routing Methods, Fused AE-50 Path & MOS-Calibrated Cosine

Sources: [pipeline_a_beta_0_to_1_ablation_results.csv](file:///home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/pipeline_a_beta_0_to_1_ablation_results.csv), [pipeline_a_all_beta_methods_comparison.csv](file:///home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/pipeline_a_all_beta_methods_comparison.csv), [tta_mos_calibrated_cosine_summary.csv](file:///home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/tta_mos_calibrated_cosine_summary.csv)

**`beta` Blend Sweep (`0.0, 0.2, 0.25, 0.5, 0.75, 1.0` across datasets):**

| Dataset | Beta | ZS SRCC | Prior SRCC | Step00 | Step15 | Step25 | Best@Step (Delta vs ZS) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| AGHI-QA (800) | 0.0 | 0.5253 | 0.5445 | 0.5253 | 0.5456 | 0.558 | 0.558@s25 (0.0327) |
| AGHI-QA (800) | 0.2 | 0.5253 | 0.5445 | 0.5491 | 0.5654 | 0.5765 | 0.5765@s25 (0.0512) |
| AGHI-QA (800) | 0.25 | 0.5253 | 0.5445 | 0.5548 | 0.5706 | 0.5807 | 0.5807@s25 (0.0553) |
| AGHI-QA (800) | 0.5 | 0.5253 | 0.5445 | 0.5809 | 0.5915 | 0.5964 | 0.5964@s25 (0.0711) |
| AGHI-QA (800) | 1.0 | 0.5253 | 0.5445 | 0.5445 | 0.5445 | 0.5445 | 0.5445@s0 (0.0192) |
| AGIQA-20K (800) | 0.0 | 0.767 | 0.6711 | 0.767 | 0.7733 | 0.7758 | 0.7758@s25 (0.0088) |
| AGIQA-20K (800) | 0.2 | 0.767 | 0.6711 | 0.7742 | 0.7785 | 0.7804 | 0.7804@s25 (0.0134) |
| AGIQA-20K (800) | 0.25 | 0.767 | 0.6711 | 0.775 | 0.7789 | 0.7811 | 0.7811@s25 (0.0141) |
| AGIQA-20K (800) | 0.5 | 0.767 | 0.6711 | 0.7706 | 0.7729 | 0.7744 | 0.7744@s25 (0.0074) |
| AGIQA-20K (800) | 1.0 | 0.767 | 0.6711 | 0.6711 | 0.6711 | 0.6711 | 0.6711@s0 (-0.0959) |
| Q-Eval (800) | 0.0 | 0.3742 | 0.3336 | 0.3742 | 0.3934 | 0.4037 | 0.4037@s25 (0.0295) |
| Q-Eval (800) | 0.2 | 0.3742 | 0.3336 | 0.3884 | 0.4048 | 0.4123 | 0.4123@s25 (0.0381) |
| Q-Eval (800) | 0.25 | 0.3742 | 0.3336 | 0.392 | 0.4073 | 0.4141 | 0.4141@s20 (0.04) |
| Q-Eval (800) | 0.5 | 0.3742 | 0.3336 | 0.403 | 0.4146 | 0.4192 | 0.4192@s25 (0.045) |
| Q-Eval (800) | 1.0 | 0.3742 | 0.3336 | 0.3336 | 0.3336 | 0.3336 | 0.3336@s0 (-0.0406) |
| HPDv2 (800) | 0.0 | 0.718 | 0.5993 | 0.718 | 0.7173 | 0.7078 | 0.72@s5 (0.002) |
| HPDv2 (800) | 0.2 | 0.718 | 0.5993 | 0.7295 | 0.7265 | 0.7171 | 0.7296@s5 (0.0116) |
| HPDv2 (800) | 0.25 | 0.718 | 0.5993 | 0.7313 | 0.7276 | 0.7181 | 0.7314@s1 (0.0134) |
| HPDv2 (800) | 0.5 | 0.718 | 0.5993 | 0.7255 | 0.7228 | 0.7158 | 0.7255@s0 (0.0075) |
| HPDv2 (800) | 1.0 | 0.718 | 0.5993 | 0.5993 | 0.5993 | 0.5993 | 0.5993@s0 (-0.1187) |

**MOS-Calibrated Cosine vs Uncalibrated (`tta_mos_calibrated_cosine_summary.csv`):**

| Dataset | Method | ZS SRCC | Cos0 SRCC | Prior SRCC | Step05 | Step15 | Step25 SRCC/PLCC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| EvalMI-Val (400) | 0_Baseline_Unaligned_Hadamard | 0.875 | 0.1439 | 0.6798 | 0.8707 | 0.8474 | 0.8342 / 0.887 |
| EvalMI-Val (400) | 1_Uniform_Cosine_Align (cos -> 1) | 0.875 | 0.2311 | 0.6797 | 0.8708 | 0.8479 | 0.834 / 0.8868 |
| EvalMI-Val (400) | 2_MOS_Weighted_BT_Plus_MOS_Cos | 0.875 | 0.865 | 0.6798 | 0.8707 | 0.8481 | 0.8352 / 0.8868 |
| EvalMI-Val (400) | 3_Unified_MOS_Calibrated_Hadamard | 0.875 | 0.875 | 0.7104 | 0.871 | 0.8481 | 0.8373 / 0.8873 |
| AGHI-QA (800) | 0_Baseline_Unaligned_Hadamard | 0.5252 | -0.0698 | 0.4909 | 0.5544 | 0.5671 | 0.5683 / 0.5834 |
| AGHI-QA (800) | 1_Uniform_Cosine_Align (cos -> 1) | 0.5252 | 0.0197 | 0.4922 | 0.5548 | 0.5673 | 0.569 / 0.584 |
| AGHI-QA (800) | 2_MOS_Weighted_BT_Plus_MOS_Cos | 0.5252 | 0.5233 | 0.493 | 0.5547 | 0.5678 | 0.5709 / 0.5857 |
| AGHI-QA (800) | 3_Unified_MOS_Calibrated_Hadamard | 0.5252 | 0.5191 | 0.5202 | 0.5569 | 0.5718 | 0.5748 / 0.5902 |
| AGIQA-20K (1320) | 0_Baseline_Unaligned_Hadamard | 0.7595 | 0.0148 | 0.6164 | 0.7784 | 0.7791 | 0.7339 / 0.7555 |
| AGIQA-20K (1320) | 1_Uniform_Cosine_Align (cos -> 1) | 0.7595 | 0.248 | 0.6155 | 0.7785 | 0.7791 | 0.7345 / 0.7556 |
| AGIQA-20K (1320) | 2_MOS_Weighted_BT_Plus_MOS_Cos | 0.7595 | 0.7536 | 0.6126 | 0.7781 | 0.777 | 0.7202 / 0.7453 |
| AGIQA-20K (1320) | 3_Unified_MOS_Calibrated_Hadamard | 0.7595 | 0.7538 | 0.6471 | 0.7771 | 0.7729 | 0.7011 / 0.7279 |
| Q-Eval (500) | 0_Baseline_Unaligned_Hadamard | 0.3848 | 0.1082 | 0.3569 | 0.4081 | 0.4159 | 0.4142 / 0.418 |
| Q-Eval (500) | 1_Uniform_Cosine_Align (cos -> 1) | 0.3848 | -0.079 | 0.3559 | 0.4085 | 0.4164 | 0.4147 / 0.4178 |
| Q-Eval (500) | 2_MOS_Weighted_BT_Plus_MOS_Cos | 0.3848 | 0.3878 | 0.3567 | 0.4082 | 0.4166 | 0.415 / 0.4187 |
| Q-Eval (500) | 3_Unified_MOS_Calibrated_Hadamard | 0.3848 | 0.3929 | 0.3818 | 0.4101 | 0.4201 | 0.4214 / 0.4257 |

### IV.4 Batch Size (`BS=1, 4, 8, 16, 32, 64`), Episodic vs Online Streaming, & Zero-Oracle Gating

Sources: [ablation_batch_sizes_1_4_8_16_32_64_tta_results.csv](file:///home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/ablation_batch_sizes_1_4_8_16_32_64_tta_results.csv), [stageB3_zero_oracle_gate.csv](file:///home/ovais/QFormer_IQA_TTA/checkpoints/master_ablations_2026/stageB3_zero_oracle_gate.csv), [imagewise_online_6benchmarks_summary.csv](file:///home/ovais/QFormer_IQA_TTA/checkpoints/master_ablations_2026/imagewise_online_6benchmarks_summary.csv), [production_gated_marq_tta_verification.csv](file:///home/ovais/QFormer_IQA_TTA/scratch/production_gated_marq_tta_verification.csv), [production_gated_marq_tta_qeval_verification.csv](file:///home/ovais/QFormer_IQA_TTA/scratch/production_gated_marq_tta_qeval_verification.csv)

**Batch Size Sweep (`1, 4, 8, 16, 32, 64` at peak step `25` or max step per `(dataset, bs)`):**

| Dataset | BS | ZS SRCC | Step15 Pure / TTA | Peak TTA@Step (Delta) |
| --- | --- | --- | --- | --- |
| AGIQA-3K (800) | 1 | 0.8293 | 0.8277 / 0.8336 | 0.8420@s1 (0.0127) |
| AGIQA-3K (800) | 4 | 0.8293 | 0.8325 / 0.8405 | 0.8425@s5 (0.0132) |
| AGIQA-3K (800) | 8 | 0.8293 | 0.8344 / 0.8428 | 0.8435@s25 (0.0142) |
| AGIQA-3K (800) | 16 | 0.8293 | 0.8342 / 0.8440 | 0.8443@s21 (0.0149) |
| AGIQA-3K (800) | 32 | 0.8293 | 0.8329 / 0.8438 | 0.8447@s21 (0.0154) |
| AGIQA-3K (800) | 64 | 0.8293 | 0.8319 / 0.8434 | 0.8434@s15 (0.0141) |
| AGHI-QA (800) | 1 | 0.5253 | 0.5603 / 0.5730 | 0.5830@s25 (0.0577) |
| AGHI-QA (800) | 4 | 0.5253 | 0.5574 / 0.5753 | 0.5783@s21 (0.0530) |
| AGHI-QA (800) | 8 | 0.5253 | 0.5547 / 0.5744 | 0.5793@s23 (0.0540) |
| AGHI-QA (800) | 16 | 0.5253 | 0.5475 / 0.5710 | 0.5781@s25 (0.0528) |
| AGHI-QA (800) | 32 | 0.5253 | 0.5486 / 0.5725 | 0.5842@s25 (0.0589) |
| AGHI-QA (800) | 64 | 0.5253 | 0.5456 / 0.5706 | 0.5807@s25 (0.0554) |
| Q-Eval (800) | 1 | 0.3156 | 0.3177 / 0.3271 | 0.3303@s4 (0.0147) |
| Q-Eval (800) | 4 | 0.3156 | 0.3184 / 0.3320 | 0.3390@s25 (0.0234) |
| Q-Eval (800) | 8 | 0.3156 | 0.3183 / 0.3315 | 0.3323@s25 (0.0167) |
| Q-Eval (800) | 16 | 0.3156 | 0.3148 / 0.3285 | 0.3305@s20 (0.0149) |
| Q-Eval (800) | 32 | 0.3156 | 0.3163 / 0.3294 | 0.3303@s4 (0.0147) |
| Q-Eval (800) | 64 | 0.3156 | 0.3232 / 0.3351 | 0.3395@s25 (0.0239) |
| HPDv2 (800) | 1 | 0.7180 | 0.7302 / 0.7313 | 0.7344@s5 (0.0165) |
| HPDv2 (800) | 4 | 0.7180 | 0.7288 / 0.7332 | 0.7351@s10 (0.0171) |
| HPDv2 (800) | 8 | 0.7180 | 0.7245 / 0.7305 | 0.7326@s6 (0.0146) |
| HPDv2 (800) | 16 | 0.7180 | 0.7224 / 0.7295 | 0.7330@s7 (0.0151) |
| HPDv2 (800) | 32 | 0.7180 | 0.7210 / 0.7292 | 0.7319@s5 (0.0139) |
| HPDv2 (800) | 64 | 0.7180 | 0.7173 / 0.7276 | 0.7314@s1 (0.0134) |

**Zero-Oracle `C3SG` Gate (`stageB3_zero_oracle_gate.csv`):**

| BS | Dataset | Gate Mode | Adapted % | ms/img | ZS | Pure Final (Gain) | Blend Final (Gain) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 16 | EvalMI-Val (400) [In-Domain] | Ungated_Blind_TTA | 100.0 | 116.089 | 0.8745 | 0.8406 (-0.0339) | 0.8356 (-0.039) |
| 16 | EvalMI-Val (400) [In-Domain] | ZeroOracle_C3SG_Gated_TTA | 6.25 | 67.263 | 0.8745 | 0.8727 (-0.0019) | 0.8724 (-0.0021) |
| 16 | AGIQA-3K (800) | Ungated_Blind_TTA | 100.0 | 121.523 | 0.8293 | 0.8338 (0.0045) | 0.8402 (0.0109) |
| 16 | AGIQA-3K (800) | ZeroOracle_C3SG_Gated_TTA | 43.62 | 123.268 | 0.8293 | 0.8283 (-0.001) | 0.8311 (0.0018) |
| 16 | HPDv2 (800) [Prompt-Coherent] | Ungated_Blind_TTA | 100.0 | 153.476 | 79.18 | 78.89 (-0.3) | 78.77 (-0.41) |
| 16 | HPDv2 (800) [Prompt-Coherent] | ZeroOracle_C3SG_Gated_TTA | 51.88 | 148.758 | 79.18 | 78.42 (-0.77) | 78.53 (-0.65) |
| 16 | AGHI-QA (800) | Ungated_Blind_TTA | 100.0 | 183.362 | 0.5253 | 0.5628 (0.0375) | 0.5765 (0.0512) |
| 16 | AGHI-QA (800) | ZeroOracle_C3SG_Gated_TTA | 100.0 | 180.738 | 0.5253 | 0.5628 (0.0375) | 0.5794 (0.0541) |
| 16 | Q-Eval-Sub (500) | Ungated_Blind_TTA | 100.0 | 114.201 | 0.3972 | 0.4185 (0.0213) | 0.4159 (0.0186) |
| 16 | Q-Eval-Sub (500) | ZeroOracle_C3SG_Gated_TTA | 100.0 | 113.505 | 0.3972 | 0.4185 (0.0213) | 0.4146 (0.0173) |
| 16 | AGIQA-20K (1320) | Ungated_Blind_TTA | 100.0 | 113.868 | 0.7609 | 0.7722 (0.0113) | 0.7696 (0.0087) |
| 16 | AGIQA-20K (1320) | ZeroOracle_C3SG_Gated_TTA | 100.0 | 114.911 | 0.7609 | 0.7722 (0.0113) | 0.7689 (0.008) |
| 64 | EvalMI-Val (400) [In-Domain] | Ungated_Blind_TTA | 100.0 | 54.812 | 0.8745 | 0.8552 (-0.0193) | 0.8493 (-0.0252) |
| 64 | EvalMI-Val (400) [In-Domain] | ZeroOracle_C3SG_Gated_TTA | 6.25 | 31.247 | 0.8745 | 0.873 (-0.0015) | 0.8728 (-0.0017) |
| 64 | AGIQA-3K (800) | Ungated_Blind_TTA | 100.0 | 31.426 | 0.8293 | 0.8363 (0.007) | 0.8441 (0.0148) |
| 64 | AGIQA-3K (800) | ZeroOracle_C3SG_Gated_TTA | 43.62 | 29.395 | 0.8293 | 0.8305 (0.0012) | 0.8339 (0.0046) |
| 64 | HPDv2 (800) [Prompt-Coherent] | Ungated_Blind_TTA | 100.0 | 27.899 | 79.18 | 78.71 (-0.47) | 79.24 (0.06) |
| 64 | HPDv2 (800) [Prompt-Coherent] | ZeroOracle_C3SG_Gated_TTA | 51.88 | 24.479 | 79.18 | 78.83 (-0.35) | 79.07 (-0.12) |
| 64 | AGHI-QA (800) | Ungated_Blind_TTA | 100.0 | 31.959 | 0.5253 | 0.5624 (0.0371) | 0.5789 (0.0536) |
| 64 | AGHI-QA (800) | ZeroOracle_C3SG_Gated_TTA | 100.0 | 32.478 | 0.5253 | 0.5624 (0.0371) | 0.5823 (0.057) |
| 64 | Q-Eval-Sub (500) | Ungated_Blind_TTA | 100.0 | 62.667 | 0.3972 | 0.4304 (0.0332) | 0.4299 (0.0326) |
| 64 | Q-Eval-Sub (500) | ZeroOracle_C3SG_Gated_TTA | 100.0 | 62.731 | 0.3972 | 0.4304 (0.0332) | 0.4287 (0.0315) |
| 64 | AGIQA-20K (1320) | Ungated_Blind_TTA | 100.0 | 57.712 | 0.7609 | 0.7777 (0.0169) | 0.7779 (0.0171) |
| 64 | AGIQA-20K (1320) | ZeroOracle_C3SG_Gated_TTA | 100.0 | 57.604 | 0.7609 | 0.7777 (0.0169) | 0.7772 (0.0163) |

**BS=1 Episodic vs Online Streaming No-Reset vs Online EMA-Anchor (`imagewise_online_6benchmarks_summary.csv`):**

| Dataset | Method | ZS SRCC | Pure SRCC (Gain) | Blend SRCC (Gain) | ms/img |
| --- | --- | --- | --- | --- | --- |
| Q-Eval (1000) | 0_ZeroShot | 0.3385 | 0.3385 (0.0) | 0.336 (-0.0025) | — |
| Q-Eval (1000) | Ref_BS64_Episodic (T=25) | 0.3385 | 0.3447 (0.0062) | 0.3372 (-0.0013) | — |
| Q-Eval (1000) | ModeA_BS1_Episodic (T=5) | 0.3385 | 0.3427 (0.0043) | 0.3389 (0.0004) | — |
| Q-Eval (1000) | ModeB_BS1_Online_NoReset (K=1) | 0.3385 | 0.3439 (0.0054) | 0.3408 (0.0023) | 99.81 |
| Q-Eval (1000) | ModeC_BS1_Online_Gated_C3SG (K=1) | 0.3385 | 0.339 (0.0005) | 0.3364 (-0.0021) | 99.14 |
| Q-Eval (1000) | ModeC_BS1_Online_Gated_C3SG (K=3) | 0.3385 | 0.3396 (0.0011) | 0.3359 (-0.0026) | 233.34 |
| AGHI-QA (800) | 0_ZeroShot | 0.5253 | 0.5253 (0.0) | 0.5325 (0.0072) | — |
| AGHI-QA (800) | Ref_BS64_Episodic (T=25) | 0.5253 | 0.5421 (0.0168) | 0.5442 (0.0189) | — |
| AGHI-QA (800) | ModeA_BS1_Episodic (T=5) | 0.5253 | 0.532 (0.0067) | 0.5373 (0.012) | — |
| AGHI-QA (800) | ModeB_BS1_Online_NoReset (K=1) | 0.5253 | 0.542 (0.0167) | 0.5474 (0.0221) | 99.08 |
| AGHI-QA (800) | ModeC_BS1_Online_Gated_C3SG (K=1) | 0.5253 | 0.527 (0.0017) | 0.534 (0.0087) | 98.08 |
| AGHI-QA (800) | ModeC_BS1_Online_Gated_C3SG (K=3) | 0.5253 | 0.5313 (0.006) | 0.5368 (0.0115) | 231.64 |
| AGIQA-20K (1320) | 0_ZeroShot | 0.7609 | 0.7609 (0.0) | 0.7638 (0.0029) | — |
| AGIQA-20K (1320) | Ref_BS64_Episodic (T=25) | 0.7609 | 0.7766 (0.0157) | 0.7736 (0.0128) | — |
| AGIQA-20K (1320) | ModeA_BS1_Episodic (T=5) | 0.7609 | 0.7658 (0.0049) | 0.7663 (0.0055) | — |
| AGIQA-20K (1320) | ModeB_BS1_Online_NoReset (K=1) | 0.7609 | 0.7611 (0.0002) | 0.7652 (0.0043) | 100.37 |
| AGIQA-20K (1320) | ModeC_BS1_Online_Gated_C3SG (K=1) | 0.7609 | 0.7617 (0.0008) | 0.7646 (0.0037) | 100.57 |
| AGIQA-20K (1320) | ModeC_BS1_Online_Gated_C3SG (K=3) | 0.7609 | 0.763 (0.0021) | 0.7647 (0.0038) | 236.54 |
| AGIQA-3K (800) | 0_ZeroShot | 0.8293 | 0.8293 (0.0) | 0.8286 (-0.0007) | — |
| AGIQA-3K (800) | Ref_BS64_Episodic (T=20) | 0.8293 | 0.8274 (-0.0019) | 0.8264 (-0.0029) | — |
| AGIQA-3K (800) | ModeA_BS1_Episodic (T=5) | 0.8293 | 0.8236 (-0.0057) | 0.8232 (-0.0061) | — |
| AGIQA-3K (800) | ModeB_BS1_Online_NoReset (K=1) | 0.8293 | 0.8277 (-0.0016) | 0.8275 (-0.0018) | 99.87 |
| AGIQA-3K (800) | ModeC_BS1_Online_Gated_C3SG (K=1) | 0.8293 | 0.8293 (0.0) | 0.8288 (-0.0005) | 60.87 |
| AGIQA-3K (800) | ModeC_BS1_Online_Gated_C3SG (K=3) | 0.8293 | 0.8298 (0.0005) | 0.8291 (-0.0002) | 120.27 |
| EvalMI-Val (400) [In-Domain] | 0_ZeroShot | 0.8745 | 0.8745 (0.0) | 0.8746 (0.0001) | — |
| EvalMI-Val (400) [In-Domain] | Ref_BS64_Episodic (T=25) | 0.8745 | 0.8721 (-0.0024) | 0.8725 (-0.002) | — |
| EvalMI-Val (400) [In-Domain] | ModeA_BS1_Episodic (T=5) | 0.8745 | 0.8737 (-0.0009) | 0.8736 (-0.0009) | — |
| EvalMI-Val (400) [In-Domain] | ModeB_BS1_Online_NoReset (K=1) | 0.8745 | 0.8731 (-0.0014) | 0.8738 (-0.0007) | 101.28 |
| EvalMI-Val (400) [In-Domain] | ModeC_BS1_Online_Gated_C3SG (K=1) | 0.8745 | 0.8745 (0.0) | 0.8747 (0.0002) | 34.28 |
| EvalMI-Val (400) [In-Domain] | ModeC_BS1_Online_Gated_C3SG (K=3) | 0.8745 | 0.874 (-0.0005) | 0.8742 (-0.0003) | 41.94 |
| HPDv2 (800) [Pairs] | 0_ZeroShot | 79.18 | 79.18 (0.0) | 78.53 (-0.65) | — |
| HPDv2 (800) [Pairs] | Ref_BS64_Episodic (T=15) | 79.18 | 78.83 (-0.35) | 78.59 (-0.59) | — |
| HPDv2 (800) [Pairs] | ModeA_BS1_Episodic (T=5) | 79.18 | 79.42 (0.24) | 78.83 (-0.35) | — |
| HPDv2 (800) [Pairs] | ModeB_BS1_Online_NoReset (K=1) | 79.18 | 79.52 (0.34) | 78.73 (-0.45) | 99.83 |
| HPDv2 (800) [Pairs] | ModeC_BS1_Online_Gated_C3SG (K=1) | 79.18 | 79.06 (-0.12) | 78.59 (-0.59) | 66.14 |
| HPDv2 (800) [Pairs] | ModeC_BS1_Online_Gated_C3SG (K=3) | 79.18 | 79.14 (-0.04) | 78.56 (-0.62) | 137.74 |

**Production Gated `MARQ-TTA` Verification (`0%`, `50%`, `100%` skip target):**

| Dataset | Blend Mode | Steps | Target Skip % | ZS SRCC | Final SRCC (Delta) | Pure Visual SRCC | Sec |
| --- | --- | --- | --- | --- | --- | --- | --- |
| AGHI-QA (800) | dynamic | 25 | 0.0 | 0.5252 | 0.5781 (0.0529) | 0.5528 | 74.49 |
| AGHI-QA (800) | dynamic | 25 | 0.5 | 0.5252 | 0.5594 (0.0341) | 0.5487 | 74.19 |
| AGHI-QA (800) | dynamic | 25 | 1.0 | 0.5252 | 0.5252 (0.0) | 0.5252 | 0.01 |
| AGHI-QA (800) | pure_visual | 25 | 0.0 | 0.5252 | 0.5528 (0.0276) | 0.5528 | 74.31 |
| AGHI-QA (800) | pure_visual | 25 | 0.5 | 0.5252 | 0.5487 (0.0235) | 0.5487 | 74.33 |
| AGHI-QA (800) | pure_visual | 25 | 1.0 | 0.5252 | 0.5252 (0.0) | 0.5252 | 0.01 |
| AGHI-QA (800) | dynamic | 5 | 0.0 | 0.5252 | 0.5553 (0.0301) | 0.531 | 16.39 |
| AGHI-QA (800) | dynamic | 5 | 0.5 | 0.5252 | 0.5474 (0.0222) | 0.5307 | 16.46 |
| AGHI-QA (800) | dynamic | 5 | 1.0 | 0.5252 | 0.5252 (0.0) | 0.5252 | 0.01 |
| AGHI-QA (800) | pure_visual | 5 | 0.0 | 0.5252 | 0.531 (0.0057) | 0.531 | 16.41 |
| AGHI-QA (800) | pure_visual | 5 | 0.5 | 0.5252 | 0.5307 (0.0055) | 0.5307 | 16.41 |
| AGHI-QA (800) | pure_visual | 5 | 1.0 | 0.5252 | 0.5252 (0.0) | 0.5252 | 0.01 |
| Q-Eval (800) | dynamic | 25 | 0.0 | 0.3638 | 0.4083 (0.0445) | 0.3892 | 107.29 |
| Q-Eval (800) | dynamic | 25 | 0.5 | 0.3638 | 0.3899 (0.0261) | 0.3826 | 107.68 |
| Q-Eval (800) | dynamic | 25 | 1.0 | 0.3638 | 0.3638 (0.0) | 0.3638 | 0.01 |
| Q-Eval (800) | pure_visual | 25 | 0.0 | 0.3638 | 0.3892 (0.0254) | 0.3892 | 107.65 |
| Q-Eval (800) | pure_visual | 25 | 0.5 | 0.3638 | 0.3826 (0.0188) | 0.3826 | 107.71 |
| Q-Eval (800) | pure_visual | 25 | 1.0 | 0.3638 | 0.3638 (0.0) | 0.3638 | 0.01 |
| Q-Eval (800) | dynamic | 5 | 0.0 | 0.3638 | 0.3876 (0.0238) | 0.3685 | 23.69 |
| Q-Eval (800) | dynamic | 5 | 0.5 | 0.3638 | 0.3818 (0.018) | 0.3677 | 23.8 |
| Q-Eval (800) | dynamic | 5 | 1.0 | 0.3638 | 0.3638 (0.0) | 0.3638 | 0.01 |
| Q-Eval (800) | pure_visual | 5 | 0.0 | 0.3638 | 0.3685 (0.0047) | 0.3685 | 23.7 |
| Q-Eval (800) | pure_visual | 5 | 0.5 | 0.3638 | 0.3677 (0.0039) | 0.3677 | 23.69 |
| Q-Eval (800) | pure_visual | 5 | 1.0 | 0.3638 | 0.3638 (0.0) | 0.3638 | 0.01 |


---
## Part V — Pretraining Factors, Main MARQ-TTA Suites & 5-Seed Statistical Rigor

Sources: [ablation3_pretraining_factors.csv](file:///home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/ablation3_pretraining_factors.csv), [stageB1_full6_main_comparison.csv](file:///home/ovais/QFormer_IQA_TTA/checkpoints/master_ablations_2026/stageB1_full6_main_comparison.csv), [summary_5seeds_full_test_mean_std.csv](file:///home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/full_test_5seed/summary_5seeds_full_test_mean_std.csv), [stage2_tta_5seeds_loo_and_single_summary.csv](file:///home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/ablation_5seed_loo_single/stage2_tta_5seeds_loo_and_single_summary.csv)

### V.1 Pretraining Progression (`P00 -> P0 -> P1 -> P2 -> P3`, Zero-Shot)

| Model Variant | Train Rows | Aspect Routing | Pooler & Loss | EvalMI Val | AGHI ZS | A20K ZS | Q-Eval ZS | Cross3 Mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P00_Plain_Baseline_QFormer (Scalar MOS Only) | 32,269 (PT1) | None | MeanPool + MSE | 0.875 | 0.5122 | 0.7366 | 0.3543 | 0.5344 |
| P0_Split_Forward_L4(Aes,Nat)_L10(Tech,Def) | 8,324 (LLaMA 4-Desc) | L4: Aes+Nat | L10: Tech+Def | MeanPool + MSE + 0.2*Cos(L4,L10) | 0.8741 | 0.5206 | 0.7544 | 0.3633 | 0.5461 |
| P1_Split_Inverse_L4(Tech,Def)_L10(Aes,Nat) | 8,324 (LLaMA 4-Desc) | L4: Tech+Def | L10: Aes+Nat | MeanPool + MSE + 0.2*Cos(L4,L10) | 0.8751 | 0.5384 | 0.7591 | 0.3817 | 0.5597 |
| P2_MAR_Unified_V1 (All-4 at L4 & L10, 8.3K Valid AE-50) | 8,324 (LLaMA 4-Desc) | All 4 Aspects at L4 (0.3) & L10 (0.7) | MeanPool + MSE + 0.25*Cos + 0.1*ITC | 0.8777 | 0.5284 | 0.7582 | 0.3712 | 0.5526 |
| P3_Best_of_All_V2 (12K Hybrid + Uncollapsed Text + AttnPool + Rank) | 12,000 (8.3K AE-50 + 3.7K PT1) | All 4 Aspects at L4 (0.3) & L10 (0.7) | AttnPool(2304D) + MSE + 0.3*PairRank + 0.25*Cos + 0.1*ITC | 0.8712 | 0.5252 | 0.7595 | 0.3848 | 0.5565 |

### V.2 Main 6-Benchmark Comparison (`stageB1_full6_main_comparison.csv`, BS=64 & BS=16)

| BS | Method | Dataset | Steps | ZS | Teacher | Pure Final (Gain) | Blend Final (Gain) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 64 | 00_Old_Locked_Full4_Baseline | EvalMI-Val (400) [In-Domain] | 25 | 0.8745 | 0.8495 | 0.8628 (-0.0118) | 0.8612 (-0.0134) |
| 64 | 00_Old_Locked_Full4_Baseline | AGIQA-3K (800) | 20 | 0.8293 | 0.6755 | 0.8304 (0.0011) | 0.842 (0.0127) |
| 64 | 00_Old_Locked_Full4_Baseline | HPDv2 (800) [Prompt-Coherent] | 15 | 79.18 | 72.44 | 79.3 (0.12) | 79.95 (0.77) |
| 64 | 00_Old_Locked_Full4_Baseline | AGHI-QA (800) | 25 | 0.5253 | 0.4731 | 0.5629 (0.0376) | 0.5842 (0.0589) |
| 64 | 00_Old_Locked_Full4_Baseline | Q-Eval-Sub (500) | 25 | 0.3972 | 0.3744 | 0.4375 (0.0403) | 0.4429 (0.0457) |
| 64 | 00_Old_Locked_Full4_Baseline | AGIQA-20K (1320) | 25 | 0.7609 | 0.6405 | 0.7731 (0.0122) | 0.7788 (0.0179) |
| 64 | 01_Old_Locked_Desc50_Cos128 | EvalMI-Val (400) [In-Domain] | 25 | 0.8745 | 0.8495 | 0.863 (-0.0116) | 0.8617 (-0.0128) |
| 64 | 01_Old_Locked_Desc50_Cos128 | AGIQA-3K (800) | 20 | 0.8293 | 0.6755 | 0.8294 (0.0001) | 0.8406 (0.0113) |
| 64 | 01_Old_Locked_Desc50_Cos128 | HPDv2 (800) [Prompt-Coherent] | 15 | 79.18 | 72.44 | 78.89 (-0.3) | 79.72 (0.53) |
| 64 | 01_Old_Locked_Desc50_Cos128 | AGHI-QA (800) | 25 | 0.5253 | 0.4731 | 0.5581 (0.0328) | 0.5822 (0.0569) |
| 64 | 01_Old_Locked_Desc50_Cos128 | Q-Eval-Sub (500) | 25 | 0.3972 | 0.3744 | 0.4356 (0.0383) | 0.441 (0.0438) |
| 64 | 01_Old_Locked_Desc50_Cos128 | AGIQA-20K (1320) | 25 | 0.7609 | 0.6405 | 0.7615 (0.0007) | 0.7694 (0.0085) |
| 64 | 02_Final_M2_Clean_MSERank__L4_Split_Hybrid_NoITC | EvalMI-Val (400) [In-Domain] | 25 | 0.8745 | 0.8656 | 0.8552 (-0.0193) | 0.8493 (-0.0252) |
| 64 | 02_Final_M2_Clean_MSERank__L4_Split_Hybrid_NoITC | AGIQA-3K (800) | 20 | 0.8293 | 0.7703 | 0.8363 (0.007) | 0.8441 (0.0148) |
| 64 | 02_Final_M2_Clean_MSERank__L4_Split_Hybrid_NoITC | HPDv2 (800) [Prompt-Coherent] | 15 | 79.18 | 73.86 | 78.71 (-0.47) | 79.24 (0.06) |
| 64 | 02_Final_M2_Clean_MSERank__L4_Split_Hybrid_NoITC | AGHI-QA (800) | 25 | 0.5253 | 0.4914 | 0.5624 (0.0371) | 0.5789 (0.0536) |
| 64 | 02_Final_M2_Clean_MSERank__L4_Split_Hybrid_NoITC | Q-Eval-Sub (500) | 25 | 0.3972 | 0.3839 | 0.4304 (0.0332) | 0.4299 (0.0326) |
| 64 | 02_Final_M2_Clean_MSERank__L4_Split_Hybrid_NoITC | AGIQA-20K (1320) | 25 | 0.7609 | 0.7241 | 0.7777 (0.0169) | 0.7779 (0.0171) |
| 64 | 03_Clean_M2_Clean_MSERank__L3_Dual_ZSAnch_NoITC | EvalMI-Val (400) [In-Domain] | 25 | 0.8745 | 0.8656 | 0.8556 (-0.0189) | 0.8497 (-0.0248) |
| 64 | 03_Clean_M2_Clean_MSERank__L3_Dual_ZSAnch_NoITC | AGIQA-3K (800) | 20 | 0.8293 | 0.7703 | 0.8366 (0.0073) | 0.8444 (0.0151) |
| 64 | 03_Clean_M2_Clean_MSERank__L3_Dual_ZSAnch_NoITC | HPDv2 (800) [Prompt-Coherent] | 15 | 79.18 | 73.86 | 78.65 (-0.53) | 79.07 (-0.12) |
| 64 | 03_Clean_M2_Clean_MSERank__L3_Dual_ZSAnch_NoITC | AGHI-QA (800) | 25 | 0.5253 | 0.4914 | 0.56 (0.0347) | 0.5764 (0.0511) |
| 64 | 03_Clean_M2_Clean_MSERank__L3_Dual_ZSAnch_NoITC | Q-Eval-Sub (500) | 25 | 0.3972 | 0.3839 | 0.4291 (0.0319) | 0.4287 (0.0315) |
| 64 | 03_Clean_M2_Clean_MSERank__L3_Dual_ZSAnch_NoITC | AGIQA-20K (1320) | 25 | 0.7609 | 0.7241 | 0.7781 (0.0172) | 0.7781 (0.0172) |
| 16 | 00_Old_Locked_Full4_Baseline | EvalMI-Val (400) [In-Domain] | 25 | 0.8745 | 0.8495 | 0.8614 (-0.0131) | 0.8576 (-0.0169) |
| 16 | 00_Old_Locked_Full4_Baseline | AGIQA-3K (800) | 20 | 0.8293 | 0.6755 | 0.8316 (0.0023) | 0.8419 (0.0126) |
| 16 | 00_Old_Locked_Full4_Baseline | HPDv2 (800) [Prompt-Coherent] | 15 | 79.18 | 72.44 | 79.24 (0.06) | 80.07 (0.89) |
| 16 | 00_Old_Locked_Full4_Baseline | AGHI-QA (800) | 25 | 0.5253 | 0.4731 | 0.5474 (0.0221) | 0.5702 (0.0449) |
| 16 | 00_Old_Locked_Full4_Baseline | Q-Eval-Sub (500) | 25 | 0.3972 | 0.3744 | 0.4317 (0.0344) | 0.4348 (0.0376) |
| 16 | 00_Old_Locked_Full4_Baseline | AGIQA-20K (1320) | 25 | 0.7609 | 0.6405 | 0.7714 (0.0105) | 0.7745 (0.0136) |
| 16 | 01_Old_Locked_Desc50_Cos128 | EvalMI-Val (400) [In-Domain] | 25 | 0.8745 | 0.8495 | 0.8551 (-0.0194) | 0.8498 (-0.0247) |
| 16 | 01_Old_Locked_Desc50_Cos128 | AGIQA-3K (800) | 20 | 0.8293 | 0.6755 | 0.8279 (-0.0014) | 0.8387 (0.0094) |
| 16 | 01_Old_Locked_Desc50_Cos128 | HPDv2 (800) [Prompt-Coherent] | 15 | 79.18 | 72.44 | 79.36 (0.18) | 79.83 (0.65) |
| 16 | 01_Old_Locked_Desc50_Cos128 | AGHI-QA (800) | 25 | 0.5253 | 0.4731 | 0.537 (0.0117) | 0.5638 (0.0385) |
| 16 | 01_Old_Locked_Desc50_Cos128 | Q-Eval-Sub (500) | 25 | 0.3972 | 0.3744 | 0.4303 (0.0331) | 0.4347 (0.0375) |
| 16 | 01_Old_Locked_Desc50_Cos128 | AGIQA-20K (1320) | 25 | 0.7609 | 0.6405 | 0.7606 (-0.0002) | 0.7675 (0.0067) |
| 16 | 02_Final_M2_Clean_MSERank__L4_Split_Hybrid_NoITC | EvalMI-Val (400) [In-Domain] | 25 | 0.8745 | 0.8656 | 0.8406 (-0.0339) | 0.8356 (-0.039) |
| 16 | 02_Final_M2_Clean_MSERank__L4_Split_Hybrid_NoITC | AGIQA-3K (800) | 20 | 0.8293 | 0.7703 | 0.8338 (0.0045) | 0.8402 (0.0109) |
| 16 | 02_Final_M2_Clean_MSERank__L4_Split_Hybrid_NoITC | HPDv2 (800) [Prompt-Coherent] | 15 | 79.18 | 73.86 | 78.89 (-0.3) | 78.77 (-0.41) |
| 16 | 02_Final_M2_Clean_MSERank__L4_Split_Hybrid_NoITC | AGHI-QA (800) | 25 | 0.5253 | 0.4914 | 0.5628 (0.0375) | 0.5765 (0.0512) |
| 16 | 02_Final_M2_Clean_MSERank__L4_Split_Hybrid_NoITC | Q-Eval-Sub (500) | 25 | 0.3972 | 0.3839 | 0.4185 (0.0213) | 0.4159 (0.0186) |
| 16 | 02_Final_M2_Clean_MSERank__L4_Split_Hybrid_NoITC | AGIQA-20K (1320) | 25 | 0.7609 | 0.7241 | 0.7722 (0.0113) | 0.7696 (0.0087) |
| 16 | 03_Clean_M2_Clean_MSERank__L3_Dual_ZSAnch_NoITC | EvalMI-Val (400) [In-Domain] | 25 | 0.8745 | 0.8656 | 0.8408 (-0.0338) | 0.8359 (-0.0386) |
| 16 | 03_Clean_M2_Clean_MSERank__L3_Dual_ZSAnch_NoITC | AGIQA-3K (800) | 20 | 0.8293 | 0.7703 | 0.8337 (0.0044) | 0.84 (0.0107) |
| 16 | 03_Clean_M2_Clean_MSERank__L3_Dual_ZSAnch_NoITC | HPDv2 (800) [Prompt-Coherent] | 15 | 79.18 | 73.86 | 78.59 (-0.59) | 78.65 (-0.53) |
| 16 | 03_Clean_M2_Clean_MSERank__L3_Dual_ZSAnch_NoITC | AGHI-QA (800) | 25 | 0.5253 | 0.4914 | 0.5572 (0.0319) | 0.5725 (0.0472) |
| 16 | 03_Clean_M2_Clean_MSERank__L3_Dual_ZSAnch_NoITC | Q-Eval-Sub (500) | 25 | 0.3972 | 0.3839 | 0.4162 (0.019) | 0.4141 (0.0169) |
| 16 | 03_Clean_M2_Clean_MSERank__L3_Dual_ZSAnch_NoITC | AGIQA-20K (1320) | 25 | 0.7609 | 0.7241 | 0.772 (0.0111) | 0.7695 (0.0087) |

### V.3 5-Seed Full-Test Summary (`42, 123, 456, 789, 2026`, `summary_5seeds_full_test_mean_std.csv`)

| Dataset | Seeds | Metric | Zero-Shot | Step 0 Blend | Step 15 | Final TTA | Gain vs ZS |
| --- | --- | --- | --- | --- | --- | --- | --- |
| AGHI-QA (Full = 800) | 5 | SRCC / PLCC (Mean±Std) | 0.5245±0.0016 / 0.5345±0.0019 | 0.5536±0.0020 / 0.5695±0.0020 | 0.5705±0.0031 / 0.5856±0.0029 | 0.5809±0.0026 / 0.5915±0.0028 (@25) | +0.0565±0.0031 / +0.0570±0.0030 |
| AGIQA-20K (Full = 1320) | 5 | SRCC / PLCC (Mean±Std) | 0.7595±0.0014 / 0.7722±0.0019 | 0.7674±0.0012 / 0.7852±0.0016 | 0.7724±0.0021 / 0.7911±0.0021 | 0.7748±0.0026 / 0.7928±0.0025 (@25) | +0.0153±0.0014 / +0.0207±0.0018 |
| AGIQA-3K (Full = 800) | 5 | SRCC / PLCC (Mean±Std) | 0.8291±0.0006 / 0.8398±0.0011 | 0.8412±0.0005 / 0.8558±0.0010 | 0.8419±0.0006 / 0.8618±0.0009 | 0.8419±0.0006 / 0.8636±0.0012 (@20) | +0.0128±0.0004 / +0.0238±0.0008 |
| AGIQA-3K-Test (529) | 5 | SRCC / PLCC (Mean±Std) | 0.8287±0.0006 / 0.8388±0.0010 | 0.8400±0.0006 / 0.8547±0.0009 | 0.8403±0.0009 / 0.8603±0.0008 | 0.8389±0.0014 / 0.8608±0.0019 (@20) | +0.0102±0.0013 / +0.0220±0.0019 |
| Q-Eval-Full (8566) | 5 | SRCC / PLCC (Mean±Std) | 0.3536±0.0017 / 0.3620±0.0016 | 0.3681±0.0017 / 0.3749±0.0015 | 0.3764±0.0015 / 0.3853±0.0013 | 0.3844±0.0026 / 0.3936±0.0024 (@25) | +0.0308±0.0013 / +0.0316±0.0009 |
| HPDv2-Full (3539 / 7725 pairs) | 5 | PairAcc % (Mean±Std) | 77.35±0.07% | 76.77±0.09% | 77.04±0.13% | 77.04±0.13% (@15) | -0.31±0.09% |
| HPDv2 (800) [Prompt-Coherent] | 5 | PairAcc % (Mean±Std) | 79.22±0.16% | 79.16±0.14% | 79.61±0.18% | 79.61±0.18% (@15) | +0.39±0.22% |

### V.4 5-Seed Stage-2 LOO & Single-Loss Ablation (`stage2_tta_5seeds_loo_and_single_summary.csv`, subset)

| Dataset | Variant | Step | Zero-Shot | Pure Final (Gain) | Final TTA b=0.25 (Gain) |
| --- | --- | --- | --- | --- | --- |
| AGIQA-3K (800) | 00_Full_4Loss | 20 | 0.8291±0.0006 / 0.8398±0.0011 | 0.8308±0.0009 / 0.8501±0.0016 (+0.0017±0.0006 / +0.0103±0.0012) | 0.8419±0.0006 / 0.8636±0.0012 (+0.0129±0.0004 / +0.0238±0.0008) |
| HPDv2 (800) [Prompt-Coherent] | 00_Full_4Loss | 15 | 79.22±0.16% | 79.21±0.23% (-0.01±0.26%) | 79.61±0.18% (+0.39±0.22%) |
| AGHI-QA (800) | 00_Full_4Loss | 25 | 0.5245±0.0016 / 0.5345±0.0019 | 0.5587±0.0035 / 0.5604±0.0032 (+0.0342±0.0038 / +0.0259±0.0035) | 0.5809±0.0026 / 0.5915±0.0028 (+0.0565±0.0031 / +0.0570±0.0030) |
| Q-Eval-Sub (500) | 00_Full_4Loss | 25 | 0.3942±0.0027 / 0.4022±0.0024 | 0.4298±0.0052 / 0.4398±0.0043 (+0.0356±0.0057 / +0.0376±0.0050) | 0.4361±0.0038 / 0.4450±0.0040 (+0.0419±0.0048 / +0.0428±0.0048) |
| AGIQA-20K (1320) | 00_Full_4Loss | 25 | 0.7595±0.0014 / 0.7722±0.0019 | 0.7686±0.0030 / 0.7819±0.0028 (+0.0091±0.0019 / +0.0098±0.0020) | 0.7748±0.0026 / 0.7928±0.0025 (+0.0153±0.0014 / +0.0207±0.0018) |


---
## Part VI — Falsification & Backbone Comparisons

Sources: [stageB2_falsification.csv](file:///home/ovais/QFormer_IQA_TTA/checkpoints/master_ablations_2026/stageB2_falsification.csv), [stageB2_offmanifold_and_centroid_decomposition.csv](file:///home/ovais/QFormer_IQA_TTA/checkpoints/master_ablations_2026/stageB2_offmanifold_and_centroid_decomposition.csv), [probe3_causal_target_ladder.csv](file:///home/ovais/QFormer_IQA_TTA/checkpoints/master_ablations_2026/why_desc50_works/probe3_causal_target_ladder.csv), [final_baseline_evaclip_3loss_metanet_2loss_tta_summary.csv](file:///home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/final_baseline_evaclip_3loss_metanet_2loss_tta_summary.csv), [final_best_of_all_v2_evaclip_3loss_metanet_2loss_tta_summary.csv](file:///home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/final_best_of_all_v2_evaclip_3loss_metanet_2loss_tta_summary.csv)

**Paired vs Shuffled vs Off-Manifold Random Gaussian `Desc50` Falsification (`stageB2`):**

| Dataset | Condition | Pure Metric | Gain vs ZS | Blend Metric |
| --- | --- | --- | --- | --- |
| EvalMI-Val (400) [In-Domain] | B0_ZeroShot_Visual_QFormer | 0.8745 | 0.0 | 0.8745 |
| EvalMI-Val (400) [In-Domain] | B1_Unimodal_VLM_Text (S1_txt) | 0.68 | -0.1945 | 0.68 |
| EvalMI-Val (400) [In-Domain] | B2_Pure_SAE50_Gallery_Retrieval | 0.4324 | -0.4421 | 0.4324 |
| EvalMI-Val (400) [In-Domain] | B3_Stage1_Routed_y_MG4 (M2_Clean_MSERank) | 0.8656 | -0.009 | 0.8656 |
| EvalMI-Val (400) [In-Domain] | B4_Combined_Stage1_Teacher (y_prior) | 0.7907 | -0.0838 | 0.7907 |
| EvalMI-Val (400) [In-Domain] | B5_Cheating_GTOracle_Static_Blend_Ceiling | 0.8752 | 0.0007 | 0.8752 |
| EvalMI-Val (400) [In-Domain] | F1_Falsification_Shuffled_4Desc_BrokenPairing | 0.853 | -0.0216 | 0.853 |
| EvalMI-Val (400) [In-Domain] | G1_Genuine_Paired_TTA_Finalized | 0.8552 | -0.0193 | 0.8493 |
| AGIQA-3K (800) | B0_ZeroShot_Visual_QFormer | 0.8293 | 0.0 | 0.8293 |
| AGIQA-3K (800) | B1_Unimodal_VLM_Text (S1_txt) | 0.7312 | -0.0981 | 0.7312 |
| AGIQA-3K (800) | B2_Pure_SAE50_Gallery_Retrieval | 0.4095 | -0.4199 | 0.4095 |
| AGIQA-3K (800) | B3_Stage1_Routed_y_MG4 (M2_Clean_MSERank) | 0.7703 | -0.059 | 0.7703 |
| AGIQA-3K (800) | B4_Combined_Stage1_Teacher (y_prior) | 0.8136 | -0.0158 | 0.8136 |
| AGIQA-3K (800) | B5_Cheating_GTOracle_Static_Blend_Ceiling | 0.8474 | 0.0181 | 0.8474 |
| AGIQA-3K (800) | F1_Falsification_Shuffled_4Desc_BrokenPairing | 0.819 | -0.0104 | 0.819 |
| AGIQA-3K (800) | G1_Genuine_Paired_TTA_Finalized | 0.8363 | 0.007 | 0.8441 |
| HPDv2 (800) [Prompt-Coherent] | B0_ZeroShot_Visual_QFormer | 79.18 | 0.0 | 79.18 |
| HPDv2 (800) [Prompt-Coherent] | B1_Unimodal_VLM_Text (S1_txt) | 67.36 | -11.83 | 67.36 |
| HPDv2 (800) [Prompt-Coherent] | B2_Pure_SAE50_Gallery_Retrieval | 70.14 | -9.05 | 70.14 |
| HPDv2 (800) [Prompt-Coherent] | B3_Stage1_Routed_y_MG4 (M2_Clean_MSERank) | 73.86 | -5.32 | 73.86 |
| HPDv2 (800) [Prompt-Coherent] | B4_Combined_Stage1_Teacher (y_prior) | 71.61 | -7.57 | 71.61 |
| HPDv2 (800) [Prompt-Coherent] | B5_Cheating_GTOracle_Static_Blend_Ceiling | 79.42 | 0.24 | 79.42 |
| HPDv2 (800) [Prompt-Coherent] | F1_Falsification_Shuffled_4Desc_BrokenPairing | 79.83 | 0.65 | 79.83 |
| HPDv2 (800) [Prompt-Coherent] | G1_Genuine_Paired_TTA_Finalized | 78.71 | -0.47 | 79.24 |
| AGHI-QA (800) | B0_ZeroShot_Visual_QFormer | 0.5253 | 0.0 | 0.5253 |
| AGHI-QA (800) | B1_Unimodal_VLM_Text (S1_txt) | 0.4672 | -0.0581 | 0.4672 |
| AGHI-QA (800) | B2_Pure_SAE50_Gallery_Retrieval | 0.2671 | -0.2582 | 0.2671 |
| AGHI-QA (800) | B3_Stage1_Routed_y_MG4 (M2_Clean_MSERank) | 0.4914 | -0.0339 | 0.4914 |
| AGHI-QA (800) | B4_Combined_Stage1_Teacher (y_prior) | 0.559 | 0.0337 | 0.559 |
| AGHI-QA (800) | B5_Cheating_GTOracle_Static_Blend_Ceiling | 0.5817 | 0.0564 | 0.5817 |
| AGHI-QA (800) | F1_Falsification_Shuffled_4Desc_BrokenPairing | 0.4799 | -0.0454 | 0.4799 |
| AGHI-QA (800) | G1_Genuine_Paired_TTA_Finalized | 0.5624 | 0.0371 | 0.5789 |
| Q-Eval-Sub (500) | B0_ZeroShot_Visual_QFormer | 0.3972 | 0.0 | 0.3972 |
| Q-Eval-Sub (500) | B1_Unimodal_VLM_Text (S1_txt) | 0.2371 | -0.1601 | 0.2371 |
| Q-Eval-Sub (500) | B2_Pure_SAE50_Gallery_Retrieval | 0.2966 | -0.1006 | 0.2966 |
| Q-Eval-Sub (500) | B3_Stage1_Routed_y_MG4 (M2_Clean_MSERank) | 0.3839 | -0.0133 | 0.3839 |
| Q-Eval-Sub (500) | B4_Combined_Stage1_Teacher (y_prior) | 0.3595 | -0.0377 | 0.3595 |
| Q-Eval-Sub (500) | B5_Cheating_GTOracle_Static_Blend_Ceiling | 0.4146 | 0.0173 | 0.4146 |
| Q-Eval-Sub (500) | F1_Falsification_Shuffled_4Desc_BrokenPairing | 0.39 | -0.0072 | 0.39 |
| Q-Eval-Sub (500) | G1_Genuine_Paired_TTA_Finalized | 0.4304 | 0.0332 | 0.4299 |
| AGIQA-20K (1320) | B0_ZeroShot_Visual_QFormer | 0.7609 | 0.0 | 0.7609 |
| AGIQA-20K (1320) | B1_Unimodal_VLM_Text (S1_txt) | 0.559 | -0.2019 | 0.559 |
| AGIQA-20K (1320) | B2_Pure_SAE50_Gallery_Retrieval | 0.4572 | -0.3036 | 0.4572 |
| AGIQA-20K (1320) | B3_Stage1_Routed_y_MG4 (M2_Clean_MSERank) | 0.7241 | -0.0368 | 0.7241 |
| AGIQA-20K (1320) | B4_Combined_Stage1_Teacher (y_prior) | 0.7199 | -0.0409 | 0.7199 |
| AGIQA-20K (1320) | B5_Cheating_GTOracle_Static_Blend_Ceiling | 0.7695 | 0.0086 | 0.7695 |
| AGIQA-20K (1320) | F1_Falsification_Shuffled_4Desc_BrokenPairing | 0.7922 | 0.0313 | 0.7922 |
| AGIQA-20K (1320) | G1_Genuine_Paired_TTA_Finalized | 0.7777 | 0.0169 | 0.7779 |
| EvalMI-Val (400) [In-Domain] | F2_OffManifold_RandomGaussian_Desc50 | 0.8708 | -0.0038 | — |
| EvalMI-Val (400) [In-Domain] | F3_Shuffled_4Desc_BS16 | 0.8034 | -0.0711 | — |
| AGIQA-3K (800) | F2_OffManifold_RandomGaussian_Desc50 | 0.8306 | 0.0013 | — |
| AGIQA-3K (800) | F3_Shuffled_4Desc_BS16 | 0.7901 | -0.0392 | — |
| HPDv2 (800) [Prompt-Coherent] | F2_OffManifold_RandomGaussian_Desc50 | 78.95 | -0.24 | — |
| HPDv2 (800) [Prompt-Coherent] | F3_Shuffled_4Desc_BS16 | 78.59 | -0.59 | — |
| AGHI-QA (800) | F2_OffManifold_RandomGaussian_Desc50 | 0.5317 | 0.0064 | — |
| AGHI-QA (800) | F3_Shuffled_4Desc_BS16 | 0.4513 | -0.074 | — |
| Q-Eval-Sub (500) | F2_OffManifold_RandomGaussian_Desc50 | 0.4213 | 0.024 | — |
| Q-Eval-Sub (500) | F3_Shuffled_4Desc_BS16 | 0.3364 | -0.0609 | — |
| AGIQA-20K (1320) | F2_OffManifold_RandomGaussian_Desc50 | 0.7626 | 0.0017 | — |
| AGIQA-20K (1320) | F3_Shuffled_4Desc_BS16 | 0.761 | 0.0002 | — |

**Subspace Decomposition (`probe2_subspace_decomposition.csv`) & Causal Target Ladder (`probe3_causal_target_ladder.csv`):**

| Dataset | Subspace | Pure SRCC | Pure PLCC | Gain vs ZS |
| --- | --- | --- | --- | --- |
| EvalMI-Val (400) | 0_ZeroShot | 0.8745 | 0.9156 | 0.0 |
| EvalMI-Val (400) | 1_1D_BinarySign_MOS_Axis_Only | 0.8745 | 0.9137 | -0.0001 |
| EvalMI-Val (400) | 2_1D_Continuous_MOS_Axis_Only | 0.8733 | 0.9152 | -0.0013 |
| EvalMI-Val (400) | 3_49D_MOS_Orthogonal_Semantics_Only | 0.8733 | 0.9123 | -0.0012 |
| EvalMI-Val (400) | 4_Full_50D_SAE50 (1D + 49D Synergy) | 0.8726 | 0.914 | -0.0019 |
| AGHI-QA (800) | 0_ZeroShot | 0.5253 | 0.5355 | 0.0 |
| AGHI-QA (800) | 1_1D_BinarySign_MOS_Axis_Only | 0.5221 | 0.5299 | -0.0032 |
| AGHI-QA (800) | 2_1D_Continuous_MOS_Axis_Only | 0.5402 | 0.5488 | 0.0149 |
| AGHI-QA (800) | 3_49D_MOS_Orthogonal_Semantics_Only | 0.5437 | 0.5537 | 0.0184 |
| AGHI-QA (800) | 4_Full_50D_SAE50 (1D + 49D Synergy) | 0.5421 | 0.5524 | 0.0168 |
| AGIQA-20K (1320) | 0_ZeroShot | 0.7609 | 0.7719 | 0.0 |
| AGIQA-20K (1320) | 1_1D_BinarySign_MOS_Axis_Only | 0.7652 | 0.7753 | 0.0043 |
| AGIQA-20K (1320) | 2_1D_Continuous_MOS_Axis_Only | 0.7673 | 0.776 | 0.0064 |
| AGIQA-20K (1320) | 3_49D_MOS_Orthogonal_Semantics_Only | 0.7674 | 0.7753 | 0.0065 |
| AGIQA-20K (1320) | 4_Full_50D_SAE50 (1D + 49D Synergy) | 0.7673 | 0.7756 | 0.0065 |
| Q-Eval (1000) | 0_ZeroShot | 0.3385 | 0.351 | 0.0 |
| Q-Eval (1000) | 1_1D_BinarySign_MOS_Axis_Only | 0.3292 | 0.3372 | -0.0093 |
| Q-Eval (1000) | 2_1D_Continuous_MOS_Axis_Only | 0.3417 | 0.3535 | 0.0033 |
| Q-Eval (1000) | 3_49D_MOS_Orthogonal_Semantics_Only | 0.3419 | 0.3559 | 0.0035 |
| Q-Eval (1000) | 4_Full_50D_SAE50 (1D + 49D Synergy) | 0.3423 | 0.3543 | 0.0038 |
| EvalMI-Val (400) | 5_Raw_1024D_EVACLIP_Checkpoint | 0.8637 | 0.9068 | 0.002 |

| Dataset | Rung | ZS SRCC | BS64 S20 (Gain) | BS1 S5 (Gain) | BS1 S10 (Gain) |
| --- | --- | --- | --- | --- | --- |
| EvalMI-Val (400) | R1_OffManifold_Gaussian | 0.8745 | 0.8742 (-0.0003) | 0.8752 (0.0007) | 0.8739 (-0.0006) |
| EvalMI-Val (400) | R2_Source_EvalMI_Centroid | 0.8745 | 0.8719 (-0.0026) | 0.8713 (-0.0032) | 0.8685 (-0.0061) |
| EvalMI-Val (400) | R3_Target_Domain_Centroid | 0.8745 | 0.8721 (-0.0024) | 0.8713 (-0.0032) | 0.8681 (-0.0064) |
| EvalMI-Val (400) | R4_Shuffled_CrossImage | 0.8745 | 0.8708 (-0.0037) | 0.8736 (-0.001) | 0.8729 (-0.0016) |
| EvalMI-Val (400) | R5_Permuted_AspectSlots | 0.8745 | 0.8755 (0.0009) | 0.8729 (-0.0016) | 0.8705 (-0.0041) |
| EvalMI-Val (400) | R6_Paired_UniformWeights | 0.8745 | 0.8724 (-0.0021) | 0.8733 (-0.0012) | 0.8718 (-0.0027) |
| EvalMI-Val (400) | R7_Paired_MetaNetWeighted | 0.8745 | 0.8723 (-0.0022) | 0.874 (-0.0006) | 0.8727 (-0.0018) |
| AGHI-QA (800) | R1_OffManifold_Gaussian | 0.5253 | 0.524 (-0.0013) | 0.5218 (-0.0035) | 0.522 (-0.0033) |
| AGHI-QA (800) | R2_Source_EvalMI_Centroid | 0.5253 | 0.528 (0.0027) | 0.5244 (-0.0009) | 0.5227 (-0.0026) |
| AGHI-QA (800) | R3_Target_Domain_Centroid | 0.5253 | 0.5447 (0.0194) | 0.5299 (0.0046) | 0.536 (0.0107) |
| AGHI-QA (800) | R4_Shuffled_CrossImage | 0.5253 | 0.5416 (0.0163) | 0.5274 (0.0021) | 0.5318 (0.0065) |
| AGHI-QA (800) | R5_Permuted_AspectSlots | 0.5253 | 0.5214 (-0.0039) | 0.519 (-0.0063) | 0.5161 (-0.0092) |
| AGHI-QA (800) | R6_Paired_UniformWeights | 0.5253 | 0.5437 (0.0184) | 0.5282 (0.0029) | 0.5333 (0.008) |
| AGHI-QA (800) | R7_Paired_MetaNetWeighted | 0.5253 | 0.542 (0.0167) | 0.5278 (0.0025) | 0.5315 (0.0062) |
| AGIQA-20K (1320) | R1_OffManifold_Gaussian | 0.7609 | 0.7597 (-0.0011) | 0.7585 (-0.0024) | 0.758 (-0.0029) |
| AGIQA-20K (1320) | R2_Source_EvalMI_Centroid | 0.7609 | 0.7521 (-0.0088) | 0.7573 (-0.0036) | 0.7541 (-0.0068) |
| AGIQA-20K (1320) | R3_Target_Domain_Centroid | 0.7609 | 0.7646 (0.0037) | 0.7622 (0.0013) | 0.7617 (0.0009) |
| AGIQA-20K (1320) | R4_Shuffled_CrossImage | 0.7609 | 0.7646 (0.0037) | 0.7622 (0.0013) | 0.7618 (0.001) |
| AGIQA-20K (1320) | R5_Permuted_AspectSlots | 0.7609 | 0.7604 (-0.0005) | 0.7602 (-0.0007) | 0.7606 (-0.0003) |
| AGIQA-20K (1320) | R6_Paired_UniformWeights | 0.7609 | 0.7666 (0.0057) | 0.7639 (0.003) | 0.7658 (0.005) |
| AGIQA-20K (1320) | R7_Paired_MetaNetWeighted | 0.7609 | 0.7674 (0.0065) | 0.7635 (0.0026) | 0.7647 (0.0038) |
| Q-Eval (1000) | R1_OffManifold_Gaussian | 0.3385 | 0.3397 (0.0012) | 0.3367 (-0.0018) | 0.3322 (-0.0063) |
| Q-Eval (1000) | R2_Source_EvalMI_Centroid | 0.3385 | 0.3368 (-0.0017) | 0.3365 (-0.002) | 0.3315 (-0.007) |
| Q-Eval (1000) | R3_Target_Domain_Centroid | 0.3385 | 0.3395 (0.001) | 0.3362 (-0.0023) | 0.3306 (-0.0079) |
| Q-Eval (1000) | R4_Shuffled_CrossImage | 0.3385 | 0.3377 (-0.0008) | 0.3371 (-0.0014) | 0.3298 (-0.0086) |
| Q-Eval (1000) | R5_Permuted_AspectSlots | 0.3385 | 0.3338 (-0.0047) | 0.3337 (-0.0047) | 0.3298 (-0.0087) |
| Q-Eval (1000) | R6_Paired_UniformWeights | 0.3385 | 0.3401 (0.0016) | 0.3419 (0.0035) | 0.3398 (0.0013) |
| Q-Eval (1000) | R7_Paired_MetaNetWeighted | 0.3385 | 0.3422 (0.0037) | 0.3405 (0.002) | 0.3378 (-0.0007) |

**Baseline Q-Former Backbone vs Upgraded Backbone (`final_baseline_...` vs `final_best_of_all_v2_...`, 3-loss MetaNet + 2-loss TTA):**

| Backbone | Dataset (N) | ZS SRCC | Cos128 | Fused MG4 | Step15 | Best@Step (Abs SRCC/PLCC Gain) |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline | EvalMI-Val (800) (800) | 0.8653 | 0.8146 | 0.781 | 0.8525 | 0.8653@s1 (0.0 / -0.0001) |
| Baseline | AGHI-QA (800) (800) | 0.5159 | 0.4252 | 0.2679 | 0.5464 | 0.5493@s25 (0.0334 / 0.046) |
| Baseline | AGIQA-20K (800) (800) | 0.7493 | 0.7044 | 0.4786 | 0.748 | 0.7548@s25 (0.0054 / 0.0075) |
| Baseline | Q-Eval (800) (800) | 0.3734 | 0.3017 | 0.2479 | 0.3871 | 0.3888@s10 (0.0155 / 0.0142) |
| Baseline | HPDv2 (800) (800) | 0.6774 | 0.5226 | 0.4218 | 0.6843 | 0.6898@s0 (0.0124 / 0.0146) |
| Baseline | AGIQA-20K-Full (1320) (1320) | 0.7364 | 0.7073 | 0.4785 | 0.739 | 0.7454@s25 (0.009 / 0.0109) |
| Baseline | Q-Eval-Sub (500) (504) | 0.3914 | 0.3158 | 0.3109 | 0.4023 | 0.4048@s10 (0.0134 / 0.0158) |
| Upgraded | EvalMI-Val (800) (800) | 0.8788 | 0.862 | 0.8186 | 0.876 | 0.8788@s3 (0.0 / 0.0009) |
| Upgraded | AGHI-QA (800) (800) | 0.5252 | 0.5128 | 0.4181 | 0.5612 | 0.5704@s25 (0.0451 / 0.0416) |
| Upgraded | AGIQA-20K (800) (800) | 0.7647 | 0.7085 | 0.5524 | 0.7817 | 0.782@s20 (0.0173 / 0.0144) |
| Upgraded | Q-Eval (800) (800) | 0.3638 | 0.3751 | 0.3372 | 0.3784 | 0.3855@s0 (0.0217 / 0.016) |
| Upgraded | HPDv2 (800) (800) | 0.7179 | 0.5323 | 0.4365 | 0.7112 | 0.7264@s0 (0.0085 / 0.0098) |
| Upgraded | AGIQA-20K-Full (1320) (1320) | 0.7595 | 0.7109 | 0.5407 | 0.7756 | 0.7759@s20 (0.0164 / 0.0147) |
| Upgraded | Q-Eval-Sub (500) (504) | 0.3848 | 0.3993 | 0.3902 | 0.398 | 0.4071@s0 (0.0223 / 0.0183) |


---
## Part VII — External Baselines & `PKU-4K`/`HPDv2` Failure Study

Sources: [benchmark_tta_v2_summary_1f8b7dcb.csv](file:///home/ovais/QFormer_IQA_TTA/scratch/benchmark_tta_v2_summary_1f8b7dcb.csv), [part2a_pku_hpd_loss_isolation.csv](file:///home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/pku_hpd_failure_study/part2a_pku_hpd_loss_isolation.csv), [part2b_unified_solution_all_8_splits_seed42.csv](file:///home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/pku_hpd_failure_study/part2b_unified_solution_all_8_splits_seed42.csv), [unified_solution_5seeds_summary.csv](file:///home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/pku_hpd_failure_study/unified_solution_5seeds_summary.csv)

**External Baselines Controlled Fair Benchmark (`benchmark_tta_v2_summary_1f8b7dcb.csv`, `T=5`, Exact Splits):**

| Dataset | Method | Param Mode | ZS | Fixed T=5 (Delta) | Oracle Upper Bound (Step) |
| --- | --- | --- | --- | --- | --- |
| EvalMI-Val (800) | 00_Zero_Shot | none | 0.8784 | 0.8784 (0.0000) | 0.8784 (s0) |
| AGIQA-20K (1320) | 00_Zero_Shot | none | 0.7609 | 0.7609 (0.0000) | 0.7609 (s0) |
| AGHI-QA (800) | 00_Zero_Shot | none | 0.5252 | 0.5252 (0.0000) | 0.5252 (s0) |
| Q-Eval-Full (8566) | 00_Zero_Shot | none | 0.3546 | 0.3546 (0.0000) | 0.3546 (s0) |
| AGIQA-3K (800) | 00_Zero_Shot | none | 0.8293 | 0.8293 (0.0000) | 0.8293 (s0) |
| HPDv2 (7725 pairs) | 00_Zero_Shot | none | 77.4110 | 77.4110 (0.0000) | 77.4110 (s0) |
| EvalMI-Val (800) | 01_TTA_IQA | both | 0.8784 | 0.8761 (-0.0023) | 0.8784 (s0) |
| AGIQA-20K (1320) | 01_TTA_IQA | both | 0.7609 | 0.7562 (-0.0047) | 0.7609 (s0) |
| AGHI-QA (800) | 01_TTA_IQA | both | 0.5252 | 0.5206 (-0.0046) | 0.5252 (s0) |
| Q-Eval-Full (8566) | 01_TTA_IQA | both | 0.3546 | 0.3526 (-0.0020) | 0.3546 (s0) |
| AGIQA-3K (800) | 01_TTA_IQA | both | 0.8293 | 0.8309 (0.0016) | 0.8309 (s4) |
| HPDv2 (7725 pairs) | 01_TTA_IQA | both | 77.4110 | 77.6440 (0.2330) | 77.8900 (s25) |
| EvalMI-Val (800) | 01_TTA_IQA | query | 0.8784 | 0.8779 (-0.0005) | 0.8785 (s1) |
| AGIQA-20K (1320) | 01_TTA_IQA | query | 0.7609 | 0.7574 (-0.0035) | 0.7609 (s0) |
| AGHI-QA (800) | 01_TTA_IQA | query | 0.5252 | 0.5224 (-0.0028) | 0.5252 (s0) |
| Q-Eval-Full (8566) | 01_TTA_IQA | query | 0.3546 | 0.3538 (-0.0008) | 0.3546 (s0) |
| AGIQA-3K (800) | 01_TTA_IQA | query | 0.8293 | 0.8285 (-0.0008) | 0.8293 (s0) |
| HPDv2 (7725 pairs) | 01_TTA_IQA | query | 77.4110 | 77.5146 (0.1036) | 77.6052 (s4) |
| EvalMI-Val (800) | 01_TTA_IQA | layernorm | 0.8784 | 0.8768 (-0.0016) | 0.8784 (s0) |
| AGIQA-20K (1320) | 01_TTA_IQA | layernorm | 0.7609 | 0.7615 (0.0007) | 0.7619 (s4) |
| AGHI-QA (800) | 01_TTA_IQA | layernorm | 0.5252 | 0.5240 (-0.0012) | 0.5252 (s0) |
| Q-Eval-Full (8566) | 01_TTA_IQA | layernorm | 0.3546 | 0.3536 (-0.0010) | 0.3546 (s0) |
| AGIQA-3K (800) | 01_TTA_IQA | layernorm | 0.8293 | 0.8315 (0.0022) | 0.8324 (s10) |
| HPDv2 (7725 pairs) | 01_TTA_IQA | layernorm | 77.4110 | 77.5793 (0.1683) | 77.7605 (s20) |
| EvalMI-Val (800) | 02_LLM_TTA | both | 0.8784 | 0.8771 (-0.0012) | 0.8784 (s0) |
| AGIQA-20K (1320) | 02_LLM_TTA | both | 0.7609 | 0.7550 (-0.0059) | 0.7609 (s0) |
| AGHI-QA (800) | 02_LLM_TTA | both | 0.5252 | 0.5156 (-0.0096) | 0.5252 (s0) |
| Q-Eval-Full (8566) | 02_LLM_TTA | both | 0.3546 | 0.3561 (0.0016) | 0.3580 (s10) |
| AGIQA-3K (800) | 02_LLM_TTA | both | 0.8293 | 0.8305 (0.0012) | 0.8305 (s5) |
| HPDv2 (7725 pairs) | 02_LLM_TTA | both | 77.4110 | 77.7346 (0.3236) | 77.7346 (s5) |
| EvalMI-Val (800) | 02_LLM_TTA | query | 0.8784 | 0.8782 (-0.0001) | 0.8784 (s1) |
| AGIQA-20K (1320) | 02_LLM_TTA | query | 0.7609 | 0.7589 (-0.0019) | 0.7609 (s0) |
| AGHI-QA (800) | 02_LLM_TTA | query | 0.5252 | 0.5199 (-0.0053) | 0.5252 (s0) |
| Q-Eval-Full (8566) | 02_LLM_TTA | query | 0.3546 | 0.3553 (0.0007) | 0.3555 (s20) |
| AGIQA-3K (800) | 02_LLM_TTA | query | 0.8293 | 0.8286 (-0.0007) | 0.8293 (s0) |
| HPDv2 (7725 pairs) | 02_LLM_TTA | query | 77.4110 | 77.5922 (0.1812) | 77.6828 (s15) |
| EvalMI-Val (800) | 02_LLM_TTA | layernorm | 0.8784 | 0.8774 (-0.0009) | 0.8784 (s0) |
| AGIQA-20K (1320) | 02_LLM_TTA | layernorm | 0.7609 | 0.7593 (-0.0015) | 0.7610 (s1) |
| AGHI-QA (800) | 02_LLM_TTA | layernorm | 0.5252 | 0.5209 (-0.0043) | 0.5252 (s0) |
| Q-Eval-Full (8566) | 02_LLM_TTA | layernorm | 0.3546 | 0.3555 (0.0009) | 0.3561 (s10) |
| AGIQA-3K (800) | 02_LLM_TTA | layernorm | 0.8293 | 0.8312 (0.0019) | 0.8312 (s5) |
| HPDv2 (7725 pairs) | 02_LLM_TTA | layernorm | 77.4110 | 77.5663 (0.1553) | 77.7994 (s10) |
| EvalMI-Val (800) | 03_SSA | both | 0.8784 | 0.8776 (-0.0007) | 0.8784 (s0) |
| AGIQA-20K (1320) | 03_SSA | both | 0.7609 | 0.7448 (-0.0160) | 0.7609 (s0) |
| AGHI-QA (800) | 03_SSA | both | 0.5252 | 0.5393 (0.0141) | 0.5557 (s25) |
| Q-Eval-Full (8566) | 03_SSA | both | 0.3546 | 0.3458 (-0.0088) | 0.3546 (s0) |
| AGIQA-3K (800) | 03_SSA | both | 0.8293 | 0.8273 (-0.0020) | 0.8293 (s1) |
| HPDv2 (7725 pairs) | 03_SSA | both | 77.4110 | 77.7087 (0.2977) | 78.3819 (s25) |
| EvalMI-Val (800) | 03_SSA | query | 0.8784 | 0.8775 (-0.0008) | 0.8784 (s0) |
| AGIQA-20K (1320) | 03_SSA | query | 0.7609 | 0.7577 (-0.0031) | 0.7609 (s0) |
| AGHI-QA (800) | 03_SSA | query | 0.5252 | 0.5327 (0.0075) | 0.5514 (s25) |
| Q-Eval-Full (8566) | 03_SSA | query | 0.3546 | 0.3520 (-0.0026) | 0.3546 (s0) |
| AGIQA-3K (800) | 03_SSA | query | 0.8293 | 0.8288 (-0.0005) | 0.8293 (s0) |
| HPDv2 (7725 pairs) | 03_SSA | query | 77.4110 | 77.4110 (0.0000) | 78.0065 (s25) |
| EvalMI-Val (800) | 03_SSA | layernorm | 0.8784 | 0.8779 (-0.0005) | 0.8784 (s0) |
| AGIQA-20K (1320) | 03_SSA | layernorm | 0.7609 | 0.7528 (-0.0081) | 0.7609 (s0) |
| AGHI-QA (800) | 03_SSA | layernorm | 0.5252 | 0.5341 (0.0089) | 0.5497 (s25) |
| Q-Eval-Full (8566) | 03_SSA | layernorm | 0.3546 | 0.3499 (-0.0047) | 0.3546 (s0) |
| AGIQA-3K (800) | 03_SSA | layernorm | 0.8293 | 0.8285 (-0.0008) | 0.8294 (s1) |
| HPDv2 (7725 pairs) | 03_SSA | layernorm | 77.4110 | 77.5405 (0.1294) | 77.8382 (s15) |
| EvalMI-Val (800) | 04_MARQ_TTA | both | 0.8784 | 0.8714 (-0.0069) | 0.8792 (s1) |
| AGIQA-20K (1320) | 04_MARQ_TTA | both | 0.7609 | 0.7469 (-0.0139) | 0.7609 (s0) |
| AGHI-QA (800) | 04_MARQ_TTA | both | 0.5252 | 0.5552 (0.0300) | 0.5631 (s15) |
| Q-Eval-Full (8566) | 04_MARQ_TTA | both | 0.3546 | 0.3815 (0.0270) | 0.3840 (s10) |
| AGIQA-3K (800) | 04_MARQ_TTA | both | 0.8293 | 0.8407 (0.0115) | 0.8412 (s10) |
| HPDv2 (7725 pairs) | 04_MARQ_TTA | both | 77.4110 | 77.3333 (-0.0777) | 77.5793 (s2) |
| EvalMI-Val (800) | 04_MARQ_TTA | query | 0.8784 | 0.8781 (-0.0002) | 0.8788 (s3) |
| AGIQA-20K (1320) | 04_MARQ_TTA | query | 0.7609 | 0.7627 (0.0018) | 0.7627 (s5) |
| AGHI-QA (800) | 04_MARQ_TTA | query | 0.5252 | 0.5439 (0.0187) | 0.5730 (s25) |
| Q-Eval-Full (8566) | 04_MARQ_TTA | query | 0.3546 | 0.3667 (0.0121) | 0.3833 (s25) |
| AGIQA-3K (800) | 04_MARQ_TTA | query | 0.8293 | 0.8354 (0.0062) | 0.8424 (s25) |
| HPDv2 (7725 pairs) | 04_MARQ_TTA | query | 77.4110 | 77.4887 (0.0777) | 77.5793 (s4) |
| EvalMI-Val (800) | 04_MARQ_TTA | layernorm | 0.8784 | 0.8767 (-0.0017) | 0.8796 (s2) |
| AGIQA-20K (1320) | 04_MARQ_TTA | layernorm | 0.7609 | 0.7485 (-0.0124) | 0.7609 (s0) |
| AGHI-QA (800) | 04_MARQ_TTA | layernorm | 0.5252 | 0.5464 (0.0212) | 0.5629 (s25) |
| Q-Eval-Full (8566) | 04_MARQ_TTA | layernorm | 0.3546 | 0.3769 (0.0223) | 0.3828 (s10) |
| AGIQA-3K (800) | 04_MARQ_TTA | layernorm | 0.8293 | 0.8374 (0.0081) | 0.8409 (s10) |
| HPDv2 (7725 pairs) | 04_MARQ_TTA | layernorm | 77.4110 | 77.3981 (-0.0129) | 77.5275 (s3) |

**`PKU-4K` & `HPDv2` Loss Isolation (`part2a_pku_hpd_loss_isolation.csv`):**

| Dataset | Variant (beta) | ZS | Pure Final (Gain) | Final Blended (Gain) |
| --- | --- | --- | --- | --- |
| PKU-AIGIQA-4K (800) | 00_Locked_MARQ_TTA (b=0.25) | 0.6308 | 0.6288 (-0.002) | 0.6276 (-0.0033) |
| PKU-AIGIQA-4K (800) | 01_Only_Desc10 (Pure AE50) (b=0.0) | 0.6308 | 0.6285 (-0.0024) | 0.6285 (-0.0024) |
| PKU-AIGIQA-4K (800) | 02_Only_ITC (0.20) (b=0.0) | 0.6308 | 0.6286 (-0.0022) | 0.6286 (-0.0022) |
| PKU-AIGIQA-4K (800) | 03_Only_PriorMSE_Locked (b=0.0) | 0.6308 | 0.6157 (-0.0152) | 0.6157 (-0.0152) |
| PKU-AIGIQA-4K (800) | 04_Only_Cos128_Locked (b=0.0) | 0.6308 | 0.643 (0.0122) | 0.643 (0.0122) |
| PKU-AIGIQA-4K (800) | 05_Only_PriorMSE_Consensus (b=0.0) | 0.6308 | 0.6307 (-0.0001) | 0.6307 (-0.0001) |
| PKU-AIGIQA-4K (800) | 06_Only_PromptGroupRank (b=0.0) | 0.6308 | 0.6296 (-0.0012) | 0.6296 (-0.0012) |
| PKU-AIGIQA-4K (800) | 07_Consensus_MARQ_TTA (b=0.25) | 0.6308 | 0.6447 (0.0139) | 0.6437 (0.0129) |
| HPDv2 (800 / 1691p) | 00_Locked_MARQ_TTA (b=0.25) | 79.1839 | 79.2431 (0.0591) | 79.8936 (0.7096) |
| HPDv2 (800 / 1691p) | 01_Only_Desc10 (Pure AE50) (b=0.0) | 79.1839 | 79.0065 (-0.1774) | 79.0065 (-0.1774) |
| HPDv2 (800 / 1691p) | 02_Only_ITC (0.20) (b=0.0) | 79.1839 | 78.8291 (-0.3548) | 78.8291 (-0.3548) |
| HPDv2 (800 / 1691p) | 03_Only_PriorMSE_Locked (b=0.0) | 79.1839 | 79.3022 (0.1183) | 79.3022 (0.1183) |
| HPDv2 (800 / 1691p) | 04_Only_Cos128_Locked (b=0.0) | 79.1839 | 79.1248 (-0.0591) | 79.1248 (-0.0591) |
| HPDv2 (800 / 1691p) | 05_Only_PriorMSE_Consensus (b=0.0) | 79.1839 | 78.9474 (-0.2365) | 78.9474 (-0.2365) |
| HPDv2 (800 / 1691p) | 06_Only_PromptGroupRank (b=0.0) | 79.1839 | 79.1839 (0.0) | 79.1839 (0.0) |
| HPDv2 (800 / 1691p) | 07_Consensus_MARQ_TTA (b=0.25) | 79.1839 | 78.9474 (-0.2365) | 79.7753 (0.5914) |

**Unified Consensus 5-Seed Summary (`unified_solution_5seeds_summary.csv`):**

| Dataset | Step | Zero-Shot | Prompt-Coherent Locked (Gain) | Unified Consensus (Gain) | Unified vs Locked | Gates Mean |
| --- | --- | --- | --- | --- | --- | --- |
| PKU-AIGIQA-4K (800) | 20 | 0.6306±0.0007 / 0.6419±0.0007 | 0.6250±0.0016 / 0.6377±0.0024 (-0.0056±0.0013) | 0.6431±0.0019 / 0.6485±0.0017 (+0.0125±0.0014 / +0.0066±0.0012) | +0.0181±0.0012 | 0.00/0.00/1.00 (b=0.25) |
| HPDv2-Full (3539 / 7725 pairs) | 15 | 77.35±0.07% | 77.04±0.13% (-0.31±0.09%) | 77.43±0.13% (+0.08±0.06%) | +0.39±0.10% | 1.00/1.00/0.00 (b=0.06) |
| HPDv2 (800) [Prompt-Coherent] | 15 | 79.22±0.16% | 79.61±0.18% (+0.39±0.22%) | 79.24±0.18% (+0.02±0.16%) | -0.37±0.30% | 1.00/1.00/0.03 (b=0.07) |
| AGIQA-3K (800, Qwen8B) | 20 | 0.8291±0.0006 / 0.8398±0.0011 | 0.8257±0.0009 / 0.8473±0.0006 (-0.0034±0.0011) | 0.8256±0.0009 / 0.8473±0.0007 (-0.0035±0.0011 / +0.0076±0.0010) | -0.0001±0.0002 | 1.00/1.00/0.96 (b=0.24) |
| AGHI-QA (Full = 800) | 25 | 0.5245±0.0016 / 0.5345±0.0019 | 0.5809±0.0026 / 0.5915±0.0028 (+0.0565±0.0031) | 0.5809±0.0026 / 0.5915±0.0028 (+0.0565±0.0031 / +0.0570±0.0030) | +0.0000±0.0000 | 1.00/1.00/1.00 (b=0.25) |
| AGIQA-20K (Full = 1320) | 25 | 0.7595±0.0014 / 0.7722±0.0019 | 0.7748±0.0026 / 0.7928±0.0025 (+0.0153±0.0014) | 0.7748±0.0026 / 0.7928±0.0025 (+0.0153±0.0014 / +0.0207±0.0018) | +0.0000±0.0000 | 1.00/1.00/1.00 (b=0.25) |
| AGIQA-3K (Full = 800) | 20 | 0.8291±0.0006 / 0.8398±0.0011 | 0.8419±0.0006 / 0.8636±0.0012 (+0.0128±0.0004) | 0.8415±0.0011 / 0.8632±0.0012 (+0.0125±0.0009 / +0.0234±0.0011) | -0.0004±0.0007 | 1.00/1.00/0.96 (b=0.24) |
| Q-Eval-Full (8566) | 25 | 0.3536±0.0017 / 0.3620±0.0016 | 0.3844±0.0026 / 0.3936±0.0024 (+0.0308±0.0013) | 0.3844±0.0026 / 0.3936±0.0024 (+0.0308±0.0013 / +0.0316±0.0009) | +0.0000±0.0000 | 1.00/1.00/1.00 (b=0.25) |


---
## Part VIII — Classification vs. Retrieval Embeddings (`research_cls_vs_ret/`)

Sources: [tier1_exp1_classification.csv](file:///home/ovais/QFormer_IQA_TTA/research_cls_vs_ret/results/tier1_exp1_classification.csv), [tier1_exp2_severity_mos_probes.csv](file:///home/ovais/QFormer_IQA_TTA/research_cls_vs_ret/results/tier1_exp2_severity_mos_probes.csv), [tier1_exp4_disentanglement.csv](file:///home/ovais/QFormer_IQA_TTA/research_cls_vs_ret/results/tier1_exp4_disentanglement.csv), [tier1_exp5_geometry.csv](file:///home/ovais/QFormer_IQA_TTA/research_cls_vs_ret/results/tier1_exp5_geometry.csv), [tier2_exp1_2_probes.csv](file:///home/ovais/QFormer_IQA_TTA/research_cls_vs_ret/results/tier2_exp1_2_probes.csv), [tier2_exp3_retrieval.csv](file:///home/ovais/QFormer_IQA_TTA/research_cls_vs_ret/results/tier2_exp3_retrieval.csv), [tier3_partA_marqtta_retrieval.csv](file:///home/ovais/QFormer_IQA_TTA/research_cls_vs_ret/results/tier3_partA_marqtta_retrieval.csv)

**Tier 1: Classification (`Exp 1`), Severity/MOS Probes (`Exp 2`), Geometry (`Exp 5`) & Disentanglement (`Exp 4`):**

| Representation | Cat7 LP Acc | Cat7 F1 | kNN-5 Acc | EvalMI-Val SRCC | AGHI SRCC | A20K SRCC | eRank (EvalMI) | Anisotropy Cos | Semantic Gap (AGHI) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v_eva_1024 | 0.5433 | 0.3988 | 0.465 | 0.7758 | 0.4385 | 0.7227 | 141.26 | 0.8755 | 0.0744 |
| v_vit_cls_1408 | 0.5217 | 0.3924 | 0.4667 | 0.8112 | 0.53 | 0.7365 | 201.92 | 0.3811 | 0.3433 |
| v_vit_pmean_1408 | 0.545 | 0.3855 | 0.4783 | 0.8041 | 0.5266 | 0.7294 | 204.35 | 0.6469 | 0.1588 |
| v_vit_pstd_1408 | 0.5267 | 0.3499 | 0.47 | 0.7476 | 0.4177 | 0.6794 | 300.63 | 0.979 | 0.0068 |
| v_vit_rich_2816 | 0.5067 | 0.3848 | 0.4667 | 0.8157 | 0.5414 | 0.7448 | 210.74 | 0.68 | 0.1751 |
| v_qformer_768 | 0.5617 | 0.4126 | 0.4583 | 0.8799 | 0.5298 | 0.7622 | 4.55 | 0.8839 | 0.0012 |
| t_eva_1024 | 0.4183 | 0.2812 | 0.3983 | 0.2307 | 0.1754 | 0.0616 | 102.68 | 0.2064 | 0.6878 |

**Tier 2: Classification & Severity Probes Across Trained Embeddings (`tier2_exp1_2_probes.csv`):**

| Representation | Cat7 LP Acc | Cat7 Disjoint | Syn Art AUC | EvalMI Probe | AGHI Probe | A20K Probe | A3K Probe | Q-Eval Probe |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v_eva_1024 | 0.5433 | 0.5583 | 0.6848 | 0.759 | 0.3906 | 0.716 | 0.7917 | 0.2824 |
| v_vit_cls_1408 | 0.5217 | 0.5366 | 0.6994 | 0.8146 | 0.5249 | 0.7511 | 0.8101 | 0.3922 |
| v_qformer_768 | 0.5533 | 0.5366 | 0.6346 | 0.8799 | 0.5247 | 0.7609 | 0.8285 | 0.3914 |
| C_cls_head | 0.4883 | 0.5014 | 0.6755 | 0.6685 | 0.3172 | 0.6127 | 0.7164 | 0.2531 |
| C_cls_ft | 0.5033 | 0.5041 | 0.6366 | 0.5368 | 0.1603 | 0.4474 | 0.5871 | 0.1796 |
| D_sev_mos | 0.53 | 0.5339 | 0.6324 | 0.8079 | 0.5168 | 0.7006 | 0.7826 | 0.4109 |
| D_sev_cues | 0.5 | 0.5149 | 0.7365 | 0.67 | 0.2431 | 0.5957 | 0.7475 | 0.1396 |
| E1_mos_naive | 0.4667 | 0.4743 | 0.6055 | 0.798 | 0.4446 | 0.6975 | 0.7548 | 0.3637 |
| E2_mos_deconf | 0.4533 | 0.458 | 0.5905 | 0.7917 | 0.4159 | 0.6974 | 0.7598 | 0.365 |
| E2_eps03_m25 | 0.4817 | 0.458 | 0.5916 | 0.7962 | 0.511 | 0.7146 | 0.7797 | 0.4155 |
| E2_eps10_m15 | 0.465 | 0.4607 | 0.6381 | 0.8003 | 0.5089 | 0.7016 | 0.7647 | 0.3405 |
| E3_mos_rich2816 | 0.4517 | 0.4417 | 0.598 | 0.7894 | 0.4667 | 0.6848 | 0.7551 | 0.3585 |
| F1_joint_shared | 0.5133 | 0.5285 | 0.7365 | 0.7815 | 0.5003 | 0.7019 | 0.6698 | 0.3679 |
| F2_dual_sem | 0.4717 | 0.4878 | 0.65 | 0.2874 | 0.0099 | 0.29 | 0.2962 | 0.1474 |
| F2_dual_qual | 0.38 | 0.3957 | 0.5751 | 0.7924 | 0.477 | 0.6952 | 0.7818 | 0.3623 |
| F2_dual_concat | 0.51 | 0.5285 | 0.6719 | 0.7896 | 0.4639 | 0.6956 | 0.7781 | 0.3804 |

**Tier 2: Softmax-MOS & Top-5 Retrieval Audit (`tier2_exp3_retrieval.csv`, selected datasets):**

| Dataset | Rep | SM-MOS SRCC | SM-MOS MAE | Top-5 SRCC | Top-5 SemSim | HPD SM Acc% |
| --- | --- | --- | --- | --- | --- | --- |
| evalmi_val_800 | v_eva_1024 | 0.6495 | 0.1038 | 0.559 | 0.5328 | — |
| evalmi_val_800 | v_vit_cls_1408 | 0.5947 | 0.075 | 0.5748 | 0.5405 | — |
| evalmi_val_800 | v_qformer_768 | 0.8794 | 0.0433 | 0.8802 | 0.3875 | — |
| evalmi_val_800 | C_cls_head | 0.5903 | 0.0776 | 0.5642 | 0.3735 | — |
| evalmi_val_800 | C_cls_ft | 0.474 | 0.089 | 0.4516 | 0.2643 | — |
| evalmi_val_800 | D_sev_mos | 0.8091 | 0.0534 | 0.7888 | 0.3804 | — |
| evalmi_val_800 | D_sev_cues | 0.5331 | 0.0937 | 0.5779 | 0.406 | — |
| evalmi_val_800 | E1_mos_naive | 0.8057 | 0.0514 | 0.7798 | 0.3247 | — |
| evalmi_val_800 | E2_mos_deconf | 0.8016 | 0.0517 | 0.782 | 0.3218 | — |
| evalmi_val_800 | E2_eps03_m25 | 0.8034 | 0.0512 | 0.7834 | 0.3842 | — |
| evalmi_val_800 | E2_eps10_m15 | 0.7968 | 0.0519 | 0.7819 | 0.3381 | — |
| evalmi_val_800 | E3_mos_rich2816 | 0.8003 | 0.0524 | 0.7868 | 0.3191 | — |
| evalmi_val_800 | F1_joint_shared | 0.7908 | 0.0529 | 0.7795 | 0.4301 | — |
| evalmi_val_800 | F2_dual_sem | 0.3017 | 0.1022 | 0.2819 | 0.5047 | — |
| evalmi_val_800 | F2_dual_qual | 0.7982 | 0.0513 | 0.7791 | 0.3127 | — |
| evalmi_val_800 | F2_dual_concat | 0.8042 | 0.0512 | 0.787 | 0.4104 | — |
| aghi_800 | v_eva_1024 | 0.1557 | 0.159 | 0.0723 | 0.3965 | — |
| aghi_800 | v_vit_cls_1408 | 0.0436 | 0.1788 | 0.0359 | 0.4061 | — |
| aghi_800 | v_qformer_768 | 0.5265 | 0.1642 | 0.5172 | 0.2661 | — |
| aghi_800 | C_cls_head | 0.1837 | 0.164 | 0.1381 | 0.2837 | — |
| aghi_800 | C_cls_ft | 0.0926 | 0.1655 | 0.0973 | 0.2186 | — |
| aghi_800 | D_sev_mos | 0.5021 | 0.1633 | 0.4665 | 0.2618 | — |
| aghi_800 | D_sev_cues | 0.4171 | 0.1552 | 0.1537 | 0.2959 | — |
| aghi_800 | E1_mos_naive | 0.4691 | 0.1645 | 0.4757 | 0.2487 | — |
| aghi_800 | E2_mos_deconf | 0.457 | 0.1642 | 0.4668 | 0.248 | — |
| aghi_800 | E2_eps03_m25 | 0.5159 | 0.1623 | 0.5012 | 0.2686 | — |
| aghi_800 | E2_eps10_m15 | 0.4736 | 0.1636 | 0.4955 | 0.2571 | — |
| aghi_800 | E3_mos_rich2816 | 0.5161 | 0.1595 | 0.4973 | 0.238 | — |
| aghi_800 | F1_joint_shared | 0.4737 | 0.1657 | 0.4894 | 0.3111 | — |
| aghi_800 | F2_dual_sem | 0.0856 | 0.164 | 0.0895 | 0.3552 | — |
| aghi_800 | F2_dual_qual | 0.4721 | 0.1627 | 0.4845 | 0.2391 | — |
| aghi_800 | F2_dual_concat | 0.4881 | 0.1629 | 0.4604 | 0.2942 | — |
| a20k_1320 | v_eva_1024 | 0.6421 | 0.2807 | 0.5085 | 0.2175 | — |
| a20k_1320 | v_vit_cls_1408 | 0.5072 | 0.292 | 0.4446 | 0.2278 | — |
| a20k_1320 | v_qformer_768 | 0.7606 | 0.2886 | 0.7536 | 0.1686 | — |
| a20k_1320 | C_cls_head | 0.4796 | 0.3071 | 0.4483 | 0.1491 | — |
| a20k_1320 | C_cls_ft | 0.3802 | 0.2827 | 0.3525 | 0.1248 | — |
| a20k_1320 | D_sev_mos | 0.7252 | 0.3168 | 0.6958 | 0.1561 | — |
| a20k_1320 | D_sev_cues | 0.5193 | 0.2561 | 0.5236 | 0.1662 | — |
| a20k_1320 | E1_mos_naive | 0.6982 | 0.3328 | 0.6828 | 0.1313 | — |
| a20k_1320 | E2_mos_deconf | 0.7005 | 0.3328 | 0.6862 | 0.1302 | — |
| a20k_1320 | E2_eps03_m25 | 0.7192 | 0.3299 | 0.7011 | 0.1447 | — |
| a20k_1320 | E2_eps10_m15 | 0.6941 | 0.337 | 0.6839 | 0.1355 | — |
| a20k_1320 | E3_mos_rich2816 | 0.6996 | 0.3354 | 0.6709 | 0.1281 | — |
| a20k_1320 | F1_joint_shared | 0.6827 | 0.3317 | 0.6665 | 0.1655 | — |
| a20k_1320 | F2_dual_sem | 0.1282 | 0.2837 | 0.1281 | 0.1913 | — |
| a20k_1320 | F2_dual_qual | 0.69 | 0.3338 | 0.6706 | 0.1224 | — |
| a20k_1320 | F2_dual_concat | 0.694 | 0.3336 | 0.6712 | 0.152 | — |
| a3k_800 | v_eva_1024 | 0.7382 | 0.2064 | 0.6374 | 0.2259 | — |
| a3k_800 | v_vit_cls_1408 | 0.6565 | 0.1764 | 0.6139 | 0.2396 | — |
| a3k_800 | v_qformer_768 | 0.8292 | 0.1743 | 0.8284 | 0.1768 | — |
| a3k_800 | C_cls_head | 0.6576 | 0.1827 | 0.6343 | 0.1659 | — |
| a3k_800 | C_cls_ft | 0.6105 | 0.1874 | 0.6021 | 0.1431 | — |
| a3k_800 | D_sev_mos | 0.8011 | 0.1966 | 0.7813 | 0.1687 | — |
| a3k_800 | D_sev_cues | 0.638 | 0.1922 | 0.6959 | 0.1775 | — |
| a3k_800 | E1_mos_naive | 0.7944 | 0.1978 | 0.7703 | 0.1493 | — |
| a3k_800 | E2_mos_deconf | 0.7925 | 0.1979 | 0.775 | 0.1454 | — |
| a3k_800 | E2_eps03_m25 | 0.8046 | 0.1999 | 0.7878 | 0.1602 | — |
| a3k_800 | E2_eps10_m15 | 0.7908 | 0.1989 | 0.7794 | 0.1509 | — |
| a3k_800 | E3_mos_rich2816 | 0.7959 | 0.1963 | 0.774 | 0.1492 | — |
| a3k_800 | F1_joint_shared | 0.7905 | 0.1948 | 0.7785 | 0.18 | — |
| a3k_800 | F2_dual_sem | 0.3164 | 0.2024 | 0.27 | 0.2086 | — |
| a3k_800 | F2_dual_qual | 0.7946 | 0.1983 | 0.7775 | 0.1449 | — |
| a3k_800 | F2_dual_concat | 0.7934 | 0.1984 | 0.7737 | 0.1674 | — |
| qeval_500 | v_eva_1024 | 0.137 | 0.1247 | 0.1272 | 0.3785 | — |
| qeval_500 | v_vit_cls_1408 | 0.1701 | 0.1183 | 0.1434 | 0.3826 | — |
| qeval_500 | v_qformer_768 | 0.3958 | 0.1043 | 0.386 | 0.2622 | — |
| qeval_500 | C_cls_head | 0.2799 | 0.1176 | 0.2517 | 0.2477 | — |
| qeval_500 | C_cls_ft | 0.1322 | 0.1243 | 0.1591 | 0.1938 | — |
| qeval_500 | D_sev_mos | 0.4014 | 0.1042 | 0.3787 | 0.2585 | — |
| qeval_500 | D_sev_cues | 0.2688 | 0.1139 | 0.1737 | 0.2803 | — |
| qeval_500 | E1_mos_naive | 0.4004 | 0.1053 | 0.3639 | 0.2307 | — |
| qeval_500 | E2_mos_deconf | 0.4016 | 0.1048 | 0.3652 | 0.2289 | — |
| qeval_500 | E2_eps03_m25 | 0.4121 | 0.104 | 0.3958 | 0.2619 | — |
| qeval_500 | E2_eps10_m15 | 0.371 | 0.1073 | 0.332 | 0.2361 | — |
| qeval_500 | E3_mos_rich2816 | 0.4234 | 0.1046 | 0.3649 | 0.2296 | — |
| qeval_500 | F1_joint_shared | 0.3796 | 0.1064 | 0.3484 | 0.2925 | — |
| qeval_500 | F2_dual_sem | 0.0707 | 0.1325 | 0.0411 | 0.3324 | — |
| qeval_500 | F2_dual_qual | 0.4117 | 0.1045 | 0.387 | 0.223 | — |
| qeval_500 | F2_dual_concat | 0.4109 | 0.1045 | 0.3757 | 0.2774 | — |
| hpd_800 | v_eva_1024 | 0.648 | 0.2447 | 0.5218 | 0.2621 | 76.7 |
| hpd_800 | v_vit_cls_1408 | 0.5541 | 0.2311 | 0.4883 | 0.2887 | 75.04 |
| hpd_800 | v_qformer_768 | 0.7133 | 0.231 | 0.7137 | 0.2177 | 79.24 |
| hpd_800 | C_cls_head | 0.5807 | 0.2322 | 0.545 | 0.1909 | 74.63 |
| hpd_800 | C_cls_ft | 0.5252 | 0.2308 | 0.4753 | 0.159 | 71.38 |
| hpd_800 | D_sev_mos | 0.6301 | 0.2455 | 0.5633 | 0.2019 | 74.69 |
| hpd_800 | D_sev_cues | 0.4699 | 0.2377 | 0.4995 | 0.2084 | 70.96 |
| hpd_800 | E1_mos_naive | 0.6134 | 0.2553 | 0.5803 | 0.166 | 75.04 |
| hpd_800 | E2_mos_deconf | 0.6091 | 0.256 | 0.5581 | 0.1661 | 75.4 |
| hpd_800 | E2_eps03_m25 | 0.6243 | 0.2569 | 0.5892 | 0.176 | 75.34 |
| hpd_800 | E2_eps10_m15 | 0.6118 | 0.2566 | 0.5746 | 0.1688 | 74.99 |
| hpd_800 | E3_mos_rich2816 | 0.5789 | 0.256 | 0.5301 | 0.1674 | 75.04 |
| hpd_800 | F1_joint_shared | 0.5772 | 0.2583 | 0.5479 | 0.2052 | 74.75 |
| hpd_800 | F2_dual_sem | 0.1563 | 0.246 | 0.1735 | 0.2588 | 57.54 |
| hpd_800 | F2_dual_qual | 0.5932 | 0.2559 | 0.5282 | 0.1641 | 74.28 |
| hpd_800 | F2_dual_concat | 0.589 | 0.2558 | 0.5253 | 0.1968 | 74.93 |

**Tier 3 Part A: MARQ-TTA with Swapped Retrieval Embeddings (`tier3_partA_marqtta_retrieval.csv`):**

| Variant | Dataset | Step | Ret SRCC | Prior SRCC | ZS SRCC | Pure TTA (Delta) | Final Blend (Delta) | HPD PairAcc% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline_AE50 | AGHI-QA (800) | 25 | 0.2728 | 0.5512 | 0.527 | 0.5566 (0.0296) | 0.5794 (0.0524) | — |
| Baseline_AE50 | AGIQA-20K (1320) | 25 | 0.4626 | 0.6776 | 0.7612 | 0.772 (0.0108) | 0.778 (0.0168) | — |
| Baseline_AE50 | AGIQA-3K (800) | 20 | 0.4238 | 0.7992 | 0.8297 | 0.8321 (0.0024) | 0.8449 (0.0152) | — |
| Baseline_AE50 | Q-Eval-Sub (500) | 25 | 0.2996 | 0.3485 | 0.3963 | 0.4418 (0.0455) | 0.4445 (0.0482) | — |
| Baseline_AE50 | HPDv2 (800) | 15 | 69.96 | 72.38 | 79.18 | 79.48 (0.3) | 0.7287 (0.95) | 80.13 |
| VarA_EVACLIP_1024 | AGHI-QA (800) | 25 | 0.1557 | 0.5285 | 0.527 | 0.5554 (0.0284) | 0.5732 (0.0462) | — |
| VarA_EVACLIP_1024 | AGIQA-20K (1320) | 25 | 0.6421 | 0.6686 | 0.7612 | 0.7707 (0.0095) | 0.7761 (0.0149) | — |
| VarA_EVACLIP_1024 | AGIQA-3K (800) | 20 | 0.7382 | 0.8067 | 0.8297 | 0.8322 (0.0025) | 0.8453 (0.0156) | — |
| VarA_EVACLIP_1024 | Q-Eval-Sub (500) | 25 | 0.137 | 0.3122 | 0.3963 | 0.4357 (0.0394) | 0.4347 (0.0384) | — |
| VarA_EVACLIP_1024 | HPDv2 (800) | 15 | 76.7 | 71.85 | 79.18 | 79.36 (0.18) | 0.7296 (0.95) | 80.13 |
| VarB_ViT_Penult1408 | AGHI-QA (800) | 25 | 0.0436 | 0.4549 | 0.527 | 0.5511 (0.0241) | 0.5582 (0.0312) | — |
| VarB_ViT_Penult1408 | AGIQA-20K (1320) | 25 | 0.5072 | 0.6688 | 0.7612 | 0.7721 (0.0109) | 0.7742 (0.013) | — |
| VarB_ViT_Penult1408 | AGIQA-3K (800) | 20 | 0.6565 | 0.8078 | 0.8297 | 0.832 (0.0023) | 0.8429 (0.0132) | — |
| VarB_ViT_Penult1408 | Q-Eval-Sub (500) | 25 | 0.1701 | 0.2939 | 0.3963 | 0.4278 (0.0315) | 0.4213 (0.025) | — |
| VarB_ViT_Penult1408 | HPDv2 (800) | 15 | 75.04 | 75.04 | 79.18 | 79.42 (0.24) | 0.7252 (0.89) | 80.07 |
| VarC_Cls_Head | AGHI-QA (800) | 25 | 0.1837 | 0.4861 | 0.527 | 0.5531 (0.0261) | 0.5645 (0.0375) | — |
| VarC_Cls_Head | AGIQA-20K (1320) | 25 | 0.4796 | 0.6713 | 0.7612 | 0.7739 (0.0127) | 0.7805 (0.0193) | — |
| VarC_Cls_Head | AGIQA-3K (800) | 20 | 0.6576 | 0.7873 | 0.8297 | 0.8331 (0.0034) | 0.8454 (0.0157) | — |
| VarC_Cls_Head | Q-Eval-Sub (500) | 25 | 0.2799 | 0.3637 | 0.3963 | 0.4344 (0.0381) | 0.4422 (0.0459) | — |
| VarC_Cls_Head | HPDv2 (800) | 15 | 74.63 | 75.58 | 79.18 | 79.24 (0.06) | 0.7384 (1.19) | 80.37 |
| VarD_Sev_MOS | AGHI-QA (800) | 25 | 0.5021 | 0.577 | 0.527 | 0.5547 (0.0277) | 0.5754 (0.0484) | — |
| VarD_Sev_MOS | AGIQA-20K (1320) | 25 | 0.7252 | 0.7345 | 0.7612 | 0.7747 (0.0135) | 0.7823 (0.0211) | — |
| VarD_Sev_MOS | AGIQA-3K (800) | 20 | 0.8011 | 0.8376 | 0.8297 | 0.8337 (0.004) | 0.8463 (0.0166) | — |
| VarD_Sev_MOS | Q-Eval-Sub (500) | 25 | 0.4014 | 0.3914 | 0.3963 | 0.4299 (0.0336) | 0.4361 (0.0398) | — |
| VarD_Sev_MOS | HPDv2 (800) | 15 | 74.69 | 74.04 | 79.18 | 79.36 (0.18) | 0.7281 (0.77) | 79.95 |
| VarE1_MOS_Naive | AGHI-QA (800) | 25 | 0.4691 | 0.5696 | 0.527 | 0.5566 (0.0296) | 0.5774 (0.0504) | — |
| VarE1_MOS_Naive | AGIQA-20K (1320) | 25 | 0.6982 | 0.7327 | 0.7612 | 0.7754 (0.0142) | 0.7825 (0.0213) | — |
| VarE1_MOS_Naive | AGIQA-3K (800) | 20 | 0.7944 | 0.8403 | 0.8297 | 0.8343 (0.0046) | 0.8472 (0.0175) | — |
| VarE1_MOS_Naive | Q-Eval-Sub (500) | 25 | 0.4004 | 0.3978 | 0.3963 | 0.4302 (0.0339) | 0.4378 (0.0415) | — |
| VarE1_MOS_Naive | HPDv2 (800) | 15 | 75.04 | 74.22 | 79.18 | 79.42 (0.24) | 0.7278 (0.6) | 79.78 |
