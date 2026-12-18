# Unified File Manifest: `ypseudo_teaching_ymm_all_files/`

All reports, CSV tables, and Python scripts from the 4-Agent Mathematical & Empirical Investigation of how the Stage-1 prior $y_{\text{pseudo}} = 0.50\,S_{\text{holistic}} + 0.50\,y_{\text{MG4}}$ teaches the multimodal student $\hat{y}_{\text{MM}}(\mathbf{Q})$ during Episodic `Query_Only` (`[1, 32, 768]`, `24,576` parameters) TTA are consolidated in this single directory:

`/home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/`

---

## 1. Master Synthesis & Individual Agent Reports (`6` Markdown Documents)

| File | Description |
| :--- | :--- |
| [`MASTER_UNIFIED_EXPLANATION.md`](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/MASTER_UNIFIED_EXPLANATION.md) | **Start Here**: Definitive 4-pillar mathematical & empirical synthesis connecting all 4 agents' theorems, proofs, boundary conditions, and headline CSV tables. |
| [`README_FILE_MANIFEST.md`](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/README_FILE_MANIFEST.md) | Complete categorized index of every `.md`, `.csv`, and `.py` file in this unified folder. |
| [`AGENT_1_REPORT.md`](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/AGENT_1_REPORT.md) | **Agent 1**: Shared-query batch bottleneck (`BS=1..Full(N)`), 100-step asymptotic interpolation floor, 7-tier parameter unfreezing hierarchy, and closed-form Step-0 Jacobian SVD / Spectral NTK low-pass filter (`Exp 1A, 1B, 1C`). |
| [`AGENT_2_REPORT.md`](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/AGENT_2_REPORT.md) | **Agent 2**: Breaking the Grand GT-Oracle Static Ensemble Ceiling (`Exp 2A`), orthogonal noise rejection & asymmetric pairwise margin rescue (`Exp 2C`), and 55-row counterfactual `y_pseudo` dissection (`Exp 2B`: `C1..C6b`). |
| [`AGENT_3_REPORT.md`](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/AGENT_3_REPORT.md) | **Agent 3**: Pre-QF vs. Post-QF parameter-matched adapters & surgical frozen cross-attention control (`Exp 3A`), live ViT `[CLS] -> 256 patch` shift & 5-fold batch-disjoint GT linear probes (`Exp 3B`), and blindspot-vs-precision division of labor (`Exp 3C`). |
| [`AGENT_4_REPORT.md`](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/AGENT_4_REPORT.md) | **Agent 4**: Pointwise $L_2$ calibration vs. global rank audit (`Step 1`), direct $\mathbb{R}^{24576}$ True-GT Oracle gradient cosines & Jacobian noise suppression (`Exp 4A`), batching regime $\times$ loss interaction (`Exp 4B`), and 6-target `y_pseudo` branch decomposition (`Exp 4C`). |

---

## 2. Empirical Result Tables (`35` CSV Files)

### Agent 1 — Batch Bottleneck, Unfreezing Hierarchy & Spectral NTK (`10` CSVs)
- [`exp1a_prior_mse_bs_summary.csv`](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/exp1a_prior_mse_bs_summary.csv) — 37-row summary across `BS = 1, 2, 4, 8, 16, 32, 64, Full(N)` and 6 dataset/ordering configs (`beta=0` Pure `y_MM`, `Only_PriorMSE`).
- [`exp1a_prior_mse_bs_trajectory.csv`](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/exp1a_prior_mse_bs_trajectory.csv) — Step-by-step (`s = 0..25`) trajectory metrics including within-batch vs. between-batch MSE.
- [`exp1a_100step_bs64_floor.csv`](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/exp1a_100step_bs64_floor.csv) — 100-step `BS=64` asymptotic convergence to `y_pseudo` across `AGIQA-20K`, `Q-Eval`, and `AGHI-QA`.
- [`exp1a_preserved_100step_bs1_2_4_a20k.csv`](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/exp1a_preserved_100step_bs1_2_4_a20k.csv) — 100-step `BS=1, 2, 4` exact interpolation runs on `AGIQA-20K`.
- [`exp1b_unfreeze_hierarchy_summary.csv`](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/exp1b_unfreeze_hierarchy_summary.csv) — 21-row summary across 7 parameter unfreezing subsets (`24,576` to `186,146,817` params) $\times$ 3 datasets.
- [`exp1b_unfreeze_hierarchy_trajectory.csv`](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/exp1b_unfreeze_hierarchy_trajectory.csv) — Full step-by-step trajectories for all 21 unfreezing runs.
- [`exp1c_jacobian_spectrum_summary.csv`](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/exp1c_jacobian_spectrum_summary.csv) — Singular value spectra ($\sigma_1, \sigma_{64}, \sigma_1/\sigma_{64}$, Shannon effective rank, Participation Ratio) for `Query_Only` vs. `LN_Only` vs. `MLP_IQA_Only`.
- [`exp1c_rank_k_and_ntk_projection.csv`](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/exp1c_rank_k_and_ntk_projection.csv) — Closed-form zero-step Truncated SVD & continuous-time NTK filter sweeps ($\tau \in [0, 1000]$).
- [`exp1c_jacobian_per_mode_snr.csv`](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/exp1c_jacobian_per_mode_snr.csv) — Mode-by-mode ($k = 1\dots 64$) cumulative GT signal vs. teacher noise energy and SNR gain $G_{\text{SNR}}(k)$.
- [`exp1c_singular_mode_semantics.csv`](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/exp1c_singular_mode_semantics.csv) — Physical alignment of leading singular modes $u_1\dots u_5$ with batch offset, quality slope, visual/prompt PC1, and 4 CleanMetaNet aspect gates.

### Agent 2 — Static Ensemble Ceiling, Counterfactual Priors & Error Orthogonality (`7` CSVs)
- [`exp2a_oracle_static_ceiling_vs_tta.csv`](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/exp2a_oracle_static_ceiling_vs_tta.csv) — Grand GT-Oracle Static Ensemble Ceiling (across raw, z-score, and rank blends) vs. Episodic TTA across 5 OOD datasets (`6` configs including `Q-Eval-Full 8566`).
- [`exp2a_alpha_grid_curves.csv`](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/exp2a_alpha_grid_curves.csv) — Fine-grid $\alpha \in [0.00, 1.00]$ ($\Delta\alpha = 0.01$) static blending curves across all modes and datasets.
- [`exp2b_counterfactual_summary.csv`](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/exp2b_counterfactual_summary.csv) (and [`exp2b_counterfactual_ypseudo_summary.csv`](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/exp2b_counterfactual_ypseudo_summary.csv)) — 55-row counterfactual prior dissection (`C1` Real, `C2` Global Mean, `C3` Batch Mean, `C3b/c` Batch Affine + MM Centered, `C4` Within-Batch Z-Score + MM Affine, `C5` Shuffled Null, `C6` GT + IID Noise, `C6b` GT + Feature-Correlated Noise at matched SRCC) across `AGHI-QA`, `AGIQA-20K`, and `Q-Eval`.
- [`exp2b_counterfactual_trajectories.csv`](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/exp2b_counterfactual_trajectories.csv) — Step-by-step trajectories (`s = 0..25`) for all 55 counterfactual runs.
- [`exp2c_error_orthogonality_summary.csv`](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/exp2c_error_orthogonality_summary.csv) — Student/teacher residual correlations, between/within-batch error decomposition, `corr(Δ_TTA, teacher_noise)` vs. `corr(Δ_static, teacher_noise)`, and `RESCUE` vs. `RISK` pairwise margin statistics.
- [`exp2c_pairwise_inversion_stratified.csv`](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/exp2c_pairwise_inversion_stratified.csv) — Pairwise concordance stratified by GT gap quartiles (`Q1..Q4`) and student inversion severity (`Mild`, `Severe`, `Catastrophic`).

### Agent 3 — Cross-Attention Re-Steering, GT Feature Probes & Blindspot Stratification (`7` CSVs)
- [`exp3a_pre_vs_post_cross_attn_summary.csv`](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/exp3a_pre_vs_post_cross_attn_summary.csv) — Summary comparing Pre-QF `Query_Only` (`05`) vs. Frozen-Cross-Attn (`04`) vs. Post-QF `[1, 32, 768]` TokenDelta (`02`) vs. Post-QF LinearRank16 (`03`) vs. Post-QF Shift (`01`).
- [`exp3a_pre_vs_post_cross_attn_trajectory.csv`](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/exp3a_pre_vs_post_cross_attn_trajectory.csv) — Full step-by-step trajectories across all adapter placements, LRs, losses, and datasets.
- [`exp3b_cross_attention_shift.csv`](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/exp3b_cross_attention_shift.csv) — Step-0 $\to$ Step-20 ViT `[CLS]` vs. `1..256` spatial patch mass shift, spatial entropy, TV distance, inter-query cosine diversity, and L10/L12 effective rank.
- [`exp3b_per_layer_cross_attn.csv`](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/exp3b_per_layer_cross_attn.csv) — Layer-by-layer (`L0, L2, L4, L6, L8, L10`) cross-attention shift breakdown.
- [`exp3b_linear_probe_info_gain.csv`](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/exp3b_linear_probe_info_gain.csv) — 5-fold episodic-batch-disjoint `GroupKFold` ridge regression probes on `mean_ln(h_mean)` predicting true human $y^{\text{GT}}$ and $(y^{\text{GT}} - \hat{y}_{\text{ZS}})$.
- [`exp3c_quantile_and_pairwise_stratification.csv`](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/exp3c_quantile_and_pairwise_stratification.csv) — Multi-scale pairwise accuracy (`Fine-Local`, `Medium-Gap`, `Coarse-Macro`) and Bottom-20% Defect AUROC.
- [`exp3c_blindspot_and_defect_subsets.csv`](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/exp3c_blindspot_and_defect_subsets.csv) — Performance on test-time-observable `ZS_Overconfident_Blindspot`, `Severe_VLM_Defects`, and `Prompt_Mismatch_Risk` subsets.

### Agent 4 — Calibration Audit, $\mathbb{R}^{24576}$ Oracle Gradients, Batching & Branch Decomposition (`11` CSVs)
- [`master_existing_ablations_audit.csv`](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/master_existing_ablations_audit.csv) — 288-row master audit of all locked 5-seed LOO/single-loss, historical 5-loss, and pruned controls across 6 benchmarks.
- [`step1_calibration_mse_vs_srcc_audit.csv`](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/step1_calibration_mse_vs_srcc_audit.csv) — 63-row zero-shot SRCC, PLCC, GT-MSE, and Murphy bias/scale decomposition across 9 splits $\times$ 7 branches.
- [`step1_branch_error_correlations.csv`](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/step1_branch_error_correlations.csv) — Error correlations $\text{corr}(\boldsymbol{\epsilon}, \boldsymbol{\eta})$, optimal ensemble variance reduction, and scalar Oracle inner products $\mathcal{I}_{\text{scalar}}$.
- [`exp4a_oracle_gradient_cosines_summary.csv`](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/exp4a_oracle_gradient_cosines_summary.csv) — 55-row exact $\mathbb{R}^{24576}$ query-gradient cosine summary against True-GT Oracle MSE/Rank/Combined objectives (`s = 0, 5, 10, 15, 20`), plus `cos(-g_Desc10, +u_η)` and `J_suppress`.
- [`exp4a_oracle_gradient_per_batch.csv`](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/exp4a_oracle_gradient_per_batch.csv) — Batch-level $\mathbb{R}^{24576}$ gradient cosines, norms, and loss values across all batches and steps.
- [`exp4a_evalmival_fp32_reference.csv`](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/exp4a_evalmival_fp32_reference.csv) — Pure `float32` vs. `amp` gradient verification on `EvalMI-Val`.
- [`exp4b_batching_prompt_coherent_vs_shuffled.csv`](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/exp4b_batching_prompt_coherent_vs_shuffled.csv) (and [`exp4b_batching_interaction_summary.csv`](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/exp4b_batching_interaction_summary.csv)) — 240-row trajectory sweep across 4 batching regimes (`PromptCoherent_BS64`, `Sequential_BS64`, `RandomShuffled_BS64`, `RandomShuffled_BS16`) $\times$ 3 loss modes $\times$ 4 OOD datasets.
- [`exp4c_ypseudo_decomposition_audit.csv`](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/exp4c_ypseudo_decomposition_audit.csv) (and [`exp4c_ypseudo_decomposition.csv`](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/exp4c_ypseudo_decomposition.csv)) — 504-row trajectory sweep replacing $y_{\text{pseudo}}$ inside $\mathcal{L}_{\text{Prior-MSE}}$ with `S_holistic`, `y_MG4`, `y_ret_AE50`, `y_cos_128D`, `y_pseudo_50_50`, and `80ZS+20yPseudo`.
- [`exp4c_ypseudo_step0_oracle_cosines.csv`](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/exp4c_ypseudo_step0_oracle_cosines.csv) — Step-0 $\mathbb{R}^{24576}$ Oracle gradient cosines for all 6 sub-targets across all 4 OOD datasets.

---

## 3. Experiment, Diagnostic & Standalone Worker Scripts (`24` Python Scripts)

- **Agent 1 Scripts**:
  - [`exp1a_prior_mse_bs_and_steps.py`](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/exp1a_prior_mse_bs_and_steps.py), [`exp1a_fast25_prior_mse_bs.py`](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/exp1a_fast25_prior_mse_bs.py), [`exp1b_unfreeze_hierarchy_prior_mse.py`](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/exp1b_unfreeze_hierarchy_prior_mse.py), [`exp1c_jacobian_svd_denoising.py`](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/exp1c_jacobian_svd_denoising.py), [`run_finish_exp1b_and_exp1a.py`](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/run_finish_exp1b_and_exp1a.py)
- **Agent 2 Scripts**:
  - [`exp_2a_2c_oracle_ceiling_and_error_orthogonality.py`](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/exp_2a_2c_oracle_ceiling_and_error_orthogonality.py), [`exp_2b_counterfactual_ypseudo_tta.py`](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/exp_2b_counterfactual_ypseudo_tta.py)
- **Agent 3 Scripts**:
  - [`common_agent3.py`](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/common_agent3.py), [`exp3a_pre_vs_post_cross_attn.py`](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/exp3a_pre_vs_post_cross_attn.py), [`exp3b_cross_attention_and_probe.py`](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/exp3b_cross_attention_and_probe.py), [`exp3c_regime_stratification.py`](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/exp3c_regime_stratification.py), [`run_exp3b_and_3c_combined.py`](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/run_exp3b_and_3c_combined.py)
- **Agent 4 Scripts**:
  - [`agent4_utils.py`](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/agent4_utils.py), [`step1_audit_existing_and_calibration.py`](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/step1_audit_existing_and_calibration.py), [`exp4a_gt_oracle_gradient_alignment.py`](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/exp4a_gt_oracle_gradient_alignment.py), [`exp4b_4c_batching_and_prior_decomposition.py`](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/exp4b_4c_batching_and_prior_decomposition.py)
- **Standalone Zero-LAVIS FP16/BF16 Tensor-Core Workers**:
  - [`standalone_qformer.py`](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/standalone_qformer.py), [`build_standalone_and_bundles.py`](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/build_standalone_and_bundles.py), [`remote_worker_1a.py`](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/remote_worker_1a.py), [`remote_worker_1b.py`](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/remote_worker_1b.py), [`remote_worker_2b.py`](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/remote_worker_2b.py), [`run_local_v100_fp16_1a_and_2b.py`](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/run_local_v100_fp16_1a_and_2b.py), [`run_local_v100_fp16_1b.py`](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/run_local_v100_fp16_1b.py), [`orchestrate_colab_tta_tails.py`](file:///home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/orchestrate_colab_tta_tails.py)

---
## Addendum (2026-11-04): Dynamic MetaNet, Debate, Formalized Report

| File | What it is |
| :--- | :--- |
| `eval_dynamic_live_metanet_per_step_tta.py` | Dynamic per-step CleanMetaNet study (now resumable: completed splits are kept) |
| `exp_dynamic_metanet_per_step_summary.csv` / `_trajectory.csv` | Results: 7 splits x (6 Full4 + 4 Prior-only variants) = 70 summary rows, single seed |
| `DEBATE_R1_AGENT{1,2,3}_PROPOSALS.md` | Round 1 proposals |
| `DEBATE_R2_AGENT{1,2,3}_CRITIQUES.md` | Round 2 cross-critiques |
| `DEBATE_R3_AGENT{1,2,3}_REFINED_AND_CRITIQUES.md` | Round 3 concessions, v2.0 formulations, final critiques |
| `build_formalized_tex.py` | Generates the `.tex`; all tables are read from the CSVs |
| `formalized_ypseudo_tta_theory_ablations_and_debate.tex` / `.pdf` | Formalized report (18 pages). Debate proposals and SpecOMD-v2 are **unexecuted**; tables are executed results |
| `send_formalized_report_email.py` | Emails the report (sent) |

HPDv3 lives in `../dataset/HPDv3/` (metadata, split CSVs, `hpdv3_loader.py`, `SETUP_README.md`); image extraction script: `../scratch/stream_extract_hpdv3_images.py`.
