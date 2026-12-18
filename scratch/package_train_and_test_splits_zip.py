#!/usr/bin/env python3
"""
Packages all Training (`EvalMI-50K`) and Cross-Domain Testing (`AGHI-QA`, `AGIQA-20K`, `AGIQA-3K`, `Q-Eval`, `HPDv2`)
Main CSVs + Non-CoT 4-Aspect Description CSVs + Merged Single-File CSVs into:
  `/home/ovais/QFormer_IQA_TTA/QFormer_Train_and_CrossDomain_Test_Splits_NonCoT.zip`
"""

import os
import csv
import io
import zipfile

csv.field_size_limit(10**7)

ASPECT_COLS = ["Technical Quality", "Aesthetics", "Naturalness", "Generated Defects"]


def read_csv_rows(path):
    with open(path, "r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = [c.strip() for c in reader.fieldnames]
        rows = []
        for raw_row in reader:
            row = {k.strip(): (v if v is not None else "") for k, v in raw_row.items() if k is not None}
            rows.append(row)
    return fieldnames, rows


def rows_to_csv_bytes(fieldnames, rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    for r in rows:
        writer.writerow(r)
    return buf.getvalue().encode("utf-8")


def strip_cot_and_merge_main(desc_csv_path, main_csv_path=None):
    """
    Reads a 4-aspect description CSV, drops any `thinking` or `raw` columns so only clean
    Non-CoT 4-aspect descriptions remain, and optionally merges `prompt, gen_answer, gt_score`
    from `main_csv_path` by `image_name`.
    """
    _, desc_rows = read_csv_rows(desc_csv_path)
    main_map = {}
    if main_csv_path and os.path.exists(main_csv_path):
        _, main_rows = read_csv_rows(main_csv_path)
        for mr in main_rows:
            nm = mr.get("image_name", "").strip()
            if nm:
                main_map[nm] = mr

    out_cols = [
        "image_name",
        "prompt",
        "gen_answer",
        "gt_score",
        "Technical Quality",
        "Aesthetics",
        "Naturalness",
        "Generated Defects",
    ]
    out_rows = []
    for dr in desc_rows:
        nm = dr.get("image_name", "").strip()
        mr = main_map.get(nm, {})
        prompt = dr.get("prompt", "").strip() or mr.get("prompt", "").strip()
        gen_ans = dr.get("gen_answer", "").strip() or mr.get("gen_answer", "").strip() or mr.get("pt1_gen_answer", "").strip()
        gt_sc = dr.get("gt_score", "").strip() or mr.get("gt_score", "").strip()
        out_rows.append({
            "image_name": nm,
            "prompt": prompt,
            "gen_answer": gen_ans,
            "gt_score": gt_sc,
            "Technical Quality": dr.get("Technical Quality", "").strip(),
            "Aesthetics": dr.get("Aesthetics", "").strip(),
            "Naturalness": dr.get("Naturalness", "").strip(),
            "Generated Defects": dr.get("Generated Defects", "").strip(),
        })
    return out_cols, out_rows


def main():
    zip_path = "/home/ovais/QFormer_IQA_TTA/QFormer_Train_and_CrossDomain_Test_Splits_NonCoT.zip"
    summary_lines = []

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        # ==============================================================================
        # 1. TRAINING SPLITS (`training_splits/`)
        # ==============================================================================
        train_raw_files = [
            ("training_splits/main_csvs/evalmi_train_full_gen_responses_PT1.csv",
             "/home/ovais/QFormer_IQA_TTA/Evalmi_new/evalmi_train_full_gen_responses_PT1.csv"),
            ("training_splits/main_csvs/evalmi_val_full_gen_responses_PT1.csv",
             "/home/ovais/QFormer_IQA_TTA/Evalmi_new/evalmi_val_full_gen_responses_PT1.csv"),
            ("training_splits/main_csvs/evalmi_test_full_gen_responses_PT1.csv",
             "/home/ovais/QFormer_IQA_TTA/Evalmi_new/evalmi_test_full_gen_responses_PT1.csv"),
            ("training_splits/main_csvs/evalmi_3000_prototypes_clean.csv",
             "/home/ovais/QFormer_IQA_TTA/Evalmi_new/evalmi_3000_prototypes_clean.csv"),
            ("training_splits/non_cot_4desc_csvs/evalmi_train_32k_prompted_Qwen3-VL-8B_nocot_4desc.csv",
             "/home/ovais/QFormer_IQA_TTA/checkpoints/evalmi_train_32k_zero_cot/evalmi_train_32k_prompted_Qwen3-VL-8B.csv"),
        ]

        for arcname, src in train_raw_files:
            cols, rows = read_csv_rows(src)
            zf.write(src, arcname=arcname)
            summary_lines.append((arcname, len(rows), cols))

        # Clean Non-CoT merged 32K Train CSV (`main + Qwen3-VL-8B Non-CoT 4-desc`)
        cols_32k, rows_32k = strip_cot_and_merge_main(
            "/home/ovais/QFormer_IQA_TTA/checkpoints/evalmi_train_32k_zero_cot/evalmi_train_32k_prompted_Qwen3-VL-8B.csv",
            "/home/ovais/QFormer_IQA_TTA/Evalmi_new/evalmi_train_full_gen_responses_PT1.csv",
        )
        arc_32k_m = "training_splits/merged_main_plus_nocot_4desc/evalmi_train_32269_merged_main_plus_Qwen3VL_nocot_4desc.csv"
        zf.writestr(arc_32k_m, rows_to_csv_bytes(cols_32k, rows_32k))
        summary_lines.append((arc_32k_m, len(rows_32k), cols_32k))

        # Clean Non-CoT merged 10K LLaMA-3.2-11B Train CSV (`thinking` & `raw` stripped + merged with main train)
        cols_10k, rows_10k = strip_cot_and_merge_main(
            "/home/ovais/QFormer_IQA_TTA/checkpoints/evalmi_4desc/evalmi_train_4desc_Llama-3.2-11B-Vision-Instruct.csv",
            "/home/ovais/QFormer_IQA_TTA/Evalmi_new/evalmi_train_full_gen_responses_PT1.csv",
        )
        arc_10k_m = "training_splits/merged_main_plus_nocot_4desc/evalmi_train_10134_merged_main_plus_Llama11B_nocot_4desc.csv"
        zf.writestr(arc_10k_m, rows_to_csv_bytes(cols_10k, rows_10k))
        summary_lines.append((arc_10k_m, len(rows_10k), cols_10k))

        # ==============================================================================
        # 2. CROSS-DOMAIN TESTING SPLITS (`testing_splits/`)
        # ==============================================================================
        test_raw_files = [
            # Main PT1 CSVs
            ("testing_splits/main_csvs/AGHI-QA_test_800_main_PT1.csv",
             "/home/ovais/QFormer_IQA_TTA/evaluation/cross_database/important split files/AGHI-QA/aghiqa_test_full_gen_responses_PT1.csv"),
            ("testing_splits/main_csvs/AGIQA-20K_test_full_main_PT1.csv",
             "/home/ovais/QFormer_IQA_TTA/evaluation/cross_database/important split files/A20K_new/A20k_test_full_PT1_normalized.csv"),
            ("testing_splits/main_csvs/AGIQA-3K_800_main_PT1.csv",
             "/home/ovais/QFormer_IQA_TTA/dataset/a3k_800/a3k_800_PT1_normalized.csv"),
            ("testing_splits/main_csvs/AGIQA-3K_test_597_main_PT1.csv",
             "/home/ovais/QFormer_IQA_TTA/evaluation/cross_database/important split files/A3K_new/a3k_test_full_gen_responses_PT1_normalized.csv"),
            ("testing_splits/main_csvs/Q-Eval_test_full_main_PT1.csv",
             "/home/ovais/QFormer_IQA_TTA/evaluation/cross_database/important split files/QEval_new/qeval_test_full_gen_responses_PT1_normalized.csv"),
            ("testing_splits/main_csvs/HPDv2_test_7725pairs_main_PT1.csv",
             "/home/ovais/QFormer_IQA_TTA/evaluation/cross_database/important split files/Hpd_new/Hpd_test_full_gen_responses_PT1_full.csv"),
            # Pure Non-CoT 800-sample Qwen3-VL-8B CSVs
            ("testing_splits/non_cot_4desc_csvs/AGHI-QA_800_Qwen3VL_nocot_4desc.csv",
             "/home/ovais/QFormer_IQA_TTA/checkpoints/cross_dataset_4desc_nocot/AGHI-QA_800_nocot_4desc.csv"),
            ("testing_splits/non_cot_4desc_csvs/AGIQA-20K_800_Qwen3VL_nocot_4desc.csv",
             "/home/ovais/QFormer_IQA_TTA/checkpoints/cross_dataset_4desc_nocot/A20K_800_nocot_4desc.csv"),
            ("testing_splits/non_cot_4desc_csvs/Q-Eval_800_Qwen3VL_nocot_4desc.csv",
             "/home/ovais/QFormer_IQA_TTA/checkpoints/cross_dataset_4desc_nocot/Q-Eval_800_nocot_4desc.csv"),
        ]

        for arcname, src in test_raw_files:
            cols, rows = read_csv_rows(src)
            zf.write(src, arcname=arcname)
            summary_lines.append((arcname, len(rows), cols))

        # Clean Non-CoT Merged Cross-Domain Testing CSVs (Slide-16 full splits with `thinking` & `raw` stripped + merged with main PT1)
        cross_merge_specs = [
            (
                "testing_splits/merged_main_plus_nocot_4desc/AGHI-QA_800_merged_main_plus_nocot_4desc.csv",
                "/home/ovais/QFormer_IQA_TTA/checkpoints/cross_dataset_4desc/AGHI-QA_4desc.csv",
                "/home/ovais/QFormer_IQA_TTA/evaluation/cross_database/important split files/AGHI-QA/aghiqa_test_full_gen_responses_PT1.csv",
            ),
            (
                "testing_splits/merged_main_plus_nocot_4desc/AGIQA-20K_1320_merged_main_plus_nocot_4desc.csv",
                "/home/ovais/QFormer_IQA_TTA/checkpoints/cross_dataset_4desc/A20K_4desc.csv",
                "/home/ovais/QFormer_IQA_TTA/evaluation/cross_database/important split files/A20K_new/A20k_test_full_PT1_normalized.csv",
            ),
            (
                "testing_splits/merged_main_plus_nocot_4desc/AGIQA-3K_800_merged_main_plus_nocot_4desc.csv",
                "/home/ovais/QFormer_IQA_TTA/checkpoints/cross_dataset_4desc/A3K_800_4desc.csv",
                "/home/ovais/QFormer_IQA_TTA/dataset/a3k_800/a3k_800_PT1_normalized.csv",
            ),
            (
                "testing_splits/merged_main_plus_nocot_4desc/Q-Eval_8566_merged_main_plus_nocot_4desc.csv",
                "/home/ovais/QFormer_IQA_TTA/checkpoints/cross_dataset_4desc/Q-Eval_4desc.csv",
                "/home/ovais/QFormer_IQA_TTA/evaluation/cross_database/important split files/QEval_new/qeval_test_full_gen_responses_PT1_normalized.csv",
            ),
            (
                "testing_splits/merged_main_plus_nocot_4desc/HPDv2_3539_merged_nocot_4desc.csv",
                "/home/ovais/QFormer_IQA_TTA/checkpoints/cross_dataset_4desc/HPDv2_4desc.csv",
                None,
            ),
        ]

        for arcname, desc_p, main_p in cross_merge_specs:
            cols_m, rows_m = strip_cot_and_merge_main(desc_p, main_p)
            zf.writestr(arcname, rows_to_csv_bytes(cols_m, rows_m))
            summary_lines.append((arcname, len(rows_m), cols_m))

        # Write a clean README.txt inside the zip
        readme_txt = [
            "QFormer IQA & TTA — Training (In-Domain) and Testing (Cross-Domain) Splits Package (Non-CoT)",
            "============================================================================================",
            "",
            "Directory Structure:",
            "  1. training_splits/",
            "     - main_csvs/                  : Base EvalMI-50K Train (32,269), Val (8,051), Test (10,080), and 3,000 Prototype Gallery CSVs",
            "     - non_cot_4desc_csvs/         : Pure Non-CoT Qwen3-VL-8B 4-aspect descriptions for all 32,269 EvalMI training images",
            "     - merged_main_plus_nocot_4desc/: Single-file merged CSVs containing [image_name, prompt, gen_answer, gt_score, Technical Quality, Aesthetics, Naturalness, Generated Defects] with zero CoT/thinking tokens",
            "",
            "  2. testing_splits/",
            "     - main_csvs/                  : Base Cross-Domain Test CSVs (AGHI-QA, AGIQA-20K, AGIQA-3K, Q-Eval, HPDv2)",
            "     - non_cot_4desc_csvs/         : Pure Non-CoT Qwen3-VL-8B 800-sample 4-aspect description CSVs (AGHI-QA, AGIQA-20K, Q-Eval)",
            "     - merged_main_plus_nocot_4desc/: Full Cross-Domain Test Splits (AGHI-QA 800, AGIQA-20K 1320, AGIQA-3K 800, Q-Eval 8566, HPDv2 3539) with thinking/raw columns stripped and merged with [prompt, gen_answer, gt_score]",
            "",
            "Files Included:",
        ]
        for arcname, nrows, cols in summary_lines:
            readme_txt.append(f"  - {arcname:<95} | rows={nrows:<6} | cols={cols}")
        zf.writestr("README.txt", "\n".join(readme_txt).encode("utf-8"))

    size_mb = os.path.getsize(zip_path) / (1024 * 1024)
    print(f"Created {zip_path} ({size_mb:.2f} MB) with {len(summary_lines)} CSV splits!")
    for arcname, nrows, cols in summary_lines:
        print(f"  {arcname:<95} | rows={nrows:<6} | cols={cols}")


if __name__ == "__main__":
    main()
