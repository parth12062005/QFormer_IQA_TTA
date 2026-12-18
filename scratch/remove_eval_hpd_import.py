SCRIPT_PATH = "/home/ovais/QFormer_IQA_TTA/scratch/benchmark_external_tta_baselines.py"

with open(SCRIPT_PATH, "r") as f:
    code = f.read()

# Replace the import from eval_hpd_benchmark
old_import = "from eval_hpd_benchmark import HPD_CSV, evaluate_pairs"

inline_eval = '''HPD_CSV = "/home/ovais/QFormer_IQA_TTA/evaluation/cross_database/important split files/Hpd_new/Hpd_test_full_gen_responses_PT1_full.csv"

def evaluate_pairs(df_pairs: pd.DataFrame, score_map: Dict[Tuple[str, str], float]) -> Dict[str, float]:
    """
    Computes HPD pairwise preference accuracy:
      - Label is rank (lower is better: Label1 < Label2 => Image1 is preferred).
      - Model predicts Image1 is better when score1 > score2.
    """
    s1 = np.array([score_map.get((str(r["Image1"]), str(r["Prompt"])), 0.0) for _, r in df_pairs.iterrows()], dtype=np.float64)
    s2 = np.array([score_map.get((str(r["Image2"]), str(r["Prompt"])), 0.0) for _, r in df_pairs.iterrows()], dtype=np.float64)
    l1 = df_pairs["Label1"].values.astype(np.float64)
    l2 = df_pairs["Label2"].values.astype(np.float64)

    gt_1_better = (l1 < l2)
    pred_1_better = (s1 > s2)
    correct = (pred_1_better == gt_1_better)
    overall_acc = float(correct.mean() * 100.0)

    gap = np.abs(l2 - l1)
    hard_mask = gap <= 2
    med_mask = (gap >= 3) & (gap <= 5)
    easy_mask = gap >= 6

    hard_acc = float(correct[hard_mask].mean() * 100.0) if hard_mask.any() else 0.0
    med_acc = float(correct[med_mask].mean() * 100.0) if med_mask.any() else 0.0
    easy_acc = float(correct[easy_mask].mean() * 100.0) if easy_mask.any() else 0.0

    return {
        "pair_acc": overall_acc,
        "hard_acc": hard_acc,
        "med_acc": med_acc,
        "easy_acc": easy_acc,
    }'''

if old_import in code:
    code = code.replace(old_import, inline_eval)
    print("Replaced eval_hpd_benchmark import with inline evaluate_pairs.")
else:
    print("Warning: old_import not found.")

with open(SCRIPT_PATH, "w") as f:
    f.write(code)
print("Saved benchmark script without external import.")
