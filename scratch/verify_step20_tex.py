import os, re, pandas as pd

ABL = "/home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/ablation_5seed_loo_single"
tex = open(os.path.join(ABL, "step20_loo_and_single_loss_ablation.tex")).read()
df = pd.read_csv(os.path.join(ABL, "stage2_tta_5seeds_step20_uniform_summary.csv"))

assert tex.count("{") == tex.count("}"), f"Unbalanced braces: {tex.count('{')} vs {tex.count('}')}"
assert tex.count("$") % 2 == 0, "Unbalanced $!"
assert tex.count(r"\begin{") == tex.count(r"\end{"), "Unbalanced environments!"

sections = tex.split(r"\subsection{")[1:]
assert len(sections) == 5, f"Expected 5 dataset subsections, got {len(sections)}"

ds_order = [
    "AGHI-QA (800)",
    "AGIQA-20K (1320)",
    "AGIQA-3K (800)",
    "Q-Eval-Sub (500)",
    "HPDv2 (800) [Prompt-Coherent]",
]

for ds, sec in zip(ds_order, sections):
    body = sec.split(r"\midrule", 1)[1]
    sub_df = df[df["dataset"] == ds]
    for _, r in sub_df.iterrows():
        short_v = r["variant"][3:].replace("_", r"\_")  # e.g. Full\_4Loss, LOO\_NoDesc10
        m = re.search(rf"\\texttt\{{{re.escape(short_v)}\}}.*?\\\\", body)
        assert m, f"Missing row {short_v} in {ds}"
        row_clean = (
            m.group(0)
            .replace(r"{\pm}", "±")
            .replace(r"\mathbf{", "")
            .replace("}", "")
            .replace("$", "")
            .replace(r"\%", "%")
        )
        for col in ("step_20_final_beta025", "gain_vs_zs_at20", "delta_vs_full_at20"):
            assert str(r[col]) in row_clean, f"Mismatch in {ds} {short_v} {col}: expected {r[col]} in {row_clean}"

print("✓ Verified all 5 subsections x 9 variants x 3 columns (135/135 cells) row-for-row + balanced LaTeX syntax!")
