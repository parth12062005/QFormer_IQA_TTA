#!/bin/bash
# Run 5 baseline evals 2-at-a-time to stay within GPU VRAM budget
# 3x seed42 + 2x seed123 — ~10GB per pair

PYTHON=/home/ovais/miniconda/envs/qwen_vl/bin/python
SCRIPT=/home/ovais/QFormer_IQA_TTA/training/pretrain/4desc_variants/eval_baseline_once.py
CKPT_42=/home/ovais/QFormer_IQA_TTA/checkpoints/baseline_seed42/best_baseline.pth
CKPT_123=/home/ovais/QFormer_IQA_TTA/checkpoints/baseline_seed123/best_baseline.pth
OUTDIR=/home/ovais/QFormer_IQA_TTA/checkpoints/baseline_5x
RESULTS=$OUTDIR/results.jsonl

mkdir -p "$OUTDIR"
> "$RESULTS"

echo "=========================================="
echo " Baseline 5x Eval — 2 at a time"
echo "=========================================="

run_pair() {
    local id1=$1; local ckpt1=$2
    local id2=$3; local ckpt2=$4
    echo ""
    echo "--- Launching Run $id1 (${ckpt1##*/checkpoints/}) & Run $id2 (${ckpt2##*/checkpoints/}) ---"
    $PYTHON $SCRIPT --ckpt "$ckpt1" --run_id $id1 > $OUTDIR/run${id1}.log 2>&1 &
    P1=$!
    $PYTHON $SCRIPT --ckpt "$ckpt2" --run_id $id2 > $OUTDIR/run${id2}.log 2>&1 &
    P2=$!
    wait $P1; echo "  Run $id1 done (exit $?)"
    wait $P2; echo "  Run $id2 done (exit $?)"
}

# Batch 1: runs 1 + 2 (both seed42)
run_pair 1 $CKPT_42 2 $CKPT_42

# Batch 2: runs 3 + 4 (seed42 + seed123)
run_pair 3 $CKPT_42 4 $CKPT_123

# Batch 3: run 5 alone (seed123)
echo ""
echo "--- Launching Run 5 (seed123) solo ---"
$PYTHON $SCRIPT --ckpt $CKPT_123 --run_id 5 > $OUTDIR/run5.log 2>&1
echo "  Run 5 done (exit $?)"

echo ""
echo "Collecting results..."
for i in 1 2 3 4 5; do
    grep "RESULT_JSON:" $OUTDIR/run${i}.log 2>/dev/null | sed 's/RESULT_JSON://' >> "$RESULTS"
done

LINE_COUNT=$(wc -l < "$RESULTS")
echo "Collected $LINE_COUNT result lines"
echo ""
echo "=========================================="
echo " Aggregating..."
echo "=========================================="

$PYTHON - <<'EOF'
import json, numpy as np

RESULTS = "/home/ovais/QFormer_IQA_TTA/checkpoints/baseline_5x/results.jsonl"
results = []
with open(RESULTS) as f:
    for line in f:
        line = line.strip()
        if line:
            results.append(json.loads(line))

if not results:
    print("No results found — check run logs.")
    exit(1)

print(f"Collected {len(results)} results\n")

datasets = ["EvalMI-Test", "Q-Eval", "A20K", "AGHI-QA"]
metrics  = ["SRCC", "PLCC"]

header = f"{'Dataset':<14} {'Metric':<6}" + "".join(f"  {'Run'+str(i):>8}" for i in range(1,6)) + f"  {'Mean':>8}  {'Std':>8}"
print(header)
print("-" * 100)

summary = {}
sorted_results = sorted(results, key=lambda x: x["run_id"])

for ds in datasets:
    for m in metrics:
        key = f"{ds}_{m}"
        vals = [r.get(key) for r in sorted_results]
        valid = [v for v in vals if v is not None]
        if not valid:
            continue
        mean = np.mean(valid)
        std  = np.std(valid)
        summary[key] = {"mean": float(mean), "std": float(std), "values": vals}
        row = f"{ds:<14} {m:<6}"
        for v in vals:
            row += f"  {v:>8.4f}" if v is not None else f"  {'N/A':>8}"
        row += f"  {mean:>8.4f}  {std:>8.4f}"
        print(row)

print("\n==========================================")
print(" FINAL SUMMARY (Mean ± Std, 5 runs)")
print(" Runs 1-3: seed42 ckpt | Runs 4-5: seed123 ckpt")
print("==========================================")
print(f"{'Dataset':<14}  {'SRCC (Mean ± Std)':<24}  {'PLCC (Mean ± Std)':<24}")
print("-" * 66)
for ds in datasets:
    s = summary.get(f"{ds}_SRCC", {})
    p = summary.get(f"{ds}_PLCC", {})
    s_str = f"{s['mean']:.4f} ± {s['std']:.4f}" if s else "N/A"
    p_str = f"{p['mean']:.4f} ± {p['std']:.4f}" if p else "N/A"
    print(f"{ds:<14}  {s_str:<24}  {p_str:<24}")

out = {"num_runs": len(results), "runs": results, "summary": summary}
with open("/home/ovais/QFormer_IQA_TTA/checkpoints/baseline_5x/summary.json", "w") as f:
    json.dump(out, f, indent=2, default=float)
print("\nSaved: baseline_5x/summary.json")
EOF
