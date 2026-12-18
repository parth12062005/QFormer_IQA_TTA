#!/bin/bash
# Run all 5 baseline evals in PARALLEL, then aggregate
# 3x seed42 + 2x seed123 checkpoints

PYTHON=/home/ovais/miniconda/envs/qwen_vl/bin/python
SCRIPT=/home/ovais/QFormer_IQA_TTA/training/pretrain/4desc_variants/eval_baseline_once.py
CKPT_42=/home/ovais/QFormer_IQA_TTA/checkpoints/baseline_seed42/best_baseline.pth
CKPT_123=/home/ovais/QFormer_IQA_TTA/checkpoints/baseline_seed123/best_baseline.pth
OUTDIR=/home/ovais/QFormer_IQA_TTA/checkpoints/baseline_5x
RESULTS=$OUTDIR/results.jsonl

mkdir -p "$OUTDIR"
> "$RESULTS"

echo "=========================================="
echo " Baseline 5x Eval — All Parallel"
echo "=========================================="

# Launch all 5 in background
$PYTHON $SCRIPT --ckpt $CKPT_42  --run_id 1 > $OUTDIR/run1.log 2>&1 &
PID1=$!
$PYTHON $SCRIPT --ckpt $CKPT_42  --run_id 2 > $OUTDIR/run2.log 2>&1 &
PID2=$!
$PYTHON $SCRIPT --ckpt $CKPT_42  --run_id 3 > $OUTDIR/run3.log 2>&1 &
PID3=$!
$PYTHON $SCRIPT --ckpt $CKPT_123 --run_id 4 > $OUTDIR/run4.log 2>&1 &
PID4=$!
$PYTHON $SCRIPT --ckpt $CKPT_123 --run_id 5 > $OUTDIR/run5.log 2>&1 &
PID5=$!

echo "Launched PIDs: $PID1 $PID2 $PID3 $PID4 $PID5"
echo "Waiting for all 5 runs to complete..."

wait $PID1; echo "Run 1 done (exit $?)"
wait $PID2; echo "Run 2 done (exit $?)"
wait $PID3; echo "Run 3 done (exit $?)"
wait $PID4; echo "Run 4 done (exit $?)"
wait $PID5; echo "Run 5 done (exit $?)"

echo ""
echo "Collecting results..."
for i in 1 2 3 4 5; do
    grep "RESULT_JSON:" $OUTDIR/run${i}.log | sed 's/RESULT_JSON://' >> "$RESULTS"
done

echo "Results written to $RESULTS"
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

# Per-run breakdown
header = f"{'Dataset':<14} {'Metric':<6}" + "".join(f"  {'Run'+str(i):>7}" for i in range(1,6)) + f"  {'Mean':>8}  {'Std':>8}"
print(header)
print("-" * 95)

summary = {}
for ds in datasets:
    for m in metrics:
        key = f"{ds}_{m}"
        vals = []
        for r in sorted(results, key=lambda x: x["run_id"]):
            v = r.get(key)
            vals.append(v)
        valid = [v for v in vals if v is not None]
        if not valid:
            continue
        mean = np.mean(valid)
        std  = np.std(valid)
        summary[key] = {"mean": float(mean), "std": float(std), "values": vals}
        row = f"{ds:<14} {m:<6}"
        for v in vals:
            row += f"  {v:>7.4f}" if v is not None else f"  {'N/A':>7}"
        row += f"  {mean:>8.4f}  {std:>8.4f}"
        print(row)

print("\n==========================================")
print(" FINAL SUMMARY (Mean ± Std, 5 runs)")
print("==========================================")
print(f"{'Dataset':<14}  {'SRCC (Mean ± Std)':<24}  {'PLCC (Mean ± Std)':<24}")
print("-" * 66)
for ds in datasets:
    s = summary.get(f"{ds}_SRCC", {})
    p = summary.get(f"{ds}_PLCC", {})
    s_str = f"{s['mean']:.4f} ± {s['std']:.4f}" if s else "N/A"
    p_str = f"{p['mean']:.4f} ± {p['std']:.4f}" if p else "N/A"
    print(f"{ds:<14}  {s_str:<24}  {p_str:<24}")

# Save
out = {"num_runs": len(results), "runs": results, "summary": summary}
with open("/home/ovais/QFormer_IQA_TTA/checkpoints/baseline_5x/summary.json", "w") as f:
    json.dump(out, f, indent=2, default=float)
print("\nSaved: baseline_5x/summary.json")
EOF
