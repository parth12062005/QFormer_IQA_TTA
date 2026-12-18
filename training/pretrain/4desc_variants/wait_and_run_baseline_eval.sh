#!/bin/bash
# Wait for raw1024 layer10 training to finish, then run 5x baseline eval

PYTHON=/home/ovais/miniconda/envs/qwen_vl/bin/python
SCRIPT=/home/ovais/QFormer_IQA_TTA/training/pretrain/4desc_variants/eval_baseline_once.py
CKPT_42=/home/ovais/QFormer_IQA_TTA/checkpoints/baseline_seed42/best_baseline.pth
CKPT_123=/home/ovais/QFormer_IQA_TTA/checkpoints/baseline_seed123/best_baseline.pth
OUTDIR=/home/ovais/QFormer_IQA_TTA/checkpoints/baseline_5x
RESULTS=$OUTDIR/results.jsonl

echo "$(date) — Waiting for raw1024_layer10 training to finish..."

while pgrep -f "qformer_4desc_raw1024.py" > /dev/null; do
    FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
    echo "$(date '+%H:%M:%S') — training still running | ${FREE} MiB free"
    sleep 60
done

echo "$(date) — Training done! Launching 5x baseline eval..."

mkdir -p "$OUTDIR"
> "$RESULTS"

$PYTHON $SCRIPT --ckpt $CKPT_42  --run_id 1 > $OUTDIR/run1.log 2>&1 &
$PYTHON $SCRIPT --ckpt $CKPT_42  --run_id 2 > $OUTDIR/run2.log 2>&1 &
$PYTHON $SCRIPT --ckpt $CKPT_42  --run_id 3 > $OUTDIR/run3.log 2>&1 &
$PYTHON $SCRIPT --ckpt $CKPT_123 --run_id 4 > $OUTDIR/run4.log 2>&1 &
$PYTHON $SCRIPT --ckpt $CKPT_123 --run_id 5 > $OUTDIR/run5.log 2>&1 &

echo "Launched 5 parallel eval runs. Waiting for completion..."
wait

echo "$(date) — All runs done. Collecting results..."
for i in 1 2 3 4 5; do
    grep "RESULT_JSON:" $OUTDIR/run${i}.log | sed 's/RESULT_JSON://' >> "$RESULTS"
done

echo "Aggregating..."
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
    print("No results found — check run logs."); exit(1)

print(f"Collected {len(results)} results\n")
datasets = ["EvalMI-Test", "Q-Eval", "A20K", "AGHI-QA"]
sorted_results = sorted(results, key=lambda x: x["run_id"])

header = f"{'Dataset':<14} {'Metric':<6}" + "".join(f"  {'Run'+str(i):>7}" for i in range(1,6)) + f"  {'Mean':>8}  {'Std':>8}"
print(header); print("-" * 95)

summary = {}
for ds in datasets:
    for m in ["SRCC", "PLCC"]:
        key = f"{ds}_{m}"
        vals = [r.get(key) for r in sorted_results]
        valid = [v for v in vals if v is not None]
        if not valid: continue
        mean, std = np.mean(valid), np.std(valid)
        summary[key] = {"mean": float(mean), "std": float(std), "values": vals}
        row = f"{ds:<14} {m:<6}" + "".join(f"  {v:>7.4f}" if v else "       N/A" for v in vals)
        row += f"  {mean:>8.4f}  {std:>8.4f}"
        print(row)

print("\n==========================================")
print(" FINAL SUMMARY  (Mean ± Std, 5 runs)")
print(" Runs 1-3: seed42 | Runs 4-5: seed123")
print("==========================================")
print(f"{'Dataset':<14}  {'SRCC (Mean ± Std)':<24}  {'PLCC (Mean ± Std)'}")
print("-" * 66)
for ds in datasets:
    s = summary.get(f"{ds}_SRCC", {})
    p = summary.get(f"{ds}_PLCC", {})
    s_str = f"{s['mean']:.4f} ± {s['std']:.4f}" if s else "N/A"
    p_str = f"{p['mean']:.4f} ± {p['std']:.4f}" if p else "N/A"
    print(f"{ds:<14}  {s_str:<24}  {p_str}")

with open("/home/ovais/QFormer_IQA_TTA/checkpoints/baseline_5x/summary.json", "w") as f:
    json.dump({"num_runs": len(results), "runs": results, "summary": summary}, f, indent=2, default=float)
print("\nSaved: baseline_5x/summary.json")
EOF
