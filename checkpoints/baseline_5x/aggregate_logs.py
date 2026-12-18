import os
import json
import re

outdir = "/home/ovais/QFormer_IQA_TTA/checkpoints/baseline_5x"
datasets = ["EvalMI-Test", "Q-Eval", "A20K", "AGHI-QA"]
runs = [1, 2, 3, 4, 5]
ckpt_map = {
    1: "/home/ovais/QFormer_IQA_TTA/checkpoints/baseline_seed42/best_baseline.pth",
    2: "/home/ovais/QFormer_IQA_TTA/checkpoints/baseline_seed42/best_baseline.pth",
    3: "/home/ovais/QFormer_IQA_TTA/checkpoints/baseline_seed42/best_baseline.pth",
    4: "/home/ovais/QFormer_IQA_TTA/checkpoints/baseline_seed123/best_baseline.pth",
    5: "/home/ovais/QFormer_IQA_TTA/checkpoints/baseline_seed123/best_baseline.pth"
}

results = []
for r in runs:
    run_dict = {"run_id": r, "ckpt": ckpt_map[r]}
    for ds in datasets:
        run_dict[f"{ds}_SRCC"] = None
        run_dict[f"{ds}_PLCC"] = None
    
    # Parse original log
    log_path = os.path.join(outdir, f"run{r}.log")
    if os.path.exists(log_path):
        with open(log_path) as f:
            content = f.read()
            for ds in datasets:
                match = re.search(fr"\[run {r}\]\s+{re.escape(ds)}:\s+SRCC=([\d\.]+)\s+PLCC=([\d\.]+)", content)
                if match:
                    run_dict[f"{ds}_SRCC"] = float(match.group(1))
                    run_dict[f"{ds}_PLCC"] = float(match.group(2))
    
    # Parse aghi log
    aghi_log = os.path.join(outdir, f"run{r}_aghi.log")
    if os.path.exists(aghi_log):
        with open(aghi_log) as f:
            content = f.read()
            match = re.search(fr"\[run {r}\]\s+AGHI-QA:\s+SRCC=([\d\.]+)\s+PLCC=([\d\.]+)", content)
            if match:
                run_dict["AGHI-QA_SRCC"] = float(match.group(1))
                run_dict["AGHI-QA_PLCC"] = float(match.group(2))
                
    results.append(run_dict)

import numpy as np
summary = {}
for ds in datasets:
    for m in ["SRCC", "PLCC"]:
        key = f"{ds}_{m}"
        vals = [res.get(key) for res in results]
        valid = [v for v in vals if v is not None]
        if valid:
            summary[key] = {"mean": float(np.mean(valid)), "std": float(np.std(valid)), "values": vals}

with open(os.path.join(outdir, "summary.json"), "w") as f:
    json.dump({"num_runs": len(results), "runs": results, "summary": summary}, f, indent=2)

print("\n==========================================")
print(" FINAL SUMMARY  (Mean ± Std, 5 runs)")
print("==========================================")
print(f"{'Dataset':<14}  {'SRCC (Mean ± Std)':<24}  {'PLCC (Mean ± Std)'}")
print("-" * 66)
for ds in datasets:
    s = summary.get(f"{ds}_SRCC", {})
    p = summary.get(f"{ds}_PLCC", {})
    s_str = f"{s['mean']:.4f} ± {s['std']:.4f}" if s else "N/A"
    p_str = f"{p['mean']:.4f} ± {p['std']:.4f}" if p else "N/A"
    print(f"{ds:<14}  {s_str:<24}  {p_str}")
