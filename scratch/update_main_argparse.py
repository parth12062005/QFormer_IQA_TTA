import re

SCRIPT_PATH = "/home/ovais/QFormer_IQA_TTA/scratch/benchmark_external_tta_baselines.py"

with open(SCRIPT_PATH, "r") as f:
    code = f.read()

# Replace main() initialization with argparse
old_main_init = """def main():
    t0_all = time.time()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[Benchmark-TTA] Initializing on {device}...", flush=True)"""

new_main_init = """def main():
    import argparse
    parser = argparse.ArgumentParser(description="Comprehensive Benchmark: External TTA Baselines vs MARQ-TTA")
    parser.add_argument("--param_mode", type=str, default="both", choices=["both", "query", "layernorm", "all"],
                        help="Parameter adaptation mode: 'both' (Query+LN, 92K), 'query' (24K), 'layernorm' (67K), or 'all'")
    args = parser.parse_args()

    param_modes = ["both", "query", "layernorm"] if args.param_mode == "all" else [args.param_mode]

    t0_all = time.time()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[Benchmark-TTA] Initializing on {device} (param_mode={args.param_mode})...", flush=True)"""

if old_main_init in code:
    code = code.replace(old_main_init, new_main_init)
    print("Added argparse to main().")

# Update run calls to iterate over param_modes and pass param_mode=p_mode
# Scalar MOS loop
old_scalar_loop = """            for m_name in METHODS:
                t0_m = time.time()
                preds_by_step = run_method_on_cached_batches(
                    method_name=m_name,
                    model=model,
                    meta_net=meta_net,
                    cached_batches=batches,
                    ssa_stats=ssa_stats,
                    device=device,
                    lr=LR,
                    max_steps=max(EVAL_STEPS),
                )"""

new_scalar_loop = """            for p_mode in param_modes:
                for m_name in METHODS:
                    # Skip redundant runs for zero shot across param modes
                    if m_name == "00_Zero_Shot" and p_mode != param_modes[0]:
                        continue
                    t0_m = time.time()
                    preds_by_step = run_method_on_cached_batches(
                        method_name=m_name,
                        model=model,
                        meta_net=meta_net,
                        cached_batches=batches,
                        ssa_stats=ssa_stats,
                        device=device,
                        param_mode=p_mode,
                        lr=LR,
                        max_steps=max(EVAL_STEPS),
                    )"""

if old_scalar_loop in code:
    code = code.replace(old_scalar_loop, new_scalar_loop)
    print("Updated scalar MOS loop with param_modes.")

# Pairwise Preference loop
old_pair_loop = """            for m_name in METHODS:
                t0_m = time.time()
                preds_by_step = run_method_on_cached_batches(
                    method_name=m_name,
                    model=model,
                    meta_net=meta_net,
                    cached_batches=batches,
                    ssa_stats=ssa_stats,
                    device=device,
                    lr=LR,
                    max_steps=max(EVAL_STEPS),
                )"""

# Update traj_rows and summary_rows to include param_mode
code = code.replace(
    '"method": m_name,\n                        "step": s,',
    '"method": m_name,\n                        "param_mode": p_mode,\n                        "step": s,'
)
code = code.replace(
    '"method": m_name,\n                    "zero_shot_srcc": round(zs_srcc, 4),',
    '"method": m_name,\n                    "param_mode": p_mode,\n                    "zero_shot_srcc": round(zs_srcc, 4),'
)
code = code.replace(
    '"method": m_name,\n                    "zero_shot_srcc": round(zs_acc, 2),',
    '"method": m_name,\n                    "param_mode": p_mode,\n                    "zero_shot_srcc": round(zs_acc, 2),'
)

# In pairwise preference loop:
old_pair_run = """            for m_name in METHODS:
                t0_m = time.time()
                preds_by_step = run_method_on_cached_batches(
                    method_name=m_name,
                    model=model,
                    meta_net=meta_net,
                    cached_batches=batches,
                    ssa_stats=ssa_stats,
                    device=device,
                    lr=LR,
                    max_steps=max(EVAL_STEPS),
                )"""

new_pair_run = """            for p_mode in param_modes:
                for m_name in METHODS:
                    if m_name == "00_Zero_Shot" and p_mode != param_modes[0]:
                        continue
                    t0_m = time.time()
                    preds_by_step = run_method_on_cached_batches(
                        method_name=m_name,
                        model=model,
                        meta_net=meta_net,
                        cached_batches=batches,
                        ssa_stats=ssa_stats,
                        device=device,
                        param_mode=p_mode,
                        lr=LR,
                        max_steps=max(EVAL_STEPS),
                    )"""

if old_pair_run in code:
    code = code.replace(old_pair_run, new_pair_run)
    print("Updated pairwise preference loop with param_modes.")

with open(SCRIPT_PATH, "w") as f:
    f.write(code)
print("Saved update_main_argparse successfully!")
