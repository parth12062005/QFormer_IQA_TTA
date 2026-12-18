#!/home/ovais/miniconda/envs/qwen_vl/bin/python
"""
Master Runner for All 4 Empirical Diagnostic Theory Probes
Worker 1 (Empirical Diagnostic Worker) of 12-Agent Theory Council

Executes sequentially:
  - Probe 1: Query Jacobian Singular-Value Spectrum (J_Q) and Effective Rank
  - Probe 2: Cross-Attention Shift & Spatial Attention Entropy (H_attn)
  - Probe 3: Directional vs. Radial Gradient and Weight Update Decomposition
  - Probe 4: Counterfactual Visual-Token Permutation Test (V_perm)

Generates:
  - scratch/theory_probes/results/master_probes_executive_summary.json
  - scratch/theory_probes/results/master_probes_executive_summary.csv
"""

import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["MPLCONFIGDIR"] = "/tmp/mpl_cache"

import sys
import time
import subprocess
import json
import pandas as pd

PYTHON_EXEC = "/home/ovais/miniconda/envs/qwen_vl/bin/python"
PROBES_DIR = "/home/ovais/QFormer_IQA_TTA/scratch/theory_probes"
RESULTS_DIR = os.path.join(PROBES_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

PROBE_SCRIPTS = [
    ("Probe 1 (Jacobian Spectrum)", os.path.join(PROBES_DIR, "probe1_jacobian_spectrum.py"), ["--num_samples", "64", "--seed", "42"]),
    ("Probe 2 (Cross-Attention Entropy)", os.path.join(PROBES_DIR, "probe2_cross_attention_entropy.py"), ["--num_samples", "64", "--seed", "42"]),
    ("Probe 3 (Gradient Decomposition)", os.path.join(PROBES_DIR, "probe3_gradient_decomposition.py"), ["--num_samples", "64", "--seed", "42"]),
    ("Probe 4 (Counterfactual Permutation)", os.path.join(PROBES_DIR, "probe4_counterfactual_permutation.py"), ["--num_samples", "100", "--seed", "42"]),
]


def run_probe(name, script_path, extra_args):
    print(f"\n{'='*80}", flush=True)
    print(f">>> LAUNCHING {name}: {script_path}", flush=True)
    print(f"{'='*80}", flush=True)
    cmd = [PYTHON_EXEC, script_path] + extra_args
    t0 = time.time()
    res = subprocess.run(cmd, stdout=sys.stdout, stderr=sys.stderr)
    elapsed = time.time() - t0
    if res.returncode != 0:
        print(f"❌ {name} FAILED with return code {res.returncode} ({elapsed:.1f}s)", flush=True)
        sys.exit(res.returncode)
    else:
        print(f"✅ {name} SUCCEEDED in {elapsed:.1f}s", flush=True)
    return elapsed


def main():
    t_start_all = time.time()
    print("=" * 80, flush=True)
    print("EMPIRICAL DIAGNOSTIC THEORY PROBE SUITE — 12-AGENT THEORY COUNCIL (WORKER_1)", flush=True)
    print(f"Working Directory: {PROBES_DIR}", flush=True)
    print(f"Results Directory: {RESULTS_DIR}", flush=True)
    print("=" * 80, flush=True)

    skip_existing = "--skip_existing" in sys.argv
    probe_outputs = {
        "Probe 1 (Jacobian Spectrum)": os.path.join(RESULTS_DIR, "probe1_jacobian_spectrum_summary.csv"),
        "Probe 2 (Cross-Attention Entropy)": os.path.join(RESULTS_DIR, "probe2_cross_attention_entropy_summary.csv"),
        "Probe 3 (Gradient Decomposition)": os.path.join(RESULTS_DIR, "probe3_gradient_decomposition_summary.csv"),
        "Probe 4 (Counterfactual Permutation)": os.path.join(RESULTS_DIR, "probe4_counterfactual_summary.csv"),
    }

    timing_dict = {}
    for name, path, args in PROBE_SCRIPTS:
        target_out = probe_outputs.get(name)
        if skip_existing and target_out and os.path.exists(target_out) and os.path.getsize(target_out) > 0:
            print(f"\n⏭️  Skipping {name}: Output already exists at {target_out}", flush=True)
            timing_dict[name] = "previously_completed"
            continue
        el = run_probe(name, path, args)
        timing_dict[name] = round(el, 2)

    total_elapsed = time.time() - t_start_all
    print(f"\n{'='*80}", flush=True)
    print(f"ALL 4 PROBES COMPLETED SUCCESSFULLY IN {total_elapsed:.1f}s!", flush=True)
    print(f"Timing Breakdown: {timing_dict}", flush=True)
    print(f"{'='*80}", flush=True)

    # Compile executive summary
    p1_csv = os.path.join(RESULTS_DIR, "probe1_jacobian_spectrum_summary.csv")
    p2_csv = os.path.join(RESULTS_DIR, "probe2_cross_attention_entropy_summary.csv")
    p3_csv = os.path.join(RESULTS_DIR, "probe3_gradient_decomposition_summary.csv")
    p4_csv = os.path.join(RESULTS_DIR, "probe4_counterfactual_summary.csv")

    summary_bundle = {
        "timing_sec": timing_dict,
        "total_elapsed_sec": round(total_elapsed, 2),
        "results_files": {
            "probe1_jacobian_summary": p1_csv,
            "probe2_cross_attention_summary": p2_csv,
            "probe3_gradient_decomposition_summary": p3_csv,
            "probe4_counterfactual_summary": p4_csv,
        }
    }

    out_exec_json = os.path.join(RESULTS_DIR, "master_probes_executive_summary.json")
    with open(out_exec_json, "w") as f:
        json.dump(summary_bundle, f, indent=2)
    print(f"✓ Saved executive summary JSON to: {out_exec_json}", flush=True)


if __name__ == "__main__":
    main()
