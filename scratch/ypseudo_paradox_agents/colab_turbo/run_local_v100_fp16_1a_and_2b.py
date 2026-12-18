#!/home/ovais/miniconda/envs/qwen_vl/bin/python
"""
Runs all remaining tails back-to-back on the Local V100 using FP16 Tensor Core autocast (125 TFLOPS):
  1. `Worker 1A`: Remaining `HPDv2 (800)` rows + `100-Step BS=64 Floor` (31/37 rows already saved!)
  2. `Worker 1B`: Remaining `Exp 1B` Unfreeze Hierarchy rows (6/21 rows already saved!)
  3. `Worker 2B`: Remaining `Exp 2B` Counterfactual Priors on `A20K` + `Q-Eval 800` (24/55 rows already saved!)
Saves incrementally and syncs all finished CSVs into `/home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/`.
"""

import os
import sys
import shutil

TURBO_DIR = "/home/ovais/QFormer_IQA_TTA/scratch/ypseudo_paradox_agents/colab_turbo"
AG1_DIR = "/home/ovais/QFormer_IQA_TTA/scratch/ypseudo_paradox_agents/agent_1"
AG2_DIR = "/home/ovais/QFormer_IQA_TTA/scratch/ypseudo_paradox_agents/agent_2"
UNIFIED_DIR = "/home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files"
os.makedirs(UNIFIED_DIR, exist_ok=True)

sys.path.insert(0, TURBO_DIR)

import remote_worker_1a as w1a
import remote_worker_1b as w1b
import remote_worker_2b as w2b


def sync_files(src_dir, filenames):
    for fn in filenames:
        sp = os.path.join(src_dir, fn)
        if os.path.exists(sp):
            shutil.copy2(sp, os.path.join(UNIFIED_DIR, fn))


if __name__ == "__main__":
    # 1. Finish Worker 1A (HPDv2 + 100-Step Floor)
    w1a.BUNDLE_PT = os.path.join(TURBO_DIR, "bundle_ag1_fp16.pt")
    w1a.OUT_DIR = AG1_DIR
    w1a.EXP1A_TRAJ_CSV = os.path.join(AG1_DIR, "exp1a_prior_mse_bs_trajectory.csv")
    w1a.EXP1A_SUM_CSV = os.path.join(AG1_DIR, "exp1a_prior_mse_bs_summary.csv")
    w1a.EXP1A_100STEP_BS64_CSV = os.path.join(AG1_DIR, "exp1a_100step_bs64_floor.csv")
    w1a.main()
    sync_files(AG1_DIR, [
        "exp1a_prior_mse_bs_summary.csv",
        "exp1a_prior_mse_bs_trajectory.csv",
        "exp1a_100step_bs64_floor.csv",
    ])

    # 2. Finish Worker 1B (Unfreeze Hierarchy)
    w1b.BUNDLE_PT = os.path.join(TURBO_DIR, "bundle_ag1_fp16.pt")
    w1b.OUT_DIR = AG1_DIR
    w1b.EXP1B_TRAJ_CSV = os.path.join(AG1_DIR, "exp1b_unfreeze_hierarchy_trajectory.csv")
    w1b.EXP1B_SUM_CSV = os.path.join(AG1_DIR, "exp1b_unfreeze_hierarchy_summary.csv")
    w1b.main()
    sync_files(AG1_DIR, [
        "exp1b_unfreeze_hierarchy_summary.csv",
        "exp1b_unfreeze_hierarchy_trajectory.csv",
    ])

    # 3. Finish Worker 2B (Counterfactual Priors)
    w2b.BUNDLE_PT = os.path.join(TURBO_DIR, "bundle_ag2_fp16.pt")
    w2b.OUT_DIR = AG2_DIR
    w2b.main()
    sync_files(AG2_DIR, [
        "exp2b_counterfactual_summary.csv",
        "exp2b_counterfactual_ypseudo_summary.csv",
        "exp2b_counterfactual_trajectories.csv",
    ])
    print("LOCAL_V100_FP16_ALL_1A_1B_2B_DONE!", flush=True)
