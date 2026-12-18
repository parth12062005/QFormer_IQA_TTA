#!/home/ovais/miniconda/envs/qwen_vl/bin/python
"""
Runs `Worker 1B` (Exp 1B Unfreeze Hierarchy across AGIQA-20K, AGHI-QA, Q-Eval)
on the Local V100 using FP16 Tensor Core autocast (125 TFLOPS), saving incrementally
to `agent_1/` and `/home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files/`.
"""

import os
import sys
import shutil

TURBO_DIR = "/home/ovais/QFormer_IQA_TTA/scratch/ypseudo_paradox_agents/colab_turbo"
AG1_DIR = "/home/ovais/QFormer_IQA_TTA/scratch/ypseudo_paradox_agents/agent_1"
UNIFIED_DIR = "/home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files"
os.makedirs(UNIFIED_DIR, exist_ok=True)

sys.path.insert(0, TURBO_DIR)
import remote_worker_1b as w1b


if __name__ == "__main__":
    w1b.BUNDLE_PT = os.path.join(TURBO_DIR, "bundle_ag1_fp16.pt")
    w1b.OUT_DIR = AG1_DIR
    w1b.EXP1B_TRAJ_CSV = os.path.join(AG1_DIR, "exp1b_unfreeze_hierarchy_trajectory.csv")
    w1b.EXP1B_SUM_CSV = os.path.join(AG1_DIR, "exp1b_unfreeze_hierarchy_summary.csv")
    w1b.main()
    for fn in ["exp1b_unfreeze_hierarchy_summary.csv", "exp1b_unfreeze_hierarchy_trajectory.csv"]:
        sp = os.path.join(AG1_DIR, fn)
        if os.path.exists(sp):
            shutil.copy2(sp, os.path.join(UNIFIED_DIR, fn))
    print("LOCAL_V100_FP16_1B_ALL_DONE!", flush=True)
