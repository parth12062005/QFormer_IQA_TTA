import os
import glob
import re
import numpy as np

log_dir = "/home/ovais/QFormer_IQA_TTA/checkpoints/raw1024_5x_eval"
log_files = glob.glob(os.path.join(log_dir, "run*_raw1024_tta.log"))

# datasets: EvalMI-Test, Q-Eval, A20K, AGHI-QA
results = {
    "EvalMI-Test": {"zs_srcc": [], "zs_plcc": [], "tta_srcc": [], "tta_plcc": []},
    "Q-Eval": {"zs_srcc": [], "zs_plcc": [], "tta_srcc": [], "tta_plcc": []},
    "A20K": {"zs_srcc": [], "zs_plcc": [], "tta_srcc": [], "tta_plcc": []},
    "AGHI-QA": {"zs_srcc": [], "zs_plcc": [], "tta_srcc": [], "tta_plcc": []}
}

for log in log_files:
    with open(log, 'r') as f:
        for line in f:
            match_zs = re.search(r"\[run \d+\] (.*?) Zero-Shot: SRCC=([\d\.]+)  PLCC=([\d\.]+)", line)
            if match_zs:
                ds = match_zs.group(1)
                srcc = float(match_zs.group(2))
                plcc = float(match_zs.group(3))
                if ds in results:
                    results[ds]["zs_srcc"].append(srcc)
                    results[ds]["zs_plcc"].append(plcc)
            
            match_tta = re.search(r"\[run \d+\] (.*?) TTA:\s+SRCC=([\d\.]+)  PLCC=([\d\.]+)", line)
            if match_tta:
                ds = match_tta.group(1)
                srcc = float(match_tta.group(2))
                plcc = float(match_tta.group(3))
                if ds in results:
                    results[ds]["tta_srcc"].append(srcc)
                    results[ds]["tta_plcc"].append(plcc)

print("| Dataset | Zero-Shot SRCC (Mean ± Std) | Zero-Shot PLCC (Mean ± Std) | TTA SRCC (Mean ± Std) | TTA PLCC (Mean ± Std) |")
print("|:---|:---|:---|:---|:---|")
for ds in ["EvalMI-Test", "Q-Eval", "A20K", "AGHI-QA"]:
    d = results[ds]
    zs_s_m, zs_s_s = np.mean(d["zs_srcc"]), np.std(d["zs_srcc"])
    zs_p_m, zs_p_s = np.mean(d["zs_plcc"]), np.std(d["zs_plcc"])
    t_s_m, t_s_s = np.mean(d["tta_srcc"]), np.std(d["tta_srcc"])
    t_p_m, t_p_s = np.mean(d["tta_plcc"]), np.std(d["tta_plcc"])
    
    print(f"| **{ds}** | {zs_s_m:.4f} ± {zs_s_s:.4f} | {zs_p_m:.4f} ± {zs_p_s:.4f} | {t_s_m:.4f} ± {t_s_s:.4f} | {t_p_m:.4f} ± {t_p_s:.4f} |")
