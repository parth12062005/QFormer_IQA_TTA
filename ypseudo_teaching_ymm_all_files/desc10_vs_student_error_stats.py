#!/usr/bin/env python3
"""
Read-only stats: per-sample Layer-10 AE-50 discrepancy D_i (mean of cached disc_l10 over the 4 aspects)
for samples where the zero-shot student y_MM is CLOSE to / FAR from the ground-truth MOS.

Error definitions (the student's output scale differs per dataset, so we report both):
  raw   : |y_MM - GT|
  pct   : |percentile_rank(y_MM) - percentile_rank(GT)|   (offset/scale free, within dataset)
Groups: CLOSE = lowest 25% error, FAR = highest 25% error (within dataset). Also Spearman(D, error) and
AUROC(D -> is-FAR).  No GPU, no training; uses existing caches only.
"""
import os, sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files")
sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/scratch")
import numpy as np, pandas as pd, torch
from scipy.stats import spearmanr, rankdata
from eval_balanced_800_all_datasets import EVALMI_VAL800_CACHE_PT, QEVAL_FULL_CACHE_PT
from train_eval_metanet_full3k_ae50_softmax import EVALMI_METAGATE_BUNDLE_PT

OUT = "/home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files"
KNOWN_LOSS_DESC10 = {"EvalMI-Val (800)": 0.0260, "AGHI-QA (800)": 0.1904, "AGIQA-20K (1320)": 0.2378, "Q-Eval (800)": 0.1820}

srcs = {}
srcs["EvalMI-Val (800)"] = torch.load(EVALMI_VAL800_CACHE_PT, map_location="cpu", weights_only=False)
b = torch.load(EVALMI_METAGATE_BUNDLE_PT, map_location="cpu", weights_only=False)
srcs["AGHI-QA (800)"] = b["aghi_data"]
srcs["AGIQA-20K (1320)"] = b["a20k_data"]
del b
srcs["Q-Eval-Full (8566)"] = torch.load(QEVAL_FULL_CACHE_PT, map_location="cpu", weights_only=False)


def auroc(score, label):
    r = rankdata(score)
    n1 = label.sum(); n0 = len(label) - n1
    return (r[label.astype(bool)].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


rows, per_sample = [], []
for name, d in srcs.items():
    for k in ("disc_l10", "pred_zs", "gt"):
        if k not in d:
            print(f"[SKIP] {name}: missing key {k}; keys={list(d.keys())[:15]}"); break
    else:
        disc = d["disc_l10"].float().cpu().numpy()          # [N,4]
        D = disc.mean(1)
        pred = np.asarray(d["pred_zs"].float().cpu().numpy()).reshape(-1)
        gt = np.asarray(d["gt"].float().cpu().numpy()).reshape(-1)
        n = len(gt)
        pct = lambda x: (rankdata(x) - 0.5) / len(x)
        errs = {"raw": np.abs(pred - gt), "pct": np.abs(pct(pred) - pct(gt))}
        print(f"\n== {name}: N={n}  mean D={D.mean():.4f} (known loss_Desc10={KNOWN_LOSS_DESC10.get(name,'n/a')})  "
              f"SRCC(pred,gt)={spearmanr(pred, gt)[0]:.4f}  mean(pred)={pred.mean():.3f} mean(gt)={gt.mean():.3f}")
        for en, e in errs.items():
            q25, q75 = np.quantile(e, [0.25, 0.75])
            close, far = e <= q25, e >= q75
            far_lab = far.astype(int)
            sel = close | far
            rec = {
                "dataset": name, "N": n, "error_def": en,
                "err_close_mean": e[close].mean(), "err_far_mean": e[far].mean(),
                "D_close_mean": D[close].mean(), "D_close_median": np.median(D[close]),
                "D_far_mean": D[far].mean(), "D_far_median": np.median(D[far]),
                "D_far_over_close": D[far].mean() / D[close].mean(),
                "spearman_D_vs_err": spearmanr(D, e)[0],
                "auroc_D_predicts_far": auroc(D[sel], far_lab[sel]),
            }
            for ai, an in enumerate(["Tech", "Aes", "Nat", "Def"]):
                rec[f"D_{an}_close"] = disc[close, ai].mean()
                rec[f"D_{an}_far"] = disc[far, ai].mean()
            rows.append(rec)
            print(f"  [{en:3s}] err close/far = {e[close].mean():.4f}/{e[far].mean():.4f} | "
                  f"D close mean/med = {D[close].mean():.4f}/{np.median(D[close]):.4f} | "
                  f"D far mean/med = {D[far].mean():.4f}/{np.median(D[far]):.4f} | "
                  f"ratio={D[far].mean()/D[close].mean():.3f}  rho(D,err)={spearmanr(D, e)[0]:+.3f}  AUROC={auroc(D[sel], far_lab[sel]):.3f}")
        per_sample.append(pd.DataFrame({"dataset": name, "D": D, "err_raw": errs["raw"], "err_pct": errs["pct"]}))

res = pd.DataFrame(rows)
res.to_csv(os.path.join(OUT, "desc10_vs_student_error_stats.csv"), index=False)
ps = pd.concat(per_sample, ignore_index=True)

# pooled across datasets (percentile error only, since raw scales differ)
e = ps.err_pct.values; Dp = ps.D.values
q25, q75 = np.quantile(e, [0.25, 0.75]); close, far = e <= q25, e >= q75
sel = close | far
print("\n== POOLED over datasets (pct error): D close mean/med = %.4f/%.4f | far mean/med = %.4f/%.4f | rho=%+.3f | AUROC=%.3f"
      % (Dp[close].mean(), np.median(Dp[close]), Dp[far].mean(), np.median(Dp[far]), spearmanr(Dp, e)[0], auroc(Dp[sel], far[sel].astype(int))))
print("   (pooled mixes datasets with very different mean D, so within-dataset rows above are the clean ones)")
print("\nSaved:", os.path.join(OUT, "desc10_vs_student_error_stats.csv"))
