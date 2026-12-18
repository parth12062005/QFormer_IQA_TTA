#!/usr/bin/env python3
"""Stdlib-only check: does the Step-0 Layer-10 AE-50 residual (loss_Desc10) separate ID from OOD per batch?
Reads exp4a_oracle_gradient_per_batch.csv (step 0 rows, one value per batch of 64)."""
import csv, statistics as st, itertools, os

D = "/home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files"
rows = list(csv.DictReader(open(os.path.join(D, "exp4a_oracle_gradient_per_batch.csv"))))
by = {}
for r in rows:
    if r["step"] != "0" or not r["loss_Desc10"]:
        continue
    by.setdefault((r["dataset"], r["trajectory"]), []).append(float(r["loss_Desc10"]))

print(f"{'dataset':32s} {'traj':40s} n   min     mean    max")
for (ds, tj), v in sorted(by.items()):
    print(f"{ds:32s} {tj:40s} {len(v):<3d} {min(v):.4f}  {st.mean(v):.4f}  {max(v):.4f}")

def auroc(pos, neg):
    """P(pos > neg) + 0.5 P(tie)  (Mann-Whitney)"""
    w = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return w / (len(pos) * len(neg))

# pool by dataset (dedupe trajectories that share identical batches by using the first trajectory per dataset)
pooled = {}
for (ds, tj), v in sorted(by.items()):
    pooled.setdefault(ds, v)
id_name = "EvalMI-Val (800)"
idv = pooled[id_name]
print("\nPer-batch separation vs", id_name, f"(n={len(idv)}, max ID batch={max(idv):.4f})")
for ds, v in pooled.items():
    if ds == id_name:
        continue
    print(f"  {ds:32s} AUROC={auroc(v, idv):.3f}  min OOD batch={min(v):.4f}  "
          f"batches below max-ID: {sum(x <= max(idv) for x in v)}/{len(v)}")

# gate behaviour of the council thresholds at the batch level
for t_id, t_ood in [(0.038, 0.075)]:
    print(f"\nGate nu=clip((D0-{t_id})/({t_ood}-{t_id}),0,1) per batch:")
    for ds, v in pooled.items():
        nu = [min(1, max(0, (x - t_id) / (t_ood - t_id))) for x in v]
        print(f"  {ds:32s} mean nu={st.mean(nu):.2f}  frac nu=0: {sum(n == 0 for n in nu)/len(nu):.2f}  frac nu=1: {sum(n == 1 for n in nu)/len(nu):.2f}")
