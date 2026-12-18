#!/usr/bin/env python3
"""Audit /goal criteria: coverage of 32,269 EvalMI train images and 100% regex success per VLM family (stdlib only)."""
import csv, glob, os, sys, json
csv.field_size_limit(sys.maxsize)
D = "/home/ovais/QFormer_IQA_TTA/checkpoints/evalmi_train_32k_zero_cot"
ref = set()
with open("/home/ovais/QFormer_IQA_TTA/Evalmi_new/evalmi_train_full_gen_responses_PT1.csv", newline="") as f:
    for r in csv.DictReader(f):
        ref.add(r["image_name"].strip())
print("reference images:", len(ref))

def audit(paths, label):
    names, ok, rows, bad_cols = set(), 0, 0, None
    for p in paths:
        with open(p, newline="") as f:
            rd = csv.DictReader(f)
            cols = rd.fieldnames
            for r in rd:
                rows += 1
                nm = (r.get("image_name") or "").strip()
                names.add(nm)
                keys = ["Technical Quality", "Aesthetics", "Naturalness", "Generated Defects"]
                has_all = all((r.get(k) or "").strip() for k in keys)
                succ = str(r.get("success", "")).strip().lower()
                if (succ == "true") or (succ == "" and has_all):
                    ok += int(has_all)
    cov = len(names & ref)
    print(f"{label:34s} rows={rows:6d} unique={len(names):6d} in_ref={cov:6d}/{len(ref)} "
          f"({100*cov/len(ref):.2f}%)  regex_ok_rows={ok} ({100*ok/max(rows,1):.2f}%)  cols={cols[:8] if cols else None}")
    return names

q = audit([f"{D}/evalmi_train_32k_prompted_Qwen3-VL-8B.csv"], "Qwen3-VL-8B (prompted)")
l = audit(sorted(glob.glob(f"{D}/shard_prompted_llama32_*.csv")), "LLaMA-3.2-11B shards")
p = audit(sorted(glob.glob(f"{D}/shard_prompted_pixtral_*.csv")), "Pixtral-12B shards")
print("\nImages with all 3 families:", len((q & l & p) & ref))
print("Merged / quorum outputs present:",
      {os.path.basename(x): os.path.exists(x) for x in [
          f"{D}/evalmi_train_32k_zero_cot_Qwen3-VL-8B.csv",
          f"{D}/evalmi_train_32k_zero_cot_Llama-3.2-11B.csv",
          f"{D}/evalmi_train_32k_zero_cot_Pixtral-12B.csv",
          f"{D}/evalmi_train_32k_zero_cot_ClauseVote_Quorum.csv"]})
