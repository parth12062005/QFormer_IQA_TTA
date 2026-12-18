#!/usr/bin/env python3
"""
Fixes indentation in scratch/benchmark_external_tta_baselines.py
and adds periodic CSV saving after each method.
"""

BENCH_FILE = "/home/ovais/QFormer_IQA_TTA/scratch/benchmark_external_tta_baselines.py"

with open(BENCH_FILE, "r") as f:
    code = f.read()

# Replace scalar block
old_scalar_block = """            for p_mode in param_modes:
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
                    )
                dt_m = time.time() - t0_m

                best_step, best_srcc, best_plcc = 0, -1e9, -1e9
                for s in EVAL_STEPS:
                    s_pred = preds_by_step[s]
                    srcc, plcc = compute_srcc_plcc(s_pred, gt)
                    traj_rows.append({
                        "dataset": ds_name,
                        "method": m_name,
                        "param_mode": p_mode,
                        "step": s,
                        "srcc": round(srcc, 4),
                        "plcc": round(plcc, 4),
                    })
                    if srcc > best_srcc:
                        best_srcc = srcc
                        best_plcc = plcc
                        best_step = s

                zs_srcc, zs_plcc = compute_srcc_plcc(preds_by_step[0], gt)
                delta_srcc = best_srcc - zs_srcc

                summary_rows.append({
                    "dataset": ds_name,
                    "method": m_name,
                    "param_mode": p_mode,
                    "zero_shot_srcc": round(zs_srcc, 4),
                    "zero_shot_plcc": round(zs_plcc, 4),
                    "best_step": best_step,
                    "best_srcc": round(best_srcc, 4),
                    "best_plcc": round(best_plcc, 4),
                    "delta_srcc": round(delta_srcc, 4),
                    "runtime_sec": round(dt_m, 2),
                })
                print(
                    f"  [{m_name:13s}] Step {best_step:2d}: SRCC = {best_srcc:.4f} | PLCC = {best_plcc:.4f} "
                    f"(Δ = {delta_srcc:+.4f}) [{dt_m:4.1f}s]",
                    flush=True,
                )"""

new_scalar_block = """            for p_mode in param_modes:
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
                    )
                    dt_m = time.time() - t0_m

                    best_step, best_srcc, best_plcc = 0, -1e9, -1e9
                    for s in EVAL_STEPS:
                        s_pred = preds_by_step[s]
                        srcc, plcc = compute_srcc_plcc(s_pred, gt)
                        traj_rows.append({
                            "dataset": ds_name,
                            "method": m_name,
                            "param_mode": p_mode,
                            "step": s,
                            "srcc": round(srcc, 4),
                            "plcc": round(plcc, 4),
                        })
                        if srcc > best_srcc:
                            best_srcc = srcc
                            best_plcc = plcc
                            best_step = s

                    zs_srcc, zs_plcc = compute_srcc_plcc(preds_by_step[0], gt)
                    delta_srcc = best_srcc - zs_srcc

                    summary_rows.append({
                        "dataset": ds_name,
                        "method": m_name,
                        "param_mode": p_mode,
                        "zero_shot_srcc": round(zs_srcc, 4),
                        "zero_shot_plcc": round(zs_plcc, 4),
                        "best_step": best_step,
                        "best_srcc": round(best_srcc, 4),
                        "best_plcc": round(best_plcc, 4),
                        "delta_srcc": round(delta_srcc, 4),
                        "runtime_sec": round(dt_m, 2),
                    })
                    print(
                        f"  [{p_mode:9s} | {m_name:13s}] Step {best_step:2d}: SRCC = {best_srcc:.4f} | PLCC = {best_plcc:.4f} "
                        f"(Δ = {delta_srcc:+.4f}) [{dt_m:4.1f}s]",
                        flush=True,
                    )
                    pd.DataFrame(summary_rows).to_csv(OUT_SUMMARY_CSV, index=False)
                    pd.DataFrame(traj_rows).to_csv(OUT_TRAJ_CSV, index=False)"""

code = code.replace(old_scalar_block, new_scalar_block)

# Replace pairwise block
old_pairwise_block = """            for p_mode in param_modes:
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
                    )
                dt_m = time.time() - t0_m

                best_step, best_acc = 0, -1e9
                for s in EVAL_STEPS:
                    s_pred = preds_by_step[s]
                    score_map = {(img_names[i], prompts[i]): float(s_pred[i]) for i in range(len(img_names))}
                    res = evaluate_pairs(df_pairs, score_map)
                    pair_acc = res["pair_acc"]
                    traj_rows.append({
                        "dataset": ds_name,
                        "method": m_name,
                        "param_mode": p_mode,
                        "step": s,
                        "pair_acc": round(pair_acc, 2),
                        "hard_acc": round(res["hard_acc"], 2),
                    })
                    if pair_acc > best_acc:
                        best_acc = pair_acc
                        best_step = s

                zs_map = {(img_names[i], prompts[i]): float(preds_by_step[0][i]) for i in range(len(img_names))}
                zs_acc = evaluate_pairs(df_pairs, zs_map)["pair_acc"]
                delta_acc = best_acc - zs_acc

                summary_rows.append({
                    "dataset": ds_name,
                    "method": m_name,
                    "param_mode": p_mode,
                    "zero_shot_srcc": round(zs_acc, 2),
                    "zero_shot_plcc": 0.0,
                    "best_step": best_step,
                    "best_srcc": round(best_acc, 2),
                    "best_plcc": 0.0,
                    "delta_srcc": round(delta_acc, 2),
                    "runtime_sec": round(dt_m, 2),
                })
                print(
                    f"  [{m_name:13s}] Step {best_step:2d}: PairAcc = {best_acc:5.2f}% (Δ = {delta_acc:+5.2f}%) [{dt_m:4.1f}s]",
                    flush=True,
                )"""

new_pairwise_block = """            for p_mode in param_modes:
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
                    )
                    dt_m = time.time() - t0_m

                    best_step, best_acc = 0, -1e9
                    for s in EVAL_STEPS:
                        s_pred = preds_by_step[s]
                        score_map = {(img_names[i], prompts[i]): float(s_pred[i]) for i in range(len(img_names))}
                        res = evaluate_pairs(df_pairs, score_map)
                        pair_acc = res["pair_acc"]
                        traj_rows.append({
                            "dataset": ds_name,
                            "method": m_name,
                            "param_mode": p_mode,
                            "step": s,
                            "pair_acc": round(pair_acc, 2),
                            "hard_acc": round(res.get("hard_acc", 0.0), 2),
                        })
                        if pair_acc > best_acc:
                            best_acc = pair_acc
                            best_step = s

                    zs_map = {(img_names[i], prompts[i]): float(preds_by_step[0][i]) for i in range(len(img_names))}
                    zs_acc = evaluate_pairs(df_pairs, zs_map)["pair_acc"]
                    delta_acc = best_acc - zs_acc

                    summary_rows.append({
                        "dataset": ds_name,
                        "method": m_name,
                        "param_mode": p_mode,
                        "zero_shot_srcc": round(zs_acc, 2),
                        "zero_shot_plcc": 0.0,
                        "best_step": best_step,
                        "best_srcc": round(best_acc, 2),
                        "best_plcc": 0.0,
                        "delta_srcc": round(delta_acc, 2),
                        "runtime_sec": round(dt_m, 2),
                    })
                    print(
                        f"  [{p_mode:9s} | {m_name:13s}] Step {best_step:2d}: PairAcc = {best_acc:5.2f}% (Δ = {delta_acc:+5.2f}%) [{dt_m:4.1f}s]",
                        flush=True,
                    )
                    pd.DataFrame(summary_rows).to_csv(OUT_SUMMARY_CSV, index=False)
                    pd.DataFrame(traj_rows).to_csv(OUT_TRAJ_CSV, index=False)"""

code = code.replace(old_pairwise_block, new_pairwise_block)

with open(BENCH_FILE, "w") as f:
    f.write(code)

print("Indentation fixed and periodic CSV saving added successfully!")
