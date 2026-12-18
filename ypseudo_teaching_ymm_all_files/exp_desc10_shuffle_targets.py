#!/usr/bin/env python3
"""
Does L_Desc10 help because of the CONTENT of the VLM description targets, or just as a regulariser?

Stage 1 (static, no adaptation): Layer-10 residual D with
    true targets | targets shuffled within dataset (3 seeds) | targets shuffled within batch | targets borrowed from EvalMI-Val
Stage 2 (TTA, frozen seed-42 Q-Former, Query-only, S=25, episodic, prompt-coherent batches):
    loss in {Only_Desc10, Full_4Loss}  x  cond in {true, shuf_global_s1, shuf_global_s2, shuf_batch_s1}
    plus Full_4Loss without Desc10 (reference).  Only the L_Desc10 target is altered; teacher y_pseudo/gate weights stay true.
Reports Pure SRCC at steps 20/25 (and delta vs zero-shot); HPDv2 additionally pairwise accuracy.
Outputs (incremental, crash-safe):
    exp_desc10_shuffle_static_D.csv , exp_desc10_shuffle_tta_summary.csv
"""
import os, sys, time
os.environ["OMP_NUM_THREADS"] = "4"
sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files")
sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/scratch")
import numpy as np, pandas as pd, torch
import torch.nn.functional as F

import eval_dynamic_live_metanet_per_step_tta as dyn
from agent4_utils import (load_seed42_models, load_shared_embeddings_and_gallery, load_all_datasets,
                          extract_stage1_all_signals, attach_hpd_continuous_gt, forward_cached_batch_fast)
from train_qformer_best_of_all_v2 import compute_srcc_plcc
from train_eval_metanet_full3k_ae50_softmax import set_seed

OUT = "/home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files"
EVAL_STEPS = (0, 5, 10, 15, 20, 25)
DATASETS = ["EvalMI-Val (800)", "AGIQA-3K (800)", "AGIQA-20K (1320)", "HPDv2 (800)", "AGHI-QA (800)", "Q-Eval (800)"]


def derange_global(N, seed):
    """Index map m so that item i receives target of item m[i], with m[i] != i for all i."""
    rng = np.random.RandomState(seed)
    perm = rng.permutation(N)
    m = np.empty(N, dtype=np.int64)
    m[perm] = np.roll(perm, -1)
    assert not np.any(m == np.arange(N))
    return torch.from_numpy(m)


def make_batches(tok_batches, tgt_ordered, mode, seed):
    """Copy batches with the L_Desc10 target replaced. mode: true | global | batch | external"""
    out = []
    rng = np.random.RandomState(seed)
    if mode == "global":
        m = derange_global(len(tgt_ordered), seed)
        tgt_new = tgt_ordered[m]
    for b in tok_batches:
        b2 = dict(b)
        idxs = b["idxs"]
        if mode == "true":
            pass
        elif mode == "global":
            b2["tgt_embs"] = tgt_new[idxs]
        elif mode == "batch":
            B = len(idxs)
            if B > 1:
                r = int(rng.randint(1, B))
                b2["tgt_embs"] = torch.roll(b["tgt_embs"], shifts=r, dims=0)
        elif isinstance(mode, torch.Tensor):  # external pool [M,4,50]
            sel = torch.from_numpy(rng.randint(0, mode.shape[0], size=len(idxs)))
            b2["tgt_embs"] = mode[sel]
        out.append(b2)
    return out


@torch.no_grad()
def static_D(model, s1_sig, batches, device):
    """Per-sample Layer-10 residual at Q0: mean over 4 aspects of (1 - cos(pred, tgt)), plus gate-weighted version."""
    model.eval()
    N = s1_sig["N"]
    D = torch.zeros(N); Dw = torch.zeros(N)
    w0 = s1_sig["w_cpu"].float()
    for b in batches:
        idxs = b["idxs"]
        out = forward_cached_batch_fast(model, b["img_emb"].to(device, dtype=torch.float32),
                                        b["input_ids"].to(device), b["mm_mask"].to(device), need_l10=True, need_itc=False)
        p = F.normalize(out["pred_embs_l10"].float(), dim=-1)
        t = F.normalize(b["tgt_embs"].to(device).float(), dim=-1)
        cd = 1.0 - (p * t).sum(-1)  # [B,4]
        D[idxs] = cd.mean(1).cpu()
        Dw[idxs] = (4.0 * w0[idxs].to(device) * cd).mean(1).cpu()
    return D.numpy(), Dw.numpy()


def main():
    t0 = time.time()
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[desc10-shuffle] device={device}", flush=True)
    model, meta_net = load_seed42_models(device)
    merged_emb, galleries, a3k_emb = load_shared_embeddings_and_gallery(device)
    datasets = load_all_datasets(device, a3k_emb, include_extended=False)
    attach_hpd_continuous_gt(datasets["HPDv2 (800)"]["d_dict"], datasets["HPDv2 (800)"]["pairs_df"])

    sigs = {}
    for ds in DATASETS:
        info = datasets[ds]
        sigs[ds] = extract_stage1_all_signals(model, meta_net, info["d_dict"], merged_emb, galleries, device,
                                              ds_idx=info["ds_idx"], mask_self=info["mask_self"])
        print(f"  prepared {ds}", flush=True)

    ext_pool = datasets["EvalMI-Val (800)"]["d_dict"]["_tgt_embs_ordered"].float().cpu()

    # ---------------- Stage 1: static D ----------------
    s_csv_path = os.path.join(OUT, "exp_desc10_shuffle_static_D.csv")
    if not os.path.exists(s_csv_path):
        rows = []
        for ds in DATASETS:
            s1 = sigs[ds]; tgt = datasets[ds]["d_dict"]["_tgt_embs_ordered"].float().cpu()
            tb = s1["tok_pc_seed42"]
            conds = [("true", "true", 0)] + [(f"shuf_global_s{s}", "global", s) for s in (1, 2, 3)] + \
                    [("shuf_batch_s1", "batch", 1)]
            if ds != "EvalMI-Val (800)":
                conds.append(("evalmi_targets", ext_pool, 1))
            for name, mode, seed in conds:
                D, Dw = static_D(model, s1, make_batches(tb, tgt, mode, seed), device)
                rows.append({"dataset": ds, "cond": name, "D_mean": D.mean(), "D_median": float(np.median(D)),
                             "Dw_mean": Dw.mean()})
                print(f"[static D] {ds:20s} {name:16s} D={D.mean():.4f} (weighted {Dw.mean():.4f})", flush=True)
        sdf = pd.DataFrame(rows)
        # matching gap
        base = sdf[sdf.cond == "true"].set_index("dataset").D_mean
        sdf["D_ratio_vs_true"] = sdf.apply(lambda r: r.D_mean / base[r.dataset], axis=1)
        sdf.to_csv(s_csv_path, index=False)
    else:
        print(f"[static D] {s_csv_path} already exists, skipping Stage 1.", flush=True)

    # ---------------- Stage 2: TTA ----------------
    losses = [("Only_Desc10", 1.0, 0.0, 0.0, 0.0), ("Full_4Loss", 1.0, 0.2, 0.4, 0.15)]
    conds = [("true", "true", 0), ("shuf_global_s1", "global", 1), ("shuf_global_s2", "global", 2), ("shuf_batch_s1", "batch", 1)]
    csv_path = os.path.join(OUT, "exp_desc10_shuffle_tta_summary.csv")
    if os.path.exists(csv_path):
        existing_df = pd.read_csv(csv_path)
        tta_rows = existing_df.to_dict("records")
        done_keys = set((r["dataset"], r["loss"], str(r["target_cond"])) for r in tta_rows)
        print(f"[TTA resume] Loaded {len(tta_rows)} existing rows from {csv_path}", flush=True)
    else:
        tta_rows = []
        done_keys = set()

    for ds in DATASETS:
        info = datasets[ds]; s1 = sigs[ds]
        tgt = info["d_dict"]["_tgt_embs_ordered"].float().cpu()
        gt = s1["gt_np"]; zs = s1["pred_zs_np"]
        zs_srcc, _ = compute_srcc_plcc(zs, gt)
        fast_pair = info["fast_pair_fn"]
        runs = [(ln, wd, wi, wp, wc, cn, md, sd) for (ln, wd, wi, wp, wc) in losses for (cn, md, sd) in conds]
        runs.append(("Full_NoDesc10", 0.0, 0.2, 0.4, 0.15, "n/a", "true", 0))
        for (ln, wd, wi, wp, wc, cn, md, sd) in runs:
            key1 = (ds, ln, str(cn))
            key2 = (ds, ln, "nan") if str(cn).lower() == "n/a" else key1
            if key1 in done_keys or key2 in done_keys:
                print(f"[TTA skip] {ds:20s} {ln:14s} {cn:15s} already in summary CSV", flush=True)
                continue
            tb = make_batches(s1["tok_pc_seed42"], tgt, md, sd)
            t1 = time.time()
            res = dyn.run_dynamic_metanet_tta_variant(model, meta_net, s1, tb, ln, wd, wi, wp, wc,
                                                      "V0_Static_Step0", device, eval_steps=EVAL_STEPS, lr=1e-3)
            rec = {"dataset": ds, "loss": ln, "target_cond": cn, "zs_srcc": zs_srcc}
            for s in (5, 10, 15, 20, 25):
                sr, pl = compute_srcc_plcc(res["pure"][s], gt)
                rec[f"pure_s{s}_srcc"] = sr
                if s in (20, 25):
                    rec[f"pure_s{s}_plcc"] = pl
            rec["delta_s20_vs_zs"] = rec["pure_s20_srcc"] - zs_srcc
            rec["delta_s25_vs_zs"] = rec["pure_s25_srcc"] - zs_srcc
            if fast_pair is not None:
                rec["hpd_zs_pair"] = float(fast_pair(zs))
                rec["hpd_pure_s20_pair"] = float(fast_pair(res["pure"][20]))
            tta_rows.append(rec)
            print(f"[TTA] {ds:20s} {ln:14s} {cn:15s} ({time.time()-t1:4.0f}s) ZS={zs_srcc:.4f} Pure@20={rec['pure_s20_srcc']:.4f} "
                  f"Pure@25={rec['pure_s25_srcc']:.4f} d@25={rec['delta_s25_vs_zs']:+.4f}", flush=True)
            pd.DataFrame(tta_rows).to_csv(csv_path, index=False)
    print(f"[DONE] {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
