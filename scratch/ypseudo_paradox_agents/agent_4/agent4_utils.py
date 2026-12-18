#!/home/ovais/miniconda/envs/qwen_vl/bin/python
"""
Shared audited utilities for Agent 4 (True-GT Oracle Gradient Alignment & Multi-Loss Trust-Region Auditor).
Strictly read-only with respect to existing workspace files; writes only inside `agent_4/`.
"""

import os
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["MPLCONFIGDIR"] = "/tmp/mpl_cache"

import sys
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

torch.set_num_threads(4)

sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/scratch")
from train_qformer_best_of_all_v2 import (
    PairwiseRankingLoss,
    compute_srcc_plcc,
    EMBEDDINGS_PT,
    CROSS_EMBEDDINGS_PT,
    OUT_DIR,
)
from train_eval_4aspect_metagate import (
    load_per_aspect_desc_df,
    compute_weighted_aux_cosine_loss,
)
from train_eval_metanet_full3k_ae50_softmax import (
    GALLERY_CACHE_PT,
    EVALMI_METAGATE_BUNDLE_PT,
    HPD_FEATURES_CACHE_PT,
    set_seed,
)
from eval_balanced_800_all_datasets import (
    EVALMI_VAL800_CACHE_PT,
    QEVAL_FULL_CACHE_PT,
    subsample_cached_data_dict,
    prepare_hpd_800_split,
)
from eval_hpd_benchmark import HPD_CSV
from ablation_clean_384d_unshared_metanet import CleanMetaNet
from run_a3k_and_pku_800_marq_tta import build_data_dict
from run_full_test_5seed_prompt_coherent_tta import (
    LightweightL10OnlyMeanPoolQFormer,
    prepare_ordered_cache_arrays,
    build_prompt_coherent_batches,
)
from run_full_test_5seed_loo_and_single_loss_ablations import build_fast_hpd_pair_indexer

AGENT4_DIR = "/home/ovais/QFormer_IQA_TTA/scratch/ypseudo_paradox_agents/agent_4"
os.makedirs(AGENT4_DIR, exist_ok=True)

ALPHA_COS = 0.08
BETA_UNIV = 0.25
AMP_GRAD_SCALE = 1024.0


def choose_adaptive_micro_bs(device):
    """Selects micro-batch size dynamically from live free VRAM (<1.3 GiB footprint)."""
    if device.type != "cuda":
        return 32
    free_bytes, _ = torch.cuda.mem_get_info(device)
    free_gib = free_bytes / (1024 ** 3)
    if free_gib >= 3.0:
        return 64
    if free_gib >= 1.8:
        return 32
    return 16


def forward_cached_batch_fast(model, img_emb, input_ids, mm_mask, need_l10=True, need_itc=False):
    """
    Runs the heavy 12-layer Q-Former BERT encoder on V100 FP16 Tensor Cores (`autocast`),
    then casts extracted query representations immediately to exact `float32` so all LayerNorms,
    regressors, AE-50 heads, losses, and `query_tokens` gradients stay in `float32`.
    """
    B = img_emb.size(0)
    img_atts = torch.ones(img_emb.size()[:-1], dtype=torch.long, device=model.device)
    query_tokens = model.model.query_tokens.expand(B, -1, -1)

    if model.device.type == "cuda":
        with torch.amp.autocast("cuda", dtype=torch.float16):
            mm_out = model.model.Qformer.bert(
                input_ids,
                query_embeds=query_tokens,
                attention_mask=mm_mask,
                encoder_hidden_states=img_emb,
                encoder_attention_mask=img_atts,
                return_dict=True,
            )
    else:
        mm_out = model.model.Qformer.bert(
            input_ids,
            query_embeds=query_tokens,
            attention_mask=mm_mask,
            encoder_hidden_states=img_emb,
            encoder_attention_mask=img_atts,
            return_dict=True,
        )

    n_q = query_tokens.size(1)
    mm_q = mm_out.last_hidden_state[:, :n_q, :].float()
    mm_mean = mm_q.mean(dim=1)
    h_mean_ln = model.mean_ln(mm_mean)
    pred_mm = model.regressor_mm(h_mean_ln)

    mm_proj = model.model.text_proj(mm_mean).float() if need_itc else None
    pred_embs_l10 = None
    if need_l10:
        inter_q10 = model._inter_deep[:, :n_q, :].float()
        pred_embs_l10 = model.desc_heads_l10(inter_q10)

    return {
        "pred_mm": pred_mm,
        "mm_mean": mm_mean,
        "mm_proj": mm_proj,
        "pred_embs_l10": pred_embs_l10,
    }

STAGE2_VARIANTS = [
    ("00_Full_4Loss",     1.00, 0.20, 0.40, 0.15),
    ("01_LOO_NoDesc10",   0.00, 0.20, 0.40, 0.15),
    ("02_LOO_NoITC",      1.00, 0.00, 0.40, 0.15),
    ("03_LOO_NoPriorMSE", 1.00, 0.20, 0.00, 0.15),
    ("04_LOO_NoCos128",   1.00, 0.20, 0.40, 0.00),
    ("05_Only_Desc10",    1.00, 0.00, 0.00, 0.00),
    ("06_Only_ITC",       0.00, 0.20, 0.00, 0.00),
    ("07_Only_PriorMSE",  0.00, 0.00, 0.40, 0.00),
    ("08_Only_Cos128",    0.00, 0.00, 0.00, 0.15),
]


def load_seed42_models(device):
    qf_path = os.path.join(OUT_DIR, "qformer_l10only_meanpool_seq.pth")
    mn_path = os.path.join(OUT_DIR, "metanet_clean_pureret_with_ycos_384d.pth")

    model = LightweightL10OnlyMeanPoolQFormer(device=device, tap_deep=10).to(device)
    model.load_state_dict(torch.load(qf_path, map_location="cpu", weights_only=False))
    model.eval()

    meta_net = CleanMetaNet(
        use_shared=False, use_cos_in_gate=False, hidden_dim=128, dropout=0.15, temp=0.65
    ).to(device)
    meta_net.load_state_dict(torch.load(mn_path, map_location="cpu", weights_only=False))
    meta_net.eval()
    return model, meta_net


def load_shared_embeddings_and_gallery(device):
    emb_evalmi = torch.load(EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    emb_cross = torch.load(CROSS_EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    a3k_dir = "/home/ovais/QFormer_IQA_TTA/dataset/a3k_800"
    a3k_emb = torch.load(os.path.join(a3k_dir, "a3k_800_ae50_embeddings.pt"), map_location="cpu", weights_only=False)
    merged_emb = {**emb_evalmi, **emb_cross, **a3k_emb}
    # Keep galleries on CPU to save GPU VRAM when co-running with sibling agents!
    galleries = torch.load(GALLERY_CACHE_PT, map_location="cpu", weights_only=False)
    return merged_emb, galleries, a3k_emb


def attach_hpd_continuous_gt(d_hpd, df_pairs_full):
    """Attaches continuous rank-derived score `(9.0 - Label) / 9.0` to `d_hpd['gt']` if not already set."""
    label_map = {}
    for _, r in df_pairs_full.iterrows():
        label_map[str(r["Image1"]).strip()] = (9.0 - float(r["Label1"])) / 9.0
        label_map[str(r["Image2"]).strip()] = (9.0 - float(r["Label2"])) / 9.0
    gt_qual = torch.tensor(
        [label_map.get(str(nm).strip(), 0.5) for nm in d_hpd["df"]["image_name"].tolist()],
        dtype=torch.float32,
    )
    d_hpd["gt"] = gt_qual
    return d_hpd


def load_all_datasets(device, a3k_emb, include_extended=False):
    """
    Loads the 6 core datasets (`EvalMI-Val (800)`, `AGIQA-3K (800)`, `AGIQA-20K (1320)`,
    `HPDv2 (800)`, `AGHI-QA (800)`, `Q-Eval (800)`), plus optional extended splits
    (`Q-Eval-Sub (500)`, `Q-Eval-Full (8566)`, `HPDv2-Full (3539)`).
    Verifies ZERO overlap with `EvalMI-Train`.
    """
    bundle = torch.load(EVALMI_METAGATE_BUNDLE_PT, map_location="cpu", weights_only=False)
    train_imgs = set(bundle["train_data"]["df"]["image_name"].astype(str).str.strip().tolist())
    aghi_800 = bundle["aghi_data"]
    a20k_1320 = bundle["a20k_data"]
    qeval_500 = bundle["qeval_data"]
    del bundle

    val_800 = torch.load(EVALMI_VAL800_CACHE_PT, map_location="cpu", weights_only=False)

    a3k_dir = "/home/ovais/QFormer_IQA_TTA/dataset/a3k_800"
    df_a3k_pt1 = pd.read_csv(os.path.join(a3k_dir, "a3k_800_PT1_normalized.csv"))
    df_a3k_pt1["gen_answer"] = df_a3k_pt1["pt1_gen_answer"]
    df_a3k_pt1 = load_per_aspect_desc_df(
        df_a3k_pt1, "/home/ovais/QFormer_IQA_TTA/checkpoints/cross_dataset_4desc/A3K_800_4desc.csv"
    )
    a3k_800 = build_data_dict(
        df_a3k_pt1,
        os.path.join(a3k_dir, "images"),
        os.path.join(a3k_dir, "a3k_800_vit_cache.pt"),
        a3k_emb,
        device,
    )

    qeval_full = torch.load(QEVAL_FULL_CACHE_PT, map_location="cpu", weights_only=False)
    rng_qeval = np.random.RandomState(42)
    qeval_idx800 = np.sort(rng_qeval.choice(len(qeval_full["df"]), size=800, replace=False))
    qeval_800 = subsample_cached_data_dict(qeval_full, qeval_idx800, batch_size=64)

    hpd_full = torch.load(HPD_FEATURES_CACHE_PT, map_location="cpu", weights_only=False)
    df_pairs_full = pd.read_csv(HPD_CSV)
    df_pairs_full.columns = df_pairs_full.columns.str.strip()
    hpd_800, df_pairs_hpd800 = prepare_hpd_800_split(hpd_full, df_pairs_full, seed=42)

    datasets = {
        "EvalMI-Val (800)": {
            "d_dict": val_800,
            "mask_self": True,
            "metric_mode": "srcc_plcc",
            "ds_idx": 10,
            "pairs_df": None,
            "fast_pair_fn": None,
        },
        "AGIQA-3K (800)": {
            "d_dict": a3k_800,
            "mask_self": False,
            "metric_mode": "srcc_plcc",
            "ds_idx": 2,
            "pairs_df": None,
            "fast_pair_fn": None,
        },
        "AGIQA-20K (1320)": {
            "d_dict": a20k_1320,
            "mask_self": False,
            "metric_mode": "srcc_plcc",
            "ds_idx": 1,
            "pairs_df": None,
            "fast_pair_fn": None,
        },
        "HPDv2 (800)": {
            "d_dict": hpd_800,
            "mask_self": False,
            "metric_mode": "pair_acc",
            "ds_idx": 4,
            "pairs_df": df_pairs_hpd800,
            "fast_pair_fn": build_fast_hpd_pair_indexer(df_pairs_hpd800, hpd_800),
        },
        "AGHI-QA (800)": {
            "d_dict": aghi_800,
            "mask_self": False,
            "metric_mode": "srcc_plcc",
            "ds_idx": 0,
            "pairs_df": None,
            "fast_pair_fn": None,
        },
        "Q-Eval (800)": {
            "d_dict": qeval_800,
            "mask_self": False,
            "metric_mode": "srcc_plcc",
            "ds_idx": 3,
            "pairs_df": None,
            "fast_pair_fn": None,
        },
    }

    if include_extended:
        attach_hpd_continuous_gt(hpd_full, df_pairs_full)
        datasets["Q-Eval-Sub (500)"] = {
            "d_dict": qeval_500,
            "mask_self": False,
            "metric_mode": "srcc_plcc",
            "ds_idx": 30,
            "pairs_df": None,
            "fast_pair_fn": None,
        }
        datasets["Q-Eval-Full (8566)"] = {
            "d_dict": qeval_full,
            "mask_self": False,
            "metric_mode": "srcc_plcc",
            "ds_idx": 6,
            "pairs_df": None,
            "fast_pair_fn": None,
        }
        datasets["HPDv2-Full (3539)"] = {
            "d_dict": hpd_full,
            "mask_self": False,
            "metric_mode": "pair_acc",
            "ds_idx": 5,
            "pairs_df": df_pairs_full,
            "fast_pair_fn": build_fast_hpd_pair_indexer(df_pairs_full, hpd_full),
        }
    else:
        del qeval_full, hpd_full, qeval_500

    for name, info in datasets.items():
        sp_imgs = set(info["d_dict"]["df"]["image_name"].astype(str).str.strip().tolist())
        overlap = len(train_imgs.intersection(sp_imgs))
        assert overlap == 0, f"LEAKAGE DETECTED on {name}: {overlap} images overlap with EvalMI-Train!"
        prepare_ordered_cache_arrays(info["d_dict"])

    return datasets


def build_batches_by_mode(model, d_dict, mode="prompt_coherent", seed=42, ds_idx=0, batch_size=64):
    """
    Constructs tokenized batches for:
      - `prompt_coherent`: Zero-leakage prompt-group coherent packing (`<= batch_size`)
      - `sequential`: Canonical index order `[0..N-1]` in chunks of `batch_size`
      - `random`: Uniform random sample permutation across `[0..N-1]` in chunks of `batch_size`
    Always populates `text_feat_fixed` if `_tfeat_qdesc_cpu` is attached.
    """
    prepare_ordered_cache_arrays(d_dict)
    N = len(d_dict["df"])

    if mode == "prompt_coherent":
        tok_batches = build_prompt_coherent_batches(
            model, d_dict, seed=seed, ds_idx=ds_idx, max_batch_size=batch_size
        )
        if "_tfeat_qdesc_cpu" in d_dict:
            tfeat_cpu = d_dict["_tfeat_qdesc_cpu"]
            for b in tok_batches:
                b["text_feat_fixed"] = tfeat_cpu[b["idxs"]]
        return tok_batches

    if mode == "sequential":
        order = list(range(N))
    elif mode == "random":
        rng = np.random.RandomState(seed * 1000 + ds_idx)
        order = rng.permutation(N).tolist()
    else:
        raise ValueError(f"Unknown batching mode: {mode}")

    img_emb_ordered = d_dict["_img_emb_ordered"]
    tgt_embs_ordered = d_dict["_tgt_embs_ordered"]
    has_emb_ordered = d_dict["_has_emb_ordered"]
    prompts_ordered = d_dict["_prompts_ordered"]
    tfeat_cpu = d_dict.get("_tfeat_qdesc_cpu", None)

    tok_batches = []
    for s0 in range(0, N, batch_size):
        idxs_list = order[s0 : s0 + batch_size]
        idxs = torch.tensor(idxs_list, dtype=torch.long)
        prompts = [prompts_ordered[i] for i in idxs_list]
        tok_p = model.model.tokenizer(
            prompts, return_tensors="pt", padding=True, truncation=True, max_length=128
        )
        B = len(prompts)
        q_atts = torch.ones((B, 32), dtype=torch.long)
        mm_mask = torch.cat([q_atts, tok_p.attention_mask], dim=1)
        tok_batches.append({
            "idxs": idxs,
            "img_emb": img_emb_ordered[idxs],
            "input_ids": tok_p.input_ids,
            "mm_mask": mm_mask,
            "tgt_embs": tgt_embs_ordered[idxs],
            "has_emb": has_emb_ordered[idxs],
            "text_feat_fixed": tfeat_cpu[idxs] if tfeat_cpu is not None else None,
        })
    return tok_batches


@torch.no_grad()
def extract_stage1_all_signals(model, meta_net, d_dict, merged_emb, galleries, device, ds_idx=0, mask_self=False):
    """
    Computes all Stage-0 and Stage-1 signals cleanly with optional `mask_self=True`
    (preventing self-retrieval on EvalMI-Val 800!).
    """
    model.eval()
    meta_net.eval()
    prepare_ordered_cache_arrays(d_dict)
    df = d_dict["df"]
    N = len(df)

    prompts_all = df["prompt"].fillna("").astype(str).tolist()
    gen_all = df["gen_answer"].fillna("").astype(str).tolist()
    qdesc_all = df["quality_desc"].fillna("").astype(str).tolist()

    t_prompt_cls, _, _ = model.encode_text_batch(prompts_all, batch_size=32)
    _, _, pt_gen = model.encode_text_batch(gen_all, batch_size=32)
    _, tfeat_qdesc, _ = model.encode_text_batch(qdesc_all, batch_size=32)
    d_dict["_tfeat_qdesc_cpu"] = tfeat_qdesc.cpu()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    tok_pc = build_batches_by_mode(model, d_dict, mode="prompt_coherent", seed=42, ds_idx=ds_idx, batch_size=64)

    pred_zs = torch.zeros(N, dtype=torch.float32)
    v_qformer = torch.zeros((N, 768), dtype=torch.float32)
    m_bs_init = choose_adaptive_micro_bs(device)
    for b in tok_pc:
        idxs = b["idxs"]
        B_b = len(idxs)
        for m0 in range(0, B_b, m_bs_init):
            m1 = min(m0 + m_bs_init, B_b)
            img_emb = b["img_emb"][m0:m1].to(device, dtype=torch.float32, non_blocking=True)
            input_ids = b["input_ids"][m0:m1].to(device, non_blocking=True)
            mm_mask = b["mm_mask"][m0:m1].to(device, non_blocking=True)
            out = forward_cached_batch_fast(model, img_emb, input_ids, mm_mask, need_l10=False, need_itc=False)
            pred_zs[idxs[m0:m1]] = out["pred_mm"].cpu()
            v_qformer[idxs[m0:m1]] = F.normalize(out["mm_mean"], dim=-1).cpu()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    img_names = df["image_name"].astype(str).str.strip().tolist()
    tgt_ordered = d_dict["_tgt_embs_ordered"]
    tgt_ae50 = torch.zeros((N, 4, 50), dtype=torch.float32)
    for row_i, nm in enumerate(img_names):
        if nm in merged_emb:
            tgt_ae50[row_i] = merged_emb[nm].float().cpu()
        else:
            tgt_ae50[row_i] = tgt_ordered[row_i].float().cpu()

    nonzero = int((tgt_ae50.abs().sum(dim=(1, 2)) > 0).sum().item())
    assert nonzero == N, f"Missing AE-50 embeddings: only {nonzero}/{N} non-zero!"

    G_mos = galleries["G_mos"].float().cpu()
    gal_name_to_idx = galleries["gal_name_to_idx"]
    self_mask = torch.zeros((N, len(G_mos)), dtype=torch.bool)
    n_self_masked = 0
    if mask_self:
        for row_i, nm in enumerate(img_names):
            if nm in gal_name_to_idx:
                self_mask[row_i, gal_name_to_idx[nm]] = True
                n_self_masked += 1

    ret_ae50_full_list = []
    for k in range(4):
        q_k = F.normalize(tgt_ae50[:, k, :], dim=-1)
        sim_a = torch.matmul(q_k, galleries["G_ae50"][k].float().cpu().T)
        if mask_self:
            sim_a = sim_a.masked_fill(self_mask, -1e9)
        w_full = F.softmax(sim_a / 0.03, dim=-1)
        ret_full = torch.matmul(w_full, G_mos)
        ret_ae50_full_list.append(ret_full)
    y_ret_4 = torch.stack(ret_ae50_full_list, dim=-1)

    t_prompt_cpu = t_prompt_cls.cpu()
    w_list, ycos_list = [], []
    for i0 in range(0, N, 512):
        w_b, _, _, _, _, yc_b = meta_net(
            t_prompt_cpu[i0 : i0 + 512].to(device),
            v_qformer[i0 : i0 + 512].to(device),
        )
        w_list.append(w_b.cpu())
        ycos_list.append(yc_b.cpu())
    w_cpu = torch.cat(w_list, dim=0)
    y_cos_np = torch.cat(ycos_list, dim=0).numpy()

    s1_np = pt_gen.cpu().numpy()
    y_ret_gated_np = (w_cpu * y_ret_4).sum(dim=-1).numpy()
    y_mg4_np = (1.0 - ALPHA_COS) * y_ret_gated_np + ALPHA_COS * y_cos_np
    y_prior_np = 0.50 * s1_np + 0.50 * y_mg4_np

    return {
        "N": N,
        "gt_np": d_dict["gt"].numpy(),
        "gt_t": d_dict["gt"].float(),
        "pred_zs_np": pred_zs.numpy(),
        "s1_np": s1_np,
        "y_ret_4_np": y_ret_4.numpy(),
        "y_ret_gated_np": y_ret_gated_np,
        "y_cos_np": y_cos_np,
        "y_mg4_np": y_mg4_np,
        "y_prior_np": y_prior_np,
        "w_cpu": w_cpu,
        "t_prompt_cpu": t_prompt_cpu,
        "v_qformer_cpu": v_qformer,
        "tok_pc_seed42": tok_pc,
        "n_self_masked": n_self_masked,
    }


def run_tta_with_custom_target(
    model,
    meta_net,
    w_cpu,
    y_inloop_np,
    t_prompt_all,
    N,
    tok_batches,
    w_d10,
    w_itc,
    w_pri,
    w_cos,
    device,
    eval_steps=(0, 1, 5, 10, 15, 20, 25),
    lr=1e-3,
    micro_bs=16,
):
    """
    Runs episodic `Query_Only` (`24,576` params) TTA with arbitrary `y_inloop_np` target
    and returns `{step: pure_pred_mm_np}` across `eval_steps` (including step 0).
    Uses exact micro-batch gradient accumulation (`micro_bs=16`) so peak VRAM stays < 1.8 GiB
    while producing the exact full-batch gradient nabla_Q L_TTA!
    """
    max_step = max(eval_steps)
    need_l10 = w_d10 > 0.0
    need_itc = w_itc > 0.0

    for p in meta_net.parameters():
        p.requires_grad_(False)
    meta_net.eval()

    for p in model.parameters():
        p.requires_grad_(False)
    model.model.query_tokens.requires_grad_(True)
    model.eval()

    tta_params = [model.model.query_tokens]
    q_snap = model.model.query_tokens.detach().clone()

    pure_by_step = {s: torch.zeros(N, dtype=torch.float32) for s in eval_steps}
    y_inloop_t = torch.from_numpy(np.asarray(y_inloop_np, dtype=np.float32))

    for b in tok_batches:
        idxs_cpu = b["idxs"]
        B = len(idxs_cpu)
        img_emb_all = b["img_emb"]
        input_ids_all = b["input_ids"]
        mm_mask_all = b["mm_mask"]
        tgt_embs_all = b["tgt_embs"] if need_l10 else None
        has_emb_all = b["has_emb"] if need_l10 else None
        v_tot = float(has_emb_all.bool().sum().item()) if need_l10 else 0.0
        text_feat_all = b["text_feat_fixed"] if need_itc else None

        w_b_all = w_cpu[idxs_cpu] if need_l10 else None
        y_inloop_all = y_inloop_t[idxs_cpu] if (w_pri > 0.0 or w_cos > 0.0) else None
        tp_b_all = t_prompt_all[idxs_cpu] if w_cos > 0.0 else None

        if max_step == 0:
            with torch.no_grad():
                for m0 in range(0, B, micro_bs):
                    m1 = min(m0 + micro_bs, B)
                    out0 = forward_cached_batch_fast(
                        model,
                        img_emb_all[m0:m1].to(device, dtype=torch.float32, non_blocking=True),
                        input_ids_all[m0:m1].to(device, non_blocking=True),
                        mm_mask_all[m0:m1].to(device, non_blocking=True),
                        need_l10=False,
                        need_itc=False,
                    )
                    pure_by_step[0][idxs_cpu[m0:m1]] = out0["pred_mm"].cpu()
            continue

        optimizer = torch.optim.AdamW(tta_params, lr=lr)
        has_any_loss = (w_d10 > 0.0) or (w_itc > 0.0) or (w_pri > 0.0) or (w_cos > 0.0)

        if B <= micro_bs:
            img_dev = img_emb_all.to(device, dtype=torch.float32, non_blocking=True)
            ids_dev = input_ids_all.to(device, non_blocking=True)
            msk_dev = mm_mask_all.to(device, non_blocking=True)
            he_dev = has_emb_all.to(device, non_blocking=True) if (w_d10 > 0.0 and v_tot > 0.0) else None
            te_dev = tgt_embs_all.to(device, non_blocking=True) if (w_d10 > 0.0 and v_tot > 0.0) else None
            wb_dev = w_b_all.to(device, non_blocking=True) if (w_d10 > 0.0 and v_tot > 0.0) else None
            tf_dev = text_feat_all.to(device, non_blocking=True) if w_itc > 0.0 else None
            yi_dev = y_inloop_all.to(device, non_blocking=True).detach() if (w_pri > 0.0 or w_cos > 0.0) else None
            tp_dev = tp_b_all.to(device, non_blocking=True) if w_cos > 0.0 else None

            for s in range(1, max_step + 1):
                optimizer.zero_grad(set_to_none=True)
                out = forward_cached_batch_fast(
                    model, img_dev, ids_dev, msk_dev, need_l10=need_l10, need_itc=need_itc
                )
                pred_mm = out["pred_mm"]
                if (s - 1) in pure_by_step:
                    pure_by_step[s - 1][idxs_cpu] = pred_mm.detach().cpu()

                if has_any_loss:
                    loss_m = torch.tensor(0.0, device=device)
                    if w_d10 > 0.0 and v_tot > 0.0:
                        l_d10_m = compute_weighted_aux_cosine_loss(out["pred_embs_l10"], te_dev, he_dev, wb_dev)
                        loss_m = loss_m + w_d10 * l_d10_m
                    if w_itc > 0.0:
                        mm_norm = F.normalize(out["mm_proj"], dim=-1)
                        l_itc_m = (1.0 - (mm_norm * tf_dev).sum(dim=-1)).mean()
                        loss_m = loss_m + w_itc * l_itc_m
                    if w_pri > 0.0:
                        loss_m = loss_m + w_pri * F.mse_loss(pred_mm, yi_dev)
                    if w_cos > 0.0:
                        v_qf_live = F.normalize(out["mm_mean"], dim=-1)
                        _, _, _, _, _, y_cos_live = meta_net(tp_dev, v_qf_live)
                        loss_m = loss_m + w_cos * F.mse_loss(y_cos_live, yi_dev)

                    if loss_m.requires_grad:
                        (AMP_GRAD_SCALE * loss_m).backward()
                        if model.model.query_tokens.grad is not None:
                            model.model.query_tokens.grad.mul_(1.0 / AMP_GRAD_SCALE)
                        optimizer.step()

            with torch.no_grad():
                if max_step in pure_by_step:
                    out_end = forward_cached_batch_fast(
                        model, img_dev, ids_dev, msk_dev, need_l10=False, need_itc=False
                    )
                    pure_by_step[max_step][idxs_cpu] = out_end["pred_mm"].cpu()
                model.model.query_tokens.copy_(q_snap)
            assert torch.equal(model.model.query_tokens, q_snap), "Episodic reset failed!"
            continue

        for s in range(1, max_step + 1):
            optimizer.zero_grad()
            record_prev = (s - 1) in pure_by_step

            for m0 in range(0, B, micro_bs):
                m1 = min(m0 + micro_bs, B)
                mb_len = float(m1 - m0)
                scale_b = mb_len / float(B)

                img_m = img_emb_all[m0:m1].to(device, dtype=torch.float32, non_blocking=True)
                ids_m = input_ids_all[m0:m1].to(device, non_blocking=True)
                msk_m = mm_mask_all[m0:m1].to(device, non_blocking=True)

                out = forward_cached_batch_fast(
                    model, img_m, ids_m, msk_m, need_l10=need_l10, need_itc=need_itc
                )
                pred_mm = out["pred_mm"]

                if record_prev:
                    pure_by_step[s - 1][idxs_cpu[m0:m1]] = pred_mm.detach().cpu()

                if has_any_loss:
                    loss_m = torch.tensor(0.0, device=device)
                    if w_d10 > 0.0 and v_tot > 0.0:
                        he_m = has_emb_all[m0:m1].to(device, non_blocking=True)
                        v_m = float(he_m.bool().sum().item())
                        if v_m > 0.0:
                            te_m = tgt_embs_all[m0:m1].to(device, non_blocking=True)
                            wb_m = w_b_all[m0:m1].to(device, non_blocking=True)
                            l_d10_m = compute_weighted_aux_cosine_loss(out["pred_embs_l10"], te_m, he_m, wb_m)
                            loss_m = loss_m + w_d10 * (v_m / v_tot) * l_d10_m
                    if w_itc > 0.0:
                        tf_m = text_feat_all[m0:m1].to(device, non_blocking=True)
                        mm_norm = F.normalize(out["mm_proj"], dim=-1)
                        l_itc_m = (1.0 - (mm_norm * tf_m).sum(dim=-1)).mean()
                        loss_m = loss_m + w_itc * scale_b * l_itc_m
                    if w_pri > 0.0:
                        yi_m = y_inloop_all[m0:m1].to(device, non_blocking=True)
                        loss_m = loss_m + w_pri * scale_b * F.mse_loss(pred_mm, yi_m.detach())
                    if w_cos > 0.0:
                        yi_m = y_inloop_all[m0:m1].to(device, non_blocking=True)
                        tp_m = tp_b_all[m0:m1].to(device, non_blocking=True)
                        v_qf_live = F.normalize(out["mm_mean"], dim=-1)
                        _, _, _, _, _, y_cos_live = meta_net(tp_m, v_qf_live)
                        loss_m = loss_m + w_cos * scale_b * F.mse_loss(y_cos_live, yi_m.detach())

                    if loss_m.requires_grad:
                        (AMP_GRAD_SCALE * loss_m).backward()

            if has_any_loss:
                if model.model.query_tokens.grad is not None:
                    model.model.query_tokens.grad.mul_(1.0 / AMP_GRAD_SCALE)
                optimizer.step()

        with torch.no_grad():
            if max_step in pure_by_step:
                for m0 in range(0, B, micro_bs):
                    m1 = min(m0 + micro_bs, B)
                    out_end = forward_cached_batch_fast(
                        model,
                        img_emb_all[m0:m1].to(device, dtype=torch.float32, non_blocking=True),
                        input_ids_all[m0:m1].to(device, non_blocking=True),
                        mm_mask_all[m0:m1].to(device, non_blocking=True),
                        need_l10=False,
                        need_itc=False,
                    )
                    pure_by_step[max_step][idxs_cpu[m0:m1]] = out_end["pred_mm"].cpu()
            model.model.query_tokens.copy_(q_snap)

        assert torch.equal(model.model.query_tokens, q_snap), "Episodic reset failed!"

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {s: pure_by_step[s].numpy() for s in eval_steps}
