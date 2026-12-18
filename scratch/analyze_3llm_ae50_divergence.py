#!/home/ovais/miniconda/envs/qwen_vl/bin/python
"""
3-LLM Supervised AE-50 (1024 -> 50 -> 1024 + 50 -> MOS) Embedding Space & Divergence Analysis
Compares:
  1. Qwen3-VL-8B-Instruct (4-Aspect + Holistic)
  2. LLaMA-3.2-11B-Vision-Instruct (4-Aspect + Holistic)
  3. PT1 VLM (clean_desc / gen_answer)
Across 8,172 overlapping EvalMI images with ground-truth MOS scores.
"""

import os, json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from scipy.stats import spearmanr, pearsonr
from scipy.linalg import orthogonal_procrustes
import open_clip
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

PT1_CSV   = "/home/ovais/QFormer_IQA_TTA/Evalmi_new/evalmi_train_full_gen_responses_PT1_clean.csv"
LLAMA_CSV = "/home/ovais/QFormer_IQA_TTA/checkpoints/evalmi_4desc/evalmi_train_4desc_Llama-3.2-11B-Vision-Instruct.csv"
QWEN1_CSV = "/home/ovais/QFormer_IQA_TTA/checkpoints/evalmi_4desc/evalmi_train_4desc_Qwen3-VL-8B-Instruct.csv"
QWEN2_CSV = "/home/ovais/xaigd_work/evalmi_10_samples/qwen3_evalmi_20k_results.csv"
LINEAR50_DIR = "/home/ovais/xaigd_work/evalmi_10_samples/linear50"

CACHE_PT = "/home/ovais/QFormer_IQA_TTA/scratch/llm3_evaclip1024_cache.pt"
OUT_JSON = "/home/ovais/QFormer_IQA_TTA/scratch/llm3_ae50_divergence_results.json"
OUT_PLOT = "/home/ovais/.gemini/antigravity-cli/brain/3dea6cca-cb22-492a-9f6c-5511b59e5b43/llm3_ae50_divergence_analysis.png"

ASPECTS = [
    ("technical", "Technical Quality"),
    ("aesthetics", "Aesthetics"),
    ("naturalness", "Naturalness"),
    ("defects", "Generated Defects"),
]


class SupervisedLinearAE50(nn.Module):
    """
    Exact match to /home/ovais/xaigd_work/evalmi_10_samples/linear50/{aspect}_linear_autoencoder.pt:
      - encoder: Linear(1024, 50)
      - decoder: Linear(50, 1024)
      - predictor: Linear(50, 1)
    """
    def __init__(self, in_dim=1024, bottleneck_dim=50):
        super().__init__()
        self.encoder = nn.Linear(in_dim, bottleneck_dim)
        self.decoder = nn.Linear(bottleneck_dim, in_dim)
        self.predictor = nn.Linear(bottleneck_dim, 1)

    def forward(self, x):
        z = self.encoder(x)
        x_hat = self.decoder(z)
        mos_hat = self.predictor(z).squeeze(-1)
        return z, x_hat, mos_hat


def compute_srcc_plcc(pred, gt):
    pred = np.asarray(pred, dtype=np.float64).ravel()
    gt = np.asarray(gt, dtype=np.float64).ravel()
    sr, _ = spearmanr(pred, gt)
    pl, _ = pearsonr(pred, gt)
    return float(sr), float(pl)


def linear_cka(X, Y):
    """Linear Centered Kernel Alignment between X [N, D1] and Y [N, D2]."""
    X = X - X.mean(axis=0, keepdims=True)
    Y = Y - Y.mean(axis=0, keepdims=True)
    XtY = X.T @ Y
    XtX = X.T @ X
    YtY = Y.T @ Y
    num = np.sum(XtY ** 2)
    den = np.sqrt(np.sum(XtX ** 2) * np.sum(YtY ** 2)) + 1e-12
    return float(num / den)


def procrustes_metrics(X, Y):
    """
    Computes Orthogonal Procrustes alignment between centered, Frobenius-normalized X and Y:
      - procrustes_sim: <X_n @ R, Y_n>_F in [0, 1]
      - unexplained_var: 1 - procrustes_sim^2 in [0, 1] (unique non-rotatable variance)
    """
    Xc = X - X.mean(axis=0, keepdims=True)
    Yc = Y - Y.mean(axis=0, keepdims=True)
    Xn = Xc / (np.linalg.norm(Xc, "fro") + 1e-12)
    Yn = Yc / (np.linalg.norm(Yc, "fro") + 1e-12)
    R, scale = orthogonal_procrustes(Xn, Yn)
    proc_sim = float(np.clip(scale, 0.0, 1.0))
    unexplained_var = float(1.0 - proc_sim ** 2)
    return proc_sim, unexplained_var


def load_merged_3llm_dataframe():
    df_pt1 = pd.read_csv(PT1_CSV)
    df_pt1.columns = df_pt1.columns.str.strip()
    df_pt1 = df_pt1[["image_name", "prompt", "gt_score", "clean_desc", "gen_answer"]].drop_duplicates("image_name")

    df_llama = pd.read_csv(LLAMA_CSV, on_bad_lines="skip")
    df_llama.columns = df_llama.columns.str.strip()
    df_llama = df_llama.drop_duplicates("image_name")

    df_q1 = pd.read_csv(QWEN1_CSV, on_bad_lines="skip")
    df_q1.columns = df_q1.columns.str.strip()
    df_q2 = pd.read_csv(QWEN2_CSV, on_bad_lines="skip").rename(columns={"image_file": "image_name"})
    df_q2.columns = df_q2.columns.str.strip()
    df_qwen = pd.concat([df_q1, df_q2], ignore_index=True).drop_duplicates("image_name")

    # Rename aspect columns for LLaMA and Qwen
    llama_cols = {"image_name": "image_name"}
    qwen_cols = {"image_name": "image_name"}
    for short, col in ASPECTS:
        llama_cols[col] = f"llama_{short}"
        qwen_cols[col] = f"qwen_{short}"

    df_l_sub = df_llama[list(llama_cols.keys())].rename(columns=llama_cols)
    df_q_sub = df_qwen[list(qwen_cols.keys())].rename(columns=qwen_cols)

    df = df_pt1.merge(df_l_sub, on="image_name", how="inner").merge(df_q_sub, on="image_name", how="inner")
    # Filter valid non-empty descriptions
    mask = pd.Series(True, index=df.index)
    for short, _ in ASPECTS:
        mask &= df[f"llama_{short}"].notna() & (df[f"llama_{short}"].astype(str).str.len() > 5)
        mask &= df[f"qwen_{short}"].notna() & (df[f"qwen_{short}"].astype(str).str.len() > 5)
    mask &= df["clean_desc"].notna() & (df["clean_desc"].astype(str).str.len() > 5)
    df = df[mask].reset_index(drop=True)

    # Also build holistic concatenated 4-aspect text for LLaMA and Qwen
    df["llama_holistic"] = (
        "Technical Quality: " + df["llama_technical"].astype(str) + " "
        "Aesthetics: " + df["llama_aesthetics"].astype(str) + " "
        "Naturalness: " + df["llama_naturalness"].astype(str) + " "
        "Generated Defects: " + df["llama_defects"].astype(str)
    )
    df["qwen_holistic"] = (
        "Technical Quality: " + df["qwen_technical"].astype(str) + " "
        "Aesthetics: " + df["qwen_aesthetics"].astype(str) + " "
        "Naturalness: " + df["qwen_naturalness"].astype(str) + " "
        "Generated Defects: " + df["qwen_defects"].astype(str)
    )
    df["pt1_holistic"] = df["clean_desc"].astype(str)
    return df


def extract_all_evaclip_embeddings(df):
    if os.path.exists(CACHE_PT):
        print(f"Loading cached 1024D EVA-CLIP embeddings from {CACHE_PT}...")
        cache = torch.load(CACHE_PT, map_location="cpu")
        if len(cache.get("mos", [])) == len(df):
            return cache

    print(f"Extracting 1024D EVA01-g-14 text embeddings for {len(df)} images across 3 LLMs...")
    clip_model, _, _ = open_clip.create_model_and_transforms("EVA01-g-14", pretrained="laion400m_s11b_b41k")
    clip_model = clip_model.to(DEVICE).eval()
    tokenizer = open_clip.get_tokenizer("EVA01-g-14")

    def encode_col(texts):
        out_list = []
        bs = 128
        for i in range(0, len(texts), bs):
            batch_t = texts[i : i + bs]
            toks = tokenizer(batch_t).to(DEVICE)
            with torch.no_grad():
                feats = clip_model.encode_text(toks).float()
                feats = F.normalize(feats, dim=-1)
            out_list.append(feats.cpu())
        return torch.cat(out_list, dim=0)

    cache = {
        "image_names": df["image_name"].astype(str).tolist(),
        "mos": torch.tensor(df["gt_score"].values, dtype=torch.float32),
    }

    for short, _ in ASPECTS:
        print(f"  Encoding aspect [{short}] for Qwen3-VL-8B & LLaMA-3.2-11B...")
        cache[f"qwen_{short}"] = encode_col(df[f"qwen_{short}"].astype(str).tolist())
        cache[f"llama_{short}"] = encode_col(df[f"llama_{short}"].astype(str).tolist())

    print("  Encoding holistic descriptions for Qwen3-VL-8B, LLaMA-3.2-11B, and PT1 VLM...")
    cache["qwen_holistic"] = encode_col(df["qwen_holistic"].astype(str).tolist())
    cache["llama_holistic"] = encode_col(df["llama_holistic"].astype(str).tolist())
    cache["pt1_holistic"] = encode_col(df["pt1_holistic"].astype(str).tolist())

    torch.save(cache, CACHE_PT)
    del clip_model
    torch.cuda.empty_cache()
    print(f"Saved 1024D cache to {CACHE_PT}")
    return cache


def train_supervised_ae50(X_train, y_train, X_test, y_test, epochs=60, lr=2e-3, mos_weight=2.0):
    """
    Trains SupervisedLinearAE50 (1024 -> 50 -> 1024 + 50 -> 1 MOS) on (X_train, y_train)
    initialized with top-50 SVD principal components for deterministic, high-fidelity 50D subspaces.
    """
    model = SupervisedLinearAE50(in_dim=X_train.shape[1], bottleneck_dim=50).to(DEVICE)
    with torch.no_grad():
        X_mean = X_train.mean(dim=0).to(DEVICE)
        Xc = X_train.to(DEVICE) - X_mean.unsqueeze(0)
        _, _, Vh = torch.linalg.svd(Xc, full_matrices=False)
        V50 = Vh[:50, :]  # [50, 1024]
        model.encoder.weight.copy_(V50)
        model.encoder.bias.copy_(-V50 @ X_mean)
        model.decoder.weight.copy_(V50.T)
        model.decoder.bias.copy_(X_mean)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    ds = TensorDataset(X_train, y_train)
    loader = DataLoader(ds, batch_size=128, shuffle=True)

    model.train()
    for _ in range(epochs):
        for bx, by in loader:
            bx, by = bx.to(DEVICE), by.to(DEVICE)
            opt.zero_grad()
            z, x_hat, mos_hat = model(bx)
            loss_rec = F.mse_loss(x_hat, bx) + 0.1 * (1.0 - F.cosine_similarity(x_hat, bx, dim=-1)).mean()
            loss_mos = F.mse_loss(mos_hat, by)
            loss = loss_rec + mos_weight * loss_mos
            loss.backward()
            opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        z_tr, xhat_tr, mhat_tr = model(X_train.to(DEVICE))
        z_te, xhat_te, mhat_te = model(X_test.to(DEVICE))
        rec_mse = float(F.mse_loss(xhat_te, X_test.to(DEVICE)).item())
        rec_cos = float(F.cosine_similarity(xhat_te, X_test.to(DEVICE), dim=-1).mean().item())

    sr, pl = compute_srcc_plcc(mhat_te.cpu().numpy(), y_test.numpy())
    return {
        "model": model,
        "z_train": z_tr.cpu().numpy(),
        "z_test": z_te.cpu().numpy(),
        "pred_train": mhat_tr.cpu().numpy(),
        "pred_test": mhat_te.cpu().numpy(),
        "rec_mse": rec_mse,
        "rec_cos": rec_cos,
        "srcc": sr,
        "plcc": pl,
    }


def ridge_mos_probe(Z_train, y_train, Z_test, y_test, alpha=10.0):
    """Closed-form Ridge Regression from concatenated 50D subspaces -> MOS."""
    N, D = Z_train.shape
    mean = Z_train.mean(axis=0, keepdims=True)
    std = Z_train.std(axis=0, keepdims=True) + 1e-6
    Xtr = (Z_train - mean) / std
    Xte = (Z_test - mean) / std
    Xtr_b = np.concatenate([Xtr, np.ones((Xtr.shape[0], 1))], axis=1)
    Xte_b = np.concatenate([Xte, np.ones((Xte.shape[0], 1))], axis=1)
    I = np.eye(D + 1)
    I[-1, -1] = 0.0
    w = np.linalg.solve(Xtr_b.T @ Xtr_b + alpha * I, Xtr_b.T @ y_train)
    pred_te = Xte_b @ w
    sr, pl = compute_srcc_plcc(pred_te, y_test)
    return pred_te, sr, pl


def main():
    df = load_merged_3llm_dataframe()
    N = len(df)
    print(f"Loaded {N} overlapping EvalMI images across Qwen3-VL-8B, LLaMA-3.2-11B, and PT1 VLM.")

    cache = extract_all_evaclip_embeddings(df)
    mos = cache["mos"]

    # Deterministic 80/20 Train/Test split (6,538 Train / 1,634 Test)
    perm = np.random.RandomState(SEED).permutation(N)
    n_tr = int(0.8 * N)
    tr_idx, te_idx = perm[:n_tr], perm[n_tr:]
    y_tr, y_te = mos[tr_idx], mos[te_idx]
    y_tr_np, y_te_np = y_tr.numpy(), y_te.numpy()
    print(f"Split: {len(tr_idx)} Train | {len(te_idx)} Held-Out Test")

    # ─────────────────────────────────────────────────────────────
    # PART 1: CANONICAL SHARED AE-50 PROJECTION (Pretrained Transforms)
    # ─────────────────────────────────────────────────────────────
    shared_z_te = {"qwen": {}, "llama": {}, "pt1": {}}
    shared_pred_te = {"qwen": {}, "llama": {}, "pt1": {}}
    shared_rec_cos = {"qwen": {}, "llama": {}, "pt1": {}}

    for short, _ in ASPECTS:
        ckpt = torch.load(os.path.join(LINEAR50_DIR, f"{short}_linear_autoencoder.pt"), map_location=DEVICE)
        ae = SupervisedLinearAE50().to(DEVICE)
        ae.load_state_dict(ckpt)
        ae.eval()
        for llm, key in [("qwen", f"qwen_{short}"), ("llama", f"llama_{short}"), ("pt1", "pt1_holistic")]:
            X_te = cache[key][te_idx].to(DEVICE)
            with torch.no_grad():
                z, x_hat, m_hat = ae(X_te)
                rcos = float(F.cosine_similarity(x_hat, X_te, dim=-1).mean().item())
            shared_z_te[llm][short] = z.cpu().numpy()
            shared_pred_te[llm][short] = m_hat.cpu().numpy()
            shared_rec_cos[llm][short] = rcos

    # ─────────────────────────────────────────────────────────────
    # PART 2: LLM-SPECIFIC SUPERVISED AE-50 (1024 -> 50 -> 1024 + 50 -> MOS)
    # ─────────────────────────────────────────────────────────────
    indiv_results = {}
    keys_to_train = []
    for short, _ in ASPECTS:
        keys_to_train.append((f"qwen_{short}", f"Qwen3-VL-8B [{short}]"))
        keys_to_train.append((f"llama_{short}", f"LLaMA-3.2-11B [{short}]"))
    keys_to_train.extend([
        ("qwen_holistic", "Qwen3-VL-8B [Holistic 4-Desc]"),
        ("llama_holistic", "LLaMA-3.2-11B [Holistic 4-Desc]"),
        ("pt1_holistic", "PT1 VLM [Holistic clean_desc]"),
    ])

    print("\nTraining Supervised AE-50 (1024 -> 50 -> 1024 + 50 -> MOS) for each LLM & aspect...")
    for key, label in keys_to_train:
        X = cache[key]
        res = train_supervised_ae50(X[tr_idx], y_tr, X[te_idx], y_te)
        indiv_results[key] = res
        print(
            f"  {label:32s} | 50->MOS SRCC={res['srcc']:.4f} PLCC={res['plcc']:.4f} | "
            f"50->1024 RecCos={res['rec_cos']:.4f} RecMSE={res['rec_mse']:.6f}"
        )

    # ─────────────────────────────────────────────────────────────
    # PART 3: MULTI-ASPECT (200D) & MULTI-LLM FUSION PROBES
    # ─────────────────────────────────────────────────────────────
    Z_qwen_4tr = np.concatenate([indiv_results[f"qwen_{s}"]["z_train"] for s, _ in ASPECTS], axis=1)
    Z_qwen_4te = np.concatenate([indiv_results[f"qwen_{s}"]["z_test"] for s, _ in ASPECTS], axis=1)
    Z_llama_4tr = np.concatenate([indiv_results[f"llama_{s}"]["z_train"] for s, _ in ASPECTS], axis=1)
    Z_llama_4te = np.concatenate([indiv_results[f"llama_{s}"]["z_test"] for s, _ in ASPECTS], axis=1)
    Z_pt1_tr = indiv_results["pt1_holistic"]["z_train"]
    Z_pt1_te = indiv_results["pt1_holistic"]["z_test"]

    fusions = [
        ("Qwen3-VL-8B (4-Aspect 200D)", Z_qwen_4tr, Z_qwen_4te),
        ("LLaMA-3.2-11B (4-Aspect 200D)", Z_llama_4tr, Z_llama_4te),
        ("PT1 VLM (Holistic 50D)", Z_pt1_tr, Z_pt1_te),
        ("Qwen3-VL-8B + LLaMA-3.2-11B (400D)", np.hstack([Z_qwen_4tr, Z_llama_4tr]), np.hstack([Z_qwen_4te, Z_llama_4te])),
        ("Qwen3-VL-8B + PT1 VLM (250D)", np.hstack([Z_qwen_4tr, Z_pt1_tr]), np.hstack([Z_qwen_4te, Z_pt1_te])),
        ("LLaMA-3.2-11B + PT1 VLM (250D)", np.hstack([Z_llama_4tr, Z_pt1_tr]), np.hstack([Z_llama_4te, Z_pt1_te])),
        ("★ ALL 3 LLMs Combined (Qwen + LLaMA + PT1, 450D)", np.hstack([Z_qwen_4tr, Z_llama_4tr, Z_pt1_tr]), np.hstack([Z_qwen_4te, Z_llama_4te, Z_pt1_te])),
    ]

    print("\n" + "=" * 95)
    print("MULTI-ASPECT & MULTI-LLM FUSION (50D SUBSPACE -> MOS ON 1,634 HELD-OUT TEST IMAGES)")
    print("=" * 95)
    fusion_summary = {}
    fusion_preds = {}
    for name, Ztr, Zte in fusions:
        pred_f, sr_f, pl_f = ridge_mos_probe(Ztr, y_tr_np, Zte, y_te_np)
        fusion_summary[name] = {"srcc": round(sr_f, 4), "plcc": round(pl_f, 4), "dim": int(Ztr.shape[1])}
        fusion_preds[name] = pred_f
        print(f"  {name:50s} | SRCC = {sr_f:.4f} | PLCC = {pl_f:.4f}")

    # ─────────────────────────────────────────────────────────────
    # PART 4: CROSS-LLM EMBEDDING SPACE DIVERGENCE ANALYSIS
    # ─────────────────────────────────────────────────────────────
    print("\n" + "=" * 95)
    print("CROSS-LLM DIVERGENCE PER QUALITY ASPECT (1024D EVA-CLIP & 50D AE-50 SUBSPACES)")
    print("=" * 95)
    div_rows = []
    for short, full_name in ASPECTS:
        # 1. Raw 1024D cosine similarity between Qwen and LLaMA on same image
        x_q = cache[f"qwen_{short}"][te_idx].numpy()
        x_l = cache[f"llama_{short}"][te_idx].numpy()
        cos_1024_ql = float(np.mean(np.sum(x_q * x_l, axis=1)))

        # 2. Shared canonical 50D space cosine similarity
        zq_sh = shared_z_te["qwen"][short]
        zl_sh = shared_z_te["llama"][short]
        zp_sh = shared_z_te["pt1"][short]
        zq_sh_n = zq_sh / (np.linalg.norm(zq_sh, axis=1, keepdims=True) + 1e-12)
        zl_sh_n = zl_sh / (np.linalg.norm(zl_sh, axis=1, keepdims=True) + 1e-12)
        zp_sh_n = zp_sh / (np.linalg.norm(zp_sh, axis=1, keepdims=True) + 1e-12)

        cos_50_ql = float(np.mean(np.sum(zq_sh_n * zl_sh_n, axis=1)))
        cos_50_qp = float(np.mean(np.sum(zq_sh_n * zp_sh_n, axis=1)))
        cos_50_lp = float(np.mean(np.sum(zl_sh_n * zp_sh_n, axis=1)))

        # 3. Individual trained 50D space CKA & Procrustes residual
        zq_ind = indiv_results[f"qwen_{short}"]["z_test"]
        zl_ind = indiv_results[f"llama_{short}"]["z_test"]
        zp_ind = indiv_results["pt1_holistic"]["z_test"]

        cka_ql = linear_cka(zq_ind, zl_ind)
        cka_qp = linear_cka(zq_ind, zp_ind)
        cka_lp = linear_cka(zl_ind, zp_ind)

        proc_cos_ql, proc_res_ql = procrustes_metrics(zq_ind, zl_ind)
        proc_cos_qp, proc_res_qp = procrustes_metrics(zq_ind, zp_ind)
        proc_cos_lp, proc_res_lp = procrustes_metrics(zl_ind, zp_ind)

        # 4. MOS Prediction Rank Agreement & Error Correlation
        pq = indiv_results[f"qwen_{short}"]["pred_test"]
        pl_pred = indiv_results[f"llama_{short}"]["pred_test"]
        pp = indiv_results["pt1_holistic"]["pred_test"]
        pred_srcc_ql, _ = compute_srcc_plcc(pq, pl_pred)
        err_corr_ql = float(np.corrcoef(pq - y_te_np, pl_pred - y_te_np)[0, 1])

        # 2-LLM fusion on just this single aspect (100D)
        _, sr_2llm_asp, pl_2llm_asp = ridge_mos_probe(
            np.hstack([indiv_results[f"qwen_{short}"]["z_train"], indiv_results[f"llama_{short}"]["z_train"]]),
            y_tr_np,
            np.hstack([zq_ind, zl_ind]),
            y_te_np,
        )

        row = {
            "aspect": full_name,
            "short": short,
            "qwen_srcc": round(indiv_results[f"qwen_{short}"]["srcc"], 4),
            "llama_srcc": round(indiv_results[f"llama_{short}"]["srcc"], 4),
            "fused_qwen_llama_srcc": round(sr_2llm_asp, 4),
            "qwen_rec_cos": round(indiv_results[f"qwen_{short}"]["rec_cos"], 4),
            "llama_rec_cos": round(indiv_results[f"llama_{short}"]["rec_cos"], 4),
            "cos_1024_qwen_llama": round(cos_1024_ql, 4),
            "cos_shared50_qwen_llama": round(cos_50_ql, 4),
            "cos_shared50_qwen_pt1": round(cos_50_qp, 4),
            "cos_shared50_llama_pt1": round(cos_50_lp, 4),
            "cka_50_qwen_llama": round(cka_ql, 4),
            "cka_50_qwen_pt1": round(cka_qp, 4),
            "cka_50_llama_pt1": round(cka_lp, 4),
            "procrustes_unexplained_qwen_llama": round(proc_res_ql, 4),
            "procrustes_unexplained_qwen_pt1": round(proc_res_qp, 4),
            "procrustes_unexplained_llama_pt1": round(proc_res_lp, 4),
            "pred_mos_srcc_qwen_llama": round(pred_srcc_ql, 4),
            "error_corr_qwen_llama": round(err_corr_ql, 4),
        }
        div_rows.append(row)
        print(
            f"  [{full_name:17s}] Qwen SRCC={row['qwen_srcc']:.4f} | LLaMA SRCC={row['llama_srcc']:.4f} | "
            f"Fused={row['fused_qwen_llama_srcc']:.4f} || "
            f"Cos(1024D)={cos_1024_ql:.4f} | Cos(AE50)={cos_50_ql:.4f} | CKA={cka_ql:.4f} | "
            f"Procrustes Unexplained={proc_res_ql*100:.1f}%"
        )

    # Holistic 3-way comparison
    zh_q = indiv_results["qwen_holistic"]["z_test"]
    zh_l = indiv_results["llama_holistic"]["z_test"]
    zh_p = indiv_results["pt1_holistic"]["z_test"]
    holistic_div = {
        "cka_qwen_llama": round(linear_cka(zh_q, zh_l), 4),
        "cka_qwen_pt1": round(linear_cka(zh_q, zh_p), 4),
        "cka_llama_pt1": round(linear_cka(zh_l, zh_p), 4),
        "procrustes_unexplained_qwen_llama": round(procrustes_metrics(zh_q, zh_l)[1], 4),
        "procrustes_unexplained_qwen_pt1": round(procrustes_metrics(zh_q, zh_p)[1], 4),
        "procrustes_unexplained_llama_pt1": round(procrustes_metrics(zh_l, zh_p)[1], 4),
    }
    print("\nHolistic 50D Subspace Pairwise CKA & Procrustes Unexplained Variance:")
    print(" ", holistic_div)

    # ─────────────────────────────────────────────────────────────
    # PART 5: GENERATE 4-PANEL DIAGNOSTIC FIGURE
    # ─────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(2, 2, figsize=(16, 11), dpi=160)

    # Panel A: Per-Aspect & Holistic 50D -> MOS SRCC across LLMs & Fusions
    ax = axes[0, 0]
    cats = ["Technical", "Aesthetics", "Naturalness", "Defects", "4-Aspect\nConcat (200D)"]
    q_vals = [indiv_results[f"qwen_{s}"]["srcc"] for s, _ in ASPECTS] + [fusion_summary["Qwen3-VL-8B (4-Aspect 200D)"]["srcc"]]
    l_vals = [indiv_results[f"llama_{s}"]["srcc"] for s, _ in ASPECTS] + [fusion_summary["LLaMA-3.2-11B (4-Aspect 200D)"]["srcc"]]
    f_vals = [r["fused_qwen_llama_srcc"] for r in div_rows] + [fusion_summary["Qwen3-VL-8B + LLaMA-3.2-11B (400D)"]["srcc"]]
    x = np.arange(len(cats))
    w = 0.25
    b1 = ax.bar(x - w, q_vals, w, label="Qwen3-VL-8B (50D)", color="#2563eb")
    b2 = ax.bar(x, l_vals, w, label="LLaMA-3.2-11B (50D)", color="#ea580c")
    b3 = ax.bar(x + w, f_vals, w, label="Qwen + LLaMA Fused", color="#16a34a")
    ax.axhline(indiv_results["pt1_holistic"]["srcc"], color="#7c3aed", linestyle="--", linewidth=1.8,
               label=f"PT1 VLM Holistic 50D ({indiv_results['pt1_holistic']['srcc']:.4f})")
    ax.axhline(fusion_summary["★ ALL 3 LLMs Combined (Qwen + LLaMA + PT1, 450D)"]["srcc"], color="#dc2626", linestyle="-.", linewidth=2.0,
               label=f"★ All 3 LLMs Combined ({fusion_summary['★ ALL 3 LLMs Combined (Qwen + LLaMA + PT1, 450D)']['srcc']:.4f})")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontweight="bold")
    ax.set_ylim(0.20, 0.68)
    ax.set_ylabel(f"Held-Out Test SRCC (N={len(te_idx)})", fontweight="bold")
    ax.set_title("A. Supervised AE-50 -> MOS Predictive Power & Multi-LLM Synergy", fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper left", fontsize=8.5)

    # Panel B: Cross-LLM Divergence Metrics per Aspect
    ax = axes[0, 1]
    asp_labels = [r["aspect"] for r in div_rows]
    xa = np.arange(len(asp_labels))
    c_shared = [r["cos_shared50_qwen_llama"] for r in div_rows]
    cka_v = [r["cka_50_qwen_llama"] for r in div_rows]
    proc_u = [r["procrustes_unexplained_qwen_llama"] for r in div_rows]
    ax.bar(xa - w, c_shared, w, label="Shared AE-50 Cosine Sim (Qwen vs LLaMA)", color="#0284c7")
    ax.bar(xa, cka_v, w, label="Linear CKA Similarity (50D Subspace)", color="#8b5cf6")
    ax.bar(xa + w, proc_u, w, label="Procrustes Unexplained Variance (Unique Info)", color="#e11d48")
    ax.set_xticks(xa)
    ax.set_xticklabels(asp_labels, fontweight="bold")
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Score / Ratio", fontweight="bold")
    ax.set_title("B. Cross-LLM Subspace Alignment vs. Unique Information (Qwen vs LLaMA)", fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper right", fontsize=8.5)

    # Panel C: 3x3 Pairwise CKA Matrix on Holistic 50D Subspaces + 4 Aspects
    ax = axes[1, 0]
    labels_9 = [
        "Qwen:Tech", "Qwen:Aest", "Qwen:Nat", "Qwen:Def",
        "LLaMA:Tech", "LLaMA:Aest", "LLaMA:Nat", "LLaMA:Def",
        "PT1:Holistic"
    ]
    keys_9 = [
        "qwen_technical", "qwen_aesthetics", "qwen_naturalness", "qwen_defects",
        "llama_technical", "llama_aesthetics", "llama_naturalness", "llama_defects",
        "pt1_holistic"
    ]
    cka_mat = np.zeros((9, 9))
    for i in range(9):
        for j in range(9):
            if i <= j:
                val = linear_cka(indiv_results[keys_9[i]]["z_test"], indiv_results[keys_9[j]]["z_test"])
                cka_mat[i, j] = cka_mat[j, i] = val
    im = ax.imshow(cka_mat, cmap="viridis", vmin=0.15, vmax=1.0)
    ax.set_xticks(range(9))
    ax.set_yticks(range(9))
    ax.set_xticklabels(labels_9, rotation=35, ha="right", fontsize=8.5, fontweight="bold")
    ax.set_yticklabels(labels_9, fontsize=8.5, fontweight="bold")
    for i in range(9):
        for j in range(9):
            ax.text(j, i, f"{cka_mat[i, j]:.2f}", ha="center", va="center",
                    color="white" if cka_mat[i, j] < 0.60 else "black", fontsize=7.5)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title("C. Pairwise Linear CKA Across All 9 (LLM × Aspect) 50D Subspaces", fontweight="bold")

    # Panel D: Shared Canonical 50D PCA Projection (Qwen vs LLaMA vs PT1 Centroids & Spread)
    ax = axes[1, 1]
    Zq_all = np.mean([shared_z_te["qwen"][s] for s, _ in ASPECTS], axis=0)
    Zl_all = np.mean([shared_z_te["llama"][s] for s, _ in ASPECTS], axis=0)
    Zp_all = np.mean([shared_z_te["pt1"][s] for s, _ in ASPECTS], axis=0)
    Z_stack = np.vstack([Zq_all, Zl_all, Zp_all])
    Zc = Z_stack - Z_stack.mean(axis=0, keepdims=True)
    _, _, Vt = np.linalg.svd(Zc, full_matrices=False)
    P2 = Zc @ Vt[:2].T
    M = len(te_idx)
    p_q, p_l, p_p = P2[:M], P2[M:2*M], P2[2*M:]
    ax.scatter(p_q[:, 0], p_q[:, 1], s=8, alpha=0.25, color="#2563eb", label="Qwen3-VL-8B (Shared AE-50)")
    ax.scatter(p_l[:, 0], p_l[:, 1], s=8, alpha=0.25, color="#ea580c", label="LLaMA-3.2-11B (Shared AE-50)")
    ax.scatter(p_p[:, 0], p_p[:, 1], s=8, alpha=0.25, color="#7c3aed", label="PT1 VLM (Shared AE-50)")
    # Plot centroids
    for pts, col, nm in [(p_q, "#1d4ed8", "Qwen Centroid"), (p_l, "#c2410c", "LLaMA Centroid"), (p_p, "#6d28d9", "PT1 Centroid")]:
        c = pts.mean(axis=0)
        ax.scatter([c[0]], [c[1]], s=160, marker="X", color=col, edgecolor="white", linewidth=1.5, zorder=5, label=nm)
    ax.set_xlabel("Canonical AE-50 PC1", fontweight="bold")
    ax.set_ylabel("Canonical AE-50 PC2", fontweight="bold")
    ax.set_title("D. Canonical 50D AE-50 Manifold Shift Across the 3 VLM Teachers", fontweight="bold")
    ax.grid(alpha=0.3)
    ax.legend(loc="best", fontsize=8)

    plt.suptitle(
        "3-LLM Supervised AE-50 (1024 -> 50 -> 1024 + 50 -> MOS) Embedding Space & Divergence Analysis (8,172 EvalMI Images)",
        fontsize=13, fontweight="bold", y=0.99
    )
    plt.tight_layout(rect=[0, 0, 1, 0.965])
    os.makedirs(os.path.dirname(OUT_PLOT), exist_ok=True)
    plt.savefig(OUT_PLOT, bbox_inches="tight")
    print(f"\nSaved 4-panel plot to {OUT_PLOT}")

    out_data = {
        "n_total": N,
        "n_train": len(tr_idx),
        "n_test": len(te_idx),
        "individual_ae50": {
            k: {kk: vv for kk, vv in v.items() if kk not in ("model", "z_train", "z_test", "pred_train", "pred_test")}
            for k, v in indiv_results.items()
        },
        "fusions": fusion_summary,
        "aspect_divergence": div_rows,
        "holistic_divergence": holistic_div,
    }
    with open(OUT_JSON, "w") as f:
        json.dump(out_data, f, indent=2)
    print(f"Saved full JSON report to {OUT_JSON}")


if __name__ == "__main__":
    main()
