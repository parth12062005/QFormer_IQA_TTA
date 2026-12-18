#!/home/ovais/miniconda/envs/qwen_vl/bin/python
"""
Option A: Extract CleanMetaNet Aspect Weights [W_Tech, W_Aes, W_Nat, W_Def]
for all 32,269 EvalMI-Train images, take Top-1,000 per W_k, and analyze prompt patterns.
"""

import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import re
import sys
import time
import json
from collections import Counter
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr, chi2_contingency
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.cluster import KMeans

sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/scratch")
from ablation_clean_384d_unshared_metanet import CleanMetaNet
from run_full_test_5seed_prompt_coherent_tta import LightweightL10OnlyMeanPoolQFormer

EVALMI_CSV = "/home/ovais/QFormer_IQA_TTA/Evalmi_new/evalmi_train_full_gen_responses_PT1.csv"
VIT32K_PT = "/home/ovais/QFormer_IQA_TTA/scratch/evalmi_train_full32k_vit_cache.pt"
QF_CKPT = "/home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/qformer_l10only_meanpool_seq.pth"
META_CKPT = "/home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42/metanet_clean_pureret_with_ycos_384d.pth"

CACHE_PT = "/home/ovais/QFormer_IQA_TTA/scratch/evalmi_32k_optionA_aspect_weights.pt"
OUT_DIR = "/home/ovais/QFormer_IQA_TTA/scratch/evalmi_32k_aspect_weights"
os.makedirs(OUT_DIR, exist_ok=True)

ASPECTS = ["Technical", "Aesthetics", "Naturalness", "Defects"]
W_COLS = ["w_Tech", "w_Aes", "w_Nat", "w_Def"]


def extract_all_32k_weights():
    df_csv = pd.read_csv(EVALMI_CSV)
    df_csv.columns = df_csv.columns.str.strip()
    df_csv["image_name"] = df_csv["image_name"].astype(str).str.strip()
    df_csv["prompt"] = df_csv["prompt"].fillna("").astype(str)
    df_csv["gt_score"] = df_csv["gt_score"].astype(float)

    if os.path.exists(CACHE_PT):
        print(f"[Cache] Loading precomputed Option A 32K weights from {CACHE_PT}...", flush=True)
        cached = torch.load(CACHE_PT, map_location="cpu", weights_only=False)
        if len(cached["image_names"]) == len(df_csv) and cached["image_names"] == df_csv["image_name"].tolist():
            return df_csv, cached
        print("[Cache] Name order mismatch; recomputing...", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Init] Device = {device}", flush=True)

    t0 = time.time()
    print(f"[Load] Reading 32K ViT cache {VIT32K_PT}...", flush=True)
    vit_cache = torch.load(VIT32K_PT, map_location="cpu", weights_only=False)
    vit_names = [str(x).strip() for x in vit_cache["image_names"]]
    img_embs_fp16 = vit_cache["img_embs_fp16"]

    # Align CSV rows strictly to ViT cache if order differs
    if vit_names != df_csv["image_name"].tolist():
        print("[Align] Re-indexing ViT embeddings to match CSV order...", flush=True)
        name_to_pos = {nm: i for i, nm in enumerate(vit_names)}
        order = [name_to_pos[nm] for nm in df_csv["image_name"].tolist()]
        img_embs_fp16 = img_embs_fp16[order]
    del vit_cache

    N = len(df_csv)
    prompts_all = df_csv["prompt"].tolist()

    print(f"[Model] Loading LightweightL10OnlyMeanPoolQFormer from {QF_CKPT}...", flush=True)
    model = LightweightL10OnlyMeanPoolQFormer(device=device, tap_deep=10).to(device)
    model.load_state_dict(torch.load(QF_CKPT, map_location=device, weights_only=False))
    model.eval()

    print(f"[Model] Loading CleanMetaNet from {META_CKPT}...", flush=True)
    meta_net = CleanMetaNet(use_shared=False, use_cos_in_gate=False, hidden_dim=128, dropout=0.15, temp=0.65).to(device)
    meta_net.load_state_dict(torch.load(META_CKPT, map_location=device, weights_only=False))
    meta_net.eval()

    print(f"[Extract] Encoding {N:,} prompts via Q-Former BERT CLS...", flush=True)
    with torch.no_grad():
        t_prompt_all, _, _ = model.encode_text_batch(prompts_all, batch_size=256)
        t_prompt_all = t_prompt_all.cpu()

    print(f"[Extract] Running Q-Former forward pass on {N:,} cached ViT embeddings...", flush=True)
    v_qformer_all = torch.zeros((N, 768), dtype=torch.float32)
    pred_zs_all = torch.zeros(N, dtype=torch.float32)

    batch_size = 128
    with torch.no_grad():
        for i0 in range(0, N, batch_size):
            i1 = min(i0 + batch_size, N)
            B = i1 - i0
            b_prompts = prompts_all[i0:i1]
            tok_p = model.model.tokenizer(
                b_prompts, return_tensors="pt", padding=True, truncation=True, max_length=128
            )
            q_atts = torch.ones((B, 32), dtype=torch.long)
            mm_mask = torch.cat([q_atts, tok_p.attention_mask], dim=1).to(device, non_blocking=True)
            input_ids = tok_p.input_ids.to(device, non_blocking=True)
            img_emb = img_embs_fp16[i0:i1].to(device, dtype=torch.float32, non_blocking=True)

            out = model.forward_cached_batch(img_emb, input_ids, mm_mask, need_l10=False, need_itc=False)
            pred_zs_all[i0:i1] = torch.nan_to_num(out["pred_mm"].float(), nan=0.5).cpu()
            v_qformer_all[i0:i1] = F.normalize(
                torch.nan_to_num(out["mm_mean"].float(), nan=0.0), dim=-1
            ).cpu()

            if (i0 // batch_size) % 50 == 0 or i1 == N:
                print(f"  Q-Former progress: {i1:,}/{N:,} ({time.time()-t0:.1f}s)", flush=True)

    print("[MetaNet] Scoring all 32,269 samples with CleanMetaNet...", flush=True)
    weights_all = torch.zeros((N, 4), dtype=torch.float32)
    logits_all = torch.zeros((N, 4), dtype=torch.float32)
    y_cos_all = torch.zeros(N, dtype=torch.float32)

    with torch.no_grad():
        for i0 in range(0, N, 1024):
            i1 = min(i0 + 1024, N)
            w, logits, _, _, _, y_cos = meta_net(
                t_prompt_all[i0:i1].to(device), v_qformer_all[i0:i1].to(device)
            )
            weights_all[i0:i1] = w.cpu()
            logits_all[i0:i1] = logits.cpu()
            y_cos_all[i0:i1] = y_cos.cpu()

    cached = {
        "image_names": df_csv["image_name"].tolist(),
        "t_prompt": t_prompt_all,
        "v_qformer": v_qformer_all,
        "pred_zs": pred_zs_all,
        "weights": weights_all,
        "logits": logits_all,
        "y_cos": y_cos_all,
    }
    torch.save(cached, CACHE_PT)
    print(f"[Saved Cache] {CACHE_PT} in {time.time()-t0:.1f}s", flush=True)
    return df_csv, cached


def df_to_md(df_in, index=False):
    d = df_in.reset_index() if index else df_in.copy()
    cols = [str(c) for c in d.columns]
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join([":---"] * len(cols)) + " |"]
    for _, row in d.iterrows():
        vals = [str(row[c]).replace("|", "\\|").replace("\n", " ") for c in d.columns]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def log_odds_dirichlet(counts_group, counts_bg, alpha_prior=0.01):
    """
    Monroe et al. (2008) Log-Odds Ratio with Informative Dirichlet Prior.
    Returns z-score per vocabulary term for `group` vs `bg`.
    """
    n_g = counts_group.sum()
    n_b = counts_bg.sum()
    vocab_total = counts_group + counts_bg
    alpha = alpha_prior * (vocab_total + 1e-9) / (vocab_total.sum() + 1e-9) * len(vocab_total)
    alpha_0 = alpha.sum()

    num_g = counts_group + alpha
    den_g = n_g + alpha_0 - num_g
    num_b = counts_bg + alpha
    den_b = n_b + alpha_0 - num_b

    delta = np.log(num_g / den_g) - np.log(num_b / den_b)
    var = 1.0 / num_g + 1.0 / num_b
    z = delta / np.sqrt(var)
    return z


def build_surface_features(prompts):
    rows = []
    # Regex category probes
    pats = {
        "has_photo_prefix": re.compile(r"^\s*(a|an)\s+(photo|photograph|picture|image)\s+of\b", re.I),
        "has_style_art": re.compile(r"\b(painting|illustration|drawing|sketch|digital art|concept art|anime|cartoon|watercolor|oil painting|3d|render|cgi|pixel art|collage|surreal|abstract|comic|sculpture|artwork)\b", re.I),
        "has_camera_tech": re.compile(r"\b(4k|8k|hd|uhd|hdr|bokeh|lens|mm|dslr|iso|aperture|macro|telephoto|wide[- ]angle|close[- ]up|sharp|ultra[- ]detailed|photorealistic|cinematic|studio lighting|high resolution|depth of field)\b", re.I),
        "has_human_portrait": re.compile(r"\b(person|people|man|woman|girl|boy|child|baby|face|portrait|headshot|eye|eyes|hand|hands|finger|fingers|hair|smile|smiling|lady|gentleman|athlete|player|bride|soldier|couple|crowd)\b", re.I),
        "has_animal": re.compile(r"\b(dog|cat|bird|horse|cow|sheep|elephant|bear|giraffe|zebra|lion|tiger|fish|butterfly|duck|chicken|animal|wildlife|puppy|kitten)\b", re.I),
        "has_nature_landscape": re.compile(r"\b(tree|trees|forest|mountain|mountains|ocean|sea|lake|river|sky|cloud|clouds|sunset|sunrise|sun|moon|beach|flower|flowers|grass|field|snow|rain|landscape|waterfall|valley)\b", re.I),
        "has_object_urban": re.compile(r"\b(car|bus|truck|train|airplane|bicycle|motorcycle|boat|street|road|building|house|room|kitchen|bedroom|bathroom|table|chair|bed|couch|sofa|bench|clock|vase|cup|bottle|bowl|plate|pizza|cake|food|phone|laptop|keyboard|book|sign|bridge|tower)\b", re.I),
        "has_text_ui": re.compile(r"\b(text|word|words|letter|letters|sign|logo|icon|banner|poster|label|font|written|quote|typography|chart|diagram|map|screen)\b", re.I),
        "has_counting": re.compile(r"\b(two|three|four|five|six|seven|eight|ten|several|many|multiple|pair of|group of|couple of|\d+)\b", re.I),
        "has_lighting_color": re.compile(r"\b(lighting|light|lights|shadow|shadows|glow|glowing|golden hour|neon|vibrant|colorful|pastel|monochrome|black and white|dark|bright|warm|cool|aesthetic)\b", re.I),
    }
    for p in prompts:
        s = str(p).strip()
        words = s.split()
        commas = s.count(",")
        periods = s.count(".")
        row = {
            "char_len": len(s),
            "word_count": len(words),
            "comma_count": commas,
            "period_count": periods,
            "avg_word_len": float(np.mean([len(w) for w in words])) if words else 0.0,
        }
        for k, pat in pats.items():
            row[k] = int(bool(pat.search(s)))
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    df_csv, cached = extract_all_32k_weights()

    W = cached["weights"].numpy()
    pred_zs = cached["pred_zs"].numpy()
    y_cos = cached["y_cos"].numpy()

    df = df_csv[["image_name", "prompt", "gt_score"]].copy()
    df["orig_idx"] = np.arange(len(df))
    df["generator"] = df["image_name"].apply(lambda x: str(x).split("/")[0] if "/" in str(x) else "unknown")
    df["pred_zs"] = pred_zs
    df["y_cos"] = y_cos
    for k, col in enumerate(W_COLS):
        df[col] = W[:, k]

    argmax_idx = np.argmax(W, axis=1)
    df["dominant_aspect"] = [ASPECTS[i] for i in argmax_idx]
    W_sorted = np.sort(W, axis=1)
    df["max_w"] = W_sorted[:, -1]
    df["second_w"] = W_sorted[:, -2]
    df["margin_top1_top2"] = W_sorted[:, -1] - W_sorted[:, -2]

    # Surface structural + semantic flags for all 32,269 prompts
    surf_df = build_surface_features(df["prompt"].tolist())
    df = pd.concat([df, surf_df], axis=1)

    full_csv_path = os.path.join(OUT_DIR, "evalmi_32k_all_aspect_weights.csv")
    df.to_csv(full_csv_path, index=False)
    print(f"[Saved Full 32K Table] {full_csv_path} ({len(df):,} rows)", flush=True)

    # Global stats
    print("\n=== GLOBAL 32,269 STATS ===", flush=True)
    for k, (aname, col) in enumerate(zip(ASPECTS, W_COLS)):
        vals = df[col].values
        r_mos, _ = pearsonr(vals, df["gt_score"].values)
        r_wc, _ = pearsonr(vals, df["word_count"].values)
        r_cc, _ = pearsonr(vals, df["comma_count"].values)
        dom_n = int((df["dominant_aspect"] == aname).sum())
        print(
            f"  {aname:<12}: mean={vals.mean():.4f} std={vals.std():.4f} "
            f"p50={np.median(vals):.4f} p95={np.percentile(vals,95):.4f} p99={np.percentile(vals,99):.4f} max={vals.max():.4f} "
            f"| argmax_n={dom_n:,} ({100*dom_n/len(df):.1f}%) | r_mos={r_mos:+.4f} r_words={r_wc:+.4f} r_commas={r_cc:+.4f}",
            flush=True,
        )

    # Top-1000 per W_k
    top1k_indices = {}
    top1k_dfs = {}
    for k, (aname, col) in enumerate(zip(ASPECTS, W_COLS)):
        sub = df.sort_values(col, ascending=False).head(1000).copy().reset_index(drop=True)
        sub.insert(0, "rank", np.arange(1, 1001))
        top1k_indices[aname] = set(sub["orig_idx"].tolist())
        top1k_dfs[aname] = sub
        out_p = os.path.join(OUT_DIR, f"top1000_{aname.lower()}.csv")
        sub.to_csv(out_p, index=False)
        print(
            f"[Top-1000 {aname:<12}] saved {out_p} | min_w={sub[col].min():.4f}, median_w={sub[col].median():.4f}, max_w={sub[col].max():.4f}, mean_MOS={sub['gt_score'].mean():.4f} (global={df['gt_score'].mean():.4f})",
            flush=True,
        )

    # Overlap matrix among the 4 Top-1000 sets
    overlap_mat = np.zeros((4, 4), dtype=int)
    for i, a1 in enumerate(ASPECTS):
        for j, a2 in enumerate(ASPECTS):
            overlap_mat[i, j] = len(top1k_indices[a1] & top1k_indices[a2])
    print("\n=== PAIRWISE OVERLAP MATRIX (TOP-1000 SETS) ===", flush=True)
    print(pd.DataFrame(overlap_mat, index=ASPECTS, columns=ASPECTS), flush=True)

    # N-gram Log-Odds Analysis (1-2 grams) across all 32,269 prompts
    vec = CountVectorizer(
        ngram_range=(1, 2),
        min_df=8,
        max_features=20000,
        lowercase=True,
        token_pattern=r"(?u)\b[a-zA-Z0-9][a-zA-Z0-9\-']+\b",
    )
    X_cnt = vec.fit_transform(df["prompt"].tolist())
    vocab = np.array(vec.get_feature_names_out())
    total_counts = np.asarray(X_cnt.sum(axis=0)).ravel()

    # Build TF-IDF for clustering inside each 1,000-image subset
    tfidf = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=3,
        max_df=0.75,
        stop_words="english",
        lowercase=True,
        token_pattern=r"(?u)\b[a-zA-Z0-9][a-zA-Z0-9\-']+\b",
    )
    X_tfidf_all = tfidf.fit_transform(df["prompt"].tolist())
    tfidf_vocab = np.array(tfidf.get_feature_names_out())

    gen_global_counts = df["generator"].value_counts()
    gen_global_pct = gen_global_counts / len(df)

    surface_cols = [
        "word_count", "char_len", "comma_count", "avg_word_len",
        "has_photo_prefix", "has_style_art", "has_camera_tech",
        "has_human_portrait", "has_animal", "has_nature_landscape",
        "has_object_urban", "has_text_ui", "has_counting", "has_lighting_color",
    ]
    global_surf_means = df[surface_cols].mean()

    report_lines = []
    report_lines.append("# EvalMI-32K CleanMetaNet Aspect Weights & Prompt Pattern Analysis (Option A)\n")
    report_lines.append(f"- **Dataset**: `{EVALMI_CSV}` (`{len(df):,}` images)\n")
    report_lines.append(f"- **Q-Former Checkpoint**: `{QF_CKPT}`\n")
    report_lines.append(f"- **CleanMetaNet Checkpoint**: `{META_CKPT}`\n")
    report_lines.append(f"- **Selection Rule**: Raw Top-1,000 images ranked by $W_k$ (`w_Tech`, `w_Aes`, `w_Nat`, `w_Def`)\n\n")

    report_lines.append("## 1. Global Aspect Weight Distribution & Correlations (N = 32,269)\n")
    report_lines.append("| Aspect | Mean | Std | Median | P95 | Max | Argmax Count | Global Corr w/ MOS | Global Corr w/ WordCount | Global Corr w/ Commas |\n")
    report_lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n")
    for aname, col in zip(ASPECTS, W_COLS):
        v = df[col].values
        r_m, _ = pearsonr(v, df["gt_score"].values)
        r_w, _ = pearsonr(v, df["word_count"].values)
        r_c, _ = pearsonr(v, df["comma_count"].values)
        dn = int((df["dominant_aspect"] == aname).sum())
        report_lines.append(
            f"| **{aname}** | {v.mean():.4f} | {v.std():.4f} | {np.median(v):.4f} | {np.percentile(v,95):.4f} | {v.max():.4f} | {dn:,} ({100*dn/len(df):.1f}%) | {r_m:+.4f} | {r_w:+.4f} | {r_c:+.4f} |\n"
        )

    report_lines.append("\n## 2. Overlap Matrix Across the Four Top-1,000 Sets\n")
    report_lines.append(df_to_md(pd.DataFrame(overlap_mat, index=ASPECTS, columns=ASPECTS), index=True) + "\n\n")

    # Summary comparison table across all 4 Top-1000 groups vs 32K background
    report_lines.append("## 3. Structural & Semantic Feature Comparison Across Top-1,000 Groups vs. 32K Mean\n")
    comp_rows = []
    for label, sub in [("32K_All", df)] + [(f"Top1K_{a}", top1k_dfs[a]) for a in ASPECTS]:
        row = {"Subset": label, "MOS_Mean": round(sub["gt_score"].mean(), 4), "PredZS_Mean": round(sub["pred_zs"].mean(), 4)}
        for sc in surface_cols:
            row[sc] = round(float(sub[sc].mean()), 3)
        comp_rows.append(row)
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(os.path.join(OUT_DIR, "surface_comparison_summary.csv"), index=False)
    report_lines.append(df_to_md(comp_df, index=False) + "\n\n")

    # Detailed per-aspect deep dive
    summary_json = {"global_n": len(df), "overlap_matrix": overlap_mat.tolist(), "aspects": {}}

    for k, (aname, col) in enumerate(zip(ASPECTS, W_COLS)):
        sub = top1k_dfs[aname]
        idx_arr = sub["orig_idx"].values
        mask_arr = np.zeros(len(df), dtype=bool)
        mask_arr[idx_arr] = True

        # Generator enrichment
        g_sub = sub["generator"].value_counts()
        gen_rows = []
        for gname, cnt_sub in g_sub.items():
            cnt_glob = int(gen_global_counts.get(gname, 0))
            pct_sub = cnt_sub / 1000.0
            pct_glob = float(gen_global_pct.get(gname, 1e-9))
            lift = pct_sub / pct_glob
            gen_rows.append({
                "generator": gname,
                "top1k_count": int(cnt_sub),
                "top1k_pct": round(100 * pct_sub, 2),
                "global_pct": round(100 * pct_glob, 2),
                "lift": round(lift, 2),
            })
        gen_df = pd.DataFrame(gen_rows).sort_values("lift", ascending=False)

        # Log-odds n-grams
        cnt_in = np.asarray(X_cnt[mask_arr].sum(axis=0)).ravel()
        cnt_bg = total_counts - cnt_in
        z_scores = log_odds_dirichlet(cnt_in, cnt_bg, alpha_prior=0.01)

        # Also frequency-filtered enrichment
        top_pos_order = np.argsort(-z_scores)
        top_ngrams = []
        for ti in top_pos_order:
            if cnt_in[ti] >= 8:
                top_ngrams.append({
                    "term": str(vocab[ti]),
                    "z_log_odds": round(float(z_scores[ti]), 2),
                    "in_1k_cnt": int(cnt_in[ti]),
                    "global_cnt": int(total_counts[ti]),
                    "lift": round(float((cnt_in[ti] / 1000.0) / (total_counts[ti] / len(df))), 2),
                })
            if len(top_ngrams) == 25:
                break

        top_neg_order = np.argsort(z_scores)
        depleted_ngrams = []
        for ti in top_neg_order:
            if total_counts[ti] >= 100:
                depleted_ngrams.append({
                    "term": str(vocab[ti]),
                    "z_log_odds": round(float(z_scores[ti]), 2),
                    "in_1k_cnt": int(cnt_in[ti]),
                    "global_cnt": int(total_counts[ti]),
                })
            if len(depleted_ngrams) == 10:
                break

        # Semantic clusters within Top-1000 via KMeans(n_clusters=6) on TF-IDF
        X_sub_tfidf = X_tfidf_all[idx_arr]
        km = KMeans(n_clusters=6, random_state=42, n_init=10)
        cl_labels = km.fit_predict(X_sub_tfidf)
        sub["cluster"] = cl_labels
        sub.to_csv(os.path.join(OUT_DIR, f"top1000_{aname.lower()}.csv"), index=False)

        clusters_info = []
        centers = km.cluster_centers_
        for cid in range(6):
            c_sub = sub[sub["cluster"] == cid]
            top_feat_idx = np.argsort(-centers[cid])[:8]
            keywords = [str(tfidf_vocab[fi]) for fi in top_feat_idx if centers[cid, fi] > 0]
            # Pick 3 representative highest-W_k prompts in this cluster
            reps = c_sub.sort_values(col, ascending=False).head(3)
            rep_list = [
                {
                    "rank": int(r["rank"]),
                    "w": round(float(r[col]), 4),
                    "mos": round(float(r["gt_score"]), 4),
                    "gen": str(r["generator"]),
                    "prompt": str(r["prompt"])[:220],
                }
                for _, r in reps.iterrows()
            ]
            clusters_info.append({
                "cluster_id": cid,
                "size": len(c_sub),
                "mean_w": round(float(c_sub[col].mean()), 4),
                "mean_mos": round(float(c_sub["gt_score"].mean()), 4),
                "mean_words": round(float(c_sub["word_count"].mean()), 1),
                "keywords": keywords,
                "examples": rep_list,
            })
        clusters_info.sort(key=lambda x: -x["size"])

        # Top 15 raw prompts
        top15 = [
            {
                "rank": int(r["rank"]),
                "image_name": str(r["image_name"]),
                "w_vec": [round(float(r[c]), 4) for c in W_COLS],
                "mos": round(float(r["gt_score"]), 4),
                "prompt": str(r["prompt"]),
            }
            for _, r in sub.head(15).iterrows()
        ]

        summary_json["aspects"][aname] = {
            "w_min": round(float(sub[col].min()), 4),
            "w_median": round(float(sub[col].median()), 4),
            "w_max": round(float(sub[col].max()), 4),
            "mean_mos": round(float(sub["gt_score"].mean()), 4),
            "mean_pred_zs": round(float(sub["pred_zs"].mean()), 4),
            "argmax_match_in_top1k": int((sub["dominant_aspect"] == aname).sum()),
            "top_generators": gen_rows[:8],
            "top_enriched_ngrams": top_ngrams,
            "top_depleted_ngrams": depleted_ngrams,
            "clusters": clusters_info,
            "top15": top15,
        }

        # Append markdown section
        report_lines.append(f"## 4.{k+1} {aname} Quality (`{col}` Top-1,000)\n")
        report_lines.append(
            f"- **Weight Range**: `[{sub[col].min():.4f}, {sub[col].max():.4f}]` (median `{sub[col].median():.4f}`, argmax == {aname}: `{(sub['dominant_aspect']==aname).sum()}/1000`)\n"
        )
        report_lines.append(
            f"- **MOS (`gt_score`)**: mean `{sub['gt_score'].mean():.4f}` vs global `{df['gt_score'].mean():.4f}` | **Word Count**: `{sub['word_count'].mean():.1f}` vs global `{global_surf_means['word_count']:.1f}` | **Commas**: `{sub['comma_count'].mean():.2f}` vs global `{global_surf_means['comma_count']:.2f}`\n\n"
        )
        report_lines.append("### Generator Distribution (Sorted by Lift)\n")
        report_lines.append(df_to_md(gen_df.head(10), index=False) + "\n\n")
        report_lines.append("### Top Enriched Prompt N-Grams (Dirichlet Log-Odds z-score, count >= 8)\n")
        report_lines.append(df_to_md(pd.DataFrame(top_ngrams[:20]), index=False) + "\n\n")
        report_lines.append("### Top Depleted Prompt N-Grams (Under-represented vs 32K)\n")
        report_lines.append(df_to_md(pd.DataFrame(depleted_ngrams[:8]), index=False) + "\n\n")
        report_lines.append("### 6 TF-IDF K-Means Prompt Clusters Within Top-1,000\n")
        for cl in clusters_info:
            report_lines.append(
                f"- **Cluster {cl['cluster_id']}** (`n={cl['size']}`, mean `{col}={cl['mean_w']:.4f}`, mean `MOS={cl['mean_mos']:.4f}`, mean words=`{cl['mean_words']}`): keywords = `{', '.join(cl['keywords'])}`\n"
            )
            for ex in cl["examples"]:
                p_clean = ex["prompt"].replace("\n", " ")
                report_lines.append(f"  - `[w={ex['w']:.4f}, MOS={ex['mos']:.3f}, {ex['gen']}]` {p_clean}\n")
        report_lines.append("\n### Top-10 Highest-Weight Prompts\n")
        for item in top15[:10]:
            p_clean = item["prompt"].replace("\n", " ")
            report_lines.append(
                f"{item['rank']}. `{item['w_vec']}` | MOS `{item['mos']:.4f}` | `{item['image_name']}` — \"{p_clean}\"\n"
            )
        report_lines.append("\n")

    with open(os.path.join(OUT_DIR, "prompt_pattern_summary.json"), "w") as f:
        json.dump(summary_json, f, indent=2)
    report_path = os.path.join(OUT_DIR, "prompt_pattern_report.md")
    with open(report_path, "w") as f:
        f.writelines(report_lines)
    print(f"\n[DONE] Wrote {report_path} and prompt_pattern_summary.json", flush=True)


if __name__ == "__main__":
    main()
