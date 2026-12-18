#!/usr/bin/env python3
"""
Cluster analysis of 4-category EVA-CLIP description embeddings.
For each category: PCA→100, KMeans k=3..10, UMAP→2D, plot clusters.
"""

import os, sys, torch, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

EMBEDDINGS_PT = "/home/ovais/xaigd_work/evalmi_10_samples/evalmi_20k_4desc_evaclip_embeddings.pt"
OUT_DIR = "/home/ovais/QFormer_IQA_TTA/training/pretrain/4desc_variants/cluster_plots"
os.makedirs(OUT_DIR, exist_ok=True)

CATEGORIES = ["Technical", "Aesthetics", "Naturalness", "Defects"]

print("Loading embeddings...")
emb_dict = torch.load(EMBEDDINGS_PT, map_location="cpu")
N = len(emb_dict)
print(f"  {N} images loaded")

# Stack into [N, 4, 1024]
keys = list(emb_dict.keys())
all_embs = torch.stack([emb_dict[k] for k in keys]).numpy()  # [N, 4, 1024]

for cat_idx, cat_name in enumerate(CATEGORIES):
    print(f"\n{'='*60}")
    print(f"  Category: {cat_name} (index {cat_idx})")
    print(f"{'='*60}")

    X = all_embs[:, cat_idx, :]  # [N, 1024]

    # PCA → 100
    print(f"  PCA 1024 → 100...")
    pca = PCA(n_components=100, random_state=42)
    X_pca = pca.fit_transform(X)
    print(f"  Explained variance (100 PCs): {pca.explained_variance_ratio_.sum():.4f}")

    # UMAP → 2D (from PCA space)
    print(f"  UMAP 100 → 2...")
    try:
        import umap
    except ImportError:
        print("  Installing umap-learn...")
        os.system(f"{sys.executable} -m pip install umap-learn -q")
        import umap
    reducer = umap.UMAP(n_components=2, random_state=42, n_neighbors=15, min_dist=0.1)
    X_umap = reducer.fit_transform(X_pca)

    # KMeans k=3..10, track silhouette
    silhouettes = {}
    labels_dict = {}
    for k in range(3, 11):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X_pca)
        sil = silhouette_score(X_pca, labels)
        silhouettes[k] = sil
        labels_dict[k] = labels
        print(f"    k={k:2d}  silhouette={sil:.4f}")

    # ── Plot 1: Silhouette scores ──
    fig, ax = plt.subplots(figsize=(8, 4))
    ks = list(silhouettes.keys())
    sils = list(silhouettes.values())
    ax.bar(ks, sils, color="#6366f1", edgecolor="white", linewidth=0.5)
    ax.set_xlabel("Number of Clusters (k)")
    ax.set_ylabel("Silhouette Score")
    ax.set_title(f"{cat_name} — Silhouette Scores (PCA-100)")
    ax.set_xticks(ks)
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, f"{cat_name.lower()}_silhouette.png"), dpi=150)
    plt.close(fig)

    # ── Plot 2: UMAP scatter grid for each k ──
    n_ks = len(range(3, 11))
    cols = 4
    rows = 2
    fig, axes = plt.subplots(rows, cols, figsize=(20, 10))
    fig.suptitle(f"{cat_name} — UMAP Clusters (PCA-100 → UMAP-2)", fontsize=16, y=1.02)

    cmap = plt.cm.tab10

    for i, k in enumerate(range(3, 11)):
        ax = axes[i // cols, i % cols]
        labels = labels_dict[k]
        scatter = ax.scatter(X_umap[:, 0], X_umap[:, 1],
                             c=labels, cmap=cmap, s=3, alpha=0.5, edgecolors="none")
        ax.set_title(f"k={k}  (sil={silhouettes[k]:.3f})", fontsize=11)
        ax.set_xticks([]); ax.set_yticks([])

    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, f"{cat_name.lower()}_umap_clusters.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved plots to {OUT_DIR}/{cat_name.lower()}_*.png")

# ── Summary plot: best k per category ──
print(f"\n{'='*60}")
print("  Summary: Best k per category (highest silhouette)")
print(f"{'='*60}")

fig, axes = plt.subplots(1, 4, figsize=(24, 6))
for cat_idx, cat_name in enumerate(CATEGORIES):
    X = all_embs[:, cat_idx, :]
    pca = PCA(n_components=100, random_state=42)
    X_pca = pca.fit_transform(X)
    reducer = umap.UMAP(n_components=2, random_state=42, n_neighbors=15, min_dist=0.1)
    X_umap = reducer.fit_transform(X_pca)

    # Find best k
    best_k, best_sil = 3, -1
    for k in range(3, 11):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X_pca)
        sil = silhouette_score(X_pca, labels)
        if sil > best_sil:
            best_k, best_sil, best_labels = k, sil, labels

    ax = axes[cat_idx]
    ax.scatter(X_umap[:, 0], X_umap[:, 1], c=best_labels,
               cmap=plt.cm.tab10, s=5, alpha=0.6, edgecolors="none")
    ax.set_title(f"{cat_name}\nbest k={best_k} (sil={best_sil:.3f})", fontsize=13)
    ax.set_xticks([]); ax.set_yticks([])
    print(f"  {cat_name:15s} → best k={best_k}, silhouette={best_sil:.4f}")

plt.suptitle("EVA-CLIP Description Embeddings — Best Clusters per Category", fontsize=16, y=1.02)
plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "summary_best_clusters.png"), dpi=150, bbox_inches="tight")
plt.close(fig)

print(f"\n✓ All plots saved to {OUT_DIR}/")
