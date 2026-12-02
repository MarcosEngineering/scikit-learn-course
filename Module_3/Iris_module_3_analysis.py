# -*- coding: utf-8 -*-
"""
Created on Sun Nov 29 12:09:14 2026

@author: mcamp
"""

#%% 1. Load Iris and Split into Training / Testing Sets
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler, Normalizer
from sklearn.svm import SVC
from sklearn.decomposition import PCA, NMF
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.metrics import adjusted_rand_score, silhouette_score

iris = load_iris()
X = iris.data
y = iris.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, stratify=y, test_size=0.25, random_state=42
)

print(f"Iris shape: {X.shape} (150 flowers, 4 features)")

#%% 2. Preprocessing & Impact on a Supervised Model (Leak-Free Scaling)
scalers = {
    "Unscaled (Raw)": None,
    "StandardScaler": StandardScaler(),
    "MinMaxScaler":   MinMaxScaler(),
    "RobustScaler":   RobustScaler(),
    "Normalizer":     Normalizer(),
}

scaling_results = []

for name, scaler in scalers.items():
    if scaler is None:
        X_tr, X_te = X_train, X_test
    else:
        # CRITICAL RULE: fit ONLY on X_train, then transform X_test
        X_tr = scaler.fit_transform(X_train)
        X_te = scaler.transform(X_test)

    svm = SVC(C=1.0, random_state=42)
    svm.fit(X_tr, y_train)

    scaling_results.append({
        "Preprocessing": name,
        "SVM Train Acc": round(svm.score(X_tr, y_train), 4),
        "SVM Test Acc":  round(svm.score(X_te, y_test), 4),
    })

scaling_df = pd.DataFrame(scaling_results)
print("\n--- Impact of Preprocessing on Kernel SVM ---")
print(scaling_df.to_string(index=False))

#%% 3. Dimensionality Reduction: PCA, NMF, and t-SNE (4D -> 2D)
# StandardScaler for PCA and t-SNE
X_scaled = StandardScaler().fit_transform(X)

# MinMaxScaler for NMF (NMF requires strictly non-negative inputs >= 0)
X_minmax = MinMaxScaler().fit_transform(X)

# Apply the three 2D projections
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)
print(f"\nPCA Explained Variance Ratio: {np.round(pca.explained_variance_ratio_, 4)} "
      f"(Total: {pca.explained_variance_ratio_.sum():.2%})")

nmf = NMF(n_components=2, init="nndsvda", max_iter=1000, random_state=42)
X_nmf = nmf.fit_transform(X_minmax)

tsne = TSNE(n_components=2, perplexity=30, random_state=42)
X_tsne = tsne.fit_transform(X_scaled)

# Plot all three 2D projections side by side
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
projections = [
    ("PCA (Linear)", X_pca),
    ("NMF (Non-Negative)", X_nmf),
    ("t-SNE (Manifold)", X_tsne),
]

for ax, (title, X_2d) in zip(axes, projections):
    scatter = ax.scatter(X_2d[:, 0], X_2d[:, 1], c=y, cmap="viridis", s=50, alpha=0.85)
    ax.set_title(title, fontsize=12)
    ax.set_xlabel("Component 1")
    ax.set_ylabel("Component 2")
    ax.grid(True, alpha=0.3)

fig.suptitle("Iris Dataset — 2D Dimensionality Reduction (Colored by True Species)", fontsize=14)
plt.tight_layout()
plt.savefig("iris_dim_reduction.pdf", bbox_inches="tight")
print("Saved 'iris_dim_reduction.pdf'")
plt.show()

#%% 4. Clustering: k-Means, Agglomerative Clustering, and DBSCAN
# Run all three clustering algorithms on the scaled 4D data (no labels used!)
kmeans = KMeans(n_clusters=3, n_init=10, random_state=42)
labels_kmeans = kmeans.fit_predict(X_scaled)

agg = AgglomerativeClustering(n_clusters=3)
labels_agg = agg.fit_predict(X_scaled)

dbscan = DBSCAN(eps=0.6, min_samples=5)
labels_dbscan = dbscan.fit_predict(X_scaled)

# Visualize the discovered clusters in 2D PCA space vs. True Species
fig, axes = plt.subplots(1, 4, figsize=(18, 4.5))
cluster_sets = [
    ("True Species (Ground Truth)", y),
    ("k-Means (k=3)", labels_kmeans),
    ("Agglomerative (k=3)", labels_agg),
    ("DBSCAN (eps=0.6, -1=Noise)", labels_dbscan),
]

for ax, (title, labels) in zip(axes, cluster_sets):
    ax.scatter(X_pca[:, 0], X_pca[:, 1], c=labels, cmap="viridis", s=45, alpha=0.85)
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("PC 1")
    ax.set_ylabel("PC 2")
    ax.grid(True, alpha=0.3)

fig.suptitle("Iris Clustering Comparison (Projected onto 2D PCA Space)", fontsize=14)
plt.tight_layout()
plt.savefig("iris_clustering_comparison.pdf", bbox_inches="tight")
print("Saved 'iris_clustering_comparison.pdf'")
plt.show()

#%% 5. Evaluate Cluster Quality (ARI & Silhouette Score)
cluster_metrics = []

for name, labels in [
    ("k-Means (k=3)", labels_kmeans),
    ("Agglomerative (k=3)", labels_agg),
    ("DBSCAN (eps=0.6)", labels_dbscan),
]:
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = int(np.sum(labels == -1))
    ari = adjusted_rand_score(y, labels)
    sil = silhouette_score(X_scaled, labels) if n_clusters > 1 else np.nan

    cluster_metrics.append({
        "Algorithm": name,
        "Clusters Found": n_clusters,
        "Noise Points": n_noise,
        "Adjusted Rand Index (ARI)": round(ari, 4),
        "Silhouette Score": round(sil, 4),
    })

metrics_df = pd.DataFrame(cluster_metrics)
print("\n--- Clustering Evaluation Metrics ---")
print(metrics_df.to_string(index=False))

metrics_df.to_csv("iris_clustering_metrics.csv", index=False)
print("Saved 'iris_clustering_metrics.csv'")