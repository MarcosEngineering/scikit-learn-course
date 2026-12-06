# -*- coding: utf-8 -*-
"""
Created on Sun Dec  6 11:39:42 2026

@author: mcamp
"""

#%% 1. Load and inspect the Breast Cancer dataset
from collections import defaultdict
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.cluster import hierarchy
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr

from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.utils.fixes import parse_version

cancer = load_breast_cancer(as_frame=True)
X, y = cancer.data, cancer.target

print("Feature names:", list(cancer.feature_names))
print("Target classes:", cancer.target_names)  # 0 = malignant, 1 = benign
print("Data shape:", X.shape)                  # 569 samples, 30 features
print("First 3 samples (first 5 features):\n", X.iloc[:3, :5])

#%% 2. Split into training (75%) and test (25%) sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    stratify=y,
    test_size=0.25,
    random_state=42
)

print(f"Training samples: {X_train.shape[0]} | Testing samples: {X_test.shape[0]}")

#%% 3. Save training and testing samples to two CSV files
train_df = X_train.copy()
train_df["target"] = y_train
train_df["diagnosis"] = [cancer.target_names[i] for i in y_train]

test_df = X_test.copy()
test_df["target"] = y_test
test_df["diagnosis"] = [cancer.target_names[i] for i in y_test]

train_df.to_csv("cancer_train.csv", index=False)
test_df.to_csv("cancer_test.csv", index=False)
print("Saved 'cancer_train.csv' and 'cancer_test.csv' to your working directory.")

#%% 4. Visualize a subset of training features with a legend and save to PDF
selected_vis_features = list(cancer.feature_names[:5])
cmap = plt.cm.viridis

pd.plotting.scatter_matrix(
    train_df[selected_vis_features],
    c=y_train,
    cmap=cmap,
    figsize=(11, 11),
    marker="o",
    hist_kwds={"bins": 15},
    s=40,
    alpha=0.8
)

legend_elements = [
    Line2D([0], [0], marker="o", color="w", label="malignant",
           markerfacecolor=cmap(0.0), markersize=10),
    Line2D([0], [0], marker="o", color="w", label="benign",
           markerfacecolor=cmap(1.0), markersize=10),
]

fig = plt.gcf()
fig.suptitle("Breast Cancer Training Data — Pairwise Relationships (First 5 Features)", fontsize=14, y=0.96)
fig.legend(
    handles=legend_elements,
    loc="upper center",
    bbox_to_anchor=(0.5, 0.935),
    ncol=2,
    frameon=True,
    fontsize=11
)
plt.subplots_adjust(top=0.88)
fig.savefig("cancer_scatter_matrix.pdf", bbox_inches="tight")
plt.show()

#%% 5. Train a k-Nearest Neighbors (k-NN) baseline classifier
knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_train, y_train)

new_sample = pd.DataFrame([X_train.mean()], columns=X_train.columns)
prediction = knn.predict(new_sample)

print("k-NN predicted diagnosis (mean sample):", cancer.target_names[prediction[0]])
print(f"k-NN test set accuracy: {knn.score(X_test, y_test):.2%}")

#%% 6. Helper function for Permutation Importance plotting
def plot_permutation_importance(clf, X_data, y_data, ax):
    result = permutation_importance(clf, X_data, y_data, n_repeats=10, random_state=42, n_jobs=2)
    perm_sorted_idx = result.importances_mean.argsort()

    tick_labels_param = (
        "tick_labels"
        if parse_version(matplotlib.__version__) >= parse_version("3.9")
        else "labels"
    )
    tick_labels_dict = {tick_labels_param: X_data.columns[perm_sorted_idx]}

    orientation_dict = (
        {"orientation": "horizontal"}
        if parse_version(matplotlib.__version__) >= parse_version("3.10")
        else {"vert": False}
    )

    ax.boxplot(
        result.importances[perm_sorted_idx].T, **orientation_dict, **tick_labels_dict
    )
    ax.axvline(x=0, color="k", linestyle="--")
    return ax

#%% 7. Random Forest: Gini (MDI) vs. Permutation Importance on Multicollinear Features
clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_train, y_train)
print(f"\nRandom Forest baseline accuracy (all 30 features): {clf.score(X_test, y_test):.2%}")

mdi_importances = pd.Series(clf.feature_importances_, index=X_train.columns)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 8))
mdi_importances.sort_values().plot.barh(ax=ax1)
ax1.set_xlabel("Gini importance")
plot_permutation_importance(clf, X_train, y_train, ax2)
ax2.set_xlabel("Decrease in accuracy score")
fig.suptitle("Impurity-based vs. Permutation Importances on Multicollinear Features (Train Set)")
fig.tight_layout()
fig.savefig("cancer_mdi_vs_perm_train.pdf", bbox_inches="tight")
plt.show()

# Permutation importance on the test set (all 30 features)
fig, ax = plt.subplots(figsize=(7, 6))
plot_permutation_importance(clf, X_test, y_test, ax)
ax.set_title("Permutation Importances on Multicollinear Features\n(Test Set)")
ax.set_xlabel("Decrease in accuracy score")
fig.tight_layout()
fig.savefig("cancer_perm_test.pdf", bbox_inches="tight")
plt.show()

#%% 8. Handle Multicollinearity via Hierarchical Clustering (Spearman Correlation)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 8))
corr = spearmanr(X).correlation

# Ensure symmetry and unit diagonal
corr = (corr + corr.T) / 2
np.fill_diagonal(corr, 1)

# Convert correlation matrix to distance matrix and cluster with Ward's linkage
distance_matrix = 1 - np.abs(corr)
dist_linkage = hierarchy.ward(squareform(distance_matrix))
dendro = hierarchy.dendrogram(
    dist_linkage, labels=X.columns.to_list(), ax=ax1, leaf_rotation=90
)
dendro_idx = np.arange(0, len(dendro["ivl"]))

# Plot heatmap with explicit [-1, 1] scale and colorbar
im = ax2.imshow(
    corr[dendro["leaves"], :][:, dendro["leaves"]],
    cmap="coolwarm",   # Blue (-1) -> White (0) -> Red (+1)
    vmin=-1,
    vmax=1
)
ax2.set_xticks(dendro_idx)
ax2.set_yticks(dendro_idx)
ax2.set_xticklabels(dendro["ivl"], rotation="vertical")
ax2.set_yticklabels(dendro["ivl"])

cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
cbar.set_label("Spearman Rank Correlation (ρ)", rotation=270, labelpad=15)

fig.suptitle("Hierarchical Clustering & Spearman Correlation Heatmap")
fig.tight_layout()
fig.savefig("cancer_correlation_dendrogram.pdf", bbox_inches="tight")
plt.show()

#%% 9. Select One Feature per Cluster and Re-evaluate Random Forest
cluster_ids = hierarchy.fcluster(dist_linkage, 1, criterion="distance")
cluster_id_to_feature_ids = defaultdict(list)
for idx, cluster_id in enumerate(cluster_ids):
    cluster_id_to_feature_ids[cluster_id].append(idx)

selected_features = [v[0] for v in cluster_id_to_feature_ids.values()]
selected_features_names = X.columns[selected_features]
print(f"Selected {len(selected_features_names)} non-redundant features:", list(selected_features_names))

X_train_sel = X_train[selected_features_names]
X_test_sel = X_test[selected_features_names]

clf_sel = RandomForestClassifier(n_estimators=100, random_state=42)
clf_sel.fit(X_train_sel, y_train)
print(f"Random Forest accuracy with collinear features removed: {clf_sel.score(X_test_sel, y_test):.2%}")

fig, ax = plt.subplots(figsize=(7, 6))
plot_permutation_importance(clf_sel, X_test_sel, y_test, ax)
ax.set_title("Permutation Importances on Selected Subset of Features\n(Test Set)")
ax.set_xlabel("Decrease in accuracy score")
fig.tight_layout()
fig.savefig("cancer_perm_selected_test.pdf", bbox_inches="tight")
plt.show()

#%% 10. (Optional) Reload the saved CSV files in a future session
loaded_train = pd.read_csv("cancer_train.csv")
loaded_test = pd.read_csv("cancer_test.csv")

X_train_loaded = loaded_train.iloc[:, :30]
y_train_loaded = loaded_train["target"]

X_test_loaded = loaded_test.iloc[:, :30]
y_test_loaded = loaded_test["target"]

print("Reloaded shapes:", X_train_loaded.shape, X_test_loaded.shape)