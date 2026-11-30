# -*- coding: utf-8 -*-
"""
Created on Sat Nov 28 16:12:24 2026

@author: mcamp
"""

#%% 1. Load and inspect the Wine dataset
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

wine = load_wine()

print("Feature names:", wine.feature_names)
print("Target classes:", wine.target_names)
print("Data shape:", wine.data.shape)        # 178 wines, 13 chemical measurements each
print("First 3 samples:\n", wine.data[:3])

#%% 2. Split into training (75%) and test (25%) sets
X_train, X_test, y_train, y_test = train_test_split(
    wine.data,
    wine.target,
    test_size=0.25,
    random_state=42
)

print(f"Training samples: {X_train.shape[0]} | Testing samples: {X_test.shape[0]}")

#%% 3. Save training and testing samples to two CSV files
train_df = pd.DataFrame(X_train, columns=wine.feature_names)
train_df["target"] = y_train
train_df["cultivar"] = [wine.target_names[i] for i in y_train]

test_df = pd.DataFrame(X_test, columns=wine.feature_names)
test_df["target"] = y_test
test_df["cultivar"] = [wine.target_names[i] for i in y_test]

train_df.to_csv("wine_train.csv", index=False)
test_df.to_csv("wine_test.csv", index=False)

print("Saved 'wine_train.csv' and 'wine_test.csv' to your working directory.")

#%% 4. Visualize 4 key features with a legend and save to PDF
# Plotting all 13 features creates a 13x13 grid; select 4 to keep it readable
# and highlight the huge axis-scale gap (e.g., proline vs. hue).
plot_features = ["alcohol", "flavanoids", "hue", "proline"]
cmap = plt.cm.viridis

pd.plotting.scatter_matrix(
    train_df[plot_features],
    c=y_train,
    cmap=cmap,
    figsize=(10, 10),
    marker="o",
    hist_kwds={"bins": 15},
    s=50,
    alpha=0.8
)

legend_elements = [
    Line2D([0], [0], marker="o", color="w", label=wine.target_names[0],
           markerfacecolor=cmap(0.0), markersize=10),
    Line2D([0], [0], marker="o", color="w", label=wine.target_names[1],
           markerfacecolor=cmap(0.5), markersize=10),
    Line2D([0], [0], marker="o", color="w", label=wine.target_names[2],
           markerfacecolor=cmap(1.0), markersize=10),
]

fig = plt.gcf()
fig.suptitle("Wine Training Data — Selected Pairwise Feature Relationships", fontsize=14, y=0.96)
fig.legend(
    handles=legend_elements,
    loc="upper center",
    bbox_to_anchor=(0.5, 0.935),
    ncol=3,
    frameon=True,
    fontsize=11
)

plt.subplots_adjust(top=0.88)

fig.savefig("wine_scatter_matrix.pdf", bbox_inches="tight")
print("Saved 'wine_scatter_matrix.pdf' to your working directory.")

plt.show()

#%% 5. Train an unscaled k-Nearest Neighbors (k-NN) classifier
knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_train, y_train)

#%% 6. Make a prediction and evaluate accuracy
new_wine = np.array([[14.23, 1.71, 2.43, 15.6, 127.0, 2.8, 3.06,
                      0.28, 2.29, 5.64, 1.04, 3.92, 1065.0]])
prediction = knn.predict(new_wine)

print("Predicted cultivar:", wine.target_names[prediction[0]])
print(f"Unscaled test set accuracy: {knn.score(X_test, y_test):.2%}")  # 75.56%

#%% 7. (Optional) Reload the saved CSV files in a future session
loaded_train = pd.read_csv("wine_train.csv")
loaded_test = pd.read_csv("wine_test.csv")

X_train_loaded = loaded_train.iloc[:, :13].values
y_train_loaded = loaded_train["target"].values

X_test_loaded = loaded_test.iloc[:, :13].values
y_test_loaded = loaded_test["target"].values