# -*- coding: utf-8 -*-
"""
Created on Thu Nov 26 21:22:42 2026

@author: mcamp
"""





#%% 1. Load and inspect the Iris dataset
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

iris = load_iris()

print("Feature names:", iris.feature_names)
print("Target classes:", iris.target_names)
print("Data shape:", iris.data.shape)
print("Data shape:", iris.data.shape)        # 150 flowers, 4 measurements each
print("First 3 samples:\n", iris.data[:3])

#%% 2. Split into training (75%) and test (25%) sets
X_train, X_test, y_train, y_test = train_test_split(
    iris.data,
    iris.target,
    test_size=0.25,
    random_state=42
)

print(f"Training samples: {X_train.shape[0]} | Testing samples: {X_test.shape[0]}")

#%% 3. Save training and testing samples to two CSV files
train_df = pd.DataFrame(X_train, columns=iris.feature_names)
train_df["target"] = y_train
train_df["species"] = [iris.target_names[i] for i in y_train]

test_df = pd.DataFrame(X_test, columns=iris.feature_names)
test_df["target"] = y_test
test_df["species"] = [iris.target_names[i] for i in y_test]

train_df.to_csv("iris_train.csv", index=False)
test_df.to_csv("iris_test.csv", index=False)

print("Saved 'iris_train.csv' and 'iris_test.csv' to your working directory.")

#%% 4. Visualize the training data with a legend and save to PDF
cmap = plt.cm.viridis

pd.plotting.scatter_matrix(
    train_df[iris.feature_names],
    c=y_train,
    cmap=cmap,
    figsize=(10, 10),
    marker="o",
    hist_kwds={"bins": 15},
    s=50,
    alpha=0.8
)

# Add a color-coded legend for the three species
legend_elements = [
    Line2D([0], [0], marker="o", color="w", label="setosa",
           markerfacecolor=cmap(0.0), markersize=10),
    Line2D([0], [0], marker="o", color="w", label="versicolor",
           markerfacecolor=cmap(0.5), markersize=10),
    Line2D([0], [0], marker="o", color="w", label="virginica",
           markerfacecolor=cmap(1.0), markersize=10),
]

fig = plt.gcf()
fig.suptitle("Iris Training Data — Pairwise Feature Relationships", fontsize=14, y=0.96)
fig.legend(
    handles=legend_elements,
    loc="upper center",
    bbox_to_anchor=(0.5, 0.935),
    ncol=3,
    frameon=True,
    fontsize=11
)

plt.subplots_adjust(top=0.88)

# Save the figure as a PDF before displaying it
fig.savefig("iris_scatter_matrix.pdf", bbox_inches="tight")
print("Saved 'iris_scatter_matrix.pdf' to your working directory.")

plt.show()

#%% 5. Train a k-Nearest Neighbors (k-NN) classifier
knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_train, y_train)

#%% 6. Make a prediction and evaluate accuracy
new_flower = np.array([[5.1, 3.5, 1.4, 0.2]])
prediction = knn.predict(new_flower)

print("Predicted species:", iris.target_names[prediction[0]])
print(f"Test set accuracy: {knn.score(X_test, y_test):.2%}")

#%% 7. (Optional) Reload the saved CSV files in a future session
loaded_train = pd.read_csv("iris_train.csv")
loaded_test = pd.read_csv("iris_test.csv")

X_train_loaded = loaded_train.iloc[:, :4].values
y_train_loaded = loaded_train["target"].values

X_test_loaded = loaded_test.iloc[:, :4].values
y_test_loaded = loaded_test["target"].values

print("Reloaded shapes:", X_train_loaded.shape, X_test_loaded.shape)