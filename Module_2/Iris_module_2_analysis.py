# -*- coding: utf-8 -*-
"""
Éditeur de Spyder

Ceci est un script temporaire.
"""
#%% 1. Load the Iris dataset and split into Train / Test
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Supervised models
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier

iris = load_iris()
X_train, X_test, y_train, y_test = train_test_split(
    iris.data,
    iris.target,
    stratify=iris.target,
    test_size=0.25,
    random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"Dataset: {iris.data.shape[0]} samples, {iris.data.shape[1]} features")
print("Target classes:", iris.target_names)

#%% 2. Diagnose Overfitting vs. Underfitting (Decision Tree Depth)
depths = range(1, 11)
train_scores, test_scores = [], []

for d in depths:
    tree = DecisionTreeClassifier(max_depth=d, random_state=42)
    tree.fit(X_train, y_train)
    train_scores.append(tree.score(X_train, y_train))
    test_scores.append(tree.score(X_test, y_test))

plt.figure(figsize=(8, 5))
plt.plot(depths, train_scores, marker="o", label="Training Accuracy")
plt.plot(depths, test_scores, marker="s", label="Test Accuracy")
plt.xlabel("max_depth (Model Complexity)")
plt.ylabel("Accuracy")
plt.title("Iris — Decision Tree Overfitting Curve")
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig("iris_overfitting_curve.pdf", bbox_inches="tight")
plt.show()

#%% 3. Multi-Model Benchmark on Iris
models = {
    "k-NN (k=5)":               (KNeighborsClassifier(n_neighbors=5), True),
    "Logistic Regression":      (LogisticRegression(max_iter=5000, random_state=42), True),
    "Naive Bayes (Gaussian)":   (GaussianNB(), False),
    "Decision Tree (depth=3)":  (DecisionTreeClassifier(max_depth=3, random_state=42), False),
    "Random Forest":            (RandomForestClassifier(n_estimators=100, random_state=42), False),
    "Gradient Boosting":        (GradientBoostingClassifier(random_state=42), False),
    "Kernel SVM (RBF)":         (SVC(C=1.0, random_state=42), True),
    "Neural Network (MLP)":     (MLPClassifier(max_iter=1000, random_state=42), True),
}

results = []

for name, (model, use_scaled) in models.items():
    X_tr = X_train_scaled if use_scaled else X_train
    X_te = X_test_scaled if use_scaled else X_test

    model.fit(X_tr, y_train)
    train_acc = model.score(X_tr, y_train)
    test_acc = model.score(X_te, y_test)

    results.append({
        "Model": name,
        "Train Accuracy": round(train_acc, 4),
        "Test Accuracy": round(test_acc, 4),
        "Overfit Gap": round(train_acc - test_acc, 4)
    })

iris_benchmark_df = pd.DataFrame(results).sort_values(by="Test Accuracy", ascending=False)
print("\n--- Iris Multi-Model Benchmark ---")
print(iris_benchmark_df.to_string(index=False))

iris_benchmark_df.to_csv("iris_benchmark.csv", index=False)

#%% 4. Plot the Benchmark Comparison and Save to PDF
iris_benchmark_df.set_index("Model")[["Train Accuracy", "Test Accuracy"]].plot(
    kind="barh",
    figsize=(9, 6),
    color=["#4C72B0", "#55A868"]
)
plt.xlim(0.80, 1.02)
plt.xlabel("Accuracy Score")
plt.title("Supervised Learning Benchmark — Iris Dataset")
plt.gca().invert_yaxis()
plt.grid(axis="x", linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig("iris_benchmark_chart.pdf", bbox_inches="tight", dpi=300)
print("Saved 'iris_benchmark_chart.pdf' to your working directory.")
plt.show()

#%% 5. Multiclass Uncertainty Analysis: decision_function vs. predict_proba
gb_iris = models["Gradient Boosting"][0]

# Get raw decision scores, probabilities, and final predictions for the first 5 test samples
dec_scores = gb_iris.decision_function(X_test[:5])
probs = gb_iris.predict_proba(X_test[:5])
preds = gb_iris.predict(X_test[:5])

uncertainty_df = pd.DataFrame({
    "Actual":            [iris.target_names[i] for i in y_test[:5]],
    "Predicted":         [iris.target_names[i] for i in preds],
    "Score(setosa)":     np.round(dec_scores[:, 0], 3),
    "Score(versicolor)": np.round(dec_scores[:, 1], 3),
    "Score(virginica)":  np.round(dec_scores[:, 2], 3),
    "P(setosa)":         np.round(probs[:, 0], 4),
    "P(versicolor)":     np.round(probs[:, 1], 4),
    "P(virginica)":      np.round(probs[:, 2], 4),
})

print("\n--- Multiclass Uncertainty Estimates: decision_function vs. predict_proba ---")
print(uncertainty_df.to_string(index=False))