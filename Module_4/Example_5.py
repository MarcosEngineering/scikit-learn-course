# -*- coding: utf-8 -*-
"""
Created on Sat Dec 12 11:03:07 2026

@author: mcamp
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectPercentile, SelectFromModel, RFE

# 1. Load dataset (30 real features) and add 50 random noise features
cancer = load_breast_cancer()
rng = np.random.RandomState(42)
noise = rng.normal(size=(len(cancer.data), 50))
X_w_noise = np.hstack([cancer.data, noise])
y = cancer.target

X_train, X_test, y_train, y_test = train_test_split(
    X_w_noise, y, random_state=0, test_size=0.5
)

# Scale features so LogisticRegression converges cleanly
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Helper to evaluate LogisticRegression on a selected feature subset
def evaluate(X_tr, X_te, label):
    clf = LogisticRegression(max_iter=1000).fit(X_tr, y_train)
    acc = clf.score(X_te, y_test)
    print(f"{label:<35} | Features: {X_tr.shape[1]:>2} | Test Accuracy: {acc:.3f}")

# 2. Baseline: All 80 features (30 real + 50 noise)
evaluate(X_train_scaled, X_test_scaled, "Baseline (All Features)")

# 3. Method A: Univariate Statistics (SelectPercentile)
# Keeps the top 50% (40 features) based on ANOVA F-value
select_uni = SelectPercentile(percentile=50)
X_tr_uni = select_uni.fit_transform(X_train_scaled, y_train)
X_te_uni = select_uni.transform(X_test_scaled)
evaluate(X_tr_uni, X_te_uni, "Univariate (SelectPercentile)")

# 4. Method B: Model-Based Feature Selection (SelectFromModel)
# Uses a Random Forest and keeps features above the median importance (40 features)
select_model = SelectFromModel(
    RandomForestClassifier(n_estimators=100, random_state=42),
    threshold="median"
)
X_tr_model = select_model.fit_transform(X_train_scaled, y_train)
X_te_model = select_model.transform(X_test_scaled)
evaluate(X_tr_model, X_te_model, "Model-Based (SelectFromModel)")

# 5. Method C: Iterative Feature Selection (RFE)
# Repeatedly fits a Random Forest and drops the least important feature until 40 remain
select_rfe = RFE(
    RandomForestClassifier(n_estimators=100, random_state=42),
    n_features_to_select=40
)
X_tr_rfe = select_rfe.fit_transform(X_train_scaled, y_train)
X_te_rfe = select_rfe.transform(X_test_scaled)
evaluate(X_tr_rfe, X_te_rfe, "Iterative (RFE)")

# 6. Visualize which features each method selected (Black = Selected, White = Dropped)
masks = np.vstack([
    select_uni.get_support(),
    select_model.get_support(),
    select_rfe.get_support()
])

plt.figure(figsize=(12, 3.2))
plt.imshow(masks, cmap="gray_r", aspect="auto", interpolation="nearest")
plt.axvline(29.5, color="red", linestyle="--", linewidth=2, label="Real (0–29) | Noise (30–79)")
plt.yticks([0, 1, 2], ["SelectPercentile", "SelectFromModel", "RFE"])
plt.xlabel("Feature Index (0–29 = Real Breast Cancer Features, 30–79 = Random Noise)")
plt.title("Feature Selection Masks (Black = Kept, White = Dropped)")
plt.legend(loc="upper right")
plt.tight_layout()
plt.show()