# -*- coding: utf-8 -*-
"""
Created on Sat Dec 12 11:00:10 2026

@author: mcamp
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge

# 1. Generate synthetic skewed count data (1000 samples, 3 features)
rng = np.random.RandomState(0)
X_org = rng.normal(size=(1000, 3))
w = rng.normal(size=3)

# Turn into skewed non-negative counts (Poisson distribution)
X = rng.poisson(10 * np.exp(X_org))
y = np.dot(X_org, w)

# 2. Split into training and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)

# 3. Baseline: Ridge on raw skewed data
score_raw = Ridge().fit(X_train, y_train).score(X_test, y_test)
print(f"Test R² (raw data):           {score_raw:.3f}")

# 4. Log-transform skewed count data (log1p handles zeros safely: log(x + 1))
X_train_log = np.log1p(X_train)
X_test_log = np.log1p(X_test)

model = Ridge().fit(X_train_log, y_train)
score_log = model.score(X_test_log, y_test)
print(f"Test R² (log1p transformed):  {score_log:.3f}")

# 5. Visualize the distribution shift on Feature 0
fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
axes[0].hist(X_train[:, 0], bins=30, color="#1a73e8", edgecolor="black")
axes[0].set_title("Before: Raw Skewed Counts")
axes[0].set_xlabel("Value")

axes[1].hist(X_train_log[:, 0], bins=30, color="#34a853", edgecolor="black")
axes[1].set_title("After: np.log1p(X_train)")
axes[1].set_xlabel("log(Value + 1)")
plt.tight_layout()
plt.show()