# -*- coding: utf-8 -*-
"""
Created on Sat Dec 12 10:50:34 2026

@author: mcamp
"""

import numpy as np
from sklearn.preprocessing import KBinsDiscretizer
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

X = np.linspace(-3, 3, 100).reshape(-1, 1)
y = np.sin(4 * X).ravel() + X.ravel()

# Discretize into 10 uniform bins and one-hot encode
kb = KBinsDiscretizer(n_bins=10, strategy="uniform", encode="onehot-dense")
X_binned = kb.fit_transform(X)

reg = LinearRegression().fit(X_binned, y)



# Raw linear regression for comparison
reg_raw = LinearRegression().fit(X, y)

plt.figure(figsize=(9, 5))
plt.scatter(X, y, color="gray", alpha=0.6, label="Data: y = sin(4x) + x")
plt.plot(X, reg_raw.predict(X), linestyle="--", linewidth=2, label="LinearRegression (Raw)")
plt.plot(X, reg.predict(X_binned), linewidth=2.5, label="LinearRegression (10 Uniform Bins)")

# Draw the bin edges
for edge in kb.bin_edges_[0]:
    plt.axvline(edge, color="lightgray", linestyle=":", linewidth=1)

plt.xlabel("X")
plt.ylabel("y")
plt.title("Effect of KBinsDiscretizer on LinearRegression")
plt.legend()
plt.tight_layout()
plt.show()