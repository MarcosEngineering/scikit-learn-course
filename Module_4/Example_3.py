# -*- coding: utf-8 -*-
"""
Created on Sat Dec 12 10:54:48 2026

@author: mcamp
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression

# 1. Create 2D input data (100 samples, 1 feature)
X = np.linspace(-3, 3, 100).reshape(-1, 1)
y = np.sin(4 * X).ravel() + X.ravel()

# 2. Generate polynomial features: x, x^2, x^3
poly = PolynomialFeatures(degree=3, include_bias=False)
X_poly = poly.fit_transform(X)

print("Original shape:", X.shape)
print("Polynomial shape:", X_poly.shape)
print("Feature names:", poly.get_feature_names_out(["x"]))
print("\nFirst 3 rows of X_poly:\n", np.round(X_poly[:3], 2))

# 3. Fit a linear model on the expanded features
reg = LinearRegression().fit(X_poly, y)
y_pred = reg.predict(X_poly)

# 4. Plot the polynomial fit
plt.figure(figsize=(8, 4.5))
plt.scatter(X, y, color="gray", alpha=0.6, label="Data: y = sin(4x) + x")
plt.plot(X, y_pred, color="#1a73e8", linewidth=2.5, label="Polynomial Regression (degree=3)")
plt.xlabel("x")
plt.ylabel("y")
plt.title("PolynomialFeatures (degree=3) + LinearRegression")
plt.legend()
plt.tight_layout()
plt.show()