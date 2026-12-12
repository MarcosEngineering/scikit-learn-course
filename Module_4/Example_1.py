# -*- coding: utf-8 -*-
"""
Created on Sat Dec 12 10:45:02 2026

@author: mcamp
"""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import matplotlib.pyplot as plt


df = pd.DataFrame({
    "age": [25, 42, 31],
    "workclass": ["Private", "Self-emp", "Government"],
    "education": ["Bachelors", "Masters", "Bachelors"]
})

ct = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), ["age"]),
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["workclass", "education"])
    ]
)

X_transformed = ct.fit_transform(df)


# Convert the output back to a labeled DataFrame for inspection
feature_names = ct.get_feature_names_out()
X_df = pd.DataFrame(X_transformed, columns=feature_names)
print(X_df.round(2))

# Plot a heatmap of the transformed matrix
fig, ax = plt.subplots(figsize=(9, 3))
im = ax.imshow(X_transformed, cmap="coolwarm", aspect="auto")

ax.set_xticks(range(len(feature_names)))
ax.set_xticklabels(feature_names, rotation=25, ha="right")
ax.set_yticks(range(len(df)))
ax.set_yticklabels([f"Row {i}" for i in range(len(df))])
ax.set_title("Visualizing X_transformed (3 rows × 6 engineered features)")

# Annotate each cell with its exact value
for i in range(X_transformed.shape[0]):
    for j in range(X_transformed.shape[1]):
        ax.text(j, i, f"{X_transformed[i, j]:.2f}", ha="center", va="center", color="black")

plt.colorbar(im, ax=ax, label="Transformed Value")
plt.tight_layout()
plt.show()