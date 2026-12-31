"""TK25 Self-Organising Map - household energy (synthetic).
Simple SOM written with numpy, step by step.
Run from this folder: python TK25_som_household_energy.py
"""
import pandas as pd, numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

df = pd.read_csv("TK25_household_energy.csv")
X = StandardScaler().fit_transform(df)

# A 3 by 3 map: 9 cells. Similar households land
# in the same cell, or in neighbouring cells.
rng = np.random.default_rng(42)
grid = 3
W = rng.normal(0, 1, (grid, grid, X.shape[1]))
coords = np.array([(i, j) for i in range(grid)
                   for j in range(grid)], float)
for step in range(3000):
    x = X[rng.integers(len(X))]
    dist = np.linalg.norm(W - x, axis=2)
    bi, bj = np.unravel_index(np.argmin(dist), dist.shape)
    rate = 0.5 * (1 - step / 3000) + 0.05
    sigma = 1.5 * (1 - step / 3000) + 0.4
    d2 = (coords[:, 0] - bi) ** 2 + (coords[:, 1] - bj) ** 2
    pull = np.exp(-d2 / (2 * sigma ** 2)).reshape(grid, grid, 1)
    W += rate * pull * (x - W)  # winner and neighbours learn

labels = np.argmin(np.linalg.norm(
    X[:, None, None, :] - W[None], axis=3).reshape(len(X), -1), axis=1)
print("Households per map cell:", np.bincount(labels, minlength=9))
print("Silhouette:", round(silhouette_score(X, labels), 3))
