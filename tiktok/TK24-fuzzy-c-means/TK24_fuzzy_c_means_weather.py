"""TK24 Fuzzy C-Means - weather days (synthetic).
Simple fuzzy c-means written with numpy, step by step.
Run from this folder: python TK24_fuzzy_c_means_weather.py
"""
import pandas as pd, numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

df = pd.read_csv("TK24_weather_days.csv")
X = StandardScaler().fit_transform(df)

# Every day has membership in 3 weather types.
# Memberships for one day add up to 1 (100%).
rng = np.random.default_rng(42)
U = rng.random((len(X), 3)); U = U / U.sum(axis=1, keepdims=True)
for step in range(100):
    # Centres are membership-weighted averages.
    centres = ((U ** 2).T @ X) / (U ** 2).sum(axis=0)[:, None]
    dist = np.linalg.norm(X[:, None, :] - centres[None, :, :], axis=2) + 1e-9
    # Closer centre = stronger membership.
    U_new = 1 / np.sum((dist[:, :, None] / dist[:, None, :]) ** 2, axis=2)
    if np.max(np.abs(U_new - U)) < 1e-5:
        U = U_new; break
    U = U_new

labels = U.argmax(axis=1)  # strongest type for each day
print("Group sizes:", np.bincount(labels))
print("Average strongest membership:", round(U.max(axis=1).mean(), 3))
print("Soft days (under 60% sure):", int((U.max(axis=1) < 0.6).sum()))
print("Silhouette:", round(silhouette_score(X, labels), 3))
