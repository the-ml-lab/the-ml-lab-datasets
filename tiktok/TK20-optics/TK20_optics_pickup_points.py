"""TK20 OPTICS - parcel pickup points (synthetic).
Run from this folder: python TK20_optics_pickup_points.py
"""
import pandas as pd, numpy as np
from sklearn.cluster import OPTICS
from sklearn.metrics import silhouette_score

# Step 1: Load the map points. No answer column.
df = pd.read_csv("TK20_pickup_points.csv")

# Step 2: OPTICS follows dense areas. Lonely points = noise.
model = OPTICS(min_samples=20, xi=0.05)
labels = model.fit_predict(df)

# Steps 3-5: Count zones, noise and score.
print("Zone sizes:", np.bincount(labels[labels >= 0]))
print("Noise points:", int((labels == -1).sum()))
print("Silhouette:", round(silhouette_score(
    df[labels >= 0], labels[labels >= 0]), 3))
