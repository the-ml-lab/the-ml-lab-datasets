"""TK26 HDBSCAN - restaurant locations (synthetic).
Run from this folder: python TK26_hdbscan_restaurants.py
"""
import pandas as pd, numpy as np
from sklearn.cluster import HDBSCAN
from sklearn.metrics import silhouette_score

# Step 1: Load the map points. No answer column.
df = pd.read_csv("TK26_restaurant_locations.csv")

# Step 2: HDBSCAN finds dense areas of different sizes.
# A group needs at least 15 restaurants.
model = HDBSCAN(min_cluster_size=15, min_samples=15)
labels = model.fit_predict(df)

# Steps 3-5: Count groups, noise and score.
print("Group sizes:", np.bincount(labels[labels >= 0]))
print("Noise points:", int((labels == -1).sum()))
print("Silhouette:", round(silhouette_score(
    df[labels >= 0], labels[labels >= 0]), 3))
