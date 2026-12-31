"""The ML Lab - clustering pure coding example. Run from this folder (tiktok/clustering-teaching/)."""
import pandas as pd
from sklearn.preprocessing import StandardScaler
df = pd.read_csv("customers_300.csv")
X = df.values
X_scaled = StandardScaler().fit_transform(X)
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score
import numpy as np
labels = DBSCAN(eps=0.25, min_samples=5).fit_predict(X_scaled)
mask = labels >= 0
print("cluster sizes:", np.bincount(labels[mask]))
print("noise:", int((labels == -1).sum()))
print("silhouette (clustered only):", round(silhouette_score(X_scaled[mask], labels[mask]), 3))
