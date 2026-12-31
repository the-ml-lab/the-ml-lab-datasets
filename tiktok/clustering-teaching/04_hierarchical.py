"""The ML Lab - clustering pure coding example. Run from this folder (tiktok/clustering-teaching/)."""
import pandas as pd
from sklearn.preprocessing import StandardScaler
df = pd.read_csv("customers_300.csv")
X = df.values
X_scaled = StandardScaler().fit_transform(X)
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score
import numpy as np
labels = AgglomerativeClustering(n_clusters=4, linkage="ward").fit_predict(X_scaled)
print("cluster sizes:", np.bincount(labels))
print("silhouette:", round(silhouette_score(X_scaled, labels), 3))
