"""The ML Lab - clustering pure coding example. Run from this folder (tiktok/clustering-teaching/)."""
import pandas as pd
from sklearn.preprocessing import StandardScaler
df = pd.read_csv("customers_300.csv")
X = df.values
X_scaled = StandardScaler().fit_transform(X)
from sklearn.cluster import MeanShift, SpectralClustering, estimate_bandwidth
from sklearn.metrics import silhouette_score
import numpy as np
bw = estimate_bandwidth(X_scaled, quantile=0.2, random_state=42)
labels = MeanShift(bandwidth=bw).fit_predict(X_scaled)
print("mean shift bandwidth:", round(bw, 3), "sizes:", np.bincount(labels),
      "silhouette:", round(silhouette_score(X_scaled, labels), 3))
labels = SpectralClustering(n_clusters=4, affinity="nearest_neighbors",
                            random_state=42, assign_labels="kmeans").fit_predict(X_scaled)
print("spectral sizes:", np.bincount(labels),
      "silhouette:", round(silhouette_score(X_scaled, labels), 3))
