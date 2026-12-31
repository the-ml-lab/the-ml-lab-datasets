"""The ML Lab - clustering pure coding example. Run from this folder (tiktok/clustering-teaching/)."""
import pandas as pd
from sklearn.preprocessing import StandardScaler
df = pd.read_csv("customers_300.csv")
X = df.values
X_scaled = StandardScaler().fit_transform(X)
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import numpy as np
model = KMeans(n_clusters=4, n_init=10, random_state=42)
labels = model.fit_predict(X_scaled)
print("cluster sizes:", np.bincount(labels))
print("inertia:", round(model.inertia_, 1))
print("silhouette:", round(silhouette_score(X_scaled, labels), 3))
