"""TK23 Bisecting K-Means - library users (synthetic).
Run from this folder: python TK23_bisecting_kmeans_library.py
"""
import pandas as pd, numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import BisectingKMeans
from sklearn.metrics import silhouette_score

df = pd.read_csv("TK23_library_users.csv")
X_scaled = StandardScaler().fit_transform(df)

# Start with everyone in one group.
# Split the biggest group again and again, until 4 groups.
model = BisectingKMeans(n_clusters=4, random_state=42)
labels = model.fit_predict(X_scaled)
print("Group sizes:", np.bincount(labels))
print(df.groupby(labels).mean().round(1))
print("Silhouette:", round(silhouette_score(X_scaled, labels), 3))
