"""TK21 BIRCH - online shoppers (synthetic).
Run from this folder: python TK21_birch_online_shoppers.py
"""
import pandas as pd, numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import Birch
from sklearn.metrics import silhouette_score

df = pd.read_csv("TK21_online_shoppers.csv")
# Scale, so visits, pounds and items are fair.
X_scaled = StandardScaler().fit_transform(df)

# BIRCH summarises shoppers into a small tree first.
# It is fast when data is large.
model = Birch(n_clusters=4, threshold=0.5)
labels = model.fit_predict(X_scaled)
print("Group sizes:", np.bincount(labels))
print(df.groupby(labels).mean().round(1))
print("Silhouette:", round(silhouette_score(X_scaled, labels), 3))
