"""TK02 K-Means - retail customer groups (synthetic).
First time: load, scale, group, look at each group. No answer column.
Run from this folder (tiktok/TK02-kmeans/): python TK02_kmeans_rfm.py
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Step 1: Load the customers. There is no answer column.
df = pd.read_csv("TK02_retail_rfm.csv")

# Step 2: Scale, so days, orders and pounds are treated fairly.
X_scaled = StandardScaler().fit_transform(df)

# Step 3: Ask K-Means for 4 groups and learn them.
model = KMeans(n_clusters=4, n_init=10, random_state=42)
labels = model.fit_predict(X_scaled)  # group number for each customer

# Step 4: Count how many customers are in each group.
print("Group sizes:", np.bincount(labels))

# Step 5: Look at the average customer in each group.
print(df.groupby(labels).mean().round(1))
# Silhouette: near 1 means groups are well separated.
print("Silhouette:", round(silhouette_score(X_scaled, labels), 3))
