"""TK08 Hierarchical Clustering - supermarket products (synthetic).
First time: merge the most similar products, like a family tree.
Run from this folder (tiktok/TK08-hierarchical-clustering/): python TK08_hierarchical_products.py
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score

# Step 1: Load the products. There is no answer column.
df = pd.read_csv("TK08_supermarket_products.csv")

# Step 2: Scale, so price, weight and popularity are treated fairly.
X_scaled = StandardScaler().fit_transform(df)

# Step 3: Merge similar products step by step, stop at 4 families.
# This merging picture is called a dendrogram, like a family tree.
labels = AgglomerativeClustering(
    n_clusters=4, linkage="ward").fit_predict(X_scaled)

# Step 4: Count how many products are in each family.
print("Family sizes:", np.bincount(labels))

# Step 5: Look at the average product in each family.
print(df.groupby(labels).mean().round(2))
# Silhouette: near 1 means families are well separated.
print("Silhouette:", round(silhouette_score(X_scaled, labels), 3))
