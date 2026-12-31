"""TK06 DBSCAN - delivery zones (synthetic).
First time: busy areas become zones, lonely points become noise.
Run from this folder (tiktok/TK06-dbscan/): python TK06_dbscan_delivery.py
"""
import pandas as pd
import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score

# Step 1: Load the delivery points. x and y are positions in km.
df = pd.read_csv("TK06_delivery_points.csv")

# Step 2: Try neighbourhood sizes. eps is the neighbourhood radius.
for eps in [0.6, 0.9, 1.2]:
    labels = DBSCAN(eps=eps, min_samples=5).fit_predict(df)
    zones = len(set(labels)) - (1 if -1 in labels else 0)
    print("eps", eps, "zones", zones,
          "noise", int((labels == -1).sum()))

# Step 3: Choose eps 0.9. Points need 5 neighbours to be busy.
labels = DBSCAN(eps=0.9, min_samples=5).fit_predict(df)

# Step 4: Count each zone. Label -1 means noise: a lonely point.
print("Zone sizes:", np.bincount(labels[labels >= 0]))
print("Noise points:", int((labels == -1).sum()))

# Step 5: Score the zones. Near 1 means well separated.
mask = labels >= 0
print("Silhouette:", round(
    silhouette_score(df[mask], labels[mask]), 3))
