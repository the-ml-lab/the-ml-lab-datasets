"""TK10 Gaussian Mixture - website visitor types (synthetic).
First time: soft groups. A visitor can belong partly to two groups.
Run from this folder (tiktok/TK10-gaussian-mixture/): python TK10_gmm_sessions.py
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score

# Step 1: Load the website visits. There is no answer column.
df = pd.read_csv("TK10_website_sessions.csv")

# Step 2: Scale, so minutes, pages and pounds are treated fairly.
X_scaled = StandardScaler().fit_transform(df)

# Step 3: Try 2 to 7 groups. Lower BIC score is better.
for k in range(2, 8):
    model = GaussianMixture(
        n_components=k, random_state=42, reg_covar=0.01).fit(X_scaled)
    print(k, "groups, BIC", round(model.bic(X_scaled), 1))

# Step 4: BIC is lowest at 3, so fit 3 soft groups.
model = GaussianMixture(
    n_components=3, random_state=42, reg_covar=0.01)
labels = model.fit_predict(X_scaled)
print("Chosen: 3 groups, sizes", np.bincount(labels))

# Step 5: Look at the average visit in each group.
print(df.groupby(labels).mean().round(1))
print("Silhouette:", round(silhouette_score(X_scaled, labels), 3))
