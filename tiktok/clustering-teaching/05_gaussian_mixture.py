"""The ML Lab - clustering pure coding example. Run from this folder (tiktok/clustering-teaching/)."""
import pandas as pd
from sklearn.preprocessing import StandardScaler
df = pd.read_csv("customers_300.csv")
X = df.values
X_scaled = StandardScaler().fit_transform(X)
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score
import numpy as np
for k in range(2, 9):
    model = GaussianMixture(n_components=k, random_state=42).fit(X_scaled)
    print(k, "BIC", round(model.bic(X_scaled), 1))
model = GaussianMixture(n_components=4, random_state=42)
labels = model.fit_predict(X_scaled)
print("cluster sizes:", np.bincount(labels))
print("silhouette:", round(silhouette_score(X_scaled, labels), 3))
