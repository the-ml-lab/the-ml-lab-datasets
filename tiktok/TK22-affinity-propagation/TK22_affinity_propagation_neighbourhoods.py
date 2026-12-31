"""TK22 Affinity Propagation - neighbourhoods (synthetic).
Run from this folder: python TK22_affinity_propagation_neighbourhoods.py
"""
import pandas as pd, numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AffinityPropagation
from sklearn.metrics import silhouette_score

df = pd.read_csv("TK22_neighbourhoods.csv")
X_scaled = StandardScaler().fit_transform(df)

# Neighbourhoods vote for exemplars: real examples
# that represent each group. Lower preference = fewer groups.
for preference in [-10, -20, -30]:
    trial = AffinityPropagation(
        random_state=42, preference=preference).fit(X_scaled)
    print(preference, "groups:", len(trial.cluster_centers_indices_))

model = AffinityPropagation(random_state=42, preference=-30)
labels = model.fit_predict(X_scaled)
print("Group sizes:", np.bincount(labels))
print("Exemplar rows:", model.cluster_centers_indices_.tolist())
print("Silhouette:", round(silhouette_score(X_scaled, labels), 3))
