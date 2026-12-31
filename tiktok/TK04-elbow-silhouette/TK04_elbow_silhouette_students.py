"""TK04 Elbow and Silhouette - student groups (synthetic).
First time: try 2 to 7 groups, then choose a sensible number.
Run from this folder (tiktok/TK04-elbow-silhouette/): python TK04_elbow_silhouette_students.py
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Step 1: Load the students. There is no answer column.
df = pd.read_csv("TK04_student_profiles.csv")

# Step 2: Scale, so hours and percents are treated fairly.
X_scaled = StandardScaler().fit_transform(df)

# Step 3: Try 2, 3, 4 ... 7 groups and print a score for each.
# Silhouette: near 1 means groups are well separated.
for k in range(2, 8):
    model = KMeans(n_clusters=k, n_init=10, random_state=42)
    labels = model.fit_predict(X_scaled)
    print(k, "groups, silhouette",
          round(silhouette_score(X_scaled, labels), 3))

# Step 4: The elbow bends at 3, so choose 3 groups.
labels = KMeans(n_clusters=3, n_init=10,
                random_state=42).fit_predict(X_scaled)
print("Chosen: 3 groups, sizes", np.bincount(labels))

# Step 5: Look at the average student in each group.
print(df.groupby(labels).mean().round(1))
