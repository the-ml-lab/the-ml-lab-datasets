"""Generate the exact synthetic customer dataset used in The ML Lab clustering videos.

300 synthetic customers, 2 features:
- annual_spending_k_gbp: annual spending in thousand pounds per year
- visits_per_month: visits per month
Seed 42. This data is synthetic - it does not describe real customers.
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
centres = [(2, 3), (4, 15), (15, 4), (23, 17)]
counts = [90, 80, 70, 60]
rows = []
for centre, n in zip(centres, counts):
    rows.append(rng.multivariate_normal(centre, np.diag([2.6**2, 2.4**2]), n))
X = np.vstack(rows)
X[:, 0] = np.clip(X[:, 0], 0.2, None)
X[:, 1] = np.clip(X[:, 1], 0.5, None)

df = pd.DataFrame(X, columns=["annual_spending_k_gbp", "visits_per_month"])
df.to_csv("customers_300.csv", index=False)
print(df.shape)
print(df.head())
