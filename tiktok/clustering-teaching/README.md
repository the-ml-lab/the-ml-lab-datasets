# Clustering teaching videos (Videos 46-55)

`customers_300.csv` is the 300 synthetic customers dataset used in The ML Lab
clustering teaching videos: annual spending (thousand pounds per year) and
visits per month, generated with seed 42 around four hidden groups.
Regenerate it exactly with `generate_customers_300.py` in this folder.

Runnable examples matching those videos: `01_kmeans.py`,
`02_elbow_silhouette.py`, `03_dbscan.py`, `04_hierarchical.py`,
`05_gaussian_mixture.py`, `06_mean_shift_spectral.py`.
Each loads `customers_300.csv` from this same folder and prints its result -
cluster sizes, inertia, silhouette, noise or BIC.

```bash
pip install -r ../../requirements.txt
cd tiktok/clustering-teaching
python 01_kmeans.py
```

Expected K-Means result: cluster sizes 89/81/70/60 (order may differ),
inertia 57.9, silhouette 0.667.

This dataset is **synthetic**. It does not describe real customers.
