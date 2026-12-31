# The ML Lab - Datasets and Code

Datasets and runnable Python code for The ML Lab machine learning videos
(TikTok @the.ml.lab, YouTube @TheMLLab).

Machine learning, explained simply - with the code and the results.

## Datasets

### customers_300.csv (synthetic)
300 synthetic customers used in the clustering videos (Videos 46-55).

| Column | Meaning | Unit |
| --- | --- | --- |
| annual_spending_k_gbp | Annual spending | thousand pounds per year |
| visits_per_month | Visits | visits per month |

This data is **synthetic** - generated with seed 42 around four hidden
groups. It does not describe real customers. Regenerate it exactly with
`datasets/generate_customers_300.py`.

### Breast Cancer (classification)
Built into scikit-learn, no download needed:
`from sklearn.datasets import load_breast_cancer`
569 tumours, 30 measurements, target benign/malignant.

## Code

`clustering/` contains runnable examples matching the videos:
K-Means, elbow + silhouette, DBSCAN, hierarchical clustering,
Gaussian mixture (BIC), mean shift and spectral clustering.
Each prints its result - cluster sizes, inertia, silhouette, noise or BIC.

## Run it

```bash
pip install -r requirements.txt
cd clustering
python 01_kmeans.py
```

Expected K-Means result: cluster sizes 89/81/70/60 (order may differ),
inertia 57.9, silhouette 0.667.

## Licence

Code: MIT. Synthetic dataset: CC BY 4.0 - please credit The ML Lab.
