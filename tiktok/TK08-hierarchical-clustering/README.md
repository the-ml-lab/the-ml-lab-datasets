# TK08 - Hierarchical Clustering Coding for the First Time: Supermarket Products

Dataset and beginner Python code for The ML Lab TikTok video **TK08**.
Find our GitHub repository in our bio - dataset TK08 is in the tiktok folder, try the code yourself.

## Files in this folder

- `TK08_supermarket_products.csv` - the dataset (300 rows, one row = one product)
- `TK08_hierarchical_products.py` - the Python code from the video

## Dataset columns

| Column | Meaning |
| --- | --- |
| `price_gbp` | price in pounds |
| `weight_kg` | weight in kilograms |
| `popularity_score` | popularity score |

This dataset is **synthetic** - generated with a fixed seed and realistic
distributions for teaching. It does not describe real people.

## Run it

```bash
pip install -r ../../requirements.txt
cd tiktok/TK08-hierarchical-clustering
python TK08_hierarchical_products.py
```

The code loads the dataset from this same folder:
`pd.read_csv("TK08_supermarket_products.csv")`

## Expected result

4 families (93/60/80/67), cheap popular to premium heavy; silhouette 0.458.
