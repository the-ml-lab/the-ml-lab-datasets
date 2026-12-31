# TK02 - K-Means Coding for the First Time: Retail Customers

Dataset and beginner Python code for The ML Lab TikTok video **TK02**.
Find our GitHub repository in our bio - dataset TK02 is in the tiktok folder, try the code yourself.

## Files in this folder

- `TK02_retail_rfm.csv` - the dataset (400 rows, one row = one customer)
- `TK02_kmeans_rfm.py` - the Python code from the video

## Dataset columns

| Column | Meaning |
| --- | --- |
| `recency_days` | days since last order |
| `frequency_orders` | number of orders |
| `monetary_gbp` | total money spent in pounds |

This dataset is **synthetic** - generated with a fixed seed and realistic
distributions for teaching. It does not describe real people.

## Run it

```bash
pip install -r ../../requirements.txt
cd tiktok/TK02-kmeans
python TK02_kmeans_rfm.py
```

The code loads the dataset from this same folder:
`pd.read_csv("TK02_retail_rfm.csv")`

## Expected result

4 groups (113/100/88/99); best group 88 recent frequent customers, about £936 spent; silhouette 0.450.
