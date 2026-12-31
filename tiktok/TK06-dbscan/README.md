# TK06 - DBSCAN Coding for the First Time: Delivery Zones

Dataset and beginner Python code for The ML Lab TikTok video **TK06**.
Find our GitHub repository in our bio - dataset TK06 is in the tiktok folder, try the code yourself.

## Files in this folder

- `TK06_delivery_points.csv` - the dataset (500 rows, one row = one delivery point)
- `TK06_dbscan_delivery.py` - the Python code from the video

## Dataset columns

| Column | Meaning |
| --- | --- |
| `x_km` | x position in kilometres |
| `y_km` | y position in kilometres |

This dataset is **synthetic** - generated with a fixed seed and realistic
distributions for teaching. It does not describe real people.

## Run it

```bash
pip install -r ../../requirements.txt
cd tiktok/TK06-dbscan
python TK06_dbscan_delivery.py
```

The code loads the dataset from this same folder:
`pd.read_csv("TK06_delivery_points.csv")`

## Expected result

5 zones (97/85/86/80/67), 85 lonely noise points; silhouette 0.755.
