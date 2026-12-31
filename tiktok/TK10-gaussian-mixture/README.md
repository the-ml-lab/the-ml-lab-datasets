# TK10 - Gaussian Mixture Coding for the First Time: Website Visitors

Dataset and beginner Python code for The ML Lab TikTok video **TK10**.
Find our GitHub repository in our bio - dataset TK10 is in the tiktok folder, try the code yourself.

## Files in this folder

- `TK10_website_sessions.csv` - the dataset (450 rows, one row = one website visit)
- `TK10_gmm_sessions.py` - the Python code from the video

## Dataset columns

| Column | Meaning |
| --- | --- |
| `session_minutes` | minutes on the site |
| `pages_viewed` | pages viewed |
| `cart_value_gbp` | cart value in pounds |

This dataset is **synthetic** - generated with a fixed seed and realistic
distributions for teaching. It does not describe real people.

## Run it

```bash
pip install -r ../../requirements.txt
cd tiktok/TK10-gaussian-mixture
python TK10_gmm_sessions.py
```

The code loads the dataset from this same folder:
`pd.read_csv("TK10_website_sessions.csv")`

## Expected result

Computer picks 3 soft groups (170/120/160): quick browsers, shoppers, keen buyers; silhouette 0.752.
