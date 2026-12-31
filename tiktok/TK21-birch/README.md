# TK21 BIRCH: Online Shoppers

Find our GitHub repository in our bio - dataset TK21 is in the tiktok folder, try the code yourself.

900 synthetic online shoppers. No answer column: shopper groups are hidden.
All data is **synthetic** with a fixed seed. It does not describe real people.

## Files
- `TK21_online_shoppers.csv` - the dataset, exactly as shown in the video
- `TK21_birch_online_shoppers.py` - the same beginner Python code as the video

## Columns
- `visits_per_month` - visits each month
- `monthly_spend_gbp` - monthly spend in pounds
- `avg_basket_items` - average basket items

## Run it
```bash
pip install -r ../../requirements.txt
cd tiktok/TK21-birch
python TK21_birch_online_shoppers.py
```

Expected result: 4 groups (262, 200, 159, 279), silhouette 0.515.
Silhouette in plain words: near 1 means groups are well separated, near 0 means groups overlap.
