# TK18 XGBoost: House Sale

Find our GitHub repository in our bio - dataset TK18 is in the tiktok folder, try the code yourself.

1,500 synthetic houses. Answer sold_30_days: 1 = sold within 30 days, 0 = not sold.
All data is **synthetic** with a fixed seed. It does not describe real people.

## Files
- `TK18_house_sale.csv` - the dataset, exactly as shown in the video
- `TK18_xgboost_house_sale.py` - the same beginner Python code as the video

## Columns
- `price_vs_area_average` - price divided by area average
- `bedrooms` - bedrooms
- `viewings_first_week` - viewings in first week
- `has_garden` - 1 = has garden, 0 = no garden
- `station_distance_km` - distance to station in km
- `energy_rating` - 0 poor, 1 okay, 2 good
- `sold_30_days` - answer: 1 sold in 30 days, 0 not sold

## Run it
```bash
pip install -r ../../requirements.txt
cd tiktok/TK18-xgboost
python TK18_xgboost_house_sale.py
```

Expected result: Accuracy: 0.771 (about 77 of 100 correct); sold caught 140 of 186.
