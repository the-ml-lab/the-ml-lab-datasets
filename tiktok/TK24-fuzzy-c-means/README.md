# TK24 Fuzzy C-Means: Weather Days

Find our GitHub repository in our bio - dataset TK24 is in the tiktok folder, try the code yourself.

500 synthetic weather days. No answer column: weather types are hidden, and days can belong partly to two types.
All data is **synthetic** with a fixed seed. It does not describe real people.

## Files
- `TK24_weather_days.csv` - the dataset, exactly as shown in the video
- `TK24_fuzzy_c_means_weather.py` - the same beginner Python code as the video

## Columns
- `temperature_c` - temperature in Celsius
- `humidity_percent` - humidity percent
- `wind_kmh` - wind in km per hour

## Run it
```bash
pip install -r ../../requirements.txt
cd tiktok/TK24-fuzzy-c-means
python TK24_fuzzy_c_means_weather.py
```

Expected result: 3 soft groups (179, 143, 178), average strongest membership 80.5%, 50 soft days, silhouette 0.460.
Silhouette in plain words: near 1 means groups are well separated, near 0 means groups overlap.
