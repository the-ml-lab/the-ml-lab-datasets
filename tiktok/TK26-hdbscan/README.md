# TK26 HDBSCAN: Restaurant Locations

Find our GitHub repository in our bio - dataset TK26 is in the tiktok folder, try the code yourself.

600 synthetic restaurant locations on a map. No answer column: busy areas are hidden.
All data is **synthetic** with a fixed seed. It does not describe real people.

## Files
- `TK26_restaurant_locations.csv` - dataset as shown in the video
- `TK26_hdbscan_restaurants.py` - same beginner code as the video

## Columns
- `x_km` - x position in kilometres
- `y_km` - y position in kilometres

## Run it
```bash
pip install -r ../../requirements.txt
cd tiktok/TK26-hdbscan
python TK26_hdbscan_restaurants.py
```

Expected result: 4 groups (159, 118, 131, 65), 127 noise points, silhouette 0.747.
Silhouette in plain words: near 1 means groups are well separated, near 0 means groups overlap.
