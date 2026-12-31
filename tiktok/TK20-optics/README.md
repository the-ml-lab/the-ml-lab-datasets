# TK20 OPTICS: Parcel Pickup Points

Find our GitHub repository in our bio - dataset TK20 is in the tiktok folder, try the code yourself.

550 synthetic parcel pickup points on a map. No answer column: busy zones are hidden.
All data is **synthetic** with a fixed seed. It does not describe real people.

## Files
- `TK20_pickup_points.csv` - the dataset, exactly as shown in the video
- `TK20_optics_pickup_points.py` - the same beginner Python code as the video

## Columns
- `x_km` - x position in kilometres
- `y_km` - y position in kilometres

## Run it
```bash
pip install -r ../../requirements.txt
cd tiktok/TK20-optics
python TK20_optics_pickup_points.py
```

Expected result: 4 zones (127, 104, 116, 133), 70 noise points, silhouette 0.689.
Silhouette in plain words: near 1 means groups are well separated, near 0 means groups overlap.
