# TK22 Affinity Propagation: Neighbourhoods

Find our GitHub repository in our bio - dataset TK22 is in the tiktok folder, try the code yourself.

320 synthetic city neighbourhoods. No answer column: neighbourhood types are hidden.
All data is **synthetic** with a fixed seed. It does not describe real people.

## Files
- `TK22_neighbourhoods.csv` - the dataset, exactly as shown in the video
- `TK22_affinity_propagation_neighbourhoods.py` - the same beginner Python code as the video

## Columns
- `monthly_rent_gbp` - monthly rent in pounds
- `cafes_per_km2` - cafes per square kilometre
- `transport_score` - transport score out of 10

## Run it
```bash
pip install -r ../../requirements.txt
cd tiktok/TK22-affinity-propagation
python TK22_affinity_propagation_neighbourhoods.py
```

Expected result: 4 groups (89, 86, 69, 76) with 4 exemplar neighbourhoods, silhouette 0.414.
Silhouette in plain words: near 1 means groups are well separated, near 0 means groups overlap.
