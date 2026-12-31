# TK25 Self-Organising Map: Household Energy

Find our GitHub repository in our bio - dataset TK25 is in the tiktok folder, try the code yourself.

720 synthetic households. No answer column: energy patterns are hidden; the map arranges similar households close together.
All data is **synthetic** with a fixed seed. It does not describe real people.

## Files
- `TK25_household_energy.csv` - dataset as shown in the video
- `TK25_som_household_energy.py` - same beginner code as the video

## Columns
- `morning_kwh` - morning electricity in kWh
- `evening_kwh` - evening electricity in kWh
- `night_kwh` - night electricity in kWh

## Run it
```bash
pip install -r ../../requirements.txt
cd tiktok/TK25-self-organising-map
python TK25_som_household_energy.py
```

Expected result: 9 map cells with households per cell 120, 50, 80, 49, 43, 38, 147, 48, 145; silhouette 0.271 (map cells split patterns, neighbouring cells are similar).
Silhouette in plain words: near 1 means groups are well separated, near 0 means groups overlap.
