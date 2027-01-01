# YT12 — K-Nearest Neighbours

Classification Episode 12 · The ML Lab

Find our GitHub repository in our bio - dataset YT12 is in the youtube folder, try the code yourself.

## Files

- `YT12_fruits.csv` — 10 fruits from the video: `size`, `sweetness`, `fruit` (5 apples, 5 oranges)
- `YT12_k_nearest_neighbours.py` — classifies the new fruit (size 8.6, sweetness 5.5) with K = 1, 3, 5

Made-up teaching example matching the video distances and votes.

## Run it

```bash
pip install pandas scikit-learn
python YT12_k_nearest_neighbours.py
```

## Result

- K=1: orange; K=3: orange (67%); K=5: apple (60%) — K changes the answer, as in the video
