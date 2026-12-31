# TK23 Bisecting K-Means: Library Users

Find our GitHub repository in our bio - dataset TK23 is in the tiktok folder, try the code yourself.

600 synthetic library users. No answer column: user groups are hidden.
All data is **synthetic** with a fixed seed. It does not describe real people.

## Files
- `TK23_library_users.csv` - the dataset, exactly as shown in the video
- `TK23_bisecting_kmeans_library.py` - the same beginner Python code as the video

## Columns
- `books_per_month` - books each month
- `visits_per_month` - visits each month
- `study_hours_week` - study hours each week

## Run it
```bash
pip install -r ../../requirements.txt
cd tiktok/TK23-bisecting-k-means
python TK23_bisecting_kmeans_library.py
```

Expected result: 4 groups (187, 151, 117, 145), silhouette 0.531.
Silhouette in plain words: near 1 means groups are well separated, near 0 means groups overlap.
