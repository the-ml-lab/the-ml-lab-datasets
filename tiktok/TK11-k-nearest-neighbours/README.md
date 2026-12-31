# TK11 K-Nearest Neighbours: Gym Plan

Find our GitHub repository in our bio - dataset TK11 is in the tiktok folder, try the code yourself.

800 synthetic gym members. Answer gym_plan: 0 = basic, 1 = premium, 2 = elite.
All data is **synthetic** with a fixed seed. It does not describe real people.

## Files
- `TK11_gym_plan.csv` - the dataset, exactly as shown in the video
- `TK11_knn_gym_plan.py` - the same beginner Python code as the video

## Columns
- `visits_per_week` - gym visits each week
- `classes_per_month` - classes booked each month
- `sauna_visits_month` - sauna visits each month
- `personal_training_month` - personal training sessions each month
- `age_years` - age in years
- `gym_plan` - answer: 0 basic, 1 premium, 2 elite

## Run it
```bash
pip install -r ../../requirements.txt
cd tiktok/TK11-k-nearest-neighbours
python TK11_knn_gym_plan.py
```

Expected result: Accuracy: 0.825 (about 83 of 100 correct).
