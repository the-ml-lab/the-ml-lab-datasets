# TK05 - GridSearchCV Coding for the First Time: Diabetes Risk

Dataset and beginner Python code for The ML Lab TikTok video **TK05**.
Find our GitHub repository in our bio - dataset TK05 is in the tiktok folder, try the code yourself.

## Files in this folder

- `TK05_diabetes_risk.csv` - the dataset (900 rows, one row = one person)
- `TK05_gridsearch_svm.py` - the Python code from the video

## Dataset columns

| Column | Meaning |
| --- | --- |
| `age_years` | age in years |
| `bmi` | body mass index |
| `glucose_mg_dl` | glucose level |
| `blood_pressure_mm_hg` | blood pressure |
| `activity_hours_week` | activity hours each week |
| `diabetes` | answer: 1 = yes, 0 = no |

This dataset is **synthetic** - generated with a fixed seed and realistic
distributions for teaching. It does not describe real people.

## Run it

```bash
pip install -r ../../requirements.txt
cd tiktok/TK05-gridsearchcv
python TK05_gridsearch_svm.py
```

The code loads the dataset from this same folder:
`pd.read_csv("TK05_diabetes_risk.csv")`

## Expected result

Best settings C=0.1, gamma=0.1; accuracy 81.3%; caught 50 of 63 diabetes cases. Synthetic teaching data, not medical advice.
