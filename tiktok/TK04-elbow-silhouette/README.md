# TK04 - Elbow + Silhouette Coding for the First Time: Student Groups

Dataset and beginner Python code for The ML Lab TikTok video **TK04**.
Find our GitHub repository in our bio - dataset TK04 is in the tiktok folder, try the code yourself.

## Files in this folder

- `TK04_student_profiles.csv` - the dataset (350 rows, one row = one student)
- `TK04_elbow_silhouette_students.py` - the Python code from the video

## Dataset columns

| Column | Meaning |
| --- | --- |
| `study_hours_week` | study hours each week |
| `attendance_percent` | attendance percent |
| `quiz_score_percent` | quiz score percent |

This dataset is **synthetic** - generated with a fixed seed and realistic
distributions for teaching. It does not describe real people.

## Run it

```bash
pip install -r ../../requirements.txt
cd tiktok/TK04-elbow-silhouette
python TK04_elbow_silhouette_students.py
```

The code loads the dataset from this same folder:
`pd.read_csv("TK04_student_profiles.csv")`

## Expected result

Choose 3 groups (90/120/140): struggling, middle, strong; silhouette 0.550.
