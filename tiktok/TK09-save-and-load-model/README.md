# TK09 - Save and Load a Model Coding for the First Time: Employee Attrition

Dataset and beginner Python code for The ML Lab TikTok video **TK09**.
Find our GitHub repository in our bio - dataset TK09 is in the tiktok folder, try the code yourself.

## Files in this folder

- `TK09_employee_attrition.csv` - the dataset (1100 rows, one row = one employee)
- `TK09_save_load_joblib.py` - the Python code from the video

## Dataset columns

| Column | Meaning |
| --- | --- |
| `job_satisfaction` | job satisfaction score |
| `hours_per_week` | hours worked each week |
| `salary_band` | 0 = low, 1 = medium, 2 = high |
| `tenure_years` | years at the company |
| `promotions` | number of promotions |
| `commute_minutes` | commute in minutes |
| `left_company` | answer: 1 = left, 0 = stayed |

This dataset is **synthetic** - generated with a fixed seed and realistic
distributions for teaching. It does not describe real people.

## Run it

```bash
pip install -r ../../requirements.txt
cd tiktok/TK09-save-and-load-model
python TK09_save_load_joblib.py
```

The code loads the dataset from this same folder:
`pd.read_csv("TK09_employee_attrition.csv")`

## Expected result

Accuracy 76.4%; loaded model gives the new employee 91.7% leaving risk.
