# TK03 - Random Forest Coding for the First Time: Loan Default

Dataset and beginner Python code for The ML Lab TikTok video **TK03**.
Find our GitHub repository in our bio - dataset TK03 is in the tiktok folder, try the code yourself.

## Files in this folder

- `TK03_loan_default.csv` - the dataset (1200 rows, one row = one loan applicant)
- `TK03_random_forest_pipeline.py` - the Python code from the video

## Dataset columns

| Column | Meaning |
| --- | --- |
| `annual_income_gbp` | yearly income in pounds |
| `existing_debt_gbp` | existing debt in pounds |
| `credit_score` | credit score |
| `employment_years` | years in the job |
| `loan_amount_gbp` | loan amount in pounds |
| `default` | answer: 1 = did not repay, 0 = repaid |

This dataset is **synthetic** - generated with a fixed seed and realistic
distributions for teaching. It does not describe real people.

## Run it

```bash
pip install -r ../../requirements.txt
cd tiktok/TK03-random-forest
python TK03_random_forest_pipeline.py
```

The code loads the dataset from this same folder:
`pd.read_csv("TK03_loan_default.csv")`

## Expected result

Accuracy 0.820 (82.0%); caught 29 of 55 defaults; top clue credit score.
