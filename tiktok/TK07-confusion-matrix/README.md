# TK07 - Confusion Matrix Coding for the First Time: Payment Fraud

Dataset and beginner Python code for The ML Lab TikTok video **TK07**.
Find our GitHub repository in our bio - dataset TK07 is in the tiktok folder, try the code yourself.

## Files in this folder

- `TK07_payment_fraud.csv` - the dataset (2000 rows, one row = one payment)
- `TK07_confusion_matrix_fraud.py` - the Python code from the video

## Dataset columns

| Column | Meaning |
| --- | --- |
| `amount_gbp` | payment amount in pounds |
| `hour_of_day` | hour of the day |
| `merchant_risk_score` | merchant risk score |
| `distance_from_home_km` | distance from home in km |
| `transactions_last_hour` | transactions in the last hour |
| `fraud` | answer: 1 = fraud, 0 = honest |

This dataset is **synthetic** - generated with a fixed seed and realistic
distributions for teaching. It does not describe real people.

## Run it

```bash
pip install -r ../../requirements.txt
cd tiktok/TK07-confusion-matrix
python TK07_confusion_matrix_fraud.py
```

The code loads the dataset from this same folder:
`pd.read_csv("TK07_payment_fraud.csv")`

## Expected result

Caught 13 of 18 frauds, missed 5, only 2 false alarms, 480 honest payments correct.
