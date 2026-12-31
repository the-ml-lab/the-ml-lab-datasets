# TK01 - Logistic Regression Coding for the First Time: Customer Churn

Dataset and beginner Python code for The ML Lab TikTok video **TK01**.
Find our GitHub repository in our bio - dataset TK01 is in the tiktok folder, try the code yourself.

## Files in this folder

- `TK01_customer_churn.csv` - the dataset (1000 rows, one row = one customer)
- `TK01_logistic_regression.py` - the Python code from the video

## Dataset columns

| Column | Meaning |
| --- | --- |
| `tenure_months` | months the customer has stayed |
| `monthly_charge_gbp` | monthly charge in pounds |
| `contract_type` | 0 = monthly, 1 = yearly, 2 = two-year |
| `support_calls` | support calls made |
| `data_usage_gb` | data used per month in GB |
| `churn` | answer: 1 = left, 0 = stayed |

This dataset is **synthetic** - generated with a fixed seed and realistic
distributions for teaching. It does not describe real people.

## Run it

```bash
pip install -r ../../requirements.txt
cd tiktok/TK01-logistic-regression
python TK01_logistic_regression.py
```

The code loads the dataset from this same folder:
`pd.read_csv("TK01_customer_churn.csv")`

## Expected result

Accuracy 0.892 (89.2%, about 89 of 100 test customers correct); churners caught 14 of 34.
