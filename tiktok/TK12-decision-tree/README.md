# TK12 Decision Tree: Credit Approval

Find our GitHub repository in our bio - dataset TK12 is in the tiktok folder, try the code yourself.

1,000 synthetic credit applicants. Answer approved: 1 = approved, 0 = not approved.
All data is **synthetic** with a fixed seed. It does not describe real people.

## Files
- `TK12_credit_approval.csv` - the dataset, exactly as shown in the video
- `TK12_decision_tree_credit.py` - the same beginner Python code as the video

## Columns
- `annual_income_gbp` - yearly income in pounds
- `credit_score` - credit score
- `debt_to_income` - debt divided by income
- `employment_years` - years in the job
- `missed_payments` - missed payments
- `approved` - answer: 1 approved, 0 not approved

## Run it
```bash
pip install -r ../../requirements.txt
cd tiktok/TK12-decision-tree
python TK12_decision_tree_credit.py
```

Expected result: Accuracy: 0.792 (about 79 of 100 correct); approved caught 66 of 102.
