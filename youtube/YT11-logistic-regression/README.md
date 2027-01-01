# YT11 — Logistic Regression

Classification Episode 11 · The ML Lab

Find our GitHub repository in our bio - dataset YT11 is in the youtube folder, try the code yourself.

## Files

- `YT11_student_study_hours.csv` — the 10 students from the video: `hours_studied`, `passed` (1 = pass, 0 = fail)
- `YT11_logistic_regression.py` — fits logistic regression and prints pass probabilities

Made-up teaching example matching the video numbers.

## Run it

```bash
pip install pandas scikit-learn
python YT11_logistic_regression.py
```

## Result

- Weight 0.91 per hour, intercept -4.98
- Pass probability: 2 hours = 0.04, 5 hours = 0.39, 8 hours = 0.91
- Predictions fail, fail, pass; accuracy 0.8 (8 of 10 students)
