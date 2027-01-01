# YT16 — Gradient Boosting

Classification Episode 16 · The ML Lab

Find our GitHub repository in our bio - dataset YT16 is in the youtube folder, try the code yourself.

## Files

- `YT16_breast_cancer_dataset.csv` — scikit-learn breast cancer dataset, 569 samples x 30 measurements, plus `target` (0 = malignant, 1 = benign) and `diagnosis`
- `YT16_gradient_boosting.py` — 20% test split, stratified, `random_state=42` (same split as Episode 22)

Real, public teaching dataset (not synthetic). Teaching example only — not a medical tool.

## Run it

```bash
pip install pandas scikit-learn
python YT16_gradient_boosting.py
```

## Result

- Accuracy 0.9561 (109/114 correct); malignant caught 38 of 42, 1 false alarm
- Same result as the Episode 22 comparison table
