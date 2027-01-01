# YT15 — Random Forests

Classification Episode 15 · The ML Lab

Find our GitHub repository in our bio - dataset YT15 is in the youtube folder, try the code yourself.

## Files

- `YT15_breast_cancer_dataset.csv` — scikit-learn breast cancer dataset, 569 samples x 30 measurements, plus `target` (0 = malignant, 1 = benign) and `diagnosis`
- `YT15_random_forest.py` — 20% test split, stratified, `random_state=42` (same split as Episode 22)

Real, public teaching dataset (not synthetic). Teaching example only — not a medical tool.

## Run it

```bash
pip install pandas scikit-learn
python YT15_random_forest.py
```

## Result

- Accuracy 0.9474 (108/114 correct); malignant caught 39 of 42, 3 false alarms
- Same result as the Episode 22 comparison table
