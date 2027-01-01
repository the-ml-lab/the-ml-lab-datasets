# YT13 — Decision Trees

Classification Episode 13 · The ML Lab

Find our GitHub repository in our bio - dataset YT13 is in the youtube folder, try the code yourself.

## Files

- `YT13_breast_cancer_dataset.csv` — scikit-learn breast cancer dataset, 569 samples x 30 measurements, plus `target` (0 = malignant, 1 = benign) and `diagnosis`
- `YT13_decision_tree.py` — 20% test split, stratified, `random_state=42` (same split as Episode 22)

Real, public teaching dataset (not synthetic). Teaching example only — not a medical tool.

## Run it

```bash
pip install pandas scikit-learn
python YT13_decision_tree.py
```

## Result

- Accuracy 0.9123 (104/114 correct); malignant caught 39 of 42, 7 false alarms
- Same result as the Episode 22 comparison table
