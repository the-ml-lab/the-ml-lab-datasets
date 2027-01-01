# YT14 — Ensemble Learning

Classification Episode 14 · The ML Lab

Find our GitHub repository in our bio - dataset YT14 is in the youtube folder, try the code yourself.

## Files

- `YT14_breast_cancer_dataset.csv` — scikit-learn breast cancer dataset, 569 samples x 30 measurements, plus `target` (0 = malignant, 1 = benign) and `diagnosis`
- `YT14_ensemble_voting.py` — 20% test split, stratified, `random_state=42` (same split as Episode 22)

Real, public teaching dataset (not synthetic). Teaching example only — not a medical tool.

## Run it

```bash
pip install pandas scikit-learn
python YT14_ensemble_voting.py
```

## Result

- Voting team accuracy 0.9649 (110/114); malignant caught 39 of 42, 1 false alarm
- Team beats the single decision tree (0.9123)
