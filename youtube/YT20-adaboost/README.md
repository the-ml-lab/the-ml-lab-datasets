# YT20 — AdaBoost Classifier

Dataset and code for **The ML Lab, Classification Episode 20: AdaBoost Classifier**.

## Files
- `YT20_breast_cancer_dataset.csv` — the dataset used in the video: 569 samples
  from scikit-learn's `load_breast_cancer`, 30 numeric measurements per sample,
  with `target` (0 = malignant, 1 = benign) and `target_name`.
  This is a standard built-in scikit-learn dataset, not synthetic data.
  **For learning only — never use it for real medical diagnosis.**
- `YT20_adaboost.py` — the exact code shown in the video. It compares one
  depth-1 decision stump against `AdaBoostClassifier` with 50 stumps.

## Run it
```bash
pip install scikit-learn
python YT20_adaboost.py
```

## Expected output (matches the video)
```
one stump: 0.923
AdaBoost : 0.965
```
Train/test split: 426 train / 143 test (`test_size=0.25`, `random_state=42`, stratified).
One stump: 132/143 correct. AdaBoost (50 stumps): 138/143 correct.

Try it yourself: change `n_estimators` and watch the accuracy move.
