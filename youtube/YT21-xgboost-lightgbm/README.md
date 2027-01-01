# YT21 — XGBoost and LightGBM

Dataset and code for **The ML Lab, Classification Episode 21: XGBoost and LightGBM**.

## Files
- `YT21_breast_cancer_dataset.csv` — the dataset used in the video: 569 samples
  from scikit-learn's `load_breast_cancer`, 30 numeric measurements per sample,
  with `target` (0 = malignant, 1 = benign) and `target_name`.
  This is a standard built-in scikit-learn dataset, not synthetic data.
  **For learning only — never use it for real medical diagnosis.**
- `YT21_xgboost_lightgbm.py` — the code from the video. It trains
  `XGBClassifier` and `LGBMClassifier` (300 trees, depth 3, learning rate 0.05)
  on the same split and prints accuracy, F1 for the malignant class,
  confusion matrices and top features.

## Run it
```bash
pip install scikit-learn pandas xgboost lightgbm
python YT21_xgboost_lightgbm.py
```

## Expected output (matches the video)
```
Train: 455  Test: 114  malignant in test: 42

XGBoost
  accuracy       : 0.9561
  F1 (malignant) : 0.9383
LightGBM
  accuracy       : 0.9649
  F1 (malignant) : 0.9512
```
Train/test split: 455 train / 114 test (`test_size=0.2`, `random_state=42`, stratified).
XGBoost: 109/114 correct. LightGBM: 110/114 correct — one case apart,
effectively a tie on this small test set.

Try it yourself: change `learning_rate` or `max_depth` and watch the scores move.
