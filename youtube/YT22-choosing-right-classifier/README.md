# YT22 — Choosing the Right Classifier

Dataset and code for **The ML Lab, Classification Episode 22: Choosing the Right Classifier**.

## Files
- `YT22_breast_cancer_dataset.csv` — the common dataset used in the video:
  569 samples from scikit-learn's `load_breast_cancer`, 30 numeric measurements
  per sample, with `target` (0 = malignant, 1 = benign) and `target_name`.
  This is a standard built-in scikit-learn dataset, not synthetic data.
  **For learning only — never use it for real medical diagnosis.**
- `YT22_choosing_right_classifier.py` — the code from the video. It compares
  ten classifiers (Logistic Regression, KNN, Decision Tree, Random Forest,
  Gradient Boosting, SVM, Naive Bayes, Neural Network, AdaBoost, XGBoost)
  on one identical split, with scaling inside pipelines where needed.

## Run it
```bash
pip install scikit-learn pandas xgboost
python YT22_choosing_right_classifier.py
```

## Expected output (matches the video)
```
Train: 455  Test: 114

Model                   Accuracy  F1 malignant   Correct
Logistic Regression       0.9825        0.9762  112/114
SVM                       0.9825        0.9762  112/114
Neural Network            0.9561        0.9425  109/114
KNN                       0.9561        0.9398  109/114
Gradient Boosting         0.9561        0.9383  109/114
AdaBoost                  0.9561        0.9383  109/114
XGBoost                   0.9561        0.9383  109/114
Random Forest             0.9474        0.9286  108/114
Naive Bayes               0.9386        0.9157  107/114
Decision Tree             0.9123        0.8864  104/114
```
Train/test split: 455 train / 114 test (`test_size=0.2`, `random_state=42`, stratified).
There is no single best classifier: the simple models win on this dataset.
In real work, compare with cross-validation, not one split.

Try it yourself: change `random_state` in the split and watch the ranking shuffle.
