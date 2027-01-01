# YT17 — Support Vector Machines (SVM)

Classification Episode 17 · The ML Lab

Find our GitHub repository in our bio - dataset YT17 is in the youtube folder, try the code yourself.

## Files

- `YT17_breast_cancer.csv` — export of the dataset used in the video:
  the scikit-learn breast cancer dataset, 569 samples × 30 measurements,
  plus `malignant` (1 = malignant, 0 = benign) and `diagnosis` columns.
  212 malignant, 357 benign. This is a real, public teaching dataset
  (not synthetic). Teaching example only — not a medical tool.
- `svm_breast_cancer.py` — the exact code from the video. It loads the
  same dataset from scikit-learn, splits off 30% for testing
  (stratified, `random_state=42`), scales the measurements, and trains
  an RBF-kernel SVM (`SVC(C=1.0, class_weight="balanced")`).

## Run it

```bash
pip install scikit-learn
python svm_breast_cancer.py
```

## Result in the video

- Accuracy = 0.982 on 171 unseen test samples (98.2%)
- Recall = 0.969 — 62 of 64 malignant cases caught, 2 missed, 1 false alarm
- Support vectors: 100 of 398 training samples
