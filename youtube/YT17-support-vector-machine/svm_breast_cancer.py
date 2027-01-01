"""Support Vector Machine (SVM) on the breast cancer dataset.

Dataset: sklearn load_breast_cancer (569 samples, 30 measurements).
Positive class: malignant (we set y = 1 for malignant, 0 for benign).
Test split: 30%, stratified, random_state=42.
Teaching example only - not a medical tool.
"""
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, recall_score, confusion_matrix

data = load_breast_cancer()
X = data.data
y = (data.target == 0).astype(int)  # 1 = malignant, 0 = benign

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y
)

# Scale first: SVM distances are meaningless if one feature is huge.
# class_weight="balanced" makes the rarer malignant class count more.
model = make_pipeline(
    StandardScaler(),
    SVC(kernel="rbf", C=1.0, class_weight="balanced"),
)
model.fit(X_train, y_train)
predicted = model.predict(X_test)

tn, fp, fn, tp = confusion_matrix(y_test, predicted).ravel()
print(f"Dataset: breast cancer, {len(y)} samples, {X.shape[1]} measurements")
print(f"Classes: {int(y.sum())} malignant, {int((1 - y).sum())} benign")
print(f"Train/test split: {len(y_train)} train / {len(y_test)} test "
      f"(30% test, stratified, random_state=42)")
print(f"Test set: {int(y_test.sum())} malignant, {int((1 - y_test).sum())} benign")
print(f"Accuracy = {accuracy_score(y_test, predicted):.3f}")
print(f"Recall (malignant caught) = {recall_score(y_test, predicted):.3f} "
      f"({tp} of {tp + fn})")
print(f"Confusion: TP={tp} FN={fn} FP={fp} TN={tn}")
print(f"Support vectors: {int(model[-1].n_support_.sum())} of {len(y_train)} "
      f"training samples")
