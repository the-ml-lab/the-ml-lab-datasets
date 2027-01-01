"""Episode 16: Gradient Boosting on the breast cancer dataset.
Small trees fix the mistakes of the trees before them.
569 samples, 20% test split (random_state=42), same split as Episode 22.
Teaching example only - not a medical tool.
"""
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

data = pd.read_csv("YT16_breast_cancer_dataset.csv")
X = data.drop(columns=["target", "target_name", "diagnosis"], errors="ignore")
y = data["target"]  # 0 = malignant, 1 = benign, as in scikit-learn
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

model = GradientBoostingClassifier(random_state=42)
model.fit(X_train, y_train)
print("Trees used:", model.n_estimators, " Learning rate:", model.learning_rate)

predicted = model.predict(X_test)
cm = confusion_matrix(y_test, predicted)  # rows/cols: malignant, benign
tp, fn, fp, tn = cm[0,0], cm[0,1], cm[1,0], cm[1,1]
print(f"Accuracy = {accuracy_score(y_test, predicted):.4f} "
      f"({tp + tn}/{len(y_test)} correct)")
print(f"Malignant caught = {tp} of {tp + fn}; false alarms = {fp}")
