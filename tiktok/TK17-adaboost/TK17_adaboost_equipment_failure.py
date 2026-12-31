"""TK17 AdaBoost - equipment failure (synthetic).
Run from this folder: python TK17_adaboost_equipment_failure.py
"""
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import AdaBoostClassifier
from sklearn.metrics import accuracy_score

df = pd.read_csv("TK17_equipment_failure.csv")
X = df.drop(columns=["failure"])
y = df["failure"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y)

# AdaBoost: weak learners focus on machines they got wrong.
model = AdaBoostClassifier(random_state=42)
model.fit(X_train, y_train)
pred = model.predict(X_test)
print("Accuracy:", round(accuracy_score(y_test, pred), 3))
caught = int(((pred == 1) & (y_test == 1)).sum())
print("Failures caught:", caught, "of", int(y_test.sum()))
