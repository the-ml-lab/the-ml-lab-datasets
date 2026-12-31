"""TK13 Gradient Boosting - subscription renewal (synthetic).
Run from this folder: python TK13_gradient_boosting_renewal.py
"""
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score

df = pd.read_csv("TK13_subscription_renewal.csv")
X = df.drop(columns=["renewed"])
y = df["renewed"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y)

# Many small trees. Each new tree fixes old mistakes.
model = GradientBoostingClassifier(random_state=42)
model.fit(X_train, y_train)
pred = model.predict(X_test)
print("Accuracy:", round(accuracy_score(y_test, pred), 3))
caught = int(((pred == 1) & (y_test == 1)).sum())
print("Renewals caught:", caught, "of", int(y_test.sum()))
