"""TK14 Support Vector Machine - email spam (synthetic).
Run from this folder: python TK14_svm_email_spam.py
"""
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

df = pd.read_csv("TK14_email_spam.csv")
X = df.drop(columns=["spam"])
y = df["spam"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y)

# SVM draws the widest safe line between spam and honest.
model = Pipeline([("scaler", StandardScaler()),
    ("svc", SVC())])
model.fit(X_train, y_train)
pred = model.predict(X_test)
print("Accuracy:", round(accuracy_score(y_test, pred), 3))
caught = int(((pred == 1) & (y_test == 1)).sum())
print("Spam caught:", caught, "of", int(y_test.sum()))
