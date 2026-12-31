"""TK12 Decision Tree - credit approval (synthetic).
Run from this folder: python TK12_decision_tree_credit.py
"""
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import accuracy_score

df = pd.read_csv("TK12_credit_approval.csv")
X = df.drop(columns=["approved"])  # clues
y = df["approved"]  # answer
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y)

# A small tree, only 4 questions deep, so we can read it.
model = DecisionTreeClassifier(max_depth=4, random_state=42)
model.fit(X_train, y_train)
pred = model.predict(X_test)
print("Accuracy:", round(accuracy_score(y_test, pred), 3))
caught = int(((pred == 1) & (y_test == 1)).sum())
print("Approved caught:", caught, "of", int(y_test.sum()))
print(export_text(model, feature_names=list(X.columns), max_depth=2))
