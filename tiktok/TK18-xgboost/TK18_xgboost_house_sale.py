"""TK18 XGBoost - house sale (synthetic).
Install first: pip install xgboost
Run from this folder: python TK18_xgboost_house_sale.py
"""
import pandas as pd
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score

df = pd.read_csv("TK18_house_sale.csv")
X = df.drop(columns=["sold_30_days"])
y = df["sold_30_days"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y)

# XGBoost: fast boosted trees, each fixing old mistakes.
model = XGBClassifier(n_estimators=200, max_depth=4,
    learning_rate=0.06, subsample=0.9,
    colsample_bytree=0.9, eval_metric="logloss")
model.fit(X_train, y_train)
pred = model.predict(X_test)
print("Accuracy:", round(accuracy_score(y_test, pred), 3))
caught = int(((pred == 1) & (y_test == 1)).sum())
print("Sold caught:", caught, "of", int(y_test.sum()))
