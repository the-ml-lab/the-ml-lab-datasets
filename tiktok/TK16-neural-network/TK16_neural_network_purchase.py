"""TK16 Neural Network - customer purchase (synthetic).
Run from this folder: python TK16_neural_network_purchase.py
"""
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

df = pd.read_csv("TK16_customer_purchase.csv")
X = df.drop(columns=["purchased"])
y = df["purchased"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y)

# Two hidden layers: 32 then 16 small decision units.
model = Pipeline([("scaler", StandardScaler()),
    ("mlp", MLPClassifier(hidden_layer_sizes=(32, 16),
        max_iter=1000, random_state=42))])
model.fit(X_train, y_train)
pred = model.predict(X_test)
print("Accuracy:", round(accuracy_score(y_test, pred), 3))
caught = int(((pred == 1) & (y_test == 1)).sum())
print("Buyers caught:", caught, "of", int(y_test.sum()))
