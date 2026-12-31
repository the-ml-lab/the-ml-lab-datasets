"""TK11 K-Nearest Neighbours - gym plan (synthetic).
1. Load  2. Split  3. Scale + train  4. Predict  5. Score
Run from this folder: python TK11_knn_gym_plan.py
"""
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

# Step 1: Load. X is the clues, y is the answer: gym plan.
df = pd.read_csv("TK11_gym_plan.csv")
X = df.drop(columns=["gym_plan"])
y = df["gym_plan"]

# Step 2: Split. 75% learn, 25% test.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y)

# Step 3: Scale, then train. KNN looks at the 5 nearest members.
model = Pipeline([("scaler", StandardScaler()),
    ("knn", KNeighborsClassifier(n_neighbors=5))])
model.fit(X_train, y_train)

# Steps 4-5: Predict and score.
pred = model.predict(X_test)
print("Accuracy:", round(accuracy_score(y_test, pred), 3))
