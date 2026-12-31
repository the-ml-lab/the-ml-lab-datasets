"""TK05 GridSearchCV - diabetes risk (synthetic, not medical advice).
First time: let the computer try SVM settings and pick the best.
Run from this folder (tiktok/TK05-gridsearchcv/): python TK05_gridsearch_svm.py
"""
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

# Step 1: Load. X is the clues. y is the answer: diabetes, yes or no.
df = pd.read_csv("TK05_diabetes_risk.csv")
X = df.drop(columns=["diabetes"])  # the clues
y = df["diabetes"]  # the answer

# Step 2: Split. 75% to learn, 25% to test.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y)

# Step 3: Settings to try. GridSearchCV tests every combination.
pipe = Pipeline([("scaler", StandardScaler()),
                 ("svc", SVC(class_weight="balanced"))])
grid = {"svc__C": [0.1, 1, 10], "svc__gamma": ["scale", 0.1]}
search = GridSearchCV(pipe, grid, cv=5, scoring="balanced_accuracy")

# Step 4: Search. The computer tries the settings for you.
search.fit(X_train, y_train)
print("Best settings:", search.best_params_)

# Step 5: Predict the test people and check the score.
pred = search.predict(X_test)
print("Accuracy:", round(accuracy_score(y_test, pred), 3))
caught = int(((pred == 1) & (y_test == 1)).sum())
print("Diabetes cases caught:", caught, "of", int(y_test.sum()))
