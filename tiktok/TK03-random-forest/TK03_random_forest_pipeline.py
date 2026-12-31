"""TK03 Random Forest - loan default (synthetic).
First time: load, split, pipeline (scale + train together), predict, score.
Run from this folder (tiktok/TK03-random-forest/): python TK03_random_forest_pipeline.py
"""
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Step 1: Load. X is the clues. y is the answer: default, yes or no.
df = pd.read_csv("TK03_loan_default.csv")
X = df.drop(columns=["default"])  # the clues
y = df["default"]  # the answer

# Step 2: Split. 75% to learn, 25% to test.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y)

# Step 3: Train. A pipeline does scaling and training in one object.
model = Pipeline([
    ("scaler", StandardScaler()),
    ("forest", RandomForestClassifier(
        n_estimators=300, class_weight="balanced", random_state=42))])
model.fit(X_train, y_train)  # learn the pattern

# Step 4: Predict the test applicants.
pred = model.predict(X_test)

# Step 5: Check the score and the top clue.
print("Accuracy:", round(accuracy_score(y_test, pred), 3))
caught = int(((pred == 1) & (y_test == 1)).sum())
print("Defaults caught:", caught, "of", int(y_test.sum()))
importance = model.named_steps["forest"].feature_importances_
top = X.columns[importance.argmax()]
print("Top clue:", top)
