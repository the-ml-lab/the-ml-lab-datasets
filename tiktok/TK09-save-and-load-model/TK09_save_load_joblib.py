"""TK09 Save and Load a Model - employee attrition (synthetic).
First time: train once, save the model, load it, predict a new person.
Run from this folder (tiktok/TK09-save-and-load-model/): python TK09_save_load_joblib.py
"""
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Step 1: Load. X is the clues. y is the answer: left, yes or no.
df = pd.read_csv("TK09_employee_attrition.csv")
X = df.drop(columns=["left_company"])  # the clues
y = df["left_company"]  # the answer

# Step 2: Split. 75% to learn, 25% to test.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y)

# Step 3: Train. Pipeline scales and trains in one object.
model = Pipeline([("scaler", StandardScaler()),
                  ("logreg", LogisticRegression(max_iter=1000))])
model.fit(X_train, y_train)  # learn the pattern
print("Accuracy:", round(
    accuracy_score(y_test, model.predict(X_test)), 3))

# Step 4: Save the trained model to a file, then load it back.
joblib.dump(model, "TK09_model.joblib")
loaded = joblib.load("TK09_model.joblib")

# Step 5: Predict one new employee with the loaded model.
new_employee = pd.DataFrame(
    [[0.35, 55, 0, 1.5, 0, 60]], columns=X.columns)
risk = loaded.predict_proba(new_employee)[0][1]
print("New employee leaving risk:", round(risk, 3))
print("Prediction (1 = leave):", int(loaded.predict(new_employee)[0]))
