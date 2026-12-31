"""TK07 Confusion Matrix - payment fraud (synthetic).
First time: train a model, then count the four boxes.
Run from this folder (tiktok/TK07-confusion-matrix/): python TK07_confusion_matrix_fraud.py
"""
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, accuracy_score

# Step 1: Load. X is the clues. y is the answer: fraud, yes or no.
df = pd.read_csv("TK07_payment_fraud.csv")
X = df.drop(columns=["fraud"])  # the clues
y = df["fraud"]  # the answer

# Step 2: Split. 75% to learn, 25% to test.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y)

# Step 3: Train the random forest. fit means learn the pattern.
model = RandomForestClassifier(
    n_estimators=300, class_weight="balanced", random_state=42)
model.fit(X_train, y_train)

# Step 4: Predict the test payments.
pred = model.predict(X_test)

# Step 5: Count the four boxes.
tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
print("Accuracy:", round(accuracy_score(y_test, pred), 3))
print("Fraud caught:", tp, "of", tp + fn)
print("Fraud missed:", fn)
print("False alarms:", fp)
print("Honest payments correct:", tn)
