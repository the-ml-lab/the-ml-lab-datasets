"""TK01 Logistic Regression - customer churn (synthetic).

Your first logistic regression model, step by step:
1. Load the data
2. Split it into learning data and test data
3. Train the model
4. Predict the test customers
5. Check the score

Run this file from this folder (tiktok/TK01-logistic-regression/):
    python TK01_logistic_regression.py
"""
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Step 1: Load the data.
# X is the clues about each customer. y is the answer: churn, yes or no.
df = pd.read_csv(
    "TK01_customer_churn.csv")
X = df.drop(columns=["churn"])  # the clues
y = df["churn"]  # the answer

# Step 2: Split the data.
# 75% is for learning. 25% is for testing, like exam questions
# the model has not seen before.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y)

# Step 3: Train the model.
# Scaling puts the numbers on a similar scale.
# fit means: learn the pattern from the learning customers.
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)  # learn

# Step 4: Predict the test customers.
pred = model.predict(X_test)

# Step 5: Check the score.
print("Accuracy:", accuracy_score(y_test, pred))
caught = int(((pred == 1) & (y_test == 1)).sum())
print("Churners caught:", caught, "of",
      int(y_test.sum()))
