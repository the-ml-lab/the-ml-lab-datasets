"""TK19 Voting Classifier - bank subscription (synthetic).
Run from this folder: python TK19_voting_classifier_bank.py
"""
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

df = pd.read_csv("TK19_bank_subscription.csv")
X = df.drop(columns=["subscribed"])
y = df["subscribed"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y)

# Three models vote together. Soft voting uses probabilities.
logreg = Pipeline([("scaler", StandardScaler()),
    ("m", LogisticRegression(max_iter=1000))])
forest = RandomForestClassifier(n_estimators=300, random_state=42)
svc = Pipeline([("scaler", StandardScaler()),
    ("m", SVC(probability=True))])
for name, single in [("Logistic", logreg), ("Forest", forest), ("SVM", svc)]:
    single.fit(X_train, y_train)
    print(name, round(accuracy_score(y_test, single.predict(X_test)), 3))
model = VotingClassifier(
    [("logreg", logreg), ("forest", forest), ("svc", svc)],
    voting="soft")
model.fit(X_train, y_train)
pred = model.predict(X_test)
print("Voting accuracy:", round(accuracy_score(y_test, pred), 3))
caught = int(((pred == 1) & (y_test == 1)).sum())
print("Subscribers caught:", caught, "of", int(y_test.sum()))
