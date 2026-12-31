"""TK15 Naive Bayes - review sentiment (synthetic).
Run from this folder: python TK15_naive_bayes_sentiment.py
"""
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

df = pd.read_csv("TK15_review_sentiment.csv")
X = df.drop(columns=["positive"])  # word counts
y = df["positive"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y)

# Naive Bayes counts words: great and love vote positive.
model = MultinomialNB()
model.fit(X_train, y_train)
pred = model.predict(X_test)
print("Accuracy:", round(accuracy_score(y_test, pred), 3))
caught = int(((pred == 1) & (y_test == 1)).sum())
print("Positive caught:", caught, "of", int(y_test.sum()))
