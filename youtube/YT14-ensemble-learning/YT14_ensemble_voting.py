"""Episode 14: Ensemble Learning - a voting team on breast cancer data.
Logistic regression + decision tree + KNN vote together (soft voting).
569 samples, 20% test split (random_state=42), same split as Episode 22.
Teaching example only - not a medical tool.
"""
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import VotingClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

data = pd.read_csv("YT14_breast_cancer_dataset.csv")
X = data.drop(columns=["target", "target_name", "diagnosis"], errors="ignore")
y = data["target"]  # 0 = malignant, 1 = benign, as in scikit-learn
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

members = {
    "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
}
for name, member in members.items():
    member.fit(X_train, y_train)
    print(f"{name}: accuracy = {accuracy_score(y_test, member.predict(X_test)):.4f}")

model = VotingClassifier(estimators=list(members.items()), voting="soft")
model.fit(X_train, y_train)
print("Voting ensemble (the team):")

predicted = model.predict(X_test)
cm = confusion_matrix(y_test, predicted)  # rows/cols: malignant, benign
tp, fn, fp, tn = cm[0,0], cm[0,1], cm[1,0], cm[1,1]
print(f"Accuracy = {accuracy_score(y_test, predicted):.4f} "
      f"({tp + tn}/{len(y_test)} correct)")
print(f"Malignant caught = {tp} of {tp + fn}; false alarms = {fp}")
