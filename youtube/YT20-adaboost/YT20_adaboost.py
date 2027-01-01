from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import AdaBoostClassifier
from sklearn.metrics import accuracy_score
X, y = load_breast_cancer(return_X_y=True)  # 569 x 30
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y)
stump = DecisionTreeClassifier(max_depth=1,
                               random_state=42)
stump.fit(X_train, y_train)
print('one stump:', round(accuracy_score(
      y_test, stump.predict(X_test)), 3))
ada = AdaBoostClassifier(
    estimator=DecisionTreeClassifier(max_depth=1),
    n_estimators=50, random_state=42)
ada.fit(X_train, y_train)
print('AdaBoost :', round(accuracy_score(
      y_test, ada.predict(X_test)), 3))
