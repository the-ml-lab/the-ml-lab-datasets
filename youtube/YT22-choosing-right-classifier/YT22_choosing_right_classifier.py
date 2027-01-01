"""YT22 - Episode 22: compare 10 classifiers fairly on one dataset, one split.
Install: pip install scikit-learn xgboost
Note: in this dataset 0 = malignant, 1 = benign, so F1 uses pos_label=0.
Scaling is inside a pipeline where the model needs it, so the scaler
never sees the test data. Teaching example, not a medical tool."""
import warnings
warnings.filterwarnings("ignore")
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (RandomForestClassifier,
                              GradientBoostingClassifier,
                              AdaBoostClassifier)
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, f1_score

df = pd.read_csv("YT22_breast_cancer_dataset.csv")
X = df.drop(columns=["target", "target_name"]).to_numpy()
y = df["target"].to_numpy()            # 569 samples, 30 features
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
print("Train:", len(X_train), " Test:", len(X_test))

models = {
    "Logistic Regression": make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=1000)),
    "KNN": make_pipeline(
        StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(
        n_estimators=300, random_state=42, n_jobs=1),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    "SVM": make_pipeline(StandardScaler(), SVC()),
    "Naive Bayes": GaussianNB(),
    "Neural Network": make_pipeline(
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(64,), max_iter=1000,
                      random_state=42)),
    "AdaBoost": AdaBoostClassifier(random_state=42),
    "XGBoost": XGBClassifier(n_estimators=300, max_depth=3,
                             learning_rate=0.05, subsample=0.9,
                             colsample_bytree=0.9,
                             eval_metric="logloss", random_state=42, n_jobs=1),
}
rows = []
for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    rows.append((name, accuracy_score(y_test, pred),
                 f1_score(y_test, pred, pos_label=0)))

print(f"\n{'Model':<22} {'Accuracy':>9} {'F1 malignant':>13} {'Correct':>9}")
for name, acc, f1 in sorted(rows, key=lambda r: (-r[1], -r[2])):
    print(f"{name:<22} {acc:>9.4f} {f1:>13.4f} "
          f"{round(acc * len(y_test)):>4}/{len(y_test)}")
