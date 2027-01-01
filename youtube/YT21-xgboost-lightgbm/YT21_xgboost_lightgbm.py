"""YT21 - Episode 21: XGBoost vs LightGBM on the breast cancer dataset.
Install: pip install scikit-learn xgboost lightgbm
Note: in this dataset 0 = malignant, 1 = benign, so F1 uses pos_label=0.
This is a teaching example, not a medical tool."""
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

df = pd.read_csv("YT21_breast_cancer_dataset.csv")
X = df.drop(columns=["target", "target_name"]).to_numpy()
y = df["target"].to_numpy()            # 569 samples, 30 features
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
print("Train:", len(X_train), " Test:", len(X_test),
      " malignant in test:", int((y_test == 0).sum()))

models = {
    "XGBoost": XGBClassifier(n_estimators=300, max_depth=3,
                             learning_rate=0.05, subsample=0.9,
                             colsample_bytree=0.9,
                             eval_metric="logloss", random_state=42, n_jobs=1),
    "LightGBM": LGBMClassifier(n_estimators=300, max_depth=3,
                               learning_rate=0.05, subsample=0.9,
                               colsample_bytree=0.9,
                               random_state=42, verbose=-1, n_jobs=1),
}
for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    print(f"\n{name}")
    print("  accuracy       :", round(accuracy_score(y_test, pred), 4))
    print("  F1 (malignant) :", round(f1_score(y_test, pred, pos_label=0), 4))
    print("  confusion matrix, rows actual [malignant, benign]:")
    print("   ", confusion_matrix(y_test, pred).tolist())
    top = sorted(zip(df.columns[:-2], model.feature_importances_),
                 key=lambda z: -z[1])[:3]
    print("  top features   :", [(str(a), round(float(b), 3)) for a, b in top])
