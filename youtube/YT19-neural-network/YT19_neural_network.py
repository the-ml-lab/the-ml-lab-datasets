from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score
X, y = load_digits(return_X_y=True)  # 1797 x 64
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y)
model = make_pipeline(
    StandardScaler(),                 # scale first!
    MLPClassifier(hidden_layer_sizes=(64,),
                  max_iter=500, random_state=42))
model.fit(X_train, y_train)
pred = model.predict(X_test)
print('correct:', (pred == y_test).sum(), '/', len(y_test))
print('accuracy:', round(accuracy_score(y_test, pred), 3))
