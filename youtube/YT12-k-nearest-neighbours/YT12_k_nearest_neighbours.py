"""Episode 12: K-Nearest Neighbours - apple or orange?
10 fruits (5 apples, 5 oranges) with size and sweetness, as in the video.
New fruit: size 8.6, sweetness 5.5. Teaching example, made-up fruit data.
"""
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier

data = pd.read_csv("YT12_fruits.csv")
X = data[["size", "sweetness"]]
y = data["fruit"]
new_fruit = [[8.6, 5.5]]

for k in [1, 3, 5]:
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X, y)
    proba = model.predict_proba(new_fruit)[0]
    print(f"K={k}: prediction = {model.predict(new_fruit)[0]} "
          f"(apple {proba[list(model.classes_).index('apple')]:.0%}, "
          f"orange {proba[list(model.classes_).index('orange')]:.0%})")
