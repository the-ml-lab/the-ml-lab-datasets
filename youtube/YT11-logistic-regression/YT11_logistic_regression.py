"""Episode 11: Logistic Regression - will the student pass?
10 students, hours studied -> passed (1) or failed (0), as in the video.
Teaching example with made-up student data.
"""
import pandas as pd
from sklearn.linear_model import LogisticRegression

data = pd.read_csv("YT11_student_study_hours.csv")
X = data[["hours_studied"]]
y = data["passed"]

model = LogisticRegression()
model.fit(X, y)

print(f"Weight = {model.coef_[0][0]:.2f} per hour")
print(f"Intercept = {model.intercept_[0]:.2f}")
for hours in [2, 5, 8]:
    prob = model.predict_proba([[hours]])[0][1]
    print(f"{hours} hours: pass probability = {prob:.2f}")
print("Predictions for 2, 5, 8 hours:", list(model.predict([[2], [5], [8]])))
print(f"Accuracy on the 10 students = {model.score(X, y):.1f}")
