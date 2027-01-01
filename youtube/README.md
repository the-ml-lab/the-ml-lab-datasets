# YouTube datasets and code

Datasets and runnable Python code for The ML Lab YouTube coding videos will appear here.

Video and dataset IDs start with **YT**: YT01, YT02, YT03, ...

**One folder per video**, like the TikTok folders: `YT01-<topic>/`
containing the dataset CSV, the Python code and a README together.
Each video shows its YT ID. Find the same ID folder here, download the
dataset, run the code from inside the folder, and try it yourself.

Dataset type is stated in each folder README. YT13-YT22 use standard public scikit-learn teaching datasets (breast cancer, 20 Newsgroups and digits), not synthetic data; teaching examples only, not medical tools.

## Classification Ep11-Ep22
- YT11 Episode 11: Logistic Regression - 10 students, weight 0.91, accuracy 0.8
- YT12 Episode 12: K-Nearest Neighbours - 10 fruits, K=1/3 orange, K=5 apple
- YT13 Episode 13: Decision Trees - Accuracy 0.9123, malignant 39/42
- YT14 Episode 14: Ensemble Learning - Voting team accuracy 0.9649, malignant 39/42
- YT15 Episode 15: Random Forests - Accuracy 0.9474, malignant 39/42
- YT16 Episode 16: Gradient Boosting - Accuracy 0.9561, malignant 38/42
- YT17 Episode 17: Support Vector Machines Explained: The Widest Margin - Accuracy 0.982, malignant recall 62/64, 100 support vectors
- YT18 Episode 18: Naive Bayes Explained: Words That Vote - Accuracy 0.968 on newsgroups text, confusion [[379,10],[15,384]]
- YT19 Episode 19: Neural Network Classifier Explained: Layers That Learn - MLP digits 441/450 = 98.0% scaled vs 96.2% unscaled
- YT20 Episode 20: AdaBoost Explained: Weak Learners, Strong Team - Stump 92.3% to AdaBoost 96.5% (138/143)
- YT21 Episode 21: XGBoost and LightGBM Explained: Boosting at Speed - LightGBM 0.9649, XGBoost 0.9561, one-case difference
- YT22 Episode 22: Choosing the Right Classifier: 10 Models Compared - Logistic/SVM 0.9825 best, Decision Tree 0.9123, no single best
