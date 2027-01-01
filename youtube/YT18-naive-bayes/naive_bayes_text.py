"""Naive Bayes text classification: computer graphics vs ice hockey posts.

Dataset: sklearn 20 Newsgroups, two categories only.
  0 = comp.graphics, 1 = rec.sport.hockey
Headers, footers and quotes are removed so the model learns from the
message text itself. The dataset downloads on first run, then is cached.
"""
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, confusion_matrix

categories = ["comp.graphics", "rec.sport.hockey"]
train = fetch_20newsgroups(
    subset="train", categories=categories,
    remove=("headers", "footers", "quotes"),
)
test = fetch_20newsgroups(
    subset="test", categories=categories,
    remove=("headers", "footers", "quotes"),
)

# CountVectorizer turns each post into word counts.
# MultinomialNB is the Naive Bayes version built for counts.
model = make_pipeline(
    CountVectorizer(stop_words="english", min_df=2),
    MultinomialNB(),
)
model.fit(train.data, train.target)
predicted = model.predict(test.data)

print(f"Train posts: {len(train.data)}  Test posts: {len(test.data)}")
print(f"Test set: {int((test.target == 0).sum())} graphics, "
      f"{int((test.target == 1).sum())} hockey")
print(f"Vocabulary: {len(model[0].vocabulary_)} words")
print(f"Accuracy = {accuracy_score(test.target, predicted):.3f}")
print("Confusion matrix (rows = true, columns = predicted):")
print(confusion_matrix(test.target, predicted))

examples = [
    "The hockey team scored two goals in the final game",
    "This graphics card renders 3D images very fast",
]
for text in examples:
    label = categories[model.predict([text])[0]]
    print(f"{text!r} -> {label}")
