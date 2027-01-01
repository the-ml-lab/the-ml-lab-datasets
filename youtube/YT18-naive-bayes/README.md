# YT18 — Naive Bayes

Classification Episode 18 · The ML Lab

Find our GitHub repository in our bio - dataset YT18 is in the youtube folder, try the code yourself.

## Files

- `YT18_newsgroups_posts.csv` — export of the data used in the video:
  1,972 real discussion posts from the scikit-learn 20 Newsgroups
  dataset, two categories only (`comp.graphics` and
  `rec.sport.hockey`), with `split` (train/test), `category` and `text`
  columns. Headers, footers and quotes are removed, exactly as in the
  video. This is a real, public dataset (not synthetic).
  1,184 training posts, 788 test posts.
- `naive_bayes_text.py` — the exact code from the video. It fetches the
  same two categories from scikit-learn (downloads on first run, then
  cached), counts words with `CountVectorizer`, and classifies with
  `MultinomialNB`.

## Run it

```bash
pip install scikit-learn
python naive_bayes_text.py
```

## Result in the video

- Accuracy = 0.968 on 788 unseen test posts (96.8%)
- Graphics: 379 of 389 correct · Hockey: 384 of 399 correct
- Vocabulary learned: 8,312 words
- Note from the video: Naive Bayes probabilities are usually
  overconfident — trust the winning class, not the exact percentage.
