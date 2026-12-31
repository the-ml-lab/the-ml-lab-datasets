# TK15 Naive Bayes: Review Sentiment

Find our GitHub repository in our bio - dataset TK15 is in the tiktok folder, try the code yourself.

1,600 synthetic product reviews. Answer positive: 1 = positive, 0 = negative.
All data is **synthetic** with a fixed seed. It does not describe real people.

## Files
- `TK15_review_sentiment.csv` - the dataset, exactly as shown in the video
- `TK15_naive_bayes_sentiment.py` - the same beginner Python code as the video

## Columns
- `word_great_count` - times the word great appears
- `word_love_count` - times the word love appears
- `word_bad_count` - times the word bad appears
- `word_terrible_count` - times the word terrible appears
- `word_delivery_count` - times the word delivery appears
- `word_price_count` - times the word price appears
- `positive` - answer: 1 positive, 0 negative

## Run it
```bash
pip install -r ../../requirements.txt
cd tiktok/TK15-naive-bayes
python TK15_naive_bayes_sentiment.py
```

Expected result: Accuracy: 0.807 (about 81 of 100 correct); positive caught 196 of 227.
