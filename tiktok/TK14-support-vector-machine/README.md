# TK14 Support Vector Machine: Email Spam

Find our GitHub repository in our bio - dataset TK14 is in the tiktok folder, try the code yourself.

1,500 synthetic emails. Answer spam: 1 = spam, 0 = honest email.
All data is **synthetic** with a fixed seed. It does not describe real people.

## Files
- `TK14_email_spam.csv` - the dataset, exactly as shown in the video
- `TK14_svm_email_spam.py` - the same beginner Python code as the video

## Columns
- `word_free_count` - times the word free appears
- `word_win_count` - times the word win appears
- `links_count` - number of links
- `exclamation_count` - exclamation marks
- `capital_letter_ratio` - share of capital letters
- `known_sender` - 1 = known sender, 0 = unknown
- `spam` - answer: 1 spam, 0 honest

## Run it
```bash
pip install -r ../../requirements.txt
cd tiktok/TK14-support-vector-machine
python TK14_svm_email_spam.py
```

Expected result: Accuracy: 0.891 (about 89 of 100 correct); spam caught 90 of 117.
