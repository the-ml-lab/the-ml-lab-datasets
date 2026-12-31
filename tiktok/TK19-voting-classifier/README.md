# TK19 Voting Classifier: Bank Subscription

Find our GitHub repository in our bio - dataset TK19 is in the tiktok folder, try the code yourself.

1,400 synthetic bank customers. Answer subscribed: 1 = subscribed, 0 = did not subscribe.
All data is **synthetic** with a fixed seed. It does not describe real people.

## Files
- `TK19_bank_subscription.csv` - the dataset, exactly as shown in the video
- `TK19_voting_classifier_bank.py` - the same beginner Python code as the video

## Columns
- `age_years` - age in years
- `balance_gbp` - balance in pounds
- `campaign_calls` - campaign calls
- `previous_contacts` - previous contacts
- `previous_success` - 1 = subscribed before, 0 = no
- `subscribed` - answer: 1 subscribed, 0 did not

## Run it
```bash
pip install -r ../../requirements.txt
cd tiktok/TK19-voting-classifier
python TK19_voting_classifier_bank.py
```

Expected result: Voting accuracy: 0.766 (about 77 of 100 correct); best single model 0.769 - the team is close, not magic.
