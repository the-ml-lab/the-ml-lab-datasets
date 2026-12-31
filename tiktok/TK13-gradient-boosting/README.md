# TK13 Gradient Boosting: Subscription Renewal

Find our GitHub repository in our bio - dataset TK13 is in the tiktok folder, try the code yourself.

1,200 synthetic subscribers. Answer renewed: 1 = renewed, 0 = cancelled.
All data is **synthetic** with a fixed seed. It does not describe real people.

## Files
- `TK13_subscription_renewal.csv` - the dataset, exactly as shown in the video
- `TK13_gradient_boosting_renewal.py` - the same beginner Python code as the video

## Columns
- `active_days_month` - active days each month
- `support_tickets` - support tickets
- `monthly_price_gbp` - monthly price in pounds
- `tenure_months` - months subscribed
- `features_used` - features used
- `renewed` - answer: 1 renewed, 0 cancelled

## Run it
```bash
pip install -r ../../requirements.txt
cd tiktok/TK13-gradient-boosting
python TK13_gradient_boosting_renewal.py
```

Expected result: Accuracy: 0.843 (about 84 of 100 correct); renewals caught 202 of 218.
