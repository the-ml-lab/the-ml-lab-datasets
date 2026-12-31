# TK16 Neural Network: Customer Purchase

Find our GitHub repository in our bio - dataset TK16 is in the tiktok folder, try the code yourself.

1,200 synthetic shoppers. Answer purchased: 1 = bought, 0 = did not buy.
All data is **synthetic** with a fixed seed. It does not describe real people.

## Files
- `TK16_customer_purchase.csv` - the dataset, exactly as shown in the video
- `TK16_neural_network_purchase.py` - the same beginner Python code as the video

## Columns
- `website_visits` - website visits
- `minutes_on_site` - minutes on the site
- `discount_percent` - discount percent
- `previous_orders` - previous orders
- `income_band` - 0 low, 1 medium, 2 high
- `purchased` - answer: 1 bought, 0 did not buy

## Run it
```bash
pip install -r ../../requirements.txt
cd tiktok/TK16-neural-network
python TK16_neural_network_purchase.py
```

Expected result: Accuracy: 0.753 (about 75 of 100 correct); buyers caught 119 of 163.
