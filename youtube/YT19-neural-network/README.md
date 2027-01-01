# YT19 — Neural Network Classifier

Dataset and code for **The ML Lab, Classification Episode 19: Neural Network Classifier**.

## Files
- `YT19_digits_dataset.csv` — the dataset used in the video: 1,797 handwritten-digit
  images from scikit-learn's `load_digits`. Each row is one 8x8 image flattened to
  64 pixel values (`pixel_0` to `pixel_63`, values 0-16) plus `target_digit` (0-9).
  This is a standard built-in scikit-learn dataset, not synthetic data.
- `YT19_neural_network.py` — the exact code shown in the video. It loads the same
  data with `load_digits`, scales it with `StandardScaler`, and trains an
  `MLPClassifier` with one hidden layer of 64 neurons.

## Run it
```bash
pip install scikit-learn
python YT19_neural_network.py
```

## Expected output (matches the video)
```
correct: 441 / 450
accuracy: 0.98
```
Train/test split: 1,347 train / 450 test (`test_size=0.25`, `random_state=42`, stratified).
Without scaling the same model scored 96.2% in the video; with scaling, 98.0%.

Try it yourself: change `hidden_layer_sizes`, or remove the scaler and compare.
