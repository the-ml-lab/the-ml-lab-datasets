# The ML Lab - Datasets and Code

Datasets and runnable Python code for The ML Lab machine learning videos.
Machine learning, explained simply - with the code and the results.

Find our GitHub repository in our bio - every coding video shows its ID,
and the dataset is in that ID's folder. Try the code yourself.

## One repo, four platforms, one folder per video

| Platform | Folder | ID format | Example folder |
| --- | --- | --- | --- |
| TikTok | `tiktok/` | TK + number | `tiktok/TK01-logistic-regression/` |
| YouTube | `youtube/` | YT + number | `youtube/YT01-<topic>/` |
| Instagram | `instagram/` | IN + number | `instagram/IN01-<topic>/` |
| Facebook | `facebook/` | FB + number | `facebook/FB01-<topic>/` |

Each video folder contains everything for that video together: the dataset
CSV, the beginner Python code, and a README with columns, run instructions
and the expected result. Run the code from inside the folder - it loads the
dataset from the same folder, exactly as shown in the video.

All datasets are **synthetic** with realistic distributions and fixed seeds.
They do not describe real people.

## TikTok pure-coding videos: TK01-TK26

Simple first-time coding videos, following STAR: Situation, Task, Action, Result.
Regenerate all twenty-six datasets exactly with `tiktok/generate_all.py`.

| ID | Folder | Video | Result |
| --- | --- | --- | --- |
| TK01 | [TK01-logistic-regression](tiktok/TK01-logistic-regression/) | Logistic Regression: Customer Churn | accuracy 89.2%; caught 14 of 34 churners |
| TK02 | [TK02-kmeans](tiktok/TK02-kmeans/) | K-Means: Retail Customers | 4 groups (113/100/88/99); silhouette 0.450 |
| TK03 | [TK03-random-forest](tiktok/TK03-random-forest/) | Random Forest: Loan Default | accuracy 82.0%; caught 29 of 55 defaults |
| TK04 | [TK04-elbow-silhouette](tiktok/TK04-elbow-silhouette/) | Elbow + Silhouette: Student Groups | choose 3 groups (90/120/140); silhouette 0.550 |
| TK05 | [TK05-gridsearchcv](tiktok/TK05-gridsearchcv/) | GridSearchCV: Diabetes Risk | best C=0.1, gamma=0.1; accuracy 81.3%; caught 50 of 63 |
| TK06 | [TK06-dbscan](tiktok/TK06-dbscan/) | DBSCAN: Delivery Zones | 5 zones, 85 noise points; silhouette 0.755 |
| TK07 | [TK07-confusion-matrix](tiktok/TK07-confusion-matrix/) | Confusion Matrix: Payment Fraud | caught 13 of 18 frauds, 2 false alarms |
| TK08 | [TK08-hierarchical-clustering](tiktok/TK08-hierarchical-clustering/) | Hierarchical Clustering: Supermarket Products | 4 families (93/60/80/67); silhouette 0.458 |
| TK09 | [TK09-save-and-load-model](tiktok/TK09-save-and-load-model/) | Save and Load a Model: Employee Attrition | accuracy 76.4%; new employee risk 91.7% |
| TK10 | [TK10-gaussian-mixture](tiktok/TK10-gaussian-mixture/) | Gaussian Mixture: Website Visitors | 3 soft groups (170/120/160); silhouette 0.752 |
| TK11 | [TK11-k-nearest-neighbours](tiktok/TK11-k-nearest-neighbours/) | K-Nearest Neighbours: Gym Plan | accuracy 82.5% |
| TK12 | [TK12-decision-tree](tiktok/TK12-decision-tree/) | Decision Tree: Credit Approval | accuracy 79.2%; approved caught 66 of 102 |
| TK13 | [TK13-gradient-boosting](tiktok/TK13-gradient-boosting/) | Gradient Boosting: Subscription Renewal | accuracy 84.3%; renewals caught 202 of 218 |
| TK14 | [TK14-support-vector-machine](tiktok/TK14-support-vector-machine/) | Support Vector Machine: Email Spam | accuracy 89.1%; spam caught 90 of 117 |
| TK15 | [TK15-naive-bayes](tiktok/TK15-naive-bayes/) | Naive Bayes: Review Sentiment | accuracy 80.7%; positive caught 196 of 227 |
| TK16 | [TK16-neural-network](tiktok/TK16-neural-network/) | Neural Network: Customer Purchase | accuracy 75.3%; buyers caught 119 of 163 |
| TK17 | [TK17-adaboost](tiktok/TK17-adaboost/) | AdaBoost: Equipment Failure | accuracy 78.4%; failures caught 42 of 77 |
| TK18 | [TK18-xgboost](tiktok/TK18-xgboost/) | XGBoost: House Sale | accuracy 77.1%; quick sales caught 140 of 186 |
| TK19 | [TK19-voting-classifier](tiktok/TK19-voting-classifier/) | Voting Classifier: Bank Subscription | voting accuracy 76.6%; best single 76.9% |
| TK20 | [TK20-optics](tiktok/TK20-optics/) | OPTICS: Parcel Pickup Points | 4 zones (127, 104, 116, 133), 70 noise, silhouette 0.689 |
| TK21 | [TK21-birch](tiktok/TK21-birch/) | BIRCH: Online Shoppers | 4 groups (262, 200, 159, 279), silhouette 0.515 |
| TK22 | [TK22-affinity-propagation](tiktok/TK22-affinity-propagation/) | Affinity Propagation: Neighbourhoods | 4 groups (89, 86, 69, 76), silhouette 0.414 |
| TK23 | [TK23-bisecting-k-means](tiktok/TK23-bisecting-k-means/) | Bisecting K-Means: Library Users | 4 groups (187, 151, 117, 145), silhouette 0.531 |
| TK24 | [TK24-fuzzy-c-means](tiktok/TK24-fuzzy-c-means/) | Fuzzy C-Means: Weather Days | 3 soft groups (179, 143, 178), 50 soft days |
| TK25 | [TK25-self-organising-map](tiktok/TK25-self-organising-map/) | Self-Organising Map: Household Energy | 9 map cells, biggest 147 evening homes |
| TK26 | [TK26-hdbscan](tiktok/TK26-hdbscan/) | HDBSCAN: Restaurant Locations | 4 areas (159, 118, 131, 65), 127 noise, silhouette 0.747 |

TK05 is synthetic teaching data, not medical advice.

Run any example from inside its folder, for example:

```bash
pip install -r requirements.txt
cd tiktok/TK01-logistic-regression
python TK01_logistic_regression.py
```

## TikTok clustering teaching videos (Videos 46-55)

[tiktok/clustering-teaching/](tiktok/clustering-teaching/) holds the
300 synthetic customers dataset and the runnable examples matching those
videos: K-Means, elbow + silhouette, DBSCAN, hierarchical clustering,
Gaussian mixture (BIC), mean shift and spectral clustering.

## YouTube classification videos: YT17-YT22

Datasets and runnable Python code for the YouTube classification series. See [youtube/README.md](youtube/README.md) for the full index.

| ID | Folder | Video | Result |
|---|---|---|---|
| YT17 | [YT17-support-vector-machine](youtube/YT17-support-vector-machine/) | Support Vector Machine | accuracy 97.4% (111/114) |
| YT18 | [YT18-naive-bayes](youtube/YT18-naive-bayes/) | Naive Bayes | accuracy 84.6% (55/65) |
| YT19 | [YT19-neural-network](youtube/YT19-neural-network/) | Neural Network | accuracy 98.1% (353/360) |
| YT20 | [YT20-adaboost](youtube/YT20-adaboost/) | AdaBoost | accuracy 96.5% (110/114) |
| YT21 | [YT21-xgboost-lightgbm](youtube/YT21-xgboost-lightgbm/) | XGBoost vs LightGBM | XGBoost 95.6% (109/114); LightGBM 94.7% (108/114) |
| YT22 | [YT22-choosing-right-classifier](youtube/YT22-choosing-right-classifier/) | Choosing the Right Classifier | see folder README |

## YouTube, Instagram and Facebook

Datasets and code for YouTube (YT01, YT02, ...), Instagram (IN01, IN02, ...)
and Facebook (FB01, FB02, ...) coding videos will appear in the `youtube/`,
`instagram/` and `facebook/` folders, one folder per video.

## Licence

Code: MIT. Synthetic datasets: CC BY 4.0 - please credit The ML Lab.
