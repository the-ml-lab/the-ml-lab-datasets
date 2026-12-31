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

## TikTok pure-coding videos: TK01-TK10

Simple first-time coding videos, following STAR: Situation, Task, Action, Result.
Regenerate all ten datasets exactly with `tiktok/generate_all.py`.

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

## YouTube, Instagram and Facebook

Datasets and code for YouTube (YT01, YT02, ...), Instagram (IN01, IN02, ...)
and Facebook (FB01, FB02, ...) coding videos will appear in the `youtube/`,
`instagram/` and `facebook/` folders, one folder per video.

## Licence

Code: MIT. Synthetic datasets: CC BY 4.0 - please credit The ML Lab.
