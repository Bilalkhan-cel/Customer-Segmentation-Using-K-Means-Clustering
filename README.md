# Customer Segmentation Using K-Means Clustering

Groups 5,838 real customers of a UK online gift shop into four segments with K-Means, and presents the result in an animated Flask app.

**Live:** https://bilalkhan-cel.github.io/Customer-Segmentation-Using-K-Means-Clustering/

The live site is the same page on GitHub Pages. It needs no server: the browser reads `model/results.json` and does the prediction itself.

## Run it

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Open http://localhost:5000. The trained model is included. To train again: `python train.py` (downloads the 45 MB dataset the first time). To test: `python -m unittest`.

## Data

[Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii), UCI Machine Learning Repository: 1,067,371 real transactions, December 2009 to December 2011. After removing rows with no customer ID, duplicates and non-product lines (postage, bank charges, tests), 794,183 rows remain.

Each customer becomes three numbers:

| Feature | Meaning |
|---|---|
| Recency | Days since the last order |
| Frequency | Number of orders |
| Monetary | Pounds spent, minus returns |

## Segments

| Segment | Customers | Revenue | Typical customer |
|---|---|---|---|
| Champions | 20.6% | 73.9% | 16 days since last order, 13 orders, £4,734 |
| Promising | 21.0% | 6.0% | 23 days, 3 orders, £703 |
| At risk | 24.7% | 16.3% | 184 days, 4 orders, £1,430 |
| Lost | 33.7% | 3.8% | 400 days, 1 order, £266 |

## How the model improved

Every version uses K-Means with k = 4 and changes one thing.

| Version | Change | Accuracy | Silhouette | Biggest group |
|---|---|---|---|---|
| 1 | Raw numbers | 57.7% | 0.930 | 98.7% |
| 2 | + same scale for all features | 57.3% | 0.590 | 65.5% |
| 3 | + cap the most extreme 1% | 66.6% | 0.525 | 51.2% |
| 4 | + log transform | **68.1%** | 0.369 | 33.7% |

**What "accuracy" means.** K-Means has no correct answers to compare with, so it has no built-in accuracy. We test whether the groups are useful: cluster customers as of June 2011, learn each group's return rate, then predict who buys again after 10 September 2011. Always guessing "no" scores 56.4%.

**Why silhouette goes down.** Version 1 scores 0.93 because it puts 98.7% of customers in one group and a few giant spenders in the others. That is tidy but useless. The scores are also measured on differently transformed data, so they are not directly comparable between versions.

**Why k = 4.** With the final preprocessing, k = 4 has the best silhouette of k = 3 to 8 (0.369). k = 2 scores higher (0.441) but only separates active from inactive customers.

## Files

| File | Purpose |
|---|---|
| `features.py` | Cleaning, the three features, preprocessing |
| `train.py` | Trains and compares the models, saves the results |
| `app.py` | Flask app and API |
| `index.html`, `static/app.css` | The page |
| `static/app.js` | The 3D lights, smooth motion, arrow keys and the form |
| `static/engine.js` | Loads the results, replays the K-Means rounds and places a new customer |

## Presenting

Scroll, or press the right and left arrow keys to move between sections. On the Sorting section, the right arrow plays all the K-Means rounds in about 15 seconds.
