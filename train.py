"""Train and compare K-Means models, then save everything the web app needs.

Run:  python train.py        (downloads the dataset the first time)
"""
import json
import urllib.request
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score

from features import RFM, Preprocessor, build_rfm, clean

URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
HERE = Path(__file__).parent
ZIP = HERE / "data" / "raw" / "online_retail_ii.zip"
SEED = 42
BEST_K = 4

# Each version changes ONE thing compared with the version before it.
VERSIONS = [
    dict(name="Raw data", change="Plain K-Means on the raw numbers", steps={}),
    dict(name="Scaled", change="Put all three features on the same scale", steps=dict(scale=True)),
    dict(name="Scaled + capped", change="Capped the most extreme 1% of values", steps=dict(scale=True, cap=True)),
    dict(name="Scaled + capped + log", change="Log transform to spread out small values",
         steps=dict(scale=True, cap=True, log=True)),
]


def load_raw():
    if not ZIP.exists():
        print("Downloading dataset (45 MB)...")
        ZIP.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL, ZIP)
    print("Reading Excel file (about a minute)...")
    with zipfile.ZipFile(ZIP) as z, z.open("online_retail_II.xlsx") as f:
        return pd.concat(pd.read_excel(f, sheet_name=None), ignore_index=True)


def fit(X, k):
    # 20 random starts, keep the best; tol=0 means "run until nothing moves".
    return KMeans(n_clusters=k, n_init=20, max_iter=500, tol=0, random_state=SEED).fit(X)


def scores(X, labels, k):
    sizes = np.bincount(labels)
    reruns = [KMeans(k, n_init=1, random_state=s).fit_predict(X) for s in range(10)]
    return {
        "silhouette": round(float(silhouette_score(X, labels)), 3),
        "davies_bouldin": round(float(davies_bouldin_score(X, labels)), 3),
        "largest_pct": round(100 * float(sizes.max() / sizes.sum()), 1),
        "smallest_pct": round(100 * float(sizes.min() / sizes.sum()), 1),
        "stability": round(float(np.mean([adjusted_rand_score(labels, r) for r in reruns])), 3),
    }


# ---------- The "did it really work?" test ----------
def snapshot(df, date, days=90):
    """Customers as they looked on `date`, and who bought again in the next 90 days."""
    date = pd.Timestamp(date)
    rfm = build_rfm(df[df["InvoiceDate"] < date], date)
    later = df[(df["InvoiceDate"] >= date) & (df["InvoiceDate"] < date + pd.Timedelta(days=days)) & ~df["is_return"]]
    return rfm, rfm.index.isin(later["Customer ID"].astype(int))


def future_test(df, steps, k):
    """Cluster in June, learn each group's return rate, then test on unseen Sep-Dec sales."""
    past, past_back = snapshot(df, "2011-06-10")
    now, now_back = snapshot(df, "2011-09-10")
    prep = Preprocessor(**steps)
    model = fit(prep.fit_transform(past), k)
    learned = pd.Series(past_back).groupby(model.labels_).mean()
    groups = model.predict(prep.transform(now))
    guess = learned.reindex(range(k)).to_numpy()[groups] > 0.5
    hit, miss = guess[now_back].mean(), (~guess[~now_back]).mean()
    return {
        "accuracy": round(100 * float((guess == now_back).mean()), 1),
        "balanced_accuracy": round(100 * float((hit + miss) / 2), 1),
        "always_no_accuracy": round(100 * float(max(now_back.mean(), 1 - now_back.mean())), 1),
        "customers": len(now),
    }, past, now, now_back, model, groups


def name_segments(rfm, labels):
    """Give each cluster number a human name, based on how its customers behave."""
    med = rfm.groupby(labels)[RFM].median()
    by_money = med["monetary"].sort_values()
    lost, champions = by_money.index[0], by_money.index[-1]
    newer, older = med.drop([lost, champions])["recency"].sort_values().index
    return {int(champions): "champions", int(newer): "promising", int(older): "at_risk", int(lost): "lost"}


def match_to_final(labels, final):
    """Renumber a version's clusters so each takes the final segment it overlaps most."""
    overlap = np.array([[np.sum((labels == a) & (final == b)) for b in range(BEST_K)] for a in range(BEST_K)])
    new = {}
    for _ in range(BEST_K):
        a, b = np.unravel_index(overlap.argmax(), overlap.shape)
        new[a] = int(b)
        overlap[a, :] = overlap[:, b] = -1
    return "".join(str(new[l]) for l in labels)


def main():
    df, cleaning = clean(load_raw())
    today = df["InvoiceDate"].max().normalize() + pd.Timedelta(days=1)
    rfm = build_rfm(df, today)
    print(f"{len(df):,} clean rows -> {len(rfm):,} customers")

    # 1. Compare versions, all with the same k
    versions, version_labels = [], []
    for v in VERSIONS:
        X = Preprocessor(**v["steps"]).fit_transform(rfm)
        version_labels.append(fit(X, BEST_K).labels_)
        row = {"name": v["name"], "change": v["change"], "k": BEST_K,
               **scores(X, version_labels[-1], BEST_K), **future_test(df, v["steps"], BEST_K)[0]}
        versions.append(row)
        print(row)

    # 2. With the best preprocessing, try different numbers of clusters
    best_steps = VERSIONS[-1]["steps"]
    prep = Preprocessor(**best_steps)
    X = prep.fit_transform(rfm)
    k_search = []
    for k in range(2, 9):
        m = fit(X, k)
        k_search.append({"k": k, "inertia": round(float(m.inertia_), 1), **scores(X, m.labels_, k)})
        print(k_search[-1])

    # 3. Final model
    model = fit(X, BEST_K)
    names = name_segments(rfm, model.labels_)
    segment = pd.Series(model.labels_, index=rfm.index).map(names)
    order = ["champions", "promising", "at_risk", "lost"]
    cluster_of = {v: k for k, v in names.items()}

    _, past, now, now_back, old_model, groups = future_test(df, best_steps, BEST_K)
    old_names = pd.Series(groups).map(name_segments(past, old_model.labels_)).to_numpy()

    segments = []
    for key in order:
        g = rfm[segment == key]
        segments.append({
            "key": key,
            "customers": len(g),
            "customers_pct": round(100 * len(g) / len(rfm), 1),
            "revenue": round(float(g["monetary"].sum())),
            "revenue_pct": round(100 * float(g["monetary"].sum() / rfm["monetary"].sum()), 1),
            "median": {c: round(float(g[c].median()), 1) for c in RFM},
            "came_back_pct": round(100 * float(now_back[old_names == key].mean()), 1),
            "center": [round(float(x), 4) for x in model.cluster_centers_[cluster_of[key]]],
        })
        print(segments[-1])

    # 4. Record how the centers move, step by step, from a poor starting position.
    #    This is the real algorithm: the same data stopped after 1, 2, 3... rounds.
    rng = np.random.RandomState(7)
    start = X[rng.choice(np.where(X[:, 2] < -0.5)[0], BEST_K, replace=False)]
    path = [start]
    for i in range(1, 100):
        c = KMeans(BEST_K, init=start, n_init=1, max_iter=i, tol=0).fit(X).cluster_centers_
        if np.allclose(c, path[-1]):  # nothing moves any more: K-Means has finished
            break
        path.append(c)
    gap = [np.linalg.norm(model.cluster_centers_ - c, axis=1) for c in path[-1]]
    final_id = [int(np.argmin(g)) for g in gap]
    assert sorted(final_id) == list(range(BEST_K)) and max(min(g) for g in gap) < 1e-6, "demo run must reach the final model"
    col = [final_id.index(cluster_of[key]) for key in order]
    steps = [[[round(float(x), 4) for x in c[j]] for j in col] for c in path]
    print("animation steps:", len(steps))

    # 5. Save
    (HERE / "model").mkdir(exist_ok=True)
    joblib.dump({"prep": prep, "model": model, "names": names}, HERE / "model" / "kmeans.joblib")
    rfm.assign(segment=segment).astype({"recency": int, "frequency": int}).round({"monetary": 2}).to_csv(
        HERE / "data" / "customers.csv", index_label="customer_id")
    results = {
        "dataset": {"name": "Online Retail II", "source": "UCI Machine Learning Repository",
                    "url": "https://archive.ics.uci.edu/dataset/502/online+retail+ii",
                    "from": str(df["InvoiceDate"].min().date()), "to": str(df["InvoiceDate"].max().date()),
                    "customers": len(rfm), "revenue": round(float(rfm["monetary"].sum()))},
        "cleaning": [{"step": s, "rows": n} for s, n in cleaning],
        "versions": versions, "k_search": k_search, "best_k": BEST_K,
        "segments": segments, "steps": steps,
        # One digit per customer: which group each version put them in (matched to the final segments)
        "version_groups": [match_to_final(l, segment.map(order.index).to_numpy()) for l in version_labels],
        "axes": {c: {"low": round(float(prep.low[c]), 2), "high": round(float(prep.high[c]), 2),
                     "mean": round(float(prep.mean[c]), 5), "std": round(float(prep.std[c]), 5)} for c in RFM},
        # [id, recency, frequency, monetary, segment index, x, y, z]
        "customers": [[int(i), int(r.recency), int(r.frequency), round(r.monetary), order.index(segment[i]),
                       *(round(float(v), 3) for v in x)] for (i, r), x in zip(rfm.iterrows(), X)],
    }
    (HERE / "model" / "results.json").write_text(json.dumps(results, separators=(",", ":")))
    print("Saved model/ and data/customers.csv")


if __name__ == "__main__":
    main()
