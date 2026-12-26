"""Flask app that presents the K-Means results.  Run: python app.py"""
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, Response, jsonify, request, send_file

from features import RFM

HERE = Path(__file__).parent
RESULTS = (HERE / "model" / "results.json").read_text()
SAVED = joblib.load(HERE / "model" / "kmeans.joblib")

app = Flask(__name__)


@app.get("/")
def home():
    return send_file(HERE / "index.html")


@app.get("/model/results.json")
def results():
    return Response(RESULTS, mimetype="application/json")


@app.post("/api/predict")
def predict():
    """Place a new customer into one of the four segments."""
    data = request.get_json(silent=True)
    try:
        values = {name: float(data[name]) for name in RFM}
    except (TypeError, KeyError, ValueError):
        return jsonify(error="Send recency, frequency and monetary as numbers."), 400
    limits = {"recency": (0, 5000), "frequency": (1, 10000), "monetary": (0.01, 1e8)}
    for name, (low, high) in limits.items():
        if not low <= values[name] <= high:  # also rejects NaN
            return jsonify(error=f"{name} must be between {low} and {high:g}."), 400

    point = SAVED["prep"].transform(pd.DataFrame([values]))
    distances = SAVED["model"].transform(point)[0]
    names = SAVED["names"]
    return jsonify(
        segment=names[int(distances.argmin())],
        point=[round(float(v), 4) for v in point[0]],
        distances={names[i]: round(float(d), 3) for i, d in enumerate(distances)},
    )


if __name__ == "__main__":
    app.run(port=5000)
