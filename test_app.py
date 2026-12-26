"""Run: python -m unittest"""
import json
import unittest

import pandas as pd

from app import app
from features import build_rfm, clean


class TestFeatures(unittest.TestCase):
    def test_clean_and_rfm(self):
        row = dict(Invoice="1", StockCode="85048", Quantity=2, Price=5.0, InvoiceDate=pd.Timestamp("2011-01-01"), Description="x", Country="UK")
        raw = pd.DataFrame([
            {**row, "Customer ID": 1.0},
            {**row, "Customer ID": 1.0},                                          # duplicate
            {**row, "Customer ID": 1.0, "StockCode": "POST"},                     # not a product
            {**row, "Customer ID": None},                                         # unknown customer
            {**row, "Customer ID": 1.0, "Invoice": "C2", "Quantity": -1},         # return of 5.00
            {**row, "Customer ID": 2.0, "Invoice": "C3", "Quantity": -1},         # only ever returned
        ])
        df, log = clean(raw)
        self.assertEqual([n for _, n in log], [6, 5, 4, 3])
        rfm = build_rfm(df, pd.Timestamp("2011-01-11"))
        self.assertEqual(rfm.to_dict("index"), {1: {"recency": 10.0, "frequency": 1.0, "monetary": 5.0}})


class TestApi(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()
        self.results = json.loads(self.client.get("/model/results.json").data)

    def test_every_segment_median_lands_in_its_own_segment(self):
        for s in self.results["segments"]:
            self.assertEqual(self.client.post("/api/predict", json=s["median"]).json["segment"], s["key"])

    def test_totals_add_up(self):
        r = self.results
        self.assertEqual(sum(s["customers"] for s in r["segments"]), r["dataset"]["customers"])
        self.assertEqual(len(r["customers"]), r["dataset"]["customers"])
        self.assertAlmostEqual(sum(s["revenue_pct"] for s in r["segments"]), 100, delta=0.2)

    def test_animation_ends_on_the_final_model(self):
        """Nearest-center on the last animation step must match the saved labels."""
        centers = self.results["steps"][-1]
        same = 0
        for c in self.results["customers"]:
            d = [sum((a - b) ** 2 for a, b in zip(c[5:], center)) for center in centers]
            same += d.index(min(d)) == c[4]
        self.assertGreaterEqual(same, len(self.results["customers"]) - 2)  # 2 = rounding in the JSON

    def test_bad_input_is_rejected(self):
        for bad in (None, [], {}, {"recency": "x", "frequency": 1, "monetary": 1},
                    {"recency": -1, "frequency": 1, "monetary": 1}, {"recency": "nan", "frequency": 1, "monetary": 1}):
            self.assertEqual(self.client.post("/api/predict", json=bad).status_code, 400)


if __name__ == "__main__":
    unittest.main()
