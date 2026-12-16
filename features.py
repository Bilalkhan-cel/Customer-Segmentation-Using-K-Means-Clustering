"""Turn raw shop transactions into the three numbers K-Means will cluster on."""
import numpy as np
import pandas as pd

RFM = ["recency", "frequency", "monetary"]


def clean(raw):
    """Keep only real product sales and returns made by known customers.

    Returns the clean rows and a log of how many rows survived each step.
    """
    log = [("Raw transaction rows", len(raw))]

    df = raw.dropna(subset=["Customer ID"])
    log.append(("Rows with a customer ID", len(df)))

    # The two yearly sheets overlap in December 2010, so this matters.
    df = df.drop_duplicates()
    log.append(("After removing duplicates", len(df)))

    # Real products start with 5 digits (or DCGS/SP/PADS).
    # Everything else is postage, bank charges, manual adjustments, tests...
    code = df["StockCode"].astype(str)
    is_product = code.str.match(r"^\d{5}") | code.str.startswith(("DCGS", "SP")) | code.eq("PADS")
    df = df[is_product & (df["Price"] > 0)].copy()
    log.append(("Real products with a price", len(df)))

    df["amount"] = df["Quantity"] * df["Price"]
    df["is_return"] = df["Invoice"].astype(str).str.startswith("C")
    return df, log


def build_rfm(df, today):
    """One row per customer.

    recency   = days since the last order
    frequency = number of separate orders
    monetary  = total spent in pounds, minus returns
    """
    orders = df[~df["is_return"]].groupby("Customer ID")
    rfm = pd.DataFrame({
        "recency": (today - orders["InvoiceDate"].max()).dt.days,
        "frequency": orders["Invoice"].nunique(),
        "monetary": df.groupby("Customer ID")["amount"].sum(),
    }).dropna()
    rfm = rfm[rfm["monetary"] > 0]
    rfm.index = rfm.index.astype(int)
    return rfm.astype(float)


class Preprocessor:
    """Optional cap -> log -> scale steps, so every experiment uses the same code."""

    def __init__(self, cap=False, log=False, scale=False):
        self.cap, self.log, self.scale = cap, log, scale

    def _reshape(self, rfm):
        X = rfm[RFM].astype(float)
        if self.cap:
            X = X.clip(lower=self.low, upper=self.high, axis=1)
        return np.log1p(X) if self.log else X

    def fit(self, rfm):
        self.low, self.high = rfm[RFM].quantile(0.01), rfm[RFM].quantile(0.99)
        X = self._reshape(rfm)
        self.mean, self.std = X.mean(), X.std(ddof=0)
        return self

    def transform(self, rfm):
        X = self._reshape(rfm)
        if self.scale:
            X = (X - self.mean) / self.std
        return X.to_numpy()

    def fit_transform(self, rfm):
        return self.fit(rfm).transform(rfm)
