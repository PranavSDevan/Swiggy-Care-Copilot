from functools import lru_cache

import joblib
import pandas as pd

from src.data import OUT
from src.features import build_features
from src.train import matrix

RISK_THRESHOLD = 0.2


@lru_cache(maxsize=2)
def load_model(version="v2"):
    if version not in ("v1", "v2"):
        raise ValueError("Unsupported version")
    return joblib.load(f"models/model_{version}.pkl")


@lru_cache(maxsize=1)
def mapping():
    return pd.read_csv(OUT / "customer_segments.csv").set_index("customer_id").segment


def probabilities(orders):
    d = build_features(orders)
    d["segment"] = d.customer_id.map(mapping())
    if d.segment.isna().any():
        raise ValueError("Unknown customer")
    m = load_model("v2")
    x = matrix(d).reindex(columns=m.feature_names_in_, fill_value=0)
    return m.predict_proba(x)[:, 1].astype(float)


def predict_one(order_dict):
    return float(probabilities(pd.DataFrame([order_dict]))[0])


def predict_batch(input_csv, output_csv):
    d = pd.read_csv(input_csv)
    p = probabilities(d)
    pd.DataFrame(
        dict(order_id=d.order_id, probability=p, flag=p >= RISK_THRESHOLD)
    ).to_csv(output_csv, index=False)
    return p
