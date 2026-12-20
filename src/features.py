import pandas as pd

from src.data import OUT, read_orders

NOMINAL = ["city_tier", "cuisine_category", "payment_mode", "weather"]


def build_features(df):
    d = df.copy()
    dt = pd.to_datetime(d.order_date, format="ISO8601")
    d["order_month"] = dt.dt.month
    d["order_dayofweek"] = dt.dt.dayofweek
    d["is_weekend"] = dt.dt.dayofweek >= 5
    d["delay_min"] = d.actual_delivery_min - d.promised_eta_min
    d["delay_ratio"] = d.delay_min / d.promised_eta_min
    d["value_per_item"] = d.order_value_inr / d.items_count
    d["distance_band"] = pd.cut(
        d.delivery_distance_km,
        [0, 3, 6, 10, float("inf")],
        labels=["near", "local", "far", "outer"],
        include_lowest=True,
    )
    d["membership_level_code"] = d.membership_level.map(
        {"Basic": 0, "Silver": 1, "Gold": 2}
    )
    return pd.get_dummies(d, columns=NOMINAL, dtype=int)


if __name__ == "__main__":
    f = build_features(read_orders(OUT / "orders_clean.csv"))
    assert not f.isna().any().any()
    f.to_csv(OUT / "orders_features.csv", index=False)
    with open("docs/data_audit.md", "a", encoding="utf8") as file:
        file.write("""
## Features
Distance bands in km are near [0,3], local (3,6], far (6,10] and outer above 10. They separate short hops from the long tail. Weekdays start at Monday 0. Negative delay denotes early arrival.

Basic 0, Silver 1 and Gold 2 preserve increasing benefits. Alphabetical coding would place Gold below Silver and reverse their order.

Fit supervised scaling inside each training fold so held-out distributions cannot set its mean or spread. Full-table cleaning statistics and customer segmentation do see all rows by design, a simplifying assumption that should be replaced by training-only fits before deployment.
""")
