import re
from functools import lru_cache

from src.data import OUT, read_orders
from src.predict import RISK_THRESHOLD, predict_one
from src.rag import retrieve


@lru_cache(maxsize=1)
def orders():
    return read_orders(OUT / "orders_clean.csv").set_index("order_id", drop=False)


def lookup(order_id):
    if not isinstance(order_id, str) or not re.fullmatch(r"ORD[0-9]{6}", order_id):
        return {"error": "Malformed order ID"}
    if order_id not in orders().index:
        return {"error": "Order not found"}
    return orders().loc[order_id].drop("refund_requested").to_dict()


def get_order_details(order_id):
    """Read an order and compute signed minutes beyond the promise."""
    d = lookup(order_id)
    if "error" in d:
        return d
    fields = "order_id city payment_mode promised_eta_min actual_delivery_min order_value_inr membership_level".split()
    return dict(
        {k: d[k] for k in fields},
        delay_min=d["actual_delivery_min"] - d["promised_eta_min"],
    )


def check_delay_compensation(order_id):
    """Apply inclusive P01 wallet credit tiers, with no side effects."""
    d = get_order_details(order_id)
    if "error" in d:
        return d
    delay = d["delay_min"]
    return dict(
        delay_min=delay,
        amount_inr=100 if delay >= 60 else 50 if delay >= 30 else 0,
        policy_id="P01",
    )


def predict_refund_risk(order_id):
    """Estimate the chance of a refund request with the v2 model."""
    d = lookup(order_id)
    if "error" in d:
        return d
    p = predict_one(d)
    return dict(probability=p, flag=p >= RISK_THRESHOLD)


def search_policy(query):
    """Return the three closest policy sections in score order."""
    return {"results": retrieve(query, 3)}
