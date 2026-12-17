from pathlib import Path

import pandas as pd

RAW = Path("data/raw")
OUT = Path("data/processed")
OUT.mkdir(exist_ok=True)


def read_orders(path=RAW / "orders.csv"):
    return pd.read_csv(path)


def read_tickets(path=RAW / "tickets.csv"):
    return pd.read_csv(path)


def audit_orders(df):
    return dict(
        shape=df.shape,
        dtypes=df.dtypes,
        missing=df.isna().sum(),
        duplicates=df.duplicated().sum(),
        describe=df.describe(),
    )


def report(path, body):
    Path(path).write_text(body + "\n", encoding="utf8")
    print(body)


def audit_table(df):
    a = audit_orders(df)
    return f"""# Order audit
Python 3.12.16, NumPy 2.3.5, pandas 2.2.3. Raw shape {a["shape"]}, {a["duplicates"]} exact duplicate rows.

{pd.DataFrame({"type": a["dtypes"].astype(str), "missing": a["missing"]}).to_markdown()}

## Numeric summary
{a["describe"].T.to_markdown(floatfmt=".5f")}
"""


def fences(x):
    q, r = x.quantile([0.25, 0.75])
    return q - 1.5 * (r - q), r + 1.5 * (r - q)


def explore(df):
    x = df[
        [
            "order_value_inr",
            "delivery_distance_km",
            "actual_delivery_min",
            "restaurant_rating",
        ]
    ]
    t = x.quantile([0, 0.25, 0.5, 0.75, 1]).T
    t.columns = ["min", "Q1", "median", "Q3", "max"]
    t["skew"] = x.skew()
    for c in x:
        lo, hi = fences(x[c])
        t.loc[c, ["lower", "upper", "outliers"]] = (
            lo,
            hi,
            ((x[c] < lo) | (x[c] > hi)).sum(),
        )
    corr = df.corr(numeric_only=True).refund_requested.sort_values(
        key=abs, ascending=False
    )
    body = f"""# Exploratory findings
Unique orders before imputation. Missing observations are excluded per statistic. Fences extend 1.5 IQR beyond each quartile.

{t.to_markdown(floatfmt=".4f")}

{t["skew"].abs().idxmax()} has the largest absolute sample skew, driven by the long upper tail relative to the central half.

## Pearson correlation with refund requests
{corr.to_frame().to_markdown(floatfmt=".5f")}

## Refunds by group
"""
    for c in ["city_tier", "payment_mode", "weather"]:
        stats = df.groupby(c).refund_requested.agg(["size", "sum", "mean"])
        stats["refund %"] = stats.pop("mean") * 100
        body += "\n" + stats.to_markdown(floatfmt=".3f") + "\n\n"
    report("docs/eda_findings.md", body)


def clean_orders(df):
    d = df.drop_duplicates().copy()
    d["order_date"] = pd.to_datetime(d.order_date, format="%d-%m-%Y")
    for col in ["restaurant_rating", "customer_age"]:
        d[col] = d[col].fillna(d[col].median())
    d["is_high_value_order"] = ~d.order_value_inr.between(*fences(d.order_value_inr))
    assert d.order_id.is_unique and not d.isna().any().any()
    return d


if __name__ == "__main__":
    raw = read_orders()
    explore(raw.drop_duplicates())
    d = clean_orders(raw)
    assert len(d) == 4000
    d.to_csv(OUT / "orders_clean.csv", index=False)
    report(
        "docs/data_audit.md",
        audit_table(raw)
        + f"""
## Cleaning decisions
Keep the first identical observation to avoid weighting the same purchase twice. Parse day-month-year explicitly to avoid ambiguous dates. After deduplication, impute {raw.drop_duplicates().restaurant_rating.isna().sum()} ratings with the median ({d.restaurant_rating.median()}) to preserve the typical bounded score despite low extremes. Fill {raw.drop_duplicates().customer_age.isna().sum()} ages with the median ({d.customer_age.median()}) to avoid assigning an extreme age without evidence. Both choices compress variation.

Keep all {len(d)} distinct orders from {d.customer_id.nunique()} customers, with {d.refund_requested.sum()} requests ({100 * d.refund_requested.mean():.3f}%). Missing cells after cleaning = {d.isna().sum().sum()}. The 1.5 IQR fences {fences(d.order_value_inr)} INR flag {d.is_high_value_order.sum()} orders, including {sum(d.order_value_inr >= 4500)} at or above INR 4500. Removing all flags would disproportionately erase ordinary high spenders.
""",
    )
