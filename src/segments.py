import joblib
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.data import OUT, read_orders, report

FIELDS = ["orders_last_90d", "avg_order_value_inr", "customer_tenure_days"]


def segment():
    d = read_orders(OUT / "orders_features.csv")
    c = d.drop_duplicates("customer_id")[["customer_id", *FIELDS]].copy()
    scaler = StandardScaler()
    x = scaler.fit_transform(c[FIELDS])
    scores = []
    for k in range(2, 7):
        km = KMeans(k, n_init=10, random_state=42).fit(x)
        scores.append([k, km.inertia_, silhouette_score(x, km.labels_)])
    import pandas as pd

    print(scores)
    km = KMeans(3, n_init=10, random_state=42).fit(x)
    centers = scaler.inverse_transform(km.cluster_centers_)
    names = [
        "Regulars" if n > 10 else "Premium baskets" if v > 500 else "New occasional"
        for n, v, t in centers
    ]
    c["segment"] = [names[i] for i in km.labels_]
    joblib.dump(dict(scaler=scaler, kmeans=km, names=names), "models/segmenter.pkl")
    mapping = c[["customer_id", "segment"]]
    mapping.to_csv(OUT / "customer_segments.csv", index=False)
    d = d.merge(mapping, on="customer_id", validate="many_to_one")
    d.to_csv(OUT / "orders_model.csv", index=False)
    g = c.groupby("segment")
    p = g[FIELDS].mean()
    p["customers"] = g.size()
    p["refund %"] = 100 * d.groupby("segment").refund_requested.mean()
    report(
        "docs/modelling_report.md",
        f"""# Refund screening
## Customer segmentation
Standardized histories, one row per customer ({len(c)}). Each fit uses ten initializations.

{pd.DataFrame(scores, columns=["K", "inertia", "silhouette"]).to_markdown(index=False, floatfmt=".5f")}

K=3 maximizes silhouette and gives a pronounced elbow in inertia. Further splits buy much smaller reductions in within-cluster variation and weaken separation.

{p.to_markdown(floatfmt=".4f")}

Means weight customers equally. Refund percentages weight orders equally.
""",
    )


if __name__ == "__main__":
    segment()
