import json
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

from src.data import OUT, report
from src.predict import load_model, predict_batch, predict_one


def request(endpoint, data):
    req = Request(
        "http://127.0.0.1:8000/" + endpoint,
        data=json.dumps(data).encode(),
        headers={"Content-Type": "application/json"},
    )
    start = time.perf_counter()
    try:
        response = urlopen(req, timeout=180)
    except HTTPError as error:
        response = error
    with response:
        result = json.load(response)
        elapsed = (time.perf_counter() - start) * 1000
    return response.code, result, elapsed


def verify():
    source = OUT / "orders_clean.csv"
    orders = pd.read_csv(source).drop(columns="refund_requested").to_dict("records")
    body = """# Local API measurements
Start with `python -m uvicorn app:app --host 127.0.0.1 --port 8000` in a fresh process. In a second terminal run `python -m src.verify`. Times include local HTTP and JSON decoding. The first triage request includes encoder loading.

"""
    cases = {
        "predict-risk": [orders[0], orders[1], dict(orders[0], items_count=0)],
        "triage": [
            dict(text=s)
            for s in [
                "my order has not arrived and it is late",
                "payment failed twice and money was deducted",
                "   ",
            ]
        ],
        "ask": [
            dict(message=s, session_id="demo")
            for s in [
                "My order ORD000266 was very late.",
                "Will I get compensation for it?",
                "",
            ]
        ],
    }
    for route, items in cases.items():
        for i, item in enumerate(items):
            code, r, ms = request(route, item)
            assert code == (422 if i == 2 else 200), (code, r)
            if route == "ask" and i < 2:
                assert "INR 100" in r["answer"]
            if route == "triage" and i == 0:
                assert r["category"] == "late_delivery"
            if route == "predict-risk" and i < 2:
                assert abs(r["probability"] - predict_one(item)) < 1e-9
            body += f"""## POST /{route} · {i + 1}
HTTP {code}, {ms:.3f} ms

Request
```json
{json.dumps(item, indent=2)}
```
Response
```json
{json.dumps(r, indent=2)}
```

"""
    for v in ["v1", "v2"]:
        load_model(v)
    start = time.perf_counter()
    single = np.array([predict_one(o) for o in orders[:100]])
    duration = 1000 * (time.perf_counter() - start)
    dest = OUT / "predictions.csv"
    start = time.perf_counter()
    batch = predict_batch(source, dest)
    elapsed = 1000 * (time.perf_counter() - start)
    diff = abs(batch[:100] - single).max()
    csv_diff = abs(pd.read_csv(dest).probability - batch).max()
    assert diff <= 1e-9 and csv_diff <= 1e-6 and len(batch) == 4000
    report(
        "docs/api_log.md",
        body
        + f"""## Warm prediction benchmark
| Mode | Orders | Total ms | Mean ms per order |
|---|---:|---:|---:|
| Single | 100 | {duration:.4f} | {duration / 100:.6f} |
| Batch including CSV I/O | 4000 | {elapsed:.4f} | {elapsed / 4000:.6f} |

Maximum absolute difference across 100 original in-memory probabilities = {diff:.3e}. CSV round trip over all rows = {csv_diff:.3e}.

A live chat needs one response as soon as the order is identified.  
The nightly proactive review queue can score all completed orders together.  
Batch processing spreads feature setup and model dispatch over thousands of orders.  
Neither mode can screen before arrival because actual delivery time is required.
""",
    )


if __name__ == "__main__":
    verify()
