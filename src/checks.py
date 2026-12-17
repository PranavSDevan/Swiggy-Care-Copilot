"""Regression checks using committed artifacts, no server needed."""

import re
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from src.agent import Memory, run_agent
from src.data import OUT, clean_orders, read_orders, read_tickets
from src.features import build_features
from src.llm import REFUSAL, answer, build_prompt, mock_llm
from src.predict import load_model, predict_batch, predict_one
from src.rag import OUTSIDE, retrieve, sections
from src.text import classify_ticket, clean_text
from src.tools import check_delay_compensation, get_order_details, predict_refund_risk


def checks():
    d = clean_orders(read_orders())
    assert len(d) == 4000 and d.order_id.is_unique and d.refund_requested.sum() == 427
    assert (
        d.is_high_value_order.sum() == 410 and not build_features(d).isna().any().any()
    )
    for s in read_tickets().ticket_text:
        tokens = clean_text(s)
        assert all(re.fullmatch("[a-z]+", t) for t in tokens)
        assert not set(tokens) & {"ord", "https", "worstservice", "support"}
    assert (
        classify_ticket("my order has not arrived and it is late")[0] == "late_delivery"
    )
    assert len(sections()) == 12 and all(answer(q) == REFUSAL for q in OUTSIDE)
    results = retrieve("When is my card refund due?")
    assert results[0]["score"] >= results[1]["score"] >= results[2]["score"]
    prompt = build_prompt("Test", [dict(id="MEMORY", text="Aarav")], [])
    assert mock_llm(prompt) == mock_llm(prompt) == "Aarav [MEMORY]"
    for f in [get_order_details, check_delay_compensation, predict_refund_risk]:
        for oid in ["ORD00026", "ORD999999"]:
            assert "error" in f(oid)
    a, b = Memory(), Memory()
    run_agent("My name is Aarav from Pune.", a)
    assert "Aarav" not in run_agent("What is my name?", b)["answer"]
    load_model("v1")
    source = OUT / "orders_clean.csv"
    rows = pd.read_csv(source).drop(columns="refund_requested")
    sample = rows.sample(20, random_state=42)
    single = [predict_one(row) for row in sample.to_dict("records")]
    with TemporaryDirectory() as folder:
        p = predict_batch(source, Path(folder) / "out.csv")
    diff = max(abs(p[sample.index] - np.array(single)))
    assert diff <= 1e-9
    print(f"All checks passed. Random 20 maximum probability difference = {diff:.3e}")


if __name__ == "__main__":
    checks()
