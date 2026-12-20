import math
import os
import re
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd
import torch
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import (
    ENGLISH_STOP_WORDS,
    CountVectorizer,
    TfidfVectorizer,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from torch import nn

from src.data import read_tickets, report

stemmer = PorterStemmer()


def clean_text(s):
    s = re.sub(
        r"https?://\S+|www\.\S+|(?:\border\s+)?#?\bord\d+\b|[@#]\w+", " ", s.lower()
    )
    return re.findall("[a-z]+", s)


def preprocess(s):
    return " ".join(
        stemmer.stem(w) for w in clean_text(s) if w not in ENGLISH_STOP_WORDS
    )


@lru_cache(maxsize=1)
def encoder():
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(2)
    return SentenceTransformer(
        os.getenv("CARE_ENCODER", "sentence-transformers/all-MiniLM-L6-v2"),
        device="cpu",
    )


def embed(strings):
    v = encoder().encode(strings, show_progress_bar=False)
    assert v.shape == (len(strings), 384)
    return v


def tfidf_manual(corpus, doc_index, term):
    docs = [d.split() if isinstance(d, str) else d for d in corpus]
    words = docs[doc_index]
    freq = sum(term in doc for doc in docs)
    return (
        words.count(term) / len(words) * math.log(len(docs) / freq)
        if freq and words
        else 0.0
    )


def describe(t, docs):
    examples = t[["ticket_id", "ticket_text"]].head().copy()
    examples["clean"] = examples.ticket_text.map(lambda s: " ".join(clean_text(s)))
    examples["stems"] = docs[:5]
    body = f"""# Ticket routing
## Cleaning
{examples.to_markdown(index=False)}

Porter stemming merges useful variants cheaply without a part-of-speech model. Examples from the corpus (stem versus dictionary lemma) include delivery → deliveri versus delivery, quality → qualiti versus quality and arrived → arriv versus arrive. Stems can lose readability so the semantic model keeps unstemmed words.

## Representation
Exploration uses all tickets. Supervised vectorization is refitted on training text only.
"""
    for vec in [CountVectorizer(), TfidfVectorizer()]:
        a = vec.fit_transform(docs)
        body += f"\n- {type(vec).__name__} vocabulary {a.shape[1]}, shape {a.shape}, zeros {100 * (1 - a.nnz / np.prod(a.shape)):.5f}%.\n"
    i = next(i for i, d in enumerate(docs) if "refund" in d.split())
    words = docs[i].split()
    df = sum("refund" in d.split() for d in docs)
    top = sorted(
        {w: tfidf_manual(docs, i, w) for w in words}.items(), key=lambda v: -v[1]
    )[:5]
    return (
        body
        + f"""
Manual weights use natural logs without smoothing or vector normalization. Ticket {t.ticket_id[i]} reads “{t.ticket_text[i]}”. Processed terms are `{docs[i]}`. For refund, TF = {words.count("refund")}/{len(words)}, IDF = ln({len(docs)}/{df}) = {math.log(len(docs) / df):.7f}. Product = {tfidf_manual(docs, i, "refund"):.7f}.

{pd.DataFrame(top, columns=["term", "weight"]).to_markdown(index=False, floatfmt=".7f")}

## Balance
{t.category.value_counts().to_frame().to_markdown()}
"""
    )


def network():
    return nn.Sequential(
        nn.Linear(384, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, 6)
    )


def evaluate(y, pred, names):
    scores = classification_report(
        y, pred, output_dict=True, target_names=names, zero_division=0
    )
    frame = pd.DataFrame(scores).T.loc[
        [*names, "macro avg"], ["precision", "recall", "f1-score", "support"]
    ]
    cm = pd.DataFrame(confusion_matrix(y, pred), index=names, columns=names)
    return frame["f1-score"], frame.to_markdown(
        floatfmt=".5f"
    ) + "\n\nActual rows, predicted columns\n\n" + cm.to_markdown()


def fit():
    from src.text import preprocess as processor

    t = read_tickets()
    docs = t.ticket_text.map(processor).tolist()
    body = describe(t, docs)
    names, y = np.unique(t.category, return_inverse=True)
    train, test = train_test_split(
        np.arange(len(t)), test_size=0.2, stratify=y, random_state=42
    )
    linear = make_pipeline(
        TfidfVectorizer(preprocessor=processor),
        LogisticRegression(random_state=42, max_iter=1000),
    )
    linear.fit(t.ticket_text.iloc[train], names[y[train]])
    joblib.dump(linear, "models/ticket_tfidf_v1.pkl")
    a = np.searchsorted(names, linear.predict(t.ticket_text.iloc[test]))
    fa, ra = evaluate(y[test], a, names)
    body += "\n## TF-IDF logistic regression\n" + ra
    torch.manual_seed(42)
    torch.set_num_threads(2)
    x = torch.tensor(embed([" ".join(clean_text(s)) for s in t.ticket_text]))
    assert x.shape == (900, 384)
    net = network()
    opt = torch.optim.Adam(net.parameters(), lr=0.003)
    loss_fn = nn.CrossEntropyLoss()
    target = torch.tensor(y[train], dtype=torch.long)
    losses = []
    net.train()
    for epoch in range(1, 101):
        opt.zero_grad()
        logits = net(x[train])
        loss = loss_fn(logits, target)
        loss.backward()
        opt.step()
        if epoch % 10 == 0:
            losses.append([epoch, loss.item()])
    torch.save(net.state_dict(), "models/ticket_mlp_v1.pt")
    net.eval()
    with torch.no_grad():
        b = net(x[test]).argmax(1).numpy()
        tr = f1_score(y[train], net(x[train]).argmax(1).numpy(), average="macro")
    fb, rb = evaluate(y[test], b, names)
    body += f"""
## MiniLM and MLP
384 → 64 → ReLU → dropout (30%) → 6 raw logits. Dropout discourages reliance on a few hidden units in this small sample. Full-batch Adam with learning rate 0.003, integer targets and cross-entropy.

{pd.DataFrame(losses, columns=["epoch", "loss"]).to_markdown(index=False, floatfmt=".6f")}

{rb}

Loss goes from {losses[0][1]:.5f} at epoch 10 to {losses[-1][1]:.5f} at epoch 100, showing the network fits these labels. Evaluation-mode training macro-F1 {tr:.5f} versus test {fb.iloc[-1]:.5f} gives a gap of {tr - fb.iloc[-1]:.5f}, which can understate overfitting because templates recur across splits.

## Comparison
{pd.DataFrame({"TF-IDF": fa, "MLP": fb}).to_markdown(floatfmt=".5f")}
"""
    ranked = sorted(
        [("TF-IDF", a, fa.iloc[-1]), ("MLP", b, fb.iloc[-1])], key=lambda r: -r[2]
    )
    errors = {}
    for model, pred, _ in ranked:
        for j in np.where(pred != y[test])[0]:
            i = test[j]
            text = t.ticket_text[i]
            cause = (
                "Secondary clause shifts the topic to " + names[pred[j]]
                if "also" in text.lower()
                else "Shared vocabulary obscures the primary intent"
            )
            errors.setdefault(
                i, [model, t.ticket_id[i], text, names[y[i]], names[pred[j]], cause]
            )
    body += "\n## Distinct errors, strongest model first\n" + pd.DataFrame(
        list(errors.values())[:8],
        columns=["model", "ID", "message", "actual", "predicted", "likely cause"],
    ).to_markdown(index=False)
    body += "\n\nUse the MLP for routing because it has higher macro-F1 on this test set. This permitted test-based choice biases the reported performance of the selected router. Validate on independent, non-templated messages before use."
    report("docs/text_report.md", body)


if __name__ == "__main__":
    fit()


@lru_cache(maxsize=1)
def router():
    m = network()
    m.load_state_dict(
        torch.load("models/ticket_mlp_v1.pt", map_location="cpu", weights_only=True)
    )
    return m.eval(), joblib.load("models/ticket_tfidf_v1.pkl").classes_


def classify_ticket(text):
    net, classes = router()
    with torch.no_grad():
        x = torch.tensor(embed([" ".join(clean_text(text))]))
        p = net(x).softmax(1)[0]
    return str(classes[int(p.argmax())]), float(p.max())
