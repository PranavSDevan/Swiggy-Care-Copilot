import json
import re
from functools import lru_cache

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.metrics.pairwise import cosine_similarity

from src.data import OUT, RAW, report
from src.text import embed


def section_chunks(text):
    headers = list(re.finditer(r"^## (P\d\d) ", text, re.M))
    return [
        dict(
            id=m[1],
            text=text[
                m.start() : headers[i + 1].start()
                if i + 1 < len(headers)
                else len(text)
            ].strip(),
            start=m.start(),
            policies=[m[1]],
        )
        for i, m in enumerate(headers)
    ]


def fixed_chunks(text):
    sections = section_chunks(text)
    return [
        dict(
            id=f"F{i // 200 + 1:02}",
            text=text[i : i + 200],
            start=i,
            policies=[
                s["id"]
                for s in sections
                if s["start"] < i + 200 and s["start"] + len(s["text"]) > i
            ],
        )
        for i in range(0, len(text), 200)
    ]


def cosine_sim(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    den = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / den) if den else 0.0


def index(chunks):
    vec = embed([s["text"] for s in chunks])
    assert vec.shape[1] == 384
    return [dict(s, vector=v.tolist()) for s, v in zip(chunks, vec)]


STORE = OUT / "policies.json"


@lru_cache(maxsize=1)
def sections():
    return json.loads(STORE.read_text(encoding="utf8"))


def words(s):
    return set(re.findall(r"\w+", s.lower())) - ENGLISH_STOP_WORDS


def rank(store, score, k):
    rows = [
        dict(id=s["id"], text=s["text"], policies=s["policies"], score=score(s))
        for s in store
    ]
    return sorted(rows, key=lambda r: -r["score"])[:k]


def retrieve(query, k=3, store=None):
    q = embed([query])[0]
    return rank(
        sections() if store is None else store, lambda s: cosine_sim(q, s["vector"]), k
    )


def keyword(query, k=3):
    return rank(sections(), lambda s: len(words(query) & words(s["text"])), k)


QUESTIONS = [
    "My food reached after an hour, do I get anything for the wait?",
    "How long until the money is back in my bank account after cancelling?",
    "They forgot to include my raita",
    "The biryani was stone cold and soggy when it arrived",
    "Amount debited from my UPI but the order did not go through",
    "Can I pay by cash for a 3000 rupee order?",
    "I changed my mind right after placing the order, any charge?",
    "Can I use two coupons together?",
    "I got a new SIM and need to update my registered number",
    "The app freezes whenever I open the cart",
    "Do Gold members pay delivery fee on small orders?",
    "Nobody solved my issue for three days, who do I talk to?",
]
OUTSIDE = [
    "What is the capital of Australia?",
    "Recommend a good laptop under 60000 rupees",
    "How do I invest in mutual funds?",
]


def evaluate():
    import pandas as pd

    from src.llm import MIN_SCORE, REFUSAL, answer

    t = (RAW / "policies.md").read_text(encoding="utf8")
    sec = index(section_chunks(t))
    assert len(sec) == 12
    STORE.write_text(json.dumps(sec, indent=1), encoding="utf8")
    sections.cache_clear()
    fixed = index(fixed_chunks(t))
    examples = [
        c
        for c in fixed
        if c["start"] and t[c["start"] - 1].isalpha() and c["text"][0].isalpha()
    ][:3]
    assert len(examples) == 3
    errors = [
        abs(
            cosine_sim(a["vector"], b["vector"])
            - cosine_similarity([a["vector"]], [b["vector"]])[0, 0]
        )
        for a in sec
        for b in fixed
    ]
    assert len(errors) >= 20 and max(errors) < 1e-6
    body = f"""# Policy retrieval
{len(sec)} sections and {len(fixed)} consecutive 200-character windows. An offset overlap with any nonblank section text counts for fixed retrieval. Maximum absolute cosine discrepancy over {len(errors)} pairs = {max(errors):.3e}.

## Broken boundaries
Each example starts inside a word. Splitting conditions from remedies can attach a deadline to the wrong policy or omit the subject entirely.
"""
    for e in examples:
        body += f"\n{e['id']} at character {e['start']}\n\n```text\n{e['text']}\n```\n"
    notes = [
        "Food and hour overlap quality complaints and the ETA is implicit.",
        "Money back after cancellation means a refund, without the word refund.",
        "Forgot raita implies missing item without shared nouns.",
        "",
        "Debited means deducted. UPI alone favors timelines.",
        "Cash ties generic order matches and rupees differs from INR.",
        "",
        "Coupons means promo codes.",
        "",
        "",
        "Fixed window confuses payment and delivery phrases with cash rules.",
        "Unsolved issue implies escalation without mentioning tickets. Three days competes with refund timing.",
    ]
    rows = []
    scores = []
    hit = np.zeros((3, 2), int)
    correct = refused = outside = 0
    for i, q in enumerate(QUESTIONS + OUTSIDE):
        r = retrieve(q)
        result = answer(q)
        gold = f"P{i + 1:02}" if i < 12 else "outside"
        scores.append([q, gold, r[0]["id"], r[0]["score"], result])
        if i >= 12:
            outside += int(result == REFUSAL)
            continue
        correct += int(result.endswith("[" + gold + "]"))
        refused += int(result == REFUSAL)
        methods = [keyword(q), r, retrieve(q, 3, fixed)]
        for j, items in enumerate(methods):
            for h, k in enumerate([1, 3]):
                hit[j, h] += any(gold in a["policies"] for a in items[:k])
        win = methods[2][0]
        rows.append(
            [
                q,
                gold,
                methods[0][0]["id"],
                r[0]["id"],
                win["id"] + " " + ",".join(win["policies"]),
                notes[i],
            ]
        )
    assert outside == 3
    summary = [
        [name, *[f"{n}/12 ({n / 12:.2%})" for n in pair]]
        for name, pair in zip(["Keyword", "Section", "Fixed"], hit)
    ]
    body += f"""
## Top results
Keyword counts distinct shared non-stopwords with handbook order breaking ties.

{pd.DataFrame(rows, columns=["Question", "Gold", "Keyword", "Section", "Fixed overlap", "Interpretation"]).to_markdown(index=False)}

{pd.DataFrame(summary, columns=["Method", "hit@1", "hit@3"]).to_markdown(index=False)}

## Grounding check
MIN_SCORE = {MIN_SCORE} lies between the highest unrelated score ({max(v[3] for v in scores[12:]):.5f}) and lowest relevant score ({min(v[3] for v in scores[:12]):.5f}). This small calibration set cannot establish a general refusal guarantee. Correct citations {correct}/12, mistaken refusals {refused}/12, outside refusals {outside}/3. A relevant-looking answer can still cite the wrong rule.

{pd.DataFrame(scores, columns=["Question", "Expected", "First", "Cosine", "Actual answer"]).to_markdown(index=False, floatfmt=".6f")}

## Retrieval and training
A new delivery cutoff requires changing a handbook entry and rebuilding its vector.  
The next lookup then sees the revised amount and time together.  
Section IDs let a reviewer trace each decision to its source.  
A versioned store can be rolled back without fitting new weights.  
Fine-tuning for every handbook change would need examples and checks for stale rules.  
Retrieval still needs paraphrase tests because similarity can select a neighboring topic.  
Refund risk instead calls for a fitted classifier because a handbook cannot estimate event frequency from joint order characteristics.
"""
    report("docs/rag_report.md", body)


if __name__ == "__main__":
    evaluate()
