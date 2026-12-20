import json
import re
from pathlib import Path

from src.rag import retrieve

MIN_SCORE = 0.20
REFUSAL = "No policy found for this question."


def build_prompt(query, chunks, history):
    template = Path("prompts/system_prompt.md").read_text(encoding="utf8")
    lines = []
    for c in chunks:
        if c.get("insufficient"):
            lines.append("INSUFFICIENT")
            continue
        tag = str(c.get("id", c.get("source", "MEMORY"))).strip("[]")
        lines.append(f"[{tag}] " + " ".join(c["text"].split()))
    context = "\n".join(lines) or "INSUFFICIENT"
    return (
        template.replace("{context}", context)
        + "\nHistory\n"
        + json.dumps(history)
        + "\nQuestion\n"
        + json.dumps(query)
    )


def mock_llm(prompt):
    first = (
        prompt.split("\nContext\n", 1)[1].split("\nConstraint\n", 1)[0].splitlines()[0]
    )
    m = re.fullmatch(r"\[(P\d{2}|MEMORY)\] (.+)", first)
    if not m:
        return REFUSAL
    return " ".join(m[2].split()[:78]) + " [" + m[1] + "]"


def evidence(results):
    if not results or results[0]["score"] < MIN_SCORE:
        return []
    return [dict(id=r["id"], text=r["text"].split("\n", 1)[-1]) for r in results]


def answer(query):
    return mock_llm(build_prompt(query, evidence(retrieve(query)), []))
