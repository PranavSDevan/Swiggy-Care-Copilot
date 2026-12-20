import re

from src.rag import cosine_sim
from src.text import embed

MAX_CONTEXT_TOKENS = 150


class Memory:
    def __init__(self):
        self.buffer = []
        self.facts = {}
        self.vectors = []

    def remember(self, message, answer, order_id=None):
        self.buffer.extend(
            [dict(role="user", text=message), dict(role="AI", text=answer)]
        )
        for key, pattern in [
            ("name", r"\b(?:I am|My name is)\s+([A-Za-z]+)"),
            ("city", r"\bfrom\s+([A-Za-z]+)"),
        ]:
            m = re.search(pattern, message, re.I)
            if m and m[1].lower() not in {
                "my",
                "the",
                "a",
                "waiting",
                "asking",
                "having",
            }:
                self.facts[key] = m[1]
        if order_id:
            self.facts["order_id"] = order_id
        self.vectors.append((len(self.vectors) + 1, message, embed([message])[0]))

    def recall(self, query, k=2):
        if not self.vectors:
            return []
        v = embed([query])[0]
        hits = [
            dict(turn=i, text=s, score=cosine_sim(v, u)) for i, s, u in self.vectors
        ]
        return sorted(hits, key=lambda a: -a["score"])[:k]

    def history_for_prompt(self):
        used = 0
        view = []
        for item in reversed(self.buffer):
            used += len(item["text"].split())
            if used > MAX_CONTEXT_TOKENS:
                break
            view.append(item)
        return view[::-1]
