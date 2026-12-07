"""Keyword retrieval (BM25) over handbook sections, written out in full so every score can be explained.

BM25 scores a section higher when it shares rare words with the question ("paternity", "G2", "notice"), and
dampens long sections and repeated words. See Robertson & Zaragoza, "The Probabilistic Relevance Framework: BM25 and
Beyond" (2009). No embeddings: the handbook is full of exact terms and numbers, which keyword search handles well,
and paraphrases are covered by an LLM query rewrite in qa.py.
"""
from __future__ import annotations

import math
import re
from collections import Counter

from .chunking import Section

STOPWORDS = set(
    "a an the of to in for and or is are am be been do does did i my me we our can could would should will how what "
    "much many who whom when which where why on at by it its with this that these those from per your you get got "
    "if as there any not no so than then into about please tell".split()
)


def tokenize(text: str) -> list[str]:
    """Lower case words and numbers, '4,500' -> '4500', light plural stripping ('leaves' -> 'leave')."""
    words = re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", re.sub(r"(?<=\d),(?=\d)", "", text.lower()))
    out = []
    for w in words:
        if w in STOPWORDS:
            continue
        if len(w) > 4 and w.endswith("ies"):
            w = w[:-3] + "y"
        elif len(w) > 4 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        out.append(w)
    return out


class BM25Index:
    def __init__(self, sections: list[Section], k1: float = 1.5, b: float = 0.75):
        self.sections = sections
        self.k1, self.b = k1, b
        self.docs = [tokenize(s.text) for s in sections]
        self.tf = [Counter(d) for d in self.docs]
        self.avg_len = sum(map(len, self.docs)) / max(len(self.docs), 1)
        n = len(self.docs)
        df = Counter(w for d in self.docs for w in set(d))
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}

    def scores(self, query: str) -> list[float]:
        q = tokenize(query)
        out = []
        for tf, doc in zip(self.tf, self.docs):
            norm = self.k1 * (1 - self.b + self.b * len(doc) / self.avg_len)
            out.append(sum(self.idf[w] * tf[w] * (self.k1 + 1) / (tf[w] + norm) for w in q if w in tf))
        return out

    def ranking(self, query: str) -> list[int]:
        """Section indexes, best first (only sections that share at least one word with the query)."""
        sc = self.scores(query)
        return [i for i in sorted(range(len(sc)), key=lambda i: -sc[i]) if sc[i] > 0]

    def search(self, queries: list[str], k: int = 6) -> list[Section]:
        """Top-k sections for several phrasings of one question, taking turns: the best section of each phrasing,
        then the second best of each, and so on, skipping repeats.

        I first tried Reciprocal Rank Fusion, but it favours sections that rank moderately for every phrasing, so a
        section found only by the rewritten question (4.6 for "my grandmother passed away") dropped out of the top
        k. Taking turns keeps each phrasing's best hits. A section number typed in the question ("what does 4.2
        say") is always included.
        """
        rankings = [self.ranking(q) for q in queries]
        top: list[int] = []
        for rank in range(max(map(len, rankings), default=0)):
            for r in rankings:
                if rank < len(r) and r[rank] not in top:
                    top.append(r[rank])
            if len(top) >= k:
                break
        top = top[:k]
        for q in queries:
            for num in re.findall(r"\b\d+\.\d+\b", q):
                for i, s in enumerate(self.sections):
                    if s.number == num and i not in top:
                        top.insert(0, i)
        return [self.sections[i] for i in top[:k]]
