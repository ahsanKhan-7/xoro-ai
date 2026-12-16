"""Timestamped chunks, BM25, and hybrid (BM25 + dense) retrieval with reciprocal rank fusion.

Pure Python except for the dense half, which uses whatever vector store is passed in.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Callable, Sequence

from langchain_core.documents import Document

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = frozenset(
    "a an and are as at be but by can do does for from has have how i if in is it its of on or our so that the their "
    "them then there this to was we were what when where which who why will with you your".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


def fmt_time(seconds: float) -> str:
    s = int(seconds)
    h, rem = divmod(s, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def chunk_segments(segments: Sequence[dict], max_chars: int = 500, overlap: int = 1) -> list[Document]:
    """Group consecutive transcript segments into chunks of about max_chars, keeping start and end times.

    `overlap` repeats the last N segments of a chunk at the start of the next one, so an answer
    that spans a boundary is still retrievable in one piece.
    """
    docs: list[Document] = []
    i = 0
    n = len(segments)
    while i < n:
        j, size = i, 0
        while j < n and (j == i or size + len(segments[j]["text"]) <= max_chars):
            size += len(segments[j]["text"]) + 1
            j += 1
        part = segments[i:j]
        docs.append(Document(
            page_content=" ".join(s["text"].strip() for s in part),
            metadata={"chunk_index": len(docs), "start": float(part[0]["start"]), "end": float(part[-1]["end"]),
                      "segment_ids": ",".join(str(s.get("id", i + k)) for k, s in enumerate(part))},
        ))
        if j >= n:
            break
        i = max(j - overlap, i + 1)
    return docs


class BM25:
    """Okapi BM25 over a fixed list of documents."""

    def __init__(self, docs: Sequence[Document], k1: float = 1.5, b: float = 0.75):
        self.docs = list(docs)
        self.k1, self.b = k1, b
        self.tfs = [Counter(tokenize(d.page_content)) for d in self.docs]
        self.lens = [sum(tf.values()) for tf in self.tfs]
        self.avg = (sum(self.lens) / len(self.lens)) if self.lens else 0.0
        df: Counter = Counter()
        for tf in self.tfs:
            df.update(tf.keys())
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def scores(self, query: str) -> list[float]:
        q = tokenize(query)
        out = []
        for tf, length in zip(self.tfs, self.lens, strict=True):
            s = 0.0
            for t in q:
                f = tf.get(t, 0)
                if f:
                    norm = self.k1 * (1 - self.b + self.b * length / (self.avg or 1))
                    s += self.idf[t] * f * (self.k1 + 1) / (f + norm)
            out.append(s)
        return out

    def search(self, query: str, k: int) -> list[Document]:
        sc = self.scores(query)
        order = sorted((i for i in range(len(sc)) if sc[i] > 0), key=lambda i: (-sc[i], i))
        return [self.docs[i] for i in order[:k]]


def rrf(rankings: Sequence[Sequence[Document]], k: int = 60, top: int = 5) -> list[Document]:
    """Reciprocal rank fusion: score(d) = sum over lists of 1 / (k + rank)."""
    score: dict[int, float] = {}
    by_key: dict[int, Document] = {}
    for ranking in rankings:
        for rank, d in enumerate(ranking, 1):
            key = int(d.metadata["chunk_index"])
            score[key] = score.get(key, 0.0) + 1.0 / (k + rank)
            by_key[key] = d
    order = sorted(score, key=lambda c: (-score[c], c))
    return [by_key[c] for c in order[:top]]


class HybridRetriever:
    """BM25 and a dense search, fused with RRF. `dense` is any callable (query, k) -> documents."""

    def __init__(self, docs: Sequence[Document], dense: Callable[[str, int], list[Document]] | None,
                 k: int = 6, fetch_k: int = 20):
        self.bm25 = BM25(docs)
        self.dense = dense
        self.k, self.fetch_k = k, fetch_k

    def invoke(self, query: str) -> list[Document]:
        lexical = self.bm25.search(query, self.fetch_k)
        if self.dense is None:
            return lexical[: self.k]
        return rrf([lexical, self.dense(query, self.fetch_k)], top=self.k)


def format_docs(docs: Sequence[Document]) -> str:
    """Context block for the LLM, each chunk labelled with its time range so answers can cite it."""
    parts = []
    for d in sorted(docs, key=lambda d: d.metadata.get("start", 0.0)):
        if "start" in d.metadata:
            parts.append(f"[{fmt_time(d.metadata['start'])} to {fmt_time(d.metadata['end'])}] {d.page_content}")
        else:
            parts.append(d.page_content)
    return "\n\n".join(parts)
