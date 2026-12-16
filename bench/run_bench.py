"""Latency of the lexical half of retrieval on long transcripts (no model, no network).

Builds a transcript of the requested length by repeating the eval segments, then times chunking,
BM25 index build and BM25 queries. Dense search and the LLM call are not timed here.

    python bench/run_bench.py --hours 1 3 --queries 300
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.retrieval import BM25, chunk_segments  # noqa: E402


def long_transcript(base: list[dict], seconds: float) -> list[dict]:
    span = base[-1]["end"]
    out, k = [], 0
    while not out or out[-1]["end"] < seconds:
        for s in base:
            out.append({"id": len(out), "start": s["start"] + k * span, "end": s["end"] + k * span, "text": s["text"]})
        k += 1
    return out


def pct(xs, p):
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, int(p * len(xs)))], 3)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, nargs="+", default=[1, 3])
    ap.add_argument("--queries", type=int, default=300)
    args = ap.parse_args()
    data = json.loads((ROOT / "eval" / "retrieval_set.json").read_text())
    qs = [q["q"] for q in data["queries"]]
    print(f"python {platform.python_version()}, {platform.machine()}, {platform.processor() or 'unknown cpu'}")
    print("| transcript | segments | chunks | chunk ms | BM25 build ms | query P50 ms | P95 | P99 |")
    print("|---|---|---|---|---|---|---|---|")
    for h in args.hours:
        segs = long_transcript(data["segments"], h * 3600)
        t0 = time.perf_counter()
        docs = chunk_segments(segs, max_chars=500)
        t1 = time.perf_counter()
        bm = BM25(docs)
        t2 = time.perf_counter()
        lat = []
        for i in range(args.queries):
            a = time.perf_counter()
            bm.search(qs[i % len(qs)], 20)
            lat.append((time.perf_counter() - a) * 1000)
        print(f"| {h:g} h | {len(segs)} | {len(docs)} | {(t1 - t0) * 1000:.1f} | {(t2 - t1) * 1000:.1f} | "
              f"{statistics.median(lat):.2f} | {pct(lat, 0.95)} | {pct(lat, 0.99)} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
