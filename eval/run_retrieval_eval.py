"""Retrieval eval for XORO's transcript chat.

Compares BM25, dense (sentence-transformers + Chroma) and hybrid (RRF of both) on
eval/retrieval_set.json. Reports Recall@1/3/5, MRR, NDCG@5 and per-query latency, overall and
split by query type (keyword vs paraphrase).

    python eval/run_retrieval_eval.py                      # all retrievers
    python eval/run_retrieval_eval.py --retrievers bm25    # no model download needed

A chunk counts as relevant when it contains one of the query's gold segments. If the embedding
model can't be loaded, dense and hybrid are reported as unmeasured, never estimated.
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.retrieval import BM25, HybridRetriever, chunk_segments  # noqa: E402

KS = (1, 3, 5)


def chunk_ids(doc) -> set[int]:
    return {int(x) for x in doc.metadata["segment_ids"].split(",")}


def score_query(ranked, gold: set[int]) -> dict:
    rel = [bool(chunk_ids(d) & gold) for d in ranked]
    out = {}
    for k in KS:
        covered = set().union(*(chunk_ids(d) for d in ranked[:k])) if ranked[:k] else set()
        out[f"recall@{k}"] = len(covered & gold) / len(gold)
    out["mrr"] = next((1 / (i + 1) for i, r in enumerate(rel) if r), 0.0)
    dcg = sum(1 / math.log2(i + 2) for i, r in enumerate(rel[:5]) if r)
    return {**out, "_dcg": dcg}


def run(name, search, queries, docs) -> dict:
    n_rel_by_q = [sum(1 for d in docs if chunk_ids(d) & set(q["gold"])) for q in queries]
    rows, lat = [], []
    for q, n_rel in zip(queries, n_rel_by_q, strict=True):
        t0 = time.perf_counter()
        ranked = search(q["q"])[:5]
        lat.append((time.perf_counter() - t0) * 1000)
        s = score_query(ranked, set(q["gold"]))
        ideal = sum(1 / math.log2(i + 2) for i in range(min(n_rel, 5)))
        s["ndcg@5"] = s.pop("_dcg") / ideal if ideal else 0.0
        s["type"] = q["type"]
        rows.append(s)

    def agg(sub):
        keys = [f"recall@{k}" for k in KS] + ["mrr", "ndcg@5"]
        return {k: round(statistics.fmean(r[k] for r in sub), 3) for k in keys} | {"n": len(sub)}

    lat.sort()
    pct = lambda p: round(lat[min(len(lat) - 1, int(p * len(lat)))], 2)  # noqa: E731
    return {
        "retriever": name,
        "all": agg(rows),
        "keyword": agg([r for r in rows if r["type"] == "keyword"]),
        "paraphrase": agg([r for r in rows if r["type"] == "paraphrase"]),
        "latency_ms": {"p50": pct(0.50), "p95": pct(0.95), "p99": pct(0.99)},
    }


def make_dense(docs, model_name):
    from langchain_chroma import Chroma
    from langchain_huggingface import HuggingFaceEmbeddings

    emb = HuggingFaceEmbeddings(model_name=model_name, model_kwargs={"device": "cpu"})
    store = Chroma(collection_name="eval", embedding_function=emb)
    store.add_documents(docs, ids=[str(d.metadata["chunk_index"]) for d in docs])
    return lambda q, k: store.similarity_search(q, k=k)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "eval" / "retrieval_set.json"))
    ap.add_argument("--retrievers", default="bm25,dense,hybrid")
    ap.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--max-chars", type=int, default=300)
    ap.add_argument("--out", default=None, help="write JSON results here")
    args = ap.parse_args()

    data = json.loads(Path(args.data).read_text())
    docs = chunk_segments(data["segments"], max_chars=args.max_chars)
    wanted = args.retrievers.split(",")
    results, unmeasured = [], {}

    bm25 = BM25(docs)
    if "bm25" in wanted:
        results.append(run("bm25", lambda q: bm25.search(q, 5), data["queries"], docs))

    dense = None
    if {"dense", "hybrid"} & set(wanted):
        try:
            dense = make_dense(docs, args.model)
        except Exception as e:  # model download blocked, no network, missing package
            reason = f"{type(e).__name__}: {str(e).splitlines()[0][:160]}"
            for n in ("dense", "hybrid"):
                if n in wanted:
                    unmeasured[n] = reason
    if dense is not None:
        if "dense" in wanted:
            results.append(run("dense", lambda q: dense(q, 5), data["queries"], docs))
        if "hybrid" in wanted:
            hy = HybridRetriever(docs, dense, k=5)
            results.append(run("hybrid", hy.invoke, data["queries"], docs))

    report = {
        "dataset": {"segments": len(data["segments"]), "chunks": len(docs), "queries": len(data["queries"]),
                    "max_chars": args.max_chars},
        "embedding_model": args.model,
        "environment": {"python": platform.python_version(), "machine": platform.machine(),
                        "processor": platform.processor() or "unknown"},
        "results": results,
        "unmeasured": unmeasured,
    }
    print("| retriever | subset | R@1 | R@3 | R@5 | MRR | NDCG@5 |")
    print("|---|---|---|---|---|---|---|")
    for r in results:
        for sub in ("all", "keyword", "paraphrase"):
            m = r[sub]
            print(f"| {r['retriever']} | {sub} (n={m['n']}) | {m['recall@1']:.3f} | {m['recall@3']:.3f} | "
                  f"{m['recall@5']:.3f} | {m['mrr']:.3f} | {m['ndcg@5']:.3f} |")
    for r in results:
        lt = r["latency_ms"]
        print(f"latency {r['retriever']}: p50 {lt['p50']} ms, p95 {lt['p95']} ms, p99 {lt['p99']} ms")
    for n, why in unmeasured.items():
        print(f"{n}: unmeasured ({why})")
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
