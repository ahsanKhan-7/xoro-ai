import json
from pathlib import Path

from langchain_core.documents import Document

from core.retrieval import BM25, HybridRetriever, chunk_segments, fmt_time, format_docs, rrf, tokenize

DATA = json.loads((Path(__file__).resolve().parents[1] / "eval" / "retrieval_set.json").read_text())


def seg(i, start, text):
    return {"id": i, "start": start, "end": start + 5, "text": text}


def test_tokenize_drops_stopwords_and_case():
    assert tokenize("What is the Launch DATE?") == ["launch", "date"]


def test_fmt_time():
    assert fmt_time(0) == "00:00"
    assert fmt_time(125.9) == "02:05"
    assert fmt_time(3725) == "1:02:05"


def test_chunks_keep_times_and_ids_and_overlap():
    segs = [seg(i, i * 5, "x" * 120) for i in range(10)]
    docs = chunk_segments(segs, max_chars=300, overlap=1)
    assert docs[0].metadata["start"] == 0 and docs[0].metadata["segment_ids"] == "0,1"
    # the last segment of one chunk opens the next
    assert docs[1].metadata["segment_ids"].split(",")[0] == "1"
    covered = {int(x) for d in docs for x in d.metadata["segment_ids"].split(",")}
    assert covered == set(range(10))
    assert [d.metadata["chunk_index"] for d in docs] == list(range(len(docs)))


def test_chunk_never_loops_on_one_long_segment():
    docs = chunk_segments([seg(0, 0, "y" * 2000), seg(1, 5, "z")], max_chars=100)
    assert len(docs) == 2


def test_bm25_ranks_exact_term_first_and_skips_zero_scores():
    docs = chunk_segments(DATA["segments"], max_chars=300)
    top = BM25(docs).search("revisit Adyen in Q3 Europe volume", 3)
    assert "7" in top[0].metadata["segment_ids"].split(",")
    assert BM25(docs).search("zzzz qqqq", 3) == []


def test_rrf_rewards_agreement():
    a, b, c = (Document(page_content=x, metadata={"chunk_index": i}) for i, x in enumerate("abc"))
    fused = rrf([[a, b, c], [b, c, a]], top=3)
    assert fused[0].page_content == "b"  # ranks 2 and 1 beat ranks 1 and 3


def test_hybrid_without_dense_is_bm25():
    docs = chunk_segments(DATA["segments"], max_chars=300)
    hy = HybridRetriever(docs, None, k=3)
    assert hy.invoke("launch date") == BM25(docs).search("launch date", 20)[:3]


def test_hybrid_uses_dense_results():
    docs = chunk_segments(DATA["segments"], max_chars=300)
    target = docs[-1]
    hy = HybridRetriever(docs, lambda q, k: [target], k=6)
    assert target in hy.invoke("a question with no matching words xyzzy")


def test_format_docs_sorted_by_time_with_labels():
    d1 = Document(page_content="later", metadata={"start": 70.0, "end": 80.0})
    d2 = Document(page_content="earlier", metadata={"start": 5.0, "end": 9.0})
    out = format_docs([d1, d2])
    assert out.index("earlier") < out.index("later")
    assert out.startswith("[00:05 to 00:09] earlier")


def test_eval_set_gold_ids_exist():
    ids = {s["id"] for s in DATA["segments"]}
    assert len(DATA["queries"]) == 30
    for q in DATA["queries"]:
        assert set(q["gold"]) <= ids and q["type"] in {"keyword", "paraphrase"}
