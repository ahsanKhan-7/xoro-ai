# Retrieval eval results

Data: `eval/retrieval_set.json`, a synthetic 8 minute project meeting split into 48 timestamped
segments, with 30 questions. 15 "keyword" questions share words with the answer; 15
"paraphrase" questions mostly don't. The questions and their gold segments were written before
any retriever was run. Chunks are 300 characters with one segment of overlap (22 chunks).

Metrics are computed on the top 5 chunks. A chunk is relevant when it contains a gold segment.
Recall@k is the share of gold segments covered by the top k chunks.

## Numbers

BM25 was measured locally and on CI with identical results. Dense and hybrid were measured on a
GitHub-hosted `ubuntu-latest` runner (Python 3.12.16, CPU torch 2.15.0,
`sentence-transformers/all-MiniLM-L6-v2`), `retrieval-eval` job on PR #1. They could not be
run locally because the model download was blocked there.

| retriever | subset | Recall@1 | Recall@3 | Recall@5 | MRR | NDCG@5 |
|---|---|---|---|---|---|---|
| bm25 | all (30) | 0.500 | 0.633 | 0.667 | 0.562 | 0.576 |
| bm25 | keyword (15) | 0.867 | 1.000 | 1.000 | 0.933 | 0.943 |
| bm25 | paraphrase (15) | 0.133 | 0.267 | 0.333 | 0.191 | 0.209 |
| **dense** | **all (30)** | **0.833** | **0.950** | **0.950** | **0.894** | **0.862** |
| dense | keyword (15) | 1.000 | 1.000 | 1.000 | 1.000 | 0.923 |
| dense | paraphrase (15) | 0.667 | 0.900 | 0.900 | 0.789 | 0.801 |
| hybrid (RRF, equal weights) | all (30) | 0.667 | 0.850 | 0.950 | 0.768 | 0.798 |
| hybrid | keyword (15) | 0.933 | 1.000 | 1.000 | 0.967 | 0.965 |
| hybrid | paraphrase (15) | 0.400 | 0.700 | 0.900 | 0.569 | 0.632 |

Query latency on the same runner, retrieval only (no LLM call):

| retriever | P50 ms | P95 ms | P99 ms |
|---|---|---|---|
| bm25 | 0.01 | 0.02 | 0.04 |
| dense | 9.94 | 10.96 | 12.26 |
| hybrid | 10.54 | 11.25 | 11.28 |

## What this changed

I expected hybrid to win. It didn't: BM25 finds only a third of the paraphrased answers, and
with equal-weight fusion its wrong guesses push the right dense hit down the list. Dense alone
has the best MRR overall (0.894 vs 0.768) and on paraphrases (0.789 vs 0.569). So the app now
uses dense retrieval by default, and hybrid and BM25 stay available through `XORO_RETRIEVAL`.
Hybrid is slightly better on keyword questions (NDCG@5 0.965 vs 0.923), which is the case for
exact names and numbers. A weighted fusion might keep that without the paraphrase loss, but
tuning weights on these same 30 questions would overfit, so that needs a second, held-out set.

## Limits

- 30 questions on one synthetic meeting is small. Treat differences under about 0.1 as noise.
- The transcript is clean text, not Whisper output, so speech recognition errors are not tested.
- Answer quality (faithfulness, citation accuracy) and end-to-end latency with Whisper and
  Mistral are **unmeasured**.

## Reproduce

```
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install sentence-transformers langchain-core langchain-text-splitters langchain-chroma langchain-huggingface chromadb
python eval/run_retrieval_eval.py --out eval/results.json
python eval/run_retrieval_eval.py --retrievers bm25   # no model download
```

## Lexical benchmark

`python bench/run_bench.py` on a 4 vCPU Intel Xeon @ 2.10GHz, Python 3.13.18. The transcript
is the eval meeting repeated to the target length; chunks are 500 characters.

| transcript | segments | chunks | chunking ms | BM25 build ms | query P50 ms | P95 | P99 |
|---|---|---|---|---|---|---|---|
| 1 h | 384 | 80 | 0.5 | 1.9 | 0.03 | 0.06 | 0.09 |
| 3 h | 1056 | 220 | 1.3 | 4.8 | 0.09 | 0.15 | 0.19 |
