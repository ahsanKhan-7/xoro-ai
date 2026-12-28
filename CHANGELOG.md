# Changelog

## 0.2.0 (2026-12-16)

### Fixed
- Questions about one video could retrieve text from earlier videos, because every video shared
  one persisted Chroma collection. Each video now has its own collection.
- `langchain-chroma` and `langchain-text-splitters` were imported but missing from the
  requirements; pydub failed on Python 3.13 without `audioop-lts`.
- Downloaded audio was only found for `.webm` and `.m4a` sources; any container now works.
- The download folder was misspelled `downloades`; it is now `downloads`.

### Added
- Timestamped transcript segments from Whisper and Sarvam, and answers that cite time ranges.
- BM25, reciprocal rank fusion and a choice of dense, hybrid or BM25 retrieval.
- Retrieval eval (30 questions) with Recall@k, MRR, NDCG@5 and latency; results in `eval/RESULTS.md`.
- 41 unit tests with fake embeddings and fake chat models, a lexical benchmark, CI with lint,
  tests, the eval, `pip-audit` and gitleaks, Dependabot.
- Timeouts and retry limits on Mistral calls, a question length cap, a video length check
  before download, `.env.example`, SECURITY.md.

### Changed
- Dense retrieval is the default, because it beat hybrid on the eval.
- `Requirements.txt` is now `requirements.txt` and lists only imported packages.
- The committed `vector_db/` folder is removed from the tree and ignored. It is still in the
  git history.
- `test.py`, which downloaded a YouTube video, moved to `examples/run_pipeline_once.py`.
