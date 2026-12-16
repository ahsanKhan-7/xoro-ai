# XORO AI

Turn a YouTube link or a recording into a transcript, a summary, action items, decisions, open
questions, and a chat that answers from the video with timestamps.

[![ci](https://github.com/ahsanKhan-7/xoro-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/ahsanKhan-7/xoro-ai/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%E2%80%933.13-3776AB)
![License](https://img.shields.io/badge/license-MIT-informational)

## What it does

| Stage | How |
|---|---|
| Input | YouTube URL (yt-dlp) or a local audio or video file (pydub and FFmpeg), 16 kHz mono, 10 minute chunks |
| Speech to text | English: local Whisper. Hinglish: Sarvam speech-to-text-translate, which returns English. Both keep timestamps |
| Title, summary | Map-reduce summary with Mistral (`mistral-small-latest`) |
| Extraction | Action items with owner and deadline, key decisions, open questions |
| Chat | Retrieval over the transcript, answers cite the time range they came from, for example `[02:10]` |

## Architecture

```mermaid
flowchart LR
    U(["YouTube link or file"]) --> A["utils/audio_processor.py<br/>length check, wav, 10 min chunks"]
    A --> T["core/transcriber.py<br/>Whisper or Sarvam, timestamped segments"]
    T --> S["core/summarizer.py<br/>title, map-reduce summary"]
    T --> E["core/extractor.py<br/>actions, decisions, questions"]
    T --> C["core/retrieval.py<br/>segment chunks with start and end time"]
    C --> V["core/vector_store.py<br/>one Chroma collection per video"]
    V --> R["core/rag_engine.py<br/>dense retrieval, cited answers"]
    R --> Q(["Chat with the video"])
```

Each video gets its own vector collection, named from a hash of its transcript. Earlier
versions shared one collection, so a question about a new video could retrieve text from an old
one; `tests/test_rag_engine.py::test_videos_do_not_leak_into_each_other` guards against that.

## Retrieval quality

30 questions over a timestamped synthetic meeting, half worded like the answer and half
paraphrased. Full table, method and limits in [eval/RESULTS.md](eval/RESULTS.md).

| retriever | Recall@1 | Recall@5 | MRR | NDCG@5 | P50 latency |
|---|---|---|---|---|---|
| BM25 | 0.500 | 0.667 | 0.562 | 0.576 | 0.01 ms |
| **Dense (default)** | **0.833** | **0.950** | **0.894** | **0.862** | 9.9 ms |
| Hybrid, equal-weight RRF | 0.667 | 0.950 | 0.768 | 0.798 | 10.5 ms |

Dense and hybrid were measured on a GitHub Actions runner; BM25 locally and on CI. Hybrid lost
to dense because BM25 misses most paraphrased questions, so dense is the default and the others
are available with `XORO_RETRIEVAL=hybrid` or `bm25`. Answer faithfulness and end-to-end
latency with Whisper and Mistral are not measured yet.

## Run it

Needs Python 3.10 to 3.13 and FFmpeg on your PATH.

```bash
git clone https://github.com/ahsanKhan-7/xoro-ai.git
cd xoro-ai
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # add MISTRAL_API_KEY, and SARVAM_API_KEY for Hinglish
streamlit run app.py
```

Command line version: `python main.py`. One-off run without the UI:
`python examples/run_pipeline_once.py "<url or file>" english`.

Settings (all optional) are listed in [.env.example](.env.example): model names, LLM timeout and
retries, retrieval mode, top k, the maximum video length (3 hours by default) and the download
folder.

## Tests and checks

```bash
pip install -r requirements-dev.txt
ruff check .
pytest --cov                              # 41 tests, no network or API keys, 96% of core and utils
python eval/run_retrieval_eval.py         # needs the embedding model; --retrievers bm25 works offline
python bench/run_bench.py                 # lexical chunking and search timing on 1 h and 3 h transcripts
```

The tests use fake embeddings and fake chat models, so they check the wiring (isolation,
timestamps, prompt contents, transcriber routing, download checks) rather than model quality.
CI runs lint and tests on Python 3.11 to 3.13, the retrieval eval, `pip-audit` and a secret scan.

## Project layout

```
app.py                    Streamlit UI and pipeline steps
main.py                   command line pipeline and chat
core/llm.py               chat model factory with timeout and retries
core/transcriber.py       Whisper and Sarvam, timestamped segments
core/summarizer.py        title and map-reduce summary
core/extractor.py         action items, decisions, open questions
core/retrieval.py         segment chunking, BM25, RRF, time-labelled context
core/vector_store.py      per-video Chroma collections
core/rag_engine.py        retriever selection and the answer chain
utils/audio_processor.py  download, convert, length check, chunking
eval/                     retrieval set, eval runner, results
bench/                    lexical retrieval benchmark
tests/                    unit tests
```

## Limits

- The whole transcript is sent to the extraction prompts, so very long videos can exceed the
  model's context window. The summary uses map-reduce and does not have this problem.
- Results live in the Streamlit session and are gone after a restart.
- Sarvam pieces are 25 seconds, so Hinglish citations are only accurate to about 25 seconds.
- Transcripts are sent to Mistral, and to Sarvam for Hinglish. Don't use it for recordings
  you can't share with those services. See [SECURITY.md](SECURITY.md).

## More

- [eval/RESULTS.md](eval/RESULTS.md): retrieval numbers and method
- [SECURITY.md](SECURITY.md): threat model, data flow, known advisories
- [INTERVIEW_GUIDE.md](INTERVIEW_GUIDE.md): design questions and answers
- [CHANGELOG.md](CHANGELOG.md)

## License

[MIT](LICENSE)
