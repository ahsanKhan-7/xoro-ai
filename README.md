<div align="center">

# ⚡ XORO AI

### Turning conversations into intelligence.

Transcribe. Summarise. Extract decisions. Chat with the result.
A production-style meeting/video intelligence assistant with a premium glassmorphic UI.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![RAG](https://img.shields.io/badge/Architecture-RAG-7c3aed?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-06b6d4?style=flat-square)
![Status](https://img.shields.io/badge/Status-Active%20Development-34d399?style=flat-square)

</div>

---

## 📌 Overview

**XORO AI** takes a YouTube link or a local audio/video file and turns it into something you can actually *use*: a clean transcript, an auto-generated title, a summary, extracted action items / decisions / open questions, and a chat interface that answers questions grounded in the transcript using **Retrieval-Augmented Generation (RAG)**.

It's built as a real pipeline, not a single API call — every stage (audio → transcript → title → summary → extraction → vector index) is tracked, surfaced live in the UI, and recoverable on failure.

> 💬 Built as a portfolio project to demonstrate an end-to-end applied AI pipeline: audio ingestion, transcription, LLM-based summarisation/extraction, and a working RAG chat layer — wrapped in a UI that doesn't look like a developer demo.

---

## 🚀 Features

| Category | What it does |
|---|---|
| 🎙️ **Ingestion** | Accepts a YouTube URL *or* a local file path; handles chunking/preprocessing automatically |
| 📝 **Transcription** | Converts speech to a clean, structured transcript |
| 🏷️ **Auto-Titling** | Generates a descriptive session title from the transcript |
| 📋 **Summarisation** | Produces a concise, readable summary of the full conversation |
| 🔍 **Structured Extraction** | Pulls out **action items**, **key decisions**, and **open questions** separately |
| 🧠 **RAG Chat** | Ask free-form questions about the content and get answers grounded in the transcript (not hallucinated) |
| 🖥️ **Live Pipeline Status** | Sidebar shows each stage (audio → transcript → title → summary → extraction → RAG) as it completes |
| ✨ **Premium UI** | Glassmorphism cards with real depth (specular highlights, layered shadows), animated aurora background, terminal-style animated hero, glowing chat bubbles |

---

## 🧠 How it works (pipeline)

```mermaid
flowchart LR
    A[YouTube URL / File Path] --> B[Audio Processing]
    B --> C[Transcription]
    C --> D[Title Generation]
    C --> E[Summarisation]
    C --> F[Extraction\nAction Items · Decisions · Questions]
    C --> G[RAG Index Build]
    G --> H[Chat — ask_question]
    D & E & F --> I[Results Dashboard]
    H --> I
```

Every stage updates a `pipeline_steps` state object that drives the live status dots in the sidebar (pending → active → done), so a long-running job never feels like a black box.

---

## 🗺️ Code map

Which file does what:

```mermaid
flowchart LR
    U(["YouTube link or<br/>audio / video file"]) --> APP["app.py<br/>Streamlit UI"]
    APP --> A["utils/audio_processor.py<br/>get and prepare audio"]
    A --> T["core/transcriber.py<br/>speech to text"]
    T --> S["core/summarizer.py<br/>title + summary"]
    T --> E["core/extractor.py<br/>actions, decisions, questions"]
    T --> V["core/vector_store.py<br/>Chroma index"]
    V --> R["core/rag_engine.py<br/>grounded answers"]
    R --> C(["Chat with the video"])
```

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| **UI / Frontend** | Streamlit (custom CSS — glassmorphism, animated gradients, terminal-style hero) |
| **Transcription** | OpenAI Whisper (openai-whisper) |
| **Summarisation & Extraction** | Mistral API (mistral-small-latest) |
| **RAG / Retrieval** | ChromaDB via LangChain (langchain-chroma) |
| **Orchestration** | LangChain Expression Language (LCEL) pipelines |
| **Media Handling** | yt-dlp / ffmpeg / pydub for ingestion & audio extraction *(confirm)* |
| **Config** | `python-dotenv` for environment-based secrets |

> 
---

## 📂 Project Structure

```
xoro-ai/
├── app.py                     # Streamlit entrypoint — UI, pipeline orchestration, RAG chat
├── core/
│   ├── transcriber.py          # transcribe_all()
│   ├── summarizer.py           # summarize(), generate_title()
│   ├── extractor.py            # extract_action_items(), extract_key_decisions()
│   └── rag_engine.py           # build_rag_chain(), ask_question()
├── utils/
│   └── audio_processor.py      # process_input()
├── .env                        # API keys / secrets (not committed)
├── requirements.txt
└── README.md
```

---

## 💻 Getting Started

### Prerequisites
- Python 3.10+
- `ffmpeg` installed and available on your system `PATH`
- API key(s) for whichever LLM / transcription provider your `core/` modules call

### 1. Clone the repository
```bash
git clone https://github.com/your-username/xoro-ai.git
cd xoro-ai
```

### 2. Create a virtual environment
```bash
python -m venv venv
source venv/bin/activate        # macOS/Linux
venv\Scripts\activate           # Windows
```

### 3. Install dependencies
```bash
uv pip install -r requirements.txt
```

### 4. Configure environment variables
Create a `.env` file in the project root:
```env
# Add the keys your core/ modules actually require, e.g.
OPENAI_API_KEY=your_key_here
GEMINI_API_KEY=your_key_here
```

### 5. Run the app
```bash
streamlit run app.py
```
Then open the local URL Streamlit prints in your terminal (usually `http://localhost:8501`).

---

## ▶️ Usage

1. Open the **XORO Control Center** in the sidebar.
2. Paste a YouTube URL or a local file path.
3. Pick a language.
4. Hit **⚡ Analyse** — watch the pipeline status update live in the sidebar.
5. Once complete, review the **Summary**, **Action Items**, **Key Decisions**, and **Open Questions** cards.
6. Open **💬 Chat with your Meeting** and ask anything — answers are grounded in the transcript via RAG.

---

## 🧩 Known Limitations

Being upfront about these is part of the point of this project:

- Currently wired for a single language path in the UI selector — the pipeline is built to extend to more.
- Long videos increase processing time linearly with transcription/extraction calls; no caching layer yet.
- No persistent storage — results live in `st.session_state` for the current session only.

---

## 🗺️ Roadmap

- [ ] Persist sessions (SQLite / lightweight DB) instead of session-only state
- [ ] Multi-language transcription support
- [ ] Export summary/transcript as PDF or Markdown
- [ ] Streaming token-by-token chat responses
- [ ] Docker image for one-command deployment

---

## 🤝 Contributing

Issues and PRs are welcome. If you're proposing a UI change, please keep the existing glass/aurora visual language consistent.

## 📄 License

Licensed under the [MIT License](LICENSE).

---

<div align="center">

**XORO AI** — built by [Ahsan](https://github.com/your-username) as part of an applied AI/ML engineering portfolio.

</div>