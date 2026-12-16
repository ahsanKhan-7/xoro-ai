"""Manual end-to-end run on one video. Needs network, ffmpeg and API keys; not part of the test suite.

    python examples/run_pipeline_once.py "<youtube url or local file>" [english|hinglish]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dotenv import load_dotenv

load_dotenv()   # MUST be before any core/ imports

from core.extractor import extract_action_items, extract_key_decisions, extract_questions  # noqa: E402
from core.summarizer import generate_title, summarize  # noqa: E402
from core.transcriber import transcribe_all  # noqa: E402
from utils.audio_processor import process_input  # noqa: E402

if len(sys.argv) < 2:
    raise SystemExit(__doc__)
source = sys.argv[1]
language = sys.argv[2] if len(sys.argv) > 2 else "english"  # english: Whisper, hinglish: Sarvam



chunks = process_input(source)


transcript = transcribe_all(chunks, language=language)
print("\n" + "=" * 60)
print("📝 TRANSCRIPT")
print("=" * 60)
print(transcript[:500] + "..." if len(transcript) > 500 else transcript)


title = generate_title(transcript)
summary = summarize(transcript)

print("\n" + "=" * 60)
print(f"📌 TITLE: {title}")
print("=" * 60)
print("\n📋 SUMMARY")
print("-" * 60)
print(summary)



action_items = extract_action_items(transcript)
decisions = extract_key_decisions(transcript)
questions = extract_questions(transcript)

print("\n" + "=" * 60)
print("✅ ACTION ITEMS")
print("=" * 60)
print(action_items)

print("\n" + "=" * 60)
print("🔑 KEY DECISIONS")
print("=" * 60)
print(decisions)

print("\n" + "=" * 60)
print("❓ OPEN QUESTIONS")
print("=" * 60)
print(questions)
