"""Speech to text with timestamps.

English goes to a local Whisper model. Hinglish goes to Sarvam's speech-to-text-translate API,
which returns English. Both paths now return timestamped segments, so answers in the chat can
point to the moment in the video they came from.
"""
from __future__ import annotations

import logging
import os

import requests

log = logging.getLogger("xoro.transcriber")

# Sarvam's sync STT-translate API rejects audio longer than 30 s, so each chunk is cut into 25 s pieces.
SARVAM_PIECE_SECONDS = 25
CHUNK_SECONDS = 600  # must match utils.audio_processor.chunk_audio's chunk length

WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small")
SARVAM_API_KEY = os.getenv("SARVAM_API_KEY")
SARVAM_STT_TRANSLATE_URL = "https://api.sarvam.ai/speech-to-text-translate"
SARVAM_MODEL = os.getenv("SARVAM_STT_MODEL", "saaras:v2.5")
SARVAM_TIMEOUT_S = int(os.getenv("SARVAM_TIMEOUT_S", "120"))

_model = None


def load_model():
    global _model
    if _model is None:
        import whisper  # imported lazily so tests and the Sarvam path don't need torch
        log.info("Loading Whisper model %s", WHISPER_MODEL)
        _model = whisper.load_model(WHISPER_MODEL)
    return _model


def _segment(start: float, end: float, text: str) -> dict:
    return {"start": round(float(start), 2), "end": round(float(end), 2), "text": " ".join(text.split())}


def transcribe_chunk_whisper(chunk_path: str, offset: float = 0.0) -> list[dict]:
    result = load_model().transcribe(chunk_path, task="transcribe")
    segments = result.get("segments") or []
    if not segments:
        text = result.get("text", "")
        return [_segment(offset, offset, text)] if text.strip() else []
    return [_segment(offset + s["start"], offset + s["end"], s["text"]) for s in segments if s["text"].strip()]


def _send_to_sarvam(piece_path: str) -> str:
    """Send one WAV file of at most 30 s to Sarvam and return the English transcript."""
    headers = {"api-subscription-key": SARVAM_API_KEY}
    with open(piece_path, "rb") as f:
        files = {"file": (os.path.basename(piece_path), f, "audio/wav")}
        data = {"model": SARVAM_MODEL, "with_diarization": "false"}
        response = requests.post(SARVAM_STT_TRANSLATE_URL, headers=headers, files=files, data=data,
                                 timeout=SARVAM_TIMEOUT_S)
    if not response.ok:
        # The body can echo request details, so log only the status code.
        log.error("Sarvam returned HTTP %s", response.status_code)
        response.raise_for_status()
    return response.json().get("transcript", "")


def transcribe_chunk_sarvam(chunk_path: str, offset: float = 0.0) -> list[dict]:
    if not SARVAM_API_KEY:
        raise RuntimeError("SARVAM_API_KEY is not set in the environment or .env")
    from pydub import AudioSegment

    audio = AudioSegment.from_wav(chunk_path)
    piece_ms = SARVAM_PIECE_SECONDS * 1000
    segments = []
    for i, start in enumerate(range(0, len(audio), piece_ms)):
        piece = audio[start: start + piece_ms]
        piece_path = f"{chunk_path}_sv_{i}.wav"
        piece.export(piece_path, format="wav")
        try:
            text = _send_to_sarvam(piece_path)
        finally:
            if os.path.exists(piece_path):
                os.remove(piece_path)
        if text.strip():
            segments.append(_segment(offset + start / 1000, offset + (start + len(piece)) / 1000, text))
    return segments


def transcribe_chunk_segments(chunk_path: str, language: str = "english", offset: float = 0.0) -> list[dict]:
    """english uses Whisper (local); hinglish uses Sarvam (translates to English)."""
    if language.lower() == "hinglish":
        return transcribe_chunk_sarvam(chunk_path, offset)
    return transcribe_chunk_whisper(chunk_path, offset)


def transcribe_segments(chunks: list[str], language: str = "english", chunk_seconds: int = CHUNK_SECONDS) -> list[dict]:
    segments: list[dict] = []
    for i, chunk in enumerate(chunks):
        log.info("Transcribing chunk %d/%d", i + 1, len(chunks))
        segments.extend(transcribe_chunk_segments(chunk, language, offset=i * chunk_seconds))
    for i, seg in enumerate(segments):
        seg["id"] = i
    return segments


def segments_to_text(segments: list[dict]) -> str:
    return " ".join(s["text"] for s in segments).strip()


def transcribe_all(chunks: list[str], language: str = "english") -> str:
    """Plain transcript, kept for callers that don't need timestamps."""
    return segments_to_text(transcribe_segments(chunks, language))
