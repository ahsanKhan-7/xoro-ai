"""Turn a YouTube URL or a local file into 16 kHz mono WAV chunks."""
from __future__ import annotations

import logging
import os

log = logging.getLogger("xoro.audio")

DOWNLOAD_DIR = os.getenv("XORO_DOWNLOAD_DIR", "downloads")
CHUNK_MINUTES = 10
MAX_VIDEO_SECONDS = int(os.getenv("XORO_MAX_VIDEO_SECONDS", str(3 * 60 * 60)))


class InputTooLong(ValueError):
    pass


def wav_path_for(downloaded_path: str) -> str:
    """yt-dlp's FFmpegExtractAudio writes <name>.wav whatever the source container was."""
    return os.path.splitext(downloaded_path)[0] + ".wav"


def check_duration(seconds: float | None) -> None:
    if seconds and seconds > MAX_VIDEO_SECONDS:
        raise InputTooLong(f"Video is {seconds / 60:.0f} minutes; the limit is {MAX_VIDEO_SECONDS / 60:.0f} minutes.")


def download_youtube_audio(url: str) -> str:
    import yt_dlp

    os.makedirs(DOWNLOAD_DIR, exist_ok=True)
    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": os.path.join(DOWNLOAD_DIR, "%(id)s.%(ext)s"),  # the id is safe as a file name, a title may not be
        "postprocessors": [{"key": "FFmpegExtractAudio", "preferredcodec": "wav", "preferredquality": "192"}],
        "noplaylist": True,
        "quiet": True,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=False)  # check the length before downloading anything
        check_duration(info.get("duration"))
        info = ydl.extract_info(url, download=True)
        return wav_path_for(ydl.prepare_filename(info))


def convert_to_wav(input_path: str) -> str:
    from pydub import AudioSegment

    output_path = os.path.splitext(input_path)[0] + "_converted.wav"
    audio = AudioSegment.from_file(input_path)
    check_duration(len(audio) / 1000)
    audio.set_channels(1).set_frame_rate(16000).export(output_path, format="wav")
    return output_path


def chunk_audio(wav_path: str, chunk_minutes: float = CHUNK_MINUTES) -> list[str]:
    from pydub import AudioSegment

    audio = AudioSegment.from_wav(wav_path)
    chunk_ms = int(chunk_minutes * 60 * 1000)
    chunks = []
    for i, start in enumerate(range(0, len(audio), chunk_ms)):
        chunk_path = f"{wav_path}_chunk_{i}.wav"
        audio[start: start + chunk_ms].export(chunk_path, format="wav")
        chunks.append(chunk_path)
    return chunks


def is_url(source: str) -> bool:
    return source.startswith(("http://", "https://"))


def process_input(source: str) -> list[str]:
    if is_url(source):
        log.info("Downloading audio from URL")
        wav_path = download_youtube_audio(source)
    else:
        log.info("Converting local file to WAV")
        wav_path = convert_to_wav(source)
    chunks = chunk_audio(wav_path)
    log.info("Audio ready: %d chunk(s)", len(chunks))
    return chunks
