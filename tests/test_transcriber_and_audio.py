import pytest

from core import transcriber
from utils import audio_processor as ap


def test_whisper_segments_are_offset_by_chunk(monkeypatch):
    class FakeModel:
        def transcribe(self, path, task):
            return {"text": "hi there", "segments": [{"start": 1.0, "end": 2.5, "text": " hi "},
                                                     {"start": 2.5, "end": 3.0, "text": "  "},
                                                     {"start": 3.0, "end": 4.0, "text": "there"}]}

    monkeypatch.setattr(transcriber, "load_model", lambda: FakeModel())
    segs = transcriber.transcribe_segments(["c0.wav", "c1.wav"], "english", chunk_seconds=600)
    assert [(s["start"], s["text"]) for s in segs] == [(1.0, "hi"), (3.0, "there"), (601.0, "hi"), (603.0, "there")]
    assert [s["id"] for s in segs] == [0, 1, 2, 3]
    assert transcriber.segments_to_text(segs) == "hi there hi there"


def test_whisper_without_segments_keeps_text(monkeypatch):
    fake = type("M", (), {"transcribe": lambda s, p, task: {"text": "x"}})()
    monkeypatch.setattr(transcriber, "load_model", lambda: fake)
    assert transcriber.transcribe_chunk_whisper("c.wav", offset=10)[0] == {"start": 10.0, "end": 10.0, "text": "x"}


def test_hinglish_routes_to_sarvam(monkeypatch):
    calls = []
    monkeypatch.setattr(transcriber, "transcribe_chunk_sarvam", lambda p, o: calls.append((p, o)) or [])
    monkeypatch.setattr(transcriber, "transcribe_chunk_whisper", lambda p, o: pytest.fail("whisper used"))
    transcriber.transcribe_segments(["a.wav", "b.wav"], "Hinglish")
    assert calls == [("a.wav", 0), ("b.wav", 600)]


def test_sarvam_requires_key(monkeypatch):
    monkeypatch.setattr(transcriber, "SARVAM_API_KEY", None)
    with pytest.raises(RuntimeError):
        transcriber.transcribe_chunk_sarvam("a.wav")


def test_transcribe_all_kept_for_compatibility(monkeypatch):
    monkeypatch.setattr(transcriber, "transcribe_chunk_segments",
                        lambda c, lang, offset: [{"start": offset, "end": offset, "text": c}])
    assert transcriber.transcribe_all(["one", "two"]) == "one two"


@pytest.mark.parametrize("src,expected", [("downloads/abc.webm", "downloads/abc.wav"),
                                          ("downloads/abc.m4a", "downloads/abc.wav"),
                                          ("downloads/abc.opus", "downloads/abc.wav"),
                                          ("downloads/abc", "downloads/abc.wav")])
def test_wav_path_for_any_container(src, expected):
    assert ap.wav_path_for(src) == expected


def test_duration_cap(monkeypatch):
    monkeypatch.setattr(ap, "MAX_VIDEO_SECONDS", 60)
    ap.check_duration(None)
    ap.check_duration(60)
    with pytest.raises(ap.InputTooLong):
        ap.check_duration(61)


def test_is_url():
    assert ap.is_url("https://youtu.be/x") and not ap.is_url("meeting.mp4")


def test_chunk_audio_cuts_ten_minute_pieces(tmp_path):
    from pydub import AudioSegment

    wav = tmp_path / "a.wav"
    AudioSegment.silent(duration=1500, frame_rate=16000).export(wav, format="wav")
    chunks = ap.chunk_audio(str(wav), chunk_minutes=0.01)  # 600 ms pieces
    assert len(chunks) == 3


def test_sarvam_pieces_are_timestamped(monkeypatch, tmp_path):
    from pydub import AudioSegment

    wav = tmp_path / "c.wav"
    AudioSegment.silent(duration=60_000, frame_rate=16000).export(wav, format="wav")
    sent = []
    monkeypatch.setattr(transcriber, "SARVAM_API_KEY", "test-key")
    monkeypatch.setattr(transcriber, "_send_to_sarvam", lambda p: sent.append(p) or f"piece {len(sent)}")
    segs = transcriber.transcribe_chunk_sarvam(str(wav), offset=600)
    assert [(s["start"], s["end"], s["text"]) for s in segs] == [(600.0, 625.0, "piece 1"), (625.0, 650.0, "piece 2"),
                                                               (650.0, 660.0, "piece 3")]
    assert not any(__import__("os").path.exists(p) for p in sent)  # temp pieces cleaned up


def test_send_to_sarvam_posts_with_timeout(monkeypatch, tmp_path):
    f = tmp_path / "p.wav"
    f.write_bytes(b"RIFF")
    seen = {}

    class Resp:
        ok = True

        def json(self):
            return {"transcript": "hello"}

    def fake_post(url, headers, files, data, timeout):
        seen.update(url=url, timeout=timeout, key=headers["api-subscription-key"])
        return Resp()

    monkeypatch.setattr(transcriber, "SARVAM_API_KEY", "test-key")
    monkeypatch.setattr(transcriber.requests, "post", fake_post)
    assert transcriber._send_to_sarvam(str(f)) == "hello"
    assert seen["timeout"] == transcriber.SARVAM_TIMEOUT_S and seen["key"] == "test-key"


def test_send_to_sarvam_raises_on_error(monkeypatch, tmp_path):
    import requests

    f = tmp_path / "p.wav"
    f.write_bytes(b"RIFF")

    class Resp:
        ok = False
        status_code = 401

        def raise_for_status(self):
            raise requests.HTTPError("401")

    monkeypatch.setattr(transcriber.requests, "post", lambda *a, **k: Resp())
    with pytest.raises(requests.HTTPError):
        transcriber._send_to_sarvam(str(f))


def test_download_checks_length_before_downloading(monkeypatch, tmp_path):
    import sys
    import types

    calls = []

    class FakeYDL:
        def __init__(self, opts):
            self.opts = opts

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def extract_info(self, url, download):
            calls.append(download)
            return {"id": "abc123", "ext": "webm", "duration": 99999}

        def prepare_filename(self, info):
            return str(tmp_path / f"{info['id']}.{info['ext']}")

    monkeypatch.setitem(sys.modules, "yt_dlp", types.SimpleNamespace(YoutubeDL=FakeYDL))
    monkeypatch.setattr(ap, "DOWNLOAD_DIR", str(tmp_path))
    with pytest.raises(ap.InputTooLong):
        ap.download_youtube_audio("https://youtu.be/abc123")
    assert calls == [False]  # nothing was downloaded

    monkeypatch.setattr(ap, "MAX_VIDEO_SECONDS", 10**6)
    assert ap.download_youtube_audio("https://youtu.be/abc123") == str(tmp_path / "abc123.wav")


def test_local_file_is_converted_and_chunked(tmp_path):
    from pydub import AudioSegment

    src = tmp_path / "talk.wav"
    AudioSegment.silent(duration=2000, frame_rate=44100).export(src, format="wav")
    chunks = ap.process_input(str(src))
    assert len(chunks) == 1
    out = AudioSegment.from_wav(chunks[0])
    assert out.frame_rate == 16000 and out.channels == 1
