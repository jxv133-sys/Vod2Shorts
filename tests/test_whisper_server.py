"""Transcribing on another machine, against a real HTTP server."""

import email
import email.policy
import io
import json
import threading
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest

from config import Config
from pipeline import whisper_server
from pipeline.exceptions import TranscriptionError
from pipeline.transcriber import transcribe

RATE = 16000


class FakeWhisper:
    """Answers like Speaches: one segment with two words, 1 s into each piece."""

    def __init__(self):
        self.models = {"Systran/faster-whisper-base"}
        self.downloadable = set()
        self.requests = []      # form fields of each transcription, plus "seconds"
        self.downloads = []
        self.drop = 0           # close this many connections without an answer
        self.answer = None      # (status, body) instead of a transcript
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def reply(self, status, body):
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                self.reply(200, {"data": [{"id": m} for m in fake.models]})

            def do_POST(self):
                raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                if self.path.startswith("/v1/models/"):
                    name = self.path[len("/v1/models/"):]
                    fake.downloads.append(name)
                    if name in fake.downloadable:
                        fake.models.add(name)
                        return self.reply(200, {})
                    return self.reply(404, {"detail": f"Model '{name}' not found"})
                if fake.drop:
                    fake.drop -= 1
                    self.connection.close()
                    return None
                fields = _form(self.headers["Content-Type"], raw)
                with wave.open(io.BytesIO(fields.pop("file")[0])) as wav:
                    seconds = wav.getnframes() / wav.getframerate()
                fake.requests.append({**fields, "seconds": seconds})
                if fake.answer:
                    return self.reply(*fake.answer)
                if fields["model"][0].decode() not in fake.models:
                    return self.reply(404, {"detail": "Model is not installed locally"})
                return self.reply(200, {
                    "text": " Hello there.",
                    "segments": [{"start": 1.0, "end": 2.0, "text": " Hello there."}],
                    "words": [{"word": " Hello", "start": 1.0, "end": 1.4},
                              {"word": " there.", "start": 1.5, "end": 2.0}]})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


def _form(content_type, raw):
    message = email.message_from_bytes(b"Content-Type: " + content_type.encode() + b"\r\n\r\n" + raw,
                                       policy=email.policy.HTTP)
    fields = {}
    for part in message.iter_parts():
        name = part.get_param("name", header="content-disposition")
        fields.setdefault(name, []).append(part.get_payload(decode=True))
    return fields


@pytest.fixture
def fake(monkeypatch):
    monkeypatch.setattr(whisper_server, "RETRY_WAIT", 0)
    monkeypatch.delenv("WHISPER_SERVER_MODEL", raising=False)
    server = FakeWhisper()
    yield server
    server.server.shutdown()
    server.server.server_close()


def _wav(path, seconds, quiet=()):
    """Noise, except in the *quiet* (start, end) ranges."""
    samples = np.random.default_rng(0).integers(-8000, 8000, int(seconds * RATE)).astype(np.int16)
    for start, end in quiet:
        samples[int(start * RATE):int(end * RATE)] = 0
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(RATE)
        out.writeframes(samples.tobytes())
    return str(path)


def _config(tmp_path, url, **kw):
    return Config(work_dir=str(tmp_path), cache_dir=str(tmp_path / "cache"), whisper_url=url, **kw)


def test_the_transcript_comes_from_the_server_with_word_times(tmp_path, fake):
    result = transcribe(_config(tmp_path, fake.url, language="en"), _wav(tmp_path / "a.wav", 5))
    assert [(s.start, s.end, s.text) for s in result.segments] == [(1.0, 2.0, " Hello there.")]
    assert [(w.word, w.start, w.end) for w in result.segments[0].words] == [
        (" Hello", 1.0, 1.4), (" there.", 1.5, 2.0)]
    sent = fake.requests[0]
    assert sent["model"] == [b"Systran/faster-whisper-base"]
    assert sent["language"] == [b"en"]
    assert sent["response_format"] == [b"verbose_json"]
    assert sent["timestamp_granularities[]"] == [b"segment", b"word"]


def test_language_auto_is_left_to_the_server(tmp_path, fake):
    transcribe(_config(tmp_path, fake.url), _wav(tmp_path / "a.wav", 3))
    assert "language" not in fake.requests[0]


def test_long_audio_is_cut_at_a_quiet_moment_and_times_stay_right(tmp_path, fake, monkeypatch):
    monkeypatch.setattr(whisper_server, "PIECE_SECONDS", 20)
    monkeypatch.setattr(whisper_server, "SEARCH_SECONDS", 8)
    seen = []
    wav = _wav(tmp_path / "a.wav", 45, quiet=[(15, 16), (30, 31)])
    result = transcribe(_config(tmp_path, fake.url), wav, progress_callback=seen.append)
    lengths = [r["seconds"] for r in fake.requests]
    assert len(lengths) == 3 and sum(lengths) == pytest.approx(45)
    assert 15 <= lengths[0] <= 16
    assert 30 <= lengths[0] + lengths[1] <= 31
    assert [s.start for s in result.segments] == pytest.approx(
        [1, 1 + lengths[0], 1 + lengths[0] + lengths[1]])
    assert result.segments[2].words[0].start == pytest.approx(result.segments[2].start)
    assert seen == sorted(seen) and seen[-1] == 60 and len(seen) == 3


def test_a_missing_model_is_downloaded_on_the_server(tmp_path, fake):
    fake.downloadable.add("Systran/faster-whisper-large-v3")
    result = transcribe(_config(tmp_path, fake.url, whisper_model="large"), _wav(tmp_path / "a.wav", 3))
    assert fake.downloads == ["Systran/faster-whisper-large-v3"]
    assert len(result.segments) == 1


def test_a_model_the_server_cannot_get_is_a_clear_error(tmp_path, fake, monkeypatch):
    monkeypatch.setenv("WHISPER_SERVER_MODEL", "nope/nothing")
    with pytest.raises(TranscriptionError, match="nope/nothing"):
        transcribe(_config(tmp_path, fake.url), _wav(tmp_path / "a.wav", 3))
    assert fake.requests[0]["model"] == [b"nope/nothing"]


def test_a_dropped_connection_is_tried_again(tmp_path, fake):
    fake.drop = 2
    assert len(transcribe(_config(tmp_path, fake.url), _wav(tmp_path / "a.wav", 3)).segments) == 1


def test_an_unreachable_server_fails_and_never_uses_the_cpu(tmp_path, monkeypatch):
    monkeypatch.setattr(whisper_server, "RETRY_WAIT", 0)

    def local(*args, **kwargs):
        raise AssertionError("fell back to the CPU")
    monkeypatch.setattr("pipeline.transcriber._transcribe_faster_whisper", local)
    monkeypatch.setattr("pipeline.transcriber._transcribe_openai_whisper", local)
    with pytest.raises(TranscriptionError, match="127.0.0.1:9.*WHISPER_URL"):
        transcribe(_config(tmp_path, "http://127.0.0.1:9"), _wav(tmp_path / "a.wav", 3))


def test_a_server_error_shows_what_it_said(tmp_path, fake):
    fake.answer = (500, {"detail": "CUDA out of memory"})
    with pytest.raises(TranscriptionError, match="CUDA out of memory"):
        transcribe(_config(tmp_path, fake.url), _wav(tmp_path / "a.wav", 3))


def test_an_answer_without_word_times_is_refused(tmp_path, fake):
    fake.answer = (200, {"text": "Hi", "segments": [{"start": 0, "end": 1, "text": "Hi"}]})
    with pytest.raises(TranscriptionError, match="word"):
        transcribe(_config(tmp_path, fake.url), _wav(tmp_path / "a.wav", 3))


def test_silence_gives_an_empty_transcript(tmp_path, fake):
    fake.answer = (200, {"text": "", "segments": [], "words": []})
    assert transcribe(_config(tmp_path, fake.url), _wav(tmp_path / "a.wav", 3)).segments == []


def test_the_cache_is_used_but_not_shared_between_models(tmp_path, fake):
    wav = _wav(tmp_path / "a.wav", 3)
    fake.models.add("Systran/faster-whisper-small")
    transcribe(_config(tmp_path, fake.url), wav)
    transcribe(_config(tmp_path, fake.url), wav)
    assert len(fake.requests) == 1
    transcribe(_config(tmp_path, fake.url, whisper_model="small"), wav)
    assert len(fake.requests) == 2


@pytest.mark.parametrize("value, expected", [
    ("", ""), (" http://gpu:8000/ ", "http://gpu:8000"), ("http://gpu:8000/v1", "http://gpu:8000"),
    ("gpu:8000", "http://gpu:8000"),
])
def test_whisper_url_from_the_environment(monkeypatch, value, expected):
    monkeypatch.setenv("WHISPER_URL", value)
    assert Config(work_dir="x").whisper_url == expected


def test_reachable(fake):
    assert whisper_server.reachable(fake.url)
    assert not whisper_server.reachable("http://127.0.0.1:9")
