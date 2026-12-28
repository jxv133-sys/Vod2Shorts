"""Transcribing on the PC through Idle Hands, which is a stand-in here."""

from __future__ import annotations

import base64
import io
import json
import threading
import wave
import zipfile
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest

from config import Config
from pipeline import pc_whisper, whisper_server
from pipeline.exceptions import TranscriptionError
from pipeline.pc_whisper import read_segments
from pipeline.transcriber import transcribe

SEGMENTS = [{"start": 0, "end": 0.9, "text": " Hello there.", "words": [[" Hello", 0, 0.4], [" there.", 0.4, 0.9]]},
            {"start": 3, "end": 3.5, "text": " Nëxt", "words": [[" Nëxt", 3, 3.5]]}]


def _printed(segments):
    packed = base64.b64encode(zlib.compress(json.dumps(segments).encode())).decode()
    return f"a warning\n<transcript>{packed}</transcript>\n"


@pytest.fixture
def pc(monkeypatch):
    """Idle Hands' /run. ``.answers`` go out in order for transcriptions, then SEGMENTS."""
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            files = zipfile.ZipFile(io.BytesIO(base64.b64decode(body["archive"])))
            run = {"key": self.headers["Authorization"], "command": body["command"],
                   "files": {n: files.read(n) for n in files.namelist()}}
            server.runs.append(run)
            status, answer = 200, {"exit_code": 0, "output": "", "timed_out": False}
            if "transcribe" in run["command"]:
                answer["output"] = _printed(SEGMENTS)
                if server.answers:
                    status, answer = server.answers.pop(0)
            data = json.dumps(answer).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.runs, server.answers = [], []
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("IDLE_HANDS_ADDRESS", "127.0.0.1")
    monkeypatch.setenv("IDLE_HANDS_KEY", "secret")
    monkeypatch.setattr(pc_whisper, "PORT", server.server_port)
    monkeypatch.setattr(pc_whisper, "RETRY_WAIT", 0)
    yield server
    server.shutdown()
    server.server_close()


def _wav(path, seconds=3):
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(8000)
        out.writeframes(np.zeros(int(seconds * 8000), dtype=np.int16).tobytes())
    return str(path)


def _config(tmp_path, **kw):
    return Config(work_dir=str(tmp_path), cache_dir=str(tmp_path / "cache"), whisper_on_pc=True, **kw)


def test_audio_goes_out_and_words_come_back(tmp_path, pc):
    result = transcribe(_config(tmp_path, whisper_model="large", language="en"), _wav(tmp_path / "a.wav"))
    assert [(s.start, s.end, s.text) for s in result.segments] == [(0, 0.9, " Hello there."), (3, 3.5, " Nëxt")]
    assert [w.word for w in result.segments[0].words] == [" Hello", " there."]
    setup, run = pc.runs
    assert setup["key"] == "Bearer secret" and setup["command"] == "cmd.exe /d /c setup.cmd"
    script = setup["files"]["setup.cmd"].decode()
    assert "get large " in script and pc_whisper.UV_SHA256 in script and pc_whisper.UV in script
    assert "@" not in script.replace("@echo off", "") and "\r\n" in script
    assert run["files"]["audio.wav"][:4] == b"RIFF"
    assert b"def main" in run["files"]["pc_transcribe.py"]
    assert " en cuda" in run["files"]["transcribe.cmd"].decode()


def test_long_audio_goes_in_pieces_with_the_right_times(tmp_path, pc, monkeypatch):
    monkeypatch.setattr(whisper_server, "PIECE_SECONDS", 20)
    monkeypatch.setattr(whisper_server, "SEARCH_SECONDS", 1)
    seen = []
    result = transcribe(_config(tmp_path), _wav(tmp_path / "a.wav", 30), progress_callback=seen.append)
    starts = [s.start for s in result.segments]
    assert len(pc.runs) == 3 and starts[:2] == [0, 3] and 19 <= starts[2] <= 20
    assert seen[-1] == 60


def test_a_killed_run_is_tried_again(tmp_path, pc):
    pc.answers = [(200, {"exit_code": 124, "output": "", "timed_out": False}), (503, {"error": "busy"})]
    assert transcribe(_config(tmp_path), _wav(tmp_path / "a.wav")).segments


@pytest.mark.parametrize("answer, shown", [
    ((401, {"error": "no"}), "IDLE_HANDS_KEY"),
    ((413, {"error": "too big"}), "too big"),
    ((200, {"exit_code": 1, "output": "failed to load model"}), "failed to load model"),
    ((200, {"exit_code": 1, "output": "NO GPU"}), "graphics card"),
    ((200, {"exit_code": 0, "output": "hm"}), "no transcript"),
    ((200, {"exit_code": 124, "output": "", "timed_out": True}), "longer than"),
])
def test_failures_say_why_and_never_use_the_cpu(tmp_path, pc, monkeypatch, answer, shown):
    monkeypatch.setattr("pipeline.transcriber._transcribe_faster_whisper", None)
    pc.answers = [answer] * 3
    with pytest.raises(TranscriptionError, match=shown):
        transcribe(_config(tmp_path), _wav(tmp_path / "a.wav"))


def test_silence_is_an_empty_transcript():
    assert read_segments(_printed([]), 0) == []


def test_cut_off_output_is_an_error():
    with pytest.raises(TranscriptionError, match="no transcript"):
        read_segments(_printed(SEGMENTS)[:60] + "...</transcript>", 0)


def test_a_stopped_transcription_carries_on_where_it_was(tmp_path, pc, monkeypatch, saved_answers):
    monkeypatch.setattr(whisper_server, "PIECE_SECONDS", 20)
    monkeypatch.setattr(whisper_server, "SEARCH_SECONDS", 1)
    wav = _wav(tmp_path / "a.wav", 30)
    good = pc_whisper._run
    calls = []

    def broken(files, script, *a):
        calls.append(script)
        if script == "transcribe.cmd" and calls.count(script) == 2:
            raise TranscriptionError("the PC went away")
        return good(files, script, *a)
    monkeypatch.setattr(pc_whisper, "_run", broken)
    with pytest.raises(TranscriptionError):
        transcribe(_config(tmp_path), wav)
    result = transcribe(_config(tmp_path), wav)
    # Two pieces: the first was sent only once
    assert calls.count("transcribe.cmd") == 3
    assert [s.start for s in result.segments][:2] == [0, 3] and len(result.segments) == 4
