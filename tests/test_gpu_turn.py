"""Taking turns for the PC's GPU: the server's side and the helper on the PC."""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import requests
from werkzeug.serving import make_server

import web_server
from pipeline import gpu_turn
from pipeline.exceptions import TranscriptionError
from pipeline.gpu_turn import NO_HELPER, NO_TURN, PCTurn, TurnCancelled
from tests.test_web_server_persistence import client, server  # noqa: F401

HELPER = Path(__file__).parent.parent / "idle_hands_helper.py"


def _until(check, seconds=8.0):
    end = time.monotonic() + seconds
    while not check():
        assert time.monotonic() < end, "timed out"
        time.sleep(0.02)


@pytest.fixture
def ollama():
    """A server whose first answers are slow. ``.slow`` counts them down."""
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            http.asked += 1
            if http.slow > 0:
                http.slow -= 1
                http.release.wait(20)
            body = json.dumps({"response": f"answer {http.asked}"}).encode()
            try:
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except OSError:
                pass

    http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    http.daemon_threads = True
    http.asked, http.slow, http.release = 0, 0, threading.Event()
    http.url = f"http://127.0.0.1:{http.server_port}/api/generate"
    threading.Thread(target=http.serve_forever, daemon=True).start()
    yield http
    http.release.set()
    http.shutdown()
    http.server_close()


class _Post(threading.Thread):
    def __init__(self, turn, url):
        super().__init__(daemon=True)
        self.turn, self.url, self.result = turn, url, None
        self.start()

    def run(self):
        try:
            self.result = self.turn.post(self.url, json={}, timeout=30).json()["response"]
        except Exception as exc:  # noqa: BLE001
            self.result = exc


def _hold(turn, cancelled=lambda: False, model="big"):
    log = []
    hold = turn.hold(model, cancelled, log.append)
    return hold, log


# -- the server's side -------------------------------------------------------------

def test_calls_go_straight_through_without_a_hold(ollama):
    assert PCTurn().post(ollama.url, json={}).json()["response"] == "answer 1"


def test_a_call_waits_for_go(ollama):
    turn = PCTurn()
    hold, log = _hold(turn)
    assert hold.waiting() == NO_HELPER
    call = _Post(turn, ollama.url)
    assert turn.report(False) == {"wanted": True, "stopped": True, "model": "big"}
    assert hold.waiting() == NO_TURN
    time.sleep(0.3)
    assert ollama.asked == 0
    turn.report(True)
    call.join(5)
    assert call.result == "answer 1" and hold.waiting() == ""
    assert log[-1] == "[PC] Got the PC, carrying on"


def test_a_pause_drops_the_call_and_resume_sends_it_again(ollama):
    turn = PCTurn()
    _hold(turn)
    ollama.slow = 1
    turn.report(True)
    call = _Post(turn, ollama.url)
    _until(lambda: ollama.asked == 1)
    began = time.monotonic()
    assert turn.report(False)["stopped"] is True
    assert time.monotonic() - began < 2      # not when the model felt like answering
    time.sleep(0.3)
    assert ollama.asked == 1 and call.is_alive()
    turn.report(True)
    call.join(5)
    assert call.result == "answer 2"


def test_a_silent_helper_counts_as_a_pause(ollama, monkeypatch):
    monkeypatch.setattr(gpu_turn, "LOST_AFTER", 0.6)
    turn = PCTurn()
    hold, _ = _hold(turn)
    ollama.slow = 1
    turn.report(True)
    call = _Post(turn, ollama.url)
    _until(lambda: ollama.asked == 1)
    _until(lambda: not turn._calls)
    assert hold.waiting() == NO_HELPER and call.is_alive()
    turn.report(True)
    call.join(5)
    assert call.result == "answer 2"


def test_cancelling_ends_the_wait(ollama):
    turn, stop = PCTurn(), threading.Event()
    _hold(turn, stop.is_set)
    call = _Post(turn, ollama.url)
    stop.set()
    call.join(5)
    assert isinstance(call.result, TurnCancelled) and ollama.asked == 0
    assert turn.report(True)["wanted"] is False


def test_a_real_failure_is_not_repeated():
    turn = PCTurn()
    _hold(turn)
    turn.report(True)
    with pytest.raises(requests.ConnectionError):
        turn.post("http://127.0.0.1:9/none", json={}, timeout=2)


def test_released_holds_want_nothing():
    turn = PCTurn()
    hold, _ = _hold(turn)
    hold.release()
    hold.release()
    assert turn.report(False)["wanted"] is False


# -- jobs --------------------------------------------------------------------------

def test_pc_turn_route(client):
    assert client.post("/api/pc-turn", json={"go": False}).get_json()["wanted"] is False
    assert client.post("/api/pc-turn", json={"go": "yes"}).status_code == 400
    assert b"IdleHands.exe" in client.get("/idle_hands_helper.py").data


def _job(options):
    web_server._store.update_settings({"llm_enabled": "true", "llm_model": "big:27b", **options})
    return web_server._create_url_job("https://youtu.be/a", "gui-url", {})


def test_job_holds_the_pc_only_with_the_setting_on(server, monkeypatch):
    monkeypatch.setattr(gpu_turn, "pc", PCTurn())
    monkeypatch.setattr("pipeline.scorer._check_llm_model_available", lambda cfg: True)
    off = _job({})
    web_server._claim_pc(off)
    assert off.pc_hold is None

    on = _job({"idle_hands": "true"})
    on.add_progress(3, 7, "Scoring Segments", 65)
    web_server._claim_pc(on)
    assert gpu_turn.pc.report(False)["model"] == "big:27b"
    assert on.current_progress()["stage_name"] == NO_TURN
    on.release_pc()
    assert on.current_progress()["stage_name"] == "Scoring Segments"


def test_whisper_may_be_off_until_the_turn(server, monkeypatch):
    monkeypatch.setenv("WHISPER_URL", "http://127.0.0.1:9")
    monkeypatch.setattr("pipeline.scorer._check_llm_model_available", lambda cfg: True)
    assert _job({"idle_hands": "true"}).config.whisper_url


def test_cancel_while_waiting_cancels_the_job(server, monkeypatch):
    """The transcriber turns it into an error, but the job wasn't a failure."""
    # The pipeline raises this logger's level; put it back for the other tests
    monkeypatch.setattr(logging.getLogger("pipeline"), "level", logging.getLogger("pipeline").level)
    job = _job_waiting(server, monkeypatch)
    worker = threading.Thread(target=web_server._execute_pipeline, args=(job,), daemon=True)
    worker.start()
    _until(lambda: job.current_progress() and job.current_progress()["stage_name"] == NO_HELPER)
    job.cancel_event.set()
    worker.join(5)
    assert job.status == web_server.JobStatus.CANCELLED and job.pc_hold is None
    assert gpu_turn.pc.holds == []


def _job_waiting(server, monkeypatch):
    turn = PCTurn()
    monkeypatch.setattr(gpu_turn, "pc", turn)
    monkeypatch.setattr("pipeline.scorer._check_llm_model_available", lambda cfg: True)
    monkeypatch.setenv("WHISPER_URL", "http://127.0.0.1:9")
    job = _job({"idle_hands": "true"})
    job.video_path = "x.mp4"
    monkeypatch.setattr(web_server, "extract_audio", lambda *a: "x.wav")

    def transcribe(*args, **kwargs):
        try:
            turn.post("http://127.0.0.1:9", json={})
        except TurnCancelled as exc:
            raise TranscriptionError(str(exc)) from exc
    monkeypatch.setattr(web_server, "transcribe", transcribe)
    return job


# -- the helper, run for real against a stand-in for IdleHands.exe -------------------

IDLE_HANDS = '''
import os, sys, threading, time
here = os.path.dirname(os.path.abspath(__file__))
def note(text):
    with open(os.path.join(here, "heard.txt"), "a") as fh: fh.write(text + "\\n")
note("args " + " ".join(sys.argv[1:]))
def listen():
    for line in sys.stdin: note(line.strip())
    note("closed"); os._exit(0)
threading.Thread(target=listen, daemon=True).start()
done = 0
while True:
    try: words = open(os.path.join(here, "say.txt")).read().split()
    except OSError: words = []
    for word in words[done:]: print(word, flush=True)
    done = len(words); time.sleep(0.05)
'''


def test_helper_end_to_end(server, ollama, tmp_path, monkeypatch):
    turn = PCTurn()
    monkeypatch.setattr(gpu_turn, "pc", turn)
    http = make_server("127.0.0.1", 0, web_server.app, threaded=True)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    fake = tmp_path / "fake_idle_hands.py"
    fake.write_text(IDLE_HANDS)
    heard = tmp_path / "heard.txt"

    def lines():
        return heard.read_text().split("\n")[:-1] if heard.exists() else []

    def idle_hands_says(word):
        with open(tmp_path / "say.txt", "a") as fh:
            fh.write(word + "\n")

    helper = subprocess.Popen([sys.executable, str(HELPER), f"http://127.0.0.1:{http.server_port}",
                               "--idle-hands", str(fake)], env={**os.environ, "NO_PROXY": "*"})
    try:
        time.sleep(1.5)
        assert lines() == []                       # nobody wants the GPU
        hold, _ = _hold(turn, model="big:27b")
        ollama.slow = 1
        call = _Post(turn, ollama.url)
        _until(lambda: lines() == ["args turn --name Vod2Shorts --uses gpu --ollama big:27b"])
        assert ollama.asked == 0

        idle_hands_says("go")
        _until(lambda: ollama.asked == 1)
        idle_hands_says("pause")
        _until(lambda: lines()[-1] == "paused", 5)
        assert not turn._calls and call.is_alive()
        time.sleep(1.5)
        assert ollama.asked == 1                   # quiet for the whole pause

        idle_hands_says("resume")
        call.join(8)
        assert call.result == "answer 2"
        hold.release()
        _until(lambda: lines()[-1] == "closed")    # the place goes to the next job

        # A second job gets a new turn
        (tmp_path / "say.txt").unlink()
        _hold(turn, model="")
        _until(lambda: lines()[-1] == "args turn --name Vod2Shorts --uses gpu")
    finally:
        helper.kill()
        helper.wait()
        http.shutdown()


def test_pause_tells_the_server_before_stopping_whisper(monkeypatch):
    """Otherwise the server sees its call fail and uses up a retry."""
    import idle_hands_helper as helper
    done = []

    class Server:
        def report(self, go):
            done.append(f"report {go}")
            return {"wanted": True, "stopped": True, "model": "", }

        def stop(self):
            done.append("stopped")

    class Turn:
        model = ""

        def __init__(self, command, model):
            self.words = iter(["go", "pause", KeyboardInterrupt])
            self.words = type("Words", (), {"get": self._get, "left": self.words})()

        def _get(self, timeout):
            word = next(self.words.left)
            if word is KeyboardInterrupt:
                raise word
            return word

        def paused(self):
            done.append("paused")

        def close(self):
            pass

    whisper = helper.Whisper("speaches", "http://127.0.0.1:9")
    monkeypatch.setattr(whisper, "_docker", lambda action: done.append(f"docker {action}"))
    monkeypatch.setattr(whisper, "ready", lambda: True)
    monkeypatch.setattr(helper, "Turn", Turn)
    monkeypatch.setattr(helper, "EVERY", 0)
    with pytest.raises(KeyboardInterrupt):
        helper.run(Server(), whisper, ["x"])
    assert done == ["report False", "docker start", "report True",
                    "report False", "docker kill", "stopped", "paused", "report False"]
