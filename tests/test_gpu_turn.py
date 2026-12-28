"""Taking turns for the PC's GPU: with a stand-in for Idle Hands."""

from __future__ import annotations

import json
import logging
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
import requests

import web_server
from pipeline import gpu_turn
from pipeline.exceptions import PipelineError, TranscriptionError
from pipeline.gpu_turn import NO_ANSWER, NO_TURN, PCTurn, TurnCancelled
from tests.test_web_server_persistence import server  # noqa: F401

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
            if http.break_off > 0:
                http.break_off -= 1
                self.send_response(200)
                self.send_header("Content-Length", "500")
                self.end_headers()
                self.wfile.write(b'{"resp')
                return
            body = json.dumps({"response": f"answer {http.asked}"}).encode()
            try:
                self.send_response(http.busy.pop() if http.busy else 200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except OSError:
                pass

    http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    http.daemon_threads = True
    http.busy = []
    http.asked, http.slow, http.break_off, http.release = 0, 0, 0, threading.Event()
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


_held = []


@pytest.fixture(autouse=True)
def hang_up_after():
    """A turn left open would reconnect to the next test's Idle Hands."""
    yield
    for hold in _held:
        hold.release()
    _until(lambda: all(hold._turn._thread is None for hold in _held))
    _held.clear()


def _hold(turn, cancelled=lambda: False, model="big"):
    log = []
    hold = turn.hold(model, cancelled, log.append)
    _held.append(hold)
    return hold, log


class IdleHands:
    """Port 6900 of a stand-in for Idle Hands; the test says what it says."""

    def __init__(self):
        self._server = socket.create_server(("127.0.0.1", 0))
        self.port = self._server.getsockname()[1]
        self.asked, self.heard, self._conn = [], [], None
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self):
        while True:
            try:
                conn, _ = self._server.accept()
            except OSError:
                return
            with conn, conn.makefile("r") as lines:
                self._conn = conn
                try:
                    self.asked.append(json.loads(lines.readline()))
                    for line in lines:
                        self.heard.append(line.strip())
                except (OSError, ValueError):
                    pass
                self.heard.append("closed")

    def say(self, text):
        self._conn.sendall((text + "\n").encode())

    def hang_up(self):
        self._conn.shutdown(socket.SHUT_RDWR)

    def close(self):
        self._server.close()


@pytest.fixture
def idle_hands(monkeypatch):
    fake = IdleHands()
    monkeypatch.setenv("IDLE_HANDS_ADDRESS", f"127.0.0.1:{fake.port}")
    monkeypatch.setenv("IDLE_HANDS_KEY", "secret")
    monkeypatch.delenv("IDLE_HANDS_CONTAINER", raising=False)
    monkeypatch.setattr(gpu_turn, "RECONNECT", 0.2)
    yield fake
    fake.close()


# -- taking turns -------------------------------------------------------------------

def test_calls_go_straight_through_without_a_hold(ollama):
    assert PCTurn().post(ollama.url, json={}).json()["response"] == "answer 1"


def test_a_whole_turn(ollama, idle_hands):
    turn = PCTurn()
    hold, log = _hold(turn)
    ollama.slow = 1
    call = _Post(turn, ollama.url)
    _until(lambda: idle_hands.asked)
    assert idle_hands.asked == [{"key": "secret", "name": "Vod2Shorts", "uses": "gpu", "ollama": "big"}]
    _until(lambda: hold.waiting() == NO_TURN)
    time.sleep(0.3)
    assert ollama.asked == 0

    idle_hands.say("go")
    _until(lambda: ollama.asked == 1)
    assert hold.waiting() == ""
    began = time.monotonic()
    idle_hands.say("pause")
    _until(lambda: idle_hands.heard == ["paused"])
    assert time.monotonic() - began < 2      # not when the model felt like answering
    time.sleep(0.4)
    assert ollama.asked == 1 and call.is_alive() and hold.waiting() == NO_TURN

    idle_hands.say("resume")
    call.join(5)
    assert call.result == "answer 2" and log[-1] == "[PC] Got the PC, carrying on"
    hold.release()
    _until(lambda: idle_hands.heard[-1] == "closed")
    _until(lambda: turn._thread is None)

    _hold(turn, model="")                    # a later job gets a new turn
    _until(lambda: len(idle_hands.asked) == 2)
    assert "ollama" not in idle_hands.asked[1]


def test_answers_pings(idle_hands):
    _hold(PCTurn())
    _until(lambda: idle_hands.asked)
    idle_hands.say("ping")
    _until(lambda: idle_hands.heard == ["pong"])


@pytest.mark.parametrize("how", ["quiet", "hangs up"])
def test_losing_the_connection_stops_the_work_and_reconnects(ollama, idle_hands, monkeypatch, how):
    if how == "quiet":
        monkeypatch.setattr(gpu_turn, "LOST_AFTER", 0.8)
    turn = PCTurn()
    _hold(turn)
    ollama.slow = 1
    call = _Post(turn, ollama.url)
    _until(lambda: idle_hands.asked)
    idle_hands.say("go")
    _until(lambda: ollama.asked == 1)
    if how == "hangs up":
        idle_hands.hang_up()
    _until(lambda: len(idle_hands.asked) == 2)
    assert not turn._calls and call.is_alive() and ollama.asked == 1
    idle_hands.say("go")
    call.join(5)
    assert call.result == "answer 2"


def test_a_refusal_is_shown(idle_hands):
    hold, _ = _hold(PCTurn())
    _until(lambda: idle_hands.asked)
    idle_hands.say("error wrong key")
    _until(lambda: "wrong key" in hold.waiting())


def test_waits_for_the_whisper_container(idle_hands, monkeypatch):
    monkeypatch.setenv("IDLE_HANDS_CONTAINER", "speaches")
    ready = threading.Event()
    monkeypatch.setattr(gpu_turn, "_whisper_answers", ready.is_set)
    hold, _ = _hold(PCTurn())
    _until(lambda: idle_hands.asked)
    assert idle_hands.asked[0]["container"] == "speaches"
    idle_hands.say("go")
    time.sleep(0.6)
    assert hold.waiting() == NO_TURN
    ready.set()
    _until(lambda: hold.waiting() == "")


def test_no_idle_hands_there(monkeypatch):
    monkeypatch.setenv("IDLE_HANDS_ADDRESS", "127.0.0.1:9")
    turn = PCTurn()
    hold, _ = _hold(turn)
    time.sleep(0.3)
    assert hold.waiting() == NO_ANSWER
    hold.release()
    _until(lambda: turn._thread is None)


def test_cancelling_ends_the_wait(ollama, idle_hands):
    turn, stop = PCTurn(), threading.Event()
    _hold(turn, stop.is_set)
    call = _Post(turn, ollama.url)
    _until(lambda: idle_hands.asked)
    stop.set()
    call.join(5)
    assert isinstance(call.result, TurnCancelled) and ollama.asked == 0
    _until(lambda: idle_hands.heard == ["closed"])


def test_a_real_failure_is_not_repeated(idle_hands):
    turn = PCTurn()
    _hold(turn)
    _until(lambda: idle_hands.asked)
    idle_hands.say("go")
    with pytest.raises(requests.ConnectionError):
        turn.post("http://127.0.0.1:9/none", json={}, timeout=2)


@pytest.mark.parametrize("value, expected", [
    ("", ""), ("192.168.1.50", "192.168.1.50:6900"), ("pc:7000", "pc:7000")])
def test_address(monkeypatch, value, expected):
    monkeypatch.setenv("IDLE_HANDS_ADDRESS", value)
    assert gpu_turn.address() == expected


# -- jobs --------------------------------------------------------------------------

def _job(options):
    web_server._store.update_settings({"llm_enabled": "true", "llm_model": "big:27b", **options})
    return web_server._create_url_job("https://youtu.be/a", "gui-url", {})


def test_job_holds_the_pc_only_with_the_setting_on(server, idle_hands, monkeypatch):
    monkeypatch.setattr(gpu_turn, "pc", PCTurn())
    monkeypatch.setattr("pipeline.scorer._check_llm_model_available", lambda cfg: True)
    off = _job({})
    web_server._claim_pc(off)
    assert off.pc_hold is None

    on = _job({"idle_hands": "true"})
    on.add_progress(3, 7, "Scoring Segments", 65)
    web_server._claim_pc(on)
    _until(lambda: idle_hands.asked)
    assert "ollama" not in idle_hands.asked[0]      # transcribing
    web_server._claim_llm(on)
    _until(lambda: len(idle_hands.asked) == 2)
    _until(lambda: idle_hands.asked)
    assert idle_hands.asked[1]["ollama"] == "big:27b"
    _until(lambda: on.pc_hold.waiting() == NO_TURN)
    assert on.current_progress()["stage_name"] == NO_TURN
    on.release_pc()
    assert on.current_progress()["stage_name"] == "Scoring Segments"


def test_a_job_is_refused_without_the_address_and_key(server, monkeypatch):
    monkeypatch.setattr("pipeline.scorer._check_llm_model_available", lambda cfg: True)
    monkeypatch.delenv("IDLE_HANDS_KEY", raising=False)
    monkeypatch.setenv("IDLE_HANDS_ADDRESS", "pc")
    with pytest.raises(PipelineError, match="IDLE_HANDS_KEY"):
        _job({"idle_hands": "true"})


def test_transcribing_on_the_pc_takes_turns_too(server, idle_hands, monkeypatch):
    monkeypatch.setattr("pipeline.scorer._check_llm_model_available", lambda cfg: True)
    cfg = _job({"whisper_on_pc": "true"}).config
    assert cfg.whisper_on_pc and cfg.idle_hands


def test_whisper_may_be_off_until_the_turn(server, idle_hands, monkeypatch):
    monkeypatch.setenv("WHISPER_URL", "http://127.0.0.1:9")
    monkeypatch.setattr("pipeline.scorer._check_llm_model_available", lambda cfg: True)
    assert _job({"idle_hands": "true"}).config.whisper_url


def test_cancel_while_waiting_cancels_the_job(server, idle_hands, monkeypatch):
    """The transcriber turns it into an error, but the job wasn't a failure."""
    # The pipeline raises this logger's level; put it back for the other tests
    monkeypatch.setattr(logging.getLogger("pipeline"), "level", logging.getLogger("pipeline").level)
    job = _job_waiting(server, monkeypatch)
    worker = threading.Thread(target=web_server._execute_pipeline, args=(job,), daemon=True)
    worker.start()
    _until(lambda: job.current_progress() and job.current_progress()["stage_name"] == NO_TURN)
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


# -- Idle Hands' own Ollama address ----------------------------------------------------

@pytest.mark.parametrize("pc, url, expected", [
    ("192.168.1.50", "http://192.168.1.50:6901/api/generate", True),
    ("192.168.1.50:6900", "http://192.168.1.50:6901/some/key/api/generate", True),
    ("192.168.1.50", "http://192.168.1.50:11434/api/generate", False),   # Ollama itself
    ("192.168.1.50", "http://192.168.1.60:6901/api/generate", False),    # another machine
    ("192.168.1.50", "http://192.168.1.50:8767/run", False),             # not Ollama
    ("", "http://192.168.1.50:6901/api/generate", False),
])
def test_recognises_the_ollama_address(monkeypatch, pc, url, expected):
    monkeypatch.setenv("IDLE_HANDS_ADDRESS", pc)
    assert gpu_turn.queued(url) is expected


@pytest.fixture
def ollama_hold():
    state = {"cancelled": False, "log": []}
    hold = gpu_turn.hold_ollama(lambda: state["cancelled"], state["log"].append)
    hold.state = state
    yield hold
    hold.release()


def test_a_queued_call_waits_past_its_timeout_and_says_so(ollama, idle_hands, ollama_hold, monkeypatch):
    monkeypatch.setattr(gpu_turn, "SLOW_ANSWER", 0.3)
    ollama.slow = 1
    results = []
    caller = threading.Thread(target=lambda: results.append(gpu_turn.post(ollama.url, json={}, timeout=0.1)))
    caller.start()
    _until(lambda: ollama_hold.waiting() == gpu_turn.NO_LLM_ANSWER)
    ollama.release.set()
    caller.join(5)
    assert results[0].json() == {"response": "answer 1"} and ollama_hold.waiting() == ""
    assert idle_hands.asked == []      # no turn of its own


def test_a_queued_call_asks_again_when_cut_off_or_busy(ollama, idle_hands, ollama_hold):
    ollama.break_off, ollama.busy = 2, [503]
    assert gpu_turn.post(ollama.url, json={}, timeout=1).json() == {"response": "answer 4"}
    assert ollama_hold.state["log"][-1] == "[PC] Got an answer, carrying on"


def test_a_queued_call_passes_on_real_errors(ollama, idle_hands, ollama_hold):
    ollama.busy = [404]
    assert gpu_turn.post(ollama.url, json={}).status_code == 404 and ollama.asked == 1


@pytest.mark.parametrize("there", [True, False])
def test_cancelling_ends_a_queued_call(ollama, idle_hands, ollama_hold, there):
    ollama.slow = 1
    url = ollama.url if there else "http://127.0.0.1:9/api/generate"
    errors = []

    def ask():
        try:
            gpu_turn.post(url, json={})
        except TurnCancelled as exc:
            errors.append(exc)
    caller = threading.Thread(target=ask)
    caller.start()
    time.sleep(0.4)
    ollama_hold.state["cancelled"] = True
    caller.join(3)
    assert errors


def test_a_job_never_holds_the_pc_while_its_llm_calls_queue(server, idle_hands, monkeypatch):
    """Its calls would wait for the job's own turn, forever."""
    monkeypatch.setattr("pipeline.scorer._check_llm_model_available", lambda cfg: True)
    events = []

    class Turn:
        def hold(self, *args):
            events.append("take turn")
            return self

        def release(self):
            events.append("give turn back")

        def waiting(self):
            return ""
    monkeypatch.setattr(gpu_turn, "pc", Turn())
    monkeypatch.setattr(web_server, "extract_audio", lambda *a: "a.wav")
    monkeypatch.setattr(web_server, "transcribe", lambda *a, **k: (
        events.append("transcribe"), web_server.Transcript(segments=[]))[1])
    monkeypatch.setattr(web_server, "score_segments", lambda *a, **k: events.append("LLM") or [])
    job = _job({"whisper_on_pc": "true", "idle_hands": "true", "llm_enabled": "true"})
    job.source_url, job.video_path = "", "v.mp4"
    job.config.llm_endpoint = "http://127.0.0.1:6901/api/generate"
    events.clear()
    monkeypatch.setattr(logging.getLogger("pipeline"), "level", logging.getLogger("pipeline").level)
    web_server._execute_pipeline(job)
    assert events == ["take turn", "transcribe", "give turn back", "LLM"]
    job.release_pc()
    assert gpu_turn._ollama_holds == []
