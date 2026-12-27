"""Sharing the PC's GPU: LLM and Whisper calls wait for a turn and give way.

Idle Hands runs on the PC and decides when its GPU is free. While a job holds
the GPU, a thread here keeps a connection to it open (one line of text at a
time, see ``PCTurn._take_turn``) and ``post``:

- waits until Idle Hands says to go,
- drops the call when the turn is paused, and sends it again afterwards.

With Idle Hands' own Ollama address in OLLAMA_HOST, it gives each LLM call a
turn by itself. A job must not hold the PC then, or its calls would wait for its
own turn; it uses ``hold_ollama`` instead, see ``_post_queued``.

Without a hold (the ``idle_hands`` setting is off, or the command line is
used), ``post`` is just ``requests.post``.
"""

from __future__ import annotations

import json
import logging
import os
import socket
import threading
import time
from typing import Callable
from urllib.parse import urlsplit

import requests
from requests.adapters import HTTPAdapter
from urllib3.connection import HTTPConnection, HTTPSConnection
from urllib3.connectionpool import HTTPConnectionPool, HTTPSConnectionPool

from config import default_whisper_url

logger = logging.getLogger(__name__)

PORT = 6900
LOST_AFTER = 6.0      # seconds without a line (it pings every 2) before the turn counts as lost
TICK = 0.25           # how often the connection looks up from listening
RECONNECT = 5.0
AFTER_REFUSAL = 30.0
CONTAINER_START = 90.0  # how long the Whisper container may take to answer

QUEUE_TIMEOUT = (10, 3600)  # a queued LLM call may wait for a whole game
SLOW_ANSWER = 60.0          # after this long, a job says what it's waiting for

NO_ANSWER = "Waiting for the PC (Idle Hands doesn't answer)"
NO_TURN = "Waiting for the PC to be free"
NO_LLM_ANSWER = "Waiting for the LLM on the PC"


class TurnCancelled(requests.ConnectionError):
    """The job was cancelled while it waited for the PC."""


class _Call:
    """One request that can be dropped from another thread."""

    def __init__(self) -> None:
        self.dropped = False
        self._sock = None
        self._lock = threading.Lock()

    def connected(self, sock) -> None:
        # Notice within a minute that the PC is gone, also while waiting for an answer
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
        for option, value in (("TCP_KEEPIDLE", 30), ("TCP_KEEPINTVL", 10), ("TCP_KEEPCNT", 3)):
            if hasattr(socket, option):
                sock.setsockopt(socket.IPPROTO_TCP, getattr(socket, option), value)
        with self._lock:
            self._sock = sock
            dropped = self.dropped
        if dropped:
            self.drop()

    def drop(self) -> None:
        with self._lock:
            self.dropped = True
            if self._sock is not None:
                try:
                    self._sock.shutdown(socket.SHUT_RDWR)  # wakes a thread waiting for the answer
                except OSError:
                    pass

    def post(self, url: str, **kwargs) -> requests.Response:
        with requests.Session() as session:
            adapter = _Adapter(self)
            session.mount("http://", adapter)
            session.mount("https://", adapter)
            return session.post(url, **kwargs)


class _Adapter(HTTPAdapter):
    """Tells the call which socket it's using."""

    def __init__(self, call: _Call) -> None:
        self._call = call
        super().__init__()

    def init_poolmanager(self, *args, **kwargs):
        super().init_poolmanager(*args, **kwargs)
        call = self._call

        def reporting(base):
            class Connection(base):
                def connect(self):
                    super().connect()
                    call.connected(self.sock)
            return Connection

        class Http(HTTPConnectionPool):
            ConnectionCls = reporting(HTTPConnection)

        class Https(HTTPSConnectionPool):
            ConnectionCls = reporting(HTTPSConnection)

        self.poolmanager.pool_classes_by_scheme = {"http": Http, "https": Https}


class Hold:
    """A job's claim on the PC, from its first GPU step to its last."""

    def __init__(self, turn: "PCTurn", model: str, cancelled: Callable[[], bool],
                 log: Callable[[str], None]) -> None:
        self._turn = turn
        self.model = model
        self.cancelled = cancelled
        self.log = log

    def waiting(self) -> str:
        """Why the job isn't getting on, or "" while it has the PC."""
        return self._turn.waiting() if self in self._turn.holds else ""

    def release(self) -> None:
        self._turn.release(self)


def address() -> str:
    """Idle Hands on the PC as host:port, from IDLE_HANDS_ADDRESS ("" if unset)."""
    host = os.environ.get("IDLE_HANDS_ADDRESS", "").strip().removeprefix("tcp://").rstrip("/")
    return host if not host or ":" in host else f"{host}:{PORT}"


def missing_settings() -> str:
    """What's not set up for taking turns, in words for the user, or ""."""
    missing = [name for name in ("IDLE_HANDS_ADDRESS", "IDLE_HANDS_KEY")
               if not os.environ.get(name, "").strip()]
    return (f"Sharing the PC with Idle Hands is on, but {' and '.join(missing)} "
            "isn't set in the server's .env") if missing else ""


def queued(url: str) -> bool:
    """Whether *url* is Ollama behind Idle Hands, which gives each call its turn.

    That's an LLM address on the PC in IDLE_HANDS_ADDRESS, on another port than
    Ollama's own.
    """
    pc_host = address().rpartition(":")[0].lower()
    parts = urlsplit(url)
    return bool(pc_host and parts.path.endswith("/api/generate") and parts.hostname == pc_host
                and parts.port != 11434)


class OllamaHold:
    """A job whose LLM calls wait their turn at Idle Hands' Ollama address."""

    def __init__(self, cancelled: Callable[[], bool], log: Callable[[str], None]) -> None:
        self.cancelled = cancelled
        self._log = log
        self._why = ""

    def waiting(self) -> str:
        return self._why

    def tell(self, why: str) -> None:
        if why != self._why:
            self._why = why
            self._log(f"[PC] {why or 'Got an answer, carrying on'}")

    def release(self) -> None:
        if self in _ollama_holds:
            _ollama_holds.remove(self)


_ollama_holds: list[OllamaHold] = []


def hold_ollama(cancelled: Callable[[], bool], log: Callable[[str], None]) -> OllamaHold:
    """Let a job cancel its queued LLM calls and say what they wait for."""
    hold = OllamaHold(cancelled, log)
    _ollama_holds.append(hold)
    return hold


def _post_queued(url: str, **kwargs) -> requests.Response:
    """Ask until there's an answer: Idle Hands may be closed, or cut one off for a pause.

    Raises:
        TurnCancelled: every job that uses the LLM was cancelled meanwhile.
    """
    kwargs["timeout"] = QUEUE_TIMEOUT

    def cancelled() -> bool:
        holds = list(_ollama_holds)
        return bool(holds) and all(h.cancelled() for h in holds)

    def tell(why: str) -> None:
        for hold in list(_ollama_holds):
            hold.tell(why)

    def watch(call: _Call, answered: threading.Event) -> None:
        slow = time.monotonic() + SLOW_ANSWER
        while not answered.wait(TICK):
            if cancelled():
                call.drop()
                return
            if time.monotonic() > slow:
                tell(NO_LLM_ANSWER)

    while True:
        if cancelled():
            raise TurnCancelled("Cancelled while waiting for the PC")
        call, answered = _Call(), threading.Event()
        threading.Thread(target=watch, args=(call, answered), daemon=True).start()
        try:
            response = call.post(url, **kwargs)
            if response.status_code not in (502, 503, 504):
                tell("")
                return response
            why = f"{NO_LLM_ANSWER} (it said: {response.text.strip()[:100] or response.status_code})"
        except (requests.ConnectionError, requests.Timeout,
                requests.exceptions.ChunkedEncodingError) as exc:
            why = NO_LLM_ANSWER
            logger.info("[PC] The LLM call broke off, asking again: %s", exc)
        finally:
            answered.set()
        if not call.dropped:
            tell(why)
            again = time.monotonic() + RECONNECT
            while time.monotonic() < again and not cancelled():
                time.sleep(TICK)


class _Refused(Exception):
    """Idle Hands answered ``error REASON``."""


class PCTurn:
    def __init__(self) -> None:
        self._changed = threading.Condition()
        self._calls: set[_Call] = set()
        self._why = NO_ANSWER     # why the GPU can't be used now, "" when it can
        self._said = ""
        self._thread: threading.Thread | None = None
        self.holds: list[Hold] = []

    # -- jobs --------------------------------------------------------------

    def hold(self, model: str, cancelled: Callable[[], bool],
             log: Callable[[str], None]) -> Hold:
        """Claim the PC for a job. *model* is its Ollama model, "" for none."""
        hold = Hold(self, model, cancelled, log)
        with self._changed:
            self.holds.append(hold)
            self._said = ""
            if self._thread is None:
                self._why = NO_ANSWER
                self._thread = threading.Thread(target=self._run, daemon=True, name="idle-hands")
                self._thread.start()
            self._changed.notify_all()
        return hold

    def release(self, hold: Hold) -> None:
        with self._changed:
            if hold in self.holds:
                self.holds.remove(hold)
            self._changed.notify_all()

    def waiting(self) -> str:
        with self._changed:
            return self._why

    def post(self, url: str, **kwargs) -> requests.Response:
        """``requests.post``, but only during a turn. Sent again after a pause.

        Raises:
            TurnCancelled: every job holding the PC was cancelled meanwhile.
            requests.RequestException: the call itself failed.
        """
        while True:
            call = self._start_call()
            if call is None:
                return requests.post(url, **kwargs)
            try:
                response = call.post(url, **kwargs)
                if not call.dropped:
                    return response
            except requests.RequestException:
                if not call.dropped:
                    raise
            finally:
                with self._changed:
                    self._calls.discard(call)
                    self._changed.notify_all()

    def _start_call(self) -> _Call | None:
        """Wait for the turn. None when nothing holds the PC."""
        with self._changed:
            while self.holds:
                if all(h.cancelled() for h in self.holds):
                    raise TurnCancelled("Cancelled while waiting for the PC")
                self._tell(self._why)
                if not self._why:
                    call = _Call()
                    self._calls.add(call)
                    return call
                self._changed.wait(0.5)
        return None

    def _tell(self, why: str) -> None:
        if why != self._said:
            self._said = why
            for hold in self.holds:
                hold.log(f"[PC] {why or 'Got the PC, carrying on'}")

    # -- the connection to Idle Hands ----------------------------------------

    def _allow(self) -> None:
        with self._changed:
            self._why = ""
            self._changed.notify_all()

    def _stop(self, why: str) -> None:
        """Drop every call. Returns once none is running on the PC any more."""
        with self._changed:
            self._why = why
            for call in self._calls:
                call.drop()
            self._changed.notify_all()
            self._changed.wait_for(lambda: not self._calls)

    def _wanted(self) -> str | None:
        """The Ollama model of the waiting jobs ("" for none), or None without jobs."""
        with self._changed:
            holds = [h for h in self.holds if not h.cancelled()]
            return next((h.model for h in holds if h.model), "") if holds else None

    def _run(self) -> None:
        """Keep taking turns until no job needs the PC."""
        pause = 0.0
        while True:
            with self._changed:
                if pause:
                    self._changed.wait_for(lambda: not self.holds, pause)
                if not self.holds:
                    self._thread = None
                    return
            pause = TICK
            model = self._wanted()
            if model is None:
                continue
            try:
                self._take_turn(model)
            except _Refused as exc:
                logger.warning("[PC] Idle Hands refused the turn: %s", exc)
                self._stop(f"Waiting for the PC (Idle Hands said: {exc})")
                pause = AFTER_REFUSAL
            except (OSError, ValueError) as exc:
                logger.warning("[PC] No connection to Idle Hands at %s: %s", address(), exc)
                self._stop(NO_ANSWER)
                pause = RECONNECT
            except Exception:  # noqa: BLE001 - jobs would wait forever without this thread
                logger.exception("[PC] The connection to Idle Hands broke")
                self._stop(NO_ANSWER)
                pause = RECONNECT

    def _take_turn(self, model: str) -> None:
        """One turn: ask, follow ``go``/``pause``/``resume``, then hang up.

        Raises:
            _Refused: a wrong key or a request it doesn't accept.
            OSError: it can't be reached, hung up or went quiet.
        """
        host, _, port = address().rpartition(":")
        ask = {"key": os.environ.get("IDLE_HANDS_KEY", "").strip(), "name": "Vod2Shorts", "uses": "gpu"}
        container = os.environ.get("IDLE_HANDS_CONTAINER", "").strip()
        if model:
            ask["ollama"] = model
        if container:
            ask["container"] = container
        with socket.create_connection((host, int(port)), timeout=5) as sock:
            sock.sendall((json.dumps(ask) + "\n").encode())
            sock.settimeout(TICK)
            self._stop(NO_TURN)
            heard, rest = time.monotonic(), b""
            go, starting = False, 0.0      # starting: when to stop waiting for the container
            while self._wanted() == model:
                try:
                    data = sock.recv(4096)
                    if not data:
                        raise ConnectionError("it hung up")
                    heard = time.monotonic()
                    rest += data
                except TimeoutError:
                    if time.monotonic() - heard > LOST_AFTER:
                        raise ConnectionError("it went quiet") from None
                *lines, rest = rest.split(b"\n")
                for line in lines:
                    word, _, detail = line.decode("utf-8", "replace").strip().partition(" ")
                    if word == "ping":
                        sock.sendall(b"pong\n")
                    elif word in ("go", "resume"):
                        go = True
                        starting = time.monotonic() + CONTAINER_START if container else 0.0
                    elif word == "pause":
                        go = False
                        self._stop(NO_TURN)
                        sock.sendall(b"paused\n")
                    elif word == "error":
                        raise _Refused(detail or "no reason given")
                if go and self._why and (not starting or time.monotonic() > starting
                                         or _whisper_answers()):
                    self._allow()
            self._stop(NO_TURN)


def _whisper_answers() -> bool:
    url = default_whisper_url()
    try:
        return not url or requests.get(f"{url}/v1/models", timeout=1).status_code < 500
    except requests.RequestException:
        return False


pc = PCTurn()


def post(url: str, **kwargs) -> requests.Response:
    """``requests.post`` that shares the PC, whichever way it's set up."""
    return _post_queued(url, **kwargs) if queued(url) else pc.post(url, **kwargs)
