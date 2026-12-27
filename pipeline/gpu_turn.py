"""Sharing the PC's GPU: LLM and Whisper calls wait for a turn and give way.

Idle Hands decides when the PC's GPU is free, but only programs on that PC can
reach it. ``idle_hands_helper.py`` runs there, takes the turn, and reports it
here every second (``PCTurn.report``). While a job holds the GPU, ``post``:

- waits until the helper says to go,
- drops the call when the turn is paused, and sends it again afterwards.

Without a hold (the ``idle_hands`` setting is off, or the command line is
used), ``post`` is just ``requests.post``.
"""

from __future__ import annotations

import socket
import threading
import time
from typing import Callable

import requests
from requests.adapters import HTTPAdapter
from urllib3.connection import HTTPConnection, HTTPSConnection
from urllib3.connectionpool import HTTPConnectionPool, HTTPSConnectionPool

LOST_AFTER = 6.0      # seconds without a report before the turn counts as lost
STOP_WAIT = 3.0       # how long a pause waits for the dropped calls to end

NO_HELPER = "Waiting for the PC (the Idle Hands helper isn't connected)"
NO_TURN = "Waiting for the PC to be free"


class TurnCancelled(requests.ConnectionError):
    """The job was cancelled while it waited for the PC."""


class _Call:
    """One request that can be dropped from another thread."""

    def __init__(self) -> None:
        self.dropped = False
        self._sock = None
        self._lock = threading.Lock()

    def connected(self, sock) -> None:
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


class PCTurn:
    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._changed = threading.Condition()
        self._calls: set[_Call] = set()
        self._go = False
        self._heard = float("-inf")
        self._said = ""
        self.holds: list[Hold] = []

    # -- jobs --------------------------------------------------------------

    def hold(self, model: str, cancelled: Callable[[], bool],
             log: Callable[[str], None]) -> Hold:
        """Claim the PC for a job. *model* is its Ollama model, "" for none."""
        hold = Hold(self, model, cancelled, log)
        with self._changed:
            self.holds.append(hold)
            self._said = ""
        return hold

    def release(self, hold: Hold) -> None:
        with self._changed:
            if hold in self.holds:
                self.holds.remove(hold)
            self._changed.notify_all()

    def waiting(self) -> str:
        with self._changed:
            return self._waiting()

    def _waiting(self) -> str:
        if self._clock() - self._heard > LOST_AFTER:
            return NO_HELPER
        return "" if self._go else NO_TURN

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
            watcher = threading.Thread(target=self._watch, args=(call,), daemon=True)
            watcher.start()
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
                why = self._waiting()
                self._tell(why)
                if not why:
                    call = _Call()
                    self._calls.add(call)
                    return call
                self._changed.wait(0.5)
        return None

    def _watch(self, call: _Call) -> None:
        """Drop *call* if the helper goes quiet while it runs."""
        with self._changed:
            while call in self._calls and not call.dropped:
                if self._waiting():
                    call.drop()
                self._changed.wait(0.5)

    def _tell(self, why: str) -> None:
        if why != self._said:
            self._said = why
            for hold in self.holds:
                hold.log(f"[PC] {why or 'Got the PC, carrying on'}")

    # -- the helper --------------------------------------------------------

    def report(self, go: bool) -> dict:
        """What the helper sends every second. *go*: may the GPU be used?

        ``stopped`` in the answer means nothing of ours is running on the PC,
        so the helper may tell Idle Hands it has paused.
        """
        with self._changed:
            self._heard = self._clock()
            self._go = go
            if not go:
                for call in self._calls:
                    call.drop()
                self._changed.wait_for(lambda: not self._calls, STOP_WAIT)
            self._changed.notify_all()
            holds = [h for h in self.holds if not h.cancelled()]
            return {"wanted": bool(holds), "stopped": not self._calls,
                    "model": next((h.model for h in holds if h.model), "")}


pc = PCTurn()
post = pc.post
