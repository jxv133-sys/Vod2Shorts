"""Takes turns with Idle Hands for Vod2Shorts. Run it on the PC with the GPU.

    python idle_hands_helper.py http://YOUR_SERVER:6800

Vod2Shorts runs on another computer and uses this PC's Ollama (and maybe a
Whisper server). When one of its jobs wants the GPU, this asks Idle Hands for a
turn, tells the server when to go, pause and resume, and gives the turn back
when the job is done with the GPU. Needs only Python; leave it running.
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

IDLE_HANDS = os.path.join(os.path.expanduser("~"), "projects", "idle-hands", "IdleHands.exe")
EVERY = 1.0            # seconds between reports to the server
SERVER_GIVES_UP = 7.0  # the server stops by itself after 6 s without a report
WHISPER_START = 90.0   # how long the Whisper server may take to start
TRY_AGAIN = 30.0       # after Idle Hands refused or wasn't running
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def say(text: str) -> None:
    print(time.strftime("%H:%M:%S"), text, flush=True)


class Server:
    """Vod2Shorts, on the other computer."""

    def __init__(self, url: str) -> None:
        self._url = url.rstrip("/") + "/api/pc-turn"
        self._heard = time.monotonic()
        self._down = False

    def report(self, go: bool) -> dict | None:
        """Say whether the GPU may be used. None if the server didn't answer."""
        request = urllib.request.Request(self._url, json.dumps({"go": go}).encode(),
                                         {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=4) as response:
                answer = json.load(response)
        except (OSError, ValueError) as exc:
            if not self._down:
                say(f"Can't reach Vod2Shorts at {self._url}: {exc}")
            self._down = True
            return None
        if self._down:
            say("Vod2Shorts is back")
        self._down = False
        self._heard = time.monotonic()
        return answer

    def stop(self) -> None:
        """Return once nothing of Vod2Shorts uses the GPU any more."""
        while True:
            answer = self.report(False)
            if answer and answer.get("stopped"):
                return
            if answer is None and time.monotonic() - self._heard > SERVER_GIVES_UP:
                return  # by now it has noticed the silence, or it's off
            time.sleep(0.2)


class Whisper:
    """The Whisper server's Docker container, running only during a turn."""

    def __init__(self, container: str, url: str) -> None:
        self._container = container
        self._url = url.rstrip("/") + "/v1/models"
        self._deadline = 0.0

    def start(self) -> None:
        if self._container:
            self._docker("start")
            self._deadline = time.monotonic() + WHISPER_START

    def stop(self) -> None:
        if self._container:
            self._docker("kill")

    def ready(self) -> bool:
        if not self._deadline:
            return True
        try:
            urllib.request.urlopen(self._url, timeout=1).close()
        except urllib.error.HTTPError:
            pass  # it answered
        except OSError:
            if time.monotonic() < self._deadline:
                return False
            say("The Whisper server didn't answer in time; carrying on without waiting")
        self._deadline = 0.0
        return True

    def _docker(self, action: str) -> None:
        try:
            done = subprocess.run(["docker", action, self._container], capture_output=True,
                                  text=True, timeout=8, creationflags=NO_WINDOW)
        except (OSError, subprocess.TimeoutExpired) as exc:
            say(f"docker {action} {self._container} failed: {exc}")
            return
        if done.returncode and "is not running" not in done.stderr:
            say(f"docker {action} {self._container} failed: {done.stderr.strip()}")


class Turn:
    """One ``IdleHands.exe turn``, from asking for the GPU to giving it back."""

    def __init__(self, command: list[str], model: str) -> None:
        self.model = model
        args = [*command, "turn", "--name", "Vod2Shorts", "--uses", "gpu"]
        if model:
            args += ["--ollama", model]
        self.words: queue.Queue = queue.Queue()
        self._process = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         stderr=subprocess.STDOUT, text=True, bufsize=1,
                                         creationflags=NO_WINDOW)
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        for line in self._process.stdout:
            self.words.put(line.strip())
        self.words.put(None)  # it ended

    def paused(self) -> None:
        try:
            self._process.stdin.write("paused\n")
            self._process.stdin.flush()
        except OSError:
            pass  # it ended; the next word says so

    def close(self) -> int | None:
        """Give the turn back; returns the exit code."""
        try:
            self._process.stdin.close()
        except OSError:
            pass
        try:
            return self._process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self._process.kill()
            return None


def run(server: Server, whisper: Whisper, command: list[str]) -> None:
    turn: Turn | None = None
    allowed = False      # Idle Hands said go or resume
    not_before = 0.0

    def stop_work() -> None:
        # Tell the server first, so it drops its calls instead of seeing them fail
        server.report(False)
        whisper.stop()
        server.stop()

    try:
        while True:
            # Pass on what Idle Hands says at once, otherwise report every second
            word = ""
            if turn:
                try:
                    word = turn.words.get(timeout=EVERY)
                except queue.Empty:
                    pass
            else:
                time.sleep(EVERY)

            if word in ("go", "resume"):
                say("Working" if word == "go" else "Carrying on")
                allowed = True
                whisper.start()
            elif word == "pause":
                allowed = False
                stop_work()
                turn.paused()
                say("Paused")
            elif word is None:
                if allowed:
                    stop_work()
                allowed = False
                code = turn.close()
                turn = None
                not_before = time.monotonic() + TRY_AGAIN
                say("Idle Hands isn't running; trying again soon" if code == 2
                    else f"Idle Hands ended the turn (code {code}); trying again soon")
            elif word:
                say(f"Idle Hands: {word}")

            answer = server.report(allowed and whisper.ready())
            if answer is None:
                continue  # a turn is kept through a short break in the connection
            wanted, model = answer.get("wanted"), answer.get("model") or ""
            if turn and (not wanted or model != turn.model):
                if allowed:
                    stop_work()
                allowed = False
                turn.close()
                turn = None
                say("Done with the GPU")
            if wanted and not turn and time.monotonic() >= not_before:
                try:
                    turn = Turn(command, model)
                    say("A job wants the GPU; waiting for a turn")
                except OSError as exc:
                    say(f"Can't start {command[0]}: {exc}")
                    not_before = time.monotonic() + TRY_AGAIN
    finally:
        if turn:
            if allowed:
                stop_work()
            turn.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Takes turns with Idle Hands for Vod2Shorts.")
    parser.add_argument("server", help="Vod2Shorts' address, e.g. http://192.168.1.20:6800")
    parser.add_argument("--idle-hands", default=IDLE_HANDS, metavar="EXE",
                        help="IdleHands.exe (default: %(default)s)")
    parser.add_argument("--whisper-container", default="", metavar="NAME",
                        help="Docker container of the Whisper server, started for a turn and "
                             "stopped on a pause")
    parser.add_argument("--whisper-url", default="http://localhost:8000",
                        help="where that server answers on this PC (default: %(default)s)")
    args = parser.parse_args()
    command = [args.idle_hands]
    if args.idle_hands.endswith(".py"):
        command.insert(0, sys.executable)
    say(f"Helping Vod2Shorts at {args.server}. Ctrl+C stops.")
    try:
        run(Server(args.server), Whisper(args.whisper_container, args.whisper_url), command)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
