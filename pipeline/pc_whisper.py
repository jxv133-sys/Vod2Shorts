"""Transcription on the Windows PC, through Idle Hands' "run a command" door.

Each piece of audio is sent to ``/run`` in a zip with a small script; the
script runs faster-whisper on the graphics card and its answer comes back as
text. The first run puts Python, faster-whisper and the model in one folder
that belongs to the limited user Idle Hands runs commands as, so nothing is
installed by hand.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import os
import re
import time
import zipfile
import zlib
from pathlib import Path

import requests

from config import Config
from pipeline import gpu_turn
from pipeline.exceptions import TranscriptionError
from pipeline.models import Segment, WordTimestamp
from pipeline.whisper_server import audio_pieces, save_piece, saved_piece

logger = logging.getLogger(__name__)

PORT = 8767
SETUP_SECONDS = 3600    # downloading up to 4 GB, the first time only
PIECE_TIMEOUT = 900     # for ten minutes of audio
QUEUE_SECONDS = 1800    # another app's command may be running first
TRIES = 3
RETRY_WAIT = 5          # seconds, times the attempt number

# uv is one .exe that fetches Python and the packages
UV = "https://github.com/astral-sh/uv/releases/download/0.14.0/uv-x86_64-pc-windows-msvc.zip"
UV_SHA256 = "4599e5fcab7f4eb1c1524c2ead0a95f825971b5d32015cdc22477193b4b7e27f"
PACKAGES = ("faster-whisper==1.2.1 ctranslate2==4.9.2 av==18.1.1 "
            "nvidia-cublas-cu12==12.9.2.10 msvc-runtime")
SETUP_VERSION = "1"     # raise it when the lines above change

# The first folder the limited user can write to; the same one every time
FOLDER = r"""@echo off
set "HOMEDIR="
for %%D in ("%LOCALAPPDATA%" "%ProgramData%" "%PUBLIC%") do if not defined HOMEDIR call :try "%%~D\vod2shorts-whisper"
if not defined HOMEDIR echo No folder on the PC can be written to& exit /b 1
goto ready
:try
mkdir "%~1" >nul 2>&1
(echo ok> "%~1\write-test") >nul 2>&1
if exist "%~1\write-test" set "HOMEDIR=%~1"
del "%~1\write-test" >nul 2>&1
exit /b 0
:ready
set "UV_CACHE_DIR=%HOMEDIR%\cache"
set "UV_PYTHON_INSTALL_DIR=%HOMEDIR%\python"
set "UV_NO_CONFIG=1"
set "HF_HOME=%HOMEDIR%\cache"
set "HF_HUB_DISABLE_PROGRESS_BARS=1"
set "PYTHONUTF8=1"
set "PY=%HOMEDIR%\venv\Scripts\python.exe"
"""

SETUP = FOLDER + r"""if exist "%HOMEDIR%\ready-@SETUP_VERSION@" goto model
echo Installing faster-whisper
curl.exe -fsSL --retry 3 -o uv.zip "@UV@"
if not "%errorlevel%"=="0" exit /b 1
certutil -hashfile uv.zip SHA256 | findstr /i "@UV_SHA256@" >nul
if not "%errorlevel%"=="0" echo The uv download is damaged& exit /b 1
tar.exe -xf uv.zip
if not "%errorlevel%"=="0" exit /b 1
if exist "%HOMEDIR%\venv" rmdir /s /q "%HOMEDIR%\venv"
uv.exe venv -q --managed-python --python 3.11 "%HOMEDIR%\venv"
if not "%errorlevel%"=="0" exit /b 1
uv.exe pip install -q --only-binary :all: --exclude-newer 2026-12-20 --python "%PY%" @PACKAGES@
if not "%errorlevel%"=="0" exit /b 1
rmdir /s /q "%HOMEDIR%\cache"
echo ok> "%HOMEDIR%\ready-@SETUP_VERSION@"
:model
"%PY%" pc_transcribe.py get @MODEL@ "%HOMEDIR%\models" <nul
"""

TRANSCRIBE = FOLDER + r""""%PY%" pc_transcribe.py run @MODEL@ "%HOMEDIR%\models" @LANGUAGE@ @DEVICE@ <nul
"""

NO_GPU = ("Whisper can't use the graphics card on the PC. It needs an NVIDIA card with a current "
          "driver, and Idle Hands' test user must be allowed to use it. Turn off whisper_on_pc to "
          "transcribe on the server.")


def transcribe_on_pc(config: Config, wav_path: str, progress_callback=None) -> list[Segment]:
    """Transcribe *wav_path* on the PC. Raises TranscriptionError, never falls back."""
    model = config.whisper_model
    logger.info("[Transcriber] Using faster-whisper on the PC, model %s (the first time, it's "
                "downloaded there, which can take a while)", model)
    # Only a download, so it doesn't wait for the GPU
    _run({"setup.cmd": _script(SETUP, MODEL=model)}, "setup.cmd", SETUP_SECONDS, requests.post)
    # Idle Hands does this itself for the models behind its own Ollama address
    if config.llm_enabled and not gpu_turn.queued(config.llm_endpoint):
        _unload_llm(config)
    script = _script(TRANSCRIBE, MODEL=model, LANGUAGE=config.language, DEVICE="cuda")
    segments: list[Segment] = []
    for offset, audio, done in audio_pieces(wav_path):
        parts = ("pc/" + model, config.language, offset, audio)
        piece = saved_piece(config, *parts)
        if piece is None:
            output = _run({"audio.wav": audio, "transcribe.cmd": script}, "transcribe.cmd",
                          PIECE_TIMEOUT, gpu_turn.post)
            piece = read_segments(output, offset)
            save_piece(config, piece, *parts)
        segments += piece
        if progress_callback:
            progress_callback(int(10 + 50 * done))
    return segments


def _script(text: str, **values: str) -> bytes:
    values = {"SETUP_VERSION": SETUP_VERSION, "UV_SHA256": UV_SHA256, "UV": UV,
              "PACKAGES": PACKAGES, **values}
    for name, value in values.items():
        text = text.replace(f"@{name}@", value)
    return text.replace("\n", "\r\n").encode("ascii")


def _unload_llm(config: Config) -> None:
    """Make room on the card: Ollama keeps a model for minutes after its last answer."""
    try:
        gpu_turn.post(config.llm_endpoint, json={"model": config.llm_model, "keep_alive": 0}, timeout=30)
    except requests.RequestException as exc:
        logger.warning("[Transcriber] Couldn't unload the LLM first: %s", exc)


def _run(files: dict[str, bytes], script: str, timeout: int, post) -> str:
    """Run *script* on the PC next to *files* and return what it printed."""
    packed = io.BytesIO()
    files = {**files, "pc_transcribe.py": Path(__file__).with_name("pc_transcribe.py").read_bytes()}
    with zipfile.ZipFile(packed, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    body = {"command": f"cmd.exe /d /c {script}", "timeout": timeout,
            "archive": base64.b64encode(packed.getvalue()).decode()}
    host = gpu_turn.address().rpartition(":")[0]
    key = os.environ.get("IDLE_HANDS_KEY", "").strip()
    problem = ""
    for attempt in range(1, TRIES + 1):
        if attempt > 1:
            # A pause may also have ended the command; then the next try waits for the turn
            logger.warning("[Transcriber] The PC, try %d of %d: %s", attempt - 1, TRIES, problem)
            time.sleep(RETRY_WAIT * (attempt - 1))
        try:
            response = post(f"http://{host}:{PORT}/run", json=body,
                            headers={"Authorization": f"Bearer {key}"},
                            timeout=(10, timeout + QUEUE_SECONDS))
        except gpu_turn.TurnCancelled as exc:
            raise TranscriptionError(str(exc)) from exc
        except requests.RequestException as exc:
            problem = f"can't reach Idle Hands at {host}:{PORT} ({exc})"
            continue
        if response.status_code == 401:
            raise TranscriptionError("Idle Hands refused the key; check IDLE_HANDS_KEY")
        try:
            answer = response.json()
        except ValueError:
            answer = None
        if not response.ok or not isinstance(answer, dict) or answer.get("error"):
            detail = answer.get("error") if isinstance(answer, dict) else response.text[:200]
            problem = f"Idle Hands said: {detail or 'nothing'} (HTTP {response.status_code})"
            continue
        output = str(answer.get("output") or "")
        if answer.get("timed_out"):
            problem = f"it took longer than {timeout // 60} minutes"
        elif answer.get("exit_code") != 0:
            if "NO GPU" in output:
                raise TranscriptionError(NO_GPU)
            problem = output.strip()[-300:] or f"the command ended with code {answer.get('exit_code')}"
        else:
            return output
    raise TranscriptionError(f"Transcribing on the PC failed: {problem}")


def read_segments(output: str, offset: float) -> list[Segment]:
    """The segments pc_transcribe.py printed, *offset* seconds later."""
    match = re.search(r"<transcript>(.*?)</transcript>", output, re.DOTALL)
    try:
        found = json.loads(zlib.decompress(base64.b64decode(match[1])))
    except (TypeError, ValueError, zlib.error) as exc:
        raise TranscriptionError(
            f"Whisper on the PC sent no transcript: {output.strip()[-200:]!r}") from exc
    return [Segment(offset + s["start"], offset + s["end"], s["text"],
                    [WordTimestamp(word, offset + start, offset + end) for word, start, end in s["words"]])
            for s in found]
