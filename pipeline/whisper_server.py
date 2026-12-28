"""Transcription on another machine, through an OpenAI-style Whisper server.

Written for Speaches (https://github.com/speaches-ai/speaches); any server
whose /v1/audio/transcriptions returns word timestamps works.
"""

import io
import logging
import os
import time
import wave
from typing import Iterator

import numpy as np
import requests

from config import Config
from pipeline import answer_cache, gpu_turn
from pipeline.exceptions import TranscriptionError
from pipeline.models import Segment, Transcript, WordTimestamp

logger = logging.getLogger(__name__)

PIECE_SECONDS = 600     # longest piece of audio sent at once
SEARCH_SECONDS = 60     # how far back from that to look for a quiet moment
FRAME_SECONDS = 0.4     # how long a quiet moment has to be
TRIES = 3
RETRY_WAIT = 5          # seconds, times the attempt number
TIMEOUT = (10, 1800)    # connect, answer: loading a model can take a while


def server_model(whisper_model: str) -> str:
    """The server's name for one of our model sizes."""
    named = os.environ.get("WHISPER_SERVER_MODEL", "").strip()
    if named:
        return named
    return "Systran/faster-whisper-" + ("large-v3" if whisper_model == "large" else whisper_model)


def reachable(url: str) -> bool:
    try:
        return requests.get(f"{url}/v1/models", timeout=5).status_code < 500
    except requests.RequestException:
        return False


def unreachable_message(url: str) -> str:
    return (f"Can't reach the Whisper server at {url}. Check that it's running, "
            "or clear WHISPER_URL to transcribe on this machine.")


def transcribe_on_server(config: Config, model: str, wav_path: str, progress_callback=None) -> list[Segment]:
    """Transcribe *wav_path* in pieces. Raises TranscriptionError, never falls back."""
    url, language = config.whisper_url, config.language
    logger.info("[Transcriber] Using the Whisper server at %s, model %s", url, model)
    segments: list[Segment] = []
    for offset, audio, done in audio_pieces(wav_path):
        parts = (model, language, offset, audio)
        piece = saved_piece(config, *parts)
        if piece is None:
            piece = _segments(_send(url, model, language, audio), offset)
            save_piece(config, piece, *parts)
        segments.extend(piece)
        if progress_callback:
            progress_callback(int(10 + 50 * done))
    return segments


def saved_piece(config: Config, *parts) -> list[Segment] | None:
    """A piece's transcript from an earlier job, which may have stopped halfway."""
    saved = answer_cache.recall(config, "piece", *parts)
    return None if saved is None else Transcript.from_dict(saved).segments


def save_piece(config: Config, segments: list[Segment], *parts) -> None:
    answer_cache.remember(config, Transcript(segments).to_dict(), "piece", *parts)


def audio_pieces(wav_path: str) -> Iterator[tuple[float, bytes, float]]:
    """(start in seconds, WAV file, share of the audio done after it), cut at quiet moments."""
    with wave.open(wav_path, "rb") as wav:
        rate, total = wav.getframerate(), wav.getnframes()
        if wav.getnchannels() != 1 or wav.getsampwidth() != 2:
            raise TranscriptionError("Expected 16-bit mono audio")
        start = 0
        while start < total:
            wav.setpos(start)
            samples = np.frombuffer(wav.readframes(int(PIECE_SECONDS * rate)), dtype=np.int16)
            if start + len(samples) < total:
                samples = samples[:_quiet_cut(samples, rate)]
            offset, start = start / rate, start + len(samples)
            yield offset, _wav_bytes(samples, rate), start / total


def _quiet_cut(samples: np.ndarray, rate: int) -> int:
    """Where to end a piece: the middle of its quietest late moment."""
    frame = int(FRAME_SECONDS * rate)
    first = max(0, len(samples) - int(SEARCH_SECONDS * rate))
    count = (len(samples) - first) // frame
    if count < 1:
        return len(samples)
    late = samples[first:first + count * frame].astype(np.float32).reshape(count, frame)
    return first + int(np.argmin((late ** 2).mean(axis=1))) * frame + frame // 2


def _wav_bytes(samples: np.ndarray, rate: int) -> bytes:
    out = io.BytesIO()
    with wave.open(out, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(samples.tobytes())
    return out.getvalue()


def _send(url: str, model: str, language: str, audio: bytes) -> dict:
    fields = [("model", model), ("response_format", "verbose_json"),
              ("timestamp_granularities[]", "segment"), ("timestamp_granularities[]", "word")]
    if language != "auto":
        fields.append(("language", language))

    def post():
        return _post(url, f"{url}/v1/audio/transcriptions", data=fields,
                     files={"file": ("audio.wav", audio, "audio/wav")})

    response = post()
    if response.status_code == 404:
        logger.info("[Transcriber] Downloading %s on the Whisper server", model)
        download = _post(url, f"{url}/v1/models/{model}")
        if not download.ok:
            raise TranscriptionError(f"The Whisper server at {url} doesn't have the model "
                                     f"'{model}' and couldn't download it: {_detail(download)}")
        response = post()
    if not response.ok:
        raise TranscriptionError(f"The Whisper server at {url} failed: {_detail(response)}")
    try:
        body = response.json()
    except ValueError:
        body = None
    if not isinstance(body, dict):
        raise TranscriptionError(f"The Whisper server at {url} sent an answer that isn't a transcript")
    return body


def _post(url: str, address: str, **kwargs) -> requests.Response:
    for attempt in range(1, TRIES + 1):
        try:
            return gpu_turn.post(address, timeout=TIMEOUT, **kwargs)
        except gpu_turn.TurnCancelled as exc:
            raise TranscriptionError(str(exc)) from exc
        except requests.ReadTimeout as exc:
            raise TranscriptionError(f"The Whisper server at {url} took too long to answer") from exc
        except requests.RequestException as exc:
            logger.warning("[Transcriber] Whisper server, try %d of %d: %s", attempt, TRIES, exc)
            if attempt == TRIES:
                raise TranscriptionError(unreachable_message(url)) from exc
            time.sleep(RETRY_WAIT * attempt)
    raise AssertionError("unreachable")


def _detail(response: requests.Response) -> str:
    try:
        body = response.json()
        text = body.get("detail") or body.get("error") or body
    except (ValueError, AttributeError):
        text = response.text
    return f"{str(text)[:200] or 'no details'} (HTTP {response.status_code})"


def _segments(answer: dict, offset: float) -> list[Segment]:
    segments = [Segment(start=offset + float(s["start"]), end=offset + float(s["end"]),
                        text=s["text"], words=[]) for s in answer.get("segments") or []]
    words = [WordTimestamp(word=w["word"], start=offset + float(w["start"]), end=offset + float(w["end"]))
             for w in answer.get("words") or []]
    if any(s.text.strip() for s in segments) and not words:
        raise TranscriptionError("The Whisper server didn't send word timestamps, which the captions "
                                 "need. Use a server that supports them, such as Speaches.")
    current = 0
    for word in words:
        middle = (word.start + word.end) / 2
        while current + 1 < len(segments) and middle >= segments[current + 1].start:
            current += 1
        if segments:
            segments[current].words.append(word)
    return segments
