"""Sound effects: whooshes (ours and the user's, in turn) and a boom."""

from __future__ import annotations

import logging
import os
import subprocess
from pathlib import Path

import numpy as np
import scipy.io.wavfile

logger = logging.getLogger(__name__)

RATE = 48000
OWN_WHOOSHES = Path(__file__).with_name("assets") / "sfx"
WHOOSH_LEVEL = 0.13                      # loudness of its loudest moment
WHOOSH_BEFORE, WHOOSH_AFTER = 0.7, 0.9   # seconds kept around that moment
EXTENSIONS = (".wav", ".mp3", ".ogg", ".m4a", ".flac")


def _boom() -> np.ndarray:
    t = np.arange(int(0.9 * RATE)) / RATE
    phase = 2 * np.pi * np.cumsum(45 + 60 * np.exp(-t * 18)) / RATE
    return np.sin(phase) * np.exp(-t * 5) * np.minimum(1, t * 400)


_MAKERS = {"boom": (_boom, 0.7)}


def whooshes(custom_dir: str = "") -> list[str]:
    """Every whoosh to choose from: ours, ``whoosh.*`` and everything in ``whoosh/``."""
    found = sorted(OWN_WHOOSHES.glob("whoosh*"))
    if custom_dir:
        own = Path(custom_dir)
        found += sorted(own.glob("whoosh.*")) + sorted((own / "whoosh").glob("*"))
    return [str(p) for p in found if p.suffix.lower() in EXTENSIONS and p.is_file()]


def make_whoosh(turn: int, work_dir: str, custom_dir: str = "") -> tuple[str, float] | None:
    """Whoosh number *turn* as a file, and how far into it its loudest moment is.

    All are brought to the same loudness and cut to the part around that moment.
    A file that can't be read is passed over.
    """
    choices = whooshes(custom_dir)
    for i in range(len(choices)):
        path = choices[(turn + i) % len(choices)]
        decoded = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", path, "-t", "10", "-f", "f32le",
                                  "-ac", "2", "-ar", str(RATE), "-"], capture_output=True, timeout=60).stdout
        wave = np.frombuffer(decoded[:len(decoded) // 8 * 8], np.float32).reshape(-1, 2)
        window = RATE // 50
        if len(wave) < window:
            logger.warning("[Editor] Can't use the whoosh %s", path)
            continue
        power = np.convolve((wave ** 2).mean(axis=1), np.ones(window) / window, "same")
        loudest = int(power.argmax())
        if power[loudest] <= 1e-8:
            logger.warning("[Editor] The whoosh %s is silent", path)
            continue
        start = max(0, loudest - int(WHOOSH_BEFORE * RATE))
        wave = wave[start:loudest + int(WHOOSH_AFTER * RATE)] * (WHOOSH_LEVEL / np.sqrt(power[loudest]))
        wave = wave * min(1.0, 0.8 / np.abs(wave).max())
        fade = min(len(wave) // 4, RATE // 20)
        if start:
            wave[:fade] *= np.linspace(0, 1, fade)[:, None]
        wave[-fade:] *= np.linspace(1, 0, fade)[:, None]
        out = os.path.join(work_dir, "whoosh.wav")
        scipy.io.wavfile.write(out, RATE, (wave * 32767).astype(np.int16))
        return out, (loudest - start) / RATE
    return None


def sound_path(name: str, work_dir: str, custom_dir: str = "") -> str:
    """The user's own ``<custom_dir>/<name>.*``, else ours. For a whoosh, see ``make_whoosh``."""
    if custom_dir:
        for ext in EXTENSIONS:
            path = os.path.join(custom_dir, name + ext)
            if os.path.isfile(path):
                return path
    make, level = _MAKERS[name]
    wave = make()
    wave = wave / np.abs(wave).max() * level
    path = os.path.join(work_dir, name + ".wav")
    scipy.io.wavfile.write(path, RATE, (wave * 32767).astype(np.int16))
    return path
