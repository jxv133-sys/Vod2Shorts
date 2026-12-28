"""Sound effects: the user's own files, or a boom made here so there's nothing to license."""

from __future__ import annotations

import os

import numpy as np
import scipy.io.wavfile

RATE = 48000
EXTENSIONS = (".wav", ".mp3", ".ogg", ".m4a", ".flac")


def _boom() -> np.ndarray:
    t = np.arange(int(0.9 * RATE)) / RATE
    phase = 2 * np.pi * np.cumsum(45 + 60 * np.exp(-t * 18)) / RATE
    return np.sin(phase) * np.exp(-t * 5) * np.minimum(1, t * 400)


_MAKERS = {"boom": (_boom, 0.7)}


def sound_path(name: str, work_dir: str, custom_dir: str = "") -> str | None:
    """The user's own ``<custom_dir>/<name>.*``, else ours, else None (no whoosh of our own)."""
    if custom_dir:
        for ext in EXTENSIONS:
            path = os.path.join(custom_dir, name + ext)
            if os.path.isfile(path):
                return path
    if name not in _MAKERS:
        return None
    make, level = _MAKERS[name]
    wave = make()
    wave = wave / np.abs(wave).max() * level
    path = os.path.join(work_dir, name + ".wav")
    scipy.io.wavfile.write(path, RATE, (wave * 32767).astype(np.int16))
    return path
