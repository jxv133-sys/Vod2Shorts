"""Whoosh and boom sounds, made here so there's nothing to license."""

from __future__ import annotations

import os

import numpy as np
import scipy.io.wavfile
import scipy.signal

RATE = 48000
EXTENSIONS = (".wav", ".mp3", ".ogg", ".m4a", ".flac")


def _whoosh() -> np.ndarray:
    n = int(0.45 * RATE)
    noise = np.random.default_rng(7).normal(0, 1, n)
    low = scipy.signal.sosfilt(scipy.signal.butter(2, [300, 1200], "band", fs=RATE, output="sos"), noise)
    high = scipy.signal.sosfilt(scipy.signal.butter(2, [1500, 6000], "band", fs=RATE, output="sos"), noise)
    t = np.linspace(0, 1, n)
    return ((1 - t) * low + t * high) * np.sin(np.pi * t ** 1.6) ** 2


def _boom() -> np.ndarray:
    t = np.arange(int(0.9 * RATE)) / RATE
    phase = 2 * np.pi * np.cumsum(45 + 60 * np.exp(-t * 18)) / RATE
    return np.sin(phase) * np.exp(-t * 5) * np.minimum(1, t * 400)


_MAKERS = {"whoosh": (_whoosh, 0.35), "boom": (_boom, 0.7)}


def sound_path(name: str, work_dir: str, custom_dir: str = "") -> str:
    """The user's own ``<custom_dir>/<name>.*`` if there is one, else ours."""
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
