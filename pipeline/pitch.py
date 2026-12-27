"""Voice pitch over a whole recording, fast enough for videos of many hours."""

from __future__ import annotations

import numpy as np

FRAME_SECONDS = 0.064     # holds four periods of the lowest pitch
FRAMES_PER_WINDOW = 5
LOWEST, HIGHEST = 65.0, 2100.0
VOICED = 0.6              # how alike one period and the next must be, 1 = the same
BATCH = 2000              # frames at once, so memory stays the same however long it is


def pitch_per_window(y: np.ndarray, sr: int, window_seconds: float, windows: int) -> np.ndarray:
    """Median pitch in Hz of each window of *y*; 0 where most of it has no voice or tone."""
    size = int(sr * FRAME_SECONDS)
    y = np.pad(np.asarray(y, dtype=np.float32), (0, size))
    step = window_seconds * sr / FRAMES_PER_WINDOW
    starts = (np.arange(windows * FRAMES_PER_WINDOW) * step).astype(int)
    inside = starts + size <= len(y)
    pitch = np.zeros(len(starts))
    for i in range(0, int(inside.sum()), BATCH):
        batch = starts[inside][i:i + BATCH]
        pitch[i:i + len(batch)] = _pitch(y[batch[:, None] + np.arange(size)], sr)
    pitch = pitch.reshape(windows, FRAMES_PER_WINDOW)
    voiced = pitch > 0
    middle = np.ma.median(np.ma.masked_array(pitch, ~voiced), axis=1).filled(0.0)
    return np.where(voiced.sum(axis=1) * 2 > FRAMES_PER_WINDOW, middle, 0.0)


def _pitch(frames: np.ndarray, sr: int) -> np.ndarray:
    """McLeod's method: the first shift at which a frame looks (nearly) most like itself."""
    size = frames.shape[1]
    frames = frames - frames.mean(axis=1, keepdims=True)
    low, high = int(sr / HIGHEST), min(int(sr / LOWEST) + 1, size - 2)
    power = np.abs(np.fft.rfft(frames, 2 * size)) ** 2
    same = np.fft.irfft(power)[:, :high + 2]
    energy = np.cumsum(frames.astype(np.float64) ** 2, axis=1)
    shifts = np.arange(1, high + 2)
    total = np.empty_like(same)
    total[:, 0] = 2 * energy[:, -1]
    total[:, 1:] = energy[:, size - 1 - shifts] + energy[:, -1:] - energy[:, shifts - 1]
    alike = 2 * same / np.maximum(total, 1e-9)

    inner = alike[:, 1:-1]
    peaks = (inner >= alike[:, :-2]) & (inner > alike[:, 2:])
    # The slope down from shift 0 isn't a period: wait for the first dip below zero
    peaks &= np.cumsum(inner < 0, axis=1) > 0
    peaks[:, :max(low - 1, 0)] = False
    heights = np.where(peaks, inner, 0.0)
    best = heights.max(axis=1)
    first = np.argmax(heights >= 0.9 * best[:, None], axis=1) + 1
    rows = np.arange(len(frames))
    before, at, after = alike[rows, first - 1], alike[rows, first], alike[rows, first + 1]
    bend = before - 2 * at + after
    shift = first + np.where(bend < 0, 0.5 * (before - after) / np.where(bend < 0, bend, 1), 0)
    return np.where(best >= VOICED, sr / np.maximum(shift, 1), 0.0)
