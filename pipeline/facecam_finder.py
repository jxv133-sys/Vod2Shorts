"""Finds the camera picture in a gameplay video.

A facecam is a face that stays in one place while it moves a little (a drawn
portrait doesn't move at all). Around it, the camera's straight edges are at the
same place in every frame, whatever the game shows.
"""

from __future__ import annotations

import functools
import logging
import subprocess
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

MODEL = Path(__file__).with_name("assets") / "face_detection_yunet_2023mar.onnx"
WIDTH, HEIGHT = 1280, 720      # frames are looked at in this size
TILE = 640                     # what the model takes
MAX_FRAMES = 16
MIN_SCORE = 0.7
MIN_SHARE = 0.4                # of the frames must show the face in its place
STILL = 1.5                    # less change than this (of 255) is a picture, not a person
EDGE = 10                      # brightness step that counts as an edge
NEAR = 48                      # pixels from the frame's border
MIN_SIDE = 0.45                # how much of a side must be an edge


def find_facecam(path: str) -> tuple[float, float, float, float, float] | None:
    """The camera in the video as (x, y, width, height, confidence), or None.

    The first four are fractions of the frame.
    """
    frames = read_frames(path)
    if len(frames) < 3:
        return None
    face = steady_face(frames, [find_faces(f) for f in frames])
    if face is None:
        return None
    x, y, w, h, share = face
    box = _camera_edges(frames, (x, y, w, h))
    if box is None:
        # A camera without edges is a cut-out person, who sits at a side of the
        # picture. A face in the middle is more likely to be in the game,
        # and a large one belongs to a camera that fills the screen.
        if 0.3 < (x + w / 2) / WIDTH < 0.7 or h > HEIGHT / 4:
            return None
        box = _around_face((x, y, w, h))
    left, top, right, bottom = box
    return left / WIDTH, top / HEIGHT, (right - left) / WIDTH, (bottom - top) / HEIGHT, share


def read_frames(path: str) -> np.ndarray:
    """Up to MAX_FRAMES frames from all over the video, as BGR."""
    length = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
        capture_output=True, text=True, timeout=60).stdout
    try:
        rate = min(2.0, MAX_FRAMES / float(length))
    except (ValueError, ZeroDivisionError):
        rate = 1.0
    result = subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", path, "-an",
         "-vf", f"fps={rate:.5f},scale={WIDTH}:{HEIGHT}", "-pix_fmt", "bgr24", "-frames:v", str(MAX_FRAMES),
         "-f", "rawvideo", "-"],
        capture_output=True, timeout=600)
    size = WIDTH * HEIGHT * 3
    count = len(result.stdout) // size
    return np.frombuffer(result.stdout, np.uint8, count * size).reshape(count, HEIGHT, WIDTH, 3)


@functools.lru_cache(maxsize=1)
def _model():
    import onnxruntime
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 2
    return onnxruntime.InferenceSession(str(MODEL), options, providers=["CPUExecutionProvider"])


def _faces_in(tile: np.ndarray) -> np.ndarray:
    """Rows of x, y, width, height, score in one TILE×TILE picture."""
    names = [f"{kind}_{stride}" for stride in (8, 16, 32) for kind in ("cls", "obj", "bbox")]
    out = _model().run(names, {"input": tile.transpose(2, 0, 1)[None].astype(np.float32)})
    found = []
    for i, stride in enumerate((8, 16, 32)):
        cls, obj, box = (o[0] for o in out[i * 3:i * 3 + 3])
        score = np.sqrt(np.clip(cls[:, 0], 0, 1) * np.clip(obj[:, 0], 0, 1))
        rows = np.flatnonzero(score >= MIN_SCORE)
        cells = TILE // stride
        size = np.exp(box[rows, 2:]) * stride
        centre = (np.stack([rows % cells, rows // cells], axis=1) + box[rows, :2]) * stride
        found.append(np.hstack([centre - size / 2, size, score[rows, None]]))
    return np.vstack(found)


def find_faces(frame: np.ndarray) -> np.ndarray:
    """Faces in a frame: in the whole of it, and in each corner at twice the size."""
    whole = np.zeros((TILE, TILE, 3), np.uint8)
    half = frame.reshape(HEIGHT // 2, 2, WIDTH // 2, 2, 3).mean(axis=(1, 3))
    whole[:HEIGHT // 2] = half
    found = [_faces_in(whole) * (2, 2, 2, 2, 1)]
    for x in (0, WIDTH - TILE):
        for y in (0, HEIGHT - TILE):
            found.append(_faces_in(frame[y:y + TILE, x:x + TILE]) + (x, y, 0, 0, 0))
    return np.vstack(found)


def face_at(path: str, box: tuple[int, int, int, int], times: list[float]) -> tuple[float, float] | None:
    """The middle and width, in pixels from the box's left, of the face in *box* (x, y, width,
    height) of the video at *times*. None if it's missing in half of them."""
    x, y, w, h = box
    scale = min(TILE / w, TILE / h)
    seen = []
    for time in times:
        raw = subprocess.run(
            ["ffmpeg", "-nostdin", "-loglevel", "error", "-ss", f"{max(0.0, time):.3f}", "-i", path, "-an",
             "-frames:v", "1", "-vf", f"crop={w}:{h}:{x}:{y},scale={int(w * scale)}:{int(h * scale)},"
             f"pad={TILE}:{TILE}", "-pix_fmt", "bgr24", "-f", "rawvideo", "-"],
            capture_output=True, timeout=120).stdout
        if len(raw) != TILE * TILE * 3:
            continue
        faces = _faces_in(np.frombuffer(raw, np.uint8).reshape(TILE, TILE, 3))
        if len(faces):
            left, _, wide, _, _ = faces[np.argmax(faces[:, 2])]
            seen.append(((left + wide / 2) / scale, wide / scale))
    if len(seen) * 2 <= len(times):
        return None
    middle, wide = np.median(seen, axis=0)
    return float(middle), float(wide)


def steady_face(frames: np.ndarray, faces: list[np.ndarray]) -> tuple[float, ...] | None:
    """The face that's in the same place in most frames: x, y, width, height, share of frames."""
    best: tuple[float, ...] | None = None
    for candidate in np.vstack(faces):
        same = []
        for index, others in enumerate(faces):
            off = np.abs(others[:, :2] + others[:, 2:4] / 2 - candidate[:2] - candidate[2:4] / 2)
            ratio = others[:, 2] / candidate[2]
            near = (off < candidate[2:4] * 0.8).all(axis=1) & (ratio > 0.6) & (ratio < 1.7)
            if near.any():
                same.append((index, others[near][np.argmax(others[near][:, 4])]))
        share = len(same) / len(faces)
        if len(same) < 3 or share < MIN_SHARE or (best and share <= best[4]):
            continue
        x, y, w, h = np.median([box[:4] for _, box in same], axis=0)
        region = frames[[i for i, _ in same], max(0, int(y)):int(y + h), max(0, int(x)):int(x + w)]
        if np.abs(np.diff(region.astype(np.int16), axis=0)).mean() >= STILL:
            best = (x, y, w, h, share)
    return best


def _camera_edges(frames: np.ndarray, face: tuple[float, ...]) -> tuple[int, int, int, int] | None:
    """The rectangle around *face* whose four sides are edges in most frames."""
    grey = frames.mean(axis=3)
    # How often there's an edge just before each pixel. The frame's own border counts
    # too, as most cameras sit in a corner.
    across, down = np.zeros((HEIGHT, WIDTH + 1)), np.zeros((HEIGHT + 1, WIDTH))
    across[:, 1:-1] = (np.abs(np.diff(grey, axis=2)) > EDGE).mean(axis=0)
    down[1:-1] = (np.abs(np.diff(grey, axis=1)) > EDGE).mean(axis=0)
    across, down = (_thicken(across, 1), _thicken(down, 0))
    across[:, [0, -1]] = down[[0, -1]] = 0.9
    x, y, w, h = face
    columns = np.vstack([np.zeros(WIDTH + 1), np.cumsum(across, axis=0)])
    rows = np.hstack([np.zeros((HEIGHT + 1, 1)), np.cumsum(down, axis=1)])

    def strongest(line: np.ndarray, low: float, high: float) -> np.ndarray:
        low, high = max(0, int(low)), min(len(line), int(high) + 1)
        order = np.argsort(-line[low:high], kind="stable")[:16] + low
        return np.sort(order)

    middle = slice(max(0, int(y)), int(y + h))
    over = slice(max(0, int(x)), int(x + w))
    beside, above = across[middle].mean(axis=0), down[:, over].mean(axis=1)
    lefts, rights = strongest(beside, x - 4 * w, x + 0.1 * w), strongest(beside, x + 0.9 * w, x + 5 * w)
    tops, bottoms = strongest(above, y - 2.5 * h, y + 0.1 * h), strongest(above, y + 0.9 * h, y + 3.5 * h)
    if not all(map(len, (lefts, rights, tops, bottoms))):
        return None
    left, right, top, bottom = np.meshgrid(lefts, rights, tops, bottoms, indexing="ij")
    wide, high = right - left, bottom - top
    # Each side in quarters: a line that covers only part of a side isn't one
    quarters = []
    for i in range(4):
        a, b = top + high * i // 4, top + high * (i + 1) // 4
        c, d = left + wide * i // 4, left + wide * (i + 1) // 4
        quarters += [(columns[b, left] - columns[a, left]) / (b - a),
                     (columns[b, right] - columns[a, right]) / (b - a),
                     (rows[top, d] - rows[top, c]) / (d - c),
                     (rows[bottom, d] - rows[bottom, c]) / (d - c)]
    parts = np.stack(quarters)
    sides = parts.reshape(4, 4, *high.shape).mean(axis=0)
    good = (sides.min(axis=0) >= MIN_SIDE) & (wide >= 0.6 * high) & (wide <= 2.4 * high)
    good &= (wide < WIDTH) & (high < HEIGHT)      # that would be the whole frame
    if not good.any():
        return None
    score = np.where(good, (parts.min(axis=0) + sides.mean(axis=0)) / 2, 0)
    # A door or shelf in the room makes straight lines too, so take the largest good one
    area = np.where(score >= score.max() - 0.1, wide * high, 0)
    at = np.unravel_index(np.argmax(area), area.shape)
    l, t, r, b = int(left[at]), int(top[at]), int(right[at]), int(bottom[at])

    def off_border(line: np.ndarray, places: range, border: int) -> int:
        """A camera placed just off the border has its own edge there."""
        parts = [np.min([q.mean() for q in np.array_split(line[:, p], 4)]) for p in places]
        return places[int(np.argmax(parts))] if max(parts) >= 0.7 else border

    if l == 0:
        l = off_border(across[t:b], range(3, NEAR), l)
    if r == WIDTH:
        r = off_border(across[t:b], range(WIDTH - NEAR, WIDTH - 2), r)
    if t == 0:
        t = off_border(down[:, l:r].T, range(3, NEAR), t)
    if b == HEIGHT:
        b = off_border(down[:, l:r].T, range(HEIGHT - NEAR, HEIGHT - 2), b)
    # Two pixels in, so no line of the game shows
    return l + 2 * bool(l), t + 2 * bool(t), r - 2 * (r < WIDTH), b - 2 * (b < HEIGHT)


def _thicken(edges: np.ndarray, axis: int) -> np.ndarray:
    """Let an edge that wobbles by a pixel still count as one line."""
    return np.maximum(edges, np.maximum(np.roll(edges, 1, axis), np.roll(edges, -1, axis)))


def _around_face(face: tuple[float, ...]) -> tuple[int, int, int, int]:
    """Head and shoulders, for a camera without edges (a cut-out person)."""
    x, y, w, h = face
    wide, high = 3.2 * w, 2.4 * h
    left = min(max(0, x + w / 2 - wide / 2), max(0, WIDTH - wide))
    top = min(max(0, y - 0.6 * h), max(0, HEIGHT - high))
    return int(left), int(top), int(min(WIDTH, left + wide)), int(min(HEIGHT, top + high))
