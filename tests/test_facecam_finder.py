"""Finding the camera picture in gameplay (pipeline/facecam_finder.py).

``data/astronaut.jpg`` is a NASA portrait of Eileen Collins, in the public domain.
"""

import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from pipeline import facecam_finder as finder

FACE = Path(__file__).with_name("data") / "astronaut.jpg"


def _game(i: int) -> np.ndarray:
    """Blocks that change and move from frame to frame, and a health bar that stays."""
    random = np.random.default_rng(i)
    blocks = random.integers(0, 255, (9, 16, 3), np.uint8).repeat(80, axis=0).repeat(80, axis=1)
    frame = np.roll(blocks, random.integers(0, 80, 2), axis=(0, 1))
    frame[660:690, 700:1000] = (40, 40, 220)
    return frame


def _frames(place=None, moving=True, count=8) -> np.ndarray:
    """Game frames with the 240x180 camera at *place*; the person sways when *moving*."""
    person = np.asarray(Image.open(FACE).convert("RGB"))[:, :, ::-1]
    frames = []
    for i in range(count):
        frame = _game(i)
        if place:
            x, y = place
            sway = (i % 3) * 4 if moving else 0
            frame[y:y + 180, x:x + 240] = np.roll(person, sway, axis=1)
        frames.append(frame)
    return np.stack(frames)


@pytest.fixture
def find(monkeypatch):
    def run(frames):
        monkeypatch.setattr(finder, "read_frames", lambda path: frames)
        found = finder.find_facecam("clip.mp4")
        return found and [round(v * size) for v, size in zip(found[:4], (1280, 720, 1280, 720))]
    return run


@pytest.mark.parametrize("x, y", [(1030, 530), (0, 0), (30, 350), (520, 0)])
def test_finds_the_camera_wherever_it_is(find, x, y):
    left, top, width, height = find(_frames((x, y)))
    assert abs(left - x) <= 6 and abs(top - y) <= 6
    assert abs(left + width - x - 240) <= 6 and abs(top + height - y - 180) <= 6


def test_none_without_a_face(find):
    assert find(_frames()) is None


def test_a_portrait_in_the_game_is_no_camera(find):
    assert find(_frames((30, 500), moving=False)) is None


def test_a_camera_that_fills_the_screen_is_no_facecam(find):
    person = Image.open(FACE).convert("RGB").resize((1280, 960)).crop((0, 0, 1280, 720))
    frames = [np.roll(np.asarray(person)[:, :, ::-1], (i % 3) * 8, axis=1) for i in range(8)]
    assert find(np.stack(frames)) is None


def test_a_face_that_shows_for_a_moment_is_no_camera(find):
    frames = _frames(count=10)
    frames[:3] = _frames((30, 500), count=3)
    assert find(frames) is None


def test_a_person_without_a_frame_is_taken_only_at_a_side(find, monkeypatch):
    monkeypatch.setattr(finder, "_camera_edges", lambda frames, face: None)
    left, top, width, height = find(_frames((1040, 540)))
    assert left > 900 and top > 450 and left + width <= 1280 and top + height <= 720
    assert find(_frames((520, 300))) is None


def test_reads_frames_from_the_whole_video(tmp_path):
    clip = str(tmp_path / "clip.mp4")
    # Black for 20 s, then white
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=black:s=320x180:r=5:d=20",
                    "-f", "lavfi", "-i", "color=white:s=320x180:r=5:d=20",
                    "-filter_complex", "concat=n=2", clip], check=True)
    light = finder.read_frames(clip).mean(axis=(1, 2, 3)) > 128
    assert 14 <= len(light) <= 16
    assert 6 <= light.sum() <= 9


def test_an_unreadable_video_has_no_facecam(tmp_path):
    (tmp_path / "bad.mp4").write_bytes(b"nope")
    assert finder.find_facecam(str(tmp_path / "bad.mp4")) is None
