"""Tests for automatic vertical formatting (pipeline/shorts_formatter.py).

These run real FFmpeg on tiny synthetic clips: the behaviour under test is
the encoded output (size, streams, files left behind), which mocks can't
show.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from unittest.mock import patch

import pytest

from config import Config
from pipeline.exceptions import ShortsFormattingError
from pipeline.models import Clip, Segment, Transcript, WordTimestamp
from pipeline.shorts_formatter import ShortsFormatter, make_vertical
from pipeline.subtitle_generator import clean_copy_path, generate_subtitles

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")


def _make_clip(path: str, seconds: float = 4.0) -> str:
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error",
         "-f", "lavfi", "-i", f"testsrc=size=1280x720:rate=30:duration={seconds}",
         "-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}",
         "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
         "-c:a", "aac", "-shortest", path],
        check=True,
    )
    return path


def _probe(path: str) -> dict:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_streams", "-of", "json", path],
        capture_output=True, text=True, check=True,
    ).stdout
    return json.loads(out)


def _transcript() -> Transcript:
    words = [WordTimestamp("hello", 0.5, 1.0), WordTimestamp("world", 1.0, 1.8)]
    return Transcript(segments=[Segment(0.5, 1.8, "hello world", words)])


def _config(tmp_path, **kw) -> Config:
    cfg = Config(work_dir=str(tmp_path / "work"), output_dir=str(tmp_path))
    for k, v in kw.items():
        setattr(cfg, k, v)
    return cfg


def test_clean_copy_path():
    assert clean_copy_path("/a/clip_1_10s.mp4") == "/a/clip_1_10s_clean.mp4"


def test_generate_subtitles_keeps_clean_copy_when_enabled(tmp_path):
    clip_path = _make_clip(str(tmp_path / "clip_1_0s.mp4"))
    cfg = _config(tmp_path, keep_clean_copy=True, burn_subtitles=True)
    clip = Clip(start=0.0, end=4.0, score=0.5, rank=1, segment_indices=[0])

    generate_subtitles(cfg, [clip], _transcript(), [clip_path])

    clean = clean_copy_path(clip_path)
    assert os.path.exists(clean)
    # The clip itself was re-encoded with burned captions; the copy was not
    assert os.path.getsize(clean) != os.path.getsize(clip_path)


def test_no_clean_copy_by_default(tmp_path):
    clip_path = _make_clip(str(tmp_path / "clip_1_0s.mp4"))
    cfg = _config(tmp_path, burn_subtitles=True)
    clip = Clip(start=0.0, end=4.0, score=0.5, rank=1, segment_indices=[0])

    generate_subtitles(cfg, [clip], _transcript(), [clip_path])

    assert not os.path.exists(clean_copy_path(clip_path))


def test_make_vertical_without_facecam_produces_1080x1920(tmp_path):
    clip_path = _make_clip(str(tmp_path / "clip_1_0s.mp4"))
    out = str(tmp_path / "clip_1_0s_vertical.mp4")
    cfg = _config(tmp_path)

    with patch("pipeline.shorts_formatter.FacecamRelocator.detect_facecam", return_value=None):
        result = make_vertical(clip_path, out, cfg, _transcript(), 0.0, 4.0)

    assert result == out
    streams = _probe(out)["streams"]
    video = [s for s in streams if s["codec_type"] == "video"][0]
    assert (video["width"], video["height"]) == (1080, 1920)
    assert any(s["codec_type"] == "audio" for s in streams)


def test_format_clips_uses_and_removes_clean_copy(tmp_path):
    clip_path = _make_clip(str(tmp_path / "clip_1_0s.mp4"))
    clean = _make_clip(clean_copy_path(clip_path))
    cfg = _config(tmp_path)
    clip = Clip(start=0.0, end=4.0, score=0.5, rank=1, segment_indices=[0])

    used_sources: list[str] = []
    real = make_vertical

    def spy(src, out, *a, **kw):
        used_sources.append(src)
        return real(src, out, *a, **kw)

    with patch("pipeline.shorts_formatter.FacecamRelocator.detect_facecam", return_value=None), \
         patch("pipeline.shorts_formatter.make_vertical", side_effect=spy):
        paths = ShortsFormatter().format_clips(cfg, [clip], [clip_path], _transcript())

    assert paths == [str(tmp_path / "clip_1_0s_vertical.mp4")]
    assert os.path.exists(paths[0])
    assert used_sources == [clean]
    assert not os.path.exists(clean)


def test_format_clips_skips_failed_clip(tmp_path):
    good = _make_clip(str(tmp_path / "clip_2_60s.mp4"))
    missing = str(tmp_path / "clip_1_0s.mp4")
    cfg = _config(tmp_path)
    clips = [Clip(0.0, 4.0, 0.9, 1, [0]), Clip(60.0, 64.0, 0.5, 2, [0])]

    with patch("pipeline.shorts_formatter.FacecamRelocator.detect_facecam", return_value=None):
        paths = ShortsFormatter().format_clips(cfg, clips, [missing, good], None)

    assert paths == [str(tmp_path / "clip_2_60s_vertical.mp4")]


def test_format_clips_raises_when_all_fail(tmp_path):
    cfg = _config(tmp_path)
    with pytest.raises(ShortsFormattingError):
        ShortsFormatter().format_clips(
            cfg, [Clip(0.0, 4.0, 0.9, 1, [0])], [str(tmp_path / "nope.mp4")], None)
