"""Tests for Discord preview encoding (real FFmpeg)."""

from __future__ import annotations

import json
import shutil
import subprocess
from unittest.mock import patch

import pytest

from preview import PreviewTooLarge, make_preview

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


def _make_clip(path, seconds, size):
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error",
         "-f", "lavfi", "-i", f"testsrc=size={size}:rate=30:duration={seconds}",
         "-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}",
         "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-shortest", str(path)],
        check=True)
    return str(path)


def _height(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=height,codec_name", "-of", "json", path],
        capture_output=True, text=True, check=True).stdout
    stream = json.loads(out)["streams"][0]
    return stream["height"], stream["codec_name"]


def test_preview_fits_limit(tmp_path):
    clip = _make_clip(tmp_path / "clip.mp4", 10, "1280x720")
    out = str(tmp_path / "clip_preview.mp4")

    result = make_preview(clip, 1_000_000, out)

    assert result == out
    assert (tmp_path / "clip_preview.mp4").stat().st_size <= 1_000_000
    height, codec = _height(out)
    assert height <= 480
    assert codec == "h264"


def test_preview_keeps_small_sources_small(tmp_path):
    clip = _make_clip(tmp_path / "clip.mp4", 3, "320x240")
    out = str(tmp_path / "clip_preview.mp4")

    make_preview(clip, 1_000_000, out)

    assert _height(out)[0] == 240  # never upscaled


def test_preview_too_large_raises(tmp_path):
    clip = _make_clip(tmp_path / "long.mp4", 600, "64x36")
    out = tmp_path / "long_preview.mp4"

    with pytest.raises(PreviewTooLarge):
        make_preview(clip, 1_000_000, str(out))
    assert not out.exists()


def test_preview_reuses_existing(tmp_path):
    clip = _make_clip(tmp_path / "clip.mp4", 2, "320x240")
    out = tmp_path / "clip_preview.mp4"
    out.write_bytes(b"x" * 1000)

    with patch("preview.subprocess.run") as run:
        assert make_preview(clip, 1_000_000, str(out)) == str(out)
    run.assert_not_called()


def test_preview_redone_when_existing_is_over_the_limit(tmp_path):
    clip = _make_clip(tmp_path / "clip.mp4", 2, "320x240")
    out = tmp_path / "clip_preview.mp4"
    out.write_bytes(b"x" * 2_000_000)

    make_preview(clip, 1_000_000, str(out))

    assert out.stat().st_size <= 1_000_000
    assert _height(str(out))[1] == "h264"


def test_vertical_preview_is_480_wide_and_refreshed(tmp_path):
    import os
    src, out = tmp_path / "v.mp4", str(tmp_path / "p.mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i",
                    "testsrc2=s=1080x1920:r=30:d=1", "-pix_fmt", "yuv420p", str(src)], check=True)
    make_preview(str(src), 5_000_000, out)
    size = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=width,height", "-of",
                           "csv=p=0", out], capture_output=True, text=True).stdout.strip()
    assert size.startswith("480,85")
    os.utime(out, (1, 1))  # older than the clip: the Short was made again since
    make_preview(str(src), 5_000_000, out)
    assert os.path.getmtime(out) > 1
