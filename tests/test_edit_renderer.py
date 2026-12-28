"""Real ffmpeg renders of small made-up videos."""

import json
import subprocess

import pytest

from config import Config
from pipeline import edit_renderer
from pipeline.clip_picker import Loudness
from pipeline.edit_plan import CaptionWord, EditPlan
from pipeline.edit_renderer import _fit_facecam, render_plan, render_with_fallback
from pipeline.exceptions import ShortsFormattingError
from pipeline.frame_reformatter import compute_canvas_layout
from pipeline.models import Clip, FacecamRegion, WordTimestamp


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    path = tmp_path_factory.mktemp("v") / "it's a: test.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=s=640x360:r=30:d=12",
                    "-f", "lavfi", "-i", "sine=f=300:d=12,volume=0.05", "-c:v", "libx264", "-preset",
                    "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac", str(path)], check=True)
    return str(path)


def _config(tmp_path, **kw):
    cfg = Config(work_dir=str(tmp_path), output_dir=str(tmp_path))
    cfg.short_preset, cfg.facecam_detection_enabled = "ultrafast", False
    for k, v in kw.items():
        setattr(cfg, k, v)
    return cfg


def _info(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,width,height,duration",
                          "-of", "json", path], capture_output=True, text=True, check=True).stdout
    return {s["codec_type"]: s for s in json.loads(out)["streams"]}


def _loudness(path):
    err = subprocess.run(["ffmpeg", "-i", path, "-af", "ebur128", "-f", "null", "-"],
                         capture_output=True, text=True).stderr
    return float(err.rsplit("I:", 1)[1].split()[0])


PLAN = EditPlan("hype", [[6, 7.5], [1, 3], [4, 8]], teaser=True, zooms=[[4, 5.5, 1.12]],
                shakes=[[5, 5.5]], sounds=[["whoosh", 1.2], ["boom", 5.0]], flash=1.5,
                hook_caption="Don't: 100% {real}",
                captions=[[CaptionWord("it's", 0.2, 0.5), CaptionWord("50%", 0.5, 0.9, True)]])


@pytest.mark.parametrize("region", [None, FacecamRegion(440, 250, 200, 110, "bottom-right", 0.9)])
def test_full_plan_renders(video, tmp_path, region):
    out = render_plan(PLAN, video, str(tmp_path / "o.mp4"), _config(tmp_path), region=region)
    info = _info(out)
    assert (info["video"]["width"], info["video"]["height"]) == (1080, 1920)
    assert float(info["video"]["duration"]) == pytest.approx(7.5, abs=0.1)
    assert float(info["audio"]["duration"]) == pytest.approx(7.5, abs=0.1)
    assert _loudness(out) == pytest.approx(-14, abs=2)
    assert [p.name for p in tmp_path.iterdir()] == ["o.mp4"]


def test_source_without_sound_and_from_a_cut_clip(tmp_path):
    silent = str(tmp_path / "s.mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=s=320x240:r=25:d=5",
                    "-pix_fmt", "yuv420p", silent], check=True)
    # The clip was cut from 100 s into the VOD and is a touch shorter than planned
    plan = EditPlan("clean", [[100, 102], [103, 105.4]])
    out = render_plan(plan, silent, str(tmp_path / "o.mp4"), _config(tmp_path), offset=100)
    info = _info(out)
    assert float(info["video"]["duration"]) == pytest.approx(4.4, abs=0.1)
    assert "audio" in info


def test_effects_failing_falls_back_to_plain(video, tmp_path, monkeypatch):
    real, styles = edit_renderer.render_plan, []

    def flaky(plan, *a, **kw):
        styles.append(plan.style)
        if plan.style != "off":
            raise ShortsFormattingError("boom")
        return real(plan, *a, **kw)
    monkeypatch.setattr(edit_renderer, "render_plan", flaky)
    words = [WordTimestamp("hi", 2, 2.4)]
    plan = render_with_fallback(Clip(1, 5, 1, 1, [], peak=3), words, Loudness([]), video,
                                str(tmp_path / "o.mp4"), _config(tmp_path))
    assert styles == ["clean", "off"] and plan.style == "off"


def test_unreadable_source_is_reported(tmp_path):
    bad = tmp_path / "bad.mp4"
    bad.write_text("nope")
    with pytest.raises(ShortsFormattingError):
        render_plan(PLAN, str(bad), str(tmp_path / "o.mp4"), _config(tmp_path))
    assert not (tmp_path / "o.mp4").exists()


@pytest.mark.parametrize("w,h", [(480, 270), (300, 300), (200, 400)])
def test_facecam_fills_its_strip(tmp_path, w, h):
    layout = compute_canvas_layout(_config(tmp_path))
    region, fitted = _fit_facecam(FacecamRegion(10, 10, w, h, "top-left", 0.9), layout)
    assert fitted.facecam_height + fitted.gameplay_height == 1920
    assert region.height * 1080 / region.width == pytest.approx(fitted.facecam_height, abs=5)
    assert region.y >= 10 and region.y + region.height <= 10 + h


def test_whoosh_plays_only_with_the_users_own_file(tmp_path):
    from pipeline.edit_sounds import sound_path
    assert sound_path("whoosh", str(tmp_path)) is None
    assert sound_path("boom", str(tmp_path)).endswith("boom.wav")
    own = tmp_path / "sfx" / "whoosh.mp3"
    own.parent.mkdir()
    own.write_bytes(b"x")
    assert sound_path("whoosh", str(tmp_path), str(own.parent)) == str(own)
