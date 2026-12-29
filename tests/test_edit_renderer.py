"""Real ffmpeg renders of small made-up videos."""

import json
import subprocess

import numpy as np
import pytest

from config import Config
from pipeline import edit_renderer, edit_sounds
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


def test_whooshes_take_turns_and_peak_on_the_cut(tmp_path):
    """Ours and the user's; one that can't be read is passed over."""
    own = tmp_path / "sfx" / "whoosh"
    own.mkdir(parents=True)
    # Three seconds, quiet but for a burst at 2 s
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                    "sine=f=400:d=3,volume='if(between(t,1.95,2.05),1,0.05)':eval=frame",
                    str(own / "my swoosh.mp3")], check=True)
    (own / "notes.txt").write_text("not a sound")
    choices = edit_sounds.whooshes(str(tmp_path / "sfx"))
    assert len(choices) == 5 and choices[-1].endswith("my swoosh.mp3")
    path, loudest = edit_sounds.make_whoosh(4, str(tmp_path), str(tmp_path / "sfx"))
    assert loudest == pytest.approx(0.7, abs=0.01)
    assert float(_info(path)["audio"]["duration"]) == pytest.approx(1.6, abs=0.05)
    (own / "my swoosh.mp3").write_bytes(b"broken")
    assert edit_sounds.make_whoosh(4, str(tmp_path), str(tmp_path / "sfx"))[1] < 0.3  # the first of ours


def test_whoosh_is_heard_on_the_cut(tmp_path):
    source = str(tmp_path / "s.mp4")
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=gray:s=320x180:r=30:d=8", "-f", "lavfi",
                    "-i", "anoisesrc=a=0.002:d=8", "-pix_fmt", "yuv420p", source], check=True)
    plan = EditPlan("clean", [[5, 7], [0, 4]], teaser=True, sounds=[["whoosh", 1.75]], flash=2.0)
    out = render_plan(plan, source, str(tmp_path / "o.mp4"), _config(tmp_path))
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", out, "-f", "f32le", "-ac", "1", "-ar", "8000", "-"],
                         capture_output=True, check=True).stdout
    level = np.convolve(np.frombuffer(raw, np.float32) ** 2, np.ones(160), "same")
    assert level.argmax() / 8000 == pytest.approx(2.0, abs=0.08)


@pytest.fixture(scope="module")
def streamer(tmp_path_factory):
    """Six seconds of blue game with a 320x180 camera at the bottom right, the face left in it."""
    from pathlib import Path
    folder = tmp_path_factory.mktemp("cam")
    path = str(folder / "s.mp4")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "color=blue:s=1280x720:r=30:d=6",
                    "-f", "lavfi", "-i", "color=green:s=320x180:r=30:d=6",
                    "-loop", "1", "-i", str(Path(__file__).with_name("data") / "astronaut.jpg"), "-filter_complex",
                    "[2]scale=240:180[p];[1][p]overlay=0:0[c];[0][c]overlay=960:540:shortest=1",
                    "-pix_fmt", "yuv420p", "-preset", "ultrafast", path], check=True)
    return path, FacecamRegion(960, 540, 320, 180, "bottom-right", 0.9)


def _frame(path, at):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(at), "-i", path, "-frames:v", "1", "-f", "rawvideo",
                          "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(1920, 1080, 3).astype(int)


def _is_blue(frame, y):
    return frame[y, 540, 2] > 180 and frame[y, 540, 0] < 60


def test_the_camera_grows_for_its_moment(streamer, tmp_path):
    source, region = streamer
    plan = EditPlan("clean", [[0, 2], [3, 6]], cam=[2.5, 4.0])
    out = render_plan(plan, source, str(tmp_path / "o.mp4"), _config(tmp_path), region=region)
    before, during, after = (_frame(out, t) for t in (1.0, 3.2, 4.5))
    assert _is_blue(before, 750) and not _is_blue(during, 750) and _is_blue(after, 750)
    x, w = edit_renderer.face_at(out, (0, 0, 1080, 900), [3.0, 3.2, 3.4])
    assert abs(x - 540) < 120 and w < 1080 / 1.3      # in the middle, and all of it


def test_no_camera_moment_without_a_face_in_it(streamer, tmp_path):
    source, _ = streamer
    plan = EditPlan("clean", [[0, 4]], cam=[1.0, 2.6])
    empty = FacecamRegion(0, 0, 320, 180, "top-left", 0.9)
    assert edit_renderer._cam_crop(plan, source, 0.0, empty, 600) is None
    assert render_plan(plan, source, str(tmp_path / "o.mp4"), _config(tmp_path), region=empty)


def test_the_short_is_made_when_looking_for_the_face_fails(streamer, tmp_path, monkeypatch):
    def broken(*a):
        raise RuntimeError("no model")
    monkeypatch.setattr(edit_renderer, "face_at", broken)
    plan = EditPlan("clean", [[0, 4]], cam=[1.0, 2.6])
    assert render_plan(plan, streamer[0], str(tmp_path / "o.mp4"), _config(tmp_path), region=streamer[1])
