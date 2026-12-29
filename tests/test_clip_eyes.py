"""Looking at a clip's frames, and what the judge does with what was seen."""

import base64
import io
import subprocess

import pytest
from PIL import Image

from config import Config
from pipeline import clip_eyes, clip_picker
from pipeline.clip_eyes import Seen
from pipeline.exceptions import LLMScoringError
from pipeline.models import ScoredSegment, Segment, Transcript


def _open(picture):
    return Image.open(io.BytesIO(base64.b64decode(picture)))


def _config(**kw):
    return Config(work_dir="/tmp", output_dir="/tmp", llm_model="qwen", vision_model="gemma4:12b", **kw)


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    """Ten seconds of red, then ten of blue."""
    path = str(tmp_path_factory.mktemp("eyes") / "v.mp4")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=red:s=320x180:d=10:r=10",
                    "-f", "lavfi", "-i", "color=blue:s=320x180:d=10:r=10", "-filter_complex",
                    "[0][1]concat=n=2", "-pix_fmt", "yuv420p", path], check=True)
    return path


def _answering(monkeypatch, answers):
    """Fake models: *answers* maps a name to the word it reads, or an error."""
    asked = []

    def fake(config, prompt, schema, temperature, model, images, longest):
        asked.append(model)
        picture = _open(images[0]).convert("L")
        assert picture.getextrema() == (0, 255)      # there is something to read
        if isinstance(answers[model], Exception):
            raise answers[model]
        return {"word": answers[model]}
    monkeypatch.setattr(clip_eyes, "generate_json", fake)
    return asked


def test_the_llm_looks_itself_when_it_can(monkeypatch):
    asked = _answering(monkeypatch, {"qwen": " Tractor.", "gemma4:12b": "TRACTOR"})
    assert clip_eyes.seeing_model(_config()) == "qwen"
    assert asked == ["qwen"]


@pytest.mark.parametrize("blind", ["", "hello", LLMScoringError("no image input")])
def test_a_blind_llm_gets_help_from_the_other_model(monkeypatch, blind):
    _answering(monkeypatch, {"qwen": blind, "gemma4:12b": "TRACTOR"})
    assert clip_eyes.seeing_model(_config()) == "gemma4:12b"


def test_no_model_can_see(monkeypatch, caplog):
    _answering(monkeypatch, {"qwen": "", "gemma4:12b": LLMScoringError("not found")})
    assert clip_eyes.seeing_model(_config()) == ""
    assert "ollama pull gemma4:12b" in caplog.text


def test_frame_times_cover_the_cut_and_the_peak():
    times = clip_eyes.frame_times(100, 130, 120, 600)
    assert times == sorted(times) and len(times) <= clip_eyes.MAX_FRAMES
    assert times[0] == 92 and times[-1] == 145 and {119, 120.5, 122} <= set(times)
    assert all(b - a >= clip_eyes.MIN_GAP for a, b in zip(times, times[1:]))
    short = clip_eyes.frame_times(0, 15, 14.5, 15)      # nothing before or after the video
    assert short[0] == 0 and short[-1] <= 14.9
    assert clip_eyes.frame_times(0, 0, None, 0) == []


def test_look_matches_answers_to_frames(monkeypatch, video):
    def fake(config, prompt, schema, temperature, model, images, longest):
        colours = [_open(i).getpixel((160, 90)) for i in images]
        return {"pictures": ["red" if c[0] > c[2] else "blue" for c in colours]}
    monkeypatch.setattr(clip_eyes, "generate_json", fake)
    seen = clip_eyes.look(_config(), "qwen", video, 5, 15, 12, 20)
    assert all((s.text == "red") == (s.time < 10) for s in seen) and {s.text for s in seen} == {"red", "blue"}

    monkeypatch.setattr(clip_eyes, "generate_json", lambda *a, **k: {"pictures": ["only one"]})
    with pytest.raises(LLMScoringError):
        clip_eyes.look(_config(), "qwen", video, 5, 15, 12, 20)
    assert clip_eyes.look(_config(), "qwen", "/no/such/video.mp4", 5, 15, 12, 20) == []


def _pick(monkeypatch, video_path, payoff=2, look=None):
    lines = [Segment(t, t + 4, f"Line number {t} is said here.") for t in range(0, 120, 5)]
    prompts, shown = [], []

    def judge(config, prompt, schema):
        prompts.append(prompt)
        return {"reason": "ok", "hook": 7, "standalone": 7, "payoff": payoff, "ending": 7,
                "first_line": 0, "last_line": 0, "teaser_line": 0, "key_words": []}
    monkeypatch.setattr(clip_picker, "generate_json", judge)
    monkeypatch.setattr(clip_picker, "write_text",
                        lambda *a: shown.append(a[-1]) or clip_picker_text())
    monkeypatch.setattr(clip_eyes, "seeing_model", lambda config, *a: "qwen")
    monkeypatch.setattr(clip_eyes, "look", look or (
        lambda config, model, path, start, end, peak, duration, game:
        [Seen(start - 3, "a hallway"), Seen(peak, "a man with a knife appears")]))
    scored = [ScoredSegment(segment=s, text_score=0, audio_score=0, llm_score=0, clip_score=0.9 if s.start == 20 else
                            0.8 if s.start == 90 else 0.1) for s in lines]
    clips = clip_picker.pick_clips(_config(llm_enabled=True, top_n_clips=2), scored,
                                   Transcript(segments=lines), 120, None, video_path=video_path)
    return clips, prompts, shown


def clip_picker_text():
    from pipeline.clip_writer import ClipText
    return ClipText(title="t")


def test_judge_and_writer_get_what_was_seen(monkeypatch):
    clips, prompts, shown = _pick(monkeypatch, "v.mp4", payoff=8)
    assert len(clips) == 2
    assert all("on screen: a man with a knife appears" in p and "on screen: a hallway" in p for p in prompts)
    assert all("a man with a knife appears]  (loudest moment)" in p for p in prompts)
    assert all(len(s) == 1 and "knife" in s[0] for s in shown)      # the hallway is before the cut


def test_nothing_happening_only_counts_for_a_judge_that_can_see(monkeypatch):
    assert len(_pick(monkeypatch, "v.mp4")[0]) == 1      # all weak: just the best one
    clips, prompts, _ = _pick(monkeypatch, "")
    assert len(clips) == 2 and "on screen:" not in prompts[0]


def test_failing_to_look_never_fails_the_job(monkeypatch):
    def look(*args):
        raise LLMScoringError("broken")
    clips, prompts, shown = _pick(monkeypatch, "v.mp4", look=look)
    assert len(clips) == 2 and "on screen:" not in prompts[0] and shown == [[], []]


def test_a_model_that_gets_stuck_is_asked_again(monkeypatch, video):
    asked = []

    def fake(config, prompt, schema, temperature, model, images, longest):
        asked.append((temperature, longest))
        if len(asked) == 1:
            raise LLMScoringError("The LLM didn't answer with JSON: STATUS: 1_1_1_1_1")
        return {"pictures": ["a hallway"] * len(images)}
    monkeypatch.setattr(clip_eyes, "generate_json", fake)
    seen = clip_eyes.look(_config(), "gemma", video, 5, 15, 12, 20)
    assert seen and all(s.text == "a hallway" for s in seen)
    assert [t for t, _ in asked] == [0.2, 0.7]
    assert all(100 < longest < 1500 for _, longest in asked)      # it can't go on for minutes


def test_the_length_limit_reaches_the_server(monkeypatch):
    from pipeline import llm_client
    sent = []

    class Answer:
        status_code = 200

        def json(self):
            return {"response": "{}"}
    monkeypatch.setattr(llm_client.gpu_turn, "post", lambda url, json, timeout: sent.append(json["options"]) or Answer())
    llm_client.generate_json(_config(), "p", {}, longest=300)
    llm_client.generate_json(_config(), "p", {})
    assert sent[0]["num_predict"] == 300 and "num_predict" not in sent[1]
