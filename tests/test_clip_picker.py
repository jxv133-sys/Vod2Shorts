"""Picking: peaks, tight cuts, and the LLM judge (its HTTP call is faked)."""

import json

import numpy as np
import pytest
import scipy.io.wavfile

from clip_text import clean_hashtags, clean_title, text_fields
from config import Config
from pipeline import clip_picker, clip_writer, llm_client
from pipeline.clip_picker import Loudness, opener_strength, pick_clips, split_sentences, transcript_words
from pipeline.exceptions import LLMScoringError
from pipeline.models import ScoredSegment, Segment, Transcript, WordTimestamp

RATE = 8000


def _transcript(lines):
    """[(start, text)] → one segment each, words 0.3 s apart."""
    segments = []
    for start, text in lines:
        words = [WordTimestamp(w, start + i * 0.3, start + i * 0.3 + 0.25)
                 for i, w in enumerate(text.split())]
        segments.append(Segment(start, words[-1].end, text, words))
    return Transcript(segments)


def _stream(minutes=10):
    """A sentence with its own words every 4 s."""
    return _transcript([(t, " ".join(f"word{t}x{i}" for i in range(8)) + ".")
                        for t in range(2, minutes * 60, 4)])


def _wav(path, seconds, loud_at):
    audio = np.random.default_rng(0).normal(0, 200, seconds * RATE)
    for t in loud_at:
        audio[int(t * RATE):int((t + 1.0) * RATE)] *= 40
    scipy.io.wavfile.write(path, RATE, audio.clip(-32000, 32000).astype(np.int16))
    return str(path)


def _scored(transcript, best):
    return [ScoredSegment(s, 0.5, 0.5, 0.0, best.get(i, 0.1))
            for i, s in enumerate(transcript.segments)]


def _config(**kw):
    cfg = Config(work_dir="/tmp", output_dir="/tmp", top_n_clips=kw.pop("top_n", 2))
    for k, v in kw.items():
        setattr(cfg, k, v)
    return cfg


def _answer(**kw):
    return {"reason": "ok", "hook": 8, "standalone": 8, "payoff": 8, "ending": 8,
            "better_first_line": 0, "better_last_line": 0, "key_words": ["word"], **kw}


@pytest.fixture(autouse=True)
def writer(monkeypatch):
    """The LLM's answer to the title step; tests may change it."""
    answer = {"titles": ["a title"], "best_title": 1, "description": "It happens.",
              "hashtags": ["#one", "two"], "hook_caption": "He lost it all"}
    monkeypatch.setattr(clip_writer, "generate_json", lambda *a: answer)
    return answer


def test_clips_are_short_and_contain_the_loud_moment(tmp_path):
    transcript = _stream()
    wav = _wav(tmp_path / "a.wav", 600, [100, 400])
    clips = pick_clips(_config(), _scored(transcript, {24: 0.9, 99: 0.8}), transcript, 600, wav)
    assert len(clips) == 2
    assert [c.rank for c in clips] == [1, 2]
    for clip, loud in zip(clips, (100, 400)):
        assert 15 <= clip.end - clip.start <= 46
        assert clip.start < loud < clip.end
        assert abs(clip.peak - loud) < 1.5
        # ends soon after the reaction, not half a minute later
        assert clip.end - loud < 14


def test_cut_starts_on_a_word_and_never_inside_one(tmp_path):
    transcript = _stream()
    words = transcript_words(transcript)
    clips = pick_clips(_config(), _scored(transcript, {24: 0.9}), transcript, 600,
                       _wav(tmp_path / "a.wav", 600, [100]))
    for clip in clips:
        assert not any(w.start + 0.01 < clip.start < w.end - 0.01 for w in words)
        assert not any(w.start + 0.01 < clip.end < w.end - 0.01 for w in words)


def test_start_prefers_a_strong_line_over_filler():
    assert opener_strength("What is that thing doing here?") > opener_strength("Um so yeah like that")
    lines = [(80, "um so anyway yeah like whatever that was"), (84, "why is he holding my entire house hostage?"),
             (88, "and then he just walked over there slowly"), (92, "oh no no no he did it right now!"),
             (97, "that was the worst thing ever honestly.")]
    transcript = _transcript(lines)
    start, _ = clip_picker.cut_around(93.0, split_sentences(transcript_words(transcript)),
                                      Loudness(np.zeros(0)), _config(min_clip_duration=10.0), 300)
    assert start == 84


def test_short_video_and_no_speech(tmp_path):
    wav = _wav(tmp_path / "a.wav", 12, [6])
    transcript = _transcript([(1, "hello there my friends."), (6, "oh wow!")])
    [clip] = pick_clips(_config(), _scored(transcript, {1: 0.9}), transcript, 12, wav)
    assert 0 <= clip.start < clip.end <= 12
    silent = Transcript([Segment(0, 30, ""), Segment(30, 60, "")])
    clips = pick_clips(_config(top_n=1), _scored(silent, {1: 0.9}), silent, 60, None)
    assert len(clips) == 1 and clips[0].end - clips[0].start >= 14


def test_llm_text_is_used_and_weak_clips_are_dropped(tmp_path, monkeypatch):
    transcript = _stream()
    seen = []

    def fake(config, prompt, schema):
        seen.append(prompt)
        return _answer(hook=2) if "word98x0" in prompt else _answer()
    monkeypatch.setattr(clip_picker, "generate_json", fake)
    clips = pick_clips(_config(llm_enabled=True), _scored(transcript, {24: 0.9, 99: 0.5}),
                       transcript, 600, _wav(tmp_path / "a.wav", 600, [100, 400]))
    assert all(not (c.start < 100 < c.end) for c in clips)
    assert clips[0].judgement.hashtags == ["#one", "#two"]
    assert clips[0].judgement.hook_caption == "He lost it all"
    assert len(seen) == 6  # three candidates per clip wanted


def test_llm_may_move_a_weak_cut_once(tmp_path, monkeypatch):
    transcript = _stream()
    calls = []

    def fake(config, prompt, schema):
        calls.append(prompt)
        if len(calls) == 1:
            marked = [int(l[2:].split(".")[0]) for l in prompt.splitlines() if l.startswith(">>")]
            return _answer(hook=3, better_first_line=marked[0] + 1, better_last_line=marked[-1] + 1)
        return _answer(hook=9)
    monkeypatch.setattr(clip_picker, "generate_json", fake)
    monkeypatch.setattr(clip_picker, "CANDIDATES_PER_CLIP", 1)
    scored, wav = _scored(transcript, {24: 0.9}), _wav(tmp_path / "a.wav", 600, [100])
    [plain] = pick_clips(_config(top_n=1), scored, transcript, 600, wav)
    [moved] = pick_clips(_config(top_n=1, llm_enabled=True), scored, transcript, 600, wav)
    assert len(calls) == 2
    assert 3 < moved.start - plain.start < 5
    assert moved.judgement.hook == 9


def test_all_weak_still_returns_the_best_one(tmp_path, monkeypatch):
    transcript = _stream()
    monkeypatch.setattr(clip_picker, "generate_json", lambda *a: _answer(hook=1, standalone=1))
    clips = pick_clips(_config(llm_enabled=True), _scored(transcript, {24: 0.9}), transcript, 600, None)
    assert len(clips) == 1


def test_llm_down_falls_back_to_the_plain_cut(monkeypatch):
    transcript = _stream()

    def down(*a):
        raise LLMScoringError("down")
    monkeypatch.setattr(clip_picker, "generate_json", down)
    clips = pick_clips(_config(llm_enabled=True), _scored(transcript, {24: 0.9}), transcript, 600, None)
    assert len(clips) == 2 and clips[0].judgement is None


def test_nonsense_line_numbers_and_captions_are_ignored(monkeypatch, writer):
    transcript = _stream()
    monkeypatch.setattr(clip_picker, "generate_json", lambda *a: _answer(
        hook=5, better_first_line=900, better_last_line=-4, key_words="oops"))
    writer.update(hook_caption="one two three four five six seven eight nine", hashtags=None)
    clips = pick_clips(_config(llm_enabled=True), _scored(transcript, {24: 0.9}), transcript, 600, None)
    assert clips[0].judgement.hook_caption == ""
    assert clips[0].judgement.key_words == [] and clips[0].judgement.hashtags == []


class _Response:
    def __init__(self, status, text):
        self.status_code, self.text = status, text

    def json(self):
        return {"response": self.text}


def test_generate_json_reads_fenced_and_reasoned_answers(monkeypatch):
    sent = []
    answers = [_Response(400, "no think"), _Response(200, '<think>{hm}</think>```json\n{"a": 1}\n```')]

    def post(url, json, timeout):
        sent.append(dict(json))
        return answers.pop(0)
    monkeypatch.setattr(llm_client.requests, "post", post)
    assert llm_client.generate_json(_config(), "p", {"type": "object"}) == {"a": 1}
    assert sent[0]["think"] is False and "think" not in sent[1]


@pytest.mark.parametrize("text", ["", "no", "{broken", '{"a": }'])
def test_generate_json_rejects_non_json(monkeypatch, text):
    monkeypatch.setattr(llm_client.requests, "post", lambda *a, **k: _Response(200, text))
    with pytest.raises(LLMScoringError):
        llm_client.generate_json(_config(), "p", {})


def test_clean_hashtags():
    assert clean_hashtags("shorts, #Valorant #valorant c++ #a#b") == ["#shorts", "#Valorant", "#c", "#a", "#b"]
    assert clean_hashtags(["#big win!", ""]) == ["#bigwin"]
    assert len(clean_hashtags(" ".join(f"t{i}" for i in range(40)))) == 15
    assert clean_hashtags("日本 #été") == ["#日本", "#été"]


def test_text_defaults():
    assert text_fields({}, "My VOD") == {"title": "My VOD", "description": "", "hashtags": ["#shorts"]}
    assert text_fields({"title": "T", "hashtags": []})["hashtags"] == []
    assert clean_title(" a\n<b> " + "x" * 200).startswith("a b xxx") and len(clean_title("x" * 200)) == 100


@pytest.mark.parametrize("line, expected", [
    (2, (13, 14.75)),      # a whole sentence
    (4, None),             # cut off: "No no I dont bla-"
    (5, None),             # carries on the line before it
    (6, None),             # too short to mean anything
    (0, None), (99, None), (-1, None), (None, None), ("x", None)])
def test_teaser_is_a_whole_line_or_nothing(monkeypatch, line, expected):
    lines = [(10, "we were on the bridge."), (13, "this button deletes the whole base."),
             (20, "I mean I like it."), (23, "No no I dont bla-"), (25.2, "ming anyone for this."),
             (28, "Oh no."), (31, "and that was the end of it.")]
    sentences = split_sentences(transcript_words(_transcript(lines)))
    assert len(sentences) == len(lines)
    monkeypatch.setattr(clip_picker, "generate_json", lambda *a: _answer(teaser_line=line))
    clip = clip_picker.Clip(10, 33, 0.5, 1, [], peak=28)
    judgement, _ = clip_picker.judge_cut(clip, sentences, Loudness(np.zeros(0)), _config())
    assert judgement.teaser == (pytest.approx(expected) if expected else None)


def test_start_avoids_the_middle_of_a_sentence():
    lines = [(81.2, "we should go and look at"), (84, "what he keeps in there honestly."),
             (88, "he walked over there slowly."), (95, "oh no no no he did it right now!"),
             (99, "that was the worst thing ever honestly.")]
    start, _ = clip_picker.cut_around(96.0, split_sentences(transcript_words(_transcript(lines))),
                                      Loudness(np.zeros(0)), _config(min_clip_duration=10.0), 300)
    assert start != 84


def test_titles_know_the_video_and_the_titles_before_them(tmp_path, monkeypatch):
    """Only for the chosen clips; a failed answer is asked for once more, then left out."""
    transcript = _stream()
    seen = []

    def fake(config, said, why, video_title, used):
        seen.append((video_title, list(used)))
        if len(seen) in (2, 4, 5):
            raise LLMScoringError("down")
        return clip_writer.ClipText(title=f"title {len(seen)}")
    monkeypatch.setattr(clip_picker, "generate_json", lambda *a: _answer())
    monkeypatch.setattr(clip_picker, "write_text", fake)
    clips = pick_clips(_config(top_n=3, llm_enabled=True), _scored(transcript, {24: 0.9, 60: 0.8, 99: 0.7}),
                       transcript, 600, _wav(tmp_path / "a.wav", 600, [100, 240, 400]), video_title="My VOD")
    assert seen == [("My VOD", []), ("My VOD", ["title 1"]), ("My VOD", ["title 1"]),
                    ("My VOD", ["title 1", "title 3"]), ("My VOD", ["title 1", "title 3"])]
    assert [c.judgement.title for c in clips] == ["title 1", "title 3", ""]
