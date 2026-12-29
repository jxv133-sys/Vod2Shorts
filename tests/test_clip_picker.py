"""Picking: peaks, tight cuts, and the LLM judge (its HTTP call is faked)."""

import json
import re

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
    """The LLM's answer to both questions: where to cut (0: nowhere) and how good it is."""
    return {"bit": "a bit", "first_line": 0, "last_line": 0, "reason": "ok", "hook": 8, "standalone": 8, "payoff": 8, "ending": 8,
            "key_words": ["word"], **kw}


@pytest.fixture(autouse=True)
def writer(monkeypatch):
    """The LLM's answer to the title step; tests may change it."""
    answer = {"titles": ["a title"], "best_title": 1, "description": "It happens.",
              "hashtags": ["#one", "two"], "hook_captions": ["He lost it all"]}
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
    assert len(seen) == 12  # three candidates per clip wanted, two questions each


def test_llm_chooses_the_cut_before_it_is_rated(tmp_path, monkeypatch):
    transcript = _stream()
    calls = []

    def fake(config, prompt, schema):
        calls.append(prompt)
        if len(calls) == 1:
            # The plain cut's own lines are the ones that start at 0 and end before 25 s
            times = {int(n): float(t) for n, t in re.findall(r"^(\d+)\. \[([+-][\d.]+)s", prompt, re.M)}
            start = min(n for n, t in times.items() if t > -0.5)
            return _answer(first_line=start + 1, last_line=start + 7)
        assert prompt.count("\n>> ") == 7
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
        hook=5, first_line=900, last_line=-4, key_words="oops"))
    writer.update(hook_captions=["one two three four five six seven eight nine"], hashtags=None)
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
    judgement = clip_picker.judge_cut(clip, sentences, Loudness(np.zeros(0)), _config())
    assert judgement.teaser == (pytest.approx(expected) if expected else None)


@pytest.mark.parametrize("line, expected", [
    (3, (20, 21.45)), (1, None),               # before the clip starts
    (0, None), (99, None), (None, None), ("x", None)])
def test_the_line_that_lands_has_to_be_in_the_clip(monkeypatch, line, expected):
    lines = [(5, "we were on the bridge."), (13, "so what did you do?"), (20, "I ate the dog food."), (24, "what?")]
    sentences = split_sentences(transcript_words(_transcript(lines)))
    monkeypatch.setattr(clip_picker, "generate_json", lambda *a: _answer(landing_line=line))
    clip = clip_picker.Clip(13, 26, 0.5, 1, [], peak=24)
    judgement = clip_picker.judge_cut(clip, sentences, Loudness(np.zeros(0)), _config())
    assert judgement.landing == (pytest.approx(expected) if expected else None)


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

    def fake(config, said, why, video_title, used, game, shown):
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


def _cat_story():
    """A real miss: shouting, then a story told in a normal voice right after it."""
    lines = [(76, "Yes, oh, we're playing Warhog."), (79, "We get to have fun."), (82, "Oh my lord."),
             (84.5, "It's not just Architect for the 18th time in a row."),
             (88, "Holy shit mom mom get the camera mom we got a plane."),
             (92, "My cat sat today over my toilet."), (94.2, "People are all sitting on the toilet."),
             (96.6, "You have your door open to let your cat in while she's sitting on the toilet."),
             (101, "That's weird man."), (110, "Anyway next round is starting now.")]
    words = []
    for i, (start, text) in enumerate(lines):
        parts = text.split()
        # Talking goes straight on into the next line, but for the long pause after the story
        end = min(start + 4, lines[i + 1][0] - 0.1) if i + 1 < len(lines) else start + 3
        step = (end - start) / len(parts)
        words += [WordTimestamp(p, start + j * step, start + (j + 1) * step) for j, p in enumerate(parts)]
    return Transcript([Segment(76, 114, " ".join(w.word for w in words), words=words)])


def _loud(peak, seconds=200):
    levels = np.full(seconds * 10, 0.3)
    levels[int(peak * 10) - 5:int(peak * 10) + 5] = 1.0
    return Loudness(levels)


def test_a_normal_voice_after_a_shout_is_not_the_end():
    sentences = split_sentences(transcript_words(_cat_story()))
    _, end = clip_picker.cut_around(89.0, sentences, _loud(89), _config(min_clip_duration=15.0), 200)
    assert end > 100  # not at "over my toilet"


def test_the_llms_cut_may_leave_the_loud_moment_and_a_fair_score_out(monkeypatch):
    """Hook 6 used to be too good to move, and a story after the shout was refused."""
    transcript = _cat_story()
    texts = [s.text for s in split_sentences(transcript_words(transcript))]
    first = next(i for i, t in enumerate(texts) if t.startswith("My cat")) + 1
    last = next(i for i, t in enumerate(texts) if t.startswith("That's weird")) + 1
    calls = []

    def fake(config, prompt, schema):
        calls.append(prompt)
        return _answer(hook=6, first_line=first, last_line=last)
    monkeypatch.setattr(clip_picker, "generate_json", fake)
    monkeypatch.setattr(clip_picker, "CANDIDATES_PER_CLIP", 1)
    monkeypatch.setattr(clip_picker.Loudness, "from_wav", classmethod(lambda cls, p: _loud(89)))
    scored = [ScoredSegment(Segment(86, 96, "x"), 0.5, 0.5, 0.0, 0.9)]
    [clip] = pick_clips(_config(top_n=1, llm_enabled=True), scored, transcript, 200, None)
    assert len(calls) == 2
    assert clip.end > 104 and clip.start >= 84        # grown back by two lines to be long enough
    assert clip.start <= clip.peak <= clip.end


def test_speech_without_punctuation_splits_at_its_longest_pause():
    words = [WordTimestamp(f"w{i}", i * 0.5 + (0.3 if i >= 9 else 0), i * 0.5 + 0.45 + (0.3 if i >= 9 else 0))
             for i in range(24)]
    sentences = split_sentences(words)
    assert sentences[0].text.split()[-1] == "w8"
    assert " ".join(s.text for s in sentences).split() == [w.word for w in words]


# hook, standalone, payoff, ending of every candidate of a real 44-minute stream, of which
# only the goodbye (the loudest of them) was kept
REAL = [(2, 2, 3, 4), (2, 2, 3, 4), (2, 2, 3, 2), (2, 3, 2, 4), (2, 1, 1, 2), (3, 4, 6, 5), (2, 2, 3, 2),
        (3, 2, 4, 4), (2, 2, 3, 4), (2, 1, 3, 4), (2, 3, 4, 5), (2, 2, 2, 3), (2, 2, 3, 2), (2, 1, 2, 2),
        (4, 3, 6, 2), (4, 3, 5, 2), (4, 3, 6, 4), (3, 2, 4, 2), (3, 4, 6, 8), (2, 2, 3, 4), (2, 2, 3, 2),
        (2, 2, 3, 4), (2, 2, 2, 3)]


def _pick_real(monkeypatch, verdicts):
    from pipeline.models import ClipJudgement
    transcript = _transcript([(i * 60, f"moment{i} number {i} is this one here.")
                              for i in range(len(verdicts))])
    monkeypatch.setattr(clip_picker, "_dedup_by_transcript", lambda clips, *a: clips)
    monkeypatch.setattr(clip_picker, "judge_cut", lambda clip, *a:
                        ClipJudgement(*verdicts[int(clip.peak // 60)]))
    monkeypatch.setattr(clip_picker, "choose_cut", lambda *a: None)
    scored = _scored(transcript, {i: 1.248 if i == 3 else 0.4 for i in range(len(verdicts))})
    return [int(c.peak // 60) for c in pick_clips(_config(top_n=10, llm_enabled=True), scored, transcript,
                                                  60 * len(verdicts), None)]


def test_clips_with_a_payoff_survive_a_strict_judge(monkeypatch):
    assert _pick_real(monkeypatch, REAL) == [18, 5, 16, 14, 15]


def test_when_nothing_is_good_the_judge_chooses_not_the_loudness(monkeypatch):
    assert _pick_real(monkeypatch, [(2, 2, 2, 2), (2, 2, 3, 6), (2, 2, 2, 2), (2, 3, 2, 2)]) == [1]


def test_silence_that_editing_cuts_out_does_not_make_a_cut_too_long(monkeypatch):
    sentences = [clip_picker.Sentence(0, 10, "It starts here."), clip_picker.Sentence(70, 85, "And it ends here.")]
    prompts = []

    def judge(config, prompt, schema):
        prompts.append(prompt)
        return _answer(first_line=1, last_line=2)
    monkeypatch.setattr(clip_picker, "generate_json", judge)
    near = clip_picker.Clip(20, 85.5, 0.9, 1, [], peak=80)     # close enough to see both lines
    quiet, loud = _loud(80), clip_picker.Loudness(np.ones(2000))
    assert clip_picker.choose_cut(near, sentences, quiet, _config()) == (0, 85)
    assert clip_picker.choose_cut(near, sentences, loud, _config()) is None
    off = _config()
    off.edit_style = "off"
    assert clip_picker.choose_cut(near, sentences, quiet, off) is None
    assert "ignore gaps" in prompts[0] and "ignore gaps" not in prompts[-1]


def test_a_clip_does_not_stop_while_people_are_still_talking(monkeypatch):
    # A joke at 40 s, four quick replies, then a long pause and another subject
    lines = [(t, f"line {t} is said right here.") for t in (28, 32, 36, 40, 42, 44.5, 47, 49.5)] + [(60, "New subject.")]
    transcript = _transcript(lines)
    sentences = split_sentences(transcript_words(transcript))
    end_of_talk = next(s.end for s in sentences if s.start == 49.5)
    _, end = clip_picker.cut_around(40.5, sentences, _loud(40), _config(), 100)
    assert end == end_of_talk

    # The LLM stops right on the joke: the replies come with it before more setup does
    monkeypatch.setattr(clip_picker, "generate_json",
                        lambda *a: _answer(first_line=2, last_line=4))
    clip = clip_picker.Clip(28, 60.7, 0.9, 1, [], peak=40.5)
    assert clip_picker.choose_cut(clip, sentences, _loud(40), _config(min_clip_duration=15.0)) == (32, end_of_talk)


def test_the_last_word_gets_a_beat_and_the_llm_can_read_on():
    transcript = _transcript([(10, "one two three."), (30, "four five six."), (74, "far away.")])
    words = transcript_words(transcript)
    end = clip_picker._pad(10, words[2].end, words, [w.start for w in words], 100)[1]
    assert end == pytest.approx(words[2].end + 1.5)
    assert clip_picker.SEE_AFTER >= clip_picker.MAX_REACTION * 2


# The ratings of the 24 moments dropped from a real 80-minute stream
STRICT = [(3, 4, 3, 4), (2, 4, 2, 3), (3, 6, 4, 4), (2, 2, 2, 3), (3, 2, 3, 4), (3, 2, 4, 3), (3, 4, 3, 4),
          (3, 4, 4, 3), (2, 3, 4, 3), (2, 4, 3, 3), (2, 2, 3, 4), (2, 1, 2, 2), (2, 3, 2, 3), (3, 4, 4, 3),
          (3, 4, 3, 4), (3, 4, 3, 4), (3, 2, 3, 3), (2, 2, 3, 2), (3, 2, 4, 3), (3, 4, 3, 4), (2, 2, 4, 3),
          (2, 3, 3, 4), (3, 2, 3, 4), (3, 2, 4, 4)]


def test_a_strict_judge_still_leaves_half_of_what_was_asked_for(monkeypatch):
    picked = _pick_real(monkeypatch, STRICT)
    assert len(picked) == 5 and picked[0] == 2 and {7, 13} <= set(picked)     # the best rated ones
    good = [(8, 8, 8, 8)] * 5
    assert sorted(_pick_real(monkeypatch, STRICT + good)) == [24, 25, 26, 27, 28]     # no filler needed


def test_a_short_cut_never_grows_into_the_middle_of_a_sentence(monkeypatch):
    lines = [(0, "So this one time I was"), (4, "going to the shop and"), (8, "it was closed."),
             (12, "Are you a monster?"), (16, "Yes I am a monster."), (20, "Do you pay taxes?"), (40, "Bye.")]
    sentences = split_sentences(transcript_words(_transcript(lines)))
    # Too short by a line or two; the story before it begins at 0, "going to" and "it was" don't
    monkeypatch.setattr(clip_picker, "SENTENCE_PAUSE", 9.0)
    monkeypatch.setattr(clip_picker, "starts_fresh", lambda s, i: i in (0, 3, 4, 5, 6))
    monkeypatch.setattr(clip_picker, "generate_json", lambda *a: _answer(first_line=4, last_line=6))
    clip = clip_picker.Clip(12, 22, 0.9, 1, [], peak=20.5)
    assert clip_picker.choose_cut(clip, sentences, _loud(20), _config(min_clip_duration=12.0))[0] == 0
    # An answer that starts inside the sentence goes back to where it begins
    monkeypatch.setattr(clip_picker, "generate_json", lambda *a: _answer(first_line=2, last_line=6))
    assert clip_picker.choose_cut(clip, sentences, _loud(20), _config(min_clip_duration=12.0))[0] == 0


def test_a_failed_cut_question_keeps_the_plain_cut(monkeypatch):
    transcript = _stream()

    def fake(config, prompt, schema):
        if schema is clip_picker.CUT_SCHEMA:
            raise LLMScoringError("no answer")
        return _answer()
    monkeypatch.setattr(clip_picker, "generate_json", fake)
    clips = pick_clips(_config(llm_enabled=True), _scored(transcript, {24: 0.9}), transcript, 600, None)
    assert len(clips) == 2 and all(c.judgement.hook == 8 for c in clips)


def test_neighbours_may_share_a_few_seconds_but_not_the_bit(monkeypatch):
    from job_report import JobReport
    cuts = {100: (90, 120), 160: (115, 145), 220: (92, 122)}      # 5 s shared, then 28 s
    monkeypatch.setattr(clip_picker, "choose_cut", lambda clip, *a: cuts[clip.peak])
    monkeypatch.setattr(clip_picker, "judge_cut", lambda clip, *a: clip_picker.ClipJudgement(8, 8, 9 if clip.start < 91 else 7, 8))
    monkeypatch.setattr(clip_picker, "_candidates", lambda *a: [
        clip_picker.Clip(p, p + 5, 0.5, 0, [0], peak=float(p)) for p in cuts])
    transcript, report = _stream(), JobReport()
    clips = pick_clips(_config(llm_enabled=True, top_n=5), _scored(transcript, {24: 0.9}), transcript, 600, None,
                       report=report)
    assert sorted(round(c.start) for c in clips) == [90, 115]
    [lost] = [m for m in report.moments if m["result"] == "overlap"]
    assert round(lost["start"]) == 92 and round(lost["better"]) == 90
