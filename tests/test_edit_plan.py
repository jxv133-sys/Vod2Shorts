"""Edit decisions: jump cuts, cold opens, zooms and caption timing."""

import numpy as np
import pytest

from pipeline.clip_picker import Loudness
from pipeline.edit_captions import build_ass
from pipeline.edit_plan import EditPlan, build_plan
from pipeline.models import Clip, ClipJudgement, WordTimestamp


def _words(*spans):
    """(start, text) → words 0.3 s apart."""
    return [WordTimestamp(w, start + i * 0.3, start + i * 0.3 + 0.25)
            for start, text in spans for i, w in enumerate(text.split())]


def _loud(*spans, seconds=120):
    levels = np.full(seconds * 10, 0.05)
    for a, b, level in spans:
        levels[int(a * 10):int(b * 10)] = level
    return Loudness(levels)


def _judged(hook=9, **kw):
    return ClipJudgement(hook, 8, 8, 8, **kw)


# Speech at 10-13, 16-19, 20-23, 30-33; the peak is at 30.5
WORDS = _words((10, "a b c d e f g h i j"), (16, "a b c d e f g h i j"),
               (20, "a b c d e f g h i j"), (30, "no way he did it oh my god that's wild"))


def _clip(**kw):
    return Clip(10, 34, 0.9, 1, [], peak=30.5, **kw)


def test_quiet_pauses_are_cut_but_not_the_one_before_the_peak():
    plan = build_plan(_clip(judgement=_judged()), WORDS, _loud((30, 32, 1.0)), "clean")
    assert not plan.teaser
    assert len(plan.ranges) == 3  # the pauses at 13-16 and 19-20
    assert plan.ranges[0] == pytest.approx([10, 13.1])
    assert plan.ranges[-1] == pytest.approx([19.85, 34])  # 23-30 leads into the peak
    assert plan.duration < 24


def test_loud_pauses_stay():
    plan = build_plan(_clip(judgement=_judged()), WORDS, _loud((13, 16, 0.7), (30, 32, 1.0)), "clean")
    assert len(plan.ranges) == 2


def test_cold_open_only_for_slow_starts():
    slow = build_plan(_clip(judgement=_judged(hook=5)), WORDS, _loud((30, 32, 1.0)), "clean")
    assert slow.teaser and slow.sounds[0][0] == "whoosh"
    a, b = slow.ranges[0]
    assert 1.0 <= b - a <= 2.5 and a < 30.5 < b + 0.1
    assert slow.flash == pytest.approx(b - a)
    early = Clip(28, 45, 0.9, 1, [], peak=30.5, judgement=_judged(hook=5))
    assert not build_plan(early, WORDS, _loud(), "clean").teaser


def test_styles():
    loud = _loud((30, 32, 1.0))
    off = build_plan(_clip(judgement=_judged(hook=2, hook_caption="Hi")), WORDS, loud, "off")
    assert off.ranges == [[10, 34]] and not off.zooms and not off.sounds and not off.hook_caption
    assert off.captions
    hype = build_plan(_clip(judgement=_judged()), WORDS, loud, "hype")
    assert hype.shakes and ["boom"] == [s[0] for s in hype.sounds]
    assert not build_plan(_clip(judgement=_judged()), WORDS, loud, "clean").shakes
    with pytest.raises(ValueError):
        build_plan(_clip(), WORDS, loud, "wild")


@pytest.mark.parametrize("hook", [3, 9])
def test_zoom_and_captions_follow_the_cuts(hook):
    plan = build_plan(_clip(judgement=_judged(hook=hook, key_words=["WILD"])), WORDS,
                      _loud((30, 32, 0.75)), "clean")
    words = [w for g in plan.captions for w in g]
    assert all(0 <= w.start < w.end <= plan.duration + 0.03 for w in words)
    assert [w.start for w in words] == sorted(w.start for w in words)
    assert {w.text for w in words if w.key} == {"wild"}
    # "no" starts at 30.0, half a second before the peak
    no = [w for w in words if w.text == "no"][-1]
    assert [z for z in plan.zooms if z[2] == 1.12][0][0] == pytest.approx(no.start + 0.35, abs=0.02)
    assert all(len(g) <= 3 for g in plan.captions)


def test_short_clip_is_not_shrunk_and_silent_clip_works():
    clip = Clip(10, 23, 0.9, 1, [], peak=21, judgement=_judged())
    assert build_plan(clip, WORDS, _loud(), "clean").duration >= 12
    empty = build_plan(Clip(0, 20, 0.5, 1, []), [], Loudness(np.zeros(0)), "hype")
    assert empty.captions == [] and empty.duration > 20


def test_plan_survives_json():
    import json
    plan = build_plan(_clip(judgement=_judged(hook=4, hook_caption="Watch this")), WORDS, _loud(), "hype")
    assert EditPlan.from_dict(json.loads(json.dumps(plan.to_dict()))) == plan


def test_ass_escapes_and_places_text():
    words = _words((10, "{\\pos(0,0)} fine"))
    clip = Clip(10, 25, 0.9, 1, [], peak=12, judgement=_judged(hook_caption="So {bad} idea"))
    text = build_ass(build_plan(clip, words, _loud(), "clean"), facecam=True)
    assert r"\{\\POS(0,0)\}" in text and r"\{BAD\}" in text
    assert r"\pos(540,760)" in text
