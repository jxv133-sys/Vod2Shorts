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


def test_quiet_pauses_are_cut_and_the_one_before_the_peak_keeps_its_suspense():
    plan = build_plan(_clip(judgement=_judged()), WORDS, _loud((30, 32, 1.0)), "clean")
    assert not plan.teaser
    assert len(plan.ranges) == 4  # the pauses at 13-16, 19-20 and most of 23-30
    assert plan.ranges[0] == pytest.approx([10, 13.1])
    assert plan.ranges[2:] == [pytest.approx([19.85, 23.1]), pytest.approx([27, 34])]
    assert plan.duration < 24


def test_a_silent_run_up_never_makes_the_clip_too_short():
    words = _words((10, "here we go."), (24.5, "aah!"))
    clip = Clip(10, 30, 0.9, 1, [], peak=24)
    plan = build_plan(clip, words, _loud((24, 25, 1.0)), "clean")
    assert plan.ranges[-1] == pytest.approx([21, 30])     # three seconds before the scare
    assert plan.duration == pytest.approx(16)
    # Something is happening in it: leave it alone
    busy = build_plan(clip, words, _loud((18, 19, 0.7), (24, 25, 1.0)), "clean")
    assert len(busy.ranges) == 1


def test_a_scare_without_a_word_after_it_loses_its_long_walk_too():
    words = _words((10, "that is a warning"))
    clip = Clip(10, 36, 0.9, 1, [], peak=24)
    plan = build_plan(clip, words, _loud((24, 26, 1.0)), "clean")
    assert plan.ranges == [pytest.approx([10, 11.3]), pytest.approx([21, 36])]
    # The scare first, then silence: nothing leads up to anything
    after = Clip(10, 30, 0.9, 1, [], peak=11)
    assert len(build_plan(after, words, _loud((11, 12, 1.0)), "clean").ranges) == 1


def test_loud_pauses_stay():
    plan = build_plan(_clip(judgement=_judged()), WORDS, _loud((13, 16, 0.7), (24, 25, 0.7), (30, 32, 1.0)), "clean")
    assert len(plan.ranges) == 2


def test_cold_open_only_for_slow_starts():
    line = (20.0, 22.95)
    slow = build_plan(_clip(judgement=_judged(hook=5, teaser=line)), WORDS, _loud((30, 32, 1.0)), "clean")
    assert slow.teaser and slow.sounds[0][0] == "whoosh"
    assert slow.ranges[0] == pytest.approx([19.9, 23.25])  # the whole line and a breath
    assert slow.flash == pytest.approx(3.35)
    strong = _clip(judgement=_judged(hook=9, teaser=line))
    assert not build_plan(strong, WORDS, _loud(), "clean").teaser
    early = Clip(17, 45, 0.9, 1, [], peak=30.5, judgement=_judged(hook=5, teaser=line))
    assert not build_plan(early, WORDS, _loud(), "clean").teaser


def test_no_cold_open_without_a_line_that_works():
    """It used to be whatever was said around the loudest moment."""
    assert not build_plan(_clip(judgement=_judged(hook=2)), WORDS, _loud((30, 32, 1.0)), "clean").teaser
    assert not build_plan(_clip(), WORDS, _loud((30, 32, 1.0)), "hype").teaser


def test_teaser_never_takes_in_a_neighbouring_word():
    words = _words((10, "a b c"), (20, "x y z this is the line. w v"))
    clip = Clip(10, 34, 0.9, 1, [], peak=30, judgement=_judged(hook=3, teaser=(20.9, 22.05)))
    a, b = build_plan(clip, words, _loud(), "clean").ranges[0]
    assert (a, b) == pytest.approx((20.85, 22.1))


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
    plan = build_plan(_clip(judgement=_judged(hook=hook, key_words=["WILD"], teaser=(20.0, 22.95))), WORDS,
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
    assert empty.captions == [] and empty.duration == 20


def test_plan_survives_json():
    import json
    plan = build_plan(_clip(judgement=_judged(hook=4, hook_caption="Watch this", teaser=(20.0, 22.95))), WORDS, _loud(), "hype")
    assert EditPlan.from_dict(json.loads(json.dumps(plan.to_dict()))) == plan


def test_ass_escapes_and_places_text():
    words = _words((10, "{\\pos(0,0)} fine"))
    clip = Clip(10, 25, 0.9, 1, [], peak=12, judgement=_judged(hook_caption="So {bad} idea"))
    text = build_ass(build_plan(clip, words, _loud(), "clean"), facecam=True)
    assert r"\{\\POS(0,0)\}" in text and r"\{BAD\}" in text
    assert r"\pos(540,760)" in text
