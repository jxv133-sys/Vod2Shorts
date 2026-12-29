"""Decide how a clip is edited: jump cuts, intro, zooms, sounds, captions.

A plan is plain data, so it can be saved with the clip and rendered again.
Times in ``ranges`` are source seconds; everything else is output seconds.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from pipeline.clip_picker import Loudness
from pipeline.models import Clip, WordTimestamp

EDIT_STYLES = ("off", "clean", "hype")

MIN_PAUSE = 0.6            # pauses longer than this are shortened
KEEP_PAUSE = 0.15          # ...to this much on each side
QUIET = 0.35               # louder than this isn't dead air (laughs, gameplay)
PEAK_HOLD = 1.0            # keep the beat right before the peak
SUSPENSE = 3.0             # seconds kept of a long silence that leads up to the peak
MAX_JUMP_CUTS = 12
MIN_LENGTH = 16.0          # jump cuts never shrink a clip below this
TEASER_MIN_LEAD = 5.0      # a cold open needs at least this much setup
STRONG_HOOK = 7            # hook score that needs no cold open
ZOOM = 1.12
PUNCH_ZOOM = 1.5           # seconds at the end of the punchline that are zoomed in on
PUNCH_HOLD = 0.4           # ...and how long the zoom stays after the last word
PUNCH_BEAT = 1.0           # seconds kept of the silence after it
CAM_LENGTH = 1.6           # how long the camera stays large on a reaction
CAM_WAIT = 4.0             # a reaction comes within this long after the punchline
REACTION = 0.5             # as loud as this is a reaction
CAPTION_WORDS = 3
HOOK_CAPTION_SECONDS = 2.5


@dataclass
class CaptionWord:
    text: str
    start: float
    end: float
    key: bool = False


@dataclass
class EditPlan:
    style: str
    ranges: list[list[float]]                 # [source start, source end], in play order
    teaser: bool = False                      # the first range is a cold open
    zooms: list[list[float]] = field(default_factory=list)   # [start, end, scale]
    shakes: list[list[float]] = field(default_factory=list)  # [start, end]
    sounds: list[list] = field(default_factory=list)         # [name, time]
    flash: float | None = None
    cam: list[float] | None = None            # [start, end] of the camera shown large
    hook_caption: str = ""
    captions: list[list[CaptionWord]] = field(default_factory=list)

    @property
    def duration(self) -> float:
        return sum(b - a for a, b in self.ranges)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "EditPlan":
        data = dict(data)
        data["captions"] = [[CaptionWord(**w) for w in g] for g in data.get("captions", [])]
        return cls(**data)


def _jump_cuts(clip: Clip, words: list[WordTimestamp], loudness: Loudness,
               peak: float, landing: float | None = None) -> list[list[float]]:
    """The clip's source ranges with quiet pauses taken out.

    The punchline ends at *landing*: a beat of the pause after it stays.
    """
    if not words:
        return [[clip.start, clip.end]]
    pauses = []
    # Overlapping word times happen; track how far speech has reached
    reached = words[0].end
    # The clip's end closes the last silence: a scare often has no word after it
    ends = [(word.start, word.end) for word in words[1:]] + [(clip.end, clip.end)]
    for start, end in ends:
        gap = start - reached
        a, b = reached + KEEP_PAUSE, start - KEEP_PAUSE
        if landing is not None and abs(reached - landing) < 0.1:
            a = reached + PUNCH_BEAT
        # Peak silence matters: the held breath before it is the tension, but three
        # seconds of that is plenty
        if reached - 0.5 <= peak and start >= peak - PEAK_HOLD:
            b = min(start, peak) - SUSPENSE
            # Not worth a visible jump for less than a second, and never too short a clip
            a = max(a, b - (clip.end - clip.start - MIN_LENGTH))
            if b - a < 1.0:
                b = a
        elif start == clip.end:
            b = a      # after the peak: the reaction, which the cut already ends on time
        if gap > MIN_PAUSE and b > a:
            loudest = loudness.peaks(a, b, 1, 1.0)
            if not loudest or loudest[0][1] < QUIET:
                pauses.append((a, b))
        reached = max(reached, end)
    pauses = sorted(sorted(pauses, key=lambda p: p[0] - p[1])[:MAX_JUMP_CUTS])
    ranges, cursor, length = [], clip.start, clip.end - clip.start
    for a, b in pauses:
        if length - (b - a) < MIN_LENGTH:
            continue
        ranges.append([cursor, a])
        cursor, length = b, length - (b - a)
    ranges.append([cursor, clip.end])
    return ranges


def _teaser(clip: Clip, words: list[WordTimestamp]) -> list[float] | None:
    """The whole line the LLM picked to open on, if it comes late enough in the clip."""
    if not clip.judgement or not clip.judgement.teaser or clip.judgement.hook >= STRONG_HOOK:
        return None
    a, b = clip.judgement.teaser
    if a - clip.start < TEASER_MIN_LEAD or b > clip.end:
        return None
    # Room to breathe on both sides, but none of the words next to it
    before = max((w.end for w in words if w.start < a), default=clip.start)
    after = min((w.start for w in words if w.start >= b), default=clip.end)
    return [min(a, max(before, a - 0.1)), max(b, min(after, b + 0.3, clip.end))]


def _clean(word: str) -> str:
    return "".join(ch for ch in word.lower() if ch.isalnum())


def build_plan(clip: Clip, words: list[WordTimestamp], loudness: Loudness,
               style: str = "clean") -> EditPlan:
    """Plan the edit for *clip*. ``off`` keeps one straight cut with captions."""
    if style not in EDIT_STYLES:
        raise ValueError(f"edit_style must be one of {', '.join(EDIT_STYLES)}")
    inside = [w for w in words if w.end > clip.start and w.start < clip.end]
    peak = clip.peak if clip.peak is not None else (clip.start + clip.end) / 2.0
    peak = min(max(peak, clip.start), clip.end)
    judgement = clip.judgement
    landing = judgement.landing if judgement else None
    if style == "off":
        plan = EditPlan(style, [[clip.start, clip.end]])
    else:
        plan = EditPlan(style, _jump_cuts(clip, inside, loudness, peak,
                                           landing[1] if landing else None))
        if judgement:
            plan.hook_caption = judgement.hook_caption
        teaser = _teaser(clip, inside)
        if teaser:
            plan.ranges.insert(0, teaser)
            plan.teaser = True
            plan.flash = teaser[1] - teaser[0]
            plan.sounds.append(["whoosh", max(0.0, plan.flash - 0.25)])

    def output_time(source: float, first: int) -> float | None:
        """Where *source* plays, looking from range *first* on; None if cut."""
        at = sum(b - a for a, b in plan.ranges[:first])
        for a, b in plan.ranges[first:]:
            if a <= source <= b:
                return at + source - a
            at += b - a
        return None

    main = 1 if plan.teaser else 0
    total = plan.duration
    if style != "off":
        # The line that lands counts for more than the loudest moment
        focus, length = peak - 0.15, 1.8
        if landing:
            focus = max(landing[0], landing[1] - PUNCH_ZOOM)
            length = landing[1] + PUNCH_HOLD - focus
        moments = [(focus, 1.0)]
        extra = 5 if style == "hype" else 2
        floor = 0.55 if style == "hype" else 0.7
        middle = landing[1] if landing else peak
        for t, level in loudness.peaks(clip.start + 1.0, clip.end - 0.5, extra + 1, 4.0):
            if level >= floor and abs(t - middle) >= 4.0 and len(moments) <= extra:
                moments.append((t, level))
        for t, _ in sorted(moments):
            at = output_time(t, main)
            if at is None:
                continue
            main_one = t == focus
            start = at if main_one else max(0.0, at - 0.15)
            if total - start > 0.4:
                plan.zooms.append([start, min(total, start + (length if main_one else 1.2)),
                                   ZOOM if main_one else 1.08])
        plan.cam = _reaction(plan, loudness, peak, landing, lambda t: output_time(t, main))
        if plan.cam:
            # A zoom would crop the face
            plan.zooms = [[a, min(b, plan.cam[0]) if a < plan.cam[0] else b, scale] for a, b, scale in plan.zooms
                          if not plan.cam[0] <= a < plan.cam[1]]
        if style == "hype":
            at = output_time(peak, main)
            if at is not None:
                plan.shakes.append([at, min(total, at + 0.5)])
                plan.sounds.append(["boom", at])

    keys = {_clean(k) for k in (judgement.key_words if judgement else [])} - {""}
    at = 0.0
    for a, b in plan.ranges:
        run = []
        for w in inside:
            if w.end <= a + 0.02 or w.start >= b - 0.02:
                continue
            start, end = max(w.start, a) - a + at, min(w.end, b) - a + at
            loud = loudness.mean(w.start, w.end) >= 0.8
            run.append(CaptionWord(w.word, start, end, _clean(w.word) in keys or loud))
        plan.captions.extend(_group(run, at + b - a))
        at += b - a
    return plan


def _reaction(plan: EditPlan, loudness: Loudness, peak: float, landing: tuple[float, float] | None,
              output_time) -> list[float] | None:
    """When to show the camera large: on the reaction to the punchline, or else to the peak."""
    # After it, so that what the reaction is about is seen first
    after = landing[1] if landing else peak + 0.4
    loudest = loudness.peaks(after, after + (CAM_WAIT if landing else 1.0), 1, 1.0)
    if not loudest or loudest[0][1] < REACTION:
        return None
    start = output_time(max(after, loudest[0][0] - 0.3) if landing else after)
    if start is None or start < HOOK_CAPTION_SECONDS + (plan.flash or 0.0):
        return None
    end = min(plan.duration, start + CAM_LENGTH)
    return [start, end] if end - start >= 1.0 else None


def _group(run: list[CaptionWord], limit: int | float) -> list[list[CaptionWord]]:
    """Split words into short groups that never bridge a pause or a sentence."""
    groups: list[list[CaptionWord]] = []
    current: list[CaptionWord] = []
    for word in run:
        if current and (len(current) >= CAPTION_WORDS or word.start - current[-1].end > 0.5
                        or current[-1].text.endswith((".", "!", "?", ","))
                        or sum(len(w.text) + 1 for w in current) + len(word.text) > 18):
            groups.append(current)
            current = []
        current.append(word)
    if current:
        groups.append(current)
    # Hold each group until the next one starts, for up to 0.4 s, so captions
    # don't flicker, and never show one for less than 0.4 s when there's room
    for i, group in enumerate(groups):
        ceiling = groups[i + 1][0].start if i + 1 < len(groups) else limit
        last = group[-1]
        last.end = min(ceiling, max(last.end + 0.4, group[0].start + 0.4))
        last.end = max(last.end, last.start + 0.02)
    return groups
