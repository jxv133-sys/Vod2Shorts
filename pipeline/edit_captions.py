"""ASS captions for finished Shorts: short groups, the spoken word highlighted."""

from __future__ import annotations

import textwrap
from pathlib import Path

from pipeline.animated_subtitle_renderer import _centiseconds_to_ass_time, escape_ass_text
from pipeline.edit_plan import HOOK_CAPTION_SECONDS, EditPlan

FONT_DIR = Path(__file__).parent / "assets" / "fonts"
FONT = "Anton"
# ASS colours are &HAABBGGRR
WHITE, YELLOW, GREEN = "&H00FFFFFF", "&H0000E5FF", "&H0046F03C"
# Shorts covers roughly the bottom fifth and the right edge with its buttons
CAPTION_Y = 1400
HOOK_Y_FACECAM, HOOK_Y_PLAIN = 760, 440

HEADER = """[Script Info]
ScriptType: v4.00+
WrapStyle: 0
ScaledBorderAndShadow: yes
PlayResX: 1080
PlayResY: 1920

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Word,{font},124,{white},{white},&H00000000,&H80000000,0,0,0,0,100,100,1,0,1,8,3,5,110,150,0,1
Style: Hook,{font},78,&H00101010,&H00101010,&H00FFFFFF,&H00FFFFFF,0,0,0,0,100,100,0,0,3,18,0,5,90,90,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
""".format(font=FONT, white=WHITE)


def _time(seconds: float) -> str:
    return _centiseconds_to_ass_time(round(seconds * 100))


def _text(word: str) -> str:
    return escape_ass_text(word.upper().replace("\n", " ").strip())


def build_ass(plan: EditPlan, facecam: bool) -> str:
    """The plan's captions as the text of an .ass file."""
    lines = []
    for group in plan.captions:
        for i, active in enumerate(group):
            start = active.start
            end = group[i + 1].start if i + 1 < len(group) else active.end
            if end - start < 0.01:
                continue
            parts = []
            for j, word in enumerate(group):
                colour = GREEN if word.key else (YELLOW if j == i else WHITE)
                # The spoken word pops slightly, then settles
                size = (r"\fscx112\fscy112\t(0,120,\fscx104\fscy104)" if j == i
                        else r"\fscx100\fscy100")
                parts.append(f"{{\\1c{colour}&{size}}}{_text(word.text)}")
            lines.append(f"Dialogue: 0,{_time(start)},{_time(end)},Word,,0,0,0,,"
                         f"{{\\pos(520,{CAPTION_Y})}}" + " ".join(parts))
    if plan.hook_caption:
        y = HOOK_Y_FACECAM if facecam else HOOK_Y_PLAIN
        # libass draws one box per line, so keep it to two short lines
        wrapped = textwrap.wrap(plan.hook_caption.upper(), 20)[:3]
        text = r"\N".join(escape_ass_text(part) for part in wrapped)
        lines.append(f"Dialogue: 1,{_time(0)},{_time(min(HOOK_CAPTION_SECONDS, plan.duration))},"
                     f"Hook,,0,0,0,,{{\\pos(540,{y})\\fad(80,150)}}{text}")
    return HEADER + "\n".join(lines) + "\n"
