"""Render an EditPlan as a finished 1080x1920 Short in a single encode."""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import replace

from config import Config
from pipeline.edit_captions import FONT_DIR, build_ass
from pipeline.edit_plan import EditPlan
from pipeline.edit_sounds import make_whoosh, sound_path
from pipeline.exceptions import ShortsFormattingError
from pipeline.facecam_finder import face_at
from pipeline.facecam_relocator import FacecamRelocator
from pipeline.frame_reformatter import compute_canvas_layout
from pipeline.models import CanvasLayout, FacecamRegion
from pipeline.vertical_formatter import _build_no_facecam_filter, _build_vertical_filter

logger = logging.getLogger(__name__)

RENDER_TIMEOUT = 3600
TARGET_LUFS = -14.0
CAM_ROOM = 1.5             # the large camera shows this many face widths
CAM_SHARPEST = 8           # and is never stretched more than this
CAM_GAIN = 1.25            # it has to get this much larger to be worth it
STEREO = "aformat=sample_fmts=fltp:channel_layouts=stereo"


def _probe(path: str) -> dict:
    """Width, height, frame rate and whether there's sound."""
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries",
         "stream=codec_type,width,height,avg_frame_rate:stream_side_data=rotation", "-of", "json", path],
        capture_output=True, text=True, timeout=60)
    try:
        streams = json.loads(result.stdout).get("streams", [])
    except ValueError:
        streams = []
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    if not video or not video.get("width"):
        raise ShortsFormattingError(f"Can't read the video {path}: {result.stderr.strip()[-200:]}")
    width, height = int(video["width"]), int(video["height"])
    if any(abs(int(d.get("rotation", 0))) in (90, 270) for d in video.get("side_data_list", [])):
        width, height = height, width
    try:
        top, bottom = video.get("avg_frame_rate", "30/1").split("/")
        fps = float(top) / float(bottom)
    except (ValueError, ZeroDivisionError):
        fps = 30.0
    return {"width": width, "height": height, "fps": 60 if fps > 40 else 30,
            "audio": any(s.get("codec_type") == "audio" for s in streams)}


def video_size(path: str) -> tuple[int, int]:
    """Width and height of the video at *path* in pixels."""
    info = _probe(path)
    return info["width"], info["height"]


def _fit_facecam(region: FacecamRegion, layout: CanvasLayout) -> tuple[FacecamRegion, CanvasLayout]:
    """Make the facecam fill its strip edge to edge, with no black bars.

    A wide camera gets a shorter strip; a tall one is cropped, keeping more of
    the top, where the face is.
    """
    height = round(layout.canvas_width * region.height / region.width / 2) * 2
    if height > layout.facecam_height:
        cropped = round(region.width * layout.facecam_height / layout.canvas_width / 2) * 2
        region = replace(region, y=region.y + int((region.height - cropped) * 0.35), height=cropped)
        return region, layout
    return region, replace(layout, facecam_height=height, gameplay_y=height,
                           gameplay_height=layout.canvas_height - height)


def _source_time(plan: EditPlan, at: float) -> float:
    """The source second that plays at *at*."""
    for a, b in plan.ranges:
        if at < b - a:
            return a + at
        at -= b - a
    return plan.ranges[-1][1]


def _cam_crop(plan: EditPlan, source: str, offset: float, region: FacecamRegion,
              strip: int) -> tuple[int, int, int, int, int] | None:
    """What to show of the camera in its large moment: x, y, width, height, and the height it gets.

    As large as it goes with the whole face in it. None if there's no face to see,
    or too little to gain over the *strip* it has already.
    """
    start, end = plan.cam
    times = [_source_time(plan, start + (end - start) * i / 6) - offset for i in range(1, 6)]
    try:
        face = face_at(source, (region.x, region.y, region.width, region.height), times)
    except Exception as exc:  # noqa: BLE001 - the Short can be made without it
        logger.warning("Looking for the face in the camera failed: %s", exc)
        return None
    if face is None:
        return None
    middle, wide = face
    height = min(1920, CAM_SHARPEST * region.height, region.height * 1080 / (CAM_ROOM * wide))
    height = int(height) // 2 * 2
    if height < CAM_GAIN * strip:
        return None
    w = min(region.width, region.height * 1080 / height)
    h = min(region.height, w * height / 1080)
    x = min(max(0.0, middle - w / 2), region.width - w)
    return (region.x + int(x), region.y + int((region.height - h) * 0.35), int(w), int(h), height)


def _gain_db(cmd: list[str], graph: str) -> float:
    """How much to turn the mixed sound up or down to reach -14 LUFS."""
    result = subprocess.run(
        cmd + ["-filter_complex", graph, "-map", "[measured]", "-f", "null", "-"],
        capture_output=True, text=True, timeout=RENDER_TIMEOUT)
    match = re.search(r'"input_i"\s*:\s*"(-?[\d.]+)"', result.stderr)
    if result.returncode != 0 or not match or float(match.group(1)) < -60:
        return 0.0  # silence, or nothing measurable
    return min(24.0, max(-24.0, TARGET_LUFS - float(match.group(1))))


def _zoom_filter(plan: EditPlan, fps: int) -> str:
    """Punch-ins that snap in over 0.12 s, plus a decaying shake."""
    terms = [f"{scale - 1:.3f}*between(it,{a:.3f},{b:.3f})*min(1,(it-{a:.3f})/0.12)"
             for a, b, scale in plan.zooms]
    # A shake needs spare picture around the frame, so it zooms in a little too
    terms += [f"0.04*between(it,{a:.3f},{b:.3f})" for a, b in plan.shakes]
    x = y = ""
    for a, b in plan.shakes:
        fade = f"between(it,{a:.3f},{b:.3f})*(1-(it-{a:.3f})/{b - a:.3f})"
        x += f"+14*sin(it*95)*{fade}"
        y += f"+14*cos(it*83)*{fade}"
    return (f"zoompan=z='1+{'+'.join(terms)}':x='iw/2-iw/zoom/2{x}':y='ih/2-ih/zoom/2{y}'"
            f":d=1:s=1080x1920:fps={fps}")


def _audio_graph(plan: EditPlan, info: dict, sound_inputs: list[tuple[int, float]]) -> str:
    """Joins the ranges' sound and mixes in the effects, ending at [mixed]."""
    chains = []
    count = len(plan.ranges)
    for i, (a, b) in enumerate(plan.ranges):
        length = b - a
        source = (f"[{i}:a:0]aresample=48000:async=1:first_pts=0" if info["audio"]
                  else "anullsrc=r=48000:cl=stereo")
        # The tiny fades stop clicks at each cut
        chains.append(f"{source},{STEREO},apad,atrim=duration={length:.3f},asetpts=PTS-STARTPTS,"
                      f"afade=t=in:d=0.012,afade=t=out:st={max(0, length - 0.012):.3f}:d=0.012[a{i}]")
    joined = "".join(f"[a{i}]" for i in range(count)) + f"concat=n={count}:v=0:a=1"
    if not sound_inputs:
        return ";".join(chains + [joined + "[mixed]"])
    chains.append(joined + "[sound]")
    mix = "[sound]"
    for n, (index, at) in enumerate(sound_inputs):
        chains.append(f"[{index}:a]aresample=48000,{STEREO},adelay={int(at * 1000)}:all=1[fx{n}]")
        mix += f"[fx{n}]"
    chains.append(f"{mix}amix=inputs={len(sound_inputs) + 1}:duration=first:normalize=0[mixed]")
    return ";".join(chains)


def _video_graph(plan: EditPlan, info: dict, region: FacecamRegion | None, config: Config,
                 ass_path: str, source: str = "", offset: float = 0.0) -> str:
    """Joins the ranges' pictures, lays them out and adds effects, ending at [video]."""
    fps = info["fps"]
    count = len(plan.ranges)
    # tpad covers a source that ends a few frames early
    chains = [f"[{i}:v:0]fps={fps},tpad=stop_mode=clone:stop_duration=1,trim=duration={b - a:.3f},"
              f"setpts=PTS-STARTPTS,setsar=1,format=yuv420p[v{i}]"
              for i, (a, b) in enumerate(plan.ranges)]
    chains.append("".join(f"[v{i}]" for i in range(count)) + f"concat=n={count}:v=1:a=0[cut]")

    layout = compute_canvas_layout(config)
    cam = None
    if region:
        whole = region
        region, layout = _fit_facecam(region, layout)
        if plan.cam:
            cam = _cam_crop(plan, source, offset, whole, layout.facecam_height)
        placed = _build_vertical_filter(info["width"], info["height"], region, layout)
    else:
        placed = _build_no_facecam_filter(info["width"], info["height"], layout)
    if cam:
        x, y, w, h, height = cam
        chains += ["[cut]split=2[all][near]", placed.replace("[0:v]", "[all]"),
                   f"[near]crop={w}:{h}:{x}:{y},scale=1080:{height}:flags=lanczos,setsar=1[large]",
                   f"[with_facecam][large]overlay=0:0:enable='between(t,{plan.cam[0]:.3f},{plan.cam[1]:.3f})'[framed]"]
    else:
        chains.append(placed.replace("[0:v]", "[cut]"))

    steps = []
    if plan.zooms or plan.shakes:
        steps.append(_zoom_filter(plan, fps))
    if plan.flash is not None:
        steps.append(f"drawbox=c=white@0.75:t=fill:enable='between(t,{plan.flash - 0.03:.3f},"
                     f"{plan.flash + 0.07:.3f})'")
    steps.append(f"ass=filename='{_quote(ass_path)}':fontsdir='{_quote(FONT_DIR)}'")
    chains.append(("[framed]" if cam else "[with_facecam]") + ",".join(steps) + ",format=yuv420p[video]")
    return ";".join(chains)


def _quote(path) -> str:
    """Escape a path for use inside a filter option."""
    return str(path).replace("\\", "/").replace(":", r"\:").replace("'", r"\'")


def render_plan(plan: EditPlan, source: str, output_path: str, config: Config,
                offset: float = 0.0, region: FacecamRegion | None = None,
                detect_from: str | None = None) -> str:
    """Render *plan* from *source* to *output_path* and return it.

    ``offset`` is the source time at which *source* starts, for rendering from
    an already cut clip. ``detect_from`` is a clip to look for a facecam in.

    Raises:
        ShortsFormattingError: ffmpeg failed or the source can't be read.
    """
    info = _probe(source)
    if region is None and detect_from and config.facecam_detection_enabled:
        region = FacecamRelocator().detect_facecam(detect_from, info["width"], info["height"], config)
    work = tempfile.mkdtemp(prefix="edit_")
    partial = output_path + ".part.mp4"
    try:
        ass_path = os.path.join(work, "captions.ass")
        with open(ass_path, "w", encoding="utf-8") as fh:
            fh.write(build_ass(plan, facecam=region is not None))
        cmd = ["ffmpeg", "-y", "-nostdin", "-loglevel", "error"]
        # One input per range: each is decoded only when it plays, so nothing
        # has to be held in memory while the teaser waits for a later moment
        for a, b in plan.ranges:
            cmd += ["-ss", f"{max(0.0, a - offset):.3f}", "-t", f"{b - a + 0.5:.3f}", "-i", source]
        sound_inputs = []
        for name, at in plan.sounds:
            skip = 0.0
            if name == "whoosh":
                # Clips take turns, and a clip made again keeps its whoosh
                whoosh = make_whoosh(int(plan.ranges[0][0]), work, config.sfx_dir)
                if whoosh is None:
                    continue
                path, loudest = whoosh
                # The loudest moment lands on the cut
                at = (plan.flash if plan.flash is not None else at) - loudest
                skip, at = max(0.0, -at), max(0.0, at)
            else:
                path = sound_path(name, work, config.sfx_dir)
            sound_inputs.append((len(plan.ranges) + len(sound_inputs), at))
            cmd += ["-ss", f"{skip:.3f}", "-i", path]
        audio = _audio_graph(plan, info, sound_inputs)
        gain = _gain_db([c if c != "error" else "info" for c in cmd],
                        f"{audio};[mixed]loudnorm=print_format=json[measured]") if info["audio"] else 0.0
        graph = (f"{_video_graph(plan, info, region, config, ass_path, source, offset)};{audio};"
                 f"[mixed]volume={gain:.2f}dB,alimiter=limit=0.84:level=0:latency=1,"
                 f"apad,atrim=duration={plan.duration:.3f}[audio]")
        cmd += ["-filter_complex", graph, "-map", "[video]", "-map", "[audio]",
                "-c:v", "libx264", "-preset", config.short_preset, "-crf", str(config.short_crf),
                "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
                "-t", f"{plan.duration:.3f}", "-movflags", "+faststart", partial]
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=RENDER_TIMEOUT)
        except subprocess.TimeoutExpired as exc:
            raise ShortsFormattingError("Rendering took over an hour and was stopped") from exc
        if result.returncode != 0:
            raise ShortsFormattingError(f"FFmpeg failed: {result.stderr.strip()[-600:]}")
        os.replace(partial, output_path)
    finally:
        shutil.rmtree(work, ignore_errors=True)
        if os.path.exists(partial):
            os.remove(partial)
    return output_path


def render_with_fallback(clip, words, loudness, source: str, output_path: str, config: Config,
                         offset: float = 0.0, detect_from: str | None = None) -> EditPlan:
    """Plan and render *clip*; if the effects fail, render it without them.

    Raises:
        ShortsFormattingError: even the plain version failed.
    """
    from pipeline.edit_plan import build_plan

    plan = build_plan(clip, words, loudness, config.edit_style)
    try:
        render_plan(plan, source, output_path, config, offset, detect_from=detect_from)
        return plan
    except ShortsFormattingError as exc:
        if config.edit_style == "off":
            raise
        logger.warning("[Editor] Effects failed for clip #%s, rendering it plain: %s", clip.rank, exc)
    plan = build_plan(clip, words, loudness, "off")
    render_plan(plan, source, output_path, config, offset, detect_from=detect_from)
    return plan
