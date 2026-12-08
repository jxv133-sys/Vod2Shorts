"""Automatic vertical (9:16) formatting of finished clips.

Used by the CLI's ``--shorts`` flag and by the web server when a clip is
kept from Discord. Unlike the mini-editor, nobody confirms the facecam
placement: the facecam is detected automatically, and clips without one get
the full frame over a blurred background.
"""

from __future__ import annotations

import logging
import os
import subprocess

from config import Config
from pipeline.exceptions import ShortsFormattingError
from pipeline.facecam_relocator import FacecamRelocator
from pipeline.frame_reformatter import compute_canvas_layout
from pipeline.models import Clip, Transcript
from pipeline.subtitle_generator import clean_copy_path
from pipeline.vertical_formatter import VerticalFormatter, _probe_resolution

logger = logging.getLogger(__name__)


def vertical_output_path(clip_path: str) -> str:
    """Where a clip's vertical version is written: ``<base>_vertical.mp4``."""
    return os.path.splitext(clip_path)[0] + "_vertical.mp4"


def make_vertical(
    clip_path: str,
    output_path: str,
    config: Config,
    transcript: Transcript | None,
    clip_start: float,
    clip_end: float,
) -> str:
    """Render one clip as a 1080x1920 vertical video and return ``output_path``.

    ``clip_start``/``clip_end`` are the clip's times in the source video; they
    pick the transcript words for the animated captions. With no transcript
    no captions are added.

    Raises:
        ShortsFormattingError: if the clip can't be read or FFmpeg fails.
    """
    if not os.path.isfile(clip_path):
        raise ShortsFormattingError(f"Clip not found: {clip_path}")
    try:
        width, height = _probe_resolution(clip_path)
        region = FacecamRelocator().detect_facecam(clip_path, width, height, config)
        logger.info("[ShortsFormatter] %s: %s", os.path.basename(clip_path),
                    f"facecam at {region.corner}" if region else "no facecam")
        VerticalFormatter().apply_placement_to_clip(
            clip_path=clip_path,
            facecam_region=region,
            canvas_layout=compute_canvas_layout(config),
            output_path=output_path,
            config=config,
            clip_resolution=(width, height),
            transcript=transcript,
            clip_start=clip_start,
            clip_end=clip_end,
            settings={
                "burn_subtitles": transcript is not None,
                "subtitle_style": getattr(config, "subtitle_style", "bubble"),
            },
        )
    except subprocess.CalledProcessError as exc:
        tail = (exc.stderr or "")[-500:]
        raise ShortsFormattingError(f"FFmpeg failed for {clip_path}: {tail}") from exc
    except RuntimeError as exc:
        raise ShortsFormattingError(str(exc)) from exc
    return output_path


class ShortsFormatter:
    """Makes vertical versions of a batch of clips (CLI ``--shorts``)."""

    def format_clips(
        self,
        config: Config,
        clips: list[Clip],
        clip_paths: list[str],
        transcript: Transcript | None,
    ) -> list[str]:
        """Render ``<base>_vertical.mp4`` for each clip and return their paths.

        Each clip is rendered from its caption-free copy when one exists, and
        the copy is removed after a successful render. A clip that fails is
        logged and skipped; ShortsFormattingError is raised only if every
        clip fails.
        """
        outputs: list[str] = []
        errors: list[str] = []
        for clip, path in zip(clips, clip_paths):
            clean = clean_copy_path(path)
            source = clean if os.path.exists(clean) else path
            try:
                out = make_vertical(source, vertical_output_path(path), config,
                                    transcript, clip.start, clip.end)
            except ShortsFormattingError as exc:
                logger.warning("[ShortsFormatter] Clip #%d skipped: %s", clip.rank, exc)
                errors.append(str(exc))
                continue
            if source == clean:
                try:
                    os.remove(clean)
                except OSError:
                    pass
            outputs.append(out)
        if clips and not outputs:
            raise ShortsFormattingError("No vertical clips could be made: " + "; ".join(errors))
        return outputs
