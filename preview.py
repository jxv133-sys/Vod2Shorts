"""Small H.264 previews of clips that fit under Discord's upload limit.

The full-quality clip stays on disk for the web GUI; the preview is only for
reviewing in Discord. It is cached next to the clip as ``<base>_preview.mp4``.
"""

from __future__ import annotations

import logging
import os
import subprocess

logger = logging.getLogger(__name__)

AUDIO_KBPS = 96
MIN_VIDEO_KBPS = 150
# Room for container overhead and rate-control overshoot
SAFETY = 0.92


class PreviewTooLarge(Exception):
    """The clip is too long to fit under the size limit at a watchable bitrate."""


def _duration(path: str) -> float:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", path],
        capture_output=True, text=True, timeout=60)
    try:
        return float(result.stdout.strip())
    except ValueError:
        raise PreviewTooLarge(f"Couldn't read the clip's length: {result.stderr.strip()}") from None


def _encode(clip_path: str, out_path: str, video_kbps: int) -> None:
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error", "-i", clip_path,
        "-vf", "scale='if(gt(iw,ih),-2,2*trunc(min(480,iw)/2))':'if(gt(iw,ih),2*trunc(min(480,ih)/2),-2)'",
        "-c:v", "libx264", "-preset", "veryfast",
        "-b:v", f"{video_kbps}k", "-maxrate", f"{video_kbps}k", "-bufsize", f"{2 * video_kbps}k",
        "-c:a", "aac", "-b:a", f"{AUDIO_KBPS}k",
        "-movflags", "+faststart",
        "-f", "mp4", out_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed making a preview: {result.stderr.strip()[-500:]}")


def make_preview(clip_path: str, max_bytes: int, out_path: str) -> str:
    """Encode *clip_path* to *out_path* at no more than *max_bytes*; return out_path.

    An existing preview at *out_path* is reused when it fits and is newer than
    the clip.

    Raises:
        PreviewTooLarge: the clip can't fit at a usable bitrate.
        RuntimeError: ffmpeg failed.
    """
    if (os.path.isfile(out_path) and os.path.getsize(out_path) <= max_bytes
            and os.path.getmtime(out_path) >= os.path.getmtime(clip_path)):
        return out_path

    duration = _duration(clip_path)
    if duration <= 0:
        raise PreviewTooLarge("The clip has no length")
    total_kbps = max_bytes * 8 * SAFETY / duration / 1000
    video_kbps = int(total_kbps - AUDIO_KBPS)
    if video_kbps < MIN_VIDEO_KBPS:
        raise PreviewTooLarge(
            f"A {duration:.0f}s clip won't fit in {max_bytes / 1_000_000:.0f} MB")

    # Encode beside the target and rename, so a reader never sees half a file
    tmp_path = out_path + ".part.mp4"
    try:
        for attempt_kbps in (video_kbps, int(video_kbps * 0.8)):
            if attempt_kbps < MIN_VIDEO_KBPS:
                break
            _encode(clip_path, tmp_path, attempt_kbps)
            size = os.path.getsize(tmp_path)
            if size <= max_bytes:
                os.replace(tmp_path, out_path)
                return out_path
            logger.info("[Preview] %s came out at %d bytes (limit %d), retrying lower",
                        clip_path, size, max_bytes)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
    raise PreviewTooLarge(f"Couldn't get the preview under {max_bytes} bytes")
