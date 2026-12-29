"""Small pieces of text for the Discord bot. Pure functions, so they're easy to test."""

from __future__ import annotations

import time

ACTIVE = ("queued", "running")


def fmt_time(seconds: float) -> str:
    """``639`` → ``"10:39"``; ``3723`` → ``"1:02:03"``."""
    total = max(0, int(seconds))
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


def bar(percentage: float, width: int = 10) -> str:
    filled = round(min(100, max(0, percentage)) / 100 * width)
    return "▰" * filled + "▱" * (width - filled)


def fmt_length(seconds: float) -> str:
    """``4000`` → ``"1 h 7 min"``."""
    minutes = max(1, round(float(seconds) / 60))
    return f"{minutes // 60} h {minutes % 60} min" if minutes >= 60 else f"{minutes} min"


def job_name(job: dict) -> str:
    return job.get("video_title") or job.get("source_url") or f"Job {job.get('job_id', '')[:8]}"


def shorten(text: str, limit: int) -> str:
    """Cut long text so a clip post always fits in one message, footer included."""
    return text if len(text) <= limit else text[:limit - 1].rstrip() + "…"


def preview_note(content: str) -> str:
    """The "no preview" line of a clip post, if it has one."""
    return next((line for line in content.split("\n")
                 if line == NO_PREVIEW or line.startswith("_(No preview")), "")


def clip_label(clip: dict, with_vod: bool = True) -> str:
    """How a clip shows in the clip: suggestions (at most 100 characters)."""
    title = clip.get("title") or f"Clip {clip.get('rank', '?')}"
    mark = {"kept": "✅ "}.get(clip.get("review", ""), "")
    vod = f" — {clip['video_title']}" if with_vod and clip.get("video_title") else ""
    return shorten(f"{mark}#{clip.get('rank', '?')} {title}{vod}", 100)


NO_PREVIEW = "_(Too long for a Discord preview — download it from the web GUI.)_"


def upload_when(upload: dict) -> str:
    """When a queued clip goes up, in each reader's own time zone."""
    at = int(float(upload.get("at") or 0))
    if not at:
        return "waits while uploads are paused"
    return "goes up in a moment" if at <= time.time() + 30 else f"goes up <t:{at}:R> (<t:{at}:f>)"


def upload_result(clip: dict) -> str:
    """The line for a clip whose upload is over ("" for any other)."""
    upload = clip.get("upload") or {}
    if upload.get("status") == "failed":
        return f"⚠️ Upload failed: {shorten(upload.get('error') or 'unknown error', 200)}"
    if upload.get("status") == "done" and upload.get("url"):
        note = f" · {upload['note']}" if upload.get("note") else ""
        return f"📺 On YouTube: {upload['url']}{note}"
    return ""


def fmt_size(n: int) -> str:
    for unit, scale in (("GB", 1024 ** 3), ("MB", 1024 ** 2)):
        if n >= scale:
            return f"{n / scale:.1f} {unit}"
    return f"{n / 1024:.0f} KB"


class EditThrottle:
    """Allows a status edit only when the text changed and enough time passed."""

    def __init__(self, min_interval: float = 5.0) -> None:
        self.min_interval = min_interval
        self.last_text: str | None = None
        self._last_time: float | None = None

    def ready(self, text: str, now: float) -> bool:
        if text == self.last_text:
            return False
        if self._last_time is not None and now - self._last_time < self.min_interval:
            return False
        self.last_text = text
        self._last_time = now
        return True

    def force(self, text: str, now: float) -> bool:
        """Like ready(), but ignores the interval (for a job's final state)."""
        if text == self.last_text:
            return False
        self.last_text = text
        self._last_time = now
        return True
