"""Message text for the Discord bot. Pure functions, so they're easy to test."""

from __future__ import annotations

import time

BAR_WIDTH = 10
ACTIVE = ("queued", "running")


def fmt_time(seconds: float) -> str:
    """``639`` → ``"10:39"``; ``3723`` → ``"1:02:03"``."""
    total = max(0, int(seconds))
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


def _bar(percentage: float) -> str:
    pct = min(100, max(0, int(percentage)))
    filled = round(pct / 100 * BAR_WIDTH)
    return "▓" * filled + "░" * (BAR_WIDTH - filled)


def _name(job: dict) -> str:
    return job.get("video_title") or job.get("source_url") or f"Job {job.get('job_id', '')[:8]}"


def _stage_line(progress: dict | None) -> str:
    if not progress:
        return "Starting…"
    name = progress.get("stage_name") or "Working"
    pct = int(progress.get("percentage") or 0)
    line = f"{name} {_bar(pct)} {pct}%"
    stage, total = progress.get("stage") or 0, progress.get("total") or 0
    if stage and total:
        line += f" · step {stage}/{total}"
    return line


def progress_text(job: dict, now: float) -> str:
    """The live status message for a job."""
    status = job.get("status", "")
    started = float(job.get("created_at") or now)
    ended = float(job.get("finished_at") or 0) if status not in ACTIVE else 0
    elapsed = fmt_time((ended or now) - started)
    lines = [f"🎬 **{_name(job)}**"]
    if status == "queued":
        pos = job.get("queue_position") or 0
        lines.append(f"⏳ Queued (position {pos})" if pos else "⏳ Queued")
    elif status == "running":
        lines.append(_stage_line(job.get("progress")))
    elif status == "done":
        n = len(job.get("clips") or [])
        if n:
            lines.append(f"✅ Done — {n} clip{'s' if n != 1 else ''} below. "
                         "React ✅ to keep or ❌ to discard.")
        else:
            lines.append("✅ Done — no highlights found in this one.")
    elif status == "failed":
        lines.append(f"❌ Failed: {job.get('error') or 'unknown error'}")
    elif status == "cancelled":
        lines.append("⏹ Cancelled")
    elif status == "expired":
        lines.append("🗑 Expired — clips were cleaned up")
    else:
        lines.append(status)
    lines.append(f"⏱ {elapsed}")
    return "\n".join(lines)


def clip_text(clip: dict, total: int) -> str:
    """The text of a clip post (without the review footer)."""
    start, end = float(clip.get("start") or 0), float(clip.get("end") or 0)
    duration = clip.get("duration")
    duration = float(duration) if duration is not None else end - start
    lines = [f"🎬 Clip {clip.get('rank', '?')} of {total} — {fmt_time(start)} → "
             f"{fmt_time(end)} ({round(duration)}s) · score {float(clip.get('score') or 0):.2f}"]
    if clip.get("title"):
        lines.append(f"**{clip['title']}**")
    if clip.get("description"):
        lines.append(_shorten(clip["description"], 900))
    if clip.get("hashtags"):
        lines.append(_shorten(" ".join(clip["hashtags"]), 400))
    if clip.get("reason"):
        lines.append(f"-# Why: {_shorten(' '.join(clip['reason'].split()), 300)}")
    return "\n".join(lines)


def _shorten(text: str, limit: int) -> str:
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
    return _shorten(f"{mark}#{clip.get('rank', '?')} {title}{vod}", 100)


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
        return f"⚠️ Upload failed: {_shorten(upload.get('error') or 'unknown error', 200)}"
    if upload.get("status") == "done" and upload.get("url"):
        note = f" · {upload['note']}" if upload.get("note") else ""
        return f"📺 On YouTube: {upload['url']}{note}"
    return ""


def uploads_text(body: dict) -> str:
    clips = body.get("clips") or []
    lines = []
    if not body.get("connected"):
        lines.append("⚠️ YouTube isn't connected. Do that under Settings on the web page.")
    elif body.get("paused"):
        lines.append("⏸ Uploads are paused (`/settings set key:uploads_paused value:false`).")
    if body.get("note"):
        lines.append(f"⚠️ {body['note']}")
    lines.append(f"📤 **Upload queue** — {len(clips)}" if clips else "📭 Nothing waits to be uploaded.")
    for clip in clips:
        upload = clip["upload"]
        when = "uploading now" if upload["status"] == "uploading" else upload_when(upload)
        lines.append(f"• {_shorten(clip['title'], 60)} — {when}")
    return "\n".join(lines)


def review_footer(clip: dict) -> str:
    review = clip.get("review", "unreviewed")
    if review != "discarded":
        upload = clip.get("upload") or {}
        if upload.get("status") == "queued":
            return "📤 In the upload queue"
        if upload.get("status") == "uploading":
            return "📤 Uploading to YouTube…"
        if upload_result(clip):
            return upload_result(clip)
    if review == "discarded":
        return "❌ Discarded (files deleted in 1h — react ✅ to undo)"
    if review == "kept":
        vertical = clip.get("vertical_status", "none")
        if vertical in ("queued", "running"):
            return "✅ Kept · making the Short…"
        if vertical == "done":
            return "✅ Kept · Short ready"
        if vertical == "failed":
            return "✅ Kept · making the Short failed"
        return "✅ Kept"
    return "✅ keep · ❌ discard"


def with_footer(content: str, footer: str) -> str:
    """Replace the last line of a clip post with *footer*."""
    head = content.rsplit("\n", 1)[0] if "\n" in content else content
    return f"{head}\n{footer}"


def _value(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def settings_text(body: dict) -> str:
    settings = body.get("settings") or {}
    descriptions = body.get("descriptions") or {}
    lines = ["⚙️ **Settings**"]
    for key, value in settings.items():
        desc = descriptions.get(key, "")
        lines.append(f"`{key}` = **{_value(value)}**" + (f" — {desc}" if desc else ""))
    endpoints = body.get("endpoints") or {}
    if "ollama" in endpoints:
        lines.append(f"Ollama endpoint: {endpoints['ollama'] or 'not set (OLLAMA_HOST in .env)'}")
    if "whisper" in endpoints:
        lines.append("Transcription: " + (endpoints["whisper"] or "on the app's own CPU (WHISPER_URL in .env)"))
    if "idle_hands" in endpoints:
        lines.append("Idle Hands: " + (endpoints["idle_hands"] or "not set (IDLE_HANDS_ADDRESS in .env)"))
    lines.append("Change one with `/settings set`.")
    return "\n".join(lines)


def channel_text(channel: dict) -> str:
    """How far the channel that's clipped by itself has got."""
    if not channel.get("url"):
        return "📺 No channel is set. Pick one with `/channel set`."
    lines = [f"📺 **{channel['name']}** — {channel['done']} of {channel['total']} VODs clipped"
             + (f", {channel['failed']} failed" if channel.get("failed") else "")]
    running = channel.get("running")
    if channel.get("stopping"):
        lines.append(("⏸ Paused. " if channel.get("paused") else "") + f"Stopping {running}, which goes back to the top of the list.")
    elif channel.get("paused"):
        lines.append(f"⏸ Pausing once {running} is done." if running
                     else "⏸ Paused. Go on with `/channel resume`.")
    elif running:
        lines.append(f"Now: {running}")
    if channel.get("up_next"):
        lines.append("Up next:")
        lines += [f"{i}. {video['title']}" for i, video in enumerate(channel["up_next"], 1)]
        if channel["left"] > len(channel["up_next"]):
            lines.append(f"…and {channel['left'] - len(channel['up_next'])} more")
    else:
        lines.append("New uploads start by themselves.")
    if channel.get("note"):
        lines.append(f"⚠️ {channel['note']}")
    if not channel.get("discord"):
        lines.append("Clips only show on the web page. Run `/channel set` here to get them in this channel.")
    return "\n".join(lines)


def fmt_size(n: int) -> str:
    for unit, scale in (("GB", 1024 ** 3), ("MB", 1024 ** 2)):
        if n >= scale:
            return f"{n / scale:.1f} {unit}"
    return f"{n / 1024:.0f} KB"


def cache_text(cache: dict, now: float | None = None) -> str:
    now = time.time() if now is None else now
    entries = cache.get("entries") or []
    if not entries:
        return "🗄 Nothing cached."
    lines = [f"🗄 **Cached VODs** — {fmt_size(int(cache.get('total_bytes') or 0))} total"]
    for e in entries:
        days = max(0, int((float(e.get("expires_at") or 0) - now) // 86400))
        lines.append(f"• {e.get('title') or e.get('url')} — {fmt_size(int(e.get('size_bytes') or 0))}, "
                     f"{days} day{'s' if days != 1 else ''} left")
    return "\n".join(lines)


def jobs_text(jobs: list[dict]) -> str:
    if not jobs:
        return "📭 No jobs running or queued."
    lines = ["📋 **Jobs**"]
    for job in jobs:
        ident = f"`{job.get('job_id', '')[:8]}`"
        if job.get("status") == "queued":
            lines.append(f"#{job.get('queue_position') or '?'} ⏳ {_name(job)} {ident}")
        else:
            lines.append(f"▶️ {_name(job)} — {_stage_line(job.get('progress'))} {ident}")
    return "\n".join(lines)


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
