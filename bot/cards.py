"""The bot's messages as Discord cards (embeds). Pure functions, so they're easy to test."""

from __future__ import annotations

import time

import discord

from bot.format import (ACTIVE, bar, fmt_length, fmt_size, fmt_time, job_name, shorten, upload_result, upload_when)

BLUE, YELLOW, GREEN, RED, GREY = 0x5865F2, 0xFFD84D, 0x3BA55D, 0xED4245, 0x747F8D
STAGES = ["Download", "Audio", "Transcribe", "Score", "Pick", "Cut", "Edit", "Finish"]
DOING = ["Downloading", "Getting the audio", "Writing down what's said", "Finding the best moments",
         "Picking the clips", "Cutting the clips", "Editing the clips", "Finishing up"]
FIELD_LIMIT, DESCRIPTION_LIMIT = 1024, 4096
LISTED = 15


def esc(text: str) -> str:
    """Titles come from videos: their * and _ aren't formatting."""
    return discord.utils.escape_markdown(str(text or ""))


def card(title: str, text: str = "", colour: int = BLUE, url: str = "") -> discord.Embed:
    return discord.Embed(title=shorten(title, 256), description=shorten(text, DESCRIPTION_LIMIT) or None,
                         colour=colour, url=url if url.startswith("http") else None)


def add(embed: discord.Embed, name: str, value: str, inline: bool = True) -> None:
    if value:
        embed.add_field(name=name, value=shorten(value, FIELD_LIMIT), inline=inline)


def answer(text: str) -> discord.Embed:
    """A short reply; the ones that start with ❌ are red."""
    return discord.Embed(description=shorten(text, DESCRIPTION_LIMIT), colour=RED if text.startswith("❌") else GREEN)


def plain(embed: discord.Embed, limit: int = 2000) -> str:
    """The card as ordinary text, for channels where the bot may not send cards."""
    lines = [f"**{embed.title}**" if embed.title else "", embed.description or ""]
    lines += [f"**{f.name}:** {f.value}" for f in embed.fields]
    return shorten("\n".join(line for line in lines if line), limit)


# -- a VOD -------------------------------------------------------------------------

def _doing(job: dict) -> str:
    progress = job.get("progress")
    if not progress:
        return "Starting"
    if job.get("waiting"):
        return job["waiting"]
    stage, name = int(progress.get("stage") or 0), progress.get("stage_name") or "Working"
    if name.startswith("Download failed") or not 0 <= stage < len(DOING):
        return name
    what, done, total = job.get("doing") or ("", 0, 0)
    if stage == 6 and total:
        return f"Editing clip {min(done + 1, total)} of {total}"
    if stage == 4 and what == "look":
        return f"Looking at the picture of {done} of {total} moments"
    if stage == 4 and what == "write":
        return "Writing titles and captions"
    return f"{DOING[stage]}, {done} of {total}" if stage in (3, 4) and total else DOING[stage]


def _steps(job: dict) -> str:
    at = int((job.get("progress") or {}).get("stage") or 0)
    return "  ".join(f"{'✅' if i < at else '▶️' if i == at else '▫️'} {name}" for i, name in enumerate(STAGES))


def job_card(job: dict) -> discord.Embed:
    """The live status of one VOD."""
    status, clips = job.get("status", ""), len(job.get("clips") or [])
    colour = {"queued": BLUE, "running": YELLOW, "done": GREEN, "failed": RED}.get(status, GREY)
    if job.get("cancelling"):
        text, colour = "⏹ Cancelling…", GREY
    elif status == "queued":
        place = job.get("queue_position") or 0
        text = f"⏳ Waiting, number {place} in line" if place > 1 else "⏳ Up next"
    elif status == "running":
        pct = int((job.get("progress") or {}).get("percentage") or 0)
        text = f"**{esc(_doing(job))}**\n{bar(pct, 16)} {pct}%\n\n{_steps(job)}"
    elif status == "done":
        text = (f"✅ **{clips} clip{'s' if clips != 1 else ''} ready.** Keep or discard each one with its buttons."
                if clips else "✅ Done, but no highlights were found in this one.")
    elif status == "failed":
        text = f"❌ **Failed:** {esc(job.get('error') or 'unknown error')}"
    else:
        text = {"cancelled": "⏹ Cancelled", "expired": "🗑 Expired: the clips were cleaned up"}.get(status, status)
    embed = card(job_name(job), text, colour, job.get("source_url") or "")
    if job.get("cover"):
        embed.set_thumbnail(url=job["cover"])
    started, ended = float(job.get("created_at") or 0), float(job.get("finished_at") or 0)
    if status in ACTIVE:
        # Discord keeps "5 minutes ago" up to date by itself
        add(embed, "Added", f"<t:{int(started)}:R>" if started else "")
        left = job.get("left")
        add(embed, "Time left", ("Almost done" if left < 60 else f"About {fmt_length(left)}") if left is not None else "")
    elif ended:
        add(embed, "Took", fmt_length(job.get("elapsed") or ended - started))
    add(embed, "VOD length", fmt_length(job["length"]) if job.get("length") else "")
    add(embed, "Game", esc(job.get("game")))
    moments = job.get("moments") or {}
    if moments.get("checked"):
        add(embed, "Moments", f"{moments['kept']} good, {moments['dropped']} dropped")
    add(embed, "Good to know", "\n".join(f"⚠️ {esc(note)}" for note in job.get("notes") or []), inline=False)
    if job.get("source") == "channel":
        embed.set_footer(text="From your channel")
    return embed


# -- a clip ------------------------------------------------------------------------

def clip_status(clip: dict) -> str:
    review, upload = clip.get("review", "unreviewed"), clip.get("upload") or {}
    if review == "discarded":
        return "❌ Discarded. Its files are deleted after an hour; press Keep to undo."
    if upload.get("status") == "queued":
        return f"📤 In the upload queue: {upload_when(upload)}"
    if upload.get("status") == "uploading":
        return "📤 Uploading to YouTube…"
    if upload_result(clip):
        return upload_result(clip)
    if review == "kept":
        return "✅ Kept" + {"queued": ", making the Short…", "running": ", making the Short…", "done": ", Short ready",
                           "failed": ", but making the Short failed"}.get(clip.get("vertical_status", ""), "")
    return "👀 Keep or discard?"


def clip_card(clip: dict, total: int, note: str = "") -> discord.Embed:
    start, end = float(clip.get("start") or 0), float(clip.get("end") or 0)
    duration = clip.get("duration")
    text = [shorten(clip.get("description") or "", 1500), shorten(" ".join(clip.get("hashtags") or []), 500), note]
    review, posted = clip.get("review"), (clip.get("upload") or {}).get("status") == "done"
    colour = GREY if review == "discarded" else GREEN if review == "kept" or posted else BLUE
    embed = card(clip.get("title") or f"Clip {clip.get('rank', '?')}", "\n\n".join(t for t in text if t), colour)
    score = min(1.0, float(clip.get("score") or 0)) * 10
    add(embed, "Score", f"{bar(score * 10, 5)} {score:.1f}/10")
    add(embed, "Length", f"{round(float(duration) if duration is not None else end - start)} s")
    add(embed, "In the VOD", f"{fmt_time(start)} – {fmt_time(end)}")
    add(embed, "Why this one", shorten(" ".join((clip.get("reason") or "").split()), 300), inline=False)
    add(embed, "Status", clip_status(clip), inline=False)
    embed.set_footer(text=f"Clip {clip.get('rank', '?')} of {total}")
    return embed


# -- the pages of the menu -----------------------------------------------------------

def _numbered(lines: list[str], total: int | None = None) -> str:
    shown = [f"`{i:>2}` {line}" for i, line in enumerate(lines[:LISTED], 1)]
    more = (len(lines) if total is None else total) - len(shown)
    return "\n".join(shown + ([f"…and {more} more"] if more > 0 else []))


def _job_line(job: dict) -> str:
    name = f"**{esc(shorten(job_name(job), 80))}**"
    if job.get("status") == "queued":
        return f"⏳ {name}"
    pct = int((job.get("progress") or {}).get("percentage") or 0)
    return f"▶️ {name}\n{bar(pct)} {pct}% {esc(_doing(job))}"


def _channel_state(channel: dict) -> str:
    running = esc(channel.get("running"))
    if channel.get("stopping"):
        return f"⏹ Stopping **{running}**. It goes back to the top of the list."
    if channel.get("paused"):
        return f"⏸ Pausing when **{running}** is done" if running else "⏸ Paused"
    return f"▶️ Clipping **{running}**" if running else ""


def _channel_progress(channel: dict) -> str:
    total, done = channel.get("total") or 0, channel.get("done") or 0
    extra = "".join(f", {channel[k]} {k}" for k in ("failed", "skipped") if channel.get(k))
    return f"{bar(100 * done / total if total else 0, 16)} {done} of {total} VODs{extra}"


def home_card(jobs: list[dict], channel: dict, uploads: dict | None) -> discord.Embed:
    embed = card("🎬 Vod2Shorts", "Pick a page below, or press **Clip a VOD**.")
    running = [j for j in jobs if j.get("status") == "running"]
    waiting = len(jobs) - len(running)
    add(embed, "VODs", "\n".join([_job_line(j) for j in running[:3]] + ([f"⏳ {waiting} waiting"] if waiting else []))
        or "Nothing is running", inline=False)
    add(embed, "Channel", "\n".join(filter(None, [f"**{esc(channel['name'])}**", _channel_progress(channel),
                                                  _channel_state(channel)])) if channel.get("url") else "None set",
        inline=False)
    if uploads:
        clips = uploads.get("clips") or []
        text = ("YouTube isn't connected" if not uploads.get("connected") else
                f"{'⏸ Paused, ' if uploads.get('paused') else ''}{len(clips) or 'nothing'} waiting")
        if uploads.get("connected") and not uploads.get("paused") and clips:
            text += f"\nThe next one {upload_when(clips[0]['upload'])}" if clips[0]["upload"]["status"] == "queued" \
                else "\nUploading one now"
        add(embed, "YouTube uploads", text, inline=False)
    return embed


def jobs_card(jobs: list[dict]) -> discord.Embed:
    if not jobs:
        return card("📋 VODs", "Nothing is running or waiting.\nPress **Clip a VOD** to start one.", GREY)
    running = any(j.get("status") == "running" for j in jobs)
    return card("📋 VODs", "\n".join(_job_line(j) for j in jobs[:LISTED])
                + (f"\n…and {len(jobs) - LISTED} more" if len(jobs) > LISTED else ""), YELLOW if running else BLUE)


def channel_card(channel: dict) -> discord.Embed:
    if not channel.get("url"):
        return card("📺 Channel", "No channel is set. Every new upload of the one you pick is clipped by itself, "
                    "and its past videos one by one.", GREY)
    state = _channel_state(channel)
    embed = card(f"📺 {channel['name']}", "\n".join(filter(None, [_channel_progress(channel), state])),
                 GREY if channel.get("paused") else YELLOW if channel.get("running") else GREEN, channel["url"])
    coming = [esc(shorten(v["title"], 90)) for v in channel.get("up_next") or []]
    add(embed, "Up next", _numbered(coming, channel.get("left")) or "All caught up. New uploads start by themselves.",
        inline=False)
    add(embed, "Good to know", f"⚠️ {esc(channel['note'])}" if channel.get("note") else "", inline=False)
    if not channel.get("discord"):
        add(embed, "Clips aren't posted here", "Run `/channel set` in the Discord channel where they should go. "
            "Until then they're only on the web page.", inline=False)
    return embed


def uploads_card(body: dict) -> discord.Embed:
    clips, lines = body.get("clips") or [], []
    if not body.get("connected"):
        lines.append("⚠️ YouTube isn't connected. Do that under Settings on the web page.")
    elif body.get("paused"):
        lines.append("⏸ Uploads are paused.")
    if body.get("note"):
        lines.append(f"⚠️ {esc(body['note'])}")
    for clip in clips[:LISTED]:
        upload = clip["upload"]
        when = "uploading now" if upload["status"] == "uploading" else upload_when(upload)
        lines.append(f"📤 **{esc(shorten(clip['title'], 60))}**\n{when}")
    if len(clips) > LISTED:
        lines.append(f"…and {len(clips) - LISTED} more")
    if not clips:
        lines.append("Nothing waits to be uploaded.")
    on = body.get("connected") and not body.get("paused")
    return card("📤 YouTube uploads", "\n".join(lines), BLUE if on and clips else GREY)


GROUPS = {
    "Clips": ("top_n", "edit_style", "language", "download_quality", "cache_days"),
    "AI": ("llm_enabled", "llm_model", "vision_model", "whisper_model"),
    "The PC": ("idle_hands", "whisper_on_pc"),
    "YouTube uploads": ("uploads_per_day", "upload_hours", "time_zone", "upload_privacy", "uploads_paused"),
}


def setting_value(value) -> str:
    return ("on" if value else "off") if isinstance(value, bool) else str(value) or "not set"


def settings_card(body: dict) -> discord.Embed:
    settings = dict(body.get("settings") or {})
    embed = card("⚙️ Settings", "Pick one in the menu to change it. The web page uses the same ones.")
    groups = {name: [k for k in keys if k in settings] for name, keys in GROUPS.items()}
    groups["Other"] = [k for k in settings if not any(k in keys for keys in GROUPS.values())]
    for name, keys in groups.items():
        add(embed, name, "\n".join(f"`{k}` **{esc(setting_value(settings[k]))}**" for k in keys), inline=False)
    ends = body.get("endpoints") or {}
    names = (("ollama", "Ollama", "not set (OLLAMA_HOST in .env)"),
             ("whisper", "Transcription", "on the server's CPU (WHISPER_URL in .env)"),
             ("idle_hands", "Idle Hands", "not set (IDLE_HANDS_ADDRESS in .env)"))
    add(embed, "Addresses", "\n".join(f"{label}: {ends[key] or none}" for key, label, none in names if key in ends),
        inline=False)
    return embed


def downloads_card(cache: dict, now: float | None = None) -> discord.Embed:
    now = time.time() if now is None else now
    entries = list(reversed(cache.get("entries") or []))      # newest first
    if not entries:
        return card("🗄 Downloads", "No VODs are downloaded.", GREY)
    lines = []
    for e in entries[:LISTED]:
        days = max(0, int((float(e.get("expires_at") or 0) - now) // 86400))
        lines.append(f"**{esc(shorten(e.get('title') or e.get('url') or '', 80))}**\n"
                     f"{fmt_size(int(e.get('size_bytes') or 0))}, {days} day{'s' if days != 1 else ''} left")
    if len(entries) > LISTED:
        lines.append(f"…and {len(entries) - LISTED} more")
    embed = card("🗄 Downloads", "\n".join(lines))
    embed.set_footer(text=f"{len(entries)} VODs, {fmt_size(int(cache.get('total_bytes') or 0))} in total")
    return embed
