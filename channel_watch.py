"""Clip a whole YouTube channel: new uploads as they come, past ones one by one.

The channel's list is read every half hour. When nothing else is running, the
newest video that wasn't clipped yet becomes a job, so new uploads go before
the backlog, and links someone pastes go before both.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import threading
import time
from types import ModuleType

import vod_cache
from pipeline.exceptions import PipelineError

logger = logging.getLogger(__name__)

MONTHS = 10
MAX_MONTHS = 60
SHORTEST = 180.0            # Shorts and trailers aren't worth clipping
CHECK_EVERY = 1800.0
TICK_SECONDS = 20.0
MAX_TRIES = 3
LONGEST_PAUSE = 12 * 3600.0
ENOUGH_SPACE = 20e9         # bytes; a long stream and its clips fit in this
SHOWN = 5                   # how many of the next videos the page shows at first
RECENT = 30                 # entries per tab that are always looked at: a stream may end late
DAY = 86400.0
STATE = "channel"
ACTIVE = ("queued", "running")

_LINK = re.compile(r"(?:https?://)?(?:(?:www|m)\.)?youtube\.com/"
                   r"(@[^/?#\s]+|(?:channel|c|user)/[^/?#\s]+)(?:[/?#]\S*)?", re.I)
_VIDEO_ID = re.compile(r"(?:[?&]v=|youtu\.be/|/live/|/shorts/)([\w-]{11})")
_NOT_PUBLIC = {"private", "premium_only", "subscriber_only", "needs_auth"}


def channel_url(raw: str) -> str:
    """The channel's address from a link to any of its pages, or its @name.

    Raises:
        ValueError: it isn't a YouTube channel.
    """
    raw = str(raw or "").strip()
    found = re.fullmatch(r"(@[^/?#\s]+)", raw) or _LINK.fullmatch(raw)
    if not found:
        raise ValueError("Send a link to a YouTube channel, like https://www.youtube.com/@name")
    return f"https://www.youtube.com/{found[1]}"


def video_id(url: str) -> str:
    found = _VIDEO_ID.search(url or "")
    return found[1] if found else ""


def free_space(path: str) -> float:
    return shutil.disk_usage(path).free


class _Quiet:
    """yt-dlp prints errors even when told to be quiet; they're raised anyway."""

    def debug(self, message): pass
    info = warning = error = debug


def _read_tab(url: str, cookies: str | None = None):
    """``(channel name, entries newest first)``; entries is None without such a tab.

    The entries are read page by page as they're used.
    """
    options = {"quiet": True, "no_warnings": True, "logger": _Quiet(), "extract_flat": "in_playlist",
               "socket_timeout": 30, "extractor_retries": 3,
               "extractor_args": {"youtubetab": {"approximate_date": [""]}}}
    if cookies:
        options["cookiefile"] = cookies
    try:
        info = vod_cache._ydl(options).extract_info(url, download=False, process=False)
    except Exception as exc:  # noqa: BLE001 — yt-dlp raises many types
        if "does not have a" in str(exc):
            return "", None
        if "404" in str(exc):
            raise PipelineError("There's no channel at that link") from exc
        raise PipelineError(f"Couldn't read the channel: {exc}") from exc
    return str(info.get("channel") or info.get("title") or ""), info.get("entries") or []


def list_videos(url: str, since: float, known: set[str] = frozenset(),
                cookies: str | None = None) -> tuple[str, list[dict]]:
    """The channel's name and its finished videos and streams since *since*, newest first.

    Reading a tab stops at *known* videos. YouTube only says roughly how long
    ago a video went up.

    Raises:
        PipelineError: the channel can't be read.
    """
    name, found, tabs, dated, usable = "", {}, 0, False, False
    for tab in ("videos", "streams"):
        title, entries = _read_tab(f"{url}/{tab}", cookies)
        if entries is None:
            continue
        tabs += 1
        name = name or title
        last, too_old = None, 0
        try:
            for i, entry in enumerate(entries):
                vid = str(entry.get("id") or "")
                if vid in known and i >= RECENT:
                    break
                last = entry.get("timestamp") or last
                if (entry.get("live_status") in ("is_live", "is_upcoming", "post_live")
                        or entry.get("availability") in _NOT_PUBLIC
                        or (entry.get("duration") or 0) < SHORTEST or not vid):
                    continue
                usable, dated = True, dated or last is not None
                if last is None:
                    continue
                if last < since:
                    too_old += 1
                    if too_old >= 5:
                        break
                    continue
                found.setdefault(vid, {"id": vid, "title": str(entry.get("title") or vid),
                                       "timestamp": float(last)})
        except Exception as exc:  # noqa: BLE001 — a later page failed
            raise PipelineError(f"Couldn't read the channel: {exc}") from exc
    if not tabs:
        raise PipelineError("That channel has no videos or streams, only Shorts or nothing at all")
    if usable and not dated:
        raise PipelineError("YouTube didn't say when the videos went up. Updating yt-dlp may help")
    return name, sorted(found.values(), key=lambda v: -v["timestamp"])


def _briefly(videos) -> list[dict]:
    return [{"id": v["id"], "title": v["title"], "timestamp": v["timestamp"]} for v in videos]


class ChannelWatch:
    """The channel being clipped, kept in the store so that it survives restarts."""

    def __init__(self, server: ModuleType) -> None:
        self._server = server
        self._lock = threading.RLock()
        self._wake = threading.Event()

    # -- what's remembered -------------------------------------------------

    def _load(self) -> dict:
        store = self._server._store
        return {"url": "", "name": "", "months": MONTHS, "since": 0.0, "discord_channel_id": "",
                "videos": [], "again_at": 0.0, "done": [], "failed": [], "tries": {}, "job": None, "check_at": 0.0,
                "check_note": "", "note": "", "pause_until": 0.0, "failures": 0,
                "paused": False, "back": "", "first": [], "skipped": [],
                **((store.get_value(STATE) if store else None) or {})}

    def _save(self, state: dict) -> None:
        self._server._store.set_value(STATE, state)

    def _by_video(self) -> dict[str, list]:
        found: dict[str, list] = {}
        for job in self._server._all_jobs():
            if video_id(job.source_url):
                found.setdefault(video_id(job.source_url), []).append(job)
        return found

    @staticmethod
    def _status(job) -> str:
        return str(getattr(job.status, "value", job.status))

    def _left(self, state: dict) -> list[dict]:
        """Videos to clip, in order: the ones put first, then the newest. Failed ones
        wait until the rest had a turn.
        Jobs from before everything was to be clipped again don't count."""
        done, jobs = {*state["done"], *state["skipped"]}, self._by_video()
        taken = {vid for vid, own in jobs.items()
                 if any(self._status(j) in ACTIVE or (self._status(j) not in ("failed", "cancelled")
                                                      and j.created_at >= state["again_at"]) for j in own)}
        left = [v for v in state["videos"] if v["id"] not in done and v["id"] not in taken]
        first = {vid: i for i, vid in enumerate(state["first"])}
        return sorted(left, key=lambda v: (first.get(v["id"], len(first)), state["tries"].get(v["id"], 0), -v["timestamp"]))

    # -- for the page and the bot --------------------------------------------

    def view(self, now: float | None = None) -> dict:
        state = self._load()
        if not state["url"]:
            return {"url": "", "months": state["months"]}
        now = time.time() if now is None else now
        left = self._left(state)
        everything = {v["id"] for v in state["videos"]}
        ids = everything - set(state["skipped"])
        job = self._running(state)
        failed = len(ids & set(state["failed"]))
        waiting = state["note"] if state["pause_until"] > now or not state["pause_until"] else ""
        return {"url": state["url"], "name": state["name"], "months": state["months"],
                "total": len(ids), "left": len(left), "done": len(ids) - len(left) - failed - bool(job),
                "failed": failed, "skipped": len(everything) - len(ids),
                "next": left[0]["title"] if left else "", "up_next": _briefly(left[:SHOWN]),
                "paused": state["paused"], "running": job.video_title if job else "",
                "stopping": bool(job and state["back"]),
                "note": waiting or state["check_note"], "discord": bool(state["discord_channel_id"])}

    def _running(self, state: dict):
        """The channel's own job, if it isn't finished yet."""
        job = self._server._get_job(state["job"]["id"]) if state["job"] else None
        return job if job and self._status(job) in ACTIVE else None

    def queue(self) -> dict:
        """Every video that's still to come, in order, and the skipped ones."""
        state = self._load()
        skipped = set(state["skipped"])
        return {"left": _briefly(self._left(state)),
                "skipped": _briefly(v for v in state["videos"] if v["id"] in skipped)}

    def pause(self, now_too: bool = False) -> dict:
        """Start nothing more until :meth:`resume`. The running VOD finishes, or with
        *now_too* it's stopped and goes back to the top of the list."""
        with self._lock:
            state = self._load()
            state["paused"] = True
            job = self._running(state)
            if now_too and job:
                state["back"] = state["job"]["video"]
                job.cancel_event.set()
            self._save(state)
        return self.view()

    def resume(self) -> dict:
        with self._lock:
            state = self._load()
            state.update(paused=False, pause_until=0.0, note="")
            self._save(state)
        self._wake.set()
        return self.view()

    def move(self, vid: str, action: str) -> dict:
        """Put a video ``first``, ``skip`` it, or ``restore`` a skipped one.

        Raises:
            ValueError: an unknown action, or a video that isn't on the list (any more).
        """
        if action not in ("first", "skip", "restore"):
            raise ValueError("Send first, skip or restore")
        with self._lock:
            state = self._load()
            here = state["skipped"] if action == "restore" else [v["id"] for v in self._left(state)]
            if vid not in here:
                raise ValueError("That VOD isn't on the list any more")
            for name in ("first", "skipped"):
                state[name] = [v for v in state[name] if v != vid]
            if action == "first":
                state["first"].insert(0, vid)
            elif action == "skip":
                state["skipped"].append(vid)
            self._save(state)
        return self.view()

    def set(self, url: str, months=MONTHS, discord_channel_id: str = "", now: float | None = None) -> dict:
        """Clip this channel from now on, and what it put up in the last *months* months.

        Raises:
            ValueError: not a channel, or months out of range.
            PipelineError: the channel can't be read; an earlier one stays.
        """
        url = channel_url(url)
        try:
            months = float(months)
        except (TypeError, ValueError):
            months = -1
        if not 0 <= months <= MAX_MONTHS:
            raise ValueError(f"Months must be a number from 0 to {MAX_MONTHS}")
        now = time.time() if now is None else now
        since = now - months * 30.44 * DAY - DAY      # dates are only good to the day
        name, videos = list_videos(url, since, cookies=os.environ.get("YTDLP_COOKIES_FILE") or None)
        with self._lock:
            state = self._load()
            state.update(url=url, name=name or url.rsplit("/", 1)[1], months=int(months) if months % 1 == 0 else months,
                         since=since, videos=videos, check_at=now + CHECK_EVERY, check_note="", note="",
                         pause_until=0.0, failures=0,
                         discord_channel_id=discord_channel_id or state["discord_channel_id"])
            self._save(state)
        self._wake.set()
        return self.view(now)

    def stop(self) -> dict:
        """Start no more. The running job finishes, and what was done is remembered."""
        with self._lock:
            state = self._load()
            state.update(url="", videos=[], note="", check_note="", paused=False)
            self._save(state)
        return self.view()

    def again(self, delete_old: bool = False, now: float | None = None) -> dict:
        """Clip every video of the channel again, from the newest. Downloads stay.

        *delete_old* deletes their old clips, except those kept or put on YouTube.

        Raises:
            ValueError: no channel is set.
        """
        now = time.time() if now is None else now
        with self._lock:
            state = self._load()
            if not state["url"]:
                raise ValueError("Set a channel first")
            state.update(again_at=now, done=[], failed=[], tries={}, note="", pause_until=0.0, failures=0)
            self._save(state)
        deleted = 0
        if delete_old:
            jobs = self._by_video()
            for video in state["videos"]:
                deleted += sum(self._server.delete_unkept(job) for job in jobs.get(video["id"], [])
                               if self._status(job) not in ACTIVE)
        self._wake.set()
        return {**self.view(now), "deleted": deleted}

    # -- the work --------------------------------------------------------------

    def run_forever(self) -> None:
        while True:
            try:
                self.tick(time.time())
            except Exception:  # noqa: BLE001 — keep the loop alive
                logger.exception("[Channel] Checking failed")
            self._wake.wait(TICK_SECONDS)
            self._wake.clear()

    def tick(self, now: float) -> None:
        with self._lock:
            state = self._load()
            self._settle(state, now)
            self._save(state)
        if not state["url"]:
            return
        if now >= state["check_at"]:
            self._check(state["url"], now)
        with self._lock:
            state = self._load()
            if state["url"]:
                self._start_next(state, now)
                self._save(state)

    def _settle(self, state: dict, now: float) -> None:
        """Note what became of the job that was started last."""
        if not state["job"]:
            return
        vid, job = state["job"]["video"], self._server._get_job(state["job"]["id"])
        status = self._status(job) if job else "done"
        if status in ACTIVE:
            return
        state["job"] = None
        back, state["back"] = state["back"], ""
        if back == vid and status == "cancelled":
            # Stopped by a pause: it gets its turn again, before the others
            state["first"] = [vid, *(v for v in state["first"] if v != vid)]
            if job and not job.result_clips:
                self._server.forget_job(job.job_id)
            return
        if status != "failed":
            state["done"].append(vid)
            if status != "cancelled":
                state.update(failures=0, note="", pause_until=0.0)
            return
        tries = state["tries"][vid] = state["tries"].get(vid, 0) + 1
        restarted = job.error == self._server.INTERRUPTED_ERROR
        hopeless = not vod_cache._worth_retrying(job.error)
        if hopeless or tries >= MAX_TRIES:
            state["done"].append(vid)
            state["failed"].append(vid)
        if restarted or hopeless:
            return
        # It may be the PC or the network, and then the next one would fail as well
        state["failures"] += 1
        pause = min(LONGEST_PAUSE, 3600.0 * 2 ** (state["failures"] - 1))
        state.update(pause_until=now + pause,
                     note=f"The last VOD failed: {job.error.rstrip('. ')}. Going on in {pause / 3600:.0f} h.")

    def _check(self, url: str, now: float) -> None:
        """Look for new videos. The list is read without the lock: it takes a while."""
        state = self._load()
        note, videos = "", []
        try:
            _, videos = list_videos(url, state["since"], {v["id"] for v in state["videos"]},
                                    os.environ.get("YTDLP_COOKIES_FILE") or None)
        except PipelineError as exc:
            note = f"Looking for new videos failed: {exc}"
            logger.warning("[Channel] %s", note)
        with self._lock:
            state = self._load()
            if state["url"] != url:
                return
            have = {v["id"] for v in state["videos"]}
            state["videos"] += [v for v in videos if v["id"] not in have]
            state.update(check_at=now + CHECK_EVERY, check_note=note)
            self._save(state)

    def _start_next(self, state: dict, now: float) -> None:
        if state["paused"] or state["job"] or now < state["pause_until"]:
            return
        if any(self._status(j) in ACTIVE for j in self._server._all_jobs()):
            return
        left = self._left(state)
        state.update(pause_until=0.0, note="")
        if not left:
            return
        free = free_space(str(self._server.DATA_DIR))
        if free < ENOUGH_SPACE:
            state["note"] = (f"Waiting for disk space: {free / 1e9:.0f} GB is free and {ENOUGH_SPACE / 1e9:.0f} GB "
                             "is needed. Downloaded VODs go after the days set in Settings.")
            return
        video = left[0]
        try:
            job = self._server._create_url_job(f"https://www.youtube.com/watch?v={video['id']}", "channel", {},
                                               state["discord_channel_id"])
        except PipelineError as exc:
            state["note"] = f"Can't start the next VOD: {exc}"
            return
        job.video_title = job.video_title or video["title"]
        self._server._persist(job)
        state["job"] = {"id": job.job_id, "video": video["id"]}
        state["first"] = [v for v in state["first"] if v != video["id"]]
        # A failed try with nothing to show makes way for this one
        for old in self._by_video().get(video["id"], []):
            if old is not job and self._status(old) == "failed" and not old.result_clips:
                self._server.forget_job(old.job_id)
