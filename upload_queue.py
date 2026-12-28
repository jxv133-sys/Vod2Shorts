"""The queue of kept clips going to YouTube, a steady few a day.

A clip put in goes up right away when it's within the upload hours and the last one
was long enough ago; otherwise it waits its turn. The gap between two uploads is the
upload hours divided by the uploads per day. Everything about a clip's upload is kept
on the clip, so a restart carries on where it was.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from datetime import datetime, timedelta, timezone
from types import ModuleType
from zoneinfo import ZoneInfo

from clip_text import text_fields
from youtube import DailyLimit, NotConnected, TryLater, YouTube, YouTubeError, video_details

logger = logging.getLogger(__name__)

TICK_SECONDS = 15
RETRY_SECONDS = 5 * 60
LIMIT_SECONDS = 6 * 3600
WAITING = ("queued", "uploading")


def _hours(settings: dict) -> tuple[int, int]:
    first, last = settings["upload_hours"].split("-")
    return int(first), int(last)


def gap_seconds(settings: dict) -> float:
    first, last = _hours(settings)
    return (last - first) * 3600 / settings["uploads_per_day"]


def next_time(after: float, settings: dict) -> float:
    """*after* itself if it's within the upload hours, else when they next begin."""
    zone = ZoneInfo(settings["time_zone"]) if settings["time_zone"] else timezone.utc
    first, last = _hours(settings)
    local = datetime.fromtimestamp(after, zone)
    if first <= local.hour < last:
        return after
    day = local.date() + timedelta(days=1 if local.hour >= last else 0)
    return datetime(day.year, day.month, day.day, first, tzinfo=zone).timestamp()


def schedule(count: int, now: float, last: float, settings: dict) -> list[float]:
    """When the next *count* uploads go up."""
    times: list[float] = []
    for _ in range(count):
        last = next_time(max(now, last + gap_seconds(settings)), settings)
        times.append(last)
    return times


class UploadQueue:
    def __init__(self, server: ModuleType, youtube: YouTube) -> None:
        self.server = server
        self.youtube = youtube
        self.blocked_until = 0.0
        self.note = ""                  # why nothing goes up right now
        self._ticking = threading.Lock()

    # -- what's in it --------------------------------------------------------

    def waiting(self) -> list[tuple]:
        """``(job, clip)`` in the order they go up; one that has begun comes first."""
        found = [(job, clip) for job in self.server._all_jobs() for clip in list(job.result_clips)
                 if clip.get("upload_status") in WAITING]
        return sorted(found, key=lambda f: (f[1]["upload_status"] != "uploading",
                                            f[1].get("upload_queued_at", 0.0)))

    def _last(self) -> float:
        return float(self.server._store.get_value("last_upload", 0.0))

    def times(self) -> dict[str, float]:
        """When each waiting clip goes up, by clip id. Nothing while paused."""
        settings = self.server._current_settings()
        queued = [c for _j, c in self.waiting() if c["upload_status"] == "queued"]
        if settings["uploads_paused"] or not queued:
            return {}
        now = max(time.time(), self.blocked_until)
        return dict(zip((c["clip_id"] for c in queued), schedule(len(queued), now, self._last(), settings)))

    # -- putting in and taking out -------------------------------------------

    def add(self, clip_id: str) -> dict:
        """Keep the clip and queue it.

        Raises:
            KeyError: no such clip.
            ValueError: it can't be uploaded, in words for the user.
        """
        if not self.youtube.connected:
            raise ValueError("YouTube isn't connected yet. Do that under Settings on the web page.")
        found = self.server._find_clip(clip_id)
        if found is None:
            raise KeyError(clip_id)
        job, clip = found
        if clip.get("uploaded_at"):
            raise ValueError("That clip is already uploaded")
        if clip.get("review") != "kept":
            self.server.set_clip_review(clip_id, "kept", time.time(), by="gui")
        with self.server._review_lock:
            if clip.get("upload_status") in WAITING:
                raise ValueError("That clip is already in the upload queue")
            clip.update(upload_status="queued", upload_queued_at=time.time(), upload_error="",
                        upload_note="", upload_session="", youtube_id="")
            self.server._mark_for_discord(clip)
        self.server._persist(job)
        return clip

    def remove(self, clip_id: str) -> dict:
        """Take a clip out again. Raises like ``add``."""
        found = self.server._find_clip(clip_id)
        if found is None:
            raise KeyError(clip_id)
        job, clip = found
        with self.server._review_lock:
            if clip.get("upload_status") == "uploading":
                raise ValueError("It's going up right now")
            if clip.get("upload_status") != "queued":
                raise ValueError("That clip isn't in the upload queue")
            clip["upload_status"] = ""
            self.server._mark_for_discord(clip)
        self.server._persist(job)
        return clip

    # -- the work ------------------------------------------------------------

    def _next(self, now: float) -> tuple | None:
        """The clip whose turn it is, claimed as uploading."""
        waiting = self.waiting()
        if waiting and waiting[0][1]["upload_status"] == "uploading":
            return waiting[0]
        settings = self.server._current_settings()
        if settings["uploads_paused"] or not waiting or schedule(1, now, self._last(), settings)[0] > now:
            return None
        for job, clip in waiting:
            with self.server._review_lock:
                # One whose Short is still being made lets the next go first
                if clip.get("upload_status") == "queued" and clip.get("vertical_status") == "done" \
                        and os.path.isfile(clip.get("vertical_path") or ""):
                    clip.update(upload_status="uploading", upload_session="")
                    return job, clip
        return None

    def tick(self, now: float) -> bool:
        """Upload the next clip if it's time. Returns whether one went up."""
        with self._ticking:
            if now < self.blocked_until:
                return False
            if not self.youtube.connected:
                self.note = self.youtube.problem if self.waiting() else ""
                return False
            self.note = ""
            turn = self._next(now)
            if turn is None:
                return False
            job, clip = turn
            try:
                video = self._upload(job, clip)
            except (TryLater, DailyLimit, NotConnected) as exc:
                self.note = str(exc)
                self.blocked_until = now + (LIMIT_SECONDS if isinstance(exc, DailyLimit) else RETRY_SECONDS)
                # Once part of it may be there, it has to be this same upload that carries on
                if not clip.get("upload_session"):
                    clip["upload_status"] = "queued"
                logger.warning("[Upload] %s; trying again later", exc)
                self.server._persist(job)
                return False
            except (YouTubeError, OSError) as exc:
                reason = str(exc) if isinstance(exc, YouTubeError) else "The Short's file can't be read"
                logger.warning("[Upload] A clip was refused: %s", reason)
                self._finish(job, clip, upload_status="failed", upload_error=reason[:300])
                return False
            self.server._store.set_value("last_upload", now)
            wanted = clip.get("upload_privacy", "")
            note = f"YouTube set it to {video['privacy']}, not {wanted}" \
                if video["privacy"] and video["privacy"] != wanted else ""
            self._finish(job, clip, upload_status="done", youtube_id=video["id"],
                         uploaded_at=time.time(), upload_note=note)
            logger.info("[Upload] A clip is on YouTube")
            return True

    def _upload(self, job, clip: dict) -> dict:
        path = clip["vertical_path"]
        session, resumed = clip.get("upload_session") or "", True
        if not session:
            resumed = False
            privacy = self.server._current_settings()["upload_privacy"]
            fields = text_fields(clip, job.video_title)
            session = self.youtube.start_upload(
                video_details(fields["title"], fields["description"], fields["hashtags"], privacy),
                os.path.getsize(path))
            clip.update(upload_session=session, upload_privacy=privacy)
            # Saved before the first byte, so a crash can't lead to posting it twice
            self.server._persist(job)
        return self.youtube.send(session, path, resumed)

    def _finish(self, job, clip: dict, **changes) -> None:
        with self.server._review_lock:
            clip.update(upload_session="", **changes)
            self.server._mark_for_discord(clip)
        self.server._persist(job)

    def run_forever(self) -> None:
        while True:
            try:
                self.tick(time.time())
            except Exception:  # noqa: BLE001
                logger.exception("[Upload] The upload queue stumbled")
            time.sleep(TICK_SECONDS)


def upload_view(clip: dict, at: float = 0.0) -> dict:
    """A clip's upload for the web page and the bot. *at*: when its turn is."""
    video = clip.get("youtube_id") or ""
    return {"status": clip.get("upload_status") or "", "at": at, "error": clip.get("upload_error") or "",
            "note": clip.get("upload_note") or "", "url": f"https://youtu.be/{video}" if video else ""}
