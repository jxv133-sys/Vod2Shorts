"""Downloading VODs for Discord jobs, with a cache that keeps them for a while.

- ``probe`` checks a link before anything is queued: only YouTube videos and
  Twitch VODs; no live streams, playlists or clips.
- ``fetch_vod`` downloads into ``<cache_dir>/<key>.<ext>`` (or reuses a
  cached copy that's good enough), reporting progress and honouring
  cancellation. A per-VOD lock stops two jobs downloading the same VOD at
  once, and downloads land in a temp folder first so the cache never holds a
  half-written file.
- ``expired_entries`` picks which cached files the daily cleanup deletes.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import threading
import time
import uuid
from typing import Callable

from pipeline.exceptions import PipelineError

logger = logging.getLogger(__name__)

# How long to wait before each new try of a failed download. Each carries on where
# the last one stopped.
RETRY_WAITS = (10, 60, 300)

# Trying again won't change these
_HOPELESS = re.compile(
    r"private video|members[- ]only|join this channel|been (removed|terminated|deleted)|does not exist|"
    r"video unavailable|no longer available|in your country|sign in|log ?in|confirm your age|subscriber|"
    r"unsupported url|not a valid url|copyright|no space left|HTTP Error (404|410)", re.I)

ALLOWED_EXTRACTORS = {"youtube", "twitch:vod"}


class VodRejected(PipelineError):
    """The link can't be used for a Discord job (the message says why)."""


class LinkUnreadable(VodRejected):
    """yt-dlp couldn't read the link: maybe a bad link, maybe the network."""


class DownloadCancelled(PipelineError):
    """The job was cancelled while its video was downloading."""


def _ydl(opts: dict):
    """Create a yt-dlp downloader (a seam for tests)."""
    import yt_dlp
    return yt_dlp.YoutubeDL(opts)


def _patience() -> dict:
    """yt-dlp options for riding out short hiccups. Used from Python it makes no
    second attempt at anything unless told to."""
    def wait(n):
        return min(2 ** n, 30)
    return {"retries": 5, "fragment_retries": 5, "extractor_retries": 3, "socket_timeout": 30,
            "retry_sleep_functions": {"http": wait, "fragment": wait}}


def _worth_retrying(exc: Exception) -> bool:
    text = str(exc)
    return "try again later" in text.lower() or not _HOPELESS.search(text)


def format_selector(max_height: int) -> str:
    return (
        f"bestvideo[height<={max_height}][ext=mp4]+bestaudio[ext=m4a]"
        f"/bestvideo[height<={max_height}]+bestaudio"
        f"/best[height<={max_height}]"
        f"/best"
    )


def make_progress_hook(
    progress_callback: Callable[[int], None] | None,
    cancel_event: threading.Event | None,
) -> Callable[[dict], None]:
    """A yt-dlp progress hook that reports 0–100 and stops on cancel."""

    def hook(d: dict) -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise DownloadCancelled("Cancelled by user")
        if progress_callback is None or d.get("status") != "downloading":
            return
        total = d.get("total_bytes") or d.get("total_bytes_estimate")
        done = d.get("downloaded_bytes")
        if total and done is not None:
            progress_callback(max(0, min(99, int(done * 100 / total))))

    return hook


def probe(url: str, cookies_file: str | None = None, any_site: bool = False) -> dict:
    """Read a link's metadata without downloading, and check it's a VOD we take.

    ``any_site`` skips the YouTube/Twitch check (the web GUI takes any site
    yt-dlp can read).

    Raises:
        VodRejected: with a message suitable for showing to the Discord user.
    """
    # extract_flat: a playlist link is answered from its listing alone, so it is
    # refused at once instead of after reading every video in it
    opts = {"quiet": True, "no_warnings": True, "noplaylist": True,
            "skip_download": True, "extract_flat": "in_playlist", **_patience()}
    if cookies_file:
        opts["cookiefile"] = cookies_file
    try:
        with _ydl(opts) as ydl:
            info = ydl.extract_info(url, download=False)
    except Exception as exc:  # noqa: BLE001 — yt-dlp raises many types
        raise LinkUnreadable(f"Couldn't read that link: {exc}") from exc

    if not info:
        raise VodRejected("Couldn't read that link")
    if info.get("_type") == "playlist":
        raise VodRejected("That's a playlist — send a link to a single video or VOD")
    if info.get("is_live"):
        raise VodRejected("That's a live stream — wait until it's over and send the VOD link")
    if not any_site and info.get("extractor") not in ALLOWED_EXTRACTORS:
        raise VodRejected("Send a YouTube video or Twitch VOD link "
                          f"(that link is from {info.get('extractor') or 'an unknown site'})")
    return info


def cache_key(info: dict) -> str:
    """A filesystem-safe key for one VOD, the same for every URL form of it."""
    site = re.sub(r"[^a-z0-9]", "", str(info.get("extractor_key", "")).lower())
    vid = re.sub(r"[^A-Za-z0-9_-]", "", str(info.get("id", "")))
    return f"{site}_{vid}"


_key_locks: dict[str, threading.Lock] = {}
_key_locks_guard = threading.Lock()


def _lock_for(key: str) -> threading.Lock:
    with _key_locks_guard:
        return _key_locks.setdefault(key, threading.Lock())


def fetch_vod(
    url: str,
    cache_dir: str,
    store,
    max_height: int,
    progress_callback: Callable[[int], None] | None = None,
    cancel_event: threading.Event | None = None,
    cookies_file: str | None = None,
    any_site: bool = False,
    on_retry: Callable[[str, float], None] | None = None,
) -> tuple[str, str]:
    """Return ``(path, title)`` of the VOD, downloading it unless cached.

    A cached copy is reused when its file exists and it was downloaded at
    ``max_height`` or above. ``height`` in the cache record is the quality cap
    the file was downloaded with (not the video's real height), so a source
    that only exists at 720p isn't downloaded again for every 1080p request.

    A failure that may pass is tried again after each of ``RETRY_WAITS``;
    ``on_retry(reason, seconds)`` is called before each wait.
    """
    def attempts(work):
        """``work(is_last_try)``, again after a failure that may pass."""
        for wait in (*RETRY_WAITS, None):
            if cancel_event is not None and cancel_event.is_set():
                raise DownloadCancelled("Cancelled by user")
            try:
                return work(wait is None)
            except DownloadCancelled:
                raise
            except Exception as exc:  # noqa: BLE001 — yt-dlp raises many types
                if cancel_event is not None and cancel_event.is_set():
                    raise DownloadCancelled("Cancelled by user") from exc
                refused = isinstance(exc, VodRejected) and not isinstance(exc, LinkUnreadable)
                if wait is None or refused or not _worth_retrying(exc):
                    raise
                logger.warning("[VodCache] %s; trying again in %ds", exc, wait)
                if on_retry:
                    on_retry(str(exc), wait)
                if cancel_event is not None:
                    cancel_event.wait(wait)
                else:
                    time.sleep(wait)

    info = attempts(lambda _last: probe(url, cookies_file, any_site))
    key = cache_key(info)
    title = str(info.get("title") or key)
    os.makedirs(cache_dir, exist_ok=True)

    with _lock_for(key):
        rec = store.cache_get(key)
        if rec and os.path.isfile(rec["path"]) and int(rec.get("height") or 0) >= max_height:
            logger.info("[VodCache] Using cached %s", rec["path"])
            if progress_callback:
                progress_callback(100)
            return rec["path"], rec.get("title") or title

        tmp_dir = os.path.join(cache_dir, f"{key}.part-{uuid.uuid4().hex[:8]}")
        os.makedirs(tmp_dir)
        try:
            opts = {
                "format": format_selector(max_height),
                "outtmpl": os.path.join(tmp_dir, "%(id)s.%(ext)s"),
                "merge_output_format": "mp4",
                "noplaylist": True,
                "quiet": True,
                "no_warnings": True,
                "progress_hooks": [make_progress_hook(progress_callback, cancel_event)],
                **_patience(),
            }
            if cookies_file:
                opts["cookiefile"] = cookies_file

            def download(last: bool) -> None:
                # A missing piece would leave a jump in the video, so that's only
                # accepted when nothing else worked
                with _ydl({**opts, "skip_unavailable_fragments": last}) as ydl:
                    ydl.extract_info(url, download=True)
            try:
                attempts(download)
            except DownloadCancelled:
                raise
            except Exception as exc:  # noqa: BLE001
                raise PipelineError(f"Download failed: {exc}") from exc

            files = [f for f in os.listdir(tmp_dir)
                     if not f.endswith((".part", ".ytdl")) and os.path.isfile(os.path.join(tmp_dir, f))]
            if not files:
                raise PipelineError("Download finished but no video file was written")
            # Merged output is the largest file if yt-dlp left pieces behind
            downloaded = max(files, key=lambda f: os.path.getsize(os.path.join(tmp_dir, f)))
            ext = os.path.splitext(downloaded)[1] or ".mp4"
            final_path = os.path.join(cache_dir, key + ext)
            os.replace(os.path.join(tmp_dir, downloaded), final_path)
            if rec and rec.get("path") != final_path and os.path.isfile(rec["path"]):
                os.remove(rec["path"])  # replaced by a higher-quality copy
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

        store.cache_put({
            "key": key, "url": url, "path": final_path, "title": title,
            "height": max_height, "size_bytes": os.path.getsize(final_path),
            "downloaded_at": time.time(),
        })
        if progress_callback:
            progress_callback(100)
        logger.info("[VodCache] Downloaded %s → %s", url, final_path)
        return final_path, title


VIDEO_EXTENSIONS = (".mp4", ".mkv", ".webm", ".mov", ".m4v", ".flv", ".ts")


def list_cached(cache_dir: str, store) -> list[dict]:
    """Downloaded VODs that can be used right now, oldest first.

    Index entries whose file is gone are left out. Video files in the cache
    folder that the index doesn't know about are included too (key = file
    name), so a VOD is never invisible because of a missing index row.
    """
    entries = []
    seen_paths = set()
    for rec in store.cache_list():
        path = rec.get("path") or ""
        if not os.path.isfile(path):
            continue
        seen_paths.add(os.path.abspath(path))
        entries.append({
            "key": rec.get("key", ""), "title": rec.get("title") or rec.get("key", ""),
            "url": rec.get("url", ""), "path": path,
            "size_bytes": os.path.getsize(path),
            "downloaded_at": float(rec.get("downloaded_at") or 0),
        })
    if os.path.isdir(cache_dir):
        for name in os.listdir(cache_dir):
            path = os.path.join(cache_dir, name)
            if (not os.path.isfile(path) or not name.lower().endswith(VIDEO_EXTENSIONS)
                    or os.path.abspath(path) in seen_paths):
                continue
            stem = os.path.splitext(name)[0]
            entries.append({"key": stem, "title": stem, "url": "", "path": path,
                            "size_bytes": os.path.getsize(path),
                            "downloaded_at": os.path.getmtime(path)})
    entries.sort(key=lambda e: e["downloaded_at"])
    return entries


def sweep_partial_downloads(cache_dir: str) -> int:
    """Delete ``<key>.part-*`` folders left by downloads a restart interrupted.

    Call only when no download can be running (at server start).
    """
    if not os.path.isdir(cache_dir):
        return 0
    removed = 0
    for name in os.listdir(cache_dir):
        path = os.path.join(cache_dir, name)
        if ".part-" in name and os.path.isdir(path):
            shutil.rmtree(path, ignore_errors=True)
            removed += 1
    return removed


def expired_entries(entries: list[dict], now: float, cache_days: int,
                    in_use: set[str]) -> list[dict]:
    """Cache entries at least ``cache_days`` old whose file no job is using."""
    limit = cache_days * 86400
    return [e for e in entries
            if float(e.get("downloaded_at") or 0) + limit <= now and e.get("path") not in in_use]
