"""Tests for vod_cache.py: link checks, the 10-day VOD cache, progress and cancel.

yt-dlp is replaced by a small fake that writes a file and calls the progress
hooks the way yt-dlp does, so no network is used.
"""

from __future__ import annotations

import os
import threading
import time
from unittest.mock import patch

import pytest

import vod_cache
from pipeline.exceptions import PipelineError
from store import Store
from vod_cache import (
    DownloadCancelled, VodRejected, cache_key, expired_entries, fetch_vod, probe,
)

YT_INFO = {"extractor": "youtube", "extractor_key": "Youtube", "id": "abc123",
           "title": "Big Stream", "ext": "mp4", "height": 720}


class FakeYDL:
    """Stands in for yt_dlp.YoutubeDL."""
    downloads = 0
    info = dict(YT_INFO)
    delay = 0.0
    lock = threading.Lock()

    def __init__(self, opts):
        self.opts = opts

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def extract_info(self, url, download=True):
        info = dict(type(self).info)
        if not download:
            return info
        with type(self).lock:
            type(self).downloads += 1
        path = self.opts["outtmpl"].replace("%(id)s", info["id"]).replace("%(ext)s", "mp4")
        for hook in self.opts.get("progress_hooks", []):
            hook({"status": "downloading", "downloaded_bytes": 50, "total_bytes": 100,
                  "filename": path})
        time.sleep(type(self).delay)
        with open(path, "wb") as fh:
            fh.write(b"video-bytes")
        for hook in self.opts.get("progress_hooks", []):
            hook({"status": "finished", "filename": path})
        return info


@pytest.fixture(autouse=True)
def fake_ytdlp(monkeypatch):
    FakeYDL.downloads = 0
    FakeYDL.info = dict(YT_INFO)
    FakeYDL.delay = 0.0
    monkeypatch.setattr(vod_cache, "_ydl", FakeYDL)
    yield FakeYDL


@pytest.fixture
def store(tmp_path):
    return Store(str(tmp_path / "v.db"))


# ---------------------------------------------------------------------------
# probe: which links are accepted
# ---------------------------------------------------------------------------

def test_probe_accepts_youtube_and_twitch_vod(fake_ytdlp):
    assert probe("https://youtu.be/abc123")["id"] == "abc123"
    fake_ytdlp.info = {"extractor": "twitch:vod", "extractor_key": "TwitchVod", "id": "v1",
                       "title": "t"}
    assert probe("https://www.twitch.tv/videos/1")["id"] == "v1"


def test_probe_rejects_live(fake_ytdlp):
    fake_ytdlp.info = {**YT_INFO, "is_live": True}
    with pytest.raises(VodRejected, match="live"):
        probe("https://youtu.be/abc123")


def test_probe_rejects_playlist(fake_ytdlp):
    fake_ytdlp.info = {"_type": "playlist", "extractor": "youtube:tab", "id": "PL1"}
    with pytest.raises(VodRejected, match="playlist"):
        probe("https://youtube.com/playlist?list=PL1")


def test_probe_rejects_twitch_clip(fake_ytdlp):
    fake_ytdlp.info = {"extractor": "twitch:clips", "extractor_key": "TwitchClips", "id": "c"}
    with pytest.raises(VodRejected, match="YouTube video or Twitch VOD"):
        probe("https://clips.twitch.tv/c")


def test_probe_unreadable_link(monkeypatch):
    class Broken(FakeYDL):
        def extract_info(self, url, download=True):
            raise RuntimeError("HTTP Error 404")
    monkeypatch.setattr(vod_cache, "_ydl", Broken)
    with pytest.raises(VodRejected, match="Couldn't read that link"):
        probe("https://youtu.be/gone")


def test_probe_passes_cookies_file(monkeypatch):
    seen = {}

    class Spy(FakeYDL):
        def __init__(self, opts):
            seen.update(opts)
            super().__init__(opts)
    monkeypatch.setattr(vod_cache, "_ydl", Spy)
    probe("https://youtu.be/abc123", cookies_file="/secrets/cookies.txt")
    assert seen["cookiefile"] == "/secrets/cookies.txt"


def test_cache_key_examples():
    assert cache_key({"extractor_key": "Youtube", "id": "dQw4w9WgXcQ"}) == "youtube_dQw4w9WgXcQ"
    assert cache_key({"extractor_key": "TwitchVod", "id": "v123"}) == "twitchvod_v123"
    assert cache_key({"extractor_key": "Youtube", "id": "../../etc"}) == "youtube_etc"


# ---------------------------------------------------------------------------
# fetch_vod: cache behaviour
# ---------------------------------------------------------------------------

def test_fetch_downloads_then_hits_cache(tmp_path, store, fake_ytdlp):
    cache_dir = str(tmp_path / "cache")
    progress: list[int] = []
    path1, title = fetch_vod("https://youtu.be/abc123", cache_dir, store, 720,
                             progress_callback=progress.append)
    assert title == "Big Stream"
    assert os.path.isfile(path1)
    assert os.path.dirname(path1) == cache_dir
    assert progress[-1] == 100 and 50 in progress
    assert store.cache_get("youtube_abc123")["path"] == path1

    path2, _ = fetch_vod("https://www.youtube.com/watch?v=abc123", cache_dir, store, 720)
    assert path2 == path1
    assert fake_ytdlp.downloads == 1
    # No temp download folders left behind
    assert sorted(os.listdir(cache_dir)) == ["youtube_abc123.mp4"]


def test_fetch_redownloads_for_higher_quality(tmp_path, store, fake_ytdlp):
    cache_dir = str(tmp_path / "cache")
    fetch_vod("https://youtu.be/abc123", cache_dir, store, 480)
    fetch_vod("https://youtu.be/abc123", cache_dir, store, 720)
    assert fake_ytdlp.downloads == 2
    assert store.cache_get("youtube_abc123")["height"] == 720


def test_fetch_lower_quality_reuses(tmp_path, store, fake_ytdlp):
    cache_dir = str(tmp_path / "cache")
    fetch_vod("https://youtu.be/abc123", cache_dir, store, 1080)
    fetch_vod("https://youtu.be/abc123", cache_dir, store, 480)
    assert fake_ytdlp.downloads == 1


def test_fetch_redownloads_when_cached_file_missing(tmp_path, store, fake_ytdlp):
    cache_dir = str(tmp_path / "cache")
    path, _ = fetch_vod("https://youtu.be/abc123", cache_dir, store, 720)
    os.remove(path)
    fetch_vod("https://youtu.be/abc123", cache_dir, store, 720)
    assert fake_ytdlp.downloads == 2


def test_concurrent_fetch_same_key_downloads_once(tmp_path, store, fake_ytdlp):
    fake_ytdlp.delay = 0.3
    cache_dir = str(tmp_path / "cache")
    results: list[str] = []

    def run():
        results.append(fetch_vod("https://youtu.be/abc123", cache_dir, store, 720)[0])

    threads = [threading.Thread(target=run) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert fake_ytdlp.downloads == 1
    assert len(set(results)) == 1 and os.path.isfile(results[0])


def test_cancel_during_download(tmp_path, store, fake_ytdlp):
    cache_dir = str(tmp_path / "cache")
    cancel = threading.Event()

    def progress(pct):
        if pct >= 50:
            cancel.set()

    with pytest.raises(DownloadCancelled):
        fetch_vod("https://youtu.be/abc123", cache_dir, store, 720,
                  progress_callback=progress, cancel_event=cancel)
    assert os.listdir(cache_dir) == []
    assert store.cache_get("youtube_abc123") is None


def test_rejected_link_never_downloads(tmp_path, store, fake_ytdlp):
    fake_ytdlp.info = {**YT_INFO, "is_live": True}
    with pytest.raises(VodRejected):
        fetch_vod("https://youtu.be/abc123", str(tmp_path / "c"), store, 720)
    assert fake_ytdlp.downloads == 0


# ---------------------------------------------------------------------------
# trying again
# ---------------------------------------------------------------------------

def _flaky(monkeypatch, errors, probe_errors=(), waits=(0, 0, 0)):
    """A downloader that fails with each of *errors* first, leaving a part behind."""
    errors, probe_errors, seen = list(errors), list(probe_errors), []

    class Flaky(FakeYDL):
        def extract_info(self, url, download=True):
            if not download:
                if probe_errors:
                    raise OSError(probe_errors.pop(0))
                return dict(YT_INFO)
            folder = os.path.dirname(self.opts["outtmpl"])
            seen.append((os.listdir(folder), self.opts["skip_unavailable_fragments"], self.opts["retries"]))
            if errors:
                open(os.path.join(folder, "abc123.mp4.part"), "wb").close()
                raise OSError(errors.pop(0))
            return super().extract_info(url, download)
    monkeypatch.setattr(vod_cache, "_ydl", Flaky)
    monkeypatch.setattr(vod_cache, "RETRY_WAITS", waits)
    return seen


def test_a_failed_download_carries_on(tmp_path, store, monkeypatch):
    seen = _flaky(monkeypatch, ["HTTP Error 403: Forbidden", "timed out"], ["Temporary failure in name resolution"])
    told = []
    path, _ = fetch_vod("https://youtu.be/abc123", str(tmp_path / "c"), store, 720,
                        on_retry=lambda why, wait: told.append(why))
    assert os.path.isfile(path) and len(told) == 3
    # The same folder each time, so what was downloaded is still there
    assert seen == [([], False, 5), (["abc123.mp4.part"], False, 5), (["abc123.mp4.part"], False, 5)]
    assert os.listdir(tmp_path / "c") == ["youtube_abc123.mp4"]


def test_it_gives_up_in_the_end_and_accepts_gaps_only_then(tmp_path, store, monkeypatch):
    seen = _flaky(monkeypatch, ["timed out"] * 9)
    with pytest.raises(PipelineError, match="Download failed: timed out"):
        fetch_vod("https://youtu.be/abc123", str(tmp_path / "c"), store, 720)
    assert [gaps for _, gaps, _ in seen] == [False, False, False, True]
    assert os.listdir(tmp_path / "c") == []


@pytest.mark.parametrize("error, tries", [
    ("Private video. Sign in if you've been granted access", 1),
    ("[Errno 28] No space left on device", 1),
    ("Video unavailable. This content isn't available, try again later.", 2)])
def test_only_what_may_pass_is_tried_again(tmp_path, store, monkeypatch, error, tries):
    seen = _flaky(monkeypatch, [error])
    try:
        fetch_vod("https://youtu.be/abc123", str(tmp_path / "c"), store, 720)
    except PipelineError:
        pass
    assert len(seen) == tries


def test_cancel_while_waiting_to_try_again(tmp_path, store, monkeypatch):
    seen = _flaky(monkeypatch, ["timed out"], waits=(60,))
    cancel = threading.Event()
    with pytest.raises(DownloadCancelled):
        fetch_vod("https://youtu.be/abc123", str(tmp_path / "c"), store, 720, cancel_event=cancel,
                  on_retry=lambda why, wait: cancel.set())
    assert len(seen) == 1


# ---------------------------------------------------------------------------
# expiry
# ---------------------------------------------------------------------------

def test_expired_entries():
    now = 100 * 86400.0
    old = {"key": "a", "path": "/c/a.mp4", "downloaded_at": now - 11 * 86400}
    old_in_use = {"key": "b", "path": "/c/b.mp4", "downloaded_at": now - 11 * 86400}
    fresh = {"key": "c", "path": "/c/c.mp4", "downloaded_at": now - 9 * 86400}
    exactly = {"key": "d", "path": "/c/d.mp4", "downloaded_at": now - 10 * 86400}
    result = expired_entries([old, old_in_use, fresh, exactly], now, 10, {"/c/b.mp4"})
    assert [e["key"] for e in result] == ["a", "d"]


# ---------------------------------------------------------------------------
# main.download_youtube_video (GUI link jobs) reports progress too
# ---------------------------------------------------------------------------

def test_download_youtube_video_reports_progress(tmp_path):
    import main

    class TitledYDL(FakeYDL):
        """main's output template names the file after the video title."""
        def __init__(self, opts):
            super().__init__({**opts, "outtmpl": opts["outtmpl"].replace("%(title).100s", "Big_Stream")})

        def prepare_filename(self, info):
            return self.opts["outtmpl"].replace("%(id)s", info["id"]).replace("%(ext)s", "mp4")

    seen: list[int] = []
    with patch("yt_dlp.YoutubeDL", TitledYDL):
        path = main.download_youtube_video("https://youtu.be/abc123", str(tmp_path), 720,
                                           progress_callback=seen.append)
    assert path == str(tmp_path / "Big_Stream.mp4")
    assert os.path.isfile(path)
    assert seen[-1] == 100 and 50 in seen


def test_download_youtube_video_cancel(tmp_path):
    import main

    cancel = threading.Event()
    cancel.set()
    with patch("yt_dlp.YoutubeDL", FakeYDL), pytest.raises(DownloadCancelled):
        main.download_youtube_video("https://youtu.be/abc123", str(tmp_path), 720,
                                    cancel_event=cancel)


def test_probe_reads_playlists_flat(monkeypatch):
    """A playlist must be refused quickly, without reading every video in it."""
    seen = {}

    class Spy(FakeYDL):
        def __init__(self, opts):
            seen.update(opts)
            super().__init__(opts)
    monkeypatch.setattr(vod_cache, "_ydl", Spy)
    probe("https://youtu.be/abc123")
    assert seen["extract_flat"] == "in_playlist"


def test_sweep_partial_downloads(tmp_path):
    cache = tmp_path / "vod_cache"
    cache.mkdir()
    (cache / "youtube_abc.mp4").write_bytes(b"done")
    part = cache / "youtube_xyz.part-1a2b3c4d"
    part.mkdir()
    (part / "xyz.mp4.part").write_bytes(b"half")

    removed = vod_cache.sweep_partial_downloads(str(cache))

    assert removed == 1
    assert not part.exists()
    assert (cache / "youtube_abc.mp4").exists()
    assert vod_cache.sweep_partial_downloads(str(tmp_path / "missing")) == 0
