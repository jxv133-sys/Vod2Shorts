"""Tests for the web server's persistence, download stage, review rules and
maintenance (the server side of the Discord bot)."""

from __future__ import annotations

import json
import os
import threading
import time
from unittest.mock import patch

import pytest

import web_server
from config import Config
from pipeline.edit_plan import EditPlan, build_plan
from pipeline.exceptions import ShortsFormattingError
from pipeline.models import Clip, LLMMetadata, ScoredSegment, Segment, Transcript
from store import Store
from web_server import Job, JobStatus

DAY = 86400.0


@pytest.fixture(autouse=True)
def server(tmp_path, monkeypatch):
    for name in ("uploads", "output", "data"):
        (tmp_path / name).mkdir()
    monkeypatch.setattr(web_server, "UPLOADS_DIR", tmp_path / "uploads")
    monkeypatch.setattr(web_server, "OUTPUT_DIR", tmp_path / "output")
    monkeypatch.setattr(web_server, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(web_server, "_store", Store(str(tmp_path / "data" / "v.db")))
    monkeypatch.setattr(web_server, "_run_pipeline_for_job", lambda job: None)
    with web_server._jobs_lock:
        web_server._jobs.clear()
    yield tmp_path
    with web_server._jobs_lock:
        web_server._jobs.clear()


@pytest.fixture
def client():
    web_server.app.config["TESTING"] = True
    with web_server.app.test_client() as c:
        yield c


def _clip_files(out_dir, name):
    base = os.path.join(out_dir, name)
    for suffix in (".mp4", ".srt", "_why_chosen.txt", "_thumb.jpg", "_preview.mp4",
                   "_clean.mp4", "_vertical.mp4"):
        with open(base + suffix, "w") as fh:
            fh.write("why text" if suffix == "_why_chosen.txt" else "x")
    return base


def _done_job(tmp_path, source="discord", n=2, finished_ago=0.0, job_id="job-1") -> Job:
    out = tmp_path / "output" / f"VOD_{job_id}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "transcript.json").write_text(json.dumps({"segments": []}))
    clips = []
    for i in range(n):
        base = _clip_files(str(out), f"clip_{i + 1}_{i * 60}s")
        clips.append({
            "clip_id": f"{job_id}-c{i + 1}", "rank": i + 1,
            "path": base + ".mp4", "name": os.path.basename(base) + ".mp4",
            "why_chosen": "why text", "report_path": base + "_why_chosen.txt",
            "thumbnail_path": base + "_thumb.jpg", "start": i * 60.0, "end": i * 60.0 + 30,
            "timestamp_range": "", "duration": "30s", "score": "0.80", "title": "",
            "review": "unreviewed", "reviewed_at": 0.0, "discard_after": 0.0,
            "vertical_status": "none", "vertical_path": None, "discord_message_id": "",
        })
    job = Job(job_id=job_id, video_path=str(tmp_path / "data" / "src.mp4"),
              config=Config(work_dir=str(tmp_path / "work"), output_dir=str(out)))
    job.status = JobStatus.DONE
    job.source = source
    job.finished_at = time.time() - finished_ago
    job.result_clips = clips
    web_server._register_job(job)
    web_server._persist(job)
    return job


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def test_job_persists_and_reloads(server):
    _done_job(server)
    with web_server._jobs_lock:
        web_server._jobs.clear()

    web_server._load_jobs_from_store()

    job = web_server._get_job("job-1")
    assert job is not None and job.status == JobStatus.DONE and job.source == "discord"
    assert [c["clip_id"] for c in job.result_clips] == ["job-1-c1", "job-1-c2"]
    assert job.result_clips[0]["why_chosen"] == "why text"


def test_running_job_marked_failed_on_reload(server):
    job = Job(job_id="run-1", video_path="", config=Config(work_dir=str(server)))
    job.status = JobStatus.RUNNING
    job.source = "discord"
    web_server._register_job(job)
    web_server._persist(job)
    with web_server._jobs_lock:
        web_server._jobs.clear()

    web_server._load_jobs_from_store()

    job = web_server._get_job("run-1")
    assert job.status == JobStatus.FAILED
    assert job.error == "Server restarted while this job was running"
    # And the failure itself was saved
    assert web_server._store.load_jobs()[0]["status"] == "failed"


# ---------------------------------------------------------------------------
# Link jobs: the download runs inside the job
# ---------------------------------------------------------------------------

def test_gui_url_job_returns_immediately(client, monkeypatch):
    release = threading.Event()
    monkeypatch.setattr(web_server.vod_cache, "fetch_vod",
                        lambda *a, **k: release.wait(5) or ("/never", "T"))
    t0 = time.time()
    resp = client.post("/api/jobs", data={"youtube_url": "https://youtu.be/abc"})
    release.set()
    assert time.time() - t0 < 1.0
    assert resp.status_code == 201
    body = json.loads(resp.data)
    assert body["status"] == JobStatus.QUEUED
    job = web_server._get_job(body["job_id"])
    assert job.source == "gui-url" and job.source_url == "https://youtu.be/abc"


def _fake_render(clip, words, loudness, source, out, config, **k):
    open(out, "w").close()
    return build_plan(clip, words, loudness, config.edit_style)


def _patch_pipeline_stages(monkeypatch, tmp_path):
    """Replace every stage after the download with a cheap fake."""
    seg = Segment(0.0, 5.0, "hello")
    transcript = Transcript([seg])
    scored = [ScoredSegment(seg, 0.5, 0.5, 0.9, 0.9,
                            llm_metadata=LLMMetadata("Insane clutch", "d", []))]
    clip = Clip(start=0.0, end=5.0, score=0.9, rank=1, segment_indices=[0])

    def extract(config, clips, video):
        os.makedirs(config.output_dir, exist_ok=True)
        path = os.path.join(config.output_dir, "clip_1_0s.mp4")
        open(path, "w").close()
        return [path]

    def report(clip, scored, transcript, clip_path, config):
        path = os.path.splitext(clip_path)[0] + "_why_chosen.txt"
        open(path, "w").write("report")
        return path

    monkeypatch.setattr(web_server, "extract_audio", lambda c, v: str(tmp_path / "a.wav"))
    monkeypatch.setattr(web_server, "transcribe", lambda c, w, **k: transcript)
    monkeypatch.setattr(web_server, "score_segments", lambda c, t, w, **k: scored)
    monkeypatch.setattr(web_server, "pick_clips", lambda *a, **k: [clip])
    monkeypatch.setattr(web_server, "render_with_fallback", _fake_render)
    monkeypatch.setattr(web_server, "extract_clips", extract)
    monkeypatch.setattr(web_server, "generate_subtitles", lambda c, cl, t, p: p)
    monkeypatch.setattr(web_server, "generate_report", report)
    monkeypatch.setattr(web_server, "generate_thumbnail", lambda p: None)
    monkeypatch.setattr(web_server, "_get_video_duration", lambda p: 60.0)


def _discord_job(server, **settings) -> Job:
    if settings:
        web_server._store.update_settings(settings)
    return web_server._create_url_job("https://youtu.be/abc", "discord", {}, "chan-1")


def test_discord_job_download_stage_sets_title_and_folder(server, monkeypatch):
    _patch_pipeline_stages(monkeypatch, server)
    src = server / "data" / "youtube_abc.mp4"
    src.write_bytes(b"v")
    calls = {}

    def fake_fetch(url, cache_dir, store, max_height, progress_callback=None,
                   cancel_event=None, cookies_file=None, any_site=False, on_retry=None):
        calls.update(url=url, cache_dir=cache_dir, max_height=max_height)
        progress_callback(40)
        return str(src), "My VOD"

    monkeypatch.setattr(web_server.vod_cache, "fetch_vod", fake_fetch)
    job = _discord_job(server, download_quality="480")
    web_server._execute_pipeline(job)

    assert job.status == JobStatus.DONE, job.error
    assert calls["max_height"] == 480
    assert calls["cache_dir"] == str(server / "data" / "vod_cache")
    assert job.video_title == "My VOD"
    assert os.path.basename(job.config.output_dir).startswith("My_VOD_")
    assert os.path.dirname(job.config.output_dir) == str(server / "output")
    assert job.config.burn_subtitles is False and job.config.edit_style == "clean"
    clip = job.result_clips[0]
    assert clip["title"] == "Insane clutch"
    assert clip["review"] == "unreviewed" and clip["vertical_status"] == "done"
    assert os.path.isfile(clip["vertical_path"]) and clip["edit_plan"]["ranges"]
    assert clip["hashtags"] is None  # no judge, so the default applies
    assert len(clip["clip_id"]) == 32
    assert job.finished_at > 0


def test_discord_job_keeps_cached_source(server, monkeypatch):
    _patch_pipeline_stages(monkeypatch, server)
    src = server / "data" / "youtube_abc.mp4"
    src.write_bytes(b"v")
    monkeypatch.setattr(web_server.vod_cache, "fetch_vod", lambda *a, **k: (str(src), "T"))
    monkeypatch.setattr(web_server, "CLEANUP_UPLOADS", True)
    job = _discord_job(server)
    web_server._execute_pipeline(job)
    assert src.exists()


def test_discord_job_cancelled_during_download(server, monkeypatch):
    def fake_fetch(*a, **k):
        raise web_server.vod_cache.DownloadCancelled("Cancelled by user")
    monkeypatch.setattr(web_server.vod_cache, "fetch_vod", fake_fetch)
    job = _discord_job(server)
    web_server._execute_pipeline(job)
    assert job.status == JobStatus.CANCELLED


def test_discord_job_settings_applied(server):
    web_server._store.update_settings({"top_n": "3", "whisper_model": "small", "language": "en"})
    job = web_server._create_url_job("https://youtu.be/abc", "discord", {"top_n": 7}, "c")
    assert job.config.top_n_clips == 7
    assert job.config.whisper_model == "small"
    assert job.config.language == "en"
    assert job.discord_channel_id == "c"


# ---------------------------------------------------------------------------
# Review rules
# ---------------------------------------------------------------------------

def test_review_rules(server, monkeypatch):
    monkeypatch.setattr(web_server, "_queue_vertical", lambda job, clip: None)
    _done_job(server)
    now = 1000.0
    clip = web_server.set_clip_review("job-1-c1", "discarded", now)
    assert clip["review"] == "discarded" and clip["discard_after"] == now + 3600
    clip = web_server.set_clip_review("job-1-c1", "kept", now + 60)
    assert clip["review"] == "kept" and clip["discard_after"] == 0.0
    clip = web_server.set_clip_review("job-1-c1", "unreviewed", now + 120)
    assert clip["review"] == "unreviewed"
    with pytest.raises(ValueError):
        web_server.set_clip_review("job-1-c1", "maybe", now)
    with pytest.raises(KeyError):
        web_server.set_clip_review("nope", "kept", now)


def test_keep_queues_vertical_once(server, monkeypatch):
    job = _done_job(server)
    made = []

    def fake_make(src, out, config, transcript, start, end):
        made.append(src)
        open(out, "w").close()
        return out

    monkeypatch.setattr(web_server, "make_vertical", fake_make)
    web_server.set_clip_review("job-1-c1", "kept", 1.0)
    web_server.set_clip_review("job-1-c1", "kept", 2.0)
    web_server._vertical_queue.join()

    clip = job.result_clips[0]
    assert len(made) == 1
    assert made[0].endswith("clip_1_0s_clean.mp4")
    assert clip["vertical_status"] == "done"
    assert clip["vertical_path"].endswith("clip_1_0s_vertical.mp4")
    assert not os.path.exists(made[0])  # clean copy removed after the vertical exists


def test_failed_edit_keeps_the_clip_and_is_retried_on_keep(server, monkeypatch):
    _patch_pipeline_stages(monkeypatch, server)
    src = server / "data" / "v.mp4"
    src.write_bytes(b"v")
    monkeypatch.setattr(web_server.vod_cache, "fetch_vod", lambda *a, **k: (str(src), "T"))

    def broken(*a, **k):
        raise ShortsFormattingError("no ffmpeg today")
    monkeypatch.setattr(web_server, "render_with_fallback", broken)
    job = _discord_job(server)
    web_server._execute_pipeline(job)
    clip = job.result_clips[0]
    assert job.status == JobStatus.DONE
    assert clip["vertical_status"] == "failed" and "no ffmpeg" in clip["short_error"]

    rendered = []

    def fake_render(plan, source, out, config, offset=0.0, **k):
        rendered.append((source, offset))
        open(out, "w").close()
    monkeypatch.setattr(web_server, "render_plan", fake_render)
    web_server.set_clip_review(clip["clip_id"], "kept", 1.0)
    web_server._vertical_queue.join()
    assert rendered == [(str(src), 0.0)]
    assert clip["vertical_status"] == "done" and clip["short_error"] == ""


def test_retry_uses_the_original_clip_once_the_vod_is_gone(server, monkeypatch):
    job = _done_job(server)
    clip = job.result_clips[0]
    clip.update(edit_plan=EditPlan("off", [[40, 60]]).to_dict(), start=40.0, vertical_status="failed")
    job.video_path = "/gone.mp4"
    seen = []
    monkeypatch.setattr(web_server, "render_plan",
                        lambda plan, source, out, config, offset, **k: seen.append((source, offset)))
    web_server._render_vertical(job, clip)
    assert seen == [(clip["path"], 40.0)]


def test_review_is_saved(server, monkeypatch):
    monkeypatch.setattr(web_server, "_queue_vertical", lambda job, clip: None)
    _done_job(server)
    web_server.set_clip_review("job-1-c2", "kept", 1.0)
    clips = web_server._store.load_jobs()[0]["clips"]
    assert [c["review"] for c in clips] == ["unreviewed", "kept"]


def test_find_clip_by_message(server):
    job = _done_job(server)
    job.result_clips[1]["discord_message_id"] = "999"
    found = web_server._find_clip_by_message("999")
    assert found is not None and found[1]["clip_id"] == "job-1-c2"
    assert web_server._find_clip_by_message("nope") is None


# ---------------------------------------------------------------------------
# Maintenance
# ---------------------------------------------------------------------------

def test_maintenance_deletes_discarded_after_grace(server, monkeypatch):
    monkeypatch.setattr(web_server, "_queue_vertical", lambda job, clip: None)
    job = _done_job(server)
    path = job.result_clips[0]["path"]
    web_server.set_clip_review("job-1-c1", "discarded", 1000.0)

    web_server.maintenance_tick(1000.0 + 3599)
    assert os.path.exists(path)

    counts = web_server.maintenance_tick(1000.0 + 3601)
    assert counts["discarded"] == 1
    base = os.path.splitext(path)[0]
    for suffix in (".mp4", ".srt", "_why_chosen.txt", "_thumb.jpg", "_preview.mp4",
                   "_clean.mp4", "_vertical.mp4"):
        assert not os.path.exists(base + suffix), suffix
    assert [c["clip_id"] for c in job.result_clips] == ["job-1-c2"]
    assert [c["clip_id"] for c in web_server._store.load_jobs()[0]["clips"]] == ["job-1-c2"]


def test_maintenance_never_deletes_kept(server, monkeypatch):
    monkeypatch.setattr(web_server, "_queue_vertical", lambda job, clip: None)
    job = _done_job(server, finished_ago=30 * DAY)
    kept_path = job.result_clips[0]["path"]
    unreviewed_path = job.result_clips[1]["path"]
    web_server.set_clip_review("job-1-c1", "kept", time.time())

    counts = web_server.maintenance_tick(time.time())

    assert counts["expired"] == 1
    assert os.path.exists(kept_path)
    assert not os.path.exists(unreviewed_path)
    assert job.status == JobStatus.DONE


def test_maintenance_expires_job_with_nothing_kept(server):
    job = _done_job(server, finished_ago=11 * DAY)
    out_dir = job.config.output_dir
    web_server.maintenance_tick(time.time())
    assert job.status == JobStatus.EXPIRED
    assert job.result_clips == []
    assert not os.path.exists(out_dir)


def test_maintenance_keeps_recent_unreviewed(server):
    job = _done_job(server, finished_ago=9 * DAY)
    web_server.maintenance_tick(time.time())
    assert len(job.result_clips) == 2


def test_maintenance_skips_gui_jobs(server):
    job = _done_job(server, source="upload", finished_ago=30 * DAY)
    web_server.maintenance_tick(time.time())
    assert len(job.result_clips) == 2
    assert os.path.exists(job.result_clips[0]["path"])


def test_maintenance_vod_cache_respects_in_use(server):
    cache = server / "data" / "vod_cache"
    cache.mkdir()
    old, busy = cache / "old.mp4", cache / "busy.mp4"
    old.write_bytes(b"x")
    busy.write_bytes(b"x")
    long_ago = time.time() - 11 * DAY
    for key, path in (("old", old), ("busy", busy)):
        web_server._store.cache_put({"key": key, "url": "u", "path": str(path), "title": key,
                                     "height": 720, "size_bytes": 1, "downloaded_at": long_ago})
    running = Job(job_id="r", video_path=str(busy), config=Config(work_dir=str(server)))
    running.status = JobStatus.RUNNING
    web_server._register_job(running)

    counts = web_server.maintenance_tick(time.time())

    assert counts["vod_cache"] == 1
    assert not old.exists() and busy.exists()
    assert [e["key"] for e in web_server._store.cache_list()] == ["busy"]


# ---------------------------------------------------------------------------
# API / GUI data
# ---------------------------------------------------------------------------

def test_job_detail_exposes_review_and_progress(client, server):
    job = _done_job(server)
    job.result_clips[0]["review"] = "kept"
    job.result_clips[0]["vertical_status"] = "done"
    job.result_clips[0]["vertical_path"] = os.path.splitext(job.result_clips[0]["path"])[0] + "_vertical.mp4"
    job.add_progress(2, 7, "Transcription", 40)

    detail = json.loads(client.get("/api/jobs/job-1").data)

    assert detail["source"] == "discord"
    assert detail["progress"] == {"stage": 2, "total": 7, "stage_name": "Transcription",
                                  "percentage": 40}
    c0 = detail["clips"][0]
    assert c0["clip_id"] == "job-1-c1" and c0["review"] == "kept"
    assert c0["shorts_download_url"] == "/api/jobs/job-1/clips/0/download?clip_id=job-1-c1&vertical=1"
    assert detail["clips"][1]["shorts_download_url"] is None

    resp = client.get(c0["shorts_download_url"])
    assert resp.status_code == 200
    assert "vertical" in resp.headers["Content-Disposition"]


def test_delete_endpoint_removes_preview_and_clean_copy(client, server):
    job = _done_job(server)
    base = os.path.splitext(job.result_clips[0]["path"])[0]
    resp = client.delete("/api/jobs/job-1/clips/0/delete")
    assert resp.status_code == 200
    assert not os.path.exists(base + "_preview.mp4")
    assert not os.path.exists(base + "_clean.mp4")
    assert len(web_server._store.load_jobs()[0]["clips"]) == 1


# ---------------------------------------------------------------------------
# Clip identity in GUI requests (indexes shift when maintenance removes clips)
# ---------------------------------------------------------------------------

def test_delete_with_stale_clip_id_is_refused(client, server):
    job = _done_job(server, n=3)
    target = job.result_clips[1]
    # The page still thinks index 1 is clip 1 (it was removed in the background)
    resp = client.delete("/api/jobs/job-1/clips/1/delete?clip_id=job-1-c1")
    assert resp.status_code == 409
    assert len(job.result_clips) == 3
    assert os.path.exists(target["path"])


def test_delete_with_matching_clip_id(client, server):
    job = _done_job(server, n=3)
    resp = client.delete("/api/jobs/job-1/clips/1/delete?clip_id=job-1-c2")
    assert resp.status_code == 200
    assert [c["clip_id"] for c in job.result_clips] == ["job-1-c1", "job-1-c3"]


def test_job_detail_urls_name_the_clip(client, server):
    _done_job(server, n=2)
    clips = client.get("/api/jobs/job-1").get_json()["clips"]
    assert clips[1]["download_url"].endswith("/clips/1/download?clip_id=job-1-c2")
    assert client.get(clips[1]["download_url"]).status_code == 200
    assert client.get("/api/jobs/job-1/clips/1/download?clip_id=job-1-c1").status_code == 409


def test_concurrent_saves_never_leave_a_stale_review(server, monkeypatch):
    """A save that snapshotted the clips before a review must not land after it."""
    job = _done_job(server, n=1)
    store = web_server._store
    original = store.save_clips
    first_snapshot_taken = threading.Event()
    release = threading.Event()
    calls = []

    def slow_save(job_id, clips):
        calls.append(1)
        snapshot = [dict(c) for c in clips]
        if len(calls) == 1:
            first_snapshot_taken.set()
            release.wait(5)
        original(job_id, snapshot)

    monkeypatch.setattr(store, "save_clips", slow_save)
    t1 = threading.Thread(target=web_server._persist, args=(job,))
    t1.start()
    first_snapshot_taken.wait(5)

    def keep():
        job.result_clips[0]["review"] = "kept"
        web_server._persist(job)
    t2 = threading.Thread(target=keep)
    t2.start()
    time.sleep(0.3)
    release.set()
    t1.join(5)
    t2.join(5)

    assert store.load_jobs()[0]["clips"][0]["review"] == "kept"
