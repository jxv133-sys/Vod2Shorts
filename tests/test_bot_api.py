"""Tests for the token-protected bot API (/api/bot)."""

from __future__ import annotations

import os
import time
from unittest.mock import patch

import pytest

import vod_cache
import web_server
from config import Config
from preview import PreviewTooLarge
from store import Store
from vod_cache import VodRejected
from web_server import Job, JobStatus

TOKEN = "s3cret-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
INFO = {"extractor": "youtube", "id": "abc", "title": "Big Stream"}


@pytest.fixture(autouse=True)
def server(tmp_path, monkeypatch):
    for name in ("uploads", "output", "data"):
        (tmp_path / name).mkdir()
    monkeypatch.setattr(web_server, "UPLOADS_DIR", tmp_path / "uploads")
    monkeypatch.setattr(web_server, "OUTPUT_DIR", tmp_path / "output")
    monkeypatch.setattr(web_server, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(web_server, "_store", Store(str(tmp_path / "data" / "v.db")))
    monkeypatch.setattr(web_server, "_run_pipeline_for_job", lambda job: None)
    monkeypatch.setattr(web_server, "_queue_vertical", lambda job, clip: None)
    monkeypatch.setenv("VOD2SHORTS_API_TOKEN", TOKEN)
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


def _job(tmp_path, job_id="job-1", status=JobStatus.DONE, source="discord", n=2,
         created_at=None, clips_posted=False):
    out = tmp_path / "output" / job_id
    out.mkdir(parents=True, exist_ok=True)
    clips = []
    for i in range(n):
        base = str(out / f"clip_{i + 1}")
        with open(base + ".mp4", "wb") as fh:
            fh.write(b"x" * 100)
        report = base + "_why_chosen.txt"
        with open(report, "w", encoding="utf-8") as fh:
            fh.write("WHY THIS CLIP WAS CHOSEN\n" + "-" * 60 + "\n\n"
                     "  Overall Score:  ████ 0.80\n\n"
                     "  • High audio energy — loud or energetic moment\n"
                     "  • Engaging speech detected\n")
        clips.append({
            "clip_id": f"{job_id}-c{i + 1}", "rank": i + 1, "path": base + ".mp4",
            "name": f"clip_{i + 1}.mp4", "why_chosen": "", "report_path": report,
            "start": i * 60.0, "end": i * 60.0 + 30, "duration": "30s", "score": "0.80",
            "title": f"Moment {i + 1}", "review": "unreviewed", "reviewed_at": 0.0,
            "discard_after": 0.0, "vertical_status": "none", "vertical_path": None,
            "discord_message_id": "",
        })
    job = Job(job_id=job_id, video_path="", config=Config(work_dir=str(tmp_path), output_dir=str(out)))
    job.status = status
    job.source = source
    job.video_title = "Big Stream"
    job.clips_posted = clips_posted
    job.discord_channel_id = "chan-1" if source == "discord" else ""
    if created_at is not None:
        job.created_at = created_at
    job.result_clips = clips if status == JobStatus.DONE else []
    web_server._register_job(job)
    return job


# ---------------------------------------------------------------------------
# Auth
# ---------------------------------------------------------------------------

def test_requires_token(client, monkeypatch):
    assert client.get("/api/bot/settings").status_code == 401
    assert client.get("/api/bot/settings",
                      headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.get("/api/bot/settings", headers=AUTH).status_code == 200

    monkeypatch.delenv("VOD2SHORTS_API_TOKEN")
    assert client.get("/api/bot/settings", headers=AUTH).status_code == 503


# ---------------------------------------------------------------------------
# Creating jobs
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("message", [
    "That's a live stream — wait until it's over and send the VOD link",
    "That's a playlist — send a link to a single video or VOD",
    "Send a YouTube video or Twitch VOD link (that link is from twitch:clips)",
])
def test_create_job_rejects_live_and_playlist(client, message):
    with patch.object(vod_cache, "probe", side_effect=VodRejected(message)):
        resp = client.post("/api/bot/jobs", headers=AUTH,
                           json={"url": "https://twitch.tv/someone", "channel_id": "c1"})
    assert resp.status_code == 400
    assert resp.get_json()["error"] == message
    assert web_server._all_jobs() == []


def test_create_job_applies_overrides(client):
    web_server._store.update_settings({"whisper_model": "small", "download_quality": 480})
    with patch.object(vod_cache, "probe", return_value=INFO):
        resp = client.post("/api/bot/jobs", headers=AUTH, json={
            "url": "https://youtu.be/abc", "channel_id": "c1", "overrides": {"clips": 3}})
    assert resp.status_code == 201
    job = web_server._get_job(resp.get_json()["job_id"])
    assert job.config.top_n_clips == 3
    assert job.config.whisper_model == "small"
    assert job.job_config_options["download_quality"] == 480
    assert job.source == "discord" and job.discord_channel_id == "c1"
    assert job.source_url == "https://youtu.be/abc"


def test_create_job_quality_and_llm_overrides(client):
    with patch.object(vod_cache, "probe", return_value=INFO), \
         patch("pipeline.scorer._check_llm_model_available", return_value=True):
        resp = client.post("/api/bot/jobs", headers=AUTH, json={
            "url": "https://youtu.be/abc", "channel_id": "c1",
            "overrides": {"quality": 1080, "llm": True}})
    assert resp.status_code == 201
    job = web_server._get_job(resp.get_json()["job_id"])
    assert job.job_config_options["download_quality"] == 1080
    assert job.config.llm_enabled is True


@pytest.mark.parametrize("overrides", [{"quality": 900}, {"clips": 0}, {"colour": "red"}])
def test_create_job_rejects_bad_override(client, overrides):
    with patch.object(vod_cache, "probe", return_value=INFO) as probe:
        resp = client.post("/api/bot/jobs", headers=AUTH, json={
            "url": "https://youtu.be/abc", "channel_id": "c1", "overrides": overrides})
    assert resp.status_code == 400
    assert resp.get_json()["error"]
    assert web_server._all_jobs() == []


def test_create_job_needs_url(client):
    resp = client.post("/api/bot/jobs", headers=AUTH, json={"channel_id": "c1"})
    assert resp.status_code == 400


def test_create_job_reports_missing_llm_model(client):
    with patch.object(vod_cache, "probe", return_value=INFO), \
         patch("pipeline.scorer._check_llm_model_available", return_value=False):
        resp = client.post("/api/bot/jobs", headers=AUTH, json={
            "url": "https://youtu.be/abc", "channel_id": "c1", "overrides": {"llm": True}})
    assert resp.status_code == 400
    assert "ollama pull" in resp.get_json()["error"]


# ---------------------------------------------------------------------------
# Job views
# ---------------------------------------------------------------------------

def test_job_view_lists_clips_with_ids(client, server):
    _job(server)
    resp = client.get("/api/bot/jobs/job-1", headers=AUTH)
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["job_id"] == "job-1" and body["status"] == "done"
    assert body["video_title"] == "Big Stream"
    assert body["discord_channel_id"] == "chan-1"
    assert [c["clip_id"] for c in body["clips"]] == ["job-1-c1", "job-1-c2"]
    first = body["clips"][0]
    assert first["rank"] == 1 and first["title"] == "Moment 1"
    assert first["start"] == 0.0 and first["end"] == 30.0 and first["duration"] == 30.0
    assert first["score"] == pytest.approx(0.8)
    assert first["review"] == "unreviewed" and first["vertical_status"] == "none"
    assert first["reason"] == ("High audio energy — loud or energetic moment · "
                               "Engaging speech detected")
    assert len(first["reason"]) <= 200
    assert first["discord_message_id"] == ""


def test_job_view_unknown_job(client):
    assert client.get("/api/bot/jobs/nope", headers=AUTH).status_code == 404


def test_following_lists_unposted_discord_jobs(client, server):
    _job(server, "posted", clips_posted=True)
    _job(server, "unposted")
    _job(server, "gui", source="gui-url")
    _job(server, "running", status=JobStatus.RUNNING, clips_posted=True)
    resp = client.get("/api/bot/jobs?following=1", headers=AUTH)
    assert resp.status_code == 200
    assert sorted(j["job_id"] for j in resp.get_json()["jobs"]) == ["running", "unposted"]


def test_discord_ids_and_posted_flag_persist(client, server):
    _job(server)
    resp = client.put("/api/bot/jobs/job-1/discord", headers=AUTH,
                      json={"channel_id": "chan-9", "status_message_id": "msg-7"})
    assert resp.status_code == 200
    assert client.post("/api/bot/jobs/job-1/posted", headers=AUTH).status_code == 200

    rec = web_server._store.load_jobs()[0]
    assert rec["discord_channel_id"] == "chan-9"
    assert rec["discord_status_message_id"] == "msg-7"
    assert rec["clips_posted"] is True


def test_cancel(client, server):
    job = _job(server, status=JobStatus.RUNNING)
    assert client.post("/api/bot/jobs/job-1/cancel", headers=AUTH).status_code == 200
    assert job.cancel_event.is_set()
    job.status = JobStatus.DONE
    assert client.post("/api/bot/jobs/job-1/cancel", headers=AUTH).status_code == 400
    assert client.post("/api/bot/jobs/nope/cancel", headers=AUTH).status_code == 404


def test_queue_positions(client, server):
    now = time.time()
    _job(server, "run", status=JobStatus.RUNNING, created_at=now - 30)
    _job(server, "second", status=JobStatus.QUEUED, created_at=now - 10)
    _job(server, "first", status=JobStatus.QUEUED, created_at=now - 20)
    _job(server, "old", status=JobStatus.DONE, created_at=now - 40)

    body = client.get("/api/bot/queue", headers=AUTH).get_json()
    assert [j["job_id"] for j in body["running"]] == ["run"]
    assert [(j["job_id"], j["queue_position"]) for j in body["queued"]] == [
        ("first", 1), ("second", 2)]
    assert client.get("/api/bot/jobs/second", headers=AUTH).get_json()["queue_position"] == 2
    assert client.get("/api/bot/jobs/run", headers=AUTH).get_json()["queue_position"] == 0


# ---------------------------------------------------------------------------
# Clips: previews, reviews, message lookup
# ---------------------------------------------------------------------------

def test_preview_served(client, server):
    _job(server)

    def fake(clip_path, max_bytes, out_path):
        with open(out_path, "wb") as fh:
            fh.write(b"preview")
        return out_path

    with patch("bot_api.make_preview", side_effect=fake) as mp:
        resp = client.get("/api/bot/clips/job-1-c1/preview?max_bytes=8000000", headers=AUTH)
    assert resp.status_code == 200
    assert resp.data == b"preview"
    assert resp.mimetype == "video/mp4"
    args = mp.call_args.args
    assert args[1] == 8_000_000
    assert args[2].endswith("clip_1_preview.mp4")


def test_preview_413_when_too_large(client, server):
    _job(server)
    with patch("bot_api.make_preview", side_effect=PreviewTooLarge("too long")):
        resp = client.get("/api/bot/clips/job-1-c1/preview?max_bytes=8000000", headers=AUTH)
    assert resp.status_code == 413
    assert resp.get_json()["error"]


@pytest.mark.parametrize("query", ["", "?max_bytes=500000", "?max_bytes=abc"])
def test_preview_bad_limit(client, server, query):
    _job(server)
    resp = client.get(f"/api/bot/clips/job-1-c1/preview{query}", headers=AUTH)
    assert resp.status_code == 400


def test_preview_unknown_or_missing_clip(client, server):
    job = _job(server)
    assert client.get("/api/bot/clips/nope/preview?max_bytes=8000000",
                      headers=AUTH).status_code == 404
    os.remove(job.result_clips[0]["path"])
    assert client.get("/api/bot/clips/job-1-c1/preview?max_bytes=8000000",
                      headers=AUTH).status_code == 404


def test_review_and_message_lookup(client, server):
    _job(server)
    resp = client.put("/api/bot/clips/job-1-c2/discord-message", headers=AUTH,
                      json={"message_id": "m-55"})
    assert resp.status_code == 200

    found = client.get("/api/bot/messages/m-55", headers=AUTH).get_json()
    assert found == {"job_id": "job-1", "clip_id": "job-1-c2", "review": "unreviewed"}

    resp = client.post("/api/bot/clips/job-1-c2/review", headers=AUTH, json={"review": "kept"})
    assert resp.status_code == 200
    assert resp.get_json()["review"] == "kept"
    assert client.get("/api/bot/messages/m-55", headers=AUTH).get_json()["review"] == "kept"
    # Saved, so it survives a restart
    saved = web_server._store.load_jobs()[0]["clips"]
    assert {c["clip_id"]: c["discord_message_id"] for c in saved}["job-1-c2"] == "m-55"


def test_review_errors(client, server):
    _job(server)
    assert client.get("/api/bot/messages/unknown", headers=AUTH).status_code == 404
    assert client.post("/api/bot/clips/job-1-c1/review", headers=AUTH,
                       json={"review": "maybe"}).status_code == 400
    assert client.post("/api/bot/clips/nope/review", headers=AUTH,
                       json={"review": "kept"}).status_code == 404


# ---------------------------------------------------------------------------
# Settings and cache
# ---------------------------------------------------------------------------

def test_settings_patch_validation(client):
    body = client.get("/api/bot/settings", headers=AUTH).get_json()
    assert body["settings"]["top_n"] == 5
    assert "top_n" in body["descriptions"]

    resp = client.patch("/api/bot/settings", headers=AUTH, json={"top_n": "8", "cache_days": 3})
    assert resp.status_code == 200
    assert resp.get_json()["settings"]["top_n"] == 8

    resp = client.patch("/api/bot/settings", headers=AUTH, json={"top_n": 2, "cache_days": 99})
    assert resp.status_code == 400
    assert "cache_days" in resp.get_json()["error"]
    # All or nothing: top_n wasn't changed by the rejected request
    assert web_server._store.get_settings()["top_n"] == 8

    resp = client.patch("/api/bot/settings", headers=AUTH, json={"nonsense": 1})
    assert resp.status_code == 400


def _cached_vod(server, key, title, size, downloaded_at, index=True):
    cache_dir = server / "data" / "vod_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{key}.mp4"
    path.write_bytes(b"x" * size)
    if index:
        web_server._store.cache_put({"key": key, "url": f"https://youtu.be/{key}",
                                     "path": str(path), "title": title, "height": 720,
                                     "size_bytes": size, "downloaded_at": downloaded_at})
    return str(path)


def test_cache_listing(client, server):
    web_server._store.update_settings({"cache_days": 10})
    _cached_vod(server, "youtube_abc", "A", 1000, 100.0)
    _cached_vod(server, "twitchvod_v1", "B", 500, 200.0)
    # Indexed but the file is gone: not offered
    web_server._store.cache_put({"key": "youtube_gone", "url": "u", "path": "/nope/x.mp4",
                                 "title": "Gone", "height": 720, "size_bytes": 9,
                                 "downloaded_at": 1.0})
    body = client.get("/api/bot/cache", headers=AUTH).get_json()
    assert body["total_bytes"] == 1500
    a = next(e for e in body["entries"] if e["title"] == "A")
    assert a == {"key": "youtube_abc", "title": "A", "url": "https://youtu.be/youtube_abc",
                 "size_bytes": 1000, "downloaded_at": 100.0, "expires_at": 100.0 + 10 * 86400}
    assert "Gone" not in [e["title"] for e in body["entries"]]


def test_cache_listing_includes_unindexed_files(client, server):
    _cached_vod(server, "youtube_loose", "ignored", 300, 0.0, index=False)
    (server / "data" / "vod_cache" / "youtube_half.part-1234abcd").mkdir()
    body = client.get("/api/bot/cache", headers=AUTH).get_json()
    assert [e["key"] for e in body["entries"]] == ["youtube_loose"]
    assert body["entries"][0]["title"] == "youtube_loose"


def test_create_job_from_cached_vod(client, server):
    path = _cached_vod(server, "youtube_abc", "Big Stream", 1000, time.time())
    with patch.object(vod_cache, "probe") as probe:
        resp = client.post("/api/bot/jobs", headers=AUTH, json={
            "cached": "youtube_abc", "channel_id": "c1", "overrides": {"clips": 2}})
    assert resp.status_code == 201
    probe.assert_not_called()  # nothing is fetched
    job = web_server._get_job(resp.get_json()["job_id"])
    assert job.video_path == path
    assert job.video_title == "Big Stream"
    assert job.source == "discord" and job.config.top_n_clips == 2
    assert "Big_Stream" in job.config.output_dir


@pytest.mark.parametrize("body", [
    {"cached": "youtube_missing"},
    {"url": "https://youtu.be/abc", "cached": "youtube_abc"},
    {},
])
def test_create_job_cached_errors(client, server, body):
    _cached_vod(server, "youtube_abc", "A", 10, time.time())
    resp = client.post("/api/bot/jobs", headers=AUTH, json={"channel_id": "c1", **body})
    assert resp.status_code == 400
    assert resp.get_json()["error"]
    assert web_server._all_jobs() == []


def test_posted_clips_listing(client, server):
    job = _job(server)
    job.result_clips[0]["discord_message_id"] = "m-1"
    job.result_clips[1]["review"] = "kept"
    _job(server, "gui", source="gui-url")
    body = client.get("/api/bot/clips?posted=1", headers=AUTH).get_json()
    assert body["clips"] == [{"clip_id": "job-1-c1", "job_id": "job-1", "message_id": "m-1",
                              "channel_id": "chan-1", "review": "unreviewed"}]


def test_settings_show_the_whisper_server(client, monkeypatch):
    monkeypatch.setenv("WHISPER_URL", "http://gpu-box:8000/")
    assert client.get("/api/bot/settings", headers=AUTH).get_json()["endpoints"]["whisper"] == "http://gpu-box:8000"
    monkeypatch.delenv("WHISPER_URL")
    assert client.get("/api/bot/settings", headers=AUTH).get_json()["endpoints"]["whisper"] == ""
    client.patch("/api/bot/settings", headers=AUTH, json={"whisper_on_pc": "true"})
    assert "Idle Hands" in client.get("/api/bot/settings", headers=AUTH).get_json()["endpoints"]["whisper"]


def test_a_job_is_refused_when_the_whisper_server_is_off(client, server, monkeypatch):
    monkeypatch.setenv("WHISPER_URL", "http://127.0.0.1:9")
    with patch.object(vod_cache, "probe", return_value=INFO):
        resp = client.post("/api/bot/jobs", headers=AUTH,
                           json={"channel_id": "c1", "url": "https://youtu.be/dQw4w9WgXcQ"})
    assert resp.status_code == 400
    assert "http://127.0.0.1:9" in resp.get_json()["error"]
    assert web_server._all_jobs() == []


def test_settings_show_the_ollama_endpoint(client, monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", "http://192.168.1.50:11434")
    body = client.get("/api/bot/settings", headers=AUTH).get_json()
    assert body["endpoints"]["ollama"] == "http://192.168.1.50:11434"

    monkeypatch.setenv("OLLAMA_HOST", "http://gpu-box:11434/api/generate")
    body = client.get("/api/bot/settings", headers=AUTH).get_json()
    assert body["endpoints"]["ollama"] == "http://gpu-box:11434"

    monkeypatch.delenv("OLLAMA_HOST")
    body = client.patch("/api/bot/settings", headers=AUTH, json={"top_n": 4}).get_json()
    assert body["endpoints"]["ollama"] == ""


# ---------------------------------------------------------------------------
# Clip text and message syncing
# ---------------------------------------------------------------------------

def test_edits_show_as_changed_until_synced(server, client):
    job = _job(server)
    job.result_clips[0]["discord_message_id"] = "77"
    url = "/api/bot/clips/job-1-c1"
    assert client.patch(url, json={"hashtags": ["one"]}, headers=AUTH).get_json()["hashtags"] == ["#one"]
    [changed] = client.get("/api/bot/clips/changed", headers=AUTH).get_json()["clips"]
    assert changed["channel_id"] == "chan-1" and changed["total"] == 2
    client.patch(url, json={"title": "Again"}, headers=AUTH)  # edited while syncing
    client.post(url + "/synced", json={"sync": changed["sync"]}, headers=AUTH)
    [changed] = client.get("/api/bot/clips/changed", headers=AUTH).get_json()["clips"]
    assert changed["title"] == "Again"
    client.post(url + "/synced", json={"sync": changed["sync"]}, headers=AUTH)
    assert client.get("/api/bot/clips/changed", headers=AUTH).get_json()["clips"] == []


def test_clip_text_has_defaults_and_errors(server, client):
    _job(server)
    clip = client.get("/api/bot/clips/job-1-c1", headers=AUTH).get_json()
    assert (clip["title"], clip["description"], clip["hashtags"]) == ("Moment 1", "", ["#shorts"])
    assert client.get("/api/bot/clips/nope", headers=AUTH).status_code == 404
    assert client.patch("/api/bot/clips/job-1-c1", json={"x": 1}, headers=AUTH).status_code == 400
    assert client.patch("/api/bot/clips/job-1-c1", json={"title": "x"}).status_code == 401
    listed = client.get("/api/bot/clips/all", headers=AUTH).get_json()["clips"]
    assert [c["thread_id"] for c in listed] == ["chan-1", "chan-1"]


def test_gui_reviews_are_not_undone_by_old_reactions(server, client):
    job = _job(server)
    for clip in job.result_clips:
        clip["discord_message_id"] = clip["clip_id"]
    web_server.set_clip_review("job-1-c1", "kept", 1.0, by="gui")
    posted = client.get("/api/bot/clips?posted=1", headers=AUTH).get_json()["clips"]
    assert [c["clip_id"] for c in posted] == ["job-1-c2"]


def test_a_button_review_is_not_undone_by_old_reactions(server, client):
    job = _job(server)
    for clip in job.result_clips:
        clip["discord_message_id"] = clip["clip_id"]
    client.post("/api/bot/clips/job-1-c1/review", json={"review": "kept", "button": True}, headers=AUTH)
    client.post("/api/bot/clips/job-1-c2/review", json={"review": "kept"}, headers=AUTH)
    posted = client.get("/api/bot/clips?posted=1", headers=AUTH).get_json()["clips"]
    assert [c["clip_id"] for c in posted] == ["job-1-c2"]
    changed = client.get("/api/bot/clips/changed", headers=AUTH).get_json()["clips"]
    assert "job-1-c1" in [c["clip_id"] for c in changed]      # its message is redrawn


def test_job_details_for_the_status_card(server, client):
    job = _job(server, status=JobStatus.RUNNING)
    job.source_url = "https://www.youtube.com/watch?v=abcdefghijk"
    job.report.length = 60.0
    job.report.notes.append("No model could look")
    view = client.get("/api/bot/jobs/job-1", headers=AUTH).get_json()
    assert view["cover"].endswith("/abcdefghijk/mqdefault.jpg") and view["length"] == 60.0
    assert view["notes"] == ["No model could look"] and view["moments"]["checked"] == 0
    assert view["left"] is None and view["cancelling"] is False
