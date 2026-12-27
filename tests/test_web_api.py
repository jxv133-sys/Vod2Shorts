"""The web page's API: batches, edits, review, Ready downloads."""

from __future__ import annotations

import io
import os
import threading
import time
import zipfile

import pytest

import web_server
from pipeline.edit_plan import EditPlan
from pipeline.exceptions import PipelineError
from pipeline.models import FacecamRegion
from tests.test_web_server_persistence import _done_job, client, server  # noqa: F401
from web_api import parse_links
from web_server import JobStatus


def _kept(server, n=2, **kw):
    job = _done_job(server, source="gui-url", n=n, **kw)
    for i, clip in enumerate(job.result_clips):
        clip.update(review="kept", vertical_status="done", title=f"Clip {i}",
                    vertical_path=clip["path"].replace(".mp4", "_vertical.mp4"))
    return job


# -- batches ---------------------------------------------------------------------

def test_parse_links():
    assert parse_links("https://a.com/1\n\n  https://a.com/1 \nhttp://b.tv/2,\nnope\nftp://x.y") == \
        (["https://a.com/1", "http://b.tv/2"], ["nope", "ftp://x.y"])


def test_batch_starts_good_links_and_reports_bad_ones(client):
    resp = client.post("/api/batches", json={
        "links": "https://youtu.be/a\nnot-a-link\nhttps://youtu.be/b",
        "options": {"top_n": "3"}, "extras": {"keywords": "clutch, ace", "max_clip_duration": "30"}})
    body = resp.get_json()
    assert resp.status_code == 201
    assert [j["source_url"] for j in body["jobs"]] == ["https://youtu.be/a", "https://youtu.be/b"]
    assert [e["link"] for e in body["errors"]] == ["not-a-link"]
    jobs = web_server._all_jobs()
    assert {j.batch_id for j in jobs} == {body["batch_id"]}
    cfg = jobs[0].config
    assert (cfg.top_n_clips, cfg.keywords, cfg.max_clip_duration, cfg.clip_hard_max) == \
        (3, ["clutch", "ace"], 30.0, 40.0)


@pytest.mark.parametrize("body", [
    {}, {"links": "nope"}, {"links": "\n".join(f"https://a.com/{i}" for i in range(26))},
    {"links": "https://a.com/1", "options": {"top_n": 99}},
    {"links": "https://a.com/1", "options": {"nope": 1}},
    {"links": "https://a.com/1", "extras": {"text_weight": "abc"}},
    {"links": "https://a.com/1", "extras": {"min_clip_duration": 60}},
])
def test_bad_batches_start_nothing(client, body):
    resp = client.post("/api/batches", json=body)
    assert resp.status_code == 400 and resp.get_json()["error"]
    assert web_server._all_jobs() == []


def test_batch_from_a_downloaded_vod(server, client):
    path = server / "data" / "vod_cache" / "youtube_x.mp4"
    path.parent.mkdir()
    path.write_bytes(b"v")
    resp = client.post("/api/batches", json={"cached": ["youtube_x", "gone"]})
    assert resp.status_code == 201 and len(resp.get_json()["errors"]) == 1
    assert web_server._all_jobs()[0].video_path == str(path)


def test_batch_survives_a_restart(server, client):
    batch = client.post("/api/batches", json={"links": "https://youtu.be/a"}).get_json()["batch_id"]
    web_server._jobs.clear()
    web_server._load_jobs_from_store()
    assert web_server._all_jobs()[0].batch_id == batch


def test_cancel_batch_leaves_other_jobs(client):
    a = client.post("/api/batches", json={"links": "https://y.be/a https://y.be/b"}).get_json()
    client.post("/api/batches", json={"links": "https://y.be/c"})
    assert client.post(f"/api/batches/{a['batch_id']}/cancel").get_json() == {"cancelled": 2}
    assert [j.cancel_event.is_set() for j in web_server._all_jobs()] == [True, True, False]
    assert client.post("/api/batches/nope/cancel").status_code == 404


def test_retry_replaces_a_failed_job_and_keeps_its_options(client):
    client.post("/api/batches", json={"links": "https://y.be/a", "options": {"top_n": 2},
                                      "extras": {"genre": "gaming"}})
    old = web_server._all_jobs()[0]
    assert client.post(f"/api/jobs/{old.job_id}/again").status_code == 400  # not finished
    old.status = JobStatus.FAILED
    assert client.post(f"/api/jobs/{old.job_id}/again").status_code == 201
    [new] = web_server._all_jobs()
    assert new is not old and new.batch_id == old.batch_id
    assert (new.config.top_n_clips, new.config.genre) == (2, "gaming")
    assert [r["id"] for r in web_server._store.load_jobs()] == [new.job_id]


def test_retry_an_upload_needs_its_file(server, client):
    job = _done_job(server, source="upload")
    assert client.post(f"/api/jobs/{job.job_id}/again").status_code == 400
    open(job.video_path, "w").close()
    assert client.post(f"/api/jobs/{job.job_id}/again").status_code == 201
    assert len(web_server._all_jobs()) == 2  # it has clips, so it stays


def test_remove_job(server, client):
    job = _done_job(server)
    assert client.delete(f"/api/jobs/{job.job_id}").status_code == 400
    job.result_clips.clear()
    assert client.delete(f"/api/jobs/{job.job_id}").status_code == 200
    assert web_server._store.load_jobs() == []
    web_server._persist(job)  # a late save doesn't bring it back
    assert web_server._store.load_jobs() == []


def test_jobs_wait_their_turn(server, monkeypatch):
    monkeypatch.undo()  # the real _run_pipeline_for_job
    monkeypatch.setattr(web_server, "_store", None)
    monkeypatch.setattr(web_server, "_job_slots", threading.BoundedSemaphore(1))
    ran = []

    def execute(job):
        job.status = JobStatus.RUNNING
        ran.append(job.job_id)
        time.sleep(0.05)
        job.status = JobStatus.DONE
    monkeypatch.setattr(web_server, "_execute_pipeline", execute)
    jobs = [web_server.Job(job_id=str(i), video_path="", config=web_server.Config(work_dir="/tmp"))
            for i in range(5)]
    for job in jobs:
        web_server._register_job(job)
    threads = [threading.Thread(target=web_server._run_pipeline_for_job, args=(j,))
               for j in reversed(jobs)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert ran == ["0", "1", "2", "3", "4"]


# -- clips -----------------------------------------------------------------------

def test_edit_is_cleaned_saved_and_flagged_for_discord(server, client):
    job = _done_job(server)
    job.result_clips[0]["discord_message_id"] = "77"
    resp = client.patch("/api/clips/job-1-c1", json={"title": " New  <title>", "hashtags": "#a b"})
    assert resp.get_json()["title"] == "New title" and resp.get_json()["hashtags"] == ["#a", "#b"]
    saved = web_server._store.load_jobs()[0]["clips"][0]
    assert saved["title"] == "New title" and saved["discord_sync"]
    client.patch("/api/clips/job-1-c2", json={"description": "x"})
    assert not job.result_clips[1].get("discord_sync")  # never posted
    assert client.patch("/api/clips/job-1-c1", json={"title": ""}).status_code == 400
    assert client.patch("/api/clips/nope", json={"title": "x"}).status_code == 404


def test_review_in_the_gui(server, client, monkeypatch):
    monkeypatch.setattr(web_server, "_queue_vertical", lambda job, clip: None)
    job = _done_job(server)
    assert client.post("/api/clips/job-1-c1/review", json={"review": "kept"}).get_json()["review"] == "kept"
    assert job.result_clips[0]["reviewed_by"] == "gui"
    assert client.post("/api/clips/job-1-c1/review", json={"review": "x"}).status_code == 400
    counts = client.get("/api/overview").get_json()
    assert (counts["to_review"], counts["ready"]) == (1, 1)


def test_clip_list_uses_defaults_and_hides_missing_shorts(server, client):
    job = _kept(server)
    job.video_title = "VOD name"
    job.result_clips[0]["title"] = ""
    os.remove(job.result_clips[1]["vertical_path"])
    a, b = client.get("/api/clips").get_json()["clips"]
    assert a["title"] == "VOD name" and a["hashtags"] == ["#shorts"]
    assert a["has_short"] and not b["has_short"]
    assert client.get(a["video_url"]).data == b"x"
    assert client.get("/api/clips/job-1-c2/video").status_code == 404
    named = client.get("/api/clips/job-1-c1/video?download=1").headers["Content-Disposition"]
    assert "VOD name.mp4" in named


def test_delete_clip(server, client):
    job = _done_job(server)
    path = job.result_clips[0]["path"]
    job.result_clips[0]["vertical_status"] = "running"
    assert client.delete("/api/clips/job-1-c1").status_code == 400
    job.result_clips[0]["vertical_status"] = "done"
    assert client.delete("/api/clips/job-1-c1").status_code == 200
    assert not os.path.exists(path) and len(job.result_clips) == 1


def test_facecam_box_is_used_when_remaking(server, client, monkeypatch):
    job = _kept(server)
    seen = []

    def fake_render(plan, source, out, config, offset=0.0, region="unset", detect_from=None):
        seen.append((region, detect_from))
    monkeypatch.setattr(web_server, "render_plan", fake_render)
    monkeypatch.setattr(web_server, "video_size", lambda p: (1000, 500))
    job.result_clips[0]["edit_plan"] = EditPlan("off", [[0, 5]]).to_dict()
    box = {"x": 0.7, "y": 0.6, "width": 0.3, "height": 0.4}
    assert client.post("/api/clips/job-1-c1/remake", json={"facecam": box, "whole_vod": True}).status_code == 200
    web_server._vertical_queue.join()
    assert seen == [(FacecamRegion(700, 300, 300, 200, "bottom-right", 1.0), None)] * 2
    assert client.get("/api/clips/job-1-c1/facecam").get_json()["facecam"] == box
    client.post("/api/clips/job-1-c1/remake", json={"facecam": None})
    web_server._vertical_queue.join()
    assert seen[-1] == (None, None)
    for bad in ({"x": 0.9, "y": 0, "width": 0.5, "height": 0.2}, {"x": 1}, "box"):
        assert client.post("/api/clips/job-1-c1/remake", json={"facecam": bad}).status_code == 400


def test_failed_remake_keeps_the_old_short(server, client, monkeypatch):
    job = _kept(server)

    def broken(*a, **k):
        raise PipelineError("bad")
    monkeypatch.setattr(web_server, "render_plan", broken)
    job.result_clips[0]["edit_plan"] = EditPlan("off", [[0, 5]]).to_dict()
    client.post("/api/clips/job-1-c1/remake", json={})
    web_server._vertical_queue.join()
    clip = client.get("/api/clips").get_json()["clips"][0]
    assert clip["has_short"] and clip["short_error"] == "bad"


# -- Ready -----------------------------------------------------------------------

def _names(resp):
    assert resp.status_code == 200, resp.data
    return sorted(zipfile.ZipFile(io.BytesIO(resp.data)).namelist())


def test_ready_downloads(server, client):
    _kept(server, n=3)
    assert len(_names(client.post("/api/ready/download"))) == 6
    assert _names(client.post("/api/ready/download", data={"clip_ids": "job-1-c2"})) == \
        ["Clip 1/short.mp4", "Clip 1/upload.txt"]
    resp = client.post("/api/clips/uploaded", json={"clip_ids": ["job-1-c1", "nope"]})
    assert resp.get_json() == {"changed": 1}
    assert len(_names(client.post("/api/ready/download"))) == 4
    # An uploaded clip can still be downloaded when picked
    assert len(_names(client.post("/api/ready/download", data={"clip_ids": "job-1-c1"}))) == 2
    client.post("/api/clips/uploaded", json={"clip_ids": ["job-1-c1"], "uploaded": False})
    assert client.get("/api/overview").get_json()["ready"] == 3


def test_ready_skips_unreviewed_and_unfinished(server, client):
    job = _kept(server)
    job.result_clips[0]["review"] = "unreviewed"
    job.result_clips[1]["vertical_status"] = "queued"
    assert client.post("/api/ready/download").status_code == 404
    assert client.post("/api/ready/download", data={"clip_ids": "job-1-c1"}).status_code == 404


def test_settings_and_assets(client):
    assert client.patch("/api/settings", json={"top_n": 8}).get_json()["settings"]["top_n"] == 8
    assert client.get("/api/cache").get_json()["entries"] == []
    assert client.get("/js/../index.html").status_code == 404
    assert client.get("/css/%2e%2e/%2e%2e/web_server.py").status_code == 404
