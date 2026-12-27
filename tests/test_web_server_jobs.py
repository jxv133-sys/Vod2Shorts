"""Tests for the web server's pipeline-job endpoints and job runner.

Covers: job creation (input validation, per-job output folders, queueing),
clip deletion, thumbnails, and the one-job-at-a-time slot logic.
"""

from __future__ import annotations

import io
import json
import os
import threading
import time
from unittest.mock import patch

import pytest

import web_server
from config import Config
from web_server import Job, JobStatus


@pytest.fixture(autouse=True)
def isolated_server(tmp_path, monkeypatch):
    """Point the server at temp dirs, clear jobs, and never start real pipelines."""
    uploads = tmp_path / "uploads"
    output = tmp_path / "output"
    uploads.mkdir()
    output.mkdir()
    monkeypatch.setattr(web_server, "UPLOADS_DIR", uploads)
    monkeypatch.setattr(web_server, "OUTPUT_DIR", output)
    monkeypatch.setattr(web_server, "_run_pipeline_for_job", lambda job: None)
    with web_server._jobs_lock:
        web_server._jobs.clear()
    yield
    with web_server._jobs_lock:
        web_server._jobs.clear()


@pytest.fixture
def client():
    web_server.app.config["TESTING"] = True
    with web_server.app.test_client() as c:
        yield c


def _post_upload(client, **form):
    data = {"video": (io.BytesIO(b"fake video"), "My Stream.mp4")}
    data.update(form)
    return client.post("/api/jobs", data=data, content_type="multipart/form-data")


def _done_job(tmp_path, n_clips=2) -> Job:
    """Register a finished job with real clip/report/srt/thumb files on disk."""
    out = tmp_path / "output" / "job"
    out.mkdir(parents=True, exist_ok=True)
    clips = []
    for i in range(n_clips):
        base = out / f"clip_{i + 1}_{i * 60}s"
        for suffix in (".mp4", "_why_chosen.txt", ".srt", "_thumb.jpg", "_vertical.mp4"):
            (out / f"{base.name}{suffix}").write_bytes(b"x")
        clips.append({
            "path": f"{base}.mp4",
            "name": f"{base.name}.mp4",
            "thumbnail_path": f"{base}_thumb.jpg",
            "start": float(i * 60),
            "end": float(i * 60 + 30),
        })
    job = Job(job_id="job-done-1234", video_path=str(tmp_path / "gone.mp4"),
              config=Config(work_dir=str(tmp_path), output_dir=str(out)))
    job.status = JobStatus.DONE
    job.result_clips = clips
    web_server._register_job(job)
    return job


# ---------------------------------------------------------------------------
# Job creation
# ---------------------------------------------------------------------------

class TestCreateJob:

    def test_upload_creates_queued_job_in_own_output_folder(self, client):
        resp = _post_upload(client)
        assert resp.status_code == 201
        body = json.loads(resp.data)
        assert body["status"] == JobStatus.QUEUED

        job = web_server._get_job(body["job_id"])
        out_dir = job.config.output_dir
        # <output>/<video stem>_<short job id>
        assert os.path.dirname(out_dir) == str(web_server.OUTPUT_DIR)
        assert os.path.basename(out_dir) == "My_Stream_" + body["job_id"][:8]
        # The base folder (not the per-job one) is what a re-run pre-fills
        assert job.job_config_options["output_dir"] == str(web_server.OUTPUT_DIR)

    def test_two_jobs_never_share_an_output_folder(self, client):
        a = web_server._get_job(json.loads(_post_upload(client).data)["job_id"])
        b = web_server._get_job(json.loads(_post_upload(client).data)["job_id"])
        assert a.config.output_dir != b.config.output_dir

    def test_same_filename_uploads_get_distinct_paths(self, client):
        a = web_server._get_job(json.loads(_post_upload(client).data)["job_id"])
        b = web_server._get_job(json.loads(_post_upload(client).data)["job_id"])
        assert a.video_path != b.video_path

    def test_invalid_top_n_returns_400(self, client):
        resp = _post_upload(client, top_n="five")
        assert resp.status_code == 400
        assert "top_n" in json.loads(resp.data)["error"]

    def test_reuse_path_outside_uploads_rejected(self, client, tmp_path):
        """Regression: the job deletes its source video when done, so an
        arbitrary reuse path let any client delete any file."""
        victim = tmp_path / "important.txt"
        victim.write_text("keep me")
        resp = client.post("/api/jobs", data={"reuse_video_path": str(victim)})
        assert resp.status_code == 400
        assert victim.exists()
        assert web_server._jobs == {}

    def test_reuse_path_traversal_rejected(self, client, tmp_path):
        victim = tmp_path / "important.txt"
        victim.write_text("keep me")
        sneaky = str(web_server.UPLOADS_DIR / ".." / "important.txt")
        resp = client.post("/api/jobs", data={"reuse_video_path": sneaky})
        assert resp.status_code == 400

    def test_reuse_path_inside_uploads_accepted(self, client):
        video = web_server.UPLOADS_DIR / "123_abc_video.mp4"
        video.write_bytes(b"fake")
        resp = client.post("/api/jobs", data={"reuse_video_path": str(video)})
        assert resp.status_code == 201

    def test_reuse_path_missing_file_rejected(self, client):
        resp = client.post("/api/jobs", data={
            "reuse_video_path": str(web_server.UPLOADS_DIR / "deleted.mp4"),
        })
        assert resp.status_code == 400
        assert "no longer exists" in json.loads(resp.data)["error"]


# ---------------------------------------------------------------------------
# Clip deletion and thumbnails
# ---------------------------------------------------------------------------

class TestDeleteClip:

    def test_delete_removes_clip_and_side_files(self, client, tmp_path):
        """Regression: result_clips entries are dicts; the endpoint used
        attribute access and failed with a 500 on every call."""
        job = _done_job(tmp_path)
        clip_path = job.result_clips[0]["path"]
        base = os.path.splitext(clip_path)[0]

        resp = client.delete(f"/api/jobs/{job.job_id}/clips/0/delete")

        assert resp.status_code == 200
        body = json.loads(resp.data)
        assert body["errors"] == []
        assert body["remaining_clips"] == 1
        for path in (clip_path, base + "_why_chosen.txt", base + ".srt",
                     base + "_thumb.jpg", base + "_vertical.mp4"):
            assert not os.path.exists(path), path
        # The other clip is untouched
        assert os.path.exists(job.result_clips[0]["path"])

    def test_delete_out_of_range(self, client, tmp_path):
        job = _done_job(tmp_path)
        resp = client.delete(f"/api/jobs/{job.job_id}/clips/5/delete")
        assert resp.status_code == 400


class TestThumbnails:

    def test_job_detail_points_at_thumbnail_route(self, client, tmp_path):
        job = _done_job(tmp_path)
        detail = json.loads(client.get(f"/api/jobs/{job.job_id}").data)
        assert detail["clips"][0]["thumbnail_url"] == f"/api/jobs/{job.job_id}/clips/0/thumbnail"

    def test_thumbnail_served_from_job_folder(self, client, tmp_path):
        job = _done_job(tmp_path)
        resp = client.get(f"/api/jobs/{job.job_id}/clips/1/thumbnail")
        assert resp.status_code == 200
        assert resp.mimetype == "image/jpeg"

    def test_missing_thumbnail_404(self, client, tmp_path):
        job = _done_job(tmp_path)
        job.result_clips[0]["thumbnail_path"] = None
        assert client.get(f"/api/jobs/{job.job_id}/clips/0/thumbnail").status_code == 404
        assert client.get(f"/api/jobs/{job.job_id}/clips/9/thumbnail").status_code == 404


# ---------------------------------------------------------------------------
# Job slots (one pipeline at a time by default)
# ---------------------------------------------------------------------------

class TestJobSlots:

    def _job(self, tmp_path, name):
        return Job(job_id=f"{name}-0000", video_path=str(tmp_path / f"{name}.mp4"),
                   config=Config(work_dir=str(tmp_path / name), output_dir=str(tmp_path)))

    def test_second_job_waits_for_first(self, tmp_path, monkeypatch):
        slots = threading.BoundedSemaphore(1)
        monkeypatch.setattr(web_server, "_job_slots", slots)
        release_first = threading.Event()
        started: list[str] = []

        def fake_execute(job):
            started.append(job.job_id)
            if job.job_id.startswith("first"):
                release_first.wait(5)

        monkeypatch.setattr(web_server, "_execute_pipeline", fake_execute)
        # The autouse fixture replaced _run_pipeline_for_job; use the real one
        run = _REAL_RUNNER

        first, second = self._job(tmp_path, "first"), self._job(tmp_path, "second")
        t1 = threading.Thread(target=run, args=(first,))
        t1.start()
        time.sleep(0.2)
        t2 = threading.Thread(target=run, args=(second,))
        t2.start()
        time.sleep(0.3)
        assert started == [first.job_id]
        assert any("Queued" in line for line in second.log_lines)

        release_first.set()
        t1.join(5)
        t2.join(5)
        assert started == [first.job_id, second.job_id]

    def test_job_cancelled_while_queued_does_not_take_slot(self, tmp_path, monkeypatch):
        slots = threading.BoundedSemaphore(1)
        monkeypatch.setattr(web_server, "_job_slots", slots)
        seen_cancelled: list[bool] = []
        monkeypatch.setattr(web_server, "_execute_pipeline",
                            lambda job: seen_cancelled.append(job.cancel_event.is_set()))

        slots.acquire()  # another job holds the only slot
        queued = self._job(tmp_path, "queued")
        t = threading.Thread(target=_REAL_RUNNER, args=(queued,))
        t.start()
        time.sleep(0.2)
        queued.cancel_event.set()
        t.join(5)

        assert not t.is_alive()
        # The pipeline ran only to record the cancellation, without a slot
        assert seen_cancelled == [True]
        assert slots.acquire(blocking=False) is False  # still held by the other job
        slots.release()


# Captured at import, before the autouse fixture swaps it out.
_REAL_RUNNER = web_server._run_pipeline_for_job


def test_a_cancel_takes_effect_during_transcription(tmp_path, monkeypatch):
    job = web_server.Job(job_id="mid", video_path=str(tmp_path / "v.mp4"),
                         config=Config(work_dir=str(tmp_path), output_dir=str(tmp_path / "out")))
    monkeypatch.setattr(web_server, "extract_audio", lambda config, path: "audio.wav")
    finished = []

    def transcribe(config, wav, progress_callback):
        job.cancel_event.set()
        progress_callback(30)
        finished.append(True)
    monkeypatch.setattr(web_server, "transcribe", transcribe)
    web_server._execute_pipeline(job)
    assert job.status == web_server.JobStatus.CANCELLED
    assert not finished
