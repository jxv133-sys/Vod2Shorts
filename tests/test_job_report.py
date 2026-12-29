"""What the New batch page shows about a job without opening its log."""

from __future__ import annotations

import logging

import pytest

import web_server
from job_report import JobReport
from tests.test_web_server_persistence import (  # noqa: F401
    _discord_job, _done_job, _patch_pipeline_stages, client, server)
from web_server import JobStatus


@pytest.fixture(autouse=True)
def log_level():
    """Running a job sets the pipeline's log level, which other tests rely on."""
    logger = logging.getLogger("pipeline")
    level = logger.level
    yield
    logger.setLevel(level)


def _past(length, seconds):
    """A finished job's report; *seconds* per stage, from 1 on."""
    return JobReport({"length": length, "steps": [
        {"stage": i, "start": 0.0, "end": float(s)} for i, s in enumerate(seconds, start=1)]})


def _running(monkeypatch, stage, spent, length=1000.0):
    monkeypatch.setattr("job_report.time.time", lambda: 5000.0)
    return JobReport({"length": length, "steps": [{"stage": stage, "start": 5000.0 - spent, "end": 0.0}]})


def test_time_left_scales_with_the_video_and_the_clips(monkeypatch):
    # 1000 s video, 5 clips: 10 s audio, 100 transcribe, 200 score, 50 pick, 5 cut, 50 edit, 5 finish
    past = [(_past(1000, [10, 100, 200, 50, 5, 50, 5]), 5)]
    report = _running(monkeypatch, 2, 40, length=2000.0)
    # 200 - 40 to transcribe, 400 to score, and twice the clips
    assert report.time_left(10, past, 0.0) == 160 + 400 + 2 * (50 + 5 + 50 + 5)


def test_time_left_when_slower_than_usual_goes_by_how_far_it_got(monkeypatch):
    past = [(_past(1000, [10, 100, 200, 50, 5, 50, 5]), 5)]
    assert _running(monkeypatch, 4, 300).time_left(5, past, 0.75) == 100 + 60


def test_time_left_is_not_made_up(monkeypatch):
    report = _running(monkeypatch, 2, 40)
    assert report.time_left(5, [], 0.5) is None
    assert report.time_left(5, [(_past(0, [1] * 7), 5)], 0.5) is None
    assert _running(monkeypatch, 0, 40, length=0.0).time_left(5, [(_past(9, [1] * 7), 5)], 0.5) is None


def test_steps_are_timed_once_each(monkeypatch):
    clock = iter([10.0, 14.0, 14.0, 20.0])
    monkeypatch.setattr("job_report.time.time", lambda: next(clock))
    report = JobReport()
    assert report.step(1) and not report.step(1)
    assert report.step(2)
    report.finish()
    monkeypatch.setattr("job_report.time.time", lambda: 999.0)
    assert report.seconds() == [{"stage": 1, "seconds": 4.0}, {"stage": 2, "seconds": 6.0}]


def test_a_real_run_is_kept_through_a_restart_and_removed_with_the_job(server, client, monkeypatch):
    _patch_pipeline_stages(monkeypatch, server)
    src = server / "data" / "v.mp4"
    src.write_bytes(b"v")
    monkeypatch.setattr(web_server.vod_cache, "fetch_vod", lambda *a, **k: (str(src), "T"))
    monkeypatch.setattr(web_server.clip_eyes, "grab_frame", lambda path, at: b"jpeg")
    monkeypatch.setattr(web_server, "_get_video_duration", lambda path: 600.0)
    job = _discord_job(server)
    web_server._execute_pipeline(job)
    assert job.status == JobStatus.DONE, job.error
    job.report.note("Something to know")
    job.report.add_moment(5.0, 25.0)["result"] = "weak"
    web_server._persist(job)

    web_server._jobs.clear()
    web_server._load_jobs_from_store()
    [view] = client.get("/api/overview").get_json()["jobs"]
    assert [s["stage"] for s in view["steps"]] == list(range(8))
    assert view["length"] == 600.0 and "Something to know" in view["notes"]
    assert view["moments"]["dropped"] == 1 and view["running"] is None
    assert view["best"][0]["clip_id"] == job.result_clips[0]["clip_id"]
    assert client.get(view["cover_url"]).data == b"jpeg"
    lines = client.get(f"/api/jobs/{job.job_id}/log").get_json()["lines"]
    assert lines == [l for l in job.log_lines if l != "__DONE__"] and len(lines) > 5
    assert client.get(f"/api/jobs/{job.job_id}/moments").get_json()["moments"][-1]["start"] == 5.0

    web_server.forget_job(job.job_id)
    assert not list((server / "data" / "logs").iterdir()) and not list((server / "data" / "covers").iterdir())
    for page in ("log", "moments", "cover"):
        assert client.get(f"/api/jobs/{job.job_id}/{page}").status_code == 404


def test_the_page_sees_what_a_running_job_is_doing(server, client):
    job = _done_job(server)
    job.status, job.result_clips = JobStatus.RUNNING, []
    job.add_progress(4, 7, "Selecting Clips", 72)
    job.report.progress("judge", 3, 12)

    class Hold:
        waiting = staticmethod(lambda: "Waiting for the PC")
    job.pc_hold = Hold()
    [view] = client.get("/api/overview").get_json()["jobs"]
    assert view["running"] == {"what": "judge", "done": 3, "total": 12, "fraction": 0.25,
                               "waiting": "Waiting for the PC", "left": None}


def test_a_restart_does_not_count_as_time_spent(server, client):
    job = _done_job(server)
    job.status = JobStatus.RUNNING
    job.add_progress(2, 7, "Transcription", 10)
    job.report.steps[-1]["start"] -= 50000
    web_server._persist(job)
    web_server._jobs.clear()
    web_server._load_jobs_from_store()
    [view] = client.get("/api/overview").get_json()["jobs"]
    assert view["status"] == "failed" and view["elapsed"] == 0


def test_every_dropped_moment_says_why(monkeypatch):
    from tests import test_clip_picker as t
    from pipeline import clip_picker
    from pipeline.models import ClipJudgement

    verdicts = [(8, 8, 8, 8), (2, 2, 2, 2), (7, 7, 7, 7), (6, 6, 6, 6)]
    transcript = t._transcript([(i * 60, f"moment{i} number {i} is this one here.") for i in range(4)])
    monkeypatch.setattr(clip_picker, "_dedup_by_transcript", lambda clips, *a: [c for c in clips if c.peak > 30])
    monkeypatch.setattr(clip_picker, "judge_cut", lambda clip, *a:
                        ClipJudgement(*verdicts[int(clip.peak // 60)], reason=f"because {int(clip.peak // 60)}"))
    monkeypatch.setattr(clip_picker, "choose_cut", lambda *a: None)
    monkeypatch.setattr(clip_picker, "CANDIDATES_PER_CLIP", 4)
    report = JobReport()
    clip_picker.pick_clips(t._config(top_n=1, llm_enabled=True), t._scored(transcript, dict.fromkeys(range(4), 0.4)),
                           transcript, 240, None, report=report)
    found = {int(m["reason"][-1]): m for m in report.moments}
    assert {i: m["result"] for i, m in found.items()} == {0: "repeat", 1: "weak", 2: "kept", 3: "extra"}
    assert found[1]["hook"] == 2 and found[1]["reason"] == "because 1"
    assert report.counts() == {"total": 4, "checked": 4, "kept": 1, "dropped": 3}


@pytest.mark.parametrize("vision,command", [("gemma4:12b", True), ("", False)])
def test_no_model_that_can_see_is_said_in_plain_words(monkeypatch, vision, command):
    from config import Config
    from pipeline import clip_eyes
    monkeypatch.setattr(clip_eyes, "can_see", lambda *a: False)
    notes = []
    assert clip_eyes.seeing_model(Config(work_dir="/tmp", llm_model="q", vision_model=vision), notes.append) == ""
    assert len(notes) == 1 and ("ollama pull gemma4:12b" in notes[0]) is command
