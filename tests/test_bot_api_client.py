"""The bot's HTTP client, run against the real Flask app on a local port."""

from __future__ import annotations

import asyncio
import threading
import time
from unittest.mock import patch

import aiohttp
import pytest
from werkzeug.serving import make_server

import vod_cache
import web_server
from bot.api import ApiClient, ApiError
from config import Config
from preview import PreviewTooLarge
from store import Store
from web_server import Job, JobStatus

TOKEN = "client-token"


@pytest.fixture
def base_url(tmp_path, monkeypatch):
    (tmp_path / "data").mkdir()
    monkeypatch.setattr(web_server, "_store", Store(str(tmp_path / "data" / "v.db")))
    monkeypatch.setattr(web_server, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(web_server, "_run_pipeline_for_job", lambda job: None)
    monkeypatch.setattr(web_server, "_queue_vertical", lambda job, clip: None)
    monkeypatch.setenv("VOD2SHORTS_API_TOKEN", TOKEN)
    with web_server._jobs_lock:
        web_server._jobs.clear()

    clips = []
    for i in range(2):
        path = tmp_path / f"clip_{i + 1}.mp4"
        path.write_bytes(b"x")
        clips.append({"clip_id": f"c{i + 1}", "rank": i + 1, "path": str(path),
                      "start": 0.0, "end": 30.0, "score": "0.7", "title": "", "why_chosen": "",
                      "review": "unreviewed", "vertical_status": "none",
                      "discord_message_id": ""})
    job = Job(job_id="job-1", video_path="", config=Config(work_dir=str(tmp_path)))
    job.status = JobStatus.DONE
    job.source = "discord"
    job.finished_at = time.time()
    job.result_clips = clips
    web_server._register_job(job)

    server = make_server("127.0.0.1", 0, web_server.app, threaded=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    with web_server._jobs_lock:
        web_server._jobs.clear()


def _run(base_url, coro_fn, token=TOKEN):
    async def main():
        async with aiohttp.ClientSession() as session:
            return await coro_fn(ApiClient(base_url, token, session))
    return asyncio.run(main())


def _fake_preview(clip_path, max_bytes, out_path):
    with open(out_path, "wb") as fh:
        fh.write(b"tiny mp4")
    return out_path


def test_get_job(base_url):
    job = _run(base_url, lambda api: api.get_job("job-1"))
    assert job["status"] == "done"
    assert [c["clip_id"] for c in job["clips"]] == ["c1", "c2"]


def test_get_unknown_job_raises_404(base_url):
    with pytest.raises(ApiError) as exc:
        _run(base_url, lambda api: api.get_job("nope"))
    assert exc.value.status == 404


def test_preview_bytes_and_413(base_url):
    with patch("bot_api.make_preview", side_effect=_fake_preview):
        assert _run(base_url, lambda api: api.preview("c1", 8_000_000)) == b"tiny mp4"
    with patch("bot_api.make_preview", side_effect=PreviewTooLarge("too long")):
        assert _run(base_url, lambda api: api.preview("c2", 8_000_000)) is None


def test_review_and_message_lookup(base_url):
    async def flow(api):
        await api.set_clip_message("c2", "m-1")
        before = await api.clip_for_message("m-1")
        result = await api.review("c2", "discarded")
        unknown = await api.clip_for_message("m-unknown")
        return before, result, unknown

    before, result, unknown = _run(base_url, flow)
    assert before == {"job_id": "job-1", "clip_id": "c2", "review": "unreviewed"}
    assert result["review"] == "discarded"
    assert unknown is None


def test_settings_round_trip_and_bad_value(base_url):
    body = _run(base_url, lambda api: api.update_settings({"top_n": 7}))
    assert body["settings"]["top_n"] == 7
    with pytest.raises(ApiError) as exc:
        _run(base_url, lambda api: api.update_settings({"top_n": 99}))
    assert exc.value.status == 400 and "top_n" in exc.value.message


def test_create_job_rejection_message(base_url):
    with patch.object(vod_cache, "probe",
                      side_effect=vod_cache.VodRejected("That's a playlist — send one video")):
        with pytest.raises(ApiError) as exc:
            _run(base_url, lambda api: api.create_job("https://youtube.com/playlist?list=x",
                                                      "chan", {}))
    assert exc.value.status == 400 and "playlist" in exc.value.message


def test_following_queue_cache_and_posted(base_url):
    async def flow(api):
        following = await api.following()
        await api.set_job_discord("job-1", "chan-1", "msg-1")
        await api.mark_posted("job-1")
        return following, await api.following(), await api.queue(), await api.cache()

    before, after, queue, cache = _run(base_url, flow)
    assert [j["job_id"] for j in before] == ["job-1"]
    assert after == []
    assert queue == []
    assert cache == {"entries": [], "total_bytes": 0}
    assert web_server._get_job("job-1").discord_status_message_id == "msg-1"


def test_bad_token(base_url):
    with pytest.raises(ApiError) as exc:
        _run(base_url, lambda api: api.get_settings(), token="wrong")
    assert exc.value.status == 401


def test_server_unreachable():
    with pytest.raises(ApiError) as exc:
        _run("http://127.0.0.1:9", lambda api: api.get_settings())
    assert exc.value.status == 0
    assert "reach" in exc.value.message


def test_posted_clips(base_url):
    async def flow(api):
        await api.set_clip_message("c1", "m-9")
        return await api.posted_clips()
    clips = _run(base_url, flow)
    assert [(c["clip_id"], c["message_id"]) for c in clips] == [("c1", "m-9")]
