"""Clipping a whole channel: reading its videos, picking the next one, failures."""

from __future__ import annotations

import time

import pytest

import channel_watch
import web_server
from channel_watch import ChannelWatch, channel_url, list_videos
from pipeline.exceptions import PipelineError
from tests.test_web_server_persistence import _done_job, client, server  # noqa: F401
from web_server import JobStatus

DAY = 86400.0
NOW = 1_800_000_000.0
LINK = "https://www.youtube.com/@jay"


def _entry(vid, days, duration=7200, **kw):
    return {"id": vid.ljust(11, "x"), "title": f"VOD {vid}", "duration": duration,
            "timestamp": None if days is None else NOW - days * DAY, **kw}


@pytest.fixture
def tabs(monkeypatch):
    """What the channel's two tabs hold; ``read`` counts the entries looked at."""
    state = {"videos": [], "streams": [], "read": 0, "error": None}

    def read_tab(url, cookies=None):
        if state["error"]:
            raise state["error"]
        entries = state[url.rsplit("/", 1)[1]]
        if entries is None:
            return "", None

        def lazily():
            for entry in entries:
                state["read"] += 1
                yield entry
        return "Jay", lazily()
    monkeypatch.setattr(channel_watch, "_read_tab", read_tab)
    return state


@pytest.fixture
def watch(server, tabs, monkeypatch):  # noqa: F811
    monkeypatch.setattr(channel_watch, "free_space", lambda path: 500e9)
    made = ChannelWatch(web_server)
    monkeypatch.setattr(web_server, "channel", made)
    return made


def _jobs():
    return [(j.source_url[-11:].rstrip("x"), j.status.value) for j in web_server._all_jobs()]


def _finish(status=JobStatus.DONE, error=""):
    job = web_server._all_jobs()[-1]
    job.status, job.error = status, error
    return job


@pytest.mark.parametrize("raw", [
    "@jay", "youtube.com/@jay", "https://www.youtube.com/@jay/videos", "https://m.youtube.com/@jay?si=abc",
    " https://www.youtube.com/@jay/streams?view=0 "])
def test_every_form_of_a_channel_link(raw):
    assert channel_url(raw) == LINK


def test_other_links_are_refused():
    assert channel_url("youtube.com/channel/UCabc/live") == "https://www.youtube.com/channel/UCabc"
    for raw in ("", "jay", "https://www.youtube.com/watch?v=abcdefghijk", "https://www.twitch.tv/jay",
                "https://evil.com/youtube.com/@jay", "https://youtu.be/abcdefghijk"):
        with pytest.raises(ValueError):
            channel_url(raw)


def test_only_finished_long_public_videos_in_the_window(tabs):
    tabs["videos"] = [_entry("new", 1), _entry("short", 2, 58), _entry("old", 400)]
    tabs["streams"] = [_entry("live", None, None, live_status="is_live"), _entry("soon", None, live_status="is_upcoming"),
                       _entry("member", 3, availability="subscriber_only"), _entry("stream", 5, live_status="was_live"),
                       _entry("undated", None), *[_entry(f"o{i}", 400) for i in range(500)]]
    name, videos = list_videos(LINK, NOW - 300 * DAY)
    assert name == "Jay" and [v["title"] for v in videos] == ["VOD new", "VOD stream", "VOD undated"]
    assert tabs["read"] < 30      # stops where the window ends


def test_a_missing_tab_is_fine_but_no_videos_at_all_is_an_error(tabs):
    tabs["videos"], tabs["streams"] = None, [_entry("a", 1)]
    assert len(list_videos(LINK, NOW - 9 * DAY)[1]) == 1
    tabs["streams"] = None
    with pytest.raises(PipelineError, match="no videos or streams"):
        list_videos(LINK, 0)
    tabs["streams"] = [_entry("a", None)]
    with pytest.raises(PipelineError, match="when"):
        list_videos(LINK, 0)


def test_one_at_a_time_newest_first_and_new_uploads_jump_the_queue(watch, tabs):
    tabs["videos"] = [_entry("b", 10), _entry("a", 200), _entry("ancient", 330)]
    view = watch.set("@jay", 10, now=NOW)
    assert (view["name"], view["total"], view["left"]) == ("Jay", 2, 2)
    watch.tick(NOW)
    watch.tick(NOW + 60)
    assert _jobs() == [("b", "queued")]
    assert web_server._all_jobs()[0].source == "channel"
    tabs["videos"].insert(0, _entry("c", -0.1))      # goes up meanwhile
    watch.tick(NOW + 3600)
    _finish()
    watch.tick(NOW + 3700)
    assert _jobs()[-1] == ("c", "queued")
    _finish()
    watch.tick(NOW + 3800)
    assert _jobs()[-1] == ("a", "queued")
    _finish()
    watch.tick(NOW + 3900)
    assert len(_jobs()) == 3 and watch.view()["left"] == 0 and watch.view()["done"] == 3


def test_your_own_jobs_go_first_and_arent_repeated(watch, tabs, server):  # noqa: F811
    tabs["videos"] = [_entry("b", 1), _entry("a", 2)]
    mine = _done_job(server, source="gui-url")
    mine.source_url, mine.status = "https://youtu.be/bxxxxxxxxxx?t=4", JobStatus.RUNNING
    watch.set("@jay", 10, now=NOW)
    watch.tick(NOW)
    assert len(_jobs()) == 1
    mine.status = JobStatus.DONE
    watch.tick(NOW)
    assert _jobs()[-1] == ("a", "queued")


def test_failures_wait_and_give_up_after_three(watch, tabs):
    tabs["videos"] = [_entry("a", 1)]
    watch.set("@jay", 10, now=NOW)
    now = NOW
    for hours in (1, 2):
        watch.tick(now)
        _finish(JobStatus.FAILED, "Whisper on the PC failed")
        watch.tick(now)
        assert "Whisper on the PC failed" in watch.view(now)["note"]
        watch.tick(now + hours * 3600 - 60)
        assert _jobs() == [("a", "failed")]
        now += hours * 3600 + 1
    watch.tick(now)
    assert _jobs() == [("a", "queued")]      # the failed one made way for it
    _finish(JobStatus.FAILED, "Whisper on the PC failed")
    watch.tick(now + 90000)
    assert _jobs() == [("a", "failed")] and watch.view()["left"] == 0 and watch.view()["failed"] == 1


def test_a_private_video_is_skipped_without_waiting(watch, tabs):
    tabs["videos"] = [_entry("b", 1), _entry("a", 2)]
    watch.set("@jay", 10, now=NOW)
    watch.tick(NOW)
    _finish(JobStatus.FAILED, "Download failed: This is a private video")
    watch.tick(NOW)
    assert _jobs()[-1] == ("a", "queued")


def test_a_restart_carries_on_with_the_same_video(watch, tabs):
    tabs["videos"] = [_entry("a", 1)]
    watch.set("@jay", 10, now=NOW)
    watch.tick(NOW)
    _finish(JobStatus.FAILED, web_server.INTERRUPTED_ERROR)
    again = ChannelWatch(web_server)
    again.tick(NOW + 30)
    assert _jobs() == [("a", "queued")]


def test_a_cancelled_video_isnt_started_again(watch, tabs):
    tabs["videos"] = [_entry("a", 1)]
    watch.set("@jay", 10, now=NOW)
    watch.tick(NOW)
    _finish(JobStatus.CANCELLED)
    watch.tick(NOW + 9000)
    assert _jobs() == [("a", "cancelled")]


def test_trouble_is_shown_and_passes(watch, tabs, monkeypatch):
    tabs["videos"] = [_entry("a", 1)]
    watch.set("@jay", 10, now=NOW)
    monkeypatch.setattr(channel_watch, "free_space", lambda path: 3e9)
    watch.tick(NOW)
    assert "3 GB" in watch.view()["note"] and _jobs() == []
    monkeypatch.setattr(channel_watch, "free_space", lambda path: 300e9)
    create = web_server._create_url_job

    def down(*a, **k):
        raise PipelineError("LLM model isn't available")
    monkeypatch.setattr(web_server, "_create_url_job", down)
    watch.tick(NOW)
    assert "LLM model isn't available" in watch.view()["note"]
    monkeypatch.setattr(web_server, "_create_url_job", create)
    tabs["error"] = PipelineError("no network")
    watch.tick(NOW + 7200)      # can't look for new ones, but the known one still goes
    assert _jobs() == [("a", "queued")] and "no network" in watch.view()["note"]
    tabs["error"] = None
    watch.tick(NOW + 14400)
    assert watch.view()["note"] == ""


def test_stopping_and_starting_again_remembers_what_was_done(watch, tabs):
    tabs["videos"] = [_entry("b", 1), _entry("a", 2)]
    watch.set("@jay", 10, now=NOW, discord_channel_id="77")
    watch.tick(NOW)
    job = _finish()
    assert job.discord_channel_id == "77"
    watch.stop()
    watch.tick(NOW)
    assert len(_jobs()) == 1 and watch.view()["url"] == ""
    web_server.forget_job(job.job_id)
    view = watch.set("@jay", 0.0, now=NOW)
    assert (view["total"], view["done"]) == (1, 1)      # only from now on (a day of slack)
    assert watch.set("@jay", 10, now=NOW)["left"] == 1


def test_routes(watch, tabs, client, monkeypatch):  # noqa: F811
    monkeypatch.setattr(time, "time", lambda: NOW)
    tabs["videos"] = [_entry("a", 1)]
    assert client.get("/api/channel").get_json()["url"] == ""
    assert client.put("/api/channel", json={"url": "nope"}).status_code == 400
    assert client.put("/api/channel", json={"url": "@jay", "months": 999}).status_code == 400
    body = client.put("/api/channel", json={"url": "@jay"}).get_json()
    assert (body["url"], body["months"], body["left"]) == (LINK, 10, 1)
    assert client.get("/api/overview").get_json()["channel"]["next"] == "VOD a"
    tabs["error"] = PipelineError("no network")
    assert client.put("/api/channel", json={"url": "@other"}).status_code == 400
    assert client.get("/api/channel").get_json()["url"] == LINK      # the old one stays
    assert client.delete("/api/channel").get_json()["url"] == ""


def test_the_bot_follows_the_channels_jobs_only_with_a_place_to_post(watch, tabs, client, monkeypatch):  # noqa: F811
    monkeypatch.setenv("VOD2SHORTS_API_TOKEN", "t")
    auth = {"Authorization": "Bearer t"}
    monkeypatch.setattr(time, "time", lambda: NOW)
    tabs["videos"] = [_entry("b", 1), _entry("a", 2)]
    client.put("/api/channel", json={"url": "@jay"})
    watch.tick(NOW)
    assert client.get("/api/bot/jobs?following=1", headers=auth).get_json()["jobs"] == []
    _finish()
    body = client.put("/api/bot/channel", json={"url": "@jay", "discord_channel_id": "5"}, headers=auth).get_json()
    assert body["discord"] is True
    client.put("/api/channel", json={"url": "@jay", "months": 3})      # the page keeps the place
    watch.tick(NOW)
    [job] = client.get("/api/bot/jobs?following=1", headers=auth).get_json()["jobs"]
    assert (job["source"], job["discord_channel_id"], job["video_title"]) == ("channel", "5", "VOD a")


def test_clipping_everything_again(watch, tabs, server, client):  # noqa: F811
    now = time.time()
    tabs["videos"] = [_entry("b", 1), _entry("a", 2), _entry("c", 3)]
    ids = {}
    for name in "ba":
        ids[name] = _done_job(server, source="channel", n=3, job_id=f"job-{name}")
        ids[name].source_url = f"https://www.youtube.com/watch?v={name.ljust(11, 'x')}"
        ids[name].created_at = now - 500
    other = _done_job(server, source="gui-url", job_id="other")      # not on the channel
    kept, uploaded, plain = ids["b"].result_clips
    kept["review"], uploaded["uploaded_at"] = "kept", 5.0
    vod = server / "data" / "vod_cache" / "youtube_b.mp4"
    vod.parent.mkdir()
    vod.write_bytes(b"v")
    watch.set("@jay", 10, now=NOW)
    assert watch.view()["left"] == 1

    assert watch.again(now=now)["left"] == 3
    assert len(ids["b"].result_clips) == 3      # old clips stay unless asked

    body = client.post("/api/channel/again", json={"delete_old": True}).get_json()
    assert (body["deleted"], body["left"]) == (4, 3)
    assert ids["b"].result_clips == [kept, uploaded] and not web_server._get_job("job-a")
    import os
    assert os.path.exists(kept["path"]) and not os.path.exists(plain["path"]) and vod.exists()
    assert len(other.result_clips) == 2
    watch.tick(NOW)
    assert _jobs()[-1] == ("b", "queued") and watch.view()["left"] == 2


def test_again_needs_a_channel(watch, client):  # noqa: F811
    assert client.post("/api/channel/again", json={}).status_code == 400


def _titles(watch):
    return [v["title"][-1] for v in watch.queue()["left"]]


@pytest.fixture
def five(watch, tabs):
    tabs["videos"] = [_entry(name, i) for i, name in enumerate("abcdefg", 1)]
    watch.set("@jay", 10, now=NOW)
    return watch


def test_a_pause_lets_the_running_vod_finish_and_starts_no_other(five):
    five.tick(NOW)
    view = five.pause()
    assert (view["paused"], view["running"], view["stopping"]) == (True, "VOD a", False)
    assert (view["done"], view["left"]) == (0, 6)      # the running one is neither
    assert not web_server._all_jobs()[-1].cancel_event.is_set()
    _finish()
    five.tick(NOW)
    ChannelWatch(web_server).tick(NOW + 90)       # also after a restart
    assert _jobs() == [("a", "done")] and five.view()["running"] == ""
    assert five.resume()["paused"] is False
    five.tick(NOW)
    assert _jobs()[-1] == ("b", "queued")


def test_stopping_it_now_puts_the_vod_back_on_top(five):
    five.tick(NOW)
    assert five.pause(now_too=True)["stopping"] is True
    assert web_server._all_jobs()[-1].cancel_event.is_set()
    _finish(JobStatus.CANCELLED)
    five.move("c".ljust(11, "x"), "first")
    five.tick(NOW)
    assert _jobs() == [] and _titles(five)[:3] == ["a", "c", "b"] and not five.view()["stopping"]
    five.resume()
    five.tick(NOW)
    assert _jobs() == [("a", "queued")]
    _finish(JobStatus.CANCELLED)                  # cancelled by hand this time
    five.tick(NOW)
    assert _jobs() == [("a", "cancelled"), ("c", "queued")]


def test_a_vod_that_finishes_before_it_could_be_stopped_is_done(five):
    five.tick(NOW)
    five.pause(now_too=True)
    _finish()
    five.tick(NOW)
    assert "a" not in _titles(five) and not five._load()["back"]


def test_the_order_can_be_changed_and_vods_skipped(five, client):  # noqa: F811
    def move(name, action):
        return client.post(f"/api/channel/queue/{name.ljust(11, 'x')}", json={"action": action})
    assert move("e", "first").get_json()["up_next"][0]["title"] == "VOD e"
    move("d", "first")
    body = move("a", "skip").get_json()
    assert [v["title"][-1] for v in body["up_next"]] == ["d", "e", "b", "c", "f"]
    assert (body["total"], body["left"], body["done"], body["skipped"]) == (6, 6, 0, 1)
    assert [v["title"] for v in client.get("/api/channel/queue").get_json()["skipped"]] == ["VOD a"]
    assert move("a", "first").status_code == 400 and move("b", "burn").status_code == 400
    move("a", "restore")
    assert _titles(five) == ["d", "e", "a", "b", "c", "f", "g"]
    five.tick(NOW)
    assert _jobs() == [("d", "queued")] and move("d", "skip").status_code == 400


def test_pausing_from_the_page_and_the_bot(five, client, monkeypatch):  # noqa: F811
    from bot.cards import channel_card, plain
    monkeypatch.setenv("VOD2SHORTS_API_TOKEN", "t")
    five.tick(NOW)
    view = client.post("/api/bot/channel/pause", json={}, headers={"Authorization": "Bearer t"}).get_json()
    assert "Pausing when **VOD a** is done" in plain(channel_card(view)) and "VOD b" in plain(channel_card(view))
    assert "and 1 more" in plain(channel_card(view))
    assert "Stopping **VOD a**" in channel_card(
        client.post("/api/channel/pause", json={"now": True}).get_json()).description
    assert client.post("/api/channel/resume", json={}).get_json()["paused"] is False
    assert client.get("/api/overview").get_json()["channel"]["paused"] is False
