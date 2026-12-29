"""YouTube uploads: Google's side is a real local HTTP server that acts like it."""

from __future__ import annotations

import json
import os
import re
import stat
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse
from zoneinfo import ZoneInfo

import pytest

import upload_queue
import web_server
import youtube
from settings_schema import DEFAULT_SETTINGS, validate_setting
from tests.test_web_server_persistence import _done_job, client, server  # noqa: F401
from upload_queue import UploadQueue, schedule
from youtube import YouTube, video_details

VIDEO = bytes(range(256)) * 40
NOON = datetime(2027, 1, 5, 12, 0, tzinfo=ZoneInfo("UTC")).timestamp()


class Google:
    """What the fake Google was asked, and how it should answer."""

    def __init__(self):
        self.device_answers = [{"error": "authorization_pending"}]
        self.refresh = (200, {"access_token": "acc2", "expires_in": 3600})
        self.good_tokens = {"acc1", "acc2"}
        self.start_errors = []      # (status, reason) for the next starts
        self.privacy = None         # force this privacy
        self.cut_after = None       # take only this many bytes, then fail
        self.lose_answer = False    # take it all, but fail to say so
        self.session_gone = False
        self.starts, self.tokens, self.got, self.posted = [], [], b"", 0

    def handler(google):
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def answer(self, status, body=None, **headers):
                data = json.dumps(body or {}).encode()
                self.send_response(status)
                for name, value in headers.items():
                    self.send_header(name, value)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def error(self, status, reason):
                self.answer(status, {"error": {"message": f"<b>{reason}</b> happened",
                                               "errors": [{"reason": reason}]}})

            def allowed(self):
                if self.headers.get("Authorization", "")[7:] in google.good_tokens:
                    return True
                self.error(401, "authError")

            def do_GET(self):
                if self.allowed():
                    self.answer(200, {"items": [{"snippet": {"title": "My Channel"}}]})

            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                url = urlparse(self.path)
                if url.path == "/device":
                    self.answer(200, {"device_code": "dev", "user_code": "ABC-DEF", "interval": 0.001,
                                      "verification_url": "https://www.google.com/device", "expires_in": 1800})
                elif url.path == "/token":
                    form = {k: v[0] for k, v in parse_qs(body.decode()).items()}
                    google.tokens.append(form)
                    if form["grant_type"] == "refresh_token":
                        self.answer(*google.refresh)
                    else:
                        found = google.device_answers.pop(0)
                        self.answer(400 if "error" in found else 200, found)
                elif self.allowed():
                    if google.start_errors:
                        return self.error(*google.start_errors.pop(0))
                    google.starts.append((parse_qs(url.query), json.loads(body), dict(self.headers)))
                    google.got = b""
                    self.answer(200, Location=f"http://127.0.0.1:{self.server.server_port}/session")

            def do_PUT(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                sent = self.headers.get("Content-Range", "")
                size = len(VIDEO)
                if google.session_gone:
                    return self.answer(404)
                if sent.startswith("bytes */"):
                    if len(google.got) < size:
                        got = {"Range": f"bytes=0-{len(google.got) - 1}"} if google.got else {}
                        return self.answer(308, **got)
                else:
                    first = int(re.match(r"bytes (\d+)-", sent)[1]) if sent else 0
                    assert first == len(google.got)
                    if google.cut_after is not None:
                        google.got, google.cut_after = google.got + body[:google.cut_after], None
                        return self.answer(503)
                    google.got += body
                    google.posted += 1
                    if google.lose_answer:
                        google.lose_answer = False
                        return self.answer(500)
                privacy = google.privacy or google.starts[-1][1]["status"]["privacyStatus"]
                self.answer(200, {"id": "vid123", "status": {"privacyStatus": privacy}})
        return Handler


@pytest.fixture
def google(monkeypatch):
    fake = Google()
    http = ThreadingHTTPServer(("127.0.0.1", 0), fake.handler())
    threading.Thread(target=http.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{http.server_port}"
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    monkeypatch.setenv("YOUTUBE_CLIENT_ID", "cid")
    monkeypatch.setenv("YOUTUBE_CLIENT_SECRET", "csecret")
    for name, path in (("DEVICE_URL", "/device"), ("TOKEN_URL", "/token"), ("API_URL", ""),
                       ("UPLOAD_URL", "/upload")):
        monkeypatch.setattr(youtube, name, base + path)
    yield fake
    http.shutdown()
    http.server_close()


@pytest.fixture
def uploads(server, google, monkeypatch):  # noqa: F811
    """A connected queue on the server, with two kept clips."""
    path = server / "data" / "youtube.json"
    path.write_text(json.dumps({"refresh_token": "ref", "channel": "My Channel"}))
    queue = UploadQueue(web_server, YouTube(str(path)))
    monkeypatch.setattr(web_server, "uploads", queue)
    monkeypatch.setattr(web_server, "_queue_vertical", lambda job, clip: None)
    job = _done_job(server)
    for i, clip in enumerate(job.result_clips):
        vertical = clip["path"].replace(".mp4", "_vertical.mp4")
        with open(vertical, "wb") as fh:
            fh.write(VIDEO)
        clip.update(review="kept", vertical_status="done", vertical_path=vertical, title=f"Clip {i}",
                    description="What happened", hashtags=["#fyp", "#gaming"], discord_message_id=f"m{i}")
    queue.job = job
    return queue


def _clip(queue, n=0):
    return queue.job.result_clips[n]


# -- when --------------------------------------------------------------------------

def _settings(**kw):
    return {**DEFAULT_SETTINGS, **kw}


def _local(times, zone="UTC"):
    return [datetime.fromtimestamp(t, ZoneInfo(zone)).strftime("%d %H:%M") for t in times]


def test_uploads_are_spread_over_the_hours_and_days():
    assert _local(schedule(5, NOON, 0, _settings())) == \
        ["05 12:00", "05 16:00", "05 20:00", "06 10:00", "06 14:00"]


def test_the_next_waits_for_the_last_one():
    assert _local(schedule(1, NOON, NOON - 3600, _settings())) == ["05 15:00"]


def test_outside_the_hours_it_waits_for_them_in_your_zone():
    late = NOON + 11 * 3600  # 23:00 UTC, 18:00 in New York
    assert _local(schedule(1, late, 0, _settings())) == ["06 10:00"]
    ny = _settings(time_zone="America/New_York")
    assert schedule(1, late, 0, ny) == [late]
    assert _local(schedule(1, NOON, 0, ny), "America/New_York") == ["05 10:00"]


@pytest.mark.parametrize("key, raw, value", [
    ("upload_hours", "9 - 21", "9-21"), ("upload_hours", "0-24", "0-24"), ("uploads_per_day", "24", 24),
    ("time_zone", "Europe/London", "Europe/London"), ("time_zone", "", ""),
    ("upload_privacy", "Private", "private"), ("uploads_paused", "true", True)])
def test_good_settings(key, raw, value):
    assert validate_setting(key, raw) == value


@pytest.mark.parametrize("key, raw", [
    ("upload_hours", "22-10"), ("upload_hours", "10"), ("upload_hours", "10-25"), ("uploads_per_day", 0),
    ("time_zone", "Mars/Base"), ("time_zone", "../etc/passwd"), ("upload_privacy", "friends")])
def test_bad_settings(key, raw):
    with pytest.raises(ValueError, match=key):
        validate_setting(key, raw)


# -- signing in ----------------------------------------------------------------------

def _until(status, key):
    for _ in range(100):
        state = status()
        if state[key]:
            break
        time.sleep(0.01)
    return state


def test_signing_in_with_a_code(server, google, client, monkeypatch):  # noqa: F811
    path = server / "data" / "youtube.json"
    monkeypatch.setattr(web_server, "uploads", UploadQueue(web_server, YouTube(str(path))))
    google.device_answers.append({"access_token": "acc1", "refresh_token": "ref-secret", "expires_in": 3600})
    state = client.post("/api/youtube/connect", json={"time_zone": "Europe/London"}).get_json()
    assert (state["code"], state["connected"]) == ("ABC-DEF", False)
    state = _until(lambda: client.get("/api/youtube").get_json(), "connected")
    assert (state["code"], state["connected"], state["channel"]) == ("", True, "My Channel")
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    assert web_server._current_settings()["time_zone"] == "Europe/London"
    assert not any(secret in json.dumps(state) for secret in ("ref-secret", "acc1", "csecret"))
    state = client.post("/api/youtube/disconnect", json={}).get_json()
    assert not state["connected"] and not path.exists()


def test_denied_sign_in_says_so(tmp_path, google):
    google.device_answers = [{"error": "access_denied"}]
    yt = YouTube(str(tmp_path / "y.json"))
    yt.connect()
    assert _until(yt.status, "problem")["problem"] == "Access wasn't allowed." and not yt.connected


def test_changes_need_json(uploads, client):  # noqa: F811
    for path in ("youtube/connect", "youtube/disconnect", "clips/upload"):
        assert client.post(f"/api/{path}", data={"clip_ids": "x"}).status_code == 400
    assert uploads.youtube.connected


# -- uploading -----------------------------------------------------------------------

def test_text_is_joined_and_cut():
    body = video_details("t" * 120, "é" * 4000, ["#a", "#b"], "unlisted")
    assert len(body["snippet"]["title"]) == 100
    text = body["snippet"]["description"]
    assert len(text.encode()) <= 5000 and text.endswith("é\n\n#a #b")
    assert body["status"] == {"privacyStatus": "unlisted", "selfDeclaredMadeForKids": False}


def test_a_clip_goes_up_once_and_the_next_waits(uploads, google):
    for clip in uploads.job.result_clips:
        uploads.add(clip["clip_id"])
    assert uploads.tick(NOON)
    query, body, headers = google.starts[0]
    assert query == {"uploadType": ["resumable"], "part": ["snippet,status"]}
    assert headers["X-Upload-Content-Length"] == str(len(VIDEO))
    assert body["snippet"]["title"] == "Clip 0"
    assert body["snippet"]["description"] == "What happened\n\n#fyp #gaming"
    assert body["status"]["privacyStatus"] == "public"
    assert google.got == VIDEO
    clip = _clip(uploads)
    assert (clip["upload_status"], clip["youtube_id"]) == ("done", "vid123") and clip["uploaded_at"]
    assert clip["discord_sync"]
    assert not uploads.tick(NOON + 3 * 3600) and _clip(uploads, 1)["upload_status"] == "queued"
    assert uploads.tick(NOON + 4 * 3600) and google.posted == 2


def test_the_queue_survives_a_restart(uploads):
    uploads.add(_clip(uploads)["clip_id"])
    with web_server._jobs_lock:
        web_server._jobs.clear()
    web_server._load_jobs_from_store()
    assert [c["title"] for _j, c in uploads.waiting()] == ["Clip 0"]


@pytest.mark.parametrize("trouble", [{"cut_after": 1000}, {"cut_after": 0}, {"lose_answer": True}])
def test_a_broken_upload_carries_on_and_is_never_posted_twice(uploads, google, trouble):
    vars(google).update(trouble)
    uploads.add(_clip(uploads)["clip_id"])
    assert not uploads.tick(NOON)
    assert _clip(uploads)["upload_status"] == "uploading"
    assert not uploads.tick(NOON + 60)  # not at once
    assert uploads.tick(NOON + 301)
    assert google.got == VIDEO and google.posted == 1 and len(google.starts) == 1
    assert _clip(uploads)["upload_status"] == "done"


def test_a_lost_upload_is_not_started_again_by_itself(uploads, google):
    google.cut_after = 10
    uploads.add(_clip(uploads)["clip_id"])
    uploads.tick(NOON)
    google.session_gone = True
    uploads.tick(NOON + 301)
    assert _clip(uploads)["upload_status"] == "failed" and "Check" in _clip(uploads)["upload_error"]
    assert not uploads.tick(NOON + 9999) and len(google.starts) == 1


def test_the_daily_limit_waits_and_keeps_the_clip(uploads, google):
    google.start_errors = [(400, "uploadLimitExceeded")]
    uploads.add(_clip(uploads)["clip_id"])
    assert not uploads.tick(NOON)
    assert _clip(uploads)["upload_status"] == "queued" and "limit" in uploads.note
    assert not uploads.tick(NOON + 3600) and not google.starts
    assert uploads.tick(NOON + upload_queue.LIMIT_SECONDS + 1)


def test_a_refused_clip_says_why_and_can_be_tried_again(uploads, google):
    google.start_errors = [(400, "invalidTitle")]
    clip_id = _clip(uploads)["clip_id"]
    uploads.add(clip_id)
    uploads.tick(NOON)
    clip = _clip(uploads)
    assert (clip["upload_status"], clip["upload_error"]) == ("failed", "invalidTitle happened")
    uploads.add(clip_id)
    assert uploads.tick(NOON + 1)


def test_a_stale_token_is_renewed(uploads, google):
    uploads.youtube._access = ("old", time.time() + 999)
    uploads.add(_clip(uploads)["clip_id"])
    assert uploads.tick(NOON)


def test_an_ended_sign_in_keeps_the_queue_and_says_so(uploads, google, client):  # noqa: F811
    google.refresh = (400, {"error": "invalid_grant"})
    uploads.add(_clip(uploads)["clip_id"])
    uploads.tick(NOON)
    uploads.tick(NOON + 301)
    state = client.get("/api/youtube").get_json()
    assert not state["connected"] and "In production" in state["note"] and state["waiting"] == 1


def test_a_wrong_client_secret_does_not_sign_out(uploads, google):
    google.refresh = (401, {"error": "invalid_client"})
    uploads.add(_clip(uploads)["clip_id"])
    uploads.tick(NOON)
    assert uploads.youtube.connected and ".env" in uploads.note


def test_a_changed_privacy_is_told(uploads, google):
    google.privacy = "private"
    uploads.add(_clip(uploads)["clip_id"])
    uploads.tick(NOON)
    assert _clip(uploads)["upload_note"] == "YouTube set it to private, not public"


def test_pausing_and_unfinished_shorts(uploads, google):
    for clip in uploads.job.result_clips:
        uploads.add(clip["clip_id"])
    web_server._store.update_settings({"uploads_paused": True})
    assert not uploads.tick(NOON) and uploads.times() == {}
    web_server._store.update_settings({"uploads_paused": False})
    _clip(uploads)["vertical_status"] = "running"
    assert uploads.tick(NOON) and _clip(uploads, 1)["upload_status"] == "done"
    assert _clip(uploads)["upload_status"] == "queued"


# -- the two APIs ----------------------------------------------------------------------

def test_web_queue_and_take_out(uploads, client):  # noqa: F811
    ids = [c["clip_id"] for c in uploads.job.result_clips]
    assert client.get("/api/overview").get_json()["ready"] == 2
    assert client.post("/api/clips/upload", json={"clip_ids": ids}).get_json()["changed"] == 2
    assert client.get("/api/overview").get_json()["ready"] == 0
    views = {c["clip_id"]: c["upload"] for c in client.get("/api/clips").get_json()["clips"]}
    assert views[ids[1]]["at"] - views[ids[0]]["at"] >= 4 * 3600 - 1
    again = client.post("/api/clips/upload", json={"clip_ids": ids})
    assert again.status_code == 400 and "already" in again.get_json()["error"]
    client.post("/api/clips/upload", json={"clip_ids": ids[:1], "upload": False})
    assert [c["clip_id"] for _j, c in uploads.waiting()] == ids[1:]


def test_a_clip_being_uploaded_is_left_alone(uploads, client):  # noqa: F811
    clip = _clip(uploads)
    clip["upload_status"] = "uploading"
    url = f"/api/clips/{clip['clip_id']}"
    assert client.delete(url).status_code == 400
    assert client.post(f"{url}/remake", json={}).status_code in (400, 409)
    assert client.post("/api/clips/upload", json={"clip_ids": [clip["clip_id"]], "upload": False}).status_code == 400
    client.post("/api/clips/uploaded", json={"clip_ids": [clip["clip_id"]]})
    assert not clip.get("uploaded_at")


def test_discarding_takes_it_out_and_not_connected_is_refused(uploads, client):  # noqa: F811
    clip_id = _clip(uploads)["clip_id"]
    uploads.add(clip_id)
    client.post(f"/api/clips/{clip_id}/review", json={"review": "discarded"})
    assert uploads.waiting() == []
    uploads.youtube.disconnect()
    resp = client.post("/api/clips/upload", json={"clip_ids": [clip_id]})
    assert resp.status_code == 400 and "connected" in resp.get_json()["error"]


def test_bot_upload_keeps_an_unreviewed_clip(uploads, client, monkeypatch):  # noqa: F811
    monkeypatch.setenv("VOD2SHORTS_API_TOKEN", "k")
    auth = {"Authorization": "Bearer k"}
    clip = _clip(uploads)
    clip["review"] = "unreviewed"
    url = f"/api/bot/clips/{clip['clip_id']}/upload"
    body = client.post(url, headers=auth).get_json()
    assert (body["review"], body["upload"]["status"]) == ("kept", "queued") and body["upload"]["at"]
    listed = client.get("/api/bot/uploads", headers=auth).get_json()
    assert [c["clip_id"] for c in listed["clips"]] == [clip["clip_id"]] and listed["connected"]
    # No ✅ on its message: re-reading reactions must not undo it
    posted = client.get("/api/bot/clips?posted=1", headers=auth).get_json()["clips"]
    assert clip["clip_id"] not in [c["clip_id"] for c in posted]
    assert client.delete(url, headers=auth).get_json()["upload"]["status"] == ""
    assert client.post("/api/bot/clips/nope/upload", headers=auth).status_code == 404


# -- Discord ---------------------------------------------------------------------------

def test_discord_shows_when_and_how_it_went():
    from bot.cards import clip_status, uploads_card
    from bot.format import upload_result, upload_when
    soon = time.time() + 7200
    assert f"<t:{int(soon)}:R>" in upload_when({"at": soon})
    assert "paused" in upload_when({"at": 0})
    clip = {"title": "A", "review": "kept", "upload": {"status": "done", "url": "https://youtu.be/x", "note": ""}}
    assert clip_status(clip) == upload_result(clip) == "📺 On YouTube: https://youtu.be/x"
    clip["upload"] = {"status": "failed", "error": "invalidTitle"}
    assert "invalidTitle" in clip_status(clip)
    clip["upload"] = {"status": "queued", "at": soon}
    assert "queue" in clip_status(clip)
    assert "**A**\ngoes up" in uploads_card({"connected": True, "clips": [clip]}).description
    assert "isn't connected" in uploads_card({"connected": False, "clips": []}).description
