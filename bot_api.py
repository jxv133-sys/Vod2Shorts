"""Token-protected JSON API used by the Discord bot, mounted at ``/api/bot``.

The blueprint is built from the web server module itself (passed in as
``server``) so it works whether web_server runs as ``__main__`` or is
imported, without importing a second copy of it.
"""

from __future__ import annotations

import hmac
import os
import time
from types import ModuleType

from flask import Blueprint, jsonify, request, send_file

import vod_cache
from channel_watch import MONTHS, video_id
from config import default_whisper_url
from pipeline import gpu_turn
from clip_text import game_tag, text_fields
from job_report import time_left
from pipeline.exceptions import PipelineError
from preview import PreviewTooLarge, make_preview
from upload_queue import upload_view
from settings_schema import SETTING_CHOICES, SETTING_DESCRIPTIONS, validate_setting

TOKEN_ENV = "VOD2SHORTS_API_TOKEN"
MIN_PREVIEW_BYTES = 1_000_000
REASON_MAX_CHARS = 200

# /clip option name -> setting key
OVERRIDE_KEYS = {"clips": "top_n", "quality": "download_quality", "llm": "llm_enabled"}


def _error(message: str, status: int):
    return jsonify({"error": message}), status


def clip_reason(report_text: str) -> str:
    """One line on why a clip was picked, from its why-chosen report."""
    if not report_text:
        return ""
    if "AUDIO SPIKE CLIP" in report_text:
        return "Sudden audio spike"
    section = report_text.split("WHY THIS CLIP WAS CHOSEN", 1)[-1]
    bullets = []
    for line in section.splitlines():
        line = line.strip()
        if line.startswith("YOUTUBE SHORTS METADATA"):
            break
        if line.startswith("•"):
            bullets.append(line.lstrip("• ").strip())
    reason = " · ".join(bullets)
    if len(reason) > REASON_MAX_CHARS:
        reason = reason[:REASON_MAX_CHARS - 1].rstrip() + "…"
    return reason


def _read_reason(clip: dict) -> str:
    text = clip.get("why_chosen") or ""
    report = clip.get("report_path")
    if not text and report and os.path.isfile(report):
        try:
            with open(report, encoding="utf-8") as fh:
                text = fh.read()
        except OSError:
            text = ""
    return clip_reason(text)


def _float(value, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _ollama_endpoint() -> str:
    """OLLAMA_HOST as configured on the server, without /api/generate ("" if unset)."""
    host = os.environ.get("OLLAMA_HOST", "").strip().rstrip("/")
    if host.endswith("/api/generate"):
        host = host[: -len("/api/generate")]
    return f"{host} (each call waits its turn at Idle Hands)" if gpu_turn.queued(f"{host}/api/generate") else host


def cached_vods(server: ModuleType) -> list[dict]:
    if server._store is None:
        return []
    return vod_cache.list_cached(str(server.DATA_DIR / "vod_cache"), server._store)


def add_settings_routes(bp: Blueprint, server: ModuleType) -> None:
    """GET/PATCH /settings and GET /cache: the same for the bot and the web GUI."""

    def _settings_view(settings: dict) -> dict:
        whisper = "the PC, through Idle Hands" if settings["whisper_on_pc"] else default_whisper_url()
        return {"settings": settings, "descriptions": SETTING_DESCRIPTIONS,
                "choices": SETTING_CHOICES, "endpoints": {"ollama": _ollama_endpoint(),
                                                         "whisper": whisper,
                                                         "idle_hands": gpu_turn.address()}}

    @bp.get("/settings")
    def get_settings():
        return jsonify(_settings_view(server._current_settings()))

    @bp.patch("/settings")
    def patch_settings():
        if server._store is None:
            return _error("The server has no data directory", 503)
        changes = request.get_json(silent=True)
        if not isinstance(changes, dict) or not changes:
            return _error("Send at least one setting to change", 400)
        try:
            settings = server._store.update_settings(changes)
        except ValueError as exc:
            return _error(str(exc), 400)
        return jsonify(_settings_view(settings))

    # -- the channel that's clipped by itself ------------------------------

    @bp.get("/channel")
    def get_channel():
        return jsonify(server.channel.view() if server.channel else {"url": ""})

    @bp.put("/channel")
    def set_channel():
        if server.channel is None:
            return _error("The server has no data directory", 503)
        body = request.get_json(silent=True)
        body = body if isinstance(body, dict) else {}
        try:
            return jsonify(server.channel.set(body.get("url"), body.get("months", MONTHS),
                                              str(body.get("discord_channel_id") or "")))
        except (ValueError, PipelineError) as exc:
            return _error(str(exc), 400)

    @bp.post("/channel/again")
    def channel_again():
        if server.channel is None:
            return _error("The server has no data directory", 503)
        body = request.get_json(silent=True)
        try:
            return jsonify(server.channel.again(isinstance(body, dict) and body.get("delete_old") is True))
        except ValueError as exc:
            return _error(str(exc), 400)

    def _channel_change(change):
        if server.channel is None:
            return _error("The server has no data directory", 503)
        body = request.get_json(silent=True)
        try:
            return jsonify(change(body if isinstance(body, dict) else {}))
        except ValueError as exc:
            return _error(str(exc), 400)

    @bp.post("/channel/pause")
    def pause_channel():
        return _channel_change(lambda body: server.channel.pause(body.get("now") is True))

    @bp.post("/channel/resume")
    def resume_channel():
        return _channel_change(lambda body: server.channel.resume())

    @bp.get("/channel/queue")
    def channel_queue():
        return jsonify(server.channel.queue() if server.channel else {"left": [], "skipped": []})

    @bp.post("/channel/queue/<vid>")
    def move_in_channel(vid):
        return _channel_change(lambda body: server.channel.move(vid, str(body.get("action"))))

    @bp.delete("/channel")
    def stop_channel():
        return jsonify(server.channel.stop() if server.channel else {"url": ""})

    @bp.get("/cache")
    def cache():
        days = int(server._current_settings().get("cache_days", 10))
        out = [{
            "key": e["key"], "title": e["title"], "url": e["url"],
            "size_bytes": e["size_bytes"], "downloaded_at": e["downloaded_at"],
            "expires_at": e["downloaded_at"] + days * 86400,
        } for e in cached_vods(server)]
        return jsonify({"entries": out, "total_bytes": sum(e["size_bytes"] for e in out)})


def create_bot_blueprint(server: ModuleType) -> Blueprint:
    bp = Blueprint("bot_api", __name__, url_prefix="/api/bot")
    JobStatus = server.JobStatus
    active = (JobStatus.QUEUED, JobStatus.RUNNING)

    @bp.before_request
    def _check_token():
        expected = os.environ.get(TOKEN_ENV, "")
        if not expected:
            return _error(f"Bot API disabled: set {TOKEN_ENV} on the server", 503)
        header = request.headers.get("Authorization", "")
        given = header[7:] if header.startswith("Bearer ") else ""
        if not hmac.compare_digest(given.encode(), expected.encode()):
            return _error("Wrong or missing API token", 401)
        return None

    # -- helpers -------------------------------------------------------------

    def _status(job) -> str:
        return job.status.value if isinstance(job.status, JobStatus) else str(job.status)

    def _in_discord(job) -> bool:
        """Whether the job's clips are posted in Discord."""
        return job.source == "discord" or (job.source == "channel" and bool(job.discord_channel_id))

    def _queued_in_order() -> list:
        queued = [j for j in server._all_jobs() if j.status == JobStatus.QUEUED]
        return sorted(queued, key=lambda j: j.created_at)

    def _queue_position(job) -> int:
        if job.status != JobStatus.QUEUED:
            return 0
        for i, j in enumerate(_queued_in_order(), start=1):
            if j.job_id == job.job_id:
                return i
        return 0

    def _upload(clip: dict) -> dict:
        times = server.uploads.times() if server.uploads and clip.get("upload_status") == "queued" else {}
        return upload_view(clip, times.get(clip.get("clip_id"), 0.0))

    def _clip_view(clip: dict, video_title: str = "") -> dict:
        start, end = _float(clip.get("start")), _float(clip.get("end"))
        return {
            "clip_id": clip.get("clip_id", ""),
            "rank": clip.get("rank", 0),
            "start": start,
            "end": end,
            "duration": _float(clip.get("short_duration")) or round(end - start, 2),
            "score": _float(clip.get("score")),
            **text_fields(clip, video_title),
            "reason": clip.get("reason") or _read_reason(clip),
            "review": clip.get("review", "unreviewed"),
            "vertical_status": clip.get("vertical_status", "none"),
            "upload": _upload(clip),
            "discord_message_id": clip.get("discord_message_id", ""),
        }

    def _job_view(job) -> dict:
        return {
            "job_id": job.job_id,
            "status": _status(job),
            "source": job.source,
            "error": job.error,
            "video_title": job.video_title,
            "source_url": job.source_url,
            "progress": job.current_progress(),
            "doing": list(job.report.doing),
            "waiting": job.pc_hold.waiting() if job.pc_hold else "",
            "left": time_left(job, server._all_jobs()) if job.status == JobStatus.RUNNING else None,
            "cancelling": job.cancel_event.is_set() and job.status in active,
            "game": job.game,
            "length": job.report.length,
            "elapsed": job.report.elapsed(),
            "moments": job.report.counts(),
            "notes": list(job.report.notes),
            "cover": f"https://i.ytimg.com/vi/{video_id(job.source_url)}/mqdefault.jpg" if video_id(job.source_url) else "",
            "queue_position": _queue_position(job),
            "created_at": job.created_at,
            "finished_at": job.finished_at,
            "clips": [_clip_view(c, job.video_title) for c in job.result_clips],
            "clips_posted": job.clips_posted,
            "discord_channel_id": job.discord_channel_id,
            "discord_status_message_id": job.discord_status_message_id,
        }

    def _brief(job) -> dict:
        return {"job_id": job.job_id, "status": _status(job), "video_title": job.video_title,
                "source_url": job.source_url, "source": job.source,
                "queue_position": _queue_position(job), "progress": job.current_progress(),
                "discord_channel_id": job.discord_channel_id}

    def _body() -> dict:
        data = request.get_json(silent=True)
        return data if isinstance(data, dict) else {}

    # -- jobs ----------------------------------------------------------------

    @bp.post("/jobs")
    def create_job():
        body = _body()
        url = str(body.get("url") or "").strip()
        cached_key = str(body.get("cached") or "").strip()
        if url and cached_key:
            return _error("Use either a link or a cached VOD, not both", 400)
        if not url and not cached_key:
            return _error("Send a link, or pick an already-downloaded VOD with cached", 400)
        cached = None
        if cached_key:
            cached = next((e for e in cached_vods(server) if e["key"] == cached_key), None)
            if cached is None:
                return _error("That VOD isn't downloaded any more — pick another or send the link",
                              400)
        elif not url.startswith(("http://", "https://")):
            return _error("Send a link starting with http:// or https://", 400)
        channel_id = str(body.get("channel_id") or "")
        overrides = body.get("overrides") or {}
        if not isinstance(overrides, dict):
            return _error("overrides must be an object", 400)

        options = {}
        for name, raw in overrides.items():
            if raw is None:
                continue
            key = OVERRIDE_KEYS.get(name)
            if key is None:
                return _error(f"Unknown option '{name}' (use {', '.join(OVERRIDE_KEYS)})", 400)
            try:
                options[key] = validate_setting(key, raw)
            except ValueError as exc:
                return _error(str(exc), 400)

        try:
            if cached is not None:
                job = server._create_url_job(cached["url"], "discord", options, channel_id,
                                             video_path=cached["path"],
                                             video_title=cached["title"])
            else:
                vod_cache.probe(url, os.environ.get("YTDLP_COOKIES_FILE") or None)
                job = server._create_url_job(url, "discord", options, channel_id)
        except PipelineError as exc:
            return _error(str(exc), 400)
        return jsonify({"job_id": job.job_id}), 201

    @bp.get("/jobs")
    def list_jobs():
        jobs = sorted(server._all_jobs(), key=lambda j: j.created_at)
        if request.args.get("following"):
            jobs = [j for j in jobs if _in_discord(j)
                    and (not j.clips_posted or j.status in active)]
        return jsonify({"jobs": [_job_view(j) for j in jobs]})

    def _job_or_404(job_id):
        job = server._get_job(job_id)
        return job, (None if job else _error("Job not found", 404))

    @bp.get("/jobs/<job_id>")
    def get_job(job_id):
        job, err = _job_or_404(job_id)
        return err or jsonify(_job_view(job))

    @bp.put("/jobs/<job_id>/discord")
    def set_discord(job_id):
        job, err = _job_or_404(job_id)
        if err:
            return err
        body = _body()
        if "channel_id" in body:
            job.discord_channel_id = str(body["channel_id"] or "")
        if "status_message_id" in body:
            job.discord_status_message_id = str(body["status_message_id"] or "")
        server._persist(job)
        return jsonify(_job_view(job))

    @bp.post("/jobs/<job_id>/posted")
    def mark_posted(job_id):
        job, err = _job_or_404(job_id)
        if err:
            return err
        job.clips_posted = True
        server._persist(job)
        return jsonify({"job_id": job_id, "clips_posted": True})

    @bp.post("/jobs/<job_id>/cancel")
    def cancel(job_id):
        job, err = _job_or_404(job_id)
        if err:
            return err
        if job.status not in active:
            return _error(f"That job is already {_status(job)}", 400)
        job.cancel_event.set()
        return jsonify({"job_id": job_id, "status": "cancelling"})

    @bp.get("/queue")
    def queue():
        running = sorted((j for j in server._all_jobs() if j.status == JobStatus.RUNNING),
                         key=lambda j: j.created_at)
        return jsonify({"running": [_brief(j) for j in running],
                        "queued": [_brief(j) for j in _queued_in_order()]})

    # -- clips ---------------------------------------------------------------

    @bp.get("/clips/<clip_id>/preview")
    def preview(clip_id):
        try:
            max_bytes = int(request.args.get("max_bytes", ""))
        except ValueError:
            return _error("max_bytes must be a whole number", 400)
        if max_bytes < MIN_PREVIEW_BYTES:
            return _error(f"max_bytes must be at least {MIN_PREVIEW_BYTES}", 400)
        found = server._find_clip(clip_id)
        if found is None:
            return _error("Clip not found", 404)
        _job, clip = found
        # Review the finished Short: it is what gets posted
        path = clip.get("path") or ""
        short = clip.get("vertical_path") or ""
        if clip.get("vertical_status") == "done" and os.path.isfile(short):
            path = short
        if not os.path.isfile(path):
            return _error("That clip's file is gone", 404)
        out_path = os.path.splitext(clip["path"])[0] + "_preview.mp4"
        try:
            make_preview(path, max_bytes, out_path)
        except PreviewTooLarge as exc:
            return _error(str(exc), 413)
        except RuntimeError as exc:
            return _error(str(exc), 500)
        return send_file(out_path, mimetype="video/mp4", as_attachment=False,
                         download_name=os.path.basename(out_path))

    @bp.post("/clips/<clip_id>/review")
    def review(clip_id):
        try:
            body = _body()
            # A button counts like the web page: the reactions on the message don't undo it
            clip = server.set_clip_review(clip_id, str(body.get("review") or ""), time.time(),
                                          by="gui" if body.get("button") is True else "discord")
        except ValueError as exc:
            return _error(str(exc), 400)
        except KeyError:
            return _error("Clip not found", 404)
        return jsonify({"clip_id": clip_id, "review": clip["review"],
                        "vertical_status": clip.get("vertical_status", "none"),
                        "upload": _upload(clip)})

    @bp.put("/clips/<clip_id>/discord-message")
    def set_message(clip_id):
        found = server._find_clip(clip_id)
        if found is None:
            return _error("Clip not found", 404)
        job, clip = found
        with server._review_lock:
            clip["discord_message_id"] = str(_body().get("message_id") or "")
        server._persist(job)
        return jsonify({"clip_id": clip_id, "discord_message_id": clip["discord_message_id"]})

    @bp.get("/clips")
    def posted_clips():
        """Clips posted to Discord whose files still exist, so the bot can
        re-read their reactions (some may have been added while it was down)."""
        out = []
        for job in sorted(server._all_jobs(), key=lambda j: j.created_at):
            if not _in_discord(job) or job.status != JobStatus.DONE:
                continue
            for clip in job.result_clips:
                # A review made in the GUI is newer than the reactions
                if clip.get("discord_message_id") and clip.get("reviewed_by") != "gui":
                    out.append({"clip_id": clip.get("clip_id", ""), "job_id": job.job_id,
                                "message_id": clip["discord_message_id"],
                                "channel_id": job.discord_channel_id,
                                "review": clip.get("review", "unreviewed")})
        return jsonify({"clips": out})

    def _clip_or_404(clip_id):
        found = server._find_clip(clip_id)
        return found, (None if found else _error("Clip not found", 404))

    @bp.get("/clips/all")
    def all_clips():
        """Every clip, newest VOD first, for the clip: suggestions."""
        out = []
        for job in sorted(server._all_jobs(), key=lambda j: -j.created_at):
            for clip in job.result_clips:
                if clip.get("review") != "discarded":
                    out.append({**_clip_view(clip, job.video_title), "job_id": job.job_id,
                                "video_title": job.video_title,
                                "thread_id": job.discord_channel_id})
        return jsonify({"clips": out})

    @bp.get("/clips/<clip_id>")
    def one_clip(clip_id):
        found, err = _clip_or_404(clip_id)
        return err or jsonify({**_clip_view(found[1], found[0].video_title),
                               "total": len(found[0].result_clips)})

    @bp.patch("/clips/<clip_id>")
    def edit_clip(clip_id):
        try:
            job, clip = server.set_clip_text(clip_id, _body())
        except ValueError as exc:
            return _error(str(exc), 400)
        except KeyError:
            return _error("Clip not found", 404)
        return jsonify(_clip_view(clip, job.video_title))

    @bp.post("/clips/<clip_id>/game")
    def set_game(clip_id):
        """Set the game of this clip's VOD, on all of its clips."""
        try:
            job = server.set_vod_game(clip_id, str(_body().get("game") or ""))
        except ValueError as exc:
            return _error(str(exc), 400)
        except KeyError:
            return _error("Clip not found", 404)
        return jsonify({"game": job.game, "tag": game_tag(job.game), "video_title": job.video_title})

    @bp.get("/clips/changed")
    def changed_clips():
        """Posted clips whose message is out of date (edited or reviewed in the GUI)."""
        out = []
        for job in server._all_jobs():
            for clip in job.result_clips:
                if clip.get("discord_sync") and clip.get("discord_message_id"):
                    out.append({**_clip_view(clip, job.video_title), "sync": clip["discord_sync"],
                                "total": len(job.result_clips),
                                "channel_id": job.discord_channel_id})
        return jsonify({"clips": out})

    @bp.post("/clips/<clip_id>/synced")
    def synced(clip_id):
        found, err = _clip_or_404(clip_id)
        if err:
            return err
        job, clip = found
        with server._review_lock:
            # A change made while the message was being edited stays pending
            if clip.get("discord_sync") == str(_body().get("sync") or ""):
                clip["discord_sync"] = ""
        server._persist(job)
        return jsonify({"clip_id": clip_id})

    @bp.get("/messages/<message_id>")
    def by_message(message_id):
        found = server._find_clip_by_message(message_id)
        if found is None:
            return _error("No clip for that message", 404)
        job, clip = found
        return jsonify({"job_id": job.job_id, "clip_id": clip["clip_id"],
                        "review": clip.get("review", "unreviewed")})

    # -- YouTube ---------------------------------------------------------------

    @bp.get("/uploads")
    def upload_queue():
        """What waits to go up on YouTube, in order."""
        if server.uploads is None:
            return _error("The server has no data directory", 503)
        return jsonify({"clips": [_clip_view(c, j.video_title) for j, c in server.uploads.waiting()],
                        "connected": server.uploads.youtube.connected, "note": server.uploads.note,
                        "paused": server._current_settings()["uploads_paused"]})

    @bp.route("/clips/<clip_id>/upload", methods=["POST", "DELETE"])
    def upload(clip_id):
        """Put a clip in the upload queue, or take it out."""
        if server.uploads is None:
            return _error("The server has no data directory", 503)
        change = server.uploads.add if request.method == "POST" else server.uploads.remove
        try:
            clip = change(clip_id)
        except ValueError as exc:
            return _error(str(exc), 400)
        except KeyError:
            return _error("Clip not found", 404)
        return jsonify(_clip_view(clip, server._find_clip(clip_id)[0].video_title))

    # -- settings and cache ----------------------------------------------------

    add_settings_routes(bp, server)
    return bp
