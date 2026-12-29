"""Routes for the web page: batches, clips, Ready downloads, settings.

Like the rest of the web GUI these have no login: the server belongs on a
private network.
"""

from __future__ import annotations

import os
import re
import time
import uuid
from types import ModuleType

from flask import Blueprint, jsonify, request, send_file

import ready_export
from job_report import PAST_JOBS
from bot_api import _error, _float, _read_reason, add_settings_routes, cached_vods
from clip_text import text_fields
from pipeline.exceptions import PipelineError
from settings_schema import validate_setting
from upload_queue import upload_view
from youtube import YouTubeError

MAX_LINKS = 25


def parse_links(raw) -> tuple[list[str], list[str]]:
    """``(links, not links)`` from text or a list; blanks and repeats are dropped."""
    parts = raw if isinstance(raw, list) else re.split(r"\s+", str(raw or ""))
    good: list[str] = []
    bad: list[str] = []
    for part in parts:
        part = str(part).strip().strip(",")
        if not part:
            continue
        bucket = good if re.match(r"https?://[^/\s]+\.[^/\s]+", part, re.I) else bad
        if part not in bucket:
            bucket.append(part)
    return good, bad


def _fractions(raw) -> dict | None:
    """A facecam box as fractions of the frame, or None for no facecam."""
    if raw is None:
        return None
    try:
        box = {k: float(raw[k]) for k in ("x", "y", "width", "height")}
    except (TypeError, KeyError, ValueError):
        raise ValueError("Send the facecam as x, y, width and height") from None
    if not (0 <= box["x"] < 1 and 0 <= box["y"] < 1 and box["width"] >= 0.02 and box["height"] >= 0.02
            and box["x"] + box["width"] <= 1.001 and box["y"] + box["height"] <= 1.001):
        raise ValueError("The facecam box must lie inside the video")
    return box


def _time_left(job, jobs) -> float | None:
    """Seconds until *job* is done, going by earlier ones that ran the same way."""
    def asked(j) -> int:
        return int(_float(j.job_config_options.get("top_n")))

    llm = job.job_config_options.get("llm_enabled")
    past = [(j.report, asked(j)) for j in jobs if j.status == "done" and j.report.steps
            and j.job_config_options.get("llm_enabled") == llm][-PAST_JOBS:]
    return job.report.time_left(asked(job), past, job.step_fraction())


def create_web_blueprint(server: ModuleType) -> Blueprint:
    bp = Blueprint("web_api", __name__, url_prefix="/api")
    JobStatus = server.JobStatus
    active = (JobStatus.QUEUED, JobStatus.RUNNING)

    def _body() -> dict:
        data = request.get_json(silent=True)
        return data if isinstance(data, dict) else {}

    def _status(job) -> str:
        return job.status.value if isinstance(job.status, JobStatus) else str(job.status)

    def _clip_view(job, clip: dict, times: dict | None = None) -> dict:
        if times is None:
            times = server.uploads.times() if server.uploads else {}
        start, end = _float(clip.get("start")), _float(clip.get("end"))
        short = clip.get("vertical_path") or ""
        has_short = clip.get("vertical_status") == "done" and os.path.isfile(short)
        base = f"/api/clips/{clip.get('clip_id', '')}"
        # A new address after each render, so a browser never shows an old one
        version = int(_float(clip.get("short_made_at")))
        return {
            "clip_id": clip.get("clip_id", ""), "job_id": job.job_id,
            "video_title": job.video_title or os.path.basename(job.video_path) or job.source_url,
            "video_duration": _float(job.job_config_options.get("video_duration")),
            "game": job.game, "job_created_at": job.created_at, "rank": clip.get("rank", 0),
            "start": start, "end": end, "score": _float(clip.get("score")),
            "duration": _float(clip.get("short_duration")) or round(end - start, 2),
            **text_fields(clip, job.video_title),
            "reason": clip.get("reason") or _read_reason(clip),
            "report": clip.get("why_chosen", ""),
            "review": clip.get("review", "unreviewed"),
            "discard_after": clip.get("discard_after", 0.0),
            "short_status": clip.get("vertical_status", "none"),
            "short_error": clip.get("short_error", ""),
            "has_short": has_short,
            "uploaded_at": clip.get("uploaded_at", 0.0),
            "upload": upload_view(clip, times.get(clip.get("clip_id"), 0.0)),
            "facecam": clip.get("facecam"), "facecam_set": "facecam" in clip,
            "video_url": f"{base}/video?v={version}" if has_short else f"{base}/video?original=1",
            "original_url": f"{base}/video?original=1",
            "thumbnail_url": f"{base}/thumbnail?v={version}",
        }

    def _running_view(job, jobs) -> dict:
        what, done, total = job.report.doing
        return {
            "what": what, "done": done, "total": total, "fraction": round(job.step_fraction(), 3),
            "waiting": job.pc_hold.waiting() if job.pc_hold else "", "left": _time_left(job, jobs),
        }

    def _small_clip(clip: dict) -> dict:
        start, end = _float(clip.get("start")), _float(clip.get("end"))
        return {
            "clip_id": clip.get("clip_id", ""), "title": clip.get("title") or "",
            "score": _float(clip.get("score")), "review": clip.get("review", "unreviewed"),
            "duration": _float(clip.get("short_duration")) or round(end - start, 2),
            "thumbnail_url": f"/api/clips/{clip.get('clip_id', '')}/thumbnail"
                             f"?v={int(_float(clip.get('short_made_at')))}",
        }

    def _job_view(job, position: int = 0, jobs=()) -> dict:
        reviews = [c.get("review", "unreviewed") for c in job.result_clips]
        return {
            "job_id": job.job_id, "batch_id": job.batch_id, "source": job.source,
            "status": _status(job), "error": job.error, "source_url": job.source_url,
            "name": job.video_title or os.path.basename(job.video_path) or job.source_url,
            "created_at": job.created_at, "finished_at": job.finished_at,
            "progress": job.current_progress(), "queue_position": position,
            "cancelling": job.cancel_event.is_set() and job.status in active,
            "game": job.game, "length": job.report.length,
            "cover_url": f"/api/jobs/{job.job_id}/cover" if job.report.length else "",
            "elapsed": job.report.elapsed(), "steps": job.report.seconds(),
            "moments": job.report.counts(), "notes": list(job.report.notes),
            "running": _running_view(job, jobs) if job.status == JobStatus.RUNNING else None,
            "best": [_small_clip(c) for c in job.result_clips],
            "clips": len(reviews), "to_review": reviews.count("unreviewed"),
            "options": {k: v for k, v in job.job_config_options.items()
                        if k in ("top_n", "download_quality", "llm_enabled", "edit_style")},
        }

    def _find(clip_id):
        found = server._find_clip(clip_id)
        return found, (None if found else _error("That clip is gone", 404))

    # -- batches and jobs ----------------------------------------------------

    @bp.get("/overview")
    def overview():
        """Every job (oldest first) and how many clips wait in each view."""
        jobs = server._all_jobs()
        queued = [j for j in jobs if j.status == JobStatus.QUEUED]
        places = {j.job_id: i for i, j in enumerate(queued, start=1)}
        clips = [c for j in jobs for c in j.result_clips]
        return jsonify({
            "jobs": [_job_view(j, places.get(j.job_id, 0), jobs) for j in jobs],
            "channel": server.channel.view() if server.channel else {"url": ""},
            "to_review": sum(c.get("review", "unreviewed") == "unreviewed" for c in clips),
            "ready": sum(c.get("review") == "kept" and not c.get("uploaded_at")
                         and not c.get("upload_status") in ("queued", "uploading") for c in clips),
        })

    @bp.post("/batches")
    def create_batch():
        body = _body()
        links, bad = parse_links(body.get("links"))
        wanted = body.get("cached") or []
        known = {e["key"]: e for e in cached_vods(server)}
        errors = [{"link": link, "error": "That isn't a link (it must start with https://)"}
                  for link in bad]
        cached = []
        for key in dict.fromkeys(str(k) for k in wanted):
            if key in known:
                cached.append(known[key])
            else:
                errors.append({"link": key, "error": "That VOD isn't downloaded any more"})
        if len(links) + len(cached) > MAX_LINKS:
            return _error(f"That's {len(links) + len(cached)} VODs; "
                          f"the most in one batch is {MAX_LINKS}", 400)
        if not links and not cached:
            return jsonify({"error": errors[0]["error"] if errors else "Paste at least one link",
                            "errors": errors}), 400
        try:
            options = {k: validate_setting(k, v) for k, v in (body.get("options") or {}).items()}
            extras = server._clean_extras(body.get("extras") or {})
        except (ValueError, AttributeError) as exc:
            return _error(str(exc), 400)

        output_dir = str(body.get("output_dir") or "").strip()
        if "://" in output_dir:
            return _error("The output folder must be a folder on the server, not a link", 400)

        batch_id = uuid.uuid4().hex
        jobs = []
        sources = [(link, {}) for link in links] + \
            [(e["url"], {"video_path": e["path"], "video_title": e["title"]}) for e in cached]
        for url, video in sources:
            try:
                jobs.append(server._create_url_job(url, "gui-url", options, extras=extras,
                                                   batch_id=batch_id, output_dir=output_dir,
                                                   **video))
            except PipelineError as exc:
                errors.append({"link": url or video.get("video_title", ""), "error": str(exc)})
        if not jobs:
            return jsonify({"error": errors[-1]["error"], "errors": errors}), 400
        return jsonify({"batch_id": batch_id, "jobs": [_job_view(j) for j in jobs],
                        "errors": errors}), 201

    @bp.post("/batches/<batch_id>/cancel")
    def cancel_batch(batch_id):
        jobs = [j for j in server._all_jobs() if j.batch_id == batch_id]
        if not jobs:
            return _error("Batch not found", 404)
        waiting = [j for j in jobs if j.status in active]
        for job in waiting:
            job.cancel_event.set()
        return jsonify({"cancelled": len(waiting)})

    @bp.post("/jobs/<job_id>/again")
    def run_again(job_id):
        """Run a finished job's video again. A failed or cancelled job with no
        clips is replaced; anything else is kept next to the new one."""
        old = server._get_job(job_id)
        if old is None:
            return _error("Job not found", 404)
        if old.status in active:
            return _error("That job is still running", 400)
        saved = old.job_config_options
        path = saved.get("original_video_path") or old.video_path
        on_disk = bool(path) and os.path.isfile(path)
        if old.source == "upload" and not on_disk:
            return _error("The uploaded video was deleted when the job finished. "
                          "Upload it again.", 400)
        if not old.source_url and not on_disk:
            return _error("That VOD isn't downloaded any more", 400)
        source = "upload" if old.source == "upload" else "gui-url"
        video = {}
        if source == "upload" or not old.source_url:
            video = {"video_path": path, "video_title": old.video_title}
        try:
            job = server._create_url_job(
                old.source_url, source, saved.get("overrides") or {},
                extras=saved.get("extras") or {}, batch_id=old.batch_id,
                output_dir=saved.get("output_dir") or "", **video)
        except PipelineError as exc:
            return _error(str(exc), 400)
        job.game = old.game  # it may have been corrected
        server._persist(job)
        if old.source != "discord" and not old.result_clips:
            server.forget_job(job_id)
        return jsonify(_job_view(job)), 201

    @bp.get("/jobs/<job_id>/moments")
    def job_moments(job_id):
        """Every moment that was checked, with its ratings and what became of it."""
        job = server._get_job(job_id)
        if job is None:
            return _error("Job not found", 404)
        return jsonify({"moments": sorted(job.report.moments, key=lambda m: m["start"])})

    @bp.get("/jobs/<job_id>/log")
    def job_log(job_id):
        job = server._get_job(job_id)
        if job is None:
            return _error("Job not found", 404)
        lines = [line for line in job.log_lines if line != "__DONE__"]
        return jsonify({"lines": lines or server.saved_log(job_id)})

    @bp.get("/jobs/<job_id>/cover")
    def job_cover(job_id):
        path = server._job_file("covers", job_id, ".jpg")
        if server._get_job(job_id) is None or not path.is_file():
            return _error("No picture", 404)
        return send_file(os.path.abspath(path), mimetype="image/jpeg", max_age=86400)

    @bp.delete("/jobs/<job_id>")
    def remove_job(job_id):
        """Take a finished job that has no clips off the list."""
        job = server._get_job(job_id)
        if job is None:
            return _error("Job not found", 404)
        if job.status in active or job.result_clips:
            return _error("Only finished jobs without clips can be removed", 400)
        server.forget_job(job_id)
        return jsonify({"job_id": job_id})

    # -- clips ---------------------------------------------------------------

    @bp.get("/clips")
    def clips():
        """Every clip: newest VOD first, best clip first within it."""
        jobs = sorted(server._all_jobs(), key=lambda j: -j.created_at)
        times = server.uploads.times() if server.uploads else {}
        return jsonify({"clips": [_clip_view(j, c, times) for j in jobs for c in list(j.result_clips)]})

    @bp.patch("/clips/<clip_id>")
    def edit(clip_id):
        try:
            job, clip = server.set_clip_text(clip_id, _body())
        except ValueError as exc:
            return _error(str(exc), 400)
        except KeyError:
            return _error("That clip is gone", 404)
        return jsonify(_clip_view(job, clip))

    @bp.post("/clips/<clip_id>/game")
    def set_game(clip_id):
        """Set the game of this clip's VOD; answers with all of the VOD's clips."""
        try:
            job = server.set_vod_game(clip_id, str(_body().get("game") or ""))
        except ValueError as exc:
            return _error(str(exc), 400)
        except KeyError:
            return _error("That clip is gone", 404)
        times = server.uploads.times() if server.uploads else {}
        return jsonify({"clips": [_clip_view(job, c, times) for c in list(job.result_clips)]})

    @bp.post("/clips/<clip_id>/review")
    def review(clip_id):
        found, err = _find(clip_id)
        if err:
            return err
        try:
            clip = server.set_clip_review(clip_id, str(_body().get("review") or ""),
                                          time.time(), by="gui")
        except ValueError as exc:
            return _error(str(exc), 400)
        return jsonify(_clip_view(found[0], clip))

    @bp.post("/clips/uploaded")
    def uploaded():
        """Move clips to the Uploaded list, or back with ``uploaded: false``."""
        body = _body()
        ids = body.get("clip_ids")
        if not isinstance(ids, list) or not ids:
            return _error("Pick at least one clip", 400)
        when = time.time() if body.get("uploaded", True) else 0.0
        done = 0
        for clip_id in ids:
            found = server._find_clip(str(clip_id))
            if found is None or found[1].get("review") != "kept" or \
                    found[1].get("upload_status") == "uploading":
                continue
            with server._review_lock:
                # Moved back, it can be uploaded again; marked by hand, it needn't be
                found[1].update(uploaded_at=when, upload_status="", youtube_id="")
            server._persist(found[0])
            done += 1
        return jsonify({"changed": done})

    @bp.post("/clips/<clip_id>/remake")
    def remake(clip_id):
        """Make the Short again. ``facecam`` sets the box to use (null = none);
        ``whole_vod`` applies it to every clip of the same VOD."""
        found, err = _find(clip_id)
        if err:
            return err
        body = _body()
        try:
            facecam = _fractions(body.get("facecam"))
            if not body.get("whole_vod"):
                server.remake_short(clip_id, facecam, "facecam" in body)
        except ValueError as exc:
            return _error(str(exc), 400)
        if body.get("whole_vod"):
            for clip in list(found[0].result_clips):
                try:
                    if clip.get("review") != "discarded":
                        server.remake_short(clip["clip_id"], facecam, "facecam" in body)
                except (ValueError, KeyError):
                    pass  # already rendering, or deleted meanwhile
        return jsonify(_clip_view(*found))

    @bp.get("/clips/<clip_id>/facecam")
    def facecam(clip_id):
        """The box in use: the saved one, else what detection finds now."""
        found, err = _find(clip_id)
        if err:
            return err
        job, clip = found
        if "facecam" in clip:
            return jsonify({"facecam": clip["facecam"], "detected": False})
        try:
            width, height = server.video_size(clip["path"])
            region = server.FacecamRelocator().detect_facecam(clip["path"], width, height, job.config)
        except (PipelineError, OSError) as exc:
            return _error(str(exc), 400)
        box = region and {"x": region.x / width, "y": region.y / height,
                          "width": region.width / width, "height": region.height / height}
        return jsonify({"facecam": box or None, "detected": True})

    @bp.get("/clips/<clip_id>/video")
    def video(clip_id):
        found, err = _find(clip_id)
        if err:
            return err
        clip = found[1]
        original = request.args.get("original") == "1"
        path = clip.get("path") if original else clip.get("vertical_path")
        if not path or not os.path.isfile(path):
            return _error("That video file is gone", 404)
        name = ready_export.folder_name(text_fields(clip, found[0].video_title)["title"])
        return send_file(path, mimetype="video/mp4", conditional=True, max_age=0,
                         as_attachment=request.args.get("download") == "1",
                         download_name=f"{name}{' (original)' if original else ''}.mp4")

    @bp.get("/clips/<clip_id>/thumbnail")
    def thumbnail(clip_id):
        found, err = _find(clip_id)
        if err:
            return err
        path = found[1].get("thumbnail_path")
        if not path or not os.path.isfile(path):
            return _error("No thumbnail", 404)
        return send_file(path, mimetype="image/jpeg")

    @bp.delete("/clips/<clip_id>")
    def delete(clip_id):
        """Delete a clip and its files now, without the hour to undo."""
        found, err = _find(clip_id)
        if err:
            return err
        job, clip = found
        if clip.get("vertical_status") in ("queued", "running"):
            return _error("Wait until its Short is finished", 400)
        if clip.get("upload_status") == "uploading":
            return _error("Wait until its upload is finished", 400)
        with server._review_lock:
            _deleted, errors = server._delete_clip_files(clip)
            if clip in job.result_clips:
                job.result_clips.remove(clip)
        server._persist(job)
        return jsonify({"clip_id": clip_id, "errors": errors})

    # -- YouTube -------------------------------------------------------------

    def _youtube_view():
        settings = server._current_settings()
        return jsonify({**server.uploads.youtube.status(), "note": server.uploads.note,
                        "waiting": len(server.uploads.waiting()), "paused": settings["uploads_paused"]})

    def _youtube_error():
        """Why a YouTube change can't be made. Asking for JSON keeps other
        websites from sending one through your browser."""
        if server.uploads is None:
            return _error("The server has no data directory", 503)
        return None if request.is_json else _error("Send JSON", 400)

    @bp.get("/youtube")
    def youtube_status():
        if server.uploads is None:
            return _error("The server has no data directory", 503)
        return _youtube_view()

    @bp.post("/youtube/connect")
    def youtube_connect():
        """Start signing in. The browser's time zone is saved if none is set."""
        err = _youtube_error()
        if err:
            return err
        try:
            server.uploads.youtube.connect()
        except YouTubeError as exc:
            return _error(str(exc), 400)
        server.uploads.blocked_until = 0.0
        if not server._current_settings()["time_zone"]:
            try:
                server._store.update_settings({"time_zone": _body().get("time_zone") or ""})
            except ValueError:
                pass  # a zone this server doesn't know: stays UTC
        return _youtube_view()

    @bp.post("/youtube/disconnect")
    def youtube_disconnect():
        err = _youtube_error()
        if err:
            return err
        server.uploads.youtube.disconnect()
        return _youtube_view()

    @bp.post("/clips/upload")
    def upload():
        """Put clips in the YouTube queue, or take them out with ``upload: false``."""
        err = _youtube_error()
        if err:
            return err
        ids = _body().get("clip_ids")
        if not isinstance(ids, list) or not ids:
            return _error("Pick at least one clip", 400)
        change = server.uploads.add if _body().get("upload", True) else server.uploads.remove
        done, problem = 0, ""
        for clip_id in ids:
            try:
                change(str(clip_id))
                done += 1
            except KeyError:
                problem = "That clip is gone"
            except ValueError as exc:
                problem = str(exc)
        if not done:
            return _error(problem, 400)
        return jsonify({"changed": done, "problem": problem})

    # -- Ready folders -------------------------------------------------------

    @bp.post("/ready/download")
    def download_ready():
        """A zip with a folder per clip. ``clip_ids`` (form field, separated by
        commas) picks them; without it, every kept clip not yet uploaded."""
        ids = [i for i in request.form.get("clip_ids", "").split(",") if i]
        picked = []
        for job in server._all_jobs():
            for clip in job.result_clips:
                if clip.get("review") != "kept" or \
                        (clip.get("clip_id") not in ids if ids else clip.get("uploaded_at")):
                    continue
                path = clip.get("vertical_path") or ""
                if clip.get("vertical_status") == "done" and os.path.isfile(path):
                    picked.append((text_fields(clip, job.video_title), path))
        if not picked:
            return _error("No finished Shorts to download", 404)
        name = ready_export.folder_name(picked[0][0]["title"]) if len(picked) == 1 \
            else time.strftime("Shorts %Y-%m-%d")
        return send_file(ready_export.ready_zip(picked), mimetype="application/zip",
                         as_attachment=True, download_name=f"{name}.zip")

    add_settings_routes(bp, server)
    return bp
